#include "arrow_scan.hpp"

#include <nanobind/stl/string.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "arrow_abi.h"
#include "arrow_util.hpp"
#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

namespace {

const char* const kScanFunction = "ducky_arrow_scan";
// How a scan's column list names the empty virtual column: 2^63 plus its enum value.
// The most vectors of a batch that one worker claims at a time, about a row group.
constexpr idx_t kMaxSpanVectors = 60;
// A batch is cut into this many spans or more, so a short one still spreads over the workers.
constexpr idx_t kSpansPerBatch = 8;
constexpr idx_t kEmptyColumn = (idx_t{1} << 63) + DUCKDB_V2_TABLE_VIRTUAL_COLUMN_EMPTY;

std::string lowercase(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

// Heap-allocated so DuckDB's void* and destroy callback can carry a strong reference.
using RegistryRef = std::shared_ptr<ArrowRegistry>;

ArrowRegistry* registry_of(void* user_data) {
    return (static_cast<RegistryRef*>(user_data))->get();
}

// Immutable after bind.
// The statement cache and PreparedStatements re-execute a plan.
// Nothing consumable (the stream, its cursor) may therefore live here.
// That goes in ArrowScanState.
struct ArrowScanBind {
    std::string key;                   // registry key (lowercased name)
    ArrowRegistry* reg = nullptr;      // kept alive by the table function's user data
    std::vector<std::string> formats;  // per column: the plan's Arrow layout, checked
    std::vector<std::string> names;    // against each execution's stream
    // The plan's column types, which a stream of another layout must still convert to.
    V2LogicalTypes types;
};

// Batches are pulled one at a time by whichever worker needs the next window.
// A LIMIT then stops reading early, and memory stays bounded to the batches being emitted.
// Workers convert vector-size windows of the current batch in parallel without the GIL.
// Each worker has its own importer.
struct ArrowScanState {
    std::mutex mu;
    nb::object capsule;                  // owns the stream, dropped under the GIL
    ArrowArrayStream* stream = nullptr;  // borrowed from capsule
    ArrowSchema schema{};                // the stream's, owned
    // The source column of each output column, and their schema, a view of `schema`.
    std::vector<idx_t> projection;
    std::vector<ArrowSchema*> projected_children;
    ArrowSchema projected{};
    std::shared_ptr<ArrowArray> current;  // projected batch being windowed
    idx_t next_offset = 0;
    // The query reads no column (count(*)), so batches are counted and not converted.
    bool rows_only = false;
    idx_t uncounted_rows = 0;  // of the batch last pulled
    // Spans handed out so far. A span's number is its position in the stream.
    idx_t spans = 0;
    bool done = false;

    // Destroyed via gil_delete (the capsule is a Python object).
    ~ArrowScanState() {
        if (schema.release) schema.release(&schema);
    }
};

// Borrows the query's client context, which outlives the scan.
struct ArrowScanLocal {
    V2ArrowImporter importer;
    // The rows of a batch this worker converts next, a vector-size window at a time.
    std::shared_ptr<ArrowArray> span;
    idx_t span_offset = 0;
    idx_t span_end = 0;
    // The span's position in the stream, which orders its chunks downstream.
    idx_t batch_index = 0;
};

[[noreturn]] void throw_stream_error(ArrowArrayStream* stream, const char* what) {
    const char* m = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
    throw DuckyError(std::string("ducky: Arrow stream ") + what + " failed" +
                     (m ? std::string(": ") + m : ""));
}

// A source's stream, borrowed from the capsule that owns it.
struct SourceStream {
    nb::object capsule;
    ArrowArrayStream* stream = nullptr;
};

// `consume` marks a one-shot source as read, so a second read raises instead of being empty.
// Requires the GIL.
SourceStream source_stream(ArrowRegistry* reg, const std::string& key, bool consume) {
    std::optional<ArrowSource> source = reg->find(key, consume);
    if (!source) throw DuckyError("ducky: no Arrow source registered as '" + key + "'");
    if (source->stream.is_valid() && consume && source->consumed) {
        throw DuckyError("ducky: the Arrow source '" + key +
                         "' is a one-shot reader and was already scanned; register it "
                         "again, or register a reusable source such as a pyarrow.Table");
    }
    SourceStream out;
    out.capsule =
        source->stream.is_valid() ? source->stream : source->object.attr("__arrow_c_stream__")();
    out.stream = static_cast<ArrowArrayStream*>(
        PyCapsule_GetPointer(out.capsule.ptr(), "arrow_array_stream"));
    if (!out.stream) {
        PyErr_Clear();
        throw DuckyError("ducky: '" + key + "' did not yield an 'arrow_array_stream' capsule");
    }
    return out;
}

// A schema borrowed from the capsule that owns it.
struct StatedSchema {
    nb::object capsule;
    ArrowSchema* schema = nullptr;
};

// The schema an object states without producing a stream, through the Arrow PyCapsule interface.
// The object's own, or its `schema` attribute's, as a pyarrow.RecordBatchReader has it.
// nullopt when it states none.
std::optional<StatedSchema> stated_schema(nb::handle object) {
    nb::object provider;
    if (nb::hasattr(object, "__arrow_c_schema__")) {
        provider = nb::borrow(object);
    } else if (nb::hasattr(object, "schema")) {
        nb::object schema = object.attr("schema");
        if (nb::hasattr(schema, "__arrow_c_schema__")) provider = std::move(schema);
    }
    if (!provider.is_valid()) return std::nullopt;
    nb::object capsule;
    try {
        capsule = provider.attr("__arrow_c_schema__")();
    } catch (nb::python_error&) {
        // The stream states the schema too, and reports what is wrong with the source.
        return std::nullopt;
    }
    auto* schema = static_cast<ArrowSchema*>(PyCapsule_GetPointer(capsule.ptr(), "arrow_schema"));
    if (!schema) {
        PyErr_Clear();
        return std::nullopt;
    }
    // A table's schema is a struct of its columns. Anything else is read off the stream.
    if (!schema->format || std::strcmp(schema->format, "+s") != 0) return std::nullopt;
    return StatedSchema{std::move(capsule), schema};
}

// A source's schema, for planning.
// A reusable source makes a stream for every scan, and making one can cost a conversion or a
// query. Planning therefore asks the object for its schema, and opens a stream only if it has
// none to state. A one-shot source's stream is already open, and reading its schema takes no rows.
// Requires the GIL, also to destroy it.
class SourceSchema {
   public:
    SourceSchema(ArrowRegistry* reg, const std::string& key) {
        std::optional<ArrowSource> source = reg->find(key);
        if (source && !source->stream.is_valid()) {
            if (std::optional<StatedSchema> stated = stated_schema(source->object)) {
                holder_ = std::move(stated->capsule);
                schema_ = stated->schema;
                return;
            }
        }
        SourceStream opened = source_stream(reg, key, /*consume=*/false);
        if (opened.stream->get_schema(opened.stream, &owned_) != 0) {
            throw_stream_error(opened.stream, "get_schema");
        }
        holder_ = std::move(opened.capsule);
        schema_ = &owned_;
    }
    ~SourceSchema() {
        if (owned_.release) owned_.release(&owned_);
    }
    SourceSchema(const SourceSchema&) = delete;
    SourceSchema& operator=(const SourceSchema&) = delete;

    ArrowSchema& get() { return *schema_; }

   private:
    nb::object holder_;    // the capsule the schema is borrowed from, or that of its stream
    ArrowSchema owned_{};  // read off a stream, if the source stated none
    ArrowSchema* schema_ = nullptr;
};

// The rows a reusable source says it has: `num_rows` (pyarrow) or its length (data frames).
// nullopt for a one-shot source, which is not asked, and for an object that states neither.
// Requires the GIL.
std::optional<idx_t> stated_row_count(ArrowRegistry* reg, const std::string& key) {
    std::optional<ArrowSource> source = reg->find(key);
    if (!source || source->stream.is_valid()) return std::nullopt;
    try {
        nb::object rows = nb::hasattr(source->object, "num_rows")
                              ? nb::object(source->object.attr("num_rows"))
                              : nb::object(nb::int_(nb::len(source->object)));
        return nb::cast<idx_t>(rows);
    } catch (const std::exception&) {
        return std::nullopt;  // an estimate is optional
    }
}

// Owns the original array, releasing it with every child when released itself.
struct ProjectedArray {
    ArrowArray original;
    std::vector<ArrowArray*> children;
};

void release_projected(ArrowArray* array) {
    auto* p = static_cast<ProjectedArray*>(array->private_data);
    if (p->original.release) p->original.release(&p->original);
    delete p;
    array->private_data = nullptr;
    array->release = nullptr;
}

ArrowArray project_array(ArrowArray& source, const std::vector<idx_t>& columns) {
    auto* p = new ProjectedArray{source, {}};
    source.release = nullptr;
    p->children.reserve(columns.size());
    for (idx_t c : columns) p->children.push_back(p->original.children[c]);
    ArrowArray view = p->original;
    view.n_children = static_cast<int64_t>(columns.size());
    view.children = p->children.empty() ? nullptr : p->children.data();
    view.dictionary = nullptr;
    view.release = release_projected;
    view.private_data = p;
    return view;
}

// Hands the worker the next rows of the stream, a span of one batch.
// A span is one batch for an INSERT that keeps the stream's order, which merges batches of
// about a row group cheaply and batches of a vector dearly.
// False at the end.
// Requires the scan state's lock, and takes the GIL only while the producer runs.
bool claim_span(ArrowScanState& s, ArrowScanLocal& local) {
    while (!s.current || s.next_offset >= static_cast<idx_t>(s.current->length)) {
        s.current.reset();
        if (s.done) return false;
        ArrowArray array{};
        {
            nb::gil_scoped_acquire gil;
            if (s.stream->get_next(s.stream, &array) != 0) {
                throw_stream_error(s.stream, "get_next");
            }
        }
        if (!array.release) {  // end of stream
            s.done = true;
            return false;
        }
        ArrayRelease array_guard{&array};
        if (array.length == 0) continue;
        ArrowArray view = project_array(array, s.projection);
        s.current = share_batch(view);
        s.next_offset = 0;
    }
    idx_t length = static_cast<idx_t>(s.current->length);
    idx_t vectors = (length + duckdb_vector_size() - 1) / duckdb_vector_size();
    idx_t span_vectors =
        std::clamp<idx_t>((vectors + kSpansPerBatch - 1) / kSpansPerBatch, 1, kMaxSpanVectors);
    idx_t count = std::min(span_vectors * duckdb_vector_size(), length - s.next_offset);
    local.span = s.current;
    local.span_offset = s.next_offset;
    local.span_end = s.next_offset + count;
    local.batch_index = s.spans++;
    s.next_offset += count;
    return true;
}

// The rows of the next batch of a scan that reads no column, 0 at the end.
// Requires the scan state's lock, and takes the GIL only while the producer runs.
idx_t next_row_count(ArrowScanState& s) {
    while (s.uncounted_rows == 0) {
        if (s.done) return 0;
        ArrowArray array{};
        {
            nb::gil_scoped_acquire gil;
            if (s.stream->get_next(s.stream, &array) != 0) {
                throw_stream_error(s.stream, "get_next");
            }
        }
        if (!array.release) {  // end of stream
            s.done = true;
            return 0;
        }
        ArrayRelease array_guard{&array};
        s.uncounted_rows = static_cast<idx_t>(array.length);
    }
    return std::exchange(s.uncounted_rows, 0);
}

std::string scan_key(duckdb_v2_function_bind_info_handle info) {
    V2Error err;
    V2Value value;
    err.check(duckdb_v2_function_bind_get_arg_value(info, 0, value.out(), err.out()));
    const char* text = nullptr;
    idx_t length = 0;
    err.check(duckdb_v2_value_get_varchar(value.get(), &text, &length, err.out()));
    return lowercase(std::string(text, length));
}

// The DuckDB column types an Arrow schema converts to.
V2Schema converted_schema(duckdb_v2_context_handle context, ArrowSchema& schema, V2Error& e,
                          const std::string& failed) {
    V2ArrowImporter importer;
    e.check(duckdb_v2_arrow_importer_create(context, &schema, 0, importer.out(), e.out()), failed);
    V2Schema types;
    e.check(duckdb_v2_arrow_importer_get_schema(importer.get(), types.out(), e.out()), failed);
    return types;
}

void arrow_scan_bind(duckdb_v2_function_bind_info_handle info,
                     duckdb_v2_table_function_bind_info_handle result,
                     duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report(err, [&] {
        V2Error e;
        void* user_data = nullptr;
        e.check(duckdb_v2_function_bind_get_user_data(info, &user_data, e.out()));
        auto bind = std::make_unique<ArrowScanBind>();
        bind->key = scan_key(info);
        bind->reg = registry_of(user_data);

        // Only the schema is read here, since resolving the column types needs no data.
        // A one-shot source must keep its batches for the scan.
        SourceSchema source(bind->reg, bind->key);
        ArrowSchema& schema = source.get();

        const std::string failed =
            "ducky: failed to convert the Arrow schema of '" + bind->key + "': ";
        V2Schema types = converted_schema(context, schema, e, failed);
        idx_t n_cols = 0;
        e.check(duckdb_v2_schema_get_count(types.get(), &n_cols, e.out()), failed);
        for (idx_t i = 0; i < n_cols; ++i) {
            const char* name = nullptr;
            idx_t length = 0;
            duckdb_v2_logical_type_handle type = nullptr;  // borrowed
            e.check(duckdb_v2_schema_get_field(types.get(), i, &name, &length, &type, e.out()),
                    failed);
            e.check(duckdb_v2_table_function_bind_add_result_column(result, name, length, type,
                                                                    e.out()),
                    failed);
            ArrowSchema* child = schema.children ? schema.children[i] : nullptr;
            bind->names.emplace_back(name, length);
            bind->formats.emplace_back(child && child->format ? child->format : "");
            V2LogicalType copy;
            e.check(duckdb_v2_logical_type_copy(type, copy.out(), e.out()), failed);
            bind->types.push_back(std::move(copy));
        }

        // An estimate for the optimizer, which otherwise plans for a single row.
        if (std::optional<idx_t> rows = stated_row_count(bind->reg, bind->key)) {
            e.check(duckdb_v2_table_function_bind_set_cardinality(result, *rows, /*is_exact=*/false,
                                                                  e.out()));
        }

        v2_set_owned(&duckdb_v2_function_bind_set_bind_data, info, std::move(bind),
                     &plain_delete<ArrowScanBind>, e);
    });
}

// Whether a stream of another Arrow layout than the plan's still yields the plan's column types.
// A source may state its schema in one layout and stream another: string, large_string and
// string_view are all VARCHAR. The importers convert from the stream's schema, so the layout
// is free to differ.
bool converts_to_plan_types(duckdb_v2_context_handle context, ArrowSchema& schema,
                            const ArrowScanBind& bind) {
    V2Error e;
    const std::string failed = "ducky: failed to convert the Arrow schema of '" + bind.key + "': ";
    V2Schema types = converted_schema(context, schema, e, failed);
    idx_t n_cols = 0;
    e.check(duckdb_v2_schema_get_count(types.get(), &n_cols, e.out()), failed);
    bool same = n_cols == bind.types.size();
    for (idx_t i = 0; same && i < n_cols; ++i) {
        const char* name = nullptr;
        idx_t length = 0;
        duckdb_v2_logical_type_handle type = nullptr;  // borrowed
        e.check(duckdb_v2_schema_get_field(types.get(), i, &name, &length, &type, e.out()), failed);
        e.check(duckdb_v2_logical_type_is_equal(type, bind.types[i], &same, e.out()), failed);
    }
    return same;
}

void arrow_scan_init(duckdb_v2_data_source_init_global_info_handle info,
                     duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report(err, [&] {
        V2Error e;
        void* bind_data = nullptr;
        e.check(duckdb_v2_data_source_init_global_get_bind_data(info, &bind_data, e.out()));
        auto* b = static_cast<ArrowScanBind*>(bind_data);
        auto state = std::make_unique<ArrowScanState>();
        ArrowScanState* s = state.get();
        // Fresh stream per execution, looked up again so a re-registered source is picked up.
        SourceStream opened = source_stream(b->reg, b->key, /*consume=*/true);
        s->capsule = std::move(opened.capsule);
        s->stream = opened.stream;
        ArrowSchema& schema = s->schema;
        if (s->stream->get_schema(s->stream, &schema) != 0) {
            throw_stream_error(s->stream, "get_schema");
        }
        // The plan's types came from the schema at bind time.
        bool same = static_cast<idx_t>(schema.n_children) == b->formats.size();
        bool same_layout = true;
        for (idx_t i = 0; same && i < b->formats.size(); ++i) {
            ArrowSchema* child = schema.children[i];
            same = child && child->format && b->names[i] == (child->name ? child->name : "");
            same_layout = same_layout && same && b->formats[i] == child->format;
        }
        if (same && !same_layout) same = converts_to_plan_types(context, schema, *b);
        if (!same) {
            throw DuckyError("ducky: the Arrow source '" + b->key +
                             "' changed its schema since the query was planned; prepare "
                             "the query again");
        }

        // Projection pushdown: convert only the columns the query reads.
        idx_t n_out = 0;
        e.check(duckdb_v2_data_source_init_global_get_column_count(info, &n_out, e.out()));
        for (idx_t i = 0; i < n_out; ++i) {
            idx_t col = 0;
            e.check(duckdb_v2_data_source_init_global_get_column_index(info, i, &col, e.out()));
            if (col == kEmptyColumn) {  // the only column of a scan that reads none
                s->rows_only = true;
                continue;
            }
            s->projection.push_back(col);
            s->projected_children.push_back(schema.children[col]);
        }
        s->projected = schema;  // borrowed children, never released
        s->projected.n_children = static_cast<int64_t>(s->projected_children.size());
        s->projected.children = s->projected_children.data();
        s->projected.release = nullptr;

        // Workers share the stream, and DuckDB caps this at its thread count.
        e.check(duckdb_v2_data_source_init_global_set_max_threads(info, 1024, e.out()));
        v2_set_owned(&duckdb_v2_data_source_init_global_set_global_state, info, std::move(state),
                     e);
    });
}

void arrow_scan_init_local(duckdb_v2_data_source_init_local_info_handle info,
                           duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* global_state = nullptr;
        void* bind_data = nullptr;
        e.check(duckdb_v2_data_source_init_local_get_global_state(info, &global_state, e.out()));
        e.check(duckdb_v2_data_source_init_local_get_bind_data(info, &bind_data, e.out()));
        auto* s = static_cast<ArrowScanState*>(global_state);
        auto local = std::make_unique<ArrowScanLocal>();
        if (!s->rows_only) {
            e.check(duckdb_v2_arrow_importer_create(context, &s->projected, duckdb_vector_size(),
                                                    local->importer.out(), e.out()),
                    "ducky: failed to convert the Arrow schema of '" +
                        (static_cast<ArrowScanBind*>(bind_data))->key + "': ");
        }
        v2_set_owned(&duckdb_v2_data_source_init_local_set_local_state, info, std::move(local),
                     &plain_delete<ArrowScanLocal>, e);
    });
}

void arrow_scan_function(duckdb_v2_data_source_exec_info_handle info,
                         duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* global_state = nullptr;
        void* local_state = nullptr;
        e.check(duckdb_v2_data_source_exec_get_global_state(info, &global_state, e.out()));
        e.check(duckdb_v2_data_source_exec_get_local_state(info, &local_state, e.out()));
        auto* s = static_cast<ArrowScanState*>(global_state);
        auto* local = static_cast<ArrowScanLocal*>(local_state);
        const std::string failed = "ducky: failed to convert an Arrow batch to a DuckDB chunk: ";

        if (s->rows_only) {
            // A worker takes a whole batch's rows and reports them a vector at a time.
            if (local->span_offset >= local->span_end) {
                std::lock_guard<std::mutex> lock(s->mu);
                local->span_offset = 0;
                local->span_end = next_row_count(*s);
                local->batch_index = s->spans++;
            }
            idx_t count = std::min(duckdb_vector_size(), local->span_end - local->span_offset);
            if (count == 0) return;  // an empty output ends the scan
            local->span_offset += count;
            // The empty column's vector carries the row count and no values.
            duckdb_v2_data_chunk_handle output = nullptr;
            duckdb_v2_vector_handle rows = nullptr;
            e.check(duckdb_v2_data_source_exec_get_output_chunk(info, &output, e.out()));
            e.check(duckdb_v2_data_chunk_get_vector(output, 0, &rows, e.out()));
            e.check(duckdb_v2_vector_set_size(rows, count, e.out()));
            return;
        }

        duckdb_v2_arrow_importer_handle importer = local->importer.get();
        V2DataChunk chunk;
        for (;;) {
            e.check(duckdb_v2_arrow_importer_next_chunk(importer, chunk.out(), e.out()), failed);
            if (chunk) break;
            if (local->span_offset >= local->span_end) {
                local->span.reset();
                std::lock_guard<std::mutex> lock(s->mu);
                if (!claim_span(*s, *local)) return;  // an empty output ends the scan
            }
            idx_t count = std::min(duckdb_vector_size(), local->span_end - local->span_offset);
            ArrowArray window = window_of(local->span, local->span_offset, count);
            local->span_offset += count;
            ArrayRelease window_guard{&window};
            // Consumed for a zero-copy import.
            // Flushed so that no chunk joins two windows, which would copy.
            e.check(duckdb_v2_arrow_importer_append(importer, &window, /*consume=*/true,
                                                    /*flush=*/true, e.out()),
                    failed);
        }

        // Zero-copy emit: the output vectors share the chunk's buffers.
        // For primitive types, the chunk's flat vectors are views of the Arrow batch's own.
        // Sharing a buffer shares its size, which the engine reads off the first vector.
        duckdb_v2_data_chunk_handle output = nullptr;
        e.check(duckdb_v2_data_source_exec_get_output_chunk(info, &output, e.out()));
        for (idx_t c = 0; c < s->projection.size(); ++c) {
            duckdb_v2_vector_handle out = nullptr, in = nullptr;
            e.check(duckdb_v2_data_chunk_get_vector(output, c, &out, e.out()));
            e.check(duckdb_v2_data_chunk_get_vector(chunk.get(), c, &in, e.out()));
            e.check(duckdb_v2_vector_reference(out, in, e.out()));
        }
    });
}

// Tells an INSERT, a COPY or a result where a worker's chunk belongs in the stream.
// With it they keep the stream's row order while the scan runs on several threads.
void arrow_scan_partition_data(duckdb_v2_data_source_partition_data_info_handle info,
                               duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* local_state = nullptr;
        e.check(duckdb_v2_data_source_partition_data_get_local_state(info, &local_state, e.out()));
        auto* local = static_cast<ArrowScanLocal*>(local_state);
        e.check(duckdb_v2_data_source_partition_data_set_batch_index(info, local->batch_index,
                                                                     e.out()));
    });
}

// Runs during planning and touches only the map structure, not Python objects.
// It therefore needs no GIL.
void arrow_replacement_scan(duckdb_v2_replacement_scan_info_handle info,
                            duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* user_data = nullptr;
        e.check(duckdb_v2_replacement_scan_get_user_data(info, &user_data, e.out()));
        auto* reg = registry_of(user_data);
        // The table name, ignoring any qualification, as v1 handed it over.
        V2QName name;
        e.check(duckdb_v2_replacement_scan_get_name(info, name.out(), e.out()));
        idx_t parts = 0;
        const char* part = nullptr;
        idx_t length = 0;
        e.check(duckdb_v2_qname_get_part_count(name.get(), &parts, e.out()));
        e.check(duckdb_v2_qname_get_part(name.get(), parts - 1, &part, &length, e.out()));
        std::string key = lowercase(std::string(part, length));
        if (!reg->contains(key)) return;

        const char* function = kScanFunction;
        idx_t function_length = std::strlen(kScanFunction);
        e.check(duckdb_v2_qname_create(&function, &function_length, 1, name.out(), e.out()));
        e.check(duckdb_v2_replacement_scan_set_function_name(info, name.get(), e.out()));
        duckdb_v2_factory_handle factory = nullptr;
        e.check(duckdb_v2_context_get_factory(context, &factory, e.out()));
        V2Value arg;
        e.check(
            duckdb_v2_value_create_varchar(factory, key.data(), key.size(), arg.out(), e.out()));
        e.check(duckdb_v2_replacement_scan_add_argument(info, arg.get(), e.out()));
    });
}

// Readers and query results yield their batches once.
// Tables and data frames can be streamed again for every scan.
bool is_one_shot(nb::handle obj) {
    return nb::hasattr(obj, "read_next_batch") || nb::hasattr(obj, "fetch_chunk");
}

}  // namespace

ArrowRegistry::~ArrowRegistry() {
    if (sources_.empty() || !Py_IsInitialized()) return;
    nb::gil_scoped_acquire gil;
    sources_.clear();
}

// A source that leaves the registry is destroyed after unlocking: its destructor may run Python
// code that drops the GIL, and a scan on another thread takes the lock while it holds the GIL.

void ArrowRegistry::put(const std::string& name, nb::object obj) {
    ArrowSource source;
    if (is_one_shot(obj)) {
        source.stream = obj.attr("__arrow_c_stream__")();
    } else {
        source.object = std::move(obj);
    }
    std::string key = lowercase(name);
    std::lock_guard<std::mutex> lock(mu_);
    std::swap(sources_[key], source);
}

bool ArrowRegistry::remove(const std::string& name) {
    ArrowSource dropped;
    std::string key = lowercase(name);
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sources_.find(key);
    if (it == sources_.end()) return false;
    dropped = std::move(it.value());
    sources_.erase(it);
    return true;
}

void ArrowRegistry::clear() {
    decltype(sources_) dropped;
    std::lock_guard<std::mutex> lock(mu_);
    dropped.swap(sources_);
}

bool ArrowRegistry::contains(const std::string& key) {
    std::lock_guard<std::mutex> lock(mu_);
    return sources_.find(key) != sources_.end();
}

std::optional<ArrowSource> ArrowRegistry::find(const std::string& key, bool consume) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = sources_.find(key);
    if (it == sources_.end()) return std::nullopt;
    ArrowSource found = it.value();
    if (consume && found.stream.is_valid()) it.value().consumed = true;
    return found;
}

namespace {

// Strong references: the function and the replacement scans are catalogued on the database or
// its connections. A cached plan or a PreparedStatement can re-bind them after the Connection
// is gone.
// The registry's destructor takes the GIL itself.
template <typename Setter, typename Handle>
void set_registry(const std::shared_ptr<ArrowRegistry>& reg, Setter setter, Handle handle,
                  V2Error& err, const std::string& failed) {
    v2_set_owned(setter, handle, std::make_unique<RegistryRef>(reg), &plain_delete<RegistryRef>,
                 err, failed);
}

}  // namespace

void install_arrow_scan_function(duckdb_v2_connection_handle connection,
                                 const std::shared_ptr<ArrowRegistry>& reg) {
    const std::string failed = "ducky: failed to register the Arrow scan table function: ";
    V2Error err;
    auto check = [&](DUCKDB_V2_ERROR code) { err.check(code, failed); };
    duckdb_v2_factory_handle factory = nullptr;
    check(duckdb_v2_connection_get_factory(connection, &factory, err.out()));
    V2TableFunction f;
    check(duckdb_v2_table_function_create(factory, f.out(), err.out()));
    set_registry(reg, &duckdb_v2_table_function_set_user_data, f.get(), err, failed);
    check(duckdb_v2_table_function_set_name(f.get(), kScanFunction, std::strlen(kScanFunction),
                                            err.out()));
    duckdb_v2_function_signature_handle sig = nullptr;
    check(duckdb_v2_table_function_get_signature(f.get(), &sig, err.out()));
    V2LogicalType varchar =
        v2_type_from_id(factory, DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR, err, failed);
    check(duckdb_v2_function_signature_add_parameter(sig, "name", 4, varchar.get(), nullptr,
                                                     DUCKDB_V2_FUNCTION_PARAMETER_KIND_STANDARD,
                                                     err.out()));
    check(duckdb_v2_table_function_set_bind_callback(f.get(), &arrow_scan_bind, err.out()));
    // The function binds the call, and a data source holds the callbacks that scan.
    // The function copies the data source, so ours goes with this call.
    V2DataSource source;
    check(duckdb_v2_data_source_create(factory, source.out(), err.out()));
    check(
        duckdb_v2_data_source_set_init_global_callback(source.get(), &arrow_scan_init, err.out()));
    check(duckdb_v2_data_source_set_init_local_callback(source.get(), &arrow_scan_init_local,
                                                        err.out()));
    check(duckdb_v2_data_source_set_exec_callback(source.get(), &arrow_scan_function, err.out()));
    check(duckdb_v2_data_source_set_partition_data_callback(source.get(),
                                                            &arrow_scan_partition_data, err.out()));
    check(duckdb_v2_table_function_set_data_source(f.get(), source.get(), err.out()));
    check(duckdb_v2_table_function_set_projection_pushdown(f.get(), true, err.out()));
    // Asked for when a query reads no column, so count(*) converts none.
    check(duckdb_v2_table_function_add_virtual_column(f.get(), DUCKDB_V2_TABLE_VIRTUAL_COLUMN_EMPTY,
                                                      err.out()));
    DUCKDB_V2_ERROR code;
    {
        // Registration takes the client context lock.
        // Another thread's query may hold it while its Python callback waits for the GIL.
        ScopedGilRelease release;
        code = duckdb_v2_connection_register_table_function(connection, f.get(), err.out());
    }
    check(code);
}

void install_arrow_replacement_scan(duckdb_v2_connection_handle connection,
                                    const std::shared_ptr<ArrowRegistry>& reg) {
    const std::string failed = "ducky: failed to register the Arrow replacement scan: ";
    V2Error err;
    auto check = [&](DUCKDB_V2_ERROR code) { err.check(code, failed); };
    duckdb_v2_factory_handle factory = nullptr;
    check(duckdb_v2_connection_get_factory(connection, &factory, err.out()));
    V2ReplacementScan scan;
    check(duckdb_v2_replacement_scan_create(factory, scan.out(), err.out()));
    set_registry(reg, &duckdb_v2_replacement_scan_set_user_data, scan.get(), err, failed);
    check(duckdb_v2_replacement_scan_set_callback(scan.get(), &arrow_replacement_scan, err.out()));
    DUCKDB_V2_ERROR code;
    {
        ScopedGilRelease release;
        code = duckdb_v2_connection_register_replacement_scan(connection, scan.get(), err.out());
    }
    check(code);
}

}  // namespace ducky
