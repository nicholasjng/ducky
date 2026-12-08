#include "batch.hpp"

#include <nanobind/stl/string.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "arrow_abi.h"
#include "arrow_util.hpp"
#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "pyarrow.hpp"

namespace ducky {

// Batch functions: a table function over a table argument, FROM f((SELECT ...)).
// DuckDB runs it as an operator, which receives the table chunk by chunk.
// The callable maps each chunk, as a RecordBatch, to any number of rows of the declared columns.

namespace {

struct BatchFunctionContext {
    Kept callable;  // owned by the database's state, until this context goes
    std::vector<std::string> col_names;
    V2LogicalTypes col_types;
    std::vector<const char*> col_name_ptrs;  // views into col_names
    std::vector<idx_t> col_name_lengths;
};

// The table argument's columns, which only a call's bind knows.
struct BatchFunctionBind {
    std::shared_ptr<BatchFunctionContext> ctx;
    std::vector<std::string> names;
    V2LogicalTypes types;
    std::vector<const char*> name_ptrs;
    std::vector<idx_t> name_lengths;
};

// A worker's converters and the rows of its last result that are still to be emitted.
// Destroying it needs the GIL.
struct BatchFunctionLocal {
    V2ArrowExporter in;     // the input chunk, to Arrow
    V2ArrowImporter out;    // the result, from Arrow, a vector of rows at a time
    V2DataChunk next;       // the result's next chunk, if it has one
    nb::object out_schema;  // pa.Schema of the declared columns, under the query's settings
};

void batch_bind(duckdb_v2_function_bind_info_handle info,
                duckdb_v2_table_function_bind_info_handle result, duckdb_v2_context_handle,
                duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* user_data = nullptr;
        e.check(duckdb_v2_function_bind_get_user_data(info, &user_data, e.out()));
        const std::shared_ptr<BatchFunctionContext>& ctx =
            *static_cast<std::shared_ptr<BatchFunctionContext>*>(user_data);
        for (size_t i = 0; i < ctx->col_names.size(); ++i) {
            e.check(duckdb_v2_table_function_bind_add_result_column(
                result, ctx->col_names[i].data(), ctx->col_names[i].size(), ctx->col_types[i],
                e.out()));
        }
        auto bind = std::make_unique<BatchFunctionBind>();
        bind->ctx = ctx;
        idx_t n = 0;
        e.check(duckdb_v2_table_function_bind_get_input_column_count(result, &n, e.out()));
        bind->names.reserve(n);
        for (idx_t i = 0; i < n; ++i) {
            const char* name = nullptr;
            idx_t length = 0;
            e.check(duckdb_v2_table_function_bind_get_input_column_name(result, i, &name, &length,
                                                                        e.out()));
            bind->names.emplace_back(name, length);
            V2LogicalType type;
            e.check(duckdb_v2_table_function_bind_get_input_column_type(result, i, type.out(),
                                                                        e.out()));
            bind->types.push_back(std::move(type));
        }
        for (const std::string& name : bind->names) {
            bind->name_ptrs.push_back(name.data());
            bind->name_lengths.push_back(name.size());
        }
        v2_set_owned(&duckdb_v2_function_bind_set_bind_data, info, std::move(bind), e);
    });
}

void batch_init_local(duckdb_v2_operator_init_local_info_handle info,
                      duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    report(err, [&] {
        V2Error e;
        void* bind_data = nullptr;
        e.check(duckdb_v2_operator_init_local_get_bind_data(info, &bind_data, e.out()));
        auto* bind = static_cast<BatchFunctionBind*>(bind_data);
        BatchFunctionContext* ctx = bind->ctx.get();
        auto local = std::make_unique<BatchFunctionLocal>();
        e.check(duckdb_v2_arrow_exporter_create(context, bind->types.data(), bind->name_ptrs.data(),
                                                bind->name_lengths.data(), bind->types.size(), 0,
                                                local->in.out(), e.out()),
                "ducky: failed to build the Arrow schema of a batch function's input: ");
        const std::string failed =
            "ducky: failed to build the Arrow schema of a batch function's columns: ";
        V2ArrowExporter columns;
        e.check(duckdb_v2_arrow_exporter_create(
                    context, ctx->col_types.data(), ctx->col_name_ptrs.data(),
                    ctx->col_name_lengths.data(), ctx->col_types.size(), 0, columns.out(), e.out()),
                failed);
        ArrowSchema schema{};
        e.check(duckdb_v2_arrow_exporter_get_schema(columns.get(), &schema, e.out()), failed);
        SchemaRelease schema_guard{&schema};
        // A result of any length comes back out a vector of rows at a time.
        e.check(duckdb_v2_arrow_importer_create(context, &schema, duckdb_vector_size(),
                                                local->out.out(), e.out()),
                failed);
        v2_set_owned(&duckdb_v2_operator_init_local_set_local_state, info, std::move(local), e);
    });
}

// Needs the GIL.
void batch_ensure_out_schema(BatchFunctionLocal* local, BatchFunctionContext* ctx,
                             duckdb_v2_context_handle context) {
    if (local->out_schema.is_valid()) return;
    const std::string failed =
        "ducky: failed to build the Arrow schema of a batch function's columns: ";
    V2Error e;
    V2ArrowExporter columns;
    e.check(duckdb_v2_arrow_exporter_create(context, ctx->col_types.data(),
                                            ctx->col_name_ptrs.data(), ctx->col_name_lengths.data(),
                                            ctx->col_types.size(), 0, columns.out(), e.out()),
            failed);
    ArrowSchema target{};
    e.check(duckdb_v2_arrow_exporter_get_schema(columns.get(), &target, e.out()), failed);
    SchemaRelease guard{&target};
    local->out_schema = pyarrow_api().schema_import(reinterpret_cast<uintptr_t>(&target));
    target.release = nullptr;  // pyarrow took ownership
}

// The callable's result as RecordBatches of the declared schema: none without rows.
// A chunked result is combined, so the importer mostly gets one array. pyarrow still returns
// several for a string or binary column whose data passes what 32-bit offsets address.
// Needs the GIL.
nb::object batch_result_batches(nb::object result, nb::handle schema) {
    nb::module_ pa = nb::module_::import_("pyarrow");
    nb::object table;
    if (nb::isinstance(result, pa.attr("Table"))) {
        table = std::move(result);
    } else if (nb::isinstance(result, pa.attr("RecordBatch"))) {
        nb::list batches;
        batches.append(result);
        table = pa.attr("Table").attr("from_batches")(batches);
    } else {
        // A dict of arrays, a data frame, or anything else pa.table() takes.
        table = pa.attr("table")(result);
    }
    if (!nb::cast<bool>(table.attr("schema").attr("equals")(schema))) {
        // By name, so a result may order its columns freely, and pyarrow rejects a missing one.
        table = table.attr("select")(schema.attr("names")).attr("cast")(schema);
    }
    return table.attr("combine_chunks")().attr("to_batches")();
}

void batch_emit(duckdb_v2_operator_execute_info_handle info, BatchFunctionLocal* local,
                idx_t n_cols) {
    V2Error e;
    const std::string failed = "ducky: failed to convert a batch function's result: ";
    if (!local->next) {
        e.check(duckdb_v2_arrow_importer_next_chunk(local->out.get(), local->next.out(), e.out()),
                failed);
        if (!local->next) return;  // no rows: the next input chunk, please
    }
    V2DataChunk chunk = std::move(local->next);
    duckdb_v2_data_chunk_handle output = nullptr;
    e.check(duckdb_v2_operator_execute_get_output_chunk(info, &output, e.out()));
    for (idx_t c = 0; c < n_cols; ++c) {
        duckdb_v2_vector_handle out = nullptr, in = nullptr;
        e.check(duckdb_v2_data_chunk_get_vector(output, c, &out, e.out()));
        e.check(duckdb_v2_data_chunk_get_vector(chunk.get(), c, &in, e.out()));
        // Sharing a buffer shares its size, which the engine reads off the first vector.
        e.check(duckdb_v2_vector_reference(out, in, e.out()));
    }
    // Looking ahead tells whether this input chunk has more output.
    e.check(duckdb_v2_arrow_importer_next_chunk(local->out.get(), local->next.out(), e.out()),
            failed);
    if (local->next) {
        e.check(duckdb_v2_operator_execute_set_result(
            info, DUCKDB_V2_OPERATOR_RESULT_HAVE_MORE_OUTPUT, e.out()));
    }
}

void batch_execute(duckdb_v2_operator_execute_info_handle info, duckdb_v2_context_handle context,
                   duckdb_v2_error_info_handle* err) {
    report_udf_error(err, "ducky batch function error: ", [&] {
        V2Error e;
        void* bind_data = nullptr;
        void* local_state = nullptr;
        e.check(duckdb_v2_operator_execute_get_bind_data(info, &bind_data, e.out()));
        e.check(duckdb_v2_operator_execute_get_local_state(info, &local_state, e.out()));
        BatchFunctionContext* ctx = (static_cast<BatchFunctionBind*>(bind_data))->ctx.get();
        auto* local = static_cast<BatchFunctionLocal*>(local_state);
        idx_t n_cols = ctx->col_types.size();
        // The rest of the last result goes out before the callable sees this chunk again.
        if (local->next) return batch_emit(info, local, n_cols);

        duckdb_v2_data_chunk_handle input = nullptr;
        e.check(duckdb_v2_operator_execute_get_input_chunk(info, &input, e.out()));
        const std::string failed_in = "ducky: failed to convert chunk to Arrow array: ";
        e.check(duckdb_v2_arrow_exporter_append(local->in.get(), &input, /*consume=*/false,
                                                /*flush=*/true, e.out()),
                failed_in);
        ArrowPair in;
        e.check(duckdb_v2_arrow_exporter_get_schema(local->in.get(), &in.schema, e.out()),
                failed_in);
        e.check(duckdb_v2_arrow_exporter_next_array(local->in.get(), &in.array, e.out()),
                failed_in);
        if (!in.array.release) return;  // an empty input chunk

        {
            nb::gil_scoped_acquire gil;
            // pyarrow takes ownership and clears the release callbacks on success.
            nb::object rb = pyarrow_api().import_from_c(reinterpret_cast<uintptr_t>(&in.array),
                                                        reinterpret_cast<uintptr_t>(&in.schema));
            nb::object result = ctx->callable(rb);
            if (result.is_none()) return;  // no rows for this chunk
            batch_ensure_out_schema(local, ctx, context);
            const std::string failed_out = "ducky: failed to convert a batch function's result: ";
            for (nb::handle batch : batch_result_batches(std::move(result), local->out_schema)) {
                ArrowPair out;
                batch.attr("_export_to_c")(reinterpret_cast<uintptr_t>(&out.array),
                                           reinterpret_cast<uintptr_t>(&out.schema));
                // Consumed: full vectors of the batch are imported zero-copy.
                // Flushed, so the rows short of a vector end this result instead of waiting.
                e.check(duckdb_v2_arrow_importer_append(local->out.get(), &out.array,
                                                        /*consume=*/true, /*flush=*/true, e.out()),
                        failed_out);
            }
        }
        batch_emit(info, local, n_cols);
    });
}

}  // namespace

void create_batch_function(Connection& con, const std::string& name, nb::callable fn,
                           nb::object columns) {
    if (name.empty()) throw DuckyError("ducky: batch function name must not be empty");
    if (!nb::isinstance<nb::dict>(columns) || nb::len(columns) == 0) {
        throw DuckyError("ducky: batch function '" + name +
                         "': columns must be a non-empty dict of name to type");
    }
    std::shared_ptr<DuckDBHandle> handle = con.open_handle();
    const std::string failed = "ducky: failed to register batch function '" + name + "': ";
    V2Error err;
    auto check = [&](DUCKDB_V2_ERROR code) { err.check(code, failed); };
    duckdb_v2_factory_handle factory = nullptr;
    check(duckdb_v2_connection_get_factory(handle->connection_v2, &factory, err.out()));

    auto ctx = std::make_shared<BatchFunctionContext>();
    for (auto [key, value] : nb::borrow<nb::dict>(columns)) {
        ctx->col_names.push_back(nb::cast<std::string>(key));
        ctx->col_types.push_back(v2_parse_type(factory, nb::cast<std::string>(value)));
    }
    for (const std::string& n : ctx->col_names) {
        ctx->col_name_ptrs.push_back(n.data());
        ctx->col_name_lengths.push_back(n.size());
    }

    V2TableFunction f;
    check(duckdb_v2_table_function_create(factory, f.out(), err.out()));
    check(duckdb_v2_table_function_set_name(f.get(), name.data(), name.size(), err.out()));
    check(duckdb_v2_table_function_set_bind_callback(f.get(), &batch_bind, err.out()));

    V2Operator op;
    check(duckdb_v2_operator_create(factory, op.out(), err.out()));
    check(duckdb_v2_operator_set_init_local_callback(op.get(), &batch_init_local, err.out()));
    check(duckdb_v2_operator_set_execute_callback(op.get(), &batch_execute, err.out()));
    // The table is the function's only positional argument, which registration adds.
    check(duckdb_v2_table_function_set_operator(f.get(), op.get(),
                                                DUCKDB_V2_TABLE_OPERATOR_INPUT_TABLE, err.out()));

    // Kept only now, so a registration that failed above leaves nothing behind.
    ctx->callable = handle->keep(std::move(fn));
    // The function's user data is a reference to the context, which a bound call shares:
    // an operator's callbacks get the operator's user data, not the function's, and reach the
    // bind data instead. The last reference drops the callable.
    v2_set_owned(&duckdb_v2_table_function_set_user_data, f.get(),
                 std::make_unique<std::shared_ptr<BatchFunctionContext>>(ctx), err, failed);

    DUCKDB_V2_ERROR code;
    {
        // Registration takes the client context lock.
        // Another thread's query may hold it while its Python callback waits for the GIL.
        ScopedGilRelease release;
        code =
            duckdb_v2_connection_register_table_function(handle->connection_v2, f.get(), err.out());
    }
    check(code);
    handle->state->invalidate_plans();
}

}  // namespace ducky
