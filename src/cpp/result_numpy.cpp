#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "chunk.hpp"
#include "ducky.hpp"
#include "result.hpp"
#include "result_internal.hpp"
#include "types.hpp"

namespace ducky {

// A Result's columns as NumPy arrays.

namespace {

struct NumpyColumnPlan {
    size_t elem_size;  // bytes per row
    nb::dlpack::dtype dtype;
    nb::object struct_view;  // non-null → reinterpret via .view()
    duckdb_type type;        // an ARRAY's leaf type
    ArrayLayout array;       // dims empty unless the column is an ARRAY
};

NumpyColumnPlan plan_column(duckdb_type tid, duckdb_logical_type logical, const std::string& name) {
    if (const TypeSpec* spec = typespec_for(tid)) {
        return NumpyColumnPlan{spec->size, spec->dtype(), nb::object(), tid, {}};
    }
    const StructDtypes& sd = struct_dtypes();
    switch (tid) {
        case DUCKDB_TYPE_HUGEINT:
            return NumpyColumnPlan{
                sizeof(duckdb_hugeint), nb::dtype<uint8_t>(), sd.hugeint, tid, {}};
        case DUCKDB_TYPE_UHUGEINT:
            return NumpyColumnPlan{
                sizeof(duckdb_uhugeint), nb::dtype<uint8_t>(), sd.uhugeint, tid, {}};
        case DUCKDB_TYPE_INTERVAL:
            return NumpyColumnPlan{
                sizeof(duckdb_interval), nb::dtype<uint8_t>(), sd.interval, tid, {}};
        case DUCKDB_TYPE_DECIMAL: {
            duckdb_type internal = duckdb_decimal_internal_type(logical);
            if (internal == DUCKDB_TYPE_HUGEINT) {
                return NumpyColumnPlan{
                    sizeof(duckdb_hugeint), nb::dtype<uint8_t>(), sd.hugeint, tid, {}};
            }
            const TypeSpec* spec = typespec_for(internal);  // always primitive here
            return NumpyColumnPlan{spec->size, spec->dtype(), nb::object(), tid, {}};
        }
        case DUCKDB_TYPE_ENUM: {  // the dictionary codes
            const TypeSpec* spec = typespec_for(duckdb_enum_internal_type(logical));
            return NumpyColumnPlan{spec->size, spec->dtype(), nb::object(), tid, {}};
        }
        case DUCKDB_TYPE_ARRAY:
            if (std::optional<ArrayLayout> array = array_layout(logical)) {
                const TypeSpec* leaf = array->leaf;
                return NumpyColumnPlan{leaf->size * array->values_per_row, leaf->dtype(),
                                       nb::object(), leaf->type, std::move(*array)};
            }
            throw DuckyError(std::string("ducky: to_numpy: column '") + name +
                             "' is an ARRAY of a type with no flat ndarray representation; "
                             "use .arrow() for it");
        default:
            throw DuckyError(std::string("ducky: to_numpy: column '") + name + "' has type " +
                             duckdb_type_name(tid) +
                             " (no flat ndarray representation; "
                             "use .arrow() for VARCHAR, LIST, STRUCT, MAP, ...)");
    }
}

// DuckDB stores 64 validity bits per word. Sparse NULLs in wide tensors
// otherwise force a scalar check for every element, even in all-valid runs.
idx_t next_null(uint64_t* validity, idx_t row, idx_t count) {
    while (row < count) {
        if (validity[row / 64] == std::numeric_limits<uint64_t>::max()) {
            row += 64 - row % 64;
        } else if (!duckdb_validity_row_is_valid(validity, row)) {
            return row;
        } else {
            ++row;
        }
    }
    return count;
}

// NULLs become NaN in FLOAT and DOUBLE columns.
// Other dtypes have no missing value, so NULLs raise rather than surface the slot's stale bytes.
// Each NULL covers `span` values of `dst`.
void fill_numpy_nulls(char* dst, uint64_t* validity, idx_t count, size_t span,
                      const NumpyColumnPlan& plan, const std::string& name) {
    if (!validity) return;
    for (idx_t r = next_null(validity, 0, count); r < count;
         r = next_null(validity, r + 1, count)) {
        if (plan.type == DUCKDB_TYPE_DOUBLE) {
            std::fill_n(reinterpret_cast<double*>(dst) + r * span, span,
                        std::numeric_limits<double>::quiet_NaN());
        } else if (plan.type == DUCKDB_TYPE_FLOAT) {
            std::fill_n(reinterpret_cast<float*>(dst) + r * span, span,
                        std::numeric_limits<float>::quiet_NaN());
        } else {
            throw DuckyError(std::string("ducky: to_numpy: column '") + name + "' (" +
                             duckdb_type_name(plan.type) +
                             ") contains NULLs, which its NumPy dtype cannot represent; use "
                             "iter_batches(with_validity=True), .arrow(), or COALESCE in SQL");
        }
    }
}

// A NULL ARRAY, or a NULL inside one, is filled like a NULL value over every value it covers.
void copy_numpy_values(char* dst, duckdb_vector v, idx_t count, const NumpyColumnPlan& plan,
                       const std::string& name) {
    const std::vector<size_t>& dims = plan.array.dims;
    std::memcpy(dst, duckdb_vector_get_data(array_leaf(v, plan.array)), count * plan.elem_size);
    idx_t entries = count;
    size_t span = plan.array.values_per_row;
    for (size_t level = 0;; ++level) {
        fill_numpy_nulls(dst, duckdb_vector_get_validity(v), entries, span, plan, name);
        if (level == dims.size()) break;
        entries *= dims[level];
        span /= dims[level];
        v = duckdb_array_vector_get_child(v);
    }
}

// True if any of `count` rows is NULL, or, in an ARRAY, any value in them.
bool has_nulls(duckdb_vector v, idx_t count, const ArrayLayout& array) {
    idx_t entries = count;
    for (size_t level = 0;; ++level) {
        if (uint64_t* validity = duckdb_vector_get_validity(v)) {
            if (next_null(validity, 0, entries) < entries) return true;
        }
        if (level == array.dims.size()) return false;
        entries *= array.dims[level];
        v = duckdb_array_vector_get_child(v);
    }
}

nb::object wrap_numpy(const NumpyColumnPlan& p, char* buf, idx_t total, nb::object owner) {
    if (p.struct_view) {
        // nanobind cannot describe structured dtypes, so NumPy reinterprets a flat uint8 buffer.
        size_t byte_shape[1] = {total * p.elem_size};
        nb::ndarray<nb::numpy> raw(buf, 1, byte_shape, owner, nullptr, p.dtype);
        return nb::cast(raw).attr("view")(p.struct_view);
    }
    std::vector<size_t> shape{static_cast<size_t>(total)};
    shape.insert(shape.end(), p.array.dims.begin(), p.array.dims.end());
    return nb::cast(
        nb::ndarray<nb::numpy>(buf, shape.size(), shape.data(), owner, nullptr, p.dtype));
}

// The capsule frees the bytes when the last ndarray referencing it goes away.
nb::capsule numpy_buffer(size_t bytes, char*& buf) {
    void* p = bytes ? std::malloc(bytes) : nullptr;
    if (bytes && !p) throw std::bad_alloc();
    buf = static_cast<char*>(p);
    return nb::capsule(p, [](void* q) noexcept { std::free(q); });
}

}  // namespace

nb::list Result::categories(nb::object key) const {
    idx_t i = schema_->resolve(key);
    return enum_categories(column_types_[i], schema_->names[i]);
}

nb::object Result::fetch_numpy_chunk(bool fill_nulls) {
    require_distinct_names();
    // Validated before pulling, so an unsupported type doesn't consume (and lose) a chunk.
    std::vector<NumpyColumnPlan> plans;
    plans.reserve(column_count_);
    for (idx_t i = 0; i < column_count_; ++i) {
        plans.push_back(plan_column(types_[i], column_types_[i], schema_->names[i]));
    }
    duckdb_data_chunk chunk;
    {
        auto lock = lock_cursor();
        chunk = take_chunk_locked();
    }
    if (!chunk) return nb::none();
    // Column views keep their owning Chunk alive.
    nb::object chunk_obj = nb::cast(new Chunk(chunk, schema_, handle_->shared_from_this()),
                                    nb::rv_policy::take_ownership);
    Chunk& c = nb::cast<Chunk&>(chunk_obj);
    nb::dict out;
    const std::vector<std::string>& names = schema_->names;
    idx_t size = c.size();
    for (idx_t i = 0; i < static_cast<idx_t>(names.size()); ++i) {
        duckdb_vector v = duckdb_data_chunk_get_vector(chunk, i);
        if (fill_nulls && has_nulls(v, size, plans[i].array)) {
            char* buf;
            nb::capsule owner = numpy_buffer(size * plans[i].elem_size, buf);
            copy_numpy_values(buf, v, size, plans[i], names[i]);
            out[names[i].c_str()] = wrap_numpy(plans[i], buf, size, owner);
        } else {
            out[names[i].c_str()] = c.column_at(i, chunk_obj);
        }
    }
    return out;
}

void Result::require_distinct_names() const {
    if (schema_->name_to_idx.size() == schema_->names.size()) return;
    throw DuckyError(
        "ducky: NumPy output is keyed by column name, but the result has duplicate names; "
        "alias the columns");
}

namespace {

// A fold's row count is unknown until the drain ends, so its buffers grow geometrically.
struct GrowBuffer {
    char* data = nullptr;
    size_t size = 0, capacity = 0;

    GrowBuffer() = default;
    GrowBuffer(const GrowBuffer&) = delete;
    GrowBuffer& operator=(const GrowBuffer&) = delete;
    GrowBuffer(GrowBuffer&& other) noexcept
        : data(other.data), size(other.size), capacity(other.capacity) {
        other.data = nullptr;
        other.size = other.capacity = 0;
    }
    ~GrowBuffer() { std::free(data); }

    char* extend(size_t bytes) {
        if (size + bytes > capacity) {
            size_t grown =
                std::max({size + bytes, capacity + capacity / 2, static_cast<size_t>(1) << 16});
            void* moved = std::realloc(data, grown);
            if (!moved) throw std::bad_alloc();
            data = static_cast<char*>(moved);
            capacity = grown;
        }
        char* out = data + size;
        size += bytes;
        return out;
    }
    // Trimmed first: geometric growth leaves up to a third of the buffer unused.
    nb::capsule release(char*& out) {
        if (size > 0 && size < capacity) {
            if (void* trimmed = std::realloc(data, size)) data = static_cast<char*>(trimmed);
        }
        // A capsule cannot hold a null pointer.
        if (!data) data = static_cast<char*>(std::malloc(1));
        if (!data) throw std::bad_alloc();
        out = data;
        data = nullptr;
        size = capacity = 0;
        return nb::capsule(out, [](void* p) noexcept { std::free(p); });
    }
};

// Copies each of `rows` values of `src` to its fold's buffer, as column `j` of `width`.
// A `Size` fixed at compile time lets the compiler turn each copy into a load and a store.
// `Size` 0 copies `size` bytes instead.
// The arrays come as pointers: a store through `char*` may alias a vector's own fields, which
// would make the loop load each vector's data pointer again for every row.
template <size_t Size>
void route_rows(const char* src, char* const* dst, const int32_t* fold_of, const uint32_t* position,
                idx_t rows, size_t width, size_t j, size_t size = Size) {
    for (idx_t r = 0; r < rows; ++r) {
        int32_t k = fold_of[r];
        if (k < 0) continue;
        size_t slot = static_cast<size_t>(position[r]) * width + j;
        std::memcpy(dst[k] + slot * size, src + r * size, Size ? Size : size);
    }
}

struct FoldOutput {
    std::string name;
    std::vector<idx_t> columns;
    bool matrix = false;  // adds a trailing axis, also for a single column
};

}  // namespace

nb::object Result::to_numpy_folds(const std::string& bucket, std::vector<int64_t> bounds,
                                  nb::object groups) {
    require_distinct_names();
    if (bounds.size() < 2) throw DuckyError("ducky: to_numpy_folds needs two bounds or more");
    if (!std::is_sorted(bounds.begin(), bounds.end())) {
        throw DuckyError("ducky: to_numpy_folds bounds must be nondecreasing");
    }
    auto index_of = [&](const std::string& name) {
        auto it = schema_->name_to_idx.find(name);
        if (it == schema_->name_to_idx.end()) {
            throw DuckyError("ducky: to_numpy_folds: unknown column '" + name + "'");
        }
        return static_cast<idx_t>(it->second);
    };
    idx_t bucket_column = index_of(bucket);
    const auto key_type = types_[bucket_column];
    switch (key_type) {
        case DUCKDB_TYPE_TINYINT:
        case DUCKDB_TYPE_SMALLINT:
        case DUCKDB_TYPE_INTEGER:
        case DUCKDB_TYPE_BIGINT:
        case DUCKDB_TYPE_UTINYINT:
        case DUCKDB_TYPE_USMALLINT:
        case DUCKDB_TYPE_UINTEGER:
        case DUCKDB_TYPE_UBIGINT:
            break;
        default:
            throw DuckyError("ducky: to_numpy_folds: column '" + bucket +
                             "' must be an integer of up to 64 bits");
    }
    std::vector<NumpyColumnPlan> plans(column_count_);
    for (idx_t c = 0; c < column_count_; ++c) {
        if (c != bucket_column) {
            plans[c] = plan_column(types_[c], column_types_[c], schema_->names[c]);
        }
    }

    std::vector<bool> grouped(column_count_, false);
    grouped[bucket_column] = true;
    std::vector<FoldOutput> matrices;
    if (!groups.is_none()) {
        if (!nb::isinstance<nb::dict>(groups)) throw nb::type_error("groups must be a dict");
        for (auto [name, members] : nb::borrow<nb::dict>(groups)) {
            FoldOutput output;
            output.name = nb::cast<std::string>(name);
            output.matrix = true;
            for (nb::handle member : members) {
                idx_t c = index_of(nb::cast<std::string>(member));
                if (grouped[c]) {
                    throw DuckyError("ducky: to_numpy_folds: column '" + schema_->names[c] +
                                     "' is used twice");
                }
                grouped[c] = true;
                const NumpyColumnPlan& plan = plans[c];
                const NumpyColumnPlan& head =
                    output.columns.empty() ? plan : plans[output.columns[0]];
                if (!plan.array.dims.empty() || plan.struct_view || plan.elem_size > 8 ||
                    plan.type != head.type) {
                    throw DuckyError("ducky: to_numpy_folds: matrix '" + output.name +
                                     "' needs scalar columns of one type; '" + schema_->names[c] +
                                     "' is " + duckdb_type_name(plan.type));
                }
                output.columns.push_back(c);
            }
            if (output.columns.empty()) {
                throw DuckyError("ducky: to_numpy_folds: matrix '" + output.name +
                                 "' has no columns");
            }
            matrices.push_back(std::move(output));
        }
    }
    std::vector<FoldOutput> outputs;
    for (idx_t c = 0; c < column_count_; ++c) {
        if (!grouped[c]) outputs.push_back(FoldOutput{schema_->names[c], {c}, false});
    }
    for (FoldOutput& matrix : matrices) {
        auto it = schema_->name_to_idx.find(matrix.name);
        if (it != schema_->name_to_idx.end() && !grouped[it->second]) {
            throw DuckyError("ducky: matrix '" + matrix.name + "' would overwrite a column");
        }
        outputs.push_back(std::move(matrix));
    }

    size_t folds = bounds.size() - 1;
    std::vector<std::vector<GrowBuffer>> buffers(folds);
    for (auto& fold : buffers) fold.resize(outputs.size());
    std::vector<idx_t> totals(folds, 0), counts(folds, 0);
    std::vector<char*> dst(folds, nullptr);
    std::vector<size_t> touched;
    std::vector<int32_t> fold_of;
    std::vector<uint32_t> position;
    std::vector<char> scratch;

    auto lock = lock_cursor();
    try {
        // The copies touch no Python object, so other Python threads run meanwhile.
        // The cursor lock keeps other consumers of this result out.
        nb::gil_scoped_release release;
        // One pass: each row is copied once, straight into the array of its fold.
        while (true) {
            BorrowedChunk chunk = borrow_chunk_locked();
            if (!chunk.chunk) break;
            idx_t rows = duckdb_data_chunk_get_size(chunk.chunk);
            if (rows == 0) continue;
            duckdb_vector key_vector = duckdb_data_chunk_get_vector(chunk.chunk, bucket_column);
            const void* data = duckdb_vector_get_data(key_vector);
            uint64_t* key_validity = duckdb_vector_get_validity(key_vector);
            fold_of.assign(rows, -1);
            position.assign(rows, 0);
            touched.clear();
            int32_t whole = -1;
            auto route = [&](auto sample) {
                using T = decltype(sample);
                auto keys = static_cast<const T*>(data);
                for (idx_t r = 0; r < rows; ++r) {
                    if (key_validity && !duckdb_validity_row_is_valid(key_validity, r)) continue;
                    // UBIGINT values above INT64_MAX are outside every signed range.
                    if constexpr (std::is_same_v<T, uint64_t>) {
                        if (keys[r] > INT64_MAX) continue;
                    }
                    int64_t key = static_cast<int64_t>(keys[r]);
                    if (key < bounds.front() || key >= bounds.back()) continue;
                    auto hi = std::upper_bound(bounds.begin() + 1, bounds.end(), key);
                    size_t k = static_cast<size_t>(hi - bounds.begin() - 1);
                    if (counts[k] == 0) touched.push_back(k);
                    fold_of[r] = static_cast<int32_t>(k);
                    position[r] = static_cast<uint32_t>(counts[k]++);
                    if (counts[k] == rows) whole = fold_of[r];
                }
            };
            switch (key_type) {
                case DUCKDB_TYPE_TINYINT:
                    route(int8_t{});
                    break;
                case DUCKDB_TYPE_SMALLINT:
                    route(int16_t{});
                    break;
                case DUCKDB_TYPE_INTEGER:
                    route(int32_t{});
                    break;
                case DUCKDB_TYPE_BIGINT:
                    route(int64_t{});
                    break;
                case DUCKDB_TYPE_UTINYINT:
                    route(uint8_t{});
                    break;
                case DUCKDB_TYPE_USMALLINT:
                    route(uint16_t{});
                    break;
                case DUCKDB_TYPE_UINTEGER:
                    route(uint32_t{});
                    break;
                case DUCKDB_TYPE_UBIGINT:
                    route(uint64_t{});
                    break;
                default:
                    break;
            }
            if (touched.empty()) continue;
            for (size_t o = 0; o < outputs.size(); ++o) {
                const FoldOutput& output = outputs[o];
                size_t width = output.columns.size();
                size_t size = plans[output.columns[0]].elem_size;
                for (size_t k : touched) {
                    dst[k] = buffers[k][o].extend(static_cast<size_t>(counts[k]) * size * width);
                }
                for (size_t j = 0; j < width; ++j) {
                    idx_t c = output.columns[j];
                    duckdb_vector v = duckdb_data_chunk_get_vector(chunk.chunk, c);
                    if (width == 1 && whole >= 0) {
                        copy_numpy_values(dst[whole], v, rows, plans[c], schema_->names[c]);
                        continue;
                    }
                    // NULL filling works on contiguous rows, so the rows are routed from a copy.
                    scratch.resize(static_cast<size_t>(rows) * size);
                    copy_numpy_values(scratch.data(), v, rows, plans[c], schema_->names[c]);
                    switch (size) {
                        case 1:
                            route_rows<1>(scratch.data(), dst.data(), fold_of.data(),
                                          position.data(), rows, width, j);
                            break;
                        case 2:
                            route_rows<2>(scratch.data(), dst.data(), fold_of.data(),
                                          position.data(), rows, width, j);
                            break;
                        case 4:
                            route_rows<4>(scratch.data(), dst.data(), fold_of.data(),
                                          position.data(), rows, width, j);
                            break;
                        case 8:
                            route_rows<8>(scratch.data(), dst.data(), fold_of.data(),
                                          position.data(), rows, width, j);
                            break;
                        default:
                            // Wide rows (ARRAY, HUGEINT) are never stacked, so width is 1 here.
                            route_rows<0>(scratch.data(), dst.data(), fold_of.data(),
                                          position.data(), rows, width, j, size);
                    }
                }
            }
            for (size_t k : touched) {
                totals[k] += counts[k];
                counts[k] = 0;
            }
        }
    } catch (const DuckyError& e) {
        // The failed drain consumed rows, so later fetches must raise, not return the rest.
        if (error_.empty()) error_ = e.what();
        throw;
    }

    nb::list out;
    for (size_t k = 0; k < folds; ++k) {
        nb::dict fold;
        for (size_t o = 0; o < outputs.size(); ++o) {
            const FoldOutput& output = outputs[o];
            const NumpyColumnPlan& plan = plans[output.columns[0]];
            char* data = nullptr;
            nb::capsule owner = buffers[k][o].release(data);
            if (output.matrix) {
                size_t shape[2] = {static_cast<size_t>(totals[k]), output.columns.size()};
                fold[nb::str(output.name.data(), output.name.size())] =
                    nb::cast(nb::ndarray<nb::numpy>(data, 2, shape, owner, nullptr, plan.dtype));
            } else {
                fold[nb::str(output.name.data(), output.name.size())] =
                    wrap_numpy(plan, data, totals[k], owner);
            }
        }
        out.append(std::move(fold));
    }
    return out;
}

nb::object Result::to_numpy(nb::object columns) {
    require_distinct_names();
    // Validated before scanning, so a bad column name or type consumes no rows.
    std::vector<bool> selected(column_count_, true);
    if (!columns.is_none()) {
        if (nb::isinstance<nb::str>(columns)) {
            throw nb::type_error("ducky: to_numpy: columns must be a list of names, not a str");
        }
        std::fill(selected.begin(), selected.end(), false);
        for (nb::handle item : columns) {
            std::string name = nb::cast<std::string>(item);
            auto it = schema_->name_to_idx.find(name);
            if (it == schema_->name_to_idx.end()) {
                throw DuckyError("ducky: to_numpy: unknown column '" + name + "'");
            }
            selected[it->second] = true;
        }
    }

    std::vector<NumpyColumnPlan> plans(column_count_);
    for (idx_t c = 0; c < column_count_; ++c) {
        if (!selected[c]) continue;
        plans[c] = plan_column(types_[c], column_types_[c], schema_->names[c]);
    }

    auto lock = lock_cursor();
    // A failed drain consumed rows, so later fetches must raise, not return the rest.
    struct MarkFailed {
        std::string& error;
        int unwinding = std::uncaught_exceptions();
        ~MarkFailed() {
            if (std::uncaught_exceptions() > unwinding && error.empty()) {
                error = "ducky: result was partially consumed by a failed to_numpy()";
            }
        }
    } mark_failed{error_};

    // A known row count lets each chunk copy straight into the final buffers.
    if (std::optional<idx_t> remaining = remaining_rows_locked()) {
        idx_t total = *remaining;
        std::vector<char*> bufs(column_count_, nullptr);
        std::vector<nb::object> owners(column_count_);
        for (idx_t c = 0; c < column_count_; ++c) {
            if (!selected[c]) continue;
            // The owners vector frees the buffers on a throw below.
            owners[c] = numpy_buffer(total * plans[c].elem_size, bufs[c]);
        }

        if (total > 0 && column_count_ > 0) {
            // The copies touch no Python object, so other Python threads run meanwhile.
            // The cursor lock keeps other consumers of this result out.
            nb::gil_scoped_release release;
            idx_t offset = 0;
            while (true) {
                BorrowedChunk scratch = borrow_chunk_locked();
                if (!scratch.chunk) break;
                idx_t sz = duckdb_data_chunk_get_size(scratch.chunk);
                if (offset + sz > total) {
                    throw DuckyError("ducky: to_numpy: result produced more rows than expected");
                }
                for (idx_t c = 0; c < column_count_; ++c) {
                    if (!selected[c]) continue;
                    copy_numpy_values(bufs[c] + offset * plans[c].elem_size,
                                      duckdb_data_chunk_get_vector(scratch.chunk, c), sz, plans[c],
                                      schema_->names[c]);
                }
                offset += sz;
            }
            if (offset != total) {
                throw DuckyError("ducky: to_numpy: result produced fewer rows than expected");
            }
        }

        nb::dict out;
        for (idx_t c = 0; c < column_count_; ++c) {
            if (!selected[c]) continue;
            out[schema_->names[c].c_str()] = wrap_numpy(plans[c], bufs[c], total, owners[c]);
        }
        return out;
    }

    // The total is unknown until the stream ends, so the chunks are retained to size the buffers.
    ChunkList pulled(*this);
    idx_t total = pulled.total;

    std::vector<char*> bufs(column_count_, nullptr);
    std::vector<nb::object> owners(column_count_);
    for (idx_t c = 0; c < column_count_; ++c) {
        if (selected[c]) owners[c] = numpy_buffer(total * plans[c].elem_size, bufs[c]);
    }
    {
        nb::gil_scoped_release release;
        for (idx_t c = 0; c < column_count_; ++c) {
            if (!selected[c]) continue;
            const NumpyColumnPlan& p = plans[c];
            size_t offset = 0;
            for (size_t i = 0; i < pulled.size(); ++i) {
                copy_numpy_values(bufs[c] + offset, pulled.vector(i, c), pulled.sizes[i], p,
                                  schema_->names[c]);
                offset += pulled.sizes[i] * p.elem_size;
            }
        }
    }
    nb::dict out;
    for (idx_t c = 0; c < column_count_; ++c) {
        if (!selected[c]) continue;
        out[schema_->names[c].c_str()] = wrap_numpy(plans[c], bufs[c], total, owners[c]);
    }
    return out;
}

}  // namespace ducky
