#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "arrow_abi.h"
#include "ducky.hpp"
#include "gil.hpp"
#include "result.hpp"
#include "result_internal.hpp"

namespace ducky {

// A Result as an Arrow C stream.

namespace {

// Callbacks run on any thread, with or without the GIL, so they touch the Result only under
// its cursor lock.
struct ArrowStreamState {
    nb::object owner;            // keeps the Result alive
    Result* result;              // borrowed from owner
    V2ArrowExporter exporter;    // owned by the stream, destroyed on release
    bool fast;                   // all columns eligible -> one hand-built batch
    bool done;                   // fast path emits exactly one combined batch
    std::vector<size_t> widths;  // per-column element width (fast path only)
    std::string last_error;
};

// True when the exporter call failed, recording its error.
bool consume_error(ArrowStreamState* state, DUCKDB_V2_ERROR code, const V2Error& err) {
    if (code == DUCKDB_V2_ERROR_NONE) return false;
    state->last_error = err.text();
    return true;
}

struct FastBatch {
    std::vector<void*> allocations;                      // data + validity buffers to free
    std::vector<ArrowArray> children;                    // one struct per column (stable)
    std::vector<ArrowArray*> child_ptrs;                 // root.children points here
    std::vector<std::array<const void*, 2>> child_bufs;  // [validity, data] per column
    const void* root_buf[1] = {nullptr};                 // struct array: one (null) validity buf

    explicit FastBatch(idx_t ncols) : children(ncols), child_ptrs(ncols), child_bufs(ncols) {}
    ~FastBatch() {
        for (void* p : allocations) std::free(p);
    }
    FastBatch(const FastBatch&) = delete;
    FastBatch& operator=(const FastBatch&) = delete;

    void* alloc(size_t bytes) {
        // Grow the owner list before allocating so a vector exception cannot leak p.
        allocations.push_back(nullptr);
        void*& p = allocations.back();
        p = std::malloc(bytes);
        if (!p) throw std::bad_alloc();
        return p;
    }
};

void fast_release_child(ArrowArray* a) { a->release = nullptr; }  // root owns the memory

void fast_release_root(ArrowArray* a) {
    delete static_cast<FastBatch*>(a->private_data);  // ~FastBatch frees the buffers
    a->release = nullptr;
    a->private_data = nullptr;
}

// Allocated lazily, since most columns have no NULLs.
void mark_nulls(FastBatch* b, uint8_t*& validity, size_t valid_bytes, uint64_t* val, idx_t sz,
                size_t row_off) {
    if (!validity) {
        validity = static_cast<uint8_t*>(b->alloc(valid_bytes));
        std::memset(validity, 0xFF, valid_bytes);  // start all-valid
    }
    idx_t r = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    // DuckDB's mask is LSB-first uint64 words, which on little-endian are Arrow bitmap bytes.
    // Every chunk but a short last one starts byte-aligned, so whole bytes copy directly.
    if (row_off % 8 == 0) {
        r = sz / 8 * 8;
        std::memcpy(validity + row_off / 8, val, r / 8);
    }
#endif
    for (; r < sz; ++r) {
        if (!duckdb_validity_row_is_valid(val, r)) {
            size_t bit = row_off + r;
            validity[bit / 8] &= static_cast<uint8_t>(~(1u << (bit % 8)));
        }
    }
}

void finish_fast_batch(std::unique_ptr<FastBatch> b, ArrowArray* out, idx_t total, idx_t ncols,
                       const std::vector<uint8_t*>& validities) {
    for (idx_t c = 0; c < ncols; ++c) {
        b->child_bufs[c][0] = validities[c];
        ArrowArray& child = b->children[c];
        child = {};
        child.length = static_cast<int64_t>(total);
        child.null_count = validities[c] ? -1 : 0;  // -1: importer counts lazily
        child.n_buffers = 2;
        child.buffers = b->child_bufs[c].data();
        child.release = fast_release_child;
        b->child_ptrs[c] = &child;
    }

    *out = {};
    out->length = static_cast<int64_t>(total);
    out->n_buffers = 1;  // struct validity buffer, null = all valid
    out->n_children = static_cast<int64_t>(ncols);
    out->buffers = b->root_buf;
    out->children = b->child_ptrs.data();
    out->release = fast_release_root;
    out->private_data = b.release();
}

int stream_get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
    auto* state = static_cast<ArrowStreamState*>(stream->private_data);
    V2Error err;
    DUCKDB_V2_ERROR code =
        duckdb_v2_arrow_exporter_get_schema(state->exporter.get(), out, err.out());
    return consume_error(state, code, err) ? EIO : 0;
}

void build_fast_batch_known_total(ArrowStreamState* state, ArrowArray* out, idx_t total) {
    Result& result = *state->result;
    idx_t ncols = result.column_names().size();
    size_t valid_bytes = (total + 7) / 8;

    auto b = std::make_unique<FastBatch>(ncols);
    std::vector<uint8_t*> validities(ncols, nullptr);
    for (idx_t c = 0; c < ncols; ++c) {
        b->child_bufs[c] = {nullptr, b->alloc(total * state->widths[c])};
    }

    size_t row_off = 0;
    while (true) {
        BorrowedChunk scratch = result.borrow_chunk_locked();
        if (!scratch.chunk) break;
        idx_t sz = duckdb_data_chunk_get_size(scratch.chunk);
        if (row_off + sz > total) {
            throw DuckyError("ducky: result produced more rows than expected");
        }
        for (idx_t c = 0; c < ncols; ++c) {
            size_t width = state->widths[c];
            duckdb_vector v = duckdb_data_chunk_get_vector(scratch.chunk, c);
            auto* column = static_cast<char*>(const_cast<void*>(b->child_bufs[c][1]));
            std::memcpy(column + row_off * width, duckdb_vector_get_data(v), sz * width);
            if (uint64_t* val = duckdb_vector_get_validity(v)) {
                mark_nulls(b.get(), validities[c], valid_bytes, val, sz, row_off);
            }
        }
        row_off += sz;
    }
    if (row_off != total) {
        throw DuckyError("ducky: result produced fewer rows than expected");
    }

    finish_fast_batch(std::move(b), out, total, ncols, validities);
}

// Requires the cursor lock.
void build_fast_batch(ArrowStreamState* state, ArrowArray* out) {
    // Counted under the cursor lock, so rows pulled since the capsule was created are excluded.
    if (std::optional<idx_t> remaining = state->result->remaining_rows_locked()) {
        if (*remaining == 0) return;  // no rows -> emit no batch (out->release stays nullptr)
        build_fast_batch_known_total(state, out, *remaining);
        return;
    }
    idx_t ncols = state->result->column_names().size();

    ChunkList pulled(*state->result);
    if (pulled.total == 0) return;
    idx_t total = pulled.total;
    size_t valid_bytes = (total + 7) / 8;

    auto b = std::make_unique<FastBatch>(ncols);
    std::vector<uint8_t*> validities(ncols, nullptr);
    for (idx_t c = 0; c < ncols; ++c) {
        size_t width = state->widths[c];
        void* data = b->alloc(total * width);
        b->child_bufs[c] = {nullptr, data};
        size_t row_off = 0;
        for (size_t i = 0; i < pulled.size(); ++i) {
            duckdb_vector v = pulled.vector(i, c);
            std::memcpy(static_cast<char*>(data) + row_off * width, duckdb_vector_get_data(v),
                        pulled.sizes[i] * width);
            if (uint64_t* val = duckdb_vector_get_validity(v)) {
                mark_nulls(b.get(), validities[c], valid_bytes, val, pulled.sizes[i], row_off);
            }
            row_off += pulled.sizes[i];
        }
    }

    finish_fast_batch(std::move(b), out, total, ncols, validities);
}

int stream_get_next(ArrowArrayStream* stream, ArrowArray* out) {
    auto* state = static_cast<ArrowStreamState*>(stream->private_data);
    out->release = nullptr;  // Arrow signals end-of-stream with a released array.
    // Nothing below touches Python objects, so workers running Python callbacks can take the GIL.
    ScopedGilRelease release;
    try {
        std::unique_lock<std::mutex> lock = state->result->lock_cursor();
        if (state->fast) {
            if (state->done) return 0;  // the single combined batch was already emitted
            build_fast_batch(state, out);
            // Set only now: after a failure the next call must fail again.
            state->done = true;
            return 0;
        }
        // The exporter copies the chunk, so it may be borrowed.
        BorrowedChunk chunk = state->result->borrow_chunk_locked();
        if (!chunk.chunk) return 0;  // exhausted
        // Without a batch size, the chunk comes out as one array.
        duckdb_v2_data_chunk_handle input = duckdb_data_chunk_get_v2(chunk.chunk);
        V2Error err;
        DUCKDB_V2_ERROR code = duckdb_v2_arrow_exporter_append(
            state->exporter.get(), &input, /*consume=*/false, /*flush=*/false, err.out());
        if (code == DUCKDB_V2_ERROR_NONE) {
            code = duckdb_v2_arrow_exporter_next_array(state->exporter.get(), out, err.out());
        }
        return consume_error(state, code, err) ? EIO : 0;
    } catch (const std::exception& e) {
        if (out->release) out->release(out);
        state->last_error = e.what();
        return EIO;
    }
}

const char* stream_get_last_error(ArrowArrayStream* stream) {
    auto* state = static_cast<ArrowStreamState*>(stream->private_data);
    return state->last_error.empty() ? nullptr : state->last_error.c_str();
}

void stream_release(ArrowArrayStream* stream) {
    auto* state = static_cast<ArrowStreamState*>(stream->private_data);
    if (state) {
        state->exporter.reset();
        nb::gil_scoped_acquire gil;  // drop the owner reference under the GIL
        delete state;
    }
    stream->private_data = nullptr;
    stream->release = nullptr;
}

void stream_capsule_destructor(PyObject* capsule) {
    auto* stream =
        static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(capsule, "arrow_array_stream"));
    if (stream) {
        if (stream->release) stream->release(stream);
        free(stream);
    }
}

}  // namespace

nb::object Result::arrow_c_stream(nb::object self, bool allow_fast) {
    if (!handle_ || !handle_->connection_v2) {
        throw DuckyError("ducky: Arrow export is unavailable; the connection is closed");
    }
    std::vector<duckdb_v2_logical_type_handle> field_types(column_count_);
    std::vector<const char*> field_names(column_count_);
    std::vector<idx_t> field_lengths(column_count_);
    V2Error err;
    DUCKDB_V2_ERROR code = DUCKDB_V2_ERROR_NONE;
    for (idx_t c = 0; c < column_count_ && code == DUCKDB_V2_ERROR_NONE; ++c) {
        code = duckdb_v2_schema_get_field(schema_v2_.get(), c, &field_names[c], &field_lengths[c],
                                          &field_types[c], err.out());
    }
    V2ArrowExporter exporter;
    if (code == DUCKDB_V2_ERROR_NONE) {
        code = duckdb_v2_connection_create_arrow_exporter(
            handle_->connection_v2, field_types.data(), field_names.data(), field_lengths.data(),
            column_count_, /*batch_size=*/0, exporter.out(), err.out());
    }
    err.check(code, "ducky: Arrow export failed: ");

    // The fast path copies bytes as they are, so every column's layout must match Arrow's.
    std::vector<size_t> widths(column_count_);
    bool fast = allow_fast && column_count_ > 0;
    for (idx_t c = 0; c < column_count_; ++c) {
        widths[c] = fast_arrow_width(types_[c]);
        fast &= widths[c] != 0;
    }

    auto state = std::make_unique<ArrowStreamState>();
    state->owner = self;
    state->result = this;
    state->exporter = std::move(exporter);
    state->fast = fast;
    state->done = false;
    state->widths = std::move(widths);
    auto* stream = static_cast<ArrowArrayStream*>(calloc(1, sizeof(ArrowArrayStream)));
    if (!stream) throw std::bad_alloc();
    stream->get_schema = stream_get_schema;
    stream->get_next = stream_get_next;
    stream->get_last_error = stream_get_last_error;
    stream->release = stream_release;
    stream->private_data = state.release();

    PyObject* capsule = PyCapsule_New(stream, "arrow_array_stream", stream_capsule_destructor);
    if (!capsule) {
        stream_release(stream);
        free(stream);
        throw nb::python_error();
    }
    return nb::steal(capsule);
}

}  // namespace ducky
