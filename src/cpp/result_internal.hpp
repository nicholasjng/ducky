#pragma once

#include <vector>

#include "duckdb.h"
#include "result.hpp"

namespace ducky {

// Shared by the files that implement Result.

// 0 unless DuckDB's and Arrow's layouts match, so the bytes copy as they are.
size_t fast_arrow_width(duckdb_type t);

// The unconsumed chunks of a result, retained when the row count is unknown.
struct ChunkList {
    std::vector<duckdb_data_chunk> chunks;
    std::vector<idx_t> sizes;
    idx_t total = 0;

    // Requires `result`'s cursor lock.
    explicit ChunkList(Result& result) {
        while (duckdb_data_chunk ch = result.take_chunk_locked()) {
            idx_t sz = duckdb_data_chunk_get_size(ch);
            chunks.push_back(ch);
            sizes.push_back(sz);
            total += sz;
        }
    }
    ~ChunkList() {
        for (duckdb_data_chunk ch : chunks) duckdb_destroy_data_chunk(&ch);
    }
    ChunkList(const ChunkList&) = delete;
    ChunkList& operator=(const ChunkList&) = delete;

    size_t size() const { return chunks.size(); }
    duckdb_vector vector(size_t i, idx_t col) const {
        return duckdb_data_chunk_get_vector(chunks[i], col);
    }
};

}  // namespace ducky
