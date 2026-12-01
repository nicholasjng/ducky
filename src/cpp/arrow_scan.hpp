#pragma once

#include <nanobind/nanobind.h>
#include <tsl/robin_map.h>

#include <memory>
#include <mutex>
#include <string>

#include "duckdb.h"
#include "v2.hpp"

namespace nb = nanobind;

class Connection;

struct ArrowSource {
    // Reusable sources (tables, data frames) are re-streamed for every scan.
    nb::object object;
    // One-shot sources (readers, query results) yield their batches once.
    // The capsule is therefore taken at registration, and `consumed` lets a second scan raise.
    nb::object stream;
    bool consumed = false;
};

// A database's Arrow sources for replacement scans, shared by its connections.
struct ArrowRegistry {
    ArrowRegistry() = default;
    ArrowRegistry(const ArrowRegistry&) = delete;
    ArrowRegistry& operator=(const ArrowRegistry&) = delete;
    // DuckDB may drop the last reference from a thread without the GIL.
    ~ArrowRegistry();

    std::mutex mu;
    // Keyed by the lowercased name: DuckDB resolves table names case-insensitively.
    tsl::robin_map<std::string, ArrowSource> sources;
};

// The table function that scans a source, catalogued on the database: once per database.
// `connection` must have no transaction open, whose rollback would remove the function.
void install_arrow_scan_function(duckdb_v2_connection_handle connection,
                                 const std::shared_ptr<ArrowRegistry>& registry);
// The scan that resolves a source's name to that function. v2 scopes it to a connection, and
// can register one for the whole instance only before any query binds, so every connection
// gets its own.
void install_arrow_replacement_scan(duckdb_v2_connection_handle connection,
                                    const std::shared_ptr<ArrowRegistry>& registry);

// Requires the GIL.
void register_arrow_source(ArrowRegistry& registry, const std::string& name, nb::object obj);
// False when no source has the name.
// Requires the GIL.
bool unregister_arrow_source(ArrowRegistry& registry, const std::string& name);
