#pragma once

#include <nanobind/nanobind.h>
#include <tsl/robin_map.h>

#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "duckdb.h"
#include "nb.hpp"
#include "v2.hpp"

namespace ducky {

struct ArrowSource {
    // Reusable sources (tables, data frames) are re-streamed for every scan.
    nb::object object;
    // One-shot sources (readers, query results) yield their batches once.
    // The capsule is therefore taken at registration, and `consumed` lets a second scan raise.
    nb::object stream;
    bool consumed = false;
};

// A database's Arrow sources for replacement scans, shared by its connections.
// A source's key is its lowercased name: DuckDB resolves table names case-insensitively.
class ArrowRegistry {
   public:
    ArrowRegistry() = default;
    ArrowRegistry(const ArrowRegistry&) = delete;
    ArrowRegistry& operator=(const ArrowRegistry&) = delete;
    // DuckDB may drop the last reference from a thread without the GIL.
    ~ArrowRegistry();

    // Registers `obj` as `name`, in place of a source of that name.
    // Requires the GIL.
    void put(const std::string& name, nb::object obj);
    // False when no source has the name.
    // Requires the GIL.
    bool remove(const std::string& name);
    // Requires the GIL.
    void clear();

    // Touches no Python object, so it needs no GIL.
    bool contains(const std::string& key);
    // A copy of the source, as it was before the call.
    // `consume` marks a one-shot source as read.
    // Requires the GIL.
    std::optional<ArrowSource> find(const std::string& key, bool consume = false);

    // Calls `visit` with each Python object held, until one returns nonzero.
    // For tp_traverse only: GC holds the GIL or stops all threads, so taking the lock could
    // deadlock.
    template <typename Visit>
    int visit_unlocked(Visit&& visit) const {
        for (const auto& [key, source] : sources_) {
            if (int result = visit(source.object.ptr())) return result;
            if (int result = visit(source.stream.ptr())) return result;
        }
        return 0;
    }

   private:
    std::mutex mu_;
    tsl::robin_map<std::string, ArrowSource> sources_;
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

}  // namespace ducky
