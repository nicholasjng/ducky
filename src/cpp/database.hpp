#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "duckdb.h"
#include "ducky.hpp"
#include "v2.hpp"

struct ArrowRegistry;

// What ducky keeps per database, shared by every connection to it.
// DuckDB hands several connect() calls on one file the same instance, and catalogues functions
// and replacement scans on it, so what those borrow cannot belong to one connection.
// It lives in the instance's object cache, where a later connect() finds it.
// Destroying it needs the GIL.
struct DatabaseState {
    DatabaseState() = default;
    DatabaseState(const DatabaseState&) = delete;
    DatabaseState& operator=(const DatabaseState&) = delete;

    // Owns registered functions' callables, which a Connection reports to GC (see gc_traverse).
    // A callable that refers back to its Connection then doesn't keep both alive forever.
    nb::handle keep(nb::object obj) {
        nb::ft_lock_guard lock(py_refs_mu_);
        py_refs_.push_back(std::move(obj));
        return py_refs_.back();
    }

    // For gc_traverse only, since GC holds the GIL or stops all threads.
    const std::vector<nb::object>& py_refs() const { return py_refs_; }

    // Bumped by every Arrow source registration.
    // A plan binds a source's schema, so older statements prepare again (see PreparedStatement).
    std::atomic<uint64_t> arrow_generation{0};
    // The Arrow sources every connection's replacement scan resolves names in. Never null.
    std::shared_ptr<ArrowRegistry> arrow_registry;
    // The table function that scans them is installed by the database's first connection.
    // Take arrow_install_mu with the GIL released, since installing releases it.
    std::mutex arrow_install_mu;
    bool arrow_function_installed = false;
    // Connections not yet closed. The last to close drops the Arrow sources.
    std::atomic<int64_t> open_connections{0};

   private:
    nb::ft_mutex py_refs_mu_;
    std::vector<nb::object> py_refs_;
};

// A handle to an instance, shared by a connection and its cursors.
// v2 creates a connection from an instance handle and gives none back from a connection.
struct InstanceHandle {
    duckdb_v2_instance_handle handle = nullptr;
    InstanceHandle() = default;
    InstanceHandle(const InstanceHandle&) = delete;
    InstanceHandle& operator=(const InstanceHandle&) = delete;
    // Requires no GIL: closing the database destroys functions, whose destructors take it.
    ~InstanceHandle() { duckdb_v2_instance_destroy(&handle); }
};

// `connection` bridges the v2 connection to v1 for the functions v2 lacks.
struct DuckDBHandle {
    std::shared_ptr<InstanceHandle> instance;
    duckdb_v2_connection_handle connection_v2 = nullptr;
    duckdb_connection connection = nullptr;  // borrowed from connection_v2
    // Shared with the object cache entry and the database's other connections.
    std::shared_ptr<DatabaseState> state;

    DuckDBHandle() = default;
    DuckDBHandle(const DuckDBHandle&) = delete;
    DuckDBHandle& operator=(const DuckDBHandle&) = delete;

    ~DuckDBHandle() {
        {
            // Disconnecting waits for the connection's client context, and closing the database
            // destroys registered functions, whose destructors take the GIL.
            release_gil_if_held release;
            connection = nullptr;
            duckdb_v2_connection_destroy(&connection_v2);
            instance.reset();
        }
        // Released after the instance, so the functions that borrowed the callables are gone
        // when this is the database's last connection.
        if (!state) return;
        if (!Py_IsInitialized()) {
            // The state's Python references cannot be dropped any more, so it leaks.
            // NOLINTNEXTLINE(bugprone-unused-return-value)
            (void)new std::shared_ptr<DatabaseState>(std::move(state));
            return;
        }
        nb::gil_scoped_acquire gil;
        state.reset();
    }

    nb::handle keep(nb::object obj) { return state->keep(std::move(obj)); }
};
