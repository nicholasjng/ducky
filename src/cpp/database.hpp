#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "duckdb.h"
#include "ducky.hpp"
#include "gil.hpp"
#include "v2.hpp"

struct ArrowRegistry;

struct DatabaseState;

// A Python object the database's state owns for one registered function.
// The function's context holds it, so the object goes when DuckDB destroys the function:
// at once for one that is replaced, or with the database.
// Destroying it needs the GIL.
class Kept {
   public:
    Kept() = default;
    Kept(std::weak_ptr<DatabaseState> state, PyObject* ptr) : state_(std::move(state)), ptr_(ptr) {}
    Kept(const Kept&) = delete;
    Kept& operator=(const Kept&) = delete;
    Kept(Kept&& other) noexcept : state_(std::move(other.state_)), ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }
    Kept& operator=(Kept&& other) noexcept {
        if (this != &other) {
            drop();
            state_ = std::move(other.state_);
            ptr_ = std::exchange(other.ptr_, nullptr);
        }
        return *this;
    }
    ~Kept() { drop(); }

    // Borrowed from the state.
    nb::handle get() const { return nb::handle(ptr_); }
    explicit operator bool() const { return ptr_ != nullptr; }
    template <typename... Args>
    nb::object operator()(Args&&... args) const {
        return nb::handle(ptr_)(std::forward<Args>(args)...);
    }

   private:
    inline void drop();

    std::weak_ptr<DatabaseState> state_;
    PyObject* ptr_ = nullptr;
};

// What ducky keeps per database, shared by every connection to it.
// DuckDB hands several connect() calls on one file the same instance, and catalogues functions
// and replacement scans on it, so what those borrow cannot belong to one connection.
// It lives in the instance's object cache, where a later connect() finds it.
// Destroying it needs the GIL.
struct DatabaseState : std::enable_shared_from_this<DatabaseState> {
    DatabaseState() = default;
    DatabaseState(const DatabaseState&) = delete;
    DatabaseState& operator=(const DatabaseState&) = delete;

    // Owns registered functions' callables, which a Connection reports to GC (see gc_traverse).
    // A callable that refers back to its Connection then doesn't keep both alive forever.
    Kept keep(nb::object obj) {
        nb::ft_lock_guard lock(py_refs_mu_);
        py_refs_.push_back(std::move(obj));
        return Kept(weak_from_this(), py_refs_.back().ptr());
    }

    // Requires the GIL.
    void drop(PyObject* ptr) {
        nb::object dropped;  // destroyed after unlocking, since its destructor may run Python code
        nb::ft_lock_guard lock(py_refs_mu_);
        for (auto it = py_refs_.rbegin(); it != py_refs_.rend(); ++it) {
            if (it->ptr() != ptr) continue;
            dropped = std::move(*it);
            *it = std::move(py_refs_.back());
            py_refs_.pop_back();
            return;
        }
    }

    // For gc_traverse only, since GC holds the GIL or stops all threads.
    const std::vector<nb::object>& py_refs() const { return py_refs_; }

    // Bumped by every registration of a function or an Arrow source.
    // A plan binds a function's callbacks and a source's schema, and DuckDB keeps a plan whose
    // function was replaced. Older statements therefore prepare again (see PreparedStatement).
    std::atomic<uint64_t> plan_generation{0};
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

// Without an interpreter the reference cannot be dropped, and the state leaks it.
inline void Kept::drop() {
    if (!ptr_) return;
    PyObject* ptr = std::exchange(ptr_, nullptr);
    if (!Py_IsInitialized()) return;
    if (std::shared_ptr<DatabaseState> state = state_.lock()) state->drop(ptr);
}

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
    // Queries being run to their result, which close() interrupts.
    // A streaming result that is being read is not one of them: it outlives close().
    std::atomic<int64_t> running{0};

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

    Kept keep(nb::object obj) { return state->keep(std::move(obj)); }
};

// Marks a query as running on its connection, from its start to its result.
class RunningQuery {
   public:
    explicit RunningQuery(DuckDBHandle& handle) : handle_(&handle) { handle_->running++; }
    ~RunningQuery() { handle_->running--; }
    RunningQuery(const RunningQuery&) = delete;
    RunningQuery& operator=(const RunningQuery&) = delete;

   private:
    DuckDBHandle* handle_;
};
