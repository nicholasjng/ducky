#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "arrow_scan.hpp"
#include "duckdb.h"
#include "ducky.hpp"
#include "gil.hpp"
#include "v2.hpp"

namespace ducky {

class DatabaseState;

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
class DatabaseState : public std::enable_shared_from_this<DatabaseState> {
   public:
    DatabaseState() : arrow_registry_(std::make_shared<ArrowRegistry>()) {}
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
    int gc_traverse(visitproc visit, void* arg) const {
        for (const nb::object& obj : py_refs_) Py_VISIT(obj.ptr());
        return arrow_registry_->visit_unlocked([&](PyObject* obj) {
            Py_VISIT(obj);
            return 0;
        });
    }

    // Every registration of a function or an Arrow source invalidates the plans made before it.
    // A plan binds a function's callbacks and a source's schema, and DuckDB keeps a plan whose
    // function was replaced. Older statements therefore prepare again (see PreparedStatement).
    void invalidate_plans() { plan_generation_++; }
    uint64_t plan_generation() const { return plan_generation_.load(); }

    // The Arrow sources every connection's replacement scan resolves names in.
    const std::shared_ptr<ArrowRegistry>& arrow_registry() const { return arrow_registry_; }

    // Installs the table function that scans the sources, through the database's first
    // connection. It is catalogued in that connection's transaction, so `connection` must have
    // none open, whose rollback would take the function away again.
    void ensure_arrow_scan_function(duckdb_v2_connection_handle connection) {
        // Waits with the GIL released, since installing releases it.
        auto lock = lock_releasing_gil(arrow_install_mu_);
        if (arrow_function_installed_) return;
        install_arrow_scan_function(connection, arrow_registry_);
        arrow_function_installed_ = true;
    }

    void connection_opened() { open_connections_++; }
    // True for the database's last open connection, which drops the Arrow sources.
    bool connection_closed() { return --open_connections_ == 0; }

   private:
    nb::ft_mutex py_refs_mu_;
    std::vector<nb::object> py_refs_;
    std::atomic<uint64_t> plan_generation_{0};
    std::shared_ptr<ArrowRegistry> arrow_registry_;  // never null
    std::mutex arrow_install_mu_;
    bool arrow_function_installed_ = false;
    std::atomic<int64_t> open_connections_{0};
};

// Without an interpreter the reference cannot be dropped, and the state leaks it.
inline void Kept::drop() {
    if (!ptr_) return;
    PyObject* ptr = std::exchange(ptr_, nullptr);
    if (!Py_IsInitialized()) return;
    if (std::shared_ptr<DatabaseState> state = state_.lock()) state->drop(ptr);
}

// `instance` is shared by a connection and its cursors: v2 creates a connection from an
// instance handle and gives none back from a connection.
// `connection` bridges the v2 connection to v1 for the functions v2 lacks.
struct DuckDBHandle : std::enable_shared_from_this<DuckDBHandle> {
    std::shared_ptr<V2Instance> instance;
    duckdb_v2_connection_handle connection_v2 = nullptr;
    duckdb_connection connection = nullptr;  // borrowed from connection_v2
    // Shared with the object cache entry and the database's other connections.
    std::shared_ptr<DatabaseState> state;
    // Queries being run to their result, which close() interrupts.
    // A streaming result that is being read is not one of them: it outlives close().
    std::atomic<int64_t> running{0};

    // A single Python wrapper owns the handle for the connection and all its results.
    // Extra native owners (chunks, active queries, prepared plans) keep it rooted.
    // The second state reference is DuckDB's object cache.
    int gc_traverse(visitproc visit, void* arg) const {
        if (weak_from_this().use_count() != 1 || state.use_count() != 2) return 0;
        return state->gc_traverse(visit, arg);
    }

    DuckDBHandle() = default;
    DuckDBHandle(const DuckDBHandle&) = delete;
    DuckDBHandle& operator=(const DuckDBHandle&) = delete;

    ~DuckDBHandle() {
        {
            // Disconnecting waits for the connection's client context, and closing the database
            // destroys registered functions, whose destructors take the GIL.
            ScopedGilRelease release;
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

}  // namespace ducky
