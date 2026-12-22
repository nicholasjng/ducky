#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

#include "database.hpp"
#include "prepared.hpp"
#include "result.hpp"

namespace ducky {

// The state of an async query after a tick.
// The values are C API v1's pending states, which ducky._aio was written against.
enum class PendingState : int { READY = 0, NOT_READY = 1, ERROR = 2, NO_TASKS = 3 };

class Connection;

// The next statement may depend on objects created by the current one.
struct PendingScript {
    StatementIterator statements;
    V2SqlStatement next;
    nb::object parameters;
};

// Steppable, so ducky._aio can interleave a query with the event loop.
class PendingResult {
   public:
    // `connection` must outlive it: the statement returns to its cache.
    PendingResult(Connection& connection, std::shared_ptr<DuckDBHandle> handle, std::string query,
                  std::unique_ptr<V2Prepared> stmt, std::unique_ptr<Execution> execution,
                  bool streaming, std::unique_ptr<PendingScript> script = nullptr);
    ~PendingResult();

    PendingResult(const PendingResult&) = delete;
    PendingResult& operator=(const PendingResult&) = delete;

    // Releases the GIL, since workers may run Python callbacks.
    PendingState execute_task();
    // Waits while DuckDB's workers own the remaining tasks, rather than backing off with sleeps.
    PendingState execute_tasks(double budget);
    std::string error();
    // Runs the query to READY first, so it is safe to call early.
    std::shared_ptr<Result> materialize();
    void drain();

   private:
    // Requires mu_ and no GIL.
    PendingState run_locked(std::chrono::steady_clock::time_point deadline);

    void advance_script();
    std::atomic<bool> cancelled_{false};
    std::mutex mu_;
    std::string error_;
    Connection& connection_;
    // Destroyed last, after the execution and then its statement.
    std::shared_ptr<DuckDBHandle> handle_;
    // Until the query has its result or is cancelled, so close() interrupts it.
    std::unique_ptr<RunningQuery> running_;
    std::string query_;
    bool streaming_;
    std::unique_ptr<PendingScript> script_;
    std::unique_ptr<V2Prepared> stmt_;
    std::unique_ptr<Execution> execution_;
};

}  // namespace ducky
