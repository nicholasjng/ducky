#include "pending.hpp"

#include <utility>

#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

PendingResult::PendingResult(Connection& connection, std::shared_ptr<DuckDBHandle> handle,
                             std::string query, std::unique_ptr<V2Prepared> stmt,
                             std::unique_ptr<Execution> execution, bool streaming)
    : connection_(connection),
      handle_(std::move(handle)),
      running_(std::make_unique<RunningQuery>(*handle_)),
      query_(std::move(query)),
      streaming_(streaming),
      stmt_(std::move(stmt)),
      execution_(std::move(execution)) {}

PendingResult::~PendingResult() {
    // Cancel an abandoned coroutine.
    // Ending the query waits for workers, which may need the GIL for Python callbacks.
    if (execution_ && !execution_->settled()) {
        ScopedGilRelease release;
        cancel_locked();
    }
}

void PendingResult::cancel_locked() {
    if (!execution_) return;
    duckdb_v2_connection_interrupt(handle_->connection_v2, nullptr);
    execution_.reset();
    running_.reset();
}

PendingState PendingResult::run_locked(std::chrono::steady_clock::time_point deadline) {
    if (!execution_) throw DuckyError("ducky: pending result already consumed");
    if (!error_.empty()) return PendingState::ERROR;
    try {
        return execution_->run(deadline) ? PendingState::READY : PendingState::NOT_READY;
    } catch (const DuckyError& e) {
        error_ = e.what();
        return PendingState::ERROR;
    }
}

PendingState PendingResult::execute_tasks(double budget) {
    auto span = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(budget > 0 ? budget : 0));
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mu_);
    return run_locked(std::chrono::steady_clock::now() + span);
}

PendingState PendingResult::execute_task() {
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mu_);
    // A deadline that has passed runs exactly one step.
    return run_locked(std::chrono::steady_clock::time_point::min());
}

std::string PendingResult::error() {
    std::lock_guard<std::mutex> lock(mu_);
    return error_;
}

std::shared_ptr<Result> PendingResult::materialize() {
    std::unique_ptr<Execution> execution;
    {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mu_);
        PendingState state;
        do {
            state = run_locked(std::chrono::steady_clock::time_point::max());
        } while (state == PendingState::NOT_READY);
        if (state == PendingState::ERROR) throw DuckyError(error_);
        execution = std::move(execution_);
        running_.reset();
    }
    {
        // As a query run by execute(): the statement returns to the cache, and the sink sees a
        // profile. Both are the Connection's, whose other methods hold its critical section.
        nb::ft_object_guard guard(nb::find(connection_));
        connection_.finish_statement(query_, std::move(stmt_), handle_->connection_v2, streaming_);
    }
    return std::make_shared<Result>(*execution, handle_);
}

void PendingResult::drain() {
    // Interrupt before waiting for an in-flight tick.
    duckdb_v2_connection_interrupt(handle_->connection_v2, nullptr);
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mu_);
    cancel_locked();
}

}  // namespace ducky
