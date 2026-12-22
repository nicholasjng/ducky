#include "pending.hpp"

#include <utility>

#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

PendingResult::PendingResult(Connection& connection, std::shared_ptr<DuckDBHandle> handle,
                             std::string query, std::unique_ptr<V2Prepared> stmt,
                             std::unique_ptr<Execution> execution, bool streaming,
                             std::unique_ptr<PendingScript> script)
    : active_{nb::find(connection), std::move(handle), std::move(script), std::move(stmt),
              std::move(execution)},
      connection_(connection),
      running_(std::make_unique<RunningQuery>(*active_.handle)),
      query_(std::move(query)),
      streaming_(streaming) {}

PendingResult::~PendingResult() {
    if (active_.execution) {
        ScopedGilRelease release;
        active_.execution.reset();
    }
}

void PendingResult::advance_script() {
    // A close between statements has no active query to interrupt.
    if (connection_.closed()) throw DuckyError("ducky: connection is closed");
    auto con = active_.handle->connection_v2;
    auto current = std::move(active_.script->next);
    active_.script->next = active_.script->statements.next();
    if (cancelled_.load()) throw DuckyError(kInterrupted);
    if (active_.script->next) {
        active_.execution = std::make_unique<Execution>(start_statement(con, current.get()),
                                                        /*streaming=*/false, /*discard=*/true);
    } else {
        active_.stmt = std::make_unique<V2Prepared>(con, std::move(current));
        if (cancelled_.load()) throw DuckyError(kInterrupted);
        nb::gil_scoped_acquire gil;
        active_.execution = std::make_unique<Execution>(
            execute_prepared(con, *active_.stmt, active_.script->parameters), streaming_);
    }
}

PendingState PendingResult::run_locked(std::chrono::steady_clock::time_point deadline) {
    if (!active_.execution) throw DuckyError("ducky: pending result already consumed");
    if (!error_.empty()) return PendingState::ERROR;
    try {
        if (!active_.execution->run(deadline, &cancelled_)) return PendingState::NOT_READY;
        if (!active_.script || !active_.script->next) return PendingState::READY;
        advance_script();
        return PendingState::NOT_READY;
    } catch (const DuckyError& e) {
        error_ = e.what();
        return PendingState::ERROR;
    } catch (...) {
        // Python parameter conversion can raise after the prefix has finished.
        // Never expose that discarded result if a caller retries materialize().
        error_ = "ducky: pending execution failed";
        throw;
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
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mu_);
    return error_;
}

std::shared_ptr<Result> PendingResult::materialize() {
    Resources done;
    {
        nb::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mu_);
        PendingState state;
        do {
            state = run_locked(std::chrono::steady_clock::time_point::max());
        } while (state == PendingState::NOT_READY);
        if (state == PendingState::ERROR) throw DuckyError(error_);
        done = std::move(active_);
        running_.reset();
    }
    {
        // As a query run by execute(): the statement returns to the cache, and the sink sees a
        // profile. Both are the Connection's, whose other methods hold its critical section.
        nb::ft_object_guard guard(done.owner);
        connection_.finish_statement(query_, done.script ? nullptr : std::move(done.stmt),
                                     done.handle->connection_v2, streaming_);
    }
    return std::make_shared<Result>(*done.execution, done.handle);
}

void PendingResult::drain() {
    // Only the result belongs to us. A connection interrupt could hit the next query.
    // Ask an in-flight tick to yield, then let result destruction abort this statement.
    cancelled_.store(true);
    Resources cancelled;
    nb::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(mu_);
    active_.execution.reset();
    running_.reset();
    cancelled = std::move(active_);
}

}  // namespace ducky
