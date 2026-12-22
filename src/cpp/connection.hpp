#pragma once

#include <nanobind/nanobind.h>
#include <tsl/robin_map.h>

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>

#include "database.hpp"
#include "duckdb.h"
#include "nb.hpp"
#include "prepared.hpp"
#include "result.hpp"

namespace ducky {

class PendingResult;

class Connection {
   public:
    // `config` is an optional Mapping[str, str].
    Connection(const std::string& database, nb::object config);
    // On a database another connection opened.
    explicit Connection(std::shared_ptr<DuckDBHandle> handle);
    ~Connection();

    // A new connection to this one's database, with its own transaction and statement cache.
    // The caller owns it.
    Connection* cursor();

    Connection(const Connection&) = delete;
    Connection& operator=(const Connection&) = delete;

    Connection& execute(const std::string& query, nb::object parameters, bool streaming);

    // Leaves the retained result in place, unlike execute().
    std::shared_ptr<Result> sql(const std::string& query, nb::object parameters, bool streaming);

    void executemany(const std::string& query, nb::object seq);

    nb::object arrow_collected_stream(const std::string& query, nb::object parameters,
                                      uint64_t rows_per_batch);
    // Unlike the collected stream, the query runs as the stream is read.
    nb::object arrow_streamed_stream(const std::string& query, nb::object parameters,
                                     uint64_t rows_per_batch);

    PendingResult* make_pending(const std::string& query, nb::object parameters, bool streaming);
    // What follows a successful execution: `stmt` returns to the cache, and the sink gets a
    // profile.
    void finish_statement(const std::string& query, std::unique_ptr<V2Prepared> stmt,
                          duckdb_v2_connection_handle connection, bool streaming);

    PreparedStatement* prepare(const std::string& query);

    nb::object fetchone();
    nb::list fetchmany(int64_t size);
    nb::list fetchall();
    nb::object fetchitem();
    nb::object description() const;
    nb::object columns() const;

    std::shared_ptr<Result> current_result();

    duckdb_connection raw_connection() { return open_handle()->connection; }

    // nullptr after close().
    // Callers hold it for the whole call, so a concurrent close() cannot tear the connection down.
    std::shared_ptr<DuckDBHandle> handle() const;
    std::shared_ptr<DuckDBHandle> open_handle() const;

    // Thread-safe, and a no-op without a query in flight.
    void interrupt();

    // `percentage` is -1.0 until DuckDB has an estimate.
    // Thread-safe.
    nb::tuple progress() const;

    nb::object get_profiling_info() const;

    void set_profile_sink(nb::object sink, int64_t sample, const std::string& mode);

    void register_arrow(const std::string& name, nb::object obj);
    // Nothing to do for a name that is not registered.
    void unregister_arrow(const std::string& name);

    void load_extension(const std::string& name);

    void close();
    // Thread-safe.
    bool closed() const;

    int gc_traverse(visitproc visit, void* arg) const;
    void gc_clear();
    bool owns_database_alone() const;

   private:
    std::shared_ptr<Result> run(const std::string& query, nb::object parameters, bool streaming);

    // Prepared-statement LRU keyed by exact query text.
    struct CachedStatement {
        std::string query;
        std::unique_ptr<V2Prepared> stmt;
    };
    // Removes the statement, so no other execution shares it.
    std::unique_ptr<V2Prepared> statement_cache_checkout(const std::string& query);
    void statement_cache_checkin(const std::string& query, std::unique_ptr<V2Prepared> stmt);
    // Must run before the connection closes.
    void statement_cache_clear();
    void statement_cache_retire(const std::string& query, std::unique_ptr<V2Prepared> stmt);

    class StatementLease {
       public:
        StatementLease(Connection& con, duckdb_v2_connection_handle connection,
                       const std::string& query, bool allow_script = false);

        const V2Prepared& get() const { return *stmt_; }
        // Only after the execution succeeded, so a statement that threw is destroyed, not cached.
        void retire();

       private:
        Connection& con_;
        const std::string& query_;
        bool script_ = false;
        std::unique_ptr<V2Prepared> stmt_;
    };
    void maybe_emit_profile(duckdb_v2_connection_handle connection, const std::string& query);

    // Front is most recently used.
    std::list<CachedStatement> statement_lru_;
    tsl::robin_map<std::string, std::list<CachedStatement>::iterator> statement_cache_;

    // Never held across DuckDB calls, so close() cannot wait on a query.
    // Read handle_ only through handle() and open_handle().
    mutable nb::ft_mutex handle_mu_;
    std::shared_ptr<DuckDBHandle> handle_;
    std::shared_ptr<Result> last_result_;
    // The database's plan generation the cached statements were planned at.
    uint64_t statement_cache_generation_ = 0;
    // nb::none() when no sink is installed.
    nb::object profile_sink_;
    int64_t profile_sample_ = 1;
    // Kept for cursor(), which sets it on the connection it opens.
    std::string profile_mode_ = "standard";
    int64_t profile_counter_ = 0;
};

}  // namespace ducky
