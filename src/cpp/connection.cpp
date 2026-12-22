#include "connection.hpp"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string_view>

#include "arrow_scan.hpp"
#include "arrow_util.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "parameters.hpp"
#include "pending.hpp"
#include "prepared.hpp"
#include "profile.hpp"
#include "types.hpp"

namespace ducky {

namespace {

void arrow_stream_capsule_destructor(PyObject* capsule) {
    auto* stream =
        static_cast<ArrowArrayStream*>(PyCapsule_GetPointer(capsule, "arrow_array_stream"));
    if (stream) {
        if (stream->release) stream->release(stream);
        free(stream);
    }
}

// The result stays open to report the schema, and the handle keeps its connection alive.
struct CollectedArrow {
    std::shared_ptr<DuckDBHandle> handle;
    V2ArrowResult result;
    std::vector<ArrowArray> arrays;
    size_t next = 0;
    std::string error;

    // The arrays go before the result they came from.
    ~CollectedArrow() { release_arrays(arrays, next); }

    static void release_arrays(std::vector<ArrowArray>& arrays, size_t from = 0) {
        for (size_t i = from; i < arrays.size(); i++) {
            if (arrays[i].release) arrays[i].release(&arrays[i]);
        }
    }

    static CollectedArrow& of(ArrowArrayStream* stream) {
        return *static_cast<CollectedArrow*>(stream->private_data);
    }
    static int get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
        CollectedArrow& self = of(stream);
        V2Error err;
        if (duckdb_v2_arrow_result_get_schema(self.result.get(), out, err.out()) !=
            DUCKDB_V2_ERROR_NONE) {
            self.error = err.text();
            return EIO;
        }
        return 0;
    }
    static int get_next(ArrowArrayStream* stream, ArrowArray* out) {
        CollectedArrow& self = of(stream);
        if (self.next == self.arrays.size()) {
            out->release = nullptr;
            return 0;
        }
        *out = self.arrays[self.next];
        self.arrays[self.next++].release = nullptr;
        return 0;
    }
    static const char* get_last_error(ArrowArrayStream* stream) {
        CollectedArrow& self = of(stream);
        return self.error.empty() ? nullptr : self.error.c_str();
    }
    static void release(ArrowArrayStream* stream) {
        delete &of(stream);
        stream->release = nullptr;
    }
};

// An Arrow result read as it runs: each batch is assembled by the engine when it is asked for.
// The result holds its connection until it ends, fails or is released.
struct StreamedArrow {
    std::shared_ptr<DuckDBHandle> handle;
    V2ArrowResult result;
    // The reader may be shared between threads, and a fetch runs with the GIL released.
    std::mutex mu;
    // Sticky, as is the end: a result that ended is gone.
    std::string error;

    // Frees the connection for the next query.
    // Workers the query still has may need the GIL to wind down, so it is released.
    void end(std::string message = "") {
        error = std::move(message);
        ScopedGilRelease release;
        result.reset();
    }

    static StreamedArrow& of(ArrowArrayStream* stream) {
        return *static_cast<StreamedArrow*>(stream->private_data);
    }
    // May run statements, for a query that expands into several.
    static int get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
        StreamedArrow& self = of(stream);
        ScopedGilRelease release;
        std::lock_guard<std::mutex> lock(self.mu);
        if (!self.result) {
            if (self.error.empty()) self.error = "ducky: the Arrow reader was already read";
            return EIO;
        }
        V2Error err;
        if (duckdb_v2_arrow_result_get_schema(self.result.get(), out, err.out()) !=
            DUCKDB_V2_ERROR_NONE) {
            self.error = err.text();
            return EIO;
        }
        return 0;
    }
    // Runs the query as far as the next batch, on this thread and DuckDB's workers.
    static int get_next(ArrowArrayStream* stream, ArrowArray* out) {
        StreamedArrow& self = of(stream);
        out->release = nullptr;  // Arrow signals end-of-stream with a released array.
        ScopedGilRelease release;
        std::lock_guard<std::mutex> lock(self.mu);
        if (!self.result) return self.error.empty() ? 0 : EIO;
        V2Error err;
        DUCKDB_V2_ERROR code =
            duckdb_v2_arrow_result_fetch_array(self.result.get(), out, err.out());
        if (code != DUCKDB_V2_ERROR_NONE) {
            if (out->release) out->release(out);
            out->release = nullptr;
            self.end(code == DUCKDB_V2_ERROR_RUNTIME_INTERRUPT ? kInterrupted : err.text());
            return EIO;
        }
        if (!out->release) self.end();
        return 0;
    }
    static const char* get_last_error(ArrowArrayStream* stream) {
        StreamedArrow& self = of(stream);
        return self.error.empty() ? nullptr : self.error.c_str();
    }
    static void release(ArrowArrayStream* stream) {
        StreamedArrow* self = &of(stream);
        self->end();
        delete self;
        stream->release = nullptr;
    }
};

// Resurfaces every 10 ms so a Python signal can interrupt the query.
std::vector<ArrowArray> collect_arrow(duckdb_v2_connection_handle con,
                                      duckdb_v2_arrow_result_handle result) {
    std::vector<ArrowArray> arrays;
    try {
        V2Error err;
        for (;;) {
            DUCKDB_V2_ERROR code;
            DUCKDB_V2_RESULT_STEP_STATUS status;
            {
                nb::gil_scoped_release release;
                auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
                do {
                    ArrowArray array{};
                    code = duckdb_v2_arrow_result_step(result, &array, &status, err.out());
                    if (code != DUCKDB_V2_ERROR_NONE) break;
                    if (status == DUCKDB_V2_RESULT_STEP_STATUS_CHUNK) {
                        arrays.push_back(array);
                    } else if (status == DUCKDB_V2_RESULT_STEP_STATUS_WAITING) {
                        // Bounded, and woken when a task completes.
                        duckdb_v2_arrow_result_wait(result, nullptr);
                    } else {
                        break;
                    }
                } while (std::chrono::steady_clock::now() < deadline);
            }
            err.check(code);
            if (status == DUCKDB_V2_RESULT_STEP_STATUS_FINISHED) return arrays;
            if (status == DUCKDB_V2_RESULT_STEP_STATUS_CANCELLED) {
                throw DuckyError(kInterrupted);
            }
            if (PyErr_CheckSignals() != 0) {
                // Typically KeyboardInterrupt.
                // It stays set while the query winds down without the GIL, which workers may need.
                nb::gil_scoped_release release;
                duckdb_v2_connection_interrupt(con, nullptr);
                for (;;) {
                    ArrowArray array{};
                    if (duckdb_v2_arrow_result_step(result, &array, &status, nullptr) !=
                            DUCKDB_V2_ERROR_NONE ||
                        status == DUCKDB_V2_RESULT_STEP_STATUS_FINISHED ||
                        status == DUCKDB_V2_RESULT_STEP_STATUS_CANCELLED) {
                        break;
                    }
                    if (array.release) array.release(&array);
                    duckdb_v2_arrow_result_wait(result, nullptr);
                }
                throw nb::python_error();
            }
        }
    } catch (...) {
        CollectedArrow::release_arrays(arrays);
        throw;
    }
}

// The object cache's reference to a database's state.
// The cache drops it when the instance goes, on whichever thread that happens.
void state_ref_destroy(void* ptr) {
    auto* ref = static_cast<std::shared_ptr<DatabaseState>*>(ptr);
    if (!ref || !Py_IsInitialized()) return;  // the state's Python references leak with it
    nb::gil_scoped_acquire gil;
    delete ref;
}

void state_ref_create(void*, duckdb_v2_opaque* data, idx_t* size_bytes,
                      duckdb_v2_error_info_handle*) {
    auto state = std::make_shared<DatabaseState>();
    *data = duckdb_v2_opaque{new std::shared_ptr<DatabaseState>(std::move(state)),
                             &state_ref_destroy, nullptr};
    *size_bytes = 0;  // pinned: the functions on the instance borrow from it
}

// The state of the instance's database, made by the first connection to it.
std::shared_ptr<DatabaseState> database_state(duckdb_v2_instance_handle instance) {
    static constexpr std::string_view kType = "ducky.database", kKey = "state";
    V2Error err;
    duckdb_v2_object_cache_handle cache = nullptr;
    err.check(duckdb_v2_instance_get_object_cache(instance, &cache, err.out()));
    V2ObjectCacheEntry entry;
    err.check(duckdb_v2_object_cache_get_or_create(cache, kType.data(), kType.size(), kKey.data(),
                                                   kKey.size(), &state_ref_create, nullptr,
                                                   entry.out(), err.out()));
    void* data = nullptr;
    err.check(duckdb_v2_object_cache_entry_get_data(entry.get(), &data, err.out()));
    return *static_cast<std::shared_ptr<DatabaseState>*>(data);
}

// Bypasses run() so internal statements don't reach the profile sink.
void exec_no_result(duckdb_v2_connection_handle con, const std::string& sql) {
    run_statement(con, sql, "ducky: " + sql + " failed: ");
}

constexpr size_t kStatementCacheCapacity = 128;

// Cache queries whose plans remain valid across repeated use.
bool caches_statement(DUCKDB_V2_STATEMENT_TYPE type) {
    switch (type) {
        case DUCKDB_V2_STATEMENT_TYPE_SELECT:
        case DUCKDB_V2_STATEMENT_TYPE_INSERT:
        case DUCKDB_V2_STATEMENT_TYPE_UPDATE:
        case DUCKDB_V2_STATEMENT_TYPE_DELETE:
        case DUCKDB_V2_STATEMENT_TYPE_MERGE_INTO:
        case DUCKDB_V2_STATEMENT_TYPE_EXPLAIN:
        case DUCKDB_V2_STATEMENT_TYPE_COPY:
        case DUCKDB_V2_STATEMENT_TYPE_ANALYZE:
        case DUCKDB_V2_STATEMENT_TYPE_TRANSACTION:
        case DUCKDB_V2_STATEMENT_TYPE_RELATION:
            return true;
        default:
            return false;
    }
}

}  // namespace

Connection::Connection(std::shared_ptr<DuckDBHandle> handle) : handle_(std::move(handle)) {
    handle_->state->connection_opened();
    profile_sink_ = nb::none();
}

Connection* Connection::cursor() {
    std::shared_ptr<DuckDBHandle> parent = open_handle();
    auto handle = std::make_shared<DuckDBHandle>();
    handle->state = parent->state;
    handle->instance = parent->instance;
    V2Error err;
    DUCKDB_V2_ERROR code;
    {
        // ~DuckDBHandle releases the GIL too, should this fail.
        ScopedGilRelease release;
        code =
            duckdb_v2_connection_create(handle->instance->get(), &handle->connection_v2, err.out());
    }
    err.check(code, "ducky: failed to open a cursor: ");
    handle->connection = duckdb_v2_connection_get_v1(handle->connection_v2);
    install_arrow_replacement_scan(handle->connection_v2, handle->state->arrow_registry());
    auto con = std::make_unique<Connection>(std::move(handle));
    // Profiling is a setting of each connection, so the cursor turns it on for itself.
    con->set_profile_sink(profile_sink_, profile_sample_, profile_mode_);
    return con.release();
}

Connection::Connection(const std::string& database, nb::object config) {
    auto handle = std::make_shared<DuckDBHandle>();

    // .items() accepts any Mapping (TypedDict, MappingProxy, user mappings), not just nb::dict.
    std::vector<std::string> names, values;
    if (!config.is_none()) {
        for (nb::handle item : config.attr("items")()) {
            nb::tuple kv = nb::cast<nb::tuple>(item);
            names.push_back(nb::cast<std::string>(kv[0]));
            values.push_back(nb::cast<std::string>(kv[1]));
        }
    }
    // An instance has no database path to put its spill files next to, as opening one does.
    std::string path = database.empty() ? ":memory:" : database;
    if (path != ":memory:" &&
        std::find(names.begin(), names.end(), "temp_directory") == names.end()) {
        names.push_back("temp_directory");
        values.push_back(path + ".tmp");
    }
    std::vector<const char*> name_ptrs, value_ptrs;
    std::vector<idx_t> name_lengths, value_lengths;
    for (size_t i = 0; i < names.size(); i++) {
        name_ptrs.push_back(names[i].data());
        name_lengths.push_back(names[i].size());
        value_ptrs.push_back(values[i].data());
        value_lengths.push_back(values[i].size());
    }

    // A file the process already has open is shared: this is another handle to its instance.
    // DuckDB compares the options, and refuses to share an instance opened with others.
    // ":memory:" is a new database every time.
    // ~DuckDBHandle tears down what exists as `handle` unwinds.
    std::string failed = "ducky: failed to open '" + database + "': ";
    V2Error err;
    DUCKDB_V2_ERROR code;
    handle->instance = std::make_shared<V2Instance>();
    {
        // Opening reads the file and replays its WAL, and waits for an instance being closed.
        ScopedGilRelease release;
        code = duckdb_v2_instance_open_shared(v2_environment(), path.data(), path.size(),
                                              name_ptrs.data(), name_lengths.data(),
                                              value_ptrs.data(), value_lengths.data(), names.size(),
                                              nullptr, nullptr, handle->instance->out(), err.out());
    }
    err.check(code, failed);
    handle->state = database_state(handle->instance->get());
    err.check(
        duckdb_v2_connection_create(handle->instance->get(), &handle->connection_v2, err.out()),
        "ducky: failed to connect to '" + database + "': ");
    handle->connection = duckdb_v2_connection_get_v1(handle->connection_v2);
    install_arrow_replacement_scan(handle->connection_v2, handle->state->arrow_registry());
    // A new connection has no transaction open, so every later transaction sees the function.
    handle->state->ensure_arrow_scan_function(handle->connection_v2);
    handle_ = std::move(handle);
    handle_->state->connection_opened();
    profile_sink_ = nb::none();
}

std::shared_ptr<DuckDBHandle> Connection::handle() const {
    nb::ft_lock_guard lock(handle_mu_);
    return handle_;
}

std::shared_ptr<DuckDBHandle> Connection::open_handle() const {
    std::shared_ptr<DuckDBHandle> handle = this->handle();
    if (!handle || !handle->connection) throw DuckyError("ducky: connection is closed");
    return handle;
}

void Connection::interrupt() {
    // The snapshot keeps the connection alive across the call.
    if (std::shared_ptr<DuckDBHandle> handle = this->handle()) {
        if (handle->connection_v2) duckdb_v2_connection_interrupt(handle->connection_v2, nullptr);
    }
}

void Connection::load_extension(const std::string& name) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();

    // Doubled single quotes keep the name one SQL string literal.
    std::string literal;
    literal.reserve(name.size() + 2);
    for (char c : name) {
        if (c == '\'') literal.push_back('\'');
        literal.push_back(c);
    }
    // dlopen and the metadata and signature checks do file I/O, so run_statement releases the GIL.
    run_statement(handle->connection_v2, "LOAD '" + literal + "'",
                  "ducky: failed to load extension '" + name + "': ");

    // LOAD can register functions, types and settings that cached plans predate.
    // run() flushes for LOAD statements for the same reason.
    statement_cache_clear();
}

nb::tuple Connection::progress() const {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    double percentage = -1;
    uint64_t rows_processed = 0, total_rows_to_process = 0;
    V2Error err;
    err.check(duckdb_v2_connection_progress_get(handle->connection_v2, &percentage, &rows_processed,
                                                &total_rows_to_process, err.out()));
    return nb::make_tuple(percentage, rows_processed, total_rows_to_process);
}

nb::object Connection::get_profiling_info() const {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    return profile_tree(handle->connection_v2);
}

void Connection::set_profile_sink(nb::object sink, int64_t sample, const std::string& mode) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    if (sample < 1) sample = 1;
    if (mode != "standard" && mode != "detailed") {
        throw DuckyError("ducky: profile mode must be 'standard' or 'detailed', got '" + mode +
                         "'");
    }
    if (sink.is_none()) {
        profile_sink_ = nb::none();
        profile_sample_ = 1;
        profile_counter_ = 0;
        return;
    }
    if (!PyCallable_Check(sink.ptr())) {
        throw DuckyError("ducky: profile sink must be callable or None");
    }
    duckdb_v2_connection_handle con = handle->connection_v2;
    exec_no_result(con, "SET enable_profiling='no_output'");
    // profiling_mode persists, so always set it.
    exec_no_result(con, "SET profiling_mode='" + mode + "'");
    profile_sink_ = sink;
    profile_sample_ = sample;
    profile_mode_ = mode;
    profile_counter_ = 0;
}

void Connection::maybe_emit_profile(duckdb_v2_connection_handle connection,
                                    const std::string& query) {
    if (profile_sink_.is_none()) return;
    int64_t n = profile_counter_++;
    if (n % profile_sample_ != 0) return;
    nb::object tree = profile_tree(connection);
    if (tree.is_none()) return;
    // Report sink errors without failing the query.
    try {
        profile_sink_(query, tree);
    } catch (nb::python_error& e) {
        e.restore();
        PyErr_WriteUnraisable(profile_sink_.ptr());
    }
}

void Connection::register_arrow(const std::string& name, nb::object obj) {
    open_handle();
    // A strict identifier shape lets `SELECT * FROM name` resolve unquoted: [A-Za-z][A-Za-z0-9_]*.
    if (name.empty()) {
        throw DuckyError("ducky: empty table name");
    }
    auto ident_ok = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_';
    };
    if (!((name[0] >= 'a' && name[0] <= 'z') || (name[0] >= 'A' && name[0] <= 'Z'))) {
        throw DuckyError("ducky: invalid table name '" + name + "' (must start with a letter)");
    }
    for (char c : name) {
        if (!ident_ok(c)) {
            throw DuckyError("ducky: invalid table name '" + name + "' (allowed: [A-Za-z0-9_])");
        }
    }
    if (!nb::hasattr(obj, "__arrow_c_stream__")) {
        throw DuckyError(
            "ducky: object does not implement the Arrow PyCapsule interface "
            "(__arrow_c_stream__)");
    }

    // The scan is catalogued on the database, so its sources are the database's:
    // every connection to it sees a registration.
    std::shared_ptr<DatabaseState> state = open_handle()->state;
    state->arrow_registry()->put(name, std::move(obj));
    // Re-registering may change the schema, so this and the other connections plan again.
    state->invalidate_plans();
}

void Connection::unregister_arrow(const std::string& name) {
    std::shared_ptr<DatabaseState> state = open_handle()->state;
    // A cached plan would scan the name again, so this and the other connections plan again.
    if (state->arrow_registry()->remove(name)) state->invalidate_plans();
}

bool Connection::closed() const {
    std::shared_ptr<DuckDBHandle> handle = this->handle();
    return !handle || !handle->connection;
}

// close() raises nothing of its own: only a failed allocation or lock could escape.
// NOLINTNEXTLINE(bugprone-exception-escape)
Connection::~Connection() { close(); }

void Connection::close() {
    std::shared_ptr<DuckDBHandle> handle;
    {
        nb::ft_lock_guard lock(handle_mu_);
        handle = std::move(handle_);
    }
    // A query on another thread holds its own handle reference, so the connection outlives it.
    // It is interrupted, so that it ends soon. A streaming result that is only being read is not:
    // an interrupt would end it, and results outlive their connection.
    if (handle && handle->connection_v2 && handle->running.load() > 0) {
        duckdb_v2_connection_interrupt(handle->connection_v2, nullptr);
    }
    statement_cache_clear();
    last_result_.reset();
    // The database's last connection takes the Arrow sources with it.
    // The scan outlives it while results co-own the database, and would keep them alive.
    if (handle && handle->state->connection_closed()) handle->state->arrow_registry()->clear();
    profile_sink_ = nb::none();
    // Results, prepared statements and appenders co-own the database, so the last owner closes it.
}

int Connection::gc_traverse(visitproc visit, void* arg) const {
    Py_VISIT(profile_sink_.ptr());
    // The database owns its functions' callables.
    // Only a sole owner of the database owns them, and only then can gc_clear free them by closing.
    // The same goes for its Arrow sources, which other connections to it would report as well.
    if (owns_database_alone()) {
        for (const nb::object& obj : handle_->state->py_refs()) Py_VISIT(obj.ptr());
        int result = handle_->state->arrow_registry()->visit_unlocked([&](PyObject* obj) {
            Py_VISIT(obj);
            return 0;
        });
        if (result != 0) return result;
    }
    return 0;
}

// The result of the last execute() shares the database too.
// The Connection owns that reference, so it must not count as an outside owner.
bool Connection::owns_database_alone() const {
    if (!handle_) return false;
    int64_t owned = 1 + (last_result_ && last_result_.use_count() == 1 ? 1 : 0);
    // The object cache holds the state's other reference.
    // A third is another connection to the database, or one of its results.
    return handle_.use_count() == owned && handle_->state.use_count() == 2;
}

void Connection::gc_clear() {
    if (owns_database_alone()) {
        // Closing drops the database, and with it the callables it owns.
        close();
        return;
    }
    profile_sink_ = nb::none();
}

// Writes don't flush: DuckDB re-binds cached plans on base tables to the new data and statistics.
// Statements that caches_statement rejects (settings, schema and extension changes) do.
void Connection::statement_cache_retire(const std::string& query,
                                        std::unique_ptr<V2Prepared> stmt) {
    bool cacheable = caches_statement(stmt->type());
    if (cacheable && handle()) {
        statement_cache_checkin(query, std::move(stmt));
        return;
    }
    // Also taken when close() ran during the execution, since a closed connection caches nothing.
    if (!cacheable) statement_cache_clear();
}

std::unique_ptr<V2Prepared> Connection::statement_cache_checkout(const std::string& query) {
    // A registration on any connection to the database may replace what plans bound.
    if (std::shared_ptr<DuckDBHandle> handle = this->handle()) {
        uint64_t generation = handle->state->plan_generation();
        if (generation != statement_cache_generation_) {
            statement_cache_generation_ = generation;
            statement_cache_clear();
        }
    }
    auto it = statement_cache_.find(query);
    if (it == statement_cache_.end()) return nullptr;
    std::unique_ptr<V2Prepared> stmt = std::move(it->second->stmt);
    statement_lru_.erase(it->second);
    statement_cache_.erase(it);
    return stmt;
}

void Connection::statement_cache_checkin(const std::string& query,
                                         std::unique_ptr<V2Prepared> stmt) {
    // Destroying a statement releases the GIL, letting another thread use the cache.
    // Entries are therefore unlinked before their statements are destroyed.
    std::unique_ptr<V2Prepared> replaced;
    auto it = statement_cache_.find(query);
    if (it != statement_cache_.end()) {
        // Replace a concurrently returned copy.
        replaced = std::move(it->second->stmt);
        statement_lru_.erase(it->second);
        statement_cache_.erase(it);
    }
    statement_lru_.push_front(CachedStatement{query, std::move(stmt)});
    statement_cache_.emplace(query, statement_lru_.begin());
    std::unique_ptr<V2Prepared> evicted;
    if (statement_lru_.size() > kStatementCacheCapacity) {
        evicted = std::move(statement_lru_.back().stmt);
        statement_cache_.erase(statement_lru_.back().query);
        statement_lru_.pop_back();
    }
}

void Connection::statement_cache_clear() {
    std::list<CachedStatement> entries = std::move(statement_lru_);
    statement_lru_.clear();
    statement_cache_.clear();
}

Connection::StatementLease::StatementLease(Connection& con, duckdb_v2_connection_handle connection,
                                           const std::string& query, bool allow_script)
    : con_(con), query_(query) {
    stmt_ = con_.statement_cache_checkout(query);
    if (stmt_) return;
    StatementIterator statements(connection, query);
    if (!allow_script) {
        stmt_ = std::make_unique<V2Prepared>(connection, statements.single());
        return;
    }
    auto current = statements.first();
    while (auto next = statements.next()) {
        // A prefix can change the catalog or session even when a later statement fails.
        if (!script_) con_.statement_cache_clear();
        script_ = true;
        run_statement(connection, current.get());
        if (PyErr_CheckSignals() != 0) throw nb::python_error();
        current = std::move(next);
    }
    stmt_ = std::make_unique<V2Prepared>(connection, std::move(current));
}

void Connection::StatementLease::retire() {
    // Reusing just the last plan would skip the prefix on subsequent calls.
    if (!script_) con_.statement_cache_retire(query_, std::move(stmt_));
}

std::shared_ptr<Result> Connection::run(const std::string& query, nb::object parameters,
                                        bool streaming) {
    // Held for the whole execution, so a concurrent close() cannot disconnect under the query.
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    duckdb_v2_connection_handle con = handle->connection_v2;

    RunningQuery running(*handle);
    StatementLease stmt(*this, con, query, /*allow_script=*/true);
    Execution execution(execute_prepared(con, stmt.get(), parameters), streaming);
    drive(con, execution);
    stmt.retire();
    // Skip streaming: its query has not finished, so the profile would reflect the previous query.
    if (!streaming) maybe_emit_profile(con, query);
    if (!this->handle()) throw DuckyError("ducky: connection was closed while the query ran");
    return std::make_shared<Result>(execution, std::move(handle));
}

Connection& Connection::execute(const std::string& query, nb::object parameters, bool streaming) {
    // Released first: DuckDB refuses a new query while a streaming result holds the connection.
    last_result_.reset();
    last_result_ = run(query, parameters, streaming);
    return *this;
}

std::shared_ptr<Result> Connection::sql(const std::string& query, nb::object parameters,
                                        bool streaming) {
    return run(query, parameters, streaming);
}

void Connection::executemany(const std::string& query, nb::object seq) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    RunningQuery running(*handle);
    StatementLease stmt(*this, handle->connection_v2, query);
    executemany_loop(handle->connection_v2, stmt.get(), seq);
    stmt.retire();
}

nb::object Connection::arrow_collected_stream(const std::string& query, nb::object parameters,
                                              uint64_t rows_per_batch) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    duckdb_v2_connection_handle con = handle->connection_v2;

    RunningQuery running(*handle);
    StatementLease stmt(*this, con, query);
    V2Parameters params(connection_factory(con), parameters, &stmt.get());
    // An Arrow result's workers assemble the Arrow arrays during execution.
    auto collected = std::make_unique<CollectedArrow>();
    collected->handle = handle;
    V2Error err;
    DUCKDB_V2_ERROR code;
    {
        ScopedGilRelease release;
        code = duckdb_v2_prepared_statement_execute_arrow(
            stmt.get().get(), params.names(), params.name_lengths(), params.values(),
            params.count(), rows_per_batch, collected->result.out(), err.out());
    }
    err.check(code);
    // Read to its end anyway (see Execution).
    duckdb_v2_arrow_result_retain(collected->result.get(), nullptr);
    collected->arrays = collect_arrow(con, collected->result.get());
    stmt.retire();

    auto* stream = static_cast<ArrowArrayStream*>(calloc(1, sizeof(ArrowArrayStream)));
    if (!stream) throw std::bad_alloc();
    stream->get_schema = &CollectedArrow::get_schema;
    stream->get_next = &CollectedArrow::get_next;
    stream->get_last_error = &CollectedArrow::get_last_error;
    stream->release = &CollectedArrow::release;
    stream->private_data = collected.release();
    PyObject* capsule =
        PyCapsule_New(stream, "arrow_array_stream", arrow_stream_capsule_destructor);
    if (!capsule) {
        stream->release(stream);
        free(stream);
        throw nb::python_error();
    }
    return nb::steal(capsule);
}

nb::object Connection::arrow_streamed_stream(const std::string& query, nb::object parameters,
                                             uint64_t rows_per_batch) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    duckdb_v2_connection_handle con = handle->connection_v2;

    auto streamed = std::make_unique<StreamedArrow>();
    streamed->handle = handle;
    {
        RunningQuery running(*handle);
        StatementLease stmt(*this, con, query);
        V2Parameters params(connection_factory(con), parameters, &stmt.get());
        V2Error err;
        DUCKDB_V2_ERROR code;
        {
            ScopedGilRelease release;
            code = duckdb_v2_prepared_statement_execute_arrow(
                stmt.get().get(), params.names(), params.name_lengths(), params.values(),
                params.count(), rows_per_batch, streamed->result.out(), err.out());
        }
        err.check(code);
        stmt.retire();
    }

    auto* stream = static_cast<ArrowArrayStream*>(calloc(1, sizeof(ArrowArrayStream)));
    if (!stream) throw std::bad_alloc();
    stream->get_schema = &StreamedArrow::get_schema;
    stream->get_next = &StreamedArrow::get_next;
    stream->get_last_error = &StreamedArrow::get_last_error;
    stream->release = &StreamedArrow::release;
    stream->private_data = streamed.release();
    PyObject* capsule =
        PyCapsule_New(stream, "arrow_array_stream", arrow_stream_capsule_destructor);
    if (!capsule) {
        stream->release(stream);
        free(stream);
        throw nb::python_error();
    }
    return nb::steal(capsule);
}

void Connection::finish_statement(const std::string& query, std::unique_ptr<V2Prepared> stmt,
                                  duckdb_v2_connection_handle connection, bool streaming) {
    if (stmt) statement_cache_retire(query, std::move(stmt));
    // Skip streaming: its query has not finished, so the profile would reflect the previous query.
    if (!streaming) maybe_emit_profile(connection, query);
}

// The same statement cache and parameter types as run(), stepped by the caller instead.
PendingResult* Connection::make_pending(const std::string& query, nb::object parameters,
                                        bool streaming) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    duckdb_v2_connection_handle con = handle->connection_v2;

    std::unique_ptr<V2Prepared> stmt = statement_cache_checkout(query);
    if (!stmt) {
        StatementIterator statements(con, query);
        auto first = statements.first();
        if (auto next = statements.next()) {
            statement_cache_clear();
            auto script = std::make_unique<PendingScript>(
                PendingScript{std::move(statements), std::move(next), std::move(parameters)});
            auto execution = std::make_unique<Execution>(start_statement(con, first.get()),
                                                         /*streaming=*/false, /*discard=*/true);
            return new PendingResult(*this, std::move(handle), query, nullptr, std::move(execution),
                                     streaming, std::move(script));
        }
        stmt = std::make_unique<V2Prepared>(con, std::move(first));
    }
    auto execution =
        std::make_unique<Execution>(execute_prepared(con, *stmt, parameters), streaming);
    return new PendingResult(*this, std::move(handle), query, std::move(stmt), std::move(execution),
                             streaming);
}

PreparedStatement* Connection::prepare(const std::string& query) {
    std::shared_ptr<DuckDBHandle> handle = open_handle();
    // Read first: a registration racing the prepare makes it prepare again.
    uint64_t generation = handle->state->plan_generation();
    auto stmt = std::make_unique<V2Prepared>(handle->connection_v2, query);
    return new PreparedStatement(std::move(stmt), std::move(handle), query, generation);
}

std::shared_ptr<Result> Connection::current_result() {
    if (!last_result_) throw DuckyError("ducky: no result set; call execute() first");
    return last_result_;
}

nb::object Connection::fetchone() { return current_result()->fetchone(); }
nb::list Connection::fetchmany(int64_t size) { return current_result()->fetchmany(size); }
nb::list Connection::fetchall() { return current_result()->fetchall(); }
nb::object Connection::fetchitem() { return current_result()->fetchitem(); }

nb::object Connection::description() const {
    if (!last_result_) return nb::none();
    return last_result_->description();
}

nb::object Connection::columns() const {
    if (!last_result_) return nb::none();
    return nb::cast(last_result_->column_names());
}

}  // namespace ducky
