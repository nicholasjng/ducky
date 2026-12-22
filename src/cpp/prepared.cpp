#include "prepared.hpp"

#include <nanobind/stl/string.h>

#include <cctype>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "ducky.hpp"
#include "gil.hpp"
#include "parameters.hpp"
#include "types.hpp"

namespace ducky {

StatementIterator::StatementIterator(duckdb_v2_connection_handle con, const std::string& sql) {
    V2Error err;
    err.check(duckdb_v2_parse_sql(con, sql.data(), sql.size(), /*apply_invalidation_policy=*/true,
                                  statements_.out(), err.out()));
}

V2SqlStatement StatementIterator::next() {
    V2Error err;
    V2SqlStatement stmt;
    err.check(duckdb_v2_statement_iterator_next(statements_.get(), stmt.out(), err.out()));
    return stmt;
}

V2SqlStatement StatementIterator::first() {
    auto stmt = next();
    if (!stmt) throw DuckyError("ducky: no statement to execute");
    return stmt;
}

V2SqlStatement StatementIterator::single() {
    auto stmt = first();
    if (next()) throw DuckyError("ducky: expected one statement, got several");
    return stmt;
}

namespace {

DUCKDB_V2_ERROR drain(V2Result result, duckdb_v2_error_info_handle* err) {
    idx_t rows_changed = 0;
    // Execution may run Python UDFs on DuckDB workers.
    // The result goes in the same release, not in one of its own.
    ScopedGilRelease release;
    DUCKDB_V2_ERROR code = duckdb_v2_result_drain(result.get(), &rows_changed, err);
    result.reset();
    return code;
}

}  // namespace

const char* statement_type_name(DUCKDB_V2_STATEMENT_TYPE type) {
    switch (type) {
        case DUCKDB_V2_STATEMENT_TYPE_SELECT:
            return "SELECT";
        case DUCKDB_V2_STATEMENT_TYPE_INSERT:
            return "INSERT";
        case DUCKDB_V2_STATEMENT_TYPE_UPDATE:
            return "UPDATE";
        case DUCKDB_V2_STATEMENT_TYPE_CREATE:
            return "CREATE";
        case DUCKDB_V2_STATEMENT_TYPE_DELETE:
            return "DELETE";
        case DUCKDB_V2_STATEMENT_TYPE_PREPARE:
            return "PREPARE";
        case DUCKDB_V2_STATEMENT_TYPE_EXECUTE:
            return "EXECUTE";
        case DUCKDB_V2_STATEMENT_TYPE_ALTER:
            return "ALTER";
        case DUCKDB_V2_STATEMENT_TYPE_TRANSACTION:
            return "TRANSACTION";
        case DUCKDB_V2_STATEMENT_TYPE_COPY:
            return "COPY";
        case DUCKDB_V2_STATEMENT_TYPE_ANALYZE:
            return "ANALYZE";
        case DUCKDB_V2_STATEMENT_TYPE_VARIABLE_SET:
            return "VARIABLE_SET";
        case DUCKDB_V2_STATEMENT_TYPE_CREATE_FUNC:
            return "CREATE_FUNC";
        case DUCKDB_V2_STATEMENT_TYPE_EXPLAIN:
            return "EXPLAIN";
        case DUCKDB_V2_STATEMENT_TYPE_DROP:
            return "DROP";
        case DUCKDB_V2_STATEMENT_TYPE_EXPORT:
            return "EXPORT";
        case DUCKDB_V2_STATEMENT_TYPE_PRAGMA:
            return "PRAGMA";
        case DUCKDB_V2_STATEMENT_TYPE_VACUUM:
            return "VACUUM";
        case DUCKDB_V2_STATEMENT_TYPE_CALL:
            return "CALL";
        case DUCKDB_V2_STATEMENT_TYPE_SET:
            return "SET";
        case DUCKDB_V2_STATEMENT_TYPE_LOAD:
            return "LOAD";
        case DUCKDB_V2_STATEMENT_TYPE_RELATION:
            return "RELATION";
        case DUCKDB_V2_STATEMENT_TYPE_EXTENSION:
            return "EXTENSION";
        case DUCKDB_V2_STATEMENT_TYPE_LOGICAL_PLAN:
            return "LOGICAL_PLAN";
        case DUCKDB_V2_STATEMENT_TYPE_ATTACH:
            return "ATTACH";
        case DUCKDB_V2_STATEMENT_TYPE_DETACH:
            return "DETACH";
        case DUCKDB_V2_STATEMENT_TYPE_MULTI:
            return "MULTI";
        case DUCKDB_V2_STATEMENT_TYPE_COPY_DATABASE:
            return "COPY_DATABASE";
        case DUCKDB_V2_STATEMENT_TYPE_UPDATE_EXTENSIONS:
            return "UPDATE_EXTENSIONS";
        case DUCKDB_V2_STATEMENT_TYPE_MERGE_INTO:
            return "MERGE_INTO";
        case DUCKDB_V2_STATEMENT_TYPE_CONNECT:
            return "CONNECT";
        case DUCKDB_V2_STATEMENT_TYPE_DISCONNECT:
            return "DISCONNECT";
        case DUCKDB_V2_STATEMENT_TYPE_EXTERNAL_RESOURCE:
            return "EXTERNAL_RESOURCE";
        case DUCKDB_V2_STATEMENT_TYPE_PASSTHROUGH:
            return "PASSTHROUGH";
        default:
            return "UNKNOWN";
    }
}

// Resurfaces every 10 ms so a Python signal can interrupt the query.
// The interrupted query ends as `execution` is destroyed.
void drive(duckdb_v2_connection_handle con, Execution& execution) {
    for (;;) {
        bool settled;
        {
            nb::gil_scoped_release release;
            settled =
                execution.run(std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
        }
        if (settled) return;
        if (PyErr_CheckSignals() != 0) {
            // Typically KeyboardInterrupt.
            duckdb_v2_connection_interrupt(con, nullptr);
            throw nb::python_error();
        }
    }
}

// Raises DuckDB's message after `prefix`.
void run_statement(duckdb_v2_connection_handle con, const std::string& sql,
                   const std::string& prefix) {
    auto stmt = StatementIterator(con, sql).single();
    run_statement(con, stmt.get(), prefix);
}

void run_statement(duckdb_v2_connection_handle con, duckdb_v2_sql_statement_handle stmt,
                   const std::string& prefix) {
    V2Result result = start_statement(con, stmt, prefix);
    V2Error err;
    err.check(drain(std::move(result), err.out()), prefix);
}

V2Result start_statement(duckdb_v2_connection_handle con, duckdb_v2_sql_statement_handle stmt,
                         const std::string& prefix) {
    V2Error err;
    V2Result result;
    DUCKDB_V2_ERROR code;
    {
        // Takes the client context lock, which another query may hold while it waits for the GIL.
        ScopedGilRelease release;
        code = duckdb_v2_statement_execute(con, stmt, nullptr, nullptr, nullptr, 0, result.out(),
                                           err.out());
    }
    err.check(code, prefix);
    return result;
}

duckdb_v2_factory_handle connection_factory(duckdb_v2_connection_handle con) {
    V2Error err;
    duckdb_v2_factory_handle factory = nullptr;
    err.check(duckdb_v2_connection_get_factory(con, &factory, err.out()));
    return factory;
}

V2Result execute_prepared(duckdb_v2_connection_handle con, const V2Prepared& stmt,
                          nb::handle parameters) {
    V2Parameters values(connection_factory(con), parameters, &stmt);
    V2Error err;
    V2Result result;
    DUCKDB_V2_ERROR code;
    {
        ScopedGilRelease release;
        code = duckdb_v2_prepared_statement_execute(stmt.get(), values.names(),
                                                    values.name_lengths(), values.values(),
                                                    values.count(), result.out(), err.out());
    }
    err.check(code);
    return result;
}

void executemany_loop(duckdb_v2_connection_handle con, const V2Prepared& stmt, nb::handle seq) {
    constexpr idx_t kSignalCheckPeriod = 1024;
    idx_t since_check = 0;
    V2Error err;
    for (nb::handle params : seq) {
        // Each execution binds only its own values, so a short row or a dict missing a key fails.
        err.check(drain(execute_prepared(con, stmt, params), err.out()));
        if (++since_check >= kSignalCheckPeriod) {
            since_check = 0;
            if (PyErr_CheckSignals() != 0) throw nb::python_error();
        }
    }
}

V2Prepared::V2Prepared(duckdb_v2_connection_handle con, const std::string& query)
    : V2Prepared(con, StatementIterator(con, query).single()) {}

V2Prepared::V2Prepared(duckdb_v2_connection_handle con, V2SqlStatement parsed) {
    V2Error err;
    err.check(duckdb_v2_sql_statement_get_type(parsed.get(), &type_, err.out()));
    DUCKDB_V2_ERROR code;
    {
        // Preparing takes the client context lock.
        ScopedGilRelease release;
        code = duckdb_v2_prepared_statement_create(con, parsed.get(), /*require_cacheable=*/false,
                                                   prepared_.out(), err.out());
    }
    err.check(code);
    // The parameter types the plan assumed, so executions can pass those types and reuse it.
    V2Schema params;
    code = duckdb_v2_prepared_statement_get_parameters(prepared_.get(), params.out(), err.out());
    idx_t n = 0;
    if (code == DUCKDB_V2_ERROR_NONE) {
        code = duckdb_v2_schema_get_count(params.get(), &n, err.out());
    }
    for (idx_t i = 0; i < n && code == DUCKDB_V2_ERROR_NONE; i++) {
        const char* name = nullptr;
        idx_t length = 0;
        duckdb_v2_logical_type_handle type = nullptr;
        DUCKDB_V2_LOGICAL_TYPE_ID id = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
        code = duckdb_v2_schema_get_field(params.get(), i, &name, &length, &type, err.out());
        if (code != DUCKDB_V2_ERROR_NONE) break;
        duckdb_v2_logical_type_get_id(type, &id, nullptr);
        parameter_names_.emplace_back(name, length);
        parameter_types_.push_back(id);
    }
    err.check(code);
}

int64_t V2Prepared::parameter_index(const std::string& key) const {
    // Named parameters match case-insensitively, as DuckDB binds them.
    auto lower = [](std::string text) {
        for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    };
    std::string wanted = lower(key);
    for (size_t i = 0; i < parameter_names_.size(); i++) {
        if (lower(parameter_names_[i]) == wanted) return static_cast<int64_t>(i);
    }
    return -1;
}

DUCKDB_V2_LOGICAL_TYPE_ID V2Prepared::planned_type(const std::string& key) const {
    int64_t i = parameter_index(key);
    if (i < 0 || static_cast<size_t>(i) >= parameter_types_.size()) {
        return DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
    }
    return parameter_types_[static_cast<size_t>(i)];
}

std::vector<std::pair<std::string, std::string>> V2Prepared::columns() const {
    V2Error err;
    V2Schema schema;
    DUCKDB_V2_ERROR code =
        duckdb_v2_prepared_statement_get_schema(prepared_.get(), schema.out(), err.out());
    std::vector<std::pair<std::string, std::string>> out;
    if (code == DUCKDB_V2_ERROR_INPUT_METADATA_DEFERRED) return out;
    err.check(code);
    idx_t n = 0;
    err.check(duckdb_v2_schema_get_count(schema.get(), &n, err.out()));
    for (idx_t i = 0; i < n; i++) {
        const char* name = nullptr;
        idx_t length = 0;
        duckdb_v2_logical_type_handle type = nullptr;
        err.check(duckdb_v2_schema_get_field(schema.get(), i, &name, &length, &type, err.out()));
        // Named as result columns are, by their v1 type.
        duckdb_logical_type logical = duckdb_v2_logical_type_to_v1(type);
        const auto id = duckdb_get_type_id(logical);
        duckdb_destroy_logical_type(&logical);
        out.emplace_back(std::string(name, length), duckdb_type_name(id));
    }
    return out;
}

PreparedStatement::PreparedStatement(std::unique_ptr<V2Prepared> stmt,
                                     std::shared_ptr<DuckDBHandle> handle, std::string query,
                                     uint64_t plan_generation)
    : stmt_(std::move(stmt)),
      handle_(std::move(handle)),
      query_(std::move(query)),
      plan_generation_(plan_generation) {}

PreparedStatement::~PreparedStatement() = default;

std::unique_lock<std::mutex> PreparedStatement::lock_valid() const {
    std::unique_lock<std::mutex> lock = lock_releasing_gil(mu_);
    if (!stmt_) throw DuckyError("ducky: prepared statement is closed");
    uint64_t generation = handle_->state->plan_generation();
    if (generation != plan_generation_) {
        stmt_ = std::make_unique<V2Prepared>(handle_->connection_v2, query_);
        plan_generation_ = generation;
    }
    return lock;
}

std::shared_ptr<Result> PreparedStatement::execute(nb::object parameters, bool streaming) {
    auto lock = lock_valid();
    duckdb_v2_connection_handle con = handle_->connection_v2;
    RunningQuery running(*handle_);
    Execution execution(execute_prepared(con, *stmt_, parameters), streaming);
    drive(con, execution);
    return std::make_shared<Result>(execution, handle_);
}

void PreparedStatement::executemany(nb::object seq) {
    auto lock = lock_valid();
    RunningQuery running(*handle_);
    executemany_loop(handle_->connection_v2, *stmt_, seq);
}

int64_t PreparedStatement::num_parameters() const {
    auto lock = lock_valid();
    return static_cast<int64_t>(stmt_->parameter_names().size());
}

nb::object PreparedStatement::parameter_name(int64_t index) const {
    auto lock = lock_valid();
    const std::vector<std::string>& names = stmt_->parameter_names();
    if (index < 1 || index > static_cast<int64_t>(names.size())) return nb::none();
    return nb::str(names[static_cast<size_t>(index) - 1].c_str());
}

std::vector<std::string> PreparedStatement::column_names() const {
    auto lock = lock_valid();
    std::vector<std::string> out;
    for (auto& [name, type] : stmt_->columns()) out.push_back(name);
    return out;
}

std::vector<std::string> PreparedStatement::column_types() const {
    auto lock = lock_valid();
    std::vector<std::string> out;
    for (auto& [name, type] : stmt_->columns()) out.push_back(type);
    return out;
}

std::string PreparedStatement::statement_type() const {
    auto lock = lock_valid();
    return statement_type_name(stmt_->type());
}

void PreparedStatement::close() {
    auto lock = lock_releasing_gil(mu_);
    stmt_.reset();
    handle_.reset();
}

}  // namespace ducky
