#include "appender.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>

#include "arrow_abi.h"
#include "arrow_util.hpp"
#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "py_datetime.hpp"
#include "types.hpp"

namespace ducky {

namespace {

// Always destroys the error data, so callers cannot leak it on either path.
// nullopt without an error.
std::optional<std::string> arrow_error(duckdb_error_data err) {
    if (!err) return std::nullopt;
    std::optional<std::string> message;
    if (duckdb_error_data_has_error(err)) message = duckdb_error_data_message(err);
    duckdb_destroy_error_data(&err);
    return message;
}

// Filled through `&guard.schema` as an out-parameter.
struct ConvertedSchemaRelease {
    duckdb_arrow_converted_schema schema = nullptr;
    ~ConvertedSchemaRelease() {
        if (schema) duckdb_destroy_arrow_converted_schema(&schema);
    }
};

std::string quote_ident(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

// The appender API exposes neither names nor DEFAULT-ness.
// append_columns({name: ndarray}) and append_row's `ducky.DEFAULT` need them.
// Generated columns are skipped, since the appender takes no values for them.
struct TableIntrospection {
    std::vector<std::string> names;
    std::vector<bool> has_default;
};

TableIntrospection introspect_table(duckdb_v2_connection_handle con,
                                    const std::optional<std::string>& catalog,
                                    const std::optional<std::string>& schema,
                                    const std::string& table) {
    // The appender's own resolution: the default schema, not the search path.
    std::vector<std::string> parts;
    if (catalog) parts.push_back(*catalog);
    parts.push_back(schema ? *schema : "main");
    parts.push_back(table);
    std::vector<const char*> part_ptrs;
    std::vector<idx_t> part_lengths;
    for (const std::string& part : parts) {
        part_ptrs.push_back(part.data());
        part_lengths.push_back(part.size());
    }

    const std::string failed = "ducky: appender table introspection failed: ";
    V2Error err;
    V2QName name;
    err.check(duckdb_v2_qname_create(part_ptrs.data(), part_lengths.data(), parts.size(),
                                     name.out(), err.out()),
              failed);
    V2TableDescription desc;
    DUCKDB_V2_ERROR code;
    {
        // Takes the client context lock (see Appender::Appender).
        ScopedGilRelease release;
        code = duckdb_v2_connection_describe_table(con, name.get(), desc.out(), err.out());
    }
    err.check(code, failed);

    TableIntrospection out;
    idx_t n = 0;
    err.check(duckdb_v2_table_description_get_column_count(desc.get(), &n, err.out()), failed);
    for (idx_t i = 0; i < n; ++i) {
        V2ColumnDescription column;
        err.check(duckdb_v2_table_description_get_column(desc.get(), i, column.out(), err.out()),
                  failed);
        bool generated = false, has_default = false;
        const char* column_name = nullptr;
        idx_t length = 0;
        err.check(duckdb_v2_column_description_has_generated(column.get(), &generated, err.out()),
                  failed);
        err.check(duckdb_v2_column_description_has_default(column.get(), &has_default, err.out()),
                  failed);
        err.check(
            duckdb_v2_column_description_get_name(column.get(), &column_name, &length, err.out()),
            failed);
        if (!generated) {
            out.names.emplace_back(column_name, length);
            out.has_default.push_back(has_default);
        }
    }
    return out;
}

// Checking the dtype by hand gives better errors than nanobind's templated reject.
bool dtype_eq(nb::dlpack::dtype a, nb::dlpack::dtype b) {
    return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}

}  // namespace

Appender::Appender(Connection& connection, std::string table, std::optional<std::string> schema,
                   std::optional<std::string> catalog) {
    // PyDateTimeAPI is static per translation unit, and append_row's temporal branches use it.
    // Construction precedes every append.
    if (!PyDateTimeAPI) PyDateTime_IMPORT;
    connection_ = connection.open_handle();
    duckdb_connection con = connection_->connection;

    duckdb_state state;
    {
        // Creating, flushing and closing an appender take the client context lock.
        // Another thread's query may hold it while its Python callback waits for the GIL.
        ScopedGilRelease release;
        if (catalog) {
            state = duckdb_appender_create_ext(
                con, catalog->c_str(), schema ? schema->c_str() : nullptr, table.c_str(), &handle_);
        } else {
            state = duckdb_appender_create(con, schema ? schema->c_str() : nullptr, table.c_str(),
                                           &handle_);
        }
    }
    if (state == DuckDBError) {
        std::string message = "ducky: failed to create appender for " + quote_ident(table);
        if (handle_) {
            duckdb_error_data err = duckdb_appender_error_data(handle_);
            if (err && duckdb_error_data_has_error(err)) {
                message += ": ";
                message += duckdb_error_data_message(err);
            }
            duckdb_destroy_error_data(&err);
            duckdb_appender_destroy(&handle_);
        }
        throw DuckyError(message);
    }

    try {
        idx_t n_cols = duckdb_appender_column_count(handle_);
        types_.reserve(n_cols);
        type_ids_.reserve(n_cols);
        for (idx_t i = 0; i < n_cols; ++i) {
            duckdb_logical_type lt = duckdb_appender_column_type(handle_, i);
            type_ids_.push_back(duckdb_get_type_id(lt));
            types_.push_back(lt);  // ownership transferred
        }

        TableIntrospection info =
            introspect_table(connection_->connection_v2, catalog, schema, table);
        if (info.names.size() != n_cols) {
            throw DuckyError("ducky: appender for " + quote_ident(table) + " takes " +
                             std::to_string(n_cols) + " columns, but the table describes " +
                             std::to_string(info.names.size()) + " stored columns");
        }
        names_ = std::move(info.names);
        has_default_ = std::move(info.has_default);
        name_to_idx_.reserve(names_.size());
        for (idx_t i = 0; i < static_cast<idx_t>(names_.size()); ++i) {
            name_to_idx_.emplace(names_[i], i);
        }
    } catch (...) {
        for (auto& lt : types_) duckdb_destroy_logical_type(&lt);
        types_.clear();
        ScopedGilRelease release;
        duckdb_appender_destroy(&handle_);
        throw;
    }
}

Appender::~Appender() {
    // Not close(): a destructor must not throw.
    // The final implicit flush can fail, on a constraint violation, say.
    // duckdb_appender_destroy closes and drops that error.
    // Only close() or a `with` block reports it.
    if (handle_) {
        ScopedGilRelease release;
        duckdb_appender_destroy(&handle_);
        handle_ = nullptr;
    }
    for (auto& lt : types_) {
        if (lt) duckdb_destroy_logical_type(&lt);
    }
    types_.clear();
}

std::unique_lock<std::mutex> Appender::lock_open() {
    std::unique_lock<std::mutex> lock = lock_releasing_gil(mu_);
    if (!handle_) throw DuckyError("ducky: appender is closed");
    return lock;
}

void Appender::check_state(duckdb_state state, const char* what) {
    if (state != DuckDBError) return;
    std::string message = std::string("ducky: ") + what;
    if (handle_) {
        duckdb_error_data err = duckdb_appender_error_data(handle_);
        if (err && duckdb_error_data_has_error(err)) {
            message += ": ";
            message += duckdb_error_data_message(err);
        }
        duckdb_destroy_error_data(&err);
    }
    throw DuckyError(message);
}

std::vector<std::string> Appender::column_names() const { return names_; }

std::vector<std::string> Appender::column_types() const {
    std::vector<std::string> out;
    out.reserve(type_ids_.size());
    for (auto id : type_ids_) out.emplace_back(duckdb_type_name(id));
    return out;
}

idx_t Appender::resolve(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) {
        throw DuckyError("ducky: unknown column '" + name + "' in appender");
    }
    return it->second;
}

void Appender::flush() {
    auto lock = lock_open();
    duckdb_state state;
    {
        ScopedGilRelease release;
        state = duckdb_appender_flush(handle_);
    }
    check_state(state, "appender flush failed");
}

void Appender::close() {
    // Drop the database only after unlocking. Its callbacks can run Python destructors.
    std::shared_ptr<DuckDBHandle> connection;
    auto lock = lock_releasing_gil(mu_);
    if (!handle_) return;
    connection = std::move(connection_);
    // Best-effort: surface the close error, but always destroy.
    ScopedGilRelease release;
    duckdb_state state = duckdb_appender_close(handle_);
    std::string error_message;
    if (state == DuckDBError) {
        duckdb_error_data err = duckdb_appender_error_data(handle_);
        if (err && duckdb_error_data_has_error(err)) {
            error_message = duckdb_error_data_message(err);
        }
        duckdb_destroy_error_data(&err);
    }
    duckdb_appender_destroy(&handle_);
    handle_ = nullptr;
    for (auto& lt : types_) duckdb_destroy_logical_type(&lt);
    types_.clear();
    if (state == DuckDBError) {
        throw DuckyError("ducky: appender close failed: " +
                         (error_message.empty() ? std::string("(no message)") : error_message));
    }
}

namespace {

// Converted to the column's exact C type before any of the row reaches DuckDB.
// A bad value then cannot leave the appender mid-row.
struct Staged {
    enum class Kind : uint8_t {
        Null,
        Default,
        Bool,
        Int8,
        Int16,
        Int32,
        Int64,
        UInt8,
        UInt16,
        UInt32,
        UInt64,
        Float,
        Double,
        Varchar,
        Blob,
        Date,
        Time,
        Timestamp,
        Interval,
    };
    Kind kind = Kind::Null;
    union {
        bool b;
        int64_t i;
        uint64_t u;
        double d;
        duckdb_interval interval;
    };
    // Varchar / Blob: borrowed from the Python object, which append_row's arguments keep alive.
    const char* data = nullptr;
    idx_t size = 0;
};

[[noreturn]] void throw_value_error(const std::string& what, duckdb_type t, idx_t col,
                                    const std::string& name) {
    throw DuckyError("ducky: append_row: column " + std::to_string(col) + " ('" + name + "', " +
                     duckdb_type_name(t) + "): " + what);
}

std::string type_name_of(nb::handle value) {
    return nb::cast<std::string>(nb::str(value.type().attr("__name__")));
}

// __index__ accepts NumPy integers too.
int64_t staged_signed(nb::handle value, int64_t lo, int64_t hi, duckdb_type t, idx_t col,
                      const std::string& name) {
    int overflow = 0;
    int64_t v = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (v == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        throw_value_error("expected an integer, got " + type_name_of(value), t, col, name);
    }
    if (overflow || v < lo || v > hi) {
        throw_value_error("value " + nb::cast<std::string>(nb::str(value)) + " is out of range", t,
                          col, name);
    }
    return v;
}

uint64_t staged_unsigned(nb::handle value, uint64_t hi, duckdb_type t, idx_t col,
                         const std::string& name) {
    nb::object index = nb::steal(PyNumber_Index(value.ptr()));
    if (!index) {
        PyErr_Clear();
        throw_value_error("expected an integer, got " + type_name_of(value), t, col, name);
    }
    uint64_t v = PyLong_AsUnsignedLongLong(index.ptr());
    if (PyErr_Occurred()) {
        PyErr_Clear();
        throw_value_error("value " + nb::cast<std::string>(nb::str(value)) + " is out of range", t,
                          col, name);
    }
    if (v > hi) {
        throw_value_error("value " + std::to_string(v) + " is out of range", t, col, name);
    }
    return v;
}

Staged stage_value(duckdb_type t, nb::handle value, idx_t col, const std::string& name) {
    Staged out;
    if (value.is_none()) return out;  // Kind::Null
    PyObject* raw = value.ptr();
    switch (t) {
        case DUCKDB_TYPE_BOOLEAN: {
            // bool and numpy.bool only, since coercing integers would hide mistakes.
            if (!PyBool_Check(raw) && type_name_of(value) != "bool") {
                throw_value_error("expected bool, got " + type_name_of(value), t, col, name);
            }
            int truth = PyObject_IsTrue(raw);
            if (truth < 0) throw nb::python_error();
            out.kind = Staged::Kind::Bool;
            out.b = truth != 0;
            return out;
        }
        case DUCKDB_TYPE_TINYINT:
            out.kind = Staged::Kind::Int8;
            out.i = staged_signed(value, INT8_MIN, INT8_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_SMALLINT:
            out.kind = Staged::Kind::Int16;
            out.i = staged_signed(value, INT16_MIN, INT16_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_INTEGER:
            out.kind = Staged::Kind::Int32;
            out.i = staged_signed(value, INT32_MIN, INT32_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_BIGINT:
            out.kind = Staged::Kind::Int64;
            out.i = staged_signed(value, INT64_MIN, INT64_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_UTINYINT:
            out.kind = Staged::Kind::UInt8;
            out.u = staged_unsigned(value, UINT8_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_USMALLINT:
            out.kind = Staged::Kind::UInt16;
            out.u = staged_unsigned(value, UINT16_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_UINTEGER:
            out.kind = Staged::Kind::UInt32;
            out.u = staged_unsigned(value, UINT32_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_UBIGINT:
            out.kind = Staged::Kind::UInt64;
            out.u = staged_unsigned(value, UINT64_MAX, t, col, name);
            return out;
        case DUCKDB_TYPE_FLOAT:
        case DUCKDB_TYPE_DOUBLE: {
            double v = PyFloat_AsDouble(raw);  // float, int, numpy scalars
            if (v == -1.0 && PyErr_Occurred()) {
                PyErr_Clear();
                throw_value_error("expected a number, got " + type_name_of(value), t, col, name);
            }
            out.kind = t == DUCKDB_TYPE_FLOAT ? Staged::Kind::Float : Staged::Kind::Double;
            out.d = v;
            return out;
        }
        case DUCKDB_TYPE_VARCHAR: {
            if (!PyUnicode_Check(raw)) {
                throw_value_error("expected str, got " + type_name_of(value), t, col, name);
            }
            // PyUnicode's cached UTF-8 buffer saves a copy.
            Py_ssize_t size = 0;
            const char* data = PyUnicode_AsUTF8AndSize(raw, &size);
            if (!data) throw nb::python_error();
            out.kind = Staged::Kind::Varchar;
            out.data = data;
            out.size = static_cast<idx_t>(size);
            return out;
        }
        case DUCKDB_TYPE_BLOB: {
            char* data = nullptr;
            Py_ssize_t size = 0;
            if (!PyBytes_Check(raw) || PyBytes_AsStringAndSize(raw, &data, &size) != 0) {
                PyErr_Clear();
                throw_value_error("expected bytes, got " + type_name_of(value), t, col, name);
            }
            out.kind = Staged::Kind::Blob;
            out.data = data;
            out.size = static_cast<idx_t>(size);
            return out;
        }
        // Temporal columns take the matching datetime object.
        // This mirrors what bind_parameters accepts for `INSERT ... VALUES (?)`.
        case DUCKDB_TYPE_DATE:
            // datetime.datetime is a date subclass, rejected rather than truncating its time.
            if (!PyDate_Check(raw) || PyDateTime_Check(raw)) {
                throw_value_error("expected datetime.date, got " + type_name_of(value), t, col,
                                  name);
            }
            out.kind = Staged::Kind::Date;
            out.i = pydt::date_to_duckdb(raw).days;
            return out;
        case DUCKDB_TYPE_TIME:
            if (!PyTime_Check(raw)) {
                throw_value_error("expected datetime.time, got " + type_name_of(value), t, col,
                                  name);
            }
            out.kind = Staged::Kind::Time;
            out.i = pydt::time_to_duckdb(raw).micros;
            return out;
        case DUCKDB_TYPE_TIMESTAMP:
        case DUCKDB_TYPE_TIMESTAMP_TZ:
            if (!PyDateTime_Check(raw)) {
                throw_value_error("expected datetime.datetime, got " + type_name_of(value), t, col,
                                  name);
            }
            // Aware values convert to UTC, naive ones are taken as they are.
            out.kind = Staged::Kind::Timestamp;
            out.i = pydt::datetime_to_micros(value);
            return out;
        case DUCKDB_TYPE_INTERVAL:
            if (!PyDelta_Check(raw)) {
                throw_value_error("expected datetime.timedelta, got " + type_name_of(value), t, col,
                                  name);
            }
            out.kind = Staged::Kind::Interval;
            out.interval = duckdb_interval{};
            out.interval.days = PyDateTime_DELTA_GET_DAYS(raw);
            out.interval.micros =
                static_cast<int64_t>(PyDateTime_DELTA_GET_SECONDS(raw)) * 1000000 +
                PyDateTime_DELTA_GET_MICROSECONDS(raw);
            return out;
        default:
            throw_value_error(
                "row-API append is not supported for this type; use "
                "append_columns or append_arrow",
                t, col, name);
    }
}

duckdb_state append_staged(duckdb_appender app, const Staged& v) {
    switch (v.kind) {
        case Staged::Kind::Null:
            return duckdb_append_null(app);
        case Staged::Kind::Default:
            return duckdb_append_default(app);
        case Staged::Kind::Bool:
            return duckdb_append_bool(app, v.b);
        case Staged::Kind::Int8:
            return duckdb_append_int8(app, static_cast<int8_t>(v.i));
        case Staged::Kind::Int16:
            return duckdb_append_int16(app, static_cast<int16_t>(v.i));
        case Staged::Kind::Int32:
            return duckdb_append_int32(app, static_cast<int32_t>(v.i));
        case Staged::Kind::Int64:
            return duckdb_append_int64(app, v.i);
        case Staged::Kind::UInt8:
            return duckdb_append_uint8(app, static_cast<uint8_t>(v.u));
        case Staged::Kind::UInt16:
            return duckdb_append_uint16(app, static_cast<uint16_t>(v.u));
        case Staged::Kind::UInt32:
            return duckdb_append_uint32(app, static_cast<uint32_t>(v.u));
        case Staged::Kind::UInt64:
            return duckdb_append_uint64(app, v.u);
        case Staged::Kind::Float:
            return duckdb_append_float(app, static_cast<float>(v.d));
        case Staged::Kind::Double:
            return duckdb_append_double(app, v.d);
        case Staged::Kind::Varchar:
            return duckdb_append_varchar_length(app, v.data, v.size);
        case Staged::Kind::Blob:
            return duckdb_append_blob(app, v.data, v.size);
        case Staged::Kind::Date:
            return duckdb_append_date(app, duckdb_date{static_cast<int32_t>(v.i)});
        case Staged::Kind::Time:
            return duckdb_append_time(app, duckdb_time{v.i});
        case Staged::Kind::Timestamp:
            return duckdb_append_timestamp(app, duckdb_timestamp{v.i});
        case Staged::Kind::Interval:
            return duckdb_append_interval(app, v.interval);
    }
    return DuckDBError;
}

}  // namespace

void Appender::append_row(nb::args values) {
    auto lock = lock_open();
    idx_t n_cols = type_ids_.size();
    if (values.size() != n_cols) {
        throw DuckyError("ducky: append_row expected " + std::to_string(n_cols) + " values, got " +
                         std::to_string(values.size()));
    }
    // Every value is converted and checked before any is appended.
    // A failure partway through a row would leave DuckDB's appender mid-row.
    // The only reset, duckdb_appender_clear, also drops every row buffered since the last flush.
    std::vector<Staged> row(n_cols);
    for (idx_t i = 0; i < n_cols; ++i) {
        if (nb::isinstance<DefaultSentinel>(values[i])) {
            if (!has_default_[i]) {
                throw DuckyError("ducky: column '" + names_[i] +
                                 "' has no DEFAULT value; pass an explicit value");
            }
            row[i].kind = Staged::Kind::Default;
            continue;
        }
        row[i] = stage_value(type_ids_[i], values[i], i, names_[i]);
    }
    // Staged values match their columns' types exactly.
    // These appends therefore don't cast and cannot fail on the values.
    // Appending can flush a full buffer, which takes the client context lock (see the constructor).
    ScopedGilRelease release;
    for (idx_t i = 0; i < n_cols; ++i) {
        if (append_staged(handle_, row[i]) == DuckDBError) {
            // Unexpected.
            // Resetting the half-written row keeps the appender usable.
            duckdb_appender_clear(handle_);
            check_state(DuckDBError, ("append failed at column " + std::to_string(i)).c_str());
        }
    }
    check_state(duckdb_appender_end_row(handle_), "end_row failed");
}

void Appender::append_columns(nb::dict columns, nb::object masks) {
    auto lock = lock_open();
    idx_t n_cols = type_ids_.size();
    if (columns.size() == 0) return;

    std::vector<HostArray> col_arrays(n_cols);
    std::vector<bool> col_present(n_cols, false);
    std::vector<HostArray> mask_arrays(n_cols);
    std::vector<bool> mask_present(n_cols, false);

    int64_t n_rows = -1;

    for (auto [key, val] : columns) {
        std::string name = nb::cast<std::string>(key);
        idx_t idx = resolve(name);
        HostArray arr = host_array(val, "append_columns");
        if (arr.ndim() != 1) {
            throw DuckyError("ducky: column '" + name + "' must be 1-D, got " +
                             std::to_string(arr.ndim()) + "-D");
        }
        // Types without a flat NumPy layout (VARCHAR, nested, DECIMAL, HUGEINT, INTERVAL) take
        // the row path.
        const TypeSpec* expect = typespec_for(type_ids_[idx]);
        if (!expect) {
            throw DuckyError("ducky: columnar append for type " +
                             std::string(duckdb_type_name(type_ids_[idx])) +
                             " not supported in v1 (column '" + name + "'); use append_row");
        }
        if (!dtype_eq(arr.dtype(), expect->dtype())) {
            throw DuckyError("ducky: column '" + name + "' dtype mismatch (target is " +
                             duckdb_type_name(type_ids_[idx]) + ")");
        }
        int64_t len = static_cast<int64_t>(arr.shape(0));
        if (n_rows < 0) {
            n_rows = len;
        } else if (len != n_rows) {
            throw DuckyError("ducky: column '" + name + "' has length " + std::to_string(len) +
                             ", expected " + std::to_string(n_rows));
        }
        col_arrays[idx] = std::move(arr);
        col_present[idx] = true;
    }

    if (!masks.is_none()) {
        for (auto [key, val] : nb::cast<nb::dict>(masks)) {
            std::string name = nb::cast<std::string>(key);
            idx_t idx = resolve(name);
            if (!col_present[idx]) {
                // A missing column takes its DEFAULT, so there is nothing to mask.
                throw DuckyError("ducky: mask for '" + name +
                                 "' has no matching entry in `columns`");
            }
            HostArray m = host_array(val, "appender mask");
            nb::dlpack::dtype mdt = m.dtype();
            // Wider unsigned dtypes share the uint8 type code and would be misread bytewise.
            if (m.ndim() != 1 || mdt.bits != 8 || mdt.lanes != 1 ||
                (mdt.code != nb::dtype<bool>().code && mdt.code != nb::dtype<uint8_t>().code)) {
                throw DuckyError("ducky: mask for '" + name + "' must be 1-D bool/uint8");
            }
            if (static_cast<int64_t>(m.shape(0)) != n_rows) {
                throw DuckyError("ducky: mask for '" + name + "' has wrong length");
            }
            mask_arrays[idx] = std::move(m);
            mask_present[idx] = true;
        }
    }

    if (n_rows <= 0) return;

    std::vector<idx_t> present;
    for (idx_t i = 0; i < n_cols; ++i) {
        if (col_present[i]) present.push_back(i);
    }
    if (present.size() == n_cols) {
        append_column_slices(present, col_arrays, mask_arrays, mask_present, n_rows);
        return;
    }
    // Restrict the appender to the given columns so the others take their DEFAULT (or NULL).
    // Changing the active columns flushes buffered rows.
    duckdb_state state;
    {
        ScopedGilRelease release;
        state = duckdb_appender_clear_columns(handle_);
        for (idx_t i : present) {
            if (state == DuckDBError) break;
            state = duckdb_appender_add_column(handle_, names_[i].c_str());
        }
    }
    try {
        check_state(state, "selecting the appended columns failed");
        append_column_slices(present, col_arrays, mask_arrays, mask_present, n_rows);
    } catch (...) {
        ScopedGilRelease release;
        duckdb_appender_clear_columns(handle_);
        throw;
    }
    {
        ScopedGilRelease release;
        state = duckdb_appender_clear_columns(handle_);
    }
    check_state(state, "flushing the appended columns failed");
}

void Appender::append_column_slices(const std::vector<idx_t>& present,
                                    const std::vector<HostArray>& arrays,
                                    const std::vector<HostArray>& masks,
                                    const std::vector<bool>& mask_present, int64_t n_rows) {
    idx_t vec_size = duckdb_vector_size();
    std::vector<duckdb_logical_type> types;
    types.reserve(present.size());
    for (idx_t i : present) types.push_back(types_[i]);

    // One chunk serves every slice, since duckdb_append_data_chunk copies the data.
    // duckdb_data_chunk_reset restores capacity and all-valid masks.
    duckdb_data_chunk chunk =
        duckdb_create_data_chunk(types.data(), static_cast<idx_t>(types.size()));
    if (!chunk) throw DuckyError("ducky: could not allocate an appender chunk");
    for (int64_t offset = 0; offset < n_rows; offset += static_cast<int64_t>(vec_size)) {
        idx_t this_n = std::min(vec_size, static_cast<idx_t>(n_rows - offset));

        duckdb_data_chunk_reset(chunk);
        duckdb_data_chunk_set_size(chunk, this_n);

        for (idx_t k = 0; k < static_cast<idx_t>(present.size()); ++k) {
            idx_t i = present[k];
            duckdb_vector vec = duckdb_data_chunk_get_vector(chunk, k);
            size_t elem_size = typespec_for(type_ids_[i])->size;  // checked above
            const uint8_t* src = static_cast<const uint8_t*>(arrays[i].data());
            std::memcpy(duckdb_vector_get_data(vec), src + offset * elem_size, this_n * elem_size);

            if (mask_present[i]) {
                duckdb_vector_ensure_validity_writable(vec);
                uint64_t* validity = duckdb_vector_get_validity(vec);
                // bool and uint8 masks are both one byte per row.
                const uint8_t* m = static_cast<const uint8_t*>(masks[i].data());
                for (idx_t r = 0; r < this_n; ++r) {
                    duckdb_validity_set_row_validity(validity, r, m[offset + r] != 0);
                }
            }
        }

        duckdb_state state;
        {
            // Appending can flush a full buffer (see the constructor).
            ScopedGilRelease release;
            state = duckdb_append_data_chunk(handle_, chunk);
        }
        if (state == DuckDBError) {
            duckdb_destroy_data_chunk(&chunk);
            check_state(state, "append_data_chunk failed");
        }
    }
    duckdb_destroy_data_chunk(&chunk);
}

void Appender::append_arrow(nb::object source) {
    auto lock = lock_open();
    duckdb_connection con = connection_->connection;
    if (!con) throw DuckyError("ducky: the appender's connection is closed");

    // duckdb_data_chunk_from_arrow takes the array's buffers.
    // Its release is nulled so the caller's guard or capsule does not free them again.
    auto append_rows = [&](duckdb_arrow_converted_schema converted, ArrowArray* array) {
        duckdb_data_chunk chunk = nullptr;
        if (auto err = arrow_error(duckdb_data_chunk_from_arrow(con, array, converted, &chunk))) {
            if (chunk) duckdb_destroy_data_chunk(&chunk);
            throw DuckyError("ducky: failed to convert Arrow data to a DuckDB chunk: " + *err);
        }
        array->release = nullptr;
        duckdb_state st = duckdb_append_data_chunk(handle_, chunk);
        duckdb_destroy_data_chunk(&chunk);
        check_state(st, "appending an Arrow batch failed");
    };
    // Appending a chunk that needs a cast goes through a vector-size buffer.
    // A longer batch therefore goes in as zero-copy windows of at most duckdb_vector_size() rows.
    auto append_batch = [&](duckdb_arrow_converted_schema converted, ArrowArray* array) {
        // Appending can flush a full buffer (see the constructor).
        ScopedGilRelease release;
        idx_t rows = static_cast<idx_t>(array->length);
        idx_t window = duckdb_vector_size();
        if (rows <= window) {
            append_rows(converted, array);
            return;
        }
        std::shared_ptr<ArrowArray> batch = share_batch(*array);
        for (idx_t offset = 0; offset < rows; offset += window) {
            ArrowArray view = window_of(batch, offset, std::min(window, rows - offset));
            ArrayRelease view_guard{&view};
            append_rows(converted, &view);
        }
    };

    if (nb::hasattr(source, "__arrow_c_stream__")) {
        // The capsule owns the stream, but its schema and batches are ours, hence the guards below.
        nb::object capsule = source.attr("__arrow_c_stream__")();
        auto* stream = static_cast<ArrowArrayStream*>(
            PyCapsule_GetPointer(capsule.ptr(), "arrow_array_stream"));
        if (!stream) {
            PyErr_Clear();
            throw DuckyError(
                "ducky: __arrow_c_stream__ did not return an 'arrow_array_stream' capsule");
        }

        ArrowSchema schema{};
        if (stream->get_schema(stream, &schema) != 0) {
            const char* m = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
            throw DuckyError(std::string("ducky: Arrow stream get_schema failed") +
                             (m ? std::string(": ") + m : ""));
        }
        SchemaRelease schema_guard{&schema};

        ConvertedSchemaRelease conv;
        if (auto err = arrow_error(duckdb_schema_from_arrow(con, &schema, &conv.schema))) {
            throw DuckyError("ducky: failed to convert the Arrow schema: " + *err);
        }

        for (;;) {
            ArrowArray array{};
            if (stream->get_next(stream, &array) != 0) {
                const char* m = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
                throw DuckyError(std::string("ducky: Arrow stream get_next failed") +
                                 (m ? std::string(": ") + m : ""));
            }
            if (!array.release) break;  // end of stream
            ArrayRelease array_guard{&array};
            append_batch(conv.schema, &array);
        }
    } else if (nb::hasattr(source, "__arrow_c_array__")) {
        // No guards here: the schema and array capsules release their structs when `pair` drops.
        // append_batch nulls the array's release once it has consumed it, which the capsule honors.
        nb::tuple pair = nb::cast<nb::tuple>(source.attr("__arrow_c_array__")());
        auto* schema =
            static_cast<ArrowSchema*>(PyCapsule_GetPointer(pair[0].ptr(), "arrow_schema"));
        auto* array = static_cast<ArrowArray*>(PyCapsule_GetPointer(pair[1].ptr(), "arrow_array"));
        if (!schema || !array) {
            PyErr_Clear();
            throw DuckyError("ducky: __arrow_c_array__ did not return (schema, array) capsules");
        }
        ConvertedSchemaRelease conv;
        if (auto err = arrow_error(duckdb_schema_from_arrow(con, schema, &conv.schema))) {
            throw DuckyError("ducky: failed to convert the Arrow schema: " + *err);
        }
        append_batch(conv.schema, array);
    } else {
        throw DuckyError(
            "ducky: append_arrow() needs an object implementing the Arrow PyCapsule interface "
            "(__arrow_c_stream__ or __arrow_c_array__)");
    }
}

}  // namespace ducky
