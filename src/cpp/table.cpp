#include "table.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "connection.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "py_datetime.hpp"

namespace ducky {

namespace {

struct ColumnLayout {
    DUCKDB_V2_LOGICAL_TYPE_ID leaf;
    std::vector<idx_t> widths;
};

struct TableUDFContext {
    Kept factory;  // owned by the database's state, until this context goes
    std::vector<std::string> col_names;
    V2LogicalTypes col_types;
    std::vector<ColumnLayout> layouts;
};

struct TableUDFBindData {
    nb::handle factory;  // borrowed from TableUDFContext
    nb::list python_args;
};

struct TableUDFInitData {
    nb::object generator;
    bool exhausted = false;
};

// `factory` renders types without a Python counterpart as text.
nb::object value_to_python(duckdb_v2_factory_handle factory, duckdb_v2_value_handle val) {
    V2Error e;
    bool is_null = false;
    e.check(duckdb_v2_value_is_null(val, &is_null, e.out()));
    if (is_null) return nb::none();
    DUCKDB_V2_LOGICAL_TYPE_ID tid = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
    {
        V2LogicalType type;
        e.check(duckdb_v2_value_get_logical_type(val, type.out(), e.out()));
        e.check(duckdb_v2_logical_type_get_id(type.get(), &tid, e.out()));
    }

    // Reads the payload through `getter`, which converts it to its own type.
    auto get = [&](auto getter, auto out) {
        e.check(getter(val, &out, e.out()));
        return out;
    };
    switch (tid) {
        case DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN:
            return nb::bool_(get(duckdb_v2_value_get_bool, false));
        case DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT:
            return nb::int_(get(duckdb_v2_value_get_tinyint, static_cast<int8_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT:
            return nb::int_(get(duckdb_v2_value_get_smallint, static_cast<int16_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER:
            return nb::int_(get(duckdb_v2_value_get_int, static_cast<int32_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT:
            return nb::int_(get(duckdb_v2_value_get_bigint, static_cast<int64_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT:
            return nb::int_(get(duckdb_v2_value_get_utinyint, static_cast<uint8_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT:
            return nb::int_(get(duckdb_v2_value_get_usmallint, static_cast<uint16_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER:
            return nb::int_(get(duckdb_v2_value_get_uint, static_cast<uint32_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT:
            return nb::int_(get(duckdb_v2_value_get_ubigint, static_cast<uint64_t>(0)));
        case DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE:
            return nb::float_(get(duckdb_v2_value_get_double, 0.0));
        case DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR: {
            const char* text = nullptr;
            idx_t length = 0;
            e.check(duckdb_v2_value_get_varchar(val, &text, &length, e.out()));
            return nb::str(text, length);
        }
        default: {
            V2LogicalType varchar = v2_type_from_id(factory, DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR, e);
            V2Value cast;
            e.check(duckdb_v2_value_cast(factory, val, varchar.get(), cast.out(), e.out()));
            return value_to_python(factory, cast.get());
        }
    }
}

bool table_output_type_supported(DUCKDB_V2_LOGICAL_TYPE_ID t) {
    switch (t) {
        case DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER:
        case DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE:
        case DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR:
        case DUCKDB_V2_LOGICAL_TYPE_ID_BLOB:
        case DUCKDB_V2_LOGICAL_TYPE_ID_DATE:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIME:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_SEC:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_MS:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_NS:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ:
            return true;
        default:
            return false;
    }
}

// A Python 300 written to a TINYINT column must raise, not silently wrap to 44.
int64_t checked_signed(nb::handle val, int64_t lo, int64_t hi, const char* type) {
    int64_t v = nb::cast<int64_t>(val);
    if (v < lo || v > hi) {
        throw DuckyError("ducky: value " + std::to_string(v) + " out of range for " + type);
    }
    return v;
}

uint64_t checked_unsigned(nb::handle val, uint64_t hi, const char* type) {
    uint64_t v = nb::cast<uint64_t>(val);
    if (v > hi) {
        throw DuckyError("ducky: value " + std::to_string(v) + " out of range for " + type);
    }
    return v;
}

// Floor division, so instants before the epoch round towards the past.
int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

int64_t micros_to_nanos(int64_t micros) {
    if (micros > INT64_MAX / 1000 || micros < INT64_MIN / 1000) {
        throw DuckyError("ducky: datetime is out of the range of TIMESTAMP_NS");
    }
    return micros * 1000;
}

ColumnLayout column_layout(duckdb_v2_logical_type_handle type) {
    ColumnLayout layout;
    V2Error e;
    V2LogicalType child;
    e.check(duckdb_v2_logical_type_get_id(type, &layout.leaf, e.out()));
    while (layout.leaf == DUCKDB_V2_LOGICAL_TYPE_ID_ARRAY) {
        const char* name = nullptr;
        idx_t length = 0;
        V2Value element, width;
        e.check(duckdb_v2_logical_type_get_param(type, 0, &name, &length, element.out(), e.out()));
        e.check(duckdb_v2_logical_type_get_param(type, 1, &name, &length, width.out(), e.out()));
        int64_t size = 0;
        e.check(duckdb_v2_value_get_bigint(width.get(), &size, e.out()));
        layout.widths.push_back(static_cast<idx_t>(size));
        e.check(duckdb_v2_value_get_type(element.get(), child.out(), e.out()));
        type = child.get();
        e.check(duckdb_v2_logical_type_get_id(type, &layout.leaf, e.out()));
    }
    return layout;
}

struct OutColumn {
    std::unique_ptr<OutColumn> child;
    idx_t width = 0;
    duckdb_v2_vector_handle vector = nullptr;
    void* data = nullptr;
    DUCKDB_V2_LOGICAL_TYPE_ID type = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
    uint64_t* validity = nullptr;            // taken on the first NULL
    duckdb_v2_arena_handle arena = nullptr;  // taken on the first long string
};

// Sized explicitly, since the bytes may include NULs.
void write_bytes(OutColumn& col, idx_t row, const char* bytes, size_t size) {
    if (size > UINT32_MAX) throw DuckyError("ducky: string value is too long");
    duckdb_v2_bytes& out = (static_cast<duckdb_v2_bytes*>(col.data))[row];
    if (size <= DUCKDB_V2_BYTES_INLINE_LENGTH) {
        out.value.inlined.length = static_cast<uint32_t>(size);
        std::memset(out.value.inlined.inlined, 0, sizeof(out.value.inlined.inlined));
        std::memcpy(out.value.inlined.inlined, bytes, size);
        return;
    }
    V2Error e;
    if (!col.arena) e.check(duckdb_v2_vector_get_arena(col.vector, &col.arena, e.out()));
    uint8_t* stored = nullptr;
    e.check(duckdb_v2_arena_allocate(col.arena, size, &stored, e.out()));
    std::memcpy(stored, bytes, size);
    out.value.pointer.length = static_cast<uint32_t>(size);
    std::memcpy(out.value.pointer.prefix, bytes, sizeof(out.value.pointer.prefix));
    out.value.pointer.ptr = reinterpret_cast<char*>(stored);
}

void write_column_value(OutColumn& col, idx_t row, nb::handle val) {
    if (col.child) {
        // A NULL parent also needs NULL children, including for nested arrays.
        if (val.is_none()) {
            set_row_null(col.vector, col.validity, row);
        } else if (!PySequence_Check(val.ptr()) || PyUnicode_Check(val.ptr()) ||
                   PyBytes_Check(val.ptr()) || nb::len(val) != col.width) {
            throw DuckyError("ducky: expected ARRAY of length " + std::to_string(col.width));
        }
        for (idx_t i = 0; i < col.width; ++i) {
            if (val.is_none())
                write_column_value(*col.child, row * col.width + i, val);
            else
                write_column_value(*col.child, row * col.width + i, val[i]);
        }
        return;
    }
    if (val.is_none()) {
        set_row_null(col.vector, col.validity, row);
        return;
    }

    if (col.type == DUCKDB_V2_LOGICAL_TYPE_ID_BLOB) {
        nb::bytes b = nb::cast<nb::bytes>(val);
        write_bytes(col, row, b.c_str(), b.size());
        return;
    }
    if (col.type == DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR) {
        // PyUnicode's cached UTF-8 buffer saves a copy.
        if (!nb::isinstance<nb::str>(val)) {
            throw DuckyError("ducky: expected str for VARCHAR column");
        }
        Py_ssize_t size = 0;
        const char* s = PyUnicode_AsUTF8AndSize(val.ptr(), &size);
        if (!s) throw nb::python_error();
        write_bytes(col, row, s, static_cast<size_t>(size));
        return;
    }

    void* data = col.data;
    switch (col.type) {
        case DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN:
            (static_cast<bool*>(data))[row] = nb::cast<bool>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT:
            (static_cast<int8_t*>(data))[row] =
                static_cast<int8_t>(checked_signed(val, INT8_MIN, INT8_MAX, "TINYINT"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT:
            (static_cast<int16_t*>(data))[row] =
                static_cast<int16_t>(checked_signed(val, INT16_MIN, INT16_MAX, "SMALLINT"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER:
            (static_cast<int32_t*>(data))[row] =
                static_cast<int32_t>(checked_signed(val, INT32_MIN, INT32_MAX, "INTEGER"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT:
            (static_cast<int64_t*>(data))[row] = nb::cast<int64_t>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT:
            (static_cast<uint8_t*>(data))[row] =
                static_cast<uint8_t>(checked_unsigned(val, UINT8_MAX, "UTINYINT"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT:
            (static_cast<uint16_t*>(data))[row] =
                static_cast<uint16_t>(checked_unsigned(val, UINT16_MAX, "USMALLINT"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER:
            (static_cast<uint32_t*>(data))[row] =
                static_cast<uint32_t>(checked_unsigned(val, UINT32_MAX, "UINTEGER"));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT:
            (static_cast<uint64_t*>(data))[row] = nb::cast<uint64_t>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT:
            (static_cast<float*>(data))[row] = static_cast<float>(nb::cast<double>(val));
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE:
            (static_cast<double*>(data))[row] = nb::cast<double>(val);
            break;
        // Temporal columns accept the matching datetime object or the raw integer storage value.
        // That value is days for DATE and the timestamp's native unit otherwise.
        // datetime.datetime is a date subclass, so DATE excludes it instead of truncating its time.
        case DUCKDB_V2_LOGICAL_TYPE_ID_DATE: {
            PyObject* raw = val.ptr();
            if (PyDate_Check(raw) && !PyDateTime_Check(raw)) {
                (static_cast<int32_t*>(data))[row] = pydt::date_to_duckdb(raw).days;
            } else {
                (static_cast<int32_t*>(data))[row] =
                    static_cast<int32_t>(checked_signed(val, INT32_MIN, INT32_MAX, "DATE"));
            }
            break;
        }
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIME: {
            PyObject* raw = val.ptr();
            if (PyTime_Check(raw)) {
                (static_cast<int64_t*>(data))[row] = pydt::time_to_duckdb(raw).micros;
            } else {
                (static_cast<int64_t*>(data))[row] = nb::cast<int64_t>(val);
            }
            break;
        }
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ:
            (static_cast<int64_t*>(data))[row] = PyDateTime_Check(val.ptr())
                                                     ? pydt::datetime_to_micros(val)
                                                     : nb::cast<int64_t>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_SEC:
            (static_cast<int64_t*>(data))[row] =
                PyDateTime_Check(val.ptr()) ? floor_div(pydt::datetime_to_micros(val), 1000000)
                                            : nb::cast<int64_t>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_MS:
            (static_cast<int64_t*>(data))[row] =
                PyDateTime_Check(val.ptr()) ? floor_div(pydt::datetime_to_micros(val), 1000)
                                            : nb::cast<int64_t>(val);
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_NS:
            (static_cast<int64_t*>(data))[row] =
                PyDateTime_Check(val.ptr()) ? micros_to_nanos(pydt::datetime_to_micros(val))
                                            : nb::cast<int64_t>(val);
            break;
        default:
            // Unreachable: create_table_function rejects unsupported column types at registration.
            throw DuckyError("ducky: table function column type is not supported");
    }
}

void table_bind(duckdb_v2_function_bind_info_handle info,
                duckdb_v2_table_function_bind_info_handle result, duckdb_v2_context_handle context,
                duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report(err, [&] {
        V2Error e;
        void* user_data = nullptr;
        e.check(duckdb_v2_function_bind_get_user_data(info, &user_data, e.out()));
        auto* ctx = static_cast<TableUDFContext*>(user_data);
        duckdb_v2_factory_handle factory = nullptr;
        e.check(duckdb_v2_context_get_factory(context, &factory, e.out()));

        idx_t n_params = 0;
        e.check(duckdb_v2_function_bind_get_arg_count(info, &n_params, nullptr, nullptr, nullptr,
                                                      e.out()));
        nb::list python_args;
        for (idx_t i = 0; i < n_params; ++i) {
            V2Value val;
            e.check(duckdb_v2_function_bind_get_arg_value(info, i, val.out(), e.out()));
            python_args.append(value_to_python(factory, val.get()));
        }

        for (size_t i = 0; i < ctx->col_names.size(); ++i) {
            const std::string& col_name = ctx->col_names[i];
            e.check(duckdb_v2_table_function_bind_add_result_column(
                result, col_name.data(), col_name.size(), ctx->col_types[i], e.out()));
        }

        auto bd =
            std::make_unique<TableUDFBindData>(TableUDFBindData{ctx->factory.get(), python_args});
        v2_set_owned(&duckdb_v2_function_bind_set_bind_data, info, std::move(bd), e);
    });
}

void table_init(duckdb_v2_data_source_init_global_info_handle info,
                duckdb_v2_context_handle context, duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report(err, [&] {
        V2Error e;
        void* bind_data = nullptr;
        e.check(duckdb_v2_data_source_init_global_get_bind_data(info, &bind_data, e.out()));
        auto* bd = static_cast<TableUDFBindData*>(bind_data);
        // Single-threaded: Python generators are not thread-safe.
        e.check(duckdb_v2_data_source_init_global_set_max_threads(info, 1, e.out()));
        // PyIter_Next needs an iterator, and a factory may return any iterable, such as a list.
        nb::object produced = bd->factory(*nb::tuple(bd->python_args));
        PyObject* iterator = PyObject_GetIter(produced.ptr());
        if (!iterator) throw nb::python_error();
        nb::object gen = nb::steal(iterator);
        auto id = std::make_unique<TableUDFInitData>(TableUDFInitData{std::move(gen)});
        v2_set_owned(&duckdb_v2_data_source_init_global_set_global_state, info, std::move(id), e);
    });
}

void table_main(duckdb_v2_data_source_exec_info_handle info, duckdb_v2_context_handle context,
                duckdb_v2_error_info_handle* err) {
    nb::gil_scoped_acquire gil;
    report(err, [&] {
        V2Error e;
        void* user_data = nullptr;
        void* global_state = nullptr;
        e.check(duckdb_v2_data_source_exec_get_user_data(info, &user_data, e.out()));
        e.check(duckdb_v2_data_source_exec_get_global_state(info, &global_state, e.out()));
        auto* ctx = static_cast<TableUDFContext*>(user_data);
        auto* id = static_cast<TableUDFInitData*>(global_state);
        if (id->exhausted) return;  // an empty output ends the scan

        duckdb_v2_data_chunk_handle output = nullptr;
        e.check(duckdb_v2_data_source_exec_get_output_chunk(info, &output, e.out()));
        size_t n_cols = ctx->layouts.size();
        std::vector<OutColumn> cols(n_cols);
        for (size_t c = 0; c < n_cols; ++c) {
            OutColumn* col = &cols[c];
            e.check(duckdb_v2_data_chunk_get_vector(output, c, &col->vector, e.out()));
            for (idx_t width : ctx->layouts[c].widths) {
                col->width = width;
                col->child = std::make_unique<OutColumn>();
                e.check(duckdb_v2_vector_get_child(col->vector, 0, &col->child->vector, e.out()));
                col = col->child.get();
            }
            col->type = ctx->layouts[c].leaf;
            e.check(duckdb_v2_vector_get_data_mutable(col->vector, &col->data, e.out()));
        }

        idx_t rows = 0;
        idx_t vec_size = duckdb_vector_size();
        PyObject* gen = id->generator.ptr();
        while (rows < vec_size) {
            // PyIter_Next avoids a `builtins.next` lookup and a StopIteration per row.
            // NULL without an error set means exhaustion.
            PyObject* raw = PyIter_Next(gen);
            if (!raw) {
                if (PyErr_Occurred()) throw nb::python_error();
                id->exhausted = true;
                break;
            }
            nb::object row_obj = nb::steal(raw);

            // A bare value stands for a one-column row.
            nb::tuple row;
            if (nb::isinstance<nb::tuple>(row_obj)) {
                row = nb::cast<nb::tuple>(row_obj);
            } else {
                row = nb::make_tuple(row_obj);
            }
            // row[c] below is unchecked (PyTuple_GET_ITEM) and would read past a short tuple.
            if (nb::len(row) != n_cols) {
                throw DuckyError("ducky: table function row has " + std::to_string(nb::len(row)) +
                                 " values; expected " + std::to_string(n_cols));
            }

            for (size_t c = 0; c < n_cols; ++c) write_column_value(cols[c], rows, row[c]);
            ++rows;
        }
        // The engine takes the first vector's size as the chunk's.
        if (rows > 0) e.check(duckdb_v2_vector_set_size(cols[0].vector, rows, e.out()));
    });
}

}  // namespace

void create_table_function(Connection& con, const std::string& name, nb::callable factory,
                           nb::object parameters, nb::object columns) {
    // PyDateTimeAPI is static per translation unit, and the trampolines' temporal branches use it.
    // Registration always precedes execution.
    if (!PyDateTimeAPI) PyDateTime_IMPORT;
    std::shared_ptr<DuckDBHandle> handle = con.open_handle();
    duckdb_v2_connection_handle connection = handle->connection_v2;
    V2Error err;
    duckdb_v2_factory_handle types = nullptr;
    err.check(duckdb_v2_connection_get_factory(connection, &types, err.out()));
    auto ctx = std::make_unique<TableUDFContext>();
    ctx->factory = handle->keep(factory);

    if (!nb::isinstance<nb::sequence>(parameters)) {
        throw DuckyError("ducky: table function '" + name + "': parameters must be a list");
    }
    V2LogicalTypes param_types;
    for (auto item : nb::cast<nb::sequence>(parameters)) {
        param_types.push_back(v2_parse_type(types, nb::cast<std::string>(item)));
    }

    if (!nb::isinstance<nb::dict>(columns)) {
        throw DuckyError("ducky: table function '" + name + "': columns must be a dict");
    }
    nb::dict cols = nb::cast<nb::dict>(columns);
    if (cols.size() == 0) {
        throw DuckyError("ducky: table function '" + name + "' must declare at least one column");
    }
    for (auto item : cols) {
        std::string col_name = nb::cast<std::string>(item.first);
        V2LogicalType lt = v2_parse_type(types, nb::cast<std::string>(item.second));
        auto layout = column_layout(lt.get());
        if (!table_output_type_supported(layout.leaf)) {
            throw DuckyError("ducky: table function '" + name + "': column '" + col_name +
                             "' has unsupported type " + v2_type_name(lt.get()) +
                             " (supported: BOOLEAN, [U]TINYINT..BIGINT, FLOAT, DOUBLE, VARCHAR, "
                             "BLOB, DATE, TIME, TIMESTAMP[_S/MS/NS/TZ] and fixed arrays of these)");
        }
        ctx->col_names.push_back(col_name);
        ctx->col_types.push_back(std::move(lt));
        ctx->layouts.push_back(std::move(layout));
    }

    const std::string failed = "ducky: failed to register table function '" + name + "': ";
    auto check = [&](DUCKDB_V2_ERROR code) { err.check(code, failed); };
    V2TableFunction f;
    check(duckdb_v2_table_function_create(types, f.out(), err.out()));
    check(duckdb_v2_table_function_set_name(f.get(), name.data(), name.size(), err.out()));
    duckdb_v2_function_signature_handle sig = nullptr;
    check(duckdb_v2_table_function_get_signature(f.get(), &sig, err.out()));
    for (size_t i = 0; i < param_types.size(); ++i) {
        std::string param = "arg" + std::to_string(i + 1);
        check(duckdb_v2_function_signature_add_parameter(
            sig, param.data(), param.size(), param_types[i], nullptr,
            DUCKDB_V2_FUNCTION_PARAMETER_KIND_POSITIONAL_ONLY, err.out()));
    }
    v2_set_owned(&duckdb_v2_table_function_set_user_data, f.get(), std::move(ctx), err, failed);
    check(duckdb_v2_table_function_set_bind_callback(f.get(), &table_bind, err.out()));
    // The function binds the call, and a data source holds the callbacks that scan.
    // It has no user data of its own, so its callbacks read the function's.
    V2DataSource source;
    check(duckdb_v2_data_source_create(types, source.out(), err.out()));
    check(duckdb_v2_data_source_set_init_global_callback(source.get(), &table_init, err.out()));
    check(duckdb_v2_data_source_set_exec_callback(source.get(), &table_main, err.out()));
    check(duckdb_v2_table_function_set_data_source(f.get(), source.get(), err.out()));
    check(duckdb_v2_table_function_set_projection_pushdown(f.get(), false, err.out()));

    DUCKDB_V2_ERROR code;
    {
        // Registration takes the client context lock.
        // Another thread's query may hold it while its Python callback waits for the GIL.
        ScopedGilRelease release;
        code = duckdb_v2_connection_register_table_function(connection, f.get(), err.out());
    }
    check(code);
    handle->state->invalidate_plans();
}

}  // namespace ducky
