#include "parameters.hpp"

#include <datetime.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

namespace {

struct BindTypes {
    nb::type_object decimal;          // decimal.Decimal
    nb::type_object uuid;             // uuid.UUID
    nb::object epoch_utc;             // datetime(1970, 1, 1, tzinfo=timezone.utc)
    nb::object int128_min;            // -2**127
    nb::object int128_max_plus_one;   // 2**127
    nb::object uint128_max_plus_one;  // 2**128
    nb::object mask64;                // 2**64 - 1
};

const BindTypes& bind_types() {
    static std::atomic<BindTypes*> cached{nullptr};
    static nb::ft_mutex mu;
    return cached_singleton(cached, mu, [] {
        // PyDateTime_IMPORT primes PyDateTimeAPI for this TU.
        if (!PyDateTimeAPI) PyDateTime_IMPORT;
        nb::module_ dt = nb::module_::import_("datetime");
        nb::object utc = dt.attr("timezone").attr("utc");
        nb::object epoch_utc = dt.attr("datetime")(1970, 1, 1, 0, 0, 0, 0, utc);
        nb::object two_pow_127 = nb::int_(1).attr("__lshift__")(127);
        nb::object two_pow_128 = nb::int_(1).attr("__lshift__")(128);
        nb::object mask64 = nb::int_(1).attr("__lshift__")(64).attr("__sub__")(nb::int_(1));
        return BindTypes{
            nb::module_::import_("decimal").attr("Decimal"),
            nb::module_::import_("uuid").attr("UUID"),
            std::move(epoch_utc),
            two_pow_127.attr("__neg__")(),
            std::move(two_pow_127),
            std::move(two_pow_128),
            std::move(mask64),
        };
    });
}

nb::object steal_or_throw(PyObject* obj) {
    if (!obj) throw nb::python_error();
    return nb::steal(obj);
}

// The halves of a 128-bit integer in two's complement.
struct Int128 {
    uint64_t lo;
    uint64_t hi;
};

// Raises DuckyError outside [-2^127, 2^127) when signed and [0, 2^128) when not.
Int128 py_long_to_int128(nb::handle value, bool is_signed) {
    const BindTypes& T = bind_types();
    PyObject* v = value.ptr();
    if (is_signed) {
        if (PyObject_RichCompareBool(v, T.int128_min.ptr(), Py_LT) == 1 ||
            PyObject_RichCompareBool(v, T.int128_max_plus_one.ptr(), Py_GE) == 1) {
            throw DuckyError("ducky: integer overflows HUGEINT (128-bit signed)");
        }
    } else {
        if (PyObject_RichCompareBool(v, nb::int_(0).ptr(), Py_LT) == 1 ||
            PyObject_RichCompareBool(v, T.uint128_max_plus_one.ptr(), Py_GE) == 1) {
            throw DuckyError("ducky: integer overflows UHUGEINT (128-bit unsigned)");
        }
    }

    // N-bit two's complement is value mod 2^N, and Python's % returns the positive residue.
    nb::object wrapped = nb::borrow(value).attr("__mod__")(T.uint128_max_plus_one);
    return Int128{nb::cast<uint64_t>(wrapped.attr("__and__")(T.mask64)),
                  nb::cast<uint64_t>(wrapped.attr("__rshift__")(nb::int_(64)))};
}

int64_t aware_datetime_to_utc_micros(nb::handle value) {
    nb::object delta = nb::borrow(value) - bind_types().epoch_utc;  // datetime.timedelta
    PyObject* d = delta.ptr();
    int64_t days = PyDateTime_DELTA_GET_DAYS(d);
    int64_t seconds = PyDateTime_DELTA_GET_SECONDS(d);
    int64_t micros = PyDateTime_DELTA_GET_MICROSECONDS(d);
    return ((days * 86400) + seconds) * 1000000 + micros;
}

// nullopt for NaN and infinities, which no DECIMAL holds.
std::optional<duckdb_decimal> decimal_parts(nb::handle value, idx_t idx) {
    nb::object parts = value.attr("as_tuple")();
    nb::object exponent = parts.attr("exponent");
    if (!nb::isinstance<nb::int_>(exponent)) return std::nullopt;  // 'n', 'N' or 'F'
    // Uses the exact digits, since Decimal arithmetic rounds to the context precision (default 28).
    int64_t exp = nb::cast<int64_t>(exponent);
    std::string digits;
    for (nb::handle d : parts.attr("digits")) {
        digits.push_back(static_cast<char>('0' + nb::cast<int>(d)));
    }
    // Decimal.as_tuple() has no leading zeros except for zero itself.
    if (digits == "0" && exp > 0) exp = 0;
    int64_t scale = exp < 0 ? -exp : 0;
    int64_t width =
        std::max(scale, static_cast<int64_t>(digits.size()) + std::max<int64_t>(exp, 0));
    if (width > 38) {
        throw DuckyError("ducky: Decimal parameter at position " + std::to_string(idx) + " needs " +
                         std::to_string(width) + " digits; DuckDB DECIMAL holds at most 38");
    }
    if (exp > 0) digits.append(static_cast<size_t>(exp), '0');
    nb::object unscaled = steal_or_throw(PyLong_FromString(digits.c_str(), nullptr, 10));
    if (nb::cast<int>(parts.attr("sign"))) {
        unscaled = steal_or_throw(PyNumber_Negative(unscaled.ptr()));
    }
    Int128 parts128 = py_long_to_int128(unscaled, /*is_signed=*/true);
    return duckdb_decimal{static_cast<uint8_t>(width), static_cast<uint8_t>(scale),
                          duckdb_hugeint{parts128.lo, static_cast<int64_t>(parts128.hi)}};
}

// The untyped NULL's type, which only parsing "NULL" creates.
// Parsing takes the client context lock and runs a transaction, too much for every None bound.
// A logical type handle belongs to no database, so the first one made serves the process.
duckdb_v2_logical_type_handle sqlnull_type(duckdb_v2_factory_handle factory) {
    static std::atomic<duckdb_v2_logical_type_handle> cached{nullptr};
    if (duckdb_v2_logical_type_handle type = cached.load()) return type;
    V2LogicalType built = v2_parse_type(factory, "NULL");
    duckdb_v2_logical_type_handle expected = nullptr;
    // Another thread's may have won, and then ours goes.
    if (cached.compare_exchange_strong(expected, built.get())) return built.release();
    return expected;
}

// Whether a type of this id is the same type wherever it occurs, having no parameters.
bool is_plain_type(DUCKDB_V2_LOGICAL_TYPE_ID id) {
    switch (id) {
        case DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER:
        case DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_HUGEINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UHUGEINT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT:
        case DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE:
        case DUCKDB_V2_LOGICAL_TYPE_ID_VARCHAR:
        case DUCKDB_V2_LOGICAL_TYPE_ID_BLOB:
        case DUCKDB_V2_LOGICAL_TYPE_ID_DATE:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIME:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP:
        case DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ:
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTERVAL:
        case DUCKDB_V2_LOGICAL_TYPE_ID_UUID:
            return true;
        default:
            return false;
    }
}

// The type all of `values` have, if they share a plain one. Empty otherwise.
// Stating a list's element type saves DuckDB from combining the types of all its elements, which
// costs more for each element than creating its value.
V2LogicalType shared_plain_type(const V2Values& values) {
    V2LogicalType shared;
    DUCKDB_V2_LOGICAL_TYPE_ID shared_id = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
    for (size_t i = 0; i < values.size(); ++i) {
        V2LogicalType type;
        DUCKDB_V2_LOGICAL_TYPE_ID id = DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
        if (duckdb_v2_value_get_logical_type(values[i], type.out(), nullptr) !=
                DUCKDB_V2_ERROR_NONE ||
            duckdb_v2_logical_type_get_id(type.get(), &id, nullptr) != DUCKDB_V2_ERROR_NONE) {
            return V2LogicalType();
        }
        if (i == 0) {
            if (!is_plain_type(id)) return V2LogicalType();
            shared = std::move(type);
            shared_id = id;
        } else if (id != shared_id) {
            return V2LogicalType();
        }
    }
    return shared;
}

// One value being created: the handle the C API fills and the error it reports.
class Binding {
   public:
    // `idx` is the parameter's 1-based position, for the error.
    explicit Binding(idx_t idx) : idx_(idx) {}

    duckdb_v2_value_handle* out() { return &out_; }
    duckdb_v2_error_info_handle* err() { return err_.out(); }
    // The value a create call made, or its error.
    V2Value made(DUCKDB_V2_ERROR code) {
        V2Value value(out_);
        out_ = nullptr;
        // The message is built only for a failure, since this runs for every value bound.
        if (code != DUCKDB_V2_ERROR_NONE) {
            err_.check(code, "ducky: failed to bind parameter " + std::to_string(idx_) + ": ");
        }
        return value;
    }

   private:
    idx_t idx_;
    duckdb_v2_value_handle out_ = nullptr;
    V2Error err_;
};

}  // namespace

V2Parameters::V2Parameters(duckdb_v2_factory_handle factory, nb::handle parameters,
                           const V2Prepared* planned)
    : factory_(factory) {
    if (parameters.is_none()) return;
    auto planned_type = [&](const std::string& key) {
        return planned ? planned->planned_type(key) : DUCKDB_V2_LOGICAL_TYPE_ID_INVALID;
    };
    idx_t idx = 0;
    if (nb::isinstance<nb::dict>(parameters)) {
        for (auto [k, v] : nb::borrow<nb::dict>(parameters)) {
            names_.push_back(nb::cast<std::string>(k));
            if (planned && planned->parameter_index(names_.back()) < 0) {
                throw DuckyError("ducky: unknown named parameter '" + names_.back() + "'");
            }
            values_.push_back(convert(v, ++idx, planned_type(names_.back())));
        }
        for (const std::string& name : names_) {
            name_ptrs_.push_back(name.data());
            name_lengths_.push_back(name.size());
        }
    } else {
        for (nb::handle v : parameters) {
            ++idx;
            values_.push_back(convert(v, idx, planned_type(std::to_string(idx))));
        }
    }
}

DUCKDB_V2_ERROR V2Parameters::convert_int(int64_t v, DUCKDB_V2_LOGICAL_TYPE_ID planned,
                                          duckdb_v2_value_handle* out,
                                          duckdb_v2_error_info_handle* err) {
    switch (planned) {
        case DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT:
            if (v >= INT8_MIN && v <= INT8_MAX) {
                return duckdb_v2_value_create_tinyint(factory_, static_cast<int8_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT:
            if (v >= INT16_MIN && v <= INT16_MAX) {
                return duckdb_v2_value_create_smallint(factory_, static_cast<int16_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER:
            if (v >= INT32_MIN && v <= INT32_MAX) {
                return duckdb_v2_value_create_int(factory_, static_cast<int32_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT:
            if (v >= 0 && v <= UINT8_MAX) {
                return duckdb_v2_value_create_utinyint(factory_, static_cast<uint8_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT:
            if (v >= 0 && v <= UINT16_MAX) {
                return duckdb_v2_value_create_usmallint(factory_, static_cast<uint16_t>(v), out,
                                                        err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER:
            if (v >= 0 && v <= static_cast<int64_t>(UINT32_MAX)) {
                return duckdb_v2_value_create_uint(factory_, static_cast<uint32_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT:
            if (v >= 0) {
                return duckdb_v2_value_create_ubigint(factory_, static_cast<uint64_t>(v), out, err);
            }
            break;
        case DUCKDB_V2_LOGICAL_TYPE_ID_HUGEINT: {
            // Any int64 fits, sign-extended into the upper half.
            duckdb_v2_hugeint_t h{static_cast<uint64_t>(v),
                                  v < 0 ? static_cast<int64_t>(-1) : static_cast<int64_t>(0)};
            return duckdb_v2_value_create_hugeint(factory_, &h, out, err);
        }
        default:
            // BIGINT, an unresolved type, and types a BIGINT is cast into (DECIMAL, DOUBLE, ...).
            break;
    }
    return duckdb_v2_value_create_bigint(factory_, v, out, err);
}

V2Value V2Parameters::convert_none(idx_t idx, DUCKDB_V2_LOGICAL_TYPE_ID planned) {
    Binding b(idx);
    // A NULL of the type the plan assumed lets the plan be reused, as for ints and floats.
    // An untyped NULL makes DuckDB bind the statement again, which doubles a small INSERT.
    // Types that need parameters (DECIMAL, LIST) have no type by id, so they stay untyped.
    V2LogicalType typed;
    if (planned != DUCKDB_V2_LOGICAL_TYPE_ID_INVALID &&
        duckdb_v2_factory_create_type_from_id(factory_, planned, nullptr, nullptr, nullptr, 0,
                                              typed.out(), nullptr) == DUCKDB_V2_ERROR_NONE &&
        typed) {
        return b.made(duckdb_v2_value_create_null(factory_, typed.get(), b.out(), b.err()));
    }
    // Untyped, as duckdb_bind_null binds it, since no type id creates SQLNULL.
    return b.made(duckdb_v2_value_create_null(factory_, sqlnull_type(factory_), b.out(), b.err()));
}

V2Value V2Parameters::convert_integer(nb::handle value, idx_t idx,
                                      DUCKDB_V2_LOGICAL_TYPE_ID planned) {
    Binding b(idx);
    int64_t v = PyLong_AsLongLong(value.ptr());
    if (v != -1 || !PyErr_Occurred()) {
        return b.made(convert_int(v, planned, b.out(), b.err()));
    }
    PyErr_Clear();
    bool negative = PyObject_RichCompareBool(value.ptr(), nb::int_(0).ptr(), Py_LT) == 1;
    Int128 wide = py_long_to_int128(value, /*is_signed=*/negative);
    if (negative) {
        duckdb_v2_hugeint_t h{wide.lo, static_cast<int64_t>(wide.hi)};
        return b.made(duckdb_v2_value_create_hugeint(factory_, &h, b.out(), b.err()));
    }
    duckdb_v2_uhugeint_t h{wide.lo, wide.hi};
    return b.made(duckdb_v2_value_create_uhugeint(factory_, &h, b.out(), b.err()));
}

// A datetime, date, time or timedelta.
V2Value V2Parameters::convert_temporal(nb::handle value, idx_t idx) {
    // datetime.datetime is a subclass of datetime.date, so it is checked first.
    PyObject* raw = value.ptr();
    Binding b(idx);
    if (PyDateTime_Check(raw)) {
        if (!value.attr("tzinfo").is_none()) {
            return b.made(duckdb_v2_value_create_timestamp_tz(
                factory_, aware_datetime_to_utc_micros(value), b.out(), b.err()));
        }
        duckdb_timestamp_struct s{};
        s.date.year = PyDateTime_GET_YEAR(raw);
        s.date.month = static_cast<int8_t>(PyDateTime_GET_MONTH(raw));
        s.date.day = static_cast<int8_t>(PyDateTime_GET_DAY(raw));
        s.time.hour = static_cast<int8_t>(PyDateTime_DATE_GET_HOUR(raw));
        s.time.min = static_cast<int8_t>(PyDateTime_DATE_GET_MINUTE(raw));
        s.time.sec = static_cast<int8_t>(PyDateTime_DATE_GET_SECOND(raw));
        s.time.micros = PyDateTime_DATE_GET_MICROSECOND(raw);
        return b.made(duckdb_v2_value_create_timestamp(factory_, duckdb_to_timestamp(s).micros,
                                                       b.out(), b.err()));
    }
    if (PyDate_Check(raw)) {
        duckdb_date_struct s{};
        s.year = PyDateTime_GET_YEAR(raw);
        s.month = static_cast<int8_t>(PyDateTime_GET_MONTH(raw));
        s.day = static_cast<int8_t>(PyDateTime_GET_DAY(raw));
        return b.made(
            duckdb_v2_value_create_date(factory_, duckdb_to_date(s).days, b.out(), b.err()));
    }
    if (PyTime_Check(raw)) {
        duckdb_time_struct s{};
        s.hour = static_cast<int8_t>(PyDateTime_TIME_GET_HOUR(raw));
        s.min = static_cast<int8_t>(PyDateTime_TIME_GET_MINUTE(raw));
        s.sec = static_cast<int8_t>(PyDateTime_TIME_GET_SECOND(raw));
        s.micros = PyDateTime_TIME_GET_MICROSECOND(raw);
        nb::object offset = value.attr("utcoffset")();
        if (!offset.is_none()) {
            // An aware time keeps its offset as TIME WITH TIME ZONE.
            if (!PyDelta_Check(offset.ptr()) || PyDateTime_DELTA_GET_MICROSECONDS(offset.ptr())) {
                throw DuckyError("ducky: TIME WITH TIME ZONE requires a whole-second offset");
            }
            int64_t seconds = int64_t{PyDateTime_DELTA_GET_DAYS(offset.ptr())} * 86400 +
                              PyDateTime_DELTA_GET_SECONDS(offset.ptr());
            if (seconds <= -16 * 3600 || seconds >= 16 * 3600) {
                throw DuckyError("ducky: TIME WITH TIME ZONE offset exceeds 15:59:59");
            }
            return b.made(duckdb_v2_value_create_time_tz(
                factory_,
                duckdb_create_time_tz(duckdb_to_time(s).micros, static_cast<int32_t>(seconds)).bits,
                b.out(), b.err()));
        }
        return b.made(
            duckdb_v2_value_create_time(factory_, duckdb_to_time(s).micros, b.out(), b.err()));
    }
    int64_t seconds = PyDateTime_DELTA_GET_SECONDS(raw);
    duckdb_v2_interval_t iv{0, PyDateTime_DELTA_GET_DAYS(raw),
                            seconds * 1000000 + PyDateTime_DELTA_GET_MICROSECONDS(raw)};
    return b.made(duckdb_v2_value_create_interval(factory_, &iv, b.out(), b.err()));
}

// DuckDB picks the elements' common type, as it does for a SQL list literal.
V2Value V2Parameters::convert_list(nb::handle value, idx_t idx) {
    Binding b(idx);
    V2Values children;
    for (nb::handle item : value) {
        children.push_back(convert(item, idx, DUCKDB_V2_LOGICAL_TYPE_ID_INVALID));
    }
    // An empty list has no element to take its type from.
    V2LogicalType shared = shared_plain_type(children);
    duckdb_v2_logical_type_handle child_type = shared.get();
    if (children.empty()) child_type = sqlnull_type(factory_);  // borrowed
    return b.made(duckdb_v2_value_create_list(
        factory_, child_type, children.empty() ? nullptr : children.data(),
        static_cast<idx_t>(children.size()), b.out(), b.err()));
}

// A dict binds as a STRUCT.
V2Value V2Parameters::convert_struct(nb::handle value, idx_t idx) {
    Binding b(idx);
    std::vector<std::string> names;
    V2Values children;
    for (auto [key, item] : nb::borrow<nb::dict>(value)) {
        if (!nb::isinstance<nb::str>(key)) {
            throw DuckyError(
                "ducky: a dict parameter binds as a STRUCT and needs str keys "
                "(position " +
                std::to_string(idx) + ")");
        }
        names.push_back(nb::cast<std::string>(key));
        children.push_back(convert(item, idx, DUCKDB_V2_LOGICAL_TYPE_ID_INVALID));
    }
    std::vector<const char*> name_ptrs;
    std::vector<idx_t> name_lengths;
    for (const std::string& name : names) {
        name_ptrs.push_back(name.data());
        name_lengths.push_back(static_cast<idx_t>(name.size()));
    }
    bool empty = names.empty();
    return b.made(duckdb_v2_value_create_struct(
        factory_, empty ? nullptr : name_ptrs.data(), empty ? nullptr : name_lengths.data(),
        empty ? nullptr : children.data(), static_cast<idx_t>(names.size()), b.out(), b.err()));
}

V2Value V2Parameters::convert(nb::handle value, idx_t idx, DUCKDB_V2_LOGICAL_TYPE_ID planned) {
    if (value.is_none()) return convert_none(idx, planned);
    const BindTypes& T = bind_types();
    Binding b(idx);
    if (nb::isinstance<nb::bool_>(value)) {
        return b.made(
            duckdb_v2_value_create_bool(factory_, nb::cast<bool>(value), b.out(), b.err()));
    }
    if (nb::isinstance<nb::int_>(value)) return convert_integer(value, idx, planned);
    if (nb::isinstance<nb::float_>(value)) {
        double v = nb::cast<double>(value);
        if (planned == DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT) {
            return b.made(
                duckdb_v2_value_create_float(factory_, static_cast<float>(v), b.out(), b.err()));
        }
        return b.made(duckdb_v2_value_create_double(factory_, v, b.out(), b.err()));
    }
    if (nb::isinstance<nb::str>(value)) {
        Py_ssize_t size = 0;
        const char* data = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
        if (!data) throw nb::python_error();
        return b.made(duckdb_v2_value_create_varchar(factory_, data, static_cast<idx_t>(size),
                                                     b.out(), b.err()));
    }
    if (nb::isinstance<nb::bytes>(value)) {
        char* data = nullptr;
        Py_ssize_t size = 0;
        if (PyBytes_AsStringAndSize(value.ptr(), &data, &size) != 0) throw nb::python_error();
        return b.made(duckdb_v2_value_create_blob(factory_, data, static_cast<idx_t>(size), b.out(),
                                                  b.err()));
    }
    PyObject* raw = value.ptr();
    if (PyDate_Check(raw) || PyTime_Check(raw) || PyDelta_Check(raw)) {
        return convert_temporal(value, idx);
    }
    if (nb::isinstance(value, T.decimal)) {
        std::optional<duckdb_decimal> d = decimal_parts(value, idx);
        if (!d) {
            return b.made(duckdb_v2_value_create_double(
                factory_, nb::cast<double>(nb::float_(value)), b.out(), b.err()));
        }
        duckdb_v2_hugeint_t h{d->value.lower, d->value.upper};
        return b.made(
            duckdb_v2_value_create_decimal(factory_, &h, d->width, d->scale, b.out(), b.err()));
    }
    if (nb::isinstance(value, T.uuid)) {
        // UUID.int is unsigned, but storage flips its top bit so UUIDs sort as signed integers.
        Int128 id = py_long_to_int128(value.attr("int"), /*is_signed=*/false);
        duckdb_v2_hugeint_t h{id.lo,
                              static_cast<int64_t>(id.hi ^ (static_cast<uint64_t>(1) << 63))};
        return b.made(duckdb_v2_value_create_uuid(factory_, &h, b.out(), b.err()));
    }
    // Track only the active path. Siblings may share the same list, and
    // conversion hooks can recurse even without a container cycle.
    if (ancestors_.size() >= 128) throw DuckyError("ducky: parameter nesting exceeds 128 levels");
    if (std::find(ancestors_.begin(), ancestors_.end(), raw) != ancestors_.end()) {
        throw DuckyError("ducky: cyclic parameter at position " + std::to_string(idx));
    }
    ancestors_.push_back(raw);
    struct PopAncestor {
        std::vector<PyObject*>& path;
        ~PopAncestor() { path.pop_back(); }
    } pop{ancestors_};
    if (nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value)) {
        return convert_list(value, idx);
    }
    if (nb::isinstance<nb::dict>(value)) return convert_struct(value, idx);
    // .item() below only unboxes scalars, so an array goes through tolist().
    if (nb::hasattr(value, "tolist") && nb::hasattr(value, "ndim") &&
        nb::cast<int>(value.attr("ndim")) > 0) {
        return convert(value.attr("tolist")(), idx, planned);
    }
    // Unbox NumPy scalars.
    if (nb::hasattr(value, "item")) {
        nb::object item;
        try {
            item = value.attr("item")();
        } catch (...) {
            item = nb::object();
        }
        if (item && item.type().ptr() != value.type().ptr()) return convert(item, idx, planned);
    }

    throw DuckyError(std::string("ducky: unsupported parameter type at position ") +
                     std::to_string(idx) + " (" + nb::cast<std::string>(nb::str(value.type())) +
                     ")");
}

}  // namespace ducky
