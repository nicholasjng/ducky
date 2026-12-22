#include "result.hpp"

#include <datetime.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>

#include "arrow_abi.h"
#include "chunk.hpp"
#include "ducky.hpp"
#include "gil.hpp"
#include "result_internal.hpp"
#include "types.hpp"

namespace ducky {

using nb::literals::operator""_a;

namespace {

struct PyTypes {
    nb::object timezone_utc;    // datetime.timezone.utc
    nb::type_object timezone;   // datetime.timezone
    nb::type_object decimal;    // decimal.Decimal
    nb::object decimal_ctx;     // decimal.Context(prec=40)
    nb::type_object uuid;       // uuid.UUID
    nb::object int_from_bytes;  // int.from_bytes
    // ±infinity dates and timestamps map to the representable extremes, as in duckdb-python.
    nb::object date_min, date_max;
    nb::object datetime_min, datetime_max;
    nb::object datetime_min_utc, datetime_max_utc;
    nb::object time_max;  // datetime.time.max, for DuckDB's 24:00:00
};

const PyTypes& py_types() {
    static std::atomic<PyTypes*> cached{nullptr};
    static nb::ft_mutex mu;
    return cached_singleton(cached, mu, [] {
        if (!PyDateTimeAPI) PyDateTime_IMPORT;
        PyTypes t;
        nb::module_ datetime = nb::module_::import_("datetime");
        t.timezone = datetime.attr("timezone");
        t.timezone_utc = t.timezone.attr("utc");
        nb::module_ decimal = nb::module_::import_("decimal");
        t.decimal = decimal.attr("Decimal");
        t.decimal_ctx = decimal.attr("Context")("prec"_a = 40);
        t.uuid = nb::module_::import_("uuid").attr("UUID");
        t.int_from_bytes = nb::module_::import_("builtins").attr("int").attr("from_bytes");
        nb::object date = datetime.attr("date");
        nb::object dt = datetime.attr("datetime");
        t.date_min = date.attr("min");
        t.date_max = date.attr("max");
        t.datetime_min = dt.attr("min");
        t.datetime_max = dt.attr("max");
        t.time_max = datetime.attr("time").attr("max");
        t.datetime_min_utc = t.datetime_min.attr("replace")("tzinfo"_a = t.timezone_utc);
        t.datetime_max_utc = t.datetime_max.attr("replace")("tzinfo"_a = t.timezone_utc);
        return t;
    });
}

nb::object steal_checked(PyObject* obj) {
    if (!obj) throw nb::python_error();
    return nb::steal(obj);
}

// The high half arrives boxed, so its signedness is already decided.
nb::object combine_128(nb::object high, uint64_t low) {
    nb::object shift = steal_checked(PyLong_FromLong(64));
    nb::object hi = steal_checked(PyNumber_Lshift(high.ptr(), shift.ptr()));
    nb::object lo = steal_checked(PyLong_FromUnsignedLongLong(low));
    return steal_checked(PyNumber_Add(hi.ptr(), lo.ptr()));
}

nb::object hugeint_to_py(duckdb_hugeint value) {
    return combine_128(steal_checked(PyLong_FromLongLong(value.upper)), value.lower);
}

nb::object uhugeint_to_py(duckdb_uhugeint value) {
    return combine_128(steal_checked(PyLong_FromUnsignedLongLong(value.upper)), value.lower);
}

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

// Finite dates outside Python's range raise ValueError.
// ±infinity maps to date.min and date.max.
nb::object date_to_py(int32_t days) {
    if (!duckdb_is_finite_date(duckdb_date{days})) {
        return days > 0 ? py_types().date_max : py_types().date_min;
    }
    duckdb_date_struct s = duckdb_from_date(duckdb_date{days});
    return steal_checked(PyDate_FromDate(s.year, s.month, s.day));
}

// DuckDB allows 24:00:00, the end of the day.
// Python's nearest value is time.max.
constexpr int64_t kMicrosPerDay = 86400000000LL;

nb::object time_to_py(int64_t micros) {
    if (micros == kMicrosPerDay) return py_types().time_max;
    duckdb_time_struct s = duckdb_from_time(duckdb_time{micros});
    return steal_checked(PyTime_FromTime(s.hour, s.min, s.sec, s.micros));
}

// `timezones` caches one datetime.timezone per UTC offset.
nb::object time_tz_to_py(uint64_t bits, tsl::robin_map<int32_t, nb::object>& timezones) {
    duckdb_time_tz_struct s = duckdb_from_time_tz(duckdb_time_tz{bits});
    auto it = timezones.find(s.offset);
    if (it == timezones.end()) {
        nb::object delta = steal_checked(PyDelta_FromDSU(0, s.offset, 0));
        it = timezones.emplace(s.offset, py_types().timezone(delta)).first;
    }
    const nb::object& tz = it->second;
    if (s.time.hour == 24) return py_types().time_max.attr("replace")("tzinfo"_a = tz);
    return steal_checked(PyDateTimeAPI->Time_FromTime(
        s.time.hour, s.time.min, s.time.sec, s.time.micros, tz.ptr(), PyDateTimeAPI->TimeType));
}

// `micros` must be finite.
nb::object timestamp_micros_to_py(int64_t micros, bool utc) {
    duckdb_timestamp_struct s = duckdb_from_timestamp(duckdb_timestamp{micros});
    PyObject* tz = utc ? py_types().timezone_utc.ptr() : Py_None;
    return steal_checked(PyDateTimeAPI->DateTime_FromDateAndTime(
        s.date.year, s.date.month, s.date.day, s.time.hour, s.time.min, s.time.sec, s.time.micros,
        tz, PyDateTimeAPI->DateTimeType));
}

nb::object infinite_timestamp(int64_t raw, bool utc) {
    const PyTypes& t = py_types();
    if (raw > 0) return utc ? t.datetime_max_utc : t.datetime_max;
    return utc ? t.datetime_min_utc : t.datetime_min;
}

nb::object timestamp_to_py(int64_t micros, bool utc) {
    if (!duckdb_is_finite_timestamp(duckdb_timestamp{micros})) {
        return infinite_timestamp(micros, utc);
    }
    return timestamp_micros_to_py(micros, utc);
}

// Scaling TIMESTAMP_S and TIMESTAMP_MS to microseconds can overflow.
nb::object scaled_timestamp_to_py(int64_t value, int64_t micros_per_unit, bool finite) {
    if (!finite) return infinite_timestamp(value, false);
    if (value > std::numeric_limits<int64_t>::max() / micros_per_unit ||
        value < std::numeric_limits<int64_t>::min() / micros_per_unit) {
        throw nb::value_error("ducky: timestamp is out of the range of datetime.datetime");
    }
    return timestamp_micros_to_py(value * micros_per_unit, false);
}

nb::object timestamp_ns_to_py(int64_t nanos) {
    if (!duckdb_is_finite_timestamp_ns(duckdb_timestamp_ns{nanos})) {
        return infinite_timestamp(nanos, false);
    }
    // datetime has microsecond resolution.
    // Rounding towards negative infinity keeps instants before the epoch from moving forward.
    return timestamp_micros_to_py(floor_div(nanos, 1000), false);
}

// DuckDB flips the high bit of a UUID's int128 so signed ordering matches UUID ordering.
nb::object uuid_to_py(duckdb_hugeint value) {
    uint64_t high = static_cast<uint64_t>(value.upper) ^ (static_cast<uint64_t>(1) << 63);
    nb::object as_int = combine_128(steal_checked(PyLong_FromUnsignedLongLong(high)), value.lower);
    return py_types().uuid("int"_a = as_int);
}

nb::object decimal_to_py(void* data, idx_t row, duckdb_type internal, uint8_t scale) {
    nb::object unscaled;
    switch (internal) {
        case DUCKDB_TYPE_SMALLINT:
            unscaled = nb::int_((static_cast<int16_t*>(data))[row]);
            break;
        case DUCKDB_TYPE_INTEGER:
            unscaled = nb::int_((static_cast<int32_t*>(data))[row]);
            break;
        case DUCKDB_TYPE_BIGINT:
            unscaled = nb::int_((static_cast<int64_t*>(data))[row]);
            break;
        case DUCKDB_TYPE_HUGEINT:
            unscaled = hugeint_to_py((static_cast<duckdb_hugeint*>(data))[row]);
            break;
        default:
            throw DuckyError("ducky: unexpected DECIMAL storage type");
    }
    // scaleb shifts the decimal point exactly, and the wide context avoids rounding.
    return py_types().decimal(unscaled).attr("scaleb")(-static_cast<int>(scale),
                                                       py_types().decimal_ctx);
}

nb::object interval_to_py(duckdb_interval value) {
    // timedelta approximates one month as 30 days, unlike Arrow, which keeps the components.
    // PyDelta_FromDSU takes ints, so normalize in 64 bits first.
    int64_t seconds = floor_div(value.micros, 1000000);
    int64_t micros = value.micros - seconds * 1000000;
    int64_t days = static_cast<int64_t>(value.days) + static_cast<int64_t>(value.months) * 30 +
                   floor_div(seconds, 86400);
    seconds -= floor_div(seconds, 86400) * 86400;
    if (days < -999999999 || days > 999999999) {
        throw DuckyError("ducky: INTERVAL value overflows datetime.timedelta");
    }
    return steal_checked(PyDelta_FromDSU((int)days, (int)seconds, (int)micros));
}

idx_t enum_index(void* data, idx_t row, duckdb_type internal) {
    switch (internal) {
        case DUCKDB_TYPE_UTINYINT:
            return (static_cast<uint8_t*>(data))[row];
        case DUCKDB_TYPE_USMALLINT:
            return (static_cast<uint16_t*>(data))[row];
        case DUCKDB_TYPE_UINTEGER:
            return (static_cast<uint32_t*>(data))[row];
        default:
            return 0;
    }
}

// BIT: one byte of padding-bit count, then the bits MSB first.
// Rendered as a '0'/'1' string, as DuckDB prints it.
nb::object bit_to_py(const duckdb_string_t& value) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(
        duckdb_string_t_data(const_cast<duckdb_string_t*>(&value)));
    idx_t length = duckdb_string_t_length(value);
    if (length < 1) return nb::str("");
    idx_t padding = bytes[0];
    std::string out;
    out.reserve((length - 1) * 8);
    for (idx_t byte = 1; byte < length; ++byte) {
        for (idx_t bit = (byte == 1 ? padding : 0); bit < 8; ++bit) {
            out.push_back((bytes[byte] >> (7 - bit)) & 1 ? '1' : '0');
        }
    }
    return nb::str(out.data(), out.size());
}

// BIGNUM: a 3-byte header whose top bit is set for non-negative values, then the magnitude.
// The magnitude is big-endian, with its bytes inverted for negative values.
nb::object bignum_to_py(const duckdb_string_t& value) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(
        duckdb_string_t_data(const_cast<duckdb_string_t*>(&value)));
    idx_t length = duckdb_string_t_length(value);
    if (length < 4) throw DuckyError("ducky: malformed BIGNUM value");
    bool negative = (bytes[0] & 0x80) == 0;
    std::string magnitude(reinterpret_cast<const char*>(bytes) + 3, length - 3);
    if (negative) {
        for (char& b : magnitude) b = static_cast<char>(~static_cast<uint8_t>(b));
    }
    nb::object result =
        py_types().int_from_bytes(nb::bytes(magnitude.data(), magnitude.size()), "big");
    return negative ? steal_checked(PyNumber_Negative(result.ptr())) : result;
}

nb::object convert_value(CellDecoder& decoder, duckdb_vector vector, idx_t row);

nb::object convert_cell(CellDecoder& decoder, duckdb_vector vector, void* data, uint64_t* validity,
                        idx_t row) {
    if (validity && !duckdb_validity_row_is_valid(validity, row)) return nb::none();

    switch (decoder.type) {
        case DUCKDB_TYPE_BOOLEAN:
            return nb::cast((static_cast<bool*>(data))[row]);
        case DUCKDB_TYPE_TINYINT:
            return nb::cast((static_cast<int8_t*>(data))[row]);
        case DUCKDB_TYPE_SMALLINT:
            return nb::cast((static_cast<int16_t*>(data))[row]);
        case DUCKDB_TYPE_INTEGER:
            return nb::cast((static_cast<int32_t*>(data))[row]);
        case DUCKDB_TYPE_BIGINT:
            return nb::cast((static_cast<int64_t*>(data))[row]);
        case DUCKDB_TYPE_UTINYINT:
            return nb::cast((static_cast<uint8_t*>(data))[row]);
        case DUCKDB_TYPE_USMALLINT:
            return nb::cast((static_cast<uint16_t*>(data))[row]);
        case DUCKDB_TYPE_UINTEGER:
            return nb::cast((static_cast<uint32_t*>(data))[row]);
        case DUCKDB_TYPE_UBIGINT:
            return nb::cast((static_cast<uint64_t*>(data))[row]);
        case DUCKDB_TYPE_HUGEINT:
            return hugeint_to_py((static_cast<duckdb_hugeint*>(data))[row]);
        case DUCKDB_TYPE_UHUGEINT:
            return uhugeint_to_py((static_cast<duckdb_uhugeint*>(data))[row]);
        case DUCKDB_TYPE_FLOAT:
            return nb::cast((static_cast<float*>(data))[row]);
        case DUCKDB_TYPE_DOUBLE:
            return nb::cast((static_cast<double*>(data))[row]);
        case DUCKDB_TYPE_DECIMAL:
            return decimal_to_py(data, row, decoder.internal, decoder.scale);
        case DUCKDB_TYPE_VARCHAR: {
            auto* s = static_cast<duckdb_string_t*>(data);
            return nb::str(duckdb_string_t_data(&s[row]), duckdb_string_t_length(s[row]));
        }
        case DUCKDB_TYPE_BLOB:
        case DUCKDB_TYPE_GEOMETRY: {  // GEOMETRY is stored as WKB
            auto* s = static_cast<duckdb_string_t*>(data);
            return nb::bytes(duckdb_string_t_data(&s[row]), duckdb_string_t_length(s[row]));
        }
        case DUCKDB_TYPE_BIT:
            return bit_to_py((static_cast<duckdb_string_t*>(data))[row]);
        case DUCKDB_TYPE_BIGNUM:
            return bignum_to_py((static_cast<duckdb_string_t*>(data))[row]);
        case DUCKDB_TYPE_DATE:
            return date_to_py((static_cast<int32_t*>(data))[row]);
        case DUCKDB_TYPE_TIME:
            return time_to_py((static_cast<int64_t*>(data))[row]);
        case DUCKDB_TYPE_TIME_NS:
            return time_to_py(floor_div((static_cast<int64_t*>(data))[row], 1000));
        case DUCKDB_TYPE_TIME_TZ:
            return time_tz_to_py((static_cast<uint64_t*>(data))[row], decoder.timezones);
        case DUCKDB_TYPE_TIMESTAMP:
            return timestamp_to_py((static_cast<int64_t*>(data))[row], false);
        case DUCKDB_TYPE_TIMESTAMP_TZ:
            return timestamp_to_py((static_cast<int64_t*>(data))[row], true);
        case DUCKDB_TYPE_TIMESTAMP_S: {
            int64_t v = (static_cast<int64_t*>(data))[row];
            return scaled_timestamp_to_py(v, 1000000,
                                          duckdb_is_finite_timestamp_s(duckdb_timestamp_s{v}));
        }
        case DUCKDB_TYPE_TIMESTAMP_MS: {
            int64_t v = (static_cast<int64_t*>(data))[row];
            return scaled_timestamp_to_py(v, 1000,
                                          duckdb_is_finite_timestamp_ms(duckdb_timestamp_ms{v}));
        }
        case DUCKDB_TYPE_TIMESTAMP_NS:
            return timestamp_ns_to_py((static_cast<int64_t*>(data))[row]);
        case DUCKDB_TYPE_UUID:
            return uuid_to_py((static_cast<duckdb_hugeint*>(data))[row]);
        case DUCKDB_TYPE_INTERVAL:
            return interval_to_py((static_cast<duckdb_interval*>(data))[row]);
        case DUCKDB_TYPE_SQLNULL:
            return nb::none();
        case DUCKDB_TYPE_ENUM: {
            idx_t index = enum_index(data, row, decoder.internal);
            if (index >= decoder.enum_values.size()) {
                throw DuckyError("ducky: ENUM index out of range");
            }
            return decoder.enum_values[index];
        }
        case DUCKDB_TYPE_LIST: {
            duckdb_list_entry entry = (static_cast<duckdb_list_entry*>(data))[row];
            duckdb_vector child = duckdb_list_vector_get_child(vector);
            void* child_data = duckdb_vector_get_data(child);
            uint64_t* child_validity = duckdb_vector_get_validity(child);
            nb::object items = steal_checked(PyList_New(static_cast<Py_ssize_t>(entry.length)));
            for (idx_t k = 0; k < entry.length; ++k) {
                nb::object item = convert_cell(decoder.children[0], child, child_data,
                                               child_validity, entry.offset + k);
                PyList_SET_ITEM(items.ptr(), (Py_ssize_t)k, item.release().ptr());
            }
            return items;
        }
        case DUCKDB_TYPE_ARRAY: {
            idx_t size = decoder.array_size;
            duckdb_vector child = duckdb_array_vector_get_child(vector);
            void* child_data = duckdb_vector_get_data(child);
            uint64_t* child_validity = duckdb_vector_get_validity(child);
            nb::object items = steal_checked(PyList_New(static_cast<Py_ssize_t>(size)));
            for (idx_t k = 0; k < size; ++k) {
                nb::object item = convert_cell(decoder.children[0], child, child_data,
                                               child_validity, row * size + k);
                PyList_SET_ITEM(items.ptr(), (Py_ssize_t)k, item.release().ptr());
            }
            return items;
        }
        case DUCKDB_TYPE_STRUCT: {
            nb::dict fields;
            for (idx_t c = 0; c < static_cast<idx_t>(decoder.children.size()); ++c) {
                duckdb_vector child = duckdb_struct_vector_get_child(vector, c);
                fields[decoder.names[c]] = convert_value(decoder.children[c], child, row);
            }
            return fields;
        }
        case DUCKDB_TYPE_UNION: {
            // Physical layout: STRUCT(tag UTINYINT, member_0, member_1, ...).
            // The tag selects the member.
            duckdb_vector tags = duckdb_struct_vector_get_child(vector, 0);
            uint8_t tag = (static_cast<uint8_t*>(duckdb_vector_get_data(tags)))[row];
            if (tag >= decoder.children.size()) throw DuckyError("ducky: UNION tag out of range");
            duckdb_vector member =
                duckdb_struct_vector_get_child(vector, static_cast<idx_t>(tag) + 1);
            return convert_value(decoder.children[tag], member, row);
        }
        case DUCKDB_TYPE_MAP: {
            // Physical layout: LIST(STRUCT(key, value)).
            duckdb_list_entry entry = (static_cast<duckdb_list_entry*>(data))[row];
            duckdb_vector pairs = duckdb_list_vector_get_child(vector);
            duckdb_vector keys = duckdb_struct_vector_get_child(pairs, 0);
            duckdb_vector values = duckdb_struct_vector_get_child(pairs, 1);
            void* key_data = duckdb_vector_get_data(keys);
            uint64_t* key_validity = duckdb_vector_get_validity(keys);
            void* value_data = duckdb_vector_get_data(values);
            uint64_t* value_validity = duckdb_vector_get_validity(values);
            switch (decoder.children[0].type) {
                case DUCKDB_TYPE_LIST:
                case DUCKDB_TYPE_ARRAY:
                case DUCKDB_TYPE_STRUCT:
                case DUCKDB_TYPE_MAP:
                case DUCKDB_TYPE_UNION: {
                    // The keys cannot be dict keys: return (key, value) pairs.
                    nb::list items;
                    for (idx_t k = 0; k < entry.length; ++k) {
                        items.append(
                            nb::make_tuple(convert_cell(decoder.children[0], keys, key_data,
                                                        key_validity, entry.offset + k),
                                           convert_cell(decoder.children[1], values, value_data,
                                                        value_validity, entry.offset + k)));
                    }
                    return items;
                }
                default:
                    break;
            }
            nb::dict mapping;
            for (idx_t k = 0; k < entry.length; ++k) {
                mapping[convert_cell(decoder.children[0], keys, key_data, key_validity,
                                     entry.offset + k)] =
                    convert_cell(decoder.children[1], values, value_data, value_validity,
                                 entry.offset + k);
            }
            return mapping;
        }
        case DUCKDB_TYPE_VARIANT:
            throw DuckyError(
                "ducky: VARIANT values are not decoded to Python; cast the column (e.g. "
                "CAST(v AS JSON) or v::VARCHAR) or use .arrow()");
        default:
            throw DuckyError(std::string("ducky: column type ") + duckdb_type_name(decoder.type) +
                             " is not decoded yet");
    }
}

nb::object convert_value(CellDecoder& decoder, duckdb_vector vector, idx_t row) {
    return convert_cell(decoder, vector, duckdb_vector_get_data(vector),
                        duckdb_vector_get_validity(vector), row);
}

}  // namespace

size_t fast_arrow_width(duckdb_type t) {
    switch (t) {
        case DUCKDB_TYPE_TINYINT:
        case DUCKDB_TYPE_UTINYINT:
            return 1;
        case DUCKDB_TYPE_SMALLINT:
        case DUCKDB_TYPE_USMALLINT:
            return 2;
        case DUCKDB_TYPE_INTEGER:
        case DUCKDB_TYPE_UINTEGER:
        case DUCKDB_TYPE_FLOAT:
        case DUCKDB_TYPE_DATE:  // int32 days since epoch == Arrow date32
            return 4;
        case DUCKDB_TYPE_BIGINT:
        case DUCKDB_TYPE_UBIGINT:
        case DUCKDB_TYPE_DOUBLE:
        case DUCKDB_TYPE_TIME:          // int64 µs == Arrow time64[us]
        case DUCKDB_TYPE_TIMESTAMP:     // int64 µs == Arrow timestamp[us]
        case DUCKDB_TYPE_TIMESTAMP_TZ:  // int64 µs == Arrow timestamp[us, tz=UTC]
        case DUCKDB_TYPE_TIMESTAMP_S:   // int64 s  == Arrow timestamp[s]
        case DUCKDB_TYPE_TIMESTAMP_MS:  // int64 ms == Arrow timestamp[ms]
        case DUCKDB_TYPE_TIMESTAMP_NS:  // int64 ns == Arrow timestamp[ns]
            return 8;
        default:
            return 0;
    }
}

CellDecoder::CellDecoder(duckdb_logical_type logical) : type(duckdb_get_type_id(logical)) {
    // The C API hands out child types owned, so each is destroyed once decoded.
    auto add_child = [this](duckdb_logical_type child) {
        try {
            children.emplace_back(child);
        } catch (...) {
            duckdb_destroy_logical_type(&child);
            throw;
        }
        duckdb_destroy_logical_type(&child);
    };
    switch (type) {
        case DUCKDB_TYPE_DECIMAL:
            internal = duckdb_decimal_internal_type(logical);
            scale = duckdb_decimal_scale(logical);
            break;
        case DUCKDB_TYPE_ENUM: {
            internal = duckdb_enum_internal_type(logical);
            uint32_t n = duckdb_enum_dictionary_size(logical);
            enum_values.reserve(n);
            for (uint32_t i = 0; i < n; ++i) {
                enum_values.push_back(take_duckdb_string(duckdb_enum_dictionary_value(logical, i)));
            }
            break;
        }
        case DUCKDB_TYPE_LIST:
            add_child(duckdb_list_type_child_type(logical));
            break;
        case DUCKDB_TYPE_ARRAY:
            array_size = duckdb_array_type_array_size(logical);
            add_child(duckdb_array_type_child_type(logical));
            break;
        case DUCKDB_TYPE_STRUCT: {
            idx_t n = duckdb_struct_type_child_count(logical);
            for (idx_t i = 0; i < n; ++i) {
                names.push_back(take_duckdb_string(duckdb_struct_type_child_name(logical, i)));
                add_child(duckdb_struct_type_child_type(logical, i));
            }
            break;
        }
        case DUCKDB_TYPE_MAP:
            add_child(duckdb_map_type_key_type(logical));
            add_child(duckdb_map_type_value_type(logical));
            break;
        case DUCKDB_TYPE_UNION: {
            idx_t n = duckdb_union_type_member_count(logical);
            for (idx_t i = 0; i < n; ++i) add_child(duckdb_union_type_member_type(logical, i));
            break;
        }
        default:
            break;
    }
}

TakenRows::TakenRows(V2Collection collection, std::vector<duckdb_logical_type>& types)
    : collection_(std::move(collection)) {
    V2Error err;
    const std::string failed = "ducky: ";
    err.check(duckdb_v2_column_data_collection_row_count(collection_.get(), &remaining_, err.out()),
              failed);
    err.check(duckdb_v2_column_data_collection_shared_scan_state_create(collection_.get(),
                                                                        shared_.out(), err.out()),
              failed);
    err.check(duckdb_v2_column_data_collection_worker_scan_state_create(collection_.get(),
                                                                        worker_.out(), err.out()),
              failed);
    scratch_ = duckdb_create_data_chunk(types.data(), static_cast<idx_t>(types.size()));
    if (!scratch_) throw DuckyError("ducky: could not allocate a result scan chunk");
}

TakenRows::~TakenRows() { duckdb_destroy_data_chunk(&scratch_); }

duckdb_data_chunk TakenRows::scan() {
    while (remaining_ > 0) {
        bool produced = false;
        V2Error err;
        err.check(duckdb_v2_column_data_collection_scan(
                      collection_.get(), shared_.get(), worker_.get(),
                      duckdb_data_chunk_get_v2(scratch_), &produced, err.out()),
                  "ducky: ");
        if (!produced) break;
        idx_t size = duckdb_data_chunk_get_size(scratch_);
        remaining_ -= size < remaining_ ? size : remaining_;
        if (size == 0) continue;
        // Collections keep constant and dictionary columns compact, but fetches return rows flat.
        duckdb_v2_data_chunk_handle chunk = duckdb_data_chunk_get_v2(scratch_);
        idx_t columns = duckdb_data_chunk_get_column_count(scratch_);
        for (idx_t c = 0; c < columns; ++c) {
            duckdb_v2_vector_handle vector = nullptr;
            err.check(duckdb_v2_data_chunk_get_vector(chunk, c, &vector, err.out()), "ducky: ");
            err.check(duckdb_v2_vector_flatten(vector, err.out()), "ducky: ");
        }
        return scratch_;
    }
    remaining_ = 0;
    return nullptr;
}

Execution::Execution(V2Result result, bool streaming, bool discard)
    : result_(std::move(result)), discard_(discard) {
    // A statement without rows runs to its end anyway, since its count and schema need it.
    // So does one that expands into several, whose result type is not known yet.
    DUCKDB_V2_RESULT_TYPE type;
    settled_ =
        streaming &&
        duckdb_v2_result_get_result_type(result_.get(), &type, nullptr) == DUCKDB_V2_ERROR_NONE &&
        type == DUCKDB_V2_RESULT_TYPE_QUERY_RESULT;
    // Its workers then run without waiting for each chunk to be taken.
    // Were it to fail, the result would stream, which reads the same rows.
    retained_ = !discard && !streaming &&
                duckdb_v2_result_retain(result_.get(), nullptr) == DUCKDB_V2_ERROR_NONE;
}

// The rows go before the result they were taken from.
Execution::~Execution() {
    for (duckdb_data_chunk& chunk : chunks_) duckdb_destroy_data_chunk(&chunk);
}

bool Execution::take_rows() {
    // Statements without rows keep stepping: their count is a chunk's row.
    DUCKDB_V2_RESULT_TYPE type;
    if (duckdb_v2_result_get_result_type(result_.get(), &type, nullptr) != DUCKDB_V2_ERROR_NONE ||
        type != DUCKDB_V2_RESULT_TYPE_QUERY_RESULT) {
        return false;
    }
    // Without the rows, it steps on, which fails as the query did, if it did.
    if (duckdb_v2_result_take_collection(result_.get(), rows_.out(), nullptr) !=
        DUCKDB_V2_ERROR_NONE) {
        retained_ = false;
        return false;
    }
    return static_cast<bool>(rows_);
}

bool Execution::run(std::chrono::steady_clock::time_point deadline,
                    const std::atomic<bool>* cancelled) {
    V2Error err;
    while (!settled_) {
        if (cancelled && cancelled->load()) throw DuckyError(kInterrupted);
        duckdb_v2_data_chunk_handle chunk = nullptr;
        DUCKDB_V2_RESULT_STEP_STATUS status;
        err.check(duckdb_v2_result_step(result_.get(), &chunk, &status, err.out()));
        switch (status) {
            case DUCKDB_V2_RESULT_STEP_STATUS_CHUNK: {
                V2DataChunk owned(chunk);
                if (!discard_) {
                    chunks_.push_back(duckdb_v2_data_chunk_get_v1(chunk));
                    owned.release();  // the v1 handle now owns the same chunk
                }
                break;
            }
            case DUCKDB_V2_RESULT_STEP_STATUS_FINISHED:
                settled_ = finished_ = true;
                break;
            case DUCKDB_V2_RESULT_STEP_STATUS_CANCELLED:
                throw DuckyError(kInterrupted);
            default:  // WAITING
                // The step that ends execution reports WAITING, before any chunk is fetched.
                if (retained_ && take_rows()) {
                    settled_ = finished_ = true;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) return false;
                // Bounded, and woken when a task completes.
                duckdb_v2_result_wait(result_.get(), nullptr);
                continue;
        }
        if (std::chrono::steady_clock::now() >= deadline) break;
    }
    return settled_;
}

Result::Result(Execution& execution, std::shared_ptr<DuckDBHandle> handle)
    : owner_(nb::cast(handle)), handle_(handle.get()) {
    // PyDateTimeAPI is static per translation unit, and the *_to_py helpers use it unchecked.
    if (!PyDateTimeAPI) PyDateTime_IMPORT;
    duckdb_v2_result_handle result = execution.result_.get();

    // A settled result knows its schema, even one that expanded into several statements.
    V2Error err;
    err.check(duckdb_v2_result_get_schema(result, schema_v2_.out(), err.out()));
    duckdb_v2_schema_handle schema_handle = schema_v2_.get();
    DUCKDB_V2_RESULT_TYPE result_type = DUCKDB_V2_RESULT_TYPE_QUERY_RESULT;
    DUCKDB_V2_ERROR code = duckdb_v2_result_get_result_type(result, &result_type, err.out());
    if (code == DUCKDB_V2_ERROR_NONE) {
        code = duckdb_v2_schema_get_count(schema_handle, &column_count_, err.out());
    }
    auto schema = std::make_shared<ChunkSchema>();
    schema->names.reserve(column_count_);
    schema->name_to_idx.reserve(column_count_);
    types_.reserve(column_count_);
    column_types_.reserve(column_count_);
    for (idx_t i = 0; i < column_count_ && code == DUCKDB_V2_ERROR_NONE; ++i) {
        const char* name = nullptr;
        idx_t length = 0;
        duckdb_v2_logical_type_handle type = nullptr;
        code = duckdb_v2_schema_get_field(schema_handle, i, &name, &length, &type, err.out());
        if (code != DUCKDB_V2_ERROR_NONE) break;
        schema->names.emplace_back(name, length);
        schema->name_to_idx.emplace(schema->names.back(), i);
        duckdb_logical_type logical = duckdb_v2_logical_type_to_v1(type);
        column_types_.push_back(logical);
        types_.push_back(duckdb_get_type_id(logical));
    }
    // A throwing constructor runs no destructor, and the v1 types have no owner of their own.
    if (code != DUCKDB_V2_ERROR_NONE) {
        for (duckdb_logical_type& logical : column_types_) duckdb_destroy_logical_type(&logical);
        err.check(code);
    }
    schema_ = std::move(schema);

    // A running streaming query keeps its rows with the Result.
    if (execution.rows_) {
        try {
            taken_ = std::make_unique<TakenRows>(std::move(execution.rows_), column_types_);
        } catch (...) {
            for (duckdb_logical_type& logical : column_types_) {
                duckdb_destroy_logical_type(&logical);
            }
            throw;
        }
    }
    buffered_ = std::move(execution.chunks_);
    execution.chunks_.clear();
    for (duckdb_data_chunk chunk : buffered_) buffered_rows_ += duckdb_data_chunk_get_size(chunk);
    if (execution.finished_) {
        execution.result_.reset();
    } else {
        stream_ = std::move(execution.result_);
    }

    // The count is the first row of the single BIGINT column.
    if (result_type == DUCKDB_V2_RESULT_TYPE_CHANGED_ROWS && !buffered_.empty() &&
        duckdb_data_chunk_get_size(buffered_.front()) > 0) {
        duckdb_vector count = duckdb_data_chunk_get_vector(buffered_.front(), 0);
        rows_changed_ = (static_cast<int64_t*>(duckdb_vector_get_data(count)))[0];
    }
}

int Result::gc_traverse(visitproc visit, void* arg) const {
    Py_VISIT(owner_.ptr());
    return 0;
}

Result::~Result() {
    release_chunk();
    for (duckdb_data_chunk& chunk : buffered_) duckdb_destroy_data_chunk(&chunk);
    for (duckdb_logical_type& logical : column_types_) {
        if (logical) duckdb_destroy_logical_type(&logical);
    }
    // What came from the database goes before owner_, which may be its last owner.
    taken_.reset();
    schema_v2_.reset();
    stream_.reset();
}

void Result::release_chunk() {
    if (chunk_ && !chunk_borrowed_) duckdb_destroy_data_chunk(&chunk_);
    chunk_ = nullptr;
    chunk_borrowed_ = false;
    chunk_size_ = 0;
    cursor_ = 0;
}

std::unique_lock<std::mutex> Result::lock_cursor() { return lock_releasing_gil(mu_); }

void Result::end_stream(std::string error) {
    error_ = std::move(error);
    stream_.reset();
}

duckdb_data_chunk Result::next_query_chunk_locked() {
    while (!buffered_.empty()) {
        duckdb_data_chunk chunk = buffered_.front();
        buffered_.pop_front();
        idx_t size = duckdb_data_chunk_get_size(chunk);
        buffered_rows_ -= size;
        if (size > 0) return chunk;
        duckdb_destroy_data_chunk(&chunk);
    }
    // The error is sticky, and so is the end, since a finished stream is gone.
    if (!error_.empty()) throw DuckyError(error_);
    if (taken_) {
        // The scanned chunk is reused, so hand over a copy.
        if (duckdb_data_chunk chunk = taken_->scan()) {
            return copy_rows(chunk, 0, duckdb_data_chunk_get_size(chunk));
        }
        taken_.reset();
    }
    while (stream_) {
        duckdb_v2_data_chunk_handle chunk = nullptr;
        V2Error err;
        DUCKDB_V2_ERROR code;
        {
            // A fetch runs the query, whose workers need the GIL for Python UDFs and Arrow scans.
            ScopedGilRelease release;
            code = duckdb_v2_result_fetch_chunk(stream_.get(), &chunk, err.out());
        }
        if (code != DUCKDB_V2_ERROR_NONE) {
            end_stream(code == DUCKDB_V2_ERROR_RUNTIME_INTERRUPT ? kInterrupted : err.text());
            throw DuckyError(error_);
        }
        if (!chunk) {
            end_stream();
            break;
        }
        duckdb_data_chunk out = duckdb_v2_data_chunk_get_v1(chunk);
        if (duckdb_data_chunk_get_size(out) > 0) return out;
        duckdb_destroy_data_chunk(&out);
    }
    return nullptr;
}

duckdb_data_chunk Result::copy_rows(duckdb_data_chunk chunk, idx_t offset, idx_t count) {
    idx_t end = offset + count;
    duckdb_data_chunk out = duckdb_create_data_chunk(column_types_.data(), column_count_);
    if (!out) throw DuckyError("ducky: could not allocate a result chunk");
    BorrowedChunk guard(out, /*owned=*/true);
    duckdb_selection_vector sel = nullptr;
    for (idx_t c = 0; c < column_count_; ++c) {
        duckdb_vector source = duckdb_data_chunk_get_vector(chunk, c);
        duckdb_vector target = duckdb_data_chunk_get_vector(out, c);
        // Whole chunks of fixed-width values copy as bytes, while copy_sel goes row by row.
        if (size_t width = offset == 0 ? fast_arrow_width(types_[c]) : 0) {
            std::memcpy(duckdb_vector_get_data(target), duckdb_vector_get_data(source),
                        count * width);
            if (uint64_t* validity = duckdb_vector_get_validity(source)) {
                duckdb_vector_ensure_validity_writable(target);
                std::memcpy(duckdb_vector_get_validity(target), validity,
                            (count + 63) / 64 * sizeof(uint64_t));
            }
            continue;
        }
        if (!sel) {
            sel = duckdb_create_selection_vector(end);
            sel_t* index = duckdb_selection_vector_get_data_ptr(sel);
            for (idx_t i = 0; i < end; ++i) index[i] = static_cast<sel_t>(i);
        }
        duckdb_vector_copy_sel(source, target, sel, end, offset, 0);
    }
    if (sel) duckdb_destroy_selection_vector(sel);
    duckdb_data_chunk_set_size(out, count);
    guard.owned = false;
    return out;
}

duckdb_data_chunk Result::take_chunk_locked() {
    if (chunk_ && cursor_ < chunk_size_) {
        duckdb_data_chunk out;
        if (cursor_ == 0 && !chunk_borrowed_) {
            // Nothing of it was returned: hand the chunk over.
            out = chunk_;
            chunk_ = nullptr;
        } else {
            // Rows were returned or the chunk is borrowed, so the unreturned rows are copied out.
            out = copy_rows(chunk_, cursor_, chunk_size_ - cursor_);
        }
        release_chunk();
        return out;
    }
    release_chunk();
    return next_query_chunk_locked();
}

BorrowedChunk Result::borrow_chunk_locked() {
    if ((chunk_ && cursor_ < chunk_size_) || !taken_ || !buffered_.empty()) {
        return BorrowedChunk(take_chunk_locked(), true);
    }
    release_chunk();
    if (duckdb_data_chunk chunk = taken_->scan()) return BorrowedChunk(chunk, false);
    taken_.reset();
    return BorrowedChunk(next_query_chunk_locked(), true);
}

std::optional<idx_t> Result::remaining_rows_locked() const {
    // A failed query's rows are unknown, so fetching raises its error.
    if (stream_ || !error_.empty()) return std::nullopt;
    return buffered_rows_ + (taken_ ? taken_->remaining() : 0) +
           (chunk_ ? chunk_size_ - cursor_ : 0);
}

std::vector<std::string> Result::column_types() const {
    std::vector<std::string> out;
    out.reserve(column_count_);
    for (duckdb_type t : types_) out.emplace_back(duckdb_type_name(t));
    return out;
}

nb::object Result::description() const {
    if (column_count_ == 0) return nb::none();
    nb::list out;
    for (idx_t i = 0; i < column_count_; ++i) {
        // (name, type_code, display_size, internal_size, precision, scale, null_ok)
        out.append(nb::make_tuple(schema_->names[i], duckdb_type_name(types_[i]), nb::none(),
                                  nb::none(), nb::none(), nb::none(), nb::none()));
    }
    return out;
}

// Requires the cursor lock.
bool Result::ensure_row() {
    if (chunk_ && cursor_ < chunk_size_) return true;
    release_chunk();
    // Rows are decoded out of the chunk, so it may be borrowed.
    BorrowedChunk next = borrow_chunk_locked();
    chunk_ = std::exchange(next.chunk, nullptr);
    chunk_borrowed_ = !next.owned;
    if (!chunk_) return false;
    chunk_size_ = duckdb_data_chunk_get_size(chunk_);
    cursors_.resize(column_count_);
    for (idx_t i = 0; i < column_count_; ++i) {
        duckdb_vector v = duckdb_data_chunk_get_vector(chunk_, i);
        cursors_[i] = ColumnCursor{v, duckdb_vector_get_data(v), duckdb_vector_get_validity(v)};
    }
    return true;
}

void Result::ensure_decoders() {
    if (decoders_.size() == column_count_) return;
    decoders_.clear();
    decoders_.reserve(column_count_);
    for (duckdb_logical_type logical : column_types_) decoders_.emplace_back(logical);
}

// Requires the cursor lock.
nb::object Result::build_row() {
    ensure_decoders();
    idx_t row = cursor_++;
    // Own the partial tuple across conversion errors.
    nb::object tuple = steal_checked(PyTuple_New(static_cast<Py_ssize_t>(column_count_)));
    for (idx_t c = 0; c < column_count_; ++c) {
        const ColumnCursor& cur = cursors_[c];
        nb::object value = convert_cell(decoders_[c], cur.vector, cur.data, cur.validity, row);
        PyTuple_SET_ITEM(tuple.ptr(), (Py_ssize_t)c, value.release().ptr());
    }
    return tuple;
}

nb::object Result::fetchone() {
    auto lock = lock_cursor();
    if (!ensure_row()) return nb::none();
    return build_row();
}

nb::list Result::fetchmany(int64_t size) {
    auto lock = lock_cursor();
    nb::list out;
    for (int64_t i = 0; i < size && ensure_row(); ++i) out.append(build_row());
    return out;
}

nb::list Result::fetchall() {
    auto lock = lock_cursor();
    // A known row count sizes the list once, so it never regrows.
    std::optional<idx_t> remaining = remaining_rows_locked();
    if (remaining && *remaining > 0) {
        PyObject* list = PyList_New(static_cast<Py_ssize_t>(*remaining));
        if (!list) throw nb::python_error();
        nb::list out = nb::steal<nb::list>(list);
        for (idx_t i = 0; i < *remaining; ++i) {
            if (!ensure_row()) {  // defensive, since a materialized count is exact
                if (PyList_SetSlice(list, static_cast<Py_ssize_t>(i),
                                    static_cast<Py_ssize_t>(*remaining), nullptr) < 0) {
                    throw nb::python_error();
                }
                return out;
            }
            PyList_SET_ITEM(list, (Py_ssize_t)i, build_row().release().ptr());
        }
        // The loop ends on the last row, not on the fetch after it that would free the rows.
        // Left alone, they would stay next to the list until the result is destroyed.
        ensure_row();
        return out;
    }
    nb::list out;
    while (ensure_row()) out.append(build_row());
    return out;
}

nb::object Result::fetchitem() {
    if (column_count_ != 1) {
        throw DuckyError("ducky: fetchitem() requires a result with exactly 1 column; got " +
                         std::to_string(column_count_));
    }
    auto lock = lock_cursor();
    if (!ensure_row()) {
        throw DuckyError("ducky: fetchitem() requires exactly 1 row; the result is empty");
    }
    // `value` is materialized, so it survives the chunk release the next ensure_row() may trigger.
    ensure_decoders();
    idx_t row = cursor_++;
    const ColumnCursor& cur = cursors_[0];
    nb::object value = convert_cell(decoders_[0], cur.vector, cur.data, cur.validity, row);
    if (ensure_row()) {
        throw DuckyError("ducky: fetchitem() requires exactly 1 row; the result has more");
    }
    return value;
}

nb::object Result::fetch_chunk() {
    auto lock = lock_cursor();
    duckdb_data_chunk chunk = take_chunk_locked();
    if (!chunk) return nb::none();
    // The Python wrapper owns the allocated Chunk.
    return nb::cast(new Chunk(chunk, schema_, handle_->shared_from_this()),
                    nb::rv_policy::take_ownership);
}

}  // namespace ducky
