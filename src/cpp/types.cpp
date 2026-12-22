#include "types.hpp"

#include <atomic>
#include <initializer_list>
#include <memory>
#include <utility>

#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

namespace {

template <typename T>
nb::dlpack::dtype dt() {
    return nb::dtype<T>();
}

// Matches the set Chunk.column() exposes, so UDF inputs and chunk columns agree.
const TypeSpec kTypes[] = {
    {"BOOLEAN", DUCKDB_TYPE_BOOLEAN, DUCKDB_V2_LOGICAL_TYPE_ID_BOOLEAN, sizeof(bool), &dt<bool>},
    {"TINYINT", DUCKDB_TYPE_TINYINT, DUCKDB_V2_LOGICAL_TYPE_ID_TINYINT, sizeof(int8_t),
     &dt<int8_t>},
    {"SMALLINT", DUCKDB_TYPE_SMALLINT, DUCKDB_V2_LOGICAL_TYPE_ID_SMALLINT, sizeof(int16_t),
     &dt<int16_t>},
    {"INTEGER", DUCKDB_TYPE_INTEGER, DUCKDB_V2_LOGICAL_TYPE_ID_INTEGER, sizeof(int32_t),
     &dt<int32_t>},
    {"BIGINT", DUCKDB_TYPE_BIGINT, DUCKDB_V2_LOGICAL_TYPE_ID_BIGINT, sizeof(int64_t), &dt<int64_t>},
    {"UTINYINT", DUCKDB_TYPE_UTINYINT, DUCKDB_V2_LOGICAL_TYPE_ID_UTINYINT, sizeof(uint8_t),
     &dt<uint8_t>},
    {"USMALLINT", DUCKDB_TYPE_USMALLINT, DUCKDB_V2_LOGICAL_TYPE_ID_USMALLINT, sizeof(uint16_t),
     &dt<uint16_t>},
    {"UINTEGER", DUCKDB_TYPE_UINTEGER, DUCKDB_V2_LOGICAL_TYPE_ID_UINTEGER, sizeof(uint32_t),
     &dt<uint32_t>},
    {"UBIGINT", DUCKDB_TYPE_UBIGINT, DUCKDB_V2_LOGICAL_TYPE_ID_UBIGINT, sizeof(uint64_t),
     &dt<uint64_t>},
    {"FLOAT", DUCKDB_TYPE_FLOAT, DUCKDB_V2_LOGICAL_TYPE_ID_FLOAT, sizeof(float), &dt<float>},
    {"DOUBLE", DUCKDB_TYPE_DOUBLE, DUCKDB_V2_LOGICAL_TYPE_ID_DOUBLE, sizeof(double), &dt<double>},
    {"DATE", DUCKDB_TYPE_DATE, DUCKDB_V2_LOGICAL_TYPE_ID_DATE, sizeof(int32_t), &dt<int32_t>},
    {"TIME", DUCKDB_TYPE_TIME, DUCKDB_V2_LOGICAL_TYPE_ID_TIME, sizeof(int64_t), &dt<int64_t>},
    {"TIMESTAMP", DUCKDB_TYPE_TIMESTAMP, DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP, sizeof(int64_t),
     &dt<int64_t>},
    {"TIMESTAMP_S", DUCKDB_TYPE_TIMESTAMP_S, DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_SEC,
     sizeof(int64_t), &dt<int64_t>},
    {"TIMESTAMP_MS", DUCKDB_TYPE_TIMESTAMP_MS, DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_MS,
     sizeof(int64_t), &dt<int64_t>},
    {"TIMESTAMP_NS", DUCKDB_TYPE_TIMESTAMP_NS, DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_NS,
     sizeof(int64_t), &dt<int64_t>},
    {"TIMESTAMP_TZ", DUCKDB_TYPE_TIMESTAMP_TZ, DUCKDB_V2_LOGICAL_TYPE_ID_TIMESTAMP_TZ,
     sizeof(int64_t), &dt<int64_t>},
};

}  // namespace

const char* duckdb_type_name(duckdb_type type) {
    switch (type) {
        case DUCKDB_TYPE_BOOLEAN:
            return "BOOLEAN";
        case DUCKDB_TYPE_TINYINT:
            return "TINYINT";
        case DUCKDB_TYPE_SMALLINT:
            return "SMALLINT";
        case DUCKDB_TYPE_INTEGER:
            return "INTEGER";
        case DUCKDB_TYPE_BIGINT:
            return "BIGINT";
        case DUCKDB_TYPE_UTINYINT:
            return "UTINYINT";
        case DUCKDB_TYPE_USMALLINT:
            return "USMALLINT";
        case DUCKDB_TYPE_UINTEGER:
            return "UINTEGER";
        case DUCKDB_TYPE_UBIGINT:
            return "UBIGINT";
        case DUCKDB_TYPE_HUGEINT:
            return "HUGEINT";
        case DUCKDB_TYPE_UHUGEINT:
            return "UHUGEINT";
        case DUCKDB_TYPE_FLOAT:
            return "FLOAT";
        case DUCKDB_TYPE_DOUBLE:
            return "DOUBLE";
        case DUCKDB_TYPE_DECIMAL:
            return "DECIMAL";
        case DUCKDB_TYPE_VARCHAR:
            return "VARCHAR";
        case DUCKDB_TYPE_BLOB:
            return "BLOB";
        case DUCKDB_TYPE_DATE:
            return "DATE";
        case DUCKDB_TYPE_TIME:
            return "TIME";
        case DUCKDB_TYPE_TIMESTAMP:
            return "TIMESTAMP";
        case DUCKDB_TYPE_TIMESTAMP_S:
            return "TIMESTAMP_S";
        case DUCKDB_TYPE_TIMESTAMP_MS:
            return "TIMESTAMP_MS";
        case DUCKDB_TYPE_TIMESTAMP_NS:
            return "TIMESTAMP_NS";
        case DUCKDB_TYPE_TIMESTAMP_TZ:
            return "TIMESTAMP_TZ";
        case DUCKDB_TYPE_UUID:
            return "UUID";
        case DUCKDB_TYPE_INTERVAL:
            return "INTERVAL";
        case DUCKDB_TYPE_ENUM:
            return "ENUM";
        case DUCKDB_TYPE_LIST:
            return "LIST";
        case DUCKDB_TYPE_STRUCT:
            return "STRUCT";
        case DUCKDB_TYPE_MAP:
            return "MAP";
        case DUCKDB_TYPE_ARRAY:
            return "ARRAY";
        case DUCKDB_TYPE_UNION:
            return "UNION";
        case DUCKDB_TYPE_BIT:
            return "BIT";
        case DUCKDB_TYPE_TIME_TZ:
            return "TIME_TZ";
        case DUCKDB_TYPE_TIME_NS:
            return "TIME_NS";
        case DUCKDB_TYPE_BIGNUM:
            return "BIGNUM";
        case DUCKDB_TYPE_SQLNULL:
            return "NULL";
        case DUCKDB_TYPE_GEOMETRY:
            return "GEOMETRY";
        case DUCKDB_TYPE_VARIANT:
            return "VARIANT";
        case DUCKDB_TYPE_TIMESTAMP_TZ_NS:
            return "TIMESTAMP_TZ_NS";
        default:
            return "UNKNOWN";
    }
}

const TypeSpec& lookup_typespec(const std::string& name) {
    for (const TypeSpec& t : kTypes) {
        if (name == t.name) return t;
    }
    throw DuckyError("ducky: unknown UDF type '" + name +
                     "' (supported: BOOLEAN, [U]TINYINT..BIGINT, FLOAT, DOUBLE, "
                     "DATE, TIME, TIMESTAMP[_S/MS/NS/TZ])");
}

const StructDtypes& struct_dtypes() {
    static std::atomic<StructDtypes*> cached{nullptr};
    static nb::ft_mutex mu;
    return cached_singleton(cached, mu, [] {
        nb::module_ np = nb::module_::import_("numpy");
        auto mk = [&](std::initializer_list<std::pair<const char*, const char*>> fields) {
            nb::list spec;
            for (auto& [name, code] : fields) spec.append(nb::make_tuple(name, code));
            return np.attr("dtype")(spec);
        };
        return StructDtypes{
            mk({{"lower", "<u8"}, {"upper", "<i8"}}),
            mk({{"lower", "<u8"}, {"upper", "<u8"}}),
            mk({{"months", "<i4"}, {"days", "<i4"}, {"micros", "<i8"}}),
        };
    });
}

HostArray host_array(nb::handle value, const char* role) {
    HostArray array;
    if (!nb::try_cast(value, array)) {
        throw DuckyError(std::string("ducky: ") + role + " requires a CPU array");
    }
    return array;
}

const TypeSpec* typespec_for(duckdb_type type) {
    for (const TypeSpec& t : kTypes) {
        if (t.type == type) return &t;
    }
    return nullptr;
}

std::optional<ArrayLayout> array_layout(duckdb_logical_type logical) {
    if (duckdb_get_type_id(logical) != DUCKDB_TYPE_ARRAY) return std::nullopt;
    ArrayLayout out;
    duckdb_logical_type current = logical;
    bool owned = false;  // `logical` belongs to the caller
    while (duckdb_get_type_id(current) == DUCKDB_TYPE_ARRAY) {
        size_t size = static_cast<size_t>(duckdb_array_type_array_size(current));
        out.dims.push_back(size);
        out.values_per_row *= size;
        duckdb_logical_type child = duckdb_array_type_child_type(current);
        if (owned) duckdb_destroy_logical_type(&current);
        current = child;
        owned = true;
    }
    out.leaf = typespec_for(duckdb_get_type_id(current));
    duckdb_destroy_logical_type(&current);
    if (!out.leaf) return std::nullopt;
    return out;
}

nb::str take_duckdb_string(char* value) {
    if (!value) throw DuckyError("ducky: missing string in type metadata");
    std::unique_ptr<char, decltype(&duckdb_free)> owner(value, duckdb_free);
    return nb::str(value);
}

nb::list enum_categories(duckdb_logical_type logical, const std::string& name) {
    duckdb_type tid = duckdb_get_type_id(logical);
    if (tid != DUCKDB_TYPE_ENUM) {
        throw DuckyError("ducky: categories: column '" + name + "' is " + duckdb_type_name(tid) +
                         ", not ENUM");
    }
    nb::list out;
    uint32_t n = duckdb_enum_dictionary_size(logical);
    for (uint32_t i = 0; i < n; ++i) {
        out.append(take_duckdb_string(duckdb_enum_dictionary_value(logical, i)));
    }
    return out;
}

}  // namespace ducky
