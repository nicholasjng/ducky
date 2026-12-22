#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <optional>
#include <string>
#include <vector>

#include "duckdb.h"
#include "nb.hpp"
#include "v2.hpp"

namespace ducky {

// "UNKNOWN" for a type this build does not name.
const char* duckdb_type_name(duckdb_type type);

// Host memcpy requires contiguous CPU memory, including for DLPack inputs.
using HostArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;
HostArray host_array(nb::handle value, const char* role);

// A type whose values NumPy holds as they are stored.
struct TypeSpec {
    const char* name;
    duckdb_type type;
    DUCKDB_V2_LOGICAL_TYPE_ID v2_type;
    size_t size;
    nb::dlpack::dtype (*dtype)();
};

const TypeSpec& lookup_typespec(const std::string& name);

const TypeSpec* typespec_for(duckdb_type type);

// A fixed-size ARRAY of a flat type, nested to any depth (FLOAT[4][3]).
// Its innermost child vector holds every row's values back to back.
// The column is therefore an ndarray of shape (rows, *dims).
struct ArrayLayout {
    const TypeSpec* leaf = nullptr;
    std::vector<size_t> dims;  // outermost first
    size_t values_per_row = 1;
};

// nullopt unless `logical` is an ARRAY whose innermost type NumPy holds as stored.
std::optional<ArrayLayout> array_layout(duckdb_logical_type logical);

inline duckdb_vector array_leaf(duckdb_vector v, const ArrayLayout& layout) {
    for (size_t i = 0; i < layout.dims.size(); ++i) v = duckdb_array_vector_get_child(v);
    return v;
}

// Takes ownership of a C API string, even when Python conversion raises.
nb::str take_duckdb_string(char* value);

// `name` is for the error other types raise.
nb::list enum_categories(duckdb_logical_type logical, const std::string& name);

// Cached NumPy dtypes for structured DuckDB storage.
struct StructDtypes {
    nb::object hugeint;   // dtype([('lower','<u8'),('upper','<i8')])
    nb::object uhugeint;  // dtype([('lower','<u8'),('upper','<u8')])
    nb::object interval;  // dtype([('months','<i4'),('days','<i4'),('micros','<i8')])
};
const StructDtypes& struct_dtypes();

}  // namespace ducky
