#pragma once

#include <nanobind/nanobind.h>

#include "nb.hpp"

namespace ducky {

// Cached pyarrow callables hit on every Arrow-UDF chunk.
struct PyArrowAPI {
    nb::object import_from_c;  // pa.RecordBatch._import_from_c
    nb::object from_arrays;    // pa.RecordBatch.from_arrays
    nb::object schema_import;  // pa.Schema._import_from_c
};

// Requires the GIL.
const PyArrowAPI& pyarrow_api();

}  // namespace ducky
