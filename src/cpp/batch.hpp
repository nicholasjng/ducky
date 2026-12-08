#pragma once

#include <nanobind/nanobind.h>

#include <string>

#include "nb.hpp"

namespace ducky {

class Connection;

// A table function over a table argument: `fn` maps each chunk of it, as a RecordBatch, to rows
// of `columns`.
void create_batch_function(Connection& con, const std::string& name, nb::callable fn,
                           nb::object columns);

}  // namespace ducky
