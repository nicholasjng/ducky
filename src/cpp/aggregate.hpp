#pragma once

#include <nanobind/nanobind.h>

#include <string>

#include "nb.hpp"

namespace ducky {

class Connection;

void create_aggregate_function(Connection& con, const std::string& name, nb::object cls,
                               nb::object parameters, const std::string& return_type);

}  // namespace ducky
