#pragma once

#include <nanobind/nanobind.h>

#include <string>

#include "nb.hpp"

namespace ducky {

class Connection;

void create_table_function(Connection& con, const std::string& name, nb::callable factory,
                           nb::object parameters, nb::object columns);

}  // namespace ducky
