#pragma once

#include <nanobind/nanobind.h>

#include <string>

namespace nb = nanobind;

class Connection;

void create_table_function(Connection& con, const std::string& name, nb::callable factory,
                           nb::object parameters, nb::object columns);
