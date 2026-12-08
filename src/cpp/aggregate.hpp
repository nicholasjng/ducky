#pragma once

#include <nanobind/nanobind.h>

#include <string>

namespace nb = nanobind;

class Connection;

void create_aggregate_function(Connection& con, const std::string& name, nb::object cls,
                               nb::object parameters, const std::string& return_type);
