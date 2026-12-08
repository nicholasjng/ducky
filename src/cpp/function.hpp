#pragma once

#include <nanobind/nanobind.h>

#include <string>

#include "nb.hpp"

namespace ducky {

class Connection;

void create_scalar_function(Connection& con, const std::string& name, nb::callable fn,
                            nb::object parameters, nb::object return_type, nb::object varargs,
                            nb::object init, bool is_volatile, bool special_handling);

void create_arrow_scalar_function(Connection& con, const std::string& name, nb::callable fn,
                                  nb::object parameters, const std::string& return_type,
                                  bool record_batch);

}  // namespace ducky
