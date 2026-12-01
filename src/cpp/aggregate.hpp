#pragma once

#include <nanobind/nanobind.h>

#include <string>
#include <vector>

#include "database.hpp"
#include "function.hpp"

namespace nb = nanobind;

class Connection;

struct AggregateUDFContext {
    Kept cls;  // owned by the database's state, until this context goes
    std::vector<const TypeSpec*> param_types;
    const TypeSpec* return_type;
};

void create_aggregate_function(Connection& con, const std::string& name, nb::object cls,
                               nb::object parameters, const std::string& return_type);
