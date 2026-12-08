#pragma once

#include <nanobind/nanobind.h>

#include <string>
#include <vector>

#include "database.hpp"
#include "v2.hpp"

namespace nb = nanobind;

class Connection;

struct TableUDFContext {
    Kept factory;  // owned by the database's state, until this context goes
    std::vector<std::string> col_names;
    V2LogicalTypes col_types;
    std::vector<DUCKDB_V2_LOGICAL_TYPE_ID> col_type_ids;
};

struct TableUDFBindData {
    nb::handle factory;  // borrowed from TableUDFContext
    nb::list python_args;
};

struct TableUDFInitData {
    nb::object generator;
    bool exhausted = false;
};

void create_table_function(Connection& con, const std::string& name, nb::callable factory,
                           nb::object parameters, nb::object columns);
