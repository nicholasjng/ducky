#pragma once

#include <nanobind/nanobind.h>

#include "nb.hpp"
#include "v2.hpp"

namespace ducky {

// The profile of the connection's last query, or None without a plan.
// Shaped like v1's profiling info so existing sinks read it unchanged.
// The root is empty, and its children are the operator tree and one node per metric group.
// Group nodes (query, system, io, planner, ...) are keyed without the group.
nb::object profile_tree(duckdb_v2_connection_handle con);

}  // namespace ducky
