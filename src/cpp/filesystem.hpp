#pragma once

#include <nanobind/nanobind.h>

#include "nb.hpp"

namespace ducky {

class Connection;

// Serves the paths of `protocols` (default: the filesystem's own) from an fsspec filesystem,
// for every connection to the connection's database, until it closes.
void register_filesystem(Connection& con, nb::object filesystem, nb::object protocols);

}  // namespace ducky
