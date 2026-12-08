#pragma once

#include <nanobind/nanobind.h>

#include <stdexcept>
#include <string>
#include <utility>

#include "duckdb.h"
#include "nb.hpp"

namespace ducky {

inline std::string duckdb_message(const char* msg) {
    return msg ? std::string(msg) : std::string("unknown DuckDB error");
}

struct DuckyError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct DefaultSentinel {};

// Exceptions must not cross the C ABI, so DuckDB reports them.
template <typename Body, typename SetError>
bool guard(Body&& body, SetError&& set_error) {
    try {
        std::forward<Body>(body)();
        return true;
    } catch (nb::python_error& e) {
        set_error(e.what());
        return false;
    } catch (const nb::cast_error&) {
        // Its what() is a bare "std::bad_cast".
        set_error("ducky: a Python value has the wrong type for its DuckDB column or return type");
        return false;
    } catch (const std::exception& e) {
        set_error(e.what());
        return false;
    }
}

}  // namespace ducky
