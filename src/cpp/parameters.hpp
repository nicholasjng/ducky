#pragma once

#include <nanobind/nanobind.h>

#include <string>
#include <vector>

#include "nb.hpp"
#include "prepared.hpp"
#include "v2.hpp"

namespace ducky {

// v2 binds values at execution, so each execution converts its own and none carry over.
class V2Parameters {
   public:
    // With `planned`, ints and floats convert to the types its plan assumed, so the plan is reused.
    V2Parameters(duckdb_v2_factory_handle factory, nb::handle parameters,
                 const V2Prepared* planned = nullptr);

    // NULL when binding positionally.
    const char** names() { return names_.empty() ? nullptr : name_ptrs_.data(); }
    const idx_t* name_lengths() { return names_.empty() ? nullptr : name_lengths_.data(); }
    const duckdb_v2_value_handle* values() const { return values_.data(); }
    idx_t count() const { return values_.size(); }

   private:
    // `idx` is 1-based.
    // Ints and floats take the type `planned` names when they fit it, else BIGINT and DOUBLE.
    V2Value convert(nb::handle value, idx_t idx, DUCKDB_V2_LOGICAL_TYPE_ID planned);
    V2Value convert_none(idx_t idx, DUCKDB_V2_LOGICAL_TYPE_ID planned);
    V2Value convert_integer(nb::handle value, idx_t idx, DUCKDB_V2_LOGICAL_TYPE_ID planned);
    V2Value convert_temporal(nb::handle value, idx_t idx);
    V2Value convert_list(nb::handle value, idx_t idx);
    V2Value convert_struct(nb::handle value, idx_t idx);
    DUCKDB_V2_ERROR convert_int(int64_t v, DUCKDB_V2_LOGICAL_TYPE_ID planned,
                                duckdb_v2_value_handle* out, duckdb_v2_error_info_handle* err);

    duckdb_v2_factory_handle factory_;
    std::vector<std::string> names_;
    std::vector<const char*> name_ptrs_;
    std::vector<idx_t> name_lengths_;
    V2Values values_;
    std::vector<PyObject*> ancestors_;
};

}  // namespace ducky
