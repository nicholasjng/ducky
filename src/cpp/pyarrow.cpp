#include "pyarrow.hpp"

#include <atomic>

#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

const PyArrowAPI& pyarrow_api() {
    static std::atomic<PyArrowAPI*> cached{nullptr};
    static nb::ft_mutex mu;
    return cached_singleton(cached, mu, [] {
        nb::module_ pa = nb::module_::import_("pyarrow");
        nb::object rb_cls = pa.attr("RecordBatch");
        return PyArrowAPI{rb_cls.attr("_import_from_c"), rb_cls.attr("from_arrays"),
                          pa.attr("Schema").attr("_import_from_c")};
    });
}

}  // namespace ducky
