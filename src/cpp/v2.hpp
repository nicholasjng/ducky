#pragma once

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "duckdb_v2_bridge.h"
#include "duckdb_v2_connection_arrow_exporter.h"
#include "duckdb_v2_prepared_statement_metadata.h"
#include "duckdb_v2_result_retain.h"
#include "duckdb_v2_result_take_collection.h"
#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

// The process's C API v2 environment.
// Never destroyed: instances can outlive any module-level owner, and it refuses to go before them.
inline duckdb_v2_environment_handle v2_environment() {
    static duckdb_v2_environment_handle env = [] {
        duckdb_v2_environment_handle out = nullptr;
        if (duckdb_v2_environment_create(&out, nullptr) != DUCKDB_V2_ERROR_NONE) {
            throw DuckyError("ducky: failed to create the DuckDB environment");
        }
        return out;
    }();
    return env;
}

class V2Error {
   public:
    V2Error() = default;
    ~V2Error() { duckdb_v2_error_info_destroy(&info_); }

    V2Error(const V2Error&) = delete;
    V2Error& operator=(const V2Error&) = delete;

    duckdb_v2_error_info_handle* out() {
        duckdb_v2_error_info_destroy(&info_);
        return &info_;
    }

    std::string text() const {
        const char* text = nullptr;
        idx_t length = 0;
        if (!info_ ||
            duckdb_v2_error_info_get_text(info_, &text, &length) != DUCKDB_V2_ERROR_NONE || !text) {
            return "unknown error";
        }
        return std::string(text, length);
    }

    // Raises with `prefix` before DuckDB's text.
    void check(DUCKDB_V2_ERROR code, const std::string& prefix = "") const {
        if (code != DUCKDB_V2_ERROR_NONE) throw DuckyError(prefix + text());
    }

   private:
    duckdb_v2_error_info_handle info_ = nullptr;
};

// Exceptions must not cross into DuckDB, so they go through the callback's `err`.
template <typename Body>
void report(duckdb_v2_error_info_handle* err, Body&& body) {
    guard(std::forward<Body>(body), [&](const char* what) {
        duckdb_v2_error_info_set_code(*err, DUCKDB_V2_ERROR_INPUT_INVALID);
        duckdb_v2_error_info_set_text(*err, what, std::strlen(what));
    });
}

// As report(), with `prefix` before what a Python callable raised.
template <typename Body>
void report_udf_error(duckdb_v2_error_info_handle* err, const char* prefix, Body&& body) {
    report(err, [&] {
        try {
            body();
        } catch (nb::python_error& e) {
            throw DuckyError(prefix + std::string(e.what()));
        } catch (const std::exception& e) {
            throw DuckyError(prefix + std::string(e.what()));
        }
    });
}

// Owns a v2 handle, which `Destroy` frees.
template <typename T, DUCKDB_V2_ERROR (*Destroy)(T*)>
class V2Handle {
   public:
    V2Handle() = default;
    explicit V2Handle(T handle) : handle_(handle) {}
    ~V2Handle() { reset(); }

    V2Handle(const V2Handle&) = delete;
    V2Handle& operator=(const V2Handle&) = delete;
    V2Handle(V2Handle&& other) noexcept : handle_(other.release()) {}
    V2Handle& operator=(V2Handle&& other) noexcept {
        if (this != &other) {
            reset();
            handle_ = other.release();
        }
        return *this;
    }

    T get() const { return handle_; }
    explicit operator bool() const { return handle_ != nullptr; }
    // For a call that creates the handle. Frees the one held.
    T* out() {
        reset();
        return &handle_;
    }
    // For a call that takes the handle by address, as an array of one or to consume it.
    T* ptr() { return &handle_; }
    T release() { return std::exchange(handle_, nullptr); }
    void reset() {
        if (handle_) Destroy(&handle_);
        handle_ = nullptr;
    }

   private:
    T handle_ = nullptr;
};

// Owns handles laid out as the array the C API takes.
template <typename T, DUCKDB_V2_ERROR (*Destroy)(T*)>
class V2HandleList {
   public:
    V2HandleList() = default;
    ~V2HandleList() {
        for (T& handle : handles_) Destroy(&handle);
    }

    V2HandleList(const V2HandleList&) = delete;
    V2HandleList& operator=(const V2HandleList&) = delete;

    void push_back(V2Handle<T, Destroy> handle) {
        // Grown first, so a failed allocation leaves the handle with its owner.
        // Doubling keeps the pushes amortized constant, which reserving one more slot would not.
        if (handles_.size() == handles_.capacity()) {
            handles_.reserve(std::max<size_t>(4, 2 * handles_.capacity()));
        }
        handles_.push_back(handle.release());
    }
    T operator[](size_t i) const { return handles_[i]; }
    T* data() { return handles_.data(); }
    const T* data() const { return handles_.data(); }
    size_t size() const { return handles_.size(); }
    bool empty() const { return handles_.empty(); }

   private:
    std::vector<T> handles_;
};

// A function that was not registered frees its user data when it goes.
// That data's destructor takes the GIL, so the function goes with the GIL released.
template <typename T, DUCKDB_V2_ERROR (*Destroy)(T*)>
DUCKDB_V2_ERROR destroy_releasing_gil(T* handle) {
    ScopedGilRelease release;
    return Destroy(handle);
}

// Closing a database destroys its functions, whose destructors take the GIL.
// The last handle to an instance therefore goes with the GIL released.
using V2Instance = V2Handle<duckdb_v2_instance_handle, &duckdb_v2_instance_destroy>;
using V2LogicalType = V2Handle<duckdb_v2_logical_type_handle, &duckdb_v2_logical_type_destroy>;
using V2LogicalTypes = V2HandleList<duckdb_v2_logical_type_handle, &duckdb_v2_logical_type_destroy>;
using V2Value = V2Handle<duckdb_v2_value_handle, &duckdb_v2_value_destroy>;
using V2Values = V2HandleList<duckdb_v2_value_handle, &duckdb_v2_value_destroy>;
using V2Schema = V2Handle<duckdb_v2_schema_handle, &duckdb_v2_schema_destroy>;
using V2QName = V2Handle<duckdb_v2_qname_handle, &duckdb_v2_qname_destroy>;
using V2TableDescription =
    V2Handle<duckdb_v2_table_description_handle, &duckdb_v2_table_description_destroy>;
using V2ColumnDescription =
    V2Handle<duckdb_v2_column_description_handle, &duckdb_v2_column_description_destroy>;
using V2DataChunk = V2Handle<duckdb_v2_data_chunk_handle, &duckdb_v2_data_chunk_destroy>;
using V2ArrowExporter =
    V2Handle<duckdb_v2_arrow_exporter_handle, &duckdb_v2_arrow_exporter_destroy>;
using V2ArrowImporter =
    V2Handle<duckdb_v2_arrow_importer_handle, &duckdb_v2_arrow_importer_destroy>;
using V2ArrowResult = V2Handle<duckdb_v2_arrow_result_handle, &duckdb_v2_arrow_result_destroy>;
using V2DataSource = V2Handle<duckdb_v2_data_source_handle, &duckdb_v2_data_source_destroy>;
using V2Operator = V2Handle<duckdb_v2_operator_handle, &duckdb_v2_operator_destroy>;
using V2ReplacementScan =
    V2Handle<duckdb_v2_replacement_scan_handle, &duckdb_v2_replacement_scan_destroy>;
using V2SqlStatement = V2Handle<duckdb_v2_sql_statement_handle, &duckdb_v2_sql_statement_destroy>;
using V2StatementIterator =
    V2Handle<duckdb_v2_statement_iterator_handle, &duckdb_v2_statement_iterator_destroy>;
using V2ObjectCacheEntry =
    V2Handle<duckdb_v2_object_cache_entry_handle, &duckdb_v2_object_cache_entry_destroy>;
using V2QueryMetrics = V2Handle<duckdb_v2_query_metrics_handle, &duckdb_v2_query_metrics_destroy>;
using V2Collection =
    V2Handle<duckdb_v2_column_data_collection_handle, &duckdb_v2_column_data_collection_destroy>;
using V2SharedScanState = V2Handle<duckdb_v2_column_data_collection_shared_scan_state_handle,
                                   &duckdb_v2_column_data_collection_shared_scan_state_destroy>;
using V2WorkerScanState = V2Handle<duckdb_v2_column_data_collection_worker_scan_state_handle,
                                   &duckdb_v2_column_data_collection_worker_scan_state_destroy>;
// Ending an unfinished query takes the client context lock, and so does destroying a plan.
// A query running Python callbacks on another thread may hold it while it waits for the GIL.
using V2Result =
    V2Handle<duckdb_v2_result_handle,
             &destroy_releasing_gil<duckdb_v2_result_handle, &duckdb_v2_result_destroy>>;
using V2PreparedStatement = V2Handle<duckdb_v2_prepared_statement_handle,
                                     &destroy_releasing_gil<duckdb_v2_prepared_statement_handle,
                                                            &duckdb_v2_prepared_statement_destroy>>;
using V2ScalarFunction = V2Handle<
    duckdb_v2_scalar_function_handle,
    &destroy_releasing_gil<duckdb_v2_scalar_function_handle, &duckdb_v2_scalar_function_destroy>>;
using V2AggregateFunction = V2Handle<duckdb_v2_aggregate_function_handle,
                                     &destroy_releasing_gil<duckdb_v2_aggregate_function_handle,
                                                            &duckdb_v2_aggregate_function_destroy>>;
using V2TableFunction = V2Handle<
    duckdb_v2_table_function_handle,
    &destroy_releasing_gil<duckdb_v2_table_function_handle, &duckdb_v2_table_function_destroy>>;

// For data without Python objects, which any thread may free.
template <typename T>
void plain_delete(void* ptr) {
    delete static_cast<T*>(ptr);
}

// Hands `data` to DuckDB through `setter`, one of the C API's set_user_data kind.
// DuckDB then frees it with `destroy`, whether or not what it was set on is ever used.
// A setter that fails leaves the data with us, so it is freed here, the same way.
template <typename Setter, typename Target, typename T>
void v2_set_owned(Setter setter, Target target, std::unique_ptr<T> data,
                  duckdb_v2_opaque_destroy_fn destroy, V2Error& err,
                  const std::string& failed = "") {
    duckdb_v2_opaque opaque{data.release(), destroy, nullptr};
    DUCKDB_V2_ERROR code = setter(target, &opaque, err.out());
    if (code != DUCKDB_V2_ERROR_NONE) destroy(opaque.ptr);
    err.check(code, failed);
}

// For data with Python objects: freed under the GIL, which the freeing thread may lack.
template <typename Setter, typename Target, typename T>
void v2_set_owned(Setter setter, Target target, std::unique_ptr<T> data, V2Error& err,
                  const std::string& failed = "") {
    v2_set_owned(setter, target, std::move(data), &gil_delete<T>, err, failed);
}

// A connection's factory sees its open transaction, so types created there parse without a query.
inline V2LogicalType v2_parse_type(duckdb_v2_factory_handle factory, const std::string& text) {
    if (text.empty()) throw DuckyError("ducky: empty type string");
    V2LogicalType out;
    V2Error err;
    DUCKDB_V2_ERROR code;
    {
        // Takes the client context lock, which a query elsewhere may hold while it needs the GIL.
        ScopedGilRelease release;
        code = duckdb_v2_factory_create_type_from_text(factory, text.data(), text.size(), out.out(),
                                                       err.out());
    }
    err.check(code, "ducky: invalid DuckDB type '" + text + "': ");
    return out;
}

// A type without parameters.
inline V2LogicalType v2_type_from_id(duckdb_v2_factory_handle factory, DUCKDB_V2_LOGICAL_TYPE_ID id,
                                     V2Error& err, const std::string& failed = "") {
    V2LogicalType out;
    err.check(duckdb_v2_factory_create_type_from_id(factory, id, nullptr, nullptr, nullptr, 0,
                                                    out.out(), err.out()),
              failed);
    return out;
}

inline std::string v2_type_name(duckdb_v2_logical_type_handle type) {
    const char* name = nullptr;
    idx_t length = 0;
    if (duckdb_v2_logical_type_get_name(type, &name, &length, nullptr) != DUCKDB_V2_ERROR_NONE) {
        return "unknown";
    }
    return std::string(name, length);
}

inline bool row_is_valid(const uint64_t* validity, idx_t row) {
    return !validity || ((validity[row / 64] >> (row % 64)) & 1);
}

// Takes the validity mask on first use, since most outputs have no NULLs.
inline void set_row_null(duckdb_v2_vector_handle vector, uint64_t*& validity, idx_t row) {
    if (!validity) {
        V2Error e;
        e.check(duckdb_v2_vector_flat_get_validity_mutable(vector, &validity, e.out()));
    }
    validity[row / 64] &= ~(static_cast<uint64_t>(1) << (row % 64));
}

}  // namespace ducky
