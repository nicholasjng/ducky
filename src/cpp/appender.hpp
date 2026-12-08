#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <tsl/robin_map.h>

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "database.hpp"
#include "duckdb.h"
#include "nb.hpp"

namespace ducky {

class Connection;

class Appender {
   public:
    Appender(Connection& connection, std::string table, std::optional<std::string> schema,
             std::optional<std::string> catalog);
    ~Appender();

    Appender(const Appender&) = delete;
    Appender& operator=(const Appender&) = delete;

    std::vector<std::string> column_names() const;
    std::vector<std::string> column_types() const;

    void append_row(nb::args values);

    // Columns left out take their DEFAULT, or NULL.
    void append_columns(nb::dict columns, nb::object masks);

    void append_arrow(nb::object source);

    void flush();

    // Idempotent.
    void close();

   private:
    std::unique_lock<std::mutex> lock_open();
    void append_column_slices(const std::vector<idx_t>& present,
                              const std::vector<nb::ndarray<nb::ro, nb::c_contig>>& arrays,
                              const std::vector<nb::ndarray<nb::ro, nb::c_contig>>& masks,
                              const std::vector<bool>& mask_present, int64_t n_rows);
    void check_state(duckdb_state state, const char* what);

    idx_t resolve(const std::string& name) const;

    duckdb_appender handle_ = nullptr;
    std::vector<std::string> names_;
    tsl::robin_map<std::string, idx_t> name_to_idx_;
    std::vector<duckdb_logical_type> types_;  // owned
    std::vector<duckdb_type> type_ids_;
    std::vector<bool> has_default_;
    std::shared_ptr<DuckDBHandle> connection_;
    // Guards handle_.
    // Appends and flushes release the GIL, so nb::lock_self alone doesn't keep close() out.
    std::mutex mu_;
};

}  // namespace ducky
