#include "profile.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ducky.hpp"
#include "gil.hpp"

namespace ducky {

namespace {

// Renders values as v1 did, so existing profile readers parse them unchanged.
std::vector<std::pair<std::string, std::string>> read_metrics(
    duckdb_v2_query_metrics_node_handle node) {
    std::vector<std::pair<std::string, std::string>> out;
    idx_t count = 0;
    duckdb_v2_query_metrics_node_get_metric_count(node, &count, nullptr);
    std::vector<char> text;
    for (idx_t i = 0; i < count; ++i) {
        const char* name = nullptr;
        idx_t name_length = 0;
        V2Value value;
        if (duckdb_v2_query_metrics_node_get_metric_name(node, i, &name, &name_length, nullptr) !=
                DUCKDB_V2_ERROR_NONE ||
            duckdb_v2_query_metrics_node_get_metric_value(node, i, value.out(), nullptr) !=
                DUCKDB_V2_ERROR_NONE) {
            continue;
        }
        idx_t length = 0;
        if (duckdb_v2_value_to_string(value.get(), nullptr, 0, &length, nullptr) !=
            DUCKDB_V2_ERROR_NONE) {
            continue;
        }
        text.resize(length + 1);
        if (duckdb_v2_value_to_string(value.get(), text.data(), text.size(), &length, nullptr) ==
            DUCKDB_V2_ERROR_NONE) {
            out.emplace_back(std::string(name, name_length), std::string(text.data(), length));
        }
    }
    return out;
}

nb::dict profile_node(nb::dict metrics, nb::list children) {
    nb::dict node;
    node["metrics"] = std::move(metrics);
    node["children"] = std::move(children);
    return node;
}

// Keys drop `operator.`, as v1's did.
nb::dict walk_operator(duckdb_v2_query_metrics_node_handle node) {
    constexpr std::string_view kPrefix = "operator.";
    nb::dict metrics;
    for (auto& [name, text] : read_metrics(node)) {
        std::string_view key = name;
        if (key.substr(0, kPrefix.size()) == kPrefix) key.remove_prefix(kPrefix.size());
        metrics[nb::str(key.data(), key.size())] = nb::str(text.data(), text.size());
    }
    nb::list children;
    idx_t count = 0;
    duckdb_v2_query_metrics_node_get_child_count(node, &count, nullptr);
    for (idx_t i = 0; i < count; ++i) {
        duckdb_v2_query_metrics_node_handle child = nullptr;
        if (duckdb_v2_query_metrics_node_get_child(node, i, &child, nullptr) ==
            DUCKDB_V2_ERROR_NONE) {
            children.append(walk_operator(child));
        }
    }
    return profile_node(std::move(metrics), std::move(children));
}

}  // namespace

nb::object profile_tree(duckdb_v2_connection_handle con) {
    V2QueryMetrics metrics;
    V2Error err;
    DUCKDB_V2_ERROR code;
    {
        ScopedGilRelease release;
        code = duckdb_v2_connection_get_query_metrics(con, metrics.out(), err.out());
    }
    // v1 reported the previous query's profile while a result streamed.
    if (code == DUCKDB_V2_ERROR_RESOURCE_IN_USE) {
        throw DuckyError("ducky: no profile while the connection has an open result");
    }
    err.check(code, "ducky: ");
    duckdb_v2_query_metrics_node_handle root = nullptr;
    err.check(duckdb_v2_query_metrics_get_root(metrics.get(), &root, err.out()), "ducky: ");
    idx_t count = 0;
    duckdb_v2_query_metrics_node_get_child_count(root, &count, nullptr);
    if (count == 0) return nb::none();

    nb::list children;
    for (idx_t i = 0; i < count; ++i) {
        duckdb_v2_query_metrics_node_handle child = nullptr;
        if (duckdb_v2_query_metrics_node_get_child(root, i, &child, nullptr) ==
            DUCKDB_V2_ERROR_NONE) {
            children.append(walk_operator(child));
        }
    }
    std::vector<std::pair<std::string, nb::dict>> groups;
    for (auto& [name, text] : read_metrics(root)) {
        size_t dot = name.find('.');
        std::string group = dot == std::string::npos ? std::string() : name.substr(0, dot);
        std::string key = dot == std::string::npos ? name : name.substr(dot + 1);
        auto it = std::find_if(groups.begin(), groups.end(),
                               [&](const auto& entry) { return entry.first == group; });
        if (it == groups.end()) it = groups.insert(groups.end(), {group, nb::dict()});
        it->second[nb::str(key.data(), key.size())] = nb::str(text.data(), text.size());
    }
    for (auto& [group, group_metrics] : groups) {
        children.append(profile_node(std::move(group_metrics), nb::list()));
    }
    return profile_node(nb::dict(), std::move(children));
}

}  // namespace ducky
