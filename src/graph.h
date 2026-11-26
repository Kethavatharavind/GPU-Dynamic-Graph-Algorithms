#ifndef GRAPH_H
#define GRAPH_H

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct my_timer {
    std::chrono::high_resolution_clock::time_point t0;

    void start() {
        t0 = std::chrono::high_resolution_clock::now();
    }

    double stop_ms() const {
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

struct edge_op {
    int u;
    int v;
    bool ins;
};

struct edge_pair {
    int u;
    int v;

    bool operator<(const edge_pair& other) const {
        if (u != other.u) return u < other.u;
        return v < other.v;
    }

    bool operator==(const edge_pair& other) const {
        return u == other.u && v == other.v;
    }
};

// Undirected graph in CSR format (each edge stored in both directions)
struct csr_graph {
    int n = 0;
    int m = 0;
    std::vector<int> row;
    std::vector<int> col;
    std::vector<int> deg;

    void from_adj(const std::vector<std::vector<int>>& adj) {
        n = (int)adj.size();
        row.assign(n + 1, 0);
        deg.assign(n, 0);
        for (int u = 0; u < n; ++u) {
            deg[u] = (int)adj[u].size();
            row[u + 1] = row[u] + deg[u];
        }
        m = row[n];
        col.resize(m);
        for (int u = 0; u < n; ++u) {
            for (int k = 0; k < deg[u]; ++k) {
                col[row[u] + k] = adj[u][k];
            }
        }
    }

    size_t bytes() const {
        return row.size() * sizeof(int) + col.size() * sizeof(int);
    }
};

// Simple undirected dynamic graph with sorted adjacency lists
struct dyn_graph {
    int n = 0;
    long long num_edges = 0;
    std::vector<std::vector<int>> adj;

    dyn_graph() = default;
    explicit dyn_graph(int num_v) : n(num_v), num_edges(0), adj(num_v) {}

    bool valid_edge(int u, int v) const {
        if (u < 0 || u >= n || v < 0 || v >= n) return false;
        if (u == v) return false;
        return true;
    }

    bool has_edge(int u, int v) const {
        if (!valid_edge(u, v)) return false;
        if (adj[u].size() > adj[v].size()) {
            return std::binary_search(adj[v].begin(), adj[v].end(), u);
        }
        return std::binary_search(adj[u].begin(), adj[u].end(), v);
    }

    bool add_edge(int a, int b) {
        if (!valid_edge(a, b)) return false;
        int u = std::min(a, b);
        int v = std::max(a, b);
        if (has_edge(u, v)) return false;

        auto it_u = std::lower_bound(adj[u].begin(), adj[u].end(), v);
        adj[u].insert(it_u, v);
        auto it_v = std::lower_bound(adj[v].begin(), adj[v].end(), u);
        adj[v].insert(it_v, u);
        num_edges++;
        return true;
    }

    bool del_edge(int a, int b) {
        if (!valid_edge(a, b)) return false;
        int u = std::min(a, b);
        int v = std::max(a, b);
        if (!has_edge(u, v)) return false;

        auto it_u = std::lower_bound(adj[u].begin(), adj[u].end(), v);
        adj[u].erase(it_u);
        auto it_v = std::lower_bound(adj[v].begin(), adj[v].end(), u);
        adj[v].erase(it_v);
        num_edges--;
        return true;
    }

    bool apply_op(const edge_op& e) {
        return e.ins ? add_edge(e.u, e.v) : del_edge(e.u, e.v);
    }

    csr_graph to_csr() const {
        csr_graph g;
        g.from_adj(adj);
        return g;
    }
};

// Collapse duplicate/conflicting operations in a batch against current graph g.
// Produces sorted, deduplicated net deletions and net insertions.
inline void resolve_batch(const dyn_graph& g,
                          const std::vector<edge_op>& batch,
                          std::vector<edge_pair>& net_del,
                          std::vector<edge_pair>& net_ins) {
    net_del.clear();
    net_ins.clear();

    std::unordered_map<long long, bool> final_state;
    final_state.reserve(batch.size() * 2 + 1);

    for (size_t i = 0; i < batch.size(); ++i) {
        const edge_op& e = batch[i];
        if (!g.valid_edge(e.u, e.v)) continue;
        int u = std::min(e.u, e.v);
        int v = std::max(e.u, e.v);
        long long key = ((long long)u << 32) | (unsigned int)v;
        final_state[key] = e.ins;
    }

    for (auto it = final_state.begin(); it != final_state.end(); ++it) {
        int u = (int)(it->first >> 32);
        int v = (int)(unsigned int)(it->first & 0xffffffffLL);
        bool want = it->second;
        bool had = g.has_edge(u, v);
        if (had && !want) {
            net_del.push_back({u, v});
        } else if (!had && want) {
            net_ins.push_back({u, v});
        }
    }

    std::sort(net_del.begin(), net_del.end());
    std::sort(net_ins.begin(), net_ins.end());
}

inline dyn_graph load_graph(const std::string& path, int* skipped = nullptr) {
    std::ifstream fin(path);
    if (!fin) {
        fprintf(stderr, "error: cannot open graph file %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }

    int n = 0;
    long long m = 0;
    if (!(fin >> n >> m) || n < 0 || m < 0) {
        fprintf(stderr, "error: invalid header in %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }

    dyn_graph g(n);
    int bad_cnt = 0;
    for (long long i = 0; i < m; ++i) {
        int u = 0, v = 0;
        if (!(fin >> u >> v)) break;
        if (!g.add_edge(u, v)) {
            bad_cnt++;
        }
    }
    if (skipped) *skipped = bad_cnt;
    return g;
}

inline std::vector<edge_op> load_updates(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) {
        fprintf(stderr, "error: cannot open update file %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }

    std::vector<edge_op> ops;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        char op_ch = 0;
        int u = 0, v = 0;
        if (!(iss >> op_ch >> u >> v)) continue;
        if (op_ch == 'I' || op_ch == 'i') {
            ops.push_back({u, v, true});
        } else if (op_ch == 'D' || op_ch == 'd') {
            ops.push_back({u, v, false});
        }
    }
    return ops;
}

#endif

