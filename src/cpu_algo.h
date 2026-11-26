#ifndef CPU_ALGO_H
#define CPU_ALGO_H

#include "graph.h"

inline bool deg_less(int a, int deg_a, int b, int deg_b) {
    return (deg_a < deg_b) || (deg_a == deg_b && a < b);
}

// Count common elements in two sorted vectors
inline long long intersect_cnt(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.empty() || b.empty()) return 0;

    // If sizes are very skewed, binary-search the smaller into the larger
    if (a.size() * 8 < b.size()) {
        long long cnt = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::binary_search(b.begin(), b.end(), a[i])) cnt++;
        }
        return cnt;
    }
    if (b.size() * 8 < a.size()) {
        long long cnt = 0;
        for (size_t i = 0; i < b.size(); ++i) {
            if (std::binary_search(a.begin(), a.end(), b[i])) cnt++;
        }
        return cnt;
    }

    size_t ia = 0, ib = 0;
    long long cnt = 0;
    while (ia < a.size() && ib < b.size()) {
        if (a[ia] < b[ib]) {
            ia++;
        } else if (a[ia] > b[ib]) {
            ib++;
        } else {
            cnt++;
            ia++;
            ib++;
        }
    }
    return cnt;
}

// Exact static triangle count using degree orientation (each triangle counted once)
inline long long cpu_static_tc(const dyn_graph& g) {
    long long total = 0;
    for (int u = 0; u < g.n; ++u) {
        int deg_u = (int)g.adj[u].size();
        for (size_t i = 0; i < g.adj[u].size(); ++i) {
            int v = g.adj[u][i];
            int deg_v = (int)g.adj[v].size();
            if (!deg_less(u, deg_u, v, deg_v)) continue;

            for (size_t j = 0; j < g.adj[u].size(); ++j) {
                int w = g.adj[u][j];
                int deg_w = (int)g.adj[w].size();
                if (!deg_less(v, deg_v, w, deg_w)) continue;
                if (std::binary_search(g.adj[v].begin(), g.adj[v].end(), w)) {
                    total++;
                }
            }
        }
    }
    return total;
}

// Apply a batch of edge updates and update tri_cnt incrementally on CPU.
// Skips self-loops, out-of-range vertices, duplicate insertions, and missing deletions.
inline void cpu_dynamic_tc(dyn_graph& g,
                           const std::vector<edge_op>& batch,
                           long long& tri_cnt) {
    for (size_t i = 0; i < batch.size(); ++i) {
        const edge_op& e = batch[i];
        if (!g.valid_edge(e.u, e.v)) continue;
        int u = std::min(e.u, e.v);
        int v = std::max(e.u, e.v);

        if (e.ins) {
            if (g.has_edge(u, v)) continue;
            long long delta = intersect_cnt(g.adj[u], g.adj[v]);
            g.add_edge(u, v);
            tri_cnt += delta;
        } else {
            if (!g.has_edge(u, v)) continue;
            long long delta = intersect_cnt(g.adj[u], g.adj[v]);
            g.del_edge(u, v);
            tri_cnt -= delta;
        }
    }
}

struct union_find {
    std::vector<int> parent;
    std::vector<int> rnk;
    int num_cc = 0;

    void init(int n) {
        parent.resize(n);
        rnk.assign(n, 0);
        for (int i = 0; i < n; ++i) parent[i] = i;
        num_cc = n;
    }

    int find(int x) {
        int root = x;
        while (parent[root] != root) {
            root = parent[root];
        }
        while (parent[x] != root) {
            int nxt = parent[x];
            parent[x] = root;
            x = nxt;
        }
        return root;
    }

    bool unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return false;
        if (rnk[a] < rnk[b]) std::swap(a, b);
        parent[b] = a;
        if (rnk[a] == rnk[b]) rnk[a]++;
        num_cc--;
        return true;
    }
};

inline int cpu_static_cc(const dyn_graph& g,
                         union_find& uf,
                         std::vector<int>& comp) {
    uf.init(g.n);
    for (int u = 0; u < g.n; ++u) {
        for (size_t i = 0; i < g.adj[u].size(); ++i) {
            int v = g.adj[u][i];
            if (v > u) {
                uf.unite(u, v);
            }
        }
    }
    comp.resize(g.n);
    for (int u = 0; u < g.n; ++u) {
        comp[u] = uf.find(u);
    }
    return uf.num_cc;
}

inline int cpu_dynamic_cc(dyn_graph& g,
                          const std::vector<edge_op>& batch,
                          union_find& uf,
                          std::vector<int>& comp) {
    bool need_recompute = false;
    for (size_t i = 0; i < batch.size(); ++i) {
        const edge_op& e = batch[i];
        if (!g.valid_edge(e.u, e.v)) continue;
        if (e.ins) {
            if (g.add_edge(e.u, e.v)) {
                uf.unite(e.u, e.v);
            }
        } else {
            if (g.del_edge(e.u, e.v)) {
                need_recompute = true;
            }
        }
    }

    if (need_recompute) {
        return cpu_static_cc(g, uf, comp);
    }

    comp.resize(g.n);
    for (int u = 0; u < g.n; ++u) {
        comp[u] = uf.find(u);
    }
    return uf.num_cc;
}

inline int count_components(const std::vector<int>& comp) {
    if (comp.empty()) return 0;
    std::unordered_set<int> s(comp.begin(), comp.end());
    return (int)s.size();
}

// Canonical normalization of component labels:
// Maps arbitrary root IDs (from Union-Find or Shiloach-Vishkin) to sequential
// IDs 0, 1, 2, ... based on first appearance in vertex order 0..n-1.
// This allows direct 1-to-1 array comparison between CPU and GPU partitions.
inline std::vector<int> normalize_components(const std::vector<int>& comp) {
    int n = (int)comp.size();
    std::vector<int> norm(n, -1);
    std::unordered_map<int, int> label_map;
    int next_id = 0;
    for (int i = 0; i < n; ++i) {
        int root = comp[i];
        auto it = label_map.find(root);
        if (it == label_map.end()) {
            label_map[root] = next_id;
            norm[i] = next_id;
            next_id++;
        } else {
            norm[i] = it->second;
        }
    }
    return norm;
}

// Check that two label arrays represent the exact same vertex partition
// by comparing their canonically normalized component assignments.
inline bool components_match(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return false;
    return normalize_components(a) == normalize_components(b);
}

#endif

