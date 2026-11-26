#include "graph.h"
#include <random>

static long long pack_edge(int u, int v) {
    if (u > v) std::swap(u, v);
    return ((long long)u << 32) | (unsigned int)v;
}

static void save_graph(const std::string& path,
                       int n,
                       const std::vector<edge_pair>& edges) {
    std::ofstream fout(path);
    if (!fout) {
        fprintf(stderr, "error: cannot write %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    fout << n << " " << edges.size() << "\n";
    for (size_t i = 0; i < edges.size(); ++i) {
        fout << edges[i].u << " " << edges[i].v << "\n";
    }
    printf("  wrote %s (n=%d, m=%d)\n", path.c_str(), n, (int)edges.size());
}

static void save_updates(const std::string& path,
                         const std::vector<edge_op>& ops) {
    std::ofstream fout(path);
    if (!fout) {
        fprintf(stderr, "error: cannot write %s\n", path.c_str());
        exit(EXIT_FAILURE);
    }
    for (size_t i = 0; i < ops.size(); ++i) {
        fout << (ops[i].ins ? 'I' : 'D') << " " << ops[i].u << " " << ops[i].v << "\n";
    }
    printf("  wrote %s (%d updates)\n", path.c_str(), (int)ops.size());
}

static std::vector<edge_pair> gen_er(int n, int target_m, std::mt19937& rng) {
    std::unordered_set<long long> used;
    used.reserve((size_t)target_m * 2 + 16);
    std::uniform_int_distribution<int> dist(0, n - 1);

    std::vector<edge_pair> edges;
    edges.reserve(target_m);
    long long max_possible = (long long)n * (n - 1) / 2;
    int goal = (target_m < max_possible) ? target_m : (int)max_possible;

    while ((int)edges.size() < goal) {
        int u = dist(rng);
        int v = dist(rng);
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        long long k = pack_edge(u, v);
        if (used.insert(k).second) {
            edges.push_back({u, v});
        }
    }
    std::sort(edges.begin(), edges.end());
    return edges;
}

// Barabasi-Albert scale-free graph for skewed vertex degrees
static std::vector<edge_pair> gen_skewed(int n, int k_attach, std::mt19937& rng) {
    int m0 = std::min(n, k_attach + 1);
    std::vector<int> stubs;
    std::unordered_set<long long> used;
    std::vector<edge_pair> edges;

    for (int u = 0; u < m0; ++u) {
        for (int v = u + 1; v < m0; ++v) {
            used.insert(pack_edge(u, v));
            edges.push_back({u, v});
            stubs.push_back(u);
            stubs.push_back(v);
        }
    }

    for (int u = m0; u < n; ++u) {
        std::vector<int> picked;
        int tries = 0;
        while ((int)picked.size() < k_attach && tries < k_attach * 20) {
            tries++;
            int idx = (int)(rng() % stubs.size());
            int v = stubs[idx];
            if (v == u) continue;
            long long k = pack_edge(u, v);
            if (used.insert(k).second) {
                picked.push_back(v);
                edges.push_back({v, u});
            }
        }
        for (size_t i = 0; i < picked.size(); ++i) {
            stubs.push_back(u);
            stubs.push_back(picked[i]);
        }
    }
    std::sort(edges.begin(), edges.end());
    return edges;
}

// Multi-component clustered graph + updates that merge and split components
static void gen_clustered(const std::string& dir, std::mt19937& rng) {
    int num_clusters = 25;
    int csize = 200;
    int n = num_clusters * csize;

    std::unordered_set<long long> used;
    std::vector<edge_pair> edges;
    std::vector<edge_pair> bridges;

    for (int c = 0; c < num_clusters; ++c) {
        int base = c * csize;
        // Connect cluster as a spanning tree + random internal edges
        for (int i = 1; i < csize; ++i) {
            int p = (int)(rng() % i);
            int u = base + p, v = base + i;
            if (u > v) std::swap(u, v);
            if (used.insert(pack_edge(u, v)).second) {
                edges.push_back({u, v});
            }
        }
        int extra = csize * 4;
        for (int e = 0; e < extra; ++e) {
            int u = base + (int)(rng() % csize);
            int v = base + (int)(rng() % csize);
            if (u == v) continue;
            if (u > v) std::swap(u, v);
            if (used.insert(pack_edge(u, v)).second) {
                edges.push_back({u, v});
            }
        }
    }

    // Add a few bridges between clusters 0..9 so we can test deletion splits too
    for (int c = 0; c < 9; ++c) {
        int u = c * csize;
        int v = (c + 1) * csize;
        if (used.insert(pack_edge(u, v)).second) {
            edges.push_back({u, v});
            bridges.push_back({u, v});
        }
    }
    std::sort(edges.begin(), edges.end());
    save_graph(dir + "/clustered.el", n, edges);

    std::vector<edge_op> ops;
    // First delete bridges (splits components), then insert cross-cluster edges (merges)
    for (size_t i = 0; i < bridges.size(); ++i) {
        ops.push_back({bridges[i].u, bridges[i].v, false});
    }
    for (int i = 0; i < 200; ++i) {
        int c1 = (int)(rng() % num_clusters);
        int c2 = (int)(rng() % num_clusters);
        int u = c1 * csize + (int)(rng() % csize);
        int v = c2 * csize + (int)(rng() % csize);
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        long long k = pack_edge(u, v);
        if (used.insert(k).second) {
            ops.push_back({u, v, true});
            edges.push_back({u, v});
        }
    }
    for (int i = 0; i < 190 && !edges.empty(); ++i) {
        int idx = (int)(rng() % edges.size());
        ops.push_back({edges[idx].u, edges[idx].v, false});
        edges.erase(edges.begin() + idx);
    }
    save_updates(dir + "/clustered.upd", ops);
}

static std::vector<edge_op> gen_random_updates(int n,
                                               const std::vector<edge_pair>& init_edges,
                                               int num_ins,
                                               int num_del,
                                               std::mt19937& rng) {
    std::unordered_set<long long> active;
    active.reserve(init_edges.size() * 2 + num_ins + 16);
    std::vector<edge_pair> cur = init_edges;
    for (size_t i = 0; i < cur.size(); ++i) {
        active.insert(pack_edge(cur[i].u, cur[i].v));
    }

    std::vector<edge_op> ops;
    std::uniform_int_distribution<int> dist(0, n - 1);

    int done_ins = 0;
    while (done_ins < num_ins) {
        int u = dist(rng);
        int v = dist(rng);
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        long long k = pack_edge(u, v);
        if (active.insert(k).second) {
            ops.push_back({u, v, true});
            cur.push_back({u, v});
            done_ins++;
        }
    }

    int done_del = 0;
    while (done_del < num_del && !cur.empty()) {
        int idx = (int)(rng() % cur.size());
        edge_pair e = cur[idx];
        cur[idx] = cur.back();
        cur.pop_back();
        active.erase(pack_edge(e.u, e.v));
        ops.push_back({e.u, e.v, false});
        done_del++;
    }

    std::shuffle(ops.begin(), ops.end(), rng);
    return ops;
}

static void gen_small_edge_case_set(const std::string& dir) {
    int n = 20;
    std::vector<edge_pair> edges = {
        {0, 1}, {1, 2}, {0, 2}, {2, 3}, {3, 4}, {2, 4},
        {5, 6}, {6, 7}, {5, 7}, {7, 8},
        {10, 11}, {11, 12}, {12, 13}, {10, 13},
        {15, 16}, {16, 17}, {15, 17}, {17, 18}, {18, 19}
    };
    save_graph(dir + "/small.el", n, edges);

    // Deliberately includes valid updates, multi-edge new triangle, duplicates,
    // missing deletion, self-loop, and component merges/splits
    std::vector<edge_op> ops = {
        {10, 12, true},
        {11, 13, true},
        {4, 5, true},
        {0, 1, false},
        {0, 1, false},   // duplicate delete (must be ignored)
        {2, 4, true},    // duplicate insert (must be ignored)
        {9, 9, true},    // self-loop (must be ignored)
        {14, 15, true},
        {14, 16, true},
        {14, 17, true},  // forms triangles together with previous 2 inserts
        {5, 7, false},
        {7, 8, false},
        {15, 16, false},
        {15, 17, false},
        {16, 17, false}  // deletes all 3 edges of triangle {15, 16, 17}
    };
    save_updates(dir + "/small.upd", ops);
}

int main(int argc, char** argv) {
    std::string dir = "data";
    if (argc >= 2) dir = argv[1];

    std::mt19937 rng(42);
    printf("generating datasets in %s/\n", dir.c_str());

    printf("[small]\n");
    gen_small_edge_case_set(dir);

    printf("[medium]\n");
    std::vector<edge_pair> med_e = gen_er(2000, 20000, rng);
    save_graph(dir + "/medium.el", 2000, med_e);
    std::vector<edge_op> med_u = gen_random_updates(2000, med_e, 120, 80, rng);
    save_updates(dir + "/medium.upd", med_u);

    printf("[skewed]\n");
    std::vector<edge_pair> skew_e = gen_skewed(10000, 5, rng);
    save_graph(dir + "/skewed.el", 10000, skew_e);
    std::vector<edge_op> skew_u = gen_random_updates(10000, skew_e, 300, 200, rng);
    save_updates(dir + "/skewed.upd", skew_u);

    printf("[clustered]\n");
    gen_clustered(dir, rng);

    printf("[sparse]\n");
    std::vector<edge_pair> sp_e = gen_er(3000, 3000, rng);
    save_graph(dir + "/sparse.el", 3000, sp_e);
    std::vector<edge_op> sp_u = gen_random_updates(3000, sp_e, 60, 40, rng);
    save_updates(dir + "/sparse.upd", sp_u);

    printf("[dense]\n");
    std::vector<edge_pair> dn_e = gen_er(500, 25000, rng);
    save_graph(dir + "/dense.el", 500, dn_e);
    std::vector<edge_op> dn_u = gen_random_updates(500, dn_e, 150, 100, rng);
    save_updates(dir + "/dense.upd", dn_u);

    printf("[large]\n");
    std::vector<edge_pair> lg_e = gen_er(20000, 200000, rng);
    save_graph(dir + "/large.el", 20000, lg_e);
    std::vector<edge_op> lg_u = gen_random_updates(20000, lg_e, 600, 400, rng);
    save_updates(dir + "/large.upd", lg_u);

    printf("done.\n");
    return 0;
}
