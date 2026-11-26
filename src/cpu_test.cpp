#include "cpu_algo.h"
#include <cinttypes>
#include <queue>
#include <random>

static long long brute_tc(const dyn_graph& g) {
    long long cnt = 0;
    for (int u = 0; u < g.n; ++u) {
        for (int v = u + 1; v < g.n; ++v) {
            if (!g.has_edge(u, v)) continue;
            for (int w = v + 1; w < g.n; ++w) {
                if (g.has_edge(u, w) && g.has_edge(v, w)) {
                    cnt++;
                }
            }
        }
    }
    return cnt;
}

static int bfs_cc(const dyn_graph& g, std::vector<int>& comp) {
    comp.assign(g.n, -1);
    int num = 0;
    std::queue<int> q;
    for (int s = 0; s < g.n; ++s) {
        if (comp[s] != -1) continue;
        comp[s] = num;
        q.push(s);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            for (size_t i = 0; i < g.adj[u].size(); ++i) {
                int v = g.adj[u][i];
                if (comp[v] == -1) {
                    comp[v] = num;
                    q.push(v);
                }
            }
        }
        num++;
    }
    return num;
}

static int find_edge_sorted(const std::vector<edge_pair>& edges, int u, int v) {
    int lo = 0, hi = (int)edges.size();
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (edges[mid].u < u || (edges[mid].u == u && edges[mid].v < v)) {
            lo = mid + 1;
        } else if (edges[mid].u > u || (edges[mid].u == u && edges[mid].v > v)) {
            hi = mid;
        } else {
            return mid;
        }
    }
    return -1;
}

// Mirrors tc_batch_delta_kernel tie-breaking logic
static long long batch_delta_sim(const dyn_graph& g, const std::vector<edge_pair>& upd) {
    long long total = 0;
    for (int idx = 0; idx < (int)upd.size(); ++idx) {
        int u = upd[idx].u;
        int v = upd[idx].v;
        int a = u, b = v;
        if (g.adj[v].size() < g.adj[u].size()) {
            a = v;
            b = u;
        }
        for (size_t i = 0; i < g.adj[a].size(); ++i) {
            int w = g.adj[a][i];
            if (w == b) continue;
            if (g.has_edge(b, w)) {
                int u1 = std::min(u, w), v1 = std::max(u, w);
                int p1 = find_edge_sorted(upd, u1, v1);
                if (p1 != -1 && p1 < idx) continue;

                int u2 = std::min(v, w), v2 = std::max(v, w);
                int p2 = find_edge_sorted(upd, u2, v2);
                if (p2 != -1 && p2 < idx) continue;

                total++;
            }
        }
    }
    return total;
}

// Mirrors Shiloach-Vishkin + affected-component reset from components.cuh
static void sv_flatten_sim(std::vector<int>& comp) {
    int n = (int)comp.size();
    std::vector<int> tmp(n);
    bool jump_changed = true;
    while (jump_changed) {
        jump_changed = false;
        for (int u = 0; u < n; ++u) {
            int p = comp[u];
            int gp = comp[p];
            tmp[u] = gp;
            if (gp != p) jump_changed = true;
        }
        comp.swap(tmp);
    }
}

static void sv_solve_csr_sim(const csr_graph& csr, std::vector<int>& comp) {
    if (csr.n <= 0 || csr.m <= 0) return;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int u = 0; u < csr.n; ++u) {
            int cu = comp[u];
            for (int i = csr.row[u]; i < csr.row[u + 1]; ++i) {
                int cv = comp[csr.col[i]];
                if (cu != cv) {
                    int hi = std::max(cu, cv);
                    int lo = std::min(cu, cv);
                    if (lo < comp[hi]) comp[hi] = lo;
                    changed = true;
                }
            }
        }
        if (changed) sv_flatten_sim(comp);
    }
}

static int sv_static_sim(const dyn_graph& g, std::vector<int>& comp) {
    comp.resize(g.n);
    for (int u = 0; u < g.n; ++u) comp[u] = u;
    sv_solve_csr_sim(g.to_csr(), comp);
    return count_components(comp);
}

static int sv_dynamic_sim(dyn_graph& g, const std::vector<edge_op>& batch, std::vector<int>& comp) {
    if (g.n == 0) {
        comp.clear();
        return 0;
    }
    std::vector<edge_pair> net_del, net_ins;
    resolve_batch(g, batch, net_del, net_ins);
    if (net_del.empty() && net_ins.empty()) return count_components(comp);

    if (net_del.empty()) {
        for (size_t i = 0; i < net_ins.size(); ++i) {
            g.add_edge(net_ins[i].u, net_ins[i].v);
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < net_ins.size(); ++i) {
                int cu = comp[net_ins[i].u];
                int cv = comp[net_ins[i].v];
                if (cu != cv) {
                    int hi = std::max(cu, cv);
                    int lo = std::min(cu, cv);
                    if (lo < comp[hi]) comp[hi] = lo;
                    changed = true;
                }
            }
            if (changed) sv_flatten_sim(comp);
        }
    } else {
        std::vector<int> affected(g.n, 0);
        for (size_t i = 0; i < net_del.size(); ++i) {
            affected[comp[net_del[i].u]] = 1;
            affected[comp[net_del[i].v]] = 1;
        }
        for (int u = 0; u < g.n; ++u) {
            if (affected[comp[u]]) comp[u] = u;
        }
        for (size_t i = 0; i < net_del.size(); ++i) g.del_edge(net_del[i].u, net_del[i].v);
        for (size_t i = 0; i < net_ins.size(); ++i) g.add_edge(net_ins[i].u, net_ins[i].v);
        sv_solve_csr_sim(g.to_csr(), comp);
    }
    return count_components(comp);
}

static bool apply_tc_batch_both(dyn_graph& g_seq,
                                dyn_graph& g_bat,
                                const std::vector<edge_op>& batch,
                                long long& tc_seq,
                                long long& tc_bat,
                                const char* tag) {
    cpu_dynamic_tc(g_seq, batch, tc_seq);

    std::vector<edge_pair> nd, ni;
    resolve_batch(g_bat, batch, nd, ni);
    long long des = batch_delta_sim(g_bat, nd);
    for (size_t i = 0; i < nd.size(); ++i) g_bat.del_edge(nd[i].u, nd[i].v);
    for (size_t i = 0; i < ni.size(); ++i) g_bat.add_edge(ni[i].u, ni[i].v);
    long long cre = batch_delta_sim(g_bat, ni);
    tc_bat = tc_bat + cre - des;

    long long recount = cpu_static_tc(g_bat);
    if (tc_seq != tc_bat || tc_seq != recount) {
        printf("[FAIL] %s tc mismatch: seq=%" PRId64 " bat=%" PRId64 " recount=%" PRId64 "\n",
               tag, (int64_t)tc_seq, (int64_t)tc_bat, (int64_t)recount);
        return false;
    }
    return true;
}

static bool apply_cc_batch_both(dyn_graph& g_uf,
                                dyn_graph& g_sv,
                                const std::vector<edge_op>& batch,
                                union_find& uf,
                                std::vector<int>& comp_uf,
                                std::vector<int>& comp_sv,
                                const char* tag) {
    int nc_uf = cpu_dynamic_cc(g_uf, batch, uf, comp_uf);
    int nc_sv = sv_dynamic_sim(g_sv, batch, comp_sv);

    std::vector<int> comp_bfs;
    int nc_bfs = bfs_cc(g_sv, comp_bfs);

    if (nc_uf != nc_bfs || nc_sv != nc_bfs ||
        !components_match(comp_uf, comp_bfs) ||
        !components_match(comp_sv, comp_bfs)) {
        printf("[FAIL] %s cc mismatch: uf=%d sv=%d bfs=%d\n", tag, nc_uf, nc_sv, nc_bfs);
        return false;
    }
    return true;
}

static bool test_edge_cases(const std::string& dir) {
    printf("running unit edge-case tests...\n");
    bool ok = true;

    // 1. Empty, single-vertex, and edgeless graphs
    {
        dyn_graph g0(0), g1(1), g_iso(10);
        union_find uf;
        std::vector<int> c, sv_c;
        if (cpu_static_tc(g0) != 0 || cpu_static_cc(g0, uf, c) != 0 || sv_static_sim(g0, sv_c) != 0) {
            printf("[FAIL] empty graph\n");
            ok = false;
        }
        if (cpu_static_tc(g1) != 0 || cpu_static_cc(g1, uf, c) != 1 || sv_static_sim(g1, sv_c) != 1) {
            printf("[FAIL] single vertex\n");
            ok = false;
        }
        if (cpu_static_tc(g_iso) != 0 || cpu_static_cc(g_iso, uf, c) != 10 || sv_static_sim(g_iso, sv_c) != 10) {
            printf("[FAIL] edgeless graph\n");
            ok = false;
        }
    }

    // 2. Complete graph K80: all edges inserted in 1 batch, half deleted, rest deleted
    {
        int kn = 80;
        dyn_graph g_seq(kn), g_bat(kn), g_uf(kn), g_sv(kn);
        long long tc_seq = 0, tc_bat = 0;
        union_find uf;
        std::vector<int> c_uf, c_sv;
        cpu_static_cc(g_uf, uf, c_uf);
        sv_static_sim(g_sv, c_sv);

        std::vector<edge_op> all_ins, half_del, rest_del;
        for (int u = 0; u < kn; ++u) {
            for (int v = u + 1; v < kn; ++v) {
                all_ins.push_back({u, v, true});
                if (((u + v) & 1) == 0) half_del.push_back({u, v, false});
                else rest_del.push_back({u, v, false});
            }
        }
        long long exp_k80 = (long long)kn * (kn - 1) * (kn - 2) / 6;
        ok &= apply_tc_batch_both(g_seq, g_bat, all_ins, tc_seq, tc_bat, "k80 ins");
        ok &= apply_cc_batch_both(g_uf, g_sv, all_ins, uf, c_uf, c_sv, "k80 ins");
        if (tc_seq != exp_k80) {
            printf("[FAIL] k80 expected %" PRId64 ", got %" PRId64 "\n", (int64_t)exp_k80, (int64_t)tc_seq);
            ok = false;
        }
        ok &= apply_tc_batch_both(g_seq, g_bat, half_del, tc_seq, tc_bat, "k80 half del");
        ok &= apply_cc_batch_both(g_uf, g_sv, half_del, uf, c_uf, c_sv, "k80 half del");
        ok &= apply_tc_batch_both(g_seq, g_bat, rest_del, tc_seq, tc_bat, "k80 rest del");
        ok &= apply_cc_batch_both(g_uf, g_sv, rest_del, uf, c_uf, c_sv, "k80 rest del");
        if (tc_seq != 0) {
            printf("[FAIL] k80 final tc != 0\n");
            ok = false;
        }
    }

    // 3. Reversed-ID long path (500 vertices) + multi-split + mixed merge/split
    {
        int pn = 500;
        dyn_graph g_seq(pn), g_bat(pn), g_uf(pn), g_sv(pn);
        std::vector<edge_op> build_path;
        for (int u = pn - 1; u > 0; --u) {
            build_path.push_back({u, u - 1, true});
        }
        long long tc_seq = 0, tc_bat = 0;
        union_find uf;
        std::vector<int> c_uf, c_sv;
        cpu_static_cc(g_uf, uf, c_uf);
        sv_static_sim(g_sv, c_sv);

        ok &= apply_tc_batch_both(g_seq, g_bat, build_path, tc_seq, tc_bat, "rev path");
        ok &= apply_cc_batch_both(g_uf, g_sv, build_path, uf, c_uf, c_sv, "rev path");

        std::vector<edge_op> splits;
        for (int u = 25; u < pn - 1; u += 40) {
            splits.push_back({u, u + 1, false});
        }
        // Also bridge two non-adjacent parts while deleting
        splits.push_back({10, 490, true});
        ok &= apply_tc_batch_both(g_seq, g_bat, splits, tc_seq, tc_bat, "path split+bridge");
        ok &= apply_cc_batch_both(g_uf, g_sv, splits, uf, c_uf, c_sv, "path split+bridge");
    }

    // 4. Disjoint cliques (5 x K10) + cross-clique triangles + partial affected resets
    {
        int n = 50;
        dyn_graph g_seq(n), g_bat(n), g_uf(n), g_sv(n);
        for (int c = 0; c < 5; ++c) {
            int base = c * 10;
            for (int i = 0; i < 10; ++i) {
                for (int j = i + 1; j < 10; ++j) {
                    g_seq.add_edge(base + i, base + j);
                    g_bat.add_edge(base + i, base + j);
                    g_uf.add_edge(base + i, base + j);
                    g_sv.add_edge(base + i, base + j);
                }
            }
        }
        long long tc_seq = cpu_static_tc(g_seq), tc_bat = tc_seq;
        union_find uf;
        std::vector<int> c_uf, c_sv;
        cpu_static_cc(g_uf, uf, c_uf);
        sv_static_sim(g_sv, c_sv);

        // Pure insertion batch bridging cliques 0-1 and forming cross-clique triangles
        std::vector<edge_op> b1 = {
            {0, 10, true}, {0, 11, true}, {1, 10, true}, {2, 12, true}, {20, 30, true}
        };
        ok &= apply_tc_batch_both(g_seq, g_bat, b1, tc_seq, tc_bat, "cliques ins");
        ok &= apply_cc_batch_both(g_uf, g_sv, b1, uf, c_uf, c_sv, "cliques ins");

        // Delete edges in clique 0 and bridge (20,30), leave clique 4 untouched
        std::vector<edge_op> b2 = {
            {20, 30, false}, {0, 10, false}, {0, 11, false}, {0, 1, false}, {30, 40, true}
        };
        ok &= apply_tc_batch_both(g_seq, g_bat, b2, tc_seq, tc_bat, "cliques del+ins");
        ok &= apply_cc_batch_both(g_uf, g_sv, b2, uf, c_uf, c_sv, "cliques del+ins");
    }

    // 5. Bipartite K40,40 (0 triangles) -> intra-partition edges creating triangles
    {
        int n = 80;
        dyn_graph g_seq(n), g_bat(n), g_uf(n), g_sv(n);
        for (int a = 0; a < 40; ++a) {
            for (int b = 40; b < 80; ++b) {
                g_seq.add_edge(a, b);
                g_bat.add_edge(a, b);
                g_uf.add_edge(a, b);
                g_sv.add_edge(a, b);
            }
        }
        long long tc_seq = cpu_static_tc(g_seq), tc_bat = tc_seq;
        if (tc_seq != 0) {
            printf("[FAIL] k40,40 not triangle-free\n");
            ok = false;
        }
        union_find uf;
        std::vector<int> c_uf, c_sv;
        cpu_static_cc(g_uf, uf, c_uf);
        sv_static_sim(g_sv, c_sv);

        // Insert a triangle inside left partition + edges in right partition
        std::vector<edge_op> b = {
            {0, 1, true}, {1, 2, true}, {0, 2, true}, {40, 41, true}, {41, 42, true}
        };
        ok &= apply_tc_batch_both(g_seq, g_bat, b, tc_seq, tc_bat, "bipartite chords");
        ok &= apply_cc_batch_both(g_uf, g_sv, b, uf, c_uf, c_sv, "bipartite chords");
    }

    // 6. Chaotic adversarial fuzzing: 200 rounds x 150 overlapping ops on 40 vertices
    {
        int fn = 40;
        dyn_graph g_seq(fn), g_bat(fn), g_uf(fn), g_sv(fn);
        long long tc_seq = 0, tc_bat = 0;
        union_find uf;
        std::vector<int> c_uf, c_sv;
        cpu_static_cc(g_uf, uf, c_uf);
        sv_static_sim(g_sv, c_sv);

        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> vdist(-2, fn + 2); // intentionally includes OOB & self-loops
        std::uniform_int_distribution<int> pdist(0, 99);

        for (int r = 0; r < 200 && ok; ++r) {
            std::vector<edge_op> batch;
            // Bias probability between sparse and dense regimes across rounds
            int ins_prob = (r % 20 < 10) ? 65 : 30;
            for (int k = 0; k < 150; ++k) {
                int u = vdist(rng);
                int v = vdist(rng);
                bool ins = (pdist(rng) < ins_prob);
                batch.push_back({u, v, ins});
            }
            ok &= apply_tc_batch_both(g_seq, g_bat, batch, tc_seq, tc_bat, "fuzz");
            ok &= apply_cc_batch_both(g_uf, g_sv, batch, uf, c_uf, c_sv, "fuzz");
            if (brute_tc(g_seq) != tc_seq) {
                printf("[FAIL] fuzz brute check at round %d\n", r);
                ok = false;
            }
        }
    }

    // 7. File I/O malformed/duplicate/self-loop edge test
    {
        const std::string tmp_el = dir + "/_tmp_edge_test.el";
        const std::string tmp_upd = dir + "/_tmp_edge_test.upd";
        {
            std::ofstream fe(tmp_el);
            fe << "5 6\n0 1\n1 0\n2 2\n-1 3\n1 2\n0 2\n";
        }
        {
            std::ofstream fu(tmp_upd);
            fu << "\ni 2 3\nD 0 1\nX 1 2\nbad line\nd 1 2\n";
        }
        int skipped = 0;
        dyn_graph g = load_graph(tmp_el, &skipped);
        std::vector<edge_op> ops = load_updates(tmp_upd);
        if (skipped != 3 || g.num_edges != 3 || cpu_static_tc(g) != 1 || ops.size() != 3) {
            printf("[FAIL] file io edge cases (skipped=%d edges=%" PRId64 " ops=%d)\n",
                   skipped, (int64_t)g.num_edges, (int)ops.size());
            ok = false;
        }
        std::remove(tmp_el.c_str());
        std::remove(tmp_upd.c_str());
    }

    // 8. Explicit component normalization and partition equivalence test
    {
        // Two labelings representing the exact same partition: {0,1}, {2,4}, {3}
        std::vector<int> comp1 = {100, 100, 50, 70, 50};
        std::vector<int> comp2 = {9, 9, 42, 15, 42};
        std::vector<int> comp3 = {9, 9, 42, 42, 15}; // different partition

        std::vector<int> norm1 = normalize_components(comp1);
        std::vector<int> norm2 = normalize_components(comp2);
        std::vector<int> exp_norm = {0, 0, 1, 2, 1};

        if (norm1 != exp_norm || norm2 != exp_norm || !components_match(comp1, comp2)) {
            printf("[FAIL] normalize_components identical partition test\n");
            ok = false;
        }
        if (components_match(comp1, comp3)) {
            printf("[FAIL] components_match distinct partition false positive test\n");
            ok = false;
        }
    }

    printf("unit + adversarial stress tests: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_dataset(const std::string& name,
                         const std::string& gpath,
                         const std::string& upath,
                         int batch_sz) {
    int skipped = 0;
    dyn_graph g_seq = load_graph(gpath, &skipped);
    dyn_graph g_bat = g_seq;
    dyn_graph g_uf = g_seq;
    dyn_graph g_sv = g_seq;
    std::vector<edge_op> ops = load_updates(upath);

    long long tc_seq = cpu_static_tc(g_seq);
    long long tc_bat = tc_seq;

    union_find uf;
    std::vector<int> comp_uf, comp_sv, comp_bfs;
    int nc_uf = cpu_static_cc(g_uf, uf, comp_uf);
    int nc_sv = sv_static_sim(g_sv, comp_sv);
    int nc_bfs = bfs_cc(g_uf, comp_bfs);

    bool ok = (nc_uf == nc_bfs) && (nc_sv == nc_bfs) &&
              components_match(comp_uf, comp_bfs) &&
              components_match(comp_sv, comp_bfs);

    int min_cc = nc_uf, max_cc = nc_uf;
    for (size_t s = 0; s < ops.size(); s += (size_t)batch_sz) {
        size_t e = std::min(s + (size_t)batch_sz, ops.size());
        std::vector<edge_op> batch(ops.begin() + s, ops.begin() + e);

        ok &= apply_tc_batch_both(g_seq, g_bat, batch, tc_seq, tc_bat, name.c_str());
        ok &= apply_cc_batch_both(g_uf, g_sv, batch, uf, comp_uf, comp_sv, name.c_str());
        int cur_nc = count_components(comp_uf);
        min_cc = std::min(min_cc, cur_nc);
        max_cc = std::max(max_cc, cur_nc);
    }

    printf("dataset %-10s n=%-5d m=%-6" PRId64 " tc=%-6" PRId64 " cc=[%d..%d] -> %s\n",
           name.c_str(), g_seq.n, (int64_t)g_seq.num_edges, (int64_t)tc_seq, min_cc, max_cc,
           ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    std::string dir = "data";
    if (argc >= 2) dir = argv[1];

    bool ok = test_edge_cases(dir);
    printf("\nrunning dataset verification (%s/)...\n", dir.c_str());
    ok &= test_dataset("small", dir + "/small.el", dir + "/small.upd", 5);
    ok &= test_dataset("medium", dir + "/medium.el", dir + "/medium.upd", 25);
    ok &= test_dataset("skewed", dir + "/skewed.el", dir + "/skewed.upd", 50);
    ok &= test_dataset("clustered", dir + "/clustered.el", dir + "/clustered.upd", 20);
    ok &= test_dataset("large", dir + "/large.el", dir + "/large.upd", 100);

    std::ifstream f_sparse(dir + "/sparse.el");
    if (f_sparse.good()) {
        ok &= test_dataset("sparse", dir + "/sparse.el", dir + "/sparse.upd", 25);
    }
    std::ifstream f_dense(dir + "/dense.el");
    if (f_dense.good()) {
        ok &= test_dataset("dense", dir + "/dense.el", dir + "/dense.upd", 50);
    }

    printf("\nall cpu tests: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
