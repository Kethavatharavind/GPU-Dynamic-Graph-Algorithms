#include "triangle.cuh"
#include "components.cuh"

struct bench_row {
    std::string algo;
    std::string dataset;
    int n;
    long long m;
    int total_upd;
    int batch_sz;
    double cpu_static_ms;
    double gpu_static_k_ms;
    double gpu_static_e2e_ms;
    double cpu_dyn_ms;
    double gpu_dyn_k_ms;
    double gpu_dyn_e2e_ms;
    double cpu_tp;
    double gpu_k_tp;
    double gpu_e2e_tp;
    double gpu_mem_mb;
    bool ok;
};

static double calc_throughput(int total_upd, double ms) {
    if (total_upd <= 0 || ms <= 0.0) return 0.0;
    return (double)total_upd / (ms / 1000.0);
}

static bench_row run_tc(const std::string& name,
                        const std::string& gpath,
                        const std::string& upath,
                        int batch_sz,
                        bool verbose) {
    if (batch_sz <= 0) batch_sz = 1;
    int skipped = 0;
    dyn_graph g_cpu = load_graph(gpath, &skipped);
    dyn_graph g_gpu = g_cpu;
    csr_graph csr0 = g_gpu.to_csr();

    my_timer tm;
    tm.start();
    long long cpu_tri = cpu_static_tc(g_cpu);
    double cpu_static_ms = tm.stop_ms();

    gpu_tc_state gpu;
    double gpu_static_k_ms = 0.0;
    double gpu_static_e2e_ms = 0.0;
    long long gpu_tri = gpu.static_count(csr0, gpu_static_k_ms, gpu_static_e2e_ms);

    bool ok = (cpu_tri == gpu_tri);

    if (verbose) {
        printf("\n--- dynamic triangle counting (%s) ---\n", name.c_str());
        printf("graph: n=%d, edges=%lld (skipped=%d)\n", g_cpu.n, g_cpu.num_edges, skipped);
        printf("static cpu: %lld  (%.3f ms)\n", cpu_tri, cpu_static_ms);
        printf("static gpu: %lld  (kernel %.3f ms, e2e %.3f ms)\n",
               gpu_tri, gpu_static_k_ms, gpu_static_e2e_ms);
        if (gpu_static_k_ms > 0.0 && gpu_static_e2e_ms > 0.0) {
            printf("static speedup: %.2fx (kernel), %.2fx (e2e)\n",
                   cpu_static_ms / gpu_static_k_ms, cpu_static_ms / gpu_static_e2e_ms);
        }
        printf("static check: %s\n", ok ? "PASS" : "FAIL");
    }

    std::vector<edge_op> ops;
    if (!upath.empty()) {
        ops = load_updates(upath);
    }

    double cpu_dyn_ms = 0.0;
    double gpu_dyn_k_ms = 0.0;
    double gpu_dyn_e2e_ms = 0.0;
    long long cpu_cur = cpu_tri;
    long long gpu_cur = gpu_tri;

    if (!ops.empty()) {
        int bid = 0;
        for (size_t s = 0; s < ops.size(); s += (size_t)batch_sz) {
            size_t e = std::min(s + (size_t)batch_sz, ops.size());
            std::vector<edge_op> batch(ops.begin() + s, ops.begin() + e);

            tm.start();
            cpu_dynamic_tc(g_cpu, batch, cpu_cur);
            cpu_dyn_ms += tm.stop_ms();

            gpu.apply_batch(g_gpu, batch, gpu_cur, gpu_dyn_k_ms, gpu_dyn_e2e_ms);

            bool b_ok = (cpu_cur == gpu_cur);
            ok = ok && b_ok;
            bid++;
            if (verbose) {
                printf("  batch %3d: cpu=%lld  gpu=%lld  [%s]\n",
                       bid, cpu_cur, gpu_cur, b_ok ? "ok" : "FAIL");
            }
        }

        // Final full recount verification
        double rec_k = 0.0, rec_e2e = 0.0;
        long long cpu_rec = cpu_static_tc(g_cpu);
        long long gpu_rec = gpu.static_count(g_gpu.to_csr(), rec_k, rec_e2e);
        bool rec_ok = (cpu_rec == gpu_rec && cpu_rec == cpu_cur && gpu_rec == gpu_cur);
        ok = ok && rec_ok;

        if (verbose) {
            printf("dynamic cpu time : %.3f ms (%.0f upd/s)\n",
                   cpu_dyn_ms, calc_throughput((int)ops.size(), cpu_dyn_ms));
            printf("dynamic gpu time : kernel %.3f ms (%.0f upd/s), e2e %.3f ms (%.0f upd/s)\n",
                   gpu_dyn_k_ms, calc_throughput((int)ops.size(), gpu_dyn_k_ms),
                   gpu_dyn_e2e_ms, calc_throughput((int)ops.size(), gpu_dyn_e2e_ms));
            if (gpu_dyn_k_ms > 0.0 && gpu_dyn_e2e_ms > 0.0) {
                printf("dynamic speedup  : %.2fx (kernel), %.2fx (e2e)\n",
                       cpu_dyn_ms / gpu_dyn_k_ms, cpu_dyn_ms / gpu_dyn_e2e_ms);
            }
            printf("gpu memory used  : %.3f MB\n", gpu.mem_bytes / (1024.0 * 1024.0));
            printf("final recount    : cpu=%lld gpu=%lld [%s]\n",
                   cpu_rec, gpu_rec, rec_ok ? "PASS" : "FAIL");
        }
    }

    bench_row row;
    row.algo = "tc";
    row.dataset = name;
    row.n = g_cpu.n;
    row.m = csr0.m / 2;
    row.total_upd = (int)ops.size();
    row.batch_sz = batch_sz;
    row.cpu_static_ms = cpu_static_ms;
    row.gpu_static_k_ms = gpu_static_k_ms;
    row.gpu_static_e2e_ms = gpu_static_e2e_ms;
    row.cpu_dyn_ms = cpu_dyn_ms;
    row.gpu_dyn_k_ms = gpu_dyn_k_ms;
    row.gpu_dyn_e2e_ms = gpu_dyn_e2e_ms;
    row.cpu_tp = calc_throughput((int)ops.size(), cpu_dyn_ms);
    row.gpu_k_tp = calc_throughput((int)ops.size(), gpu_dyn_k_ms);
    row.gpu_e2e_tp = calc_throughput((int)ops.size(), gpu_dyn_e2e_ms);
    row.gpu_mem_mb = gpu.mem_bytes / (1024.0 * 1024.0);
    row.ok = ok;

    gpu.free_all();
    return row;
}

static bench_row run_cc(const std::string& name,
                        const std::string& gpath,
                        const std::string& upath,
                        int batch_sz,
                        bool verbose) {
    if (batch_sz <= 0) batch_sz = 1;
    int skipped = 0;
    dyn_graph g_cpu = load_graph(gpath, &skipped);
    dyn_graph g_gpu = g_cpu;
    csr_graph csr0 = g_gpu.to_csr();

    union_find uf;
    std::vector<int> cpu_comp, gpu_comp;

    my_timer tm;
    tm.start();
    int cpu_nc = cpu_static_cc(g_cpu, uf, cpu_comp);
    double cpu_static_ms = tm.stop_ms();

    gpu_cc_state gpu;
    double gpu_static_k_ms = 0.0;
    double gpu_static_e2e_ms = 0.0;
    int gpu_nc = gpu.static_cc(csr0, gpu_comp, gpu_static_k_ms, gpu_static_e2e_ms);

    bool ok = (cpu_nc == gpu_nc) && components_match(cpu_comp, gpu_comp);

    if (verbose) {
        printf("\n--- dynamic connected components (%s) ---\n", name.c_str());
        printf("graph: n=%d, edges=%lld (skipped=%d)\n", g_cpu.n, g_cpu.num_edges, skipped);
        printf("static cpu: %d components  (%.3f ms)\n", cpu_nc, cpu_static_ms);
        printf("static gpu: %d components  (kernel %.3f ms, e2e %.3f ms)\n",
               gpu_nc, gpu_static_k_ms, gpu_static_e2e_ms);
        if (gpu_static_k_ms > 0.0 && gpu_static_e2e_ms > 0.0) {
            printf("static speedup: %.2fx (kernel), %.2fx (e2e)\n",
                   cpu_static_ms / gpu_static_k_ms, cpu_static_ms / gpu_static_e2e_ms);
        }
        printf("partition check: %s\n", ok ? "PASS" : "FAIL");
    }

    std::vector<edge_op> ops;
    if (!upath.empty()) {
        ops = load_updates(upath);
    }

    double cpu_dyn_ms = 0.0;
    double gpu_dyn_k_ms = 0.0;
    double gpu_dyn_e2e_ms = 0.0;

    if (!ops.empty()) {
        int bid = 0;
        for (size_t s = 0; s < ops.size(); s += (size_t)batch_sz) {
            size_t e = std::min(s + (size_t)batch_sz, ops.size());
            std::vector<edge_op> batch(ops.begin() + s, ops.begin() + e);

            tm.start();
            int c_nc = cpu_dynamic_cc(g_cpu, batch, uf, cpu_comp);
            cpu_dyn_ms += tm.stop_ms();

            int g_nc = gpu.apply_batch(g_gpu, batch, gpu_comp, gpu_dyn_k_ms, gpu_dyn_e2e_ms);

            bool b_ok = (c_nc == g_nc) && components_match(cpu_comp, gpu_comp);
            ok = ok && b_ok;
            bid++;
            if (verbose) {
                printf("  batch %3d: cpu_cc=%d  gpu_cc=%d  [%s]\n",
                       bid, c_nc, g_nc, b_ok ? "ok" : "FAIL");
            }
        }

        // Final full static recount comparison
        union_find uf_rec;
        std::vector<int> cpu_rec_c, gpu_rec_c;
        double rec_k = 0.0, rec_e2e = 0.0;
        int cpu_rec_nc = cpu_static_cc(g_cpu, uf_rec, cpu_rec_c);
        int gpu_rec_nc = gpu.static_cc(g_gpu.to_csr(), gpu_rec_c, rec_k, rec_e2e);
        bool rec_ok = (cpu_rec_nc == gpu_rec_nc) &&
                      components_match(cpu_rec_c, gpu_rec_c) &&
                      components_match(cpu_comp, gpu_rec_c);
        ok = ok && rec_ok;

        if (verbose) {
            printf("dynamic cpu time : %.3f ms (%.0f upd/s)\n",
                   cpu_dyn_ms, calc_throughput((int)ops.size(), cpu_dyn_ms));
            printf("dynamic gpu time : kernel %.3f ms (%.0f upd/s), e2e %.3f ms (%.0f upd/s)\n",
                   gpu_dyn_k_ms, calc_throughput((int)ops.size(), gpu_dyn_k_ms),
                   gpu_dyn_e2e_ms, calc_throughput((int)ops.size(), gpu_dyn_e2e_ms));
            if (gpu_dyn_k_ms > 0.0 && gpu_dyn_e2e_ms > 0.0) {
                printf("dynamic speedup  : %.2fx (kernel), %.2fx (e2e)\n",
                       cpu_dyn_ms / gpu_dyn_k_ms, cpu_dyn_ms / gpu_dyn_e2e_ms);
            }
            printf("gpu memory used  : %.3f MB\n", gpu.mem_bytes / (1024.0 * 1024.0));
            printf("final check      : cpu=%d gpu=%d [%s]\n",
                   cpu_rec_nc, gpu_rec_nc, rec_ok ? "PASS" : "FAIL");
        }
    }

    bench_row row;
    row.algo = "cc";
    row.dataset = name;
    row.n = g_cpu.n;
    row.m = csr0.m / 2;
    row.total_upd = (int)ops.size();
    row.batch_sz = batch_sz;
    row.cpu_static_ms = cpu_static_ms;
    row.gpu_static_k_ms = gpu_static_k_ms;
    row.gpu_static_e2e_ms = gpu_static_e2e_ms;
    row.cpu_dyn_ms = cpu_dyn_ms;
    row.gpu_dyn_k_ms = gpu_dyn_k_ms;
    row.gpu_dyn_e2e_ms = gpu_dyn_e2e_ms;
    row.cpu_tp = calc_throughput((int)ops.size(), cpu_dyn_ms);
    row.gpu_k_tp = calc_throughput((int)ops.size(), gpu_dyn_k_ms);
    row.gpu_e2e_tp = calc_throughput((int)ops.size(), gpu_dyn_e2e_ms);
    row.gpu_mem_mb = gpu.mem_bytes / (1024.0 * 1024.0);
    row.ok = ok;

    gpu.free_all();
    return row;
}

static bool run_gpu_edge_tests() {
    printf("\n--- gpu + cpu edge case tests ---\n");
    bool ok = true;

    // 1. Empty, single-vertex, and edgeless graphs
    {
        dyn_graph g0(0), g1(1), g_iso(10);
        gpu_tc_state tc;
        gpu_cc_state cc;
        double kms = 0, ems = 0;
        std::vector<int> comp;

        if (tc.static_count(g0.to_csr(), kms, ems) != 0) {
            printf("[FAIL] gpu tc empty graph\n");
            ok = false;
        }
        if (cc.static_cc(g0.to_csr(), comp, kms, ems) != 0) {
            printf("[FAIL] gpu cc empty graph\n");
            ok = false;
        }
        if (tc.static_count(g1.to_csr(), kms, ems) != 0) {
            printf("[FAIL] gpu tc single vertex\n");
            ok = false;
        }
        if (cc.static_cc(g1.to_csr(), comp, kms, ems) != 1) {
            printf("[FAIL] gpu cc single vertex\n");
            ok = false;
        }
        if (tc.static_count(g_iso.to_csr(), kms, ems) != 0) {
            printf("[FAIL] gpu tc edgeless graph\n");
            ok = false;
        }
        if (cc.static_cc(g_iso.to_csr(), comp, kms, ems) != 10) {
            printf("[FAIL] gpu cc edgeless graph\n");
            ok = false;
        }
        tc.free_all();
        cc.free_all();
    }

    // 2. Multi-edge batch triangle creation + deletion + invalid updates + CC merge/split
    {
        dyn_graph g_cpu(8);
        g_cpu.add_edge(0, 1);
        g_cpu.add_edge(1, 2);
        g_cpu.add_edge(0, 2);
        g_cpu.add_edge(4, 5);
        dyn_graph g_gpu_tc = g_cpu;
        dyn_graph g_gpu_cc = g_cpu;

        gpu_tc_state tc_gpu;
        gpu_cc_state cc_gpu;
        double kms = 0, ems = 0;

        long long c_tc = cpu_static_tc(g_cpu);
        long long g_tc = tc_gpu.static_count(g_gpu_tc.to_csr(), kms, ems);

        union_find uf;
        std::vector<int> c_comp, g_comp;
        int c_nc = cpu_static_cc(g_cpu, uf, c_comp);
        int g_nc = cc_gpu.static_cc(g_gpu_cc.to_csr(), g_comp, kms, ems);

        if (c_tc != 1 || g_tc != 1 || c_nc != 5 || g_nc != 5) {
            printf("[FAIL] gpu initial check\n");
            ok = false;
        }

        // Batch 1: insert new triangle (5,6), (6,7), (5,7) + bridge (2,4) + invalid ops
        std::vector<edge_op> b1 = {
            {5, 6, true}, {6, 7, true}, {5, 7, true},
            {2, 4, true}, {0, 1, true}, {3, 3, true}, {0, 7, false}
        };
        dyn_graph g_cpu_cc = g_cpu;
        cpu_dynamic_tc(g_cpu, b1, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, b1, g_tc, kms, ems);
        c_nc = cpu_dynamic_cc(g_cpu_cc, b1, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu_cc, b1, g_comp, kms, ems);

        if (c_tc != 2 || g_tc != 2 || c_nc != 2 || g_nc != 2 || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu batch 1 (tc %lld/%lld, cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        // Batch 2: delete all 3 edges of (0,1,2) and split bridge (2,4)
        std::vector<edge_op> b2 = {
            {0, 1, false}, {1, 2, false}, {0, 2, false}, {2, 4, false}
        };
        cpu_dynamic_tc(g_cpu, b2, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, b2, g_tc, kms, ems);
        c_nc = cpu_dynamic_cc(g_cpu_cc, b2, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu_cc, b2, g_comp, kms, ems);

        if (c_tc != 1 || g_tc != 1 || c_nc != 5 || g_nc != 5 || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu batch 2 (tc %lld/%lld, cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        // Batch 3: mixed delete (5,6) + insert (2,5) + D->I cancellation on (6,7) + 2-edge wedge
        std::vector<edge_op> b3 = {
            {5, 6, false}, {2, 5, true}, {6, 7, false}, {6, 7, true}, {1, 5, true}, {1, 2, true}
        };
        cpu_dynamic_tc(g_cpu, b3, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, b3, g_tc, kms, ems);
        c_nc = cpu_dynamic_cc(g_cpu_cc, b3, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu_cc, b3, g_comp, kms, ems);

        if (c_tc != g_tc || c_nc != g_nc || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu batch 3 (tc %lld/%lld, cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        tc_gpu.free_all();
        cc_gpu.free_all();
    }

    // 3. Star hub graph (skewed degrees)
    {
        int sn = 100;
        dyn_graph g_cpu(sn);
        for (int v = 1; v < sn; ++v) g_cpu.add_edge(0, v);
        dyn_graph g_gpu = g_cpu;
        gpu_tc_state tc_gpu;
        double kms = 0, ems = 0;

        long long c_tc = cpu_static_tc(g_cpu);
        long long g_tc = tc_gpu.static_count(g_gpu.to_csr(), kms, ems);
        std::vector<edge_op> b;
        for (int v = 1; v + 1 < sn; v += 2) b.push_back({v, v + 1, true});
        cpu_dynamic_tc(g_cpu, b, c_tc);
        tc_gpu.apply_batch(g_gpu, b, g_tc, kms, ems);

        long long exp_tc = (sn - 1) / 2;
        if (c_tc != exp_tc || g_tc != exp_tc) {
            printf("[FAIL] gpu star hub (tc %lld/%lld)\n", c_tc, g_tc);
            ok = false;
        }
        tc_gpu.free_all();
    }

    // 4. Complete graph K80 (1-batch insert 82160 triangles, half-del, rest-del) + reversed path
    {
        int kn = 80;
        dyn_graph g_cpu(kn), g_gpu_tc(kn), g_cpu_cc(kn), g_gpu_cc(kn);
        long long c_tc = 0, g_tc = 0;
        union_find uf;
        std::vector<int> c_comp, g_comp;
        cpu_static_cc(g_cpu_cc, uf, c_comp);
        gpu_tc_state tc_gpu;
        gpu_cc_state cc_gpu;
        double kms = 0, ems = 0;
        tc_gpu.static_count(g_gpu_tc.to_csr(), kms, ems);
        cc_gpu.static_cc(g_gpu_cc.to_csr(), g_comp, kms, ems);

        std::vector<edge_op> all_ins, half_del, rest_del;
        for (int u = 0; u < kn; ++u) {
            for (int v = u + 1; v < kn; ++v) {
                all_ins.push_back({u, v, true});
                if (((u + v) & 1) == 0) half_del.push_back({u, v, false});
                else rest_del.push_back({u, v, false});
            }
        }
        long long exp_k80 = (long long)kn * (kn - 1) * (kn - 2) / 6;

        cpu_dynamic_tc(g_cpu, all_ins, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, all_ins, g_tc, kms, ems);
        int c_nc = cpu_dynamic_cc(g_cpu_cc, all_ins, uf, c_comp);
        int g_nc = cc_gpu.apply_batch(g_gpu_cc, all_ins, g_comp, kms, ems);
        if (c_tc != exp_k80 || g_tc != exp_k80 || c_nc != 1 || g_nc != 1 || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu k80 ins (tc %lld/%lld cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        cpu_dynamic_tc(g_cpu, half_del, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, half_del, g_tc, kms, ems);
        c_nc = cpu_dynamic_cc(g_cpu_cc, half_del, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu_cc, half_del, g_comp, kms, ems);
        if (c_tc != g_tc || c_nc != g_nc || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu k80 half del (tc %lld/%lld cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        cpu_dynamic_tc(g_cpu, rest_del, c_tc);
        tc_gpu.apply_batch(g_gpu_tc, rest_del, g_tc, kms, ems);
        c_nc = cpu_dynamic_cc(g_cpu_cc, rest_del, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu_cc, rest_del, g_comp, kms, ems);
        if (c_tc != 0 || g_tc != 0 || c_nc != kn || g_nc != kn || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu k80 rest del (tc %lld/%lld cc %d/%d)\n", c_tc, g_tc, c_nc, g_nc);
            ok = false;
        }

        tc_gpu.free_all();
        cc_gpu.free_all();
    }

    // 5. Reversed-ID 500-vertex path + multi-split + cross-bridge
    {
        int pn = 500;
        dyn_graph g_cpu(pn), g_gpu(pn);
        for (int u = pn - 1; u > 0; --u) g_cpu.add_edge(u, u - 1);
        g_gpu = g_cpu;

        union_find uf;
        std::vector<int> c_comp, g_comp;
        double kms = 0, ems = 0;
        gpu_cc_state cc_gpu;
        int c_nc = cpu_static_cc(g_cpu, uf, c_comp);
        int g_nc = cc_gpu.static_cc(g_gpu.to_csr(), g_comp, kms, ems);
        if (c_nc != 1 || g_nc != 1 || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu reversed path static (cc %d/%d)\n", c_nc, g_nc);
            ok = false;
        }

        std::vector<edge_op> splits;
        for (int u = 25; u < pn - 1; u += 40) splits.push_back({u, u + 1, false});
        splits.push_back({10, 490, true});

        c_nc = cpu_dynamic_cc(g_cpu, splits, uf, c_comp);
        g_nc = cc_gpu.apply_batch(g_gpu, splits, g_comp, kms, ems);
        if (c_nc != g_nc || !components_match(c_comp, g_comp)) {
            printf("[FAIL] gpu reversed path split+bridge (cc %d/%d)\n", c_nc, g_nc);
            ok = false;
        }
        cc_gpu.free_all();
    }

    printf("gpu + cpu edge case tests: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_benchmarks(const std::string& data_dir, const std::string& csv_path) {
    const char* datasets[] = {"small", "medium", "skewed", "clustered", "large"};
    int batches[] = {10, 50, 200};

    std::vector<bench_row> rows;
    bool all_ok = true;

    for (int d = 0; d < 5; ++d) {
        std::string ds = datasets[d];
        std::string gpath = data_dir + "/" + ds + ".el";
        std::string upath = data_dir + "/" + ds + ".upd";
        for (int b = 0; b < 3; ++b) {
            bench_row r_tc = run_tc(ds, gpath, upath, batches[b], false);
            bench_row r_cc = run_cc(ds, gpath, upath, batches[b], false);
            all_ok = all_ok && r_tc.ok && r_cc.ok;
            rows.push_back(r_tc);
            rows.push_back(r_cc);
        }
    }

    printf("\n%-4s %-10s %6s %7s %5s | %8s %8s %8s | %8s %8s %8s | %5s\n",
           "algo", "dataset", "n", "m", "batch",
           "cpu_st", "gpu_st_k", "gpu_st_e",
           "cpu_dyn", "gpu_dk", "gpu_de", "ok");
    printf("----------------------------------------------------------------------------------------------------\n");

    for (size_t i = 0; i < rows.size(); ++i) {
        const bench_row& r = rows[i];
        printf("%-4s %-10s %6d %7lld %5d | %8.3f %8.3f %8.3f | %8.3f %8.3f %8.3f | %s\n",
               r.algo.c_str(), r.dataset.c_str(), r.n, r.m, r.batch_sz,
               r.cpu_static_ms, r.gpu_static_k_ms, r.gpu_static_e2e_ms,
               r.cpu_dyn_ms, r.gpu_dyn_k_ms, r.gpu_dyn_e2e_ms,
               r.ok ? "PASS" : "FAIL");
    }

    std::ofstream fout(csv_path);
    if (fout) {
        fout << "algo,dataset,n,m,updates,batch_size,"
             << "cpu_static_ms,gpu_static_kernel_ms,gpu_static_e2e_ms,"
             << "cpu_dyn_ms,gpu_dyn_kernel_ms,gpu_dyn_e2e_ms,"
             << "cpu_upd_per_sec,gpu_kernel_upd_per_sec,gpu_e2e_upd_per_sec,"
             << "gpu_mem_mb,ok\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const bench_row& r = rows[i];
            fout << r.algo << "," << r.dataset << "," << r.n << "," << r.m << ","
                 << r.total_upd << "," << r.batch_sz << ","
                 << r.cpu_static_ms << "," << r.gpu_static_k_ms << "," << r.gpu_static_e2e_ms << ","
                 << r.cpu_dyn_ms << "," << r.gpu_dyn_k_ms << "," << r.gpu_dyn_e2e_ms << ","
                 << r.cpu_tp << "," << r.gpu_k_tp << "," << r.gpu_e2e_tp << ","
                 << r.gpu_mem_mb << "," << (r.ok ? "PASS" : "FAIL") << "\n";
        }
        printf("\nsaved csv results to %s\n", csv_path.c_str());
    }
    printf("overall benchmark check: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

int main(int argc, char** argv) {
    printf("group 16 - gpu dynamic graph algorithms\n");
    print_gpu_info();

    std::string mode = "both";
    std::string gpath = "";
    std::string upath = "";
    std::string data_dir = "data";
    std::string csv_path = "results/benchmark.csv";
    int batch_sz = 5;

    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            printf("usage: %s [tc|cc|both|test|bench] [--graph file] [--updates file] [--batch n] [--data dir] [--out csv]\n",
                   argv[0]);
            return 0;
        } else if (i == 1 && arg[0] != '-') {
            mode = arg;
        } else if (arg == "--graph" && i + 1 < argc) {
            gpath = argv[++i];
        } else if (arg == "--updates" && i + 1 < argc) {
            upath = argv[++i];
        } else if (arg == "--batch" && i + 1 < argc) {
            batch_sz = std::atoi(argv[++i]);
        } else if (arg == "--data" && i + 1 < argc) {
            data_dir = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            csv_path = argv[++i];
        }
    }

    if (mode != "tc" && mode != "cc" && mode != "both" && mode != "test" && mode != "bench") {
        fprintf(stderr, "error: unknown mode '%s' (expected tc, cc, both, test, or bench)\n", mode.c_str());
        return 1;
    }

    if (gpath.empty()) {
        gpath = data_dir + "/small.el";
        if (upath.empty()) upath = data_dir + "/small.upd";
    }

    if (mode == "test") {
        bool ok = run_gpu_edge_tests();
        return ok ? 0 : 1;
    }

    if (mode == "bench") {
        if (!run_gpu_edge_tests()) return 1;
        bool ok = run_benchmarks(data_dir, csv_path);
        return ok ? 0 : 1;
    }

    bool ok = true;
    if (mode == "tc" || mode == "both") {
        bench_row r = run_tc(gpath, gpath, upath, batch_sz, true);
        ok = ok && r.ok;
    }
    if (mode == "cc" || mode == "both") {
        bench_row r = run_cc(gpath, gpath, upath, batch_sz, true);
        ok = ok && r.ok;
    }

    return ok ? 0 : 1;
}
