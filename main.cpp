#include <filesystem>
#include <string>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>
#include "generate.h"
#include "workload.h"
#include "attention.h"
#include "inspector.h"

#define SCHED_RUNS 20

using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void runInputFile(const std::string& input_path) {
    printf("\n=== %s ===\n", input_path.c_str());
    std::string name = std::filesystem::path(input_path).stem().string();
    std::string output_dir = "data/" + name;
    std::filesystem::create_directories(output_dir);

    FILE* csv = fopen((output_dir + "/kernel_times.csv").c_str(), "w");
    fprintf(csv, "workload,num_seqs,num_tiles,imbalance,naive,lpt,online,"
                 "naive_sched,lpt_sched,online_sched\n");

    std::vector<std::vector<int>> workloads = readWorkloads(input_path);

    for (size_t w = 0; w < workloads.size(); w++) {
        const std::vector<int>& seqlens = workloads[w];
        printf("\nRunning Workload %zu...\n", w);

        // imbalance: longest sequence length / mean sequence length.
        double total_len = 0, max_len = 0;
        for (int len : seqlens) {
            total_len += len;
            max_len = std::max(max_len, (double)len);
        }
        double imbalance = total_len > 0 ? max_len / (total_len / seqlens.size()) : 0;

        std::vector<int> cu_seqlens = makeCuSeqlens(seqlens);
        QKV* m = createQKV(cu_seqlens.data(), (int)seqlens.size());
        std::vector<Tile> tiles = makeTiles(cu_seqlens);

        std::vector<int> naive_schedule;
        double naive_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            Clock::time_point t0 = Clock::now();
            naive_schedule = naiveSchedule((int)tiles.size());
            naive_sched_time += elapsedMs(t0);
        }
        naive_sched_time /= SCHED_RUNS;
        runSMInfoAttention(m, tiles, naive_schedule,
            output_dir + "/sm_info_w_" + std::to_string(w) + "_naive.csv");
        float naive_kernel_time = runPrecomputedAttention(m, tiles, naive_schedule);
        printf("Kernel Time (Naive Schedule): %.3f\n", naive_kernel_time);
        
        int max_blocks = maxBlocks();
        printf("Max Blocks: %d\n", max_blocks);
        std::vector<Tile> lpt_tiles;
        std::vector<int> lpt_schedule;
        double lpt_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            lpt_tiles = tiles;
            Clock::time_point t0 = Clock::now();
            lpt_schedule = lptSchedule(lpt_tiles, max_blocks);
            lpt_sched_time += elapsedMs(t0);
        }
        lpt_sched_time /= SCHED_RUNS;
        runSMInfoAttention(m, lpt_tiles, lpt_schedule,
            output_dir + "/sm_info_w_" + std::to_string(w) + "_lpt.csv");
        float lpt_kernel_time = runPrecomputedAttention(m, lpt_tiles, lpt_schedule);
        printf("Kernel Time (LPT Schedule): %.3f\n", lpt_kernel_time);

        std::vector<int> index_order;
        double online_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            Clock::time_point t0 = Clock::now();
            index_order.assign(tiles.size(), 0);
            std::iota(index_order.begin(), index_order.end(), 0);
            online_sched_time += elapsedMs(t0);
        }
        online_sched_time /= SCHED_RUNS;

        std::vector<int> lpt_order = index_order;
        std::stable_sort(lpt_order.begin(), lpt_order.end(),
            [&](int a, int b) { return tiles[a].cost() > tiles[b].cost(); });

        float online_kernel_time = runOnlineAttention(m, tiles, index_order, max_blocks);
        printf("Kernel Time (Online Schedule): %.3f\n", online_kernel_time);
        printf("Schedule Time (ms): naive %.6f, lpt %.6f, online %.6f\n",
               naive_sched_time, lpt_sched_time, online_sched_time);

        fprintf(csv, "%zu,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.6f,%.6f,%.6f\n", w, seqlens.size(),
                tiles.size(), imbalance, naive_kernel_time, lpt_kernel_time, online_kernel_time,
                naive_sched_time, lpt_sched_time, online_sched_time);

        std::string qkv_output = output_dir + "/workload_" + std::to_string(w);
        std::filesystem::create_directories(qkv_output);
        // saveQKV(m, qkv_output);
        freeQKV(m);
    }
    fclose(csv);
}

int main(int argc, char** argv) {
    std::string input_path = "inputs";
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "-i" && i + 1 < argc)
            input_path = argv[++i];
    }

    namespace fs = std::filesystem;
    if (!fs::exists(input_path)) {
        fprintf(stderr, "Input path not found: %s\n", input_path.c_str());
        return 1;
    }

    std::vector<std::string> files;
    if (fs::is_directory(input_path)) {
        for (const auto& entry : fs::directory_iterator(input_path))
            if (entry.is_regular_file() && entry.path().extension() == ".txt")
                files.push_back(entry.path().string());
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(input_path);
    }

    if (files.empty()) {
        fprintf(stderr, "No .txt workload files in %s\n", input_path.c_str());
        return 1;
    }

    for (const std::string& f : files)
        runInputFile(f);
    return 0;
}