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
#define REPEATS 5   // kernel-time rounds per workload; the CSV reports the median

using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

static double printTimes(const char* method, float kernel_ms, double sched_ms) {
    double total_ms = kernel_ms + sched_ms;
    printf("Kernel Time (%s Schedule): %.3f\n", method, kernel_ms);
    printf("Schedule Time (%s Schedule): %.6f\n", method, sched_ms);
    printf("Total Time (%s Schedule): %.3f\n", method, total_ms);
    return total_ms;
}

void runInputFile(const std::string& input_path, int split_kv, const std::string& output_root) {
    printf("\n=== %s ===\n", input_path.c_str());
    std::string name = std::filesystem::path(input_path).stem().string();
    if (split_kv != 0)
        name += split_kv > 0 ? "_split" + std::to_string(split_kv) : "_splitauto";
    std::string output_dir = output_root + "/" + name;
    std::filesystem::create_directories(output_dir);
    for (const auto& e : std::filesystem::directory_iterator(output_dir))   // drop traces of older runs
        if (e.path().filename().string().rfind("sm_info_w_", 0) == 0)
            std::filesystem::remove(e.path());

    FILE* csv = fopen((output_dir + "/kernel_times.csv").c_str(), "w");
    fprintf(csv, "workload,label,num_seqs,num_tiles,imbalance,"
                 "naive,naive_sched,naive_total,"
                 "lpt,lpt_sched,lpt_total,"
                 "online,online_sched,online_total,"
                 "online_lpt,online_lpt_sched,online_lpt_total,"
                 "sm_aware,sm_aware_sched,sm_aware_total,"
                 "stealing,stealing_sched,stealing_total,"
                 "naive_min,naive_max,lpt_min,lpt_max,online_min,online_max,"
                 "online_lpt_min,online_lpt_max,sm_aware_min,sm_aware_max,"
                 "stealing_min,stealing_max\n");

    std::vector<std::string> labels;
    std::vector<std::vector<int>> workloads = readWorkloads(input_path, &labels);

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

        int num_groups = 0, num_parts = 0;
        double split_time = 0;
        if (split_kv != 0) {
            int slots = maxBlocks('o');
            Clock::time_point t0 = Clock::now();
            int max_kv = split_kv > 0 ? split_kv : autoSplitKV(tiles, slots);
            tiles = splitTiles(tiles, max_kv, num_groups, num_parts);
            split_time = elapsedMs(t0);
            printf("Split: max %d keys -> %zu tiles (%d tiles split into %d pieces)\n",
                   max_kv, tiles.size(), num_groups, num_parts);
        }
        setSplitBuffers(num_parts, num_groups);

        int num_tiles = (int)tiles.size();

        std::vector<int> naive_schedule;
        double naive_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            Clock::time_point t0 = Clock::now();
            naive_schedule = naiveSchedule((int)tiles.size());
            naive_sched_time += elapsedMs(t0);
        }
        naive_sched_time /= SCHED_RUNS;
        naive_sched_time += split_time;

        int max_blocks = maxBlocks('p');
        printf("Max Blocks: %d\n", max_blocks);
        std::vector<Tile> lpt_tiles;
        std::vector<int> lpt_schedule;
        double lpt_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            lpt_tiles = tiles;
            Clock::time_point t0 = Clock::now();
            lpt_schedule = lptSchedule(lpt_tiles, std::min(num_tiles, max_blocks));
            lpt_sched_time += elapsedMs(t0);
        }
        lpt_sched_time /= SCHED_RUNS;
        lpt_sched_time += split_time;

        max_blocks = maxBlocks('o');
        printf("Max Online Blocks: %d\n", max_blocks);
        std::vector<int> index_order;
        double online_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            Clock::time_point t0 = Clock::now();
            index_order.assign(tiles.size(), 0);
            std::iota(index_order.begin(), index_order.end(), 0);
            online_sched_time += elapsedMs(t0);
        }
        online_sched_time /= SCHED_RUNS;
        online_sched_time += split_time;
        int online_blocks = std::min(num_tiles, max_blocks);

        std::vector<int> lpt_order;
        double online_lpt_sched_time = 0;
        for (int r = 0; r < SCHED_RUNS; r++) {
            Clock::time_point t0 = Clock::now();
            lpt_order.assign(tiles.size(), 0);
            std::iota(lpt_order.begin(), lpt_order.end(), 0);
            std::stable_sort(lpt_order.begin(), lpt_order.end(),
                [&](int a, int b) { return tiles[a].cost() > tiles[b].cost(); });
            online_lpt_sched_time += elapsedMs(t0);
        }
        online_lpt_sched_time /= SCHED_RUNS;
        online_lpt_sched_time += split_time;
        double sm_aware_sched_time = online_lpt_sched_time;
        double stealing_sched_time = online_lpt_sched_time;   // same LPT order

        // rounds of every policy, so a slow stretch on the GPU hits all of them; trace round 0 only
        std::vector<float> naive_k, lpt_k, online_k, online_lpt_k, sm_aware_k, stealing_k;
        for (int rep = 0; rep < REPEATS; rep++) {
            auto trace = [&](const char* policy) {
                return rep == 0 ? output_dir + "/sm_info_w_" + std::to_string(w) + "_" + policy + ".csv"
                                : std::string();
            };
            naive_k.push_back(runPrecomputedAttention(m, tiles, naive_schedule, trace("naive")));
            lpt_k.push_back(runPrecomputedAttention(m, lpt_tiles, lpt_schedule, trace("lpt")));
            online_k.push_back(runOnlineAttention(m, tiles, index_order, online_blocks, trace("online")));
            online_lpt_k.push_back(runOnlineAttention(m, tiles, lpt_order, online_blocks, trace("online_lpt")));
            sm_aware_k.push_back(runSMAwareAttention(m, tiles, lpt_order, online_blocks, trace("sm_aware")));
            stealing_k.push_back(runStealingAttention(m, tiles, lpt_order, online_blocks, trace("stealing")));
        }

        float naive_kernel_time = median(naive_k);
        float lpt_kernel_time = median(lpt_k);
        float online_kernel_time = median(online_k);
        float online_lpt_kernel_time = median(online_lpt_k);
        float sm_aware_kernel_time = median(sm_aware_k);
        float stealing_kernel_time = median(stealing_k);

        double naive_total_time = printTimes("Naive", naive_kernel_time, naive_sched_time);
        double lpt_total_time = printTimes("LPT", lpt_kernel_time, lpt_sched_time);
        double online_total_time = printTimes("Online", online_kernel_time, online_sched_time);
        double online_lpt_total_time = printTimes("Online LPT", online_lpt_kernel_time,
                                                  online_lpt_sched_time);
        double sm_aware_total_time = printTimes("SM-Aware", sm_aware_kernel_time,
                                                sm_aware_sched_time);
        double stealing_total_time = printTimes("Stealing", stealing_kernel_time,
                                                stealing_sched_time);

        fprintf(csv, "%zu,\"%s\",%zu,%zu,%.3f,%.3f,%.6f,%.3f,%.3f,%.6f,%.3f,%.3f,%.6f,%.3f,"
                     "%.3f,%.6f,%.3f,%.3f,%.6f,%.3f,%.3f,%.6f,%.3f",
                w, labels[w].c_str(), seqlens.size(), tiles.size(), imbalance,
                naive_kernel_time, naive_sched_time, naive_total_time,
                lpt_kernel_time, lpt_sched_time, lpt_total_time,
                online_kernel_time, online_sched_time, online_total_time,
                online_lpt_kernel_time, online_lpt_sched_time, online_lpt_total_time,
                sm_aware_kernel_time, sm_aware_sched_time, sm_aware_total_time,
                stealing_kernel_time, stealing_sched_time, stealing_total_time);
        for (const auto* k : {&naive_k, &lpt_k, &online_k, &online_lpt_k, &sm_aware_k, &stealing_k}) {
            auto [lo, hi] = std::minmax_element(k->begin(), k->end());   // spread of the REPEATS rounds
            fprintf(csv, ",%.3f,%.3f", *lo, *hi);
        }
        fprintf(csv, "\n");

        std::string qkv_output = output_dir + "/workload_" + std::to_string(w);
        std::filesystem::create_directories(qkv_output);
        // saveQKV(m, qkv_output);
        freeQKV(m);
        freeSplitBuffers();
    }
    fclose(csv);
}

static void printUsage(const char* prog) {
    printf("Usage: %s [-i <file|dir>] [-o <dir>] [-s <0|auto|N>] [-h]\n"
           "  -i <file|dir>  workload file, or directory of .txt files (default: inputs)\n"
           "  -o <dir>       output root; results go in <dir>/<input name>[_split...] (default: data)\n"
           "  -s <0|auto|N>  split KV: 0 = off (default), auto = by SM slots, N = max keys per piece\n"
           "  -h             show this help\n", prog);
}

int main(int argc, char** argv) {
    std::string input_path = "inputs";
    std::string output_root = "data";
    int split_kv = 0;   // 0 = off, -1 = auto, >0 = max keys per piece
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "-i" && i + 1 < argc)
            input_path = argv[++i];
        else if (arg == "-o" && i + 1 < argc)
            output_root = argv[++i];
        else if (arg == "-s" && i + 1 < argc) {
            std::string v = argv[++i];
            split_kv = (v == "auto") ? -1 : std::stoi(v);
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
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
        runInputFile(f, split_kv, output_root);
    return 0;
}