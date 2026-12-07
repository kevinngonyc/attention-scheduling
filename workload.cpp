#include <fstream>
#include <sstream>
#include <algorithm>
#include "workload.h"
#include "config.h"

std::vector<Tile> makeTiles(const std::vector<int>& cu_seqlens) {
    std::vector<Tile> tiles;
    int num_seqs = cu_seqlens.size() - 1;
    for (int s = 0; s < num_seqs; s++) {
        int seq_start = cu_seqlens[s], seq_end = cu_seqlens[s + 1];
        for (int r = seq_start; r < seq_end; r += TILE_ROWS) {
            tiles.push_back({r, std::min(r + TILE_ROWS, seq_end), seq_start, seq_end});
        }
    }
    return tiles;
}

std::vector<int> makeCuSeqlens(const std::vector<int>& seqlens) {
    std::vector<int> cu = {0};
    for (int len : seqlens) cu.push_back(cu.back() + len);
    return cu;
}

std::vector<std::vector<int>> readWorkloads(const std::string& path, std::vector<std::string>* labels) {
    std::ifstream f(path);
    std::vector<std::vector<int>> workloads;
    std::string line, label;
    while (std::getline(f, line)) {
        if (!line.empty() && line[0] == '#') {   // "# label" names the next workload
            size_t p = line.find_first_not_of("# ");
            label = p == std::string::npos ? "" : line.substr(p);
            continue;
        }
        std::istringstream nums(line);
        std::vector<int> seqlens;
        int len;
        while (nums >> len) seqlens.push_back(len);
        workloads.push_back(seqlens);
        if (labels) labels->push_back(label);
        label.clear();
    }
    return workloads;
}

std::vector<Tile> splitTiles(const std::vector<Tile>& tiles, int max_kv, int& num_groups, int& num_parts) {
    std::vector<Tile> out;
    num_groups = num_parts = 0;
    int max_tiles = std::max(1, max_kv / TILE_ROWS);
    for (const Tile& t : tiles) {
        int kv_tiles = t.cost();
        int n = (kv_tiles + max_tiles - 1) / max_tiles;
        if (n <= 1) { out.push_back(t); continue; }
        for (int s = 0; s < n; s++) {
            Tile p = t;
            p.kv_start = t.kv_start + (int)((long)kv_tiles * s / n) * TILE_ROWS;
            p.kv_end = (s == n - 1) ? t.kv_end : t.kv_start + (int)((long)kv_tiles * (s + 1) / n) * TILE_ROWS;
            p.num_splits = n;
            p.split = s;
            p.part = num_parts + s;
            p.group = num_groups;
            out.push_back(p);
        }
        num_parts += n;
        num_groups++;
    }
    return out;
}

int autoSplitKV(const std::vector<Tile>& tiles, int slots) {
    long total = 0;
    for (const Tile& t : tiles) total += t.cost();
    return (int)std::max(1L, (total + slots - 1) / slots) * TILE_ROWS;
}