#pragma once
#include <vector>
#include <string>
#include "config.h"

struct Tile {
    int q_start, q_end;
    int kv_start, kv_end;
    int num_splits = 1;  
    int split = 0;        // this piece's index within its group
    int part = 0;         // this piece's slot in the partial-output workspace
    int group = -1;       // index of the split tile this piece belongs to
    int cost() const { 
        return (kv_end - kv_start + TILE_ROWS - 1) / TILE_ROWS; 
    }
    bool operator<(const Tile& other) const {
        return cost() < other.cost();
    }
};

std::vector<Tile> makeTiles(const std::vector<int>& cu_seqlens);
std::vector<int> makeCuSeqlens(const std::vector<int>& seqlens);
std::vector<std::vector<int>> readWorkloads(const std::string& path, std::vector<std::string>* labels = nullptr);
std::vector<Tile> splitTiles(const std::vector<Tile>& tiles, int max_kv, int& num_groups, int& num_parts);
int autoSplitKV(const std::vector<Tile>& tiles, int slots);