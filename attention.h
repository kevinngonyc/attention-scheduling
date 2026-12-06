#include <string>
#include "workload.h"

struct QKV;

// sm_info_path: if non-empty, also do one traced launch and write its per-tile trace there.
float runPrecomputedAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& schedule, const std::string& sm_info_path = "");
float runOnlineAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks, const std::string& sm_info_path = "");
float runSMAwareAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks, const std::string& sm_info_path = "");
int maxBlocks(char type);