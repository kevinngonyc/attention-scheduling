#include <string>
#include "workload.h"

struct QKV;

void setSplitBuffers(int num_parts, int num_groups);
void freeSplitBuffers();
float runPrecomputedAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& schedule, const std::string& sm_info_path = "");
float runOnlineAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks, const std::string& sm_info_path = "");
float runSMAwareAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks, const std::string& sm_info_path = "");
float runStealingAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks, const std::string& sm_info_path = "", bool sm_aware = false);
int maxBlocks(char type);