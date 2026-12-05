#include <string>
#include "workload.h"

struct QKV;

float runPrecomputedAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& schedule);
void runSMInfoAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& schedule, const std::string& path);
float runOnlineAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks);
int maxBlocks(char type);