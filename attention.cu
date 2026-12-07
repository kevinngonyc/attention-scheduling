#include <string>
#include "config.h"
#include "workload.h"
#include "utils.h"
#include "qkv.cuh"
#define RUNS 100

struct SMInfo {
    int block, smid;
    unsigned long long start, end;
};

__device__ float* g_part_out;   // [num_parts][TILE_ROWS][HEAD_DIM]
__device__ float* g_part_ml;    // [num_parts][TILE_ROWS][2]    running max, weight sum per piece
__device__ int*   g_done;       // [num_groups]
static float* h_part_out = nullptr;
static float* h_part_ml = nullptr;
static int*   h_done = nullptr;

__device__ __forceinline__ void loadQ(const float* Q, int row, bool active, float* q) {
    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    if (active)
        for (int d = 0; d < HEAD_DIM; d++)
            q[d] = Q[row * HEAD_DIM + d] * scale;
}

__device__ __forceinline__ void accumulateKV(
    const float* K, const float* V, const float* q, bool active,
    int kv_lo, int kv_hi, float* K_shared, float* V_shared,
    float& max_score, float& weight_sum, float* out
) {
    for (int kv = kv_lo; kv < kv_hi; kv += TILE_ROWS) {
        int n = min(TILE_ROWS, kv_hi - kv);

        for (int i = threadIdx.x; i < n * HEAD_DIM; i += TILE_ROWS) {
            K_shared[i] = K[kv * HEAD_DIM + i];
            V_shared[i] = V[kv * HEAD_DIM + i];
        }
        __syncthreads();

        if (active) {
            for (int j = 0; j < n; j++) {
                float score = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++)
                    score += q[d] * K_shared[j * HEAD_DIM + d];

                float new_max = fmaxf(max_score, score);
                float correction = expf(max_score - new_max);
                float weight = expf(score - new_max);
                weight_sum = weight_sum * correction + weight;
                for (int d = 0; d < HEAD_DIM; d++)
                    out[d] = out[d] * correction + weight * V_shared[j * HEAD_DIM + d];
                max_score = new_max;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void finishTile(
    float* O, const Tile& t, int row, bool active,
    float max_score, float weight_sum, float* out
) {
    if (t.num_splits == 1) {
        if (active)
            for (int d = 0; d < HEAD_DIM; d++)
                O[row * HEAD_DIM + d] = out[d] / weight_sum;
        return;
    }

    size_t slot = (size_t)t.part * TILE_ROWS + threadIdx.x;
    if (active) {
        for (int d = 0; d < HEAD_DIM; d++) g_part_out[slot * HEAD_DIM + d] = out[d];
        g_part_ml[slot * 2] = max_score;
        g_part_ml[slot * 2 + 1] = weight_sum;
    }
    __threadfence();
    __syncthreads();
    
        int last = 0;
    if (threadIdx.x == 0) {
        last = atomicAdd(&g_done[t.group], 1) == t.num_splits - 1;
        if (last) __threadfence();
    }
    if (!__syncthreads_or(last)) return; // __syncthreads_or broadcasts thread 0's answer

    if (active) {
        int first = t.part - t.split;
        float m = -INFINITY;
        for (int s = 0; s < t.num_splits; s++)
            m = fmaxf(m, g_part_ml[((size_t)(first + s) * TILE_ROWS + threadIdx.x) * 2]);

        float l = 0.0f;
        for (int d = 0; d < HEAD_DIM; d++) out[d] = 0.0f;
        for (int s = 0; s < t.num_splits; s++) {
            size_t ps = (size_t)(first + s) * TILE_ROWS + threadIdx.x;
            float w = expf(g_part_ml[ps * 2] - m);
            l += g_part_ml[ps * 2 + 1] * w;
            for (int d = 0; d < HEAD_DIM; d++)
                out[d] += g_part_out[ps * HEAD_DIM + d] * w;
        }
        for (int d = 0; d < HEAD_DIM; d++)
            O[row * HEAD_DIM + d] = out[d] / l;
    }
    if (threadIdx.x == 0) g_done[t.group] = 0;
}

void setSplitBuffers(int num_parts, int num_groups) {
    h_part_out = nullptr; h_part_ml = nullptr; h_done = nullptr;
    if (num_parts > 0) {
        cudaMalloc(&h_part_out, (size_t)num_parts * TILE_ROWS * HEAD_DIM * sizeof(float));
        cudaMalloc(&h_part_ml, (size_t)num_parts * TILE_ROWS * 2 * sizeof(float));
        cudaMalloc(&h_done, num_groups * sizeof(int));
        cudaMemset(h_done, 0, num_groups * sizeof(int));
    }
    cudaMemcpyToSymbol(g_part_out, &h_part_out, sizeof(float*));
    cudaMemcpyToSymbol(g_part_ml, &h_part_ml, sizeof(float*));
    cudaMemcpyToSymbol(g_done, &h_done, sizeof(int*));
}

void freeSplitBuffers() {
    cudaFree(h_part_out);
    cudaFree(h_part_ml);
    cudaFree(h_done);
}

__device__ void processTile(const float* Q, const float* K, const float* V, float* O,
                            const Tile& t, float* K_shared, float* V_shared) {
    int row = t.q_start + threadIdx.x;
    bool active = row < t.q_end;
    float q[HEAD_DIM];
    loadQ(Q, row, active, q);

    float max_score = -INFINITY, weight_sum = 0.0f, out[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; d++) out[d] = 0.0f;

    accumulateKV(K, V, q, active, t.kv_start, t.kv_end, K_shared, V_shared,
                 max_score, weight_sum, out);
    finishTile(O, t, row, active, max_score, weight_sum, out);
}

__device__ void processTileChunked(
    const float* Q, const float* K, const float* V, float* O, const Tile& t,
    unsigned long long* word,
    int* chunk_next,
    float* K_shared, float* V_shared
) {
    int row = t.q_start + threadIdx.x;
    bool active = row < t.q_end;
    float q[HEAD_DIM];
    loadQ(Q, row, active, q);

    float max_score = -INFINITY, weight_sum = 0.0f, out[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; d++) out[d] = 0.0f;

    int nchunks = (t.cost() + CHUNK - 1) / CHUNK;
    while (true) {
        if (threadIdx.x == 0)
            *chunk_next = (int)(atomicAdd(word, 1ull) & 0xffffffffull);
        __syncthreads();
        int c = *chunk_next;
        if (c >= nchunks) break;

        int lo = t.kv_start + c * CHUNK * TILE_ROWS;
        int hi = min(lo + CHUNK * TILE_ROWS, t.kv_end);
        accumulateKV(K, V, q, active, lo, hi, K_shared, V_shared,
                     max_score, weight_sum, out);   // its trailing __syncthreads protects chunk_box
    }
    finishTile(O, t, row, active, max_score, weight_sum, out);
}

__device__ __forceinline__ int smid() {
    int id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
}

__device__ __forceinline__ unsigned long long globalTimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void stealingAttention(
    const float* Q, const float* K, const float* V, float* O,
    const Tile* tiles, const int* order, int num_tiles,
    int* counter,
    unsigned long long* tile_word,
    int* block_next,
    int* block_chunk,
    SMInfo* sm_info = nullptr
) {
    __shared__ float K_shared[TILE_ROWS * HEAD_DIM];
    __shared__ float V_shared[TILE_ROWS * HEAD_DIM];

    while (true) {
        if (threadIdx.x == 0) block_next[blockIdx.x] = atomicAdd(counter, 1);
        __syncthreads();
        int i = block_next[blockIdx.x];
        if (i >= num_tiles) break;

        int ti = order[i];
        Tile t = tiles[ti];
        unsigned long long start = (sm_info != nullptr) ? globalTimer() : 0;
        processTileChunked(Q, K, V, O, t, &tile_word[ti], &block_chunk[blockIdx.x],
                           K_shared, V_shared);
        __syncthreads();
        if (sm_info != nullptr && threadIdx.x == 0)
            sm_info[ti] = {(int)blockIdx.x, smid(), start, globalTimer()};
    }
}

__global__ void smAwareAttention(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const Tile* tiles,
    const int* order,   // LPT order
    int num_heavy,
    int num_tiles,
    int* state,         // [heavy_ctr, light_ctr, sm_slot[MAX_SMS]]
    int* block_next,
    SMInfo* sm_info = nullptr
) {
    __shared__ float K_shared[TILE_ROWS * HEAD_DIM];
    __shared__ float V_shared[TILE_ROWS * HEAD_DIM];
    int* heavy_ctr = &state[0];
    int* light_ctr = &state[1];
    int* sm_slot   = &state[2];

    bool heavy_first = false;
    if (threadIdx.x == 0) heavy_first = atomicAdd(&sm_slot[smid()], 1) == 0;

    while (true) {
        if (threadIdx.x == 0) {
            int i = num_tiles;
            for (int attempt = 0; attempt < 2; attempt++) {
                bool take_heavy = (attempt == 0) == heavy_first;
                if (take_heavy) {
                    int h = atomicAdd(heavy_ctr, 1);
                    if (h < num_heavy) { i = h; break; }
                } else {
                    int l = num_heavy + atomicAdd(light_ctr, 1);
                    if (l < num_tiles) { i = l; break; }
                }
            }
            block_next[blockIdx.x] = i;
        }
        __syncthreads();
        int i = block_next[blockIdx.x];
        if (i >= num_tiles) break;

        Tile t = tiles[order[i]];
        unsigned long long start = (sm_info != nullptr) ? globalTimer() : 0;
        processTile(Q, K, V, O, t, K_shared, V_shared);
        __syncthreads();
        if (sm_info != nullptr && threadIdx.x == 0)
            sm_info[order[i]] = {(int)blockIdx.x, smid(), start, globalTimer()};
    }
}

__global__ void onlineAttention(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const Tile* tiles,
    const int* order,
    int num_tiles,
    int* counter,
    int* block_next,
    SMInfo* sm_info = nullptr
) {
    __shared__ float K_shared[TILE_ROWS * HEAD_DIM];
    __shared__ float V_shared[TILE_ROWS * HEAD_DIM];

    while (true) {
        if (threadIdx.x == 0) block_next[blockIdx.x] = atomicAdd(counter, 1);
        __syncthreads();
        int i = block_next[blockIdx.x];
        if (i >= num_tiles) break;

        Tile t = tiles[order[i]];
        unsigned long long start = (sm_info != nullptr) ? globalTimer() : 0;
        processTile(Q, K, V, O, t, K_shared, V_shared);
        __syncthreads();
        if (sm_info != nullptr && threadIdx.x == 0)
            sm_info[order[i]] = {(int)blockIdx.x, smid(), start, globalTimer()};
    }
}

__global__ void precomputedAttention(
    const float* Q, 
    const float* K, 
    const float* V,
    float* O, 
    const Tile* tiles,
    const int* schedule,
    SMInfo* sm_info = nullptr
) {
    __shared__ float K_shared[TILE_ROWS * HEAD_DIM];
    __shared__ float V_shared[TILE_ROWS * HEAD_DIM];

    for (int i = schedule[blockIdx.x]; i < schedule[blockIdx.x + 1]; i++) {
        Tile t = tiles[i];
        unsigned long long start = (sm_info != nullptr) ? globalTimer() : 0;
        processTile(Q, K, V, O, t, K_shared, V_shared);
        if (sm_info != nullptr) {
            __syncthreads();
            if (threadIdx.x == 0)
                sm_info[i] = {(int)blockIdx.x, smid(), start, globalTimer()};
        }
    }
}

static void writeSMInfo(const std::vector<Tile>& tiles, SMInfo* sm_info_data, const std::string& path) {
    std::vector<SMInfo> sm_info(tiles.size());
    cudaMemcpy(sm_info.data(), sm_info_data, sm_info.size() * sizeof(SMInfo), cudaMemcpyDeviceToHost);
    cudaFree(sm_info_data);

    FILE* f = fopen(path.c_str(), "w");
    fprintf(f, "tile,block,smid,q_start,q_end,kv_start,kv_end,cost,start_ns,end_ns\n");
    for (size_t i = 0; i < tiles.size(); i++) {
        const Tile& t = tiles[i];
        fprintf(f, "%zu,%d,%d,%d,%d,%d,%d,%d,%llu,%llu\n", i, sm_info[i].block, sm_info[i].smid,
                t.q_start, t.q_end, t.kv_start, t.kv_end, t.cost(), sm_info[i].start, sm_info[i].end);
    }
    fclose(f);
}

float runPrecomputedAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& schedule,
                              const std::string& sm_info_path) {
    Tile* tile_data;
    size_t tile_bytes = tiles.size() * sizeof(Tile);
    cudaMalloc(&tile_data, tile_bytes);
    cudaMemcpy(tile_data, tiles.data(), tile_bytes, cudaMemcpyHostToDevice);

    int* schedule_data;
    size_t schedule_bytes = schedule.size() * sizeof(int);
    cudaMalloc(&schedule_data, schedule_bytes);
    cudaMemcpy(schedule_data, schedule.data(), schedule_bytes, cudaMemcpyHostToDevice);

    int num_blocks = (int)schedule.size() - 1;

    // run kernel once for GPU clock ramp-up
    precomputedAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, schedule_data);
    cudaDeviceSynchronize();

    if (!sm_info_path.empty()) {
        SMInfo* sm_info_data;
        cudaMalloc(&sm_info_data, tiles.size() * sizeof(SMInfo));
        precomputedAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, schedule_data, sm_info_data);
        cudaDeviceSynchronize();
        writeSMInfo(tiles, sm_info_data, sm_info_path);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < RUNS; r++)
        precomputedAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, schedule_data);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(tile_data);
    cudaFree(schedule_data);
    return ms / RUNS;
}

float runOnlineAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks,
                         const std::string& sm_info_path) {
    int num_tiles = (int)tiles.size();
    
    Tile* tile_data;
    size_t bytes = tiles.size() * sizeof(Tile);
    cudaMalloc(&tile_data, bytes);
    cudaMemcpy(tile_data, tiles.data(), bytes, cudaMemcpyHostToDevice);

    int* order_data;
    cudaMalloc(&order_data, num_tiles * sizeof(int));
    cudaMemcpy(order_data, order.data(), num_tiles * sizeof(int), cudaMemcpyHostToDevice);

    // counters[0] warm-up, [1..RUNS] timed runs, [RUNS + 1] traced run
    int* counters;
    cudaMalloc(&counters, (RUNS + 2) * sizeof(int));
    cudaMemset(counters, 0, (RUNS + 2) * sizeof(int));

    int* block_next;
    cudaMalloc(&block_next, num_blocks * sizeof(int));

    // run kernel once for GPU clock ramp-up
    onlineAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_tiles, &counters[0], block_next);
    cudaDeviceSynchronize();

    if (!sm_info_path.empty()) {
        SMInfo* sm_info_data;
        cudaMalloc(&sm_info_data, num_tiles * sizeof(SMInfo));
        onlineAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_tiles, &counters[RUNS + 1], block_next, sm_info_data);
        cudaDeviceSynchronize();
        writeSMInfo(tiles, sm_info_data, sm_info_path);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < RUNS; r++)
        onlineAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_tiles, &counters[r + 1], block_next);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(tile_data);
    cudaFree(order_data);
    cudaFree(counters);
    cudaFree(block_next);
    return ms / RUNS;
}

float runSMAwareAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks,
                          const std::string& sm_info_path) {
    int num_tiles = (int)tiles.size();
    
    Tile* tile_data;
    size_t bytes = tiles.size() * sizeof(Tile);
    cudaMalloc(&tile_data, bytes);
    cudaMemcpy(tile_data, tiles.data(), bytes, cudaMemcpyHostToDevice);

    int* order_data;
    cudaMalloc(&order_data, num_tiles * sizeof(int));
    cudaMemcpy(order_data, order.data(), num_tiles * sizeof(int), cudaMemcpyHostToDevice);

    int* block_next;
    cudaMalloc(&block_next, num_blocks * sizeof(int));

    int dev;
    cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    int num_heavy = min(prop.multiProcessorCount, num_tiles);

    const int STRIDE = 2 + prop.multiProcessorCount;
    int* state;
    cudaMalloc(&state, (RUNS + 2) * STRIDE * sizeof(int));   // + 1 for the traced run
    cudaMemset(state, 0, (RUNS + 2) * STRIDE * sizeof(int));

    // run kernel once for GPU clock ramp-up
    smAwareAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_heavy, num_tiles, &state[0], block_next);
    cudaDeviceSynchronize();

    if (!sm_info_path.empty()) {
        SMInfo* sm_info_data;
        cudaMalloc(&sm_info_data, num_tiles * sizeof(SMInfo));
        smAwareAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_heavy, num_tiles, &state[(RUNS + 1) * STRIDE], block_next, sm_info_data);
        cudaDeviceSynchronize();
        writeSMInfo(tiles, sm_info_data, sm_info_path);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < RUNS; r++)
        smAwareAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data, num_heavy, num_tiles, &state[(r + 1) * STRIDE], block_next);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(tile_data);
    cudaFree(order_data);
    cudaFree(block_next);
    cudaFree(state);
    return ms / RUNS;
}

float runStealingAttention(QKV* m, const std::vector<Tile>& tiles, const std::vector<int>& order, int num_blocks,
                         const std::string& sm_info_path) {
    int num_tiles = (int)tiles.size();
    
    Tile* tile_data;
    size_t bytes = tiles.size() * sizeof(Tile);
    cudaMalloc(&tile_data, bytes);
    cudaMemcpy(tile_data, tiles.data(), bytes, cudaMemcpyHostToDevice);

    int* order_data;
    cudaMalloc(&order_data, num_tiles * sizeof(int));
    cudaMemcpy(order_data, order.data(), num_tiles * sizeof(int), cudaMemcpyHostToDevice);

    int* counters;
    cudaMalloc(&counters, (RUNS + 2) * sizeof(int));
    cudaMemset(counters, 0, (RUNS + 2) * sizeof(int));

    unsigned long long* tile_word;
    cudaMalloc(&tile_word, (size_t)(RUNS + 2) * num_tiles * sizeof(unsigned long long));
    cudaMemset(tile_word, 0, (size_t)(RUNS + 2) * num_tiles * sizeof(unsigned long long));

    int* block_chunk;
    cudaMalloc(&block_chunk, num_blocks * sizeof(int));

    int* block_next;
    cudaMalloc(&block_next, num_blocks * sizeof(int));

    // run kernel once for GPU clock ramp-up
    stealingAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data,
        num_tiles, &counters[0], &tile_word[0], block_next, block_chunk);
    cudaDeviceSynchronize();

    if (!sm_info_path.empty()) {
        SMInfo* sm_info_data;
        cudaMalloc(&sm_info_data, num_tiles * sizeof(SMInfo));
        stealingAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data,
            num_tiles, &counters[RUNS + 1], &tile_word[(size_t)(RUNS + 1) * num_tiles],
            block_next, block_chunk, sm_info_data);
        cudaDeviceSynchronize();
        writeSMInfo(tiles, sm_info_data, sm_info_path);
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < RUNS; r++) {
        stealingAttention<<<num_blocks, TILE_ROWS>>>(m->q, m->k, m->v, m->o, tile_data, order_data,
            num_tiles, &counters[r + 1], &tile_word[(size_t)(r + 1) * num_tiles],
            block_next, block_chunk);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(tile_data);
    cudaFree(order_data);
    cudaFree(counters);
    cudaFree(block_next);
    cudaFree(tile_word);
    cudaFree(block_chunk);
    return ms / RUNS;
}

int maxBlocks(char type) {
    int dev, per_sm;
    cudaDeviceProp prop;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    if (type == 'p')
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, precomputedAttention, TILE_ROWS, 0);
    if (type == 'o')
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, onlineAttention, TILE_ROWS, 0);
    return prop.multiProcessorCount * per_sm;
}