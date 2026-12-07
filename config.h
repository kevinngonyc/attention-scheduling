#define THREADS_PER_BLOCK 256
#define TILE_ROWS 64
#define HEAD_DIM 64
#define CHUNK 4
#define PMAX 4        // max participants per tile (owner + 3 helpers)
#define MIN_STEAL 2   // only steal from a block with at least this many chunks left