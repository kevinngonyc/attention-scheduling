import math
import random
from pathlib import Path

OUT = Path("inputs")
random.seed(0)

# Token budget shared by every workload in the skew and frac sweeps, so those
# sweeps vary only how the tokens are distributed, not how many there are.
TOTAL_TOKENS = 64 * 512

def random_range(batch, lo, hi):
    return [random.randint(lo, hi) for _ in range(batch)]

def bimodal(batch, ratio, long_frac, total=TOTAL_TOKENS):
    """`batch` sequences summing to exactly `total` tokens: round(batch * long_frac)
    (at least 1) long ones, each `ratio` times as long as the short ones."""
    n_long = max(1, round(batch * long_frac))
    n_short = batch - n_long
    short = total // (n_short + ratio * n_long)
    lens = [ratio * short] * n_long + [short] * n_short
    # Spread the leftover tokens from the integer division one per sequence.
    for i in range(total - sum(lens)):
        lens[i % batch] += 1
    random.shuffle(lens)
    assert sum(lens) == total
    return lens

def write(name, workloads):
    OUT.mkdir(exist_ok=True)
    with open(OUT / f"{name}.txt", "w") as f:
        for w in workloads:
            f.write(" ".join(map(str, w)) + "\n")
    print(f"Wrote {name}.txt")

# write("edge", [[8], [64, 128], [65, 129], [1, 100, 2, 200, 3, 300]])
# write("skew", [bimodal(64, r, 0.05) for r in [1, 2, 4, 8, 16, 32]])
# write("frac", [bimodal(64, 32, f) for f in [0.02, 0.05, 0.1, 0.25, 0.5]])
# write("batch", [random_range(b, 64, 2048) for b in [8, 16, 32, 64, 128, 256]])

# Reuse the 512 short sequences of the existing ascending inputs (its first workload is
# SHORTS + [256]) so new results are comparable; this script no longer reproduces that file.
_asc = OUT / "ascending.txt"
if _asc.exists():
    SHORTS = list(map(int, _asc.read_text().split("\n")[0].split()))[:-1]
else:
    SHORTS = sorted(random.randint(16, 128) for _ in range(512))
LONG_TILES = [4, 8, 16, 32, 64, 128]
# write("ascending", [SHORTS + [64 * k] for k in LONG_TILES])
# write("descending", [[64 * k] + SHORTS[::-1] for k in LONG_TILES])

# Number of long tiles, length fixed: sequences of 1472 tokens = 23 tiles of cost 23 each,
# so n sequences give 23, 46 (= SMs), 69, 92 (= slots), 115, 138 long tiles.
write("count", [SHORTS + [1472] * n for n in range(1, 7)])

# Same long work (64 long tiles' worth of queries), cut into 1, 2, 4, 8 sequences:
# tiles of cost 64, 32, 16, 8.
write("grain", [SHORTS + [4096 // n] * n for n in [1, 2, 4, 8]])

# Heavy-tailed lengths like real batches: lognormal (median 256 tokens), ~64K tokens per
# workload, two tail weights x three seeds.
def lognormal(seed, sigma, total=64 * 1024, median=256, lo=16, hi=16384):
    rng = random.Random(seed)
    lens = []
    while True:
        n = min(hi, max(lo, round(rng.lognormvariate(math.log(median), sigma))))
        if sum(lens) + n > total:
            return lens
        lens.append(n)

write("lognormal", [lognormal(s, sigma) for sigma in [0.75, 1.5] for s in range(3)])

# Ascending w3 and w5 in three random orders: LPT-based policies should not change,
# so any difference is measurement noise.
def shuffled(lens, seed):
    lens = list(lens)
    random.Random(seed).shuffle(lens)
    return lens

write("shuffled", [shuffled(SHORTS + [64 * k], s) for k in [32, 128] for s in range(3)])

# Balanced, but every tile is long enough to be stolen from (768-1024 tokens = 3-4 chunks):
# what stealing costs when there is nothing to fix.
rng = random.Random(1)
write("balanced", [[rng.randint(768, 1024) for _ in range(b)] for b in [16, 32, 64, 128]])

# Lengths at vs one past a multiple of 64: one past adds a nearly empty KV block that the cost
# model still counts. Last workload mixes 128- and 65-token sequences: same cost, ~2x the work.
write("offby1", [[base + extra] * (TOTAL_TOKENS // base) for base in [64, 128, 512] for extra in [0, 1]]
                + [[128] * 128 + [65] * 128])
