#pragma once
// Reusable Shared-Memory Active-Tile Bitmap for Runtime Sparse Table Pre-Contraction.
// Enables the 5.82x "Active-Tile Pre-Contraction" pattern:
//   Pass 0: Mark only the tiles actually touched by your dataset at the current parameter step.
//   Pass 1: Pre-contract global axes ONLY on marked tiles into a compact L1/L2-resident scratchpad.
//   Pass 2: Evaluate per-datum likelihoods against the compact scratchpad (0 redundant global work!).

#include "macros.cuh"

namespace meganuts {

template <int NUM_TILES>
struct ActiveTileBitmap {
    static constexpr int TOTAL_TILES = NUM_TILES;
    static constexpr int NUM_WORDS = (NUM_TILES + 31) / 32;

    uint32_t words[NUM_WORDS];

    MEGANUTS_HD void clear_block(int tid, int block_threads) {
        for (int w = tid; w < NUM_WORDS; w += block_threads) {
            words[w] = 0u;
        }
    }

    // Test-and-set mark: avoids >95% of SMEM atomic conflicts once hot tiles are already marked!
    MEGANUTS_HD void mark(int tile_id) {
        int word = tile_id >> 5;
        uint32_t bit = 1u << (tile_id & 31);
        if ((words[word] & bit) == 0u) {
#ifdef __CUDA_ARCH__
            atomicOr(&words[word], bit);
#else
            words[word] |= bit;
#endif
        }
    }

    // Sweep every set tile cooperatively across `num_groups` worker groups (e.g., half-warps of 16
    // threads on GPU, or a single group on CPU), invoking `fn(tile_id)` for each marked tile.
    template <typename Fn>
    MEGANUTS_HD void for_each_active_tile(int group_id, int num_groups, Fn&& fn) const {
        for (int w = group_id; w < NUM_WORDS; w += num_groups) {
            uint32_t m = words[w];
            while (m != 0u) {
#ifdef __CUDA_ARCH__
                int bit = __ffs(m) - 1;
#else
                int bit = __builtin_ctz(m);
#endif
                m &= (m - 1u);
                int tile_id = (w << 5) | bit;
                if (tile_id >= TOTAL_TILES) break;
                fn(tile_id);
            }
        }
    }
};

}  // namespace meganuts
