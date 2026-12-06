#pragma once
// Default base struct for `meganuts` models.
//
// Inheriting from `ModelDefaults<Dim, BlockThreads, MaxTreeDepth>` eliminates boilerplate for
// models that do not need per-block shared memory (`Shared`), global scratchpads (`Scratch`),
// per-leapfrog pre-passes (`prepare_step`), or custom output transforms (`write_sample`).
//
// Minimal usage:
//   struct MyModel : meganuts::ModelDefaults<5> {
//       int n_data;
//       ...
//       MEGANUTS_HD void eval_datum(...) const { ... }
//       MEGANUTS_HD void log_prior(...) const { ... }
//   };

#include "macros.cuh"

namespace meganuts {

template <int Dim, int BlockThreads = 256, int MaxTreeDepth = 8>
struct ModelDefaults {
    static_assert(Dim >= 1, "Model DIM must be >= 1.");
    static_assert(
        BlockThreads >= 32 && (BlockThreads % 32) == 0,
        "Model BLOCK_THREADS must be a positive multiple of the 32-thread CUDA warp size."
    );
    static_assert(MaxTreeDepth >= 1 && MaxTreeDepth <= 14, "MAX_TREE_DEPTH must be in [1, 14].");

    static constexpr int DIM = Dim;
    static constexpr int BLOCK_THREADS = BlockThreads;
    static constexpr int MAX_TREE_DEPTH = MaxTreeDepth;

    struct Shared {
        int _unused = 0;
    };

    struct Scratch {
        int _unused = 0;
    };

    // Optional hook executed by all threads in the block once per leapfrog step BEFORE `eval_datum`
    // (e.g., marking an ActiveTileBitmap and pre-contracting global lookup-table axes).
    MEGANUTS_HD void prepare_step(
        int /*tid*/,
        int /*nthreads*/,
        const double /*u*/[DIM],
        Shared& /*sh*/,
        Scratch* /*sc*/
    ) const {}

    // Optional hook executed by thread 0 when saving a post-warmup draw.
    // Defaults to writing unconstrained parameters `u`; override to map `u -> theta_physical`.
    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        for (int j = 0; j < DIM; ++j) {
            dst[j] = u[j];
        }
    }
};

}  // namespace meganuts
