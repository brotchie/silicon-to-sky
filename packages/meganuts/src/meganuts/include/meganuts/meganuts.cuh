#pragma once
// Single-include umbrella header for `meganuts`.
// Include `<meganuts/meganuts.cuh>` in any dual model header (`.cuh`), CPU wrapper (`.cpp`),
// or CUDA megakernel entrypoint (`.cu`).

#include "macros.cuh"
#include "model_base.cuh"
#include "rng.cuh"
#include "whitening.cuh"
#include "reductions.cuh"
#include "tiles.cuh"
#include "nuts_fsm.cuh"

#ifdef __CUDACC__
#include "megakernel.cuh"
#include "cuda_runner.cuh"
#else
#include "cpu_runner.hpp"
#endif
