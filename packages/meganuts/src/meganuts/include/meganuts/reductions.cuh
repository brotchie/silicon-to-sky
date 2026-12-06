#pragma once
// Warp-level & half-warp-safe FP64 reductions for CUDA megakernels.

#include "macros.cuh"

namespace meganuts {

#ifdef __CUDACC__

__device__ __forceinline__ double warp_reduce_sum_d(double val) {
    val += __shfl_down_sync(0xffffffffU, val, 16);
    val += __shfl_down_sync(0xffffffffU, val, 8);
    val += __shfl_down_sync(0xffffffffU, val, 4);
    val += __shfl_down_sync(0xffffffffU, val, 2);
    val += __shfl_down_sync(0xffffffffU, val, 1);
    return val;
}

// Safe half-warp mask: prevents independent-thread-scheduling deadlocks when half-warp 0 and
// half-warp 1 diverge on tail iterations (e.g., N % (BLOCK_THREADS / 16) is odd).
__device__ __forceinline__ unsigned half_warp_mask(int tid) {
    return (tid & 16) ? 0xffff0000U : 0x0000ffffU;
}

__device__ __forceinline__ double subwarp16_reduce_sum_d(double val, unsigned hw_mask) {
    val += __shfl_xor_sync(hw_mask, val, 8);
    val += __shfl_xor_sync(hw_mask, val, 4);
    val += __shfl_xor_sync(hw_mask, val, 2);
    val += __shfl_xor_sync(hw_mask, val, 1);
    return val;
}

template <int DIM, int NUM_WARPS>
__device__ __forceinline__ void block_reduce_ll_grad(
    int warp_id, int lane_id,
    double ll_loc, double g_loc[DIM],
    double red[NUM_WARPS][DIM + 1]
) {
    ll_loc = warp_reduce_sum_d(ll_loc);
    #pragma unroll
    for (int j = 0; j < DIM; ++j) {
        g_loc[j] = warp_reduce_sum_d(g_loc[j]);
    }
    if (lane_id == 0) {
        red[warp_id][0] = ll_loc;
        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            red[warp_id][j + 1] = g_loc[j];
        }
    }
}

#endif  // __CUDACC__

}  // namespace meganuts
