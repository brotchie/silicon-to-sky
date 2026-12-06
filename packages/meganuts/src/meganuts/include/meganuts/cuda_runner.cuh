#pragma once
// High-level RAII host helpers for launching `eval_batch_kernel<Model>` and `nuts_megakernel<Model>`
// from `.cu` entrypoints without manual `cudaMalloc` / `cudaFree` boilerplate.
// Mirrors `cpu_runner.hpp` (`eval_batch_cpu`, `run_nuts_cpu`) 1-for-1.

#ifdef __CUDACC__
#include "megakernel.cuh"
#include <cstdio>
#include <type_traits>

#define MEGANUTS_CUDA_CHECK(call)                                                         \
    do {                                                                                  \
        cudaError_t _err = (call);                                                        \
        if (_err != cudaSuccess) {                                                        \
            std::fprintf(                                                                 \
                stderr, "meganuts CUDA error (%s) at %s:%d\n",                            \
                cudaGetErrorString(_err), __FILE__, __LINE__                              \
            );                                                                            \
            return -1;                                                                    \
        }                                                                                 \
    } while (0)

namespace meganuts {

// Minimal RAII device buffer that automatically frees GPU memory on scope exit.
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { allocate(count); }
    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool allocate(size_t count) {
        reset();
        if (count == 0) return true;
        count_ = count;
        return cudaMalloc(&ptr_, count * sizeof(T)) == cudaSuccess;
    }

    bool upload(const T* host_src, size_t count) {
        if (!allocate(count)) return false;
        if (count == 0) return true;
        return cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool download(T* host_dst, size_t count) const {
        if (count == 0) return true;
        return cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
    }

    bool zero() {
        if (!ptr_ || count_ == 0) return true;
        return cudaMemset(ptr_, 0, count_ * sizeof(T)) == cudaSuccess;
    }

    void reset() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* data() const { return ptr_; }
    size_t size() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

// Host wrapper for Gate 1 batch evaluation on GPU.
// Expects `device_model` to hold device pointers for any model data arrays.
template <typename Model>
inline int eval_batch_cuda(
    const Model& device_model,
    int n_pts,
    const double* h_z_batch,
    const double* h_u_map,
    const double* h_L_chol,
    double* h_out_lp,
    double* h_out_gz,
    bool alloc_scratch = false
) {
    constexpr int DIM = Model::DIM;
    DeviceBuffer<double> d_z, d_umap, d_L, d_lp, d_gz;
    DeviceBuffer<typename Model::Scratch> d_scratch;

    if (!d_z.upload(h_z_batch, static_cast<size_t>(n_pts) * DIM)) return -1;
    if (!d_umap.upload(h_u_map, DIM)) return -1;
    if (!d_L.upload(h_L_chol, DIM * DIM)) return -1;
    if (!d_lp.allocate(n_pts)) return -1;
    if (!d_gz.allocate(static_cast<size_t>(n_pts) * DIM)) return -1;
    if (alloc_scratch && !d_scratch.allocate(n_pts)) return -1;

    eval_batch_kernel<Model><<<n_pts, Model::BLOCK_THREADS>>>(
        device_model, n_pts, d_z.data(), d_umap.data(), d_L.data(),
        alloc_scratch ? d_scratch.data() : nullptr,
        d_lp.data(), d_gz.data()
    );
    MEGANUTS_CUDA_CHECK(cudaGetLastError());
    MEGANUTS_CUDA_CHECK(cudaDeviceSynchronize());

    if (!d_lp.download(h_out_lp, n_pts)) return -1;
    if (!d_gz.download(h_out_gz, static_cast<size_t>(n_pts) * DIM)) return -1;
    return 0;
}

// Host wrapper for running persistent CUDA NUTS with optional SM work-stealing and kernel timing.
template <typename Model>
inline int run_nuts_cuda(
    const Model& device_model,
    int n_chains,
    int n_warmup,
    int n_samples,
    double eps0,
    double target_accept,
    uint64_t seed,
    const double* h_u_map,
    const double* h_L_chol,
    double* h_out_samples,
    int32_t* h_out_n_div,
    int32_t* h_out_n_leapfrogs,
    double* h_out_kernel_ms = nullptr,
    bool alloc_scratch = false,
    int worksteal_blocks = 0,
    uint64_t* h_out_block_cycles = nullptr
) {
    constexpr int DIM = Model::DIM;
    const bool use_ws = (worksteal_blocks > 0);
    const int grid_blocks = use_ws ? worksteal_blocks : n_chains;
    const size_t total_sample_Scalars = static_cast<size_t>(n_chains) * n_samples * DIM;

    DeviceBuffer<double> d_umap, d_L, d_samples;
    DeviceBuffer<int32_t> d_div, d_lf, d_next;
    DeviceBuffer<uint64_t> d_cycles;
    DeviceBuffer<typename Model::Scratch> d_scratch;

    if (!d_umap.upload(h_u_map, DIM)) return -1;
    if (!d_L.upload(h_L_chol, DIM * DIM)) return -1;
    if (!d_samples.allocate(total_sample_Scalars)) return -1;
    if (!d_div.allocate(n_chains)) return -1;
    if (!d_lf.allocate(n_chains)) return -1;
    if (!d_cycles.allocate(grid_blocks)) return -1;
    if (alloc_scratch && !d_scratch.allocate(grid_blocks)) return -1;
    if (use_ws) {
        if (!d_next.allocate(1) || !d_next.zero()) return -1;
    }

    cudaEvent_t ev_start, ev_stop;
    MEGANUTS_CUDA_CHECK(cudaEventCreate(&ev_start));
    MEGANUTS_CUDA_CHECK(cudaEventCreate(&ev_stop));
    MEGANUTS_CUDA_CHECK(cudaEventRecord(ev_start));

    nuts_megakernel<Model><<<grid_blocks, Model::BLOCK_THREADS>>>(
        device_model, n_chains, n_warmup, n_samples, eps0, target_accept, seed,
        d_umap.data(), d_L.data(),
        alloc_scratch ? d_scratch.data() : nullptr,
        use_ws ? d_next.data() : nullptr,
        d_samples.data(), d_div.data(), d_lf.data(), d_cycles.data()
    );

    MEGANUTS_CUDA_CHECK(cudaEventRecord(ev_stop));
    MEGANUTS_CUDA_CHECK(cudaGetLastError());
    MEGANUTS_CUDA_CHECK(cudaEventSynchronize(ev_stop));

    if (h_out_kernel_ms) {
        float elapsed_ms = 0.0f;
        MEGANUTS_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        *h_out_kernel_ms = static_cast<double>(elapsed_ms);
    }
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);

    if (!d_samples.download(h_out_samples, total_sample_Scalars)) return -1;
    if (!d_div.download(h_out_n_div, n_chains)) return -1;
    if (!d_lf.download(h_out_n_leapfrogs, n_chains)) return -1;
    if (h_out_block_cycles && !d_cycles.download(h_out_block_cycles, grid_blocks)) return -1;
    return 0;
}

}  // namespace meganuts
#endif  // __CUDACC__
