#pragma once
// Counter-based Philox4x32-10 PRNG (bit-exact across CPU & CUDA, handles arbitrary odd/even DIM).

#include "macros.cuh"

namespace meganuts {

struct PhiloxRNG {
    uint32_t k0, k1;
    uint32_t c0, c1, c2, c3;
    uint32_t out[4];
    int idx;

    MEGANUTS_HD void init(uint64_t seed, uint64_t stream_id) {
        k0 = static_cast<uint32_t>(seed & 0xffffffffULL);
        k1 = static_cast<uint32_t>(seed >> 32);
        c0 = 0;
        c1 = 0;
        c2 = static_cast<uint32_t>(stream_id & 0xffffffffULL);
        c3 = static_cast<uint32_t>(stream_id >> 32);
        idx = 4;
    }

    MEGANUTS_HD void refill() {
        uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3;
        uint32_t rk0 = k0, rk1 = k1;
        for (int r = 0; r < 10; ++r) {
            uint64_t p0 = static_cast<uint64_t>(0xD2511F53U) * x0;
            uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57U) * x2;
            uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            uint32_t lo0 = static_cast<uint32_t>(p0 & 0xffffffffU);
            uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            uint32_t lo1 = static_cast<uint32_t>(p1 & 0xffffffffU);
            uint32_t nx0 = hi1 ^ x1 ^ rk0;
            uint32_t nx1 = lo1;
            uint32_t nx2 = hi0 ^ x3 ^ rk1;
            uint32_t nx3 = lo0;
            x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
            rk0 += 0x9E3779B9U;
            rk1 += 0xBB67AE85U;
        }
        out[0] = x0; out[1] = x1; out[2] = x2; out[3] = x3;
        if (++c0 == 0) ++c1;
        idx = 0;
    }

    MEGANUTS_HD uint32_t next_u32() {
        if (idx >= 4) refill();
        return out[idx++];
    }

    MEGANUTS_HD double uniform01() {
        uint32_t a = next_u32() >> 5;
        uint32_t b = next_u32() >> 6;
        return ((static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) + 0.5) * (1.0 / 9007199254740992.0);
    }

    MEGANUTS_HD void normal_pair(double& n0, double& n1) {
        double u1 = uniform01();
        double u2 = uniform01();
        double r = sqrt(-2.0 * log(u1));
        double ang = 2.0 * PI * u2;
        n0 = r * cos(ang);
        n1 = r * sin(ang);
    }

    template <int DIM>
    MEGANUTS_HD void fill_normal(double dst[DIM], double scale = 1.0) {
        for (int j = 0; j < DIM; j += 2) {
            double n0, n1;
            normal_pair(n0, n1);
            dst[j] = scale * n0;
            if (j + 1 < DIM) dst[j + 1] = scale * n1;
        }
    }
};

}  // namespace meganuts
