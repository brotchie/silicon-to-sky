#pragma once
// Coordinate-Space Whitening Transforms (`z` <-> `u`):
//
// `meganuts` separates sampling coordinates into three spaces:
//   1. `z` (whitened space, R^DIM):      NUTS state & unit-identity momentum `p ~ Normal(0, I)`.
//   2. `u` (unconstrained space, R^DIM): `u = u_map + L_chol @ z`, where `L_chol` is the lower-
//                                        triangular Cholesky factor of the inverse negative Hessian
//                                        `(-H(u_map))^-1` at the MAP estimate.
//   3. `theta` (physical space):         Optional constrained domain `theta = biject(u)` handled
//                                        inside the user's `Model`.
//
// Why `log |det L_chol|` is omitted:
//   Because `L_chol` is constant across the entire MCMC run, `log |det(du/dz)| = log |det L_chol|`
//   is an additive constant that cancels identically in all Hamiltonian energy differences `dH`
//   and has zero gradient with respect to `z`.

#include "macros.cuh"

namespace meganuts {

// Forward map: whitened `z` -> unconstrained `u = u_map + L_chol @ z` (lower-triangular `L_chol`).
template <int DIM>
MEGANUTS_HD void whiten_z_to_u(
    const double z[DIM],
    const double u_map[DIM],
    const double L_chol[DIM * DIM],
    double u[DIM]
) {
    for (int row = 0; row < DIM; ++row) {
        double acc = u_map[row];
        for (int col = 0; col <= row; ++col) {
            acc += L_chol[row * DIM + col] * z[col];
        }
        u[row] = acc;
    }
}

// Reverse-mode gradient pullback: `g_z = (du/dz)^T @ g_u = L_chol^T @ g_u`.
template <int DIM>
MEGANUTS_HD void whiten_grad_u_to_z(
    const double g_u[DIM],
    const double L_chol[DIM * DIM],
    double g_z[DIM]
) {
    for (int col = 0; col < DIM; ++col) {
        double acc = 0.0;
        for (int row = col; row < DIM; ++row) {
            acc += L_chol[row * DIM + col] * g_u[row];
        }
        g_z[col] = acc;
    }
}

}  // namespace meganuts
