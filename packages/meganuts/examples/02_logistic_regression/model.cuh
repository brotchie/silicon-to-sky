#pragma once
// Example 02: Bayesian Logistic Regression (odd dimension DIM = 5, N observations).
// Demonstrates how `ModelDefaults<5>` keeps pure data-parallel models ~35 lines total.

#include <meganuts/meganuts.cuh>

struct LogisticModel : meganuts::ModelDefaults</*Dim=*/5, /*BlockThreads=*/256> {
    int n_data;
    const double* X;  // [n_data, DIM] row-major feature matrix
    const double* y;  // [n_data] binary labels in {0.0, 1.0}
    double prior_inv_var;

    MEGANUTS_HD void eval_datum(
        int i,
        const double u[DIM],
        const Shared& /*sh*/,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        const double* xi = X + static_cast<size_t>(i) * DIM;
        double eta = 0.0;
        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            eta += MEGANUTS_LDG(xi + j) * u[j];
        }

        const double yi = MEGANUTS_LDG(y + i);
        ll_acc += yi * eta - meganuts::softplus_d(eta);

        const double prob = 1.0 / (1.0 + exp(-eta));
        const double d_eta = yi - prob;
        #pragma unroll
        for (int j = 0; j < DIM; ++j) {
            g_u_acc[j] += d_eta * MEGANUTS_LDG(xi + j);
        }
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        lp = 0.0;
        for (int j = 0; j < DIM; ++j) {
            lp += -0.5 * prior_inv_var * u[j] * u[j];
            g_u[j] = -prior_inv_var * u[j];
        }
    }
};
