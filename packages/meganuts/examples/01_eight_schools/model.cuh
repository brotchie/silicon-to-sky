#pragma once
// Example 01: Non-Centered Hierarchical Eight Schools (Rubin 1981) — DIM = 10.
//
// Unconstrained parameter vector `u`:
//   u[0]    = mu        ~ Normal(0, 5)
//   u[1]    = log_tau   -> tau = exp(u[1]) ~ HalfCauchy(0, 5)  (with +log_tau Jacobian)
//   u[2..9] = eta_j     ~ Normal(0, 1)
//
// Observation model:
//   theta_j = mu + tau * eta_j,    y_j ~ Normal(theta_j, sigma_j)

#include <meganuts/meganuts.cuh>

struct EightSchoolsModel : meganuts::ModelDefaults</*Dim=*/10, /*BlockThreads=*/128> {
    int n_data;  // 8 schools
    const double* y;
    const double* sigma;

    MEGANUTS_HD void eval_datum(
        int i,
        const double u[DIM],
        const Shared& /*sh*/,
        const Scratch* /*sc*/,
        double& ll_acc,
        double g_u_acc[DIM]
    ) const {
        const double mu = u[0];
        const double tau = exp(u[1]);
        const double eta_i = u[2 + i];
        const double yi = MEGANUTS_LDG(y + i);
        const double si = MEGANUTS_LDG(sigma + i);

        const double inv_s2 = 1.0 / (si * si);
        const double resid = yi - (mu + tau * eta_i);

        ll_acc += -0.5 * resid * resid * inv_s2;

        const double d_theta = resid * inv_s2;
        g_u_acc[0] += d_theta;
        g_u_acc[1] += d_theta * tau * eta_i;
        g_u_acc[2 + i] += d_theta * tau;
    }

    MEGANUTS_HD void log_prior(const double u[DIM], double& lp, double g_u[DIM]) const {
        const double mu = u[0];
        const double log_tau = u[1];
        const double tau = exp(log_tau);

        // mu ~ Normal(0, 5)
        lp = -0.5 * (mu / 5.0) * (mu / 5.0);
        g_u[0] = -mu / 25.0;

        // tau ~ HalfCauchy(0, 5) under change of variables tau = exp(log_tau):
        // log p(log_tau) = -log(1 + (tau / 5)^2) + log_tau + const
        const double r2 = (tau / 5.0) * (tau / 5.0);
        lp += -log(1.0 + r2) + log_tau;
        g_u[1] = -(2.0 * r2) / (1.0 + r2) + 1.0;

        // eta_j ~ Normal(0, 1)
        for (int j = 2; j < DIM; ++j) {
            lp += -0.5 * u[j] * u[j];
            g_u[j] = -u[j];
        }
    }

    // Store physical parameters `(mu, tau, theta_0 .. theta_7)` directly in output samples
    MEGANUTS_HD void write_sample(const double u[DIM], double dst[DIM]) const {
        const double mu = u[0];
        const double tau = exp(u[1]);
        dst[0] = mu;
        dst[1] = tau;
        for (int j = 0; j < 8; ++j) {
            dst[2 + j] = mu + tau * u[2 + j];
        }
    }
};
