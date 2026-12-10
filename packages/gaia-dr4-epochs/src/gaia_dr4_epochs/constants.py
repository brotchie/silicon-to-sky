"""Exact Gaia DR4 reference epochs, unit conversions, bitmasks, and Fisher sensitivity grids."""

from __future__ import annotations

import math

import numpy as np

# Gaia DR4 reference epoch: J2017.5 TCB = 2739.375 days after J2010.0 TCB (JD 2455197.5)
GAIA_DR4_REF_EPOCH_JD = 2457936.875
REF_EPOCH_DAY = 2739.375
DAYS_PER_YEAR = 365.25
NS_PER_DAY = 86_400.0e9
TWO_PI = 2.0 * math.pi

# DR4 RVS invalid_reason bitmasks
# ESA DR4 bit 9 (512): transit has too high a probability of being an outlier (rejected by default)
RV_BIT_OUTLIER_PROB = 512
RV_BIT_UNRELIABLE = 1 << 62

# Exact period grids for per-star empirical detection-sensitivity Fisher matrices
RV_SENS_PERIODS_D = np.array([10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0], dtype=np.float64)
EA_SENS_PERIODS_YR = np.array([0.3, 1.0, 3.0, 6.0, 15.0, 30.0], dtype=np.float64)
