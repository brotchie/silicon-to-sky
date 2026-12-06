"""Exact IAU 2012/2015 astronomical constants (SI) and Gaia DR4 wide-binary constants."""

from __future__ import annotations

import numpy as np

AU_M = 1.495978707e11
PC_M = AU_M * (648000.0 / np.pi)
YR_S = 365.25 * 86400.0
K_PM_KMS = AU_M / YR_S / 1000.0  # 4.740470463533349 km/s per (pc * arcsec/yr)
GM_SUN = 1.3271244e20  # m^3 s^-2 (IAU 2015 nominal)
A0_MOND = 1.2e-10  # m s^-2
DEG2RAD = np.pi / 180.0
DR4_EA_BASELINE_YR = 5.085  # Measured median usable EA span in Gaia DR4 primary cache
