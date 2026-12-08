"""gaia-dr4-epochs: Pure NumPy/SciPy Gaia DR4 raw AGIS AL astrometry & RVS epoch kernels."""

from .astrometry_kernels import combine_fov_ccd_transit, fit_al_epochs, fit_raw_ccd_epochs
from .constants import (
    DAYS_PER_YEAR,
    EA_SENS_PERIODS_YR,
    GAIA_DR4_REF_EPOCH_JD,
    NS_PER_DAY,
    REF_EPOCH_DAY,
    RV_BIT_UNRELIABLE,
    RV_SENS_PERIODS_D,
)
from .extract import extract_epoch_metrics
from .rvs_kernels import fit_rv_epochs, student_t_wls

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DAYS_PER_YEAR",
    "EA_SENS_PERIODS_YR",
    "GAIA_DR4_REF_EPOCH_JD",
    "NS_PER_DAY",
    "REF_EPOCH_DAY",
    "RV_BIT_UNRELIABLE",
    "RV_SENS_PERIODS_D",
    "combine_fov_ccd_transit",
    "extract_epoch_metrics",
    "fit_al_epochs",
    "fit_raw_ccd_epochs",
    "fit_rv_epochs",
    "student_t_wls",
]
