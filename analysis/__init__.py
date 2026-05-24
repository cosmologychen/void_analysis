"""Void analysis modules.

Abbreviation conventions:
- VDP: Void Density Profile (void_contour)
- VSF: Void Size Function (size_function)
- VHCF: Void-Halo Cross-correlation Function (halo_statistics)
- AM: Angular Momentum (angular_momentum)
- AM_dist: AM-Distance correlation
- VV_xi: Void-Void correlation
- HH_xi: Halo-Halo correlation
- VHCF_xi: Void-Halo Cross-correlation (two-point)
- MCMC: Markov Chain Monte Carlo fitting (mcmc_fit)
"""

# 已实现的模块
from .void_contour import (
    void_density_contour,
    density_profile_from_halos,
)
from .mcmc_fit import (
    mcmc_fit,
    mcmc_multi_fit,
    compute_correlation_matrix,
    compute_jackknife_covariance,
    compute_ensemble_covariance,
    MODELS,
)

# 以下模块尚未实现，使用条件导入
try:
    from .size_function import void_size_function
except ImportError:
    void_size_function = None

try:
    from .halo_statistics import void_halo_statistics
except ImportError:
    void_halo_statistics = None

try:
    from .angular_momentum import (
        void_angular_momentum,
        am_direction_correlation,
        am_magnitude_correlation,
    )
except ImportError:
    void_angular_momentum = None
    am_direction_correlation = None
    am_magnitude_correlation = None

try:
    from .am_distance_correlation import am_distance_correlation
except ImportError:
    am_distance_correlation = None

try:
    from .void_halo_xi import (
        void_void_xi,
        halo_halo_xi,
        halo_void_xi,
        xi_from_structured,
        random_catalog,
    )
except ImportError:
    void_void_xi = None
    halo_halo_xi = None
    halo_void_xi = None
    xi_from_structured = None
    random_catalog = None

try:
    from .significance import run_significance_test
except ImportError:
    run_significance_test = None

# 别名
VDP = void_density_contour
VSF = void_size_function
VHCF = void_halo_statistics
AM = void_angular_momentum
AM_dist = am_distance_correlation
VV_xi = void_void_xi
HH_xi = halo_halo_xi
VHCF_xi = halo_void_xi

__all__ = [
    'void_density_contour',
    'density_profile_from_halos',
    'void_size_function',
    'void_halo_statistics',
    'void_angular_momentum',
    'am_direction_correlation',
    'am_magnitude_correlation',
    'am_distance_correlation',
    'void_void_xi',
    'halo_halo_xi',
    'halo_void_xi',
    'xi_from_structured',
    'random_catalog',
    'run_significance_test',
    'mcmc_fit',
    'mcmc_multi_fit',
    'compute_correlation_matrix',
    'compute_jackknife_covariance',
    'compute_ensemble_covariance',
    'model_Gaussian_like',
    'MODELS',
    'VDP',
    'VSF',
    'VHCF',
    'AM',
    'AM_dist',
    'VV_xi',
    'HH_xi',
    'VHCF_xi',
]
