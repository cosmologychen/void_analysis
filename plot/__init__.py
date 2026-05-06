"""Plotting modules for void analysis.

Abbreviation conventions:
- VDP: Void Density Profile (contour)
- VSF: Void Size Function
- VHCF: Void-Halo Cross-correlation Function
- AM: Angular Momentum
- AM_dist: AM-Distance correlation
- VV_xi, HH_xi, VHCF_xi: Two-point correlation functions
- MCMC: Markov Chain Monte Carlo fitting plots
"""

from .contour_plot import plot_void_density_contour, plot_contour_comparison
from .size_function_plot import plot_size_function, plot_size_function_comparison
from .angular_momentum_plot import (
    plot_angular_momentum,
    plot_am_direction_isotropy,
    plot_am_distance_correlation,
)
from .xi_plot import plot_void_halo_xi, plot_xi_comparison
from .mcmc_plot import (
    plot_mcmc_fit,
    plot_corner,
    plot_multi_fit,
)

VDP = plot_void_density_contour
VSF = plot_size_function
AM = plot_angular_momentum
AM_dist = plot_am_distance_correlation
VV_xi = plot_void_halo_xi
HH_xi = plot_void_halo_xi
VHCF_xi = plot_void_halo_xi

__all__ = [
    'plot_void_density_contour',
    'plot_contour_comparison',
    'plot_size_function',
    'plot_size_function_comparison',
    'plot_angular_momentum',
    'plot_am_direction_isotropy',
    'plot_am_distance_correlation',
    'plot_void_halo_xi',
    'plot_xi_comparison',
    'plot_mcmc_fit',
    'plot_corner',
    'plot_multi_fit',
    'VDP',
    'VSF',
    'AM',
    'AM_dist',
    'VV_xi',
    'HH_xi',
    'VHCF_xi',
]
