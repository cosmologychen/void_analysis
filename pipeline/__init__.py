"""Pipeline modules for void analysis.

Abbreviation conventions:
- VDP: Void Density Profile (contour)
- VSF: Void Size Function
- VHCF: Void-Halo Cross-correlation Function (halo_stats)
- AM: Angular Momentum
- AM_dist: AM-Distance correlation
- VV_xi, HH_xi, VHCF_xi: Two-point correlation functions
"""

from .void_finder_runner import run_void_finder
from .void_pipeline import void_pipeline, check_status, PipelineResult
from .contour_pipeline import contour_pipeline
from .size_function_pipeline import size_function_pipeline
from .halo_stats_pipeline import halo_stats_pipeline
from .angular_momentum_pipeline import angular_momentum_pipeline
from .am_distance_pipeline import am_distance_pipeline
from .xi_pipeline import xi_pipeline

VDP = contour_pipeline
VSF = size_function_pipeline
VHCF = halo_stats_pipeline
AM = angular_momentum_pipeline
AM_dist = am_distance_pipeline
VV_xi = lambda **kw: xi_pipeline(xi_type='void_void', **kw)
HH_xi = lambda **kw: xi_pipeline(xi_type='halo_halo', **kw)
VHCF_xi = lambda **kw: xi_pipeline(xi_type='halo_void', **kw)

__all__ = [
    'run_void_finder',
    'void_pipeline',
    'check_status',
    'PipelineResult',
    'contour_pipeline',
    'size_function_pipeline',
    'halo_stats_pipeline',
    'angular_momentum_pipeline',
    'am_distance_pipeline',
    'xi_pipeline',
    'VDP',
    'VSF',
    'VHCF',
    'AM',
    'AM_dist',
    'VV_xi',
    'HH_xi',
    'VHCF_xi',
]
