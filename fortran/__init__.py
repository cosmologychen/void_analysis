"""
Fortran acceleration module for void analysis.
Provides OpenMP-parallelized Fortran implementations.

Priority: Fortran > Pure Python

Note: Two-point correlation functions should use corrfunc package.
This module only provides:
- compute_vdp: Void Density Profile (VDP) calculation
- am_*_correlation: Angular Momentum correlation calculations (O(N²) parallel)
"""

from .wrapper import (
    am_direction_correlation,
    am_magnitude_correlation,
    am_distance_correlation,
    compute_vdp,
    use_fortran,
)

__all__ = [
    'am_direction_correlation',
    'am_magnitude_correlation',
    'am_distance_correlation',
    'compute_vdp',
    'use_fortran',
]
