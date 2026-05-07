"""
f2py wrapper for Fortran modules.

Priority: Fortran > Pure Python

Note: Two-point correlation functions should use corrfunc package.
This module only provides:
- compute_vdp: Void Density Profile (VDP) calculation
- am_*_correlation: Angular Momentum correlation calculations (O(N²) parallel)
"""

import os
import numpy as np
from typing import Tuple
import subprocess
import sys

FORTRAN_SRC_DIR = os.path.dirname(__file__)
AM_CORRELATION_F90 = os.path.join(FORTRAN_SRC_DIR, 'am_correlation.f90')
DENSITY_CONTOUR_F90 = os.path.join(FORTRAN_SRC_DIR, 'density_contour.f90')

_am_correlation_module = None
_density_contour_module = None
_use_fortran = False


def _compile_fortran():
    global _am_correlation_module, _density_contour_module, _use_fortran

    try:
        old_dir = os.getcwd()
        os.chdir(FORTRAN_SRC_DIR)
        
        # 动态生成正确的 .so 文件名
        import importlib.machinery
        suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
        am_correlation_so = f'am_correlation{suffix}'
        density_contour_so = f'density_contour{suffix}'
        
        env = os.environ.copy()
        env['FC'] = 'gfortran'
        env['FFLAGS'] = '-O3 -fopenmp'
        env['LDFLAGS'] = '-fopenmp'
        
        _did_compile = False
        if not os.path.exists(density_contour_so):
            print("Compiling density_contour.f90 with OpenMP...")
            _did_compile = True
            cmd = [
                sys.executable, '-m', 'numpy.f2py',
                '-c', 'density_contour.f90',
                '-m', 'density_contour'
            ]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if result.returncode != 0 and 'distutils' in result.stderr:
                cmd.extend(['--backend', 'meson'])
                result = subprocess.run(cmd, env=env, capture_output=True, text=True)

            if result.returncode != 0:
                print(f"Compilation output: {result.stdout}")
                print(f"Compilation errors: {result.stderr}")
            else:
                print(f"density_contour compilation successful")

        if not os.path.exists(am_correlation_so):
            print("Compiling am_correlation.f90...")
            _did_compile = True
            cmd = [
                sys.executable, '-m', 'numpy.f2py',
                '-c', 'am_correlation.f90',
                '-m', 'am_correlation'
            ]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if result.returncode != 0 and 'distutils' in result.stderr:
                cmd.extend(['--backend', 'meson'])
                result = subprocess.run(cmd, env=env, capture_output=True, text=True)

            if result.returncode != 0:
                print(f"Compilation output: {result.stdout}")
                print(f"Compilation errors: {result.stderr}")
            else:
                print(f"am_correlation compilation successful")

        os.chdir(old_dir)

        # 尝试导入模块
        density_contour_loaded = False
        am_correlation_loaded = False
        
        if os.path.exists(os.path.join(FORTRAN_SRC_DIR, density_contour_so)):
            sys.path.insert(0, FORTRAN_SRC_DIR)
            try:
                import density_contour as dc_module
                _density_contour_module = dc_module.density_contour
                density_contour_loaded = True
                print("density_contour module loaded successfully")
            except Exception as e:
                print(f"Failed to load density_contour module: {e}")

        if os.path.exists(os.path.join(FORTRAN_SRC_DIR, am_correlation_so)):
            sys.path.insert(0, FORTRAN_SRC_DIR)
            try:
                import am_correlation as ac_module
                _am_correlation_module = ac_module.am_correlation
                am_correlation_loaded = True
                print("am_correlation module loaded successfully")
            except Exception as e:
                print(f"Failed to load am_correlation module: {e}")

        if density_contour_loaded:
            _use_fortran = True
            if _did_compile:
                print("Fortran modules compiled and loaded successfully")
        else:
            _use_fortran = False
            print("Fortran modules not loaded, using Python fallback")
        
    except Exception as e:
        print(f"Fortran compilation failed: {e}")
        _use_fortran = False
        if 'old_dir' in locals():
            os.chdir(old_dir)


def am_direction_correlation(positions: np.ndarray, L_norm: np.ndarray, r_edges: np.ndarray, box_size: float = 512.0) -> Tuple[np.ndarray, np.ndarray]:
    if not _use_fortran or _am_correlation_module is None:
        print("Warning: Fortran acceleration not available, using slower Python implementation for am_direction_correlation")
        return _am_direction_python(positions, L_norm, r_edges)

    n = len(positions)
    n_bins = len(r_edges) - 1

    try:
        print(f"am_direction_correlation Fortran acceleration used (box_size={box_size})")
        # 强制 F-contiguous 内存布局以匹配 Fortran
        pos_f = np.asfortranarray(positions.astype(np.float64))
        lnorm_f = np.asfortranarray(L_norm.astype(np.float64))
        
        cos_sum, n_pairs = _am_correlation_module.am_direction_correlation(
            pos_f.T,
            lnorm_f.T,
            n,
            r_edges.astype(np.float64),
            n_bins,
            float(box_size)
        )
        return cos_sum, n_pairs
    except Exception as e:
        print(f"Fortran am_direction failed: {e}, fallback to Python")
        return _am_direction_python(positions, L_norm, r_edges)


def am_magnitude_correlation(positions: np.ndarray, L_mag: np.ndarray, r_edges: np.ndarray, box_size: float = 512.0) -> Tuple[np.ndarray, np.ndarray]:
    if not _use_fortran or _am_correlation_module is None:
        print("Warning: Fortran acceleration not available, using slower Python implementation for am_magnitude_correlation")
        return _am_magnitude_python(positions, L_mag, r_edges)

    n = len(positions)
    n_bins = len(r_edges) - 1

    try:
        print(f"am_magnitude_correlation Fortran acceleration used (box_size={box_size})")
        pos_f = np.asfortranarray(positions.astype(np.float64))
        lmag_f = np.asfortranarray(L_mag.astype(np.float64))
        
        L_prod_sum, n_pairs = _am_correlation_module.am_magnitude_correlation(
            pos_f.T,
            lmag_f,
            n,
            r_edges.astype(np.float64),
            n_bins,
            float(box_size)
        )
        return L_prod_sum, n_pairs
    except Exception as e:
        print(f"Fortran am_magnitude failed: {e}, fallback to Python")
        return _am_magnitude_python(positions, L_mag, r_edges)


def am_distance_correlation(positions: np.ndarray, Lx: np.ndarray, Ly: np.ndarray, Lz: np.ndarray, L_mag: np.ndarray, r_edges: np.ndarray, box_size: float = 512.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not _use_fortran or _am_correlation_module is None:
        print("Warning: Fortran acceleration not available, using slower Python implementation for am_distance_correlation")
        return _am_distance_python(positions, Lx, Ly, Lz, L_mag, r_edges)

    n = len(positions)
    n_bins = len(r_edges) - 1

    try:
        print(f"am_distance_correlation Fortran acceleration used (box_size={box_size})")
        pos_f = np.asfortranarray(positions.astype(np.float64))
        
        L_dot_sum, L_prod_sum, cos_sum, n_pairs = _am_correlation_module.am_distance_correlation(
            pos_f.T,
            Lx.astype(np.float64),
            Ly.astype(np.float64),
            Lz.astype(np.float64),
            L_mag.astype(np.float64),
            n,
            r_edges.astype(np.float64),
            n_bins,
            float(box_size)
        )
        return L_dot_sum, L_prod_sum, cos_sum, n_pairs
    except Exception as e:
        print(f"Fortran am_distance failed: {e}, fallback to Python")
        return _am_distance_python(positions, Lx, Ly, Lz, L_mag, r_edges)


def _am_direction_python(positions, L_norm, r_edges):
    n = len(positions)
    n_bins = len(r_edges) - 1
    cos_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n):
        for j in range(i + 1, n):
            r_ij = np.linalg.norm(positions[i] - positions[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx < n_bins:
                cos_ij = np.dot(L_norm[i], L_norm[j])
                cos_sum[bin_idx] += cos_ij
                n_pairs[bin_idx] += 1

    return cos_sum, n_pairs


def _am_magnitude_python(positions, L_mag, r_edges):
    n = len(positions)
    n_bins = len(r_edges) - 1
    L_prod_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n):
        for j in range(i + 1, n):
            r_ij = np.linalg.norm(positions[i] - positions[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx < n_bins:
                L_prod_sum[bin_idx] += L_mag[i] * L_mag[j]
                n_pairs[bin_idx] += 1

    return L_prod_sum, n_pairs


def _am_distance_python(positions, Lx, Ly, Lz, L_mag, r_edges):
    n = len(positions)
    n_bins = len(r_edges) - 1
    L_dot_sum = np.zeros(n_bins)
    L_prod_sum = np.zeros(n_bins)
    cos_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n):
        for j in range(i + 1, n):
            r_ij = np.linalg.norm(positions[i] - positions[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx < n_bins:
                L_dot = Lx[i]*Lx[j] + Ly[i]*Ly[j] + Lz[i]*Lz[j]
                L_prod = L_mag[i] * L_mag[j]
                cos_ij = L_dot / L_prod if L_prod > 0 else 0.0

                L_dot_sum[bin_idx] += L_dot
                L_prod_sum[bin_idx] += L_prod
                cos_sum[bin_idx] += cos_ij
                n_pairs[bin_idx] += 1

    return L_dot_sum, L_prod_sum, cos_sum, n_pairs


def compute_vdp(
    void_x: np.ndarray,
    void_y: np.ndarray,
    void_z: np.ndarray,
    void_r: np.ndarray,
    density_file: str,
    grid_size: int,
    box_size: float,
    radius_multiples: np.ndarray,
    n_threads: int = 8,
    verbose: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute void density profile (VDP) using Fortran OpenMP.

    Returns:
        mean_density: (n_voids, n_bins) array
        n_cells: (n_voids, n_bins) array - number of cells in each shell
    """
    if not _use_fortran or _density_contour_module is None:
        print("Warning: Fortran acceleration not available, using slower Python implementation for compute_vdp")
        return _compute_vdp_python(
            void_x, void_y, void_z, void_r,
            density_file, grid_size, box_size, radius_multiples
        )

    try:
        print("compute_vdp Fortran acceleration used")
        mean_density, n_cells = _density_contour_module.compute_vdp(
            void_x.astype(np.float64, copy=False),
            void_y.astype(np.float64, copy=False),
            void_z.astype(np.float64, copy=False),
            void_r.astype(np.float64, copy=False),
            density_file,
            grid_size,
            float(box_size),
            radius_multiples.astype(np.float64, copy=False),
            n_threads,
            verbose
        )
        return mean_density, n_cells
    except Exception as e:
        print(f"Fortran VDP failed: {e}, using Python fallback")
        return _compute_vdp_python(
            void_x, void_y, void_z, void_r,
            density_file, grid_size, box_size, radius_multiples
        )


def _compute_vdp_python(void_x, void_y, void_z, void_r,
                        density_file, grid_size, box_size, radius_multiples):
    density_field = np.fromfile(density_file, dtype=np.float32).reshape(grid_size, grid_size, grid_size)
    if np.min(density_field) < 0:
        print("  Delta field detected (min < 0). Adding 1.0 to convert to rho field.")
        density_field += 1.0
    cell_size = box_size / grid_size

    n_voids = len(void_x)
    n_bins = len(radius_multiples) - 1
    mean_density = np.zeros((n_voids, n_bins))
    n_cells = np.zeros((n_voids, n_bins), dtype=np.int64)

    for i in range(n_voids):
        center = np.array([void_x[i], void_y[i], void_z[i]])
        radius = void_r[i]
        center_grid = center / cell_size

        for j in range(n_bins):
            r_low = radius * radius_multiples[j]
            r_up = radius * radius_multiples[j + 1]

            r_search = int(r_up / cell_size) + 2

            shell_densities = []
            for ix in range(-r_search, r_search + 1):
                for iy in range(-r_search, r_search + 1):
                    for iz in range(-r_search, r_search + 1):
                        dist = np.sqrt(ix**2 + iy**2 + iz**2) * cell_size

                        if r_low <= dist < r_up:
                            gx = (int(center_grid[0]) + ix) % grid_size
                            gy = (int(center_grid[1]) + iy) % grid_size
                            gz = (int(center_grid[2]) + iz) % grid_size
                            shell_densities.append(density_field[gx, gy, gz])

            if shell_densities:
                mean_density[i, j] = np.mean(shell_densities)
                n_cells[i, j] = len(shell_densities)

    return mean_density, n_cells


_compile_fortran()

use_fortran = _use_fortran

__all__ = [
    'am_direction_correlation',
    'am_magnitude_correlation',
    'am_distance_correlation',
    'compute_vdp',
    'use_fortran',
]
