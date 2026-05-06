"""
Angular Momentum - Distance Correlation computation.
Computes correlation between angular momentum and void separation.

Uses Fortran + OpenMP for O(N²) parallel computation.

Abbreviation: AM_dist (Angular Momentum Distance correlation)
Full name: am_distance_correlation
"""

import numpy as np
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result

try:
    from ..fortran import wrapper as fw
    HAS_FORTRAN = fw.use_fortran
except Exception:
    HAS_FORTRAN = False


def am_distance_correlation(
    void_catalog: Any,
    am_data: Dict[str, Any],
    r_edges: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute angular momentum correlation with void separation distance.

    Uses Fortran + OpenMP for O(N²) parallel computation.

    Returns:
        dict: {
            'finder', 'mnu', 'redshift',
            'r_edges', 'r_centers',
            'L_dot': pairwise angular momentum dot product,
            'L_mag_product': pairwise angular momentum magnitude product,
            'cos_angle': cosine of angle between angular momenta,
            'n_pairs': number of pairs in each bin,
            'acceleration': 'fortran' or 'python',
        }
    """
    if r_edges is None:
        r_edges = np.arange(0, 151, 10)

    if hasattr(void_catalog, 'data'):
        void_data = void_catalog['data']
    else:
        void_data = void_catalog

    # 直接从 void_data 中读取 center
    if 'center' in void_data:
        void_centers = void_data['center']
    elif 'x' in void_data:
        void_centers = np.column_stack([void_data['x'], void_data['y'], void_data['z']])
    else:
        raise ValueError("Cannot find position data in void catalog")

    L_x = am_data.get('L_x')
    L_y = am_data.get('L_y')
    L_z = am_data.get('L_z')
    L_mag = am_data.get('L_mag')
    L_norm = am_data.get('L_norm')

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    if HAS_FORTRAN:
        L_dot_sum, L_mag_prod_sum, cos_angle_sum, n_pairs = \
            fw.am_distance_correlation(
                void_centers.astype(np.float64),
                L_x.astype(np.float64),
                L_y.astype(np.float64),
                L_z.astype(np.float64),
                L_mag.astype(np.float64),
                r_edges.astype(np.float64)
            )
    else:
        L_dot_sum, L_mag_prod_sum, cos_angle_sum, n_pairs = \
            _python_am_distance_correlation(
                void_centers, L_x, L_y, L_z, L_mag, L_norm, r_edges, n_bins
            )

    L_dot_avg = np.zeros(n_bins)
    L_mag_prod_avg = np.zeros(n_bins)
    cos_angle_avg = np.zeros(n_bins)

    nonzero = n_pairs > 0
    L_dot_avg[nonzero] = L_dot_sum[nonzero] / n_pairs[nonzero]
    L_mag_prod_avg[nonzero] = L_mag_prod_sum[nonzero] / n_pairs[nonzero]
    cos_angle_avg[nonzero] = cos_angle_sum[nonzero] / n_pairs[nonzero]

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'L_dot': L_dot_avg,
        'L_mag_product': L_mag_prod_avg,
        'cos_angle': cos_angle_avg,
        'n_pairs': n_pairs,
        'acceleration': 'fortran' if HAS_FORTRAN else 'python',
    }

    if finder is not None and mnu is not None and redshift is not None:
        result['finder'] = finder
        result['mnu'] = mnu
        result['redshift'] = redshift

        if save_path is None:
            save_path = save_analysis_result(
                'AM_dist', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result


def _python_am_distance_correlation(
    void_centers: np.ndarray,
    L_x: np.ndarray,
    L_y: np.ndarray,
    L_z: np.ndarray,
    L_mag: np.ndarray,
    L_norm: np.ndarray,
    r_edges: np.ndarray,
    n_bins: int,
) -> tuple:
    """
    Pure Python fallback for AM-distance correlation.
    """
    n_voids = len(void_centers)

    L_dot_sum = np.zeros(n_bins)
    L_mag_prod_sum = np.zeros(n_bins)
    cos_angle_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n_voids):
        for j in range(i + 1, n_voids):
            r_ij = np.linalg.norm(void_centers[i] - void_centers[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx >= n_bins:
                continue

            L_dot = L_x[i] * L_x[j] + L_y[i] * L_y[j] + L_z[i] * L_z[j]

            cos_ij = 0.0
            if L_mag[i] > 0 and L_mag[j] > 0:
                cos_ij = (L_x[i] * L_x[j] + L_y[i] * L_y[j] + L_z[i] * L_z[j]) / (L_mag[i] * L_mag[j])

            L_dot_sum[bin_idx] += L_dot
            L_mag_prod_sum[bin_idx] += L_mag[i] * L_mag[j]
            cos_angle_sum[bin_idx] += cos_ij
            n_pairs[bin_idx] += 1

    return L_dot_sum, L_mag_prod_sum, cos_angle_sum, n_pairs