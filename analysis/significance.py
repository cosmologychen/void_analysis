"""
Significance testing for void analysis statistics.
Generates random void samples to test significance of observed statistics.
"""

import numpy as np
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result


def run_significance_test(
    void_catalog: Any,
    halo_catalog_or_props: Any,
    test_type: str = 'position',
    statistic: str = 'L_mag',
    n_random: int = 100,
    am_data: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run significance test by comparing observed statistic to random samples.

    For 'position' test: shuffle void positions randomly
    For 'angular_momentum' test: shuffle angular momentum values randomly

    Parameters:
        void_catalog: Void catalog
        halo_catalog_or_props: Halo catalog or halo properties dict
        test_type: 'position' or 'angular_momentum'
        statistic: Statistic to test ('L_mag', 'mean_r', 'n_halos', etc.)
        n_random: Number of random samples
        am_data: Angular momentum data (required for angular_momentum test)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory

    Returns:
        dict: {
            'finder': finder name,
            'mnu': neutrino mass,
            'redshift': redshift,
            'test_type': 'position' or 'angular_momentum',
            'statistic': tested statistic,
            'observed': observed value,
            'random_mean': mean of random samples,
            'random_std': std of random samples,
            'significance': (observed - random_mean) / random_std,
            'p_value': p-value,
            'saved_path': save path,
        }
    """
    if hasattr(void_catalog, 'data'):
        void_data = void_catalog['data']
    else:
        void_data = void_catalog

    if hasattr(void_data, 'columns'):
        void_centers = np.column_stack([void_data['x'].data, void_data['y'].data, void_data['z'].data])
        void_radii = void_data['radius'].data if 'radius' in void_data.colnames else void_data['R'].data
    else:
        void_centers = np.column_stack([void_data['x'], void_data['y'], void_data['z']])
        void_radii = void_data.get('radius', void_data.get('R'))

    n_voids = len(void_centers)

    observed_value = _compute_statistic(statistic, void_centers, void_radii,
                                       halo_catalog_or_props, am_data)

    random_values = np.zeros(n_random)

    if test_type == 'position':
        box_size = 512.0

        for i in range(n_random):
            random_centers = np.random.uniform(0, box_size, size=(n_voids, 3))

            random_values[i] = _compute_statistic(
                statistic, random_centers, void_radii,
                halo_catalog_or_props, am_data
            )

    elif test_type == 'angular_momentum':
        if am_data is None:
            raise ValueError("am_data required for angular_momentum test")

        L_x_orig = am_data['L_x'].copy()
        L_y_orig = am_data['L_y'].copy()
        L_z_orig = am_data['L_z'].copy()

        for i in range(n_random):
            perm = np.random.permutation(n_voids)

            shuffled_am = {
                'L_x': L_x_orig[perm],
                'L_y': L_y_orig[perm],
                'L_z': L_z_orig[perm],
                'L_mag': am_data['L_mag'][perm],
            }

            random_values[i] = _compute_statistic(
                statistic, void_centers, void_radii,
                halo_catalog_or_props, shuffled_am
            )

    else:
        raise ValueError(f"Unknown test_type: {test_type}")

    random_mean = np.mean(random_values)
    random_std = np.std(random_values)

    if random_std > 0:
        significance = (observed_value - random_mean) / random_std
    else:
        significance = 0.0

    p_value = 2 * (1 - np.stats.norm.cdf(abs(significance)))

    result = {
        'test_type': test_type,
        'statistic': statistic,
        'observed': observed_value,
        'random_mean': random_mean,
        'random_std': random_std,
        'significance': significance,
        'p_value': p_value,
        'n_random': n_random,
    }

    if finder is not None and mnu is not None and redshift is not None:
        result['finder'] = finder
        result['mnu'] = mnu
        result['redshift'] = redshift

        if save_path is None:
            save_path = save_analysis_result(
                'significance', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result


def _compute_statistic(statistic: str,
                      void_centers: np.ndarray,
                      void_radii: np.ndarray,
                      halo_catalog_or_props: Any,
                      am_data: Optional[Dict[str, Any]]) -> float:
    """
    Compute a specific statistic.

    Parameters:
        statistic: Statistic name
        void_centers: Void center positions
        void_radii: Void radii
        halo_catalog_or_props: Halo data
        am_data: Angular momentum data

    Returns:
        float: Computed statistic value
    """
    if statistic == 'mean_r':
        return np.mean(void_radii)

    elif statistic == 'L_mag':
        if am_data is None:
            return 0.0
        L_mag = am_data.get('L_mag', np.zeros(len(void_centers)))
        return np.mean(L_mag)

    elif statistic == 'L_mag_std':
        if am_data is None:
            return 0.0
        L_mag = am_data.get('L_mag', np.zeros(len(void_centers)))
        return np.std(L_mag)

    elif statistic == 'n_voids':
        return float(len(void_centers))

    elif statistic == 'total_volume':
        volumes = (4/3) * np.pi * void_radii**3
        return np.sum(volumes)

    else:
        return 0.0
