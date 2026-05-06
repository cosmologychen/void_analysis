"""
Void Size Function (VSF) computation.
Computes the number density of voids as a function of radius.

Abbreviation: VSF (Void Size Function)
Full name: void_size_function
"""

import numpy as np
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result


def void_size_function(
    void_catalog: Any,
    radius_key: str = 'radius',
    volume: Optional[float] = None,
    r_edges: Optional[np.ndarray] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute void size function: n(R) dR = number of voids per unit volume per radius interval.

    Parameters:
        void_catalog: Void catalog
        radius_key: Column name for void radius
        volume: Survey volume in (Mpc/h)^3, if None uses header info
        r_edges: Radius bin edges, default np.arange(10, 101, 5)
        save: Whether to save results to file (default: True)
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
            'r_edges': radius bin edges,
            'r_centers': radius bin centers,
            'n_R': size function values (dN/(dR*V)),
            'dN': number of voids in each bin,
            'saved_path': save path,
        }
    """
    if r_edges is None:
        r_edges = np.arange(10, 101, 5)

    if hasattr(void_catalog, 'data'):
        void_data = void_catalog['data']
    elif hasattr(void_catalog, 'columns'):
        void_data = void_catalog
    else:
        void_data = void_catalog

    # 从结构化数据中读取 finder, mnu, redshift（如果未提供）
    if finder is None:
        finder = void_data.get('finder')
    if mnu is None:
        mnu = void_data.get('mnu')
    if redshift is None:
        redshift = void_data.get('redshift')

    # 直接从 void_data 中读取 radius
    if radius_key in void_data:
        radii = void_data[radius_key]
    elif 'radius' in void_data:
        radii = void_data['radius']
    elif 'R' in void_data:
        radii = void_data['R']
    else:
        raise ValueError(f"Cannot find radius data with key '{radius_key}' in void catalog")

    counts, _ = np.histogram(radii, bins=r_edges)

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])

    bin_width = np.diff(r_edges)

    if volume is None:
        if hasattr(void_catalog, 'header') and void_catalog.get('header'):
            volume = void_catalog['header'].get('VOLUME', None)

        if volume is None:
            raise ValueError("Volume not provided and could not be extracted from header")

    n_R = counts / (volume * bin_width)

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'n_R': n_R,
        'dN': counts,
        'volume': volume,
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            save_path = save_analysis_result(
                'VSF', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result
