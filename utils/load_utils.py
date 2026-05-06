"""
Load utilities for void analysis results.
Handles loading data with automatic path construction from finder/mnu/redshift.
"""

import os
import numpy as np
from typing import Optional, Dict, Any

from astropy.table import Table

from .path_builder import (
    build_analysis_path,
    build_void_catalog_path,
    ANALYSIS_TYPES,
    BASE_DIR,
)


def load_void_catalog(finder: str,
                     mnu: Optional[float] = None,
                     redshift: Optional[float] = None,
                     base_dir: Optional[str] = None,
                     path: Optional[str] = None,
                     R_min: Optional[float] = None,
                     n_min: Optional[int] = None,
                     n_voids: Optional[int] = None,
                     box_size: Optional[float] = None) -> Dict[str, Any]:
    """
    Load void catalog with optional filtering.

    Parameters:
        finder: Finder name ('VoidFinder', 'vsquared', 'VIDE')
        mnu: Neutrino mass in eV (required if path not provided)
        redshift: Redshift value (required if path not provided)
        base_dir: Base directory
        path: Direct path to file (overrides finder/mnu/redshift)
        R_min: Minimum radius filter
        n_min: Minimum number of halos filter (requires halo_stats to be loaded)
        n_voids: Select top N voids by radius (largest first)
        box_size: Box size for computing number density

    Returns:
        dict: {
            'finder': finder name,
            'mnu': neutrino mass,
            'redshift': redshift,
            'data': astropy Table or dict,
            'path': actual file path,
            'filter_info': dict with filtering applied,
        }
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Void catalog not found: {file_path}")

    if file_path.endswith('.fits') or file_path.endswith('.fit'):
        data = Table.read(file_path)
    else:
        npz_data = np.load(file_path, allow_pickle=True)
        data = {k: npz_data[k] for k in npz_data.files}

    filter_info = {
        'R_min': R_min,
        'n_min': n_min,
        'n_voids': n_voids,
        'box_size': box_size,
    }

    result = {
        'finder': finder,
        'mnu': mnu,
        'redshift': redshift,
        'data': data,
        'path': file_path,
        'filter_info': filter_info,
    }

    if R_min is not None or n_voids is not None:
        from .structure import structure_void_catalog, filter_void_catalog
        structured = structure_void_catalog(data, finder, mnu, redshift)
        result['data'] = filter_void_catalog(structured, R_min=R_min, n_voids=n_voids, box_size=box_size)
        result['filtered'] = True

    return result


def load_contour(finder: str,
                mnu: Optional[float] = None,
                redshift: Optional[float] = None,
                base_dir: Optional[str] = None,
                path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load void density profile (VDP) data.
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path('VDP', finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    return _load_npz(file_path, finder, mnu, redshift)


def load_size_function(finder: str,
                      mnu: Optional[float] = None,
                      redshift: Optional[float] = None,
                      base_dir: Optional[str] = None,
                      path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load void size function (VSF) data.
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path('VSF', finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    return _load_npz(file_path, finder, mnu, redshift)


def load_halo_statistics(finder: str,
                        mnu: Optional[float] = None,
                        redshift: Optional[float] = None,
                        base_dir: Optional[str] = None,
                        path: Optional[str] = None,
                        R_min: Optional[float] = None,
                        n_min: Optional[int] = None,
                        n_voids: Optional[int] = None,
                        box_size: Optional[float] = None) -> Dict[str, Any]:
    """
    Load void-halo cross-correlation function (VHCF) data with optional filtering.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory
        path: Direct path
        R_min: Minimum radius filter
        n_min: Minimum number of halos filter
        n_voids: Select top N voids by radius (largest first)
        box_size: Box size for computing number density
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path('VHCF', finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    data = _load_npz(file_path, finder, mnu, redshift)

    if R_min is not None or n_min is not None or n_voids is not None:
        filter_info = {
            'R_min': R_min,
            'n_min': n_min,
            'n_voids': n_voids,
            'box_size': box_size,
        }
        data['filter_info'] = filter_info
        data = _filter_halo_stats(data, R_min, n_min, n_voids, box_size)

    return data


def _filter_halo_stats(data: Dict[str, Any],
                      R_min: Optional[float],
                      n_min: Optional[int],
                      n_voids: Optional[int],
                      box_size: Optional[float]) -> Dict[str, Any]:
    """Apply filtering to halo statistics data."""
    void_ids = data.get('void_id', np.arange(len(data.get('n_halos', []))))
    n_halos = data.get('n_halos', np.zeros(len(void_ids)))

    mask = np.ones(len(void_ids), dtype=bool)

    if n_min is not None:
        mask = mask & (n_halos >= n_min)

    if R_min is not None:
        if 'radius' in data:
            radius = data['radius']
            mask = mask & (radius >= R_min)

    if n_voids is not None:
        if 'radius' in data:
            radii = data['radius']
            sorted_indices = np.argsort(radii)[::-1]
            top_indices = sorted_indices[:n_voids]
            new_mask = np.zeros(len(void_ids), dtype=bool)
            new_mask[top_indices] = True
            if R_min is not None or n_min is not None:
                mask = mask & new_mask
            else:
                mask = new_mask

            if box_size is not None:
                volume = box_size ** 3
                data['n_density'] = n_voids / volume

    indices = np.where(mask)[0]

    filtered_data = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(void_ids):
            filtered_data[key] = value[indices]
        elif key == 'halo_ids' and isinstance(value, np.ndarray):
            filtered_data[key] = value[indices]
        else:
            filtered_data[key] = value

    filtered_data['n_original'] = len(void_ids)
    filtered_data['n_filtered'] = len(indices)

    return filtered_data


def load_angular_momentum(finder: str,
                          mnu: Optional[float] = None,
                          redshift: Optional[float] = None,
                          weighted: bool = True,
                          base_dir: Optional[str] = None,
                          path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load void angular momentum (AM) data.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        weighted: True for mass-weighted, False for unweighted
        base_dir: Base directory
        path: Direct path

    Returns:
        dict: Angular momentum data with 'weighted' key indicating type
    """
    analysis_type = 'AM_w' if weighted else 'AM_uw'

    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path(analysis_type, finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    return _load_npz(file_path, finder, mnu, redshift)


def load_am_distance(finder: str,
                    mnu: Optional[float] = None,
                    redshift: Optional[float] = None,
                    base_dir: Optional[str] = None,
                    path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load angular momentum-distance correlation (AM_dist) data.
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path('AM_dist', finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    return _load_npz(file_path, finder, mnu, redshift)


def load_void_halo_xi(finder: str,
                     mnu: Optional[float] = None,
                     redshift: Optional[float] = None,
                     base_dir: Optional[str] = None,
                     path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load void-halo cross-correlation function (VHCF_xi) data.
    """
    if path is not None:
        file_path = path
    elif mnu is not None and redshift is not None:
        file_path = build_analysis_path('VHCF_xi', finder, mnu, redshift, base_dir)
    else:
        raise ValueError("Either path or (mnu and redshift) must be provided")

    return _load_npz(file_path, finder, mnu, redshift)


def _load_npz(file_path: str, finder: str, mnu: float, redshift: float) -> Dict[str, Any]:
    """
    Internal function to load npz files.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")

    data = np.load(file_path, allow_pickle=True)

    result = {
        'finder': data.get('finder', finder),
        'mnu': data.get('mnu', mnu),
        'redshift': data.get('redshift', redshift),
        'path': file_path,
    }

    for key in data.files:
        if key not in ['finder', 'mnu', 'redshift']:
            result[key] = data[key]

    return result


def list_available_results(finder: Optional[str] = None,
                          mnu: Optional[float] = None,
                          redshift: Optional[float] = None,
                          base_dir: Optional[str] = None) -> Dict[str, list]:
    """
    List available analysis results.

    Parameters:
        finder: Filter by finder
        mnu: Filter by mnu
        redshift: Filter by redshift
        base_dir: Base directory (defaults to path_builder.BASE_DIR)

    Returns:
        dict: Available results by analysis type
    """
    if base_dir is None:
        base_dir = BASE_DIR

    available = {at: [] for at in ANALYSIS_TYPES}

    search_path = base_dir
    if finder is not None:
        search_path = os.path.join(search_path, finder)

    if not os.path.exists(search_path):
        return available

    for root, dirs, files in os.walk(search_path):
        for f in files:
            if f.endswith('.npz'):
                for at in ANALYSIS_TYPES:
                    if f.startswith(at + '_'):
                        result_info = {
                            'path': os.path.join(root, f),
                            'filename': f,
                        }
                        available[at].append(result_info)

    return available
