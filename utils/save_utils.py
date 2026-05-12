"""
Save utilities for void analysis results.
Handles saving data with proper metadata and path conventions.
"""

import os
import numpy as np
from typing import Optional, Dict, Any

from .path_builder import (
    build_analysis_path,
    build_void_catalog_path,
    ensure_dir_exists,
    ANALYSIS_TYPES
)


def load_analysis_result(save_path: str) -> Dict[str, Any]:
    """
    Load analysis result from npz file into a plain dict.

    Parameters:
        save_path: Path to npz file

    Returns:
        dict: Loaded analysis result
    """
    loaded = np.load(save_path, allow_pickle=True)
    result = {}

    for key in loaded.files:
        value = loaded[key]
        if isinstance(value, np.ndarray) and value.shape == ():
            result[key] = value.item()
        else:
            result[key] = value

    result['saved_path'] = save_path
    return result


def save_analysis_result(analysis_type: str, finder: str, mnu: float,
                        redshift: float, data: Dict[str, Any],
                        base_dir: Optional[str] = None,
                        custom_path: Optional[str] = None) -> str:
    """
    Save analysis result with proper naming convention.

    Parameters:
        analysis_type: Type of analysis (supports abbreviations and full names)
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        data: Dictionary containing analysis results
        base_dir: Base directory
        custom_path: Custom path (overrides automatic path generation)

    Returns:
        str: Path where data was saved
    """
    analysis_type = normalize_analysis_type(analysis_type)

    if custom_path is not None:
        save_path = custom_path
    else:
        save_path = build_analysis_path(analysis_type, finder, mnu, redshift, base_dir)

    ensure_dir_exists(save_path)

    save_data = {
        'finder': finder,
        'mnu': mnu,
        'redshift': redshift,
    }

    for key, value in data.items():
        if isinstance(value, np.ndarray):
            save_data[key] = value
        elif isinstance(value, (list, tuple)):
            if len(value) > 0 and isinstance(value[0], np.ndarray):
                save_data[key] = np.array(value, dtype=object)
            else:
                save_data[key] = np.array(value)
        else:
            save_data[key] = value

    np.savez(save_path, **save_data)

    return save_path


def save_void_catalog(finder: str, mnu: float, redshift: float,
                     data: Any, base_dir: Optional[str] = None,
                     custom_path: Optional[str] = None) -> str:
    """
    Save void catalog.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        data: Void catalog data (astropy Table or dict)
        base_dir: Base directory
        custom_path: Custom path

    Returns:
        str: Path where catalog was saved
    """
    if custom_path is not None:
        save_path = custom_path
    else:
        save_path = build_void_catalog_path(finder, mnu, redshift, base_dir)

    ensure_dir_exists(save_path)

    if hasattr(data, 'write'):
        data.write(save_path, overwrite=True)
    else:
        np.savez_compressed(save_path, **data)

    return save_path


def append_metadata(save_path: str, metadata: Dict[str, Any]) -> None:
    """
    Append metadata to an existing npz file by re-saving.

    Parameters:
        save_path: Path to existing file
        metadata: Metadata to append
    """
    if os.path.exists(save_path):
        existing = np.load(save_path, allow_pickle=True)
        combined = {**{k: existing[k] for k in existing.files}, **metadata}
        np.savez_compressed(save_path, **combined)
    else:
        raise FileNotFoundError(f"File not found: {save_path}")


def append_to_structured(
    finder: str,
    mnu: float,
    redshift: float,
    analysis_type: str,
    data: Dict[str, Any],
    base_dir: Optional[str] = None,
) -> str:
    """
    Append analysis result to structured void catalog.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        analysis_type: Type of analysis (e.g., 'VDP', 'AM', 'VHCF')
        data: Analysis result dictionary
        base_dir: Base directory

    Returns:
        str: Path to updated structured file
    """
    from .path_builder import build_structured_path

    structured_path = build_structured_path(finder, mnu, redshift, base_dir)

    if not os.path.exists(structured_path):
        raise FileNotFoundError(f"Structured catalog not found: {structured_path}")

    existing = np.load(structured_path, allow_pickle=True)

    combined = {k: existing[k] for k in existing.files}

    prefix = f"{analysis_type}_"
    for key, value in data.items():
        if key in ('finder', 'mnu', 'redshift', 'halo_catalog_path', 'void_path'):
            continue
        new_key = f"{prefix}{key}"
        if isinstance(value, np.ndarray):
            combined[new_key] = value
        elif isinstance(value, (list, tuple)):
            if len(value) > 0 and isinstance(value[0], np.ndarray):
                combined[new_key] = np.array(value, dtype=object)
            else:
                combined[new_key] = np.array(value)
        else:
            combined[new_key] = value

    np.savez_compressed(structured_path, **combined)

    return structured_path


ANALYSIS_TYPE_ALIASES = {
    'VDP': ['VDP', 'void_density_profile', 'contour'],
    'VSF': ['VSF', 'void_size_function', 'size_function'],
    'VHCF': ['VHCF', 'void_halo_cross_correlation', 'halo_stats'],
    'AM': ['AM', 'angular_momentum', 'ang_mom'],
    'AM_w': ['AM_w', 'angular_momentum_weighted', 'ang_mom_w'],
    'AM_uw': ['AM_uw', 'angular_momentum_unweighted', 'ang_mom_uw'],
    'AM_dist': ['AM_dist', 'am_distance', 'am_dist'],
    'AM_mag_dist': ['AM_mag_dist', 'am_magnitude_distance', 'am_mag_dist'],
    'VHCF_xi': ['VHCF_xi', 'void_halo_xi', 'xi_vh'],
    'VV_xi': ['VV_xi', 'void_void_xi', 'xi_vv'],
    'HH_xi': ['HH_xi', 'halo_halo_xi', 'xi_hh'],
}


def normalize_analysis_type(analysis_type: str) -> str:
    """
    Normalize analysis type name to canonical form.

    Accepts both abbreviations and full names.

    Parameters:
        analysis_type: Analysis type name (abbreviation or full name)

    Returns:
        str: Canonical analysis type name
    """
    for canonical, aliases in ANALYSIS_TYPE_ALIASES.items():
        if analysis_type.lower() == canonical.lower():
            return canonical
        for alias in aliases:
            if analysis_type.lower() == alias.lower():
                return canonical

    if analysis_type in ANALYSIS_TYPES:
        return analysis_type

    raise ValueError(f"Unknown analysis type: {analysis_type}. "
                     f"Valid types: {list(ANALYSIS_TYPE_ALIASES.keys())}")
