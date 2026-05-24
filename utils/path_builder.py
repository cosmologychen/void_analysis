"""
Path builder for void analysis results.
Constructs paths based on finder, mnu, redshift, and analysis type.

Directory structure:
    {BASE_DIR}/
    ├── VoidCatalog/                    # Original void catalogs
    │   └── {finder}/
    │       └── {mnu}_{z}/
    │           └── void_catalog.fits
    └── analysis/                       # Analysis results
        ├── structured/                # Structured void data
        │   └── {finder}/
        │       └── {mnu}_{z}/
        ├── contour/
        ├── size_function/
        ├── halo_stats/
        ├── angular_momentum/
        ├── am_distance/
        ├── void_halo_xi/
        └── plots/

    {DATA_DIR}/
    └── density/
        ├── cic/
        │   └── {mnu}_{z}/
        │       └── density_cic_{...}.bin
        └── Voronoi/
            └── {mnu}_{z}/
                └── density_Voronoi_{...}.bin

Paths can be configured via:
    - Environment variables (VoidAnalysis_BASE_DIR, VoidAnalysis_DATA_DIR, etc.)
    - init_config() function
    - Default values (auto-detected from project structure)
"""

import os
from typing import Optional
from .config import get_path


def _get_base_dir() -> str:
    return str(get_path('BASE_DIR'))

def _get_data_dir() -> str:
    return str(get_path('DATA_DIR'))


def _get_catalog_dir() -> str:
    return os.path.join(_get_base_dir(), 'VoidCatalog')

def _get_analysis_dir() -> str:
    return os.path.join(_get_base_dir(), 'analysis')

def _get_plot_dir() -> str:
    return os.path.join(_get_analysis_dir(), 'plots')

def _get_density_cic_dir() -> str:
    return os.path.join(_get_data_dir(), 'density', 'cic')

def _get_density_voronoi_dir() -> str:
    return os.path.join(_get_data_dir(), 'density', 'Voronoi')


BASE_DIR = _get_base_dir()
CATALOG_DIR = _get_catalog_dir()
ANALYSIS_DIR = _get_analysis_dir()
PLOT_DIR = _get_plot_dir()
DENSITY_BASE_DIR = _get_data_dir()
DENSITY_CIC_DIR = _get_density_cic_dir()
DENSITY_VORONOI_DIR = _get_density_voronoi_dir()

ANALYSIS_TYPES = [
    'VDP',
    'VSF',
    'VHCF',
    'AM_w',
    'AM_uw',
    'AM_dist',
    'AM_mag_dist',
    'VHCF_xi',
    'VV_xi',
    'HH_xi',
    'significance',
]

FINDERS = ['VoidFinder', 'vsquared', 'VIDE', 'DTVoid']


def format_mnu(mnu: float) -> str:
    """Format mnu value to 5 decimal places."""
    return f"mnv{mnu:.5f}"


def format_redshift(z: float) -> str:
    """Format redshift value to 3 decimal places."""
    return f"{z:.3f}"


def _build_finder_path(finder: str, mnu: float, redshift: float) -> str:
    """Build {finder}/{mnu}_{z} path component."""
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)
    return os.path.join(finder, f"{mnu_str}_{z_str}")


def _build_mnu_z_path(mnu: float, redshift: float) -> str:
    """Build {mnu}_{z} path component."""
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)
    return f"{mnu_str}_{z_str}"


def build_void_catalog_path(finder: str, mnu: float, redshift: float,
                           base_dir: Optional[str] = None) -> str:
    """
    Build path for void catalog.

    Parameters:
        finder: Finder name ('VoidFinder', 'vsquared', 'VIDE')
        mnu: Neutrino mass in eV
        redshift: Redshift value
        base_dir: Base directory (defaults to CATALOG_DIR)

    Returns:
        str: Path like "VoidCatalog/VoidFinder/mnv0.06000_0.500/void_catalog_*.fits"
    """
    if base_dir is None:
        base_dir = _get_catalog_dir()

    finder_path = _build_finder_path(finder, mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    ext = ".txt" if finder == 'DTVoid' else ".fits"
    filename = f"void_catalog_{finder}_{mnu_str}_{z_str}{ext}"
    return os.path.join(base_dir, finder_path, filename)


def build_density_path(mnu: float, redshift: float,
                      density_type: str = 'cic',
                      base_dir: Optional[str] = None) -> str:
    """
    Build path for density field file.

    Parameters:
        mnu: Neutrino mass in eV
        redshift: Redshift value
        density_type: 'cic' or 'Voronoi'
        base_dir: Base directory (defaults to DENSITY_CIC_DIR or DENSITY_VORONOI_DIR)

    Returns:
        str: Path like "DATA/density/cic/mnv0.06000_0.500/density_cic_mnv0.06000_0.500.bin"
    """
    if base_dir is None:
        if density_type.lower() == 'cic':
            base_dir = _get_density_cic_dir()
        else:
            base_dir = _get_density_voronoi_dir()

    mnu_z_path = _build_mnu_z_path(mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    filename = f"density_{density_type.lower()}_{mnu_str}_{z_str}.bin"
    return os.path.join(base_dir, mnu_z_path, filename)


def build_analysis_path(analysis_type: str, finder: str, mnu: float,
                        redshift: float, base_dir: Optional[str] = None,
                        param_suffix: Optional[str] = None) -> str:
    """
    Build full path for analysis results.

    Parameters:
        analysis_type: Type of analysis
            ('contour', 'size_func', 'halo_stats', 'ang_mom_w', 'ang_mom_uw', 'am_dist', 'am_mag_dist', 'xi_vh')
        finder: Finder name
        mnu: Neutrino mass in eV
        redshift: Redshift value
        base_dir: Base directory (defaults to ANALYSIS_DIR)
        param_suffix: Optional suffix with parameters (e.g., 'R20_n20')

    Returns:
        str: Full path like "analysis/contour/VoidFinder/mnv0.06000_0.500/contour_*.npz"
    """
    if analysis_type not in ANALYSIS_TYPES:
        raise ValueError(f"Unknown analysis type: {analysis_type}. Must be one of {ANALYSIS_TYPES}")

    if base_dir is None:
        base_dir = _get_analysis_dir()

    finder_path = _build_finder_path(finder, mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    if param_suffix:
        filename = f"{analysis_type}_{param_suffix}_{finder}_{mnu_str}_{z_str}.npz"
    else:
        filename = f"{analysis_type}_{finder}_{mnu_str}_{z_str}.npz"

    return os.path.join(base_dir, analysis_type, finder_path, filename)


def build_structured_path(finder: str, mnu: float, redshift: float,
                          base_dir: Optional[str] = None) -> str:
    """
    Build path for structured void catalog.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory (defaults to ANALYSIS_DIR)

    Returns:
        str: Path like "analysis/structured/VoidFinder/mnv0.06000_0.500/void_structured_*.h5"
    """
    if base_dir is None:
        base_dir = _get_analysis_dir()

    finder_path = _build_finder_path(finder, mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    filename = f"void_structured_{finder}_{mnu_str}_{z_str}.h5"
    return os.path.join(base_dir, 'structured', finder_path, filename)


def build_mini_path(finder: str, mnu: float, redshift: float,
                   base_dir: Optional[str] = None) -> str:
    """
    Build path for mini void catalog (halo ids only).

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory (defaults to ANALYSIS_DIR)

    Returns:
        str: Path like "analysis/structured/VoidFinder/mnv0.06000_0.500/void_mini_*.h5"
    """
    if base_dir is None:
        base_dir = _get_analysis_dir()

    finder_path = _build_finder_path(finder, mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    filename = f"void_mini_{finder}_{mnu_str}_{z_str}.h5"
    return os.path.join(base_dir, 'structured', finder_path, filename)


def get_analysis_subdirs() -> dict:
    """
    Get mapping of analysis types to their subdirectory names.

    Returns:
        dict: Mapping of analysis_type -> subdirectory_name
    """
    return {
        'VDP': 'VDP',
        'VSF': 'VSF',
        'VHCF': 'VHCF',
        'AM_w': 'AM',
        'AM_uw': 'AM',
        'AM_dist': 'AM_distance',
        'AM_mag_dist': 'AM_distance',
        'VHCF_xi': 'VHCF_xi',
        'VV_xi': 'VV_xi',
        'HH_xi': 'HH_xi',
        'significance': 'significance',
    }


def build_plot_path(analysis_type: str, finder: str, mnu: float,
                   redshift: float, plot_suffix: Optional[str] = None,
                   plot_dir: Optional[str] = None) -> str:
    """
    Build path for plot file.

    Parameters:
        analysis_type: Type of analysis
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        plot_suffix: Optional suffix for plot filename
        plot_dir: Plot directory (defaults to PLOT_DIR)

    Returns:
        str: Full path for plot file like "analysis/plots/VoidFinder/mnv0.06000_0.500/contour_*.png"
    """
    if plot_dir is None:
        plot_dir = _get_plot_dir()

    finder_path = _build_finder_path(finder, mnu, redshift)
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)

    if plot_suffix:
        filename = f"{analysis_type}_{plot_suffix}_{finder}_{mnu_str}_{z_str}.png"
    else:
        filename = f"{analysis_type}_{finder}_{mnu_str}_{z_str}.png"

    base_path = os.path.join(plot_dir, finder_path)

    return os.path.join(base_path, filename)


def ensure_dir_exists(path: str) -> None:
    """Create directory if it doesn't exist."""
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
