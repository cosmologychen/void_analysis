"""
vsquared (VAST V^2) void finder interface.

Reader and runner for VAST/V^2 (vsquared) void finder.
Supports Voronoi tessellation density field generation.

Usage:
    # Load void catalog
    result = load_vsquared(void_path='/path/to/void_catalog.fits')

    # Run vsquared finder
    result = run_vsquared(
        positions=halo_positions,
        output_dir='/path/to/output',
        box_size=512.0,
    )

    # Convert Voronoi to grid density
    density_field = convert_voronoi_to_grid(
        tessellation_path='/path/to/tessellation.pkl',
        positions=halo_positions,
        mnu=0.06,
        redshift=0.5,
    )
"""

import os
import sys
import numpy as np
from typing import Optional, Dict, Any, Tuple
from astropy.table import Table

from ..utils.path_builder import build_void_catalog_path
from ..utils.config import get_path
from ..utils.structure import structure_voids


def _get_vast_path() -> str:
    return str(get_path('VAST_PATH'))

def _add_vast_to_path() -> None:
    vast_path = _get_vast_path()
    if vast_path not in sys.path:
        sys.path.insert(0, vast_path)

_add_vast_to_path()

FINDER_NAME = 'vsquared'
FINDER_VERSION = '2.0'


def load_vsquared(void_path: str) -> Dict[str, Any]:
    """
    Load vsquared void catalog from FITS file.

    Parameters:
        void_path: Path to vsquared output FITS file or directory

    Returns:
        dict: {
            'finder': 'vsquared',
            'data': astropy Table with void properties,
            'header': header info,
            'path': file path,
        }
    """
    if os.path.isdir(void_path):
        fits_files = [f for f in os.listdir(void_path) if f.endswith('.fits')]
        if fits_files:
            void_path = os.path.join(void_path, fits_files[0])
        else:
            raise FileNotFoundError(f"No FITS files found in directory: {void_path}")
    
    if not os.path.exists(void_path):
        raise FileNotFoundError(f"vsquared catalog not found: {void_path}")

    from astropy.io import fits

    hdul = fits.open(void_path)
    voids = Table(hdul['VOIDS'].data)
    header_info = dict(hdul['PRIMARY'].header)
    hdul.close()

    return {
        'finder': FINDER_NAME,
        'data': voids,
        'header': header_info,
        'path': void_path,
    }


def load_vsquared_tessellation(
    tessellation_path: str,
) -> Dict[str, Any]:
    """
    Load vsquared Voronoi tessellation data.

    Parameters:
        tessellation_path: Path to tessellation pickle file

    Returns:
        dict: Tessellation data with volumes and coordinates
    """
    import pickle

    if not os.path.exists(tessellation_path):
        raise FileNotFoundError(f"Tessellation file not found: {tessellation_path}")

    with open(tessellation_path, 'rb') as f:
        tess = pickle.load(f)

    return {
        'volumes': tess.volumes,
        'gal_coords': tess.gal_coords,
        'path': tessellation_path,
    }


def run_vsquared(
    halo_catalog: Dict[str, Any],
    output_dir: Optional[str] = None,
    box_size: float = 512.0,
    survey_name: str = 'void_catalog',
    min_particle: int = 100,
    num_cpus: int = 8,
    verbose: int = 1,
    mnu: float = 0.0,
    redshift: float = 0.0,
    H0: float = 100.0,
    Omega_m: float = 0.3,
    method: int = 1,
    minsig: float = 2.0,
    zone_linking_cut: float = 0.2,
    central_density_cut: Optional[float] = None,
    apply_mgs_cut: bool = False,
    apply_median_radius_cut: bool = False,
    **kwargs
) -> Dict[str, Any]:
    """
    Run vsquared void finder using VAST implementation.

    Parameters:
        halo_catalog: Full halo catalog dict from load_halo_catalog()
        output_dir: Output directory. If None, auto-generates ~/tmp/vsquared/
            (if path ends with .fits, will use parent dir)
        box_size: Box size in Mpc/h
        survey_name: Name prefix for output files
        min_particle: Minimum particles per void
        num_cpus: Number of processors
        verbose: Verbosity level
        mnu: Neutrino mass (for output filename)
        redshift: Redshift (for output filename)
        H0: Hubble parameter in km/s/Mpc (default 100)
        Omega_m: Matter density parameter (default 0.3)
        method: Void pruning method (0=VIDE, 1=ZOBOV, 2=ZOBOV2, 4=REVOLVER)
        minsig: Minimum significance threshold (method=2 only)
        zone_linking_cut: Density cut for zone linking (method=0 only, 0-1)
        central_density_cut: Central density cut (0-1), None to disable
        apply_mgs_cut: Cut voids smaller than mean galaxy separation
        apply_median_radius_cut: Keep only top 50% largest voids

    Returns:
        dict: {
            'status': 'success' or 'error',
            'output_dir': path to output directory,
            'void_path': path to void catalog,
            'message': status message,
        }
    """
    positions = halo_catalog['positions']

    if output_dir is None:
        output_dir = os.path.expanduser('~/tmp/vsquared/')

    if output_dir.endswith('.fits') or output_dir.endswith('.txt'):
        output_dir = os.path.dirname(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    try:
        from vast.vsquared.zobov import Zobov
    except ImportError:
        return {
            'status': 'error',
            'message': 'VAST package not installed. Install with: pip install vast-voidfinder'
        }

    particle_file = os.path.join(output_dir, f'{survey_name}_particles.dat')
    np.savetxt(particle_file, positions, fmt='%.6f', header='x y z', comments='# ')

    config_file = _create_vsquared_config(
        output_dir, survey_name, particle_file, box_size,
        min_particle=min_particle, H0=H0, Omega_m=Omega_m
    )

    # Zobov 需要 intermediate 目录存放中间结果
    intermediate_dir = os.path.join(output_dir, 'intermediate')
    os.makedirs(intermediate_dir, exist_ok=True)

    print(f"Running vsquared on {len(positions)} particles...")
    try:
        zobov = Zobov(
            config_file,
            save_intermediate=False,
            visualize=False,
            periodic=True,
            num_cpus=num_cpus,
            xyz=True,
            verbose=verbose
        )
        zobov.sortVoids(
            method=method,
            minsig=minsig,
            zone_linking_cut=zone_linking_cut,
            central_density_cut=central_density_cut,
            apply_mgs_cut=apply_mgs_cut,
            apply_median_radius_cut=apply_median_radius_cut,
        )
        zobov.saveVoids()
        zobov.saveZones()

        from ..utils.path_builder import format_mnu, format_redshift
        mnu_str = format_mnu(mnu)
        z_str = format_redshift(redshift)
        void_path = os.path.join(output_dir, f'void_catalog_vsquared_{mnu_str}_{z_str}.fits')

        # Zobov 输出文件名取决于 method: {survey_name}_V2_{method_name}_Output.fits
        _method_names = {0: 'VIDE', 1: 'ZOBOV', 2: 'ZOBOV', 4: 'REVOLVER'}
        _method_name = _method_names.get(method, 'ZOBOV')
        vast_void_path = os.path.join(output_dir, f'{survey_name}_V2_{_method_name}_Output.fits')
        if os.path.exists(vast_void_path) and vast_void_path != void_path:
            import shutil
            shutil.move(vast_void_path, void_path)
            print(f"Renamed output to: {void_path}")

        zones_path = os.path.join(output_dir, f'{survey_name}_zones.pkl')

        structure_voids(finder='vsquared', mnu=mnu, redshift=redshift, void_path=void_path, halo_catalog=halo_catalog, box_size=box_size)

        return {
            'status': 'success',
            'output_dir': output_dir,
            'void_catalog_path': void_path,
            'zones_path': zones_path,
            'config_file': config_file,
            'n_particles': len(positions)
        }
    except Exception as e:
        return {
            'status': 'error',
            'message': f'vsquared failed: {str(e)}',
            'output_dir': output_dir
        }


def _create_vsquared_config(output_dir: str, survey_name: str,
                            particle_file: str, box_size: float,
                            min_particle: int = 100,
                            H0: float = 100.0,
                            Omega_m: float = 0.3) -> str:
    """Create vsquared configuration file in Zobov INI format."""
    config_file = os.path.join(output_dir, f'{survey_name}_config.ini')
    buffer_size = box_size * 0.02
    content = f"""[Paths]
Input Catalog    = {particle_file}
Survey Name      = {survey_name}
Output Directory = {output_dir}

[Cosmology]
H_0     = {H0}
Omega_m = {Omega_m}

[Settings]
redshift_min  = 0.0
redshift_max  = 0.1
rabsmag_min   = None
radius_min    = 10.0
nside         = 16
redshift_step = 5e-5
x_min         = 0.0
y_min         = 0.0
z_min         = 0.0
x_max         = {box_size}
y_max         = {box_size}
z_max         = {box_size}
buffer        = {buffer_size}

[Galaxy Column Names]
x = x
y = y
z = z
ra = ra
dec = dec
redshift = z
rabsmag = rabsmag
ID = None
weight = weight
"""
    with open(config_file, 'w') as f:
        f.write(content)
    return config_file


def convert_voronoi_to_grid(
    tessellation_path: str,
    particle_positions: np.ndarray,
    mnu: float,
    redshift: float,
    grid_size: int = 256,
    box_size: float = 512.0,
) -> Tuple[np.ndarray, float, int]:
    """
    Convert VAST vsquared Voronoi tessellation to grid density field and save.

    Parameters:
        tessellation_path: Path to VAST tessellation pickle file (.pkl)
        particle_positions: Particle positions (N, 3) used to build tessellation
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h

    Returns:
        tuple: (density_field, cell_size, grid_size)
    """
    from .density_field import convert_vast_voronoi_to_grid

    return convert_vast_voronoi_to_grid(
        tessellation_path=tessellation_path,
        particle_positions=particle_positions,
        mnu=mnu,
        redshift=redshift,
        grid_size=grid_size,
        box_size=box_size,
    )


def convert_zones_to_grid(
    zones_path: str,
    mnu: float,
    redshift: float,
    grid_size: int = 256,
    box_size: float = 512.0,
) -> Tuple[np.ndarray, float, int]:
    """
    Convert VAST vsquared zone-based density to grid density field and save.

    In VAST V^2, zones are groups of Voronoi cells.

    Parameters:
        zones_path: Path to VAST zones pickle file (.pkl)
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h

    Returns:
        tuple: (density_field, cell_size, grid_size)
    """
    from .density_field import convert_vast_zones_to_grid

    return convert_vast_zones_to_grid(
        zones_path=zones_path,
        mnu=mnu,
        redshift=redshift,
        grid_size=grid_size,
        box_size=box_size,
    )


__all__ = [
    'FINDER_NAME',
    'FINDER_VERSION',
    'load_vsquared',
    'load_vsquared_tessellation',
    'run_vsquared',
    'convert_voronoi_to_grid',
    'convert_zones_to_grid',
]
