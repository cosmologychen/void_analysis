"""
VoidFinder void finder interface.

Reader and runner for VoidFinder (Hoyos & Diaz 2005) void finder.

Usage:
    # Load void catalog
    result = load_voidfinder(void_path='/path/to/void_catalog.fits', mode='maximals')

    # Run VoidFinder
    result = run_voidfinder(positions=halo_positions, output_dir='/path/to/output')
"""

import os
import sys
import numpy as np
from typing import Optional, Dict, Any, Tuple
from astropy.table import Table

from ..utils.config import get_path


def _get_vast_path() -> str:
    return str(get_path('VAST_PATH'))

def _add_vast_to_path() -> None:
    vast_path = _get_vast_path()
    if vast_path not in sys.path:
        sys.path.insert(0, vast_path)

_add_vast_to_path()

FINDER_NAME = 'VoidFinder'
FINDER_VERSION = '1.0'


def read_voidfinder_fits(file_path: str) -> Tuple[Table, Table, Dict[str, Any]]:
    """Read VoidFinder output FITS file."""
    from astropy.io import fits
    hdul = fits.open(file_path)
    header_info = {}
    for key in hdul['PRIMARY'].header:
        if not key.startswith('NAXIS') and not key.startswith('EXT'):
            header_info[key] = hdul['PRIMARY'].header[key]
    maximals = Table(hdul['MAXIMALS'].data)
    holes = Table(hdul['HOLES'].data)
    hdul.close()
    return maximals, holes, header_info


def load_voidfinder(void_path: str, mode: str = 'maximals') -> Dict[str, Any]:
    """Load VoidFinder result from FITS file.
    
    Parameters:
        void_path: Path to FITS file or directory containing VoidFinder output
        mode: 'maximals' or 'holes'
    """
    if os.path.isdir(void_path):
        fits_files = [f for f in os.listdir(void_path) if f.endswith('.fits')]
        if fits_files:
            void_path = os.path.join(void_path, fits_files[0])
        else:
            raise FileNotFoundError(f"No FITS files found in directory: {void_path}")
    
    if not os.path.exists(void_path):
        raise FileNotFoundError(f"VoidFinder catalog not found: {void_path}")
    maximals, holes, header_info = read_voidfinder_fits(void_path)
    if mode == 'maximals':
        data = maximals
    elif mode == 'holes':
        data = holes
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'maximals' or 'holes'")
    return {'finder': FINDER_NAME, 'data': data, 'header': header_info, 'path': void_path, 'mode': mode}


def run_voidfinder(positions: np.ndarray, 
                   output_dir: str, 
                   box_size: float = 512.0,
                   survey_name: str = 'void_catalog',
                   hole_grid_edge_length: float = 2.0,
                   min_maximal_radius: float = 8.0,
                   num_cpus: int = 1,
                   verbose: int = 1,
                   mnu: float = 0.0,
                   redshift: float = 0.0,
                   **kwargs) -> Dict[str, Any]:
    """
    Run VoidFinder void finder using VAST implementation.
    
    Parameters:
        positions: (N, 3) array of halo/galaxy positions
        output_dir: Directory for output files (if path ends with .fits, will use parent dir)
        box_size: Size of the simulation box (for periodic boundary)
        survey_name: Name prefix for output files
        hole_grid_edge_length: Size of grid cells for hole search
        min_maximal_radius: Minimum radius for maximal spheres
        density_threshold: Density threshold for void identification
        remove_edge_holes: Whether to remove voids at the edge of the box
        periodic: Whether to use periodic boundary conditions
        num_cpus: Number of CPUs to use
        verbose: Verbosity level
        mnu: Neutrino mass (for output filename)
        redshift: Redshift (for output filename)
        **kwargs: Additional arguments passed to find_voids
        
    Returns:
        Dictionary with status and output paths
    """
    if output_dir.endswith('.fits') or output_dir.endswith('.txt'):
        output_dir = os.path.dirname(output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        from vast.voidfinder import find_voids, wall_field_separation
    except ImportError:
        return {
            'status': 'error',
            'message': 'VAST package not installed. Install with: pip install vast-voidfinder'
        }
    
    coords_xyz = positions.astype(np.float64)
    
    xyz_limits = np.array([
        [0.0, 0.0, 0.0],
        [box_size, box_size, box_size]
    ])
    
    print("Separating wall and field galaxies...")
    wall_coords, field_coords = wall_field_separation(
        coords_xyz,
        survey_name=survey_name,
        out_directory=output_dir
    )
    
    print(f"Running VoidFinder on {len(wall_coords)} wall galaxies...")
    find_voids(
        wall_coords,
        survey_name,
        output_dir,
        mask_type='periodic',
        xyz_limits=xyz_limits,
        hole_grid_edge_length=hole_grid_edge_length,
        min_maximal_radius=min_maximal_radius,
        num_cpus=num_cpus,
        verbose=verbose,
        **kwargs
    )
    
    vast_output_path = os.path.join(output_dir, f'{survey_name}_VoidFinder_Output.fits')
    
    from ..utils.path_builder import format_mnu, format_redshift
    mnu_str = format_mnu(mnu)
    z_str = format_redshift(redshift)
    void_catalog_path = os.path.join(output_dir, f'void_catalog_VoidFinder_{mnu_str}_{z_str}.fits')
    
    if os.path.exists(vast_output_path) and vast_output_path != void_catalog_path:
        import shutil
        shutil.move(vast_output_path, void_catalog_path)
        print(f"Renamed output to: {void_catalog_path}")
    
    maximal_path = os.path.join(output_dir, f'{survey_name}maximal.txt')
    holes_path = os.path.join(output_dir, f'{survey_name}holes.txt')
    
    return {
        'status': 'success',
        'output_dir': output_dir,
        'void_catalog_path': void_catalog_path,
        'maximal_path': maximal_path,
        'holes_path': holes_path,
        'n_wall_galaxies': len(wall_coords),
        'n_field_galaxies': len(field_coords) if field_coords is not None else 0
    }


__all__ = ['FINDER_NAME', 'FINDER_VERSION', 'read_voidfinder_fits', 'load_voidfinder', 'run_voidfinder']
