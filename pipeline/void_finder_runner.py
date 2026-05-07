"""
Unified void finder runner.

Provides a unified interface to run void finders:
- VoidFinder (VAST)
- vsquared (VAST)
- VIDE (DIVE)
- DTVoid (DIVE C++)

Usage:
    result = run_void_finder(
        finder='VoidFinder',
        halo_catalog='path/to/halos.dat',
        output_dir='path/to/output',
        box_size=512.0,
    )
"""

import os
import tempfile
import numpy as np
from typing import Optional, Dict, Any

from ..io.vide import run_vide as run_vide_finder


def prepare_particle_file(positions: np.ndarray, velocities: np.ndarray = None) -> str:
    """
    Prepare particle file for VIDE.
    
    Parameters:
        positions: (N, 3) array of particle positions
        velocities: (N, 3) array of particle velocities (optional)
    
    Returns:
        str: Path to temporary particle file
    """
    fd, particle_file = tempfile.mkstemp(suffix='.dat', prefix='vide_particles_')
    os.close(fd)
    
    n_particles = len(positions)
    
    if velocities is None:
        velocities = np.zeros_like(positions)
    
    with open(particle_file, 'w') as f:
        f.write(f"{n_particles}\n")
        for i in range(n_particles):
            f.write(f"{positions[i, 0]:.6f} {positions[i, 1]:.6f} {positions[i, 2]:.6f} "
                    f"{velocities[i, 0]:.6f} {velocities[i, 1]:.6f} {velocities[i, 2]:.6f}\n")
    
    return particle_file


def run_void_finder(
    finder: str,
    halo_catalog: Any,
    output_dir: str,
    sample_name: Optional[str] = None,
    box_size: float = 512.0,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run void finder on halo catalog.

    Parameters:
        finder: 'VoidFinder', 'vsquared', or 'VIDE'
        halo_catalog: Either:
            - Path to halo catalog file (str)
            - Dict with 'positions' key (numpy array Nx3)
        output_dir: Output directory for void finder results
        sample_name: Name for this sample (auto-generated if None)
        box_size: Box size in Mpc/h
        **kwargs: Additional finder-specific parameters

    Returns:
        dict: {
            'status': 'success' or 'error',
            'finder': finder name,
            'output_path': path to void finder output,
            'message': status message,
        }
    """
    if finder == 'VIDE':
        return _run_vide(halo_catalog, output_dir, sample_name, box_size, **kwargs)
    elif finder == 'DTVoid':
        return _run_dtvoid(halo_catalog, output_dir, box_size, **kwargs)
    elif finder in ('VoidFinder', 'vsquared'):
        return _run_vast(finder, halo_catalog, output_dir, sample_name, box_size, **kwargs)
    else:
        raise ValueError(f"Unknown finder: {finder}. Use 'VoidFinder', 'vsquared', 'VIDE' or 'DTVoid'")


def _run_vide(
    halo_catalog: Any,
    output_dir: str,
    sample_name: Optional[str],
    box_size: float,
    **kwargs,
) -> Dict[str, Any]:
    """Run VIDE void finder."""
    if isinstance(halo_catalog, str):
        particle_file = halo_catalog
    elif isinstance(halo_catalog, dict):
        positions = halo_catalog.get('positions')
        velocities = halo_catalog.get('velocities')
        if positions is None:
            raise ValueError("halo_catalog dict must have 'positions' key")
        particle_file = prepare_particle_file(positions, velocities)
    else:
        raise TypeError("halo_catalog must be str path or dict with 'positions'")

    if sample_name is None:
        sample_name = 'vide_sample'

    result = run_vide_finder(
        halo_catalog=particle_file,
        output_dir=output_dir,
        sample_name=sample_name,
        box_size=box_size,
        **kwargs,
    )

    if result['status'] == 'success':
        result['output_path'] = result['sample_dir']
    return result


def _run_dtvoid(
    halo_catalog: Any,
    output_dir: str,
    box_size: float,
    **kwargs,
) -> Dict[str, Any]:
    """Run DTVoid void finder."""
    from ..io.dtvoid import run_dtvoid
    
    if isinstance(halo_catalog, str):
        import h5py
        with h5py.File(halo_catalog, 'r') as f:
            data = f['data'][:]
            positions = np.column_stack([data['halo_x'], data['halo_y'], data['halo_z']])
    elif isinstance(halo_catalog, dict):
        positions = halo_catalog.get('positions')
        if positions is None:
            raise ValueError("halo_catalog dict must have 'positions' key")
    else:
        positions = halo_catalog

    mnu = kwargs.get('mnu', 0.0)
    redshift = kwargs.get('redshift', 0.0)
    
    from ..utils.path_builder import build_void_catalog_path
    output_path = build_void_catalog_path('DTVoid', mnu, redshift)
    
    result = run_dtvoid(
        positions=positions,
        output_path=output_path,
        box_size=box_size,
        mnu=mnu,
        redshift=redshift,
        **kwargs
    )
    
    if result['status'] == 'success':
        result['output_path'] = result['void_catalog_path']
        result['finder'] = 'DTVoid'
        
    return result


def _run_vast(
    finder: str,
    halo_catalog: Any,
    output_dir: str,
    sample_name: Optional[str],
    box_size: float,
    **kwargs,
) -> Dict[str, Any]:
    """Run VAST void finder (VoidFinder or vsquared)."""
    try:
        from vast.voidfinder import find_voids
    except ImportError:
        return {
            'status': 'error',
            'finder': finder,
            'output_path': None,
            'message': 'VAST library not installed. Install from: https://github.com/VAST-network/VAST',
        }

    if isinstance(halo_catalog, str):
        import h5py
        with h5py.File(halo_catalog, 'r') as f:
            data = f['data'][:]
            coords = np.column_stack([data['halo_x'], data['halo_y'], data['halo_z']])
    elif isinstance(halo_catalog, dict):
        coords = halo_catalog.get('positions')
        if coords is None:
            raise ValueError("halo_catalog dict must have 'positions' key")
    else:
        coords = halo_catalog

    if sample_name is None:
        import hashlib
        sample_name = f"vast_{hashlib.md5(coords.tobytes()[:1000]).hexdigest()[:8]}"

    os.makedirs(output_dir, exist_ok=True)

    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
    z_min, z_max = coords[:, 2].min(), coords[:, 2].max()
    xyz_limits = np.array([[x_min, y_min, z_min], [x_max, y_max, z_max]])

    hole_grid_edge_length = kwargs.get('hole_grid_edge_length', 5.0)
    num_cpus = kwargs.get('num_cpus', 4)

    if finder == 'VoidFinder':
        void_outfile = os.path.join(output_dir, f'voids_{sample_name}.fits')
        try:
            find_voids(
                coords,
                xyz_limits,
                hole_grid_edge_length,
                void_outfile,
                num_cpus=num_cpus,
                verbose=True,
            )
            return {
                'status': 'success',
                'finder': finder,
                'output_path': void_outfile,
                'message': f'VoidFinder completed. Output: {void_outfile}',
            }
        except Exception as e:
            return {
                'status': 'error',
                'finder': finder,
                'output_path': None,
                'message': f'VoidFinder failed: {str(e)}',
            }
    else:
        return {
            'status': 'error',
            'finder': finder,
            'output_path': None,
            'message': 'vsquared not yet implemented in this wrapper',
        }


__all__ = ['run_void_finder', 'prepare_particle_file']
