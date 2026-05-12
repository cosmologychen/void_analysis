"""
Void Density Profile (VDP) computation.
Computes mean density in spherical shells from void centers.

Uses Fortran + OpenMP for parallel computation when density field is on disk.

Abbreviation: VDP (Void Density Profile)
Full name: void_density_profile
"""

import numpy as np
import os
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result
from ..utils.path_builder import build_analysis_path, ensure_dir_exists

try:
    from ..fortran import compute_vdp as fortran_compute_vdp
    from ..fortran import use_fortran as HAS_FORTRAN
except Exception:
    HAS_FORTRAN = False


def _build_contour_path(finder, mnu, redshift, radius_multiples, base_dir):
    """Build path with parameter info in filename."""
    n_bins = len(radius_multiples) - 1
    r_min = radius_multiples[0]
    r_max = radius_multiples[-1]
    param_suffix = f"R{int(r_min*100):d}_{int(r_max*100):d}_n{n_bins}"
    return build_analysis_path('VDP', finder, mnu, redshift, base_dir, param_suffix)


def _build_contour_halo_path(finder, mnu, redshift, radius_multiples, base_dir):
    """Build path with parameter info in filename for halo-based contour."""
    n_bins = len(radius_multiples) - 1
    r_min = radius_multiples[0]
    r_max = radius_multiples[-1]
    param_suffix = f"R{int(r_min*100):d}_{int(r_max*100):d}_n{n_bins}"
    return build_analysis_path('VDP_halo', finder, mnu, redshift, base_dir, param_suffix)


def _resolve_existing_npz_path(save_path: str) -> Optional[str]:
    """Return an existing npz path for cached VDP result."""
    candidates = [save_path]
    if not save_path.endswith('.npz'):
        candidates.append(save_path + '.npz')

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    return None


def _load_saved_vdp(save_path: str) -> Dict[str, Any]:
    """Load cached VDP result from npz file."""
    load_path = _resolve_existing_npz_path(save_path)
    if load_path is None:
        raise FileNotFoundError(f'VDP cache not found: {save_path}')

    data = np.load(load_path, allow_pickle=True)
    result = {}

    for key in data.files:
        value = data[key]
        if isinstance(value, np.ndarray) and value.ndim == 0:
            result[key] = value.item()
        else:
            result[key] = value

    result['saved_path'] = load_path
    result.setdefault('acceleration', 'cached')
    return result


def void_density_contour(
    void_catalog: Any,
    box_size: float,
    radius_multiples: Optional[np.ndarray] = None,
    density_file: Optional[str] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
    n_threads: int = 8,
    verbose: int = 1,
    overwrite: bool = False,
) -> Dict[str, Any]:

    """
    Compute mean density in spherical shells from void centers.

    For each void, calculates the mean density in shells between
    r_low = radius_multiples[i] * R_void and r_up = radius_multiples[i+1] * R_void.

    Uses Fortran + OpenMP if density_file is provided and Fortran is available.

    Parameters:
        void_catalog: Void catalog (dict with 'data' key or astropy Table)
        box_size: Box size in Mpc/h (required)
        density_field: 3D density field array
        radius_multiples: Array of radius multiples defining shell edges, default [0, 0.1, 0.2, ..., 2.0]
        cell_size: Grid cell size in Mpc/h
        density_file: Path to density field file (raw binary, float32). If provided, uses Fortran.
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name (for saving)
        mnu: Neutrino mass (for saving)
        redshift: Redshift (for saving)
        base_dir: Base directory
        n_threads: Number of OpenMP threads (default 8)
        verbose: Print progress if > 0
        overwrite: If False and save_path exists, load cached file directly

    Returns:
        dict: {
            'finder': finder name,
            'mnu': neutrino mass,
            'redshift': redshift,
            'radius_multiples': used radius multiples (shell edges),
            'r_shell_edges': actual r values for shell edges,
            'r_shell_centers': shell center r values,
            'mean_density': mean density in each shell (N_voids, N_bins-1),
            'acceleration': 'fortran' or 'python',
            'saved_path': path where data was saved,
        }
    """
    print(f'computing VDP with radius multiples: {radius_multiples}')
    if radius_multiples is None:
        radius_multiples = np.linspace(0, 2.0, 21)

    if isinstance(void_catalog, dict) and 'data' in void_catalog:
        void_data = void_catalog['data']
    elif hasattr(void_catalog, 'data'):
        void_data = void_catalog['data']
    else:
        void_data = void_catalog

    # 从结构化数据中读取 finder, mnu, redshift（如果未提供）
    if finder is None:
        finder = void_data.get('finder')
    if mnu is None:
        mnu = void_data.get('mnu')
    if redshift is None:
        redshift = void_data.get('redshift')

    resolved_save_path = save_path
    can_save = save and finder is not None and mnu is not None and redshift is not None
    if can_save and resolved_save_path is None:
        resolved_save_path = _build_contour_path(finder, mnu, redshift, radius_multiples, base_dir)

    if not overwrite and resolved_save_path is not None:
        cached_path = _resolve_existing_npz_path(resolved_save_path)
        if cached_path is not None:
            print(f'loading cached VDP from {cached_path}')
            return _load_saved_vdp(cached_path)

    # 直接从 void_data 中读取 center 和 radius
    if 'center' in void_data:
        centers = void_data['center']
    elif 'x' in void_data:
        centers = np.column_stack([void_data['x'], void_data['y'], void_data['z']])
    else:
        raise ValueError("Cannot find position data in void catalog")
    
    if 'radius' in void_data:
        radii = void_data['radius']
    elif 'R' in void_data:
        radii = void_data['R']
    else:
        raise ValueError("Cannot find radius data in void catalog")

    # 自动检测密度场文件分辨率
    if density_file is not None:
        if not os.path.exists(density_file):
            raise FileNotFoundError(f'Density file not found: {density_file}')
        
        file_size = os.path.getsize(density_file)
        # 假设 float32 (4 bytes). N^3 * 4 = size
        actual_grid_size = int(round((file_size / 4) ** (1/3)))
        

    print(f'using fortran to compute VDP from file {density_file}')
    print(f'run_params: {n_threads} threads, {verbose} verbose, grid size {actual_grid_size}, box size {box_size}')
    mean_density = fortran_compute_vdp(
        centers[:, 0].astype(np.float64),
        centers[:, 1].astype(np.float64),
        centers[:, 2].astype(np.float64),
        radii.astype(np.float64),
        density_file,
        actual_grid_size,
        box_size,
        radius_multiples.astype(np.float64),
        n_threads,
        verbose
    )

    result = {
        'radius_multiples': radius_multiples,
        'mean_density': mean_density,
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if resolved_save_path is not None:
        ensure_dir_exists(resolved_save_path)
        saved_path = save_analysis_result(
            'VDP', finder, mnu, redshift,
            result, base_dir=base_dir, custom_path=resolved_save_path
        )
        result['saved_path'] = saved_path
    else:
        result['saved_path'] = resolved_save_path

    return result


def density_profile_from_halos(
    void_catalog: Any,
    halo_catalog: Any,
    radius_multiples: Optional[np.ndarray] = None,
    void_radius_key: str = 'radius',
    void_center_keys: tuple = ('x', 'y', 'z'),
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute density profile from halo counts in spherical shells.

    For each void, calculates density as total halo mass in shell / shell volume.

    Parameters:
        void_catalog: Void catalog
        halo_catalog: Halo catalog (dict with 'positions', 'masses', 'velocities')
        radius_multiples: Array of radius multiples defining shell edges
        void_radius_key: Column name for void radius
        void_center_keys: Column names for void center coordinates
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
            'radius_multiples': shell edge multiples,
            'r_shell_edges': actual r values for shell edges,
            'r_shell_centers': shell center r values,
            'mean_density': mean density in each shell (N_voids, N_bins-1),
            'saved_path': save path,
        }
    """
    if radius_multiples is None:
        radius_multiples = np.linspace(0, 2.0, 21)

    if hasattr(void_catalog, 'data'):
        void_data = void_catalog['data']
    else:
        void_data = void_catalog

    # 直接从 void_data 中读取 center 和 radius
    if 'center' in void_data:
        void_centers = void_data['center']
    elif 'x' in void_data:
        void_centers = np.column_stack([void_data['x'], void_data['y'], void_data['z']])
    else:
        raise ValueError("Cannot find position data in void catalog")
    
    if 'radius' in void_data:
        void_radii = void_data['radius']
    elif 'R' in void_data:
        void_radii = void_data['R']
    else:
        raise ValueError("Cannot find radius data in void catalog")

    if isinstance(halo_catalog, dict):
        halo_positions = halo_catalog['positions']
        halo_masses = halo_catalog.get('masses', np.ones(len(halo_positions)))
    else:
        ht = halo_catalog.halo_table
        halo_positions = np.column_stack([
            ht['halo_x'].astype(np.float32),
            ht['halo_y'].astype(np.float32),
            ht['halo_z'].astype(np.float32),
        ])
        halo_masses = ht['halo_m200c'].astype(np.float32)

    n_voids = len(void_centers)
    n_bins = len(radius_multiples) - 1

    all_densities = np.zeros((n_voids, n_bins))

    for i in range(n_voids):
        center = void_centers[i]
        radius = void_radii[i]

        distances = np.linalg.norm(halo_positions - center, axis=1)

        for j in range(n_bins):
            r_low = radius * radius_multiples[j]
            r_up = radius * radius_multiples[j + 1]

            in_shell = (distances >= r_low) & (distances < r_up)

            mass_in_shell = np.sum(halo_masses[in_shell])

            shell_volume = (4.0 / 3.0) * np.pi * (r_up**3 - r_low**3)

            if shell_volume > 0:
                mean_density = mass_in_shell / shell_volume
            else:
                mean_density = 0.0

            all_densities[i, j] = mean_density

    result = {
        'radius_multiples': radius_multiples,
        'mean_density': all_densities,
    }

    if finder is not None and mnu is not None and redshift is not None:
        result['finder'] = finder
        result['mnu'] = mnu
        result['redshift'] = redshift

        if save_path is None:
            save_path = _build_contour_halo_path(finder, mnu, redshift, radius_multiples, base_dir)
            ensure_dir_exists(save_path)
            save_analysis_result(
                'VDP_halo', finder, mnu, redshift,
                result, base_dir=base_dir, custom_path=save_path
            )

    result['saved_path'] = save_path

    return result

