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


def void_density_contour(
    void_catalog: Any,
    density_field: Optional[np.ndarray] = None,
    radius_multiples: Optional[np.ndarray] = None,
    cell_size: float = 2.0,
    box_size: float = 512.0,
    density_file: Optional[str] = None,
    nic: Optional[float] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
    n_threads: int = 8,
    verbose: int = 1,
) -> Dict[str, Any]:

    """
    Compute mean density in spherical shells from void centers.

    For each void, calculates the mean density in shells between
    r_low = radius_multiples[i] * R_void and r_up = radius_multiples[i+1] * R_void.

    Uses Fortran + OpenMP if density_file is provided and Fortran is available.

    Parameters:
        void_catalog: Void catalog (dict with 'data' key or astropy Table)
        density_field: 3D density field array (delta = rho/rho_mean - 1)
        radius_multiples: Array of radius multiples defining shell edges, default [0, 0.1, 0.2, ..., 2.0]
        cell_size: Grid cell size in Mpc/h
        box_size: Box size in Mpc/h (default 512.0)
        density_file: Path to density field file (raw binary, float32). If provided, uses Fortran.
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name (for saving)
        mnu: Neutrino mass (for saving)
        redshift: Redshift (for saving)
        base_dir: Base directory
        n_threads: Number of OpenMP threads (default 8)
        verbose: Print progress if > 0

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

    n_voids = len(centers)
    n_bins = len(radius_multiples) - 1

    # 自动检测密度场文件分辨率
    if density_file is not None:
        if not os.path.exists(density_file):
            raise FileNotFoundError(f'Density file not found: {density_file}')
        
        file_size = os.path.getsize(density_file)
        # 假设 float32 (4 bytes). N^3 * 4 = size
        actual_grid_size = int(round((file_size / 4) ** (1/3)))
        

    if density_file is not None and HAS_FORTRAN:
        print(f'using fortran to compute VDP from file {density_file}')
        mean_density, n_cells = fortran_compute_vdp(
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
        acceleration = 'fortran'
    else:
        if density_field is None:
            raise ValueError("Either density_field (array) or density_file (path) must be provided.")
        print(f'using python to compute VDP')
        mean_density = _compute_density_contour_python(
            centers, radii, density_field, radius_multiples, cell_size, grid_size
        )
        n_cells = None
        acceleration = 'python'

    r_shell_edges = np.zeros((n_bins, 2))
    r_shell_centers = np.zeros(n_bins)
    for j in range(n_bins):
        r_low = radii[0] * radius_multiples[j]
        r_up = radii[0] * radius_multiples[j + 1]
        r_shell_edges[j, 0] = r_low
        r_shell_edges[j, 1] = r_up
        r_shell_centers[j] = (r_low + r_up) / 2.0

    result = {
        'radius_multiples': radius_multiples,
        'r_shell_edges': r_shell_edges,
        'r_shell_centers': r_shell_centers,
        'mean_density': mean_density,
        'acceleration': acceleration,
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            save_path = _build_contour_path(finder, mnu, redshift, radius_multiples, base_dir)
            ensure_dir_exists(save_path)
            save_analysis_result(
                'VDP', finder, mnu, redshift,
                result, base_dir=base_dir, custom_path=save_path
            )

    result['saved_path'] = save_path

    return result


def _compute_density_contour_python(
    centers: np.ndarray,
    radii: np.ndarray,
    density_field: np.ndarray,
    radius_multiples: np.ndarray,
    cell_size: float,
    grid_size: int,
) -> np.ndarray:
    """
    Pure Python fallback for density contour computation.

    Parameters:
        centers: Void centers (n_voids, 3)
        radii: Void radii (n_voids,)
        density_field: 3D density field array
        radius_multiples: Shell radius multiples
        cell_size: Grid cell size
        grid_size: Grid dimension

    Returns:
        mean_density: (n_voids, n_bins) array
    """
    n_voids = len(centers)
    n_bins = len(radius_multiples) - 1
    mean_density = np.zeros((n_voids, n_bins))

    for i in range(n_voids):
        center = centers[i]
        radius = radii[i]
        center_grid = center / cell_size

        for j in range(n_bins):
            r_low = radius * radius_multiples[j]
            r_up = radius * radius_multiples[j + 1]

            r_search = int(r_up / cell_size) + 2
            
            # 使用相对坐标偏移并应用模运算处理周期性
            shell_densities = []
            for ix in range(-r_search, r_search + 1):
                for iy in range(-r_search, r_search + 1):
                    for iz in range(-r_search, r_search + 1):
                        dist = np.sqrt(ix**2 + iy**2 + iz**2) * cell_size

                        if r_low <= dist < r_up:
                            gx = (int(center_grid[0]) + ix) % grid_size
                            gy = (int(center_grid[1]) + iy) % grid_size
                            gz = (int(center_grid[2]) + iz) % grid_size
                            shell_densities.append(density_field[gx, gy, gz])

            mean_density[i, j] = np.mean(shell_densities) if shell_densities else np.nan

    return mean_density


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
    r_shell_edges = np.zeros((n_bins, 2))
    r_shell_centers = np.zeros(n_bins)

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

            r_shell_edges[j, 0] = r_low
            r_shell_edges[j, 1] = r_up
            r_shell_centers[j] = (r_low + r_up) / 2.0

    result = {
        'radius_multiples': radius_multiples,
        'r_shell_edges': r_shell_edges,
        'r_shell_centers': r_shell_centers,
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


def radial_density_profile(
    void_center: np.ndarray,
    void_radius: float,
    density_field: np.ndarray,
    radius_multiples: np.ndarray,
    cell_size: float = 2.0,
) -> np.ndarray:
    """
    Compute radial density profile for a single void from density field.

    Parameters:
        void_center: Void center coordinates (3,)
        void_radius: Void radius
        density_field: 3D density field
        radius_multiples: Array of radius multiples defining shell edges
        cell_size: Grid cell size

    Returns:
        np.ndarray: Mean density in each shell
    """
    center_grid = void_center / cell_size
    grid_size = density_field.shape[0]

    n_bins = len(radius_multiples) - 1
    mean_densities = []

    for j in range(n_bins):
        r_low = void_radius * radius_multiples[j]
        r_up = void_radius * radius_multiples[j + 1]

        r_search = int(r_up / cell_size) + 2
        
        shell_densities = []
        for ix in range(-r_search, r_search + 1):
            for iy in range(-r_search, r_search + 1):
                for iz in range(-r_search, r_search + 1):
                    dist = np.sqrt(ix**2 + iy**2 + iz**2) * cell_size

                    if r_low <= dist < r_up:
                        gx = (int(center_grid[0]) + ix) % grid_size
                        gy = (int(center_grid[1]) + iy) % grid_size
                        gz = (int(center_grid[2]) + iz) % grid_size
                        shell_densities.append(density_field[gx, gy, gz])

        if shell_densities:
            mean_densities.append(np.mean(shell_densities))
        else:
            mean_densities.append(np.nan)

    return np.array(mean_densities)
