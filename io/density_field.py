"""
Density field utilities for void analysis.
Handles loading and generating density fields using CIC and Voronoi tessellation.
"""

import numpy as np
from typing import Optional, Tuple, Union, Dict, Any
import os

from ..utils.path_builder import build_density_path, ensure_dir_exists


def load_density_field(field_path: str, box_size: float = 512.0) -> Tuple[np.ndarray, float, int]:
    """
    Load 3D density field from binary file.

    Parameters:
        field_path: Path to density field file
        box_size: Box size in Mpc/h

    Returns:
        tuple: (density_field, cell_size, grid_size)
            density_field: 3D numpy array (delta = rho/rho_mean - 1)
            cell_size: Grid cell size in Mpc/h
            grid_size: Number of cells per dimension
    """
    with open(field_path, 'rb') as f:
        data = np.fromfile(f, dtype=np.float32)

    grid_size = int(round(len(data) ** (1/3)))
    density_field = np.reshape(data, (grid_size, grid_size, grid_size))

    density_field = density_field.transpose(2, 1, 0)

    cell_size = box_size / grid_size

    return density_field, cell_size, grid_size


def compute_cic_density(positions: np.ndarray,
                       masses: Optional[np.ndarray] = None,
                       grid_size: int = 256,
                       box_size: float = 512.0,
                       return_field: bool = True,
                       save: bool = False,
                       mnu: Optional[float] = None,
                       redshift: Optional[float] = None) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute density field using Cloud-In-Cell interpolation.

    Parameters:
        positions: Particle positions (N, 3)
        masses: Particle masses (N,), if None all masses = 1
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h
        return_field: If True, return density field only
        save: If True, save density field to file
        mnu: Neutrino mass (required if save=True)
        redshift: Redshift (required if save=True)

    Returns:
        If return_field=True:
            density_field: 3D array (delta = rho/rho_mean - 1)
        If return_field=False:
            tuple: (density_field, grid_indices, cic_weights)
    """
    cell_size = box_size / grid_size
    n_particles = len(positions)

    if masses is None:
        masses = np.ones(n_particles)

    density_field = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)

    for i in range(n_particles):
        x, y, z = positions[i]
        mass_i = masses[i]

        ix = int(x / cell_size) % grid_size - 0.5
        iy = int(y / cell_size) % grid_size - 0.5
        iz = int(z / cell_size) % grid_size - 0.5

        dx = x / cell_size - ix
        dy = y / cell_size - iy
        dz = z / cell_size - iz

        for di in [0, 1]:
            for dj in [0, 1]:
                for dk in [0, 1]:
                    weight = (dx ** di * (1 - dx) ** (1 - di) *
                             dy ** dj * (1 - dy) ** (1 - dj) *
                             dz ** dk * (1 - dz) ** (1 - dk)) * mass_i

                    gx = (ix + di) % grid_size
                    gy = (iy + dj) % grid_size
                    gz = (iz + dk) % grid_size

                    density_field[gx, gy, gz] += weight

    total_mass = np.sum(masses)
    mean_density = total_mass / (grid_size ** 3)

    density_field = density_field / mean_density - 1.0

    if save:
        if mnu is None or redshift is None:
            raise ValueError("mnu and redshift required to save density field")
        save_density_field(density_field, mnu, redshift, 'cic', box_size)

    if return_field:
        return density_field
    else:
        return density_field, None, None


def save_density_field(density_field: np.ndarray,
                      mnu: float,
                      redshift: float,
                      density_type: str = 'cic',
                      box_size: float = 512.0) -> str:
    """
    Save 3D density field to binary file.

    Parameters:
        density_field: 3D numpy array (delta = rho/rho_mean - 1)
        mnu: Neutrino mass in eV
        redshift: Redshift value
        density_type: 'cic' or 'Voronoi'
        box_size: Box size in Mpc/h

    Returns:
        str: Path where the density field was saved
    """
    grid_size = density_field.shape[0]
    cell_size = box_size / grid_size

    density_transposed = density_field.transpose(2, 1, 0)

    field_path = build_density_path(mnu, redshift, density_type)
    ensure_dir_exists(field_path)

    with open(field_path, 'wb') as f:
        density_transposed.astype(np.float32).tofile(f)

    return field_path


def _cic_assign_to_grid(positions: np.ndarray, 
                        densities: np.ndarray,
                        grid_size: int, 
                        box_size: float,
                        box_center: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Internal function: assign densities to grid using CIC interpolation.
    
    Parameters:
        positions: Particle positions (N, 3)
        densities: Density values at each position (N,)
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h
        box_center: Center of the box (3,), if None assumes [box_size/2, box_size/2, box_size/2]
    
    Returns:
        density_field: 3D numpy array (not normalized)
    """
    cell_size = box_size / grid_size
    density_field = np.zeros((grid_size, grid_size, grid_size), dtype=np.float64)

    if box_center is None:
        box_center = np.array([box_size/2, box_size/2, box_size/2])

    for i in range(len(positions)):
        pos = positions[i] - box_center + box_size / 2

        gx = int(pos[0] / cell_size) % grid_size
        gy = int(pos[1] / cell_size) % grid_size
        gz = int(pos[2] / cell_size) % grid_size

        dx = pos[0] / cell_size - int(pos[0] / cell_size)
        dy = pos[1] / cell_size - int(pos[1] / cell_size)
        dz = pos[2] / cell_size - int(pos[2] / cell_size)

        for di in [0, 1]:
            for dj in [0, 1]:
                for dk in [0, 1]:
                    weight = (dx ** di * (1 - dx) ** (1 - di) *
                             dy ** dj * (1 - dy) ** (1 - dj) *
                             dz ** dk * (1 - dz) ** (1 - dk))

                    wx = (gx + di) % grid_size
                    wy = (gy + dj) % grid_size
                    wz = (gz + dk) % grid_size

                    density_field[wx, wy, wz] += weight * densities[i]

    return density_field


def convert_vast_voronoi_to_grid(
    tessellation_path: str,
    particle_positions: np.ndarray,
    mnu: float,
    redshift: float,
    grid_size: int = 256,
    box_size: float = 512.0,) -> Tuple[np.ndarray, float, int]:
    """
    Convert VAST vsquared Voronoi tessellation to grid density field and save.

    In VAST's V² (vsquared), each particle has a Voronoi cell with a certain volume.
    The density at each particle position is 1/volume, and we interpolate this
    to a regular grid using CIC.

    Parameters:
        tessellation_path: Path to VAST tessellation pickle file (.pkl)
        particle_positions: Particle positions (N, 3) used to build tessellation
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h

    Returns:
        tuple: (density_field, cell_size, grid_size)
            density_field: 3D numpy array (delta = rho/rho_mean - 1)
            cell_size: Grid cell size in Mpc/h
            grid_size: Number of cells per dimension
    """
    try:
        import pickle
    except ImportError:
        raise ImportError("pickle is required to load VAST tessellation files")

    if not os.path.exists(tessellation_path):
        raise FileNotFoundError(f"Tessellation file not found: {tessellation_path}")

    with open(tessellation_path, 'rb') as f:
        tess = pickle.load(f)

    volumes = tess.volumes

    valid = volumes > 0
    densities = np.zeros_like(volumes, dtype=np.float64)
    densities[valid] = 1.0 / volumes[valid]

    mean_density = np.mean(densities[valid])

    density_field = _cic_assign_to_grid(particle_positions, densities, grid_size, box_size)

    density_field = density_field / mean_density - 1.0

    save_density_field(density_field, mnu, redshift, 'Voronoi', box_size)

    return density_field, box_size / grid_size, grid_size


def convert_vide_voronoi_to_grid(
    sample_dir: str,
    mnu: float,
    redshift: float,
    grid_size: int = 256,
    box_size: float = 512.0,
    sample_name: Optional[str] = None) -> Tuple[np.ndarray, float, int]:
    """
    Convert VIDE Voronoi tessellation to grid density field and save.

    VIDE uses ZOBOV which builds Voronoi tessellation. This function:
    1. Loads particle positions from VIDE sample directory
    2. Loads Voronoi cell volumes from vol_{sample_name}.dat
    3. Computes density = 1/volume for each particle
    4. Interpolates to a regular grid using CIC
    5. Saves to binary file

    Parameters:
        sample_dir: Path to VIDE output directory (contains vol_*.dat)
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h
        sample_name: Sample name (if None, will auto-detect from sample_info.dat)

    Returns:
        tuple: (density_field, cell_size, grid_size)
            density_field: 3D numpy array (delta = rho/rho_mean - 1)
            cell_size: Grid cell size in Mpc/h
            grid_size: Number of cells per dimension
    """
    from .vide import get_vide_particles, get_vide_particle_volumes

    positions, _ = get_vide_particles(sample_dir)
    volumes = get_vide_particle_volumes(sample_dir, sample_name)

    valid = volumes > 0
    densities = np.zeros_like(volumes, dtype=np.float64)
    densities[valid] = 1.0 / volumes[valid]

    mean_density = np.mean(densities[valid])

    density_field = _cic_assign_to_grid(positions, densities, grid_size, box_size)

    density_field = density_field / mean_density - 1.0

    save_density_field(density_field, mnu, redshift, 'Voronoi', box_size)

    return density_field, box_size / grid_size, grid_size


def convert_vast_zones_to_grid(
    zones_path: str,
    mnu: float,
    redshift: float,
    grid_size: int = 256,
    box_size: float = 512.0,) -> Tuple[np.ndarray, float, int]:
    """
    Convert VAST vsquared zone-based density to grid density field and save.

    In VAST V², zones are groups of Voronoi cells. This function uses zone
    centers and densities directly instead of rebuilding tessellation.

    Parameters:
        zones_path: Path to VAST zones pickle file (.pkl)
        mnu: Neutrino mass in eV
        redshift: Redshift value
        grid_size: Number of grid cells per dimension
        box_size: Box size in Mpc/h

    Returns:
        tuple: (density_field, cell_size, grid_size)
    """
    try:
        import pickle
    except ImportError:
        raise ImportError("pickle is required to load VAST zones files")

    if not os.path.exists(zones_path):
        raise FileNotFoundError(f"Zones file not found: {zones_path}")

    with open(zones_path, 'rb') as f:
        zones = pickle.load(f)

    zone_positions = np.array(zones.zcent)
    zone_volumes = np.array(zones.zvols)

    zone_densities = np.zeros(len(zone_volumes))
    valid = zone_volumes > 0
    zone_densities[valid] = 1.0 / zone_volumes[valid]

    mean_density = np.mean(zone_densities[valid])

    density_field = _cic_assign_to_grid(zone_positions, zone_densities, grid_size, box_size)

    density_field = density_field / mean_density - 1.0

    save_density_field(density_field, mnu, redshift, 'Voronoi', box_size)

    return density_field, box_size / grid_size, grid_size


# =============================================================================
# 以下函数暂未使用，已注释
# =============================================================================

# def compute_voronoi_density_at_positions(
#     positions: np.ndarray,
#     tessellation_path: str,
#     box_size: float = 512.0,) -> np.ndarray:
#     """
#     Compute density at arbitrary positions using Voronoi tessellation from VAST.
# 
#     Parameters:
#         positions: Positions to compute density at (N, 3)
#         tessellation_path: Path to VAST tessellation pickle file
#         box_size: Box size in Mpc/h
# 
#     Returns:
#         np.ndarray: Density at each position (delta = rho/rho_mean - 1)
#     """
#     try:
#         import pickle
#     except ImportError:
#         raise ImportError("pickle is required to load VAST tessellation files")
# 
#     if not os.path.exists(tessellation_path):
#         raise FileNotFoundError(f"Tessellation file not found: {tessellation_path}")
# 
#     with open(tessellation_path, 'rb') as f:
#         tess = pickle.load(f)
# 
#     from scipy.spatial import Voronoi
# 
#     volumes = tess.volumes
#     gal_coords = tess.gal_coords
# 
#     valid = volumes > 0
# 
#     mean_volume = np.mean(volumes[valid])
#     mean_density = 1.0 / mean_volume
# 
#     vor = Voronoi(gal_coords[valid])
# 
#     densities = np.zeros(len(positions))
# 
#     for i, pos in enumerate(positions):
#         point_region = vor.point_region[np.where(valid)[0][0]]
#         region_indices = vor.regions[point_region]
# 
#         if -1 in region_indices:
#             densities[i] = 0.0
#         else:
#             densities[i] = 1.0 / volumes[i] if volumes[i] > 0 else 0.0
# 
#     return densities / mean_density - 1.0


# def get_density_at_radius(density_field: np.ndarray,
#                          void_center: np.ndarray,
#                          void_radius: float,
#                          radius_multiples: np.ndarray,
#                          cell_size: float) -> np.ndarray:
#     """
#     Get mean density at multiple radii from void center.
# 
#     Parameters:
#         density_field: 3D density field array
#         void_center: Void center coordinates (3,)
#         void_radius: Void radius in Mpc/h
#         radius_multiples: Array of radius multiples (shell edges)
#         cell_size: Grid cell size
# 
#     Returns:
#         np.ndarray: Mean density in each shell
#     """
#     grid_size = density_field.shape[0]
# 
#     center_grid = void_center / cell_size
# 
#     n_bins = len(radius_multiples) - 1
#     mean_densities = []
# 
#     for j in range(n_bins):
#         r_low = void_radius * radius_multiples[j]
#         r_up = void_radius * radius_multiples[j + 1]
# 
#         r_search = int(r_up / cell_size) + 2
#         r_min = max(0, int(center_grid[0]) - r_search - 1)
#         r_max = min(grid_size, int(center_grid[0]) + r_search + 1)
# 
#         shell_densities = []
# 
#         for ix in range(r_min, r_max):
#             for iy in range(r_min, r_max):
#                 for iz in range(r_min, r_max):
#                     dist = np.sqrt((ix - center_grid[0])**2 +
#                                   (iy - center_grid[1])**2 +
#                                   (iz - center_grid[2])**2) * cell_size
# 
#                     if r_low <= dist < r_up:
#                         shell_densities.append(density_field[ix, iy, iz])
# 
#         if shell_densities:
#             mean_densities.append(np.mean(shell_densities))
#         else:
#             mean_densities.append(0.0)
# 
#     return np.array(mean_densities)


# def load_voronoi_density_field(
#     tessellation_path: str,
#     positions: np.ndarray,
#     grid_size: int = 256,
#     box_size: float = 512.0,
#     box_center: Optional[np.ndarray] = None,) -> Tuple[np.ndarray, float, int]:
#     """
#     [已弃用] 请使用 convert_vast_voronoi_to_grid 代替。
#     Load Voronoi tessellation from VAST vsquared and compute density field on a grid.
#     """
#     return convert_vast_voronoi_to_grid(
#         tessellation_path, positions, mnu=0.0, redshift=0.0,
#         grid_size=grid_size, box_size=box_size
#     )


# def load_voronoi_zones_density(
#     zones_path: str,
#     catalog_path: Optional[str] = None,
#     galaxy_table: Optional[Any] = None,) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """
#     [已弃用] 请使用 convert_vast_zones_to_grid 代替。
#     Load zone densities from VAST vsquared zones.
#     """
#     pass
