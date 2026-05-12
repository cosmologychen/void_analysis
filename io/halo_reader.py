"""
Reader for halo catalogs.
Supports halotools CachedHaloCatalog, local HDF5 files, and CUBE Fortran binary files.
"""

import os
import struct
import numpy as np
from typing import Optional, Dict, Any, Tuple

try:
    from halotools.sim_manager import CachedHaloCatalog
    HAS_HALOTOOLS = True
except Exception: # 捕获包括库内部抛出的自定义错误（如 bs4 缺失）
    HAS_HALOTOOLS = False
    CachedHaloCatalog = None

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

from ..utils.config import get_path


def _get_halo_catalog_dir() -> str:
    return str(get_path('HALO_CATALOG_DIR'))

def _get_cube_data_dir() -> str:
    return str(get_path('CUBE_DATA_DIR'))


def load_halo_catalog(mnu: float,
                     redshift: float,
                     mini: bool = True,
                     halo_finder: str = 'Rockstar',
                     use_local: bool = True) -> Dict[str, Any]:
    """
    Load halo catalog from local HDF5 file or halotools CachedHaloCatalog.

    Parameters:
        mnu: Neutrino mass in eV (used for halotools, ignored for local files)
        redshift: Redshift value
        mini: If True, use mini version
        halo_finder: Halo finder name (default: 'Rockstar')
        use_local: If True, try local HDF5 file first

    Returns:
        dict: {
            'positions': halo positions (N, 3),
            'velocities': halo velocities (N, 3),
            'masses': halo masses (N,),
            'radii': halo virial radii (N,),
            'spin': halo spins (N,),
            'ids': halo IDs (N,),
            'mnu': neutrino mass,
            'redshift': redshift,
        }
    """
    if use_local:
        result = _load_from_local_hdf5(mnu, redshift, mini)
        if result is not None:
            result['mnu'] = mnu
            return result

    return _load_from_halotools(mnu, redshift, mini, halo_finder)


def _load_from_local_hdf5(mnu: float, redshift: float, mini: bool = True) -> Optional[Dict[str, Any]]:
    """
    Load halo catalog from local HDF5 file.

    Parameters:
        mnu: Neutrino mass
        redshift: Redshift value
        mini: If True, use mini version

    Returns:
        dict or None: Halo catalog dict, or None if file not found
    """
    if not HAS_H5PY:
        return None

    suffix = '_mini' if mini else ''
    filename = f'halos_redshift_{redshift:.3f}{suffix}.hdf5'
    mnu_str = f"mnv{mnu:.5f}"
    
    # Try subdirectory first
    filepath = os.path.join(_get_halo_catalog_dir(), mnu_str, filename)
    
    if not os.path.exists(filepath):
        # Fallback to base directory
        filepath = os.path.join(_get_halo_catalog_dir(), filename)

    if not os.path.exists(filepath):
        return None

    with h5py.File(filepath, 'r') as f:
        data = f['data'][:]

    positions = np.column_stack([
        data['halo_x'].astype(np.float32),
        data['halo_y'].astype(np.float32),
        data['halo_z'].astype(np.float32),
    ])

    velocities = np.column_stack([
        data['halo_vx'].astype(np.float32),
        data['halo_vy'].astype(np.float32),
        data['halo_vz'].astype(np.float32),
    ])

    masses = data['halo_m200c'].astype(np.float32)
    radii = data['halo_rvir'].astype(np.float32)
    spin = data['halo_spin'].astype(np.float32)
    ids = data['halo_id'].astype(np.int64)

    return {
        'positions': positions,
        'velocities': velocities,
        'masses': masses,
        'radii': radii,
        'spin': spin,
        'ids': ids,
        'redshift': redshift,
        'source': 'local_hdf5',
        'filepath': filepath,
    }


def _load_from_halotools(mnu: float,
                        redshift: float,
                        mini: bool = True,
                        halo_finder: str = 'Rockstar') -> Dict[str, Any]:
    """
    Load halo catalog from halotools CachedHaloCatalog.

    Parameters:
        mnu: Neutrino mass in eV
        redshift: Redshift value
        mini: If True, use mini version
        halo_finder: Halo finder name

    Returns:
        dict: Halo catalog dict

    Raises:
        ImportError: If halotools is not installed
        FileNotFoundError: If halo catalog not found
    """
    if not HAS_HALOTOOLS:
        raise ImportError("halotools is not installed. Please install it or use local HDF5 files.")

    version_name = '0.99.9-RC3+-mini' if mini else '0.99.9-RC3+'

    if mini:
        simname = f'MassiveNus_mnv{mnu:.5f}_mini'
    else:
        simname = f'MassiveNus_mnv{mnu:.5f}'

    try:
        halocat = CachedHaloCatalog(
            simname=simname,
            halo_finder=halo_finder,
            version_name=version_name,
            redshift=redshift,
            dz_tol=0.01
        )
    except Exception as e:
        raise FileNotFoundError(f"Halo catalog not found for mnu={mnu}, z={redshift}: {e}")

    halo_table = halocat.halo_table

    positions = np.column_stack([
        halo_table['halo_x'].astype(np.float32),
        halo_table['halo_y'].astype(np.float32),
        halo_table['halo_z'].astype(np.float32),
    ])

    velocities = np.column_stack([
        halo_table['halo_vx'].astype(np.float32),
        halo_table['halo_vy'].astype(np.float32),
        halo_table['halo_vz'].astype(np.float32),
    ])

    masses = halo_table['halo_m200c'].astype(np.float32)
    radii = halo_table['halo_rvir'].astype(np.float32)
    spin = halo_table['halo_spin'].astype(np.float32)
    ids = halo_table['halo_id'].astype(np.int64)

    return {
        'positions': positions,
        'velocities': velocities,
        'masses': masses,
        'radii': radii,
        'spin': spin,
        'ids': ids,
        'mnu': mnu,
        'redshift': redshift,
        'simname': simname,
        'version_name': version_name,
        'source': 'halotools',
    }


def load_halo_catalog_from_file(filepath: str,
                               mnu: float = 0.0,
                               redshift: float = 0.0) -> Dict[str, Any]:
    """
    Load halo catalog from a specific HDF5 file.

    Parameters:
        filepath: Path to HDF5 file
        mnu: Neutrino mass (for metadata)
        redshift: Redshift (for metadata)

    Returns:
        dict: Halo catalog dict
    """
    if not HAS_H5PY:
        raise ImportError("h5py is required to load HDF5 files")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Halo catalog file not found: {filepath}")

    with h5py.File(filepath, 'r') as f:
        data = f['data'][:]

    positions = np.column_stack([
        data['halo_x'].astype(np.float32),
        data['halo_y'].astype(np.float32),
        data['halo_z'].astype(np.float32),
    ])

    velocities = np.column_stack([
        data['halo_vx'].astype(np.float32),
        data['halo_vy'].astype(np.float32),
        data['halo_vz'].astype(np.float32),
    ])

    masses = data['halo_m200c'].astype(np.float32)
    radii = data['halo_rvir'].astype(np.float32)
    spin = data['halo_spin'].astype(np.float32)
    ids = data['halo_id'].astype(np.int64)

    return {
        'positions': positions,
        'velocities': velocities,
        'masses': masses,
        'radii': radii,
        'spin': spin,
        'ids': ids,
        'mnu': mnu,
        'redshift': redshift,
        'source': 'custom_file',
        'filepath': filepath,
    }


def list_available_local_catalogs() -> list:
    """
    List available local halo catalog files.

    Returns:
        list: List of (filepath, redshift, mini) tuples
    """
    halo_catalog_dir = _get_halo_catalog_dir()
    if not os.path.exists(halo_catalog_dir):
        return []

    catalogs = []
    for filename in os.listdir(halo_catalog_dir):
        if filename.endswith('.hdf5') and filename.startswith('halos_redshift_'):
            filepath = os.path.join(halo_catalog_dir, filename)

            parts = filename.replace('halos_redshift_', '').replace('.hdf5', '').split('_')
            redshift = float(parts[0])
            mini = len(parts) > 1 and parts[1] == 'mini'

            catalogs.append((filepath, redshift, mini))

    return sorted(catalogs, key=lambda x: x[1])


def load_halo_properties(halo_catalog,
                        keys: Optional[Tuple[str, ...]] = None) -> Dict[str, np.ndarray]:
    """
    Extract specific properties from halo catalog.

    Parameters:
        halo_catalog: Either a CachedHaloCatalog or dict with halo data
        keys: Tuple of property names to extract

    Returns:
        dict: Dictionary of requested properties
    """
    if keys is None:
        keys = ('positions', 'velocities', 'masses', 'radii', 'ids')

    result = {}

    if isinstance(halo_catalog, dict):
        for key in keys:
            if key in halo_catalog:
                result[key] = halo_catalog[key]
    else:
        ht = halo_catalog.halo_table

        if 'positions' in keys:
            result['positions'] = np.column_stack([
                ht['halo_x'].astype(np.float32),
                ht['halo_y'].astype(np.float32),
                ht['halo_z'].astype(np.float32),
            ])

        if 'velocities' in keys:
            result['velocities'] = np.column_stack([
                ht['halo_vx'].astype(np.float32),
                ht['halo_vy'].astype(np.float32),
                ht['halo_vz'].astype(np.float32),
            ])

        if 'masses' in keys:
            result['masses'] = ht['halo_m200c'].astype(np.float32)

        if 'radii' in keys:
            result['radii'] = ht['halo_rvir'].astype(np.float32)

        if 'ids' in keys:
            result['ids'] = ht['halo_id'].astype(np.int64)

    return result


def filter_halos_in_void(void_center: np.ndarray,
                         void_radius: float,
                         halo_positions: np.ndarray,
                         halo_radii: Optional[np.ndarray] = None,
                         multiple: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find halos within a void.

    Parameters:
        void_center: Void center coordinates (3,)
        void_radius: Void radius in Mpc/h
        halo_positions: Halo positions (N, 3)
        halo_radii: Halo virial radii (N,), optional
        multiple: Multiplier for void radius to define search region

    Returns:
        tuple: (indices, distances) of halos within void
    """
    distances = np.linalg.norm(halo_positions - void_center, axis=1)

    search_radius = void_radius * multiple

    if halo_radii is not None:
        within_radius = distances < (search_radius + halo_radii)
    else:
        within_radius = distances < search_radius

    indices = np.where(within_radius)[0]

    return indices, distances[indices]


def compute_relative_positions(void_center: np.ndarray,
                              halo_positions: np.ndarray) -> np.ndarray:
    """
    Compute halo positions relative to void center.

    Parameters:
        void_center: Void center (3,)
        halo_positions: Halo positions (N, 3)

    Returns:
        np.ndarray: Relative positions (N, 3)
    """
    return halo_positions - void_center


def compute_peculiar_velocities(void_center: np.ndarray,
                               void_velocity: Optional[np.ndarray],
                               halo_velocities: np.ndarray) -> np.ndarray:
    """
    Compute peculiar velocities (halo velocity relative to void velocity).

    Parameters:
        void_center: Void center (not used currently)
        void_velocity: Void velocity (3,), if None assumes void is at rest
        halo_velocities: Halo velocities (N, 3)

    Returns:
        np.ndarray: Peculiar velocities (N, 3)
    """
    if void_velocity is None:
        return halo_velocities
    else:
        return halo_velocities - void_velocity


def _read_cube_info(prefix: str) -> Dict[str, Any]:
    """Read CUBE simulation info from info_1.bin."""
    info_path = os.path.join(prefix, 'info_1.bin')
    if not os.path.exists(info_path):
        return {}
    
    sim = {}
    try:
        with open(info_path, 'rb') as fid:
            sim['nplocal'] = struct.unpack('q', fid.read(8))[0]
            sim['npglobal'] = struct.unpack('q', fid.read(8))[0]
            sim['izipx'] = struct.unpack('q', fid.read(8))[0]
            sim['izipv'] = struct.unpack('q', fid.read(8))[0]
            sim['image'] = struct.unpack('q', fid.read(8))[0]
            sim['nn'] = struct.unpack('q', fid.read(8))[0]
            sim['nnt'] = struct.unpack('q', fid.read(8))[0]
            sim['nt'] = struct.unpack('q', fid.read(8))[0]
            sim['ncell'] = struct.unpack('q', fid.read(8))[0]
            sim['ncb'] = struct.unpack('q', fid.read(8))[0]
            sim['istep'] = struct.unpack('q', fid.read(8))[0]
            sim['cur_checkpoint'] = struct.unpack('q', fid.read(8))[0]
            sim['cur_halofind'] = struct.unpack('q', fid.read(8))[0]
            sim['cur_powerpoint'] = struct.unpack('q', fid.read(8))[0]
            sim['calculate_PK'] = struct.unpack('q', fid.read(8))[0]
            sim['cic_iapm'] = struct.unpack('q', fid.read(8))[0]

            sim['a'] = struct.unpack('f', fid.read(4))[0]
            sim['t'] = struct.unpack('f', fid.read(4))[0]
            sim['tau'] = struct.unpack('f', fid.read(4))[0]
            sim['dt'] = struct.unpack('5f', fid.read(20))
            sim['mass_p'] = struct.unpack('f', fid.read(4))[0]
            sim['Mass_nu'] = struct.unpack('f', fid.read(4))[0]
            sim['box'] = struct.unpack('f', fid.read(4))[0]

            sim['h0'] = struct.unpack('f', fid.read(4))[0]
            sim['omega_m'] = struct.unpack('f', fid.read(4))[0]
            sim['omega_nu'] = struct.unpack('f', fid.read(4))[0]
            sim['omega_l'] = struct.unpack('f', fid.read(4))[0]
            sim['s8'] = struct.unpack('f', fid.read(4))[0]
            sim['vsim2phys'] = struct.unpack('f', fid.read(4))[0]
            sim['sigma_vres'] = struct.unpack('f', fid.read(4))[0]
            sim['sigma_vi'] = struct.unpack('f', fid.read(4))[0]
            sim['z_i'] = struct.unpack('f', fid.read(4))[0]
            sim['vz_max'] = struct.unpack('f', fid.read(4))[0]
    except Exception:
        return {}
    return sim


def load_CUBE_halo_catalog(filepath: str) -> Dict[str, Any]:
    """
    Load halo catalog from CUBE Fortran binary format.
    
    CUBE halo files are written in Fortran stream format with the following structure:
    
    Fortran types:
        type type_halo_catalog_header
           integer nhalo_tot, nhalo, ninfo
           real linking_parameter
        endtype
        
        type type_halo_catalog_array
           real hmass        ! halo mass (number of particles)
           real xv(6)        ! [x, y, z, vx, vy, vz]
        endtype
    
    File structure (stream access):
        - header: nhalo_tot(int32), nhalo(int32), ninfo(int32), linking_parameter(float32)
        - data: hmass(float32), xv(6 x float32) × nhalo
    
    Parameters:
        filepath: Path to CUBE halo binary file (e.g., '0.000_halo_560_1.bin')
        
    Returns:
        dict: {
            'positions': halo positions (N, 3) in Mpc/h,
            'velocities': halo velocities (N, 3) in km/s,
            'masses': halo masses (N,) in number of particles,
            'nhalo': number of halos in this file,
            'ninfo': number of info fields,
            'linking_parameter': FOF linking parameter,
            'source': 'CUBE_fortran',
            'filepath': file path,
            'info': dict of simulation info from info_1.bin (if available),
        }
        
    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If file format is invalid
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CUBE halo catalog file not found: {filepath}")
    
    # Try to load simulation info from info_1.bin in the same directory
    prefix = os.path.dirname(filepath)
    sim_info = _read_cube_info(prefix)
    
    with open(filepath, 'rb') as f:
        nhalo_tot = np.fromfile(f, dtype=np.int32, count=1)[0]
        nhalo = np.fromfile(f, dtype=np.int32, count=1)[0]
        ninfo = np.fromfile(f, dtype=np.int32, count=1)[0]
        linking_parameter = np.fromfile(f, dtype=np.float32, count=1)[0]
        
        expected_data_size = nhalo * (1 + 6) * 4
        remaining_size = os.path.getsize(filepath) - f.tell()
        
        if remaining_size < expected_data_size:
            raise ValueError(
                f"File size mismatch. Expected {expected_data_size} bytes for {nhalo} halos, "
                f"but only {remaining_size} bytes remaining."
            )
        
        dtype = np.dtype([
            ('hmass', np.float32),
            ('xv', np.float32, (6,))
        ])
        data = np.fromfile(f, dtype=dtype, count=nhalo)
    
    positions = data['xv'][:, :3].astype(np.float32)
    velocities = data['xv'][:, 3:6].astype(np.float32)
    masses = data['hmass'].astype(np.float32)

    # 确定 box_size
    box_size = sim_info.get('box', 500.0)
    
    # 如果 info_1.bin 不存在，尝试从路径解析 (作为兜底)
    if 'box' not in sim_info:
        try:
            path_parts = filepath.split('/')
            for part in path_parts:
                if '_' in part and 'm0' in part:
                    sim_parts = part.split('_')
                    if len(sim_parts) >= 3:
                        box_size = float(sim_parts[2])
                        break
        except Exception:
            pass

    # 处理 CUBE 坐标偏移问题：使用 np.mod 将坐标统一到 [0, box_size] 区间
    positions = positions % box_size

    return {
        'positions': positions,
        'velocities': velocities,
        'masses': masses,
        'nhalo': int(nhalo),
        'ninfo': int(ninfo),
        'linking_parameter': float(linking_parameter),
        'source': 'CUBE_fortran',
        'filepath': filepath,
        'info': sim_info,
    }


def load_CUBE_halo_catalog_by_params(
    sim_id: str,
    realization: int = 1,
    cube_data_dir: Optional[str] = None,
    return_path: bool = False
):
    """
    Load CUBE halo catalog by simulation parameters.
    
    CUBE data directory structure:
        {CUBE_DATA_DIR}/{sim_id}/
            0.000_halo_560_1.bin
    
    Example sim_id: 'm000_01_500_512_1_0.0_2'
    
    Parameters:
        sim_id: Simulation identifier (e.g., 'm000_01_500_512_1_0.0_2')
        realization: Realization number (default: 1)
        cube_data_dir: CUBE data directory (default: from config)
        return_path: If True, return the file path instead of loading data
        
    Returns:
        dict or str: Halo catalog dict, or file path if return_path=True
    """
    if cube_data_dir is None:
        cube_data_dir = _get_cube_data_dir()
    
    filename = f"0.000_halo_560_{realization}.bin"
    filepath = os.path.join(cube_data_dir, sim_id, filename)
    
    if return_path:
        return filepath
    
    return load_CUBE_halo_catalog(filepath)


def load_CUBE_density_field(
    filepath: str,
    grid_size: int = 512
) -> Tuple[np.ndarray, float, int]:
    """
    Load CUBE density field from Fortran binary format.
    
    CUBE density files are written as real4 arrays with shape (grid_size, grid_size, grid_size).
    The density field represents delta = rho/rho_mean - 1.
    
    Parameters:
        filepath: Path to CUBE density binary file (e.g., '0.000_delta_c_1.bin')
        grid_size: Grid size (default: 512)
        
    Returns:
        tuple: (density_field, cell_size, grid_size)
            density_field: 3D numpy array (delta = rho/rho_mean - 1)
            cell_size: Grid cell size in Mpc/h
            grid_size: Number of cells per dimension
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"CUBE density field file not found: {filepath}")
    
    # Try to load simulation info from info_1.bin in the same directory
    prefix = os.path.dirname(filepath)
    sim_info = _read_cube_info(prefix)
    
    with open(filepath, 'rb') as f:
        data = np.fromfile(f, dtype=np.float32)
    
    expected_size = grid_size ** 3
    if len(data) != expected_size:
        actual_grid_size = int(round(len(data) ** (1/3)))
        if actual_grid_size ** 3 != len(data):
            raise ValueError(
                f"Cannot determine grid size from data length {len(data)}. "
                f"Expected {expected_size} for grid_size={grid_size}."
            )
        grid_size = actual_grid_size
    
    density_field = np.reshape(data, (grid_size, grid_size, grid_size))
    density_field = density_field.transpose(2, 1, 0)
    
    # 使用 info_1.bin 中的 box 大小
    box_size = sim_info.get('box', 500.0)
    cell_size = box_size / grid_size
    
    return density_field, cell_size, grid_size


def load_CUBE_density_field_by_params(
    sim_id: str,
    realization: int = 1,
    grid_size: int = 512,
    cube_data_dir: Optional[str] = None,
    return_path: bool = False
):
    """
    Load CUBE density field by simulation parameters.
    
    CUBE data directory structure:
        {CUBE_DATA_DIR}/{sim_id}/
            0.000_delta_c_1.bin
    
    Example sim_id: 'm000_01_500_512_1_0.0_2'
    
    Parameters:
        sim_id: Simulation identifier (e.g., 'm000_01_500_512_1_0.0_2')
        realization: Realization number (default: 1)
        grid_size: Grid size (default: 512)
        cube_data_dir: CUBE data directory (default: from config)
        return_path: If True, return the file path instead of loading data
        
    Returns:
        tuple or str: (density_field, cell_size, grid_size), or file path if return_path=True
    """
    if cube_data_dir is None:
        cube_data_dir = _get_cube_data_dir()
    
    filename = f"0.000_delta_c_{realization}.bin"
    filepath = os.path.join(cube_data_dir, sim_id, filename)
    
    if return_path:
        return filepath
    
    return load_CUBE_density_field(filepath, grid_size)


def list_available_CUBE_simulations(cube_data_dir: Optional[str] = None) -> list:
    """
    List available CUBE simulation directories.
    
    Parameters:
        cube_data_dir: CUBE data directory (default: from config)
        
    Returns:
        list: List of simulation IDs (directory names)
    """
    if cube_data_dir is None:
        cube_data_dir = _get_cube_data_dir()
    
    if not os.path.exists(cube_data_dir):
        return []
    
    sim_ids = []
    for name in os.listdir(cube_data_dir):
        sim_path = os.path.join(cube_data_dir, name)
        if os.path.isdir(sim_path):
            has_halo = any(f.startswith('0.000_halo_') for f in os.listdir(sim_path))
            if has_halo:
                sim_ids.append(name)
    
    return sorted(sim_ids)


def filter_halos(
    halo_catalog: Dict[str, Any],
    min_mass: float = 0.0,
    number_density: float = 0.0,
    box_size: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Filter halos by mass threshold and/or number density.

    Supports two filtering modes:
    1. min_mass: keep halos with mass > min_mass
    2. number_density: keep the top N halos by mass, where
       N = box_size^3 * number_density
       (if N > total halos, all halos are kept)

    The two modes can be used simultaneously.

    Parameters:
        halo_catalog: dict with keys:
            - masses: (N,) array of halo masses (in number of particles)
            - positions: (N, 3) array of halo positions
            - velocities: (N, 3) array of halo velocities
            - ids: (N,) array of halo IDs
            - box_size: box size in Mpc/h (optional, used if box_size arg not given)
        min_mass: minimum halo mass threshold (in number of particles)
        number_density: desired number density of halos (Mpc/h)^{-3}
            If > 0, select the top N most massive halos where
            N = int(box_size^3 * number_density)
        box_size: box size in Mpc/h. If None, read from halo_catalog['info']['box']

    Returns:
        tuple: (filtered_catalog)
            filtered_catalog: dict with the same structure, filtered

    Example:
        >>> catalog = load_CUBE_halo_catalog('0.000_halo_560_1.bin')
        >>> filtered, info = filter_halos(catalog, number_density=1e-4, box_size=500.0)
        >>> print(info)
        {'mode': 'number_density', 'number_density': 1e-4, 'n_target': 1250, 'n_kept': 1250}
    """
    masses = np.asarray(halo_catalog['masses'])
    positions = np.asarray(halo_catalog['positions'])
    velocities = np.asarray(halo_catalog['velocities'])
    ids = np.asarray(halo_catalog['ids']) if 'ids' in halo_catalog else np.arange(len(masses))

    n_total = len(masses)
    idx = np.arange(n_total)


    # Mode 1: min_mass threshold
    if min_mass > 0:
        mask_mass = masses > min_mass
        idx = idx[mask_mass]

    # Mode 2: number_density (keep top N by mass)
    if number_density > 0:
        if box_size is None:
            box_size = halo_catalog.get('info', {}).get('box', None)
        if box_size is None:
            raise ValueError("box_size must be provided either as argument or in halo_catalog['info']['box']")

        n_target = int(box_size ** 3 * number_density)
        n_target = min(n_target, n_total)  # cannot exceed total

        # Sort by mass descending, take top n_target
        sort_idx = masses.argsort()[::-1]
        idx = sort_idx[:n_target]


    # Build filtered catalog
    filtered_catalog = {
        'positions': positions[idx],
        'velocities': velocities[idx],
        'masses': masses[idx],
        'ids': ids[idx],
        'nhalo': len(idx),
        'linking_parameter':halo_catalog.get('linking_parameter', None),
        'source': halo_catalog.get('source', 'unknown'),
        'filepath': halo_catalog.get('filepath', None),
        'info': halo_catalog.get('info', {}),
    }


    return filtered_catalog
