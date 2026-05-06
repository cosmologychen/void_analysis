"""
Structured void catalog utilities.
Unified workflow: read void data -> read halo data -> compute halo associations -> save.
"""

import numpy as np
from typing import Optional, Dict, Any, List
import os
import h5py


STRUCTURED_COLUMNS = [
    'void_id', 'center', 'radius', 'n_halos', 'halo_ids',
    'halo_pos', 'halo_vel', 'halo_mass'
]

MINI_COLUMNS = [
    'void_id', 'center', 'radius', 'n_halos', 'halo_ids'
]


def structure_voids(
    finder: str,
    mnu: float,
    redshift: float,
    void_path: Optional[str] = None,
    halo_catalog: Optional[Any] = None,
    mini: bool = True,
    base_dir: Optional[str] = None,
    box_size: float = 512.0,
    overwrite: bool = False,) -> Dict[str, Any]:
    """
    Unified workflow: read void data -> read halo data -> compute halo associations -> save.

    This function:
    1. Reads void catalog based on finder type
    2. Reads halo catalog from halotools
    3. For each void, finds contained halos
    4. Saves two files:
       - Full structured catalog (with halo positions, masses, velocities)
       - Mini catalog (with only halo IDs)

    Parameters:
        finder: 'VoidFinder', 'vsquared', or 'VIDE'
        mnu: Neutrino mass in eV
        redshift: Redshift value
        void_path: Path to void catalog (optional, will use default path if None)
        halo_catalog: Pre-loaded halo catalog (optional, will load from halotools if None)
        mini: Whether to use mini version for halotools
        base_dir: Base directory for results (defaults to path_builder.ANALYSIS_DIR)
        overwrite: Whether to overwrite existing files

    Returns:
        dict: {
            'finder': finder name,
            'mnu': neutrino mass,
            'redshift': redshift,
            'halo_catalog_path': path to halo catalog,
            'void_path': path to void catalog used,
            'structured_path': path to full structured catalog,
            'mini_path': path to mini catalog,
            'n_voids': number of voids,
            'data': full structured data dict,
        }
    """
    from ..utils.path_builder import (
        build_void_catalog_path,
        build_structured_path,
        build_mini_path,
        ensure_dir_exists,
    )

    if void_path is None:
        void_path = build_void_catalog_path(finder, mnu, redshift)

    from ..io.halo_reader import load_halo_catalog

    if halo_catalog is None:
        halo_catalog = load_halo_catalog(mnu, redshift, mini=mini)
        halo_cat_path = f"halotools:{halo_catalog.get('simname', 'local_hdf5')}"
    else:
        halo_cat_path = halo_catalog.get('filepath', 'user_provided')

    print(f"Reading void catalog from: {void_path}")

    if finder == 'VoidFinder':
        from ..io.voidfinder import load_voidfinder
        void_result = load_voidfinder(void_path)
    elif finder == 'VIDE':
        from ..io.vide import load_vide
        void_result = load_vide(void_path)
    elif finder == 'DTVoid':
        from ..io.dtvoid import load_dtvoid
        void_result = load_dtvoid(void_path)
    else:
        from ..io.vsquared import load_vsquared
        void_result = load_vsquared(void_path)

    if isinstance(void_result, dict) and 'data' in void_result:
        void_data = void_result['data']
    else:
        void_data = void_result

    print(f"Reading halo catalog...")
    halo_positions = halo_catalog['positions']
    halo_velocities = halo_catalog['velocities']
    halo_masses = halo_catalog['masses']
    halo_ids = halo_catalog['ids']

    print("Computing void-halo associations...")
    # 直接从 void_data 中读取 center 和 radius
    # 先判断数据类型
    is_table = hasattr(void_data, 'colnames')
    
    if is_table:
        # astropy Table 格式
        if 'center' in void_data.colnames:
            void_centers = void_data['center'].data if hasattr(void_data['center'], 'data') else np.array(void_data['center'])
        elif 'x' in void_data.colnames:
            void_centers = np.column_stack([void_data['x'].data, void_data['y'].data, void_data['z'].data])
        elif 'X' in void_data.colnames:
            void_centers = np.column_stack([void_data['X'].data, void_data['Y'].data, void_data['Z'].data])
        else:
            raise ValueError("Cannot find position columns in void data")
        
        if 'radius' in void_data.colnames:
            void_radii = void_data['radius'].data if hasattr(void_data['radius'], 'data') else np.array(void_data['radius'])
        elif 'R' in void_data.colnames:
            void_radii = void_data['R'].data if hasattr(void_data['R'], 'data') else np.array(void_data['R'])
        else:
            raise ValueError("Cannot find radius column in void data")
    else:
        # 字典格式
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
    
    n_voids = len(void_centers)

    print("Computing void-halo associations and jk_regions...")
    # 计算 Jackknife 区域 (4x4x4=64 regions)
    n_jk_xyz = 4
    jk_size = box_size / n_jk_xyz
    jk_indices = np.floor(void_centers / jk_size).astype(int)
    jk_indices = np.clip(jk_indices, 0, n_jk_xyz - 1)
    # 计算 1D 区域 ID: x + y*4 + z*16
    jk_region_ids = jk_indices[:, 0] + jk_indices[:, 1] * n_jk_xyz + jk_indices[:, 2] * (n_jk_xyz**2)

    structured_data = {
        'void_id': np.arange(n_voids, dtype=np.int32),
        'jk_region': jk_region_ids,
        'center': void_centers,
        'radius': void_radii,
        'n_halos': np.zeros(n_voids, dtype=np.int32),
        'halo_ids': np.empty(n_voids, dtype=object),
        'halo_pos': np.empty(n_voids, dtype=object),
        'halo_vel': np.empty(n_voids, dtype=object),
        'halo_mass': np.empty(n_voids, dtype=object),
    }
    for i in range(n_voids):
        structured_data['halo_ids'][i] = np.array([], dtype=np.int64)
        structured_data['halo_pos'][i] = np.zeros((0, 3), dtype=np.float32)
        structured_data['halo_vel'][i] = np.zeros((0, 3), dtype=np.float32)
        structured_data['halo_mass'][i] = np.array([], dtype=np.float32)

    mini_data = {
        'void_id': np.arange(n_voids, dtype=np.int32),
        'jk_region': jk_region_ids,
        'center': void_centers,
        'radius': void_radii,
        'n_halos': np.zeros(n_voids, dtype=np.int32),
        'halo_ids': np.empty(n_voids, dtype=object),
    }
    for i in range(n_voids):
        mini_data['halo_ids'][i] = np.array([], dtype=np.int64)

    print(f"Building spatial index for {len(halo_positions)} halos with PBC (box_size={box_size})...")
    from scipy.spatial import cKDTree
    tree = cKDTree(halo_positions, boxsize=box_size)

    print("Querying halos in voids...")
    for i in range(n_voids):
        if i % 500 == 0:
            print(f"  Processing void {i}/{n_voids}...")

        indices = tree.query_ball_point(void_centers[i], void_radii[i])
        structured_data['n_halos'][i] = len(indices)
        if len(indices) > 0:
            indices = np.array(indices, dtype=np.int64)
            structured_data['halo_ids'][i] = halo_ids[indices]
            structured_data['halo_pos'][i] = halo_positions[indices]
            structured_data['halo_vel'][i] = halo_velocities[indices]
            structured_data['halo_mass'][i] = halo_masses[indices]
            mini_data['halo_ids'][i] = halo_ids[indices]
        mini_data['n_halos'][i] = len(indices)

    structured_data['finder'] = finder
    structured_data['mnu'] = mnu
    structured_data['redshift'] = redshift
    structured_data['halo_catalog_path'] = halo_cat_path
    structured_data['void_path'] = void_path

    mini_data['finder'] = finder
    mini_data['mnu'] = mnu
    mini_data['redshift'] = redshift
    mini_data['halo_catalog_path'] = halo_cat_path
    mini_data['void_path'] = void_path

    structured_path = build_structured_path(finder, mnu, redshift, base_dir)
    mini_path = build_mini_path(finder, mnu, redshift, base_dir)

    ensure_dir_exists(structured_path)
    ensure_dir_exists(mini_path)

    print(f"Saving full structured catalog to: {structured_path}")
    _save_structured_data(structured_path, structured_data)

    print(f"Saving mini catalog to: {mini_path}")
    _save_mini_data(mini_path, mini_data)

    return {
        'finder': finder,
        'mnu': mnu,
        'redshift': redshift,
        'halo_catalog_path': halo_cat_path,
        'void_path': void_path,
        'structured_path': structured_path,
        'mini_path': mini_path,
        'n_voids': n_voids,
        'data': structured_data,
    }


def _load_hdf5_file(path: str, use_mini: bool = False) -> Dict[str, Any]:
    """Load hdf5 file and return structured data using CSR decoding."""
    result = {}
    with h5py.File(path, 'r') as f:
        # 加载属性
        result['finder'] = str(f.attrs.get('finder', ''))
        result['mnu'] = float(f.attrs.get('mnu', 0.0))
        result['redshift'] = float(f.attrs.get('redshift', 0.0))
        result['halo_catalog_path'] = str(f.attrs.get('halo_catalog_path', ''))
        result['void_path'] = str(f.attrs.get('void_path', ''))
        
        # 加载空洞基础数据集
        result['void_id'] = f['void_id'][:]
        if 'jk_region' in f:
            result['jk_region'] = f['jk_region'][:]
            
        if 'center' in f:
            result['center'] = f['center'][:]
        elif 'x' in f:
            result['center'] = np.column_stack([f['x'][:], f['y'][:], f['z'][:]])
        
        result['radius'] = f['radius'][:]
        result['n_halos'] = f['n_halos'][:]
        
        # CSR 索引加载
        if 'halo_offset' in f:
            offsets = f['halo_offset'][:]
            lengths = f['halo_length'][:]
            all_ids = f['all_halo_ids'][:]
            
            # 使用列表推导式配合切片快速重构对象数组 (比原生的循环快)
            result['halo_ids'] = np.array([all_ids[o : o+l] for o, l in zip(offsets, lengths)], dtype=object)
            
            if not use_mini and 'all_halo_pos' in f:
                all_pos = f['all_halo_pos'][:]
                all_vel = f['all_halo_vel'][:]
                all_mass = f['all_halo_mass'][:]
                
                result['halo_pos'] = np.array([all_pos[o : o+l] for o, l in zip(offsets, lengths)], dtype=object)
                result['halo_vel'] = np.array([all_vel[o : o+l] for o, l in zip(offsets, lengths)], dtype=object)
                result['halo_mass'] = np.array([all_mass[o : o+l] for o, l in zip(offsets, lengths)], dtype=object)
        
        # 向后兼容：如果还是旧的 Group 格式
        elif 'halo_ids' in f and isinstance(f['halo_ids'], h5py.Group):
            halo_ids = []
            for i in range(len(result['void_id'])):
                halo_ids.append(f['halo_ids'][str(i)][:])
            result['halo_ids'] = np.array(halo_ids, dtype=object)
            
            if not use_mini:
                halo_pos, halo_vel, halo_mass = [], [], []
                for i in range(len(result['void_id'])):
                    halo_pos.append(f['halo_pos'][str(i)][:])
                    halo_vel.append(f['halo_vel'][str(i)][:])
                    halo_mass.append(f['halo_mass'][str(i)][:])
                result['halo_pos'] = np.array(halo_pos, dtype=object)
                result['halo_vel'] = np.array(halo_vel, dtype=object)
                result['halo_mass'] = np.array(halo_mass, dtype=object)
                
    return result


def load_structured_void(finder: str, mnu: float, redshift: float,
                        R_min: Optional[float] = None,
                        n_min: Optional[int] = None,
                        n_density: Optional[float] = None,
                        box_size: float = 512.0,
                        use_mini: bool = False,
                        base_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load structured void catalog with optional filtering.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        R_min: Minimum radius filter (Mpc/h)
        n_min: Minimum number of halos filter
        n_density: Number density filter for top N voids (number/(Mpc/h)^3)
                   If set, selects top N voids where N = n_density * box_size^3
        box_size: Box size for computing n_density (Mpc/h)
        use_mini: If True, load mini version instead of full structured
        base_dir: Base directory (defaults to path_builder.ANALYSIS_DIR)

    Returns:
        dict: Structured void data with filtering applied
    """
    from ..utils.path_builder import build_structured_path, build_mini_path

    if use_mini:
        path = build_mini_path(finder, mnu, redshift, base_dir)
    else:
        path = build_structured_path(finder, mnu, redshift, base_dir)

    if not os.path.exists(path):
        # Try with .h5 extension
        h5_path = path[:-4] + '.h5' if path.endswith('.npz') else path + '.h5'
        if os.path.exists(h5_path):
            path = h5_path
        else:
            raise FileNotFoundError(f"Structured void catalog not found: {path}")

    # Load data based on file extension
    if path.endswith('.h5'):
        result = _load_hdf5_file(path, use_mini)
    else:
        data = np.load(path, allow_pickle=True)
        if use_mini:
            result = {
                'void_id': data['void_id'],
                'jk_region': data.get('jk_region', np.zeros_like(data['void_id'])),
                'radius': data['radius'],
                'n_halos': data['n_halos'],
                'halo_ids': data['halo_ids'],
                'finder': str(data.get('finder', '')),
                'mnu': float(data.get('mnu', 0.0)),
                'redshift': float(data.get('redshift', 0.0)),
                'halo_catalog_path': str(data.get('halo_catalog_path', '')),
                'void_path': str(data.get('void_path', '')),
            }
            # 兼容新旧格式
            if 'center' in data:
                result['center'] = data['center']
            else:
                result['center'] = np.column_stack([data['x'], data['y'], data['z']])
        else:
            result = {
                'void_id': data['void_id'],
                'jk_region': data.get('jk_region', np.zeros_like(data['void_id'])),
                'radius': data['radius'],
                'n_halos': data['n_halos'],
                'halo_ids': data['halo_ids'],
                'halo_pos': data['halo_pos'],
                'halo_vel': data['halo_vel'],
                'halo_mass': data['halo_mass'],
                'finder': str(data.get('finder', '')),
                'mnu': float(data.get('mnu', 0.0)),
                'redshift': float(data.get('redshift', 0.0)),
                'halo_catalog_path': str(data.get('halo_catalog_path', '')),
                'void_path': str(data.get('void_path', '')),
            }
            # 兼容新旧格式
            if 'center' in data:
                result['center'] = data['center']
            else:
                result['center'] = np.column_stack([data['x'], data['y'], data['z']])

    filter_info = {}
    if R_min is not None:
        result = filter_voids_by_radius(result, R_min)
        filter_info['R_min'] = R_min

    if n_min is not None:
        result = filter_voids_by_n_halos(result, n_min)
        filter_info['n_min'] = n_min

    if n_density is not None:
        result = filter_voids_by_density(result, n_density, box_size)
        filter_info['n_density'] = n_density

    result['filter_info'] = filter_info

    return result


def load_mini_void(finder: str, mnu: float, redshift: float,
                   base_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Load mini void catalog (halo ids only).

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory (defaults to path_builder.ANALYSIS_DIR)

    Returns:
        dict: Mini void data
    """
    from ..utils.path_builder import build_mini_path

    path = build_mini_path(finder, mnu, redshift, base_dir)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Mini void catalog not found: {path}")

    data = np.load(path, allow_pickle=True)

    result = {
        'void_id': data['void_id'],
        'radius': data['radius'],
        'n_halos': data['n_halos'],
        'halo_ids': np.array([h for h in data['halo_ids']]),
        'finder': str(data.get('finder', '')),
        'mnu': float(data.get('mnu', 0.0)),
        'redshift': float(data.get('redshift', 0.0)),
        'halo_catalog_path': str(data.get('halo_catalog_path', '')),
        'void_path': str(data.get('void_path', '')),
    }
    
    # 兼容新旧格式
    if 'center' in data:
        result['center'] = data['center']
    else:
        result['center'] = np.column_stack([data['x'], data['y'], data['z']])

    return result


def filter_voids_by_n_halos(data: Dict[str, Any], n_min: int) -> Dict[str, Any]:
    """
    Filter voids by minimum number of halos.

    Parameters:
        data: Structured or mini void data
        n_min: Minimum number of halos

    Returns:
        dict: Filtered data
    """
    mask = data['n_halos'] >= n_min
    indices = np.where(mask)[0]

    filtered = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(mask):
            filtered[key] = value[indices]
        elif key == 'halo_ids':
            filtered[key] = value[indices]
        elif key in ('halo_pos', 'halo_vel', 'halo_mass'):
            if key in data:
                filtered[key] = value[indices]
        else:
            filtered[key] = value

    filtered['n_voids'] = len(indices)

    return filtered


def filter_voids_by_radius(data: Dict[str, Any], R_min: float) -> Dict[str, Any]:
    """
    Filter voids by minimum radius.

    Parameters:
        data: Structured or mini void data
        R_min: Minimum radius (Mpc/h)

    Returns:
        dict: Filtered data
    """
    mask = data['radius'] >= R_min
    indices = np.where(mask)[0]

    filtered = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(mask):
            filtered[key] = value[indices]
        elif key == 'halo_ids':
            filtered[key] = value[indices]
        elif key in ('halo_pos', 'halo_vel', 'halo_mass'):
            if key in data:
                filtered[key] = value[indices]
        else:
            filtered[key] = value

    filtered['n_voids'] = len(indices)

    return filtered


def filter_voids_by_density(data: Dict[str, Any], n_density: float,
                           box_size: float = 512.0) -> Dict[str, Any]:
    """
    Filter voids by number density, keeping top N voids by radius.

    Selects top N voids where N = n_density * box_size^3, sorted by radius.

    Parameters:
        data: Structured or mini void data
        n_density: Number density in number/(Mpc/h)^3
        box_size: Box size in Mpc/h

    Returns:
        dict: Filtered data
    """
    volume = box_size ** 3
    n_to_keep = int(n_density * volume)

    sorted_indices = np.argsort(data['radius'])[::-1][:n_to_keep]
    sorted_indices = np.sort(sorted_indices)

    filtered = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and len(value) == len(sorted_indices):
            filtered[key] = value[sorted_indices]
        elif key == 'halo_ids':
            filtered[key] = value[sorted_indices]
        elif key in ('halo_pos', 'halo_vel', 'halo_mass'):
            if key in data:
                filtered[key] = value[sorted_indices]
        else:
            filtered[key] = value

    filtered['n_voids'] = len(sorted_indices)
    filtered['n_density'] = n_density
    filtered['box_size'] = box_size

    return filtered


def _save_structured_data(path: str, data: Dict[str, Any]) -> None:
    """Save full structured data to hdf5 using CSR平铺格式."""
    if path.endswith('.npz'):
        path = path[:-4] + '.h5'
    
    with h5py.File(path, 'w') as f:
        # 保存标量属性
        f.attrs['finder'] = data['finder']
        f.attrs['mnu'] = data['mnu']
        f.attrs['redshift'] = data['redshift']
        f.attrs['halo_catalog_path'] = data['halo_catalog_path']
        f.attrs['void_path'] = data['void_path']
        
        # 保存空洞基础数组
        f.create_dataset('void_id', data=data['void_id'])
        if 'jk_region' in data:
            f.create_dataset('jk_region', data=data['jk_region'])
        f.create_dataset('center', data=data['center'])
        f.create_dataset('radius', data=data['radius'])
        f.create_dataset('n_halos', data=data['n_halos'])
        
        # 执行 CSR 平铺转换
        n_voids = len(data['void_id'])
        lengths = data['n_halos']
        offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        
        f.create_dataset('halo_offset', data=offsets)
        f.create_dataset('halo_length', data=lengths)
        
        # 合并所有 Void 的 Halo 数据
        f.create_dataset('all_halo_ids', data=np.concatenate(data['halo_ids']))
        f.create_dataset('all_halo_pos', data=np.vstack(data['halo_pos']))
        f.create_dataset('all_halo_vel', data=np.vstack(data['halo_vel']))
        f.create_dataset('all_halo_mass', data=np.concatenate(data['halo_mass']))


def _save_mini_data(path: str, data: Dict[str, Any]) -> None:
    """Save mini data to hdf5 using CSR format."""
    if path.endswith('.npz'):
        path = path[:-4] + '.h5'
    
    with h5py.File(path, 'w') as f:
        # 保存标量属性
        f.attrs['finder'] = data['finder']
        f.attrs['mnu'] = data['mnu']
        f.attrs['redshift'] = data['redshift']
        f.attrs['halo_catalog_path'] = data['halo_catalog_path']
        f.attrs['void_path'] = data['void_path']
        
        # 保存空洞基础数组
        f.create_dataset('void_id', data=data['void_id'])
        if 'jk_region' in data:
            f.create_dataset('jk_region', data=data['jk_region'])
        f.create_dataset('center', data=data['center'])
        f.create_dataset('radius', data=data['radius'])
        f.create_dataset('n_halos', data=data['n_halos'])
        
        # CSR 索引
        lengths = data['n_halos']
        offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        f.create_dataset('halo_offset', data=offsets)
        f.create_dataset('halo_length', data=lengths)
        
        # 仅保存 IDs
        f.create_dataset('all_halo_ids', data=np.concatenate(data['halo_ids']))
