"""
Angular Momentum (AM) computation and correlations.

Acceleration priority:
1. Fortran + OpenMP (O(N²) with parallelization)
2. NumPy vectorization (moderate memory)
3. Pure Python (fallback)

Abbreviation: AM (Angular Momentum)
Full name: angular_momentum
"""

import numpy as np
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result

try:
    from ..fortran import wrapper as fw
    HAS_FORTRAN = fw.use_fortran
except Exception:
    HAS_FORTRAN = False


def void_angular_momentum(
    void_catalog: Any,
    halo_catalog: Any = None,  
    weighted: bool = True,
    n_min: int = 10,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute angular momentum of voids.

    L = sum(m_i * r_i x v_i) for weighted
    L = sum(r_i x v_i) for unweighted

    Parameters:
        void_catalog: Void catalog (structured data with halo_pos, halo_vel, halo_mass)
        halo_catalog: Halo catalog (optional, used if void_catalog doesn't have halo info)
        weighted: If True, mass-weighted; if False, unweighted
        n_min: Minimum number of halos in a void to compute angular momentum
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name (optional, will read from void_catalog if not provided)
        mnu: Neutrino mass (optional, will read from void_catalog if not provided)
        redshift: Redshift (optional, will read from void_catalog if not provided)
        base_dir: Base directory

    Returns:
        dict: Angular momentum data with L_x, L_y, L_z, L_mag, L_norm
    """
    if hasattr(void_catalog, 'data'):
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

    # 从结构化数据中读取 halo 信息
    halo_pos_list = void_data.get('halo_pos')
    halo_vel_list = void_data.get('halo_vel')
    halo_mass_list = void_data.get('halo_mass')
    n_halos_per_void = void_data.get('n_halos', np.array([]))

    # 如果结构化数据中没有 halo 信息，需要从 halo_catalog 计算
    if halo_pos_list is None or halo_vel_list is None or halo_mass_list is None:
        if halo_catalog is None:
            raise ValueError("void_catalog must have halo_pos/vel/mass or halo_catalog must be provided")
        
        # 从 halo_catalog 中获取信息
        halo_ids_all = halo_catalog.get('ids')
        halo_positions_all = halo_catalog.get('positions')
        halo_velocities_all = halo_catalog.get('velocities')
        halo_masses_all = halo_catalog.get('masses')
        
        # 构建 halo_id 到索引的映射
        halo_id_to_idx = {hid: idx for idx, hid in enumerate(halo_ids_all)}
        
        # 获取每个 void 包含的 halo IDs
        void_halo_ids_list = void_data.get('halo_ids')
        
        if void_halo_ids_list is None:
            raise ValueError("void_catalog must have halo_ids to extract halo information from halo_catalog")
        
        # 根据 halo_ids 提取每个 void 的 halo 信息
        halo_pos_list = []
        halo_vel_list = []
        halo_mass_list = []
        n_halos_per_void = np.zeros(len(void_halo_ids_list), dtype=np.int32)
        
        for i, halo_ids_in_void in enumerate(void_halo_ids_list):
            if len(halo_ids_in_void) == 0:
                halo_pos_list.append(np.zeros((0, 3)))
                halo_vel_list.append(np.zeros((0, 3)))
                halo_mass_list.append(np.zeros(0))
            else:
                # 获取这些 halo 在 halo_catalog 中的索引
                indices = [halo_id_to_idx[hid] for hid in halo_ids_in_void if hid in halo_id_to_idx]
                
                if len(indices) > 0:
                    halo_pos_list.append(halo_positions_all[indices])
                    halo_vel_list.append(halo_velocities_all[indices])
                    halo_mass_list.append(halo_masses_all[indices])
                    n_halos_per_void[i] = len(indices)
                else:
                    halo_pos_list.append(np.zeros((0, 3)))
                    halo_vel_list.append(np.zeros((0, 3)))
                    halo_mass_list.append(np.zeros(0))

    valid_mask = n_halos_per_void >= n_min

    void_ids = np.where(valid_mask)[0]

    if len(void_ids) == 0:
        return _empty_angular_momentum_result(
            n_voids, weighted, n_min, save, finder, mnu, redshift, save_path, base_dir
        )

    L_x = np.zeros(n_voids, dtype=np.float64)
    L_y = np.zeros(n_voids, dtype=np.float64)
    L_z = np.zeros(n_voids, dtype=np.float64)

    for i in void_ids:
        pos = halo_pos_list[i]
        vel = halo_vel_list[i]
        
        if len(pos) < n_min:
            continue

        if weighted:
            mass = halo_mass_list[i]
            if len(mass.shape) == 0:
                mass = mass.reshape(1)
        else:
            mass = np.ones(len(pos), dtype=np.float64)

        # PBC-aware relative position calculation
        rel_pos = pos - void_centers[i]
        # 使用 build_void_catalog_path 所在的配置文件里的 box_size
        # 为了通用性，此处假设使用 512.0，或从 result 字典尝试获取
        # 更好的做法是作为参数传入，此处先应用通用的 512.0 或从 void_data 推断
        box_size_val = 512.0 # Default
        rel_pos = rel_pos - box_size_val * np.round(rel_pos / box_size_val)

        cross_x = rel_pos[:, 1] * vel[:, 2] - rel_pos[:, 2] * vel[:, 1]
        cross_y = rel_pos[:, 2] * vel[:, 0] - rel_pos[:, 0] * vel[:, 2]
        cross_z = rel_pos[:, 0] * vel[:, 1] - rel_pos[:, 1] * vel[:, 0]

        L_x[i] = np.sum(mass * cross_x)
        L_y[i] = np.sum(mass * cross_y)
        L_z[i] = np.sum(mass * cross_z)

    L_mag = np.sqrt(L_x**2 + L_y**2 + L_z**2)

    L_norm = np.zeros((n_voids, 3), dtype=np.float64)
    nonzero = L_mag > 0
    L_norm[nonzero, 0] = L_x[nonzero] / L_mag[nonzero]
    L_norm[nonzero, 1] = L_y[nonzero] / L_mag[nonzero]
    L_norm[nonzero, 2] = L_z[nonzero] / L_mag[nonzero]

    result = {
        'weighted': weighted,
        'n_min': n_min,
        'void_id': void_ids,
        'x': void_centers[void_ids, 0],
        'y': void_centers[void_ids, 1],
        'z': void_centers[void_ids, 2],
        'radius': void_radii[void_ids],
        'L_x': L_x[void_ids],
        'L_y': L_y[void_ids],
        'L_z': L_z[void_ids],
        'L_mag': L_mag[void_ids],
        'L_norm': L_norm[void_ids],
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        analysis_type = 'AM_w' if weighted else 'AM_uw'
        if save_path is None:
            save_path = save_analysis_result(
                analysis_type, finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result


def am_direction_correlation(
    am_data: Dict[str, Any],
    r_edges: Optional[np.ndarray] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute angular momentum direction correlation with distance.

    Uses Fortran + OpenMP for O(N²) parallel computation.

    Parameters:
        am_data: Angular momentum data from compute_void_angular_momentum
        r_edges: Distance bin edges, default np.arange(0, 151, 10)
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory

    Returns:
        dict: Correlation data with cos_angle per distance bin
    """
    if r_edges is None:
        r_edges = np.arange(0, 151, 10)

    # 从 am_data 中读取 finder, mnu, redshift（如果未提供）
    if finder is None:
        finder = am_data.get('finder')
    if mnu is None:
        mnu = am_data.get('mnu')
    if redshift is None:
        redshift = am_data.get('redshift')

    L_norm = am_data.get('L_norm')
    void_x = am_data.get('x')
    void_y = am_data.get('y')
    void_z = am_data.get('z')

    if void_x is None or L_norm is None:
        raise ValueError("am_data must contain x, y, z, and L_norm")

    void_centers = np.column_stack([void_x, void_y, void_z])

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    if HAS_FORTRAN:
        cos_angle_sum, n_pairs = fw.am_direction_correlation(
            void_centers.astype(np.float64),
            L_norm.astype(np.float64),
            r_edges.astype(np.float64)
        )
    else:
        cos_angle_sum, n_pairs = _python_direction_correlation(
            void_centers, L_norm, r_edges, n_bins
        )

    cos_angle_avg = np.zeros(n_bins)
    nonzero = n_pairs > 0
    cos_angle_avg[nonzero] = cos_angle_sum[nonzero] / n_pairs[nonzero]

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'cos_angle': cos_angle_avg,
        'n_pairs': n_pairs,
        'correlation_type': 'direction',
        'acceleration': 'fortran' if HAS_FORTRAN else 'python',
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            save_path = save_analysis_result(
                'AM_dist', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result


def _python_direction_correlation(
    void_centers: np.ndarray,
    L_norm: np.ndarray,
    r_edges: np.ndarray,
    n_bins: int,
) -> tuple:
    """
    Pure Python fallback for direction correlation.
    """
    n_voids = len(void_centers)
    cos_angle_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n_voids):
        for j in range(i + 1, n_voids):
            r_ij = np.linalg.norm(void_centers[i] - void_centers[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx >= n_bins:
                continue

            cos_ij = np.dot(L_norm[i], L_norm[j])
            cos_angle_sum[bin_idx] += cos_ij
            n_pairs[bin_idx] += 1

    return cos_angle_sum, n_pairs


def am_magnitude_correlation(
    am_data: Dict[str, Any],
    r_edges: Optional[np.ndarray] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute angular momentum magnitude correlation with distance.

    Uses Fortran + OpenMP for O(N²) parallel computation.

    Parameters:
        am_data: Angular momentum data from compute_void_angular_momentum
        r_edges: Distance bin edges, default np.arange(0, 151, 10)
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory

    Returns:
        dict: Correlation data with L_mag_product per distance bin
    """
    if r_edges is None:
        r_edges = np.arange(0, 151, 10)

    # 从 am_data 中读取 finder, mnu, redshift（如果未提供）
    if finder is None:
        finder = am_data.get('finder')
    if mnu is None:
        mnu = am_data.get('mnu')
    if redshift is None:
        redshift = am_data.get('redshift')

    L_mag = am_data.get('L_mag')
    void_x = am_data.get('x')
    void_y = am_data.get('y')
    void_z = am_data.get('z')

    if void_x is None or L_mag is None:
        raise ValueError("am_data must contain x, y, z, and L_mag")

    void_centers = np.column_stack([void_x, void_y, void_z])

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    if HAS_FORTRAN:
        L_mag_prod_sum, n_pairs = fw.am_magnitude_correlation(
            void_centers.astype(np.float64),
            L_mag.astype(np.float64),
            r_edges.astype(np.float64)
        )
    else:
        L_mag_prod_sum, n_pairs = _python_magnitude_correlation(
            void_centers, L_mag, r_edges, n_bins
        )

    L_mag_prod_avg = np.zeros(n_bins)
    nonzero = n_pairs > 0
    L_mag_prod_avg[nonzero] = L_mag_prod_sum[nonzero] / n_pairs[nonzero]

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'L_mag_product': L_mag_prod_avg,
        'n_pairs': n_pairs,
        'correlation_type': 'magnitude',
        'acceleration': 'fortran' if HAS_FORTRAN else 'python',
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            save_path = save_analysis_result(
                'AM_mag_dist', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result


def _python_magnitude_correlation(
    void_centers: np.ndarray,
    L_mag: np.ndarray,
    r_edges: np.ndarray,
    n_bins: int,
) -> tuple:
    """
    Pure Python fallback for magnitude correlation.
    """
    n_voids = len(void_centers)
    L_mag_prod_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)

    for i in range(n_voids):
        for j in range(i + 1, n_voids):
            r_ij = np.linalg.norm(void_centers[i] - void_centers[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx >= n_bins:
                continue

            L_mag_prod_sum[bin_idx] += L_mag[i] * L_mag[j]
            n_pairs[bin_idx] += 1

    return L_mag_prod_sum, n_pairs


def _empty_angular_momentum_result(n_voids, weighted, n_min, save, finder, mnu, redshift, save_path, base_dir):
    """Return empty result when no halos found."""
    result = {
        'weighted': weighted,
        'n_min': n_min,
        'void_id': np.array([]),
        'x': np.array([]),
        'y': np.array([]),
        'z': np.array([]),
        'radius': np.array([]),
        'L_x': np.array([]),
        'L_y': np.array([]),
        'L_z': np.array([]),
        'L_mag': np.array([]),
        'L_norm': np.array([]).reshape(0, 3),
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            analysis_type = 'AM_w' if weighted else 'AM_uw'
            save_path = save_analysis_result(
                analysis_type, finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result