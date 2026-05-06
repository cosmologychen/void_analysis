"""
Void-Halo Cross-correlation Function (VHCF) computation.
Computes which halos are inside each void.

NOTE: Currently only counts halos within equivalent sphere (r < R_void).
This is a simplified approach. For more accurate void-halo association,
consider using the structure module which provides the same functionality.

Abbreviation: VHCF (Void-Halo Cross-correlation Function)
Full name: void_halo_cross_correlation
"""

import numpy as np
from typing import Optional, Dict, Any, List

from ..utils.save_utils import save_analysis_result


def void_halo_statistics(
    void_catalog: Any,
    halo_catalog: Any,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
    box_size: float = 512.0,
) -> Dict[str, Any]:
    """
    Compute statistics of halos within each void.

    Parameters:
        void_catalog: Void catalog
        halo_catalog: Halo catalog (dict or CachedHaloCatalog)
        save: Whether to save results to file (default: True)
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
            'void_id': array of void IDs,
            'n_halos': number of halos in each void,
            'halo_ids': list of halo IDs for each void,
            'total_mass': total halo mass in each void,
            'mean_mass': mean halo mass in each void,
            'halo_props': {
                'pos': all halo positions (N_total, 3),
                'vel': all halo velocities (N_total, 3),
                'mass': all halo masses (N_total,),
            },
            'saved_path': save path,
        }
    """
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
        halo_velocities = halo_catalog.get('velocities')
        halo_masses = halo_catalog.get('masses')
        halo_ids = halo_catalog.get('ids')
    else:
        ht = halo_catalog.halo_table
        halo_positions = np.column_stack([
            ht['halo_x'].astype(np.float32),
            ht['halo_y'].astype(np.float32),
            ht['halo_z'].astype(np.float32),
        ])
        halo_velocities = np.column_stack([
            ht['halo_vx'].astype(np.float32),
            ht['halo_vy'].astype(np.float32),
            ht['halo_vz'].astype(np.float32),
        ])
        halo_masses = ht['halo_m200c'].astype(np.float32)
        halo_ids = ht['halo_id'].astype(np.int64)

    n_voids = len(void_centers)

    void_ids = np.arange(n_voids)
    n_halos_per_void = np.zeros(n_voids, dtype=np.int32)
    halo_ids_list = []
    total_mass_list = []
    mean_mass_list = []

    all_halo_pos = []
    all_halo_vel = []
    all_halo_mass = []
    all_void_ids_for_halo = []

    for i in range(n_voids):
        void_center = void_centers[i]
        void_radius = void_radii[i]

        # PBC-aware distance calculation
        diff = halo_positions - void_center
        diff = diff - box_size * np.round(diff / box_size)
        distances = np.linalg.norm(diff, axis=1)

        in_void = distances < void_radius

        halo_indices = np.where(in_void)[0]
        n_halos_per_void[i] = len(halo_indices)

        halo_ids_list.append(halo_ids[halo_indices] if halo_ids is not None else halo_indices)

        if len(halo_indices) > 0:
            masses_in_void = halo_masses[halo_indices]
            total_mass_list.append(np.sum(masses_in_void))
            mean_mass_list.append(np.mean(masses_in_void))

            all_halo_pos.append(halo_positions[halo_indices])
            if halo_velocities is not None:
                all_halo_vel.append(halo_velocities[halo_indices])
            all_halo_mass.append(halo_masses[halo_indices])
            all_void_ids_for_halo.append(np.full(len(halo_indices), i))
        else:
            total_mass_list.append(0.0)
            mean_mass_list.append(0.0)
            all_halo_pos.append(np.zeros((0, 3)))
            if halo_velocities is not None:
                all_halo_vel.append(np.zeros((0, 3)))
            all_halo_mass.append(np.zeros(0))
            all_void_ids_for_halo.append(np.zeros(0, dtype=np.int32))

    halo_props = {}
    if len(all_halo_pos) > 0:
        halo_props['pos'] = np.vstack(all_halo_pos) if any(len(p) > 0 for p in all_halo_pos) else np.zeros((0, 3))
        if halo_velocities is not None:
            halo_props['vel'] = np.vstack(all_halo_vel) if any(len(v) > 0 for v in all_halo_vel) else np.zeros((0, 3))
        halo_props['mass'] = np.concatenate(all_halo_mass) if len(all_halo_mass) > 0 else np.zeros(0)
        halo_props['void_id'] = np.concatenate(all_void_ids_for_halo) if len(all_void_ids_for_halo) > 0 else np.zeros(0, dtype=np.int32)

    result = {
        'void_id': void_ids,
        'n_halos': n_halos_per_void,
        'halo_ids': np.array(halo_ids_list, dtype=object),
        'total_mass': np.array(total_mass_list),
        'mean_mass': np.array(mean_mass_list),
        'halo_props': halo_props,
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
                'VHCF', finder, mnu, redshift,
                result, base_dir=base_dir
            )

    result['saved_path'] = save_path

    return result
