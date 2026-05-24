"""IO modules for void analysis."""

from .voidfinder import (
    FINDER_NAME as VOIDFINDER_NAME,
    FINDER_VERSION as VOIDFINDER_VERSION,
    load_voidfinder,
    run_voidfinder,
)

from .vsquared import (
    FINDER_NAME as VSQUARED_NAME,
    FINDER_VERSION as VSQUARED_VERSION,
    load_vsquared,
    load_vsquared_tessellation,
    run_vsquared,
    convert_voronoi_to_grid,
    convert_zones_to_grid,
)

from .vide import (
    FINDER_NAME as VIDE_NAME,
    FINDER_VERSION as VIDE_VERSION,
    load_vide,
    get_vide_particles,
    get_vide_particle_volumes,
    run_vide,
    convert_voronoi_to_grid as convert_vide_voronoi_to_grid,
)

from .dtvoid import (
    FINDER_NAME as DTVOID_NAME,
    FINDER_VERSION as DTVOID_VERSION,
    load_dtvoid,
    run_dtvoid,
)

from .density_field import (
    load_density_field,
    compute_cic_density,
    save_density_field,
    convert_vast_voronoi_to_grid,
    convert_vide_voronoi_to_grid,
    convert_vast_zones_to_grid,
)

from .halo_reader import (
    load_halo_catalog,
    load_halo_catalog_from_file,
    list_available_local_catalogs,
    load_halo_properties,
    filter_halos,
    filter_halos_in_void,
    compute_relative_positions,
    load_CUBE_halo_catalog,
    load_CUBE_halo_catalog_by_params,
    load_CUBE_density_field,
    load_CUBE_density_field_by_params,
    list_available_CUBE_simulations,
)


def load_void_catalog(finder: str, path: str = None, **kwargs):
    """
    Unified void catalog loader for all supported void finders.

    Parameters:
        finder: 'VoidFinder', 'vsquared', or 'VIDE'
        path: Path to void catalog. If None, uses default path from path_builder.
        **kwargs: Additional arguments passed to specific loader

    Returns:
        dict: {
            'finder': finder name,
            'data': void data (astropy Table),
            'header': metadata,
            'path': file path,
            ...
        }
    """
    if finder == 'VoidFinder':
        from .voidfinder import load_voidfinder
        return load_voidfinder(path, **kwargs)
    elif finder == 'vsquared':
        from .vsquared import load_vsquared
        return load_vsquared(path, **kwargs)
    elif finder == 'VIDE':
        from .vide import load_vide
        return load_vide(path, **kwargs)
    elif finder == 'DTVoid':
        from .dtvoid import load_dtvoid
        return load_dtvoid(path, **kwargs)
    else:
        raise ValueError(f"Unknown finder: {finder}. Use 'VoidFinder', 'vsquared', 'VIDE' or 'DTVoid'")


def get_void_info(finder: str, void_data):
    """
    Get void center and radii for any finder.

    Parameters:
        finder: 'VoidFinder', 'vsquared', or 'VIDE'
        void_data: Void data from load_void_catalog

    Returns:
        tuple: (centers, radii)
            centers: (N, 3) array of void centers
            radii: (N,) array of void radii
    """
    import numpy as np
    
    if hasattr(void_data, 'data'):
        data = void_data['data']
    else:
        data = void_data

    # 直接从 void_data 中读取 center 和 radius
    if 'center' in data:
        centers = data['center']
    elif 'x' in data:
        centers = np.column_stack([data['x'], data['y'], data['z']])
    else:
        raise ValueError("Cannot find position data in void catalog")
    
    if 'radius' in data:
        radii = data['radius']
    elif 'R' in data:
        radii = data['R']
    else:
        raise ValueError("Cannot find radius data in void catalog")

    return centers, radii


__all__ = [
    'VOIDFINDER_NAME', 'VOIDFINDER_VERSION', 'load_voidfinder', 'run_voidfinder',
    'VSQUARED_NAME', 'VSQUARED_VERSION', 'load_vsquared', 'load_vsquared_tessellation',
    'run_vsquared', 'convert_voronoi_to_grid', 'convert_zones_to_grid',
    'VIDE_NAME', 'VIDE_VERSION', 'load_vide', 'get_vide_particles', 'run_vide',
    'convert_vide_voronoi_to_grid', 'get_vide_particle_volumes',
    'DTVOID_NAME', 'DTVOID_VERSION', 'load_dtvoid', 'run_dtvoid',
    'load_density_field', 'compute_cic_density', 'save_density_field',
    'convert_vast_voronoi_to_grid', 'convert_vide_voronoi_to_grid', 'convert_vast_zones_to_grid',
    'load_halo_catalog', 'load_halo_catalog_from_file', 'list_available_local_catalogs',
    'load_halo_properties', 'filter_halos', 'filter_halos_in_void', 'compute_relative_positions',
    'load_CUBE_halo_catalog', 'load_CUBE_halo_catalog_by_params',
    'load_CUBE_density_field', 'load_CUBE_density_field_by_params',
    'list_available_CUBE_simulations',
    'load_void_catalog', 'get_void_info',
]
