"""Void analysis utilities."""

from .path_builder import (
    BASE_DIR,
    CATALOG_DIR,
    ANALYSIS_DIR,
    PLOT_DIR,
    ANALYSIS_TYPES,
    FINDERS,
    format_mnu,
    format_redshift,
    build_void_catalog_path,
    build_analysis_path,
    build_structured_path,
    build_mini_path,
    build_plot_path,
    ensure_dir_exists,
)

from .save_utils import (
    save_analysis_result,
    save_void_catalog,
    append_to_structured,
    normalize_analysis_type,
    ANALYSIS_TYPE_ALIASES,
)

from .load_utils import (
    load_void_catalog,
    load_contour,
    load_size_function,
    load_halo_statistics,
    load_angular_momentum,
    load_am_distance,
    load_void_halo_xi,
    list_available_results,
)

from .visualization import (
    void_visual,
    void_visual_multi,
    plot_density_slice_with_voids,
)

from .structure import (
    structure_voids,
    load_structured_void,
    load_mini_void,
    filter_voids_by_n_halos,
    filter_voids_by_radius,
)

VDP = load_contour
VSF = load_size_function
VHCF = load_halo_statistics
AM = load_angular_momentum
AM_dist = load_am_distance

__all__ = [
    'BASE_DIR',
    'CATALOG_DIR',
    'ANALYSIS_DIR',
    'PLOT_DIR',
    'ANALYSIS_TYPES',
    'FINDERS',
    'format_mnu',
    'format_redshift',
    'build_void_catalog_path',
    'build_analysis_path',
    'build_structured_path',
    'build_mini_path',
    'build_plot_path',
    'ensure_dir_exists',
    'save_analysis_result',
    'save_void_catalog',
    'append_to_structured',
    'normalize_analysis_type',
    'ANALYSIS_TYPE_ALIASES',
    'load_void_catalog',
    'load_contour',
    'load_size_function',
    'load_halo_statistics',
    'load_angular_momentum',
    'load_am_distance',
    'load_void_halo_xi',
    'list_available_results',
    'VDP',
    'VSF',
    'VHCF',
    'AM',
    'AM_dist',
    'void_visual',
    'void_visual_multi',
    'plot_density_slice_with_voids',
    'structure_voids',
    'load_structured_void',
    'load_mini_void',
    'filter_voids_by_n_halos',
    'filter_voids_by_radius',
]
