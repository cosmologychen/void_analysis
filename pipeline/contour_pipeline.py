"""
Density contour pipeline.
Complete workflow from data loading to plotting.
"""

import numpy as np
from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..io.density_field import load_density_field
from ..analysis.void_contour import void_density_contour
from ..utils.load_utils import load_contour
from ..utils.path_builder import build_void_catalog_path, build_analysis_path, build_plot_path, BASE_DIR
from ..plot import plot_void_density_contour


def contour_pipeline(
    finder: str,
    mnu: float,
    redshift: float,
    density_field: Optional[np.ndarray] = None,
    density_field_path: Optional[str] = None,
    void_catalog_path: Optional[str] = None,
    radius_multiples: Optional[np.ndarray] = None,
    cell_size: float = 2.0,
    base_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
) -> Dict[str, Any]:
    """
    Complete density contour workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        density_field: Pre-loaded density field (optional)
        density_field_path: Path to density field file (optional)
        void_catalog_path: Path to void catalog (optional)
        radius_multiples: Array of radius multiples, default np.linspace(0, 2.0, 21)
        cell_size: Grid cell size
        base_dir: Base directory (defaults to path_builder.BASE_DIR)
        output_dir: Output directory for plots
        plot: Whether to generate plots
        save: Whether to save data
        show: Whether to display plots

    Returns:
        dict: Analysis results and paths
    """
    if base_dir is None:
        base_dir = BASE_DIR

    if radius_multiples is None:
        radius_multiples = np.linspace(0, 2.0, 21)

    if density_field is None:
        if density_field_path is None:
            raise ValueError("Either density_field or density_field_path must be provided")
        from ..io.density_field import load_density_field
        density_field, cell_size, grid_size = load_density_field(density_field_path)

    if void_catalog_path is not None:
        void_result = load_void_catalog(finder, path=void_catalog_path)
    else:
        void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
        void_result = load_void_catalog(finder, path=void_catalog_path)

    result = void_density_contour(
        void_catalog=void_result,
        density_field=density_field,
        radius_multiples=radius_multiples,
        cell_size=cell_size,
        save_path=None if not save else None,
        finder=finder,
        mnu=mnu,
        redshift=redshift,
        base_dir=base_dir,
    )

    if plot:
        plot_path = build_plot_path('contour', finder, mnu, redshift, base_dir=base_dir)
        import os
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        plot_void_density_contour(result, save_path=plot_path, show=show)
        result['plot_path'] = plot_path
    else:
        result['plot_path'] = None

    return result
