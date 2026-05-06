"""
Size function pipeline.
Complete workflow from data loading to plotting.
"""

import numpy as np
from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..analysis.size_function import void_size_function
from ..utils.load_utils import load_size_function
from ..utils.path_builder import build_void_catalog_path, build_plot_path, BASE_DIR
from ..plot import plot_size_function


def size_function_pipeline(
    finder: str,
    mnu: float,
    redshift: float,
    void_catalog_path: Optional[str] = None,
    volume: Optional[float] = None,
    r_edges: Optional[np.ndarray] = None,
    base_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
) -> Dict[str, Any]:
    """
    Complete size function workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        void_catalog_path: Path to void catalog
        volume: Survey volume in (Mpc/h)^3
        r_edges: Radius bin edges, default np.arange(10, 101, 5)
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

    if r_edges is None:
        r_edges = np.arange(10, 101, 5)

    if void_catalog_path is not None:
        void_result = load_void_catalog(finder, path=void_catalog_path)
    else:
        void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
        void_result = load_void_catalog(finder, path=void_catalog_path)

    if volume is None and hasattr(void_result, 'header'):
        volume = void_result.get('header', {}).get('VOLUME')

    result = void_size_function(
        void_catalog=void_result,
        volume=volume,
        r_edges=r_edges,
        save_path=None,
        finder=finder,
        mnu=mnu,
        redshift=redshift,
        base_dir=base_dir,
    )

    if plot:
        plot_path = build_plot_path('size_func', finder, mnu, redshift, base_dir=base_dir)
        import os
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        plot_size_function(result, save_path=plot_path, show=show)
        result['plot_path'] = plot_path
    else:
        result['plot_path'] = None

    return result
