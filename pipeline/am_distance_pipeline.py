"""
AM-distance correlation pipeline.
Complete workflow from data loading to plotting.
"""

import numpy as np
from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..analysis.am_distance_correlation import am_distance_correlation
from ..utils.load_utils import load_am_distance
from ..utils.path_builder import build_void_catalog_path, build_plot_path, BASE_DIR
from ..plot import plot_am_distance_correlation


def am_distance_pipeline(
    finder: str,
    mnu: float,
    redshift: float,
    am_data: Optional[Dict[str, Any]] = None,
    void_catalog_path: Optional[str] = None,
    r_edges: Optional[np.ndarray] = None,
    base_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
) -> Dict[str, Any]:
    """
    Complete angular momentum-distance correlation workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        am_data: Pre-computed angular momentum data
        void_catalog_path: Path to void catalog
        r_edges: Distance bin edges, default np.arange(0, 151, 10)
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
        r_edges = np.arange(0, 151, 10)

    if void_catalog_path is not None:
        void_result = load_void_catalog(finder, path=void_catalog_path)
    else:
        void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
        void_result = load_void_catalog(finder, path=void_catalog_path)

    if am_data is None:
        from ..utils.load_utils import load_angular_momentum
        am_data = load_angular_momentum(finder, mnu, redshift, base_dir=base_dir)

    result = am_distance_correlation(
        void_catalog=void_result,
        am_data=am_data,
        r_edges=r_edges,
        save_path=None,
        finder=finder,
        mnu=mnu,
        redshift=redshift,
        base_dir=base_dir,
    )

    if plot:
        plot_path = build_plot_path('am_dist', finder, mnu, redshift, base_dir=base_dir)
        import os
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        plot_am_distance_correlation(result, save_path=plot_path, show=show)
        result['plot_path'] = plot_path
    else:
        result['plot_path'] = None

    return result
