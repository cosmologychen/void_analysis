"""
Halo statistics pipeline.
Complete workflow from data loading to plotting.
"""

from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..io.halo_reader import load_halo_catalog
from ..analysis.halo_statistics import void_halo_statistics
from ..utils.load_utils import load_halo_statistics
from ..utils.path_builder import build_void_catalog_path, build_plot_path, BASE_DIR


def halo_stats_pipeline(
    finder: str,
    mnu: float,
    redshift: float,
    void_catalog_path: Optional[str] = None,
    halo_catalog: Optional[Any] = None,
    mini: bool = True,
    base_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
) -> Dict[str, Any]:
    """
    Complete halo statistics workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        void_catalog_path: Path to void catalog
        halo_catalog: Pre-loaded halo catalog or None to load from halotools
        mini: Whether to use mini version (for halotools loading)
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

    if void_catalog_path is not None:
        void_result = load_void_catalog(finder, path=void_catalog_path)
    else:
        void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
        void_result = load_void_catalog(finder, path=void_catalog_path)

    if halo_catalog is None:
        halo_catalog = load_halo_catalog(mnu, redshift, mini=mini)

    result = void_halo_statistics(
        void_catalog=void_result,
        halo_catalog=halo_catalog,
        save_path=None,
        finder=finder,
        mnu=mnu,
        redshift=redshift,
        base_dir=base_dir,
    )

    if plot:
        plot_path = build_plot_path('halo_stats', finder, mnu, redshift, base_dir=base_dir)
        import os
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        try:
            from ..plot import plot_n_halos_distribution
            plot_n_halos_distribution(result, save_path=plot_path, show=show)
            result['plot_path'] = plot_path
        except ImportError:
            result['plot_path'] = None
    else:
        result['plot_path'] = None

    return result
