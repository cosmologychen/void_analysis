"""
Angular momentum pipeline.
Complete workflow from data loading to plotting.
"""

from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..analysis.angular_momentum import void_angular_momentum
from ..utils.load_utils import load_angular_momentum
from ..utils.path_builder import build_void_catalog_path, build_plot_path, BASE_DIR
from ..plot import plot_angular_momentum


def angular_momentum_pipeline(
    finder: str,
    mnu: float,
    redshift: float,
    void_catalog_path: Optional[str] = None,
    halo_stats_data: Optional[Dict[str, Any]] = None,
    weighted: bool = True,
    base_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
) -> Dict[str, Any]:
    """
    Complete angular momentum workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        void_catalog_path: Path to void catalog
        halo_stats_data: Pre-computed halo statistics (optional)
        weighted: If True, mass-weighted; if False, unweighted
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

    if halo_stats_data is None:
        from ..utils.load_utils import load_halo_statistics
        halo_stats_data = load_halo_statistics(finder, mnu, redshift, base_dir=base_dir)

    result = void_angular_momentum(
        void_catalog=void_result,
        halo_stats_data=halo_stats_data,
        weighted=weighted,
        save_path=None,
        finder=finder,
        mnu=mnu,
        redshift=redshift,
        base_dir=base_dir,
    )

    if plot:
        am_type = 'ang_mom_w' if weighted else 'ang_mom_uw'
        plot_path = build_plot_path(am_type, finder, mnu, redshift, base_dir=base_dir)
        import os
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        plot_angular_momentum(result, save_path=plot_path, show=show)
        result['plot_path'] = plot_path
    else:
        result['plot_path'] = None

    return result
