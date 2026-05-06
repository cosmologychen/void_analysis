"""
Two-point correlation function pipeline.
Complete workflow from data loading to plotting.
"""

import numpy as np
from typing import Optional, Dict, Any

from ..io import load_void_catalog
from ..io.halo_reader import load_halo_catalog
from ..analysis.void_halo_xi import (
    void_void_xi,
    halo_halo_xi,
    halo_void_xi,
    xi_from_structured,
)
from ..utils.load_utils import load_void_halo_xi
from ..utils.path_builder import (
    build_void_catalog_path,
    build_plot_path,
    ensure_dir_exists,
    BASE_DIR,
    PLOT_DIR,
)
from ..plot import plot_void_halo_xi


def xi_pipeline(
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    void_catalog_path: Optional[str] = None,
    halo_catalog: Optional[Any] = None,
    structured_data: Optional[Dict[str, Any]] = None,
    r_edges: Optional[np.ndarray] = None,
    xi_estimator: str = 'LS',
    xi_type: str = 'void_void',
    n_random: Optional[int] = None,
    box_size: float = 512.0,
    base_dir: Optional[str] = None,
    plot_dir: Optional[str] = None,
    plot: bool = True,
    save: bool = True,
    show: bool = True,
    append_to_structured: bool = False,
) -> Dict[str, Any]:
    """
    Complete two-point correlation function workflow.

    Parameters:
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        void_catalog_path: Path to void catalog (optional)
        halo_catalog: Pre-loaded halo catalog or None to load from halotools
        structured_data: Pre-loaded structured void data (optional)
        r_edges: Distance bin edges, default np.linspace(0, 100, 51)
        xi_estimator: 'LS' (Landy-Szalay) or 'DP' (Davis-Peebles)
        xi_type: 'void_void', 'halo_halo', or 'halo_void'
        n_random: Number of random points (default: same as data)
        box_size: Box size in Mpc/h
        base_dir: Base directory for data (defaults to path_builder.BASE_DIR)
        plot_dir: Base directory for plots (defaults to path_builder.PLOT_DIR)
        plot: Whether to generate plots
        save: Whether to save data
        show: Whether to display plots
        append_to_structured: Whether to append results to structured data

    Returns:
        dict: Analysis results with paths and computed values
    """
    if base_dir is None:
        base_dir = BASE_DIR

    if plot_dir is None:
        plot_dir = PLOT_DIR

    if r_edges is None:
        r_edges = np.linspace(0, 100, 51)

    if structured_data is not None:
        result = xi_from_structured(
            structured_data=structured_data,
            r_edges=r_edges,
            xi_type=xi_type,
            n_random=n_random,
            box_size=box_size,
            xi_estimator=xi_estimator,
            save_path=None if not save else None,
            base_dir=base_dir,
        )
    elif xi_type == 'void_void':
        if void_catalog_path is not None:
            void_result = load_void_catalog(finder, path=void_catalog_path)
        else:
            if finder is None or mnu is None or redshift is None:
                raise ValueError("finder, mnu, redshift required for void_void xi")
            void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
            void_result = load_void_catalog(finder, path=void_catalog_path)

        void_positions = _extract_void_positions(void_result)
        result = void_void_xi(
            void_positions=void_positions,
            r_edges=r_edges,
            n_random=n_random if n_random else len(void_positions),
            box_size=box_size,
            xi_estimator=xi_estimator,
            save_path=None if not save else None,
            finder=finder,
            mnu=mnu,
            redshift=redshift,
            base_dir=base_dir,
        )

    elif xi_type == 'halo_halo':
        if halo_catalog is None:
            if mnu is None or redshift is None:
                raise ValueError("mnu and redshift required to load halo catalog")
            halo_catalog = load_halo_catalog(mnu, redshift, mini=False)

        halo_positions = halo_catalog['positions']
        result = halo_halo_xi(
            halo_positions=halo_positions,
            r_edges=r_edges,
            n_random=n_random if n_random else len(halo_positions),
            box_size=box_size,
            xi_estimator=xi_estimator,
            save_path=None if not save else None,
            finder=finder,
            mnu=mnu,
            redshift=redshift,
            base_dir=base_dir,
        )

    elif xi_type == 'halo_void':
        if void_catalog_path is not None:
            void_result = load_void_catalog(finder, path=void_catalog_path)
        else:
            if finder is None or mnu is None or redshift is None:
                raise ValueError("finder, mnu, redshift required for halo_void xi")
            void_catalog_path = build_void_catalog_path(finder, mnu, redshift, base_dir)
            void_result = load_void_catalog(finder, path=void_catalog_path)

        void_positions = _extract_void_positions(void_result)

        if halo_catalog is None:
            if mnu is None or redshift is None:
                raise ValueError("mnu and redshift required to load halo catalog")
            halo_catalog = load_halo_catalog(mnu, redshift, mini=False)

        halo_positions = halo_catalog['positions']

        result = halo_void_xi(
            halo_positions=halo_positions,
            void_positions=void_positions,
            r_edges=r_edges,
            n_random_halo=n_random if n_random else len(halo_positions),
            n_random_void=n_random if n_random else len(void_positions),
            box_size=box_size,
            xi_estimator=xi_estimator,
            save_path=None if not save else None,
            finder=finder,
            mnu=mnu,
            redshift=redshift,
            base_dir=base_dir,
        )
    else:
        raise ValueError(f"Unknown xi_type: {xi_type}. Use 'void_void', 'halo_halo', or 'halo_void'")

    if append_to_structured and structured_data is not None:
        structured_data[f'xi_{xi_type}'] = result['xi']
        structured_data[f'xi_{xi_type}_r_centers'] = result['r_centers']
        structured_data[f'xi_{xi_type}_acceleration'] = result.get('acceleration', 'unknown')

    if plot:
        if finder is not None and mnu is not None and redshift is not None:
            plot_path = build_plot_path(f'xi_{xi_type}', finder, mnu, redshift, xi_estimator, plot_dir)
            ensure_dir_exists(plot_path)
            plot_void_halo_xi(result, save_path=plot_path, show=show)
            result['plot_path'] = plot_path
        else:
            result['plot_path'] = None
    else:
        result['plot_path'] = None

    return result


def _extract_void_positions(void_result) -> np.ndarray:
    """Extract void positions from void catalog result."""
    if hasattr(void_result, 'data'):
        void_data = void_result['data']
    else:
        void_data = void_result

    if hasattr(void_data, 'columns'):
        x = void_data['x'].data if 'x' in void_data.colnames else void_data['macrocenter_x'].data
        y = void_data['y'].data if 'y' in void_data.colnames else void_data['macrocenter_y'].data
        z = void_data['z'].data if 'z' in void_data.colnames else void_data['macrocenter_z'].data
    else:
        x = void_data['x']
        y = void_data['y']
        z = void_data['z']

    return np.column_stack([x, y, z]).astype(np.float32)
