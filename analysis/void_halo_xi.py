"""
Two-point Correlation Function computation.
Computes xi(r) for halo-halo, void-void, and halo-void pairs.
Uses Landy-Szalay estimator: xi = (DD - 2DR + RR) / RR

Uses Corrfunc library for O(N log N) pair counting.

Abbreviations:
- VV_xi: Void-Void correlation
- HH_xi: Halo-Halo correlation  
- VHCF_xi: Void-Halo Cross-correlation

Full names:
- void_void_xi
- halo_halo_xi
- void_halo_xi
"""

import numpy as np
from typing import Optional, Dict, Any

from ..utils.save_utils import save_analysis_result
from ..utils.path_builder import build_analysis_path, ensure_dir_exists

try:
    from corrfunc import theory
    from corrfunc.theory import DD, DDR
    HAS_CORRFUNC = True
except ImportError:
    HAS_CORRFUNC = False


def random_catalog(
    n_points: int,
    box_size: float = 512.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate uniform random catalog within box.

    Parameters:
        n_points: Number of random points
        box_size: Box size in Mpc/h
        seed: Random seed

    Returns:
        np.ndarray: Random positions (n_points, 3)
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.uniform(0, box_size, size=(n_points, 3)).astype(np.float32)


def _compute_xi_ls(DD, DR, RR, norm_DD, norm_DR, norm_RR):
    """Compute Landy-Szalay estimator."""
    n_bins = len(DD)
    xi = np.zeros(n_bins)
    for k in range(n_bins):
        if RR[k] > 0:
            xi[k] = (DD[k] / norm_DD - 2 * DR[k] / norm_DR + RR[k] / norm_RR) / (RR[k] / norm_RR)
    return xi


def _compute_xi_dp(DD, DR):
    """Compute Davis-Peebles estimator."""
    n_bins = len(DD)
    xi = np.zeros(n_bins)
    for k in range(n_bins):
        if DR[k] > 0:
            xi[k] = (DD[k] / DR[k]) - 1
    return xi


def void_void_xi(
    void_positions: np.ndarray,
    r_edges: Optional[np.ndarray] = None,
    n_random: Optional[int] = None,
    box_size: float = 512.0,
    xi_estimator: str = 'LS',
    seed: Optional[int] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute void-void two-point correlation function xi(r).

    Uses Landy-Szalay estimator: xi = (DD - 2DR + RR) / RR
    Uses Corrfunc for O(N log N) pair counting if available.

    Parameters:
        void_positions: Void positions (N_voids, 3)
        r_edges: Distance bin edges, default np.linspace(0, 100, 51)
        n_random: Number of random points (default: same as n_voids)
        box_size: Box size in Mpc/h
        xi_estimator: 'LS' (Landy-Szalay) or 'DP' (Davis-Peebles)
        seed: Random seed for reproducibility
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory

    Returns:
        dict: Xi result dict
    """
    if r_edges is None:
        r_edges = np.linspace(0, 100, 51)

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    n_voids = len(void_positions)
    if n_random is None:
        n_random = n_voids

    random_positions = random_catalog(n_random, box_size, seed=seed)

    if HAS_CORRFUNC:
        DD = _count_pairs_corrfunc(void_positions, void_positions, r_edges, box_size)
        DR = _count_pairs_corrfunc(void_positions, random_positions, r_edges, box_size)
        RR = _count_pairs_corrfunc(random_positions, random_positions, r_edges, box_size)
    else:
        DD = _count_pairs_python(void_positions, void_positions, r_edges, n_bins)
        DR = _count_pairs_python(void_positions, random_positions, r_edges, n_bins)
        RR = _count_pairs_python(random_positions, random_positions, r_edges, n_bins)

    norm_DD = n_voids * (n_voids - 1) / 2
    norm_DR = n_voids * n_random
    norm_RR = n_random * (n_random - 1) / 2

    if xi_estimator == 'LS':
        xi = _compute_xi_ls(DD, DR, RR, norm_DD, norm_DR, norm_RR)
    else:
        xi = _compute_xi_dp(DD, DR)

    error = np.sqrt(DD) / (DD.sum() + 1e-10)

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'xi': xi,
        'error': error,
        'xi_estimator': xi_estimator,
        'xi_type': 'void_void',
        'n_voids': n_voids,
        'n_random': n_random,
        'DD': DD,
        'DR': DR,
        'RR': RR,
        'acceleration': 'corrfunc' if HAS_CORRFUNC else 'python',
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            corrfunc_str = '_cf' if HAS_CORRFUNC else ''
            param_suffix = f"{xi_estimator}{corrfunc_str}_Nr{n_random}"
            save_path = build_analysis_path('VV_xi', finder, mnu, redshift, base_dir, param_suffix)
            ensure_dir_exists(save_path)

        save_analysis_result(
            'VV_xi', finder, mnu, redshift,
            result, base_dir=base_dir, custom_path=save_path
        )

    result['saved_path'] = save_path

    return result


def halo_halo_xi(
    halo_positions: np.ndarray,
    r_edges: Optional[np.ndarray] = None,
    n_random: Optional[int] = None,
    box_size: float = 512.0,
    xi_estimator: str = 'LS',
    seed: Optional[int] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute halo-halo two-point correlation function xi(r).

    Uses Landy-Szalay estimator: xi = (DD - 2DR + RR) / RR
    Uses Corrfunc for O(N log N) pair counting if available.

    Parameters:
        halo_positions: Halo positions (N_halos, 3)
        r_edges: Distance bin edges, default np.linspace(0, 100, 51)
        n_random: Number of random points (default: same as n_halos)
        box_size: Box size in Mpc/h
        xi_estimator: 'LS' (Landy-Szalay) or 'DP' (Davis-Peebles)
        seed: Random seed for reproducibility
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory
        use_corrfunc: Use Corrfunc if available (default: True)

    Returns:
        dict: Xi result dict
    """
    if r_edges is None:
        r_edges = np.linspace(0, 100, 51)

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    n_halos = len(halo_positions)
    if n_random is None:
        n_random = n_halos

    random_positions = compute_random_catalog(n_random, box_size, seed=seed)

    if HAS_CORRFUNC:
        DD = _count_pairs_corrfunc(halo_positions, halo_positions, r_edges, box_size)
        DR = _count_pairs_corrfunc(halo_positions, random_positions, r_edges, box_size)
        RR = _count_pairs_corrfunc(random_positions, random_positions, r_edges, box_size)
    else:
        DD = _count_pairs_python(halo_positions, halo_positions, r_edges, n_bins)
        DR = _count_pairs_python(halo_positions, random_positions, r_edges, n_bins)
        RR = _count_pairs_python(random_positions, random_positions, r_edges, n_bins)

    norm_DD = n_halos * (n_halos - 1) / 2
    norm_DR = n_halos * n_random
    norm_RR = n_random * (n_random - 1) / 2

    if xi_estimator == 'LS':
        xi = _compute_xi_ls(DD, DR, RR, norm_DD, norm_DR, norm_RR)
    else:
        xi = _compute_xi_dp(DD, DR)

    error = np.sqrt(DD) / (DD.sum() + 1e-10)

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'xi': xi,
        'error': error,
        'xi_estimator': xi_estimator,
        'xi_type': 'halo_halo',
        'n_halos': n_halos,
        'n_random': n_random,
        'DD': DD,
        'DR': DR,
        'RR': RR,
        'acceleration': 'corrfunc' if HAS_CORRFUNC else 'python',
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            corrfunc_str = '_cf' if HAS_CORRFUNC else ''
            param_suffix = f"{xi_estimator}{corrfunc_str}_Nr{n_random}"
            save_path = build_analysis_path('HH_xi', finder, mnu, redshift, base_dir, param_suffix)
            ensure_dir_exists(save_path)

        save_analysis_result(
            'HH_xi', finder, mnu, redshift,
            result, base_dir=base_dir, custom_path=save_path
        )

    result['saved_path'] = save_path

    return result


def halo_void_xi(
    halo_positions: np.ndarray,
    void_positions: np.ndarray,
    r_edges: Optional[np.ndarray] = None,
    n_random_halo: Optional[int] = None,
    n_random_void: Optional[int] = None,
    box_size: float = 512.0,
    xi_estimator: str = 'LS',
    seed: Optional[int] = None,
    save: bool = True,
    save_path: Optional[str] = None,
    finder: Optional[str] = None,
    mnu: Optional[float] = None,
    redshift: Optional[float] = None,
    base_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute halo-void cross-correlation function xi(r).

    Uses Landy-Szalay estimator: xi = (DD - 2DR + RR) / RR
    where DD = halo-void pairs, DR = halo-random_void, RR = random_halo-random_void
    Uses Corrfunc for O(N log N) pair counting if available.

    Parameters:
        halo_positions: Halo positions (N_halos, 3)
        void_positions: Void positions (N_voids, 3)
        r_edges: Distance bin edges, default np.linspace(0, 100, 51)
        n_random_halo: Number of random points for halos (default: same as n_halos)
        n_random_void: Number of random points for voids (default: same as n_voids)
        box_size: Box size in Mpc/h
        xi_estimator: 'LS' (Landy-Szalay) or 'DP' (Davis-Peebles)
        seed: Random seed for reproducibility
        save: Whether to save results to file (default: True)
        save_path: Custom save path
        finder: Finder name
        mnu: Neutrino mass
        redshift: Redshift
        base_dir: Base directory
        use_corrfunc: Use Corrfunc if available (default: True)

    Returns:
        dict: Xi result dict
    """
    if r_edges is None:
        r_edges = np.linspace(0, 100, 51)

    r_centers = 0.5 * (r_edges[1:] + r_edges[:-1])
    n_bins = len(r_centers)

    n_halos = len(halo_positions)
    n_voids = len(void_positions)

    if n_random_halo is None:
        n_random_halo = n_halos
    if n_random_void is None:
        n_random_void = n_voids

    random_halo = random_catalog(n_random_halo, box_size, seed=seed)
    random_void = random_catalog(n_random_void, box_size, seed=seed + 1 if seed else None)

    if HAS_CORRFUNC:
        DD = _count_pairs_corrfunc_cross(halo_positions, void_positions, r_edges, box_size)
        DR = _count_pairs_corrfunc_cross(halo_positions, random_void, r_edges, box_size)
        RR = _count_pairs_corrfunc_cross(random_halo, random_void, r_edges, box_size)
    else:
        DD = _count_pairs_python_cross(halo_positions, void_positions, r_edges, n_bins)
        DR = _count_pairs_python_cross(halo_positions, random_void, r_edges, n_bins)
        RR = _count_pairs_python_cross(random_halo, random_void, r_edges, n_bins)

    norm_DD = n_halos * n_voids
    norm_DR = n_random_void * n_halos
    norm_RR = n_random_halo * n_random_void

    if xi_estimator == 'LS':
        xi = _compute_xi_ls(DD, DR, RR, norm_DD, norm_DR, norm_RR)
    else:
        xi = _compute_xi_dp(DD, DR)

    error = np.sqrt(DD) / (DD.sum() + 1e-10)

    result = {
        'r_edges': r_edges,
        'r_centers': r_centers,
        'xi': xi,
        'error': error,
        'xi_estimator': xi_estimator,
        'xi_type': 'halo_void',
        'n_halos': n_halos,
        'n_voids': n_voids,
        'n_random_halo': n_random_halo,
        'n_random_void': n_random_void,
        'DD': DD,
        'DR': DR,
        'RR': RR,
        'acceleration': 'corrfunc' if HAS_CORRFUNC else 'python',
    }

    if finder is not None:
        result['finder'] = finder
    if mnu is not None:
        result['mnu'] = mnu
    if redshift is not None:
        result['redshift'] = redshift

    if save and finder is not None and mnu is not None and redshift is not None:
        if save_path is None:
            corrfunc_str = '_cf' if HAS_CORRFUNC else ''
            param_suffix = f"{xi_estimator}{corrfunc_str}_NrH{n_random_halo}_NrV{n_random_void}"
            save_path = build_analysis_path('VHCF_xi', finder, mnu, redshift, base_dir, param_suffix)
            ensure_dir_exists(save_path)

        save_analysis_result(
            'VHCF_xi', finder, mnu, redshift,
            result, base_dir=base_dir, custom_path=save_path
        )

    result['saved_path'] = save_path

    return result


def _count_pairs_corrfunc(
    positions1: np.ndarray,
    positions2: np.ndarray,
    r_edges: np.ndarray,
    box_size: float,
) -> np.ndarray:
    """
    Count pairs using Corrfunc library (fast).

    Parameters:
        positions1: First set of positions (N1, 3)
        positions2: Second set of positions (N2, 3)
        r_edges: Distance bin edges
        box_size: Box size for periodic boundary

    Returns:
        np.ndarray: Pair counts in each bin
    """
    same_catalog = positions1 is positions2

    if same_catalog:
        autocorr = 1
        n1 = len(positions1)
        np1 = positions1.ctypes.data_as(np.ctypeslib.c_void_p)
        np2 = positions1.ctypes.data_as(np.ctypeslib.c_void_p)
    else:
        autocorr = 0
        np1 = positions1.ctypes.data_as(np.ctypeslib.c_void_p)
        np2 = positions2.ctypes.data_as(np.ctypeslib.c_void_p)

    r_edges_list = r_edges.tolist()

    if same_catalog:
        results = DD(
            bin_ref=0,
            binfile=r_edges_list,
            positions1=positions1,
            positions2=positions1,
            boxsize=box_size,
            output_dir='/tmp',
            verbose=False,
        )
    else:
        results = DDR(
            bin_ref=0,
            binfile=r_edges_list,
            positions1=positions1,
            positions2=positions2,
            boxsize=box_size,
            output_dir='/tmp',
            verbose=False,
        )

    n_bins = len(r_edges) - 1
    counts = np.zeros(n_bins, dtype=np.int64)
    for r in results:
        if r['bin_index'] - 1 < n_bins:
            counts[r['bin_index'] - 1] = r['npairs']

    return counts


def _count_pairs_corrfunc_cross(
    positions1: np.ndarray,
    positions2: np.ndarray,
    r_edges: np.ndarray,
    box_size: float,
) -> np.ndarray:
    """
    Count cross-pairs using Corrfunc library.

    Parameters:
        positions1: First set (N1, 3)
        positions2: Second set (N2, 3)
        r_edges: Distance bin edges
        box_size: Box size

    Returns:
        np.ndarray: Pair counts
    """
    r_edges_list = r_edges.tolist()

    results = DDR(
        bin_ref=0,
        binfile=r_edges_list,
        positions1=positions1,
        positions2=positions2,
        boxsize=box_size,
        output_dir='/tmp',
        verbose=False,
    )

    n_bins = len(r_edges) - 1
    counts = np.zeros(n_bins, dtype=np.int64)
    for r in results:
        if r['bin_index'] - 1 < n_bins:
            counts[r['bin_index'] - 1] = r['npairs']

    return counts


def _count_pairs_python(
    positions1: np.ndarray,
    positions2: np.ndarray,
    r_edges: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """
    Count pairs in distance bins - Pure Python fallback.

    For same catalog: i < j to avoid double counting.
    For cross-correlation: all pairs.

    Parameters:
        positions1: First set (N1, 3)
        positions2: Second set (N2, 3)
        r_edges: Distance bin edges
        n_bins: Number of bins

    Returns:
        np.ndarray: Pair counts
    """
    counts = np.zeros(n_bins, dtype=np.int64)
    same_catalog = positions1 is positions2

    if same_catalog:
        n1 = len(positions1)
        for i in range(n1):
            for j in range(i + 1, n1):
                r_ij = np.linalg.norm(positions1[i] - positions1[j])
                bin_idx = np.searchsorted(r_edges[1:], r_ij)
                if bin_idx < n_bins:
                    counts[bin_idx] += 1
    else:
        n1 = len(positions1)
        n2 = len(positions2)
        for i in range(n1):
            for j in range(n2):
                r_ij = np.linalg.norm(positions1[i] - positions2[j])
                bin_idx = np.searchsorted(r_edges[1:], r_ij)
                if bin_idx < n_bins:
                    counts[bin_idx] += 1

    return counts


def _count_pairs_python_cross(
    positions1: np.ndarray,
    positions2: np.ndarray,
    r_edges: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """
    Count cross-pairs - Pure Python fallback.

    Parameters:
        positions1: First set (N1, 3)
        positions2: Second set (N2, 3)
        r_edges: Distance bin edges
        n_bins: Number of bins

    Returns:
        np.ndarray: Pair counts
    """
    counts = np.zeros(n_bins, dtype=np.int64)
    n1 = len(positions1)
    n2 = len(positions2)

    for i in range(n1):
        for j in range(n2):
            r_ij = np.linalg.norm(positions1[i] - positions2[j])
            bin_idx = np.searchsorted(r_edges[1:], r_ij)
            if bin_idx < n_bins:
                counts[bin_idx] += 1

    return counts


def xi_from_structured(
    structured_data: Dict[str, Any],
    r_edges: Optional[np.ndarray] = None,
    xi_type: str = 'void_void',
    n_random: Optional[int] = None,
    box_size: float = 512.0,
    xi_estimator: str = 'LS',
    seed: Optional[int] = None,
    save_path: Optional[str] = None,
    base_dir: Optional[str] = None,
    use_corrfunc: bool = True,
) -> Dict[str, Any]:
    """
    Compute two-point correlation from structured void data.

    Parameters:
        structured_data: Output from load_structured_void
        r_edges: Distance bin edges
        xi_type: 'void_void', 'halo_halo', or 'halo_void'
        n_random: Number of random points
        box_size: Box size in Mpc/h
        xi_estimator: 'LS' or 'DP'
        seed: Random seed
        save_path: Custom save path
        base_dir: Base directory
        use_corrfunc: Use Corrfunc if available

    Returns:
        dict: Xi result dict
    """
    void_positions = np.column_stack([
        structured_data['x'],
        structured_data['y'],
        structured_data['z'],
    ]).astype(np.float32)

    finder = structured_data.get('finder', '')
    mnu = structured_data.get('mnu', 0.0)
    redshift = structured_data.get('redshift', 0.0)

    if 'halo_pos' in structured_data and xi_type in ('halo_halo', 'halo_void'):
        halo_positions = np.vstack(structured_data['halo_pos']).astype(np.float32)
    else:
        halo_positions = None

    if xi_type == 'void_void':
        return void_void_xi(
            void_positions, r_edges, n_random, box_size,
            xi_estimator, seed, save_path, finder, mnu, redshift, base_dir,
            use_corrfunc
        )
    elif xi_type == 'halo_halo':
        if halo_positions is None:
            raise ValueError("halo_pos not found in structured_data for halo_halo xi")
        return halo_halo_xi(
            halo_positions, r_edges, n_random, box_size,
            xi_estimator, seed, save_path, finder, mnu, redshift, base_dir,
            use_corrfunc
        )
    elif xi_type == 'halo_void':
        if halo_positions is None:
            raise ValueError("halo_pos not found in structured_data for halo_void xi")
        return halo_void_xi(
            halo_positions, void_positions, r_edges, n_random, n_random, box_size,
            xi_estimator, seed, save_path, finder, mnu, redshift, base_dir,
            use_corrfunc
        )
    else:
        raise ValueError(f"Unknown xi_type: {xi_type}. Use 'void_void', 'halo_halo', or 'halo_void'")