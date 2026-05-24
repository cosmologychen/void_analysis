"""
Void Size Function (VSF) module.

Computes the differential number density dn/dR of voids as a function of radius.
"""

import numpy as np
from typing import Optional, Dict, Any


def void_size_function(
    void_catalog: Dict[str, Any],
    box_size: float,
    n_bins: int = 20,
    R_min: Optional[float] = None,
    R_max: Optional[float] = None,
    log_bins: bool = False,
) -> Dict[str, Any]:
    """
    Compute the Void Size Function (VSF): differential number density dn/dR.

    Parameters
    ----------
    void_catalog : dict
        Void catalog dict containing 'radius' key (e.g. from load_structured_void()).
    box_size : float
        Simulation box size in Mpc/h. Used to compute volume V = box_size^3.
    n_bins : int, optional
        Number of radius bins. Default: 20.
    R_min : float, optional
        Lower edge of the first bin (Mpc/h). Defaults to radii.min().
    R_max : float, optional
        Upper edge of the last bin (Mpc/h). Defaults to radii.max().
    log_bins : bool, optional
        If True, use logarithmically spaced bins. Default: False (linear).

    Returns
    -------
    dict with keys:
        r_edges   : (n_bins+1,) array  bin edges (Mpc/h)
        r_centers : (n_bins,)   array  bin centers (Mpc/h)
        r_widths  : (n_bins,)   array  bin widths ΔR (Mpc/h)
        n_count   : (n_bins,)   array  raw void count per bin
        dn_dR     : (n_bins,)   array  differential number density [(h/Mpc)^4]
        dn_dR_err : (n_bins,)   array  Poisson error on dn/dR [(h/Mpc)^4]
        n_density : float       total void number density [1/(Mpc/h)^3]
        n_total   : int         total void count used
        box_size  : float       box size used
        volume    : float       box volume (Mpc/h)^3
    """
    radii = np.asarray(void_catalog['radius'], dtype=np.float64)

    r_lo = float(R_min) if R_min is not None else radii.min()
    r_hi = float(R_max) if R_max is not None else radii.max()

    # 半开区间截断（与 R_min/R_max 筛选一致）
    mask = (radii >= r_lo) & (radii <= r_hi)
    radii_sel = radii[mask]

    if log_bins:
        r_edges = np.logspace(np.log10(r_lo), np.log10(r_hi), n_bins + 1)
    else:
        r_edges = np.linspace(r_lo, r_hi, n_bins + 1)

    r_widths  = np.diff(r_edges)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

    n_count, _ = np.histogram(radii_sel, bins=r_edges)
    n_count = n_count.astype(np.float64)

    volume   = box_size ** 3
    dn_dR     = n_count / (volume * r_widths)
    dn_dR_err = np.sqrt(n_count) / (volume * r_widths)

    return {
        'r_edges'   : r_edges,
        'r_centers' : r_centers,
        'r_widths'  : r_widths,
        'n_count'   : n_count,
        'dn_dR'     : dn_dR,
        'dn_dR_err' : dn_dR_err,
        'n_density' : len(radii_sel) / volume,
        'n_total'   : int(mask.sum()),
        'box_size'  : box_size,
        'volume'    : volume,
    }
