"""
Two-point correlation function plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any


def plot_void_halo_xi(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
    fit_bao: bool = False,
) -> None:
    """
    Plot void-halo two-point correlation function.

    Parameters:
        data: xi data from compute_void_halo_xi
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
        fit_bao: Whether to fit BAO signal
    """
    r_centers = data['r_centers']
    xi = data['xi']
    error = data.get('error', None)

    fig, ax = plt.subplots(figsize=figsize)

    if error is not None:
        ax.errorbar(r_centers, xi, yerr=error, fmt='o', markersize=5,
                   capsize=2, alpha=0.7)
    else:
        ax.plot(r_centers, xi, 'o-', markersize=5)

    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

    if fit_bao:
        from scipy.optimize import curve_fit

        def bao_model(r, r_s, sigma):
            return np.exp(-0.5 * ((r - r_s) / sigma)**2)

        try:
            popt, _ = curve_fit(bao_model, r_centers, xi,
                               p0=[110, 20],
                               bounds=([50, 5], [200, 50]))
            r_fit = np.linspace(50, 150, 100)
            ax.plot(r_fit, bao_model(r_fit, *popt), 'r--',
                   label=f'BAO fit: r_s={popt[0]:.1f}')
            ax.legend()
        except Exception:
            pass

    ax.set_xlabel(r'$r$ [Mpc/h]', fontsize=12)
    ax.set_ylabel(r'$\xi(r)$', fontsize=12)
    ax.set_title('Void-Halo Two-Point Correlation Function', fontsize=14)
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_xi_comparison(
    data_list: list,
    labels: list,
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Compare two-point correlation functions from multiple samples.

    Parameters:
        data_list: List of xi data
        labels: Labels for each sample
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0, 1, len(data_list)))

    for i, (data, label) in enumerate(zip(data_list, labels)):
        r_centers = data['r_centers']
        xi = data['xi']

        ax.plot(r_centers, xi, color=colors[i],
               linewidth=2, label=label, marker='o', markersize=4)

    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel(r'$r$ [Mpc/h]', fontsize=12)
    ax.set_ylabel(r'$\xi(r)$', fontsize=12)
    ax.set_title('Void-Halo Two-Point Correlation Function Comparison', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)
