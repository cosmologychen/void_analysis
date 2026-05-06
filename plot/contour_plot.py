"""
Void density contour plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any


def plot_void_density_contour(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Plot void density contour profile.

    Parameters:
        data: Density contour data from compute_void_density_contour
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    radius_multiples = data['radius_multiples']
    radius_center = (radius_multiples[1:]+radius_multiples[:-1])/2
    mean_density = data['mean_density']

    mean_profile = np.mean(mean_density, axis=0)
    std_profile = np.std(mean_density, axis=0)

    fig, ax = plt.subplots(figsize=figsize)

    ax.fill_between(radius_center, mean_profile - std_profile, mean_profile + std_profile,
                   alpha=0.3, label='±1σ')
    ax.plot(radius_center, mean_profile, 'b-', linewidth=2, label='Mean')

    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel(r'$R / R_{void}$', fontsize=12)
    ax.set_ylabel(r'$\delta$', fontsize=12)
    ax.set_title('Void Density Profile', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_contour_comparison(
    data_list: list,
    labels: list,
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Compare density contours from multiple samples.

    Parameters:
        data_list: List of density contour data
        labels: Labels for each sample
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0, 1, len(data_list)))

    for i, (data, label) in enumerate(zip(data_list, labels)):
        radius_multiples = data['radius_multiples']
        mean_density = data['mean_density']
        mean_profile = np.mean(mean_density, axis=0)

        ax.plot(radius_multiples, mean_profile, color=colors[i],
               linewidth=2, label=label)

    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel(r'$R / R_{void}$', fontsize=12)
    ax.set_ylabel(r'$\delta$', fontsize=12)
    ax.set_title('Void Density Profile Comparison', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)
