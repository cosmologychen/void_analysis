"""
Void size function plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any


def plot_size_function(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Plot void size function.

    Parameters:
        data: Size function data from compute_void_size_function
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    r_centers = data['r_centers']
    n_R = data['n_R']

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(r_centers, r_centers**2 * n_R, 'b-', linewidth=2)

    ax.set_xlabel(r'$R_{void}$ [Mpc/h]', fontsize=12)
    ax.set_ylabel(r'$R^2 n(R)$ [Mpc/h$^2$]', fontsize=12)
    ax.set_title('Void Size Function', fontsize=14)
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_size_function_comparison(
    data_list: list,
    labels: list,
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Compare size functions from multiple samples.

    Parameters:
        data_list: List of size function data
        labels: Labels for each sample
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.viridis(np.linspace(0, 1, len(data_list)))

    for i, (data, label) in enumerate(zip(data_list, labels)):
        r_centers = data['r_centers']
        n_R = data['n_R']

        ax.plot(r_centers, r_centers**2 * n_R, color=colors[i],
               linewidth=2, label=label)

    ax.set_xlabel(r'$R_{void}$ [Mpc/h]', fontsize=12)
    ax.set_ylabel(r'$R^2 n(R)$ [Mpc/h$^2$]', fontsize=12)
    ax.set_title('Void Size Function Comparison', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)
