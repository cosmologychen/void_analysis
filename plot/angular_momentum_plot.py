"""
Angular momentum plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any, Union


def plot_angular_momentum(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (12, 5),
    bins: Union[int, np.ndarray] = 50,
) -> None:
    """
    Plot angular momentum distribution.

    Parameters:
        data: Angular momentum data from compute_void_angular_momentum
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
        bins: Number of bins (int) or bin edges (array) for histograms
    """
    L_mag = data['L_mag']
    L_norm = data['L_norm']
    weighted = data.get('weighted', True)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].hist(L_mag, bins=bins, alpha=0.7, edgecolor='black')
    axes[0].set_xlabel(r'$|L|$', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    weight_str = '(weighted)' if weighted else '(unweighted)'
    axes[0].set_title(f'Angular Momentum Magnitude {weight_str}', fontsize=12)
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(L_norm[:, 0], bins=bins, alpha=0.7, edgecolor='black', label='Lx')
    axes[1].hist(L_norm[:, 1], bins=bins, alpha=0.5, edgecolor='black', label='Ly')
    axes[1].hist(L_norm[:, 2], bins=bins, alpha=0.3, edgecolor='black', label='Lz')
    axes[1].set_xlabel(r'$L_i / |L|$', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].set_title('Angular Momentum Direction Components', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)

    # 计算角动量方向的各向同性检验
    isotropy_result = plot_am_direction_isotropy(data, show=False, bins=bins)
    print("\n=== 角动量方向各向同性检验 ===")
    print(f"空洞数量: {isotropy_result['n_samples']}")
    print(f"总 χ² 统计量: {isotropy_result['chi2_total']:.2f}")
    print(f"p值 (可信度): {isotropy_result['p_total']:.4f}")
    print(f"各向同性假设: {'通过' if isotropy_result['is_isotropic'] else '拒绝'}")
    print(f"95% 置信水平下{'符合' if isotropy_result['is_isotropic'] else '不符合'}各向同性")
    print("==========================")


def plot_am_direction_isotropy(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (15, 5),
    bins: Union[int, np.ndarray] = 30,
) -> Dict[str, Any]:
    """
    Plot angular momentum direction distribution and test isotropy.

    Tests whether angular momentum directions are uniformly distributed
    across the sphere using chi-squared test.

    Parameters:
        data: Angular momentum data from compute_void_angular_momentum
        save_path: Path to save figure
        show: Whether to display the plot
        bins: Number of bins (int) or bin edges (array) for histograms

    Returns:
        dict: isotropy test results {
            'chi2': chi-squared statistic,
            'p_value': p-value,
            'is_isotropic': True if p_value > 0.05,
        }
    """
    from scipy import stats

    L_norm = data['L_norm']

    # 处理 bins 参数
    if isinstance(bins, int):
        n_bins = bins
    else:
        n_bins = len(bins) - 1  # 对于数组，bin 数量是边数减一

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    axes[0].hist(L_norm[:, 0], bins=bins, alpha=0.7, edgecolor='black', density=True)
    axes[0].axhline(0.5, color='r', linestyle='--', label='Uniform')
    axes[0].set_xlabel(r'$L_x / |L|$', fontsize=12)
    axes[0].set_ylabel('Density', fontsize=12)
    axes[0].set_title('x-component Distribution', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(L_norm[:, 1], bins=bins, alpha=0.7, edgecolor='black', density=True)
    axes[1].axhline(0.5, color='r', linestyle='--', label='Uniform')
    axes[1].set_xlabel(r'$L_y / |L|$', fontsize=12)
    axes[1].set_ylabel('Density', fontsize=12)
    axes[1].set_title('y-component Distribution', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(L_norm[:, 2], bins=bins, alpha=0.7, edgecolor='black', density=True)
    axes[2].axhline(0.5, color='r', linestyle='--', label='Uniform')
    axes[2].set_xlabel(r'$L_z / |L|$', fontsize=12)
    axes[2].set_ylabel('Density', fontsize=12)
    axes[2].set_title('z-component Distribution', fontsize=12)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)

    chi2_x, p_x = stats.chisquare(np.histogram(L_norm[:, 0], bins=bins)[0])
    chi2_y, p_y = stats.chisquare(np.histogram(L_norm[:, 1], bins=bins)[0])
    chi2_z, p_z = stats.chisquare(np.histogram(L_norm[:, 2], bins=bins)[0])

    n = len(L_norm)
    expected = n / n_bins

    obs_x, _ = np.histogram(L_norm[:, 0], bins=bins)
    obs_y, _ = np.histogram(L_norm[:, 1], bins=bins)
    obs_z, _ = np.histogram(L_norm[:, 2], bins=bins)

    chi2_x = np.sum((obs_x - expected)**2 / expected)
    chi2_y = np.sum((obs_y - expected)**2 / expected)
    chi2_z = np.sum((obs_z - expected)**2 / expected)

    chi2_total = chi2_x + chi2_y + chi2_z
    df = 3 * n_bins - 3  # 自由度 = 3 * (n_bins - 1)
    p_total = stats.chi2.sf(chi2_total, df=df)

    result = {
        'chi2_x': chi2_x,
        'chi2_y': chi2_y,
        'chi2_z': chi2_z,
        'chi2_total': chi2_total,
        'p_x': stats.chi2.sf(chi2_x, df=n_bins-1),
        'p_y': stats.chi2.sf(chi2_y, df=n_bins-1),
        'p_z': stats.chi2.sf(chi2_z, df=n_bins-1),
        'p_total': p_total,
        'is_isotropic': p_total > 0.05,
        'n_samples': n,
        'n_bins': n_bins,
    }

    return result


def plot_am_distance_correlation(
    data: Dict[str, Any],
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: tuple = (10, 6),
) -> None:
    """
    Plot angular momentum vs distance correlation.

    Parameters:
        data: AM-distance correlation data
        save_path: Path to save figure
        show: Whether to display the plot
        figsize: Figure size
    """
    r_centers = data['r_centers']
    cos_angle = data['cos_angle']

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(r_centers, cos_angle, 'b-', linewidth=2)
    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)

    ax.set_xlabel(r'$r$ [Mpc/h]', fontsize=12)
    ax.set_ylabel(r'$\langle \cos \theta_{ij} \rangle$', fontsize=12)
    ax.set_title('Angular Momentum Alignment vs Separation', fontsize=14)
    ax.grid(True, alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
    else:
        plt.close(fig)
