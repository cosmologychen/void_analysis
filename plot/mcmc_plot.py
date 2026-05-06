"""
MCMC 拟合结果可视化模块.

提供单曲线拟合图、Corner plot、多曲线对比图等可视化功能。
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any, List


def plot_mcmc_fit(
    fit_result: Dict[str, Any],
    x_data: np.ndarray = None,
    y_data: np.ndarray = None,
    y_err: np.ndarray = None,
    xlabel: str = 'x',
    ylabel: str = 'y',
    title: str = 'MCMC Fit Result',
    show: bool = True,
    save_path: str = None,
    figsize: tuple = (10, 8),
    log_x: bool = False,
    log_y: bool = False,
) -> Optional[plt.Figure]:
    """绘制 MCMC 拟合结果: 数据点 + 最佳拟合 + 置信带 + 残差.

    上半部分: 数据点(误差棒) + 最佳拟合曲线(实线) + 1σ/2σ置信带(阴影)
    下半部分: 残差图 (data / model - 1)

    Parameters:
        fit_result: mcmc_fit() 的返回结果
        x_data: 自变量数据（默认从 fit_result 中获取）
        y_data: 因变量数据（默认从 fit_result 中获取）
        y_err: 误差（可选）
        xlabel: x轴标签
        ylabel: y轴标签
        title: 图标题
        show: 是否显示图形
        save_path: 保存路径（可选）
        figsize: 图形大小
        log_x: x轴是否使用对数刻度
        log_y: y轴是否使用对数刻度

    Returns:
        fig (如果 show=False) 或 None
    """
    if x_data is None:
        x_data = fit_result['x_data']
    if y_data is None:
        y_data = fit_result.get('y_data')
    if y_err is None:
        y_err = fit_result.get('y_err')

    best_fit = fit_result['best_fit_curve']
    bands = fit_result.get('confidence_bands')
    param_names = fit_result['param_names']
    best_params = fit_result['best_params']
    stats = fit_result.get('statistics', {})

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize,
                                    gridspec_kw={'height_ratios': [3, 1]},
                                    sharex=True)

    # 上图: 拟合曲线 + 置信带
    if y_err is not None:
        ax1.errorbar(x_data, y_data, yerr=y_err, fmt='o', color='steelblue',
                     markersize=4, capsize=2, alpha=0.7, label='Data', zorder=3)
    elif y_data is not None:
        ax1.plot(x_data, y_data, 'o', color='steelblue', markersize=4,
                 alpha=0.7, label='Data', zorder=3)

    ax1.plot(x_data, best_fit, '-', color='crimson', linewidth=2,
             label='Best fit', zorder=4)

    if bands is not None:
        if '2sigma' in bands:
            ax1.fill_between(x_data, bands['2sigma'][:, 0], bands['2sigma'][:, 1],
                             color='crimson', alpha=0.15, label=r'$2\sigma$')
        if '1sigma' in bands:
            ax1.fill_between(x_data, bands['1sigma'][:, 0], bands['1sigma'][:, 1],
                             color='crimson', alpha=0.3, label=r'$1\sigma$')

    param_str = ', '.join([f'{name}={best_params[name]:.4g}' for name in param_names])
    ax1.set_title(f'{title}\n{param_str}', fontsize=12)

    if log_x:
        ax1.set_xscale('log')
    if log_y:
        ax1.set_yscale('log')

    ax1.set_ylabel(ylabel, fontsize=12)
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)

    # 下图: 残差
    if y_data is not None:
        residuals = y_data / best_fit - 1.0
        ax2.plot(x_data, residuals, 'o', color='steelblue', markersize=4, alpha=0.7)
        ax2.axhline(y=0, color='crimson', linestyle='--', linewidth=1)
        if y_err is not None:
            ax2.errorbar(x_data, residuals, yerr=y_err / np.abs(best_fit),
                         fmt='none', color='steelblue', capsize=2, alpha=0.5)

    ax2.set_xlabel(xlabel, fontsize=12)
    ax2.set_ylabel('Residual (data/model - 1)', fontsize=10)

    if log_x:
        ax2.set_xscale('log')

    ax2.grid(True, alpha=0.3)

    # 添加统计信息
    if stats:
        stat_str = f"$\\chi^2_{{red}}$={stats.get('chi2_red', np.nan):.3f}"
        ax1.text(0.02, 0.02, stat_str, transform=ax1.transAxes,
                 fontsize=10, verticalalignment='bottom',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
        return None
    else:
        return fig


def plot_corner(
    fit_result: Dict[str, Any],
    truths: Dict[str, float] = None,
    show: bool = True,
    save_path: str = None,
    **corner_kwargs,
) -> Optional[plt.Figure]:
    """绘制参数后验分布的 Corner plot.

    对角线: 1D 边缘后验分布
    非对角线: 2D 联合后验等高线

    Parameters:
        fit_result: mcmc_fit() 的返回结果
        truths: 真实参数值字典 {name: value}（可选，用于标注真实值）
        show: 是否显示图形
        save_path: 保存路径（可选）
        **corner_kwargs: 传递给 corner.corner 的额外参数

    Returns:
        fig (如果 show=False) 或 None
    """
    import corner

    flat_samples = fit_result['param_samples']
    param_names = fit_result['param_names']

    labels = []
    truth_values = None
    if truths is not None:
        truth_values = []
    for name in param_names:
        labels.append(name)
        if truths is not None:
            truth_values.append(truths.get(name, None))

    kwargs = dict(
        labels=labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_kwargs={"fontsize": 12},
        label_kwargs={"fontsize": 12},
    )
    if truth_values is not None and any(v is not None for v in truth_values):
        kwargs['truths'] = truth_values
    kwargs.update(corner_kwargs)

    fig = corner.corner(flat_samples, **kwargs)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
        return None
    else:
        return fig


def plot_multi_fit(
    multi_result: Dict[str, Any],
    show_correlation_matrix: bool = True,
    show_parameter_evolution: bool = True,
    show: bool = True,
    save_path: str = None,
    figsize: tuple = (16, 10),
) -> Optional[plt.Figure]:
    """绘制多曲线 MCMC 拟合对比图.

    包含:
    1. 各曲线最佳拟合对比（左上）
    2. 相关矩阵热图（右上）
    3. 参数演化趋势图（左下）
    4. 合成拟合曲线（右下）

    Parameters:
        multi_result: mcmc_multi_fit() 的返回结果
        show_correlation_matrix: 是否显示相关矩阵热图
        show_parameter_evolution: 是否显示参数演化趋势
        show: 是否显示图形
        save_path: 保存路径（可选）
        figsize: 图形大小

    Returns:
        fig (如果 show=False) 或 None
    """
    import seaborn as sns

    individual_fits = multi_result['individual_fits']
    curve_labels = multi_result['curve_labels']
    corr_matrix = multi_result['correlation_matrix']
    param_names = individual_fits[0]['param_names']
    param_evolution = multi_result['parameter_evolution']
    combined = multi_result['combined_best_fit']

    n_panels = 1 + int(show_correlation_matrix) + int(show_parameter_evolution) + 1
    ncols = 2
    nrows = 2

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)

    # 左上: 各曲线最佳拟合对比
    ax1 = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(individual_fits)))
    for i, fit in enumerate(individual_fits):
        x = fit['x_data']
        y = fit['best_fit_curve']
        ax1.plot(x, y, '-', color=colors[i], linewidth=2, label=curve_labels[i])
        bands = fit.get('confidence_bands')
        if bands and '1sigma' in bands:
            ax1.fill_between(x, bands['1sigma'][:, 0], bands['1sigma'][:, 1],
                             color=colors[i], alpha=0.2)
    ax1.set_title('Individual Best Fits', fontsize=12)
    ax1.set_xlabel('x', fontsize=10)
    ax1.set_ylabel('y', fontsize=10)
    ax1.legend(fontsize=8, loc='best')
    ax1.grid(True, alpha=0.3)

    # 右上: 相关矩阵热图
    ax2 = axes[0, 1]
    if show_correlation_matrix:
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdBu_r',
                    vmin=-1, vmax=1, center=0,
                    xticklabels=curve_labels, yticklabels=curve_labels,
                    ax=ax2, square=True)
        ax2.set_title('Correlation Matrix', fontsize=12)
    else:
        ax2.set_visible(False)

    # 左下: 参数演化趋势
    ax3 = axes[1, 0]
    if show_parameter_evolution:
        x_indices = np.arange(len(curve_labels))
        for name in param_names:
            values = param_evolution[name]
            ax3.plot(x_indices, values, 'o-', label=name, linewidth=2, markersize=8)
        ax3.set_xticks(x_indices)
        ax3.set_xticklabels(curve_labels, rotation=45, ha='right', fontsize=8)
        ax3.set_title('Parameter Evolution', fontsize=12)
        ax3.set_ylabel('Parameter value', fontsize=10)
        ax3.legend(fontsize=8, loc='best')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.set_visible(False)

    # 右下: 合成拟合曲线
    ax4 = axes[1, 1]
    x_combined = combined['x_data']
    y_combined = combined['best_fit_curve']
    ax4.plot(x_combined, y_combined, '-', color='crimson', linewidth=2,
             label='Combined fit')
    for i, fit in enumerate(individual_fits):
        ax4.plot(fit['x_data'], fit['best_fit_curve'], '--', color=colors[i],
                 alpha=0.5, linewidth=1, label=curve_labels[i])
    ax4.set_title('Combined Best Fit', fontsize=12)
    ax4.set_xlabel('x', fontsize=10)
    ax4.set_ylabel('y', fontsize=10)
    ax4.legend(fontsize=8, loc='best')
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f'Multi-curve MCMC Fit: {multi_result["model_name"]}',
                 fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    if show:
        plt.show()
        return None
    else:
        return fig
