"""
MCMC 拟合分析模块.

使用 emcee 进行贝叶斯参数估计，支持单曲线和多曲线拟合。
预定义宇宙学常用模型，也支持自定义模型函数。

模块同时支持两种使用模式：
- single-run: 用于快速测试、debug、单个模拟分析。
  g(r) 来自单个模拟，协方差来自 void-to-void scatter 或 jackknife。
- ensemble: 用于多个同参数独立模拟的平均统计量和协方差估计。
  g_runs.shape = (n_runs, n_bins)，拟合的是 ensemble mean g_mean，
  应使用 cov_mean = cov_runs / n_runs 作为 MCMC 输入。

模型函数统一接口: model_func(r, **params)
  param_names 决定从 MCMC 参数向量到关键字参数的映射。

Abbreviation: MCMC (Markov Chain Monte Carlo)
Full name: mcmc_fit
"""

import os
import numpy as np
from typing import Optional, Dict, Any, List, Callable, Tuple
from scipy.special import gamma as gamma_func


# ============================================================================
# 预定义模型库
# ============================================================================

def _gamma_distribution(x, k, theta):
    """广义 Gamma 分布，用于角动量/自旋分布拟合.

    公式: f(x) = x^(k-1) * exp(-x/theta) / (theta^k * Gamma(k))
    参数:
        k: 形状参数 (无量纲)
        theta: 尺度参数 (与x同单位)
    适用: 角动量大小分布、自旋参数分布
    来源: arXiv:2501.09476v2
    """
    return x**(k - 1) * np.exp(-x / theta) / (theta**k * gamma_func(k))


def _power_law_exponential(x, A, alpha, R_c):
    """幂律+指数截断模型，用于空洞大小函数拟合.

    公式: f(x) = A * (x/R_c)^alpha * exp(-x/R_c)
    参数:
        A: 归一化振幅 (无量纲)
        alpha: 幂律指数 (无量纲, 通常为负)
        R_c: 截断半径 (Mpc/h)
    适用: 空洞大小函数 (VSF)
    来源: Sheth & van de Weygaert (2004)
    """
    return A * (x / R_c)**alpha * np.exp(-x / R_c)


def _density_profile(r, delta_0, beta):
    """空洞密度轮廓幂律模型.

    公式: delta(r) = delta_0 * r^(-beta)
    参数:
        delta_0: 中心密度对比 (无量纲, 通常为负)
        beta: 幂律指数 (无量纲, 通常 > 0)
    适用: 空洞密度轮廓 (VDP)
    来源: Hamaus et al. (2014)
    """
    return delta_0 * r**(-beta)


def _correlation_function(r, xi_0, r_0, gamma):
    """两体相关函数幂律模型.

    公式: xi(r) = xi_0 * (r/r_0)^(-gamma)
    参数:
        xi_0: 参考距离处相关强度 (无量纲)
        r_0: 参考距离 (Mpc/h)
        gamma: 相关指数 (无量纲, 通常 ~1.2-1.8)
    适用: 空洞-暗物质相关函数 (VHCF)
    来源: Peebles (1980)
    """
    return xi_0 * (r / r_0)**(-gamma)


def model_VDP(x, A, mu, sigma):
    """VDP 模型.

    公式: f(x) = A * (1 - exp(-mu * x**2) + b * x**2 * exp(-sigma * x**2))
    参数:
        A: 振幅
        mu: 峰/谷位置
        sigma: 宽度参数 (必须 > 0)
    适用: 经验型 VDP 曲线拟合
    """
    b = 2*mu/(2*sigma-2) * np.exp(sigma-mu)
    return A*( - np.exp(-mu * x**2) + b * x**2 * np.exp(-sigma * x**2))
    


def _hamaus_profile(r, delta_c, r_s, alpha, beta):
    """Hamaus et al. (2014) 空洞密度轮廓模型.

    公式: delta(r) = delta_c * (1 - (r/r_s)^alpha) / (1 + r^beta)
    r_v=1 (归一化坐标下补偿脊位于 void 边界), r_s 单位为 R_void.
    来源: Hamaus et al. (2014), arXiv:1403.5849
    """
    return delta_c * (1.0 - (r / r_s)**alpha) / (1.0 + r**beta)


def _hamaus_degenerate(r, delta_c, r_s):
    """Hamaus 退化版: α、β 由 r_s 确定，仅 δ_c、r_s 自由.

    α(r_s) = -2(r_s - 2)
    β(r_s) = 17.5*r_s - 6.5  (r_s < 0.91)
    β(r_s) = -9.5*r_s + 18.4 (r_s >= 0.91)
    来源: Hamaus et al. (2014), arXiv:1403.5849
    """
    alpha = -2.0 * (r_s - 2.0)
    if r_s < 0.91:
        beta = 17.5 * r_s - 6.5
    else:
        beta = -9.5 * r_s + 18.4
    return _hamaus_profile(r, delta_c, r_s, alpha, beta)


def _schechter_function(x, phi_star, x_star, alpha):
    """Schechter 函数，用于大小/光度分布拟合.

    公式: f(x) = phi_star * (x/x_star)^alpha * exp(-x/x_star)
    参数:
        phi_star: 特征数密度 ((Mpc/h)^-3)
        x_star: 特征尺度 (Mpc/h)
        alpha: 暗端斜率 (无量纲)
    适用: 空洞大小函数、光度函数
    来源: Schechter (1976)
    """
    return phi_star * (x / x_star)**alpha * np.exp(-x / x_star)


MODELS = {
    'gamma_distribution': {
        'func': _gamma_distribution,
        'params': ['k', 'theta'],
        'priors': {'k': (0.5, 10.0), 'theta': (0.01, 10.0)},
        'description': 'Gamma distribution for spin/angular momentum',
    },
    'power_law_exponential': {
        'func': _power_law_exponential,
        'params': ['A', 'alpha', 'R_c'],
        'priors': {'A': (-10.0, 0.0), 'alpha': (-3.0, 0.0), 'R_c': (5.0, 50.0)},
        'description': 'Power-law with exponential cutoff for VSF',
    },
    'density_profile': {
        'func': _density_profile,
        'params': ['delta_0', 'beta'],
        'priors': {'delta_0': (-2.0, 0.0), 'beta': (0.0, 3.0)},
        'description': 'Void density profile power-law',
    },
    'correlation_function': {
        'func': _correlation_function,
        'params': ['xi_0', 'r_0', 'gamma'],
        'priors': {'xi_0': (0.01, 100.0), 'r_0': (1.0, 50.0), 'gamma': (0.5, 3.0)},
        'description': 'Two-point correlation function power-law',
    },
    'schechter_function': {
        'func': _schechter_function,
        'params': ['phi_star', 'x_star', 'alpha'],
        'priors': {'phi_star': (1e-8, 1e-2), 'x_star': (5.0, 50.0), 'alpha': (-3.0, 0.0)},
        'description': 'Schechter function for size/luminosity distribution',
    },
    'VDP': {
        'func': model_VDP,
        'params': ['A', 'mu', 'sigma'],
        'priors': {'A': (0.5, 1.0), 'mu': (2.0, 5.0), 'sigma': (0.0, 4.0)},
        'description': 'Gaussian-like empirical model for VDP',
    },
    'hamaus': {
        'func': _hamaus_profile,
        'params': ['delta_c', 'r_s', 'alpha', 'beta'],
        'priors': {
            'delta_c': (-1.0, 0.0),
            'r_s': (1.0, 10.0),
            'alpha': (0.1, 20.0),
            'beta': (0.1, 20.0),
        },
        'description': 'Hamaus et al. (2014) void density profile (r_v=1)',
    },
    'hamaus_degenerate': {
        'func': _hamaus_degenerate,
        'params': ['delta_c', 'r_s'],
        'priors': {
            'delta_c': (-1.0, 0.0),
            'r_s': (1.0, 10.0),
        },
        'description': 'Hamaus degenerate: α(r_s), β(r_s), only δ_c and r_s free',
    },
}


# ============================================================================
# 内部辅助函数
# ============================================================================

def _resolve_model(model_func, model_name, param_names, param_priors):
    """解析模型定义，统一处理预定义模型和自定义模型.

    优先级: model_func > model_name
    如果提供了 model_name，从 MODELS 字典中获取模型定义。
    param_names 和 param_priors 可以覆盖预定义值。
    """
    if model_func is not None:
        if param_names is None:
            raise ValueError("自定义模型必须提供 param_names")
        if param_priors is None:
            raise ValueError("自定义模型必须提供 param_priors")
        return model_func, param_names, param_priors

    if model_name is None:
        raise ValueError("必须提供 model_func 或 model_name")

    if model_name not in MODELS:
        available = list(MODELS.keys())
        raise ValueError(f"未知模型 '{model_name}'，可用模型: {available}")

    model_def = MODELS[model_name]
    func = model_def['func']
    names = param_names if param_names is not None else model_def['params']
    priors = dict(model_def['priors'])
    if param_priors is not None:
        priors.update(param_priors)

    return func, names, priors


def _log_prior(theta, param_names, param_priors):
    """均匀先验的对数概率.

    参数在先验范围内返回 0，否则返回 -inf。
    """
    for i, name in enumerate(param_names):
        low, high = param_priors[name]
        if theta[i] < low or theta[i] > high:
            return -np.inf
    return 0.0


def _log_likelihood(theta, x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names):
    """高斯似然函数的对数.

    支持:
    1. 精度矩阵 (inv_cov)
    2. 协方差矩阵 (cov_matrix)
    3. 对角线误差 (y_err)

    注意: Hartlap 修正应在 inv_cov 中已完成，此处不再重复修正。
    """
    try:
        params = {name: theta[i] for i, name in enumerate(param_names)}
        model_vals = model_func(x_data, **params)
    except (ValueError, RuntimeWarning, FloatingPointError):
        return -np.inf

    if np.any(np.isnan(model_vals)) or np.any(np.isinf(model_vals)):
        return -np.inf

    residuals = y_data - model_vals

    # 1. 矩阵形式似然 (Mahalanobis distance)
    if inv_cov is not None or cov_matrix is not None:
        if inv_cov is None:
            inv_cov = np.linalg.pinv(cov_matrix)
        chi2 = np.dot(residuals, np.dot(inv_cov, residuals))
        return -0.5 * chi2

    # 2. 对角线形式似然 (独立误差假设)
    if y_err is not None:
        sigma2 = y_err**2
    else:
        sigma2 = np.ones_like(residuals)

    return -0.5 * np.sum(residuals**2 / sigma2)


def _log_posterior(theta, x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names, param_priors):
    """后验概率的对数 = log_prior + log_likelihood."""
    lp = _log_prior(theta, param_names, param_priors)
    if not np.isfinite(lp):
        return -np.inf
    ll = _log_likelihood(theta, x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names)
    return lp + ll


def _compute_confidence_bands(sampler, model_func, param_names, x_data,
                              n_samples=500, percentiles=None):
    """从后验采样中计算拟合曲线的置信带."""
    if percentiles is None:
        percentiles = [16, 84, 2.5, 97.5]

    flat_samples = sampler.get_chain(discard=True, flat=True)
    indices = np.random.choice(len(flat_samples), size=min(n_samples, len(flat_samples)),
                               replace=False)
    curves = np.zeros((len(indices), len(x_data)))

    for i, idx in enumerate(indices):
        params = {name: flat_samples[idx, j] for j, name in enumerate(param_names)}
        try:
            curves[i] = model_func(x_data, **params)
        except (ValueError, RuntimeWarning):
            curves[i] = np.nan

    valid = ~np.any(np.isnan(curves), axis=1)
    curves = curves[valid]

    if len(curves) == 0:
        return None

    bands = {}
    p16, p84 = np.percentile(curves, [16, 84], axis=0)
    p2_5, p97_5 = np.percentile(curves, [2.5, 97.5], axis=0)
    bands['1sigma'] = np.column_stack([p16, p84])
    bands['2sigma'] = np.column_stack([p2_5, p97_5])
    bands['median'] = np.median(curves, axis=0)

    return bands


def _compute_statistics(sampler, x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names):
    """计算拟合统计量: 约化卡方、BIC、AIC."""
    flat_samples = sampler.get_chain(discard=True, flat=True)
    median_params = np.median(flat_samples, axis=0)
    params = {name: median_params[i] for i, name in enumerate(param_names)}

    try:
        model_vals = model_func(x_data, **params)
    except (ValueError, RuntimeWarning):
        return {'chi2_red': np.nan, 'bic': np.nan, 'aic': np.nan}

    n_data = len(x_data)
    n_params = len(param_names)
    residuals = y_data - model_vals

    if inv_cov is not None or cov_matrix is not None:
        if inv_cov is None:
            inv_cov = np.linalg.pinv(cov_matrix)
        chi2 = np.dot(residuals, np.dot(inv_cov, residuals))
    elif y_err is not None:
        chi2 = np.sum((residuals / y_err)**2)
    else:
        chi2 = np.sum(residuals**2)

    chi2_red = chi2 / max(n_data - n_params, 1)
    log_likelihood_max = -0.5 * chi2
    bic = n_params * np.log(n_data) - 2 * log_likelihood_max
    aic = 2 * n_params - 2 * log_likelihood_max

    return {'chi2_red': chi2_red, 'bic': bic, 'aic': aic}


# ============================================================================
# 核心 MCMC 拟合函数
# ============================================================================

def mcmc_fit(
    x_data: np.ndarray,
    y_data: np.ndarray,
    y_err: np.ndarray = None,
    cov_matrix: np.ndarray = None,
    inv_cov: np.ndarray = None,
    model_func: Callable = None,
    model_name: str = None,
    param_names: List[str] = None,
    param_priors: Dict[str, tuple] = None,
    n_walkers: int = 32,
    n_steps: int = 2000,
    n_burn: int = 500,
    progress: bool = True,
    seed: int = None,
    initial_guess: np.ndarray = None,
    initial_scatter = None,
    pool = None,
) -> Dict[str, Any]:
    """使用 emcee 进行贝叶斯参数估计.

    协方差处理（Hartlap、shrinkage、求逆）应在 compute_jackknife_covariance()
    中完成，此处只接收最终的 inv_cov 或 cov_matrix。

    Parameters:
        x_data: 自变量数组
        y_data: 因变量数组（建议用 full_sample_profile）
        y_err: 对角线误差（与 cov_matrix/inv_cov 互斥）
        cov_matrix: 协方差矩阵（与 inv_cov 互斥，fallback 用 pinv）
        inv_cov: 精度矩阵（优先使用，应已含 Hartlap 修正）
        model_func: 模型函数 f(x, **params)
        model_name: 预定义模型名称
        param_names: 参数名列表
        param_priors: 参数先验范围 {name: (low, high)}
        n_walkers: walker 数量
        n_steps: MCMC 步数
        n_burn: burn-in 步数
        progress: 是否显示进度条
        seed: 随机种子
        initial_guess: walker 初始中心位置，shape (n_params,)。
            None 时从先验范围均匀采样。
        initial_scatter: walker 初始散布。标量、数组 (n_params,)、或
            {param_name: scatter} 字典。None 时取先验范围的 1%。
    """
    import emcee

    model_func, param_names, param_priors = _resolve_model(
        model_func, model_name, param_names, param_priors
    )

    resolved_model_name = model_name or 'custom'

    x_data = np.asarray(x_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    if y_err is not None:
        y_err = np.asarray(y_err, dtype=np.float64)

    if inv_cov is None and cov_matrix is not None:
        inv_cov = np.linalg.pinv(cov_matrix)

    n_params = len(param_names)

    if seed is not None:
        np.random.seed(seed)

    # Walker 初始化
    if initial_guess is not None:
        initial_guess = np.asarray(initial_guess, dtype=np.float64)
        if len(initial_guess) != n_params:
            raise ValueError(f'initial_guess length ({len(initial_guess)}) != n_params ({n_params})')

        # 解析 initial_scatter
        if initial_scatter is None:
            scatter_arr = np.zeros(n_params)
            for i, name in enumerate(param_names):
                low, high = param_priors[name]
                scatter_arr[i] = (high - low) * 0.01
        elif isinstance(initial_scatter, dict):
            scatter_arr = np.zeros(n_params)
            for i, name in enumerate(param_names):
                scatter_arr[i] = initial_scatter.get(name, (param_priors[name][1] - param_priors[name][0]) * 0.01)
        else:
            scatter_arr = np.broadcast_to(np.asarray(initial_scatter, dtype=np.float64), (n_params,)).copy()

        p0 = np.zeros((n_walkers, n_params))
        for i in range(n_params):
            low, high = param_priors[param_names[i]]
            p0[:, i] = initial_guess[i] + scatter_arr[i] * np.random.randn(n_walkers)
            # 越界重采样，避免 walker 堆在先验边界上
            out_of_bounds = (p0[:, i] < low) | (p0[:, i] > high)
            max_iter = 1000
            iter_count = 0
            while np.any(out_of_bounds) and iter_count < max_iter:
                n_resample = np.sum(out_of_bounds)
                p0[out_of_bounds, i] = initial_guess[i] + scatter_arr[i] * np.random.randn(n_resample)
                out_of_bounds = (p0[:, i] < low) | (p0[:, i] > high)
                iter_count += 1
            if np.any(out_of_bounds):
                print(f"Warning: {np.sum(out_of_bounds)} walkers for param '{param_names[i]}' "
                      f"could not be placed within prior [{low}, {high}] after {max_iter} iterations. Clipping remaining.")
                p0[out_of_bounds, i] = np.clip(p0[out_of_bounds, i], low, high)
    else:
        p0 = np.zeros((n_walkers, n_params))
        for i, name in enumerate(param_names):
            low, high = param_priors[name]
            p0[:, i] = np.random.uniform(low, high, n_walkers)

    sampler = emcee.EnsembleSampler(
        n_walkers, n_params, _log_posterior,
        args=(x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names, param_priors),
        pool=pool,
    )

    sampler.run_mcmc(p0, n_steps, progress=progress)

    flat_samples = sampler.get_chain(discard=n_burn, flat=True)
    log_probs = sampler.get_log_prob(discard=n_burn, flat=True)

    # --- 1. median_params: posterior percentile 中位数 ---
    median_params = {}
    params_err = {}
    for i, name in enumerate(param_names):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        median_params[name] = mcmc[1]
        params_err[name] = (mcmc[1] - mcmc[0], mcmc[2] - mcmc[1])

    median_curve = model_func(x_data, **median_params)

    # --- 2. map_params: 最大后验概率点 ---
    map_idx = np.argmax(log_probs)
    map_params = {name: flat_samples[map_idx, i] for i, name in enumerate(param_names)}
    map_curve = model_func(x_data, **map_params)

    # --- 3. best_fit_params: 最小 chi2 / 最大 likelihood ---
    chi2_values = -2.0 * log_probs
    best_fit_idx = np.argmin(chi2_values)
    best_fit_params = {name: flat_samples[best_fit_idx, i] for i, name in enumerate(param_names)}
    best_fit_curve = model_func(x_data, **best_fit_params)
    chi2_min = float(chi2_values[best_fit_idx])

    n_data = len(x_data)
    n_params = len(param_names)
    dof = n_data - n_params
    reduced_chi2 = chi2_min / max(dof, 1)

    confidence_bands = _compute_confidence_bands(
        sampler, model_func, param_names, x_data
    )

    statistics = _compute_statistics(
        sampler, x_data, y_data, y_err, cov_matrix, inv_cov, model_func, param_names
    )

    # MCMC 诊断
    acceptance_fraction = np.mean(sampler.acceptance_fraction)
    acceptance_fraction_per_walker = sampler.acceptance_fraction

    autocorr_time = None
    n_effective_samples = None
    try:
        autocorr_time = sampler.get_autocorr_time(quiet=True)
        n_effective_samples = int(len(flat_samples) / np.max(autocorr_time))
    except Exception:
        pass

    n_finite_samples = int(np.sum(np.isfinite(log_probs)))

    diagnostics = {
        'acceptance_fraction': float(acceptance_fraction),
        'acceptance_fraction_per_walker': acceptance_fraction_per_walker,
        'acceptance_ok': 0.2 <= acceptance_fraction <= 0.5,
        'autocorr_time': autocorr_time,
        'n_effective_samples': n_effective_samples,
        'max_log_prob': float(log_probs[map_idx]),
        'n_finite_samples': n_finite_samples,
    }

    return {
        'fit_type': 'single',
        'model_name': resolved_model_name,
        # median (posterior 中位数)
        'median_params': median_params,
        'median_curve': median_curve,
        'params_err': params_err,
        # MAP (最大后验概率)
        'map_params': map_params,
        'map_curve': map_curve,
        # best fit (最小 chi2 / 最大 likelihood)
        'best_fit_params': best_fit_params,
        'best_fit_curve': best_fit_curve,
        # chi2 诊断
        'chi2_min': chi2_min,
        'reduced_chi2': reduced_chi2,
        'dof': dof,
        # 其他
        'param_samples': flat_samples,
        'param_names': param_names,
        'x_data': x_data,
        'confidence_bands': confidence_bands,
        'statistics': statistics,
        'diagnostics': diagnostics,
        'metadata': {
            'n_walkers': n_walkers,
            'n_steps': n_steps,
            'n_burn': n_burn,
        },
    }


# ============================================================================
# Jackknife / 相关矩阵计算
# ============================================================================

def compute_jackknife_covariance(
    profiles: np.ndarray,
    positions: np.ndarray,
    box_size: float,
    n_divisions: int = 4,
    min_voids_per_region: int = 5,
    covariance_mode: str = 'full',
    shrinkage_lambda: float = None,
    apply_hartlap: bool = True,
    save_path: str = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """基于空间分区的 leave-one-region-out jackknife 协方差.

    使用 bincount 向量化计算 leave-one-out 均值，避免逐 region 循环。
    统一处理 covariance 求逆、Hartlap 修正、shrinkage，输出最终可用的 inv_cov。

    Parameters:
        profiles: (n_voids, n_bins) void density profiles
        positions: (n_voids, 3) void center positions
        box_size: simulation box size (Mpc/h)
        n_divisions: number of divisions per axis (total regions = n_divisions^3)
        min_voids_per_region: minimum voids required per region for statistical validity
        covariance_mode: 'full' / 'diagonal' / 'shrinkage'
        shrinkage_lambda: shrinkage 系数 (0~1)，None 时自动取 0.2
        apply_hartlap: 是否应用 Hartlap 修正
        save_path: path to save/load results (.npz)
        overwrite: if True, recompute even if save_path exists

    Returns:
        dict with covariance_matrix, inv_covariance_matrix, correlation_matrix, etc.
    """
    if save_path is not None and (not overwrite) and os.path.exists(save_path):
        loaded = np.load(save_path, allow_pickle=True)
        result = {}
        for key in loaded.files:
            value = loaded[key]
            if isinstance(value, np.ndarray) and value.shape == ():
                result[key] = value.item()
            else:
                result[key] = value
        result['saved_path'] = save_path
        return result

    profiles = np.asarray(profiles, dtype=np.float64)
    positions = np.asarray(positions, dtype=np.float64)

    if profiles.ndim != 2:
        raise ValueError(f'profiles must be 2D, got shape {profiles.shape}')
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f'positions must have shape (n_voids, 3), got {positions.shape}')
    if len(profiles) != len(positions):
        raise ValueError('profiles and positions must have the same number of voids')
    if box_size <= 0:
        raise ValueError('box_size must be positive')
    if n_divisions <= 1:
        raise ValueError('n_divisions must be greater than 1')

    n_voids = len(profiles)
    n_bins = profiles.shape[1]
    n_regions = n_divisions ** 3

    positions = positions % box_size

    cell_size = box_size / n_divisions
    grid_index = np.floor(positions / cell_size).astype(int)
    grid_index = np.clip(grid_index, 0, n_divisions - 1)

    region_ids = (
        grid_index[:, 0] * n_divisions * n_divisions
        + grid_index[:, 1] * n_divisions
        + grid_index[:, 2]
    )

    region_counts = np.bincount(region_ids, minlength=n_regions)

    # --- 统计意义检查 ---
    valid_mask = region_counts > 0
    n_valid_regions = int(valid_mask.sum())
    valid_counts = region_counts[valid_mask]

    # 检查 1: 每个有效 region 的 void 数是否足够
    min_count = int(valid_counts.min()) if n_valid_regions > 0 else 0
    if min_count < min_voids_per_region:
        max_div = max(1, int(np.floor((n_voids / min_voids_per_region) ** (1.0 / 3.0))))
        raise ValueError(
            f'Some regions have < {min_voids_per_region} voids (min={min_count}). '
            f'Reduce n_divisions to {max_div} or fewer, or increase min_voids_per_region.'
        )

    # 检查 2: 有效 region 数是否 >= n_bins + 1（协方差矩阵非奇异）
    if n_valid_regions < n_bins + 1:
        max_div = max(1, int(np.floor((n_voids / min_voids_per_region) ** (1.0 / 3.0))))
        raise ValueError(
            f'n_valid_regions ({n_valid_regions}) < n_bins + 1 ({n_bins + 1}). '
            f'Covariance matrix will be singular. Reduce n_divisions to {max_div} or fewer.'
        )

    # --- 向量化 leave-one-out 计算 ---
    # 用 bincount 一次算出每个 region 的 profile 总和
    region_sums = np.zeros((n_regions, n_bins))
    for b in range(n_bins):
        region_sums[:, b] = np.bincount(
            region_ids, weights=profiles[:, b], minlength=n_regions
        )

    total_sum = region_sums.sum(axis=0)  # (n_bins,)
    valid_idx = np.where(valid_mask)[0]

    # leave-one-out mean: (total - region) / (total_count - region_count)
    jk_sums = total_sum - region_sums[valid_idx]  # (n_valid, n_bins)
    jk_counts = (n_voids - region_counts[valid_idx]).astype(np.float64)  # (n_valid,)
    jk_profiles = jk_sums / jk_counts[:, None]

    mean_profile = np.mean(jk_profiles, axis=0)
    full_sample_profile = np.mean(profiles, axis=0)

    residual = jk_profiles - mean_profile
    covariance_matrix = ((n_valid_regions - 1) / n_valid_regions) * (residual.T @ residual)

    # 计算标准误（直接从协方差矩阵对角线开根号）
    std_err = np.sqrt(np.clip(np.diag(covariance_matrix), 0.0, None))

    diag = np.sqrt(np.diag(covariance_matrix))
    correlation_matrix = np.zeros_like(covariance_matrix)
    nonzero = diag > 0
    if np.any(nonzero):
        correlation_matrix[np.ix_(nonzero, nonzero)] = (
            covariance_matrix[np.ix_(nonzero, nonzero)]
            / np.outer(diag[nonzero], diag[nonzero])
        )

    # --- 协方差模式处理 ---
    if covariance_mode == 'diagonal':
        covariance_matrix = np.diag(np.diag(covariance_matrix))
    elif covariance_mode == 'shrinkage':
        if shrinkage_lambda is None:
            shrinkage_lambda = 0.2
        if not (0.0 <= shrinkage_lambda <= 1.0):
            raise ValueError(f'shrinkage_lambda must be in [0, 1], got {shrinkage_lambda}')
        cov_diag = np.diag(np.diag(covariance_matrix))
        covariance_matrix = (1.0 - shrinkage_lambda) * covariance_matrix + shrinkage_lambda * cov_diag

    # --- 正定性检查 + 求逆 ---
    eigvals = np.linalg.eigvalsh(covariance_matrix)
    min_eigval = float(np.min(eigvals))
    max_eigval = float(np.max(eigvals))
    is_positive_definite = bool(min_eigval > 0)
    condition_number = float(max_eigval / max(min_eigval, 1e-30))
    rank = int(np.sum(eigvals > max_eigval * n_bins * np.finfo(np.float64).eps))

    if is_positive_definite:
        inv_cov = np.linalg.inv(covariance_matrix)
        inverse_method = 'inv'
    else:
        inv_cov = np.linalg.pinv(covariance_matrix)
        inverse_method = 'pinv'
        print(f"Warning: covariance matrix is not positive definite (min eigenvalue={min_eigval:.4e}). Using pinv.")

    # --- Hartlap 修正 ---
    hartlap_factor = (n_valid_regions - n_bins - 2) / (n_valid_regions - 1)
    if apply_hartlap:
        if hartlap_factor <= 0:
            print(f"Warning: Hartlap factor is non-positive ({hartlap_factor:.3f}). "
                  f"n_valid_regions={n_valid_regions}, n_bins={n_bins}.")
        inv_cov = hartlap_factor * inv_cov

    # --- 诊断信息 print ---
    print("Covariance diagnostics:")
    print(f"  condition_number: {condition_number:.4e}")
    print(f"  min_eigenvalue: {min_eigval:.4e}")
    print(f"  max_eigenvalue: {max_eigval:.4e}")
    print(f"  rank: {rank}")
    print(f"  is_positive_definite: {is_positive_definite}")
    print(f"  inverse_method: {inverse_method}")
    if covariance_mode == 'shrinkage':
        print(f"  shrinkage_lambda: {shrinkage_lambda:.4f}")
    print(f"  hartlap_factor: {hartlap_factor:.4f} (applied={apply_hartlap})")

    from datetime import datetime

    result = {
        'covariance_matrix': covariance_matrix,
        'inv_covariance_matrix': inv_cov,
        'hartlap_factor': float(hartlap_factor),
        'correlation_matrix': correlation_matrix,
        'std_err': std_err,
        'jk_profiles': jk_profiles,
        'mean_profile': mean_profile,
        'full_sample_profile': full_sample_profile,
        'region_ids': region_ids,
        'region_counts': region_counts,
        'valid_region_ids': valid_idx,
        'n_regions': n_regions,
        'n_valid_regions': n_valid_regions,
        'box_size': float(box_size),
        'n_divisions': int(n_divisions),
        'covariance_type': 'jackknife',
        'n_samples': int(n_valid_regions),
        'n_bins': int(n_bins),
        'created_at': datetime.now().isoformat(),
        'saved_path': save_path,
    }

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(save_path, **result)

    return result


def compute_correlation_matrix(
    curves: List[Dict],
    x_common: np.ndarray = None,
    method: str = 'observed',
) -> Dict[str, Any]:
    """计算多曲线间的相关矩阵和协方差矩阵."""
    import pandas as pd

    if len(curves) < 2:
        raise ValueError("至少需要2条曲线才能计算相关矩阵")

    if x_common is None:
        x_common = curves[0]['x']

    x_common = np.asarray(x_common, dtype=np.float64)
    n_curves = len(curves)
    labels = [c.get('label', f'Curve_{i}') for i, c in enumerate(curves)]

    if method == 'observed':
        data_matrix = np.zeros((len(x_common), n_curves))
        for i, curve in enumerate(curves):
            y_interp = np.interp(x_common, curve['x'], curve['y'])
            data_matrix[:, i] = y_interp

    elif method == 'residual':
        data_matrix = np.zeros((len(x_common), n_curves))
        for i, curve in enumerate(curves):
            if 'fit_result' not in curve:
                raise ValueError(f"曲线 '{labels[i]}' 没有 fit_result，无法计算残差")
            y_interp = np.interp(x_common, curve['x'], curve['y'])
            fit_interp = np.interp(x_common, curve['fit_result']['x_data'],
                                   curve['fit_result']['best_fit_curve'])
            data_matrix[:, i] = y_interp - fit_interp
    else:
        raise ValueError(f"未知方法 '{method}'，可用: 'observed', 'residual'")

    df = pd.DataFrame(data_matrix, columns=labels)
    corr_matrix = df.corr().values
    cov_matrix = df.cov().values

    return {
        'correlation_matrix': corr_matrix,
        'covariance_matrix': cov_matrix,
        'labels': labels,
    }


# ============================================================================
# 多曲线联合拟合
# ============================================================================

def mcmc_multi_fit(
    curves: List[Dict],
    model_func: Callable = None,
    model_name: str = None,
    param_names: List[str] = None,
    param_priors: Dict[str, tuple] = None,
    labels: List[str] = None,
    correlation_method: str = 'observed',
    **kwargs,
) -> Dict[str, Any]:
    """多曲线 MCMC 拟合 + 相关性分析."""
    n_curves = len(curves)
    if n_curves < 2:
        raise ValueError("多曲线拟合至少需要2条曲线")

    if labels is not None:
        for i, label in enumerate(labels):
            curves[i]['label'] = label
    else:
        for i, curve in enumerate(curves):
            if 'label' not in curve:
                curve['label'] = f'Curve_{i}'

    curve_labels = [c['label'] for c in curves]

    individual_fits = []
    for i, curve in enumerate(curves):
        print(f"Fitting curve {i + 1}/{n_curves}: {curve['label']}")
        fit_result = mcmc_fit(
            x_data=curve['x'],
            y_data=curve['y'],
            y_err=curve.get('y_err'),
            model_func=model_func,
            model_name=model_name,
            param_names=param_names,
            param_priors=param_priors,
            **kwargs,
        )
        fit_result['label'] = curve['label']
        fit_result['metadata_curve'] = curve.get('metadata', {})
        individual_fits.append(fit_result)

    corr_curves = []
    for i, curve in enumerate(curves):
        corr_curves.append({
            'x': curve['x'],
            'y': curve['y'],
            'label': curve['label'],
            'fit_result': individual_fits[i],
        })

    x_common = curves[0]['x']
    corr_result = compute_correlation_matrix(corr_curves, x_common, method=correlation_method)

    resolved_model_name = model_name or 'custom'
    model_func_resolved, param_names_resolved, _ = _resolve_model(
        model_func, model_name, param_names, param_priors
    )

    parameter_evolution = {}
    for name in param_names_resolved:
        parameter_evolution[name] = [fit['median_params'][name] for fit in individual_fits]

    combined_best_fit = {}
    for name in param_names_resolved:
        values = np.array([fit['median_params'][name] for fit in individual_fits])
        err_low = np.array([fit['params_err'][name][0] for fit in individual_fits])
        err_high = np.array([fit['params_err'][name][1] for fit in individual_fits])
        err_avg = (err_low + err_high) / 2.0
        weights = 1.0 / err_avg**2
        weights /= weights.sum()
        combined_best_fit[name] = np.sum(values * weights)

    combined_params = {name: combined_best_fit[name] for name in param_names_resolved}
    x_combined = curves[0]['x']
    combined_curve = model_func_resolved(x_combined, **combined_params)

    combined_best_fit['x_data'] = x_combined
    combined_best_fit['best_fit_curve'] = combined_curve

    return {
        'fit_type': 'multi',
        'model_name': resolved_model_name,
        'individual_fits': individual_fits,
        'correlation_matrix': corr_result['correlation_matrix'],
        'covariance_matrix': corr_result['covariance_matrix'],
        'curve_labels': curve_labels,
        'parameter_evolution': parameter_evolution,
        'combined_best_fit': combined_best_fit,
    }


# ============================================================================
# 直接协方差计算 (直接从 profile 样本)
# ============================================================================

def compute_covariance(
    profiles: np.ndarray,
    covariance_mode: str = 'full',
    shrinkage_lambda: float = None,
    apply_hartlap: bool = False,
    save_path: str = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """直接从 profile 样本计算协方差和相关矩阵.

    逻辑严格贴合 WL/DT.ipynb 的 analyze_profiles:
    1. 清理含 nan/inf 的 profile
    2. 计算 mean, std
    3. 计算 centered profile
    4. cov = centered.T @ centered / (n - 1)
    5. corr = D^-1 cov D^-1
    6. 根据 covariance_mode 处理协方差矩阵
    7. 正定性检查 + 求逆
    8. 可选 Hartlap 修正

    Parameters:
        profiles: 每个 void 的 profile，形状 (n_voids, n_bins)
        covariance_mode: 'full' / 'diagonal' / 'shrinkage'
        shrinkage_lambda: shrinkage 系数 (0~1)，None 时自动取 0.2
        apply_hartlap: 是否应用 Hartlap 修正（默认 False，因 v2v 无空间分区）
        save_path: 保存路径（可选）
        overwrite: 若为 False 且 save_path 已存在，则直接读取缓存

    Returns:
        dict: {
            'counts': int, 有效 profile 数量
            'mean_profile': ndarray (n_bins,), 平均 profile
            'std_profile': ndarray (n_bins,), 标准差
            'covariance_matrix': ndarray (n_bins, n_bins),
            'inv_covariance_matrix': ndarray (n_bins, n_bins),
            'hartlap_factor': float,
            'correlation_matrix': ndarray (n_bins, n_bins),
            'saved_path': str or None,
        }
    """
    if save_path is not None and (not overwrite) and os.path.exists(save_path):
        loaded = np.load(save_path, allow_pickle=True)
        result = {}
        for key in loaded.files:
            value = loaded[key]
            if isinstance(value, np.ndarray) and value.shape == ():
                result[key] = value.item()
            else:
                result[key] = value
        result['saved_path'] = save_path
        return result

    profiles = np.asarray(profiles, dtype=np.float64)

    if profiles.ndim != 2:
        raise ValueError(f'profiles must be 2D, got shape {profiles.shape}')

    # 清理含 nan/inf 的 profile（贴合 WL/DT.ipynb 的逻辑）
    valid_mask = np.isfinite(profiles).all(axis=1)
    profiles = profiles[valid_mask]

    if len(profiles) < 2:
        raise ValueError(f'Need at least 2 valid profiles to compute covariance, got {len(profiles)}')

    n = profiles.shape[0]

    # 基本统计量（贴合 WL/DT.ipynb）
    mean_profile = np.mean(profiles, axis=0)
    std_profile = np.std(profiles, axis=0, ddof=1)
    std_err = std_profile / np.sqrt(n)  # 标准误

    # 协方差矩阵（贴合 WL/DT.ipynb）
    centered = profiles - mean_profile
    covariance_matrix = centered.T @ centered / (n - 1)

    # 相关矩阵（贴合 WL/DT.ipynb）
    safe_std = np.where(std_profile == 0, 1.0, std_profile)
    diag_std = np.diag(1.0 / safe_std)
    correlation_matrix = diag_std @ covariance_matrix @ diag_std

    # --- 协方差模式处理 ---
    n_bins = profiles.shape[1]
    if covariance_mode == 'diagonal':
        covariance_matrix = np.diag(np.diag(covariance_matrix))
    elif covariance_mode == 'shrinkage':
        if shrinkage_lambda is None:
            shrinkage_lambda = 0.2
        if not (0.0 <= shrinkage_lambda <= 1.0):
            raise ValueError(f'shrinkage_lambda must be in [0, 1], got {shrinkage_lambda}')
        cov_diag = np.diag(np.diag(covariance_matrix))
        covariance_matrix = (1.0 - shrinkage_lambda) * covariance_matrix + shrinkage_lambda * cov_diag

    # --- 正定性检查 + 求逆 ---
    eigvals = np.linalg.eigvalsh(covariance_matrix)
    min_eigval = float(np.min(eigvals))
    max_eigval = float(np.max(eigvals))
    is_positive_definite = bool(min_eigval > 0)
    condition_number = float(max_eigval / max(min_eigval, 1e-30))
    rank = int(np.sum(eigvals > max_eigval * n_bins * np.finfo(np.float64).eps))

    if is_positive_definite:
        inv_cov = np.linalg.inv(covariance_matrix)
        inverse_method = 'inv'
    else:
        inv_cov = np.linalg.pinv(covariance_matrix)
        inverse_method = 'pinv'
        print(f"Warning: covariance matrix is not positive definite (min eigenvalue={min_eigval:.4e}). Using pinv.")

    # --- Hartlap 修正 ---
    hartlap_factor = (n - n_bins - 2) / (n - 1)
    if apply_hartlap:
        if hartlap_factor <= 0:
            print(f"Warning: Hartlap factor is non-positive ({hartlap_factor:.3f}). "
                  f"n_samples={n}, n_bins={n_bins}.")
        inv_cov = hartlap_factor * inv_cov

    # --- 诊断信息 print ---
    print("Covariance diagnostics (void-to-void):")
    print(f"  condition_number: {condition_number:.4e}")
    print(f"  min_eigenvalue: {min_eigval:.4e}")
    print(f"  max_eigenvalue: {max_eigval:.4e}")
    print(f"  rank: {rank}")
    print(f"  is_positive_definite: {is_positive_definite}")
    print(f"  inverse_method: {inverse_method}")
    print(f"  shrinkage_lambda: {shrinkage_lambda if covariance_mode == 'shrinkage' else 'N/A'}")
    print(f"  hartlap_factor: {hartlap_factor:.4f} (applied={apply_hartlap})")

    from datetime import datetime

    result = {
        'counts': int(n),
        'mean_profile': mean_profile,
        'std_profile': std_profile,
        'std_err': std_err,
        'covariance_matrix': covariance_matrix,
        'inv_covariance_matrix': inv_cov,
        'hartlap_factor': float(hartlap_factor),
        'correlation_matrix': correlation_matrix,
        'covariance_type': 'single_run_void_to_void',
        'n_samples': int(n),
        'n_bins': int(n_bins),
        'created_at': datetime.now().isoformat(),
        'saved_path': save_path,
    }

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(save_path, **result)

    return result


# ============================================================================
# Ensemble covariance（多个独立模拟 realization）
# ============================================================================

def compute_ensemble_covariance(
    g_runs: np.ndarray,
    r: np.ndarray = None,
    covariance_mode: str = 'full',
    shrinkage_lambda: float = None,
    apply_hartlap: bool = False,
    save_path: str = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """从多个独立模拟 realization 计算 ensemble 协方差.

    适用于同参数的多个独立模拟，计算 realization 间的统计波动。
    MCMC 拟合 ensemble mean 时应使用 cov_mean = cov_runs / n_runs。

    数学定义:
        g_mean_i = (1/N_run) * sum_k g_{k,i}
        C^runs_{ij} = (1/(N_run-1)) * sum_k (g_{k,i} - g_mean_i)(g_{k,j} - g_mean_j)
        C^mean_{ij} = C^runs_{ij} / N_run

    Parameters:
        g_runs: shape (n_runs, n_bins)，每个模拟的统计量
        r: 可选，径向坐标 (n_bins,)
        covariance_mode: 'full' / 'diagonal' / 'shrinkage'
        shrinkage_lambda: shrinkage 系数 (0~1)，None 时自动取 0.2
        apply_hartlap: 是否应用 Hartlap 修正（默认 False）
        save_path: 缓存保存路径 (.npz)
        overwrite: 是否覆盖已有缓存

    Returns:
        dict: {
            'n_runs': int,
            'n_bins': int,
            'r': np.ndarray or None,
            'mean_profile': np.ndarray,
            'std_profile': np.ndarray,
            'cov_runs': np.ndarray,
            'cov_mean': np.ndarray,
            'inv_cov_mean': np.ndarray,
            'hartlap_factor': float,
            'correlation_matrix': np.ndarray,
            'saved_path': str or None,
        }
    """
    if save_path is not None and (not overwrite) and os.path.exists(save_path):
        loaded = np.load(save_path, allow_pickle=True)
        result = {}
        for key in loaded.files:
            value = loaded[key]
            if isinstance(value, np.ndarray) and value.shape == ():
                result[key] = value.item()
            else:
                result[key] = value
        result['saved_path'] = save_path
        return result

    g_runs = np.asarray(g_runs, dtype=np.float64)

    if g_runs.ndim != 2:
        raise ValueError(f'g_runs must be 2D, got shape {g_runs.shape}')

    n_runs, n_bins = g_runs.shape

    if n_runs < 2:
        raise ValueError(f'Need at least 2 runs, got {n_runs}')

    # 清理含 nan/inf 的 run
    valid_mask = np.isfinite(g_runs).all(axis=1)
    g_runs = g_runs[valid_mask]
    n_valid = g_runs.shape[0]

    if n_valid < 2:
        raise ValueError(f'Need at least 2 valid runs after cleaning, got {n_valid}')

    mean_profile = np.mean(g_runs, axis=0)
    std_profile = np.std(g_runs, axis=0, ddof=1)

    centered = g_runs - mean_profile
    cov_runs = centered.T @ centered / (n_valid - 1)
    cov_mean = cov_runs / n_valid

    safe_std = np.where(std_profile == 0, 1.0, std_profile)
    diag_std = np.diag(1.0 / safe_std)
    correlation_matrix = diag_std @ cov_runs @ diag_std

    # --- 协方差模式处理（基于 cov_mean） ---
    cov_for_inv = cov_mean.copy()
    if covariance_mode == 'diagonal':
        cov_for_inv = np.diag(np.diag(cov_for_inv))
    elif covariance_mode == 'shrinkage':
        if shrinkage_lambda is None:
            shrinkage_lambda = 0.2
        if not (0.0 <= shrinkage_lambda <= 1.0):
            raise ValueError(f'shrinkage_lambda must be in [0, 1], got {shrinkage_lambda}')
        cov_diag = np.diag(np.diag(cov_for_inv))
        cov_for_inv = (1.0 - shrinkage_lambda) * cov_for_inv + shrinkage_lambda * cov_diag

    # --- 正定性检查 + 求逆 ---
    eigvals = np.linalg.eigvalsh(cov_for_inv)
    min_eigval = float(np.min(eigvals))
    max_eigval = float(np.max(eigvals))
    is_positive_definite = bool(min_eigval > 0)
    condition_number = float(max_eigval / max(min_eigval, 1e-30))
    rank = int(np.sum(eigvals > max_eigval * n_bins * np.finfo(np.float64).eps))

    if is_positive_definite:
        inv_cov = np.linalg.inv(cov_for_inv)
        inverse_method = 'inv'
    else:
        inv_cov = np.linalg.pinv(cov_for_inv)
        inverse_method = 'pinv'
        print(f"Warning: covariance matrix is not positive definite (min eigenvalue={min_eigval:.4e}). Using pinv.")

    # --- Hartlap 修正 ---
    hartlap_factor = (n_valid - n_bins - 2) / (n_valid - 1)
    if apply_hartlap:
        if hartlap_factor <= 0:
            print(f"Warning: Hartlap factor is non-positive ({hartlap_factor:.3f}). "
                  f"n_runs={n_valid}, n_bins={n_bins}.")
        inv_cov = hartlap_factor * inv_cov

    # --- 诊断信息 print ---
    print("Covariance diagnostics (ensemble):")
    print(f"  condition_number: {condition_number:.4e}")
    print(f"  min_eigenvalue: {min_eigval:.4e}")
    print(f"  max_eigenvalue: {max_eigval:.4e}")
    print(f"  rank: {rank}")
    print(f"  is_positive_definite: {is_positive_definite}")
    print(f"  inverse_method: {inverse_method}")
    print(f"  shrinkage_lambda: {shrinkage_lambda if covariance_mode == 'shrinkage' else 'N/A'}")
    print(f"  hartlap_factor: {hartlap_factor:.4f} (applied={apply_hartlap})")

    from datetime import datetime

    result = {
        'n_runs': int(n_valid),
        'n_bins': int(n_bins),
        'r': r if r is not None else None,
        'mean_profile': mean_profile,
        'std_profile': std_profile,
        'cov_runs': cov_runs,
        'cov_mean': cov_mean,
        'inv_cov_mean': inv_cov,
        'hartlap_factor': float(hartlap_factor),
        'correlation_matrix': correlation_matrix,
        'covariance_type': 'ensemble',
        'n_samples': int(n_valid),
        'created_at': datetime.now().isoformat(),
        'saved_path': save_path,
    }

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(save_path, **result)

    return result
