"""
MCMC 拟合分析模块.

使用 emcee 进行贝叶斯参数估计，支持单曲线和多曲线拟合。
预定义宇宙学常用模型，也支持自定义模型函数。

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


def model_Gaussian_like(x, A, mu, sigma, offset):
    """Gaussian-like 模型.

    公式: f(x) = offset + A * exp(-0.5 * ((x - mu) / sigma)^2)
    参数:
        A: 振幅
        mu: 峰/谷位置
        sigma: 宽度参数 (必须 > 0)
        offset: 常数背景项
    适用: 经验型 VDP 曲线拟合
    """
    sigma = np.asarray(sigma)
    if np.any(sigma <= 0):
        raise ValueError('sigma must be positive')
    return offset + A * np.exp(-0.5 * ((x - mu) / sigma)**2)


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
    'Gaussian_like': {
        'func': model_Gaussian_like,
        'params': ['A', 'mu', 'sigma', 'offset'],
        'priors': {'A': (-5.0, 5.0), 'mu': (0.0, 3.0), 'sigma': (0.01, 2.0), 'offset': (-5.0, 5.0)},
        'description': 'Gaussian-like empirical model for VDP',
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


def _log_likelihood(theta, x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names):
    """高斯似然函数的对数.
    
    支持:
    1. 精度矩阵 (inv_cov)
    2. 协方差矩阵 (cov_matrix)
    3. 对角线误差 (y_err)
    4. Hartlap 修正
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
            inv_cov = np.linalg.inv(cov_matrix)
        chi2 = np.dot(residuals, np.dot(inv_cov, residuals))
        if hartlap_factor is not None:
            chi2 *= hartlap_factor
        return -0.5 * chi2

    # 2. 对角线形式似然 (独立误差假设)
    if y_err is not None:
        sigma2 = y_err**2
    else:
        sigma2 = np.ones_like(residuals)

    return -0.5 * np.sum(residuals**2 / sigma2)


def _log_posterior(theta, x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names, param_priors):
    """后验概率的对数 = log_prior + log_likelihood."""
    lp = _log_prior(theta, param_names, param_priors)
    if not np.isfinite(lp):
        return -np.inf
    ll = _log_likelihood(theta, x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names)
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


def _compute_statistics(sampler, x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names):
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
            inv_cov = np.linalg.inv(cov_matrix)
        chi2 = np.dot(residuals, np.dot(inv_cov, residuals))
        if hartlap_factor is not None:
            chi2 *= hartlap_factor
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
    hartlap_n_samples: int = None,
    model_func: Callable = None,
    model_name: str = None,
    param_names: List[str] = None,
    param_priors: Dict[str, tuple] = None,
    n_walkers: int = 32,
    n_steps: int = 2000,
    n_burn: int = 500,
    progress: bool = True,
    seed: int = None,
) -> Dict[str, Any]:
    """使用 emcee 进行贝叶斯参数估计."""
    import emcee

    model_func, param_names, param_priors = _resolve_model(
        model_func, model_name, param_names, param_priors
    )

    resolved_model_name = model_name or 'custom'

    x_data = np.asarray(x_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    if y_err is not None:
        y_err = np.asarray(y_err, dtype=np.float64)

    hartlap_factor = None
    if hartlap_n_samples is not None:
        n_bins = len(y_data)
        hartlap_factor = (hartlap_n_samples - n_bins - 2) / (hartlap_n_samples - 1)
        if hartlap_factor <= 0:
            print(f"Warning: Hartlap factor is non-positive ({hartlap_factor:.3f}). "
                  f"Sample count {hartlap_n_samples} is too small for {n_bins} bins.")

    if inv_cov is None and cov_matrix is not None:
        inv_cov = np.linalg.inv(cov_matrix)

    n_params = len(param_names)

    if seed is not None:
        np.random.seed(seed)

    p0 = np.zeros((n_walkers, n_params))
    for i, name in enumerate(param_names):
        low, high = param_priors[name]
        p0[:, i] = np.random.uniform(low, high, n_walkers)

    sampler = emcee.EnsembleSampler(
        n_walkers, n_params, _log_posterior,
        args=(x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names, param_priors),
    )

    sampler.run_mcmc(p0, n_steps, progress=progress)

    flat_samples = sampler.get_chain(discard=n_burn, flat=True)

    best_params = {}
    params_err = {}
    for i, name in enumerate(param_names):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        best_params[name] = mcmc[1]
        params_err[name] = (mcmc[1] - mcmc[0], mcmc[2] - mcmc[1])

    params_dict = {name: best_params[name] for name in param_names}
    best_fit_curve = model_func(x_data, **params_dict)

    confidence_bands = _compute_confidence_bands(
        sampler, model_func, param_names, x_data
    )

    statistics = _compute_statistics(
        sampler, x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names
    )

    return {
        'fit_type': 'single',
        'model_name': resolved_model_name,
        'best_params': best_params,
        'params_err': params_err,
        'param_samples': flat_samples,
        'param_names': param_names,
        'best_fit_curve': best_fit_curve,
        'x_data': x_data,
        'confidence_bands': confidence_bands,
        'statistics': statistics,
        'hartlap_factor': hartlap_factor,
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
    save_path: str = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """基于空间分区的 leave-one-region-out jackknife 协方差."""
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

    positions = positions % box_size

    cell_size = box_size / n_divisions
    grid_index = np.floor(positions / cell_size).astype(int)
    grid_index = np.clip(grid_index, 0, n_divisions - 1)

    region_ids = (
        grid_index[:, 0] * n_divisions * n_divisions
        + grid_index[:, 1] * n_divisions
        + grid_index[:, 2]
    )

    n_regions = n_divisions**3
    n_bins = profiles.shape[1]
    region_counts = np.bincount(region_ids, minlength=n_regions)

    jk_profiles = []
    valid_region_ids = []

    for region_id in range(n_regions):
        keep_mask = region_ids != region_id
        if not np.any(keep_mask):
            continue
        jk_profiles.append(np.mean(profiles[keep_mask], axis=0))
        valid_region_ids.append(region_id)

    if len(jk_profiles) < 2:
        raise ValueError('Need at least 2 valid jackknife samples to compute covariance')

    jk_profiles = np.asarray(jk_profiles, dtype=np.float64)
    mean_profile = np.mean(jk_profiles, axis=0)
    full_sample_profile = np.mean(profiles, axis=0)

    residual = jk_profiles - mean_profile
    n_valid_regions = jk_profiles.shape[0]
    covariance_matrix = ((n_valid_regions - 1) / n_valid_regions) * residual.T @ residual

    diag = np.sqrt(np.diag(covariance_matrix))
    correlation_matrix = np.zeros_like(covariance_matrix)
    nonzero = diag > 0
    if np.any(nonzero):
        correlation_matrix[np.ix_(nonzero, nonzero)] = (
            covariance_matrix[np.ix_(nonzero, nonzero)]
            / np.outer(diag[nonzero], diag[nonzero])
        )

    result = {
        'covariance_matrix': covariance_matrix,
        'correlation_matrix': correlation_matrix,
        'jk_profiles': jk_profiles,
        'mean_profile': mean_profile,
        'full_sample_profile': full_sample_profile,
        'region_ids': region_ids,
        'region_counts': region_counts,
        'valid_region_ids': np.asarray(valid_region_ids, dtype=int),
        'n_regions': n_regions,
        'n_valid_regions': n_valid_regions,
        'box_size': float(box_size),
        'n_divisions': int(n_divisions),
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
        parameter_evolution[name] = [fit['best_params'][name] for fit in individual_fits]

    combined_best_fit = {}
    for name in param_names_resolved:
        values = np.array([fit['best_params'][name] for fit in individual_fits])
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

    Parameters:
        profiles: 每个 void 的 profile，形状 (n_voids, n_bins)
        save_path: 保存路径（可选）
        overwrite: 若为 False 且 save_path 已存在，则直接读取缓存

    Returns:
        dict: {
            'counts': int, 有效 profile 数量
            'mean_profile': ndarray (n_bins,), 平均 profile
            'std_profile': ndarray (n_bins,), 标准差
            'covariance_matrix': ndarray (n_bins, n_bins),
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

    # 协方差矩阵（贴合 WL/DT.ipynb）
    centered = profiles - mean_profile
    covariance_matrix = centered.T @ centered / (n - 1)

    # 相关矩阵（贴合 WL/DT.ipynb）
    safe_std = np.where(std_profile == 0, 1.0, std_profile)
    diag_std = np.diag(1.0 / safe_std)
    correlation_matrix = diag_std @ covariance_matrix @ diag_std

    result = {
        'counts': int(n),
        'mean_profile': mean_profile,
        'std_profile': std_profile,
        'covariance_matrix': covariance_matrix,
        'correlation_matrix': correlation_matrix,
        'saved_path': save_path,
    }

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(save_path, **result)

    return result
