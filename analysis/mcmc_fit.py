"""
MCMC 拟合分析模块.

使用 emcee 进行贝叶斯参数估计，支持单曲线和多曲线拟合。
预定义宇宙学常用模型，也支持自定义模型函数。

Abbreviation: MCMC (Markov Chain Monte Carlo)
Full name: mcmc_fit
"""

import numpy as np
from typing import Optional, Dict, Any, List, Callable, Tuple
from scipy.special import gamma as gamma_func

from ..utils.save_utils import save_analysis_result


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
            # 注意: 实际运行中 inv_cov 应在 mcmc_fit 入口处预计算好，此处仅为防错
            inv_cov = np.linalg.inv(cov_matrix)
        
        # chi2 = r^T * C^-1 * r
        chi2 = np.dot(residuals, np.dot(inv_cov, residuals))
        
        # 应用 Hartlap 修正 (如果从样本估计协方差)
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
    """从后验采样中计算拟合曲线的置信带.

    从后验中随机抽取 n_samples 组参数，在 x_data 上计算拟合曲线，
    然后取指定百分位数作为置信带边界。
    """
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

    # 使用与似然函数一致的 chi2 计算逻辑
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
    """使用 emcee 进行贝叶斯参数估计.

    支持两种调用方式:
    1. 通过 model_name 使用预定义模型（自动获取参数名和先验）
    2. 通过 model_func 使用自定义模型（需手动指定参数名和先验）

    Parameters:
        x_data: 自变量数据
        y_data: 因变量数据
        y_err: 因变量误差 (1D, 假设独立)
        cov_matrix: 协方差矩阵 (2D, n_bins x n_bins)
        inv_cov: 精度矩阵 (协方差矩阵的逆)
        hartlap_n_samples: 用于估计协方差矩阵的样本数 (如 Jackknife 块数)，用于 Hartlap 修正
        model_func: 自定义模型函数，签名 f(x, param1, param2, ...)
        model_name: 预定义模型名称，从 MODELS 字典中获取
        param_names: 参数名列表（自定义模型必须提供）
        param_priors: 参数先验范围字典 {name: (low, high)}（自定义模型必须提供）
        n_walkers: emcee walker 数量（默认32）
        n_steps: 每个walker的采样步数（默认2000）
        n_burn: burn-in 阶段丢弃的步数（默认500）
        progress: 是否显示进度条（默认True）
        seed: 随机种子（默认None）

    Returns:
        dict: {
            'fit_type': 'single',
            'model_name': 模型名称,
            'best_params': {name: value},  后验中位数
            'params_err': {name: (lower, upper)},  16th-84th percentile
            'param_samples': ndarray,  (n_samples, n_params) 后验采样
            'best_fit_curve': ndarray,  最佳拟合曲线
            'confidence_bands': {
                '1sigma': ndarray (n, 2),
                '2sigma': ndarray (n, 2),
                'median': ndarray (n,),
            },
            'statistics': {
                'chi2_red': 约化卡方,
                'bic': 贝叶斯信息准则,
                'aic': 赤池信息准则,
            },
            'metadata': {
                'n_walkers': int,
                'n_steps': int,
                'n_burn': int,
            },
        }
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

    # 计算 Hartlap 修正因子 (Anderson 2003, Hartlap 2007)
    hartlap_factor = None
    if hartlap_n_samples is not None:
        n_bins = len(y_data)
        hartlap_factor = (hartlap_n_samples - n_bins - 2) / (hartlap_n_samples - 1)
        if hartlap_factor <= 0:
            print(f"Warning: Hartlap factor is non-positive ({hartlap_factor:.3f}). "
                  f"Sample count {hartlap_n_samples} is too small for {n_bins} bins.")

    # 预计算 inv_cov 以提高采样效率
    if inv_cov is None and cov_matrix is not None:
        inv_cov = np.linalg.inv(cov_matrix)

    n_params = len(param_names)

    if seed is not None:
        np.random.seed(seed)

    # 初始化 walker 起始位置：在先验范围内均匀采样
    p0 = np.zeros((n_walkers, n_params))
    for i, name in enumerate(param_names):
        low, high = param_priors[name]
        p0[:, i] = np.random.uniform(low, high, n_walkers)

    # 设置 emcee sampler
    sampler = emcee.EnsembleSampler(
        n_walkers, n_params, _log_posterior,
        args=(x_data, y_data, y_err, cov_matrix, inv_cov, hartlap_factor, model_func, param_names, param_priors),
    )

    # 运行 MCMC 采样
    sampler.run_mcmc(p0, n_steps, progress=progress)

    # 获取 burn-in 后的采样
    flat_samples = sampler.get_chain(discard=n_burn, flat=True)

    # 计算最佳参数（后验中位数）
    best_params = {}
    params_err = {}
    for i, name in enumerate(param_names):
        mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
        best_params[name] = mcmc[1]
        params_err[name] = (mcmc[1] - mcmc[0], mcmc[2] - mcmc[1])

    # 计算最佳拟合曲线
    params_dict = {name: best_params[name] for name in param_names}
    best_fit_curve = model_func(x_data, **params_dict)

    # 计算置信带
    confidence_bands = _compute_confidence_bands(
        sampler, model_func, param_names, x_data
    )

    # 计算统计量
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
# 相关矩阵计算
# ============================================================================

def compute_correlation_matrix(
    curves: List[Dict],
    x_common: np.ndarray = None,
    method: str = 'observed',
) -> Dict[str, Any]:
    """计算多曲线间的相关矩阵和协方差矩阵.

    场景: 有m条曲线（如不同mnu的VSF），每条曲线在n个x坐标上有观测值。
    目标: 计算这m条曲线之间的相关性矩阵 (m x m)。

    Parameters:
        curves: 曲线列表，每条曲线为字典 {'x': ..., 'y': ..., 'label': ...}
        x_common: 共同x坐标网格（可选，默认使用第一条曲线的x）
        method: 计算方法
            'observed': 基于观测值的相关矩阵（推荐）
            'residual': 基于残差的相关性（需要各曲线有 fit_result）

    Returns:
        dict: {
            'correlation_matrix': ndarray (m, m),  相关系数矩阵
            'covariance_matrix': ndarray (m, m),   协方差矩阵
            'labels': list,  曲线标签
        }
    """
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
    """多曲线 MCMC 拟合 + 相关性分析.

    对每条曲线分别进行 MCMC 拟合，然后计算曲线间相关矩阵，
    最后合成总体最佳拟合。

    Parameters:
        curves: 曲线列表，每条曲线为字典 {'x': ..., 'y': ..., 'y_err': ..., 'label': ..., 'metadata': ...}
        model_func: 自定义模型函数
        model_name: 预定义模型名称
        param_names: 参数名列表
        param_priors: 参数先验范围
        labels: 曲线标签列表（覆盖 curves 中的 label）
        correlation_method: 相关矩阵计算方法 ('observed' 或 'residual')
        **kwargs: 传递给 mcmc_fit 的额外参数

    Returns:
        dict: {
            'fit_type': 'multi',
            'model_name': 模型名称,
            'individual_fits': [fit_result_1, ...],  各曲线拟合结果
            'correlation_matrix': ndarray (m, m),  相关系数矩阵
            'covariance_matrix': ndarray (m, m),   协方差矩阵
            'curve_labels': list,  曲线标签
            'parameter_evolution': {name: [values...]},  参数随样本演化
            'combined_best_fit': dict,  加权合成拟合
        }
    """
    n_curves = len(curves)
    if n_curves < 2:
        raise ValueError("多曲线拟合至少需要2条曲线")

    # 设置标签
    if labels is not None:
        for i, label in enumerate(labels):
            curves[i]['label'] = label
    else:
        for i, curve in enumerate(curves):
            if 'label' not in curve:
                curve['label'] = f'Curve_{i}'

    curve_labels = [c['label'] for c in curves]

    # 分别拟合每条曲线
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

    # 计算相关矩阵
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

    # 计算参数演化趋势
    resolved_model_name = model_name or 'custom'
    model_func_resolved, param_names_resolved, _ = _resolve_model(
        model_func, model_name, param_names, param_priors
    )

    parameter_evolution = {}
    for name in param_names_resolved:
        parameter_evolution[name] = [fit['best_params'][name] for fit in individual_fits]

    # 合成总体最佳拟合：加权平均（权重 = 1 / 参数误差的方差）
    combined_best_fit = {}
    for name in param_names_resolved:
        values = np.array([fit['best_params'][name] for fit in individual_fits])
        err_low = np.array([fit['params_err'][name][0] for fit in individual_fits])
        err_high = np.array([fit['params_err'][name][1] for fit in individual_fits])
        err_avg = (err_low + err_high) / 2.0
        weights = 1.0 / err_avg**2
        weights /= weights.sum()
        combined_best_fit[name] = np.sum(values * weights)

    # 计算合成拟合曲线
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
