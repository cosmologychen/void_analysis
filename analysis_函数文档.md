# analysis 模块文档

> 空洞分析的核心统计与拟合模块。提供基于 `emcee` 的贝叶斯参数估计，支持单/多曲线拟合、协方差矩阵计算、Jackknife 重采样等。

---

## 一、模块文件结构

```
analysis/
├── __init__.py                 # 模块导出
├── mcmc_fit.py                 # MCMC 拟合核心（751 行）
├── void_contour.py             # 空洞密度轮廓 (VDP)
├── size_function.py            # 空洞大小函数 (VSF)
├── halo_statistics.py          # 空洞-暗晕统计 (VHCF)
├── angular_momentum.py          # 角动量分析 (AM)
├── am_distance_correlation.py  # 角动量-距离相关性
├── void_halo_xi.py             # 两点相关函数（VV/HH/HV）
└── significance.py             # 显著性检验
```

---

## 二、`mcmc_fit.py` 详细函数说明

### 2.1 核心拟合函数

#### `mcmc_fit()` — 单曲线 MCMC 贝叶斯拟合

```python
result = mcmc_fit(
    x_data,               # np.ndarray, 自变量（如 r/R_void）
    y_data,               # np.ndarray, 因变量（如 <δ>）
    y_err=None,           # np.ndarray, 对角线误差（与 cov_matrix 二选一）
    cov_matrix=None,      # np.ndarray, 协方差矩阵（优先使用）
    inv_cov=None,         # np.ndarray, 协方差矩阵的逆（避免重复求逆）
    hartlap_n_samples=None,  # int, 用于 Hartlap 修正的样本数
    model_func=None,      # Callable, 自定义模型函数
    model_name=None,      # str, 预定义模型名（如 'density_profile'）
    param_names=None,     # List[str], 参数名列表
    param_priors=None,    # Dict[str, tuple], 先验范围 {(name, (low, high))}
    n_walkers=32,         # int, MCMC  walkers 数量
    n_steps=2000,         # int, 每条链的步数
    n_burn=500,           # int, 预烧期（burn-in）步数
    progress=True,        # bool, 是否显示进度条
    seed=None,            # int, 随机种子
)
```

**返回值：**
```python
{
    'fit_type': 'single',
    'model_name': str,                    # 模型名称
    'best_params': {name: value},         # 参数中位数（最佳估计）
    'params_err': {name: (err_low, err_high)},  # 16%/84% 分位数不对称误差
    'param_samples': np.ndarray,           # shape: (n_samples, n_params)，后验采样
    'param_names': List[str],             # 参数名列表
    'best_fit_curve': np.ndarray,          # 最佳拟合曲线的 y 值
    'x_data': np.ndarray,                  # 输入的 x 数据
    'confidence_bands': {
        '1sigma': np.ndarray,              # shape: (n_bins, 2)，68% 置信带
        '2sigma': np.ndarray,              # shape: (n_bins, 2)，95% 置信带
        'median': np.ndarray,               # 中位数曲线
    },
    'statistics': {
        'chi2_red': float,                 # 约化卡方
        'bic': float,                       # 贝叶斯信息准则
        'aic': float,                       # 赤池信息准则
    },
    'hartlap_factor': float or None,       # Hartlap 修正因子
    'metadata': {
        'n_walkers': int,
        'n_steps': int,
        'n_burn': int,
    },
}
```

---

#### `mcmc_multi_fit()` — 多曲线联合拟合

```python
result = mcmc_multi_fit(
    curves,                  # List[Dict]，每条曲线含 x, y, y_err, label 等键
    model_func=None,
    model_name=None,
    param_names=None,
    param_priors=None,
    labels=None,             # List[str], 曲线标签
    correlation_method='observed',  # 'observed' 或 'residual'
    **kwargs,                # 传递给 mcmc_fit 的参数（如 n_walkers, n_steps）
)
```

**返回值：**
```python
{
    'fit_type': 'multi',
    'model_name': str,
    'individual_fits': [mcmc_fit_result, ...],  # 每条曲线的独立拟合结果
    'correlation_matrix': np.ndarray,           # 曲线间的 Pearson 相关矩阵
    'covariance_matrix': np.ndarray,            # 曲线间的协方差矩阵
    'curve_labels': List[str],                  # 曲线标签
    'parameter_evolution': {name: [val1, val2, ...], ...},  # 参数随曲线变化
    'combined_best_fit': {name: value, ...},    # 加权平均的最佳参数
}
```

---

#### `compute_jackknife_covariance()` — 空间分区 Jackknife 协方差

基于空间分区（将立方体箱分割为 `n_divisions³` 个子区域），每次leave-one-region-out 计算协方差矩阵。

```python
result = compute_jackknife_covariance(
    profiles,           # np.ndarray, shape: (n_voids, n_bins)，每个 void 的 profile
    positions,          # np.ndarray, shape: (n_voids, 3)，void 位置
    box_size,           # float, 宇宙箱边长 (Mpc/h)
    n_divisions=4,      # int, 每个维度的分区数（默认 4³=64 个区域）
    save_path=None,     # str, 缓存保存路径（.npz）
    overwrite=False,    # bool, 是否覆盖已有缓存
)
```

**返回值：**
```python
{
    'covariance_matrix': np.ndarray,       # shape: (n_bins, n_bins)
    'correlation_matrix': np.ndarray,      # shape: (n_bins, n_bins)
    'jk_profiles': np.ndarray,             # shape: (n_valid_regions, n_bins)，每个 Jackknife 子样本的均值
    'mean_profile': np.ndarray,             # Jackknife 估计的平均 profile
    'full_sample_profile': np.ndarray,      # 全样本的平均 profile
    'region_ids': np.ndarray,               # shape: (n_voids,)，每个 void 所属区域 ID
    'region_counts': np.ndarray,            # 每个区域的 void 数量
    'valid_region_ids': np.ndarray,         # 有效区域 ID（至少含 1 个 void）
    'n_regions': int,                       # 总区域数 = n_divisions³
    'n_valid_regions': int,                 # 有效区域数
    'box_size': float,
    'n_divisions': int,
    'saved_path': str or None,
}
```

---

#### `compute_correlation_matrix()` — 多曲线间相关矩阵

```python
result = compute_correlation_matrix(
    curves,             # List[Dict]，含 'x', 'y', 'label', 可选 'fit_result'
    x_common=None,      # np.ndarray, 公共 x 坐标（默认用第一条曲线的 x）
    method='observed',  # 'observed'（直接相关）或 'residual'（残差相关）
)
```

**返回值：**
```python
{
    'correlation_matrix': np.ndarray,      # Pearson 相关矩阵
    'covariance_matrix': np.ndarray,       # 协方差矩阵
    'labels': List[str],                   # 曲线标签
}
```

---

#### `compute_covariance()` — 直接从 profile 样本计算协方差

逻辑严格贴合 `WL/DT.ipynb` 的 `analyze_profiles`：清理 nan/inf → 计算 mean/std → centered profile → `cov = centered.T @ centered / (n-1)` → corr。

```python
result = compute_covariance(
    profiles,       # np.ndarray, shape: (n_voids, n_bins)
    save_path=None, # str, 缓存路径
    overwrite=False,
)
```

**返回值：**
```python
{
    'counts': int,                         # 有效 profile 数量
    'mean_profile': np.ndarray,             # shape: (n_bins,)
    'std_profile': np.ndarray,             # shape: (n_bins,)
    'covariance_matrix': np.ndarray,       # shape: (n_bins, n_bins)
    'correlation_matrix': np.ndarray,      # shape: (n_bins, n_bins)
    'saved_path': str or None,
}
```

---

### 2.2 预定义模型库 (`MODELS`)

| 模型键名 | 公式 | 适用场景 | 参数 |
|----------|------|----------|------|
| `gamma_distribution` | `f(x) = x^(k-1) * exp(-x/θ) / (θ^k * Γ(k))` | 角动量/自旋分布 | `k, theta` |
| `power_law_exponential` | `f(x) = A * (x/R_c)^α * exp(-x/R_c)` | 空洞大小函数 (VSF) | `A, alpha, R_c` |
| `density_profile` | `δ(r) = δ₀ * r^(-β)` | 空洞密度轮廓 (VDP) | `delta_0, beta` |
| `correlation_function` | `ξ(r) = ξ₀ * (r/r₀)^(-γ)` | 空洞-暗物质相关函数 (VHCF) | `xi_0, r_0, gamma` |
| `schechter_function` | `φ(x) = φ* * (x/x*)^α * exp(-x/x*)` | 光度/大小分布 | `phi_star, x_star, alpha` |
| `Gaussian_like` | `f(x) = offset + A * exp(-0.5*((x-μ)/σ)²)` | 经验型 VDP 拟合 | `A, mu, sigma, offset` |

**默认先验范围：**
```
gamma_distribution:     k ∈ [0.5, 10.0],   theta ∈ [0.01, 10.0]
power_law_exponential:  A ∈ [-10, 0],       alpha ∈ [-3, 0],   R_c ∈ [5, 50]
density_profile:        delta_0 ∈ [-2, 0], beta ∈ [0, 3]
correlation_function:   xi_0 ∈ [0.01, 100], r_0 ∈ [1, 50],    gamma ∈ [0.5, 3]
schechter_function:     phi_star ∈ [1e-8, 1e-2], x_star ∈ [5, 50], alpha ∈ [-3, 0]
Gaussian_like:          A ∈ [-5, 5],      mu ∈ [0, 3],       sigma ∈ [0.01, 2], offset ∈ [-5, 5]
```

---

### 2.3 内部辅助函数（不对外暴露）

| 函数名 | 功能 |
|--------|------|
| `_resolve_model()` | 解析模型定义，统一处理预定义和自定义模型 |
| `_log_prior()` | 均匀先验的对数概率 |
| `_log_likelihood()` | 高斯似然函数的对数（支持协方差矩阵、Hartlap 修正） |
| `_log_posterior()` | 后验概率 = log_prior + log_likelihood |
| `_compute_confidence_bands()` | 从后验采样计算拟合曲线的 1σ/2σ 置信带 |
| `_compute_statistics()` | 计算约化卡方、BIC、AIC |

---

## 三、`void_contour.py` — 空洞密度轮廓 (VDP)

### `void_density_contour()` — 从密度场计算 VDP

计算每个空洞周围球壳内的平均密度。对每个空洞，计算在 `radius_multiples[i] * R_void` 到 `radius_multiples[i+1] * R_void` 之间的球壳平均密度。支持 Fortran + OpenMP 并行加速。

```python
result = void_density_contour(
    void_catalog,           # dict/Table，含 'data' 键；或直接是 void_data
    box_size,               # float, 箱体边长 (Mpc/h)，必填
    density_file,            # str, 密度场二进制文件路径（Fortran 模式）
    radius_multiples=None,   # np.ndarray, 球壳边缘的 R_void 倍数，默认 [0, 0.1, ..., 2.0]
    save=True,              # bool, 是否保存结果
    save_path=None,         # str, 自定义保存路径
    finder=None, mnu=None, redshift=None,  # 元数据（用于路径构建）
    base_dir=None,          # str, 基础目录
    n_threads=8,            # int, OpenMP 线程数
    verbose=1,             # int, 打印详细程度
    overwrite=False,        # bool, 是否覆盖已有缓存
)
```

**返回值：**
```python
{
    'radius_multiples': np.ndarray,       # 球壳边缘的 R_void 倍数
    'mean_density': np.ndarray,           # shape: (n_voids, n_bins-1)，每个空洞的球壳密度
    'finder': str,                         # finder 名称
    'mnu': float,                         # 中微子质量
    'redshift': float,                    # 红移
    'saved_path': str,                    # 保存路径
}
```

---

### `density_profile_from_halos()` — 从 Halo 目录计算密度轮廓

根据球壳内的 Halo 质量和数量计算空洞密度轮廓（不依赖密度场文件，纯 Python）。

```python
result = density_profile_from_halos(
    void_catalog,           # 空洞目录
    halo_catalog,            # Halo 目录（dict，含 positions/masses）
    radius_multiples=None,   # 同上
    void_radius_key='radius',  # void 半径字段名
    void_center_keys=('x', 'y', 'z'),  # void 中心字段名
    save_path=None, finder=None, mnu=None, redshift=None, base_dir=None,
)
```

**返回值：** 同 `void_density_contour`，但 `'saved_path'` 可能为 None（仅当提供了完整元数据时保存）。

---

## 四、`__init__.py` 导出速查

```python
from analysis import (
    # 核心拟合
    mcmc_fit,
    mcmc_multi_fit,
    compute_correlation_matrix,
    compute_jackknife_covariance,
    model_Gaussian_like,
    MODELS,

    # 分析函数
    void_density_contour,     # VDP
    density_profile_from_halos,
    void_size_function,       # VSF
    void_halo_statistics,     # VHCF
    void_angular_momentum,    # AM
    am_direction_correlation,
    am_magnitude_correlation,
    am_distance_correlation,   # AM_dist
    void_void_xi,             # VV_xi
    halo_halo_xi,             # HH_xi
    halo_void_xi,             # VHCF_xi
    xi_from_structured,
    random_catalog,
    run_significance_test,
)

# 缩写别名
VDP = void_density_contour
VSF = void_size_function
VHCF = void_halo_statistics
AM = void_angular_momentum
AM_dist = am_distance_correlation
VV_xi = void_void_xi
HH_xi = halo_halo_xi
VHCF_xi = halo_void_xi
```

---

## 四、调用示例

```python
from analysis import mcmc_fit, compute_covariance, MODELS

# 1. 单曲线拟合 VDP
result = mcmc_fit(
    x_data=r_bins,
    y_data=delta_mean,
    y_err=delta_err,
    model_name='density_profile',
    n_walkers=32,
    n_steps=2000,
    n_burn=500,
)
print(result['best_params'])
print(result['statistics'])

# 2. 使用协方差矩阵拟合（需提供 Hartlap 修正样本数）
result_cov = mcmc_fit(
    x_data=r_bins,
    y_data=delta_mean,
    cov_matrix=cov_matrix,
    hartlap_n_samples=1000,
    model_name='density_profile',
    n_walkers=32,
    n_steps=2000,
)

# 3. 从 profile 样本直接计算协方差矩阵
cov_result = compute_covariance(
    profiles=all_profiles,    # shape: (n_voids, n_bins)
    save_path='.test/covariance.npz',
)
print(cov_result['correlation_matrix'])

# 4. Jackknife 协方差
jk_cov = compute_jackknife_covariance(
    profiles=all_profiles,
    positions=void_positions,
    box_size=1000.0,
    n_divisions=4,
    save_path='.test/jk_covariance.npz',
)
```

---

## 五、与其他模块的调用关系

```
analysis/
├── mcmc_fit.py ─────────────────────────→ 用于拟合 VDP、VSF、VHCF 等分析结果
│
├── void_contour.py ──────────────────────→ void_density_contour() 输出被 mcmc_fit() 消费
│
├── halo_statistics.py ───────────────────→ void_halo_statistics() 输出被 mcmc_fit() 消费
│
├── angular_momentum.py ──────────────────→ void_angular_momentum() 输出被 mcmc_fit() 消费
│
└── (其他子模块) ──────────────────────────→ 各自输出 profile/correlation
                                              被 compute_covariance() / compute_jackknife_covariance() 处理
```

---

## 六、注意事项

1. **Hartlap 修正**：当使用协方差矩阵拟合时，建议提供 `hartlap_n_samples` 参数进行修正，避免对小样本过拟合。Hartlap 因子 = `(n_samples - n_bins - 2) / (n_samples - 1)`。

2. **先验覆盖**：可通过 `param_priors` 覆盖预定义的先验范围，实现更严格的约束。

3. **置信带采样数**：`_compute_confidence_bands()` 默认从后验采样中抽取 500 条曲线计算置信带，可通过 `n_samples` 参数调整。

4. **Jackknife 最小样本**：`compute_jackknife_covariance()` 要求至少 2 个有效 Jackknife 子样本，否则抛出 `ValueError`。

5. **缓存机制**：`compute_jackknife_covariance()` 和 `compute_covariance()` 均支持通过 `save_path` 缓存结果，设置 `overwrite=False` 可避免重复计算。
