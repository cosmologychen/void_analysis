# analysis 模块文档

> 空洞分析的核心统计与拟合模块。提供基于 `emcee` 的贝叶斯参数估计，支持单/多曲线拟合、多种协方差计算、Jackknife 重采样、Ensemble covariance 等。

---

## 一、模块总目标

`analysis` 模块用于计算空洞相关统计量 g(r)，并用模型函数 f(θ, φ, r) 对其进行贝叶斯拟合。模块同时支持：

- **单个模拟的快速测试**（single-run）
- **单模拟内部误差估计**（jackknife / void-to-void covariance）
- **多个独立模拟 realization 的 ensemble covariance 估计**

### 两种使用模式

```
single-run:
    g(r) = 单个模拟中的统计量
    协方差来源: void-to-void scatter 或 jackknife
    用途: 快速测试、debug、单个模拟分析

ensemble:
    g_runs.shape = (n_runs, n_bins)
    g_mean = mean(g_runs, axis=0)
    协方差来源: 多个独立模拟 realization 之间的 scatter
    用途: 多个同参数独立模拟的平均统计量和协方差估计
```

如果最终拟合的是 N_run 个模拟的平均统计量，则应使用：

$$
\bar{g}(r) = \frac{1}{N_{\rm run}} \sum_{k=1}^{N_{\rm run}} g_k(r)
$$

MCMC 输入应为：

```python
mcmc_fit(
    x_data=r,
    y_data=g_mean,
    cov_matrix=cov_mean,  # 注意是 cov_mean, 不是 cov_runs
)
```

---

## 二、模块文件结构

```
analysis/
├── __init__.py                 # 模块导出
├── mcmc_fit.py                 # MCMC 拟合核心
├── void_contour.py             # 空洞密度轮廓 (VDP)
├── size_function.py            # 空洞大小函数 (VSF)
├── halo_statistics.py          # 空洞-暗晕统计 (VHCF)
├── angular_momentum.py          # 角动量分析 (AM)
├── am_distance_correlation.py  # 角动量-距离相关性
├── void_halo_xi.py             # 两点相关函数（VV/HH/HV）
└── significance.py             # 显著性检验
```

---

## 三、Covariance 类型说明

模块支持三类协方差，各有不同来源和用途：

### 1. single-run internal covariance

- **来源**：单个模拟内部的 void-to-void scatter、jackknife 或 bootstrap。
- **计算函数**：`compute_covariance()`、`compute_jackknife_covariance()`
- **用途**：debug、单模拟分析、快速误差估计。
- **MCMC 使用**：当拟合单个模拟的统计量时，直接使用此协方差。

### 2. ensemble covariance

- **来源**：多个独立模拟 realization 之间的 scatter。
- **计算函数**：`compute_ensemble_covariance()`
- **用途**：描述单个 realization 的统计波动。
- **数学定义**：

$$
C^{\rm runs}_{ij} = \frac{1}{N_{\rm run}-1} \sum_{k=1}^{N_{\rm run}} (g_{k,i} - \bar{g}_i)(g_{k,j} - \bar{g}_j)
$$

### 3. covariance of the mean

- **定义**：`cov_mean = cov_runs / n_runs`
- **用途**：拟合多个模拟的平均统计量 g_mean。
- **数学定义**：

$$
C^{\rm mean}_{ij} = \frac{C^{\rm runs}_{ij}}{N_{\rm run}}
$$

**关键区别**：

> 如果 MCMC 拟合的是 ensemble mean，应使用 `cov_mean`；如果拟合的是单个模拟，应使用 single-run covariance 或 diagonal error。

---

## 四、`mcmc_fit.py` 详细函数说明

### 4.1 核心拟合函数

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
    n_walkers=32,         # int, MCMC walkers 数量
    n_steps=2000,         # int, 每条链的步数
    n_burn=500,           # int, 预烧期（burn-in）步数
    progress=True,        # bool, 是否显示进度条
    seed=None,            # int, 随机种子
    # === 新增参数 ===
    covariance_mode='full',   # str, 协方差处理模式
    shrinkage_lambda=None,    # float, shrinkage 收缩系数
    initial_guess=None,       # np.ndarray, walker 初始中心
    initial_scatter=None,     # 标量/数组/字典, walker 初始散布
)
```

**新增参数说明：**

**`covariance_mode`** — 协方差处理模式

| 模式 | 说明 |
|------|------|
| `'full'` | 使用完整协方差矩阵（默认） |
| `'diagonal'` | 只使用协方差矩阵对角线，忽略 bin-to-bin correlation |
| `'shrinkage'` | 将样本协方差向对角协方差收缩，提高矩阵求逆稳定性 |

shrinkage 定义：

$$
C_\lambda = (1-\lambda) C_{\rm sample} + \lambda \cdot {\rm diag}({\rm diag}(C_{\rm sample}))
$$

其中 $0 \le \lambda \le 1$。当 `shrinkage_lambda=None` 时默认使用 0.2。

> 当协方差样本数较少，尤其是 $N_{\rm sample}$ 接近 $N_{\rm bin}$ 时，不建议直接使用 full covariance inverse。

**`initial_guess`** — walker 初始中心位置

- shape: `(n_params,)`
- 若为 `None`，则从先验范围均匀采样初始化
- 对强非线性模型，建议提供 `initial_guess`，否则 walker 可能需要更长 burn-in

**`initial_scatter`** — walker 初始散布

- 可以是标量（所有参数相同散布）、数组 `(n_params,)`、或 `{param_name: scatter}` 字典
- 若为 `None`，取先验范围的 1%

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
    'diagnostics': {                        # MCMC 诊断信息
        'acceptance_fraction': float,      # walker 平均接受率
        'acceptance_fraction_per_walker': np.ndarray,  # 每个 walker 接受率
        'autocorr_time': np.ndarray or None,  # 自相关时间
        'n_effective_samples': int or None,   # 有效样本数
        'max_log_prob': float,             # 最大对数后验概率
        'map_params': dict,                # MAP（最大后验概率）参数
        'n_finite_samples': int,           # 有限样本数
    },
    'metadata': {
        'n_walkers': int,
        'n_steps': int,
        'n_burn': int,
        'covariance_mode': str,
        'shrinkage_lambda': float or None,
    },
}
```

**diagnostics 字段说明：**

| 字段 | 说明 |
|------|------|
| `acceptance_fraction` | emcee walker 的平均接受率，理想范围 0.2~0.5 |
| `acceptance_fraction_per_walker` | 每个 walker 的接受率，用于诊断 walker 健康状况 |
| `autocorr_time` | 自相关时间，用于判断链长度是否足够。链太短时为 None |
| `n_effective_samples` | 估计的有效样本数 = n_samples / max(autocorr_time) |
| `max_log_prob` | 最大对数后验概率值 |
| `map_params` | 最大后验概率（MAP）对应的参数，不同于 posterior median |
| `n_finite_samples` | log_prob 为有限值的样本数 |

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
    **kwargs,                # 传递给 mcmc_fit 的参数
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

### 4.2 协方差计算函数

#### `compute_ensemble_covariance()` — 多模拟 ensemble 协方差（新增）

从多个独立模拟 realization 计算 ensemble 协方差。

```python
result = compute_ensemble_covariance(
    g_runs,             # np.ndarray, shape: (n_runs, n_bins)
    r=None,             # np.ndarray, 可选，径向坐标
    save_path=None,     # str, 缓存保存路径（.npz）
    overwrite=False,    # bool, 是否覆盖已有缓存
)
```

**数学定义：**

$$
\bar{g}_i = \frac{1}{N_{\rm run}} \sum_{k=1}^{N_{\rm run}} g_{k,i}
$$

$$
C^{\rm runs}_{ij} = \frac{1}{N_{\rm run}-1} \sum_{k=1}^{N_{\rm run}} (g_{k,i} - \bar{g}_i)(g_{k,j} - \bar{g}_j)
$$

$$
C^{\rm mean}_{ij} = \frac{C^{\rm runs}_{ij}}{N_{\rm run}}
$$

**返回值：**

```python
{
    'n_runs': int,                          # 有效模拟数
    'n_bins': int,                          # bin 数量
    'r': np.ndarray or None,                # 径向坐标
    'mean_profile': np.ndarray,             # shape: (n_bins,)，ensemble mean
    'std_profile': np.ndarray,              # shape: (n_bins,)，标准差
    'cov_runs': np.ndarray,                 # shape: (n_bins, n_bins)，run 间协方差
    'cov_mean': np.ndarray,                 # shape: (n_bins, n_bins)，mean 的协方差
    'correlation_matrix': np.ndarray,       # shape: (n_bins, n_bins)
    'covariance_type': 'ensemble',
    'n_samples': int,
    'created_at': str,
    'saved_path': str or None,
}
```

> 拟合 ensemble mean 时，MCMC 应使用 `cov_mean`；描述单个 realization 的波动时，使用 `cov_runs`。

---

#### `compute_jackknife_covariance()` — 空间分区 Jackknife 协方差

基于空间分区（将立方体箱分割为 `n_divisions³` 个子区域），每次 leave-one-region-out 计算协方差矩阵。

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

**数学定义：**

将模拟盒子划分为 $N_{\rm JK}$ 个空间区域。第 $k$ 个 jackknife 样本定义为排除第 $k$ 个区域后重新计算得到的统计量 $g^{(-k)}(r)$。

Jackknife 平均：

$$
\bar{g}_i^{\rm JK} = \frac{1}{N_{\rm JK}} \sum_{k=1}^{N_{\rm JK}} g_i^{(-k)}
$$

Jackknife 协方差：

$$
C_{ij}^{\rm JK} = \frac{N_{\rm JK}-1}{N_{\rm JK}} \sum_{k=1}^{N_{\rm JK}} \left(g_i^{(-k)} - \bar{g}_i^{\rm JK}\right) \left(g_j^{(-k)} - \bar{g}_j^{\rm JK}\right)
$$

> $g^{(-k)}$ 是 leave-one-region-out 统计量，不是只使用第 $k$ 个区域得到的统计量。

**返回值：**

```python
{
    'covariance_matrix': np.ndarray,       # shape: (n_bins, n_bins)
    'correlation_matrix': np.ndarray,      # shape: (n_bins, n_bins)
    'jk_profiles': np.ndarray,             # shape: (n_valid_regions, n_bins)
    'mean_profile': np.ndarray,             # Jackknife 估计的平均 profile
    'full_sample_profile': np.ndarray,      # 全样本的平均 profile
    'region_ids': np.ndarray,               # shape: (n_voids,)，每个 void 所属区域 ID
    'region_counts': np.ndarray,            # 每个区域的 void 数量
    'valid_region_ids': np.ndarray,         # 有效区域 ID
    'n_regions': int,                       # 总区域数 = n_divisions³
    'n_valid_regions': int,                 # 有效区域数
    'box_size': float,
    'n_divisions': int,
    'covariance_type': 'jackknife',
    'n_samples': int,
    'n_bins': int,
    'created_at': str,
    'saved_path': str or None,
}
```

---

#### `compute_covariance()` — 直接从 profile 样本计算协方差

从单个模拟内每个 void 的 profile 计算 void-to-void 协方差。逻辑严格贴合 `WL/DT.ipynb` 的 `analyze_profiles`。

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
    'covariance_type': 'single_run_void_to_void',
    'n_samples': int,
    'n_bins': int,
    'created_at': str,
    'saved_path': str or None,
}
```

---

#### `compute_correlation_matrix()` — 多曲线间相关矩阵

```python
result = compute_correlation_matrix(
    curves,             # List[Dict]，含 'x', 'y', 'label', 可选 'fit_result'
    x_common=None,      # np.ndarray, 公共 x 坐标
    method='observed',  # 'observed' 或 'residual'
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

### 4.3 预定义模型库 (`MODELS`)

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
density_profile:        delta_0 ∈ [-2, 0],  beta ∈ [0, 3]
correlation_function:   xi_0 ∈ [0.01, 100], r_0 ∈ [1, 50],     gamma ∈ [0.5, 3]
schechter_function:     phi_star ∈ [1e-8, 1e-2], x_star ∈ [5, 50], alpha ∈ [-3, 0]
Gaussian_like:          A ∈ [-5, 5],        mu ∈ [0, 3],       sigma ∈ [0.01, 2], offset ∈ [-5, 5]
```

---

### 4.4 模型函数接口规范

所有模型函数（预定义和自定义）统一使用以下接口：

```python
model_func(r, **params)
```

例如：

```python
def model_func(r, theta, phi):
    return f(theta, phi, r)
```

`param_names` 决定从 MCMC 参数向量到关键字参数的映射：

```python
params = dict(zip(param_names, theta_vector))
y_model = model_func(x_data, **params)
```

> 严禁混用 `model_func(x, params)`、`model_func(params, x)`、`model_func(x, *params)` 等格式。只保留 `model_func(r, **params)` 一种标准接口。

---

### 4.5 内部辅助函数（不对外暴露）

| 函数名 | 功能 |
|--------|------|
| `_resolve_model()` | 解析模型定义，统一处理预定义和自定义模型 |
| `_log_prior()` | 均匀先验的对数概率 |
| `_log_likelihood()` | 高斯似然函数的对数（支持协方差矩阵、Hartlap 修正） |
| `_log_posterior()` | 后验概率 = log_prior + log_likelihood |
| `_compute_confidence_bands()` | 从后验采样计算拟合曲线的 1σ/2σ 置信带 |
| `_compute_statistics()` | 计算约化卡方、BIC、AIC |

---

## 五、`void_contour.py` — 空洞密度轮廓 (VDP)

### `void_density_contour()` — 从密度场计算 VDP

计算每个空洞周围球壳内的平均密度。支持 Fortran + OpenMP 并行加速。

```python
result = void_density_contour(
    void_catalog,           # dict/Table，含 'data' 键
    box_size,               # float, 箱体边长 (Mpc/h)
    density_file,            # str, 密度场二进制文件路径（Fortran 模式）
    radius_multiples=None,   # np.ndarray, 球壳边缘的 R_void 倍数，默认 [0, 0.1, ..., 2.0]
    save=True,
    save_path=None,
    finder=None, mnu=None, redshift=None,
    base_dir=None,
    n_threads=8,
    verbose=1,
    overwrite=False,
)
```

**返回值：**

```python
{
    'radius_multiples': np.ndarray,
    'mean_density': np.ndarray,           # shape: (n_voids, n_bins-1)
    'finder': str,
    'mnu': float,
    'redshift': float,
    'saved_path': str,
}
```

### `density_profile_from_halos()` — 从 Halo 目录计算密度轮廓

根据球壳内的 Halo 质量和数量计算空洞密度轮廓（纯 Python）。

```python
result = density_profile_from_halos(
    void_catalog,
    halo_catalog,            # dict，含 positions/masses
    radius_multiples=None,
    void_radius_key='radius',
    void_center_keys=('x', 'y', 'z'),
    save_path=None, finder=None, mnu=None, redshift=None, base_dir=None,
)
```

---

## 六、调用示例

### 示例 1：单个模拟快速拟合

```python
from void_analysis.analysis import mcmc_fit, compute_covariance

# 从单个模拟的 VDP 结果计算 void-to-void 协方差
cov_result = compute_covariance(
    profiles=vdp_result['mean_density'],  # shape: (n_voids, n_bins)
    save_path='.test/covariance.npz',
)

# 使用对角线误差快速拟合
result = mcmc_fit(
    x_data=r_centers,
    y_data=cov_result['mean_profile'],
    y_err=cov_result['std_profile'],
    model_name='Gaussian_like',
    n_walkers=32,
    n_steps=2000,
    n_burn=500,
)
print(result['best_params'])
print(result['diagnostics']['acceptance_fraction'])
```

### 示例 2：单个模拟 Jackknife 协方差

```python
from void_analysis.analysis import compute_jackknife_covariance, mcmc_fit

# 计算 Jackknife 协方差
jk_result = compute_jackknife_covariance(
    profiles=vdp_result['mean_density'],
    positions=voids['center'],
    box_size=500.0,
    n_divisions=4,
    save_path='.test/jk_cov.npz',
)

# 使用 Jackknife 协方差拟合（带 Hartlap 修正）
result = mcmc_fit(
    x_data=r_centers,
    y_data=jk_result['full_sample_profile'],
    cov_matrix=jk_result['covariance_matrix'],
    hartlap_n_samples=jk_result['n_valid_regions'],
    model_name='Gaussian_like',
    covariance_mode='full',       # 或 'shrinkage' 提高稳定性
    n_walkers=32,
    n_steps=2000,
    n_burn=500,
)
print(result['best_params'])
print(result['statistics']['chi2_red'])
```

### 示例 3：20 个模拟 ensemble covariance + MCMC

```python
import numpy as np
from void_analysis.analysis import compute_ensemble_covariance, mcmc_fit

# 假设已有 20 个模拟的 VDP 结果
# g_runs[i] = 第 i 个模拟的 mean density profile
g_runs = np.array([vdp_run_i['mean_density_mean'] for i in range(20)])
r_centers = ...  # 径向坐标

# 计算 ensemble 协方差
ens_result = compute_ensemble_covariance(
    g_runs=g_runs,
    r=r_centers,
    save_path='.test/ensemble_cov.npz',
)

print(f'Ensemble mean shape: {ens_result["mean_profile"].shape}')
print(f'cov_runs shape: {ens_result["cov_runs"].shape}')
print(f'cov_mean shape: {ens_result["cov_mean"].shape}')

# 使用 ensemble mean + cov_mean 拟合
result = mcmc_fit(
    x_data=r_centers,
    y_data=ens_result['mean_profile'],
    cov_matrix=ens_result['cov_mean'],   # 关键：使用 cov_mean
    hartlap_n_samples=ens_result['n_runs'],
    model_name='density_profile',
    covariance_mode='shrinkage',          # 20 个 run 建议用 shrinkage
    shrinkage_lambda=0.2,
    initial_guess=[-1.0, 1.0],            # 提供初始猜测加速收敛
    n_walkers=32,
    n_steps=3000,
    n_burn=1000,
)
print(result['best_params'])
print(result['diagnostics'])
```

---

## 七、`__init__.py` 导出速查

```python
from void_analysis.analysis import (
    # 核心拟合
    mcmc_fit,
    mcmc_multi_fit,
    compute_correlation_matrix,
    compute_jackknife_covariance,
    compute_ensemble_covariance,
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
```

---

## 八、与其他模块的调用关系

```
analysis/
├── mcmc_fit.py ─────────────────────────→ 用于拟合 VDP、VSF、VHCF 等分析结果
│   ├── mcmc_fit()                        单曲线 MCMC
│   ├── mcmc_multi_fit()                  多曲线联合拟合
│   ├── compute_covariance()              void-to-void 协方差
│   ├── compute_jackknife_covariance()    Jackknife 协方差
│   └── compute_ensemble_covariance()     ensemble 协方差
│
├── void_contour.py ──────────────────────→ void_density_contour() 输出被 mcmc_fit() 消费
│
├── halo_statistics.py ───────────────────→ void_halo_statistics() 输出被 mcmc_fit() 消费
│
├── angular_momentum.py ──────────────────→ void_angular_momentum() 输出被 mcmc_fit() 消费
│
└── (其他子模块) ──────────────────────────→ 各自输出 profile/correlation
```

---

## 九、注意事项

1. **Hartlap 修正**：当使用协方差矩阵拟合时，建议提供 `hartlap_n_samples` 参数进行修正。Hartlap 因子 = `(n_samples - n_bins - 2) / (n_samples - 1)`。

2. **先验覆盖**：可通过 `param_priors` 覆盖预定义的先验范围。

3. **covariance_mode 选择**：
   - `n_samples >> n_bins` 时可用 `'full'`
   - `n_samples` 接近 `n_bins` 时建议 `'shrinkage'`
   - 快速测试可用 `'diagonal'`

4. **Jackknife 最小样本**：`compute_jackknife_covariance()` 要求至少 2 个有效 Jackknife 子样本。

5. **缓存机制**：所有协方差函数均支持通过 `save_path` + `overwrite=False` 缓存结果。缓存文件包含 `covariance_type`、`n_samples`、`n_bins`、`created_at` 等 metadata。

6. **diagnostics 使用**：检查 `acceptance_fraction` 是否在 0.2~0.5 范围内；`autocorr_time` 为 None 说明链太短；`n_effective_samples` 应远大于参数数量。

7. **MAP vs Median**：`diagnostics['map_params']` 是最大后验概率参数，`best_params` 是 posterior median。非对称后验分布下两者可能差异较大。
