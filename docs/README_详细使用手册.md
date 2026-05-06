# VOID Analysis Library 使用手册

## 目录

1. [总览](#总览)
2. [目录结构](#目录结构)
3. [命名约定与缩写](#命名约定与缩写)
4. [IO 模块 (io/)](#io-模块)
5. [工具模块 (utils/)](#utils-模块)
6. [分析模块 (analysis/)](#analysis-模块)
7. [管道模块 (pipeline/)](#pipeline-模块)
8. [绘图模块 (plot/)](#plot-模块)
9. [使用示例](#使用示例)

---

## 总览

本库用于宇宙学模拟中的空洞（void）分析，支持三个空洞查找器：

| 查找器     | 名称         | Voronoi 密度场 | 特点                      | Python 版本要求 |
| ---------- | ------------ | -------------- | ------------------------- | --------------- |
| VoidFinder | `VoidFinder` | 否             | 基于 FoF 的空洞查找       | 3.8, 3.12       |
| VAST V²    | `vsquared`   | 是             | 基于 Voronoi tessellation | 3.8, 3.12       |
| VIDE       | `VIDE`       | 是             | DIVE 算法，层次空洞结构   | **仅 3.8**      |
| DTVoid     | `DTVoid`     | 否             | DIVE 算法，C++ 实现       | 3.8, 3.12       |

### Python 版本要求

**重要**: 本库支持 Python 3.8 和 Python 3.12，但使用 VIDE 查找器时需要 Python 3.8：

- **Python 3.8**: 完全支持所有功能，包括 VIDE 查找器
- **Python 3.12**: 支持 VoidFinder 和 vsquared 查找器，但不支持 VIDE

**原因**: VIDE 使用了 `imp` 模块，该模块在 Python 3.12 中已被移除。

### 配置 VIDE 环境

如果需要使用 VIDE 查找器，请使用 Python 3.8 环境：

```bash
# 激活 Python 3.8 虚拟环境
source /path/to/venv_void/bin/activate

# 设置 Python 路径
export PYTHONPATH=/path/to/MassiveNus/tools:$PYTHONPATH

# 设置 matplotlib 配置目录（避免权限问题）
export MPLCONFIGDIR=/tmp/mpl_config
```

### 路径配置

本库支持三种路径配置方式（优先级从高到低）：

#### 1. 环境变量

```bash
export MASSIVENUS_BASE_DIR=/path/to/MassiveNus
export MASSIVENUS_DATA_DIR=/path/to/data
export MASSIVENUS_RESULT_DIR=/path/to/results
export MASSIVENUS_VAST_PATH=/path/to/VAST/python
export MASSIVENUS_VIDE_PATH=/path/to/vide_public/build
export MASSIVENUS_VENV_PYTHON=/path/to/venv/bin/python
export MASSIVENUS_CUBE_DATA_DIR=/path/to/CUBE/data
```

#### 2. 运行时配置

```python
from void_analysis import init_config

init_config(
    base_dir='/custom/result/Void',
    data_dir='/custom/DATA',
    cube_data_dir='/custom/CUBE/data',
    vast_path='/custom/VAST/python',
    vide_path='/custom/vide_public/build',
    venv_python='/custom/venv/bin/python',
)
```

#### 3. 默认值

自动从项目结构检测，无需手动配置。

```python
from void_analysis import get_config

# 查看当前配置
config = get_config()
for key, value in config.items():
    print(f'{key}: {value}')
```

### CUBE 数据支持

本库支持读取 CUBE 模拟的 Fortran 二进制格式数据：

#### Halo 目录文件

文件名格式：`0.000_halo_560_1.bin`

```fortran
! Fortran 数据结构
type type_halo_catalog_header
   integer nhalo_tot, nhalo, ninfo
   real linking_parameter
endtype

type type_halo_catalog_array
   real hmass        ! 质量（粒子数）
   real xv(6)        ! [x, y, z, vx, vy, vz]
endtype
```

#### 密度场文件

文件名格式：`0.000_delta_c_1.bin`

- 格式：real4 二进制数组
- 形状：(ng, ng, ng)，默认 ng=512
- 内容：delta = rho/rho_mean - 1

#### 使用示例

```python
from void_analysis import (
    load_CUBE_halo_catalog,
    load_CUBE_halo_catalog_by_params,
    load_CUBE_density_field,
    load_CUBE_density_field_by_params,
    list_available_CUBE_simulations,
)

# 列出可用的模拟
sims = list_available_CUBE_simulations()
print(f'Found {len(sims)} simulations')

# 通过 sim_id 加载 halo 数据
halo = load_CUBE_halo_catalog_by_params('m000_01_500_512_1_0.0_2')
print(f'Halo count: {halo["nhalo"]}')

# 加载密度场
density, cell_size, grid_size = load_CUBE_density_field_by_params('m000_01_500_512_1_0.0_2')
```

### 核心数据类型

1. **空洞目录** (VoidCatalog): 原始空洞查找器输出
2. **结构化空洞** (Structured): 空洞 + 关联的 halo 信息（采用 **CSR 扁平化 HDF5 存储**）
3. **密度场** (Density): 3D 网格化的密度场 (CIC 或 Voronoi)
4. **分析结果**: 各种分析函数的输出

### 物理与统计特性 (2026 重构更新)

| 特性 | 说明 | 备注 |
| --- | --- | --- |
| **PBC 支持** | 全库（含 Fortran/Python/cKDTree）支持周期性边界 | 已修复边缘效应误差 |
| **MCMC 协方差** | 支持 `cov_matrix` 或 `inv_cov` 输入 | 科学严谨的似然评估 |
| **Hartlap 修正** | 内置 Anderson-Hartlap 因子修正 | 纠正小样本估计偏置 |
| **CSR 存储** | 使用连续内存数组代替嵌套 Group | 读取速度提升 >50x |
| **Jackknife** | 自动分配 64 个空间分区标签 (`jk_region`) | 方便协方差矩阵计算 |

### Fortran 加速

本库使用 Fortran + OpenMP 对计算密集型任务进行加速：

| 模块           | 加速方式       | 性能提升   |
| -------------- | -------------- | ---------- |
| VDP (密度轮廓) | Fortran OpenMP | ~2000x     |
| AM 相关函数    | Fortran OpenMP | O(N²) 并行 |
| 两点相关函数   | corrfunc 包    | 高度优化   |

**注意**: 两点相关函数推荐使用 `corrfunc` 包，它比手写 Fortran 更快更成熟。

### 核心 MCMC 拟合 (`mcmc_fit.py`)

支持全协方差矩阵拟合，能够处理数据点之间的互相关（Cross-correlation）。

```python
from void_analysis.analysis import mcmc_fit

# 如果你从 64 个 Jackknife 块计算出了协方差矩阵 C
fit_result = mcmc_fit(
    x_data=r_centers,
    y_data=mean_vdp,
    cov_matrix=C,           # 传入协方差矩阵
    hartlap_n_samples=64,   # 启用 Hartlap 修正
    model_name='density_profile'
)
# 输出包含 best_params, params_err 以及置信带
```

---

## 命名约定与缩写

### 分析类型缩写

所有分析类型都支持缩写和全名两种调用方式：

| 缩写            | 全名                        | 说明                      |
| --------------- | --------------------------- | ------------------------- |
| **VDP**         | void_density_profile        | 空洞密度轮廓              |
| **VSF**         | void_size_function          | 空洞大小函数              |
| **VHCF**        | void_halo_cross_correlation | 空洞-Halo交叉关联（统计） |
| **AM**          | angular_momentum            | 角动量                    |
| **AM_w**        | angular_momentum_weighted   | 质量加权角动量            |
| **AM_uw**       | angular_momentum_unweighted | 非加权角动量              |
| **AM_dist**     | am_distance                 | AM-距离相关性             |
| **AM_mag_dist** | am_magnitude_distance       | AM模-距离相关性           |
| **VV_xi**       | void_void_xi                | Void-Void两点相关         |
| **HH_xi**       | halo_halo_xi                | Halo-Halo两点相关         |
| **VHCF_xi**     | void_halo_xi                | Void-Halo两点相关         |

### 函数别名

#### Analysis 模块

```python
from void_analysis.analysis import (
    VDP,                    # = void_density_contour
    VSF,                    # = void_size_function
    VHCF,                   # = void_halo_statistics
    AM,                     # = void_angular_momentum
    AM_dist,                # = am_distance_correlation
    VV_xi,                  # = void_void_xi
    HH_xi,                  # = halo_halo_xi
    VHCF_xi,                # = halo_void_xi
)
```

#### Pipeline 模块

```python
from void_analysis.pipeline import (
    VDP,                    # = contour_pipeline
    VSF,                    # = size_function_pipeline
    VHCF,                   # = halo_stats_pipeline
    AM,                     # = angular_momentum_pipeline
    AM_dist,                # = am_distance_pipeline
    VV_xi,                  # xi_pipeline(xi_type='void_void')
    HH_xi,                  # xi_pipeline(xi_type='halo_halo')
    VHCF_xi,                # xi_pipeline(xi_type='halo_void')
)
```

#### Plot 模块

```python
from void_analysis.plot import (
    VDP,                    # = plot_void_density_contour
    VSF,                    # = plot_size_function
    AM,                     # = plot_angular_momentum
    AM_dist,                # = plot_am_distance_correlation
    VV_xi,                  # = plot_void_halo_xi
    HH_xi,                  # = plot_void_halo_xi
    VHCF_xi,                # = plot_void_halo_xi
)
```

### 统一文件命名

```
{type}_{finder}_{mnu}_{z}.{ext}
```

- `type`: `VDP`, `VSF`, `VHCF`, `AM_w`, `VV_xi` 等
- `finder`: `VoidFinder`, `vsquared`, `VIDE`
- `mnu`: `mnv0.06000` 格式
- `z`: `0.500` 格式

---

## 目录结构

```
{PROJECT_ROOT}/
├── tools/void_analysis/              # 主库
│   ├── io/                          # 数据加载
│   │   ├── voidfinder.py            # VoidFinder 加载/运行
│   │   ├── vsquared.py              # vsquared 加载/运行/Voronoi转化
│   │   ├── vide.py                  # VIDE 加载/运行/Voronoi转化
│   │   ├── density_field.py         # 密度场加载/计算
│   │   └── halo_reader.py           # Halo 目录加载（含 CUBE 支持）
│   ├── utils/                       # 工具函数
│   │   ├── config.py                # 配置管理（新增）
│   │   ├── path_builder.py          # 路径构建
│   │   ├── structure.py             # 结构化空洞
│   │   ├── load_utils.py            # 加载工具
│   │   └── save_utils.py            # 保存工具
│   ├── analysis/                    # 分析函数
│   │   ├── void_contour.py          # VDP: 密度轮廓
│   │   ├── size_function.py         # VSF: 大小函数
│   │   ├── halo_statistics.py       # VHCF: Halo统计
│   │   ├── angular_momentum.py      # AM: 角动量
│   │   ├── am_distance_correlation.py # AM_dist: AM-距离相关
│   │   ├── void_halo_xi.py         # VV_xi/HH_xi/VHCF_xi: 两点相关
│   │   └── significance.py         # 显著性检验
│   ├── pipeline/                    # 完整工作流
│   │   ├── void_pipeline.py         # 统一管道函数
│   │   ├── void_finder_runner.py    # 查找器运行器
│   │   ├── contour_pipeline.py
│   │   ├── size_function_pipeline.py
│   │   ├── halo_stats_pipeline.py
│   │   ├── angular_momentum_pipeline.py
│   │   ├── am_distance_pipeline.py
│   │   └── xi_pipeline.py
│   └── plot/                       # 绘图函数
│       ├── contour_plot.py
│       ├── size_function_plot.py
│       ├── angular_momentum_plot.py
│       └── xi_plot.py
├── result/Void/                    # 结果目录
│   ├── VoidCatalog/                # 原始空洞
│   │   └── {finder}/{mnu}_{z}/void_catalog.fits
│   └── analysis/                   # 分析结果
│       ├── structured/{finder}/{mnu}_{z}/void_structured*.npz
│       ├── VDP/{finder}/{mnu}_{z}/VDP*.npz
│       ├── VSF/
│       ├── VHCF/
│       ├── AM/
│       ├── AM_distance/
│       ├── VHCF_xi/
│       ├── VV_xi/
│       ├── HH_xi/
│       └── plots/
├── DATA/density/                   # 密度场
│   ├── cic/{mnu}_{z}/density_cic*.bin
│   └── Voronoi/{mnu}_{z}/density_Voronoi*.bin
└── CUBE/data/                      # CUBE 模拟数据（新增）
    ├── m000_01_500_512_1_0.0_2/
    │   ├── 0.000_delta_c_1.bin
    │   └── 0.000_halo_560_1.bin
    ├── m050_01_500_512_1_0.05_2/
    └── m100_01_500_512_1_0.1_2/
```

---

## IO 模块

### 配置管理 (`config.py`)

```python
from void_analysis import init_config, get_config, get_path

# 查看当前配置
config = get_config()
for key, value in config.items():
    print(f'{key}: {value}')

# 自定义配置
init_config(
    base_dir='/custom/result/Void',
    data_dir='/custom/DATA',
    cube_data_dir='/custom/CUBE/data',
)

# 获取单个配置项
cube_dir = get_path('CUBE_DATA_DIR')
```

### 路径构建函数

```python
from void_analysis.utils.path_builder import (
    build_void_catalog_path,
    build_density_path,
    build_analysis_path,
    build_structured_path,
)

# 构建空洞目录路径
path = build_void_catalog_path(finder, mnu, redshift)
# → 'VoidCatalog/{finder}/mnv0.06000_0.500/void_catalog_{finder}_mnv0.06000_0.500.fits'

# 构建密度场路径
path = build_density_path(mnu, redshift, density_type='cic')
# → 'DATA/density/cic/mnv0.06000_0.500/density_cic_mnv0.06000_0.500.bin'

# 构建分析结果路径（支持缩写）
path = build_analysis_path('VDP', finder, mnu, redshift)
# 或
path = build_analysis_path('void_density_profile', finder, mnu, redshift)
# → 'analysis/VDP/{finder}/mnv0.06000_0.500/VDP_{finder}_mnv0.06000_0.500.npz'

# 构建结构化空洞路径
path = build_structured_path(finder, mnu, redshift)
# → 'analysis/structured/{finder}/mnv0.06000_0.500/void_structured_{finder}_mnv0.06000_0.500.npz'
```

### 统一空洞加载

```python
from void_analysis.io import load_void_catalog

# 加载任意查找器的空洞目录
result = load_void_catalog('VoidFinder', path='/path/to/catalog.fits')
# result = {
#     'finder': 'VoidFinder',
#     'data': astropy Table,
#     'header': {...},
#     'path': '/path/to/catalog.fits',
# }

result = load_void_catalog('vsquared', path='/path/to/void.fits')
result = load_void_catalog('VIDE', sample_dir='/path/to/VIDE/output/')
```

### 专用加载函数

```python
from void_analysis.io import (
    load_voidfinder,     # VoidFinder
    load_vsquared,       # vsquared
    load_vide,           # VIDE
)

# VoidFinder
result = load_voidfinder('/path/to/void_catalog.fits', mode='maximals')
# 输入: path (str), mode ('maximals' | 'holes')
# 输出: dict with 'finder', 'data', 'header', 'path', 'mode'

# vsquared
result = load_vsquared('/path/to/void_catalog.fits')
# 输入: path (str)
# 输出: dict with 'finder', 'data', 'header', 'path'

# VIDE
result = load_vide('/path/to/VIDE/output/', portion='central', load_particles=False)
# 输入: sample_dir (str), portion ('central'|'all'), load_particles (bool)
# 输出: dict with 'finder', 'data', 'header', 'path', 'portion', 'n_voids'
```

### Halo 目录加载

```python
from void_analysis.io import load_halo_catalog

# 从 halotools 加载 halo 目录
halo_cat = load_halo_catalog(mnu=0.06, redshift=0.5, mini=True)
# 输入: mnu (float), redshift (float), mini (bool)
# 输出: dict with 'positions', 'velocities', 'masses', 'ids', 'simname'
```

### 密度场操作

```python
from void_analysis.io import (
    load_density_field,
    compute_cic_density,
    save_density_field,
    convert_voronoi_to_grid,
)

# 加载密度场
density, cell_size, grid_size = load_density_field('/path/to/density.bin')
# 输入: field_path (str)
# 输出: tuple (density_field, cell_size, grid_size)
#       density_field: 3D array (delta = rho/rho_mean - 1)

# 计算 CIC 密度场
density = compute_cic_density(
    positions=halo_positions,    # (N, 3) array
    masses=halo_masses,          # (N,) array, optional
    grid_size=256,               # int
    box_size=512.0,              # float
    save=True,                   # 是否保存
    mnu=0.06,                    # 保存时需要
    redshift=0.5,               # 保存时需要
)
# 输入: positions (np.ndarray), masses (np.ndarray, optional), grid_size, box_size, save, mnu, redshift
# 输出: density_field (3D array) 或 tuple

# 保存密度场
path = save_density_field(density, mnu=0.06, redshift=0.5, density_type='cic')
# 输入: density_field, mnu, redshift, density_type ('cic'|'Voronoi'), box_size
# 输出: save path

# Voronoi → 网格 (vsquared)
from void_analysis.io import convert_voronoi_to_grid
density, cell_size, grid_size = convert_voronoi_to_grid(
    tessellation_path='/path/to/tessellation.pkl',
    particle_positions=positions,
    mnu=0.06,
    redshift=0.5,
    grid_size=256,
    box_size=512.0,
)
# 输入: tessellation_path, particle_positions, mnu, redshift, grid_size, box_size
# 输出: tuple (density_field, cell_size, grid_size)

# Voronoi → 网格 (VIDE)
from void_analysis.io import convert_vide_voronoi_to_grid
density, cell_size, grid_size = convert_vide_voronoi_to_grid(
    sample_dir='/path/to/VIDE/output/',
    mnu=0.06,
    redshift=0.5,
    grid_size=256,
    box_size=512.0,
)
```

---

## Utils 模块

### 结构化空洞

```python
from void_analysis.utils.structure import (
    structure_voids,
    load_structured_void,
    filter_voids_by_radius,
    filter_voids_by_n_halos,
    filter_voids_by_density,
)

# 创建结构化空洞目录
result = structure_voids(
    finder='VoidFinder',      # 'VoidFinder' | 'vsquared' | 'VIDE'
    mnu=0.06,
    redshift=0.5,
    void_path=None,           # 可选，指定路径
    halo_catalog=None,        # 可选，预加载的 halo 目录
    mini=True,                # 是否使用 mini 版本
    base_dir=None,            # 默认使用 ANALYSIS_DIR
)
# 输出: {
#     'finder': str,
#     'mnu': float,
#     'redshift': float,
#     'halo_catalog_path': str,
#     'void_path': str,
#     'structured_path': str,
#     'mini_path': str,
#     'n_voids': int,
#     'data': dict,
# }

# 加载结构化空洞（支持筛选）
voids = load_structured_void(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    R_min=10.0,              # 最小半径筛选 (Mpc/h)
    n_min=5,                # 最少 halo 数筛选
    n_density=1e-5,          # 数密度筛选 (number/(Mpc/h)^3)
    box_size=512.0,         # 用于计算 n_density 的 box 大小
    use_mini=False,         # 加载 mini 版本
    base_dir=None,
)
# 输出: dict with 'void_id', 'x', 'y', 'z', 'radius', 'n_halos', 'halo_ids',
#         'halo_pos', 'halo_vel', 'halo_mass', 'filter_info', ...

# 筛选函数
voids = filter_voids_by_radius(voids, R_min=10.0)
voids = filter_voids_by_n_halos(voids, n_min=5)
voids = filter_voids_by_density(voids, n_density=1e-5, box_size=512.0)
```

### 保存和加载工具

```python
from void_analysis.utils import (
    save_analysis_result,
    append_to_structured,
    normalize_analysis_type,
    VDP,
    VSF,
    VHCF,
    AM,
    AM_dist,
)

# 保存分析结果（支持缩写）
path = save_analysis_result(
    analysis_type='VDP',        # 或 'void_density_profile', 'contour'
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    data={'key': value},
    base_dir=None,
)
# 输入: analysis_type, finder, mnu, redshift, data (dict), base_dir
# 输出: save path

# 追加分析结果到结构化数据
path = append_to_structured(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    analysis_type='VDP',
    data={'mean_density': density_array},
    base_dir=None,
)
# 将分析结果追加到已有的结构化空洞文件中

# 规范化分析类型名称
canonical = normalize_analysis_type('contour')    # → 'VDP'
canonical = normalize_analysis_type('VDP')        # → 'VDP'
canonical = normalize_analysis_type('size_func')  # → 'VSF'

# 加载分析结果（使用缩写）
vdp_data = VDP('VoidFinder', mnu=0.06, redshift=0.5)
vsf_data = VSF('VoidFinder', mnu=0.06, redshift=0.5)
vhcf_data = VHCF('VoidFinder', mnu=0.06, redshift=0.5)
am_data = AM('VoidFinder', mnu=0.06, redshift=0.5)
am_dist_data = AM_dist('VoidFinder', mnu=0.06, redshift=0.5)
```

---

## Analysis 模块

### 1. VDP - 密度轮廓 (`void_contour.py`)

**Fortran 加速**: 使用 OpenMP 并行计算，性能提升约 **2000x**。

| 实现                       | 2300个void耗时   |
| -------------------------- | ---------------- |
| Python                     | ~40分钟 (2400秒) |
| **Fortran OpenMP (8线程)** | **~1.2秒**       |

```python
from void_analysis.analysis import VDP, void_density_contour

# 使用缩写
vdp = VDP(
    void_catalog=voids,                    # 结构化空洞数据
    density_field=density,                 # 3D 密度场 array
    density_file='/path/to/density.bin',   # 提供 density_file 启用 Fortran 加速
    radius_multiples=np.linspace(0, 2.0, 21),  # 半径倍数数组
    cell_size=2.0,                         # 网格大小
    n_threads=8,                           # OpenMP 线程数
    verbose=1,                             # 进度输出
    save_path=None,                        # 保存路径，为 None 时自动构建
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输入:
#   - void_catalog: dict with 'x', 'y', 'z', 'radius'
#   - density_field: 3D numpy array (delta)
#   - density_file: 密度场文件路径，提供此参数启用 Fortran 加速
#   - radius_multiples: array of r/R_void multiples
#   - cell_size: grid cell size in Mpc/h
#   - n_threads: OpenMP 线程数 (默认 8)
# 输出: dict with:
#   - 'radius_multiples': shell edge multiples
#   - 'r_shell_centers': shell center r values
#   - 'mean_density': mean density in each shell (N_voids, N_bins)
#   - 'n_cells': number of cells in each shell (N_voids, N_bins)
#   - 'acceleration': 'fortran' or 'python'
#   - 'saved_path': path where data was saved
```

**Python 灵活统计**:

Fortran 只返回所有 void 的 profile，统计在 Python 中灵活实现：

```python
import numpy as np

# 获取所有 void 的 profile
mean_density = vdp['mean_density']  # (n_voids, n_bins)

# Python 灵活做统计
mean_profile = np.mean(mean_density, axis=0)      # 平均 profile
std_profile = np.std(mean_density, axis=0)        # 标准差
median_profile = np.median(mean_density, axis=0)  # 中位数

# 按半径分组
large_voids = mean_density[voids['radius'] > 20]  # 大 void 的 profile
small_voids = mean_density[voids['radius'] < 10]  # 小 void 的 profile
```

### 2. VSF - 大小函数 (`size_function.py`)

```python
from void_analysis.analysis import VSF, void_size_function

vsf = VSF(
    void_catalog=voids,           # 结构化空洞数据
    volume=None,                  # 体积，为 None 时从 header 获取
    r_edges=np.arange(10, 101, 5), # 半径 bins
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输入:
#   - void_catalog: dict with 'radius'
#   - volume: survey volume in (Mpc/h)^3
#   - r_edges: radius bin edges
# 输出: dict with:
#   - 'r_centers': bin centers
#   - 'n_R': void count per volume per radius
#   - 'dN': number of voids in each bin
```

### 3. VHCF - Halo 统计 (`halo_statistics.py`)

**注意**: 此函数目前只在等效球中统计 (r < R_void)。对于更精确的空洞-Halo关联，建议使用 `structure` 模块。

```python
from void_analysis.analysis import VHCF, void_halo_statistics

vhcf = VHCF(
    void_catalog=voids,           # 结构化空洞数据
    halo_catalog=halo_cat,        # halo 目录
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输入:
#   - void_catalog: dict with 'x', 'y', 'z', 'radius'
#   - halo_catalog: dict with 'positions', 'masses', 'velocities', 'ids'
# 输出: dict with:
#   - 'void_id': void IDs
#   - 'n_halos': number of halos per void
#   - 'halo_ids': list of halo IDs for each void
#   - 'total_mass': total halo mass per void
#   - 'mean_mass': mean halo mass per void
#   - 'halo_props': dict with 'pos', 'vel', 'mass', 'void_id'
```

### 4. AM - 角动量 (`angular_momentum.py`)

**Fortran 加速**: O(N²) 计算使用 OpenMP 并行。

```python
from void_analysis.analysis import AM, void_angular_momentum

am_data = AM(
    void_catalog=voids,           # 结构化空洞数据
    halo_stats_data=vhcf,         # VHCF 结果
    weighted=True,                # True: 质量加权, False: 非加权
    n_min=20,                     # 最少 halo 数
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输入:
#   - void_catalog: dict with 'x', 'y', 'z', 'radius'
#   - halo_stats_data: dict from VHCF
#   - weighted: mass-weighted or unweighted
#   - n_min: minimum number of halos
# 输出: dict with:
#   - 'L_x', 'L_y', 'L_z': angular momentum components
#   - 'L_mag': magnitude
#   - 'L_norm': normalized direction (unit vector)
#   - 'weighted': bool
#   - 'n_min': minimum halos used
#   - 'acceleration': 'fortran' or 'python'
```

### 5. AM_dist - AM-距离相关 (`am_distance_correlation.py`)

**Fortran 加速**: O(N²) 计算使用 OpenMP 并行。

```python
from void_analysis.analysis import AM_dist, am_distance_correlation

am_dist = AM_dist(
    void_catalog=voids,           # 结构化空洞数据
    am_data=am_data,              # 角动量数据
    r_edges=np.arange(0, 151, 10), # 距离 bins
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输入:
#   - void_catalog: dict with 'x', 'y', 'z'
#   - am_data: dict from AM
#   - r_edges: distance bin edges
# 输出: dict with:
#   - 'r_centers': bin centers
#   - 'L_dot': average L dot product
#   - 'L_mag_product': average L magnitude product
#   - 'cos_angle': average cosine of angle between L vectors
#   - 'n_pairs': number of pairs in each bin
```

### 6. 两点相关函数 (`void_halo_xi.py`)

**推荐使用 corrfunc 包**: corrfunc 是经过高度优化的两点相关函数库，比手写 Fortran 更快更成熟。

```python
from void_analysis.analysis import (
    VV_xi,
    HH_xi,
    VHCF_xi,
    void_void_xi,
    halo_halo_xi,
    halo_void_xi,
)

# Void-Void xi (VV_xi)
xi_vv = VV_xi(
    void_positions=void_centers,   # (N, 3) array
    r_edges=np.linspace(0, 100, 51),
    n_random=None,                 # 随机点数，为 None 则同 data 数
    box_size=512.0,
    xi_estimator='LS',            # 'LS' (Landy-Szalay) or 'DP' (Davis-Peebles)
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
# 输出: dict with 'r_centers', 'xi', 'DD', 'DR', 'RR', 'acceleration'

# Halo-Halo xi (HH_xi)
xi_hh = HH_xi(
    halo_positions=halo_positions,
    r_edges=np.linspace(0, 100, 51),
    n_random=None,
    box_size=512.0,
    xi_estimator='LS',
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)

# Halo-Void xi (VHCF_xi)
xi_hv = VHCF_xi(
    halo_positions=halo_positions,
    void_positions=void_centers,
    r_edges=np.linspace(0, 100, 51),
    n_random_halo=None,
    n_random_void=None,
    box_size=512.0,
    xi_estimator='LS',
    save_path=None,
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    base_dir=None,
)
```

### 7. 显著性检验 (`significance.py`)

```python
from void_analysis.analysis import run_significance_test

sig = run_significance_test(
    void_catalog=voids,
    property_name='L',
    n_bootstrap=100,
    confidence_level=0.95,
)
# 输入:
#   - void_catalog: structured void data
#   - property_name: 'L', 'radius', 'n_halos', etc.
#   - n_bootstrap: bootstrap iterations
#   - confidence_level: confidence level
# 输出: dict with test results
```

---

## Pipeline 模块

### 统一管道函数 (`void_pipeline.py`)

```python
from void_analysis.pipeline import void_pipeline, check_status, PipelineResult

# 完整流程：运行查找器 -> 结构化 -> Voronoi网格化
result = void_pipeline(
    finder='VoidFinder',          # 'VoidFinder' | 'vsquared' | 'VIDE'
    mnu=0.06,
    redshift=0.5,
    halo_catalog=None,            # 可选，预加载的 halo 目录
    halo_positions=None,          # 可选，halo 位置
    output_dir=None,              # 输出目录
    box_size=512.0,               # box 大小
    grid_size=256,                # Voronoi 网格大小
    overwrite=False,              # 是否覆盖已有结果
    skip_structure=False,         # 是否跳过结构化
    skip_voronoi=False,           # 是否跳过 Voronoi 转换
    run_finder=True,              # 是否运行查找器
    **kwargs,                     # 传递给查找器的其他参数
)
# 输出: PipelineResult dataclass
#   - status: dict with 'void_catalog', 'structured', 'voronoi_density'
#   - void_catalog_path: str or None
#   - structured_path: str or None
#   - voronoi_density_path: str or None
#   - finder: str
#   - mnu: float
#   - redshift: float

# 检查管道状态
status = check_status('VoidFinder', 0.06, 0.5)
# 输出: dict with:
#   - 'void_catalog': bool
#   - 'structured': bool
#   - 'voronoi_density': bool (仅 vsquared 和 VIDE)
#   - 'void_catalog_path': str or None
#   - 'structured_path': str or None
#   - 'voronoi_density_path': str or None
```

### 分析管道（支持缩写）

```python
from void_analysis.pipeline import (
    VDP,                    # = contour_pipeline
    VSF,                    # = size_function_pipeline
    VHCF,                   # = halo_stats_pipeline
    AM,                     # = angular_momentum_pipeline
    AM_dist,                # = am_distance_pipeline
    VV_xi,                  # xi_pipeline(xi_type='void_void')
    HH_xi,                  # xi_pipeline(xi_type='halo_halo')
    VHCF_xi,                # xi_pipeline(xi_type='halo_void')
)

# VDP 完整流程
result = VDP(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    density_field=None,           # 可选，预加载的密度场
    density_field_path=None,      # 密度场路径
    void_catalog_path=None,       # 空洞路径
    structured_path=None,         # 结构化空洞路径
    save=True,                    # 是否保存结果
    plot=True,                    # 是否绘图
    show=True,                   # 是否显示图形
    plot_path=None,               # 绘图路径
    **kwargs,                     # 传递给分析函数的参数
)

# VSF 完整流程
result = VSF(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    r_edges=np.arange(10, 101, 5),
    save=True,
    plot=True,
    show=True,
)

# VHCF 完整流程
result = VHCF(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    halo_catalog=None,
    save=True,
    plot=True,
    show=True,
)

# AM 完整流程
result = AM(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    weighted=True,
    n_min=20,
    save=True,
    plot=True,
    show=True,
)

# AM_dist 完整流程
result = AM_dist(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    r_edges=np.arange(0, 151, 10),
    save=True,
    plot=True,
    show=True,
)

# 两点相关函数
result = VV_xi(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    r_edges=np.linspace(0, 100, 51),
    save=True,
    plot=True,
    show=True,
)
```

---

## Plot 模块

绘图函数支持缩写调用：

```python
from void_analysis.plot import (
    VDP,                    # = plot_void_density_contour
    VSF,                    # = plot_size_function
    AM,                     # = plot_angular_momentum
    AM_dist,                # = plot_am_distance_correlation
    VV_xi,                  # = plot_void_halo_xi
    HH_xi,                  # = plot_void_halo_xi
    VHCF_xi,                # = plot_void_halo_xi
    plot_void_density_contour,
    plot_size_function,
    plot_angular_momentum,
    plot_am_distance_correlation,
    plot_void_halo_xi,
    plot_contour_comparison,
    plot_size_function_comparison,
    plot_xi_comparison,
)

# 使用缩写
VDP(data, save_path='vdp.png', show=True)
VSF(data, save_path='vsf.png', show=True)
AM(data, save_path='am.png', show=True)
VV_xi(data, save_path='xi.png', show=True)

# show参数说明
# show=True: 显示图形（默认）
# show=False: 不显示图形，只保存到文件（如果指定了save_path）
# 当show=False时，图形会自动关闭，避免内存泄漏

# 使用全名
plot_void_density_contour(data, save_path='vdp.png', show=True)
plot_size_function(data, save_path='vsf.png', show=True)
plot_angular_momentum(data, save_path='am.png', show=True)
plot_void_halo_xi(data, save_path='xi.png', show=True)

# 比较图
plot_contour_comparison(data_list, labels, save_path='comparison.png')
plot_size_function_comparison(data_list, labels, save_path='comparison.png')
plot_xi_comparison(data_list, labels, save_path='comparison.png')
```

---

## 使用示例

### 完整工作流示例

```python
from void_analysis.pipeline import void_pipeline, VDP, VSF, VHCF, AM

# 1. 运行完整管道
result = void_pipeline(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    overwrite=False,
)
print(f"Void catalog: {result.void_catalog_path}")
print(f"Structured: {result.structured_path}")

# 2. 运行分析管道
vdp_result = VDP(finder='VoidFinder', mnu=0.06, redshift=0.5)
vsf_result = VSF(finder='VoidFinder', mnu=0.06, redshift=0.5)
vhcf_result = VHCF(finder='VoidFinder', mnu=0.06, redshift=0.5)
am_result = AM(finder='VoidFinder', mnu=0.06, redshift=0.5, weighted=True)

# 3. 绘图
from void_analysis.plot import VDP, VSF, AM
VDP(vdp_result['data'], save_path='vdp.png')
VSF(vsf_result['data'], save_path='vsf.png')
AM(am_result['data'], save_path='am.png')
```

### 手动分步示例

```python
from void_analysis.io import load_void_catalog, load_halo_catalog, load_density_field
from void_analysis.utils.structure import structure_voids, load_structured_void
from void_analysis.analysis import VDP, VSF, VHCF, AM
from void_analysis.plot import VDP as plot_VDP

# 1. 加载原始数据
void_cat = load_void_catalog('VoidFinder', path='/path/to/catalog.fits')
halo_cat = load_halo_catalog(mnu=0.06, redshift=0.5)
density, cell_size, grid_size = load_density_field('/path/to/density.bin')

# 2. 创建结构化空洞
structured = structure_voids(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    mini=True,
)

# 3. 加载结构化空洞（带筛选）
voids = load_structured_void(
    finder='VoidFinder',
    mnu=0.06,
    redshift=0.5,
    R_min=10.0,
    n_min=5,
)

# 4. 运行分析
vdp = VDP(void_catalog=voids, density_field=density, cell_size=cell_size)
vsf = VSF(void_catalog=voids)
vhcf = VHCF(void_catalog=voids, halo_catalog=halo_cat)
am = AM(void_catalog=voids, halo_stats_data=vhcf, weighted=True)

# 5. 绘图
plot_VDP(vdp, save_path='vdp.png')
```

### 多样本比较示例

```python
from void_analysis.pipeline import VDP, VSF
from void_analysis.plot import plot_contour_comparison, plot_size_function_comparison

# 运行多个样本
mnu_values = [0.0, 0.06, 0.12]
vdp_results = []
vsf_results = []

for mnu in mnu_values:
    vdp = VDP(finder='VoidFinder', mnu=mnu, redshift=0.5)
    vsf = VSF(finder='VoidFinder', mnu=mnu, redshift=0.5)
    vdp_results.append(vdp['data'])
    vsf_results.append(vsf['data'])

# 比较图
labels = [f'mnu={mnu}' for mnu in mnu_values]
plot_contour_comparison(vdp_results, labels, save_path='vdp_comparison.png')
plot_size_function_comparison(vsf_results, labels, save_path='vsf_comparison.png')
```
