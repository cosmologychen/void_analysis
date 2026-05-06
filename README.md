# Void Analysis Library

空洞分析工具库，用于宇宙学模拟中的空洞（void）统计分析。

## 功能特性

- **多空洞探测器支持**：VoidFinder、vsquared (Voronoi)、VIDE (DIVE)、**DTVoid (DIVE C++ 版)**
- **密度场生成**：CIC (Cloud-In-Cell) 密度场、Voronoi密度场
- **CUBE 数据支持**：支持读取 CUBE 模拟的 Fortran 二进制格式 halo 和密度场数据
- **结构化数据**：统一的空洞目录格式，支持完整版和mini版，采用高效的 **CSR (Compressed Sparse Row)** 扁平化存储架构，极大提升大规模数据下的 I/O 速度。
- **灵活筛选**：R_min（最小半径）、n_min（最少halo数）、n_density（数密度）、**jk_region (64块空间 Jackknife 分区)**
- **Fortran 加速**：VDP 和 AM 相关函数使用 OpenMP 并行，并已修复周期性边界条件 (PBC)，性能提升 1000x+
- **统计严谨性**：MCMC 拟合支持全协方差矩阵输入，并内置 **Anderson-Hartlap 修正**，适用于从 Jackknife 样本估计的误差分析。
- **可配置路径**：支持环境变量和运行时配置，无需硬编码路径

## 分析功能

| 模块 | 缩写 | 功能 | 加速 |
|------|------|------|------|
| `void_contour` | VDP | 空洞密度轮廓、径向密度 profile | Fortran OpenMP (~2000x) |
| `size_function` | VSF | 空洞大小分布函数 | - |
| `halo_statistics` | VHCF | 空洞内halo统计（质量、速度各向异性等） | - |
| `angular_momentum` | AM | 角动量计算（质量加权/非加权）、方向相关性 | Fortran OpenMP |
| `am_distance_correlation` | AM_dist | 角动量-距离相关性 | Fortran OpenMP |
| `void_halo_xi` | VV_xi/HH_xi/VHCF_xi | 两点相关函数 | corrfunc |
| `significance` | - | 空洞显著性检验 | - |

## 安装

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

### 安装依赖

```bash
pip install -e .
```

## 路径配置

本库支持三种路径配置方式（优先级从高到低）：

### 1. 环境变量

```bash
export MASSIVENUS_BASE_DIR=/path/to/MassiveNus
export MASSIVENUS_DATA_DIR=/path/to/data
export MASSIVENUS_RESULT_DIR=/path/to/results
export MASSIVENUS_VAST_PATH=/path/to/VAST/python
export MASSIVENUS_VIDE_PATH=/path/to/vide_public/build
export MASSIVENUS_VENV_PYTHON=/path/to/venv/bin/python
export MASSIVENUS_CUBE_DATA_DIR=/path/to/CUBE/data
```

### 2. 运行时配置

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

### 3. 默认值

自动从项目结构检测，无需手动配置。

## 快速开始

### 1. 加载 CUBE 数据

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

# 或直接指定文件路径
halo = load_CUBE_halo_catalog('/path/to/0.000_halo_560_1.bin')

# 加载密度场
density, cell_size, grid_size = load_CUBE_density_field_by_params('m000_01_500_512_1_0.0_2')
```

### 2. 运行完整管道

```python
from void_analysis.pipeline import void_pipeline, check_status

# 完整流程：运行查找器 -> 结构化 -> Voronoi网格化
result = void_pipeline(
    finder='VoidFinder',  # 或 'vsquared', 'VIDE'
    mnu=0.06,
    redshift=0.5,
    overwrite=False,      # 已存在则跳过
)

# 检查管道状态
status = check_status('VoidFinder', 0.06, 0.5)
# 返回: {'void_catalog': True, 'structured': True, 'voronoi_density': False, ...}
```

### 3. 生成结构化空洞数据

```python
from void_analysis.utils.structure import structure_voids

# 完整流程：读取空洞 → 读取halo → 关联 → 保存
result = structure_voids(
    finder='VoidFinder',
    mnu=0.0,
    redshift=0.0,
)
```

### 4. 加载结构化数据（带筛选）

```python
from void_analysis.utils.structure import load_structured_void

# 加载空洞数据，支持三种筛选
voids = load_structured_void(
    finder='VoidFinder',
    mnu=0.0,
    redshift=0.0,
    R_min=10.0,        # 最小半径筛选 (Mpc/h)
    n_min=5,           # 最少halo数筛选
    n_density=1e-5,    # 数密度筛选 (number/(Mpc/h)^3)
    box_size=512.0,
    use_mini=False,    # True=仅halo IDs，False=完整halo信息
)
```

### 5. 运行分析（支持缩写）

```python
from void_analysis.analysis import (
    VDP, VSF, VHCF, AM, AM_dist, VV_xi, HH_xi, VHCF_xi,
    void_density_contour, void_size_function, void_halo_statistics,
)

# 使用缩写
vdp = VDP(void_catalog=voids, density_field=density_field)
vsf = VSF(void_catalog=voids)
vhcf = VHCF(void_catalog=voids, halo_catalog=halo_cat)
am = AM(void_catalog=voids, halo_stats_data=vhcf, weighted=True)

# 或使用全名
vdp = void_density_contour(void_catalog=voids, density_field=density_field)
```

### 6. 运行Pipeline（支持缩写）

```python
from void_analysis.pipeline import VDP, VSF, VHCF, AM, AM_dist

# 完整流程：加载 -> 分析 -> 保存 -> 绘图
result = VDP(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = VSF(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = VHCF(finder='VoidFinder', mnu=0.06, redshift=0.5)
result = AM(finder='VoidFinder', mnu=0.06, redshift=0.5, weighted=True)
```

### 7. 绘图（支持缩写）

```python
from void_analysis.plot import VDP, VSF, AM, VV_xi

# 绘制结果
VDP(data, save_path='vdp.png')
VSF(data, save_path='vsf.png')
AM(data, save_path='am.png')
VV_xi(data, save_path='xi.png')
```

## CUBE 数据格式

CUBE 模拟数据使用 Fortran stream 格式存储：

### Halo 目录文件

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

### 密度场文件

文件名格式：`0.000_delta_c_1.bin`

- 格式：real4 二进制数组
- 形状：(ng, ng, ng)，默认 ng=512
- 内容：delta = rho/rho_mean - 1

### 目录结构

```
{CUBE_DATA_DIR}/
├── m000_01_500_512_1_0.0_2/
│   ├── 0.000_delta_c_1.bin
│   └── 0.000_halo_560_1.bin
├── m000_02_500_512_1_0.0_2/
│   └── ...
├── m050_01_500_512_1_0.05_2/
│   └── ...
└── m100_01_500_512_1_0.1_2/
    └── ...
```

## 缩写对照表

| 缩写 | 全名 | 说明 |
|------|------|------|
| VDP | void_density_profile | 空洞密度轮廓 |
| VSF | void_size_function | 空洞大小函数 |
| VHCF | void_halo_cross_correlation | 空洞-Halo交叉关联 |
| AM | angular_momentum | 角动量 |
| AM_dist | am_distance | AM-距离相关性 |
| VV_xi | void_void_xi | Void-Void两点相关 |
| HH_xi | halo_halo_xi | Halo-Halo两点相关 |
| VHCF_xi | void_halo_xi | Void-Halo两点相关 |

## 数据结构

### 完整结构化数据

```python
{
    'void_id': array,           # 空洞ID
    'x', 'y', 'z': array,       # 空洞中心坐标
    'radius': array,             # 空洞半径
    'n_halos': array,            # 每个空洞内的halo数
    'halo_ids': array[void_id]->array,  # 每个空洞的halo ID列表
    'halo_pos': array[void_id]->array,  # 每个空洞内halo的位置
    'halo_vel': array[void_id]->array,  # 每个空洞内halo的速度
    'halo_mass': array[void_id]->array, # 每个空洞内halo的质量
    'finder': str,               # 探测器名称
    'mnu': float,                # 中微子质量
    'redshift': float,           # 红移
}
```

### Mini结构化数据

仅包含 `'void_id', 'x', 'y', 'z', 'radius', 'n_halos', 'halo_ids'`，用于内存敏感场景。

## 文件命名规范

```
{type}_{finder}_{mnu}_{z}.npz
```

例如：
- `VDP_VoidFinder_mnv0.06000_0.500.npz`
- `AM_w_VoidFinder_mnv0.06000_0.500.npz` (w=weighted, uw=unweighted)
- `VV_xi_VoidFinder_mnv0.06000_0.500.npz`

## 目录结构

```
{BASE_DIR}/
├── VoidCatalog/                # 原始空洞
│   └── {finder}/{mnu}_{z}/void_catalog.fits
└── analysis/                   # 分析结果
    ├── structured/{finder}/{mnu}_{z}/void_structured*.npz
    ├── VDP/{finder}/{mnu}_{z}/
    ├── VSF/
    ├── VHCF/
    ├── AM/
    ├── AM_distance/
    ├── VHCF_xi/
    ├── VV_xi/
    ├── HH_xi/
    └── plots/

{DATA_DIR}/
└── density/                    # 密度场
    ├── cic/{mnu}_{z}/density_cic*.bin
    └── Voronoi/{mnu}_{z}/density_Voronoi*.bin

{CUBE_DATA_DIR}/                # CUBE 模拟数据
├── m000_01_500_512_1_0.0_2/
│   ├── 0.000_delta_c_1.bin
│   └── 0.000_halo_560_1.bin
└── ...
```

## Fortran 加速模块

### VDP (Void Density Profile)

使用 OpenMP 并行计算空洞密度轮廓，性能提升约 **2000x**：

| 实现 | 2300个void耗时 |
|------|---------------|
| Python | ~40分钟 (2400秒) |
| **Fortran OpenMP (8线程)** | **~1.2秒** |

使用方式：
```python
from void_analysis.analysis.void_contour import void_density_contour

result = void_density_contour(
    void_catalog=voids,
    density_field=density_field,
    density_file='/path/to/density.bin',  # 提供此参数启用Fortran加速
    n_threads=8,
    verbose=1
)
# result['mean_density']: (n_voids, n_bins) - 所有void的profile
# result['acceleration']: 'fortran' 或 'python'
```

Python 可灵活做统计：
```python
# 获取所有 void 的 profile
mean_density = result['mean_density']  # (n_voids, n_bins)

# Python 灵活做统计
mean_profile = np.mean(mean_density, axis=0)      # 平均 profile
std_profile = np.std(mean_density, axis=0)        # 标准差
median_profile = np.median(mean_density, axis=0)  # 中位数
# 按半径分组、按密度筛选等...
```

### AM 相关函数

角动量相关函数使用 Fortran OpenMP 并行计算 O(N²) 复杂度：

```python
from void_analysis.fortran import am_distance_correlation, use_fortran

L_dot, L_prod, cos_angle, n_pairs = am_distance_correlation(
    positions, Lx, Ly, Lz, L_mag, r_edges
)
```

### Fortran 模块结构

| 函数 | 用途 |
|------|------|
| `compute_vdp` | VDP 计算 |
| `am_direction_correlation` | AM 方向相关 |
| `am_magnitude_correlation` | AM 大小相关 |
| `am_distance_correlation` | AM 距离相关 |

**注意**：两点相关函数（`count_pairs_*`）应该使用 `corrfunc` 包，它比手写 Fortran 更快更成熟。

## 两点相关函数说明

支持三种两点相关函数计算，使用 Landy-Szalay 估计量：

$$\xi(r) = \frac{DD - 2DR + RR}{RR}$$

| 类型 | DD对 | DR对 | RR对 |
|------|------|------|------|
| void-void | void-void | void-random | random-random |
| halo-halo | halo-halo | halo-random | random-random |
| halo-void | halo-void | halo-random_void | random_halo-random_void |

推荐使用 `corrfunc` 包件实现，它经过高度优化：
```python
import corrfunc

xi = corrfunc.xi(
    ra1, dec1, cz1,  # 数据1
    ra2, dec2, cz2,  # 数据2
    ra_random, dec_random, cz_random,  # 随机样本
    ...
)
```

## 依赖

- numpy
- scipy
- halotools
- astropy
- corrfunc (推荐，用于两点相关函数)
