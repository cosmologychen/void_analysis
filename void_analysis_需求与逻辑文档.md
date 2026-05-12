# Void Analysis 需求与逻辑文档

> 版本：v4.0 定稿  
> 用途：重构实现指引

---

## 一、系统概述

VOID Analysis 库用于宇宙学模拟中的空洞（void）统计分析。

### 1.1 核心能力

| 能力 | 说明 |
|------|------|
| 多空洞探测器 | VoidFinder、vsquared、VIDE、DTVoid |
| 密度场生成 | CIC (Cloud-In-Cell)、Voronoi Tessellation |
| CUBE 数据支持 | Fortran 二进制格式读取 |
| 结构化存储 | CSR 扁平化格式，完整版/mini版 |
| 筛选功能 | R_min、n_min、n_density、Jackknife 区域 |
| Fortran 加速 | VDP、AM 函数 OpenMP 并行 (~2000x) |
| 统计分析 | 大小函数、密度轮廓、角动量、两点相关、显著性检验 |
| 统计严谨性 | MCMC 拟合 + Anderson-Hartlap 修正 |

### 1.2 目录结构

```
void_analysis/
├── __init__.py              # 主入口
├── io/                      # 数据输入输出
│   ├── halo_reader.py       # Halo 目录读取
│   ├── density_field.py     # 密度场处理
│   ├── voidfinder.py       # VoidFinder 空洞探测
│   ├── vsquared.py         # Vsquared 空洞探测
│   ├── vide.py             # VIDE 空洞探测
│   └── dtvoid.py           # DTVoid 空洞探测
├── pipeline/                # 分析流程
│   ├── void_pipeline.py    # 主空洞探测流程
│   ├── contour_pipeline.py # 密度轮廓分析
│   ├── size_function_pipeline.py    # 空洞大小函数
│   ├── halo_stats_pipeline.py        # Halo统计
│   ├── angular_momentum_pipeline.py   # 角动量分析
│   ├── am_distance_pipeline.py       # 角动量关联
│   ├── xi_pipeline.py      # 两点相关函数
│   └── void_finder_runner.py  # 探测器运行器
├── analysis/                # 核心分析函数
│   ├── void_contour.py     # VDP
│   ├── size_function.py     # VSF
│   ├── halo_statistics.py  # VHCF
│   ├── angular_momentum.py # AM
│   ├── am_distance_correlation.py    # AM_dist
│   ├── void_halo_xi.py     # VV/HH/VH_xi
│   ├── significance.py     # 显著性检验
│   └── mcmc_fit.py         # MCMC 拟合
├── plot/                   # 绘图函数
│   ├── contour_plot.py
│   ├── size_function_plot.py
│   ├── angular_momentum_plot.py
│   ├── xi_plot.py
│   └── mcmc_plot.py
├── utils/                  # 工具函数
│   ├── structure.py        # 结构化数据
│   ├── config.py           # 配置管理
│   ├── path_builder.py    # 路径构建
│   ├── load_utils.py      # 数据加载
│   ├── save_utils.py      # 数据保存
│   └── visualization.py   # 可视化工具
└── fortran/                # Fortran 加速模块
    ├── density_contour.f90 # VDP
    └── am_correlation.f90  # AM
```

---

## 二、功能需求规格

### 2.1 空洞探测器

| 探测器 | 算法 | 输入 | 输出 | 特殊要求 |
|--------|------|------|------|----------|
| VoidFinder | VAST 密度场 | Halo 目录 | FITS | 依赖 VAST |
| vsquared | Voronoi Tessellation | Halo 目录 | 中心+半径 | 并行处理 |
| VIDE | Delaunay Triangulation | 数组/文件 | 空洞目录 | Python 3.8 |
| DTVoid | Delaunay C++ | 文本/数组 | 文本 (x,y,z,r) | 直读直出 |

### 2.2 数据输入

#### 2.2.1 Halo 目录

| 字段 | 类型 | 说明 |
|------|------|------|
| `nhalo` | int | Halo 数量 |
| `ids` | array | Halo ID |
| `positions` | (N,3) array | 位置 [x,y,z] |
| `velocities` | (N,3) array | 速度 [vx,vy,vz] |
| `masses` | array | 质量 |

#### 2.2.2 CUBE 模拟数据

- **文件名格式**：`{z}_{type}_{ng}_{id}.bin`
- **文件类型**：`halo` (Halo目录)、`delta_c` (密度场)
- **密度场含义**：delta = ρ/ρ_mean - 1
- **坐标范围**：0 ≤ x,y,z ≤ box_size

**Fortran 数据结构：**

```fortran
! Header
type type_halo_catalog_header
   integer :: nhalo_tot, nhalo, ninfo
   real :: linking_parameter
endtype

! Data
type type_halo_catalog_array
   real :: hmass           ! 质量
   real :: xv(6)          ! [x, y, z, vx, vy, vz]
endtype
```

### 2.3 分析功能模块

| 缩写 | 全称 | 计算内容 | 输入 | 输出 |
|------|------|----------|------|------|
| VDP | Void Density Profile | 空洞径向密度分布 | 空洞目录 + 密度场 | mean_density (n_voids, n_bins) |
| VSF | Void Size Function | 空洞半径分布 | 空洞目录 | radius_bins, counts |
| VHCF | Void-Halo Cross correlation | 空洞内halo统计 | 空洞目录 + Halo目录 | 质量、速度各向异性等 |
| AM | Angular Momentum | 角动量 | 空洞目录 + Halo目录 | L_x, L_y, L_z, L_mag |
| AM_dist | AM Distance Correlation | 角动量-距离关联 | AM结果 | n_pairs, mean_cos, mean_mag |
| VV_xi | Void-Void xi | Void-Void两点相关 | Void目录 | xi(r) |
| HH_xi | Halo-Halo xi | Halo-Halo两点相关 | Halo目录 | xi(r) |
| VHCF_xi | Void-Halo xi | Void-Halo两点相关 | Void + Halo目录 | xi(r) |
| MCMC | MCMC Fitting | 密度轮廓拟合 | VDP结果 | best_params, errors |
| Sig | Significance | 显著性检验 | 空洞目录 + Halo目录 | 显著性分数 |

**Landy-Szalay 两点相关估计量：**

```
ξ(r) = (DD - 2DR + RR) / RR
```

### 2.4 筛选条件

| 条件 | 参数 | 说明 | 典型值 |
|------|------|------|--------|
| 最小半径 | R_min | 空洞半径阈值 (Mpc/h) | 10.0 |
| 最少halo数 | n_min | 空洞内最小halo数量 | 5 |
| 数密度 | n_density | void数密度阈值 | 1e-5 |
| Jackknife | jk_region | 64块空间分区 | 4×4×4 |

**Jackknife分区**：将盒子分成4×4×4=64个子区域，用于误差估计。

### 2.5 运行时配置

**环境变量：**

```bash
export MASSIVENUS_BASE_DIR=/path/to/MassiveNus
export MASSIVENUS_DATA_DIR=/path/to/data
export MASSIVENUS_RESULT_DIR=/path/to/results
export MASSIVENUS_VAST_PATH=/path/to/VAST/python
export MASSIVENUS_VIDE_PATH=/path/to/vide_public/build
export MASSIVENUS_CUBE_DATA_DIR=/path/to/CUBE/data
```

**运行时配置：**

```python
from void_analysis import init_config

init_config(
    base_dir='/custom/result/Void',
    data_dir='/custom/DATA',
    cube_data_dir='/custom/CUBE/data',
    vast_path='/custom/VAST/python',
    vide_path='/custom/vide_public/build',
)
```

### 2.6 状态检查

```python
from void_analysis.pipeline import check_status

status = check_status('VoidFinder', mnu=0.06, redshift=0.5)
# 返回: {'void_catalog': True, 'structured': True, ...}
```

---

## 三、程序逻辑流程

### 3.1 整体数据流

```
Halo Catalog → void_pipeline → Finder → 密度场 → 结构化数据 → 分析模块
                              ↓
              ┌───────────────┼───────────────┐
              ↓               ↓               ↓
            VDP            VSF             VHCF
              ↓               ↓               ↓
             AM           AM_dist            xi
              ↓               ↓               ↓
        significance      MCMC fit           plots
```

### 3.2 void_pipeline

```python
def void_pipeline(
    finder: str,          # 'VoidFinder'/'vsquared'/'VIDE'/'DTVoid'
    mnu: float,           # 中微子质量
    redshift: float,       # 红移
    halo_catalog: Any,     # Halo数据
    box_size: float,      # 盒子大小
    grid_size: int,       # 网格大小
    overwrite: bool = False,
    num_cpus: int = 1,
) -> Dict:
    """流程：检查状态 → 运行探测器 → 构建目录 → 计算密度场 → 生成结构化数据"""
```

---

## 四、核心算法逻辑

### 4.1 VDP - 空洞密度轮廓

**输入：** `void_catalog`, `density_field (ng,ng,ng)`, `n_bins=20`, `r_max=2.0`

**算法：**

```
1. cell_size = box_size / grid_size

2. 对每个空洞 i:
   a. C = (x_i, y_i, z_i)          # 空洞中心
   b. R = radius[i]                 # 空洞半径
   c. 确定网格边界框:
      g_min = floor((C - r_max*R) / cell_size)
      g_max = ceil((C + r_max*R) / cell_size)
      限制在 [0, grid_size)
   
   d. 对边界框内每格点 (gx,gy,gz):
      - pos = (gx,gy,gz) * cell_size
      - dr = apply_pbc(pos - C, box_size)
      - dist = |dr|
      - bin = floor(dist / (r_max*R/n_bins))
      - mean_density[i, bin] += density[gx,gy,gz]
   
   e. 对每个bin计算平均值
```

**输出：**

```python
{
    'r_edges': array,           # (n_bins+1,)
    'r_centers': array,         # (n_bins,)
    'mean_density': array,      # (n_voids, n_bins)
    'acceleration': 'fortran' | 'python',
}
```

---

### 4.2 AM - 角动量

**输入：** `void_catalog`, `halo_catalog`, `weighted=True`, `n_min=10`, `box_size`

**算法：**

```
1. 对每个空洞 i:
   a. C = (x_i, y_i, z_i)              # 空洞中心
   b. halo_ids_i = void_catalog['halo_ids'][i]
   c. n_halos = len(halo_ids_i)
   
   d. 如果 n_halos < n_min: 跳过或设为NaN
   
   e. 对每个halo j:
      - dr = apply_pbc(pos_j - C, box_size)
      - Lx_j = mass_j * (dr_y*vel_z - dr_z*vel_y)
      - Ly_j = mass_j * (dr_z*vel_x - dr_x*vel_z)
      - Lz_j = mass_j * (dr_x*vel_y - dr_y*vel_x)
      - L += [Lx_j, Ly_j, Lz_j]  (weighted模式)
   
   f. L_mag = |L|, L_norm = L/L_mag
```

**输出：**

```python
{
    'void_id': array,
    'L_x', 'L_y', 'L_z': array,
    'L_mag': array,
    'L_norm': array,  # (n_voids, 3)
}
```

---

### 4.3 AM_dist - 角动量-距离关联

**输入：** `positions (n,3)`, `L_norm (n,3)`, `L_mag (n,)`, `r_edges`, `box_size`

**算法：**

```
1. n_bins = len(r_edges) - 1

2. 对每对空洞 (i,j), i<j:  # O(N²)
   a. dr = apply_pbc(positions[i] - positions[j], box_size)
   b. dist = |dr|
   c. bin = find_bin(dist, r_edges)
   d. n_pairs[bin] += 1
   e. mean_cos[bin] += dot(L_norm[i], L_norm[j])
   f. mean_mag[bin] += L_mag[i] / L_mag[j]

3. mean_cos /= n_pairs, mean_mag /= n_pairs
```

**输出：**

```python
{
    'r_centers': array,
    'n_pairs': array,
    'mean_cos_angle': array,
    'mean_mag_ratio': array,
}
```

---

### 4.4 xi - 两点相关函数

**输入：** `pos1 (n1,3)`, `pos2 (n2,3)`, `n_random`, `r_edges`, `box_size`

**算法：**

```
1. random_pos = uniform(0, box_size, (n_random, 3))

2. 使用corrfunc计算对计数:
   DD = count_pairs(pos1, pos2, r_edges)
   DR = count_pairs(pos1, random_pos, r_edges)
   RR = count_pairs(random_pos, random_pos, r_edges)

3. xi = (n_r*(n_r-1))/(n1*(n1-1)) * (DD - 2*DR + RR) / RR
```

---

### 4.5 结构化数据

**算法：**

```
1. 读取空洞目录和Halo目录

2. 对每个空洞 i:
   a. C = (x_i, y_i, z_i), R = radius[i]
   b. 对每个halo j:
      - 如果 pbc_distance(halo_pos, C) < R: 关联

3. 构建CSR格式存储变长halo列表

4. 保存为NPZ文件
```

---

## 五、数据结构

### 5.1 完整结构化数据

```python
{
    'void_id': array,           # (n_voids,) int
    'x': array,                  # (n_voids,) float
    'y': array,                  # (n_voids,) float
    'z': array,                  # (n_voids,) float
    'radius': array,             # (n_voids,) float (Mpc/h)
    'n_halos': array,            # (n_voids,) int
    'halo_ids': list,            # list of arrays (变长)
    'halo_pos': list,            # list of (n_i, 3) array
    'halo_vel': list,            # list of (n_i, 3) array
    'halo_mass': list,           # list of (n_i,) array
    'finder': str,
    'mnu': float,
    'redshift': float,
}
```

### 5.2 Mini结构化数据

```python
{
    'void_id': array,
    'x': array, 'y': array, 'z': array,
    'radius': array,
    'n_halos': array,
    'halo_ids': list,
    'finder': str,
    'mnu': float,
    'redshift': float,
}
```

### 5.3 分析结果结构

```python
# VDP
{'r_edges': array, 'r_centers': array, 'mean_density': array, 'acceleration': str}

# AM
{'void_id': array, 'L_x': array, 'L_y': array, 'L_z': array, 'L_mag': array, 'L_norm': array}

# xi
{'r_edges': array, 'r_centers': array, 'xi': array, 'error': array, 'cov_matrix': array}
```

---

## 六、路径与文件命名

### 6.1 目录结构

```
{BASE_DIR}/
├── VoidCatalog/{finder}/{mnu}_{z}/void_catalog.fits
└── analysis/
    ├── structured/{finder}/{mnu}_{z}/void_structured*.npz
    ├── VDP/{finder}/{mnu}_{z}/
    ├── VSF/{finder}/{mnu}_{z}/
    ├── VHCF/{finder}/{mnu}_{z}/
    ├── AM/{finder}/{mnu}_{z}/
    └── plots/{finder}/{mnu}_{z}/

{DATA_DIR}/density/{cic|Voronoi}/{mnu}_{z}/

{CUBE_DATA_DIR}/{sim_id}/
    ├── {z}_halo_{ng}_{id}.bin
    └── {z}_delta_{ng}_{id}.bin
```

### 6.2 文件命名

```
{type}_{finder}_mnv{mnu}_{z}.npz
```

示例：
- `VDP_VoidFinder_mnv0.06000_0.500.npz`
- `AM_w_VoidFinder_mnv0.06000_0.500.npz`
- `VV_xi_VoidFinder_mnv0.06000_0.500.npz`

---

## 七、缩写对照表

| 缩写 | 全称 | 说明 |
|------|------|------|
| VDP | Void Density Profile | 空洞密度轮廓 |
| VSF | Void Size Function | 空洞大小函数 |
| VHCF | Void-Halo Cross correlation | 空洞-Halo交叉关联 |
| AM | Angular Momentum | 角动量 |
| AM_dist | AM Distance Correlation | 角动量-距离关联 |
| xi | Two-point Correlation | 两点相关函数 |
| CSR | Compressed Sparse Row | 压缩稀疏行格式 |
| PBC | Periodic Boundary Conditions | 周期性边界条件 |
| CIC | Cloud-In-Cell | 网格密度插值 |
| DIVE | Delaunay trIangulation Void findEr | Delaunay空洞探测 |

---

## 八、依赖关系

| 依赖 | 用途 | 备注 |
|------|------|------|
| numpy | 数值计算 | >= 1.26 |
| scipy | 科学计算 | - |
| astropy | 天文工具/FITS | - |
| h5py | HDF5文件 | - |
| halotools | Halo分析 | - |
| corrfunc | 两点相关函数 | 推荐使用 |
| gfortran | Fortran编译 | OpenMP支持 |

---

## 九、PBC处理规范

### 9.1 标准公式

```python
def apply_pbc(dr, box_size):
    """应用周期性边界条件"""
    return dr - box_size * np.round(dr / box_size)

def pbc_distance(pos1, pos2, box_size):
    """带PBC的距离计算"""
    dr = pos1 - pos2
    dr = apply_pbc(dr, box_size)
    return np.linalg.norm(dr)
```

### 9.2 必须PBC处理的场景

| 场景 | 处理方式 |
|------|----------|
| 距离计算 | dr - box_size * round(dr/box_size) |
| 空洞关联 | pbc_distance < R |
| 角动量 | dr必须应用PBC |
| VDP | 格点坐标转换考虑边界 |
| xi | corrfunc的periodic=True |

---

## 十、边界条件

### 10.1 输入验证

| 参数 | 验证条件 | 异常处理 |
|------|----------|----------|
| box_size | > 0 | ValueError |
| grid_size | > 0, 为偶数 | ValueError |
| n_bins | > 0 | ValueError |
| R_min | >= 0 | ValueError |
| n_min | >= 0 | ValueError |
| mnu | >= 0 | ValueError |
| redshift | >= 0 | ValueError |

### 10.2 输出边界处理

| 情况 | 处理方式 |
|------|----------|
| n_halos < n_min | 跳过或返回NaN |
| n_halos = 0 | 返回NaN |
| L_mag = 0 | L_norm = [0,0,0] |
| bin内无格点 | 返回NaN |

---

## 审查记录

- [x] R1: 功能完整覆盖
- [x] R2: 逻辑清晰度
- [x] R3: 边界条件完整
- [x] R4: 格式统一规范