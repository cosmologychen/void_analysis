# utils 模块函数文档

## 模块结构

```
utils/
├── __init__.py              # 统一入口
├── config.py                # 配置管理
├── path_builder.py          # 路径构建
├── load_utils.py            # 数据加载
├── save_utils.py            # 数据保存
├── structure.py             # 数据结构化
├── visualization.py          # 可视化
└── visualization_tools.py    # 可视化工具（空文件）
```
修改要求：
- [x] 删除可视化工具（`visualization.py`、`visualization_tools.py`），移动到 `plot/` 文件夹中

---

## config.py - 配置管理

**优先级：运行时配置 > 环境变量 > 默认值**

| 函数/变量 | 功能 | 调用关系 |
|-----------|------|----------|
| `init_config(...)` | 初始化配置，支持 `base_dir`、`result_dir`、`data_dir`、`tools_dir`、`vast_path`、`vide_path`、`venv_python`、`halo_catalog_dir`、`cube_data_dir`、`project_root` | 被根目录 `__init__.py` 导入 |
| `get_path(name)` | 获取指定名称的路径配置 | 被 `path_builder.py` 内部调用 |
| `get_config()` | 获取所有当前配置 | - |
| `BASE_DIR` | 项目结果根目录（默认 `{project_root}/result/Void`） | - |
| `RESULT_DIR` | 结果目录（默认 `{project_root}/result`） | - |
| `DATA_DIR` | 数据目录（默认 `{project_root}/DATA`） | - |
| `TOOLS_DIR` | 工具目录（默认 `{project_root}/tools`） | - |
| `VAST_PATH` | VAST Python 库路径 | - |
| `VIDE_PATH` | VIDE 构建目录路径 | - |
| `VENV_PYTHON` | VIDE 虚拟环境 Python 路径 | - |
| `HALO_CATALOG_DIR` | Halo 目录文件路径 | - |
| `CUBE_DATA_DIR` | CUBE 模拟数据目录 | - |

**环境变量映射：**
- `MASSIVENUS_BASE_DIR` → `BASE_DIR`
- `MASSIVENUS_RESULT_DIR` → `RESULT_DIR`
- `MASSIVENUS_DATA_DIR` → `DATA_DIR`
- `MASSIVENUS_TOOLS_DIR` → `TOOLS_DIR`
- `MASSIVENUS_VAST_PATH` → `VAST_PATH`
- `MASSIVENUS_VIDE_PATH` → `VIDE_PATH`
- `MASSIVENUS_VENV_PYTHON` → `VENV_PYTHON`
- `MASSIVENUS_HALO_CATALOG_DIR` → `HALO_CATALOG_DIR`
- `MASSIVENUS_CUBE_DATA_DIR` → `CUBE_DATA_DIR`

修改要求：
- [x] 环境变量前缀 `MASSIVENUS_` 全改成 `VoidAnalysis_`
- [x] `MASSIVENUS_HALO_CATALOG_DIR` 改成 `VoidAnalysis_MASSIVENUS_DATA_DIR`（复用 `DATA_DIR`）

---

## path_builder.py - 路径构建

基于 finder、mnu、redshift、analysis type 构建路径。


**目录结构：**
```
{BASE_DIR}/
├── VoidCatalog/              # 原始空洞目录
│   └── {finder}/
│       └── {mnu}_{z}/
│           └── void_catalog.fits
└── analysis/                  # 分析结果
    ├── structured/            # 结构化空洞数据
    ├── contour/              # 等值面/密度轮廓
    ├── size_function/         # 空洞大小函数
    ├── halo_stats/            # Halo 统计
    ├── angular_momentum/       # 角动量
    ├── am_distance/           # AM-距离关联
    ├── void_halo_xi/          # 空洞-Halo 互相关
    └── plots/                 # 图表

{DATA_DIR}/
└── density/
    ├── cic/                   # CIC 密度场
    └── Voronoi/               # Voronoi 密度场
```

**常量：**

| 常量 | 值 |
|------|-----|
| `ANALYSIS_TYPES` | `['VDP', 'VSF', 'VHCF', 'AM_w', 'AM_uw', 'AM_dist', 'AM_mag_dist', 'VHCF_xi', 'VV_xi', 'HH_xi', 'significance']` |
| `FINDERS` | `['VoidFinder', 'vsquared', 'VIDE', 'DTVoid']` |

**函数：**

| 函数 | 功能 | 调用关系 |
|------|------|----------|
| `format_mnu(mnu)` | 格式化 mnu 为 `mnv{mnu:.5f}` | 被多个 build_* 函数内部调用 |
| `format_redshift(z)` | 格式化红移为 `{z:.3f}` | 被多个 build_* 函数内部调用 |
| `build_void_catalog_path(finder, mnu, redshift, base_dir)` | 构建空洞目录路径 | `load_utils.py` 调用 |
| `build_density_path(mnu, redshift, density_type, base_dir)` | 构建密度场路径 | - |
| `build_analysis_path(analysis_type, finder, mnu, redshift, base_dir, param_suffix)` | 构建分析结果路径 | `load_utils.py`, `save_utils.py` 调用 |
| `build_structured_path(finder, mnu, redshift, base_dir)` | 构建结构化空洞目录路径 | `save_utils.py` 调用 |
| `build_mini_path(finder, mnu, redshift, base_dir)` | 构建 mini 空洞目录路径 | - |
| `build_plot_path(analysis_type, finder, mnu, redshift, plot_suffix, plot_dir)` | 构建图表保存路径 | - |
| `ensure_dir_exists(path)` | 确保目录存在，不存在则创建 | `save_utils.py` 调用 |

---

## load_utils.py - 数据加载

| 函数 | 功能 | 返回数据 |
|------|------|----------|
| `load_void_catalog(finder, mnu, redshift, path, R_min, n_min, n_voids, box_size)` | 加载空洞目录，支持过滤 | `{'finder', 'mnu', 'redshift', 'data', 'path', 'filter_info'}` |
| `load_contour(finder, mnu, redshift, path)` | 加载空洞密度轮廓（VDP） | 包含密度轮廓数据的 dict |
| `load_size_function(finder, mnu, redshift, path)` | 加载空洞大小函数（VSF） | 包含大小函数数据的 dict |
| `load_halo_statistics(finder, mnu, redshift, path, R_min, n_min, n_voids, box_size)` | 加载 Halo 统计（VHCF），支持过滤 | 包含 Halo 统计数据的 dict |
| `load_angular_momentum(finder, mnu, redshift, weighted, path)` | 加载角动量（AM） | 包含角动量数据的 dict |
| `load_am_distance(finder, mnu, redshift, path)` | 加载角动量-距离关联 | 包含 AM_dist 数据的 dict |
| `load_void_halo_xi(finder, mnu, redshift, path)` | 加载空洞-Halo 互相关函数 | 包含 VHCF_xi 数据的 dict |
| `list_available_results(finder, mnu, redshift, base_dir)` | 列出可用分析结果 | 按 analysis type 分组的文件列表 |

**别名：**
```python
VDP = load_contour
VSF = load_size_function
VHCF = load_halo_statistics
AM = load_angular_momentum
AM_dist = load_am_distance
```
修改要求：
- [x] 保留 `load_` 的前缀（别名改为 `load_VDP`、`load_VSF` 等）
---

## save_utils.py - 数据保存

| 函数 | 功能 |
|------|------|
| `load_analysis_result(save_path)` | 从 npz 文件加载分析结果为 dict |
| `save_analysis_result(analysis_type, finder, mnu, redshift, data, base_dir, custom_path)` | 保存分析结果到 npz 文件 |
| `save_void_catalog(finder, mnu, redshift, data, base_dir, custom_path)` | 保存空洞目录（支持 .fits 和 .npz） |
| `append_metadata(save_path, metadata)` | 向现有 npz 文件追加元数据 |
| `append_to_structured(finder, mnu, redshift, analysis_type, data, base_dir)` | 向结构化空洞目录追加分析结果 |
| `normalize_analysis_type(analysis_type)` | 标准化分析类型名称（支持缩写和全名） |

**ANALYSIS_TYPE_ALIASES：**
```python
{
    'VDP': ['VDP', 'void_density_profile', 'contour'],
    'VSF': ['VSF', 'void_size_function', 'size_function'],
    'VHCF': ['VHCF', 'void_halo_cross_correlation', 'halo_stats'],
    'AM': ['AM', 'angular_momentum', 'ang_mom'],
    'AM_w': ['AM_w', 'angular_momentum_weighted', 'ang_mom_w'],
    'AM_uw': ['AM_uw', 'angular_momentum_unweighted', 'ang_mom_uw'],
    'AM_dist': ['AM_dist', 'am_distance', 'am_dist'],
    'AM_mag_dist': ['AM_mag_dist', 'am_magnitude_distance', 'am_mag_dist'],
    'VHCF_xi': ['VHCF_xi', 'void_halo_xi', 'xi_vh'],
    'VV_xi': ['VV_xi', 'void_void_xi', 'xi_vv'],
    'HH_xi': ['HH_xi', 'halo_halo_xi', 'xi_hh'],
}
```

---

## utils/__init__.py 导出函数汇总

**path_builder:**
```python
from .path_builder import (
    BASE_DIR, CATALOG_DIR, ANALYSIS_DIR, PLOT_DIR,
    ANALYSIS_TYPES, FINDERS,
    format_mnu, format_redshift,
    build_void_catalog_path, build_analysis_path,
    build_structured_path, build_mini_path, build_plot_path,
    ensure_dir_exists,
)
```

**save_utils:**
```python
from .save_utils import (
    save_analysis_result, save_void_catalog,
    append_to_structured, normalize_analysis_type,
    ANALYSIS_TYPE_ALIASES,
)
```

**load_utils:**
```python
from .load_utils import (
    load_void_catalog, load_contour, load_size_function,
    load_halo_statistics, load_angular_momentum,
    load_am_distance, load_void_halo_xi,
    list_available_results,
)
```

**visualization:**
```python
from .visualization import (
    void_visual, void_visual_multi,
    plot_density_slice_with_voids,
)
```

**别名：**
```python
VDP = load_contour
VSF = load_size_function
VHCF = load_halo_statistics
AM = load_angular_momentum
AM_dist = load_am_distance
```

---

## 调用关系图

```
config.py
    └── get_path() ← path_builder.py

path_builder.py
    ├── build_void_catalog_path() → load_utils.py, save_utils.py
    ├── build_analysis_path() → load_utils.py, save_utils.py
    ├── build_structured_path() → save_utils.py
    └── ensure_dir_exists() → save_utils.py

load_utils.py
    ├── load_void_catalog()
    ├── load_contour() → VDP
    ├── load_size_function() → VSF
    ├── load_halo_statistics() → VHCF
    ├── load_angular_momentum() → AM
    ├── load_am_distance() → AM_dist
    └── load_void_halo_xi()

save_utils.py
    ├── save_analysis_result()
    ├── save_void_catalog()
    ├── append_to_structured()
    └── normalize_analysis_type()
```

---

## structure.py - 数据结构化

**核心功能：** 将原始空洞目录与 Halo 目录关联，生成结构化数据文件。

### 常量

| 常量 | 内容 |
|------|------|
| `STRUCTURED_COLUMNS` | `['void_id', 'center', 'radius', 'n_halos', 'halo_ids', 'halo_pos', 'halo_vel', 'halo_mass']` |
| `MINI_COLUMNS` | `['void_id', 'center', 'radius', 'n_halos', 'halo_ids']` |

### 函数

| 函数 | 功能 | 调用关系 |
|------|------|----------|
| `structure_voids(finder, mnu, redshift, void_path, halo_catalog, mini, base_dir, box_size, overwrite)` | **统一工作流**：读取空洞目录 → 读取 Halo 目录 → 计算空洞内 Halo 关联 → 保存 | 被 pipeline 调用 |
| `load_structured_void(finder, mnu, redshift, R_min, n_min, n_density, box_size, use_mini, base_dir)` | 加载结构化空洞目录，支持过滤 | - |
| `load_mini_void(finder, mnu, redshift, base_dir)` | 加载 mini 空洞目录（仅含 halo ids） | - |
| `filter_voids_by_n_halos(data, n_min)` | 按最小 Halo 数量过滤空洞 | 被 load_structured_void 内部调用 |
| `filter_voids_by_radius(data, R_min)` | 按最小半径过滤空洞 | 被 load_structured_void 内部调用 |
| `_load_hdf5_file(path, use_mini)` | 内部函数：从 HDF5 文件加载结构化数据，使用 CSR 索引解码 | 被 load_structured_void 内部调用 |

### 结构化数据文件格式

**Structured 文件（完整版）：**
```
void_id, jk_region, center, radius, n_halos, halo_ids, halo_pos, halo_vel, halo_mass
```

**Mini 文件（仅 halo ids）：**
```
void_id, jk_region, center, radius, n_halos, halo_ids
```

### Jackknife (JK) 区域

`structure_voids` 会自动计算 4×4×4=64 个 JK 区域：
- `jk_region_ids = x + y*4 + z*16`
- 用于后续统计分析的误差估计

### 与 io 模块的关系

`structure_voids` 依赖 io 模块的以下函数：
- `io.halo_reader.load_halo_catalog()` - 加载 Halo 目录
- `io.voidfinder.load_voidfinder()` - 加载 VoidFinder 空洞
- `io.vide.load_vide()` - 加载 VIDE 空洞
- `io.dtvoid.load_dtvoid()` - 加载 DTVoid 空洞
- `io.vsquared.load_vsquared()` - 加载 vsquared 空洞

---

## 与 io 模块的关系

`utils` 模块与 `io` 模块的函数存在功能重叠：

`utils` 模块与 `io` 模块的函数存在功能重叠：

| io 模块 | utils 模块 | 区别 |
|---------|-----------|------|
| `io.load_void_catalog()` | `utils.load_void_catalog()` | io 版本更底层，utils 版本调用 io 版本并添加过滤功能 |
| `io.load_density_field()` | - | io 专用 |
| `io.load_halo_catalog()` | - | io 专用 |
| - | `utils.load_contour()` | utils 专用（VDP） |
| - | `utils.load_size_function()` | utils 专用（VSF） |
| - | `utils.load_halo_statistics()` | utils 专用（VHCF） |
| - | `utils.load_angular_momentum()` | utils 专用（AM） |

**建议：** utils 中的 load_* 函数是对 io 中对应函数的封装，添加了过滤和分析类型路径构建功能。
