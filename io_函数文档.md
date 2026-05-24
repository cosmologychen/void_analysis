# IO 模块函数功能与调用关系整理

根据需求文档，`io/` 目录负责数据输入输出，包含 4 个空洞探测器的接口和密度场处理、Halo 目录读取功能。

---

## 一、io/__init__.py 统一入口函数

| 函数 | 功能 |
|------|------|
| `load_void_catalog(finder, path, **kwargs)` | 统一空洞目录加载器，根据 finder 类型分发到对应 loader |
| `get_void_info(finder, void_data)` | 从空洞数据中提取中心坐标和半径 |

---

## 二、io/voidfinder.py - VoidFinder 空洞探测器接口

| 函数 | 功能 |
|------|------|
| `read_voidfinder_fits(file_path)` | 读取 FITS 文件，返回 maximals/holes 表和 header |
| `load_voidfinder(void_path, mode='maximals')` | 加载 VoidFinder 结果，mode='maximals' 或 'holes' |
| `run_voidfinder(positions, output_dir, ...)` | 调用 VAST `vast.voidfinder.find_voids` 运行探测器 |

---

## 三、io/vsquared.py - vsquared 空洞探测器接口

| 函数 | 功能 |
|------|------|
| `load_vsquared(void_path)` | 从 FITS 文件加载 vsquared 空洞目录 |
| `load_vsquared_tessellation(tessellation_path)` | 加载 Voronoi 三角剖分数据（volumes, gal_coords） |
| `run_vsquared(positions, output_dir, ...)` | 调用 VAST `vast.vsquared.zobov.Zobov` 运行探测器 |
| `convert_voronoi_to_grid(...)` | 将 tessellation 转为网格密度场 |
| `convert_zones_to_grid(...)` | 将 zones 转为网格密度场 |

---

## 四、io/vide.py - VIDE 空洞探测器接口

| 函数 | 功能 |
|------|------|
| `load_vide(sample_dir, portion='central', load_particles=False)` | 加载 VIDE 空洞目录（支持 vide_public 库或文本 fallback） |
| `get_vide_particles(sample_dir)` | 获取粒子位置和速度 |
| `get_vide_particle_volumes(sample_dir, sample_name)` | 获取 Voronoi cell 体积 |
| `run_vide(halo_catalog, output_dir, ...)` | 通过 subprocess 调用 VIDE Python 流水线 |
| `convert_voronoi_to_grid(sample_dir, ...)` | 将 VIDE Voronoi 转为网格密度场 |

---

## 五、io/dtvoid.py - DTVoid (DIVE) 空洞探测器接口

| 函数 | 功能 |
|------|------|
| `load_dtvoid(void_path)` | 加载 DTVoid 输出文本文件（x, y, z, radius） |
| `run_dtvoid(positions, output_path, box_size)` | 通过 subprocess 调用 DIVE C++ 程序 |

---

## 六、io/density_field.py - 密度场处理

| 函数 | 功能 |
|------|------|
| `load_density_field(field_path, box_size)` | 从二进制文件加载密度场（delta = ρ/ρ_mean - 1） |
| `compute_cic_density(positions, masses, grid_size, box_size, ...)` | 使用 Cloud-In-Cell 插值计算密度场 |
| `save_density_field(density_field, mnu, redshift, density_type, box_size)` | 保存密度场到二进制文件 |
| `convert_vast_voronoi_to_grid(tessellation_path, particle_positions, ...)` | VAST vsquared: pickle → 1/volume → CIC → 网格 |
| `convert_vide_voronoi_to_grid(sample_dir, ...)` | VIDE: vol_*.dat → 1/volume → CIC → 网格 |
| `convert_vast_zones_to_grid(zones_path, ...)` | VAST zones: zcent/zvols → 1/volume → CIC → 网格 |
| `_cic_assign_to_grid(...)` | **内部函数**：使用 CIC 权重分配密度到网格 |

---

## 七、io/halo_reader.py - Halo 目录读取

| 函数 | 功能 |
|------|------|
| `load_halo_catalog(mnu, redshift, mini=True, halo_finder='Rockstar', use_local=True)` | 加载 Halo 目录（优先本地 HDF5，否则 halotools） |
| `load_halo_catalog_from_file(filepath, mnu, redshift)` | 从指定 HDF5 文件加载 |
| `list_available_local_catalogs()` | 列出可用本地 Halo 目录 |
| `load_halo_properties(halo_catalog, keys)` | 提取指定属性（positions/velocities/masses/radii/ids） |
| `filter_halos_in_void(void_center, void_radius, halo_positions, ...)` | 找出空洞内的 Halo，返回索引和距离 |
| `compute_relative_positions(void_center, halo_positions)` | 计算 Halo 相对于空洞中心的位置 |
| **`filter_halos(halo_catalog, min_mass, number_density, box_size)`** | **按质量阈值或数密度筛选 Halo，支持两种模式同时使用** |

#### `filter_halos()` 详解

```python
filtered_catalog, filter_info = filter_halos(
    halo_catalog,           # dict: 含 masses, positions, velocities, ids, info 等键
    min_mass=0.0,           # 模式1: 质量阈值（粒子数），保留 mass > min_mass 的 Halo
    number_density=0.0,     # 模式2: 数密度 (Mpc/h)^{-3}，保留质量最大的前 N 个Halo
                            #         N = box_size^3 * number_density
    box_size=None,          # 箱体边长 (Mpc/h)，若 halo_catalog['info']['box'] 有值则可省略
)
```

**两种筛选模式：**

- **模式 1（`min_mass`）：** 保留质量严格大于阈值的 Halo
- **模式 2（`number_density`）：** 先按质量降序排列，取前 N 个（N = box_size³ × number_density）；若 N 超过总Halo数则全部保留
- 两种模式可同时使用，先执行 `min_mass` 筛选，再在结果上执行 `number_density` 筛选

**返回值：** `(filtered_catalog, filter_info)`，其中 `filter_info` 记录筛选参数和统计结果

**示例：**
```python
>>> catalog = load_CUBE_halo_catalog('0.000_halo_560_1.bin')
>>> filtered, info = filter_halos(catalog, number_density=1e-4, box_size=500.0)
>>> print(info)
{'mode': 'number_density', 'number_density': 1e-4, 'n_target': 1250, 'n_kept': 1250}
```

> ⚠️ 注意：`filter_halos` 目前已导入到 `io/__init__.py`，但未列入 `__all__` 列表（需修复）。
| `load_CUBE_halo_catalog(filepath)` | 加载 CUBE Fortran 二进制格式 Halo（header + data 结构） |
| `load_CUBE_halo_catalog_by_params(sim_id, realization, ...)` | 根据 sim_id/realization 加载 CUBE Halo |
| `load_CUBE_density_field(filepath, grid_size)` | 加载 CUBE Fortran 二进制密度场 |
| `list_available_CUBE_simulations()` | 列出可用 CUBE 模拟 |
---

## 八、调用关系图

```
load_void_catalog (统一入口)
├── 'VoidFinder' → load_voidfinder → read_voidfinder_fits
├── 'vsquared'   → load_vsquared → FITS
├── 'VIDE'       → load_vide → _load_vide_with_vide / _load_vide_text
└── 'DTVoid'     → load_dtvoid → np.loadtxt

run_* (探测器运行)
├── run_voidfinder → vast.voidfinder.find_voids / wall_field_separation
├── run_vsquared   → vast.vsquared.zobov.Zobov
├── run_vide       → subprocess → VIDE Python pipeline
└── run_dtvoid     → subprocess → DIVE C++

密度场
├── load_density_field → 二进制文件读取
├── compute_cic_density → Halo 位置 → CIC 插值 → 密度场
├── convert_vast_voronoi_to_grid → pickle → volumes → CIC → 网格
├── convert_vide_voronoi_to_grid → VIDE vol_*.dat → CIC → 网格
└── convert_vast_zones_to_grid → pickle zones → CIC → 网格

Halo 读取
├── load_halo_catalog → _load_from_local_hdf5 / _load_from_halotools
├── load_halo_catalog_from_file → HDF5
├── load_CUBE_halo_catalog → Fortran binary (stream access)
└── load_CUBE_density_field → Fortran binary
```

---

## 九、与需求文档的对应关系

| 需求文档 | 对应实现 |
|----------|----------|
| VoidFinder | io/voidfinder.py ✓ |
| vsquared (Voronoi Tessellation) | io/vsquared.py ✓ |
| VIDE (Delaunay Triangulation) | io/vide.py ✓ |
| DTVoid (Delaunay C++) | io/dtvoid.py ✓ |
| CIC 密度场 | io/density_field.py: compute_cic_density ✓ |
| CUBE 数据支持 | io/halo_reader.py: load_CUBE_* ✓ |
| Halo 目录读取 | io/halo_reader.py: load_halo_catalog ✓ |


# 修改要求

- [x] **自动生成结构化数据**：参考 `io/dtvoid.py`，修改其他 finder（VoidFinder、vsquared、VIDE），使得运行 finder 之后就自动生成结构化数据
- [x] **修复 `__all__` 导出**：`filter_halos` 已导入到 `io/__init__.py`，但未列入 `__all__` 列表，需补上