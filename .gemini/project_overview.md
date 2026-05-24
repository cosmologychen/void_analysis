# Void Analysis 项目初始概览

**更新时间**: 2026-05-24
**会话ID**: 1481deb3-e6bb-4f8a-9387-ddf7914b44ff
**任务简称**: project_overview

---

## 1. 项目基础定位
`void_analysis` 是一个专门用于宇宙学模拟数据中空洞（void）统计分析的 Python 库。它服务于 MassiveNus 宇宙学模拟项目，支持多种空洞探测器、密度场构建、Fortran OpenMP 高性能加速计算，以及空洞的物理性质统计。

## 2. 核心架构与模块梳理
项目分为以下五个核心子模块：

### 2.1 数据输入与输出 (`io/`)
提供多源数据的读取与处理：
* `halo_reader.py`: 通用的 Halo 数据读取与处理。
* `density_field.py`: 宇宙学密度场的构建与分析。
* 探测器特定读取接口：
  * `dtvoid.py` (DTVoid)
  * `voidfinder.py` (VoidFinder)
  * `vsquared.py` (vsquared)
  * `vide.py` (VIDE)

### 2.2 核心物理分析 (`analysis/`)
空洞物理统计的核心计算库：
* `void_contour.py`: 计算空洞的密度轮廓 (VDP, Velocity/Density Profile)。
* `mcmc_fit.py`: 使用 MCMC 拟合 VDP（支持 Hamaus 4参数模型和 Degenerate 2参数模型）。
* `size_function.py`: 计算空洞大小函数 (VSF)。
* 待实现模块：空洞-Halo 交叉关联 (VHCF)、角动量分析 (AM)、角动量-距离关联 (AM_dist)、两点相关函数 (xi) 等。

### 2.3 高性能数值计算 (`fortran/`)
利用 Fortran 90 与 OpenMP 进行重负载计算，并通过 Python 包装器提供极速接口：
* `density_contour.f90`: 用于加速密度轮廓计算。
* `am_correlation.f90`: 用于加速角动量与关联计算。
* `wrapper.py`: 构建 Fortran 编译出的 `.so` 库和 Python 的对接。
* `meson.build`: 采用 Meson 构建系统进行编译。

### 2.4 工具与配置 (`utils/`)
* `config.py`: 三级优先级的库配置管理器。
* `path_builder.py`: 统一的路径管理与拼接。
* `structure.py`: 高效的稀疏/CSR 数据结构，便于数据存储。
* `load_utils.py` / `save_utils.py`: 统一的文件保存与加载工具。

### 2.5 数据可视化 (`plot/`)
* 用于对空洞属性、密度剖面、MCMC 拟合结果以及交叉关联图等进行高质量可视化展示。

---

## 3. 当前测试进展与已知问题
结合之前的 `void_analysis_review.md` 记录：

### 3.1 测试脚本现状
* `.test/old_data.py`:
  - 规格：`Box = 2400`
  - 运行情况：完整跑通，支持 DTVoid 和 VoidFinder 探测器，输出了近 90 张科学图表。
  - 问题：该脚本使用的是独立的 `loadhalo()` 函数，未整合到统一的 `io.halo_reader` 中。
* `.test/io_test.py`:
  - 规格：`Box = 500` (小盒子模拟)
  - 运行情况：仅跑通了部分 VDP 以及 v2v 关联分析，MCMC 拟合尚未完成。
  - 问题：小盒子的 VDP 计算结果出现异常（密度整体偏低，且在大 $R$ bin 处噪声极大）。

### 3.2 核心物理与算法瓶颈
1. **MCMC 拟合精度差**：其约化卡方 $\chi^2_{\text{red}}$ 偏高（高达 88~122），在脊 (ridge) 区域 Hamaus 模型表现出系统偏低。
2. **功能缺失**：VSF、AM、VHCF 等理论与统计模块在分析子模块中仍待完成与封装。
3. **多中微子质量 ($m_\nu$) 对比**：尚未开展不同宇宙学中微子质量参数下的数据对比分析。
