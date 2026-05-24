# void_analysis 库代码审查笔记

**日期**: 2026-05-24
**会话ID**: 3bc85a84-c8cb-4be8-9a24-d5a495ea988a

## 库结构
- `tools/void_analysis/` 是完整的 Python 包
- 5个子模块：io(6文件), analysis(2文件已实现), utils(5文件), fortran(2个.f90+wrapper), plot(1文件)
- 支持4种 void finder: VoidFinder, vsquared, VIDE, DTVoid
- 核心分析：VDP + MCMC (hamaus 4参数/degenerate 2参数)
- Fortran OpenMP 加速 VDP 和角动量相关

## 测试进度
- `.test/old_data.py`: 完整运行 (Box=2400, DTVoid+VoidFinder, ~90张图)
- `.test/io_test.py`: 部分运行 (Box=500, 仅VDP+v2v corr, MCMC未完成)

## 主要问题
1. MCMC χ²_red 极高 (88~122)，Hamaus 模型补偿脊区域系统偏低
2. io_test.py 小盒子 VDP 结果异常（密度偏低，大R bin噪声大）
3. old_data.py 使用独立 loadhalo()，未整合到库的 halo_reader
4. VSF/AM/VHCF 等分析模块均未实现
5. 尚未开始多 mν 对比
