
# %% 导入模块
import sys
import os

sys.path.insert(0, os.path.abspath( '/home/cossim/MassiveNus/tools'))

import numpy as np
import matplotlib.pyplot as plt

from void_analysis import init_config, get_config
from void_analysis.io import (
    load_void_catalog,
    load_halo_catalog,
    list_available_local_catalogs,
    load_density_field,
    compute_cic_density,
    run_vide,
    load_CUBE_halo_catalog,
    load_CUBE_halo_catalog_by_params,
    load_CUBE_density_field,
    load_CUBE_density_field_by_params,
    list_available_CUBE_simulations,
)
from void_analysis.utils.visualization import plot_density_slice_with_voids, void_visual_multi
from void_analysis.utils.structure import structure_voids, load_structured_void
from void_analysis.utils import save_analysis_result, append_to_structured
from void_analysis.utils.path_builder import build_density_path, build_structured_path, build_void_catalog_path
from void_analysis.pipeline import void_pipeline, check_status
from void_analysis.analysis import (
    VDP, VSF, AM, AM_dist, VV_xi, HH_xi, VHCF_xi,
    compute_jackknife_covariance, mcmc_fit
)
from void_analysis.plot import (
    VDP as plot_VDP,
    VSF as plot_VSF,
    AM as plot_AM,
    VV_xi as plot_xi,
    plot_contour_comparison,
    plot_size_function_comparison,
)
from void_analysis.utils.visualization import plot_density_slice_with_voids, void_visual_multi

print('模块导入完成')

# def DTvoid(infile,outfile,lower,upper):
#     #检查文件存不存在
#     if os.path.exists(infile):
#         print(f'{infile} exists')
#     else:
#         print(f'{infile} does not exist')
#         return
#     print(f'/home/cossim/MassiveNus/tools/DTVoid/DIVE -i {infile} -o {outfile} -l {lower:d} -u {upper:d}')
#     os.system(f'/home/cossim/MassiveNus/tools/DTVoid/DIVE -i {infile} -o {outfile} -l {lower:d} -u {upper:d}')
# def halopos(halo_cat,density=0,min_mass=0,oputfile=None):
#         if min_mass ==0 :
#             idx = np.where(halo_cat['mass']>min_mass)
#         if density !=0:
#             mass=halo_cat['mass']
#             number = int(halo_cat['Lbox']**3*density)
#             idx = mass.argsort()[-number:]
#             print(number)
#         x = halo_cat['x'][idx]
#         y = halo_cat['y'][idx]
#         z = halo_cat['z'][idx]
#         if oputfile == None:
#             fn = Path+'halo_pos_'+Redshift+'.txt'
#         else:
#             fn = oputfile

#         np.savetxt(fn,np.column_stack((x,y,z)))
#         print(f'{len(x):d} halos saved in {fn}')
#         return fn
# %% 配置路径（可选）
init_config(
    base_dir='/home/cossim/MassiveNus/result_cube/Void',
)

# 查看当前配置
print('\n当前配置:')
config = get_config()
for key, value in config.items():
    print(f'  {key}: {value}')

# %% 参数设置
# CUBE 模拟参数
SIM_ID = 'm000_01_500_512_1_0.0_2'  # 模拟 ID
REALIZATION = 1                       # 实现编号
BOX_SIZE = 500.0                      # 盒子大小 (Mpc/h)
GRID_SIZE = 512                       # 密度场网格大小
# FINDER = 'VoidFinder'
FINDER = 'DTVoid'
MNU = 0.0
REDSHIFT = 0.0
NUM_CPUS = 8

MINI = True

R_MIN = None
N_MIN = None

SAVE_RESULTS = True
PLOT_RESULTS = True
OVERWRITE = False

MCMC_PARAM_X = 'mu'
MCMC_PARAM_Y = 'sigma'

# 输出控制
PLOT_RESULTS = True

print(f'\n参数设置: sim_id={SIM_ID}, realization={REALIZATION}')

# %% 检查已有结果状态
status = check_status(FINDER, MNU, REDSHIFT)

print(f'\n当前样本状态:')
print(f'  Finder: {FINDER}')
print(f'  Mnu: {MNU}')
print(f'  Redshift: {REDSHIFT}')
print()
print(f'  原始空洞目录: {"存在" if status["void_catalog"] else "不存在"}')
print(f'  结构化数据: {"存在" if status["structured"] else "不存在"}')
print(f'  密度场: {"存在" if status["density"] else "不存在"}')

# %% 列出可用的 CUBE 模拟
print('\n' + '='*50)
print('可用的 CUBE 模拟')
print('='*50)

sims = list_available_CUBE_simulations()
print(f'共找到 {len(sims)} 个模拟')

# 按中微子质量分组显示
mnu_groups = {}
for sim in sims:
    parts = sim.split('_')
    mnu_str = parts[0]  # m000, m050, m100 等
    if mnu_str not in mnu_groups:
        mnu_groups[mnu_str] = []
    mnu_groups[mnu_str].append(sim)

for mnu_str, sim_list in sorted(mnu_groups.items()):
    print(f'\n{mnu_str}: {len(sim_list)} 个模拟')
    print(f'  示例: {sim_list[0]}')

# %% 加载 Halo Catalog
print('\n' + '='*50)
print('加载 Halo Catalog')
print('='*50)

# 方式1：通过 sim_id 加载
halo_cat = load_CUBE_halo_catalog_by_params(SIM_ID, REALIZATION)

print(f'模拟 ID: {SIM_ID}')
print(f'  nhalo_tot: {halo_cat["nhalo_tot"]}')
print(f'  nhalo: {halo_cat["nhalo"]}')
print(f'  ninfo: {halo_cat["ninfo"]}')
print(f'  linking_parameter: {halo_cat["linking_parameter"]}')
print(f'  positions shape: {halo_cat["positions"].shape}')
print(f'  velocities shape: {halo_cat["velocities"].shape}')
print(f'  masses shape: {halo_cat["masses"].shape}')
print(f'  masses range: [{halo_cat["masses"].min():.0f}, {halo_cat["masses"].max():.0f}] particles')

# %% 加载密度场
print('\n' + '='*50)
print('加载密度场')
print('='*50)

# 方式1：通过 sim_id 加载
density_path = load_CUBE_density_field_by_params(SIM_ID, REALIZATION,return_path=True)

density_field, cell_size, grid_size = load_CUBE_density_field_by_params(SIM_ID, REALIZATION)

print(f'模拟 ID: {SIM_ID}')
print(f'  density shape: {density_field.shape}')
print(f'  cell_size: {cell_size:.4f} Mpc/h')
print(f'  grid_size: {grid_size}')
print(f'  density range: [{density_field.min():.3f}, {density_field.max():.3f}]')
print(f'  density mean: {density_field.mean():.6f}')


# %% 运行 void_pipeline
need_run = not status['structured'] or OVERWRITE

if need_run and halo_cat is not None:
    print('\n运行 void_pipeline...')
    
    result = void_pipeline(
        finder=FINDER,
        mnu=MNU,
        redshift=REDSHIFT,
        halo_positions=halo_cat['positions'],
        box_size=BOX_SIZE,
        grid_size=GRID_SIZE,
        overwrite=OVERWRITE,
        num_cpus=NUM_CPUS,
    )
    
    print(f'Pipeline完成:')
    print(f'  状态: {result.status}')
    print(f'  结构化数据: {result.structured_path}')
    print(f'  Voronoi密度: {result.voronoi_density_path}')
elif need_run and halo_cat is None:
    print('\n无法运行 void_pipeline: halo_cat 未加载')
    print('请手动提供 halo_positions 参数')
else:
    print('\n已有结果存在，跳过 void_pipeline')
    print('设置 OVERWRITE=True 可重新运行')

# %% 加载结构化空洞数据
structured_path = build_structured_path(FINDER, MNU, REDSHIFT)

try:
    voids = load_structured_void(finder=FINDER, mnu=MNU, redshift=REDSHIFT,R_min=15)
    print(f'\n加载结构化数据: {structured_path}')
    print(f'空洞数量: {len(voids["void_id"])}')
    
    radii = voids['radius']
    print(f'半径范围: {radii.min():.2f} - {radii.max():.2f} Mpc/h')
    print(f'平均半径: {radii.mean():.2f} Mpc/h')
    #筛选掉小于8Mpc/h的空洞
except FileNotFoundError:
    print(f'\n结构化数据不存在: {structured_path}')
    print('请先运行上面的 void_pipeline cell')
    voids = None


# %% 密度场切片可视化
# if voids is not None and density_field is not None:
#     print('\n' + '='*50)
#     print('密度场切片可视化')
#     print('='*50)
    
#     slice_h = GRID_SIZE // 2
#     slice_l = 8
#     show = True
    
#     print("\nTesting plot_density_slice_with_voids with z-axis slice...")
#     fig1 = plot_density_slice_with_voids(
#         voids=voids,
#         density_field=density_field,
#         slice_axis='z',
#         slice_h=slice_h,
#         slice_l=slice_l,
#         box_size=BOX_SIZE,
#         clim=(-1,3),
#         save_path='test_z_slice.png',
#         show=show
#     )
#     print("Test 1 completed. Figure saved to test_z_slice.png")
#     print("\nTesting plot_density_slice_with_voids with y-axis slice...")
#     fig2 = plot_density_slice_with_voids(
#         voids=voids,
#         density_field=density_field,
#         slice_axis='y',
#         slice_h=slice_h,
#         slice_l=slice_l,
#         box_size=BOX_SIZE,
#         clim=(-1,3),
#         save_path='test_y_slice.png',
#         show=show
#     )
#     print("Test 2 completed. Figure saved to test_y_slice.png")
    
#     print("\nTesting plot_density_slice_with_voids with x-axis slice...")
#     fig3 = plot_density_slice_with_voids(
#         voids=voids,
#         density_field=density_field,
#         slice_axis='x',
#         slice_h=slice_h,    
#         slice_l=slice_l,
#         box_size=BOX_SIZE,
#         clim=(-1,3),
#         save_path='test_x_slice.png',
#         show=show
#     )
#     print("Test 3 completed. Figure saved to test_x_slice.png")
    
#     # print("\nTesting void_visual_multi with multiple z-slices...")
#     # fig4 = void_visual_multi(
#     #     voids=voids,
#     #     mode='density',
#     #     density_field=density_field,
#     #     slice_axis='z',
#     #     n_slices=4,
#     #     box_size=BOX_SIZE,
#     #     clim=(-1,3),
#     #     save_path='test_multi_z_slices.png',
#     #     show=show
#     # )
#     # print("Test 4 completed. Figure saved to test_multi_z_slices.png")
# else:
#     print('\n缺少空洞数据或密度场，跳过切片可视化')

# %% 计算VDP (空洞密度轮廓)
print('计算VDP (空洞密度轮廓)')
print('='*50)

vdp_result = VDP(
    void_catalog=voids,
    box_size=BOX_SIZE,
    finder=FINDER,
    mnu=MNU,
    redshift=REDSHIFT,
    density_file=density_path,
    radius_multiples=np.linspace(0, 2, 40),
    # overwrite=True,
)

print(f'VDP计算完成')
print(f'半径范围: {vdp_result["radius_multiples"][0]:.2f} - {vdp_result["radius_multiples"][-1]:.2f} R_eff')

if PLOT_RESULTS:
    plot_VDP(vdp_result)
    plt.show()

# %% VDP 的 4x4x4 Jackknife 协方差
print('\n计算 VDP jackknife 协方差 + Gaussian-like MCMC')
print('='*50)


jk_cov_result = compute_jackknife_covariance(
    profiles=vdp_result['mean_density'],
    positions=voids['center'],
    box_size=BOX_SIZE,
    n_divisions=4,
    save_path=None,
    overwrite=OVERWRITE,
)

mean_profile = jk_cov_result['full_sample_profile']
cov_matrix = jk_cov_result['covariance_matrix']
r_edges = vdp_result['radius_multiples']
r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

print(f'Jackknife 区域总数: {jk_cov_result["n_regions"]}')
print(f'有效 Jackknife 样本数: {jk_cov_result["n_valid_regions"]}')
print(f'协方差矩阵形状: {cov_matrix.shape}')

if PLOT_RESULTS:
    plt.figure(figsize=(6, 5))
    plt.imshow(
        jk_cov_result['correlation_matrix'],
        origin='lower',
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        aspect='auto'
    )
    plt.colorbar(label='Correlation coefficient')
    plt.xlabel('Radial bin index')
    plt.ylabel('Radial bin index')
    plt.title('VDP Jackknife Correlation Matrix')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 5))
    yerr = np.sqrt(np.clip(np.diag(cov_matrix), 0.0, None))
    plt.errorbar(r_centers, mean_profile, yerr=yerr, fmt='o', ms=4, ecolor='gray', alpha=0.8, label='VDP mean profile')
    plt.xlabel(r'r / R_eff')
    plt.ylabel('Mean density')
    plt.title('VDP Mean Profile before MCMC')
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% Gaussian-like MCMC 拟合
print('\nGaussian-like MCMC 拟合')
print('='*50)

vdp_fit_result = mcmc_fit(
    x_data=r_centers,
    y_data=mean_profile,
    cov_matrix=cov_matrix,
    hartlap_n_samples=jk_cov_result['n_valid_regions'],
    model_name='Gaussian_like',
    n_walkers=32,
    n_steps=2000,
    n_burn=500,
    progress=True,
    seed=42,
)

print('Gaussian-like MCMC 拟合完成')
print('最佳参数:')
for key, value in vdp_fit_result['best_params'].items():
    err_low, err_high = vdp_fit_result['params_err'][key]
    print(f'  {key} = {value:.6f} -{err_low:.6f}/+{err_high:.6f}')
print(f'chi2_red = {vdp_fit_result["statistics"]["chi2_red"]:.6f}')
print(f'Hartlap factor = {vdp_fit_result["hartlap_factor"]}')

if PLOT_RESULTS:
    param_names = list(vdp_fit_result['param_names'])
    samples = np.asarray(vdp_fit_result['param_samples'])

    if MCMC_PARAM_X not in param_names or MCMC_PARAM_Y not in param_names:
        raise ValueError(
            f'参数 {MCMC_PARAM_X} 或 {MCMC_PARAM_Y} 不在 MCMC 参数列表中: {param_names}'
        )

    ix = param_names.index(MCMC_PARAM_X)
    iy = param_names.index(MCMC_PARAM_Y)

    pair_samples = samples[:, [ix, iy]]
    pair_mean = np.mean(pair_samples, axis=0)
    pair_cov = np.cov(pair_samples, rowvar=False)

    eigvals, eigvecs = np.linalg.eigh(pair_cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    theta = np.linspace(0, 2 * np.pi, 400)

    def ellipse_points(scale):
        axes = scale * np.sqrt(np.clip(eigvals, 0.0, None))
        circle = np.vstack([np.cos(theta), np.sin(theta)])
        ellipse = pair_mean[:, None] + eigvecs @ np.diag(axes) @ circle
        return ellipse

    ellipse_1sigma = ellipse_points(1.0)
    ellipse_3sigma = ellipse_points(3.0)

    plt.figure(figsize=(6, 6))
    plt.scatter(
        pair_samples[:, 0],
        pair_samples[:, 1],
        s=4,
        alpha=0.08,
        color='tab:blue',
        label='Posterior samples'
    )
    plt.plot(ellipse_1sigma[0], ellipse_1sigma[1], color='tab:orange', lw=2, label='1σ region')
    plt.plot(ellipse_3sigma[0], ellipse_3sigma[1], color='tab:red', lw=2, label='3σ region')
    plt.scatter(pair_mean[0], pair_mean[1], color='k', s=30, zorder=5, label='Posterior mean')
    plt.xlabel(MCMC_PARAM_X)
    plt.ylabel(MCMC_PARAM_Y)
    plt.title(f'MCMC parameter space: {MCMC_PARAM_X} vs {MCMC_PARAM_Y}')
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.plot(r_centers, mean_profile, 'o', ms=4, label='VDP mean profile')
    plt.plot(r_centers, vdp_fit_result['best_fit_curve'], '-', lw=2, label='Gaussian-like best fit')

    bands = vdp_fit_result.get('confidence_bands')
    if bands is not None:
        plt.fill_between(
            r_centers,
            bands['1sigma'][:, 0],
            bands['1sigma'][:, 1],
            alpha=0.3,
            label='1σ band'
        )

    yerr = np.sqrt(np.clip(np.diag(cov_matrix), 0.0, None))
    plt.errorbar(r_centers, mean_profile, yerr=yerr, fmt='none', ecolor='gray', alpha=0.6)

    plt.xlabel(r'r / R_eff')
    plt.ylabel('Mean density')
    plt.title('VDP with 64-region Jackknife Covariance and Gaussian-like Fit')
    plt.legend()
    plt.tight_layout()
    plt.show()
# %%

# %%
