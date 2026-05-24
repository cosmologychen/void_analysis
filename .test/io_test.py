# %% 导入模块
import sys
import os

# 自动切换到脚本所在目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.abspath( '/mnt/18T/MassiveNus/tools'))

import numpy as np
import matplotlib.pyplot as plt

from void_analysis import init_config, get_config
from void_analysis.io import (
    run_dtvoid,
    run_voidfinder,
    load_CUBE_halo_catalog_by_params,
    filter_halos,
    load_CUBE_density_field_by_params,
)
from void_analysis.utils import (
    load_structured_void,
)
from void_analysis.analysis.void_contour import void_density_contour as VDP
from void_analysis.analysis.mcmc_fit import compute_jackknife_covariance, compute_covariance, mcmc_fit

print('模块导入完成')

# 创建 .tmp 目录用于保存报错图像
os.makedirs('.tmp', exist_ok=True)

# %% 配置路径（可选）
base_dir='/mnt/18T/MassiveNus/test/result_cube/Void'
init_config(
    base_dir=base_dir,
)
os.makedirs(base_dir, exist_ok=True)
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
FINDER = 'VoidFinder'
FINDER = 'DTVoid'
MNU = 0.0
REDSHIFT = 0.0
NUM_CPUS = 8

MINI = True
R_MIN = 15
N_MIN = 6e-4

SAVE_RESULTS = True
PLOT_RESULTS = True
OVERWRITE = False

R_V_bins = 10  # 0=所有void一起, >0=按半径分N个bin
STD_SCALE = 1.0  # 标准差缩放因子 (0=不显示, 1=1σ, 2=2σ, ...)

MCMC_PARAM_X = 'r_s'
MCMC_PARAM_Y = 'beta'

# 输出控制
PLOT_RESULTS = True

print(f'\n参数设置: sim_id={SIM_ID}, realization={REALIZATION}')

# %% 加载 Halo Catalog
print('加载 Halo Catalog')
print('='*50)

halo_cat = filter_halos(load_CUBE_halo_catalog_by_params(SIM_ID, REALIZATION),number_density=N_MIN,box_size=BOX_SIZE)

print(f'模拟 ID: {SIM_ID}')
print(f'  nhalo: {halo_cat["nhalo"]}')
print(f'  linking_parameter: {halo_cat["linking_parameter"]}')
print(f'  positions shape: {halo_cat["positions"].shape}')
print(f'  velocities shape: {halo_cat["velocities"].shape}')
print(f'  masses shape: {halo_cat["masses"].shape}')
print(f'  masses range: [{halo_cat["masses"].min():.0f}, {halo_cat["masses"].max():.0f}] particles')

# %%
print('运行 void_finder')
if FINDER == 'DTVoid' and OVERWRITE :

    run_dtvoid(halo_catalog=halo_cat,mnu=MNU,redshift=REDSHIFT, BOX_SIZE = BOX_SIZE)
if FINDER == 'VoidFinder' and OVERWRITE :
    run_voidfinder(halo_catalog=halo_cat,
                              mnu=MNU,
                              redshift=REDSHIFT,
                              box_size=BOX_SIZE,
                              min_maximal_radius=R_MIN,
                              num_cpus=64,
                              verbose=1,
                              )

# %% 加载 void
print('加载 void')
void_data = load_structured_void(finder=FINDER, mnu=MNU, redshift=REDSHIFT,
                                 R_min=R_MIN,
                                 box_size=BOX_SIZE,
                                 use_mini=MINI,)
print('void 中心范围：',void_data['center'].min(),void_data['center'].max())
print('void 半径范围：',void_data['radius'].min(),void_data['radius'].max())
print('void 数量：',len(void_data['center']))

# %% 计算VDP
density_path = load_CUBE_density_field_by_params(SIM_ID, REALIZATION,return_path=True)

vdp_result = VDP(
    void_catalog=void_data,
    box_size=BOX_SIZE,
    finder=FINDER,
    mnu=MNU,
    redshift=REDSHIFT,
    density_file=density_path,
    radius_multiples=np.linspace(0, 2, 20),
    n_threads=64,
    overwrite=OVERWRITE,
)
print('VDP 运行完成')
# exit()
# %% 构建半径 bin 迭代列表
radii = void_data['radius']
if R_V_bins > 0:
    radius_bin_edges = np.linspace(radii.min()*1.5, radii.max()/1.5, R_V_bins + 1)
    bin_iter = []
    for _i in range(R_V_bins):
        mask = (radii >= radius_bin_edges[_i]) & (radii < radius_bin_edges[_i + 1])
        label = f'R{radius_bin_edges[_i]:.0f}-{radius_bin_edges[_i+1]:.0f}'
        bin_iter.append((mask, label, f'({_i+1}/{R_V_bins})'))
    # bin 0: 全部 void
    bin_iter.insert(0, (np.ones(len(radii), dtype=bool), 'all', ''))
else:
    bin_iter = [(np.ones(len(radii), dtype=bool), 'all', '')]

# %% void-to-void 协方差 (所有 void，不按半径分 bin)
print('\n计算 void-to-void 协方差')
print('='*50)

v2v_result = compute_covariance(
    profiles=vdp_result['mean_density'],
    covariance_mode='diagonal',
    apply_hartlap=True,
)
v2v_cov_matrix = v2v_result['covariance_matrix']
mean_profile_v2v = v2v_result['mean_profile']

print(f'有效 profile 数: {v2v_result["counts"]}')
print(f'协方差矩阵形状: {v2v_result["covariance_matrix"].shape}')

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
im = ax.imshow(
    v2v_result['correlation_matrix'],
    origin='lower',
    cmap='coolwarm',
    vmin=0,
    vmax=1,
    aspect='auto',
)
plt.colorbar(im, ax=ax, label='Correlation coefficient')
ax.set_xlabel('Radial bin index')
ax.set_ylabel('Radial bin index')
ax.set_title(f'VDP Void-to-Void Correlation Matrix ({FINDER})')
fig.tight_layout()
fig.savefig(os.path.join('.tmp', f'io_test_vdp_v2v_corr_{FINDER}.png'), dpi=150)
print(f'Figure saved to {os.path.abspath(f".tmp/io_test_vdp_v2v_corr_{FINDER}.png")}')
plt.show()

# %% VDP 均值曲线（按半径 bin 汇总）
r_edges = vdp_result['radius_multiples']
r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

fig, ax = plt.subplots(1, 1, figsize=(8, 5))
colors = plt.cm.tab10(np.linspace(0, 1, 10))

for _bi, (void_mask, bin_label, bin_tag) in enumerate(bin_iter):
    profiles_sel = vdp_result['mean_density'][void_mask]
    mean_profile = np.nanmean(profiles_sel, axis=0)
    std_profile = np.nanstd(profiles_sel, axis=0)
    n_voids_sel = void_mask.sum()

    if bin_label == 'all':
        color = 'gray'
        lw = 2.0
        zorder = 1
    else:
        color = colors[(_bi - 1) % 10]
        lw = 1.5
        zorder = 2

    ax.plot(r_centers, mean_profile, 'o-', color=color, markersize=4,
            linewidth=lw, zorder=zorder,
            label=f'{bin_label} ({n_voids_sel})')
    if STD_SCALE > 0:
        ax.fill_between(r_centers,
                        mean_profile - STD_SCALE * std_profile,
                        mean_profile + STD_SCALE * std_profile,
                        color=color, alpha=0.15, zorder=zorder - 0.5)

ax.axhline(0.0, color='gray', linestyle='--', linewidth=0.8)
ax.set_xlabel(r'$r / R_{\rm void}$')
ax.set_ylabel(r'$\langle \delta \rangle$')
ax.set_title(rf'VDP mean profile ({FINDER}, $m_\nu$={MNU:.2f} eV, {STD_SCALE}σ band)')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join('.tmp', f'io_test_vdp_mean_profile_{FINDER}_bins.png'), dpi=150)
print(f'Figure saved to {os.path.abspath(f".tmp/io_test_vdp_mean_profile_{FINDER}_bins.png")}')
plt.show()

# %% Jackknife 协方差（按半径 bin 循环）
corr_type = 'jackknife'
jk_results = {}

for void_mask, bin_label, bin_tag in bin_iter:
    suffix = f'_{bin_label}' if R_V_bins > 0 else ''
    tag = f' [{bin_label}]' if R_V_bins > 0 else ''
    n_voids_sel = void_mask.sum()
    print(f'\n{"="*50}')
    print(f'Jackknife: {bin_label} ({n_voids_sel} voids){bin_tag}')
    print(f'{"="*50}')

    profiles_sel = vdp_result['mean_density'][void_mask]
    positions_sel = void_data['center'][void_mask]

    jk_result = compute_jackknife_covariance(
        profiles=profiles_sel,
        positions=positions_sel,
        box_size=BOX_SIZE,
        n_divisions=4,
        covariance_mode='full',
        apply_hartlap=True,
    )
    jk_results[bin_label] = jk_result

    print(f'Jackknife 区域总数: {jk_result["n_regions"]}')
    print(f'有效 Jackknife 样本数: {jk_result["n_valid_regions"]}')
    print(f'协方差矩阵形状: {jk_result["covariance_matrix"].shape}')

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    im = ax.imshow(
        jk_result['correlation_matrix'],
        origin='lower',
        cmap='coolwarm',
        vmin=0,
        vmax=1,
        aspect='auto',
    )
    plt.colorbar(im, ax=ax, label='Correlation coefficient')
    ax.set_xlabel('Radial bin index')
    ax.set_ylabel('Radial bin index')
    ax.set_title(f'VDP Jackknife Correlation Matrix ({FINDER}{tag})')
    fig.tight_layout()
    fig.savefig(os.path.join('.tmp', f'io_test_vdp_jackknife_corr_{FINDER}{suffix}.png'), dpi=150)
    print(f'Figure saved to {os.path.abspath(f".tmp/io_test_vdp_jackknife_corr_{FINDER}{suffix}.png")}')
    plt.show()

# %% MCMC 拟合（按半径 bin 循环）
from multiprocessing import Pool as MPool

fit_model = 'hamaus'
mcmc_results = {}
mcmc_deg_results = {}
mcmc_pool = MPool(8)

for void_mask, bin_label, bin_tag in bin_iter:
    suffix = f'_{bin_label}' if R_V_bins > 0 else ''
    tag = f' [{bin_label}]' if R_V_bins > 0 else ''
    n_voids_sel = void_mask.sum()
    print(f'\n{"="*50}')
    print(f'MCMC: {bin_label} ({n_voids_sel} voids){bin_tag}')
    print(f'{"="*50}')

    profiles_sel = vdp_result['mean_density'][void_mask]
    positions_sel = void_data['center'][void_mask]

    jk_result = jk_results[bin_label]

    mean_profile = np.nanmean(profiles_sel, axis=0)
    mean_profile_jk = jk_result['full_sample_profile']
    inv_cov = jk_result['inv_covariance_matrix']

    # --- hamaus (4 参数) ---
    print('\nVDP MCMC 拟合 (Hamaus model)')
    print('-'*40)

    vdp_fit_result = mcmc_fit(
        x_data=r_centers,
        y_data=mean_profile_jk,
        inv_cov=inv_cov,
        model_name='hamaus',
        param_priors={
            'delta_c': (-1.0, 0.0),
            'r_s': (1.2, 10.0),
            'alpha': (0.1, 20.0),
            'beta': (0.1, 40.0),
        },
        initial_guess=[-0.6, 2.0, 1.5, 8.0],
        n_walkers=128,
        n_steps=8000,
        n_burn=1000,
        progress=True,
        seed=42,
        pool=mcmc_pool,
    )
    mcmc_results[bin_label] = vdp_fit_result

    print('\n最佳参数 (median):')
    for key, value in vdp_fit_result['median_params'].items():
        err_low, err_high = vdp_fit_result['params_err'][key]
        print(f'  {key} = {value:.6f} -{err_low:.6f}/+{err_high:.6f}')
    print(f'chi2_min = {vdp_fit_result["chi2_min"]:.4f}, reduced_chi2 = {vdp_fit_result["reduced_chi2"]:.4f}')

    # 绘制拟合结果
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    yerr = jk_result['std_err']
    ax.errorbar(r_centers, mean_profile, yerr=yerr, fmt='o', ms=4,
                ecolor='gray', alpha=0.8, label='VDP mean profile')
    ax.plot(r_centers, vdp_fit_result['best_fit_curve'], '-', lw=2,
            color='tab:red', label=f'{fit_model} best fit')
    bands = vdp_fit_result.get('confidence_bands')
    if bands is not None:
        ax.fill_between(r_centers, bands['1sigma'][:, 0], bands['1sigma'][:, 1],
                        alpha=0.3, color='tab:red', label='1σ band')
    ax.set_xlabel(r'$r / R_{\rm void}$')
    ax.set_ylabel(r'$\langle \delta \rangle$')
    ax.set_title(f'VDP MCMC fit ({FINDER}{tag}, $m_\\nu$={MNU:.2f} eV) ({corr_type}) ({fit_model})')
    # 参数 legend
    mp = vdp_fit_result['median_params']
    param_label = (f'$\\delta_c$={mp["delta_c"]:.4f}\n'
                   f'$r_s$={mp["r_s"]:.4f}\n'
                   f'$\\alpha$={mp["alpha"]:.4f}\n'
                   f'$\\beta$={mp["beta"]:.4f}\n'
                   f'$\\chi^2_\\mathrm{{red}}$={vdp_fit_result["reduced_chi2"]:.2f}')
    ax.legend(fontsize=8, loc='upper right')
    ax.text(0.98, 0.02, param_label, transform=ax.transAxes, fontsize=7,
            verticalalignment='bottom', horizontalalignment='right', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join('.tmp', f'io_test_vdp_mcmc_fit_{FINDER}{suffix}.png'), dpi=150)
    print(f'Figure saved to {os.path.abspath(f".tmp/io_test_vdp_mcmc_fit_{FINDER}{suffix}.png")}')
    plt.show()

    # --- hamaus_degenerate (2 参数) ---
    print('\nVDP MCMC 拟合 (Hamaus degenerate)')
    print('-'*40)

    vdp_fit_deg_result = mcmc_fit(
        x_data=r_centers,
        y_data=mean_profile_jk,
        inv_cov=inv_cov,
        model_name='hamaus_degenerate',
        param_priors={
            'delta_c': (-1.0, 0.0),
            'r_s': (1.0, 10.0),
        },
        initial_guess=[-0.6, 2.0],
        n_walkers=128,
        n_steps=8000,
        n_burn=1000,
        progress=True,
        seed=42,
        pool=mcmc_pool,
    )
    mcmc_deg_results[bin_label] = vdp_fit_deg_result

    print('\n最佳参数 (median):')
    for key, value in vdp_fit_deg_result['median_params'].items():
        err_low, err_high = vdp_fit_deg_result['params_err'][key]
        print(f'  {key} = {value:.6f} -{err_low:.6f}/+{err_high:.6f}')
    print(f'chi2_min = {vdp_fit_deg_result["chi2_min"]:.4f}, reduced_chi2 = {vdp_fit_deg_result["reduced_chi2"]:.4f}')

    # 绘制拟合结果 (degenerate)
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.errorbar(r_centers, mean_profile, yerr=yerr, fmt='o', ms=4,
                ecolor='gray', alpha=0.8, label='VDP mean profile')
    ax.plot(r_centers, vdp_fit_deg_result['best_fit_curve'], '-', lw=2,
            color='tab:red', label='hamaus_degenerate best fit')
    bands = vdp_fit_deg_result.get('confidence_bands')
    if bands is not None:
        ax.fill_between(r_centers, bands['1sigma'][:, 0], bands['1sigma'][:, 1],
                        alpha=0.3, color='tab:red', label='1σ band')
    ax.set_xlabel(r'$r / R_{\rm void}$')
    ax.set_ylabel(r'$\langle \delta \rangle$')
    ax.set_title(f'VDP MCMC fit ({FINDER}{tag}, $m_\\nu$={MNU:.2f} eV) ({corr_type}) (hamaus_degenerate)')
    # 参数 legend
    mp_deg = vdp_fit_deg_result['median_params']
    param_label_deg = (f'$\\delta_c$={mp_deg["delta_c"]:.4f}\n'
                       f'$r_s$={mp_deg["r_s"]:.4f}\n'
                       f'$\\chi^2_\\mathrm{{red}}$={vdp_fit_deg_result["reduced_chi2"]:.2f}')
    ax.legend(fontsize=8, loc='upper right')
    ax.text(0.98, 0.02, param_label_deg, transform=ax.transAxes, fontsize=7,
            verticalalignment='bottom', horizontalalignment='right', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join('.tmp', f'io_test_vdp_mcmc_fit_{FINDER}_deg{suffix}.png'), dpi=150)
    print(f'Figure saved to {os.path.abspath(f".tmp/io_test_vdp_mcmc_fit_{FINDER}_deg{suffix}.png")}')
    plt.show()

# %% 参数后验散点图（按半径 bin 循环）

for void_mask, bin_label, bin_tag in bin_iter:
    suffix = f'_{bin_label}' if R_V_bins > 0 else ''
    tag = f' [{bin_label}]' if R_V_bins > 0 else ''

    # --- hamaus 后验 (r_s vs beta) ---
    vdp_fit_result = mcmc_results[bin_label]
    param_names = list(vdp_fit_result['param_names'])
    samples = np.asarray(vdp_fit_result['param_samples'])

    ix = param_names.index(MCMC_PARAM_X)
    iy = param_names.index(MCMC_PARAM_Y)

    pair_samples = samples[:, [ix, iy]]
    pair_mean = np.mean(pair_samples, axis=0)
    pair_cov = np.cov(pair_samples, rowvar=False)

    eigvals, eigvecs = np.linalg.eigh(pair_cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    theta = np.linspace(0, 2 * np.pi, 400)

    def ellipse_points(scale):
        axes = scale * np.sqrt(np.clip(eigvals, 0.0, None))
        circle = np.vstack([np.cos(theta), np.sin(theta)])
        return pair_mean[:, None] + eigvecs @ np.diag(axes) @ circle

    ellipse_1sigma = ellipse_points(1.0)
    ellipse_3sigma = ellipse_points(3.0)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.scatter(pair_samples[:, 0], pair_samples[:, 1], s=4, alpha=0.08,
               color='tab:blue', label='Posterior samples')
    ax.plot(ellipse_1sigma[0], ellipse_1sigma[1], color='tab:orange', lw=2, label='1σ')
    ax.plot(ellipse_3sigma[0], ellipse_3sigma[1], color='tab:red', lw=2, label='3σ')
    ax.scatter(pair_mean[0], pair_mean[1], color='k', s=30, zorder=5, label='Posterior mean')
    ax.set_xlabel(MCMC_PARAM_X)
    ax.set_ylabel(MCMC_PARAM_Y)
    ax.set_title(f'MCMC: {MCMC_PARAM_X} vs {MCMC_PARAM_Y} ({FINDER}{tag}) ({corr_type}) ({fit_model})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join('.tmp', f'io_test_mcmc_posterior_{FINDER}{suffix}.png'), dpi=150)
    print(f'Figure saved to {os.path.abspath(f".tmp/io_test_mcmc_posterior_{FINDER}{suffix}.png")}')
    plt.show()

    # --- hamaus_degenerate 后验 (delta_c vs r_s) ---
    vdp_fit_deg_result = mcmc_deg_results[bin_label]
    param_names_deg = list(vdp_fit_deg_result['param_names'])
    samples_deg = np.asarray(vdp_fit_deg_result['param_samples'])

    ix_deg = param_names_deg.index('delta_c')
    iy_deg = param_names_deg.index('r_s')

    pair_samples_deg = samples_deg[:, [ix_deg, iy_deg]]
    pair_mean_deg = np.mean(pair_samples_deg, axis=0)
    pair_cov_deg = np.cov(pair_samples_deg, rowvar=False)

    eigvals_deg, eigvecs_deg = np.linalg.eigh(pair_cov_deg)
    order_deg = np.argsort(eigvals_deg)[::-1]
    eigvals_deg = eigvals_deg[order_deg]
    eigvecs_deg = eigvecs_deg[:, order_deg]

    theta_deg = np.linspace(0, 2 * np.pi, 400)

    def ellipse_points_deg(scale):
        axes = scale * np.sqrt(np.clip(eigvals_deg, 0.0, None))
        circle = np.vstack([np.cos(theta_deg), np.sin(theta_deg)])
        return pair_mean_deg[:, None] + eigvecs_deg @ np.diag(axes) @ circle

    ellipse_1sigma_deg = ellipse_points_deg(1.0)
    ellipse_3sigma_deg = ellipse_points_deg(3.0)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.scatter(pair_samples_deg[:, 0], pair_samples_deg[:, 1], s=4, alpha=0.08,
               color='tab:blue', label='Posterior samples')
    ax.plot(ellipse_1sigma_deg[0], ellipse_1sigma_deg[1], color='tab:orange', lw=2, label='1σ')
    ax.plot(ellipse_3sigma_deg[0], ellipse_3sigma_deg[1], color='tab:red', lw=2, label='3σ')
    ax.scatter(pair_mean_deg[0], pair_mean_deg[1], color='k', s=30, zorder=5, label='Posterior mean')
    ax.set_xlabel('delta_c')
    ax.set_ylabel('r_s')
    ax.set_title(f'MCMC: delta_c vs r_s ({FINDER}{tag}) ({corr_type}) (hamaus_degenerate)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join('.tmp', f'io_test_mcmc_posterior_{FINDER}_deg{suffix}.png'), dpi=150)
    print(f'Figure saved to {os.path.abspath(f".tmp/io_test_mcmc_posterior_{FINDER}_deg{suffix}.png")}')
    plt.show()

# %% MCMC 参数随半径变化图
# 收集各 bin 的拟合参数和平均半径（使用 bin 中心点）
r_mean_bins = 0.5 * (radius_bin_edges[:-1] + radius_bin_edges[1:])
param_evo = {'r_v': [], 'delta_c': [], 'r_s': [], 'alpha': [], 'beta': [],
             'delta_c_err': [], 'r_s_err': [], 'alpha_err': [], 'beta_err': []}

for _bi, (void_mask, bin_label, bin_tag) in enumerate(bin_iter[1:]):
    r_mean = r_mean_bins[_bi]
    fit = mcmc_results[bin_label]

    param_evo['r_v'].append(r_mean)
    for key in ['delta_c', 'r_s', 'alpha', 'beta']:
        param_evo[key].append(fit['median_params'][key])
        err_low, err_high = fit['params_err'][key]
        param_evo[key + '_err'].append([err_low, err_high])

for key in param_evo:
    param_evo[key] = np.array(param_evo[key])

r_v = param_evo['r_v']
x = param_evo['r_s']

# 拟合线性关系（用实际数据点）
from scipy.stats import linregress

x_fit = np.linspace(x.min() - 0.05, x.max() + 0.05, 200)

# α: 全局线性拟合
slope_a, intercept_a, r_a, _, _ = linregress(x, param_evo['alpha'])
alpha_fit = slope_a * x_fit + intercept_a

# β: 自动确定断点（β 最大值处），分段线性拟合
bp_idx = np.argmax(param_evo['beta'])
bp = x[bp_idx]

mask_left_data = x < bp
mask_right_data = x >= bp
mask_left_fit = x_fit < bp
mask_right_fit = x_fit >= bp

sl, il, _, _, _ = linregress(x[mask_left_data], param_evo['beta'][mask_left_data])
sr, ir, _, _, _ = linregress(x[mask_right_data], param_evo['beta'][mask_right_data])
beta_fit = np.where(mask_left_fit, sl * x_fit + il, sr * x_fit + ir)

fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
fig.subplots_adjust(hspace=0.08)

# --- 上: δ_c ---
ax = axes[0]
yerr_dc = param_evo['delta_c_err'].T
xerr_dc = param_evo['r_s_err'].T
ax.errorbar(x, param_evo['delta_c'], xerr=xerr_dc, yerr=yerr_dc, fmt='x', color='tab:blue',
            capsize=3, markersize=6, label='MCMC median')
ax.set_ylabel(r'$\delta_c$')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# --- 中: α ---
ax = axes[1]
yerr_a = param_evo['alpha_err'].T
xerr_a = param_evo['r_s_err'].T
ax.errorbar(x, param_evo['alpha'], xerr=xerr_a, yerr=yerr_a, fmt='x', color='tab:blue',
            capsize=3, markersize=6, label='MCMC median')
ax.plot(x_fit, alpha_fit, '-', color='tab:red', lw=1.5,
        label=rf'$\alpha = {slope_a:.2f}\, r_s + {intercept_a:.2f}$')
ax.set_ylabel(r'$\alpha$')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# --- 下: β ---
ax = axes[2]
yerr_b = param_evo['beta_err'].T
xerr_b = param_evo['r_s_err'].T
ax.errorbar(x, param_evo['beta'], xerr=xerr_b, yerr=yerr_b, fmt='x', color='tab:blue',
            capsize=3, markersize=6, label='MCMC median')
ax.plot(x_fit, beta_fit, '-', color='tab:red', lw=1.5,
        label=rf'$\beta$ piecewise (bp={bp:.2f})')
ax.axvline(bp, color='tab:green', ls='--', lw=1.2, label=rf'$r_s = {bp:.2f}$')
ax.set_xlabel(r'$r_s$')
ax.set_ylabel(r'$\beta$')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# 所有面板加垂直绿线
for ax in axes:
    ax.axvline(bp, color='tab:green', ls='--', lw=1.0, alpha=0.5)

# 上面板加 r̄_V 双轴（r_s 到 r̄_V 的一一映射）
secax = axes[0].secondary_xaxis('top', functions=(lambda rs: np.interp(rs, x, r_v),
                                                   lambda rv: np.interp(rv, r_v, x)))
secax.set_xlabel(r'$\bar{r}_V\ [h^{-1}\mathrm{Mpc}]$')

fig.suptitle(f'MCMC parameter evolution ({FINDER}, {corr_type})', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join('.tmp', f'io_test_mcmc_param_evolution_{FINDER}.png'), dpi=150)
print(f'Figure saved to {os.path.abspath(f".tmp/io_test_mcmc_param_evolution_{FINDER}.png")}')
plt.show()

# %%
