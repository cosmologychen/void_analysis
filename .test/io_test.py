# %% 导入模块
import sys
import os

sys.path.insert(0, os.path.abspath( '/home/cossim/MassiveNus/tools'))

import numpy as np
import matplotlib.pyplot as plt

from void_analysis import init_config, get_config
from void_analysis.io import (
    run_dtvoid,
    load_CUBE_halo_catalog_by_params,
    filter_halos,
    load_CUBE_density_field_by_params,
)
from void_analysis.utils import (
    load_structured_void,
)
from void_analysis.analysis.void_contour import void_density_contour as VDP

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
print('模块导入完成')

# %% 配置路径（可选）
base_dir='/home/cossim/MassiveNus/test/result_cube/Void'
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
# FINDER = 'VoidFinder'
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

MCMC_PARAM_X = 'mu'
MCMC_PARAM_Y = 'sigma'

# 输出控制
PLOT_RESULTS = True

print(f'\n参数设置: sim_id={SIM_ID}, realization={REALIZATION}')

# # %% 加载 Halo Catalog
# print('加载 Halo Catalog')
# print('='*50)

# halo_cat = filter_halos(load_CUBE_halo_catalog_by_params(SIM_ID, REALIZATION),number_density=N_MIN,box_size=BOX_SIZE)

# print(f'模拟 ID: {SIM_ID}')
# print(f'  nhalo: {halo_cat["nhalo"]}')
# print(f'  linking_parameter: {halo_cat["linking_parameter"]}')
# print(f'  positions shape: {halo_cat["positions"].shape}')
# print(f'  velocities shape: {halo_cat["velocities"].shape}')
# print(f'  masses shape: {halo_cat["masses"].shape}')
# print(f'  masses range: [{halo_cat["masses"].min():.0f}, {halo_cat["masses"].max():.0f}] particles')

# # %% 运行 void_finder
# print('运行 void_finder')
# dt_reslut = run_dtvoid(positions=halo_cat['positions'],mnu=MNU,redshift=REDSHIFT, BOX_SIZE = BOX_SIZE)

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
    radius_multiples=np.linspace(0, 2, 40),
    n_threads=64,
    # overwrite=True,
)

# %% 绘制 VDP 均值曲线
# 计算归一化半径的 shell 中心 (单位: R_void)
r_edges = vdp_result['radius_multiples']  # shape: (N_bins+1,)
r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])  # shape: (N_bins,)

# 对所有 void 求平均 (N_voids, N_bins) -> (N_bins,)
mean_profile = np.nanmean(vdp_result['mean_density'], axis=0)

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
ax.plot(r_centers, mean_profile, 'o-', color='steelblue', markersize=4, linewidth=1.5)
ax.axhline(0.0, color='gray', linestyle='--', linewidth=0.8)
ax.set_xlabel(r'$r / R_{\rm void}$')
ax.set_ylabel(r'$\langle \delta \rangle$')
ax.set_title(rf'VDP mean profile ({FINDER}, $m_\nu$={MNU:.2f} eV)')
ax.grid(True, alpha=0.3)
fig.tight_layout()

out_path = os.path.join(base_dir, 'figures')
os.makedirs(out_path, exist_ok=True)
fig.savefig(os.path.join(out_path, 'vdp_mean_profile.png'), dpi=150)
print(f'Figure saved to {out_path}/vdp_mean_profile.png')
plt.show()


# %%
