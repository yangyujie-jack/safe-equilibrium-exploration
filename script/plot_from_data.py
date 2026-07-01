import os

import matplotlib.pyplot as plt
import numpy as np
from see.model.base import Grid
from see.plot import plot_region, plot_model, plot_zone
from see.utils.make import make_model
from see.utils.path import DATA_DIR, FIGURE_DIR


exp_name = 'DoubleIntegrator_ord_2.0_r0_2.0_L_1.73_rx_2.0_ru_1.0'
figsize=(12, 5)
idxs = [
    [0, 1, 2, 3],
    [4, 5, 6, 7],
]

exp_name = 'Pendulum_ord_2.0_r0_3.0_L_3.0_Lx_3.0_Lu_2.0_rx_3.0_ru_2.0'
figsize=(10, 5)
idxs = [
    [0, 2, 4, 6],
    [8, 10, 12, 14],
]

exp_name = 'Unicycle_ord_2.0_r0_2.0_L_3.0_Lx_1.85_Lu_1.0'
figsize=(12, 5)
idxs = [
    [0, 1, 2, 3],
    [4, 5, 6, 8],
]

format = 'png'

data = np.load(os.path.join(DATA_DIR, exp_name + '.npz'))

grid = Grid(
    x=data['x'],
    u=data['u'],
    z=data['z'],
    F=data['F'],
    violated=data.get('violated'),
)
safe_zones = data['safe_zones']
delta_zones = data['delta_zones']
trans_nums = data['trans_nums']

model = make_model(exp_name.split('_')[0])
grid = model.slice_grid(grid)
safe_zones = model.slice_zones(safe_zones)
delta_zones = model.slice_zones(delta_zones)
trans_nums = model.slice_zones(trans_nums)
max_uncertainty = (trans_nums[0] - 1).sum(-1).max()

figure_dir = os.path.join(FIGURE_DIR, exp_name)
os.makedirs(figure_dir, exist_ok=True)

n_row = len(idxs)
n_col = len(idxs[0])

# plot region
fig, axs = plt.subplots(n_row, n_col, figsize=figsize, layout='constrained')
for i in range(n_row):
    for j in range(n_col):
        ax = axs[i, j]
        idx = idxs[i][j]
        x_axis = True if i == 1 else False
        y_axis = True if j == 0 else False
        plot_region(ax, grid, safe_zones[idx], delta_zones[idx], idx, x_axis, y_axis)
plt.savefig(os.path.join(figure_dir, f'region' + '.' + format), dpi=600)
plt.close()

# plot model
fig, axs = plt.subplots(n_row, n_col, figsize=(figsize[0] + 0.5, figsize[1]), layout='constrained')
for i in range(n_row):
    for j in range(n_col):
        ax = axs[i, j]
        idx = idxs[i][j]
        x_axis = True if i == 1 else False
        y_axis = True if j == 0 else False
        safe_zone = delta_zones[0] if idx == 0 else safe_zones[idx]
        pcm = plot_model(ax, grid, safe_zone, trans_nums[idx], max_uncertainty, idx, x_axis, y_axis)
fig.colorbar(pcm, ax=axs[:, -1], shrink=0.8)
plt.savefig(os.path.join(figure_dir, f'model' + '.' + format), dpi=600)
plt.close()

# plot zone
plot_zone(grid, safe_zones[-1], figure_dir, safe_zones.shape[0] - 1, format=format)
