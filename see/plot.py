import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from see.model.base import Grid


def plot_zone(
    grid: Grid,
    safe_zone: np.ndarray,
    save_dir: str,
    iteration: int,
    format: str = 'png',
):
    def explode(data):
        size = np.array(data.shape) * 2
        data_e = np.empty(size - 1, dtype=data.dtype)
        data_e[::2, ::2, ::2] = data
        return data_e

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    filled = safe_zone
    facecolors = np.where(filled, '#689DD8', None)
    edgecolors = np.where(filled, '#5F8AB9', None)

    filled_ = grid.F & ~safe_zone
    facecolors_ = np.where(filled_, '#C8C8C8', None)
    edgecolors_ = np.where(filled_, '#B4B4B4', None)

    # upscale the above voxel image, leaving gaps
    filled_2 = explode(filled)
    fcolors_2 = explode(facecolors)
    ecolors_2 = explode(edgecolors)

    filled_2_ = explode(filled_)
    fcolors_2_ = explode(facecolors_)
    ecolors_2_ = explode(edgecolors_)

    # Shrink the gaps
    x, y, z = np.indices(np.array(filled_2.shape) + 1).astype(float) // 2
    x[0::2, :, :] += 0.05
    y[:, 0::2, :] += 0.05
    z[:, :, 0::2] += 0.05
    x[1::2, :, :] += 0.95
    y[:, 1::2, :] += 0.95
    z[:, :, 1::2] += 0.95

    # centering
    x -= x[-1, 0, 0] // 2
    y -= y[0, -1, 0] // 2
    z -= z[0, 0, -1] // 2

    ax.voxels(x, y, z, filled_2, facecolors=fcolors_2, edgecolors=ecolors_2, linewidth=0.05, alpha=0.9)
    ax.voxels(x, y, z, filled_2_, facecolors=fcolors_2_, edgecolors=ecolors_2_, linewidth=0.05, alpha=0.5)

    ax.set_aspect('equal')
    ax.set_zlim(grid.u[0, 0, 0, 0], grid.u[0, 0, -1, 0])
    ax.set_zticks([grid.u[0, 0, 0, 0], 0, grid.u[0, 0, -1, 0]])

    ax.set_xlabel('\nx(1)')
    ax.set_ylabel('x(2)')
    ax.set_zlabel('u')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'zone_iter{iteration}' + '.' + format), dpi=600)
    plt.close()


def plot_region(
    ax: plt.Axes,
    grid: Grid,
    safe_zone: np.ndarray,
    delta_zone: np.ndarray,
    iteration: int,
    x_axis: bool = False,
    y_axis: bool = False,
    x_cell_width: float = 1.0,
    y_cell_width: float = 1.0,
):
    x1 = grid.x[:, :, 0, 0]
    x2 = grid.x[:, :, 0, 1]

    grid_lines = np.concatenate((
        np.stack((
            np.stack((x1[:-1, 0] + x_cell_width / 2, x2[:-1, 0] - y_cell_width / 2), axis=1),
            np.stack((x1[:-1, 0] + x_cell_width / 2, x2[:-1, -1] + y_cell_width / 2), axis=1),
        ), axis=1),
        np.stack((
            np.stack((x1[0, :-1] - x_cell_width / 2, x2[0, :-1] + y_cell_width / 2), axis=1),
            np.stack((x1[-1, :-1] + x_cell_width / 2, x2[0, :-1] + y_cell_width / 2), axis=1),
        ), axis=1)
    ))
    ax.add_collection(LineCollection(grid_lines, linewidth=0.2, colors='#8C8C8C', zorder=1))

    X_opt = grid.F.max(-1)
    plot_grid_contour(ax, x1[:, 0], x2[0, :], X_opt, 0.5, x_cell_width, y_cell_width, zorder=2)

    if grid.violated is not None:
        # color the violated grids as gray
        def cmap_gray():
            return colors.ListedColormap(['#FFFFFF00', '#B4B4B4'])  # transparent and gray
        ax.pcolormesh(x1, x2, grid.violated, cmap=cmap_gray(), zorder=0)

    def cmap(c: str):
        return colors.ListedColormap(['#FFFFFF00', c])

    safe_region = safe_zone.any(-1)
    delta_region = delta_zone.any(-1)
    ax.pcolormesh(x1, x2, safe_region, cmap=cmap('#1D3FAB'), zorder=0)
    ax.pcolormesh(x1, x2, delta_region & ~safe_region, cmap=cmap('#7FB1E9'), zorder=0)

    ax.set_xlim(x1[0, 0] - x_cell_width / 2, x1[-1, 0] + x_cell_width / 2)
    ax.set_ylim(x2[0, 0] - y_cell_width / 2, x2[0, -1] + y_cell_width / 2)
    ax.set_aspect('equal')
    ax.set_title(f'Iteration {iteration}')

    if not x_axis:
        ax.set_xticks([])
        ax.set_xticklabels([])
    else:
        ax.set_xlabel('x(1)')

    if not y_axis:
        ax.set_yticks([])
        ax.set_yticklabels([])
    else:
        ax.set_ylabel('x(2)')


def plot_model(
    ax: plt.Axes,
    grid: Grid,
    safe_zone: np.ndarray,
    trans_num: np.ndarray,
    max_uncertainty: float,
    iteration: int,
    x_axis: bool = False,
    y_axis: bool = False,
    x_cell_width: float = 1.0,
    y_cell_width: float = 1.0,
):
    x1 = grid.x[:, :, 0, 0]
    x2 = grid.x[:, :, 0, 1]

    grid_lines = np.concatenate((
        np.stack((
            np.stack((x1[:-1, 0] + x_cell_width / 2, x2[:-1, 0] - y_cell_width / 2), axis=1),
            np.stack((x1[:-1, 0] + x_cell_width / 2, x2[:-1, -1] + y_cell_width / 2), axis=1),
        ), axis=1),
        np.stack((
            np.stack((x1[0, :-1] - x_cell_width / 2, x2[0, :-1] + y_cell_width / 2), axis=1),
            np.stack((x1[-1, :-1] + x_cell_width / 2, x2[0, :-1] + y_cell_width / 2), axis=1),
        ), axis=1)
    ))
    ax.add_collection(LineCollection(grid_lines, linewidth=0.3, colors='#8C8C8C', zorder=1))

    plot_grid_contour(ax, x1[:, 0], x2[0, :], safe_zone.astype(np.float32).max(-1), 
                      0.5, x_cell_width, y_cell_width, zorder=2)

    pcm = ax.pcolormesh(x1, x2, (trans_num - 1).sum(-1), cmap='Oranges', alpha=0.9,
                        vmin=0, vmax=max_uncertainty, zorder=0)

    ax.set_aspect('equal')
    ax.set_title(f'Iteration {iteration}')

    if not x_axis:
        ax.set_xticks([])
        ax.set_xticklabels([])
    else:
        ax.set_xlabel('x(1)')

    if not y_axis:
        ax.set_yticks([])
        ax.set_yticklabels([])
    else:
        ax.set_ylabel('x(2)')

    return pcm


def plot_grid_contour(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    value: float,
    x_cell_width: float = 1.0,
    y_cell_width: float = 1.0,
    zorder: int = 0,
):
    v = np.diff(z > value, axis=0)
    h = np.diff(z > value, axis=1)

    hi = np.argwhere(h)
    hlines = np.stack((
        np.stack((x[hi[:, 0]] - x_cell_width / 2, y[hi[:, 1]] + y_cell_width / 2), axis=1),
        np.stack((x[hi[:, 0]] + x_cell_width / 2, y[hi[:, 1]] + y_cell_width / 2), axis=1),
    ), axis=1)

    vi = np.argwhere(v)
    vlines = np.stack((
        np.stack((x[vi[:, 0]] + x_cell_width / 2, y[vi[:, 1]] + y_cell_width / 2), axis=1),
        np.stack((x[vi[:, 0]] + x_cell_width / 2, y[vi[:, 1]] - y_cell_width / 2), axis=1),
    ), axis=1)

    lines = np.vstack((vlines, hlines))
    ax.add_collection(LineCollection(lines, linewidth=1.0, colors='k', 
                                     capstyle='projecting', zorder=zorder))
