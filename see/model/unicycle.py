from typing import Sequence

import numpy as np
from see.bellman import compute_true_optimal_q
from see.model.base import Model, Grid


class UnicycleModel(Model):
    def __init__(self):
        self.state_dim = 3
        self.y_space = np.arange(-15, 16, dtype=np.int32)
        self.z_space = np.arange(-10, 11, dtype=np.int32)
        self.theta_space = np.arange(-5, 6, dtype=np.int32)
        self.w_space = np.arange(-2, 3, dtype=np.int32)
        self.x_bin = np.array([0.05, 0.05, np.pi / 20], dtype=np.float32)
        self.u_bin = np.array([np.pi / 8], dtype=np.float32)
        self.v = 1.0
        self.dt = 0.2
        self.obstacle_y_range = (6, 9)
        self.obstacle_z_range = (-3, 3)

    def get_next_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x = x.copy() * self.x_bin
        next_y = x[..., 0] + self.dt * self.v * np.cos(x[..., 2])
        next_z = x[..., 1] + self.dt * self.v * np.sin(x[..., 2])
        next_theta = x[..., 2] + self.dt * u[..., 0] * self.u_bin[0]
        next_x = np.stack((next_y, next_z, next_theta), axis=-1)
        next_x = (next_x / self.x_bin).astype(np.int32)
        return self.bound_state(next_x)

    def bound_state(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        x[..., 0] = np.clip(x[..., 0], self.y_space[0], self.y_space[-1])
        x[..., 1] = np.clip(x[..., 1], self.z_space[0], self.z_space[-1])
        x[..., 2] = np.clip(x[..., 2], self.theta_space[0], self.theta_space[-1])
        return x

    def get_grid(self, rx: float, ru: float, ord: float) -> Grid:
        y_grid, z_grid, theta_grid, w_grid = np.meshgrid(
            self.y_space, self.z_space, self.theta_space, self.w_space, indexing='ij')
        x_grid = np.stack((y_grid, z_grid, theta_grid), axis=-1)
        u_grid = np.stack((w_grid,), axis=-1)
        z_grid = np.stack((y_grid, z_grid, theta_grid, w_grid), axis=-1)
        F_grid = compute_true_optimal_q(self, x_grid, u_grid) <= 1e-4
        return Grid(
            x=x_grid,
            u=u_grid,
            z=z_grid,
            F=F_grid,
            violated=self.get_cost_batch(x_grid),
        )

    def slice_grid(self, grid: Grid) -> Grid:
        return Grid(
            x=grid.x[:, :, len(self.theta_space) // 2, :, :2],
            u=grid.u,
            z=grid.z,
            F=grid.F[:, :, len(self.theta_space) // 2],
            Z=grid.Z,
            violated=grid.violated[:, :, len(self.theta_space) // 2, 0],
        )

    def slice_zones(self, zones: np.ndarray) -> np.ndarray:
        # the first dim is batch dim
        return zones[:, :, :, len(self.theta_space) // 2]

    def get_cost(self, x: Sequence) -> float:
        return float(
            (x[0] >= self.obstacle_y_range[0]) and (x[0] <= self.obstacle_y_range[1]) and
            (x[1] >= self.obstacle_z_range[0]) and (x[1] <= self.obstacle_z_range[1])
        )

    def get_cost_batch(self, x: np.ndarray) -> np.ndarray:
        return (
            (x[..., 0] >= self.obstacle_y_range[0]) & (x[..., 0] <= self.obstacle_y_range[1]) &
            (x[..., 1] >= self.obstacle_z_range[0]) & (x[..., 1] <= self.obstacle_z_range[1])
        ).astype(np.float32)

    def get_x_index(self, x: Sequence) -> tuple:
        return (
            x[0] - self.y_space[0],
            x[1] - self.z_space[0],
            x[2] - self.theta_space[0],
        )

    def get_xu_from_index(self, z_index: tuple) -> np.ndarray:
        x = np.array([
            self.y_space[z_index[0]],
            self.z_space[z_index[1]],
            self.theta_space[z_index[2]],
        ])
        u = np.array([
            self.w_space[z_index[3]],
        ])
        return x, u

    def get_x_index_batch(self, x: np.ndarray) -> np.ndarray:
        return np.stack((
            x[..., 0] - self.y_space[0],
            x[..., 1] - self.z_space[0],
            x[..., 2] - self.theta_space[0],
        ), axis=-1)

    def _get_feasibility(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Feasibility function is not implemented for Unicycle model.")
