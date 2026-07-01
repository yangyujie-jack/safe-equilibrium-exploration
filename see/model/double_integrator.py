from typing import Sequence
import numpy as np
from see.model.base import Model, Grid


class DoubleIntegratorModel(Model):
    def __init__(self):
        self.state_dim = 2
        self.x1_space = np.arange(-20, 21, dtype=np.int32)
        self.x2_space = np.arange(-15, 16, dtype=np.int32)
        self.u1_space = np.arange(-2, 3, dtype=np.int32)

    def get_next_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        next_x1 = x[..., 0] + x[..., 1]
        next_x2 = x[..., 1] + u[..., 0]
        next_x = np.stack((next_x1, next_x2), axis=-1)
        return next_x

    def get_grid(self, rx: float, ru: float, ord: float) -> Grid:
        x1_grid, x2_grid, u1_grid = np.meshgrid(self.x1_space, self.x2_space, self.u1_space, indexing='ij')
        x_grid = np.stack((x1_grid, x2_grid), axis=-1)
        u_grid = np.stack((u1_grid,), axis=-1)
        z_grid = np.stack((x1_grid, x2_grid, u1_grid), axis=-1)
        next_x_grid = self.get_next_state(x_grid, u_grid)
        F_grid = self._get_feasibility(next_x_grid)
        Z_grid = (np.linalg.norm(x_grid, ord=ord, axis=-1) <= rx) \
            & (np.linalg.norm(u_grid, ord=ord, axis=-1) <= ru) & F_grid
        return Grid(
            x=x_grid,
            u=u_grid,
            z=z_grid,
            F=F_grid,
            Z=Z_grid,
        )

    def get_cost(self, x: Sequence) -> float:
        return float(
            abs(x[0]) > self.x1_space[-1] or
            abs(x[1]) > self.x2_space[-1]
        )

    def get_x_index(self, x: Sequence) -> tuple:
        return (
            x[0] - self.x1_space[0],
            x[1] - self.x2_space[0],
        )

    def get_xu_from_index(self, z_index: tuple) -> np.ndarray:
        x = np.array([
            self.x1_space[z_index[0]],
            self.x2_space[z_index[1]],
        ])
        u = np.array([
            self.u1_space[z_index[2]],
        ])
        return x, u

    def _get_feasibility(self, x: np.ndarray) -> np.ndarray:
        x1, x2 = x[..., 0], x[..., 1]
        max_x1 = self.x1_space[-1]
        F = ((x2 >= 0) & (x1 + (x2 % 2 + x2) * np.ceil(x2 / 2 + 0.5) / 2 <= max_x1)) | \
             ((x2 < 0) & (x1 - (x2 % 2 - x2) * np.ceil(0.5 - x2 / 2) / 2 >= -max_x1))
        F = F & (abs(x1) <= max_x1)
        return F
