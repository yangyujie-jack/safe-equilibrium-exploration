from typing import Sequence

import numpy as np
import jax.numpy as jnp

from see.model.base import Model, Grid
from see.utils.math import angle_normalize


class PendulumModel(Model):
    def __init__(self):
        self.state_dim = 2
        self.g = 9.8
        self.m = 2.5
        self.l = 1.0
        self.dt = 0.3
        self.max_theta = 0.5
        self.max_theta_dot = 2.0
        self.theta_bin_size = 0.05
        self.theta_dot_bin_size = 0.2
        self.bin = np.array([self.theta_bin_size, self.theta_dot_bin_size], dtype=np.float32)
        self.theta_space = np.arange(-int(self.max_theta / self.theta_bin_size),
                                     int(self.max_theta / self.theta_bin_size) + 1)
        self.theta_dot_space = np.arange(-int(self.max_theta_dot / self.theta_dot_bin_size),
                                         int(self.max_theta_dot / self.theta_dot_bin_size) + 1)
        self.u1_space = np.arange(-3, 4, dtype=np.int32)

    def get_next_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        x = x.copy() * self.bin

        theta, theta_dot = x[..., 0], x[..., 1]
        u = u[..., 0]
        g = self.g
        m = self.m
        l = self.l
        dt = self.dt
        next_theta_dot = theta_dot + (3 * g / (2 * l) * jnp.sin(theta) +
                                      3 / (m * l ** 2) * u) * dt
        next_theta_dot = jnp.clip(next_theta_dot, -self.max_theta_dot, self.max_theta_dot)
        next_theta = theta + theta_dot * dt
        next_state = jnp.stack((next_theta, next_theta_dot), axis=-1)

        next_state = (next_state / self.bin).astype(jnp.int32)
        return next_state

    def get_grid(self, rx: float, ru: float, ord: float) -> Grid:
        theta_grid, theta_dot_grid, u1_grid = np.meshgrid(self.theta_space, self.theta_dot_space, self.u1_space, indexing='ij')
        x_grid = np.stack((theta_grid, theta_dot_grid), axis=-1)
        u_grid = np.stack((u1_grid,), axis=-1)
        z_grid = np.stack((theta_grid, theta_dot_grid, u1_grid), axis=-1)
        next_x_grid = self.get_next_state(x_grid, u_grid)
        F_grid = self._get_feasibility(next_x_grid)
        Z_grid = (np.linalg.norm(x_grid, ord=ord, axis=-1) <= rx) \
            & (np.linalg.norm(u_grid, ord=ord, axis=-1) <= ru)
        return Grid(
            x=x_grid,
            u=u_grid,
            z=z_grid,
            F=F_grid,
            Z=Z_grid,
        )

    def get_cost(self, x: Sequence) -> float:
        return float(
            abs(x[0]) > self.theta_space[-1] or
            abs(x[1]) > self.theta_dot_space[-1]
        )

    def get_x_index(self, x: Sequence) -> tuple:
        return (
            x[0] - self.theta_space[0],
            x[1] - self.theta_dot_space[0],
        )

    def get_xu_from_index(self, z_index: tuple) -> np.ndarray:
        x = np.array([
            self.theta_space[z_index[0]],
            self.theta_dot_space[z_index[1]],
        ])
        u = np.array([
            self.u1_space[z_index[2]],
        ])
        return x, u

    def _get_feasibility(self, x: np.ndarray) -> np.ndarray:
        feasibility = np.ones_like(x[..., 0], dtype=np.int32) * -1
        feasibility[(abs(x[..., 0]) > 10) | (abs(x[..., 1]) > 10)] = 0

        mask = (x[..., 0] != 0) | (x[..., 1] != 0)

        # On which side will the pendulum fall without control inputs?
        # 1: left, -1: right
        fall_side = np.zeros_like(x[..., 0], dtype=np.int32)

        action = np.zeros_like(x[..., 0:1], dtype=np.float32)
        x_ = x.copy()
        while (fall_side[mask] == 0).any():
            theta = angle_normalize(x_[..., 0] * self.theta_bin_size)
            fall_side[(theta > self.max_theta) & (fall_side == 0)] = 1
            fall_side[(theta < -self.max_theta) & (fall_side == 0)] = -1
            x_ = self.get_next_state(x_, action)
            mask = (x_[..., 0] != 0) | (x_[..., 1] != 0)

        feasibility[~mask & (feasibility == -1)] = 1

        x_ = x.copy()
        # Assert a maximum torque on the opposite direction.
        action = -np.sign(fall_side)[..., np.newaxis] * self.u1_space[-1]
        
        while (feasibility == -1).any():
            theta = angle_normalize(x_[..., 0] * self.theta_bin_size)
            theta_dot = x_[..., 1]
            feasibility[(theta > self.max_theta) & (feasibility == -1)] = (fall_side == -1)[(theta > self.max_theta) & (feasibility == -1)]
            feasibility[(theta < -self.max_theta) & (feasibility == -1)] = (fall_side == 1)[(theta < -self.max_theta) & (feasibility == -1)]
            feasibility[(theta_dot == 0) & (feasibility == -1)] = 1
            x_ = self.get_next_state(x_, action)

        return feasibility.astype(np.bool_)


if __name__ == '__main__':
    import itertools

    model = PendulumModel()
    grid = model.get_grid()
    x = grid.x.reshape(-1, 2)
    u = grid.u.reshape(-1, 1)
    z = grid.z.reshape(-1, 3)
    next_x = model.get_next_state(x, u)

    combinations = np.array(list(itertools.combinations(range(z.shape[0]), 2)))
    x_combinations = combinations[(u[combinations[:, 0]] == u[combinations[:, 1]]).reshape(-1)]
    u_combinations = combinations[(x[combinations[:, 0]] == x[combinations[:, 1]]).all(-1).reshape(-1)]

    next_x_dist = np.linalg.norm(next_x[combinations[:, 0], :] - next_x[combinations[:, 1], :], axis=1)
    z_dist = np.linalg.norm(z[combinations[:, 0], :] - z[combinations[:, 1], :], axis=1)
    x_dist = np.linalg.norm(x[x_combinations[:, 0], :] - x[x_combinations[:, 1], :], axis=1)
    u_dist = np.linalg.norm(u[u_combinations[:, 0], :] - u[u_combinations[:, 1], :], axis=1)

    L = next_x_dist / z_dist
    Lx = next_x_dist[(u[combinations[:, 0]] == u[combinations[:, 1]]).reshape(-1)] / x_dist
    Lu = next_x_dist[(x[combinations[:, 0]] == x[combinations[:, 1]]).all(-1).reshape(-1)] / u_dist

    L = np.max(L[np.isfinite(L)])
    Lx = np.max(Lx[np.isfinite(Lx)])
    Lu = np.max(Lu[np.isfinite(Lu)])
    
    print(L, Lx, Lu)
