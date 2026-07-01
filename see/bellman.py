import math
import multiprocessing as mp
from functools import partial

import numpy as np
from see.model.base import Model, Grid
from see.model.uncertain import UncertainModel


def q_backup(
    q: np.ndarray,
    model: Model,
    uncertain_model: UncertainModel,
    z_index: tuple,
    gamma: float = 0.99,
):
    x, _ = model.get_xu_from_index(z_index)
    if model.get_cost(x) == 1.0:
        return 1.0
    next_x_set = uncertain_model.predict(z_index)
    for next_x in next_x_set:
        if model.get_cost(next_x) == 1.0:
            return gamma
    max_min_next_q = -math.inf
    for next_x in next_x_set:
        next_x_index = model.get_x_index(next_x)
        min_next_q = math.inf
        for next_u_index in range(q.shape[-1]):
            next_q = q[(*next_x_index, next_u_index)]
            min_next_q = min(next_q, min_next_q)
        max_min_next_q = max(min_next_q, max_min_next_q)
    return gamma * max_min_next_q


def compute_optimal_q(
    q: np.ndarray,
    model: Model,
    uncertain_model: UncertainModel,
    grid: Grid,
    tol: float = 1e-4,
):
    pool = mp.Pool(8)
    while True:
        res = pool.map(
            partial(q_backup, q, model, uncertain_model),
            np.ndindex(grid.F.shape),
        )
        new_q = np.array(res).reshape(grid.F.shape)
        error = np.abs(q - new_q).max()
        q = new_q
        if error <= tol:
            break
    return q


def compute_true_optimal_q(
    model: Model,
    x_grid: np.ndarray,
    u_grid: np.ndarray,
    gamma: float = 0.99,
    tol: float = 1e-4,
    max_iter: int = 100,
):
    q = np.zeros_like(x_grid[..., 0], dtype=np.float32)  # (...)
    n_iter = 0
    while True:
        c = model.get_cost_batch(x_grid)
        next_x = model.get_next_state(x_grid, u_grid)
        next_x_index = model.get_x_index_batch(next_x)  # (..., x_dim)
        next_q = q[tuple(next_x_index[..., i] for i in range(model.state_dim))]  # (..., u_dim)
        min_next_q = next_q.min(axis=-1)  # (...)
        new_q = c + (1 - c) * gamma * min_next_q
        error = np.abs(q - new_q).max()
        q = new_q
        n_iter += 1
        if error <= tol:
            print(f'compute_true_optimal_q converged in {n_iter} iterations with error {error}.')
            break
        if n_iter >= max_iter:
            print(f'Warning: compute_true_optimal_q reached max_iter {max_iter} with error {error}.')
            break
    return q
