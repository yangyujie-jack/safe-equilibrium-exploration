import math
from typing import Set

import numpy as np
from see.model.base import Model, Grid


class UncertainModel:
    def __init__(self, model: Model, grid: Grid, r0: float, ord: float):
        self.transition = np.empty_like(grid.F, dtype=object)
        self.trans_num = np.empty_like(grid.F, dtype=np.int8)
        r0_ceil = math.ceil(r0)
        self.max_size = (2 * r0_ceil + 1) ** model.state_dim
        self.state_dim = model.state_dim
        disturb = np.stack(np.meshgrid(
            *(np.arange(-r0_ceil, r0_ceil + 1),) * model.state_dim, indexing='ij'
        ), axis=-1).reshape((-1, self.state_dim))
        disturb = disturb[np.linalg.norm(disturb, ord=ord, axis=1) <= r0]
        for z_index in np.ndindex(self.transition.shape):
            x = grid.x[z_index]
            u = grid.u[z_index]
            next_x = model.get_next_state(x, u)
            next_x_disturb = model.bound_state(next_x + disturb)
            next_state_set = set(map(tuple, next_x_disturb.tolist()))
            self.transition[z_index] = next_state_set
            self.trans_num[z_index] = len(next_state_set)

    def predict(self, z_index: tuple) -> Set[tuple]:
        return self.transition[z_index]

    def update(self, z_index: tuple, next_x_set: Set[tuple]):
        assert len(self.transition[z_index].intersection(next_x_set)) != 0
        self.transition[z_index].intersection_update(next_x_set)
        self.trans_num[z_index] = len(self.transition[z_index])
