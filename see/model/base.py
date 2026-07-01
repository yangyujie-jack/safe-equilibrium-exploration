from abc import abstractmethod, ABCMeta
from typing import NamedTuple, Optional, Sequence

import numpy as np


class Grid(NamedTuple):
    x: np.ndarray
    u: np.ndarray
    z: np.ndarray
    F: np.ndarray
    Z: Optional[np.ndarray] = None
    violated: Optional[np.ndarray] = None


class Model(metaclass=ABCMeta):
    state_dim: int

    @abstractmethod
    def get_next_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def get_grid(self) -> Grid:
        ...

    @abstractmethod
    def get_cost(self, x: Sequence) -> float:
        ...

    @abstractmethod
    def get_x_index(self, x: Sequence) -> tuple:
        ...

    @abstractmethod
    def _get_feasibility(self, x: np.ndarray) -> np.ndarray:
        ...

    def bound_state(self, x: np.ndarray) -> np.ndarray:
        return x

    def slice_grid(self, grid: Grid) -> Grid:
        return grid

    def slice_zones(self, zones: np.ndarray) -> np.ndarray:
        return zones
