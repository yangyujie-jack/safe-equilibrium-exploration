import numpy as np
from see.model.base import Model, Grid
from see.model.uncertain import UncertainModel


def update_uncertain_model_in_safe_region(
    uncertain_model: UncertainModel,
    model: Model,
    safe_zone: np.ndarray,
    grid: Grid,
):
    for z_index in zip(*safe_zone.nonzero()):
        if len(uncertain_model.predict(z_index)) == 1:
            continue
        x = grid.x[z_index]
        u = grid.u[z_index]
        uncertain_model.update(
            z_index,
            set((tuple(model.get_next_state(x, u).tolist()),))
        )
