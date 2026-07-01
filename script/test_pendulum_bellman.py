import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np

from see.python_timer import Timeit
from see.bellman import compute_optimal_q
from see.model.uncertain import UncertainModel
from see.update import update_uncertain_model_in_safe_region
from see.utils.make import make_model
from see.utils.path import DATA_DIR


EPSILON = 0.0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default="Pendulum")
    parser.add_argument('--ord', type=float, default=2.0)
    parser.add_argument('--r0', type=float, default=3.0)
    parser.add_argument('--L', type=float, default=3.0)
    parser.add_argument('--Lx', type=float, default=3.0)
    parser.add_argument('--Lu', type=float, default=2.0)
    parser.add_argument('--rx', type=float, default=3.0)
    parser.add_argument('--ru', type=float, default=2.0)
    args = parser.parse_args()

    eps = 1e-2

    os.makedirs(DATA_DIR, exist_ok=True)

    safe_zones = []
    delta_zones = []
    trans_nums = []

    model = make_model(args.model)
    grid = model.get_grid(rx=args.rx, ru=args.ru, ord=args.ord)
    uncertain_model = UncertainModel(model, grid, args.r0, args.ord)
    update_uncertain_model_in_safe_region(uncertain_model, model, grid.Z, grid)

    q = np.zeros_like(grid.F, dtype=np.float32)
    q = compute_optimal_q(q, model, uncertain_model, grid)
    safe_zone = q <= eps
    delta_zone = np.zeros_like(safe_zone, dtype=bool)

    iteration = 0
    safe_zones.append(safe_zone.copy())
    delta_zones.append(delta_zone.copy())
    trans_nums.append(uncertain_model.trans_num.copy())

    delta_zone = safe_zone.copy()
    while delta_zone.any():
        iteration += 1
        print(f'iteration {iteration}')

        with Timeit('update uncertain model'):
            update_uncertain_model_in_safe_region(uncertain_model, model, safe_zone, grid)

            z0_indexes = jnp.array(list(zip(*(delta_zone).nonzero())))
            x0_sets = jnp.stack([
                jnp.concatenate([
                    jnp.array(list(uncertain_model.predict(k))), 
                    jnp.zeros((uncertain_model.max_size - len(uncertain_model.predict(k)), uncertain_model.state_dim))
                ]) 
                for k in zip(*(delta_zone).nonzero())
            ])
            mask = jnp.stack([
                jnp.concatenate([
                    jnp.ones((len(uncertain_model.predict(k)),)), 
                    jnp.zeros((uncertain_model.max_size - len(uncertain_model.predict(k)),))
                ]) 
                for k in zip(*(delta_zone).nonzero())
            ])
            
            for z_index in zip(*(~safe_zone).nonzero()):
                if len(uncertain_model.predict(z_index)) == 1:
                    continue
                z = grid.z[z_index]
                x = grid.x[z_index]
                u = grid.u[z_index]
                next_state_set = jnp.array(list(uncertain_model.predict(z_index)))

                def update_next_state_set(z0_index, x0_set, mask):
                    z0 = jnp.array(grid.z)[(*z0_index, slice(None))]
                    x0 = jnp.array(grid.x)[(*z0_index, slice(None))]
                    u0 = jnp.array(grid.u)[(*z0_index, slice(None))]
                    dz = jnp.linalg.norm(z - z0, ord=args.ord)
                    dx = jnp.linalg.norm(x - x0, ord=args.ord)
                    du = jnp.linalg.norm(u - u0, ord=args.ord)
                    Ld = jnp.minimum(args.L * dz, args.Lx * dx + args.Lu * du)
                    dists = jnp.linalg.norm(next_state_set[:, jnp.newaxis, :] - x0_set[jnp.newaxis, :, :], ord=args.ord, axis=-1)
                    reservable = ((dists / mask) <= Ld + EPSILON).any(axis=-1)
                    return reservable
                
                reservable = jax.vmap(update_next_state_set, out_axes=1)(z0_indexes, x0_sets, mask)
                uncertain_model.update(z_index, set(map(tuple, next_state_set[reservable.all(axis=-1), :].tolist())))

        with Timeit('update safe zone'):
            q = np.zeros_like(grid.F, dtype=np.float32)
            q = compute_optimal_q(q, model, uncertain_model, grid)
            new_safe_zone = q <= eps
            delta_zone = new_safe_zone & ~safe_zone

        safe_zones.append(safe_zone.copy())
        delta_zones.append(delta_zone.copy())
        trans_nums.append(uncertain_model.trans_num.copy())

        safe_zone = new_safe_zone

    safe_zones = np.stack(safe_zones)
    delta_zones = np.stack(delta_zones)
    trans_nums = np.stack(trans_nums)
    exp_name = args.model + f'_ord_{args.ord}_r0_{args.r0}_L_{args.L}_Lx_{args.Lx}_Lu_{args.Lu}_rx_{args.rx}_ru_{args.ru}'
    np.savez(
        os.path.join(DATA_DIR, exp_name + '.npz'),
        r0=args.r0,
        x=grid.x,
        u=grid.u,
        z=grid.z,
        F=grid.F,
        Z=grid.Z,
        safe_zones=safe_zones,
        delta_zones=delta_zones,
        trans_nums=trans_nums,
    )
