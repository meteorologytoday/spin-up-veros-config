# Extra variables to recompute after writing x into the Veros state

## Summary

The Newton-Krylov solver looks for a fixed point of

    F(x) = Phi(x) - x,    x = (temp, salt, u, v, psi, tke, eke)

To evaluate `Phi(x)`, `set_veros_state_with_gmres_state` writes `x` into a copy
of `base_state` and steps Veros forward. Writing the 7 fields is **not enough**.
Five diagnosed variables must also be recomputed from `x`:

| Variable | Meaning | Depends on |
|---|---|---|
| `w` | vertical velocity | `u`, `v` (continuity) |
| `Nsqr` | stability frequency N^2 | `temp`, `salt` |
| `rho` | density | `temp`, `salt` |
| `int_drhodT` | dynamic enthalpy derivative w.r.t. T | `temp`, `salt` |
| `int_drhodS` | dynamic enthalpy derivative w.r.t. S | `temp`, `salt` |

They are functions of `x`, so they are not new unknowns. The vector `x` keeps
its 7 fields.

## Why it happens

Veros computes these variables near the *end* of a step, for the new time
level. The *next* step reads them at level `tau` before computing them again:

| Variable | Computed in | Read by the next step in (examples) |
|---|---|---|
| `w` | `momentum.vertical_velocity` (end of step) | `momentum.momentum_advection`, tracer advection (`advection.py`) |
| `Nsqr` | `thermodynamics.calc_eq_of_state` | `eke.set_eke_diffusivities`, `tke.set_tke_diffusivities` |
| `rho` | `thermodynamics.calc_eq_of_state` | `external/solve_stream.py` (hydrostatic pressure) |
| `int_drhodT`, `int_drhodS` | `thermodynamics.calc_eq_of_state` | `isoneutral/diffusion.py`, `thermodynamics.py` (energy terms) |

In a normal run they always match the current state. If we overwrite only the
7 fields, they keep the values of `base_state`, and the first step mixes the
new T, S, u, v with the old w and density.

## Consequence

`F` depends on the chosen `base_state`, not only on `x`. The solver then looks
for the fixed point of the wrong problem: `F` is not zero at a true steady
state unless `base_state` is that same state.

## How it was found

Setup: default 4-degree forcing, `n_steps = 30` (30 days), forward Euler first
step. All norms use the scaled variables (`DEFAULT_SCALES`).

1. Take `base_state` after 1 year, and `x` from the same run 10 years later.
2. Evaluate `F(x)` with the matching (10 years later) base: **4.8**. This is
   also the true 30-day change of the model.
3. Evaluate `F(x)` with the 1-year base: **about 61**. Same `x`, different `F`.
4. Start from the matching base, replace one variable at a time with its
   1-year value, and measure how much `F` changes.

Leaving out `x` and the tendencies that the reset zeroes, 52 variables differed
between the two states. Only five changed `F`
by more than 1e-6:

| Stale variable | Change in F |
|---|---|
| `w` | 47.8 |
| `Nsqr` | 6.23 |
| `rho` | 4.80 |
| `int_drhodT` | 0.179 |
| `int_drhodS` | 0.00507 |

Giving the 1-year base the correct values, one more variable at a time:

| Corrected variables | Remaining error in F |
|---|---|
| none | 61.0 |
| `w` | 7.92 |
| + `Nsqr` | 4.81 |
| + `rho` | 0.182 |
| + `int_drhodT` | 0.00507 |
| + `int_drhodS` | 1.2e-8 |

## Fix

In `set_veros_state_with_gmres_state` (`differentiable/gmres_veros.py`), after
the 7 fields are written and the old tendencies are zeroed:

```python
from veros.core.numerics import calc_initial_conditions_kernel
from veros.core.momentum import vertical_velocity_kernel

vs.update(calc_initial_conditions_kernel(copied_state))  # rho, Hd, int_drhodT, int_drhodS, Nsqr
w = vertical_velocity_kernel(copied_state).w[..., vs.taup1]
vs.w = jnp.broadcast_to(w[..., None], vs.w.shape)
```

- This must come **after** the 7 fields are written, and inside `vs.unlock()`.
- `calc_initial_conditions_kernel` fills all time levels. It also updates `Hd`
  (dynamic enthalpy), which did not affect `F` in the test above.
- `vertical_velocity_kernel` fills only level `taup1`, so the result is copied
  to every level.

## Result

With the fix, both bases give the same value for the same `x`: `F` = 4.805,
against a true 30-day change of 4.804.

Solver test (360-day spin-up, `n_steps = 30`, `n_krylov = 5`, 10 iterations):

| Reset | Start | After 10 iterations | Lowest |
|---|---|---|---|
| without this fix | 62.7 | 44.8 | 44.8 |
| with this fix | 62.7 | 27.0 | 21.7 |
| with this fix + Euler first step | 61.4 | 25.5 | 18.8 |

The solver has still not converged. The remaining problem is that the Newton
steps overshoot, which is separate from this issue.

## Caution

The list of five was found by testing **this** configuration. Turning on other
Veros options may make the next step read more variables. For example, IDEMIX is off
here; turning it on adds the prognostic variable `E_iw`, which would have to
join `x`. After changing physics options, repeat the check: evaluate `F` at
the same `x` with two different `base_state`s. The results should be equal.
