"""

Problem
-------

    x      = x(temp, salt, u, v, psi, tke, eke)
    Phi(x) = integrate Veros for N steps starting from x
    F(x)   = Phi(x) - x  (the target function)

"""
from spinup_toolbox.GMRES import GMRES_solve

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import numpy as np

from dataclasses import dataclass
from typing import Any

PyTree = Any
GHOST_CELLS = 2  # same as jem.components.veros_component.GHOST_CELLS
INTERIOR = slice(GHOST_CELLS, -GHOST_CELLS)

# (Variable name, Veros mask name or None)
FIELDS = (
    ("temp", "maskT"),
    ("salt", "maskT"),
    ("u",    "maskU"),
    ("v",    "maskV"),
    # Psi is not masked: on islands its "land" value is the island constant,
    # which is a real degree of freedom.
    ("psi",  None),
    ("tke",  "maskW"),
    ("eke",  "maskW"),
)

# Read at the previous time level by the next step; zeroed by the reset rule.
CARRIED_OVER = ("dtemp", "dsalt", "du", "dv", "dpsi", "dpsin", "dtke", "deke", "K_diss_v")

# Typical sizes used to non-dimensionalise. Tune these.
DEFAULT_SCALES = dict(
    temp=1.0,      # degC
    salt=0.1,      # g/kg
    u=1e-2,     # m/s
    v=1e-2,     # m/s
    psi=1e6,    # m^3/s  (1 Sv)
    tke=1e-4,   # m^2/s^2
    eke=1e-3,   # m^2/s^2
)



@jax.tree_util.register_dataclass
@dataclass
class GMRESState:
    temp: jax.Array
    salt: jax.Array
    u:    jax.Array
    v:    jax.Array
    psi:  jax.Array
    tke:  jax.Array
    eke:  jax.Array

def set_veros_state_with_gmres_state(state, x: GMRESState):
    """ Return a copy of veros `state` with `x` written in. 

        `state` itself is not modified
    """ 
 
    from veros.core.utilities import enforce_boundaries  # import after veros runtime is configured
    from veros.core.numerics import calc_initial_conditions_kernel
    from veros.core.momentum import vertical_velocity_kernel

    # copy the variable "state"
    copied_state = jax.tree_util.tree_map(lambda a: a, state)
    vs = copied_state.variables
    enable_cyclic_x = copied_state.settings.enable_cyclic_x

    with vs.unlock():
        for varname, mask in FIELDS:
            veros_var = getattr(vs, varname)            # (..., n_timelevels)
            gmres_var = getattr(x,  varname)
            if mask is not None:
                gmres_var = gmres_var * getattr(vs, mask)[INTERIOR, INTERIOR]
            # same value at every time level
            gmres_var = jnp.broadcast_to(gmres_var[..., None], gmres_var.shape + (veros_var.shape[-1],))
            veros_var = veros_var.at[INTERIOR, INTERIOR].set(gmres_var)
            # with cyclic_x the zonal halo duplicates the interior: refill it
            veros_var = enforce_boundaries(veros_var, enable_cyclic_x)
            setattr(vs, varname, veros_var)

        for varname in CARRIED_OVER:
            setattr(vs, varname, jnp.zeros_like(getattr(vs, varname)))

        # Diagnosed from temp, salt, u, v, but the next step reads them before
        # Veros recomputes them. Without this they keep their `state` values.
        vs.update(calc_initial_conditions_kernel(copied_state))  # rho, Hd, int_drhodT, int_drhodS, Nsqr
        w = vertical_velocity_kernel(copied_state).w[..., vs.taup1]
        vs.w = jnp.broadcast_to(w[..., None], vs.w.shape)

    return copied_state


def get_gmres_state_from_veros(state) -> GMRESState:
    """Read the 7 fields at the current time level tau, interior only."""
    vs = state.variables
    tau = vs.tau
    return GMRESState(**{
        varname: getattr(vs, varname)[INTERIOR, INTERIOR, ..., tau]
        for varname, _ in FIELDS
    })

 
def _step_with_ab_eps(setup, state, ab_eps):
    """One Veros step with AB_eps temporarily replaced.

    Settings are static (part of the pytree aux data and read at trace time),
    so changing them around the call changes what gets traced for this one
    step only. Always restored, even on error.

    Importantly, when ab_eps = -0.5, Adam-bashforth method (check 
    `veros/core/eke.py`) degenerates to Euler forward method. 

    """
    settings = state.settings
    original = settings.AB_eps
    with settings.unlock():
        settings.AB_eps = ab_eps
    try:
        setup.step(state)  # mutates `state` in place
    finally:
        with settings.unlock():
            settings.AB_eps = original
    return state

def make_phi(setup, n_steps: int, first_step_euler_forward: bool = True):
    """Return jitted phi(base_state, x) -> GMRESState.

    base_state is passed as an argument (not closed over) so its arrays are not
    baked into the compiled program as constants.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")

    def body(_, s):
        setup.step(s)
        return s

    @jax.jit
    def phi(base_state, x: GMRESState) -> GMRESState:
        state = set_veros_state_with_gmres_state(base_state, x)

        if first_step_euler_forward:
            state = _step_with_ab_eps(setup, state, -0.5)              # Euler start
            state = jax.lax.fori_loop(0, n_steps - 1, body, state)     # normal AB2
        else:
            state = jax.lax.fori_loop(0, n_steps, body, state)
        return get_gmres_state_from_veros(state)

    return phi

class FixedPointProblem:
    """Wraps the entire problem into a class
        
    jvp_method:
        "autodiff"      -- exact J v with jax.jvp (forward mode)
        "finitediff"    -- [F(z + eps v) - F(z)] / eps.
    """

    def __init__(self, veros_raw_model, base_state, n_steps, scales=None,
                jvp_method="autodiff", finitediff_eps=1e-7):
        
        
        self.base_state = base_state
        self.veros_raw_model = veros_raw_model
        self.base_state = base_state
        self.n_steps = n_steps
        self.scales = scales
        self.jvp_method = jvp_method
        self.finitediff_eps = finitediff_eps
        self.phi = make_phi(veros_raw_model, n_steps) 

        scales = dict(DEFAULT_SCALES, **(scales or {}))       
        x0 = get_gmres_state_from_veros(base_state)

        # Assign a GMRESState whose values are the scale numbers, therefore scaling is easy
        self.scale_tree = GMRESState(**{
            varname: jnp.full_like(getattr(x0, varname), scales[varname]) for varname, _ in FIELDS
        })
        self.scale_flat, _ = ravel_pytree(self.scale_tree)
        x0_flat, self._unravel_flattened_state = ravel_pytree(x0)
        self.z0_flat = np.asarray(x0_flat / self.scale_flat)

        # target function F(z) where z is the scaled state
        # The most important detail is that all the arrays 
        # used in this function should be jax.Array
        @jax.jit
        def _F_jax(z: jax.Array) -> jax.Array:
            x_flat = z * self.scale_flat
            x = self._unravel_flattened_state(x_flat)
            new_x_flat, _ = ravel_pytree(self.phi(self.base_state, x))
            return (new_x_flat - x_flat) / self.scale_flat
        
        @jax.jit
        def _JF_v_jax(z, v):
            return jax.jvp(_F_jax, (z,), (v,))[1]

        self._F_jax = _F_jax
        self._JF_v_jax = _JF_v_jax
        self._cache = None # (z, F(z)) of the last evaluation 

    # ---- what GMRES solver calls (takes array from numpy instead of jax.Array) ----
    def F(self, z):
        z = np.asarray(z)
        if self._cache is not None and np.array_equal(self._cache[0], z):
            return self._cache[1]
        fz = np.asarray(self._F_jax(jnp.asarray(z)))
        self._cache = (z.copy(), fz)
        return fz


    def JF_v(self, z, v):
        if self.jvp_method == "autodiff":
            return np.asarray(self._JF_v_jax(jnp.asarray(z), jnp.asarray(v)))
        if self.jvp_method == "finitediff":
            v = np.asarray(v)
            v_norm = np.linalg.norm(v)
            # standard choice: eps ~ sqrt(machine eps) * (1 + |z|) / |v|
            eps = self.finitediff_eps * (1.0 + np.linalg.norm(z)) / v_norm
            fz = self.F(z)
            fz_eps = np.asarray(self._F_jax(jnp.asarray(z + eps * v)))
            return (fz_eps - fz) / eps
        raise ValueError(f"Unknown jvp_method {self.jvp_method!r}")
       
    def to_gmres_state(self, z) -> GMRESState:
        return self._unravel_flattened_state(jnp.asarray(z) * self.scale_flat)

    def to_veros_state(self, z):
        return set_veros_state_with_gmres_state(self.base_state, self.to_gmres_state(z))


    def solve_fixed_point(self, n_krylov=20, tolerance=1e-3, max_iteration=10, verbose:bool=True):
        return GMRES_solve(
            x_0 = self.z0_flat,
            n=n_krylov,
            F=self.F,
            JF_v=self.JF_v,
            tolerance=tolerance,
            max_iteration=max_iteration,
            verbose=verbose,
        )


