"""

Problem
-------

    x      = x(temp, salt, u, v, psi, tke, eke)
    Phi(x) = integrate Veros for N steps starting from x
    F(x)   = Phi(x) - x  (the target function)

"""
import jax
import jax.numpy as jnp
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

def make_phi(setup, n_steps: int, first_step_euler_forward: bool = False):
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


