# Couple JCM and Veros using JAX-ESM (JEM).
import time
import json
import sys
from pathlib import Path

import jax
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)  # only cache if compile took >1s

#jax.config.update("jax_enable_x64", False) 
import jax_datetime as jdt
import jem

from model_setup import build_model
import gmres_veros


import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--simulation-output-root", type=str, help="Simulation output root folder", default="output")
parser.add_argument("--simulation-interval-days", type=int, help="Simulation interval in days", default=30)
parser.add_argument("--spinup-days", type=int, help="Spinup days before solving with GMRES", default=360)
parser.add_argument("--simulation-name", type=str, help="Simulation name for output", default="default")
parser.add_argument("--debug-mode", action="store_true", help="Turn on debug mode. Detect NaN and enter breakpoint.")
parser.add_argument("--h5-restart-file", type=str, help="The restart file of veros", default="")
parser.add_argument("--forcing-file1", type=str, default="",
                    help="Main forcing file (bathymetry, initial T/S, wind, q_net, sst). Empty: the setup's default.")
parser.add_argument("--forcing-file2", type=str, default="",
                    help="qnec file (Q3 only). Empty: the setup's default.")
args = parser.parse_args()

print(f"jem library is located at: {jem.__file__}")

# Check available devices
print(f"Available devices: {jax.devices()}")
print(f"Number of devices: {len(jax.devices())}")

# Configurations
start_datetime = jdt.to_datetime("2000-01-01")

# Must be a whole multiple of Veros' dt_tracer (86400 s in global_4deg_no_cycle.py).
coupling_timestep = jdt.to_timedelta(86400, "second")
number_of_steps = int(jdt.to_timedelta(args.simulation_interval_days, "day") / coupling_timestep)
spinup_number_of_steps = int(jdt.to_timedelta(args.spinup_days, "day") / coupling_timestep)

print(f"Number of steps (GMRES phi function): {number_of_steps:d}")
print(f"Number of steps (spinup): {spinup_number_of_steps:d}")


output_dir = (Path(args.simulation_output_root) / args.simulation_name).resolve()
output_dir.mkdir(exist_ok=True, parents=True)
# The run's options, for the diagnostics (e.g. diagnostics/mld.py reads the
# equation of state from it); rewritten at every (re)start.
(output_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

restart_name = args.h5_restart_file
if restart_name != "":
    print("Restart file name: ", restart_name)
else:
    print("Restart file name is empty")

# Build Veros in JEM framework. Packaged as a function
# in `model_setup.py` so that other scripts (e.g. a jax.grad sensitivity
# experiment) can build exactly the same model.
model = build_model(
    start_datetime=start_datetime,
    coupling_timestep=coupling_timestep,
    restart_name=restart_name,
    forcing_file1=args.forcing_file1,
    forcing_file2=args.forcing_file2,
    debug_mode=args.debug_mode,
)


init_carry = model.initialize()

print(f"Model info: {model!r}")

ocn_model = model.components["ocn"].model

start_time = time.perf_counter()
spinup_carry, hist = model.generate_trajectory_function(
    iterations = spinup_number_of_steps,
    accumulate = None,
)(init_carry)
end_time = time.perf_counter()
print(f"Spinup run takes {end_time - start_time:.2f} seconds.")


problem = gmres_veros.FixedPointProblem(ocn_model, base_state=spinup_carry.components["ocn"]["state"], n_steps=number_of_steps)

print("Now going to GMRES steps")
start_time = time.perf_counter()
result = problem.solve_fixed_point(n_krylov=5, tolerance=1e-3, max_iteration=100)
gmres_final = problem.to_veros_state(result.x)
end_time = time.perf_counter()
print(f"GMRES algorithm takes {end_time - start_time:.2f} seconds.")




print(f"Program ends.")
