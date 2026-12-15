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

from omegaconf import DictConfig, OmegaConf
import hydra

# Check available devices
print(f"Available devices: {jax.devices()}")
print(f"Number of devices: {len(jax.devices())}")
print(f"jem library is located at: {jem.__file__}")

@hydra.main(config_path=".", config_name="config", version_base="1.3")
def my_app(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
 
    # Configurations
    start_datetime = jdt.to_datetime("2000-01-01")
    # Must be a whole multiple of Veros' dt_tracer (86400 s in global_4deg_no_cycle.py).
    coupling_timestep = jdt.to_timedelta(86400, "second")

    output_dir = Path(cfg["output_root"])
    output_dir.mkdir(exist_ok=True, parents=True)
    OmegaConf.save(config=cfg, f=output_dir / "saved_config.yaml", resolve=True)   

    # Configurations
    start_datetime = jdt.to_datetime("2000-01-01")
    # Must be a whole multiple of Veros' dt_tracer (86400 s in global_4deg_no_cycle.py).
    coupling_timestep = jdt.to_timedelta(86400, "second")
    
    
    restart_name = cfg["h5_restart_file"]
    if restart_name != "":
        print("Restart file name: ", restart_name)
    else:
        print("Restart file name is empty")

    # Build the coupled JCM + Veros + fake-land system. Packaged as a function
    # in `model_setup.py` so that other scripts (e.g. a jax.grad sensitivity
    # experiment) can build exactly the same model.
    model = build_model(
        start_datetime=start_datetime,
        coupling_timestep=coupling_timestep,
        restart_name=restart_name,
        debug_mode=cfg["debug_mode"],
    )
    
    if config["algorithm"]["name"] == "NewtonKrylov":
        
        # GMRES 
        # Step 1: First vector. Take the residual r₀ = −F(x) and normalize it: v₁ = r₀ / ‖r₀‖. That's the first v you multiply by J.
        # Step 2: Next vector. Compute w = J·v₁ with the finite difference, w ≈ [F(x + εv₁) − F(x)] / ε. This is where differentiability comes in.
        # Step 3:  
        
    print(f"Model info: {model!r}")


if __name__ == "__main__":
    my_app()


"""

# The run's options, for the diagnostics (e.g. diagnostics/mld.py reads the
# equation of state from it); rewritten at every (re)start.
(output_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

# Run Coupled Model
#
# `jem.run_chunked` owns the loop: it integrates one simulation interval
# ("chunk") at a time, writes `<component>-<first coupled step>.nc` for each,
# runs JCM's blow-up diagnostics on the chunk, and keeps a single restart
# directory at `output_dir / "checkpoint"`, rewritten at each checkpoint
# interval. Re-running this same command resumes from that checkpoint. A
# chunk that fails the health check is still written (for debugging) but not
# checkpointed, and the run stops there.

start_time = time.perf_counter()
result = jem.run_chunked(
    model,
    total_time=f"{args.total_simulation_days:d} days",
    chunk=f"{args.simulation_interval_days:d} days",
    output_dir=output_dir,
    output_averages=not args.do_not_average_time,
    checkpoint_interval=f"{args.checkpoint_interval * args.simulation_interval_days:d} days",
)
end_time = time.perf_counter()

print(f"This run takes {end_time - start_time:.2f} seconds")

if not result.completed:
    print(f"Error: the health check stopped the run at coupled step {result.steps_completed:d}.")
    print(f"Last report: {result.reports[-1] if result.reports else '(none)'}")
    print("Exit program.")
    sys.exit(1)
"""

print(f"Program ends.")
