
from global_4deg_no_cycle import GlobalFourDegreeSetup as setup

import jax
import argparse
import json
import time
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--total-simulation-days", type=int, help="Total time of simulation in days", default=10)
parser.add_argument("--simulation-output-root", type=str, help="Simulation output root folder", default="output")
parser.add_argument("--simulation-name", type=str, help="Simulation name for output", default="default")
parser.add_argument("--checkpoint-interval-in-days", type=int, help="Save a checkpoint every this many simulation days.", default=360)
parser.add_argument("--h5-restart-file", type=str, help="The restart file of veros", default="")
parser.add_argument("--forcing-file1", type=str, default="",
                    help="Main forcing file (bathymetry, initial T/S, wind, q_net, sst). Empty: the setup's default.")
parser.add_argument("--forcing-file2", type=str, default="",
                    help="qnec file (Q3 only). Empty: the setup's default.")
args = parser.parse_args()

print(f"Available devices: {jax.devices()}")
print(f"Number of devices: {len(jax.devices())}")

# Configurations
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

identifier = args.simulation_name
run_len = args.total_simulation_days * 86400 # seconds
snap_out_freq = args.checkpoint_interval_in_days * 86400
restart_name = args.h5_restart_file
model = setup(
    str(output_dir / identifier),
    run_len,
    restart_name,
    forcing_file1=args.forcing_file1,
    forcing_file2=args.forcing_file2,
    snap_out_freq=snap_out_freq,
    restart_mode=(len(restart_name) > 0),
)
model.setup()

start_time = time.perf_counter()
model.run()
end_time = time.perf_counter()
print(f"This run takes {end_time - start_time:.2f} seconds")


print(f"Program ends.")
