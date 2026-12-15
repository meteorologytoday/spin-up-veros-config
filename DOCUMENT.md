# 2026-12-15
Start to code GMRES algorithm.
Run a 1000-year run.

# 2026-12-14
Setup `run/test01_confirm_two_runs_are_the_same.sh` to compare jittable and original runs as sanity checks for two repos. I also created a plotting code that compares three-dimensional global mean temperature and salinity between two runs. Just run
```
./runs/test01_confirm_two_runs_are_the_same/quick_test_plot.sh
``` 

Currently, two runs have the same initial conditions, but not the surface fluxes. So, next step is to make sure the surface flux in differentiable case is the same as the original case.

# 2026-12-10

Tonight I make sure original and differentiable both run. I notice that the initial conditions are both loaded in `restart_name` and the function `set_initial_conditions`. This might be small but worth checking what exactly is being loaded as initial condition.

Next, I need to compare if original run and differentiable run produce identical result -- this is probably tricky because GPU is by default non-deterministic. Perhaps I can plot the distance between states, and to see if they converge or stay close to each other.
