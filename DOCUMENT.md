# 2027-01-01

- Finish a version of `gmres_veros.py`. Claude found that there are variables veros does not recompute when step function is called. This causes extra work to set the veros state correctly. See `notes/gmres_reset_diagnosed_variables.md`. 
- Coded `main_GMRES.py` and `run_veros_GMRES.sh` to do a very naive GMRES search for an equilibrium state. I think the hybrid method can be a way to go: each iteration is a forward run of N years, followed by a GMRES search. This way, I can navigate the region of non-smooth hyperplanes where GMRES performs poorly.

# 2026-12-31

- Code `gmres_veros.py`. It has functions t convert between veros state and GMRES state.

It turns out there are 7 variables: T, S, U, V, Psi, TKE, EKE. I think it would be interesting to test if we can use less variables to find the equilibrium. For example, TKE is probably a fast process, such that we can ignore it because it is largely dependent on other variables.

# 2026-12-17

- Code up Arnoli iteration in `GMRES.py`. Still need to compute Hessenberg matrix to be complete.


# 2026-12-16

- `plot_output.py` now plots mean T S and the distances between differentiable and original runs. I also put a [resulting plot](./runs/test01_confirm_two_runs_are_the_same/test01_results.png) in the same folder to show my current differentiable and original runs are essentially the same.
- I studied Generalized Minimal Resedual Method [GMRES](https://en.wikipedia.org/wiki/Generalized_minimal_residual_method). The essense of it is to use vectors spanned by Krylov space generated with `r = Jx - b`, to minimize residual. The nesting property of Krylov space ($ K_{k} \in K_{k+1} $) gurantees that the residue can only be the same or better when using more Krylov generated vectors.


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
