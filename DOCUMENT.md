# 2026-12-10

Tonight I make sure original and differentiable both run. I notice that the initial conditions are both loaded in `restart_name` and the function `set_initial_conditions`. This might be small but worth checking what exactly is being loaded as initial condition.

Next, I need to compare if original run and differentiable run produce identical result -- this is probably tricky because GPU is by default non-deterministic. Perhaps I can plot the distance between states, and to see if they converge or stay close to each other.
