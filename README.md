# Description

This repo aims to spin up the ocean model efficiently using differentiable methods. The outcome will be submitted to the [Ocean Model Spin Up Competition](https://past2future.org/2026/09/11/ocean-model-spin-up-competition/) by 2027 March 1st.

# Install Two Veros

```
git clone https://github.com/climate-analytics-lab/jax-esm.git
git clone https://github.com/meteorologytoday/veros-jittable.git
git clone https://github.com/team-ocean/veros.git
git clone https://github.com/meteorologytoday/spin-up-veros-config.git

pushd jax-esm
pip install -e "."
popd
```


# Test runs

Run 1000-years to ensure two runs are the same.
```
bash runs/test01_confirm_two_runs_are_the_same/run.sh 
```

# Plan

1. [x] (Dec 10) Upgrade JAX-ESM
2. [x] (Dec 15) Check if jem run is identical to the original runs using jittable veros.
3. [x] (Dec 26) Code up GMRES (by Dec 25)
4. [ ] (      ) Setup algorithm to find solution (by Jan 4)
   - [x] (Jan  1) Naive version: a spinup, then GMRES search
   - [ ] (      ) Report the trajectory of the search process
5. [ ] (      ) Create some idealize problems to solve for equilibrium, including polar-capped earth and one-ridge (by Jan 11)
6. [ ] (      ) Test different strategies for convergence (by 2027 Jan 31)

Also, consider evaluating `J(x)·v ≈ [F(x + εv) − F(x)] / ε` to assess the benefit of differentiable model in such method.

7. Small but important
   - [ ] Check the validity of GMRES with tests. Do not rely fully on Claude, check it manually.



# Miscellaneous
- Routine record of progress: [DOCUMENT.md](./DOCUMENT.md)
- Papers
  1. [Merlis, Timothy M., and Samar Khatiwala. 2008. “Fast Dynamical Spin-up of Ocean General Circulation Models Using Newton–Krylov Methods.” Ocean Modelling 21 (3–4): 97–105.](https://doi.org/10.1016/j.ocemod.2007.12.001)
