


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
