import xarray as xr
import numpy as np

import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--simulation-differentiable", type=str, help="Differentiable simulation output folder.", required=True)
parser.add_argument("--simulation-original", type=str, help="Original simulation output folder.", required=True)
parser.add_argument("--output", type=str, default=None, help="Save the figure to this file instead of showing it.")
args = parser.parse_args()

print(args)

if args.output is not None:
    import matplotlib as mplt
    mplt.use("Agg")
import matplotlib.pyplot as plt

ds_diff = xr.open_mfdataset(f"{args.simulation_differentiable}/ocn*.nc", use_cftime=True)
ds_orig = xr.open_mfdataset(f"{args.simulation_original}/*.averages.nc", decode_times=False, decode_timedelta=False)

xt = ds_orig.coords["xt"]
yt = ds_orig.coords["yt"]
zt = ds_orig.coords["zt"]

ds_diff = xr.merge([
    ds_diff["temp"],
    ds_diff["salt"],
    ds_diff["mask_T"],
]).rename({'time': "Time", 'depth': 'zt', 'lon': 'xt', 'lat': 'yt'}).transpose("Time", "zt", "yt", "xt").assign_coords(xt=xt, yt=yt, zt=zt)
ds_diff = ds_diff.assign_coords(Time=np.arange(ds_diff.sizes["Time"]))

ds_orig = xr.merge([
    ds_orig["temp"],
    ds_orig["salt"],
]).assign_coords(Time=np.arange(ds_orig.sizes["Time"]))



mask_T = ds_diff["mask_T"].isel(Time=0)
masks = {
    "mask_T_diff" : np.array(mask_T.to_numpy() == 1).astype(int),
    "mask_T_orig" : np.array(np.isfinite(ds_orig["temp"].isel(Time=0).to_numpy())).astype(int),
}

print("Are masks exactly the same? ", np.all(masks["mask_T_orig"] == masks["mask_T_diff"]))
for name, mask in masks.items():
    print(f"Mask name: {name:s}:")
    print("Ocean points: ", np.sum(mask) , " / ", mask.size)

# Volume weights: the grid is a uniform 4x4 degree lon-lat grid, so a cell's
# horizontal area is proportional to cos(lat); its thickness is dzt
# (only in the differentiable output, indexed by depth -> zt).
dzt = xr.open_mfdataset(f"{args.simulation_differentiable}/ocn*.nc", use_cftime=True)["dzt"]
if "time" in dzt.dims:
    dzt = dzt.isel(time=0)
dzt = dzt.rename({"depth": "zt"}).assign_coords(zt=zt).load()
volume_weights = (np.cos(np.deg2rad(yt)) * dzt).broadcast_like(mask_T.load())

data = {
    "diff" : ds_diff,
    "orig" : ds_orig,
}
varnames = ["temp", "salt"]

processed_data = { 
    varname : {
        "mean" : {},
        "dist" : {},
    } for varname in varnames
}

print("Computing distance between fields")
for i, varname in enumerate(varnames):
    print(f"Variable being processed: {varname}")
    _da_norm2 = (((data["diff"][varname] - data["orig"][varname])**2).where(mask_T==1).mean(dim=["xt", "yt", "zt"]))**(0.5)
    _da_norm_inf = (np.abs(data["diff"][varname] - data["orig"][varname]).where(mask_T==1)).max(dim=["xt", "yt", "zt"])
    processed_data[varname]["dist"]["norm2"] = _da_norm2.to_numpy()
    processed_data[varname]["dist"]["norm_inf"] = _da_norm_inf.to_numpy()

print("Computing mean data timeseries")
for name, ds in data.items():
    print(f"Processing data Plotting the mean field of the case: {name}")
    print(ds)
    for i, varname in enumerate(varnames):
        _da = ds[varname].where(mask_T==1).weighted(volume_weights).mean(dim=["xt", "yt", "zt"])
        processed_data[varname]["mean"][name] = _da.to_numpy()


del data


fig, ax = plt.subplots(len(varnames), 2, figsize=(8, 6), squeeze=False)
fig.suptitle("Verify the difference between two runs")

for name in ["diff", "orig"]:
    for i, varname in enumerate(varnames):
        _ax = ax[i, 0]
        _ax.plot(processed_data[varname]["mean"][name], label=name)
        _ax.set_title(f"Variable name: {varname}")
 
for i, varname in enumerate(varnames):
    print("Plotting the distance norm2 of two runs")
    _ax = ax[i, 1]
    _ax.plot(processed_data[varname]["dist"]["norm2"],    label="$ \\left| \\cdot \\right|_2 $")
    _ax.plot(processed_data[varname]["dist"]["norm_inf"], label="$ \\left| \\cdot \\right|_{\\infty} $")
    _ax.set_yscale("log")
    _ax.set_title(f"Distances: {varname}")

"""
for i, varname in enumerate(varnames):
    print("Plotting the distance norm_inf of two runs")
    _ax = ax[i, 2]
    _ax.plot(processed_data[varname]["dist"]["norm_inf"], label="$ \\left| \\cdot \\right|_{\\infty} $")
    _ax.set_yscale("log")
    _ax.set_title(f"Distances of Variable name: {varname}")
"""

for _ax in ax.flatten():
    _ax.legend()

if args.output:
    plt.tight_layout()
    plt.savefig(args.output, dpi=200)
else:
    plt.show()


 

