import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--simulation-differentiable", type=str, help="Differentiable simulation output folder.", required=True)
parser.add_argument("--simulation-original", type=str, help="Original simulation output folder.", required=True)
args = parser.parse_args()

print(args)

ds_diff = xr.open_mfdataset(f"{args.simulation_differentiable}/ocn*.nc")
ds_orig = xr.open_mfdataset(f"{args.simulation_original}/*.averages.nc")

xt = ds_orig.coords["xt"]
yt = ds_orig.coords["yt"]
zt = ds_orig.coords["zt"]

ds_diff = xr.merge([
    ds_diff["temp"],
    ds_diff["salt"],
    ds_diff["mask_T"],
]).rename({'time': "Time", 'depth': 'zt', 'lon': 'xt', 'lat': 'yt'}).transpose("Time", "zt", "yt", "xt").assign_coords(xt=xt, yt=yt, zt=zt)

ds_orig = xr.merge([
    ds_orig["temp"],
    ds_orig["salt"],
])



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
dzt = xr.open_mfdataset(f"{args.simulation_differentiable}/ocn*.nc")["dzt"]
if "time" in dzt.dims:
    dzt = dzt.isel(time=0)
dzt = dzt.rename({"depth": "zt"}).assign_coords(zt=zt).load()
volume_weights = (np.cos(np.deg2rad(yt)) * dzt).broadcast_like(mask_T.load())

data = {
    "diff" : ds_diff,
    "orig" : ds_orig,
}
varnames = ["temp", "salt"]
fig, ax = plt.subplots(len(varnames), 1, figsize=(8, 6), squeeze=False)

for name, ds in data.items():
    
    print("Ploting case: ", name)
    print(ds)
    for i, varname in enumerate(varnames):
        _ax = ax[i, 0]
        _da = ds[varname].where(mask_T==1).weighted(volume_weights).mean(dim=["xt", "yt", "zt"])
        _ax.plot(_da.to_numpy(), label=name)
        
        _ax.set_title(f"Variable name: {varname}") 
for _ax in ax.flatten():
    _ax.legend()




plt.show()


 

