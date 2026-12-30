import xarray as xr 
from pathlib import Path
import pandas as pd
import geopandas as gpd
import regionmask
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import numpy as np

base_path = Path("/projectnb/pk-general/zxvv")
raw_path = base_path / "cesm_regridded_halfdegree"
corrected_path = base_path / "cesm_biascorrected_halfdegree"
agmerra_path = base_path / "agmerra/agmerra_halfdegree"
states_file = base_path / "boundaries/cb_2025_us_state_500k.zip"
figure_path = base_path / "qdm_validation"
figure_path.mkdir(exist_ok = True)

members = {
    "historical" : [1],
    "ssp245" : [6, 7, 8, 9, 10],
    "arise" : list(range(1, 11))
}

variables = {
    "tasmax" : {
        "file" : "tmax_05.nc", "obs_var" : "tmax", "units" : "degrees C"
    },
    "tasmin" : {
        "file" : "tmin_05.nc", "obs_var" : "tmin", "units" : "degrees C"
    },
    "pr" : {
        "file" : "prate_05.nc", "obs_var" : "prate", "units" : "mm/day"
    },
    "eto" : {
        "file" : "eto_agmerra_1980_2010_05.nc", "obs_var" : "eto", "units" : "mm/day"
    }
}

HISTORICAL = slice("1980", "2010")
FUTURE = slice("2050", "2069")
corn_belt_states = ["IA", "IL", "NE", "MN", "IN", "KS", "SD", "OH", "MO", "WI"]
wet_day = 1

######################################
# Grab cells for time-series check
######################################
cells = {
    "Iowa" : (42.25, -93.25),
    "Illinois" : (40.25, -89.25),
    "Kansas" : (38.25, -100.75)
}

colors = {"AgMERRA" : "black", "raw" : "tab:orange", "corrected" : "tab:blue",
          "historical" : "gray", "ssp245" : "tab:orange", "arise" : "tab:blue"}
plt.rcParams.update({
    "axes.spines.top" : False,
    "axes.spines.right" : False,
    "font.size" : 9
})

#####################################
# FUNCS
#####################################

def load(kind, scenario, member, var):
    if kind == "corrected":
        return xr.open_dataset(corrected_path / scenario / f"ensemble{member}" / f"{var}_qdm_halfdegree.nc")[var]
    data = xr.open_dataset(raw_path / scenario / f"ensemble{member}" / f"{var}_regridded_halfdegree.nc")
    if var in ["tasmax", "tasmin"]:
        data = data - 273.15
    elif var == "pr":
        data = data * 86400
    return data 

#### GET BOUNDS FROM STATES
grid = load("corrected", "historical", 1, "tasmax")
states = gpd.read_file(states_file)
corn_belt = states[states["STUSPS"].isin(corn_belt_states)]
in_corn_belt = regionmask.mask_geopandas(corn_belt, grid["longitude"], grid["latitude"]).notnull()
west, south, east, north = corn_belt.total_bounds
print(f"CORN BELT: {len(corn_belt)} states, {int(in_corn_belt.sum())} cells")

def corn_belt_only(data):
    data = data.sel(latitude = slice(north, south), longitude = slice(west, east)).load()
    return data.where(in_corn_belt)

def growing_season(data):
    return data.sel(time = data["time.month"].isin([5, 6, 7, 8, 9]))

def pool(data):
    values = data.values.ravel()
    return values[~np.isnan(values)]

def yearly_series(data):
    if "latitude" in data.dims:
        data = data.mean(["latitude", "longitude"])
    return growing_season(data).groupby("time.year").mean()

########################################
# CALCULATE METRICS
########################################

summary_stats = []
distributions = {}
changes = {}
bias_maps = {}
effect_maps = {}
series = {}
cell_series = {}
for var, info in variables.items():
    print(f"Working on {var}")
    grid = load("corrected", "historical", 1, var)
    has_data = grid.isel(time = 0, drop = True).notnull()
    observed = xr.open_dataset(agmerra_path / info["file"])[info["obs_var"]].sel(time = historical)
    observed = observed.sel(latitude = grid["latitude"], longitude = grid["longitude"]).load().where(has_data)
    observed_map = growing_season(observed).mean("time")

    #Load corn belt days
    corn_belt_days = {}
    future_maps = {}
    for kind in ["raw", "corrected"]:
        historical = load(kind, "historical", 1, var).sel(time = HISTORICAL).load().where(has_data)
        bias_maps[(var, kind)] = growing_season(historical).mean("time") - observed_map
        corn_belt_days[(kind, "historical")] = [corn_belt_only(historical)]

        for scenario in ["ssp245", "arise"]:
            corn_belt_days[(kind, scenario)] = []
            maps = []
            for member in members[scenario]:
                data = load(kind, scenario, member, var)
                corn_belt_days[(kind, scenario)].append(corn_belt_only(data).where(has_data))
                maps.append(growing_season(data.sel(time = FUTURE)).mean("time").load().where(has_data))

            future_maps[scenario] = sum(maps) / len(maps)

        effect_maps[(var, kind)] = future_maps["arise"] - future_maps["ssp245"]
        