import xarray as xr
import argparse
import numpy as np
from pathlib import Path

np.random.seed(2004)
parser = argparse.ArgumentParser()
parser.add_argument("--variable", required = True, choices = ["eto", "tasmax", "tasmin", "pr"])
parser.add_argument("--scenario", required = True, choices = ["historical", "ssp245", "arise"])
args = parser.parse_args()

var = args.variable
scenario = args.scenario

cesm_path = Path("/projectnb/pk-general/zxvv/cesm_regridded_halfdegree")
agmerra_path = Path("/projectnb/pk-general/zxvv/agmerra/agmerra_halfdegree")
output_path = Path("/projectnb/pk-general/zxvv/cesm_biascorrected_halfdegree")

if var == "eto":
    method = "additive"
    obs_var = "eto"
    obs_file = agmerra_path / "eto_agmerra_1980_2010_05.nc"
elif var == "tasmax":
    method = "additive"
    obs_var = "tmax"
    obs_file = agmerra_path / "tmax_05.nc"
elif var == "tasmin":
    method = "additive"
    obs_var = "tmin"
    obs_file = agmerra_path / "tmin_05.nc"
elif var == "pr":
    method = "multiplicative"
    obs_var = "prate"
    obs_file = agmerra_path / "prate_05.nc"

members = {
    "historical" : [1],
    "ssp245" : [6, 7, 8, 9, 10],
    "arise" : list(range(1, 11))
}

#Slice of years to correcct, and the years that their 30-year quantile windows can actually use 
correction_slices = {
    "historical" : [{
        "correct" : (1980, 2010), "window" : (1980, 2010)
    }],
    "ssp245" : [{
        "correct" : (2015, 2034), "window" : (2015, 2044)
    }, {
        "correct" : (2035, 2069), "window" : (2035, 2069)
    }],
    "arise" : [{
        "correct" : (2035, 2069), "window" : (2035, 2069)
    }]
}

TRACE = 0.05 #mm/day based on Cannon 2015
quantiles = np.linspace(0, 1, 100)

############
##FUNCTIONS
############

def load_model(scenario_name, member):
    file = cesm_path / scenario_name / f"ensemble{member}" / f"{var}_regridded_halfdegree.nc"
    data = xr.open_dataset(file)[var].load()
    if var in ["tasmax", "tasmin"]:
        data = data - 273.15 #K to C
    elif var == "pr":
        data = data * 86400 #kg m-2 s-1 to mm/day
    return data

def remove_trace(values):
    ##### REPLACE VALUES BELOW TRACE AMOUNT WITH A SMALL RANDOM VALUE (includes zeros)
    ##BASED ON CANNON et al. 2015, to correct wet-day frequency bias in models
    values = values.copy()
    is_dry = values < TRACE
    values[is_dry] = np.random.uniform(np.finfo(float).eps, TRACE, size = np.count_nonzero(is_dry))
    return values

def seasonal_quantiles(values, months):
    result = {}
    for mon in range(1, 13):
        previous_month = 12 if mon == 1 else mon - 1
        next_month = 1 if mon == 12 else mon + 1
        in_season = np.isin(months, [previous_month, mon, next_month])
        result[mon] = np.quantile(values[in_season], quantiles, axis = 0)
    return result

def window_maker(target_year, first_year, last_year):
    #30-year windows: For target year, return the 30-year window and clamp it to edges
    win_start = target_year - 15
    win_start = max(win_start, first_year)
    win_start = min(win_start, last_year - 29)
    return win_start, win_start + 29

#############################################
#CALCULATE REFERENCE DATA FROM 1980-2010
#############################################

print(f"Working on Bias Correction for {var} in {scenario} with method: {method}")

#Data in days, latitude, longitude
mod_h = load_model("historical", 1)
obs_h = xr.open_dataset(obs_file)[obs_var].sel(time=slice("1980", "2010"))
obs_h = obs_h.sel(latitude = mod_h["latitude"], longitude = mod_h["longitude"]).load()

land = mod_h.isel(time = 0).notnull().values & obs_h.isel(time = 0).notnull().values
n_landcells = np.count_nonzero(land)
print(f"There are {n_landcells} cells")

#Keep land values only, changes shape to (days, cells)
mod_h_values = mod_h.values[:, land]
obs_h_values = obs_h.values[:, land]
if var == "pr":
    mod_h_values = remove_trace(mod_h_values)
    obs_h_values = remove_trace(obs_h_values)

#######################
#HISTORICAL QUANTILES
#######################
mod_h_months = mod_h["time.month"].values
obs_h_months = obs_h["time.month"].values
mod_h_quantiles = seasonal_quantiles(mod_h_values, mod_h_months)
obs_h_quantiles = seasonal_quantiles(obs_h_values, obs_h_months)

print("DONE WITH OBS AND MOD QUANTILES ( REFERENCE)")

#####################################
#CORRECT MEMBERS IN SEPARATE STEPS
#####################################
for member in members[scenario]:
    mod_f = load_model(scenario, member)
    mod_f_years = mod_f["time.year"].values
    mod_f_months = mod_f["time.month"].values
    mod_f_values = mod_f.values[:, land]
    if var == "pr":
        mod_f_values = remove_trace(mod_f_values)

    corrected_vals = np.full_like(mod_f_values, np.nan)
    for period in correction_slices[scenario]:
        first_target, last_target = period["correct"]
        first_year, last_year = period["window"]
        previous_window = None

        for target_year in range(first_target, last_target + 1):
            win_start, win_end = window_maker(target_year, first_year, last_year)
            if (win_start, win_end) != previous_window:
                days_in_window = (mod_f_years >= win_start) & (mod_f_years <= win_end)
                window_values = mod_f_values[days_in_window, :]
                window_months = mod_f_months[days_in_window]
                mod_f_quantiles = seasonal_quantiles(window_values, window_months)
                previous_window = (win_start, win_end)

            for mon in range(1, 13):
                days_in_month = (mod_f_years == target_year) & (mod_f_months == mon)
                month_values = mod_f_values[days_in_month, :]
                month_corrected = np.full_like(month_values, np.nan)

                for cell in range(n_landcells):
                    future_values = month_values[:, cell]
                    future_quantiles = mod_f_quantiles[mon][:, cell]
                    historical_quantiles = mod_h_quantiles[mon][:, cell]
                    observed_quantiles = obs_h_quantiles[mon][:, cell]

                    fut_prob = np.interp(future_values, future_quantiles, quantiles)
                    obs_at_prob = np.interp(fut_prob, quantiles, observed_quantiles)
                    hist_at_prob = np.interp(fut_prob, quantiles, historical_quantiles)

                    if method == "additive":
                        delta = future_values - hist_at_prob
                        month_corrected[:, cell] = obs_at_prob + delta 

                    else:
                        delta = future_values / hist_at_prob

                        #Implemented in Cannon R code 
                        values_too_large = (delta > 2) & (hist_at_prob < 0.5)
                        delta[values_too_large] = 2
                        month_corrected[:, cell] = obs_at_prob * delta

                corrected_vals[days_in_month, :] = month_corrected

    if var == "pr":
        corrected_vals[corrected_vals < TRACE] = 0 #Trace amounts back to dry days
    elif var == "eto":
        corrected_vals[corrected_vals < 0] = 0 #No negative ETo values 

    corrected_map = np.full(mod_f.shape, np.nan, dtype = "float32")
    corrected_map[:, land] = corrected_vals

    output = xr.DataArray(corrected_map, coords = mod_f.coords, dims = mod_f.dims, name = var)
    if var in ["tasmax", "tasmin"]:
        output.attrs["units"] = "C"
    else:
        output.attrs["units"] = "mm/day"

    output_folder = output_path / scenario/ f"ensemble{member}"
    output_folder.mkdir(parents=True, exist_ok=True)
    output.to_netcdf(output_folder / f"{var}_qdm_halfdegree.nc")

    empty_values = np.count_nonzero(np.isnan(corrected_vals))
    print(f"{scenario} member {member} {var}: {len(corrected_vals)} days, {n_landcells} cells, {empty_values} empty, "
          f"mean {mod_f_values.mean():.2f} before and {corrected_vals.mean():.2f} after, "
          f"range {corrected_vals.min():.2f} to {corrected_vals.max():.2f}")

print("ALL DONE")
