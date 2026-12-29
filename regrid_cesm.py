import xarray as xr 
import argparse
from pathlib import Path
import xarray as xr
import geopandas as gpd
import xesmf as xe
import regionmask

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", required = True, choices = ["historical", "ssp245", "arise"])
scenario = parser.parse_args().scenario

input_base = Path("/projectnb/pk-general/shared/shared_data/cesm2_waccm_daily")
output_base = Path("/projectnb/pk-general/zxvv/cesm_regridded_halfdegree")
reference = "/projectnb/pk-general/zxvv/agmerra/agmerra_halfdegree/prate_05.nc"
states_file = "/projectnb/pk-general/zxvv/boundaries/cb_2025_us_state_500k.zip"

scenarios = {
    "historical" : {
        "base" : "historical_raw", "members" : [1], "years" : (1980, 2010)
    },
    "ssp245" : {
        "base" : "ssp245_raw", "members" : [6, 7, 8, 9, 10], "years" : (2015, 2069)
    },
    "arise" : {
        "base" : "arise_raw", "members" : list(range(1, 11)), "years" : (2035, 2069)
    }
}

vars = {
    "TREFHTMX" : "tasmax",
    "TREFHTMN" : "tasmin",
    "PRECT" : "pr",
    "FSDS" : "rsds",
    "RHREFHT" : "hurs",
    "U10" : "sfcWind"
}

input_dir = input_base / scenarios[scenario]["base"]
first_year, last_year = scenarios[scenario]["years"]
expected_days = (last_year - first_year + 1) * 365

states = gpd.read_file(states_file)
conus = states[~states["STUSPS"].isin(["AK", "HI", "PR", "GU", "VI", "AS", "MP"])]
west, south, east, north = conus.total_bounds

agmerra = xr.open_dataset(reference).rename({
    "latitude" : "lat",
    "longitude" : "lon"
})

conus_grid = agmerra[["lat", "lon"]].sel(lat = slice(north, south), lon = slice(west, east))
within_conus = regionmask.mask_geopandas(conus, conus_grid["lon"], conus_grid["lat"]).notnull()
print(f"CONUS: {len(conus)} states, {int(within_conus.sum())} halfdegree cell")

cesm_file = next(input_dir.rglob("*.nc"))
cesm_grid = xr.open_dataset(cesm_file)[["lat", "lon"]]
regridder = xe.Regridder(cesm_grid, conus_grid, "conservative")

for member in scenarios[scenario]["members"]:
    output_folder = output_base / scenario / f"ensemble{member}"
    output_folder.mkdir(parents = True, exist_ok = True)

    for cesm_name, new_name in vars.items():
        output_file = output_folder / f"{new_name}_regridded_halfdegree.nc"
        if output_file.exists():
            continue

        regridded_files = []
        for file in sorted(input_dir.rglob(f"*.{member:03d}.cam.h1.{cesm_name}.*.nc")):
            ds = xr.open_dataset(file)
            daystart = ds["time_bnds"][:, 0].values
            dayend = ds["time_bnds"][:, 1].values
            data = ds[cesm_name].assign_coords(time = daystart)
            data = data[dayend > daystart]

            regridded_files.append(regridder(data, keep_attrs = True))
        data = xr.concat(regridded_files, dim = "time").sortby("time").drop_duplicates("time")
        data = data.sel(time = slice(str(first_year), str(last_year)))
        if cesm_name == "PRECT":
            data = data * 1000
            data.attrs["units"] = "kg m-2 s-1"
        if cesm_name == "RHREFHT":
            data.attrs["units"] = "%"
        empty_vals = int(data.isnull().sum())
        data = data.where(within_conus).astype("float32")
        print(f"{scenario} member {member} {new_name}: {data.sizes['time']} of")
        print(f"{expected_days} days, {empty_vals} empty, {float(data.min()):.4g} to {float(data.max()):.4g} {data.units}")

        all_days = xr.date_range(f"{first_year}-01-01", f"{last_year}-12-31", calendar = "noleap", use_cftime = True)
        data = data.reindex(time = all_days, method = "ffill")
        data = data.rename({"lat" : "latitude", "lon" : "longitude"}).rename(new_name)
        temp_file = output_file.with_suffix(".tmp")
        data.to_netcdf(temp_file, encoding = {new_name : {"zlib" : True, "complevel" : 2}})
        temp_file.rename(output_file)

print("All done")