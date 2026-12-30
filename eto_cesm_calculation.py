import argparse 
from pathlib import Path
import numpy as np
import xarray as xr

#GRID IS 0.5 DEGREE OVER CONUS

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", required = True, choices = ["historical", "ssp245", "arise"])
scenario = parser.parse_args().scenario
input_base = Path("/projectnb/pk-general/zxvv/cesm_regridded_halfdegree")
elevation_file = Path("/projectnb/pk-general/zxvv/agmerra/GLDASp5_elevation_05d_regridded.nc4")

members = {
    "historical" : [1],
    "ssp245" : [6, 7, 8, 9, 10],
    "arise" : list(range(1, 11))
}

elevation = xr.open_dataset(elevation_file)["GLDAS_elevation"].reset_coords(drop = True)

for member in members[scenario]:
    folder = input_base / scenario / f"ensemble{member}"
    climate = {}
    for name in ["tasmax", "tasmin", "rsds", "hurs", "sfcWind"]:
        file = folder / f"{name}_regridded_halfdegree.nc"
        climate[name] = xr.open_dataset(file, chunks = {"time" : 365})[name]

    ####################
    #Unit conversions: 
    ####################
    '''
    tasmax, tasmin = K (fix)
    hurs = % (if it goes over 100, fix it)
    rsds = W m-2 (fix)
    wind = m s-1 (fine)
    '''

    tasmax = climate["tasmax"] - 273.15
    tasmin = climate["tasmin"] - 273.15
    tas = (tasmax + tasmin) / 2
    rsds = climate["rsds"] * 0.0864
    hurs = climate["hurs"].clip(max = 100)
    
    #ELEVATION IS GLOBAL, so we want only the same cells that are in the CESM files
    elevation = elevation.sel(latitude = tasmax["latitude"], longitude = tasmax["longitude"])
    
    '''CALCULATIONS:'''
    ####################
    #Wind Speed: (calculated from Pythagorean theorem w/ uas and vas) from 10m to 2m
    ####################
    wind_speed_10 = climate["sfcWind"]
    wind_speed_2 = wind_speed_10 * (4.87 / np.log(67.8 * 10 - 5.42))


    ####################
    #Saturation and Actual Vapor Pressure (es, ea):
    ####################
    #Saturation vapor pressure e°(T)
    #Tmax:
    e_tasmax = 0.6108 * np.exp((17.27 * tasmax) / (tasmax + 237.3))

    #Tmin:
    e_tasmin = 0.6108 * np.exp((17.27 * tasmin) / (tasmin + 237.3))

    #Saturation vapor pressure (es)
    es = (e_tasmax + e_tasmin)/2

    #Actual vapor pressure
    #No RHmax,  or RHin, so use: ea = es * RHmean/100
    ea = es * (hurs / 100)

    #Vapor pressure deficit (es - ea):
    vapor_press_def = es-ea

    print("Vapor pressure calculated")

    ####################
    #Radiation (Rn):
    ####################

    #Net shortwave radiation at the crop surface (rns): 
    rns = 0.77 * rsds

    #Net longwave radiation at the crop surface (rnl):
    #δT_kelvin_max:
    deltaT_max = 4.903e-9 * (tasmax + 273.15)**4

    #δT_kelvin_min:
    deltaT_min = 4.903e-9 * (tasmin + 273.15)**4

    #clear-sky radiation (Rso) - needs elev:
    day_of_year = rsds["time"].dt.dayofyear
    phi = np.radians(rsds["latitude"])
    dr = 1 + 0.033 * np.cos(2*np.pi*day_of_year/365)
    solar_declination = 0.409 * np.sin(2*np.pi*day_of_year/365 - 1.39)
    omega = np.arccos(-np.tan(phi) * np.tan(solar_declination))
    
    Ra = ((24*60) / np.pi) * 0.0820 * dr * (omega * np.sin(phi) * np.sin(solar_declination) + np.cos(phi) * np.cos(solar_declination) * np.sin(omega))
    Rso = (0.75 + 2e-5 * elevation) * Ra

    rnl = ((deltaT_max + deltaT_min) / 2) *(0.34 - 0.14 * np.sqrt(ea)) * ((1.35 * (rsds)/Rso) - 0.35)
    
    rn = rns - rnl

    print("Radiation calculated")

    ####################
    #Pressure (P)
    ####################
    pressure = 101.3 * ((293 - 0.0065 * elevation) / 293)**5.26

    print("Pressure calculated")

    ####################
    #Psychrometric constant (γ):
    ####################
    gamma = (1.013e-3 * pressure) / (0.622 * 2.45)
    print("Gamma calculated")

    ####################
    #Delta calculation (δ):
    ####################  
    delta = 4098 * (0.6108 * np.exp((17.27 * tas) / (tas + 237.3))) / (tas + 237.3)**2
    print("Delta calculated")

    ####################
    #ETo calculation:
    ####################
    eto = (0.408 * delta * rn + gamma * (900/(tas + 273)) * wind_speed_2 * vapor_press_def)\
      / (delta + (gamma * (1 + 0.34 * wind_speed_2)))
    print("ETo calculated")
    eto = eto.rename("eto").astype("float32").compute()
    eto.attrs["units"] = "mm/day"
    eto.to_netcdf(folder / "eto_regridded_halfdegree.nc")

    print(f"{scenario} member {member}: {eto.sizes['time']} days, "
          f"{int(eto[0].notnull().sum())} cells, "
          f"{float(eto.min()):.2f} to {float(eto.max()):.2f} mm/day")

print("FINISHED")