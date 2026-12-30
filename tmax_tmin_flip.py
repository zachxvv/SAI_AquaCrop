import numpy as np 
import xarray as xr
from pathlib import Path

base = Path("/projectnb/pk-general/zxvv/cesm_biascorrected_halfdagree")

for folder in sorted(base.glob("*/ensemble*")):
    tasmax_file = folder / "tasmax_qdm_halfdegree.nc"
    tasmin_file = folder / "tasmin_qdm_halfdegree.nc"
    with xr.open_dataset(tasmax_file) as ds:
        tasmax = ds["tasmax"].load()
    with xr.open_dataset(tasmin_file) as ds:
        tasmin = ds["tasmin"].load()

    flipped = tasmin.values > tasmax.values
    higher = np.maximum(tasmax.values, tasmin.values)
    lower = np.minimum(tasmax.values, tasmin.values)
    tasmax.values = higher
    tasmin.values = lower

    if flipped.any():
        tasmax.to_netcdf(tasmax_file.with_suffix(".tmp"))
        tasmin.to_netcdf(tasmin_file.with_suffix(".tmp"))
        tasmax_file.with_suffix(".tmp").rename(tasmax_file)
        tasmin_file.with_suffix(".tmp").rename(tasmin_file)
    print(f"still flipped : {int((tasmin > tasmax).sum())}")

print("DONE")