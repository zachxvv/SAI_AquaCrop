from intake_esgf import ESGFCatalog
import intake_esgf
intake_esgf.conf.set(local_cache="/projectnb/pk-general/shared/shared_data/cesm2_waccm_daily/historical_raw")

catalog = ESGFCatalog()
catalog.search(
    project="CMIP6",
    source_id="CESM2-WACCM",
    experiment_id="historical",
    frequency="day",
    variable_id=["tasmax", "tasmin", "pr", "rsds", "hurs", "sfcWind"],
    member_id=["r1i1p1f1", "r2i1p1f1", "r3i1p1f1"]
)

print(catalog.df)