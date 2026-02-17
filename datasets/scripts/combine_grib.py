import xarray as xr
import glob

# ============================================================================
# STEP 1: Combine all yearly GRIB files
# ============================================================================

print("Combining pressure-level data...")
pressure_files = sorted(glob.glob('era5_pressure_*.grib'))
pressure_data = xr.open_mfdataset(
    pressure_files, engine='cfgrib', combine='by_coords')
pressure_data.to_netcdf('era5_pressure_2015_2023.nc')
print(f"  Combined {len(pressure_files)} pressure files")

print("\nCombining surface data...")
surface_files = sorted(glob.glob('era5_surface_*.grib'))
surface_data = xr.open_mfdataset(
    surface_files, engine='cfgrib', combine='by_coords')
surface_data.to_netcdf('era5_surface_2015_2023.nc')
print(f"  Combined {len(surface_files)} surface files")
