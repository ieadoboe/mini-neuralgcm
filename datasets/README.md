# Data Pipeline: ERA5 Download, Processing, and Column Extraction

This document describes how we acquired, processed, and extracted atmospheric column data for the mini-NeuralGCM project.



## Overview

We use ERA5 reanalysis data (Copernicus Climate Data Store) to train a hybrid physics-ML atmospheric model. The pipeline consists of three stages:

1. **Download** — Retrieve ERA5 pressure-level and surface data for Canada (2015–2023)
2. **Combine** — Merge 9 years of yearly GRIB files into unified NetCDF datasets
3. **Extract** — Isolate 1D vertical columns at three Canadian locations (St. John's, Toronto, Vancouver)



## Stage 1: Data Download

### Data Source

**ERA5 Reanalysis** — European Centre for Medium-Range Weather Forecasts (ECMWF)
- **Provider:** Copernicus Climate Data Store (CDS)
- **Temporal coverage:** 2015–2023 (9 years)
- **Temporal resolution:** 6-hourly (00:00, 06:00, 12:00, 18:00 UTC)
- **Spatial domain:** Canada (60°N to 40°N, 140°W to 50°W)
- **Spatial resolution:** ~0.25° latitude/longitude (~28 km)

ERA5 combines numerical weather prediction model output with observational data assimilation, providing physically consistent estimates of atmospheric state variables.

### Variables Downloaded

**Pressure-level data** (6 vertical levels: 1000, 975, 850, 700, 500, 300 hPa):
- Temperature (t)
- Specific humidity (q)

**Surface/single-level data:**
- 2-meter temperature (t2m)
- 2-meter dewpoint temperature (d2m)
- Surface pressure (sp)

### Download Script

We download data year-by-year to avoid CDS API request size limits. The script iterates over 2015–2023 and requests the same variables for each year.

**Pressure-level download:**

```python
import cdsapi

years = ['2015', '2016', '2017', '2018', '2019', '2020', '2021', '2022', '2023']

for year in years:
    dataset = "reanalysis-era5-pressure-levels"
    request = {
        "product_type": ["reanalysis"],
        "variable": ["specific_humidity", "temperature"],
        "year": [year],
        "month": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12"],
        "day": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10", "11", "12",
                "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24",
                "25", "26", "27", "28", "29", "30", "31"],
        "time": ["00:00", "06:00", "12:00", "18:00"],
        "pressure_level": ["300", "500", "700", "850", "975", "1000"],
        "data_format": "grib",
        "download_format": "unarchived",
        "area": [60, -140, 40, -50]  # [North, West, South, East]
    }
    
    client = cdsapi.Client()
    client.retrieve(dataset, request).download(target=f'era5_pressure_{year}.grib')
    print(f"  {year} pressure download complete!")
```

**Surface-level download:** Identical approach, using `"reanalysis-era5-single-levels"` dataset.

### Download Details

- **File format:** GRIB (Gridded Binary) — efficient compression for meteorological data
- **Output per year:** ~1.00 GB (pressure) + ~500 MB (surface)
- **Total data volume:** ~23 GB (9 years combined)
- **Download time:** ~1–2 hours per dataset (parallel downloads recommended)



## Stage 2: Combining Yearly Files

After downloading all 9 years, we merge year-by-year GRIB files into unified NetCDF datasets for easier downstream access.

### Combining Script

```python
import xarray as xr
import glob

# Combine pressure-level data
print("Combining pressure-level data...")
pressure_files = sorted(glob.glob('era5_pressure_*.grib'))
pressure_data = xr.open_mfdataset(pressure_files, engine='cfgrib', combine='by_coords')
pressure_data.to_netcdf('era5_pressure_2015_2023.nc')
print(f"  Combined {len(pressure_files)} pressure files")

# Combine surface data
print("Combining surface data...")
surface_files = sorted(glob.glob('era5_surface_*.grib'))
surface_data = xr.open_mfdataset(surface_files, engine='cfgrib', combine='by_coords')
surface_data.to_netcdf('era5_surface_2015_2023.nc')
print(f"  Combined {len(surface_files)} surface files")
```

### Combined Data Structure

**Pressure-level data:**
- Dimensions: (time: 13,148, isobaricInhPa: 6, latitude: 81, longitude: 361)
- Variables: `t` (temperature), `q` (specific humidity)
- Size: ~18 GB (on disk: compressed)

**Surface data:**
- Dimensions: (time: 13,148, latitude: 81, longitude: 361)
- Variables: `t2m`, `d2m`, `sp`
- Size: ~5 GB

**Time coverage:** 2015-01-01 00:00 to 2023-12-31 18:00 (13,148 timesteps = 9 years × 365.25 days × 4 times/day)



## Stage 3: Column Extraction

From the full Canadian domain, we extract 1D vertical columns at three representative locations:

### Locations Selected

| Location | Latitude | Longitude | Climate Type |
|-|-|--|--|
| **St. John's, NL** | 47.6°N | -52.7°W | Maritime, Atlantic influence |
| **Toronto, ON** | 43.7°N | -79.4°W | Continental, Great Lakes influence |
| **Vancouver, BC** | 49.3°N | -123.1°W | Maritime, Pacific influence |

These locations span Canada's geography and represent distinct atmospheric regimes.

### Extraction Script

```python
import xarray as xr

# Load combined datasets
pressure_data = xr.open_dataset('era5_pressure_2015_2023.nc')
surface_data = xr.open_dataset('era5_surface_2015_2023.nc')

# Define locations
locations = {
    'St_Johns': (47.6, -52.7),
    'Toronto': (43.7, -79.4),
    'Vancouver': (49.3, -123.1),
}

print("Extracting 1D columns...\n")

for loc_name, (lat, lon) in locations.items():
    print(f"Extracting {loc_name} (lat={lat}, lon={lon})...")
    
    # Select nearest grid point for both datasets
    p_col = pressure_data.sel(latitude=lat, longitude=lon, method='nearest')
    s_col = surface_data.sel(latitude=lat, longitude=lon, method='nearest')
    
    # Merge pressure and surface data into single column dataset
    column = xr.merge([p_col, s_col])
    
    # Compute dask arrays to memory (required before saving)
    column = column.compute()
    
    # Save as NetCDF
    column.to_netcdf(f'era5_column_{loc_name}.nc')
    
    print(f"  Saved era5_column_{loc_name}.nc")
    print(f"  Time steps: {len(column.time)}")
    print(f"  Variables: {list(column.data_vars)}")
    print(f"  Pressure levels: {list(column.isobaricInhPa.values)}")
    print(f"  Extracted location: lat={column.latitude.values:.2f}, lon={column.longitude.values:.2f}\n")

print("  All columns extracted and saved!")
```

### Extracted Column Structure

Each column dataset contains:

- **Dimensions:** (time: 13,148, isobaricInhPa: 6)
- **Variables:**
  - `t` — Temperature at 6 pressure levels (K)
  - `q` — Specific humidity at 6 pressure levels (kg/kg)
  - `t2m` — 2-meter temperature (K)
  - `d2m` — 2-meter dewpoint temperature (K)
  - `sp` — Surface pressure (Pa)
- **Temporal coverage:** 2015-01-01 to 2023-12-31, 6-hourly
- **File size:** ~1 MB per location
- **Total:** 3 columns × 1 MB = 3 MB for all three locations

### Why We Extracted Columns?

1. **Computational efficiency** — 1D models train much faster than full 3D fields
2. **Interpretability** — Single-location predictions are easier to validate
3. **Physics fidelity** — Mimics real 1D column models used in weather prediction
4. **Data size** — Reduces from 23 GB (full domain) to 3 MB (single column)


## Reproduction

To reproduce this pipeline:

1. Install dependencies:
   ```bash
   pip install cdsapi xarray cfgrib dask netcdf4
   ```

2. Register at https://cds.climate.copernicus.eu/ and obtain API key

3. Create `~/.cdsapirc` with CDS credentials

4. Run download scripts (year-by-year):
   ```bash
   python download_pressure.py
   python download_surface.py
   ```

5. Combine files:
   ```bash
   python combine_grib.py
   ```

6. Extract columns:
   ```bash
   python extract_columns.py
   ```

7. Output: Three NetCDF files ready for model training
   - `era5_column_St_Johns.nc`
   - `era5_column_Toronto.nc`
   - `era5_column_Vancouver.nc`



## References

- **ERA5 documentation:** https://confluence.ecmwf.int/display/CKB/ERA5
- **Copernicus CDS:** https://cds.climate.copernicus.eu/
- **xarray documentation:** http://xarray.pydata.org/