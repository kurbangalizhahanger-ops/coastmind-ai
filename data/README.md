# data/

| folder | content |
|---|---|
| `raw/` | place for downloaded real data (e.g. GEBCO, NOAA NCEI, Copernicus Marine). **Empty**: no real data are used in this version. |
| `bathymetry/` | `sample_synthetic_survey.asc` + `.meta.json`: a small **fabricated** raster (with a deliberate data gap) used to demonstrate the import, datum check, interpolation and gap filling in `src/coastmind/data/`. It is not a real survey. |
| `synthetic/scenarios/` | simulation outputs (NetCDF), produced by `scripts/generate_dataset.py` (not committed: about 150 MB, reproducible). |
| `processed/` | ML sample tables (`samples_*.npz`) and `split.json`, produced by `scripts/train_ai.py`. |
| `metadata/` | `dataset_scenarios.csv` (sampled parameters) and `dataset_metadata.json` (run log, mass errors). |

Before using any real dataset: check its coverage, resolution, licence, horizontal CRS and
**vertical datum** (LAT, MSL, a geoid...). `DatumRegistry` refuses to combine datums unless a
documented offset is registered. Global grids such as GEBCO are too coarse to resolve dredged
channels; harbour work needs local multibeam surveys.
