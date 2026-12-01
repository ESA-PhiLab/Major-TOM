> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** reviewed (Miko, 2026-12-01).

# majortom.climate

Produces weather and climate values for Major TOM grid cells, from global sources (ERA5, ERA5-Land, CAMS, NOAA CPC,
GPM IMERG, Sentinel-5P). It produces data only; publishing layouts and the upload are in [majortom.release](../release/README.md).
Needs `pip install 'majortom[climate]'`.

## Two products

```
global source fields (latitude/longitude grids)
  -> readers/: one module per access method, a field per variable and time
  -> weights.py: source grid -> one value per 10 km cell (area-weighted)
  |
  +-> monthly.py: [Source]-Monthly, every cell, every month of the record
  |     -> series/year=YYYY/MM.parquet + cells.parquet, climatology/band=NN.parquet (normals), static.parquet
  |     -> majortom.release.tables (layout, overviews, by-cell) -> major-tom/climate
  |
  +-> stream.py, days.py, series.py: Core-Weather, the hours and days around each Sentinel acquisition
        -> hourly/ and daily/ tables per source -> merge.py -> one hourly and one daily table
```

## Modules

| Module | What it does |
|---|---|
| `sources.py` | each source: where it lives, its grid, variables, units, how it is read |
| `era5_catalogue.py` | the ERA5 variables kept for Core-Weather, ERA5-Monthly and the static table |
| `readers/` | `zarr` (ARCO-ERA5), `edh` (Earth Data Hub, ERA5-Land hourly), `cds_hourly` (Climate Data Store hourly ERA5-Land: the fill south of 57.1°S), `queue` (Climate / Atmosphere Data Store), `files` (CPC; IMERG from GES DISC), `earthengine` (Sentinel-5P; IMERG monthly and half-hourly) |
| `weights.py` | cell values from a latitude/longitude source grid |
| `monthly.py` | monthly datasets, the static table and the climatology |
| `gauges.py` | rain gauges near each cell, from CPC's own daily files: the `cpc_gauges` column, added to a CPC-Monthly build |
| `stream.py` | Core-Weather for any number of acquisitions: each hour read once, memory bounded |
| `days.py` | daily sources around each acquisition (ERA5-Land, CPC, Sentinel-5P) |
| `series.py` | the hourly and daily tables of Core-Weather |
| `merge.py` | per-source Core-Weather folders -> one hourly and one daily table |

## Command line

```
python -m majortom.climate monthly     --source era5-monthly --years 1940 2025 --out <dir>
python -m majortom.climate climatology --out <dir> --period 1991 2020
python -m majortom.climate static      --source era5-all --out <dir>
python -m majortom.climate gauges      --cpc <CPC-Monthly build> --raw <CPC daily files>
python -m majortom.climate stream      --samples <metadata.parquet> [...] --source era5 --out <dir>
python -m majortom.climate merge       --root <Core-Weather> --sources era5 era5land cams cpc s5p imerg --out <dir> [--fill]
python -m majortom.climate fetch       --source cams --months 2003-01 2003-12
```

`--sources` names the source folders under `--root`; `--fill` updates the merged folder `--out` in place from them
(used for the ERA5-Land fill south of 57.1°S). Runs resume where they stopped. Credentials for each source: `python -m majortom.build.credentials`.

## More

- [docs/CLIMATE.md](../../docs/CLIMATE.md): sources, the cell-value method, both products, decisions
- [docs/ERA5_VARIABLES.md](../../docs/ERA5_VARIABLES.md): the ERA5 variable catalogue
- [docs/datasets/climate/](../../docs/datasets/climate/README.md): the published dataset READMEs
