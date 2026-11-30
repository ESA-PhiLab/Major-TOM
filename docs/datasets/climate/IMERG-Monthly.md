> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** reviewed (Miko, 2026-11-27), as published at `major-tom/climate/IMERG-Monthly/README.md`, including the source, provider and access-route links. Citation checked 2026-11-27 (DataCite: doi:10.5067/GPM/IMERG/3B-MONTH/07). Artifact counts from docs/evidence/monthly_artifacts.py. 2026-11-30 (reviewed, Miko): reading code leads with Polars; pandas alternative with `cache_type="none"`, and `partitioning=None` for `series/` (docs/evidence/python_cell_read.py).

<img src="https://data.source.coop/major-tom/climate/brand/mt-climate-banner.svg" alt="Major TOM Climate" width="100%">

# IMERG-Monthly

Monthly satellite precipitation for every cell of the Major TOM grid, 1998–2024, with climate normals (each calendar month's average and its spread across years) over the whole record. Part of [Major TOM Climate](https://source.coop/major-tom/climate).

<img src="https://data.source.coop/major-tom/climate/IMERG-Monthly/figures/annual-precipitation.png" alt="Annual precipitation from satellites, 1998-2024" width="100%">

## Source

| | |
|---|---|
| Product | [GPM IMERG Final Precipitation L3, 1 month, 0.1° (V07)](https://doi.org/10.5067/GPM/IMERG/3B-MONTH/07) |
| Provider | [NASA Goddard Space Flight Center](https://www.nasa.gov/goddard) |
| Kind | precipitation estimated from passive-microwave and infrared satellite observations, calibrated to rain gauges |
| Accessed | Google Earth Engine collection [`NASA/GPM_L3/IMERG_MONTHLY_V07`](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_MONTHLY_V07) |
| Licence | NASA open data: no restrictions on use (CC0 unless marked); acknowledge NASA and cite the dataset |

## Coverage

| | |
|---|---|
| Record | January 1998 – December 2024, 324 months |
| Cells | 5,113,745: the whole globe, land and sea |
| Source grid | 0.1° (~11 km): about one source pixel per cell |

## Variables

| Column | Meaning | Units |
|---|---|---|
| `imerg_precip` | mean precipitation rate over the month | mm h⁻¹ (× 24 × days in month = monthly total in mm) |
| `imerg_error` | random error of the merged satellite-gauge estimate (NASA's randomError) | mm h⁻¹ |
| `imerg_gauge_weight` | weight of rain gauges relative to the satellite estimate (gaugeRelativeWeighting) | % |
| `imerg_quality` | quality index of the precipitation field (precipitationQualityIndex) | equivalent gauges per 2.5° box |
| `imerg_liquid` | accumulation-weighted probability that the precipitation was liquid (probabilityLiquidPrecipitation) | % |
| `imerg_valid` | share of the cell covered by source pixels with data | 0–1 |

## Files

| Path | Contents |
|---|---|
| `cells.parquet` | `grid_cell`, `grid_row_u`, `grid_col_r` |
| `series/year=YYYY/MM.parquet` | one row per cell, along the Hilbert curve: `grid_cell`, `grid_row_u`, `grid_col_r`, `year`, `month`, the columns above |
| `climatology/band=NN.parquet` | one row per cell and calendar month over 1998–2024: `grid_cell`, `grid_row_u`, `grid_col_r`, `month`, `<column>_mean`, `<column>_std` for each column above, `n_years` |
| `by_cell/band=NN.parquet` | every month of each cell together: rows by cell (along the Hilbert curve), then `year`, `month`; the same columns as `series/`; row groups of 1,024 cells × 324 months, with a page index (a cell's rows can be read alone: [layout](README.md#by-cell-and-overviews)) |
| `overviews/year=YYYY/MM.parquet` | one row per block of 4 × 4 cells with a value, for maps of the whole globe: `block_row` = (`grid_row_u` + 1002) // 4, `block_col` = (`grid_col_r` + 2004) // 4, `n_cells` (cells with a value), each column's mean |
| `climatology_overviews/MM.parquet` | one row per block of 4 × 4 cells with a value and calendar month MM: `block_row`, `block_col`, `n_cells`, and the block mean of each `<column>_mean` of the climatology (the normals; `_std` and `n_years` left out) |

Which files to read: `series/` for one month over many cells (maps, monthly analyses); `by_cell/` for one place over time or training on series (a cell's whole record is in one row group, found from its band and the row-group statistics on `grid_row_u` and `grid_col_r`, or read alone through the page index); `overviews/` for a view of the whole globe from one small file. `series/` and `by_cell/` hold the same values.

Series values are the monthly values defined in Variables: `imerg_precip` is the month's mean precipitation rate (mm/h). The climatology gives, per cell and calendar month over 1998–2024, the mean (`_mean`) and the year-to-year sample standard deviation (`_std`), and `n_years`, the years with data.

```python
import polars as pl

url = "https://data.source.coop/major-tom/climate/IMERG-Monthly"
here = (pl.col("grid_row_u") == -35) & (pl.col("grid_col_r") == -667)            # near Manaus, 35D_667L
jan = pl.scan_parquet(f"{url}/series/year=2024/01.parquet").collect()
normals = pl.scan_parquet(f"{url}/climatology/band=09.parquet").filter(here).collect()
history = pl.scan_parquet(f"{url}/by_cell/band=09.parquet").filter(here).collect()   # 324 months; .to_pandas() for pandas
```

With pandas, pass `cache_type="none"` (fsspec otherwise reads 5 MiB past each range) and, for `series/`, `partitioning=None` (pandas otherwise adds a `year` column from the `year=YYYY` folder, which clashes with the file's own):

```python
import fsspec
import pandas as pd

https = fsspec.filesystem("https", cache_type="none")
jan = pd.read_parquet(f"{url}/series/year=2024/01.parquet", filesystem=https, partitioning=None)
history = pd.read_parquet(f"{url}/by_cell/band=09.parquet", filesystem=https, filters=[("grid_row_u", "=", -35), ("grid_col_r", "=", -667)])
```

The band of a cell is (row + 1002) × 20 // 2004, with row the signed number in its name (`35D_667L`: −35, band 09). Filter on `grid_row_u` and `grid_col_r`, the numbers in a cell's name (U and R positive, D and L negative): the row-group statistics then let a reader skip the rest of the file (a cell's series from `by_cell/`: under a second). A filter on `grid_cell` reads the whole file.

## Notes

- **Climatology period.** IMERG starts in 1998, so its normals use the whole record (1998–2024) rather than the WMO period 1991–2020; `n_years` gives the years behind each value (24–27).
- **Quality columns.** `imerg_error`, `imerg_gauge_weight` and `imerg_quality` are IMERG's own per-pixel quality fields, averaged over the cell like precipitation. Low `imerg_quality` and `imerg_gauge_weight` and high `imerg_error` mark values to treat with caution.
- **High latitudes.** Satellite microwave estimates of precipitation are least reliable over snow-covered and freezing ground.
- **Known source artifacts.** Beyond 55° latitude, 1,805 cell-months exceed 1 mm h⁻¹ (720 mm in a 30-day month, 744 mm in a 31-day month), spread over the whole record:
  - **north-eastern Siberia** (around 68°N 145°E): 1,027 cell-months, up to 6.8 mm h⁻¹, mostly in March and September–November, in a region whose CPC 1991–2020 normals give 162–200 mm a year (67–69°N, 143–147°E): artifacts of the freeze and thaw seasons (e.g. 7.1 mm h⁻¹ in NASA's own file at 63.3°N 143.7°E in March 1999);
  - **the southern Alaska coast** (around 60°N 148°W): 753 cell-months, up to 1.8 mm h⁻¹; a very wet coast; likely overestimates.
  Values are kept unchanged.
- **Cell means.** Values are area-weighted means over each cell, without interpolation; see the [top-level README](https://source.coop/major-tom/climate).

## Validation

Every month from 1998-01 to 2024-12 is present; every file has one row per cell; `imerg_valid` lies in [0, 1]; the climatology has one row per cell and calendar month. `by_cell/` equals `series/` for 50 random cells per band in three months; the overviews are means of `series/` (checked for one month).

## Citation

Huffman, G.J., E.F. Stocker, D.T. Bolvin, E.J. Nelkin, J. Tan (2023), GPM IMERG Final Precipitation L3 1 month 0.1 degree x 0.1 degree V07, Greenbelt, MD, Goddard Earth Sciences Data and Information Services Center (GES DISC), doi:10.5067/GPM/IMERG/3B-MONTH/07.

## Author and citation

Built by [Mikolaj Czerkawski](https://github.com/mikonvergence), Asterisk Labs.

To cite this dataset, cite the Major TOM paper below and the source data as listed above. A Major TOM v2 paper will replace this reference when it is published.

```bibtex
@inproceedings{Francis2024MajorTOM,
  author={Francis, Alistair and Czerkawski, Mikolaj},
  booktitle={IGARSS 2024 - 2024 IEEE International Geoscience and Remote Sensing Symposium},
  title={Major TOM: Expandable Datasets for Earth Observation},
  year={2024},
  pages={2935-2940},
  doi={10.1109/IGARSS53475.2024.10640760}
}
```

---

<img src="https://data.source.coop/major-tom/climate/brand/earth-compress.svg" alt="Earth Compress" width="180">

Developed by [Mikolaj Czerkawski](https://github.com/mikonvergence) and Sponsored by Earth Compress. A project funded by the Advanced Research + Invention Agency (ARIA) and co-led by Asterisk Labs and National Oceanography Centre UK. Learn more here: [www.earthcompress.org](https://www.earthcompress.org)
