> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** reviewed (Miko, 2026-11-27), as published at `major-tom/climate/ERA5Land-Monthly/README.md`. Citations checked 2026-11-27 (DataCite and CDS catalogue: doi:10.24381/cds.68d2bb30, licence CC-BY; Crossref: doi:10.5194/essd-13-4349-2021). Variables table from docs/evidence/era5_monthly_variables.py; validation from docs/evidence/monthly_validate.py. Links on the source, provider and access route reviewed (Miko, 2026-11-27). 2026-11-30 (reviewed, Miko): reading code leads with Polars; pandas alternative with `cache_type="none"`, and `partitioning=None` for `series/` (docs/evidence/python_cell_read.py).

<img src="https://data.source.coop/major-tom/climate/brand/mt-climate-banner.svg" alt="Major TOM Climate" width="100%">

# ERA5Land-Monthly

Monthly land-surface state for every land cell of the Major TOM grid, 1950–2025: 49 [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) variables (temperature, humidity, wind, pressure, precipitation, radiation and heat fluxes, soil water and temperature, snow, runoff, evaporation, lakes, vegetation), with 1991–2020 climate normals (1991–2020 is the current WMO standard normal period; normals are each calendar month's average and its spread across years). Part of [Major TOM Climate](https://source.coop/major-tom/climate).

## Source

| | |
|---|---|
| Product | [ERA5-Land monthly averaged data from 1950 to present](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-monthly-means) |
| Provider | [Copernicus Climate Change Service (C3S)](https://climate.copernicus.eu), implemented by [ECMWF](https://www.ecmwf.int) |
| Kind | reanalysis of the land surface: ERA5's land model rerun at 0.1°, driven by ERA5's atmosphere, with temperature, humidity and pressure adjusted to the finer terrain |
| Accessed | [Climate Data Store](https://cds.climate.copernicus.eu), `reanalysis-era5-land-monthly-means` (2026-10-28 to 2026-11-01) |
| Licence | CC BY 4.0 (the Climate Data Store's licence since 2 July 2025) |

## Coverage

| | |
|---|---|
| Record | January 1950 – December 2025, 912 months |
| Cells | 1,524,009: land cells (and coastal cells with any land), Antarctica included |
| Source grid | 0.1° (~11 km): about one source pixel per cell |

## Variables

Every time-varying variable ERA5-Land offers as a monthly mean. Columns are `era5land_` and ERA5-Land's short name; units are as the Climate Data Store gives monthly means: **accumulated variables (precipitation, snowfall, evaporation, runoff, radiation and heat fluxes, snowmelt) are per day**, the mean daily total of the month. `era5land_valid` is the share of the cell covered by source pixels with data.

<details>
<summary>All 49 variables</summary>

| Column | Variable | Units |
|---|---|---|
| `era5land_t2m` | 2m temperature | K |
| `era5land_d2m` | 2m dewpoint temperature | K |
| `era5land_u10` | 10m u component of wind | m s⁻¹ |
| `era5land_v10` | 10m v component of wind | m s⁻¹ |
| `era5land_sp` | surface pressure | Pa |
| `era5land_tp` | total precipitation | m day⁻¹ |
| `era5land_sf` | snowfall | m of water equivalent day⁻¹ |
| `era5land_ssrd` | surface solar radiation downwards | J m⁻² day⁻¹ |
| `era5land_snowc` | snow cover | % |
| `era5land_sd` | snow depth water equivalent | m of water equivalent |
| `era5land_swvl1` | volumetric soil water layer 1 | m³ m⁻³ |
| `era5land_skt` | skin temperature | K |
| `era5land_e` | total evaporation | m of water equivalent day⁻¹ |
| `era5land_ro` | runoff | m day⁻¹ |
| `era5land_ssr` | surface net solar radiation | J m⁻² day⁻¹ |
| `era5land_str` | surface net thermal radiation | J m⁻² day⁻¹ |
| `era5land_strd` | surface thermal radiation downwards | J m⁻² day⁻¹ |
| `era5land_slhf` | surface latent heat flux | J m⁻² day⁻¹ |
| `era5land_sshf` | surface sensible heat flux | J m⁻² day⁻¹ |
| `era5land_swvl2` | volumetric soil water layer 2 | m³ m⁻³ |
| `era5land_swvl3` | volumetric soil water layer 3 | m³ m⁻³ |
| `era5land_swvl4` | volumetric soil water layer 4 | m³ m⁻³ |
| `era5land_stl1` | soil temperature level 1 | K |
| `era5land_stl2` | soil temperature level 2 | K |
| `era5land_stl3` | soil temperature level 3 | K |
| `era5land_stl4` | soil temperature level 4 | K |
| `era5land_pev` | potential evaporation | m day⁻¹ |
| `era5land_evabs` | evaporation from bare soil | m of water equivalent day⁻¹ |
| `era5land_evatc` | evaporation from the top of canopy | m of water equivalent day⁻¹ |
| `era5land_evavt` | evaporation from vegetation transpiration | m of water equivalent day⁻¹ |
| `era5land_evaow` | evaporation from open water surfaces excluding oceans | m of water equivalent day⁻¹ |
| `era5land_sro` | surface runoff | m day⁻¹ |
| `era5land_ssro` | sub surface runoff | m day⁻¹ |
| `era5land_sde` | snow depth | m |
| `era5land_rsn` | snow density | kg m⁻³ |
| `era5land_tsn` | temperature of snow layer | K |
| `era5land_asn` | snow albedo | (0 - 1) |
| `era5land_smlt` | snowmelt | m of water equivalent day⁻¹ |
| `era5land_es` | snow evaporation | m of water equivalent day⁻¹ |
| `era5land_fal` | forecast albedo | (0 - 1) |
| `era5land_src` | skin reservoir content | m of water equivalent |
| `era5land_lblt` | lake bottom temperature | K |
| `era5land_licd` | lake ice depth | m |
| `era5land_lict` | lake ice temperature | K |
| `era5land_lmld` | lake mix layer depth | m |
| `era5land_lmlt` | lake mix layer temperature | K |
| `era5land_ltlt` | lake total layer temperature | K |
| `era5land_lai_hv` | leaf area index high vegetation | m² m⁻² |
| `era5land_lai_lv` | leaf area index low vegetation | m² m⁻² |
| `era5land_valid` | share of the cell covered by source pixels with data | 0–1 |

</details>

## Files

| Path | Contents |
|---|---|
| `cells.parquet` | `grid_cell`, `grid_row_u`, `grid_col_r` |
| `series/year=YYYY/MM.parquet` | one row per cell, along the Hilbert curve: `grid_cell`, `grid_row_u`, `grid_col_r`, `year`, `month`, the columns above |
| `climatology/band=NN.parquet` | one row per cell and calendar month, 1991–2020: `grid_cell`, `grid_row_u`, `grid_col_r`, `month`, `<column>_mean`, `<column>_std`, `n_years` |
| `by_cell/band=NN.parquet` | every month of each cell together: rows by cell (along the Hilbert curve), then `year`, `month`; the same columns as `series/`; row groups of 1,024 cells × 912 months, with a page index ([layout](https://source.coop/major-tom/climate#file-layout)) |
| `overviews/year=YYYY/MM.parquet` | one row per block of 4 × 4 cells with a value, for maps of the whole globe: `block_row` = (`grid_row_u` + 1002) // 4, `block_col` = (`grid_col_r` + 2004) // 4, `n_cells`, each column's mean |
| `climatology_overviews/MM.parquet` | one row per block of 4 × 4 cells with a value and calendar month MM: `block_row`, `block_col`, `n_cells`, and the block mean of each `<column>_mean` of the climatology |

Which files to read: `series/` for one month over many cells; `by_cell/` for one place over time; `overviews/` for a view of the whole globe from one small file. `series/` and `by_cell/` hold the same values.

```python
import polars as pl

url = "https://data.source.coop/major-tom/climate/ERA5Land-Monthly"
here = (pl.col("grid_row_u") == 624) & (pl.col("grid_col_r") == -29)              # Loch Lomond, 624U_29L
july = pl.scan_parquet(f"{url}/series/year=2024/07.parquet").select("grid_cell", "era5land_t2m", "era5land_swvl1").collect()
normals = (pl.scan_parquet(f"{url}/climatology/band=16.parquet").filter(here)
           .select("grid_cell", "month", "era5land_t2m_mean", "era5land_t2m_std").collect())          # 12 months
history = (pl.scan_parquet(f"{url}/by_cell/band=16.parquet").filter(here)
           .select("year", "month", "era5land_tp", "era5land_swvl1").collect())                      # 912 months
```

`.to_pandas()` gives a pandas DataFrame. With pandas itself, pass `cache_type="none"` (fsspec otherwise reads 5 MiB past each range) and, for `series/`, `partitioning=None` (pandas otherwise adds a `year` column from the `year=YYYY` folder, which clashes with the file's own):

```python
import fsspec
import pandas as pd

https = fsspec.filesystem("https", cache_type="none")
july = pd.read_parquet(f"{url}/series/year=2024/07.parquet", filesystem=https, partitioning=None, columns=["grid_cell", "era5land_t2m"])
history = pd.read_parquet(f"{url}/by_cell/band=16.parquet", filesystem=https, filters=[("grid_row_u", "=", 624), ("grid_col_r", "=", -29)],
                          columns=["year", "month", "era5land_tp"])
```

The band of a cell is (row + 1002) × 20 // 2004, with row the signed number in its name (`624U_29L`: 624, band 16). Filter on `grid_row_u` and `grid_col_r`, the numbers in a cell's name (U and R positive, D and L negative): the row-group statistics then let a reader skip the rest of the file. A filter on `grid_cell` reads the whole file.

## Notes

- **Units of accumulations.** Monthly means of accumulated variables are mean daily totals: `era5land_tp` in metres per day (× 1000 × days in the month for a monthly total in mm), `era5land_ssrd` in J m⁻² per day. Fluxes are positive downwards, so evaporation (`era5land_e`, `era5land_pev` and the `eva*` terms) is negative.
- **Land only.** ERA5-Land has values over land and inland water only; coastal cells are means over their land pixels, and `era5land_valid` gives the covered share.
- **Lake variables.** `era5land_lblt`, `licd`, `lict`, `lmld`, `lmlt`, `ltlt` describe the lake model (bottom, ice, mixed layer, total layer). Where a cell has no lake, the model still carries values for its lake tile; use them with ERA5-Static's lake cover (`era5_cl`).
- **ERA5-Land and ERA5.** ERA5-Land does not assimilate observations itself: it is forced by ERA5's atmosphere. Its precipitation is ERA5's, interpolated to 0.1°; its temperatures differ from ERA5's mainly in mountains, through the terrain adjustment.
- **Climatology period.** 1991–2020, the current WMO normal period.
- **Cell means.** Values are area-weighted means over each cell, without interpolation; see the [top-level README](https://source.coop/major-tom/climate).

## Validation

Every month from 1950-01 to 2025-12 is present; every file has one row per cell (1,524,009); 49 variables and `era5land_valid`, which lies in [0, 1]; no variable has a missing value in any month. The climatology has one row per cell and calendar month (18,288,108 rows) and 30 years in every cell. `by_cell/` was read back and compared with `series/` when written.

## Licence and citation

Licensed CC BY 4.0. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

- Copernicus Climate Change Service (2019), ERA5-Land monthly averaged data from 1950 to present, Copernicus Climate Change Service (C3S) Climate Data Store (CDS), doi:10.24381/cds.68d2bb30.
- Muñoz-Sabater, J., et al. (2021), ERA5-Land: a state-of-the-art global reanalysis dataset for land applications, Earth Syst. Sci. Data, 13, 4349–4383, doi:10.5194/essd-13-4349-2021.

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
