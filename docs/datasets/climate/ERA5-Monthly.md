> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** reviewed (Miko, 2026-11-26), as published at `major-tom/climate/ERA5-Monthly/README.md`. Figures and validation from docs/evidence/climate_figures.py and monthly_validate.py; variables table from docs/evidence/era5_monthly_variables.py. Links on the source, provider and access route reviewed (Miko, 2026-11-27). 2026-11-30 (reviewed, Miko): reading code leads with Polars; pandas alternative with `cache_type="none"`, and `partitioning=None` for `series/` (docs/evidence/python_cell_read.py).

<img src="https://data.source.coop/major-tom/climate/brand/mt-climate-banner.svg" alt="Major TOM Climate" width="100%">

# ERA5-Monthly

Monthly weather and land-surface state for every cell of the Major TOM grid, 1940–2025: 201 [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means) variables (temperature, humidity, wind, pressure, precipitation, radiation, clouds, soil, snow, waves and more), with 1991–2020 climate normals (1991–2020 is the current WMO standard normal period; normals are each calendar month's average and its spread across years). Part of [Major TOM Climate](https://source.coop/major-tom/climate).

<img src="https://data.source.coop/major-tom/climate/ERA5-Monthly/figures/annual-precipitation.png" alt="Annual precipitation from ERA5, 1991-2020" width="100%">

<img src="https://data.source.coop/major-tom/climate/ERA5-Monthly/figures/temperature.png" alt="January and July 2 m temperature from ERA5, 1991-2020" width="100%">

## Source

| | |
|---|---|
| Product | [ERA5 monthly averaged data on single levels from 1940 to present](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-monthly-means) (monthly averaged reanalysis) |
| Provider | [Copernicus Climate Change Service (C3S)](https://climate.copernicus.eu), implemented by [ECMWF](https://www.ecmwf.int) |
| Kind | reanalysis: a weather model fitted to observations; complete in space and time |
| Accessed | [Climate Data Store](https://cds.climate.copernicus.eu), `reanalysis-era5-single-levels-monthly-means` |
| Licence | CC BY 4.0 (the Climate Data Store's licence since 2 July 2025) |

## Coverage

| | |
|---|---|
| Record | January 1940 – December 2025, 1,032 months |
| Cells | 5,113,745: the whole globe |
| Source grid | 0.25° (~28 km): one source pixel covers about 8 cells, which then share its value |

## Variables

Every single-level variable ERA5 offers as a monthly mean, except exact duplicates and precipitation type (see Notes); the selection is documented in [ERA5_VARIABLES.md](https://github.com/ESA-PhiLab/Major-TOM/blob/76b77caf5fbe081e9044e66c8de6a6bd94dc640b/docs/ERA5_VARIABLES.md). Columns are `era5_` and ERA5's short name; units are as the Climate Data Store gives monthly means: **accumulated variables (precipitation, evaporation, runoff, radiation and other fluxes) are per day**, the mean daily total of the month. `era5_valid` is the share of the cell covered by source pixels with data.

<details>
<summary>All 201 variables</summary>

| Column | Variable | Units |
|---|---|---|
| `era5_u100` | 100m u component of wind | m s⁻¹ |
| `era5_v100` | 100m v component of wind | m s⁻¹ |
| `era5_u10n` | 10m u component of neutral wind | m s⁻¹ |
| `era5_u10` | 10m u component of wind | m s⁻¹ |
| `era5_v10n` | 10m v component of neutral wind | m s⁻¹ |
| `era5_v10` | 10m v component of wind | m s⁻¹ |
| `era5_d2m` | 2m dewpoint temperature | K |
| `era5_t2m` | 2m temperature | K |
| `era5_rhoao` | air density over the oceans | kg m⁻³ |
| `era5_bfi` | benjamin feir index | dimensionless |
| `era5_bld` | boundary layer dissipation | J m⁻² day⁻¹ |
| `era5_blh` | boundary layer height | m |
| `era5_chnk` | charnock | ~ |
| `era5_cdir` | clear sky direct solar radiation at surface | J m⁻² day⁻¹ |
| `era5_cbh` | cloud base height | m |
| `era5_cdww` | coefficient of drag with waves | dimensionless |
| `era5_cape` | convective available potential energy | J kg⁻¹ |
| `era5_cin` | convective inhibition | J kg⁻¹ |
| `era5_cp` | convective precipitation | m day⁻¹ |
| `era5_crr` | convective rain rate | kg m⁻² s⁻¹ |
| `era5_csf` | convective snowfall | m of water equivalent day⁻¹ |
| `era5_csfr` | convective snowfall rate water equivalent | kg m⁻² s⁻¹ |
| `era5_uvb` | downward uv radiation at the surface | J m⁻² day⁻¹ |
| `era5_dctb` | duct base height | m |
| `era5_lgws` | eastward gravity wave surface stress | N m⁻² s day⁻¹ |
| `era5_ewss` | eastward turbulent surface stress | N m⁻² s day⁻¹ |
| `era5_e` | evaporation | m of water equivalent day⁻¹ |
| `era5_fal` | forecast albedo | (0 - 1) |
| `era5_flsr` | forecast logarithm of surface roughness for heat | ~ |
| `era5_fsr` | forecast surface roughness | m |
| `era5_wstar` | free convective velocity over the oceans | m s⁻¹ |
| `era5_zust` | friction velocity | m s⁻¹ |
| `era5_gwd` | gravity wave dissipation | J m⁻² day⁻¹ |
| `era5_hcc` | high cloud cover | (0 - 1) |
| `era5_istl1` | ice temperature layer 1 | K |
| `era5_istl2` | ice temperature layer 2 | K |
| `era5_istl3` | ice temperature layer 3 | K |
| `era5_istl4` | ice temperature layer 4 | K |
| `era5_i10fg` | instantaneous 10m wind gust | m s⁻¹ |
| `era5_iews` | instantaneous eastward turbulent surface stress | N m⁻² |
| `era5_ilspf` | instantaneous large scale surface precipitation fraction | (0 - 1) |
| `era5_ie` | instantaneous moisture flux | kg m⁻² s⁻¹ |
| `era5_inss` | instantaneous northward turbulent surface stress | N m⁻² |
| `era5_ishf` | instantaneous surface sensible heat flux | W m⁻² |
| `era5_kx` | k index | K |
| `era5_lblt` | lake bottom temperature | K |
| `era5_licd` | lake ice depth | m |
| `era5_lict` | lake ice temperature | K |
| `era5_lmld` | lake mix layer depth | m |
| `era5_lmlt` | lake mix layer temperature | K |
| `era5_ltlt` | lake total layer temperature | K |
| `era5_lsp` | large scale precipitation | m day⁻¹ |
| `era5_lspf` | large scale precipitation fraction | s day⁻¹ |
| `era5_lsrr` | large scale rain rate | kg m⁻² s⁻¹ |
| `era5_lsf` | large scale snowfall | m of water equivalent day⁻¹ |
| `era5_lssfr` | large scale snowfall rate water equivalent | kg m⁻² s⁻¹ |
| `era5_lai_hv` | leaf area index high vegetation | m² m⁻² |
| `era5_lai_lv` | leaf area index low vegetation | m² m⁻² |
| `era5_lcc` | low cloud cover | (0 - 1) |
| `era5_hmax` | maximum individual wave height | m |
| `era5_mdts` | mean direction of total swell | degrees |
| `era5_mdww` | mean direction of wind waves | degrees |
| `era5_mpts` | mean period of total swell | s |
| `era5_mpww` | mean period of wind waves | s |
| `era5_msl` | mean sea level pressure | Pa |
| `era5_msqs` | mean square slope of waves | dimensionless |
| `era5_dndza` | mean vertical gradient of refractivity inside trapping layer | m⁻¹ |
| `era5_mwd` | mean wave direction | Degree true |
| `era5_mwd1` | mean wave direction of first swell partition | degrees |
| `era5_mwd2` | mean wave direction of second swell partition | degrees |
| `era5_mwd3` | mean wave direction of third swell partition | degrees |
| `era5_mwp` | mean wave period | s |
| `era5_mp1` | mean wave period based on first moment | s |
| `era5_p1ps` | mean wave period based on first moment for swell | s |
| `era5_p1ww` | mean wave period based on first moment for wind waves | s |
| `era5_p2ps` | mean wave period based on second moment for swell | s |
| `era5_p2ww` | mean wave period based on second moment for wind waves | s |
| `era5_mwp1` | mean wave period of first swell partition | s |
| `era5_mwp2` | mean wave period of second swell partition | s |
| `era5_mwp3` | mean wave period of third swell partition | s |
| `era5_mp2` | mean zero crossing wave period | s |
| `era5_mcc` | medium cloud cover | (0 - 1) |
| `era5_dndzn` | minimum vertical gradient of refractivity inside trapping layer | m⁻¹ |
| `era5_alnid` | near ir albedo for diffuse radiation | (0 - 1) |
| `era5_alnip` | near ir albedo for direct radiation | (0 - 1) |
| `era5_phioc` | normalized energy flux into ocean | dimensionless |
| `era5_phiaw` | normalized energy flux into waves | dimensionless |
| `era5_tauoc` | normalized stress into ocean | dimensionless |
| `era5_mgws` | northward gravity wave surface stress | N m⁻² s day⁻¹ |
| `era5_nsss` | northward turbulent surface stress | N m⁻² s day⁻¹ |
| `era5_dwi` | ocean surface stress equivalent 10m neutral wind direction | degrees |
| `era5_wind` | ocean surface stress equivalent 10m neutral wind speed | m s⁻¹ |
| `era5_pp1d` | peak wave period | s |
| `era5_tmax` | period corresponding to maximum individual wave height | s |
| `era5_pev` | potential evaporation | m day⁻¹ |
| `era5_ro` | runoff | m day⁻¹ |
| `era5_siconc` | sea ice cover | (0 - 1) |
| `era5_sst` | sea surface temperature | K |
| `era5_swh` | significant height of combined wind waves and swell | m |
| `era5_shts` | significant height of total swell | m |
| `era5_shww` | significant height of wind waves | m |
| `era5_swh1` | significant wave height of first swell partition | m |
| `era5_swh2` | significant wave height of second swell partition | m |
| `era5_swh3` | significant wave height of third swell partition | m |
| `era5_src` | skin reservoir content | m of water equivalent |
| `era5_skt` | skin temperature | K |
| `era5_asn` | snow albedo | (0 - 1) |
| `era5_rsn` | snow density | kg m⁻³ |
| `era5_sd` | snow depth | m of water equivalent |
| `era5_es` | snow evaporation | m of water equivalent day⁻¹ |
| `era5_sf` | snowfall | m of water equivalent day⁻¹ |
| `era5_smlt` | snowmelt | m of water equivalent day⁻¹ |
| `era5_stl1` | soil temperature level 1 | K |
| `era5_stl2` | soil temperature level 2 | K |
| `era5_stl3` | soil temperature level 3 | K |
| `era5_stl4` | soil temperature level 4 | K |
| `era5_ssro` | sub surface runoff | m day⁻¹ |
| `era5_slhf` | surface latent heat flux | J m⁻² day⁻¹ |
| `era5_ssr` | surface net solar radiation | J m⁻² day⁻¹ |
| `era5_ssrc` | surface net solar radiation clear sky | J m⁻² day⁻¹ |
| `era5_str` | surface net thermal radiation | J m⁻² day⁻¹ |
| `era5_strc` | surface net thermal radiation clear sky | J m⁻² day⁻¹ |
| `era5_sp` | surface pressure | Pa |
| `era5_sro` | surface runoff | m day⁻¹ |
| `era5_sshf` | surface sensible heat flux | J m⁻² day⁻¹ |
| `era5_ssrdc` | surface solar radiation downward clear sky | J m⁻² day⁻¹ |
| `era5_ssrd` | surface solar radiation downwards | J m⁻² day⁻¹ |
| `era5_strdc` | surface thermal radiation downward clear sky | J m⁻² day⁻¹ |
| `era5_strd` | surface thermal radiation downwards | J m⁻² day⁻¹ |
| `era5_tsn` | temperature of snow layer | K |
| `era5_tisr` | toa incident solar radiation | J m⁻² day⁻¹ |
| `era5_tsr` | top net solar radiation | J m⁻² day⁻¹ |
| `era5_tsrc` | top net solar radiation clear sky | J m⁻² day⁻¹ |
| `era5_ttr` | top net thermal radiation | J m⁻² day⁻¹ |
| `era5_ttrc` | top net thermal radiation clear sky | J m⁻² day⁻¹ |
| `era5_tcc` | total cloud cover | (0 - 1) |
| `era5_tciw` | total column cloud ice water | kg m⁻² |
| `era5_tclw` | total column cloud liquid water | kg m⁻² |
| `era5_tco3` | total column ozone | kg m⁻² |
| `era5_tcrw` | total column rain water | kg m⁻² |
| `era5_tcsw` | total column snow water | kg m⁻² |
| `era5_tcslw` | total column supercooled liquid water | kg m⁻² |
| `era5_tcw` | total column water | kg m⁻² |
| `era5_tcwv` | total column water vapour | kg m⁻² |
| `era5_tp` | total precipitation | m day⁻¹ |
| `era5_fdir` | total sky direct solar radiation at surface | J m⁻² day⁻¹ |
| `era5_totalx` | total totals index | K |
| `era5_tplb` | trapping layer base height | m |
| `era5_tplt` | trapping layer top height | m |
| `era5_ust` | u component stokes drift | m s⁻¹ |
| `era5_aluvd` | uv visible albedo for diffuse radiation | (0 - 1) |
| `era5_aluvp` | uv visible albedo for direct radiation | (0 - 1) |
| `era5_vst` | v component stokes drift | m s⁻¹ |
| `era5_viiwd` | vertical integral of divergence of cloud frozen water flux | kg m⁻² s⁻¹ |
| `era5_vilwd` | vertical integral of divergence of cloud liquid water flux | kg m⁻² s⁻¹ |
| `era5_vigd` | vertical integral of divergence of geopotential flux | W m⁻² |
| `era5_viked` | vertical integral of divergence of kinetic energy flux | W m⁻² |
| `era5_vimad` | vertical integral of divergence of mass flux | kg m⁻² s⁻¹ |
| `era5_vimdf` | vertical integral of divergence of moisture flux | kg m⁻² s⁻¹ |
| `era5_viozd` | vertical integral of divergence of ozone flux | kg m⁻² s⁻¹ |
| `era5_vithed` | vertical integral of divergence of thermal energy flux | W m⁻² |
| `era5_vited` | vertical integral of divergence of total energy flux | W m⁻² |
| `era5_viiwe` | vertical integral of eastward cloud frozen water flux | kg m⁻¹ s⁻¹ |
| `era5_vilwe` | vertical integral of eastward cloud liquid water flux | kg m⁻¹ s⁻¹ |
| `era5_vige` | vertical integral of eastward geopotential flux | W m⁻¹ |
| `era5_vithee` | vertical integral of eastward heat flux | W m⁻¹ |
| `era5_vikee` | vertical integral of eastward kinetic energy flux | W m⁻¹ |
| `era5_vimae` | vertical integral of eastward mass flux | kg m⁻¹ s⁻¹ |
| `era5_vioze` | vertical integral of eastward ozone flux | kg m⁻¹ s⁻¹ |
| `era5_vitee` | vertical integral of eastward total energy flux | W m⁻¹ |
| `era5_viwve` | vertical integral of eastward water vapour flux | kg m⁻¹ s⁻¹ |
| `era5_viec` | vertical integral of energy conversion | W m⁻² |
| `era5_vike` | vertical integral of kinetic energy | J m⁻² |
| `era5_vima` | vertical integral of mass of atmosphere | kg m⁻² |
| `era5_vimat` | vertical integral of mass tendency | kg m⁻² s⁻¹ |
| `era5_viiwn` | vertical integral of northward cloud frozen water flux | kg m⁻¹ s⁻¹ |
| `era5_vilwn` | vertical integral of northward cloud liquid water flux | kg m⁻¹ s⁻¹ |
| `era5_vign` | vertical integral of northward geopotential flux | W m⁻¹ |
| `era5_vithen` | vertical integral of northward heat flux | W m⁻¹ |
| `era5_viken` | vertical integral of northward kinetic energy flux | W m⁻¹ |
| `era5_viman` | vertical integral of northward mass flux | kg m⁻¹ s⁻¹ |
| `era5_viozn` | vertical integral of northward ozone flux | kg m⁻¹ s⁻¹ |
| `era5_viten` | vertical integral of northward total energy flux | W m⁻¹ |
| `era5_viwvn` | vertical integral of northward water vapour flux | kg m⁻¹ s⁻¹ |
| `era5_vipie` | vertical integral of potential and internal energy | J m⁻² |
| `era5_vipile` | vertical integral of potential internal and latent energy | J m⁻² |
| `era5_vit` | vertical integral of temperature | K kg m⁻² |
| `era5_vithe` | vertical integral of thermal energy | J m⁻² |
| `era5_vitoe` | vertical integral of total energy | J m⁻² |
| `era5_vimd` | vertically integrated moisture divergence | kg m⁻² day⁻¹ |
| `era5_swvl1` | volumetric soil water layer 1 | m³ m⁻³ |
| `era5_swvl2` | volumetric soil water layer 2 | m³ m⁻³ |
| `era5_swvl3` | volumetric soil water layer 3 | m³ m⁻³ |
| `era5_swvl4` | volumetric soil water layer 4 | m³ m⁻³ |
| `era5_wdw` | wave spectral directional width | radians |
| `era5_dwps` | wave spectral directional width for swell | radians |
| `era5_dwww` | wave spectral directional width for wind waves | radians |
| `era5_wsk` | wave spectral kurtosis | dimensionless |
| `era5_wsp` | wave spectral peakedness | dimensionless |
| `era5_wss` | wave spectral skewness | dimensionless |
| `era5_deg0l` | zero degree level | m |

</details>

## Files

| Path | Contents |
|---|---|
| `cells.parquet` | `grid_cell`, `grid_row_u`, `grid_col_r` |
| `series/year=YYYY/MM.parquet` | one row per cell, along the Hilbert curve: `grid_cell`, `grid_row_u`, `grid_col_r`, `year`, `month`, the columns above |
| `climatology/band=NN.parquet` | one row per cell and calendar month, 1991–2020: `grid_cell`, `grid_row_u`, `grid_col_r`, `month`, `<column>_mean`, `<column>_std`, `n_years` |
| `by_cell/band=NN.parquet` | every month of each cell together: rows by cell (along the Hilbert curve), then `year`, `month`; the same columns as `series/`; row groups of 1,024 cells × 1,032 months, with a page index ([layout](https://source.coop/major-tom/climate)) |
| `overviews/year=YYYY/MM.parquet` | one row per block of 4 × 4 cells, for maps of the whole globe: `block_row` = (`grid_row_u` + 1002) // 4, `block_col` = (`grid_col_r` + 2004) // 4, `n_cells`, and the mean of every variable (212–216 MB per file: read only the columns needed) |
| `climatology_overviews/MM.parquet` | one row per block of 4 × 4 cells with a value and calendar month MM: `block_row`, `block_col`, `n_cells`, and the block mean of each `<column>_mean` of the climatology (the normals; `_std` and `n_years` left out) |

Which files to read: `series/` for one month over many cells, `by_cell/` for one place over time, `overviews/` for the whole globe from one small file. `series/` and `by_cell/` hold the same values. One cell's record from `by_cell/` with pandas (Loch Lomond, band 16, 1,032 months; from source.coop, median of 3 runs, 2026-11-04): `era5_t2m` alone, 12 requests, 23.2 MB, 3.3 s; all 201 variables, 24 requests, 523 MB, 16.3 s. pandas reads the row group holding the cell (1,024 cells) for the columns it needs, plus fsspec's 5 MiB read-ahead (`cache_type="none"` removes it). Readers compared on CPC: [top-level README](https://source.coop/major-tom/climate). The same one-variable record from `series/` costs 2.96 GB, 1.80 GB of it the footers of the 1,032 monthly files (1.74 MB each).

```python
import polars as pl

url = "https://data.source.coop/major-tom/climate/ERA5-Monthly"
here = (pl.col("grid_row_u") == 624) & (pl.col("grid_col_r") == -29)              # Loch Lomond, 624U_29L
july = pl.scan_parquet(f"{url}/series/year=2024/07.parquet").select("grid_cell", "era5_t2m", "era5_tp").collect()
normals = (pl.scan_parquet(f"{url}/climatology/band=16.parquet").filter(here)
           .select("grid_cell", "month", "era5_t2m_mean", "era5_t2m_std").collect())                  # 12 months
history = pl.scan_parquet(f"{url}/by_cell/band=16.parquet").filter(here).select("year", "month", "era5_t2m").collect()  # 1,032 months
```

`.to_pandas()` gives a pandas DataFrame. With pandas itself, pass `cache_type="none"` (fsspec otherwise reads 5 MiB past each range) and, for `series/`, `partitioning=None` (pandas otherwise adds a `year` column from the `year=YYYY` folder, which clashes with the file's own):

```python
import fsspec
import pandas as pd

https = fsspec.filesystem("https", cache_type="none")
july = pd.read_parquet(f"{url}/series/year=2024/07.parquet", filesystem=https, partitioning=None, columns=["grid_cell", "era5_t2m"])
history = pd.read_parquet(f"{url}/by_cell/band=16.parquet", filesystem=https, columns=["year", "month", "era5_t2m"],
                          filters=[("grid_row_u", "=", 624), ("grid_col_r", "=", -29)])
```

The band of a cell is (row + 1002) × 20 // 2004, with row the signed number in its name (`624U_29L`: 624, band 16). Filter on `grid_row_u` and `grid_col_r`, the numbers in a cell's name (U and R positive, D and L negative): the row-group statistics then let a reader skip the rest of the file. A filter on `grid_cell` reads the whole file. Select columns: a monthly file holds 201 variables.

## Notes

- **Units of accumulations.** Monthly means of accumulated variables are mean daily totals: `era5_tp` in metres per day (× 1000 × days in the month for a monthly total in mm), `era5_ssrd` in J m⁻² per day.
- **Land-only variables.** Soil water and temperature (`era5_swvl1`–`4`, `era5_stl1`–`4`), snow (`era5_sd`, `era5_rsn`, `era5_asn`, `era5_tsn`, `era5_smlt`, `era5_es`), runoff (`era5_ro`, `era5_sro`, `era5_ssro`), skin reservoir (`era5_src`) and leaf area index (`era5_lai_hv`, `era5_lai_lv`) are means over the land part of each cell: pixels with a land fraction of at least 0.5.
- **Precipitation type left out.** `ptype` is a code (rain, snow, freezing rain, ...); a monthly mean of codes has no meaning, so the column is not published.
- **Ocean-only variables.** Wave and ocean-surface variables have values over the sea only.
- **Climatology period.** 1991–2020, the current WMO normal period.
- **Cell means.** Values are area-weighted means over each cell, without interpolation; see the [top-level README](https://source.coop/major-tom/climate).

## Validation

Every month from 1940-01 to 2025-12 is present; every file has one row per cell (5,113,745); 201 variables and `era5_valid`, no `ptype`; the climatology has one row per cell and calendar month (61,364,940 rows) and 30 years in every cell; overviews hold all 201 variables for all 1,032 months. The largest shares of missing values are in the ocean-only variables (waves, ocean surface: up to 86% of cells in a month).

## Licence and citation

Licensed CC BY 4.0. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

- Copernicus Climate Change Service (2019), ERA5 monthly averaged data on single levels from 1940 to present, Copernicus Climate Change Service (C3S) Climate Data Store (CDS), doi:10.24381/cds.f17050d7.
- Hersbach, H., et al. (2020), The ERA5 global reanalysis, Q. J. R. Meteorol. Soc., 146, 1999–2049, doi:10.1002/qj.3803.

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
