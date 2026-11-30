> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** reviewed (Miko, 2026-11-27), as published at `major-tom/climate/ERA5-Static/README.md`, including the product link, Kind row and the source, provider and access-route links. Citations checked 2026-11-27 (DataCite: doi:10.24381/cds.adbb2d47; Crossref: doi:10.1002/qj.3803; ARCO-ERA5's "How to cite"). The credit line is ECMWF's recommended wording, not a licence requirement. 2026-11-27 (reviewed, Miko): `overviews/static.parquet` in Files (majortom/release/tables/overviews.py, `--static`). 2026-11-30 (reviewed, Miko): reading code leads with Polars; pandas alternative with `cache_type="none"` (docs/evidence/python_cell_read.py).

<img src="https://data.source.coop/major-tom/climate/brand/mt-climate-banner.svg" alt="Major TOM Climate" width="100%">

# ERA5-Static

The fixed surface fields of [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) for every cell of the Major TOM grid: terrain and its roughness, land, lake and vegetation cover, soil and vegetation types. One row per cell. Part of [Major TOM Climate](https://source.coop/major-tom/climate).

<img src="https://data.source.coop/major-tom/climate/ERA5-Static/figures/surface-height.png" alt="Surface height of the ERA5 model" width="100%">

## Source

| | |
|---|---|
| Product | [ERA5 reanalysis](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels), time-invariant fields |
| Provider | [Copernicus Climate Change Service (C3S)](https://climate.copernicus.eu), implemented by [ECMWF](https://www.ecmwf.int) |
| Kind | the fixed description of the Earth's surface that ERA5's weather model uses: terrain, land and lake cover, soil and vegetation types; it does not change over time |
| Accessed | [ARCO-ERA5](https://github.com/google-research/arco-era5) (Google Cloud, analysis-ready Zarr copy of ERA5) |
| Licence | CC BY 4.0 (the Climate Data Store's licence since 2 July 2025) |

## Coverage

| | |
|---|---|
| Cells | 5,113,745: the whole globe |
| Source grid | 0.25° (~28 km): one source pixel covers about 8 cells, which then share its value |

## Variables

| Column | Meaning | Units |
|---|---|---|
| `era5_z` | geopotential at the surface (÷ 9.80665 = height in m) | m² s⁻² |
| `era5_sdor` | standard deviation of orography (terrain roughness) | m |
| `era5_sdfor` | standard deviation of filtered subgrid orography | m |
| `era5_slor`, `era5_anor`, `era5_isor` | slope, angle and anisotropy of subgrid orography | –, radians, – |
| `era5_lsm` | land-sea mask (share of land) | 0–1 |
| `era5_cl`, `era5_dl`, `era5_lshf` | lake cover, lake depth, lake shape factor | 0–1, m, – |
| `era5_cvh`, `era5_cvl` | high and low vegetation cover | 0–1 |
| `era5_tvh`, `era5_tvl` | type of high and low vegetation (ECMWF classes) | class |
| `era5_slt` | soil type (ECMWF classes) | class |
| `era5_wmb` | model bathymetry (empty over land) | m |

**Class fields** (`era5_tvh`, `era5_tvl`, `era5_slt`) hold the class covering most of the cell, not a mean, as whole numbers. ERA5's 16-bit packed storage decodes codes with errors of about 10⁻⁴ (soil type 3 as 2.99991); these are rounded back to the code.

## Files

| File | Contents |
|---|---|
| `static.parquet` | one row per cell along the Hilbert curve (see the [top-level README](https://source.coop/major-tom/climate)), `grid_cell`, `grid_row_u`, `grid_col_r` and the columns above; 124.7 MB |
| `overviews/static.parquet` | one row per block of 4 × 4 cells, for maps of the whole globe: `block_row` = (`grid_row_u` + 1002) // 4, `block_col` = (`grid_col_r` + 2004) // 4, `n_cells`, each column's mean; the class fields take the block's most common class instead (ties: the lower code); 320,719 blocks, 8.9 MB |

```python
import polars as pl

static = pl.scan_parquet("https://data.source.coop/major-tom/climate/ERA5-Static/static.parquet").collect()
height = static.select("grid_cell", pl.col("era5_z") / 9.80665)                    # metres; .to_pandas() for pandas
here = static.filter((pl.col("grid_row_u") == 624) & (pl.col("grid_col_r") == -29))  # Loch Lomond, 624U_29L
```

With pandas: `pd.read_parquet(url, filesystem=fsspec.filesystem("https", cache_type="none"))` (fsspec otherwise reads 5 MiB past each range).

## Notes

- **Model fields.** These are the surface fields used by the ERA5 model at 0.25°: smoothed terrain and generalised land cover. For cell-scale detail, use Major TOM's DEM and land-cover datasets.
- **Use with ERA5 values.** A cell's ERA5 temperature refers to the model's terrain height (`era5_z`), which can differ from the true height of the place.

## Validation

One row per cell, no duplicates; `era5_wmb` is empty over land (28% of cells), every other field is complete.

## Licence and citation

Licensed CC BY 4.0. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

- Copernicus Climate Change Service (2018), ERA5 hourly data on single levels from 1940 to present, Copernicus Climate Change Service (C3S) Climate Data Store (CDS), doi:10.24381/cds.adbb2d47.
- Hersbach, H., et al. (2020), The ERA5 global reanalysis, Q. J. R. Meteorol. Soc., 146, 1999–2049, doi:10.1002/qj.3803.
- Carver, R. W., and A. Merose (2023), ARCO-ERA5: An Analysis-Ready Cloud-Optimized Reanalysis Dataset, 22nd Conf. on AI for Env. Science, Denver, CO, Amer. Meteo. Soc., 4A.1, https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842.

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
