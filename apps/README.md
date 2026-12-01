> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.

> **Review status:** not yet reviewed. First version 2026-11-02. Changed 2026-11-04: Raster Viewer and Climate Globe
> descriptions, Spaces and their SDKs, deployment, tests per app. 2026-11-27 (not yet reviewed): Spaces public; app text and Code links updated for the release. 2026-12-01 (not yet
> reviewed): variable themes and descriptions section; app table and test counts updated.

# Apps

Web apps for browsing Major TOM data. Each folder here is the code of one Hugging Face Space in the
[Major-TOM](https://huggingface.co/Major-TOM) organisation; GitHub is where they are edited. The apps are not part of
the installable `majortom` package.

| Folder | Space | What it shows | How it runs |
|---|---|---|---|
| `viewer/` | [MajorTOM-Core-Viewer](https://huggingface.co/spaces/Major-TOM/MajorTOM-Core-Viewer) | one Core sample at the map centre or found by a text prompt (SigLIP); Sentinel-2, Sentinel-1, DEM, AlphaEarth, VIIRS | Python server (Solara, Docker Space) |
| `climate-globe/` | [Climate-Globe](https://huggingface.co/spaces/Major-TOM/Climate-Globe) | Major TOM Climate (CPC, IMERG, CAMS, ERA5-Land, ERA5, ERA5-Static) on a 3D globe: monthly maps, normals, a cell's whole series from `by_cell/`; datasets as tiles, variables in a searchable list by theme with a one-line description each | static Space, reads source.coop |
| `raster-viewer/` | [Raster-Viewer](https://huggingface.co/spaces/Major-TOM/Raster-Viewer) | where each Core dataset has samples, on a 3D globe; the sample in a clicked cell (thumbnail, bands, composites, downloads); VIIRS Nighttime Light tiles; AlphaEarth embeddings as a PCA; Core-Weather at the acquisition (hourly ±24 h, daily ±30 d), any of its 287 variables added from a dialog | static Space, reads Hugging Face and source.coop |

## Static apps

`climate-globe/` and `raster-viewer/` have no server: plain HTML and JavaScript modules, libraries from jsDelivr at
pinned versions (MapLibre GL for the globe, hyparquet for Parquet). They read Parquet files over HTTP range
requests, so a click costs a few requests for the parts of a file it needs, not a download of the file. Both draw
their map tiles in the browser: each pixel is coloured by the Major TOM cell under it (`tiles.js`, the same in both).

```
panel or click -> Parquet footer (cached per file) -> the row groups or pages holding the cells -> values
  -> field on the (row, column) array of cells -> tiles.js: MapLibre tiles -> globe
```

Each app's README (its Space card) lists its files, flow and measured reads.

## Variable themes and descriptions

The Climate Globe's variable list and the Raster Viewer's "More variables" dialog group variables by theme and give
each a one-line description. Both come from one script, run by hand when variables or texts change:

```
ERA5, ERA5-Land columns: majortom/climate/era5_catalogue.py -> docs/evidence/era5_variables.py classify()
  -> THEME_LABELS (theme names), ABOUT (one text per THEMES group)
other columns (ERA5-Land only, CPC, IMERG, CAMS, Sentinel-5P): EXTRA in build_variables.py; GLOBE_ABOUT where the
  monthly meaning differs (CPC, IMERG)
  -> build_variables.py -> climate-globe/variables.json (294 variables: themes, datasets with count and README
                           "Kind" row, variables)
                        -> raster-viewer/variables.json (287 variables, from the Core-Weather schema on source.coop)
                        -> docs/evidence/app_variable_texts.md (each EXTRA text beside the README rows it restates)
```

`python apps/build_variables.py` (python-last or .venv311; reads two Parquet footers). It fails if a column has no
entry, if a number or unit in a text is missing from its source rows, or if an `ABOUT` or `THEME_LABELS` key matches
nothing. Review: `ABOUT` rewords the reviewed `THEMES` notes (approved 2026-12-01); the `EXTRA` texts were reviewed by
Miko on 2026-12-01 against `app_variable_texts.md`, which records a fingerprint of the reviewed texts and reverts to
"not reviewed" when they change.

## Deployment

`.github/workflows/apps-spaces.yml` runs on pushes to `main` and `refactor/v1` that touch `apps/**`, and by hand
("Run workflow", which uploads every app). Each app whose folder changed is uploaded to its Space (files added or
replaced, none deleted; `tests/`, `pytest.ini`, `__pycache__/` and `.gitignore` left out):

| Folder | Space | SDK |
|---|---|---|
| `apps/viewer` | `Major-TOM/MajorTOM-Core-Viewer` | Docker (Solara) |
| `apps/climate-globe` | `Major-TOM/Climate-Globe` | static |
| `apps/raster-viewer` | `Major-TOM/Raster-Viewer` | static |

The token is `HF_TOKEN` in the GitHub environment `hf-space`. Files that are not in git stay in the Space once uploaded:
`viewer/helpers/*.parquet` (local copies of the four Core metadata files) and `raster-viewer/footprints/` (built by `build_index.py`).

## Tests

| App | Test files | Command |
|---|---|---|
| `viewer/` | none | - |
| `climate-globe/` | `tests/test_app.py` (14 tests: headless Chromium, Playwright; reads source.coop) | `cd apps/climate-globe && pytest -m network` |
| `raster-viewer/` | `tests/test_app.py` (14 tests: headless Chromium; reads Hugging Face and source.coop; needs `footprints/` built) | `cd apps/raster-viewer && pytest -m network` |
| `raster-viewer/` | `tests/test_imports.py` (1 test: every local module is imported by `app.js`; no network) | `cd apps/raster-viewer && pytest tests/test_imports.py` |

`climate-globe/` and `raster-viewer/` each have their own `pytest.ini` (test path `tests`, marker `network`).
`.github/workflows/apps-tests.yml` runs the Climate Globe's tests on GitHub, on pushes and pull requests that touch
`apps/climate-globe/**`. The Raster Viewer's browser tests need `footprints/`, which is not in git, so they run where
it is built.
