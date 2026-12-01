"""Theme and one-line description of every variable the two apps can show, written next to each app.

    ERA5 and ERA5-Land columns: majortom/climate/era5_catalogue.py (ERA5_ALL, ERA5_STATIC: short name -> ARCO name)
      -> docs/evidence/era5_variables.py classify() (ARCO name -> theme, note) -> THEME_LABELS, ABOUT (note -> text)
    other columns (ERA5-Land only, CPC, IMERG, CAMS, Sentinel-5P): EXTRA below
      -> climate-globe/variables.json  {themes, datasets: {count, kind}, variables: {column: {theme, about}}}, the
         columns of scales/<dataset>.json; kind: the "Kind" row of each dataset README
      -> raster-viewer/variables.json  {column: {source, theme, name, unit, about, hourly, daily}}, the columns of
         one day of Core-Weather on source.coop (two Parquet footers, a few hundred KB); daily columns
         (<column>_mean, _sum, _min, _max, _mode) listed under their hourly column; ordered by source, then theme
    fails if any column has no entry, or if check() finds a problem
    -> docs/evidence/app_variable_texts.md: each hand-written entry beside the documentation lines it rests on, for review

    python apps/build_variables.py        (python-last or .venv311: needs fsspec, pyarrow; a few seconds)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

APPS = Path(__file__).resolve().parent
REPO = APPS.parent
WEATHER = "https://data.source.coop/major-tom/core-weather/{table}/year=2022/2022-08-10.parquet"
NOT_VARIABLES = re.compile(r"^(grid_cell|acquired|step_[hd]|era5_land)$|_(valid|start)$")
STAT = re.compile(r"_(mean|sum|min|max|mode)$")
SOURCES = {"era5": "ERA5", "era5land": "ERA5-Land", "cams": "CAMS", "imerg": "IMERG", "cpc": "CPC", "s5p": "Sentinel-5P"}
DOCS = REPO / "docs" / "datasets"
README = {"cpc": "climate/CPC-Monthly.md", "imerg": "climate/IMERG-Monthly.md", "cams": "climate/CAMS-Monthly.md",
          "era5land": "climate/ERA5Land-Monthly.md"}                 # monthly README with a row per column
WEATHER_ROWS = {"cpc": "CPC", "imerg": "IMERG", "cams": "CAMS EAC4", "era5land": "ERA5-Land", "s5p": "Sentinel-5P"}
REVIEW = REPO / "docs" / "evidence" / "app_variable_texts.md"
# The review of the hand-written texts: who, when, and a fingerprint of EXTRA and GLOBE_ABOUT as reviewed. Any later
# edit changes the fingerprint and the review file says "not reviewed" again.
REVIEWED = ("Miko", "2026-12-01", "6e1ad0ba8b4b")
NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.:]\d+)?")    # in a description: not the 5 of ERA5
ANY_NUMBER = re.compile(r"\d+(?:[.:]\d+)?")              # in the documentation: the 1 of PM1 counts
# numbers in ABOUT that the group's note and variable names do not spell out, with where they come from
NUMBER_OK = {"0": "0 °C: the zero degree level and supercooled (below freezing) water"}


def load(path: Path):
    """A module from a file outside any package (the generated catalogue, the evidence script)."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EV = load(REPO / "docs/evidence/era5_variables.py")
CAT = load(REPO / "majortom/climate/era5_catalogue.py")

# column -> (theme, about, name, unit); name and unit as published, used by the Raster Viewer
EXTRA = {
    "era5land_snowc": ("Snow", "Share of the cell covered by snow", "snow cover", "%"),
    "era5land_sde": ("Snow", "Depth of the snow, in metres", "snow depth", "m"),
    "era5land_evabs": ("Heat, water and wind exchange at the surface", "Water evaporating from bare soil",
                       "evaporation from bare soil", "m of water equivalent"),
    "era5land_evaow": ("Heat, water and wind exchange at the surface",
                       "Water evaporating from open water surfaces, excluding oceans",
                       "evaporation from open water surfaces excluding oceans", "m of water equivalent"),
    "era5land_evatc": ("Heat, water and wind exchange at the surface", "Water evaporating from the top of the canopy",
                       "evaporation from the top of canopy", "m of water equivalent"),
    "era5land_evavt": ("Heat, water and wind exchange at the surface", "Water released by vegetation (transpiration)",
                       "evaporation from vegetation transpiration", "m of water equivalent"),
    "cpc_precip": ("Precipitation", "Daily rainfall measured by rain gauges", "precipitation", "mm"),
    "cpc_tmax": ("Temperature", "Daily maximum temperature from weather stations", "daily maximum temperature", "°C"),
    "cpc_tmin": ("Temperature", "Daily minimum temperature from weather stations", "daily minimum temperature", "°C"),
    "cpc_gauges": ("Data quality", "Rain gauges counted in the 1.5° × 1.5° around the cell, averaged over the month's days",
                   "rain gauges near the cell", "gauges"),
    "imerg_precip": ("Precipitation", "Rainfall estimated from a constellation of satellites", "precipitation", "mm"),
    "imerg_liquid": ("Precipitation", "Probability that the precipitation was liquid",
                     "probability of liquid precipitation", "%"),
    "imerg_error": ("Data quality", "Random error of the merged satellite-gauge estimate", "random error", "mm h⁻¹"),
    "imerg_gauge_weight": ("Data quality", "Weight of rain gauges relative to the satellite estimate", "gauge weight", "%"),
    "imerg_quality": ("Data quality", "Quality index of the precipitation, in equivalent gauges per 2.5° box",
                      "quality index", "equivalent gauges"),
    **{f"cams_pm{s}": ("Particulate matter", f"Particulate matter below {n} µm at the surface (air quality)",
                       f"particulate matter below {n} µm", "kg m⁻³") for s, n in (("1", "1"), ("2p5", "2.5"), ("10", "10"))},
    "cams_aod550": ("Aerosols", "Total aerosol optical depth at 550 nm", "aerosol optical depth at 550 nm", "dimensionless"),
    **{f"cams_aod550_{t}": ("Aerosols", f"Aerosol optical depth at 550 nm of {n} only",
                            f"aerosol optical depth at 550 nm, {n}", "dimensionless")
       for t, n in (("dust", "dust"), ("seasalt", "sea salt"), ("bc", "black carbon"), ("om", "organic matter"),
                    ("sulphate", "sulphate"))},
    **{f"cams_tc_{g}": ("Gases in the air column", f"Total column of {n}", f"total column of {n}", "kg m⁻²")
       for g, n in (("no2", "NO₂"), ("o3", "O₃"), ("co", "CO"), ("so2", "SO₂"), ("hcho", "formaldehyde"),
                    ("ch4", "methane"))},
    **{f"cams_{g}": ("Gases near the ground", f"{n} at the lowest model level, near the surface (air quality)",
                     f"{n} mass mixing ratio at the lowest model level", "kg kg⁻¹")
       for g, n in (("no2", "NO₂"), ("o3", "O₃"), ("co", "CO"), ("so2", "SO₂"), ("hcho", "Formaldehyde"))},
    **{f"s5p_{g}": ("Gases from Sentinel-5P", f"{n} measured from orbit once a day around 13:30 local time; gaps under cloud",
                    n, unit_)
       for g, n, unit_ in (("no2", "NO₂", "mol m⁻²"), ("co", "CO", "mol m⁻²"), ("o3", "O₃", "mol m⁻²"),
                           ("so2", "SO₂", "mol m⁻²"), ("hcho", "Formaldehyde", "mol m⁻²"), ("ch4", "Methane", "ppb"))},
    "s5p_aer_ai": ("Gases from Sentinel-5P", "Aerosol index measured from orbit once a day around 13:30 local time; "
                   "gaps under cloud", "aerosol index", "–"),
}
# The Climate Globe shows monthly values; where the monthly meaning differs from the daily one above, its own text
GLOBE_ABOUT = {
    "cpc_precip": "Total precipitation in the month from rain gauges (sum of daily totals)",
    "cpc_tmax": "Mean of the daily maximum temperature from weather stations",
    "cpc_tmin": "Mean of the daily minimum temperature from weather stations",
    "imerg_precip": "Mean precipitation rate over the month, estimated from a constellation of satellites",
}


def unit(arco_units: str) -> str:
    """ARCO units to the README style: m s**-1 -> m s⁻¹, (0 - 1) -> 0–1."""
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return re.sub(r"\*\*(-?\d+)", lambda m: m[1].translate(sup), arco_units).replace("(0 - 1)", "0–1")


def era5_entries() -> dict[str, tuple[str, str, str, str]]:
    """ERA5 short name -> (theme, about, name, unit), from the catalogue, classify(), THEME_LABELS and ABOUT."""
    catalogue = {**CAT.ERA5_ALL, **CAT.ERA5_STATIC}                   # time series and fixed fields (ERA5-Static)
    names = [arco for arco, _ in catalogue.values()]
    named = [v for groups in EV.THEMES.values() for _, _, vs in groups for v in vs]
    groups = EV.classify(sorted(set(names) | set(named)))
    out = {}
    for short, (arco, units) in catalogue.items():
        theme, _rec, note = groups[arco]
        out[short] = (EV.THEME_LABELS.get(theme, theme), EV.ABOUT[note], arco.replace("_", " "), unit(units))
    return out


def entry(column: str, era5: dict) -> tuple[str, str, str, str]:
    """(theme, about, name, unit) of one column; ERA5-Land columns take the ERA5 entry of the same short name."""
    if column in EXTRA:
        return EXTRA[column]
    prefix, short = column.split("_", 1)
    if prefix in ("era5", "era5land") and short in era5:
        return era5[short]
    raise KeyError(f"{column}: no theme or description; add it to EXTRA")


def theme_order() -> list[str]:
    """Themes in the order of THEMES, then the EXTRA themes in order of appearance."""
    order = [EV.THEME_LABELS.get(t, t) for t in EV.THEMES]
    return order + [t for t in dict.fromkeys(e[0] for e in EXTRA.values()) if t not in order]


def kind(dataset: str) -> str:
    """The "Kind" row of a Climate dataset README: what the dataset is, in one line."""
    rows = [cells(line) for line in (DOCS / "climate" / f"{dataset}.md").read_text().splitlines()
            if line.startswith("| Kind |")]
    return rows[0][1]


def globe(era5: dict) -> dict:
    """{themes: heading order, datasets: {dataset: {count, kind}}, variables: {column: {theme, about}}}."""
    variables, datasets = {}, {}
    for path in sorted((APPS / "climate-globe" / "scales").glob("*.json")):
        columns = json.loads(path.read_text())["variables"]
        datasets[path.stem] = {"count": len(columns), "kind": kind(path.stem)}
        for column in columns:
            theme, about, *_ = entry(column, era5)
            variables[column] = {"theme": theme, "about": GLOBE_ABOUT.get(column, about)}
    used = {v["theme"] for v in variables.values()}
    themes = [t for t in theme_order() if t in used]
    # within a theme, the order of the groups in THEMES (then EXTRA): the basic variables first, e.g. 10 m wind
    group = {text: i for i, text in enumerate([*EV.ABOUT.values(), *(e[1] for e in EXTRA.values())])}
    rank = lambda c: (themes.index(variables[c]["theme"]), group.get(entry(c, era5)[1], len(group)))  # noqa: E731
    variables = {c: variables[c] for c in sorted(variables, key=rank)}          # sorted() keeps file order in a group
    return {"themes": themes, "datasets": datasets, "variables": variables}


def raster(era5: dict) -> dict:
    fs = fsspec.filesystem("https", cache_type="none")
    tables = {t: [c for c in pq.ParquetFile(fs.open(WEATHER.format(table=t))).schema_arrow.names
                  if not NOT_VARIABLES.search(c)] for t in ("hourly", "daily")}
    out: dict[str, dict] = {}
    for column in tables["hourly"]:
        out[column] = {"hourly": True, "daily": []}
    for column in tables["daily"]:
        base = STAT.sub("", column)
        base = base if base in out or base in EXTRA or base.split("_", 1)[1] in era5 else column
        out.setdefault(base, {"hourly": False, "daily": []})["daily"].append(column)
    rank = {t: i for i, t in enumerate(theme_order())}
    for column, value in out.items():
        theme, about, name, units = entry(column, era5)
        value.update(source=SOURCES[column.split("_", 1)[0]], theme=theme, name=name, unit=units, about=about)
    order = list(SOURCES.values())
    group = {text: i for i, text in enumerate([*EV.ABOUT.values(), *(e[1] for e in EXTRA.values())])}
    keys = sorted(out, key=lambda c: (order.index(out[c]["source"]), rank[out[c]["theme"]],
                                      group.get(out[c]["about"], len(group)), list(out).index(c)))   # as in globe()
    return {c: {k: out[c][k] for k in ("source", "theme", "name", "unit", "about", "hourly", "daily")} for c in keys}


def cells(line: str) -> list[str]:
    """The cells of one Markdown table row."""
    return [c.strip() for c in line.strip().strip("|").split(" | ")]


def monthly_row(column: str) -> list[str] | None:
    """The column's row in its monthly README (a grouped row counts), as cells, or None."""
    prefix, rest = column.split("_", 1)
    if prefix not in README:
        return None
    tail = f"`_{rest.rsplit('_', 1)[-1]}`"
    rows = [line for line in (DOCS / README[prefix]).read_text().splitlines() if line.startswith("| `")
            and (f"`{column}`" in line or (tail in line and f"`{prefix}_" in line))]
    return cells(rows[0]) if rows else None


def weather_rows(prefix: str) -> list[list[str]]:
    """The source's rows in the Core-Weather README: its Sources table row (what it contains) and its Columns
    table row (which columns, in which units). Licence and access rows are left out."""
    name, out = WEATHER_ROWS[prefix], []
    for line in (DOCS / "Core-Weather.md").read_text().splitlines():
        row = cells(line) if line.startswith("|") else []
        if len(row) > 1 and name in row[0] and (row[1] in ("reanalysis", "satellite", "rain gauges")
                                                or f"(`{prefix}_`)" in row[0]):
            out.append(row)
    return out


def source_text(column: str) -> str:
    """All documentation text an EXTRA entry is checked against."""
    rows = [monthly_row(column) or []] + weather_rows(column.split("_", 1)[0])
    return " ".join(" ".join(row) for row in rows)


def check() -> list[str]:
    """Problems with the hand-written text: a number or unit its documentation lines do not contain; an ABOUT text
    whose numbers are not in its theme's notes or variable names; ABOUT or THEME_LABELS keys that match nothing;
    one text given to two groups."""
    problems = []
    texts = [(c, about) for c, (_, about, _, _) in EXTRA.items()] + list(GLOBE_ABOUT.items())
    for column, about in texts:
        text = source_text(column)
        if not text:
            problems.append(f"{column}: no documentation line found")
        if missing := set(NUMBER.findall(about)) - set(ANY_NUMBER.findall(text)):
            problems.append(f"{column}: {sorted(missing)} not in its documentation lines")
    problems += [f"GLOBE_ABOUT: {c} is not in EXTRA" for c in GLOBE_ABOUT if c not in EXTRA]
    for column, (_theme, _about, _name, units) in EXTRA.items():
        text = source_text(column)
        if units != "–" and units not in text:
            problems.append(f"{column}: unit {units!r} not in its documentation lines")
    theme_text = {t: " ".join(f"{note} {' '.join(names)}" for _, note, names in groups).replace("_", " ")
                  for t, groups in EV.THEMES.items()}
    notes = {note: theme_text[t] for t, groups in EV.THEMES.items() for _, note, _ in groups}   # a theme's notes
    # and names: "soil temperature at the same depths" takes its depths from the soil water note
    for note, about in EV.ABOUT.items():
        if note not in notes:
            problems.append(f"ABOUT: {note!r} is no note in THEMES")
        elif missing := set(NUMBER.findall(about)) - set(ANY_NUMBER.findall(notes[note])) - set(NUMBER_OK):
            problems.append(f"ABOUT {about!r}: {sorted(missing)} not in its theme's notes or variable names")
    problems += [f"THEME_LABELS: {t!r} is no theme" for t in EV.THEME_LABELS if t not in EV.THEMES]
    texts = list(EV.ABOUT.values())
    problems += [f"ABOUT: {t!r} given to two groups" for t in set(texts) if texts.count(t) > 1]
    return problems


STOP = {"the", "of", "in", "at", "a", "an", "and", "or", "from", "by", "per", "only", "its", "over", "to", "near"}


def new_words(text: str, column: str) -> list[str]:
    """Words of a text that appear in none of its source rows (plurals and case ignored)."""
    source = source_text(column).lower()
    words = re.findall(r"[A-Za-z][A-Za-z-]+", text)
    return [w for w in dict.fromkeys(words) if w.lower() not in STOP and w.lower().rstrip("s") not in source]


def fingerprint() -> str:
    """First 12 hex digits of the SHA-256 of EXTRA and GLOBE_ABOUT."""
    return hashlib.sha256(json.dumps([EXTRA, GLOBE_ABOUT], ensure_ascii=False).encode()).hexdigest()[:12]


def review() -> None:
    """The review file: one table row per EXTRA entry beside its monthly README row, then each source's
    Core-Weather README rows once, then the theme names."""
    esc = lambda text: text.replace("|", "\\|")
    who, when, reviewed = REVIEWED
    status = (f"reviewed ({who}, {when}; texts fingerprint {reviewed})" if reviewed == fingerprint()
              else f"not reviewed (texts changed since the review by {who}, {when})")
    out = ["> **CLAUDE-GENERATED DOCUMENT** — automated LLM-generated content. Verify before relying on it.", "",
           f"> **Review status:** {status}. Generated by `apps/build_variables.py`; edit `EXTRA` there, not here.", "",
           "# App variable texts: hand-written entries and their sources", "",
           f"The {len(EXTRA)} entries of `EXTRA` (columns without an ERA5 group). Each row shows the text the apps "
           "show and the README row it was written from; the Core-Weather rows of each source follow once below. The "
           "build fails if a number or unit in an entry is missing from those rows. ERA5 texts come from `ABOUT` in "
           "`docs/evidence/era5_variables.py` (rewordings of the reviewed notes) and are not repeated here.", "",
           "\"Not in the sources\" lists the words of each text that appear in none of its source rows: the "
           "places where the text says more than the documentation, to read first.", "",
           "## Entries", "",
           "| Column | Shown in the apps | Not in the sources | Unit | Monthly README row |", "|---|---|---|---|---|"]
    rows = [(f"`{c}`", about, units, c) for c, (_, about, _, units) in EXTRA.items()]
    rows += [(f"`{c}` (Climate Globe)", about, "", c) for c, about in GLOBE_ABOUT.items()]
    for label, about, units, column in rows:
        row = monthly_row(column)
        readme = f"{esc(row[1])} ({esc(row[2])})" if row else "none: see the Core-Weather rows below"
        out.append(f"| {label} | {esc(about)} | {', '.join(new_words(about, column)) or '–'} | {esc(units)} | {readme} |")
    out += ["", "## Core-Weather README rows, by source", "", "| Source | Row |", "|---|---|"]
    for prefix in dict.fromkeys(c.split("_", 1)[0] for c in EXTRA):
        out += [f"| {SOURCES[prefix]} | {esc(' — '.join(c for c in row if c not in ('', '—')))} |"
                for row in weather_rows(prefix)]
    out += ["", "## Theme names", "", "| In THEMES | Shown in the apps |", "|---|---|",
            *[f"| {a} | {b} |" for a, b in EV.THEME_LABELS.items()], ""]
    REVIEW.write_text("\n".join(out))


def main() -> None:
    problems = check()
    if problems:
        raise SystemExit("\n".join(["build_variables: fix before building:", *problems]))
    review()
    era5 = era5_entries()
    for app, out in (("climate-globe", globe(era5)), ("raster-viewer", raster(era5))):
        path = APPS / app / "variables.json"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
        table = out.get("variables", out)
        print(f"{path.relative_to(REPO)}: {len(table)} variables, {len({v['theme'] for v in table.values()})} themes")


if __name__ == "__main__":
    main()
