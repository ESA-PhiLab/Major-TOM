"""The climate globe in a headless browser, reading the published data (network: source.coop and jsDelivr).

    a local static server for apps/climate-globe -> Chromium (Playwright, software WebGL)
      -> series: a globe month from overviews/, a zoomed month from series/
      -> a click at Loch Lomond (624U_29L): CPC normals and the whole by_cell/ series, against values in the files
      -> keys (left/right change the month, not the map), cursor off the globe, place names from zoom 5
      -> previews of the four curated variables (skipped where images/ is absent: the images are not in git)
      -> every source: its variable list (scales/<dataset>.json) and one more variable's July normals from
         climatology_overviews/
      -> ERA5: July normals, the Sahara's temperature under the cursor, another variable
      -> ERA5 at Loch Lomond: the whole by_cell/ series of era5_t2m (1,032 months), against values in the files;
         its 10-year window, moved by the ‹ button and by dragging; °C labels beside kelvin
      -> ERA5-Static: 16 fields, no month controls; globe from overviews/static.parquet, zoomed from static.parquet;
         surface height at Loch Lomond against the file; soil type as a class name, in the legend and the cell panel

    cd apps/climate-globe && pytest -m network        (needs `pip install pytest playwright && playwright install chromium`)
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.network

APP = Path(__file__).resolve().parents[1]
ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
LOCH_LOMOND = (-4.62, 56.10)
CURATED = [("cpc", "cpc_precip"), ("imerg", "imerg_precip"), ("cpc", "cpc_tmax"), ("cams", "cams_pm2p5")]
# per source: the variables in its dropdown and one besides the first, whose July normals are loaded
VARIABLES = {"cpc": (4, "cpc_gauges"), "imerg": (5, "imerg_quality"), "cams": (19, "cams_aod550"),
             "era5land": (49, "era5land_swvl1"), "era5": (201, "era5_tp")}
# ERA5-Static at Loch Lomond, from static.parquet: era5_z 1788.4923 m² s⁻² (182.37 m), era5_slt 1 (Coarse)
LOCH_LOMOND_Z = 1788.4923 / 9.80665


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=APP,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    yield f"http://127.0.0.1:{port}/index.html"
    server.terminate()


@pytest.fixture
def page(url):
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(args=ARGS)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_function("window.globe && globe.loaded()", timeout=60_000)
        yield page
        assert not errors, errors
        browser.close()


def pick(page, source, column=None):
    """Pick a source's tile in the panel and, optionally, one of its variables."""
    page.click(f".tile[data-source={source}]")
    page.wait_for_function(f"document.querySelector('.tile[data-source={source}]').getAttribute('aria-pressed') === 'true'")
    if column:
        choose(page, column)


def choose(page, column):
    """Pick a variable as a user does: open the list, search for its column name, click it."""
    page.click("#variable-button")
    page.fill("#variable-search", column)
    page.click(f".choice[data-column={column}]")
    assert page.is_hidden("#variable-list")


def listed(page):
    """How many variables the list holds (shown or folded under "N more")."""
    page.click("#variable-button")
    count = int(page.get_attribute("#variable-groups", "data-count"))
    page.keyboard.press("Escape")
    return count


def loaded(page, prefix, timeout=300_000):
    page.wait_for_function(f"(document.body.dataset.loaded || '').startsWith('{prefix}')", timeout=timeout)


def series(page):
    """Switch to the series read live: the tests that are not about previews do not need images/."""
    page.click("[data-mode=live]")
    loaded(page, "cpc:cpc_precip/live")


def at(page, lon, lat):
    """Screen position of a point on the globe."""
    return page.evaluate(f"(() => {{ const p = globe.project([{lon}, {lat}]); const r = globe.getCanvas()"
                         f".getBoundingClientRect(); return [p.x + r.left, p.y + r.top] }})()")


def test_series_month_and_cell(page):
    page.click("[data-mode=live]")
    loaded(page, "cpc:cpc_precip/live")
    page.wait_for_function("document.body.dataset.loaded.endsWith('/2')", timeout=300_000)    # globe: overview
    assert page.text_content("#stat-source").startswith("Parquet overview")
    page.evaluate(f"globe.jumpTo({{center: [{LOCH_LOMOND[0]}, {LOCH_LOMOND[1]}], zoom: 4}})")
    page.wait_for_function("document.body.dataset.loaded.endsWith('/0')", timeout=300_000)    # zoomed: series/
    page.mouse.click(*at(page, *LOCH_LOMOND))
    page.wait_for_function("document.getElementById('clim-stats').textContent.includes('requests')", timeout=120_000)
    assert page.text_content("#pick-cell") == "624U_29L"
    assert page.text_content("#clim-stats").startswith("Page index")             # rows 12 x rank, not row groups
    normals = page.evaluate("pickState().clim.mean")
    assert normals[0] == pytest.approx(122.892, abs=1e-3) and normals[6] == pytest.approx(78.631, abs=1e-3)
    page.click("#series-load")
    page.wait_for_function("document.getElementById('series-stats').textContent.startsWith('By cell:')", timeout=120_000)
    series = page.evaluate("pickState().series")
    assert len(series) == 564
    assert series[0] == pytest.approx(129.368, abs=1e-3)          # 1979-01, as in series/year=1979/01.parquet
    assert series[324] == pytest.approx(82.015, abs=1e-3)         # 2006-01


def test_keys_change_the_month_not_the_map(page):
    series(page)
    page.mouse.click(*at(page, 12, 22))                            # focus the map
    centre = page.evaluate("globe.getCenter().toArray()")
    month = page.text_content("#time-label")
    page.keyboard.press("ArrowLeft")
    page.wait_for_timeout(500)
    assert page.text_content("#time-label") != month
    assert page.evaluate("globe.getCenter().toArray()") == centre


def test_cursor_only_on_the_globe(page):
    series(page)
    page.mouse.move(*at(page, 10, 30))
    page.wait_for_timeout(300)
    assert page.text_content("#cursor-cell") != "–"
    page.mouse.move(20, 120)                                       # the space beside the globe
    page.wait_for_timeout(300)
    assert page.text_content("#cursor-cell") == "–"


def test_place_names_from_zoom_five(page):
    series(page)
    names = lambda: page.evaluate("[...document.querySelectorAll('#places .place span')].map(s => s.textContent)")
    assert names() == []                                           # globe scale: none
    page.evaluate("globe.jumpTo({center: [9.5, 46.3], zoom: 6})")
    page.wait_for_timeout(2000)
    shown = names()
    assert 10 <= len(shown) <= 80 and any(n.startswith("Mont Blanc") for n in shown)
    page.uncheck("#show-places")
    page.wait_for_timeout(500)
    assert names() == []


@pytest.mark.skipif(not (APP / "images").exists(), reason="preview images are not in git (build_images.py)")
def test_previews_of_curated_variables(page):
    loaded(page, "cpc:cpc_precip/preview")
    for source, column in CURATED:
        pick(page, source, column)
        loaded(page, f"{source}:{column}/preview")
        assert page.text_content("#stat-source") == "climatology image (PNG)"
        assert page.text_content("#status") == ""


@pytest.mark.parametrize("source", VARIABLES)
def test_every_source_lists_its_variables(page, source):
    count, column = VARIABLES[source]
    pick(page, source)
    assert listed(page) == count
    choose(page, column)
    loaded(page, f"{source}:{column}/preview")                                     # July normals, 4 x 4 blocks
    assert page.text_content("#stat-source").startswith("Parquet climatology overview")
    assert page.text_content("#status") == ""


def test_era5_variables_and_normals(page):
    pick(page, "era5")
    loaded(page, "era5:era5_t2m/preview")                                          # July normals, 4 x 4 blocks
    assert page.text_content("#stat-source").startswith("Parquet climatology overview")
    page.mouse.move(*at(page, 12, 22))                                             # Sahara in July
    page.wait_for_timeout(300)
    kelvin = float(page.text_content("#cursor-value").split()[0])
    assert 295 < kelvin < 320
    choose(page, "era5_tp")
    loaded(page, "era5:era5_tp/preview")
    assert page.text_content("#status") == ""


def test_era5_series_by_cell(page):
    pick(page, "era5")
    loaded(page, "era5:era5_t2m/preview")
    page.evaluate(f"globe.jumpTo({{center: [{LOCH_LOMOND[0]}, {LOCH_LOMOND[1]}], zoom: 4}})")
    page.wait_for_timeout(1000)
    page.mouse.click(*at(page, *LOCH_LOMOND))
    page.wait_for_function("document.getElementById('clim-stats').textContent.includes('requests')", timeout=120_000)
    assert page.text_content("#pick-cell") == "624U_29L"
    assert page.is_hidden("#series-monthly")                       # no 2.96 GB comparison for ERA5
    page.click("#series-load")
    page.wait_for_function("document.getElementById('series-stats').textContent.startsWith('By cell:')", timeout=180_000)
    series = page.evaluate("pickState().series")
    assert len(series) == 1032
    assert series[0] == pytest.approx(271.4074, abs=1e-3)         # 1940-01 K, as in series/year=1940/01.parquet
    assert series[792] == pytest.approx(277.2308, abs=1e-3)       # 2006-01
    shown = lambda: [int(y) for y in page.text_content("#series-window").split("–")]   # noqa: E731
    first, last = shown()
    assert last - first == 9                                       # a 10-year window
    assert "°C" in page.text_content("#chart-series")             # kelvin, also labelled in °C
    page.click("#series-prev")
    assert shown()[0] == max(1940, first - 5)
    box = page.locator("#chart-series").bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.3, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.8, y, steps=8)    # drag right: earlier years
    page.mouse.up()
    assert shown()[0] < max(1940, first - 5) or shown()[0] == 1940


def test_era5_static_fields_and_classes(page):
    pick(page, "era5static")
    assert listed(page) == 16
    loaded(page, "era5static:era5_z/")
    page.wait_for_function("document.body.dataset.loaded.endsWith('/2')", timeout=120_000)   # globe: blocks
    assert page.is_hidden("#month-section") and page.is_hidden("#source-section")
    assert page.text_content("#stat-source").startswith("Parquet overview")
    page.evaluate(f"globe.jumpTo({{center: [{LOCH_LOMOND[0]}, {LOCH_LOMOND[1]}], zoom: 4}})")
    page.wait_for_function("document.body.dataset.loaded.endsWith('/0')", timeout=300_000)   # zoomed: static.parquet
    page.mouse.click(*at(page, *LOCH_LOMOND))
    assert page.text_content("#pick-cell") == "624U_29L"
    value = page.evaluate(f"globe && window.fieldAt({LOCH_LOMOND[0]}, {LOCH_LOMOND[1]})")
    assert value == pytest.approx(LOCH_LOMOND_Z, abs=1e-2)
    assert "182 m" in page.text_content("#clim-title")
    choose(page, "era5_slt")
    loaded(page, "era5static:era5_slt/")
    page.wait_for_function("document.getElementById('clim-title').textContent.includes('Coarse (1)')", timeout=60_000)
    assert page.eval_on_selector_all("#legend-classes li", "l => l.length") == 7
    assert page.is_hidden("#legend-bar")
    assert page.text_content("#status") == ""


def test_variable_list_by_theme(page):
    """ERA5's list: themes in order with counts, long themes folded, search across themes, the description line."""
    pick(page, "era5")
    loaded(page, "era5:era5_t2m/preview")
    assert page.text_content("#variable-about") == "Air temperature and dew point 2 m above the ground"
    assert page.text_content("#variable-count") == "· 201 in ERA5"
    page.click("#variable-button")
    themes = page.eval_on_selector_all(".theme", "t => t.map(e => e.textContent)")
    assert themes[0] == "Temperature and humidity near the ground (3)"
    assert "Wind (9)" in themes
    wind = lambda: page.eval_on_selector_all(  # noqa: E731
        ".choice", "c => c.filter(e => ['era5_u10', 'era5_v10', 'era5_u100', 'era5_v100', 'era5_u10n', 'era5_v10n',"
        " 'era5_i10fg', 'era5_dwi', 'era5_wind'].includes(e.dataset.column)).length")
    assert wind() == 4                                                  # folded: four, then "5 more"
    first = page.eval_on_selector_all(".choice", "c => c.map(e => e.dataset.column)")
    assert first.index("era5_u10") < first.index("era5_u100")         # basic 10 m wind first
    page.click(".more:text('5 more')")
    assert wind() == 9
    page.fill("#variable-search", "snow")
    shown = page.eval_on_selector_all(".theme", "t => t.map(e => e.textContent)")
    assert "Snow (11)" in shown                       # with other themes whose names or notes mention snow
    snow = ["era5_sf", "era5_sd", "era5_rsn", "era5_asn", "era5_smlt", "era5_es", "era5_tsn", "era5_csf",
            "era5_lsf", "era5_csfr", "era5_lssfr"]
    assert all(page.is_visible(f".choice[data-column={c}]") or page.query_selector(f".choice[data-column={c}]")
               for c in snow)                         # all 11, unfolded while searching
    page.keyboard.press("Escape")
    assert page.is_hidden("#variable-list")
