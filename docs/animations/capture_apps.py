"""Screen recordings of the two public apps, for the intro animation's app scenes.

    per app and layout (wide 1600 x 900, square 1000 x 1000):
      public Space page (static, *.static.hf.space) in headless Chromium (Playwright, software WebGL, as the app tests)
        -> scripted steps: wait for the first view, fly to Loch Lomond, click the cell, wait for what the click loads
        -> Playwright's video of the page (.webm) + steps.json: each step's time from page creation and, for clicks,
           its screen position (headless video has no pointer; the animation draws one there), in page px
      raster: its last steps scroll the weather panel to the top and log the charts' box ("weather box"), which the
        animation zooms into (about 1.2x: the recording stays sharp; Playwright's video does not record above
        device scale 1, it pads the frame instead)
      -> DATA/app-<app>-<layout>.webm, DATA/app-<app>-<layout>.json

    The apps read the published data live (source.coop, Hugging Face), so waits in the video are real load times.

    python docs/animations/capture_apps.py [globe|raster] [wide|square]      (Slurm CPU job; default: all four)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

DATA = Path("/data/Major-TOM/animations/intro-v2/data")
URLS = {"globe": "https://major-tom-climate-globe.static.hf.space/index.html",
        "raster": "https://major-tom-raster-viewer.static.hf.space/index.html"}
VIEWPORTS = {"wide": (1600, 900), "square": (1000, 1000)}
ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]   # as apps/*/tests
LOCH_LOMOND = (-4.62, 56.10)                                                                  # 624U_29L


class Steps:
    """Times of the scripted steps, in seconds from page creation (when Playwright's video starts)."""

    def __init__(self) -> None:
        self.t0, self.log = time.perf_counter(), []

    def mark(self, name: str, **where) -> None:
        self.log.append({"step": name, "t": round(time.perf_counter() - self.t0, 3), **where})
        print(self.log[-1], flush=True)


def at(page: Page, lon: float, lat: float) -> tuple[float, float]:
    """Screen position of a point on the globe (as apps/*/tests/test_app.py)."""
    return tuple(page.evaluate(f"(() => {{ const p = globe.project([{lon}, {lat}]); const r = globe.getCanvas()"
                               f".getBoundingClientRect(); return [p.x + r.left, p.y + r.top] }})()"))


def click_cell(page: Page, steps: Steps) -> None:
    x, y = at(page, *LOCH_LOMOND)
    steps.mark("click cell", x=x, y=y)
    page.mouse.click(x, y)


def click_element(page: Page, steps: Steps, selector: str, name: str) -> None:
    """Scroll the element into view first, so the logged position is where the click lands."""
    page.locator(selector).scroll_into_view_if_needed()
    page.wait_for_timeout(300)
    box = page.locator(selector).bounding_box()
    steps.mark(name, x=box["x"] + box["width"] / 2, y=box["y"] + box["height"] / 2)
    page.click(selector)


def fly(page: Page, steps: Steps, zoom: float) -> None:
    """A visible flight to Loch Lomond (3 s), then wait until the map has settled."""
    steps.mark("fly")
    page.evaluate(f"globe.flyTo({{center: [{LOCH_LOMOND[0]}, {LOCH_LOMOND[1]}], zoom: {zoom}, duration: 3000}})")
    page.wait_for_timeout(3200)
    page.wait_for_function("globe.loaded()", timeout=120_000)


def globe(page: Page, steps: Steps) -> None:
    """Climate Globe: CPC precipitation on the globe -> series read live from Parquet (not the images) ->
    Loch Lomond -> the cell's normals -> its whole series."""
    page.wait_for_function("window.globe && globe.loaded() && (document.body.dataset.loaded || '').startsWith('cpc:')",
                           timeout=300_000)
    page.wait_for_function("loadsUnderWay() === 0", timeout=300_000)
    steps.mark("first view")
    page.wait_for_timeout(1000)
    click_element(page, steps, "[data-mode=live]", "click live")                  # Series · Parquet, read live
    page.wait_for_function("(document.body.dataset.loaded || '').startsWith('cpc:cpc_precip/live')"
                           " && document.body.dataset.loaded.endsWith('/2')", timeout=300_000)   # globe: overview
    page.wait_for_function("loadsUnderWay() === 0", timeout=300_000)
    steps.mark("live globe")
    page.wait_for_timeout(1500)
    fly(page, steps, 4)
    page.wait_for_function("document.body.dataset.loaded.endsWith('/0') && loadsUnderWay() === 0", timeout=300_000)
    steps.mark("settled")
    page.wait_for_timeout(800)
    click_cell(page, steps)
    page.wait_for_function("document.getElementById('clim-stats').textContent.includes('requests')", timeout=120_000)
    steps.mark("normals shown")
    page.wait_for_timeout(1500)
    click_element(page, steps, "#series-load", "click series")
    page.wait_for_function("document.getElementById('series-stats').textContent.startsWith('By cell:')",
                           timeout=120_000)
    steps.mark("series shown")
    page.wait_for_timeout(3000)
    steps.mark("end")


def raster(page: Page, steps: Steps) -> None:
    """Raster Viewer: Sentinel-2 coverage -> Loch Lomond -> the cell's sample -> Core-Weather at the acquisition."""
    page.wait_for_function("window.globe && globe.loaded() && document.body.dataset.loaded === 'S2L2A'",
                           timeout=300_000)
    steps.mark("first view")
    page.wait_for_timeout(1500)
    fly(page, steps, 6)
    steps.mark("settled")
    page.wait_for_timeout(800)
    click_cell(page, steps)
    page.wait_for_function("(() => { const t = document.getElementById('thumb'); return !t.hidden && t.complete"
                           " && t.naturalWidth > 0 })()", timeout=120_000)
    steps.mark("thumbnail shown")
    page.wait_for_function("document.getElementById('wx-stats').textContent.startsWith('Core-Weather:')",
                           timeout=120_000)
    steps.mark("weather shown")
    page.wait_for_timeout(2500)
    # the weather panel to the top of the side panel, then the box of its hourly and daily charts (page px)
    page.evaluate("document.getElementById('weather').scrollIntoView({behavior: 'smooth', block: 'start'})")
    steps.mark("scroll to weather")
    page.wait_for_timeout(1500)
    a, b = page.locator("#wx-hourly").bounding_box(), page.locator("#wx-daily").bounding_box()
    steps.mark("weather box", x=a["x"], y=a["y"], w=max(a["width"], b["width"]), h=b["y"] + b["height"] - a["y"])
    page.wait_for_timeout(4500)
    steps.mark("end")


def capture(app: str, layout: str) -> None:
    w, h = VIEWPORTS[layout]
    tmp = Path(tempfile.mkdtemp(prefix=f"video-tmp-{app}-{layout}-", dir=DATA))   # fresh per run
    with sync_playwright() as p:
        browser = p.chromium.launch(args=ARGS)
        context = browser.new_context(viewport={"width": w, "height": h}, record_video_dir=str(tmp),
                                      record_video_size={"width": w, "height": h})
        page = context.new_page()
        steps = Steps()                                       # video starts with the page
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URLS[app])
        {"globe": globe, "raster": raster}[app](page, steps)
        video = Path(page.video.path())
        context.close()                                       # writes the video
        browser.close()
    video.rename(DATA / f"app-{app}-{layout}.webm")
    tmp.rmdir()
    (DATA / f"app-{app}-{layout}.json").write_text(json.dumps(
        {"url": URLS[app], "viewport": [w, h], "captured": time.strftime("%Y-%m-%d %H:%M"), "errors": errors,
         "steps": steps.log}, indent=1) + "\n")
    print(app, layout, "done", DATA / f"app-{app}-{layout}.webm", "errors:", errors, flush=True)


if __name__ == "__main__":
    apps = [a for a in sys.argv[1:] if a in URLS] or list(URLS)
    layouts = [a for a in sys.argv[1:] if a in VIEWPORTS] or list(VIEWPORTS)
    for app in apps:
        for layout in layouts:
            capture(app, layout)
