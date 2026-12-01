// The page: a MapLibre globe whose data layer is drawn in the browser, a panel to pick layer, source and month.
//
//   panel (layer, source, month) -> load: preview image or live Parquet (data.js), cached per month
//     -> field (tiles.js) -> new tile URL version -> MapLibre requests tiles -> renderTile -> globe
//   cursor -> cell under it -> outline on the globe + name, position and value in the panel
//   every load -> bytes, requests, read and draw time in the panel (the test this version is for)

import * as maplibregl from 'https://cdn.jsdelivr.net/npm/maplibre-gl@6.14.0/dist/maplibre-gl.mjs'
import { feature } from 'https://cdn.jsdelivr.net/npm/topojson-client@3.1.0/+esm'
import { SOURCES, SOURCE_COOP, cellRow, loadByCellSeries, loadCellClimatology, loadCellSeries, loadNormalsOverview,
  loadMeta, loadOverviewMonth, loadPreview, loadSeries, loadStatic, loadVariables, variableLayer } from './data.js'
import { lineChart, plotShare } from './charts.js'
import { placeLabels } from './labels.js'
import { RAMPS, drawBar, makeScale } from './scales.js'
import { cellAt, gridField, imageField, renderTile } from './tiles.js'

const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October',
  'November', 'December']
const $ = id => document.getElementById(id)

// per source: its variables (scales/<dataset>.json, loaded when first picked) and the column picked in it
const variables = { [SOURCES[0].id]: await loadVariables(SOURCES[0]) }
const meta = await loadMeta()                            // themes, dataset counts and kinds, descriptions
const picked = Object.fromEntries(SOURCES.map(s => [s.id, s.column]))
const state = { layer: variableLayer(SOURCES[0], variables[SOURCES[0].id], SOURCES[0].column), mode: 'preview', step: 6,
  field: null, version: 0, loading: 0, direction: 1 }
const cache = new Map()                                  // "<layer>/<mode>/<step>/<level>" -> loaded field, last 8
const pending = new Map()                                // same keys -> loads under way (shown or ahead)

// ---- map ---------------------------------------------------------------------------------------------------

const EMPTY = { pixel: (lon, lat, out, o) => { out[o + 3] = 0 } }       // before the first layer has loaded
maplibregl.addProtocol('mt', async params => {
  const [z, x, y] = params.url.split('/').slice(-3).map(Number)
  return { data: await renderTile(state.field ?? EMPTY, z, x, y) }
})

const map = new maplibregl.Map({
  container: 'map', center: [12, 22], zoom: innerWidth < 820 ? 1.3 : 2.25, attributionControl: false, maxZoom: 9,
  style: {
    version: 8, projection: { type: 'globe' },
    sky: { 'atmosphere-blend': ['interpolate', ['linear'], ['zoom'], 0, 0.6, 4, 0.3, 7, 0] },
    sources: {
      field: { type: 'raster', tiles: ['mt://0/{z}/{x}/{y}'], tileSize: 256, maxzoom: 9 },   // drawn to the deepest zoom: cell edges exact
      land: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
      coast: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
      cell: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
      selected: { type: 'geojson', data: { type: 'FeatureCollection', features: [] } },
    },
    layers: [
      { id: 'ocean', type: 'background', paint: { 'background-color': '#2a2d33' } },
      { id: 'land', type: 'fill', source: 'land', paint: { 'fill-color': '#3b3f47', 'fill-antialias': false } },
      { id: 'field', type: 'raster', source: 'field', paint: { 'raster-resampling': 'nearest', 'raster-fade-duration': 0 } },
      { id: 'coast', type: 'line', source: 'coast', paint: { 'line-color': 'rgba(20,20,24,0.55)', 'line-width': 0.6 } },
      { id: 'cell', type: 'line', source: 'cell', paint: { 'line-color': '#f15a24', 'line-width': 1.25, 'line-opacity': 0.8 } },
      { id: 'selected', type: 'line', source: 'selected', paint: { 'line-color': '#f15a24', 'line-width': 2.5 } },
    ],
  },
})
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'bottom-right')
const places = placeLabels(map, $('places'))
$('show-places').addEventListener('change', e => places.show(e.target.checked))
map.addControl(new maplibregl.AttributionControl({ compact: true,
  customAttribution: 'Coastlines and places: Natural Earth · Data: <a href="https://source.coop/major-tom/climate">major-tom/climate</a>' }))

let shownLevel = null
map.on('zoomend', () => {
  if (levelFor(state.layer, state.mode) !== shownLevel) show()
})
map.on('load', async () => {
  const topo = await (await fetch('https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/land-50m.json')).json()
  map.getSource('coast').setData(coastLines(feature(topo, topo.objects.land)))     // from the rings as stored
  map.getSource('land').setData(continuousRings(feature(topo, topo.objects.land)))  // made continuous: fill only
  show()
})

/** Land polygons whose rings step across the date line (Russia, Fiji) made continuous: longitudes carried past
 *  ±180 instead of jumping back, which a map would fill the long way round, as a band along those latitudes.
 *  Antarctica's ring is left as it is: it is meant to close along the South Pole. */
function continuousRings(land) {
  const unwrap = ring => {
    if (ring.some(([, y]) => y <= -89.99)) return ring
    const out = [ring[0]]
    for (let i = 1, shift = 0; i < ring.length; i++) {
      const dx = ring[i][0] + shift - out[i - 1][0]
      if (dx > 180) shift -= 360; else if (dx < -180) shift += 360
      out.push([ring[i][0] + shift, ring[i][1]])
    }
    return out
  }
  for (const f of land.features) {
    const g = f.geometry
    g.coordinates = g.type === 'Polygon' ? g.coordinates.map(unwrap) : g.coordinates.map(p => p.map(unwrap))
  }
  return land
}

/** Coastlines from the land polygons, without the edges that are not coast: those closing Antarctica along the
 *  date line and the pole, and steps across the date line (Fiji, Chukotka), which a map draws the long way round,
 *  as a line along that latitude across the globe. */
function coastLines(land) {
  const artificial = ([x1, y1], [x2, y2]) => (Math.abs(x1) >= 179.99 && Math.abs(x2) >= 179.99) ||
    (y1 <= -89.99 && y2 <= -89.99) || Math.abs(x2 - x1) > 180
  const lines = []
  for (const f of land.features) {
    const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates
    for (const ring of polygons.flat()) {
      let line = [ring[0]]
      for (let i = 1; i < ring.length; i++) {
        if (artificial(ring[i - 1], ring[i])) { if (line.length > 1) lines.push(line); line = [ring[i]] }
        else line.push(ring[i])
      }
      if (line.length > 1) lines.push(line)
    }
  }
  return { type: 'Feature', geometry: { type: 'MultiLineString', coordinates: lines } }
}

let cursor = null                                         // last position under the mouse, on the globe

/** Whether a screen point lies on the globe (not the space around it). MapLibre's own test where available;
 *  otherwise off the globe the map returns a point on the horizon, which projects back somewhere else. */
function onGlobe(point, lngLat) {
  if (typeof map.transform?.isPointOnMapSurface === 'function') return map.transform.isPointOnMapSurface(point)
  const back = map.project(lngLat)
  return Math.hypot(back.x - point.x, back.y - point.y) < 2
}
map.on('mousemove', e => {
  if (onGlobe(e.point, e.lngLat)) { cursor = e.lngLat; describe() } else clearCursor()
})
window.globe = map                                         // for automated checks
window.pickState = () => pick
window.loadsUnderWay = () => pending.size
window.fieldAt = (lng, lat) => state.field?.valueAt(lng, lat)

/** Outline and describe the cell under the cursor (again after each load, so the value is never stale). */
function describe() {
  if (!cursor) return
  const { lng, lat } = cursor, cell = cellAt(lng, lat), [w, s, east, n] = cell.bounds
  map.getSource('cell').setData({ type: 'Feature', geometry: { type: 'Polygon',
    coordinates: [[[w, s], [east, s], [east, n], [w, n], [w, s]]] } })
  const v = state.field?.valueAt(lng, lat)
  $('cursor-cell').textContent = cell.name
  $('cursor-pos').textContent = `${lat.toFixed(2)}°, ${lng.toFixed(2)}°`
  $('cursor-value').textContent = v === undefined ? 'colours only (image)' : valueText(state.layer, v, state.field.level)
}
/** A value as shown: number and unit, or a class field's class name and code; at level 2, what the block holds. */
function valueText(layer, v, level) {
  const block = level ? `${2 ** level}×${2 ** level}` : ''
  if (layer.scale.type === 'classes') {
    if (Number.isNaN(v)) return `none (0)${block ? `, most common in ${block}` : ''}`
    const name = layer.scale.classes.find(([code]) => code === v)?.[1] ?? 'not an ECMWF class'
    return `${name} (${v})${block ? `, most common in ${block}` : ''}`
  }
  return Number.isNaN(v) ? 'no value' : `${format(v)} ${layer.unit}${block ? ` (${block} mean)` : ''}`
}
function clearCursor() {
  cursor = null
  map.getSource('cell').setData({ type: 'FeatureCollection', features: [] })
  for (const id of ['cursor-cell', 'cursor-pos', 'cursor-value']) $(id).textContent = '–'
}
map.getCanvas().addEventListener('mouseleave', clearCursor)

// ---- loading indicator -------------------------------------------------------------------------------------
// The Major TOM Climate flag animates while anything loads: column after column fills top to bottom, then empties
// bottom to top, on a loop. Progress itself is in the text: Loading (MB of the expected total), then Drawing.

const bars = [...document.querySelectorAll('#loader polygon')]                  // 4 columns x 5, each top to bottom
const still = matchMedia('(prefers-reduced-motion: reduce)').matches
let loaderTimer = null, animation = null, tick = 0

function animateFlag() {
  const n = bars.length, k = tick++ % (2 * n)                  // first n ticks fill, next n empty
  if (k < n) bars[k].classList.add('on')
  else { const i = k - n, col = Math.floor(i / 5); bars[col * 5 + 4 - (i % 5)].classList.remove('on') }
}

function startLoader(text) {
  for (const b of bars) b.classList.remove('on')
  tick = 0
  $('loader-phase').textContent = 'Loading'
  $('loader-text').textContent = text
  $('loader-bytes').textContent = ''
  clearTimeout(loaderTimer); clearInterval(animation)
  loaderTimer = setTimeout(() => {                                               // fast and cached loads: no flash
    $('loader').hidden = false
    if (still) bars.slice(0, 10).forEach(b => b.classList.add('on'))
    else animation = setInterval(animateFlag, 70)
  }, 150)
}
function loaderProgress(share, bytes, expected) {
  $('loader-bytes').textContent = expected ? `${(bytes / 1e6).toFixed(1)} of ${(Math.max(expected, bytes) / 1e6).toFixed(1)} MB`
    : `${(bytes / 1e6).toFixed(1)} MB`
}
function loaderDrawing() {
  $('loader-phase').textContent = 'Drawing'
}
function stopLoader() {
  clearTimeout(loaderTimer); clearInterval(animation)
  $('loader').hidden = true
}

// ---- selected cell ----------------------------------------------------------------------------------------
//   click on the globe -> cell -> outline + "Selected cell" section
//     climatology: one band file, the row groups whose statistics contain the cell -> 12 normals (mean ± std)
//     series (on request): every monthly file, footer + the chunk holding the cell -> chart fills in as they arrive

const INITIALS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']
const pick = { cell: null, layer: null, clim: null, series: null, job: null, ticket: 0, view: null, marked: null }
const WINDOW = 10, STEP = 5                     // the series chart shows 10 years; ‹ › move it by 5

const outline = ([w, s, e, n]) => ({ type: 'Feature', geometry: { type: 'Polygon', coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } })
const kb = bytes => (bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} KB`)
const secs = ms => `${(ms / 1000).toFixed(1)} s`

map.on('click', e => {
  if (!onGlobe(e.point, e.lngLat)) return
  pick.cell = { ...cellAt(e.lngLat.lng, e.lngLat.lat), lng: e.lngLat.lng, lat: e.lngLat.lat }
  map.getSource('selected').setData(outline(pick.cell.bounds))
  $('pick').hidden = false
  $('pick-cell').textContent = pick.cell.name
  $('pick-pos').textContent = `${pick.cell.lat.toFixed(2)}°, ${pick.cell.lng.toFixed(2)}°`
  $('pick').scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  pickLayer()
})
$('pick-clear').addEventListener('click', () => {
  stopSeries(); pick.cell = null; $('pick').hidden = true
  map.getSource('selected').setData({ type: 'FeatureCollection', features: [] })
})

/** The selected cell, for the current layer: its normals now, its series on request. */
async function pickLayer() {
  const layer = state.layer, { row, col } = pick.cell, ticket = ++pick.ticket
  stopSeries()
  for (const id of ['chart-clim', 'clim-stats', 'series-title', 'series-load', 'series-stats']) $(id).hidden = Boolean(layer.static)
  if (layer.static) {                       // fixed fields: the value from the field on the map, no further read
    pick.layer = layer.id; pick.layerObj = layer; pick.clim = null; pick.series = null
    $('series-nav').hidden = $('chart-series').hidden = $('series-monthly').hidden = true
    $('series-monthly-stats').textContent = ''
    return drawPick()
  }
  pick.layer = layer.id; pick.layerObj = layer; pick.clim = null; pick.series = null; pick.view = null; pick.marked = null
  $('series-nav').hidden = true
  $('clim-title').textContent = `${layer.name} (${layer.source.split(',')[0]}), normal ${layer.normal}: mean ± 1 std, ${layer.unit}`
  $('clim-stats').textContent = 'Loading…'
  $('chart-clim').replaceChildren()
  const long = layer.series[1] + 1 - layer.series[0] > WINDOW
  const unit = layer.unit === 'K' ? 'K (°C on the right)' : layer.unit
  $('series-title').textContent = `Every month, ${layer.series[0]}–${layer.series[1]}, ${unit}${long ? ' · drag sideways for other years' : ''}`
  $('chart-series').hidden = true
  $('series-stats').textContent = ''
  const months = (layer.series[1] - layer.series[0] + 1) * 12
  $('series-load').textContent = `Load all ${months} months`
  $('series-load').hidden = Boolean(layer.noSeries)
  $('series-monthly').hidden = !layer.tables                    // the same series the slow way, to compare
  $('series-monthly').textContent = `Compare: read them from the ${months} monthly files`
  $('series-monthly-stats').textContent = ''
  if (layer.noSeries) $('series-stats').textContent = layer.noSeries
  try {
    const c = await loadCellClimatology(layer, row, col)
    if (ticket !== pick.ticket) return
    pick.clim = c
    const how = c.stats.rowGroups === undefined ? 'Page index' : `${c.stats.rowGroups} row group${c.stats.rowGroups === 1 ? "" : "s"}`
    $('clim-stats').textContent = `${how} · ${kb(c.stats.bytes)} in ${c.stats.requests} requests · ${secs(c.stats.read)}`
  } catch (error) {
    if (ticket === pick.ticket) $('clim-stats').textContent = `Could not load: ${error.message}`
  }
  drawPick()
}

function stopSeries() {
  pick.job?.stop(); pick.job = null
}

/** The selected cell's every month from the dataset's by_cell file: one row group, a few requests. */
$('series-load').addEventListener('click', async () => {
  const layer = state.layer, ticket = pick.ticket
  if (!layer.tables && !layer.byCell) return monthlySeries($('series-load'), $('series-stats'))
  $('series-load').disabled = true
  $('series-stats').textContent = 'Reading the series…'
  try {
    const c = await loadByCellSeries(layer, pick.cell.row, pick.cell.col)
    if (ticket !== pick.ticket) return
    pick.series = c.values
    $('chart-series').hidden = false
    $('series-load').hidden = true
    $('series-stats').textContent = `By cell: ${c.values.length} months · ${kb(c.stats.bytes)} in ${c.stats.requests} requests · ${secs(c.stats.read)}`
    drawPick()
  } catch (error) {
    if (ticket === pick.ticket) $('series-stats').textContent = `Could not load: ${error.message}`
  } finally {
    $('series-load').disabled = false
  }
})
$('series-monthly').addEventListener('click', () => monthlySeries($('series-monthly'), $('series-monthly-stats')))

/** The selected cell's every month from the monthly files: one file per month, filling in as they arrive. */
async function monthlySeries(button, out) {
  if (pick.job) { stopSeries(); button.textContent = 'Stopped. Load again'; return }
  const layer = state.layer, ticket = pick.ticket, [a, b] = layer.series, n = (b - a + 1) * 12
  button.textContent = 'Stop'
  out.textContent = 'Finding the cell…'
  const rowIndex = await cellRow(layer.dataset, pick.cell.row, pick.cell.col)
  if (ticket !== pick.ticket) return
  if (rowIndex < 0) { out.textContent = `This cell is not in ${layer.dataset}.`; button.hidden = true; return }
  pick.series = new Array(n).fill(NaN)
  $('chart-series').hidden = false
  let arrived = 0, frame = 0
  const job = loadCellSeries(layer, rowIndex, (k, v, st) => {
    if (ticket !== pick.ticket) return
    pick.series[k] = v; arrived++
    out.textContent = `${arrived} of ${n} months · ${kb(st.bytes)} in ${st.requests} requests · ${secs(performance.now() - st.t0)}`
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; drawPick() })
  })
  pick.job = job
  const st = await job.done
  if (ticket !== pick.ticket || pick.job !== job) return
  pick.job = null
  button.hidden = true
  out.textContent = `Monthly files: ${n} months · ${kb(st.bytes)} in ${st.requests} requests · ${secs(st.read)}`
  drawPick()
}

/** Draw both charts, the shown month marked. */
function drawPick() {
  if (!pick.cell) return
  if (pick.layerObj.static) {
    const v = state.field?.valueAt(pick.cell.lng, pick.cell.lat)
    $('clim-title').textContent = `${pick.layerObj.name} (ERA5-Static): ${v === undefined ? '–' : valueText(pick.layerObj, v, state.field.level)}`
    return
  }
  const layer = pick.layerObj, { year, month } = when(state.step)
  if (pick.clim) {
    const { mean, std } = pick.clim, floor = layer.scale.type === 'log' ? 0 : -Infinity     // no negative rain
    lineChart($('chart-clim'), {
      x: mean.map((_, i) => i + 1), y: mean, lo: mean.map((m, i) => Math.max(floor, m - std[i])),
      hi: mean.map((m, i) => m + std[i]), xRange: [0.5, 12.5], xTicks: INITIALS.map((t, i) => [i + 1, t]), marker: month - 1 })
  }
  if (pick.series) {
    const [a, b] = layer.series, span = b + 1 - a, win = Math.min(WINDOW, span)
    const marker = year === null ? -1 : (year - a) * 12 + month - 1
    const markYear = a + (marker + 0.5) / 12
    if (pick.view === null) pick.view = year === null ? span - win : clamp(year + 1 - win, 0, span - win)
    else if (marker !== pick.marked && marker >= 0 && (markYear < a + pick.view || markYear > a + pick.view + win))
      pick.view = clamp(Math.floor(markYear - win / 2), 0, span - win)       // the globe's month moved out of view
    pick.marked = marker
    const from = a + pick.view, to = from + win, every = win > 12 ? 10 : 2, yearTicks = []
    for (let y = Math.ceil(from / every) * every; y < to; y += every) yearTicks.push([y, String(y)])
    lineChart($('chart-series'), {
      x: pick.series.map((_, k) => a + (k + 0.5) / 12), y: pick.series, xRange: [from, to], xTicks: yearTicks,
      marker, yAll: pick.series, celsius: layer.unit === 'K' })
    $('series-nav').hidden = win === span
    $('series-window').textContent = `${Math.round(from)}–${Math.round(to) - 1}`
    $('series-prev').disabled = pick.view <= 0
    $('series-next').disabled = pick.view >= span - win
  }
}

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

/** Move the series window by `years` (fractional while dragging), within the series. */
function moveSeries(years) {
  const [a, b] = pick.layerObj.series, span = b + 1 - a
  pick.view = clamp(pick.view + years, 0, span - Math.min(WINDOW, span))
  drawPick()
}

$('series-prev').addEventListener('click', () => { pick.view = Math.round(pick.view); moveSeries(-STEP) })
$('series-next').addEventListener('click', () => { pick.view = Math.round(pick.view); moveSeries(STEP) })

/** Drag or swipe sideways on the series chart: pixels -> years. Vertical swipes still scroll the panel. */
let drag = null
const seriesChart = $('chart-series')
seriesChart.addEventListener('pointerdown', e => {
  if (!pick.series || pick.view === null) return
  drag = { x: e.clientX, perYear: seriesChart.getBoundingClientRect().width * plotShare(pick.layerObj.unit === 'K') / WINDOW }
  seriesChart.setPointerCapture(e.pointerId)
})
seriesChart.addEventListener('pointermove', e => {
  if (!drag) return
  const years = (drag.x - e.clientX) / drag.perYear
  drag.x = e.clientX
  moveSeries(years)
})
for (const end of ['pointerup', 'pointercancel']) seriesChart.addEventListener(end, () => { drag = null })

// ---- time --------------------------------------------------------------------------------------------------

/** First and last year of a layer's series. */
const yearsFor = layer => layer.series
const years = () => yearsFor(state.layer, state.mode)

/** Steps of the time slider: 12 climatology months, or every month of the source's years. */
function steps() {
  if (state.mode === 'preview') return 12
  const [a, b] = years()
  return (b - a + 1) * 12
}
function when(step) {                                    // step -> {year, month}; year null for the climatology
  return whenFor(state.layer, state.mode, step)
}
function whenFor(layer, mode, step) {
  if (mode === 'preview') return { year: null, month: step + 1 }
  const first = yearsFor(layer, mode)[0]
  return { year: first + Math.floor(step / 12), month: (step % 12) + 1 }
}
/** {year, month} -> step of the current layer and source; a climatology month goes to the last year. */
function stepFor({ year, month }) {
  if (state.mode === 'preview') return month - 1
  const [a, b] = years()
  return (Math.min(Math.max(year ?? b, a), b) - a) * 12 + month - 1
}
function timeLabel(step) {
  if (state.layer.static) return 'fixed fields'
  const { year, month } = when(step)
  return year === null ? `${MONTHS[month - 1]} · normal ${state.layer.normal}` : `${MONTHS[month - 1]} ${year}`
}

// ---- load and draw -----------------------------------------------------------------------------------------

/** Level a month is read at: a dataset's overviews (4 x 4 means) at globe scale, its monthly files zoomed in. */
const levelFor = (layer, mode) => (layer.static ? (map.getZoom() < 3.5 ? 2 : 0)
  : mode === 'preview' ? (layer.normals ? 2 : 0)
  : (layer.tables || layer.overview) && map.getZoom() < 3.5 ? 2 : 0)

/** Load one month of `layer` from a source (or join the load already under way, or take it from the cache).
 *  onProgress(share, bytes, expected) only reaches a load this call starts. */
function fetchField(layer, mode, step, level, onProgress = () => {}) {
  const key = `${layer.id}/${mode}/${step}/${level}`
  if (cache.has(key)) return Promise.resolve(cache.get(key))
  if (pending.has(key)) return pending.get(key)
  const scale = makeScale(layer.scale), { year, month } = whenFor(layer, mode, step)
  const load = (async () => {
    if (layer.static) {
      const o = await loadStatic(layer, level, onProgress)
      return { field: gridField(o.values, scale, level), stats: o.stats }
    }
    if (mode === 'preview' && layer.normals) {
      const o = await loadNormalsOverview(layer, month, onProgress)
      return { field: gridField(o.values, scale, level), stats: o.stats }
    }
    if (mode === 'preview') {
      const p = await loadPreview(layer, month)
      onProgress(1, p.stats.bytes, p.stats.bytes)
      return { field: imageField(p.rgba, scale), stats: p.stats }
    }
    if (mode === 'live' && level === 2) {
      const o = await loadOverviewMonth(layer, year, month, onProgress)
      return { field: gridField(o.values, scale, level), stats: o.stats }
    }
    const s = await loadSeries(layer, year, month, onProgress)
    return { field: gridField(s.values, scale), stats: s.stats }
  })().then(loaded => {
    cache.set(key, loaded)
    if (cache.size > 8) cache.delete(cache.keys().next().value)
    return loaded
  }).finally(() => pending.delete(key))
  pending.set(key, load)
  return load
}

/** After a month is shown: load its neighbours one after the other, the direction last stepped first. */
async function loadAhead(layer, mode, step, level) {
  if (layer.static) return                                                        // no months
  const n = steps()
  for (const d of [state.direction, -state.direction]) {
    const next = (step + d + n) % n, key = `${layer.id}/${mode}/${next}/${level}`
    if (cache.has(key) || pending.has(key)) continue
    try {
      const loaded = await fetchField(layer, mode, next, level)
      loaded.ahead = true
    } catch { /* shown later, if asked for, with its own error */ }
    if (state.layer !== layer || state.mode !== mode) return                  // the user moved on
  }
}

async function show() {
  const ticket = ++state.loading, { layer, mode, step } = state
  const level = levelFor(layer, mode), key = `${layer.id}/${mode}/${step}/${level}`
  $('time-label').textContent = timeLabel(step)
  $('status').textContent = ''
  startLoader(`${layer.name}, ${layer.source.split(',')[0]} · ${timeLabel(step)}`)
  const scale = makeScale(layer.scale)
  const cached = cache.has(key), joined = !cached && pending.has(key)
  let loaded
  try {
    loaded = await fetchField(layer, mode, step, level,
      (share, bytes, expected) => { if (ticket === state.loading) loaderProgress(share, bytes, expected) })
  } catch (error) {
    if (ticket === state.loading) { stopLoader(); $('status').textContent = `Could not load: ${error.message}` }
    return
  }
  if (ticket !== state.loading) return                  // a newer request replaced this one
  state.field = loaded.field
  shownLevel = level
  loaderDrawing()
  describe()
  const t0 = performance.now()
  map.getSource('field').setTiles([`mt://${++state.version}/{z}/{x}/{y}`])
  legend(scale)
  if (pick.cell) { if (pick.layer !== layer.id) pickLayer(); else drawPick() }
  map.once('idle', () => {
    if (ticket !== state.loading) return
    readout(loaded.stats, cached || loaded.ahead ? null : performance.now() - t0, cached || joined, loaded.ahead)
    stopLoader()
    loadAhead(layer, mode, step, level)
  })
}

function readout(stats, drawMs, cached, ahead) {
  $('stat-source').textContent = state.mode === 'preview' && state.layer.normals ? 'Parquet climatology overview (4×4 means), read live'
    : state.layer.static ? (stats.level ? 'Parquet overview (4×4 blocks), read live' : 'Parquet, read live')
    : state.mode === 'preview' ? 'climatology image (PNG)'
    : stats.level ? 'Parquet overview (4×4 means), read live' : 'Parquet, read live'
  $('stat-bytes').textContent = cached ? (ahead ? `loaded ahead (${(stats.bytes / 1e6).toFixed(1)} MB)` : 'cached') : `${(stats.bytes / 1e6).toFixed(1)} MB in ${stats.requests} request${stats.requests > 1 ? 's' : ''}` +
    (stats.firstOfDataset ? ' (with cell positions)' : '')
  $('stat-read').textContent = cached ? '–' : stats.network === undefined ? `${Math.round(stats.read)} ms`
    : `${Math.round(stats.read)} ms (network ${Math.round(stats.network)})`
  $('stat-draw').textContent = drawMs === null ? '–' : `${Math.round(drawMs)} ms`
  $('stat-cells').textContent = stats.cells ? stats.cells.toLocaleString('en') : '–'
  document.body.dataset.loaded = `${state.layer.id}/${state.mode}/${state.step}/${stats.level ?? 0}`     // for automated checks
}

function legend(scale) {
  const classes = scale.type === 'classes'
  $('legend-bar').hidden = $('legend-ticks').hidden = classes
  $('legend-classes').hidden = !classes
  if (classes) {                                 // one swatch per class, in code order; code 0 is left uncoloured
    $('legend-classes').replaceChildren(...scale.classes.map(([code, name, colour]) => {
      const li = document.createElement('li')
      li.innerHTML = `<i style="background:${colour}"></i>${name} <small>${code}</small>`
      return li
    }))
    $('legend-unit').textContent = 'ECMWF classes · uncoloured: none (0)'
    return
  }
  drawBar($('legend-bar'), scale)
  $('legend-ticks').replaceChildren(...scale.ticks.map(t => {
    const span = document.createElement('span')
    span.textContent = scale.type === 'centred' && scale.centre === 0 && t > 0 ? `+${tickText(t)}` : tickText(t)
    span.style.left = `${scale.position(t) * 100}%`
    return span
  }))
  $('legend-unit').textContent = `${state.layer.unit}${scale.type === 'log' ? ' · log scale' : ''}`
}

const format = v => (Math.abs(v) >= 1e6 ? v.toExponential(2) : Math.abs(v) >= 100 ? v.toFixed(0)
  : Math.abs(v) >= 1 ? v.toFixed(1) : v.toPrecision(2))
/** A tick: as written below 10^5, else in powers of ten (ERA5's energies and fluxes reach 10^10). */
const tickText = t => (t !== 0 && (Math.abs(t) >= 1e5 || Math.abs(t) < 1e-3) ? t.toExponential(0).replace('e+', 'e') : `${t}`)

// ---- panel -------------------------------------------------------------------------------------------------

const GROUPS = ['Reanalysis', 'Satellite', 'Rain gauges']                 // tile groups, in panel order
const TILE_ORDER = ['era5', 'era5land', 'cams', 'era5static', 'imerg', 'cpc']
const sourceOf = () => SOURCES.find(s => s.id === state.layer.id.split(':')[0])
const cap = text => text.charAt(0).toUpperCase() + text.slice(1)

/** An element with a class and, optionally, text (set as text, never as HTML). */
function el(tag, className, text) {
  const e = document.createElement(tag)
  if (className) e.className = className
  if (text !== undefined) e.textContent = text
  return e
}

/** One tile per source, grouped by kind of data: a strip of its first variable's colour ramp, its name, years and
 *  number of variables. The reanalyses fill a 2 x 2 grid; Satellite and Rain gauges share the row below. */
function buildLayerList() {
  const tile = source => {
    const b = el('button', 'tile'), info = meta.datasets[source.dataset]
    b.type = 'button'; b.dataset.source = source.id
    b.style.setProperty('--strip', `linear-gradient(90deg, ${RAMPS[source.strip].join(', ')})`)
    const years = source.series ? `${source.series[0]}–${source.series[1]}` : 'fixed fields'
    b.append(el('b', '', source.label), el('small', '', years), el('small', '', `${info.count} variables`))
    b.addEventListener('click', async () => {
      variables[source.id] ??= await loadVariables(source)
      setLayer(variableLayer(source, variables[source.id], picked[source.id]))
    })
    return b
  }
  const tiles = group => TILE_ORDER.map(id => SOURCES.find(s => s.id === id)).filter(s => s.group === group).map(tile)
  const grid = (className, ...children) => { const d = el('div', className); d.append(...children); return d }
  const [first, ...rest] = GROUPS
  $('layers').replaceChildren(el('p', 'group', first), grid('tiles', ...tiles(first)),
    grid('tiles pair', ...rest.map(g => grid('', el('p', 'group', g), ...tiles(g)))))
}

/** Show another layer, keeping the month (and year, where the new layer has it). */
function setLayer(layer) {
  const t = when(state.step)
  state.layer = layer; syncControls(); state.step = stepFor(t); syncControls(); show()
}

// ---- variable picker: a button opening a searchable list of the source's variables, grouped by theme ------------

const picker = { source: null, expanded: new Set() }     // the source listed; themes whose "N more" was clicked

/** A variable's name and unit (as the layer shows them, curated where set) with its theme and description. */
function about(source, column) {
  const layer = variableLayer(source, variables[source.id], column)
  return { column, name: cap(layer.name), unit: layer.unit ?? '', ...meta.variables[column] }
}

/** The button (shown variable's name, unit and theme) and the description below it. */
function showVariable() {
  const v = about(sourceOf(), state.layer.column), text = el('span')
  const name = el('b', '', `${v.name} `)
  name.append(el('span', 'unit', v.unit))
  text.append(name, el('small', '', v.theme))
  const chevron = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  chevron.setAttribute('width', '14'); chevron.setAttribute('height', '14'); chevron.setAttribute('aria-hidden', 'true')
  chevron.innerHTML = '<path d="M3 5l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'
  const change = el('span', 'change', 'Change')
  change.append(chevron)
  $('variable-button').replaceChildren(text, change)
  $('variable-about').textContent = v.about
  showCount()
}

/** The heading's count: how many variables the shown source has. */
function showCount() {
  const source = sourceOf()
  $('variable-count').textContent = `· ${Object.keys(variables[source.id].variables).length} in ${source.label}`
}

/** The list: themes in variables.json's order, each with its count; a description once above the variables that
 *  share it; four variables per theme until "N more" is clicked (all of them while searching, and always the
 *  theme holding the shown variable). */
function buildVariableList() {
  const source = sourceOf(), query = $('variable-search').value.trim().toLowerCase()
  const order = Object.keys(meta.variables)                    // themes, then THEMES' group order (build_variables)
  const all = Object.keys(variables[source.id].variables).sort((a, b) => order.indexOf(a) - order.indexOf(b))
    .map(column => about(source, column))
  const hit = v => !query || [v.name, v.column, v.theme, v.about].some(t => t.toLowerCase().includes(query))
  const out = []
  for (const theme of meta.themes) {
    const list = all.filter(v => v.theme === theme && hit(v))
    if (!list.length) continue
    const open = query || list.length <= 5 || picker.expanded.has(theme) || list.some(v => v.column === state.layer.column)
    const heading = el('div', 'theme', `${theme} `)
    heading.append(el('span', '', `(${list.length})`))
    out.push(heading)
    let last
    for (const v of open ? list : list.slice(0, 4)) {
      if (v.about !== last) out.push(el('div', 'about', last = v.about))
      const choice = el('button', 'choice')
      choice.type = 'button'; choice.dataset.column = v.column
      choice.setAttribute('role', 'option'); choice.setAttribute('aria-selected', String(v.column === state.layer.column))
      choice.append(el('span', '', v.name), el('span', 'unit', v.unit))
      choice.addEventListener('click', () => choose(v.column))
      out.push(choice)
    }
    if (!open) {
      const more = el('button', 'more', `${list.length - 4} more`)
      more.type = 'button'
      more.addEventListener('click', () => { picker.expanded.add(theme); buildVariableList() })
      out.push(more)
    }
  }
  if (!out.length) out.push(el('div', 'about', 'No variable matches.'))
  $('variable-groups').replaceChildren(...out)
  $('variable-groups').dataset.count = String(all.length)             // for the tests: every variable, shown or not
  $('variable-search').placeholder = `Search ${all.length} variables`
}

function setOpen(open) {
  $('variable-list').hidden = !open
  $('variable-button').setAttribute('aria-expanded', String(open))
  $('variable-about').hidden = open                             // the open list shows the descriptions itself
  if (open) { buildVariableList(); $('variable-search').focus() }
}

function choose(column) {
  const source = sourceOf()
  picked[source.id] = column
  $('variable-search').value = ''                         // the next opening starts from the whole list
  setOpen(false)
  setLayer(variableLayer(source, variables[source.id], column))
}

$('variable-button').addEventListener('click', () => setOpen($('variable-list').hidden))
$('variable-search').addEventListener('input', buildVariableList)
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('variable-list').hidden) { setOpen(false); $('variable-button').focus() }
})
document.addEventListener('click', e => {               // a click outside closes the list (a rebuilt "N more" is gone)
  if (!$('variable-list').hidden && e.target.isConnected && !e.target.closest('.picker')) setOpen(false)
})

/** Source and time controls follow the layer: a layer without preview images is read live. */
function syncControls() {
  const hasPreview = Boolean(state.layer.preview || state.layer.normals || state.layer.static)
  $('source-section').hidden = $('month-section').hidden = Boolean(state.layer.static)   // fixed fields: no months
  if (state.layer.static) state.mode = 'preview'               // no years: the month slider's 12 steps, unused
  const source = sourceOf()
  if (picker.source !== source.id) {                         // another source: a fresh, closed list
    picker.source = source.id; picker.expanded.clear(); $('variable-search').value = ''; setOpen(false)
  }
  showVariable()
  for (const t of document.querySelectorAll('.tile')) t.setAttribute('aria-pressed', String(t.dataset.source === source.id))
  $('dataset-kind').replaceChildren(el('b', '', `${source.label}. `), cap(meta.datasets[source.dataset].kind) + '.')
  $('mode-preview').querySelector('small').textContent = state.layer.normals ? 'normals, Parquet' : 'images'
  $('mode-preview').disabled = !hasPreview
  if (!hasPreview && state.mode === 'preview') state.mode = 'live'
  for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', String(b.dataset.mode === state.mode))
  $('mode-note').textContent = hasPreview ? '' : 'No climatology images for this layer: read live.'
  const n = steps()
  state.step = Math.min(state.step, n - 1)
  $('time').max = String(n - 1); $('time').value = String(state.step)
  $('time-range').textContent = state.mode === 'preview' ? 'Jan – Dec' : `${years()[0]} – ${years()[1]}`
  $('dataset-link').href = `https://source.coop/major-tom/climate/${state.layer.dataset}`
  $('dataset-link').textContent = state.layer.dataset
}

function move(delta) {
  if (state.layer.static) return
  const n = steps()
  state.step = (state.step + delta + n) % n
  state.direction = Math.sign(delta) || 1
  $('time').value = String(state.step)
  show()
}

for (const b of document.querySelectorAll('[data-mode]')) {
  b.addEventListener('click', () => {
    if (b.disabled) return
    const t = when(state.step)
    state.mode = b.dataset.mode
    state.step = stepFor(t); syncControls(); show()
  })
}
$('time').addEventListener('input', e => { state.step = Number(e.target.value); $('time-label').textContent = timeLabel(state.step) })
$('time').addEventListener('change', () => show())
$('prev').addEventListener('click', () => move(-1))
$('next').addEventListener('click', () => move(1))
// ← → change the month and nothing else: handled before the map (which would pan) and the layer buttons (which
// would switch layer) see them. With Shift, Alt, Ctrl or Meta they stay the map's (rotation).
document.addEventListener('keydown', e => {
  if (e.target.closest('input[type=range], input[type=search]') || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return
  if (e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return
  e.preventDefault(); e.stopPropagation()
  move(e.key === 'ArrowLeft' ? -1 : 1)
}, { capture: true })
$('source-base').textContent = SOURCE_COOP.replace('https://', '')

buildLayerList()
syncControls()
