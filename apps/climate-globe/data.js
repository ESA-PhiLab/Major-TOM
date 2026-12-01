// Where a layer's values come from, with the bytes and time each load costs.
//
//   preview:  previews/<dataset>/<variable>/MM.png (climatology, colours only)  -> fetch -> decode -> RGBA pixels
//   live:     <source.coop>/<dataset>/series/year=YYYY/MM.parquet, 3 columns     -> range requests (hyparquet)
//             -> grid_row_u, grid_col_r, value per cell -> Float32Array on the (row, column) array

import { parquetMetadataAsync, parquetRead } from 'https://cdn.jsdelivr.net/npm/hyparquet@1.31.4/+esm'
import { compressors } from 'https://cdn.jsdelivr.net/npm/hyparquet-compressors@1.1.2/+esm'
import { COLS, ROWS } from './tiles.js'

export const SOURCE_COOP = 'https://data.source.coop/major-tom/climate'
const HOURS = [744, 678, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744]        // Feb: 28.25 days

const PRECIP = { type: 'log', min: 4, max: 400, ramp: 'dryWet', ticks: [4, 10, 25, 50, 100, 200, 400] }
const CELSIUS = { type: 'centred', min: -40, centre: 0, max: 40, ramp: 'coldHot', ticks: [-40, -20, 0, 20, 40] }

// One entry per dataset: the panel picks a source, then one of its variables (scales/<dataset>.json, build_scales.py).
// `column`: the variable shown first. `curated`: variables with a hand-set name, display unit and scale (and, for
// four of them, climatology preview images); every other variable uses its generated name, stored unit and scale.
// `tables`: offer the slow comparison (every monthly file); off where the series files are large (ERA5, ERA5-Land).
// `group`: the kind of data, which heads its tile in the panel; `strip`: the colour ramp of the variable shown first,
// drawn along the top of its tile.
export const SOURCES = [
  { id: 'cpc', label: 'CPC', group: 'Rain gauges', strip: 'dryWet', source: 'CPC, rain gauges', dataset: 'CPC-Monthly', column: 'cpc_precip',
    series: [1979, 2025], normal: '1991–2020', tables: true, byCell: true,
    curated: {
      cpc_precip: { name: 'Precipitation', unit: 'mm per month', scale: PRECIP, preview: 'images/CPC-Monthly/precip/{MM}.png' },
      cpc_tmax: { name: 'Daily maximum temperature', unit: '°C', scale: CELSIUS, preview: 'images/CPC-Monthly/tmax/{MM}.png' },
      cpc_tmin: { name: 'Daily minimum temperature', unit: '°C', scale: CELSIUS } } },
  { id: 'imerg', label: 'IMERG', group: 'Satellite', strip: 'dryWet', source: 'IMERG, satellites', dataset: 'IMERG-Monthly', column: 'imerg_precip',
    series: [1998, 2024], normal: '1998–2024', tables: true, byCell: true,
    curated: {
      imerg_precip: { name: 'Precipitation', unit: 'mm per month', perMonth: m => HOURS[m - 1], scale: PRECIP,   // stored as mm/h
        preview: 'images/IMERG-Monthly/precip/{MM}.png' } } },
  { id: 'cams', label: 'CAMS', group: 'Reanalysis', strip: 'haze', source: 'CAMS, reanalysis', dataset: 'CAMS-Monthly', column: 'cams_pm2p5',
    series: [2003, 2025], normal: '2003–2025', tables: true, byCell: true,
    curated: {                                                                                // stored as kg/m³
      cams_pm2p5: { name: 'Surface PM2.5', unit: 'µg/m³', perMonth: () => 1e9, preview: 'images/CAMS-Monthly/pm25/{MM}.png',
        scale: { type: 'log', min: 2, max: 150, ramp: 'haze', ticks: [2, 5, 10, 25, 50, 150] } },
      cams_pm10: { name: 'Surface PM10', unit: 'µg/m³', perMonth: () => 1e9,
        scale: { type: 'log', min: 5, max: 300, ramp: 'haze', ticks: [5, 10, 25, 50, 100, 300] } } } },
  { id: 'era5land', label: 'ERA5-Land', group: 'Reanalysis', strip: 'coldHot', source: 'ERA5-Land, reanalysis', dataset: 'ERA5Land-Monthly', column: 'era5land_t2m',
    series: [1950, 2025], normal: '1991–2020', tables: false, byCell: true },
  { id: 'era5', label: 'ERA5', group: 'Reanalysis', strip: 'coldHot', source: 'ERA5, reanalysis', dataset: 'ERA5-Monthly', column: 'era5_t2m',
    series: [1940, 2025], normal: '1991–2020', tables: false, byCell: true },
  // fixed fields, no months: overviews/static.parquet at globe scale, static.parquet zoomed in (loadStatic)
  { id: 'era5static', label: 'ERA5-Static', group: 'Reanalysis', strip: 'magnitude', source: 'ERA5, fixed fields', dataset: 'ERA5-Static', column: 'era5_z',
    static: true,
    curated: {                                                                    // stored as geopotential, m² s⁻²
      era5_z: { name: 'Surface height', unit: 'm', perMonth: () => 1 / 9.80665,
        scale: { type: 'linear', min: 0, max: 5000, ramp: 'magnitude', ticks: [0, 1000, 2000, 3000, 4000, 5000] } } } },
]

/** A source's variables: names, units and colour scales (scales/<dataset>.json, made by build_scales.py). */
/** Themes, dataset counts and kinds, and each variable's theme and description (variables.json, build_variables.py). */
export const loadMeta = () => fetch('variables.json' + location.search).then(r => r.json())

export const loadVariables = source => fetch(`scales/${source.dataset}.json` + location.search).then(r => r.json())

/** The layer for one (source, variable): what the map, legend and cell panel read. A curated variable keeps its
 *  name, unit, scale and preview images; normals are read from climatology_overviews/ where there are no images.
 *  `overview`: the variable has series overviews (globe-scale monthly maps); others are read from series/. */
export function variableLayer(source, info, column) {
  const v = info.variables[column], c = source.curated?.[column] ?? {}
  return { ...source, id: `${source.id}:${column}`, column, name: c.name ?? v.name, unit: c.unit ?? v.unit,
    scale: c.scale ?? v.scale, perMonth: c.perMonth, preview: c.preview, normals: !c.preview && !source.static,
    overview: info.overviews.includes(column) }
}

const TAIL = 131072             // a file's first request: its last 128 KB, which hold the footer (28-97 KB here);
                                // hyparquet is told the same size, or it fetches its own last 512 KB again

/** One range request, counted: bytes, requests, and network time (while any request is open). */
async function rangeGet(url, range, stats) {
  if (stats.active++ === 0) stats.since = performance.now()
  try {
    const r = await fetch(url, { headers: { Range: `bytes=${range}` } })
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`)
    const buffer = await r.arrayBuffer()
    stats.bytes += buffer.byteLength; stats.requests += 1
    return [r, buffer]
  } finally {
    if (--stats.active === 0) stats.network += performance.now() - stats.since
  }
}

/** An AsyncBuffer for hyparquet over HTTP range requests. Opening it reads the file's tail, which gives the file
 *  size (Content-Range) and the footer in one request, where a size request and a footer request would take two. */
async function countedFile(url, stats, tailSize = TAIL) {
  const [r, tail] = await rangeGet(url, `-${tailSize}`, stats)
  const range = r.headers.get('content-range')                                    // "bytes a-b/size"; absent if whole
  const byteLength = range ? Number(range.split('/')[1]) : tail.byteLength
  const tailStart = byteLength - tail.byteLength
  return {
    byteLength,
    async slice(start, end = byteLength) {
      if (start >= tailStart) return tail.slice(start - tailStart, end - tailStart)
      return (await rangeGet(url, `${start}-${end - 1}`, stats))[1]
    },
  }
}

const PARALLEL = 16             // requests open at once: each range request waits ~0.2-1.3 s before its first byte

/** Columns of a remote Parquet file as typed arrays, null -> NaN. One read per row group, PARALLEL at a time:
 *  hyparquet reads the row groups of one call one after another, which spends the time waiting on requests. */
async function readColumns(url, columns, stats, progress) {
  const file = await countedFile(url, stats)
  const metadata = await parquetMetadataAsync(file, { initialFetchSize: TAIL })
  progress.total += metadata.row_groups.length
  for (const group of metadata.row_groups) {                                       // bytes the columns will take
    for (const { meta_data: m } of group.columns) {
      if (columns.some(([name]) => name === m.path_in_schema.join('.'))) progress.expected += Number(m.total_compressed_size)
    }
  }
  progress.report()
  const n = Number(metadata.num_rows), out = Object.fromEntries(columns.map(([name, Type]) => [name, new Type(n)]))
  const queue = []
  for (let start = 0, g = 0; g < metadata.row_groups.length; g++) {
    const end = start + Number(metadata.row_groups[g].num_rows)
    queue.push([start, end]); start = end
  }
  await Promise.all(Array.from({ length: PARALLEL }, async () => {
    for (let r; (r = queue.shift());) {
      await parquetRead({
        file, metadata, compressors, columns: Object.keys(out), rowStart: r[0], rowEnd: r[1],
        onChunk({ columnName, columnData, rowStart }) {
          const target = out[columnName]
          if (typeof columnData[0] === 'bigint') {                // 64-bit integers (cells.parquet positions)
            for (let i = 0; i < columnData.length; i++) target[rowStart + i] = Number(columnData[i])
          } else {
            for (let i = 0; i < columnData.length; i++) target[rowStart + i] = columnData[i] ?? NaN
          }
        },
      })
      progress.done += 1; progress.report()
    }
  }))
  return out
}

/** Every dataset file lists its cells in the order of its cells.parquet (the release layout, majortom/climate/
 *  layout.py), so positions are read once per dataset: index into the (row, column) array of each row. */
const positions = new Map()
function cellPositions(dataset, stats, progress) {
  if (!positions.has(dataset)) {
    positions.set(dataset, readColumns(`${SOURCE_COOP}/${dataset}/cells.parquet`,
      [['grid_row_u', Int16Array], ['grid_col_r', Int16Array]], stats, progress).then(({ grid_row_u: r, grid_col_r: c }) => {
      const index = new Int32Array(r.length)
      for (let i = 0; i < r.length; i++) index[i] = (r[i] + ROWS / 2) * COLS + c[i] + COLS / 2
      return index
    }))
  }
  return positions.get(dataset)
}

/** One month of a layer's series, read live: values on the (row, column) array, NaN where missing.
 *  onProgress(share of row groups read, bytes so far, bytes expected) is called as row groups arrive. */
export async function loadSeries(layer, year, month, onProgress = () => {}) {
  const stats = { bytes: 0, requests: 0, network: 0, active: 0, t0: performance.now() }
  const progress = { total: 0, done: 0, expected: 0,
    report: () => onProgress(progress.done / Math.max(progress.total, 1), stats.bytes, progress.expected) }
  const url = `${SOURCE_COOP}/${layer.dataset}/series/year=${year}/${String(month).padStart(2, '0')}.parquet`
  stats.firstOfDataset = !positions.has(layer.dataset)
  const [index, cols] = await Promise.all([cellPositions(layer.dataset, stats, progress),
    readColumns(url, [[layer.column, Float32Array]], stats, progress)])
  stats.read = performance.now() - stats.t0
  const v = cols[layer.column]
  if (v.length !== index.length) throw new Error(`${url}: ${v.length} rows, cells.parquet has ${index.length}`)
  const values = new Float32Array(ROWS * COLS).fill(NaN), factor = layer.perMonth ? layer.perMonth(month) : 1
  for (let i = 0; i < v.length; i++) values[index[i]] = v[i] * factor
  stats.cells = v.length
  return { values, stats }
}

const newStats = () => ({ bytes: 0, requests: 0, network: 0, active: 0, t0: performance.now() })
const factor = (layer, month) => (layer.perMonth ? layer.perMonth(month) : 1)

/** Value of a row-group statistic (hyparquet gives min_value/max_value, older writers min/max). */
function bounds(group, name) {
  const st = group.columns.find(c => c.meta_data.path_in_schema.join('.') === name)?.meta_data.statistics
  const lo = st?.min_value ?? st?.min, hi = st?.max_value ?? st?.max
  return lo === undefined || hi === undefined ? [-Infinity, Infinity] : [Number(lo), Number(hi)]
}

/** The rows of one cell in a file whose rows run along the Hilbert curve: a row group covers a compact area, so
 *  its statistics on grid_row_u and grid_col_r show which row groups can hold the cell (usually one), and only
 *  those are read. Rows come back as arrays of `columns`, which must start with grid_row_u, grid_col_r. */
async function cellRows(url, row, col, columns, stats) {
  const file = await countedFile(url, stats)
  const metadata = await parquetMetadataAsync(file, { initialFetchSize: TAIL })
  const reads = [], found = []
  for (let start = 0, g = 0; g < metadata.row_groups.length; g++) {
    const group = metadata.row_groups[g], end = start + Number(group.num_rows)
    const [r0, r1] = bounds(group, 'grid_row_u'), [c0, c1] = bounds(group, 'grid_col_r')
    if (r0 <= row && row <= r1 && c0 <= col && col <= c1) reads.push([start, end])
    start = end
  }
  await Promise.all(reads.map(([rowStart, rowEnd]) => parquetRead({
    file, metadata, compressors, columns, rowStart, rowEnd,
    onComplete(rows) { for (const r of rows) if (Number(r[0]) === row && Number(r[1]) === col) found.push(r) },
  })))
  stats.rowGroups = reads.length
  return found
}

const bandOf = row => String(Math.floor(((row + ROWS / 2) * 20) / ROWS)).padStart(2, '0')      // as majortom.climate

/** One cell's monthly normals: {mean[12], std[12], stats}, from its climatology band file. Climatology files list
 *  a band's cells in the order of cells.parquet, 12 months each, with a page index: the cell's rows are 12 x rank
 *  onwards and only their pages are read. Files without that layout are read by row-group statistics. */
export async function loadCellClimatology(layer, row, col) {
  const stats = newStats(), mean = new Array(12).fill(NaN), std = new Array(12).fill(NaN)
  const url = `${SOURCE_COOP}/${layer.dataset}/climatology/band=${bandOf(row)}.parquet`
  const columns = ['grid_row_u', 'grid_col_r', 'month', `${layer.column}_mean`, `${layer.column}_std`]
  const [rank, count] = await bandRank(layer.dataset, row, col, stats)
  const file = await countedFile(url, stats, footers.has(url) ? 8 : TAIL)
  if (!footers.has(url)) footers.set(url, await parquetMetadataAsync(file, { initialFetchSize: TAIL }))
  const metadata = footers.get(url)
  const indexed = metadata.row_groups[0]?.columns.every(c => c.offset_index_offset !== undefined)
  let rows = []
  if (rank >= 0 && indexed && Number(metadata.num_rows) === 12 * count) {
    await parquetRead({ file, metadata, compressors, columns, useOffsetIndex: true, rowStart: 12 * rank,
      rowEnd: 12 * rank + 12, onComplete(rs) { rows = rs } })
  }
  if (rows.length !== 12 || rows.some(r => Number(r[0]) !== row || Number(r[1]) !== col)) {
    rows = await cellRows(url, row, col, columns, stats)
  }
  for (const [, , m, mu, sd] of rows) {
    const f = factor(layer, Number(m))
    mean[m - 1] = mu === null ? NaN : mu * f; std[m - 1] = sd === null ? NaN : sd * f
  }
  stats.read = performance.now() - stats.t0
  return { mean, std, stats }
}

/** A cell's place among its band's cells, and the band's number of cells: by_cell files list a band's cells in
 *  the order of cells.parquet, each with all its months, so the cell's rows are rank x months onwards. */
async function bandRank(dataset, row, col, stats) {
  const progress = { total: 0, expected: 0, done: 0, report() {} }
  const index = await cellPositions(dataset, stats, progress), want = (row + ROWS / 2) * COLS + col + COLS / 2
  const band = Math.floor(((row + ROWS / 2) * 20) / ROWS)
  let rank = -1, count = 0
  for (let i = 0; i < index.length; i++) {
    if (Math.floor((Math.floor(index[i] / COLS) * 20) / ROWS) !== band) continue
    if (index[i] === want) rank = count
    count += 1
  }
  return [rank, count]
}

const footers = new Map()       // by_cell footers, kept after the first read (ERA5: up to ~9 MB a band)

/** One cell's every month from the dataset's by_cell layout: only its rows, read through the page index. */
export async function loadByCellSeries(layer, row, col) {
  const stats = newStats(), [a, b] = layer.series, values = new Array((b - a + 1) * 12).fill(NaN)
  const url = `${SOURCE_COOP}/${layer.dataset}/by_cell/band=${bandOf(row)}.parquet`
  const [rank, count] = await bandRank(layer.dataset, row, col, stats)
  if (rank < 0) throw new Error(`no cell at row ${row}, column ${col}`)
  const file = await countedFile(url, stats, footers.has(url) ? 8 : TAIL)           // 8 bytes: the size only
  if (!footers.has(url)) footers.set(url, await parquetMetadataAsync(file, { initialFetchSize: TAIL }))
  const metadata = footers.get(url), months = Number(metadata.num_rows) / count, first = rank * months
  // year and month follow from the order (every month from the first January), so only the cell's position (the
  // check that these rows are the cell) and the value are read: each column costs its page index and its pages
  await parquetRead({
    file, metadata, compressors, useOffsetIndex: true, rowStart: first, rowEnd: first + months,
    columns: ['grid_row_u', 'grid_col_r', layer.column],
    onComplete(rows) {
      rows.forEach(([r, c, v], k) => {
        if (Number(r) !== row || Number(c) !== col) throw new Error(`${url}: rows ${first}+ are not cell ${row}, ${col}`)
        if (v !== null) values[k] = v * factor(layer, (k % 12) + 1)
      })
    },
  })
  stats.read = performance.now() - stats.t0
  return { values, stats }
}

/** One month of the dataset's overview tables (4 x 4 block means, level 2): values on the block array. */
export function loadOverviewMonth(layer, year, month, onProgress = () => {}) {
  const url = `${SOURCE_COOP}/${layer.dataset}/overviews/year=${year}/${String(month).padStart(2, '0')}.parquet`
  return readBlocks(url, layer.column, factor(layer, month), onProgress)
}

/** One calendar month of the dataset's climatology overviews: each block's normal (4 x 4 means of _mean). */
export function loadNormalsOverview(layer, month, onProgress = () => {}) {
  const url = `${SOURCE_COOP}/${layer.dataset}/climatology_overviews/${String(month).padStart(2, '0')}.parquet`
  return readBlocks(url, `${layer.column}_mean`, factor(layer, month), onProgress)
}

async function readBlocks(url, column, f, onProgress) {
  const stats = newStats(), level = 2
  const file = await countedFile(url, stats)
  const w = Math.ceil(COLS / 2 ** level), values = new Float32Array(Math.ceil(ROWS / 2 ** level) * w).fill(NaN)
  await parquetRead({ file, compressors, initialFetchSize: TAIL, columns: ['block_row', 'block_col', column],
    onComplete(rows) { for (const [r, c, v] of rows) if (v !== null) values[r * w + c] = v * f } })
  onProgress(1, stats.bytes, stats.bytes)
  stats.read = performance.now() - stats.t0; stats.level = level
  return { values, stats }
}

/** One ERA5-Static field: level 2, the 4 x 4 blocks of overviews/static.parquet (one file, every field); level 0,
 *  one column of static.parquet, which stores its own cell positions (read once). Class fields: code 0 (no type
 *  assigned, mostly ocean) -> NaN, left uncoloured. */
export async function loadStatic(layer, level, onProgress = () => {}) {
  const classes = layer.scale.type === 'classes', f = factor(layer)
  let values, stats
  if (level === 2) {
    ({ values, stats } = await readBlocks(`${SOURCE_COOP}/${layer.dataset}/overviews/static.parquet`, layer.column, f, onProgress))
  } else {
    stats = newStats()
    const progress = { total: 0, done: 0, expected: 0,
      report: () => onProgress(progress.done / Math.max(progress.total, 1), stats.bytes, progress.expected) }
    const url = `${SOURCE_COOP}/${layer.dataset}/static.parquet`
    stats.firstOfDataset = !positions.has(layer.dataset)
    if (stats.firstOfDataset) positions.set(layer.dataset, readColumns(url,
      [['grid_row_u', Int16Array], ['grid_col_r', Int16Array]], stats, progress).then(({ grid_row_u: r, grid_col_r: c }) => {
      const index = new Int32Array(r.length)
      for (let i = 0; i < r.length; i++) index[i] = (r[i] + ROWS / 2) * COLS + c[i] + COLS / 2
      return index
    }))
    const [index, cols] = await Promise.all([positions.get(layer.dataset), readColumns(url, [[layer.column, Float32Array]], stats, progress)])
    const v = cols[layer.column]
    values = new Float32Array(ROWS * COLS).fill(NaN)
    for (let i = 0; i < v.length; i++) values[index[i]] = v[i] * f
    stats.read = performance.now() - stats.t0; stats.cells = v.length
  }
  if (classes) for (let i = 0; i < values.length; i++) if (values[i] === 0) values[i] = NaN
  return { values, stats }
}

/** The row of a cell in every file of a dataset (the files share cells.parquet's order), or -1. */
export async function cellRow(dataset, row, col) {
  const quiet = { total: 0, done: 0, expected: 0, report() {} }
  const index = await cellPositions(dataset, newStats(), quiet)
  return index.indexOf((row + ROWS / 2) * COLS + col + COLS / 2)
}

/** Every month of one cell's series, read from the monthly files PARALLEL at a time: per file its tail (footer)
 *  and the column chunk of the row group holding the cell, the whole chunk, as Parquet stores it.
 *  onValue(k, value) as months arrive (k counts months from the series' first January); stop() ends early. */
export function loadCellSeries(layer, rowIndex, onValue) {
  const stats = newStats(), queue = []
  const [a, b] = layer.series
  for (let y = a, k = 0; y <= b; y++) for (let m = 1; m <= 12; m++, k++) queue.push([k, y, m])
  stats.months = queue.length
  let stopped = false, tailSize = TAIL         // after the first footer: just that size and a margin (files are alike)
  const done = Promise.all(Array.from({ length: PARALLEL }, async () => {
    for (let job; !stopped && (job = queue.shift());) {
      const [k, y, m] = job
      const url = `${SOURCE_COOP}/${layer.dataset}/series/year=${y}/${String(m).padStart(2, '0')}.parquet`
      let value = NaN
      try {
        const file = await countedFile(url, stats, tailSize)
        const metadata = await parquetMetadataAsync(file, { initialFetchSize: tailSize })
        tailSize = Math.min(TAIL, Math.max(tailSize === TAIL ? 0 : tailSize, metadata.metadata_length + 8 + 8192))
        await parquetRead({ file, metadata, compressors, columns: [layer.column], rowStart: rowIndex, rowEnd: rowIndex + 1,
          onComplete(rows) { const v = rows[0]?.[0]; if (v !== null && v !== undefined) value = v * factor(layer, m) } })
      } catch { /* a missing month stays NaN */ }
      onValue(k, value, stats)
    }
  })).then(() => { stats.read = performance.now() - stats.t0; return stats })
  return { done, stop: () => { stopped = true }, stats }
}

/** One month of a layer's climatology preview image: RGBA pixels, width x width/2. */
export async function loadPreview(layer, month) {
  const stats = { bytes: 0, requests: 1, t0: performance.now() }
  // revalidated with the server: a cached image from an earlier build (another layout) is never used
  const blob = await (await fetch(layer.preview.replace('{MM}', String(month).padStart(2, '0')) + location.search, { cache: 'no-cache' })).blob()
  stats.bytes = blob.size
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })  // colours as stored
  if (bitmap.width !== COLS || bitmap.height !== ROWS) {
    throw new Error(`preview image is ${bitmap.width} x ${bitmap.height}, expected ${COLS} x ${ROWS} (one pixel per cell); rebuild it with build_images.py`)
  }
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), ctx = canvas.getContext('2d')
  ctx.drawImage(bitmap, 0, 0)
  stats.read = performance.now() - stats.t0
  return { rgba: ctx.getImageData(0, 0, bitmap.width, bitmap.height).data, width: bitmap.width, stats }
}
