// Core-Weather for one sample, from source.coop: the hourly (±24 h) and daily (±30 d) rows of its acquisition.
//
//   sample (cell name, timestamp "20221211T114501") -> <hourly|daily>/year=YYYY/YYYY-MM-DD.parquet (one row group,
//     rows sorted by grid_cell) -> footer, grid_cell and acquired (whole column, ~20 KB) -> the sample's row range
//     -> the chart columns for that range only -> one small chart per variable, step 0 marked
//   the row ranges are kept: a variable added later ("More variables") is one more read of its columns
//   ERA5 for temperature, precipitation and cloud: it covers every cell (ERA5-Land is land only, and south of 57.1°S
//   is not filled yet). The daily temperature chart draws the mean with the min-max range as a band.

import { compressors, newStats, openFile, parquetRead } from './parquet.js'

export const WEATHER = 'https://data.source.coop/major-tom/core-weather'

// [column, label, source and statistic, unit, value as shown, mark, band columns]: line (states), bars from zero
// (amounts), dots (one overpass a day); band: the daily min and max drawn around the line
const HOURLY = [
  ['era5_t2m', 'Temperature', 'ERA5, 2 m', '°C', v => v - 273.15, 'line'],
  ['era5_tp', 'Precipitation', 'ERA5', 'mm', v => v * 1000, 'bars'],
  ['era5_tcc', 'Cloud cover', 'ERA5', '%', v => v * 100, 'line'],
]
const DAILY = [
  ['era5_t2m_mean', 'Temperature', 'ERA5, 2 m, daily mean, min–max', '°C', v => v - 273.15, 'line',
    ['era5_t2m_min', 'era5_t2m_max']],
  ['era5_tp_sum', 'Precipitation', 'ERA5, daily sum', 'mm', v => v * 1000, 'bars'],
  ['cams_pm2p5_mean', 'PM2.5', 'CAMS, daily mean', 'µg/m³', v => v * 1e9, 'line'],
  ['s5p_no2', 'NO₂ column', 'Sentinel-5P, daily', 'µmol/m²', v => v * 1e6, 'dots'],
]
/** The variables (variables.json keys) the charts above already show. */
export const CHARTED = ['era5_t2m', 'era5_tp', 'era5_tcc', 'cams_pm2p5', 's5p_no2']

const ms = v => (v instanceof Date ? v.getTime() : typeof v === 'bigint' ? Number(v / 1000000n) : Number(v))
const number = v => (v === null || v === undefined ? null : Number(v))

/** Where one table holds (cell, acquired ms): {url, rowStart, rowEnd, step}, or null if the cell is absent. */
async function findRows(table, day, cell, acquired, step, stats) {
  const url = `${WEATHER}/${table}/year=${day.slice(0, 4)}/${day}.parquet`
  const { file, metadata } = await openFile(url, stats)
  let keys
  await parquetRead({ file, metadata, compressors, columns: ['grid_cell', 'acquired'], rowFormat: 'object',
    onComplete(rows) { keys = rows } })
  let rowStart = -1, rowEnd = -1
  for (let i = 0; i < keys.length; i++) {
    if (keys[i].grid_cell !== cell || ms(keys[i].acquired) !== acquired) { if (rowStart >= 0) break; continue }
    if (rowStart < 0) rowStart = i
    rowEnd = i + 1
  }
  return rowStart < 0 ? null : { url, rowStart, rowEnd, step }
}

/** Some columns of a found row range: {step: [...], <column>: [...]} (the footer is cached by openFile). */
export async function loadColumns(range, columns, stats) {
  const { file, metadata } = await openFile(range.url, stats)
  let rows
  await parquetRead({ file, metadata, compressors, columns: [range.step, ...columns], rowStart: range.rowStart,
    rowEnd: range.rowEnd, rowFormat: 'object', onComplete(r) { rows = r } })
  const out = { step: rows.map(r => Number(r[range.step])) }
  for (const c of columns) out[c] = rows.map(r => number(r[c]))
  return out
}

/** Both tables for one sample: {hourly, daily, ranges, stats}; a table (and its range) is null where Core-Weather
 *  has no row. */
export async function loadWeather(cell, timestamp) {
  const stats = newStats()
  const t = timestamp, day = `${t.slice(0, 4)}-${t.slice(4, 6)}-${t.slice(6, 8)}`
  const acquired = Date.UTC(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8), +t.slice(9, 11), +t.slice(11, 13), +t.slice(13, 15))
  const columns = spec => spec.flatMap(s => [s[0], ...(s[6] ?? [])])
  const [hourly, daily] = await Promise.all([['hourly', 'step_h', HOURLY], ['daily', 'step_d', DAILY]].map(
    async ([table, step, spec]) => {
      const range = await findRows(table, day, cell, acquired, step, stats)
      return range ? { range, data: await loadColumns(range, columns(spec), stats) } : null
    }))
  stats.read = performance.now() - stats.t0
  return { hourly: hourly?.data ?? null, daily: daily?.data ?? null,
    ranges: { hourly: hourly?.range ?? null, daily: daily?.range ?? null }, stats }
}

/** The steps' axis under a table's charts: first step, the acquisition, last step. */
function axis(table, unit) {
  const s0 = table.step[0], s1 = table.step[table.step.length - 1]
  const div = document.createElement('div')
  div.className = 'wx-axis'
  div.innerHTML = `<span>${s0} ${unit}</span><span>acquisition</span><span>+${s1} ${unit}</span>`
  return div
}

/** One block: label, source and the value at the acquisition above a chart of the steps. `remove`: a button that
 *  takes the variable off again (added variables only). */
function block(table, { label, source, units, values, mark, band, remove, format = fixed }) {
  const at0 = values[table.step.indexOf(0)]
  const div = document.createElement('div')
  div.className = 'wx-row'
  const top = document.createElement('div')
  top.className = 'wx-top'
  const name = document.createElement('span')
  name.className = 'wx-label'
  name.textContent = `${label} `
  const small = document.createElement('small')
  small.textContent = source
  name.append(small)
  const value = document.createElement('span')
  value.className = 'wx-value'
  value.textContent = at0 === null || at0 === undefined ? '–' : format(at0)
  if (units) {
    const unit = document.createElement('small')
    unit.textContent = ` ${units}`
    value.append(unit)
  }
  if (remove) {
    const x = document.createElement('button')
    x.type = 'button'; x.className = 'wx-remove'; x.textContent = '×'
    x.setAttribute('aria-label', `Remove ${label}`)
    x.addEventListener('click', remove)
    value.append(x)
  }
  top.append(name, value)
  div.append(top)
  div.insertAdjacentHTML('beforeend', chart(table.step, values, mark, band, format))
  return div
}

/** The built-in charts of one table, then its axis. */
export function weatherRows(table, which) {
  if (!table) return []
  const spec = which === 'hourly' ? HOURLY : DAILY
  const shown = (column, show) => table[column].map(v => (v === null || Number.isNaN(v) ? null : show(v)))
  const blocks = spec.map(([column, label, source, units, show, mark, band]) => block(table, {
    label, source, units, values: shown(column, show), mark, band: band && band.map(c => shown(c, show)) }))
  return [...blocks, axis(table, which === 'hourly' ? 'h' : 'd')]
}

const STAT = /_(mean|sum|min|max|mode)$/

/** An added variable's charts: hourly (where Core-Weather has it hourly) and daily, in the published unit; the
 *  daily label names its statistic, and min and max, where both exist, are drawn as a band around the mean. */
export function addedRows(info, hourly, daily, remove) {
  const name = info.name.charAt(0).toUpperCase() + info.name.slice(1)
  const stat = c => c.match(STAT)?.[1]
  const first = info.daily[0], kind = stat(first)
  const mark = kind === 'sum' ? 'bars' : kind === 'mode' || !kind ? 'dots' : 'line'   // !kind: daily only (CPC, S5P)
  const raw = (table, c) => table[c].map(v => (v === null || Number.isNaN(v) ? null : v))
  const out = []
  if (info.hourly && hourly) {
    out.push(block(hourly, { label: name, source: `${info.source}, hourly, ±24 h · ${info.unit}`, units: '',
      values: raw(hourly, info.column), mark: kind === 'sum' ? 'bars' : kind === 'mode' ? 'dots' : 'line', remove,
      format: fmt }))
  }
  if (daily) {
    const min = info.daily.find(c => stat(c) === 'min'), max = info.daily.find(c => stat(c) === 'max')
    const band = min && max && kind === 'mean' ? [raw(daily, min), raw(daily, max)] : null
    const what = kind ? `daily ${kind}${band ? ' and min–max' : ''}` : 'daily'
    out.push(block(daily, { label: name, source: `${info.source}, ${what}, ±30 d · ${info.unit}`, units: '',
      values: raw(daily, first), mark, band, remove: out.length ? null : remove, format: fmt }))
  }
  return out
}

/** A built-in chart's value, in its converted unit (°C, mm, %, µg/m³). */
const fixed = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2))

/** An added variable's value, in its published unit: plain between 0.01 and 10^5, else in powers of ten (fluxes
 *  reach 10^7, gases 10^-5). */
const fmt = v => (v !== 0 && (Math.abs(v) >= 1e5 || Math.abs(v) < 0.01) ? v.toExponential(2)
  : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2))

/** A chart of one series over the steps: its own y range (from zero for bars), the acquisition as a vertical line
 *  with a dot, the range's ends written at the right; `band` [low, high]: a shaded range around the line. Drawn at
 *  300 x 44 and scaled as a whole (no distortion). */
function chart(steps, values, mark, band, format = fixed) {
  const W = 300, H = 44, L = 2, R = 40, T = 5, B = 5
  const known = [...values, ...(band ? [...band[0], ...band[1]] : [])].filter(v => v !== null)
  const empty = `<svg class="wx-chart" viewBox="0 0 ${W} ${H}" aria-hidden="true"><text x="${(W - R) / 2}" y="${H / 2 + 4}" class="wx-none">no data</text></svg>`
  if (!values.some(v => v !== null)) return empty
  let lo = Math.min(...known), hi = Math.max(...known)
  if (mark === 'bars') lo = Math.min(lo, 0)
  if (hi === lo) hi = lo + 1
  const s0 = steps[0], s1 = steps[steps.length - 1], step = (W - L - R) / (s1 - s0)
  const x = s => L + (s - s0) * step
  const y = v => H - B - ((v - lo) / (hi - lo)) * (H - T - B)
  let body = ''
  if (band) {                                          // runs where both ends are known: high forwards, low back
    const runs = [[]]
    steps.forEach((s, i) => (band[0][i] === null || band[1][i] === null ? runs.push([]) : runs[runs.length - 1].push(i)))
    for (const run of runs.filter(r => r.length)) {
      const top = run.map((i, k) => `${k ? 'L' : 'M'}${x(steps[i]).toFixed(1)},${y(band[1][i]).toFixed(1)}`).join('')
      const bottom = [...run].reverse().map(i => `L${x(steps[i]).toFixed(1)},${y(band[0][i]).toFixed(1)}`).join('')
      body += `<path class="wx-band" d="${top}${bottom}Z"/>`
    }
  }
  if (mark === 'bars') {
    const w = Math.max(step * 0.7, 1)
    let bars = ''
    steps.forEach((s, i) => {
      if (values[i] > 0) bars += `<rect x="${(x(s) - w / 2).toFixed(1)}" y="${y(values[i]).toFixed(1)}" width="${w.toFixed(1)}" height="${(y(0) - y(values[i])).toFixed(1)}" rx="1"/>`
    })
    body += `<line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" class="wx-base"/><g class="wx-bars">${bars}</g>`
  } else if (mark === 'dots') {
    let dots = ''
    steps.forEach((s, i) => { if (values[i] !== null) dots += `<circle cx="${x(s).toFixed(1)}" cy="${y(values[i]).toFixed(1)}" r="2"/>` })
    body += `<g class="wx-dots">${dots}</g>`
  } else {
    const runs = [[]]
    steps.forEach((s, i) => (values[i] === null ? runs.push([]) : runs[runs.length - 1].push([x(s), y(values[i])])))
    for (const run of runs.filter(r => r.length)) {
      const line = run.map(([a, b], k) => `${k ? 'L' : 'M'}${a.toFixed(1)},${b.toFixed(1)}`).join('')
      if (!band) body += `<path class="wx-area" d="${line}L${run[run.length - 1][0].toFixed(1)},${H - B}L${run[0][0].toFixed(1)},${H - B}Z"/>`
      body += `<path class="wx-line" d="${line}"/>`
    }
  }
  const i0 = steps.indexOf(0), v0 = values[i0]
  const now = `<line x1="${x(0)}" x2="${x(0)}" y1="${T - 3}" y2="${H - B}" class="wx-zero"/>` +
    (v0 !== null && v0 !== undefined ? `<circle cx="${x(0)}" cy="${y(v0).toFixed(1)}" r="3.5" class="wx-now"/>` : '')
  const ends = `<text x="${W}" y="${T + 6}" class="wx-tick">${format(hi)}</text><text x="${W}" y="${H - B}" class="wx-tick">${format(lo)}</text>`
  return `<svg class="wx-chart" viewBox="0 0 ${W} ${H}" aria-hidden="true">${body}${now}${ends}</svg>`
}
