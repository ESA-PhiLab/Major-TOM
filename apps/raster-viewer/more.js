// "More variables": every Core-Weather variable (variables.json, made by ../build_variables.py), in a dialog over
// the map, to add as an extra hourly and daily chart under the built-in ones.
//
//   variables.json (source -> theme -> variable, in source, theme and group order)
//     -> left: the sources with counts; under the chosen source, its themes with counts
//     -> right: the chosen theme's variables, a description once above those that share it (two columns);
//        while searching (name, column, theme, description, source): every match, under source and theme headings
//     -> tick -> added (kept across cells) -> onChange; the charts update in the panel behind the dialog
//   the built-in charts' variables are listed ticked and disabled ("shown above")

const $ = id => document.getElementById(id)

/** An element with a class and, optionally, text (set as text, never as HTML). */
function el(tag, className, text) {
  const e = document.createElement(tag)
  if (className) e.className = className
  if (text !== undefined) e.textContent = text
  return e
}

const cap = text => text.charAt(0).toUpperCase() + text.slice(1)

/** The dialog; returns {added}: the ticked columns, in the order ticked. */
export function morePanel({ variables, charted, onChange }) {
  const added = [], entries = Object.entries(variables), total = entries.length
  const sources = [...new Set(entries.map(([, v]) => v.source))]
  const themesOf = source => [...new Set(entries.filter(([, v]) => v.source === source).map(([, v]) => v.theme))]
  const sel = { source: sources[0], theme: themesOf(sources[0])[0] }

  function count() {
    const text = `${charted.length + added.length} of ${total} charted`
    $('wx-more-count').textContent = text; $('wx-dialog-count').textContent = text
  }

  /** One variable's checkbox row. */
  function choice(column, v) {
    const row = el('label', 'wx-choice'), box = el('input')
    box.type = 'checkbox'; box.dataset.column = column
    box.checked = charted.includes(column) || added.includes(column)
    box.disabled = charted.includes(column)
    box.addEventListener('change', () => {
      if (box.checked) added.push(column); else added.splice(added.indexOf(column), 1)
      count(); onChange(added)
    })
    const text = el('span', '', cap(v.name) + (box.disabled ? ' (shown above)' : ''))
    text.append(el('small', 'unit', v.unit))                     // the unit under the name
    row.append(box, text)
    return row
  }

  /** Variables with a description above each run that shares one, in a two-column grid per run. */
  function runs(list) {
    const out = []
    let last, grid
    for (const [column, v] of list) {
      if (v.about !== last) { out.push(el('div', 'wx-about', last = v.about)); out.push(grid = el('div', 'wx-grid')) }
      grid.append(choice(column, v))
    }
    return out
  }

  function nav() {
    const out = []
    for (const source of sources) {
      const n = entries.filter(([, v]) => v.source === source).length
      const b = el('button', 'wx-nav-source', source)
      b.type = 'button'; b.setAttribute('aria-pressed', String(source === sel.source))
      b.append(el('span', '', String(n)))
      b.addEventListener('click', () => { sel.source = source; sel.theme = themesOf(source)[0]; build() })
      out.push(b)
      if (source !== sel.source) continue
      for (const theme of themesOf(source)) {
        const t = el('button', 'wx-nav-theme', theme)
        t.type = 'button'; t.setAttribute('aria-pressed', String(theme === sel.theme))
        t.append(el('span', '', String(entries.filter(([, v]) => v.source === source && v.theme === theme).length)))
        t.addEventListener('click', () => { sel.theme = theme; build() })
        out.push(t)
      }
    }
    $('wx-nav').replaceChildren(...out)
  }

  function build() {
    const query = $('wx-search').value.trim().toLowerCase()
    nav()
    const out = []
    if (!query) {
      const list = entries.filter(([, v]) => v.source === sel.source && v.theme === sel.theme)
      const heading = el('div', 'wx-heading', `${sel.source} · ${sel.theme} `)
      heading.append(el('span', '', `(${list.length})`))
      out.push(heading, ...runs(list))
    } else {
      const hit = ([c, v]) => [v.name, c, v.theme, v.about, v.source].some(t => t.toLowerCase().includes(query))
      for (const source of sources) {
        for (const theme of themesOf(source)) {
          const list = entries.filter(e => e[1].source === source && e[1].theme === theme && hit(e))
          if (!list.length) continue
          const heading = el('div', 'wx-heading', `${source} · ${theme} `)
          heading.append(el('span', '', `(${list.length})`))
          out.push(heading, ...runs(list))
        }
      }
      if (!out.length) out.push(el('div', 'wx-about', 'No variable matches.'))
    }
    $('wx-groups').replaceChildren(...out)
  }

  const dialog = $('wx-dialog')
  $('wx-more-button').addEventListener('click', () => { build(); dialog.showModal(); $('wx-search').focus() })
  for (const id of ['wx-dialog-close', 'wx-dialog-done']) $(id).addEventListener('click', () => dialog.close())
  dialog.addEventListener('click', e => { if (e.target === dialog) dialog.close() })     // a click on the backdrop
  $('wx-search').addEventListener('input', build)
  $('wx-search').placeholder = `Search ${total} variables`
  count()
  return { added }
}
