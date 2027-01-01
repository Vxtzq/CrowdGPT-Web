'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { ROOT, read, load } = require('./load.js')

const { DATA } = load('static/i18n.js', ['DATA'])
const html = read('index.html')
const unescape = s => s.replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
const vars = s => [...s.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort()
const langs = window.CrowdGPTI18N.languages.filter(l => l !== 'en')

test('every language has the same texts with the same variables', () => {
  const keys = new Set(langs.flatMap(l => Object.keys(DATA[l])))
  for (const l of langs) {
    assert.deepEqual([...keys].filter(k => !(k in DATA[l])), [], `missing in ${l}`)
    for (const [k, v] of Object.entries(DATA[l])) assert.deepEqual(vars(v), vars(k), `${l} ${k}`)
  }
})

test('every text on the page and every literal t() text is translated', () => {
  const used = [...html.matchAll(/data-i18n(?:-[a-z-]+)?="([^"]*)"/g)].map(m => unescape(m[1]))
  for (const m of read('static/train.js').matchAll(/\bt\(('(?:[^'\\\n]|\\.)*')/g)) used.push(Function(`return ${m[1]}`)())
  assert.ok(used.length > 100)
  for (const l of langs) assert.deepEqual([...new Set(used)].filter(k => !(k in DATA[l])), [], `missing in ${l}`)
})

test('the page loads every script, all from one build', () => {
  const files = [...html.matchAll(/(?:src|href)="(static\/[^"?]+\.(?:js|css))(?:\?v=([^"]*))?"/g)]
  for (const [, f] of files) assert.ok(fs.existsSync(path.join(ROOT, f)), f)
  const scripts = files.map(f => f[1]).filter(f => f.endsWith('.js')).sort()
  assert.deepEqual(scripts, fs.readdirSync(path.join(ROOT, 'static')).filter(f => f.endsWith('.js')).map(f => `static/${f}`).sort())
  const builds = new Set([...html.matchAll(/\?v=([\w-]+)/g), ...(html + read('static/i18n.js')).matchAll(/\b(20\d{6}-\d+)\b/g)].map(m => m[1]))
  assert.equal(builds.size, 1, [...builds].join(', '))
})
