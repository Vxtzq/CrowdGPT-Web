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

// Every quoted text in the first argument of each name(...) call, so t(a ? 'x' : 'y') counts too.
function firstArgLiterals(code, name) {
  const out = []
  for (const m of code.matchAll(new RegExp(`\\b${name}\\(`, 'g'))) {
    let depth = 0
    for (let i = m.index + m[0].length; i < code.length; i++) {
      const c = code[i]
      if (c === "'" || c === '"' || c === '`') {
        let j = i + 1
        while (j < code.length && code[j] !== c) j += code[j] === '\\' ? 2 : 1
        if (c === "'") out.push(Function(`return ${code.slice(i, j + 1)}`)())
        i = j
      } else if (c === '(' || c === '[' || c === '{') depth++
      else if (c === ')' || c === ']' || c === '}') { if (depth-- === 0) break }
      else if (c === ',' && depth === 0) break
    }
  }
  return out
}

test('every language has the same texts with the same variables', () => {
  const keys = new Set(langs.flatMap(l => Object.keys(DATA[l])))
  for (const l of langs) {
    assert.deepEqual([...keys].filter(k => !(k in DATA[l])), [], `missing in ${l}`)
    for (const [k, v] of Object.entries(DATA[l])) assert.deepEqual(vars(v), vars(k), `${l} ${k}`)
  }
})

test('every text on the page and every literal t() text is translated', () => {
  const used = [...html.matchAll(/data-i18n(?:-[a-z-]+)?="([^"]*)"/g)].map(m => unescape(m[1]))
  for (const text of firstArgLiterals(read('static/train.js'), 't')) used.push(text)
  assert.ok(used.length > 100)
  for (const l of langs) assert.deepEqual([...new Set(used)].filter(k => !(k in DATA[l])), [], `missing in ${l}`)
})

test('every translated text is still used somewhere', () => {
  const escape = s => s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/'/g, '&#39;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  const scripts = fs.readdirSync(path.join(ROOT, 'static')).filter(f => f.endsWith('.js') && f !== 'i18n.js')
  const code = [html, ...scripts.map(f => read(`static/${f}`))].join('\n')
  const unused = Object.keys(DATA.fr).filter(k => !code.includes(k) && !code.includes(escape(k)))
  assert.deepEqual(unused, [])
})

test('the page loads every script, all from one build', () => {
  const files = [...html.matchAll(/(?:src|href)="(static\/[^"?]+\.(?:js|css))(?:\?v=([^"]*))?"/g)]
  for (const [, f] of files) assert.ok(fs.existsSync(path.join(ROOT, f)), f)
  const scripts = files.map(f => f[1]).filter(f => f.endsWith('.js')).sort()
  assert.deepEqual(scripts, fs.readdirSync(path.join(ROOT, 'static')).filter(f => f.endsWith('.js')).map(f => `static/${f}`).sort())
  const builds = new Set([...html.matchAll(/\?v=([\w-]+)/g), ...(html + read('static/i18n.js')).matchAll(/\b(20\d{6}-\d+)\b/g)].map(m => m[1]))
  assert.equal(builds.size, 1, [...builds].join(', '))
})
