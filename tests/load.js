// The page's scripts are classic scripts that put their API on window. This runs them in Node the
// same way, one after the other in the global scope.
'use strict'
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const ROOT = path.join(__dirname, '..')

class FakeStorage {
  constructor() { this.map = new Map() }
  getItem(k) { return this.map.has(k) ? this.map.get(k) : null }
  setItem(k, v) { this.map.set(k, String(v)) }
  removeItem(k) { this.map.delete(k) }
  clear() { this.map.clear() }
}

globalThis.window = globalThis
for (const name of ['localStorage', 'sessionStorage']) {
  Object.defineProperty(globalThis, name, { value: new FakeStorage(), configurable: true, writable: true })
}

const read = file => fs.readFileSync(path.join(ROOT, file), 'utf8')

// expose names things inside the script's block that it keeps to itself. They are returned.
function load(file, expose = []) {
  let code = read(file)
  if (expose.length) {
    const end = code.lastIndexOf('}')
    code = `${code.slice(0, end)}\nglobalThis.__exposed = { ${expose.join(', ')} }\n}`
  }
  vm.runInThisContext(code, { filename: path.join(ROOT, file) })
  const out = globalThis.__exposed
  delete globalThis.__exposed
  return out
}

module.exports = { ROOT, read, load }
