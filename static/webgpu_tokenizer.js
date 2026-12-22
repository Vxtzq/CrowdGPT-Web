/* Minimal Qwen/GPT byte-level BPE decoder for displaying browser trainer predictions. */
{
const TOKENIZER_URL = 'https://huggingface.co/Vxtzq/Crowd-v1.6/resolve/main/tokenizer.json'
const TOKENIZER_URL_V17 = 'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/main/tokenizer.json'
const CACHE_NAME = 'crowdgpt-tokenizer-v1'
let loading = null
let loadingUrl = null
let cached = null
let cachedUrl = null

function buildByteMap() {
  const bs = []
  for (let b = 33; b <= 126; b++) bs.push(b)
  for (let b = 161; b <= 172; b++) bs.push(b)
  for (let b = 174; b <= 255; b++) bs.push(b)
  const cs = bs.slice()
  let n = 0
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b)
      cs.push(256 + n)
      n += 1
    }
  }
  const byCode = new Map()
  for (let i = 0; i < bs.length; i++) byCode.set(cs[i], bs[i])
  return byCode
}

async function load(url = TOKENIZER_URL) {
  if (cached && cachedUrl === url) return cached
  if (loading && loadingUrl === url) return loading
  loadingUrl = url
  loading = (async () => {
    let response = null
    const canCache = (() => { try { return typeof caches !== 'undefined' && location.protocol !== 'file:' } catch { return false } })()
    try {
      if (canCache) {
        const cache = await caches.open(CACHE_NAME)
        response = await cache.match(url)
      }
    } catch {}
    if (!response) {
      response = await fetch(url)
      if (!response.ok) throw new Error(`Tokenizer HTTP ${response.status}`)
      try {
        if (canCache) {
          const cache = await caches.open(CACHE_NAME)
          await cache.put(url, response.clone())
        }
      } catch {}
    }
    const json = await response.json()
    const vocab = json.model?.vocab || {}
    const idToToken = []
    let maxId = 0
    for (const [token, id] of Object.entries(vocab)) {
      idToToken[id] = token
      if (id > maxId) maxId = id
    }
    const added = new Map()
    for (const item of json.added_tokens || []) {
      added.set(item.id, item.content)
      idToToken[item.id] = item.content
      if (item.id > maxId) maxId = item.id
    }
    cached = {
      idToToken, added, byteMap: buildByteMap(), maxId,
      tokenText: (id) => tokenText(id),
      decodeIds: (ids) => decodeIds(ids),
    }
    cachedUrl = url
    return cached
  })()
  try { return await loading } finally { loading = null; loadingUrl = null }
}

function tokenBytes(tok, byteMap) {
  const bytes = []
  for (const ch of tok) {
    const cp = ch.codePointAt(0)
    const b = byteMap.get(cp)
    if (b !== undefined) bytes.push(b)
  }
  return bytes
}

function tokenText(id) {
  const t = cached
  if (!t) return `#${id}`
  if (t.added.has(id)) return t.added.get(id)
  const tok = t.idToToken[id]
  if (tok == null) return `#${id}`
  const bytes = new Uint8Array(tokenBytes(tok, t.byteMap))
  const text = new TextDecoder('utf-8').decode(bytes)
  const visible = text.replace(/\n/g, '↵').replace(/\t/g, '⇥')
  return visible.trim() || '␣'
}

function decodeIds(ids) {
  const t = cached
  if (!t) return Array.from(ids, id => `#${id}`).join(' ')
  const chunks = []
  let bytes = []
  const flush = () => {
    if (!bytes.length) return
    chunks.push(new TextDecoder('utf-8').decode(new Uint8Array(bytes)))
    bytes = []
  }
  for (const id of ids) {
    if (t.added.has(id)) {
      flush()
      chunks.push(t.added.get(id))
      continue
    }
    const tok = t.idToToken[id]
    if (tok == null) continue
    bytes.push(...tokenBytes(tok, t.byteMap))
  }
  flush()
  return chunks.join('')
}

window.CrowdGPTWebGPUTokenizer = { load, tokenText, decodeIds, TOKENIZER_URL, TOKENIZER_URL_V17 }
}
