/* Browser side of the CrowdGPT coordinator protocol.
   Talks to /fl/task as a WEBGPU/fp32 client, downloads the task's dataset slice from
   Hugging Face, and streams the base weights into Cache Storage for the trainer. */
{
const DEFAULT_SERVER = 'https://server.crowdgpt.net'
const MODELDATA_ENDPOINT = 'https://huggingface.co'
const CLIENT_VERSION = '4.45'
const MIB = 1024 * 1024
const COHORT_MAX_SLICE = 64 * MIB

// The desktop client waits up to 15 minutes for a busy or unreachable coordinator before it gives
// up on a finished task, and the browser does the same.
const UPLOAD_BUDGET_MS = 15 * 60 * 1000
// 502, 504 and 52x come from the proxy while the coordinator restarts or is slow, 503 while it
// aggregates or its upload slots are full, and 429 when it rate limits.
const BUSY = new Set([429, 500, 502, 503, 504, 520, 521, 522, 523, 524])
// On /fl/submit/status a 429, 500 or 503 is the stored outcome of the delta check and comes back on
// every poll, so only the proxy errors are polled again.
const STATUS_BUSY = new Set([...BUSY].filter(s => ![429, 500, 503].includes(s)))
const backoffMs = n => Math.min(60, 5 * 2 ** n) * 1000

const withTimeout = (signal, ms) => {
  if (typeof AbortSignal === 'undefined' || typeof AbortSignal.timeout !== 'function') return signal
  if (!signal) return AbortSignal.timeout(ms)
  return typeof AbortSignal.any === 'function' ? AbortSignal.any([signal, AbortSignal.timeout(ms)]) : signal
}

const sleep = (ms, signal) => new Promise((resolve, reject) => {
  if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'))
  const timer = setTimeout(() => { cleanup(); resolve() }, ms)
  const onAbort = () => { cleanup(); reject(new DOMException('Aborted', 'AbortError')) }
  const cleanup = () => { clearTimeout(timer); signal?.removeEventListener('abort', onAbort) }
  signal?.addEventListener('abort', onAbort, { once: true })
})

function makeDeviceId() {
  const key = 'crowdgpt_device_id'
  try {
    let id = localStorage.getItem(key)
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`)
      localStorage.setItem(key, id)
    }
    return id
  } catch {
    return `browser-${Date.now().toString(36)}`
  }
}

function savedToken() {
  try { return localStorage.getItem('crowdgpt_token') || sessionStorage.getItem('crowdgpt_token') || null } catch { return null }
}

function canUseCacheStorage() {
  if (typeof caches === 'undefined') return false
  try { return location.protocol !== 'file:' } catch { return false }
}

function savedServer() {
  try { return localStorage.getItem('crowdgpt_server') || DEFAULT_SERVER } catch { return DEFAULT_SERVER }
}

async function errorDetail(res) {
  try {
    const j = await res.json()
    const d = j.detail ?? j.message ?? j.reason ?? j.status ?? ''
    return typeof d === 'string' ? d : JSON.stringify(d)
  } catch {
    try { return (await res.text()).slice(0, 200) } catch { return '' }
  }
}

// The desktop client reads a cohort's windows in the order of
// numpy.random.RandomState([slot, epoch]).permutation(n) (transfer/dataset.py), and every
// member of a pool must read the same windows at the same step. This is that legacy MT19937
// stream and its shuffle, bit for bit. Slot 0, epoch 0, n 1279 starts 367, 389, 853, 1052.
function mt19937(key) {
  const N = 624, mt = new Uint32Array(N)
  mt[0] = 19650218
  for (let i = 1; i < N; i++) mt[i] = Math.imul(1812433253, mt[i - 1] ^ (mt[i - 1] >>> 30)) + i
  let i = 1, j = 0
  for (let k = Math.max(N, key.length); k > 0; k--) {
    mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1664525)) + key[j] + j
    if (++i >= N) { mt[0] = mt[N - 1]; i = 1 }
    if (++j >= key.length) j = 0
  }
  for (let k = N - 1; k > 0; k--) {
    mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1566083941)) - i
    if (++i >= N) { mt[0] = mt[N - 1]; i = 1 }
  }
  mt[0] = 0x80000000
  let pos = N
  return () => {
    if (pos >= N) {
      for (let k = 0; k < N; k++) {
        const y = (mt[k] & 0x80000000) | (mt[(k + 1) % N] & 0x7fffffff)
        mt[k] = mt[(k + 397) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0)
      }
      pos = 0
    }
    let y = mt[pos++]
    y ^= y >>> 11
    y ^= (y << 7) & 0x9d2c5680
    y ^= (y << 15) & 0xefc60000
    y ^= y >>> 18
    return y >>> 0
  }
}

function permutation(n, slot, epoch) {
  const out = new Uint32Array(n)
  for (let i = 0; i < n; i++) out[i] = i
  const next = mt19937([slot >>> 0, epoch >>> 0])
  for (let i = n - 1; i > 0; i--) {
    // Same as numpy's random_interval, which masks with the smallest all-ones value >= i and redraws until j <= i.
    let mask = i
    mask |= mask >>> 1; mask |= mask >>> 2; mask |= mask >>> 4; mask |= mask >>> 8; mask |= mask >>> 16
    let j
    do { j = (next() & mask) >>> 0 } while (j > i)
    const t = out[i]; out[i] = out[j]; out[j] = t
  }
  return out
}

class CoordinatorError extends Error {
  constructor(message, status = 0, detail = '', reason = '') {
    super(message)
    this.name = 'CoordinatorError'
    this.status = status
    this.detail = detail
    this.reason = reason
  }
}

class Coordinator {
  constructor(opts = {}) {
    this.server = String(opts.server || savedServer()).replace(/\/+$/, '')
    this.backend = opts.backend || null
    this.token = opts.token !== undefined ? opts.token : savedToken()
    this.deviceId = opts.deviceId || makeDeviceId()
    let savedTps = 0
    try { savedTps = Number(localStorage.getItem('crowdgpt_webgpu_tps')) || 0 } catch {}
    this.tokensPerSec = Number(opts.tokensPerSec || savedTps || 80)
  }

  headers() {
    const b = this.backend || {}
    const info = b.info || {}
    const gpu = String(info.description || info.device || b.name || 'WebGPU adapter')
      .replace(/\s+/g, ' ').trim()
    let savedBudget = 0
    try { savedBudget = Number(localStorage.getItem('crowdgpt_vram_budget') || 0) } catch {}
    const reportedVram = Number(b.vramBudgetGb || savedBudget || b.vramTotal || 12)
    const h = {
      'X-Client-Backend': 'WEBGPU',
      'X-Client-Batch-Size': '2',
      'X-Client-Batch-Size-Declared': '2',
      'X-Client-Batch-Size-V17': '1',
      'X-Client-Batch-Size-Declared-V17': '1',
      'X-Client-Oom-Downscales': '0',
      'X-Client-Vram-Gb': String(reportedVram.toFixed(2)),
      'X-Client-Tokens-Per-Sec': String(Math.round(this.tokensPerSec || 0)),
      'X-Client-Tokens-Per-Sec-Fp32': String(Math.round(this.tokensPerSec || 0)),
      'X-Client-Gpu-Name': gpu,
      'X-Client-Autocast': 'fp32',
      'X-Client-Optim': 'adamw_fp32',
      'X-Client-Optim-Can-Fp32': '1',
      'X-Client-Optim-Can-8bit': '0',
      'X-Client-Engram': '1',
      'X-Client-SPK3': 'v17-fp32-1',
      'X-Client-Delta-Codec': 'sparse',
      'X-Client-Engram-Codec': 'q4',
      'X-Client-Target-Lr': '1',
      'X-Client-Target-Warmup': '1',
      // Crowd-v1.7 trains with the desktop client's rows, accumulation, warmup and clipping,
      // so the server may pair this tab with an fp32 desktop pool after its fallback wait.
      'X-Client-Train-Recipe': 'desktop',
      'X-Client-Compiled': '0',
      'X-Client-Model-Versions': 'v1.6,v1.7',
      'X-Client-DeltaNet-Kernel': 'torch',
      'X-Client-Device': this.deviceId,
      'X-Client-Compute-Cap': '',
      'X-Client-Version': CLIENT_VERSION,
    }
    if (this.token) h.Authorization = `Bearer ${this.token}`
    return h
  }

  _saveToken(token, remember = true) {
    this.token = token
    try {
      if (remember) {
        localStorage.setItem('crowdgpt_token', token)
        sessionStorage.removeItem('crowdgpt_token')
      } else {
        sessionStorage.setItem('crowdgpt_token', token)
        localStorage.removeItem('crowdgpt_token')
      }
    } catch {}
  }

  async login(username, password, remember = true) {
    const r = await fetch(`${this.server}/auth/login`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    if (!r.ok) throw new CoordinatorError('Login failed.', r.status, await errorDetail(r))
    const j = await r.json()
    if (!j.token) throw new CoordinatorError('Login response had no token.', r.status)
    this._saveToken(j.token, remember)
    return j
  }

  async register(username, email, password, remember = true) {
    const r = await fetch(`${this.server}/auth/register`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, email, password }),
    })
    if (!r.ok) throw new CoordinatorError('Registration failed.', r.status, await errorDetail(r))
    const j = await r.json()
    if (!j.token) throw new CoordinatorError('Registration response had no token.', r.status)
    this._saveToken(j.token, remember)
    return j
  }

  async me() {
    if (!this.token) return null
    const r = await fetch(`${this.server}/auth/me`, { headers: { Authorization: `Bearer ${this.token}` } })
    if (r.status === 401) return null
    if (!r.ok) throw new CoordinatorError('Session check failed.', r.status, await errorDetail(r))
    return r.json()
  }

  async _sha256Hex(bytes) {
    const digest = await crypto.subtle.digest('SHA-256', bytes)
    return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join('')
  }

  // Repeats a request while the coordinator is unreachable or busy, until budgetMs runs out.
  // Returns the last answer, or throws when the last try got no answer at all.
  async _whileBusy(request, budgetMs, opts = {}, busy = BUSY) {
    const deadline = Date.now() + budgetMs
    for (let n = 0; ; n++) {
      let res = null
      let err = null
      try { res = await request() } catch (e) {
        if (e?.name === 'AbortError') throw e
        err = e
      }
      if (res && !busy.has(res.status)) return res
      const wait = backoffMs(n)
      if (Date.now() + wait > deadline) {
        if (res) return res
        throw new CoordinatorError(`Cannot reach ${this.server}: ${err?.message || err}`)
      }
      opts.onProgress?.({ phase: 'retry', status: res ? res.status : 0, waitS: wait / 1000 })
      await sleep(wait)
    }
  }

  async _submitChunkedDelta(bytes, meta = {}, opts = {}) {
    const checksum = await this._sha256Hex(bytes)
    let chunkSize = 32 * 1024 * 1024
    for (;;) {
      const chunks = Math.max(1, Math.ceil(bytes.byteLength / chunkSize))
      opts.onProgress?.({ phase: 'init', loaded: 0, total: bytes.byteLength, chunks, index: 0 })
      const initPayload = { ...meta, totalBytes: bytes.byteLength, chunkSize, chunks, checksum }
      const initRes = await this._whileBusy(() => fetch(`${this.server}/fl/submit/init`, {
        method: 'POST',
        headers: { ...this.headers(), 'Content-Type': 'application/json' },
        body: JSON.stringify(initPayload),
      }), UPLOAD_BUDGET_MS, opts)
      if (initRes.status === 413 && chunkSize > 8 * 1024 * 1024) {
        chunkSize = Math.max(8 * 1024 * 1024, Math.floor(chunkSize / 2))
        continue
      }
      if (!initRes.ok) {
        throw new CoordinatorError(`Chunked upload init failed (HTTP ${initRes.status}).`, initRes.status, await errorDetail(initRes))
      }
      const init = await initRes.json()
      const uploadId = init.uploadId
      if (!uploadId) throw new CoordinatorError('Coordinator returned no uploadId.')
      let shrink = false
      for (let idx = 0; idx < chunks; idx++) {
        const start = idx * chunkSize
        const end = Math.min(bytes.byteLength, start + chunkSize)
        const part = bytes.subarray(start, end)
        const partSha = await this._sha256Hex(part)
        const chunkDeadline = Date.now() + UPLOAD_BUDGET_MS
        for (let attempt = 1; ; attempt++) {
          let rr = null
          let err = null
          try {
            rr = await fetch(`${this.server}/fl/submit/chunk?uploadId=${encodeURIComponent(uploadId)}&index=${idx}`, {
              method: 'POST',
              headers: {
                ...this.headers(),
                'Content-Type': 'application/octet-stream',
                'X-Chunk-Sha256': partSha,
              },
              body: part,
            })
          } catch (e) {
            if (e?.name === 'AbortError') throw e
            err = e
          }
          if (rr?.status === 413) {
            if (chunkSize > 8 * 1024 * 1024) { shrink = true; break }
            throw new CoordinatorError('Chunk too large even at minimum chunk size.', 413, await errorDetail(rr))
          }
          if (rr?.ok) break
          const failed = async () => rr
            ? new CoordinatorError(`Chunk ${idx + 1}/${chunks} failed (HTTP ${rr.status}).`, rr.status, await errorDetail(rr))
            : new CoordinatorError(`Cannot reach ${this.server}: ${err?.message || err}`)
          // 404 and 409 mean the coordinator dropped or closed this upload, so another try cannot help.
          if (rr && !BUSY.has(rr.status) && rr.status !== 408) throw await failed()
          const wait = rr?.status === 429 ? 30000 : Math.min(30000, 1000 * 2 ** attempt)
          if (Date.now() + wait > chunkDeadline) throw await failed()
          opts.onProgress?.({ phase: 'retry', status: rr ? rr.status : 0, waitS: wait / 1000 })
          await sleep(wait)
        }
        if (shrink) break
        opts.onProgress?.({
          phase: 'upload', loaded: Math.min(bytes.byteLength, end),
          total: bytes.byteLength, chunks, index: idx + 1,
        })
      }
      if (shrink) {
        chunkSize = Math.max(8 * 1024 * 1024, Math.floor(chunkSize / 2))
        continue
      }
      opts.onProgress?.({ phase: 'finalize', loaded: bytes.byteLength, total: bytes.byteLength, chunks, index: chunks })
      // One 15 minute budget for the whole finalize, every post and poll included.
      const deadline = Date.now() + UPLOAD_BUDGET_MS
      const left = () => Math.max(0, deadline - Date.now())
      const finalize = () => this._whileBusy(() => fetch(`${this.server}/fl/submit/finalize`, {
        method: 'POST',
        headers: { ...this.headers(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ uploadId, async: true, taskId: meta.taskId }),
      }), left(), opts)
      const statusUrl = `${this.server}/fl/submit/status?uploadId=${encodeURIComponent(uploadId)}&taskId=${encodeURIComponent(meta.taskId || '')}`
      let resultRes = await finalize()
      // 202 means the coordinator is still checking the delta.
      for (let n = 0; resultRes.status === 202;) {
        if (Date.now() >= deadline) {
          throw new CoordinatorError('No answer from the coordinator about this delta after 15 minutes, it may still count.', 202)
        }
        await sleep(5000)
        resultRes = await this._whileBusy(() => fetch(statusUrl, { headers: this.headers() }), left(), opts, STATUS_BUSY)
        if (resultRes.status !== 503 && resultRes.status !== 429) continue
        // A stored 503 or 429 means the check gave up for now, as no upload slot came free or the
        // minimum training time was not met yet. The coordinator reopened the upload, and only a new
        // post runs the check again. Every other answer is final, like on the desktop. A round that
        // ended closed the upload, a 400 Finalize failed is a crash the same delta would most likely
        // hit again, and after a 500 the upload stays marked as finalizing so a new post only gets 202.
        if (/round_ended_during_upload|stale_round/.test(await errorDetail(resultRes.clone()))) break
        const wait = backoffMs(n++)
        if (Date.now() + wait > deadline) break
        opts.onProgress?.({ phase: 'retry', status: resultRes.status, waitS: wait / 1000 })
        await sleep(wait)
        resultRes = await finalize()
      }
      if (!resultRes.ok) {
        throw new CoordinatorError(`Chunked upload finalize failed (HTTP ${resultRes.status}).`, resultRes.status, await errorDetail(resultRes))
      }
      try { return await resultRes.json() } catch { return {} }
    }
  }

  async submitDelta(bytes, meta = {}, opts = {}) {
    const body = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
    const directLimit = 64 * 1024 * 1024
    if (body.byteLength <= directLimit) {
      opts.onProgress?.({ phase: 'upload', loaded: 0, total: body.byteLength, chunks: 1, index: 0 })
      const headers = {
        ...this.headers(),
        'Content-Type': 'application/octet-stream',
        'Content-Encoding': 'gzip',
      }
      let r = null
      try {
        r = await fetch(`${this.server}/fl/submit`, { method: 'POST', headers, body })
      } catch (e) {
        // No answer, so try the chunked path below. If the delta did land, its finalize answers that the
        // coordinator already has it. When that delta completed the pool, init answers 403 instead.
        if (e?.name === 'AbortError') throw e
      }
      if (r?.ok) {
        opts.onProgress?.({ phase: 'finalize', loaded: body.byteLength, total: body.byteLength, chunks: 1, index: 1 })
        try { return await r.json() } catch { return {} }
      }
      if (r && r.status !== 413 && !BUSY.has(r.status)) {
        throw new CoordinatorError(`Delta upload failed (HTTP ${r.status}).`, r.status, await errorDetail(r))
      }
    }
    return this._submitChunkedDelta(body, meta, opts)
  }

  startHeartbeat(taskId, opts = {}) {
    this.stopHeartbeat()
    const hb = { stopped: false, timer: 0, taskId: taskId || null }
    this._heartbeat = hb
    const interval = Math.max(5000, Number(opts.intervalMs || 15000))
    const beat = async () => {
      if (hb.stopped) return
      try {
        const qs = hb.taskId ? `?taskId=${encodeURIComponent(hb.taskId)}` : ''
        const r = await fetch(`${this.server}/fl/heartbeat${qs}`, { headers: this.headers() })
        if (!r.ok) return
        const j = await r.json().catch(() => ({}))
        if (j.status === 'blocked') opts.onBlocked?.()
        else if (hb.taskId && j.task === 'gone') opts.onGone?.()
      } catch {}
    }
    beat()
    hb.timer = setInterval(beat, interval)
  }

  stopHeartbeat() {
    const hb = this._heartbeat
    if (!hb) return
    hb.stopped = true
    if (hb.timer) clearInterval(hb.timer)
    this._heartbeat = null
  }

  async pollTask(opts = {}) {
    const signal = opts.signal
    const intervalMs = opts.intervalMs || 3000
    let down = 0
    while (!signal?.aborted) {
      let r = null
      try {
        r = await fetch(`${this.server}/fl/task?format=fp32&skip_weights=true`, {
          headers: this.headers(), signal: withTimeout(signal, 30000),
        })
      } catch (e) {
        if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      }
      // A dropped connection or a busy coordinator is not the end of the wait, so try again later.
      if (!r || BUSY.has(r.status)) {
        opts.onWait?.({ fill: 0, size: 0, message: r ? `Coordinator busy (HTTP ${r.status})` : 'Coordinator not reachable' })
        await sleep(backoffMs(down++), signal)
        continue
      }
      down = 0
      if (r.status === 401) throw new CoordinatorError('Sign in again.', 401, await errorDetail(r))
      if (r.status === 403) throw new CoordinatorError('Coordinator rejected this browser.', 403, await errorDetail(r), 'forbidden')
      if (r.status === 426) {
        const detail = await errorDetail(r)
        throw new CoordinatorError(`Update required: ${detail}`, 426, detail, 'update_required')
      }
      if (!r.ok) {
        throw new CoordinatorError(`Task request failed (HTTP ${r.status}).`, r.status, await errorDetail(r))
      }
      const ct = (r.headers.get('content-type') || '').toLowerCase()
      if (r.headers.get('X-Status') === 'wait' && ct.includes('json')) {
        const body = await r.json().catch(() => ({}))
        const fill = Number(r.headers.get('X-Pool-Fill') || body.poolFill || 0)
        const size = Number(r.headers.get('X-Pool-Size') || body.poolSize || 2)
        opts.onWait?.({ fill, size, message: body.message || '' })
        await sleep(intervalMs, signal)
        continue
      }
      if (r.ok && ct.includes('json')) {
        const md = await r.json()
        if (md.status === 'wait') {
          opts.onWait?.({ fill: Number(md.poolFill || 0), size: Number(md.poolSize || 2), message: md.message || '' })
          await sleep(intervalMs, signal)
          continue
        }
        return md
      }
      throw new CoordinatorError('Unexpected task response from coordinator.', r.status, await errorDetail(r))
    }
    throw new DOMException('Aborted', 'AbortError')
  }
}

function datasetSliceSpec(md, chunkSize) {
  const dc = md.datasetConfig || {}
  const cc = md.crossCheck || {}
  const sc = md.shardConfig || {}
  const tokenBytes = Number(dc.tokenBytes || (md.modelVersion === 'v1.7' ? 2 : 4)) === 2 ? 2 : 4
  const tps = Number(dc.tokensPerSample || 65)
  const steps = Number(cc.targetLocalSteps || 500)
  const bs = Number(cc.targetBatchSize || 2)
  const sub = Number(dc.subChunkSize || 10 * MIB)
  const cohort = Boolean(cc.enabled)
  const need = Math.ceil(Math.max(0, steps) * Math.max(0, bs) * tps * tokenBytes / MIB) * MIB
  const slice = cohort
    ? Math.max(1, Math.min(chunkSize, Math.max(sub, Math.min(need, COHORT_MAX_SLICE))))
    : Math.max(1, Math.min(chunkSize, sub))
  const slot = cohort ? Number(cc.targetSeed ?? sc.slot ?? 0) : Number(sc.slot ?? 0)
  const off = (slot % Math.max(1, Math.floor(chunkSize / slice))) * slice
  return {
    repoId: dc.repoId || 'Vxtzq/CrowdGPT',
    chunkIdx: Number(dc.chunkIdx || 0),
    tokenBytes, tps, steps, bs, slice, slot, off, cohort,
    end: Math.min(off + slice, chunkSize) - 1,
  }
}

async function findDatasetChunk(repoId, chunkIdx, signal) {
  const base = `${MODELDATA_ENDPOINT}/datasets/${repoId}/resolve/main/chunks/`
  let lastErr = null
  for (let attempt = 0; attempt < 4; attempt++) {
    for (const name of [`chunk_${String(chunkIdx).padStart(4, '0')}.bin`, `chunk_${chunkIdx}.bin`]) {
      const url = base + name
      try {
        const h = await fetch(url, { method: 'HEAD', signal })
        if (h.ok) {
          const len = Number(h.headers.get('content-length') || 0)
          if (len > 0) return { url, size: len }
        }
      } catch (e) { lastErr = e; if (e.name === 'AbortError') throw e }
      try {
        const r = await fetch(url, { headers: { Range: 'bytes=0-0' }, signal })
        if (r.status === 206 || r.ok) {
          const cr = r.headers.get('content-range') || ''
          const total = Number((cr.match(/\/(\d+)$/) || [])[1] || 0)
          const cancel = r.body?.cancel?.()
          if (total > 0) return { url, size: total }
        }
      } catch (e) { lastErr = e; if (e.name === 'AbortError') throw e }
    }
    await sleep(500 * 2 ** attempt, signal)
  }
  throw new Error(`No dataset chunk ${chunkIdx} found${lastErr ? `: ${lastErr.message}` : ''}`)
}

async function readStreamWithProgress(response, total, onProgress, signal) {
  const reader = response.body.getReader()
  const chunks = []
  let loaded = 0
  while (true) {
    if (signal?.aborted) { try { await reader.cancel() } catch {} ; throw new DOMException('Aborted', 'AbortError') }
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    loaded += value.byteLength
    onProgress?.({ loaded, total: total || Number(response.headers.get('content-length') || 0) })
  }
  const out = new Uint8Array(loaded)
  let pos = 0
  for (const c of chunks) { out.set(c, pos); pos += c.byteLength }
  return out
}

async function downloadDataset(md, opts = {}) {
  const found = await findDatasetChunk(md.datasetConfig?.repoId || 'Vxtzq/CrowdGPT', md.datasetConfig?.chunkIdx || 0, opts.signal)
  const spec = datasetSliceSpec(md, found.size)
  opts.onProgress?.({ phase: 'dataset', loaded: 0, total: spec.end - spec.off + 1, label: 'dataset chunk' })
  const want = spec.end - spec.off + 1
  let raw = null
  let lastErr = null
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      const r = await fetch(found.url, { headers: { Range: `bytes=${spec.off}-${spec.end}` }, signal: opts.signal })
      if (!r.ok && r.status !== 206) throw new Error(`Dataset chunk HTTP ${r.status}`)
      raw = await readStreamWithProgress(r, want, p => opts.onProgress?.({ phase: 'dataset', ...p, label: 'dataset chunk' }), opts.signal)
      break
    } catch (e) {
      if (e.name === 'AbortError') throw e
      lastErr = e
      await sleep(500 * 2 ** attempt, opts.signal)
    }
  }
  if (!raw) throw lastErr || new Error('Dataset download failed')
  const usable = raw.byteLength - (raw.byteLength % spec.tokenBytes)
  const tokens = spec.tokenBytes === 2
    ? new Uint16Array(raw.buffer, raw.byteOffset, usable / 2)
    : new Uint32Array(raw.buffer, raw.byteOffset, usable / 4)
  const n = Math.floor(tokens.length / spec.tps)
  let currentEpoch = -1
  let perm = null
  return {
    ...spec,
    tokens,
    tokenCount: tokens.length,
    windows: n,
    getBatch(step, batchSize = spec.bs) {
      if (n === 0) throw new Error('Dataset slice has no windows.')
      const outX = [], outY = []
      for (let i = 0; i < batchSize; i++) {
        const pos = Number(step) * batchSize + i
        const ep = Math.floor(pos / n)
        if (!perm || ep !== currentEpoch) { perm = permutation(n, spec.slot, ep); currentEpoch = ep }
        const w = perm[pos % n]
        const start = w * spec.tps
        outX.push(tokens.subarray(start, start + spec.tps - 1))
        outY.push(tokens.subarray(start + 1, start + spec.tps))
      }
      return { input: outX, target: outY }
    },
  }
}

function weightUrls(md) {
  const w = md.weights || {}
  const repo = w.repo || (String(md.modelVersion || '').toLowerCase() === 'v1.7' ? 'CrowdGPT/Crowd-v1.7' : 'Vxtzq/Crowd-v1.6')
  const rev = w.revision || 'main'
  const files = w.files || {}
  const out = []
  for (const role of ['model', 'engram']) {
    const info = files[role] || {}
    if (role === 'engram' && w.engram === false) continue
    const url = info.url || `${MODELDATA_ENDPOINT}/${repo}/resolve/${rev}/${role === 'model' ? 'model_bf16' : 'engram_bf16'}.safetensors`
    if (!/^https:\/\/huggingface\.co\//.test(url)) throw new Error(`Unexpected weights URL: ${url}`)
    out.push({ role, url, size: Number(info.size || 0), sha256: String(info.sha256 || '').toLowerCase() || null })
  }
  return out
}

async function downloadWeights(md, opts = {}) {
  const list = weightUrls(md)
  let cache = null
  try { if (canUseCacheStorage()) cache = await caches.open('crowdgpt-weights-v1') } catch { cache = null }
  if (!cache) return { files: list, totalBytes: 0, cached: false, skipped: true }
  const total = list.reduce((a, b) => a + (b.size || 0), 0)
  opts.onProgress?.({ phase: 'weights', loaded: 0, total, label: 'weights' })
  let overall = 0
  for (const item of list) {
    let response = null
    if (cache) {
      try { response = await cache.match(item.url) } catch { cache = null }
    }
    if (response) {
      const len = Number(response.headers.get('content-length') || item.size || 0)
      overall += len
      opts.onProgress?.({ phase: 'weights', loaded: overall, total: total || overall, label: item.role })
      continue
    }
    const r = await fetch(item.url, { signal: opts.signal })
    if (!r.ok) throw new Error(`${item.role} weights HTTP ${r.status}`)
    const len = Number(r.headers.get('content-length') || item.size || 0)
    if (cache) {
      const [pass, save] = r.body.tee()
      const put = cache.put(item.url, new Response(save, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {})
      const counted = new Response(pass)
      await readStreamWithProgress(counted, len, p => opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall + p.loaded, total: total || len }), opts.signal)
      await put
    } else {
      await readStreamWithProgress(r, len, p => opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall + p.loaded, total: total || len }), opts.signal)
    }
    overall += len
    opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall, total: total || overall })
  }
  return { files: list, totalBytes: overall, cached: Boolean(cache) }
}

window.CrowdGPTBrowserClient = {
  Coordinator,
  CoordinatorError,
  downloadDataset,
  downloadWeights,
  weightUrls,
  datasetSliceSpec,
  cohortPermutation: permutation,
  CLIENT_VERSION,
  DEFAULT_SERVER,
}
}
