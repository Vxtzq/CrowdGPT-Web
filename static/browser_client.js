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
// A 404 on a chunk means the coordinator forgot the upload, after a restart or an idle timeout.
// Like the desktop, the browser then starts the upload again, at most this many times.
const MAX_UPLOAD_RESTARTS = 3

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

// The sign-in token is stored with the server that issued it, and it is only ever sent to that
// server. crowdgpt_server is the server this page trains with. It changes with a new sign-in, or
// when the user goes anonymous.
const TOKEN_KEY = 'crowdgpt_token'
const TOKEN_SERVER_KEY = 'crowdgpt_token_server'
const SERVER_KEY = 'crowdgpt_server'
const HAS_SCHEME = /^[a-z][a-z0-9+.-]*:\/\//i

// The origin of a coordinator address, or null when it can't be used. A bare host gets https.
// Plain http is only allowed for this computer, for development.
function normalizeServer(value) {
  let text = String(value ?? '').trim()
  if (!text) return null
  if (!HAS_SCHEME.test(text)) text = `https://${text}`
  let url
  try { url = new URL(text) } catch { return null }
  if (url.username || url.password) return null
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)
  if (url.protocol !== 'https:' && !(url.protocol === 'http:' && local)) return null
  return url.origin
}

function savedServer() {
  try { return normalizeServer(localStorage.getItem(SERVER_KEY)) || DEFAULT_SERVER } catch { return DEFAULT_SERVER }
}

function saveServer(server) {
  try { localStorage.setItem(SERVER_KEY, server) } catch {}
}

// Where an older build sent a token it stored alone. It used the saved address as typed, so only
// an address with a scheme reached its server. No saved address meant the default server.
function legacyTokenServer() {
  const saved = String(localStorage.getItem(SERVER_KEY) || '').trim()
  if (!saved) return DEFAULT_SERVER
  return HAS_SCHEME.test(saved) ? normalizeServer(saved) : null
}

// The stored sign-in as { token, server }, or null. A token from an older build stays tied to
// the server it was sent to. A token that can't be tied to a server is dropped.
function storedSession() {
  try {
    for (const area of [localStorage, sessionStorage]) {
      const token = area.getItem(TOKEN_KEY)
      if (!token) continue
      const bound = area.getItem(TOKEN_SERVER_KEY)
      const server = bound === null ? legacyTokenServer() : normalizeServer(bound)
      if (server) {
        if (bound === null) area.setItem(TOKEN_SERVER_KEY, server)
        return { token, server }
      }
      area.removeItem(TOKEN_KEY)
      area.removeItem(TOKEN_SERVER_KEY)
    }
  } catch {}
  return null
}

function savedToken(server) {
  const session = storedSession()
  return session && session.server === normalizeServer(server) ? session.token : null
}

// Stores a new sign-in with its server, which becomes the server this page trains with.
function saveSession(server, token, remember = true) {
  try {
    const keep = remember ? localStorage : sessionStorage
    const drop = remember ? sessionStorage : localStorage
    drop.removeItem(TOKEN_KEY)
    drop.removeItem(TOKEN_SERVER_KEY)
    keep.setItem(TOKEN_KEY, token)
    keep.setItem(TOKEN_SERVER_KEY, server)
  } catch {}
  saveServer(server)
}

// Forgets the stored sign-in. With a token given, only while that token is the stored one.
function forgetSession(token = null) {
  try {
    for (const area of [localStorage, sessionStorage]) {
      if (token && area.getItem(TOKEN_KEY) !== token) continue
      area.removeItem(TOKEN_KEY)
      area.removeItem(TOKEN_SERVER_KEY)
    }
  } catch {}
}

function canUseCacheStorage() {
  if (typeof caches === 'undefined') return false
  try { return location.protocol !== 'file:' } catch { return false }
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
    this.server = normalizeServer(opts.server) || savedServer()
    this.backend = opts.backend || null
    // A stored token only goes to the server that issued it.
    this.token = opts.token !== undefined ? opts.token : savedToken(this.server)
    // Called when the heartbeat starts or stops, so when this client takes up or ends a task.
    this.onTaskChange = opts.onTaskChange || null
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
      // Crowd-v1.7 trains with the desktop client's rows, accumulation, warmup and clipping. The
      // coordinator still keeps this recipe in browser-only pools, as the weights and moments are
      // packed bf16. Only 'desktop-v2', which this build does not send, may pair with a desktop.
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

  // login() and register() keep the new token on this client only. keepSession() stores it.
  async login(username, password) {
    const r = await fetch(`${this.server}/auth/login`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    if (!r.ok) throw new CoordinatorError('Login failed.', r.status, await errorDetail(r))
    const j = await r.json()
    if (!j.token) throw new CoordinatorError('Login response had no token.', r.status)
    this.token = j.token
    return j
  }

  async register(username, email, password) {
    const r = await fetch(`${this.server}/auth/register`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, email, password }),
    })
    if (!r.ok) throw new CoordinatorError('Registration failed.', r.status, await errorDetail(r))
    const j = await r.json()
    if (!j.token) throw new CoordinatorError('Registration response had no token.', r.status)
    this.token = j.token
    return j
  }

  keepSession(remember = true) {
    if (this.token) saveSession(this.server, this.token, remember)
  }

  async me() {
    if (!this.token) return null
    const r = await fetch(`${this.server}/auth/me`, { headers: { Authorization: `Bearer ${this.token}` } })
    if (r.status === 401) return null
    if (!r.ok) throw new CoordinatorError('Session check failed.', r.status, await errorDetail(r))
    return r.json()
  }

  // Ends this session on its server (POST /auth/logout) and forgets the token in this browser
  // first. A 401 means the server had ended it already. Resolves to false when it got no answer.
  async logout() {
    const token = this.token
    this.token = null
    if (!token) return true
    forgetSession(token)
    try {
      const r = await fetch(`${this.server}/auth/logout`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
        body: '{}',
      })
      return r.ok || r.status === 401
    } catch {
      return false
    }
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
    let restarts = 0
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
      let forgotten = false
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
          // 404 means the coordinator forgot this upload, so only a new one can help. 409 means it
          // closed the upload, and another try cannot help.
          if (rr?.status === 404 && restarts < MAX_UPLOAD_RESTARTS) { forgotten = true; break }
          if (rr && !BUSY.has(rr.status) && rr.status !== 408) throw await failed()
          const wait = rr?.status === 429 ? 30000 : Math.min(30000, 1000 * 2 ** attempt)
          if (Date.now() + wait > chunkDeadline) throw await failed()
          opts.onProgress?.({ phase: 'retry', status: rr ? rr.status : 0, waitS: wait / 1000 })
          await sleep(wait)
        }
        if (shrink || forgotten) break
        opts.onProgress?.({
          phase: 'upload', loaded: Math.min(bytes.byteLength, end),
          total: bytes.byteLength, chunks, index: idx + 1,
        })
      }
      if (shrink) {
        chunkSize = Math.max(8 * 1024 * 1024, Math.floor(chunkSize / 2))
        continue
      }
      if (forgotten) {
        restarts++
        opts.onProgress?.({ phase: 'restart', restarts, maxRestarts: MAX_UPLOAD_RESTARTS })
        continue
      }
      opts.onProgress?.({ phase: 'finalize', loaded: bytes.byteLength, total: bytes.byteLength, chunks, index: chunks })
      this._handOver(meta)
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

  // The whole delta is about to reach the coordinator, which can take it in even if this tab
  // never hears back. From here releaseTask() keeps the task, as the desktop does after its
  // hand-over, because a release would make the coordinator drop the delta.
  _handOver(meta) {
    if (meta?.taskId) this._handedOver = String(meta.taskId)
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
      this._handOver(meta)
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
        if (!r.ok || hb.stopped) return
        const j = await r.json().catch(() => ({}))
        if (hb.stopped) return
        if (j.status === 'blocked') opts.onBlocked?.()
        else if (hb.taskId && j.task === 'gone') opts.onGone?.()
      } catch {}
    }
    beat()
    hb.timer = setInterval(beat, interval)
    this._taskChanged()
  }

  // Gives an assigned task back (/fl/task/release), so its pool can fill the seat instead of
  // waiting for a delta that will not come. 409 means the delta is already in. A task whose
  // delta went out is never given back (see _handOver).
  async releaseTask(taskId, opts = {}) {
    if (!taskId || String(taskId) === this._handedOver) return false
    try {
      const r = await fetch(`${this.server}/fl/task/release?taskId=${encodeURIComponent(taskId)}`, {
        method: 'POST',
        headers: this.headers(),
        keepalive: Boolean(opts.keepalive),
      })
      return r.ok || r.status === 409
    } catch {
      return false
    }
  }

  stopHeartbeat() {
    const hb = this._heartbeat
    if (!hb) return
    hb.stopped = true
    if (hb.timer) clearInterval(hb.timer)
    this._heartbeat = null
    this._taskChanged()
  }

  // The heartbeat runs from the moment a task is assigned until the task ends.
  get holdsTask() { return Boolean(this._heartbeat) }

  _taskChanged() {
    try { this.onTaskChange?.() } catch {}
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
        // status 0 means no answer at all. The page shows it in the user's language.
        opts.onWait?.({ fill: 0, size: 0, down: true, status: r ? r.status : 0 })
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

const WEIGHTS_CACHE = 'crowdgpt-weights-v1'
const WEIGHT_ATTEMPTS = 4

// SHA-256 fed chunk by chunk. crypto.subtle only hashes a whole buffer, and a weight file is
// too big to hold in memory just for that.
const SHA256_K = new Int32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
])

class Sha256 {
  constructor() {
    this.h = new Int32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19])
    this.w = new Int32Array(64)
    this.tail = new Uint8Array(64)
    this.tailLen = 0
    this.bytes = 0
  }
  _block(b, o) {
    const w = this.w, h = this.h, K = SHA256_K
    for (let i = 0; i < 16; i++, o += 4) w[i] = (b[o] << 24) | (b[o + 1] << 16) | (b[o + 2] << 8) | b[o + 3]
    for (let i = 16; i < 64; i++) {
      const x = w[i - 15], y = w[i - 2]
      const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3)
      const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10)
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0
    }
    let a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7]
    for (let i = 0; i < 64; i++) {
      const s1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))
      const t1 = (k + s1 + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0
      const s0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))
      const t2 = (s0 + ((a & bb) ^ (a & c) ^ (bb & c))) | 0
      k = g; g = f; f = e; e = (d + t1) | 0; d = c; c = bb; bb = a; a = (t1 + t2) | 0
    }
    h[0] = (h[0] + a) | 0; h[1] = (h[1] + bb) | 0; h[2] = (h[2] + c) | 0; h[3] = (h[3] + d) | 0
    h[4] = (h[4] + e) | 0; h[5] = (h[5] + f) | 0; h[6] = (h[6] + g) | 0; h[7] = (h[7] + k) | 0
  }
  update(data) {
    let o = 0
    this.bytes += data.length
    if (this.tailLen) {
      o = Math.min(64 - this.tailLen, data.length)
      this.tail.set(data.subarray(0, o), this.tailLen)
      this.tailLen += o
      if (this.tailLen < 64) return
      this._block(this.tail, 0)
      this.tailLen = 0
    }
    for (; o + 64 <= data.length; o += 64) this._block(data, o)
    if (o < data.length) { this.tail.set(data.subarray(o), 0); this.tailLen = data.length - o }
  }
  hex() {
    const bits = this.bytes * 8
    const pad = new Uint8Array((this.tailLen < 56 ? 56 : 120) - this.tailLen + 8)
    pad[0] = 0x80
    const dv = new DataView(pad.buffer)
    dv.setUint32(pad.length - 8, Math.floor(bits / 4294967296))
    dv.setUint32(pad.length - 4, bits % 4294967296)
    this.update(pad)
    return Array.from(this.h, x => (x >>> 0).toString(16).padStart(8, '0')).join('')
  }
}

function weightUrls(md) {
  const w = md.weights || {}
  // The browser can only read weights from Hugging Face. Without a revision there the coordinator
  // sends source 'coordinator', and resolve/main would be the wrong base for this task.
  if (w.source !== 'huggingface' || !w.revision) {
    throw new Error('This task needs weights that are not on Hugging Face yet. Try again in a few minutes.')
  }
  const repo = w.repo || (String(md.modelVersion || '').toLowerCase() === 'v1.7' ? 'CrowdGPT/Crowd-v1.7' : 'Vxtzq/Crowd-v1.6')
  const rev = w.revision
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

// Only a file that passed its check gets stored (see fetchIntoCache), and these headers say what
// it was checked against.
function cachedWeightsOk(response, item) {
  const size = Number(response.headers.get('x-crowdgpt-size') || -1)
  if (size < 0 || (item.size && size !== item.size)) return false
  return !item.sha256 || response.headers.get('x-crowdgpt-sha256') === item.sha256
}

// Each Hugging Face upload is a new revision, so files of other revisions would only fill the disk.
async function pruneWeightCache(cache, list) {
  const keep = new Set(list.map(f => f.url))
  try {
    for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req)
  } catch {}
}

// Streams one file into the cache, checking its size and SHA-256 on the way. The check runs
// before the last bytes reach the cache, so a file that fails it is never stored. Returns false
// when the browser cannot store the file, so the trainer reads it from the network instead.
async function fetchIntoCache(cache, item, onBytes, signal) {
  let lastErr = null
  for (let attempt = 0; attempt < WEIGHT_ATTEMPTS; attempt++) {
    if (attempt) await sleep(2000 * 2 ** (attempt - 1), signal)
    let r
    try { r = await fetch(item.url, { signal }) } catch (e) {
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      if (e.name === 'AbortError') throw e
      lastErr = e
      continue
    }
    if (!r.ok) {
      lastErr = new Error(`${item.role} weights HTTP ${r.status}`)
      if (r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429) throw lastErr
      continue
    }
    const expected = item.size || Number(r.headers.get('content-length') || 0)
    const hash = item.sha256 ? new Sha256() : null
    let loaded = 0
    let verdict = ''   // 'ok', 'short' or 'bad' once the whole body came in
    const body = r.body.pipeThrough(new TransformStream({
      transform(chunk, ctl) {
        loaded += chunk.byteLength
        if (hash) hash.update(chunk)
        onBytes(loaded, expected)
        ctl.enqueue(chunk)
      },
      flush() {
        verdict = expected && loaded !== expected ? 'short' : hash && hash.hex() !== item.sha256 ? 'bad' : 'ok'
        if (verdict !== 'ok') throw new Error(`${item.role} weights failed their check`)
      },
    }))
    const headers = { 'Content-Type': 'application/octet-stream', 'X-CrowdGPT-Size': String(expected) }
    if (item.sha256) headers['X-CrowdGPT-Sha256'] = item.sha256
    try {
      await cache.put(item.url, new Response(body, { headers }))
      return true
    } catch (e) {
      // The browser can reject with its own error here, not with the AbortError of the stream.
      if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
      if (e.name === 'AbortError') throw e
      // HTTPS already guards the transfer, so a second download would give the same bytes.
      if (verdict === 'bad') throw new Error(`${item.role} weights do not match their published SHA-256`)
      if (verdict === 'short') {
        lastErr = new Error(`${item.role} weights came short (${loaded} of ${expected} bytes)`)
        continue
      }
      // The file came in whole and passed, or the storage is full. Either way the storage failed.
      if (verdict === 'ok' || e.name === 'QuotaExceededError') return false
      lastErr = e
    }
  }
  throw lastErr || new Error(`${item.role} weights download failed`)
}

async function downloadWeights(md, opts = {}) {
  const list = weightUrls(md)
  let cache = null
  try { if (canUseCacheStorage()) cache = await caches.open(WEIGHTS_CACHE) } catch { cache = null }
  if (!cache) return { files: list, totalBytes: 0, cached: false, skipped: true }
  await pruneWeightCache(cache, list)
  const total = list.reduce((a, b) => a + (b.size || 0), 0)
  opts.onProgress?.({ phase: 'weights', loaded: 0, total, label: 'weights' })
  let overall = 0
  let cached = true
  for (const item of list) {
    let response = null
    // When the cache cannot even be read, the trainer reads the weights from the network.
    try { response = await cache.match(item.url) } catch { response = null; cached = false }
    if (response) {
      const ok = cachedWeightsOk(response, item)
      try { await response.body?.cancel() } catch {}
      if (!ok) {
        try { await cache.delete(item.url) } catch {}
        response = null
      }
    }
    if (!response && cached) {
      cached = await fetchIntoCache(cache, item,
        (loaded, expected) => opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall + loaded, total: total || expected }),
        opts.signal)
    }
    overall += item.size || 0
    opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall, total: total || overall })
  }
  return { files: list, totalBytes: cached ? overall : 0, cached }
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
  normalizeServer,
  savedServer,
  saveServer,
  storedSession,
  forgetSession,
}
}
