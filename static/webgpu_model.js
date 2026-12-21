/* CrowdGPT base weights: flat bf16 safetensors layout and streaming GPU storage.
   The safetensors files hold one flat bf16 tensor in the same parameter order as PyTorch named_parameters(). */
{
const CONFIG = {
  vocabSize: 151669, dim: 1536, nLayers: 24, nHeads: 16, nKvHeads: 4,
  headDim: 96, maxSeqLen: 2048, mlpHidden: 2560, weightTying: true,
  engramBuckets: 227865,
}
const DIM = CONFIG.dim
const BLOCK_SIZE = DIM * 2 + DIM * (CONFIG.nHeads * CONFIG.headDim)
  + DIM * (CONFIG.nKvHeads * CONFIG.headDim) * 2 + DIM * DIM + DIM * 2
  + DIM * CONFIG.mlpHidden * 2 + CONFIG.mlpHidden * DIM
const EXPECTED_MODEL_SIZE = CONFIG.vocabSize * DIM + CONFIG.nLayers * BLOCK_SIZE + DIM * 2
const EXPECTED_ENGRAM_SIZE = CONFIG.engramBuckets * DIM

let layoutCache = null
function parameterLayout() {
  if (layoutCache) return layoutCache
  const out = []
  let offset = 0
  const add = (name, shape) => {
    const numel = shape.reduce((a, b) => a * b, 1)
    out.push({ name, shape: [...shape], offset, numel })
    offset += numel
  }
  add('wte.weight', [CONFIG.vocabSize, DIM])
  for (let i = 0; i < CONFIG.nLayers; i++) {
    const p = `blocks.${i}.`
    add(`${p}ln_1.weight`, [DIM])
    add(`${p}ln_1.bias`, [DIM])
    add(`${p}attn.wq.weight`, [CONFIG.nHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wk.weight`, [CONFIG.nKvHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wv.weight`, [CONFIG.nKvHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wo.weight`, [DIM, DIM])
    add(`${p}ln_2.weight`, [DIM])
    add(`${p}ln_2.bias`, [DIM])
    add(`${p}mlp.w1.weight`, [CONFIG.mlpHidden, DIM])
    add(`${p}mlp.w2.weight`, [CONFIG.mlpHidden, DIM])
    add(`${p}mlp.w3.weight`, [DIM, CONFIG.mlpHidden])
  }
  add('ln_f.weight', [DIM])
  add('ln_f.bias', [DIM])
  if (offset !== EXPECTED_MODEL_SIZE) throw new Error(`layout mismatch: ${offset} != ${EXPECTED_MODEL_SIZE}`)
  layoutCache = Object.freeze({
    params: Object.freeze(out.map(p => Object.freeze(p))),
    byName: new Map(out.map(p => [p.name, p])),
    size: offset,
  })
  return layoutCache
}

function concatBytes(a, b) {
  if (!a.length) return b
  if (!b.length) return a
  const out = new Uint8Array(a.length + b.length)
  out.set(a); out.set(b, a.length)
  return out
}

function parseSafetensorsHeader(bytes) {
  if (bytes.byteLength < 8) throw new Error('safetensors header truncated')
  const view = new DataView(bytes.buffer, bytes.byteOffset, 8)
  const headerLen = Number(view.getBigUint64(0, true))
  if (!Number.isFinite(headerLen) || headerLen < 2 || headerLen > 4 * 1024 * 1024) {
    throw new Error(`safetensors header length is invalid: ${headerLen}`)
  }
  if (bytes.byteLength < 8 + headerLen) throw new Error('safetensors header is incomplete')
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)))
  const tensors = Object.entries(json).filter(([k]) => k !== '__metadata__')
  let name, entry
  for (const preferred of ['weights', 'flat']) {
    if (json[preferred]) { name = preferred; entry = json[preferred]; break }
  }
  if (!entry && tensors.length === 1) { [name, entry] = tensors[0] }
  if (!entry) throw new Error('cannot identify the flat tensor in safetensors file')
  if (!Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
    throw new Error('safetensors tensor has no data_offsets')
  }
  return {
    headerLen,
    dataStart: 8 + headerLen,
    name,
    dtype: String(entry.dtype || '').toUpperCase(),
    shape: entry.shape || [],
    start: Number(entry.data_offsets[0]),
    end: Number(entry.data_offsets[1]),
  }
}

function buildSegmentSpecs(totalBytes, maxBytes, layout) {
  const limit = Math.max(4, Math.floor(maxBytes / 4) * 4)
  if (layout) {
    const segs = []
    let start = 0
    let used = 0
    for (const p of layout.params) {
      const bytes = p.numel * 2
      if (bytes > limit) throw new Error(`parameter ${p.name} (${bytes} bytes) exceeds maxBufferSize ${limit}`)
      if (used > 0 && used + bytes > limit) {
        segs.push({ startByte: start, endByte: start + used })
        start = p.offset * 2
        used = 0
      }
      used += bytes
    }
    if (used > 0) segs.push({ startByte: start, endByte: start + used })
    if (segs.length && segs[segs.length - 1].endByte !== totalBytes) {
      throw new Error(`weight segment layout mismatch: ${segs[segs.length - 1].endByte} != ${totalBytes}`)
    }
    return segs
  }
  if (totalBytes <= limit) return [{ startByte: 0, endByte: totalBytes }]
  throw new Error(`weight tensor (${totalBytes} bytes) exceeds maxBufferSize ${limit}`)
}

async function streamSafetensorsToSegments(backend, response, specs, expectedBytes, label, onProgress, signal) {
  if (!response.body) throw new Error(`${label}: response body is not streamable`)
  const device = backend.device
  const total = expectedBytes
  const segments = specs.map(spec => ({
    startByte: spec.startByte,
    endByte: spec.endByte,
    buffer: device.createBuffer({
      size: Math.max(4, spec.endByte - spec.startByte),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label: `${label}:${spec.startByte}`,
    }),
  }))
  const reader = response.body.getReader()
  let prefix = new Uint8Array(0)
  let headerInfo = null
  let carry = new Uint8Array(0)
  let written = 0

  const writeChunk = (chunk) => {
    if (!chunk.length) return
    const data = carry.length ? concatBytes(carry, chunk) : chunk
    const n = data.length - (data.length % 4)
    if (n > 0) {
      let pos = 0
      let abs = written
      while (pos < n) {
        const seg = segments.find(s => abs >= s.startByte && abs < s.endByte)
        if (!seg) throw new Error(`${label}: write out of range at ${abs}`)
        const local = abs - seg.startByte
        const take = Math.min(n - pos, seg.endByte - abs)
        device.queue.writeBuffer(seg.buffer, local, data, pos, take)
        pos += take
        abs += take
      }
      written += n
    }
    carry = n === data.length ? new Uint8Array(0) : data.subarray(n)
  }

  try {
    while (!headerInfo) {
      const { done, value } = await reader.read()
      if (value) prefix = concatBytes(prefix, value)
      if (prefix.length >= 8) {
        const headerLen = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true))
        if (headerLen > 4 * 1024 * 1024) throw new Error(`${label}: safetensors header too large`)
        if (prefix.length >= 8 + headerLen) {
          headerInfo = parseSafetensorsHeader(prefix)
          const dataStart = headerInfo.dataStart + headerInfo.start
          if (prefix.length > dataStart) writeChunk(prefix.subarray(dataStart))
          prefix = new Uint8Array(0)
          break
        }
      }
      if (done) throw new Error(`${label}: safetensors header truncated`)
    }
    if (headerInfo.dtype !== 'BF16') throw new Error(`${label}: expected BF16 safetensors, got ${headerInfo.dtype}`)
    if (headerInfo.end - headerInfo.start !== expectedBytes) {
      throw new Error(`${label}: tensor has ${headerInfo.end - headerInfo.start} bytes, expected ${expectedBytes}`)
    }
    onProgress?.({ phase: 'weights', loaded: written, total, label })
    while (true) {
      if (signal?.aborted) { try { await reader.cancel() } catch {} ; throw new DOMException('Aborted', 'AbortError') }
      const { done, value } = await reader.read()
      if (done) break
      writeChunk(value)
      onProgress?.({ phase: 'weights', loaded: written, total, label })
      if (written > total) throw new Error(`${label}: more bytes than expected`)
    }
    if (carry.length) throw new Error(`${label}: trailing partial word`)
    if (written !== total) throw new Error(`${label}: got ${written} bytes, expected ${total}`)
    return segments
  } catch (e) {
    for (const seg of segments) seg.buffer.destroy()
    throw e
  }
}

async function streamSafetensorsToBuffer(backend, response, expectedBytes, label, onProgress, signal) {
  const specs = buildSegmentSpecs(expectedBytes, Math.max(4, expectedBytes), null)
  const segs = await streamSafetensorsToSegments(backend, response, specs, expectedBytes, label, onProgress, signal)
  return segs[0].buffer
}

class GpuWeightStore {
  constructor(kernels, segments, role) {
    this.kernels = kernels
    this.role = role
    this.segments = segments.map(s => ({
      buffer: s.buffer,
      startElem: s.startByte / 2,
      endElem: s.endByte / 2,
    }))
    this.buffer = this.segments.length === 1 ? this.segments[0].buffer : null
    this.layout = role === 'model' ? parameterLayout() : null
  }
  resolveElemRange(start, count) {
    const end = start + count
    const seg = this.segments.find(s => start >= s.startElem && end <= s.endElem)
    if (!seg) throw new Error(`${this.role} parameter range ${start}..${end} crosses weight buffer segments`)
    return { buffer: seg.buffer, byteOffset: (start - seg.startElem) * 2 }
  }
  resolveByteRange(byteOffset, byteLength) {
    const r = this.resolveElemRange(byteOffset / 2, byteLength / 2)
    return { buffer: r.buffer, byteOffset: r.byteOffset }
  }
  viewModel(name) {
    if (this.role !== 'model') throw new Error('not a model weight store')
    const p = this.layout.byName.get(name)
    if (!p) throw new Error(`unknown model parameter: ${name}`)
    const ref = this.resolveElemRange(p.offset, p.numel)
    const { GpuTensor } = window.CrowdGPTWebGPUKernels
    return new GpuTensor(this.kernels, ref.buffer, p.shape, ref.byteOffset)
  }
  viewEngram() {
    if (this.role !== 'engram') throw new Error('not an engram weight store')
    if (this.segments.length !== 1) throw new Error('engram weights span multiple buffers')
    const shape = [CONFIG.engramBuckets, DIM]
    const { GpuTensor } = window.CrowdGPTWebGPUKernels
    return new GpuTensor(this.kernels, this.segments[0].buffer, shape, 0)
  }
}

async function getCachedOrFetch(url, signal) {
  let cache = null
  try {
    if (typeof caches !== 'undefined' && location.protocol !== 'file:') cache = await caches.open('crowdgpt-weights-v1')
  } catch { cache = null }
  let response = null
  if (cache) {
    try { response = await cache.match(url) } catch { cache = null }
  }
  if (response) return { response, cached: true }
  let lastErr = null
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      response = await fetch(url, { signal })
      if (response.ok) return { response, cached: false }
      lastErr = new Error(`weights HTTP ${response.status}`)
      if (response.status >= 400 && response.status < 500 && response.status !== 408 && response.status !== 429) throw lastErr
    } catch (e) {
      if (e.name === 'AbortError') throw e
      lastErr = e
      if (String(e.message || '').startsWith('weights HTTP 4')) throw e
    }
    await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
  }
  throw lastErr || new Error('weights fetch failed')
}

async function loadOneWeightFile(kernels, url, expectedBytes, label, onProgress, signal, onRetry, opts = {}) {
  const backend = kernels.backend
  const device = backend.device
  const deviceMax = Number(device?.limits?.maxBufferSize || 0) || 1024 * 1024 * 1024
  const bindMax = Number(device?.limits?.maxStorageBufferBindingSize || 0) || deviceMax
  const safe = Math.floor(Math.min(deviceMax, bindMax) * 0.98 / 4) * 4
  const maxBytes = Math.max(4, Math.floor(Math.min(safe, Number(opts.maxBufferBytes || safe)) / 4) * 4)
  const specs = buildSegmentSpecs(expectedBytes, maxBytes, opts.layout || null)
  let lastErr = null
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const resp = await getCachedOrFetch(url, signal)
      return await streamSafetensorsToSegments(backend, resp.response, specs, expectedBytes, label, onProgress, signal)
    } catch (e) {
      if (e?.name === 'AbortError') throw e
      lastErr = e
      if (attempt < 4) {
        onRetry?.(label, attempt + 1, e)
        await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
      }
    }
  }
  throw lastErr || new Error(`${label} download failed`)
}

async function loadWeightsFromUrls(kernels, opts = {}) {
  const urls = opts.urls || {}
  if (!urls.model) throw new Error('model weights URL required')
  const onProgress = opts.onProgress || (() => {})
  const modelSegs = await loadOneWeightFile(
    kernels, urls.model, EXPECTED_MODEL_SIZE * 2, 'model weights', onProgress, opts.signal, opts.onRetry,
    { layout: parameterLayout(), maxBufferBytes: opts.maxBufferBytes },
  )
  let engramStore = null
  if (urls.engram) {
    const engSegs = await loadOneWeightFile(
      kernels, urls.engram, EXPECTED_ENGRAM_SIZE * 2, 'engram weights', onProgress, opts.signal, opts.onRetry,
      { maxBufferBytes: opts.maxBufferBytes },
    )
    engramStore = new GpuWeightStore(kernels, engSegs, 'engram')
  }
  return {
    model: new GpuWeightStore(kernels, modelSegs, 'model'),
    engram: engramStore,
  }
}

window.CrowdGPTWebGPUModel = {
  CONFIG,
  EXPECTED_MODEL_SIZE,
  EXPECTED_ENGRAM_SIZE,
  parameterLayout,
  parseSafetensorsHeader,
  streamSafetensorsToBuffer,
  streamSafetensorsToSegments,
  loadWeightsFromUrls,
  GpuWeightStore,
}
}
