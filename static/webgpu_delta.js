/* Sparse delta encoding for the browser trainer: SPK1 base block and q4 engram rows. */
{
const SPARSE_MAGIC = [0x53, 0x50, 0x4b, 0x31]
const SPARSE_HEADER_BYTES = 12
const ENTRY_BYTES = 6
const ENGRAM_Q4_BLOCK = 128
const ENGRAM_Q4_LEVELS = 7
const COORDINATOR_DELTA_FRAC = 0.02
const bf16Lut = new Float32Array(65536)
{
  const f = new Float32Array(1)
  const u = new Uint32Array(f.buffer)
  for (let i = 0; i < 65536; i++) {
    u[0] = i << 16
    bf16Lut[i] = f[0]
  }
}

const _convF32 = new Float32Array(1)
const _convU32 = new Uint32Array(_convF32.buffer)

function f32ToBf16Bits(value) {
  _convF32[0] = Number(value)
  const bits = _convU32[0]
  if ((bits & 0x7f800000) === 0x7f800000) return ((bits >>> 16) & 0x007f) | (bits & 0x8000) | 0x7f80
  const rounding = 0x7fff + ((bits >>> 16) & 1)
  return ((bits + rounding) >>> 16) & 0xffff
}

function f32ToF16Bits(value) {
  _convF32[0] = Number(value)
  const x = _convU32[0]
  const sign = (x >>> 16) & 0x8000
  let exp = ((x >>> 23) & 0xff) - 127 + 15
  let mant = x & 0x007fffff
  if (exp <= 0) {
    if (exp < -10) return sign
    mant |= 0x00800000
    const shift = 14 - exp
    let half = mant >>> shift
    if ((mant >>> (shift - 1)) & 1) half += 1
    return sign | half
  }
  if (exp >= 31) return sign | 0x7c00
  let half = (exp << 10) | (mant >>> 13)
  if ((mant >>> 12) & 1) half += 1
  return (sign | half) & 0xffff
}

function f16BitsToF32(bits) {
  const sign = (bits & 0x8000) ? -1 : 1
  const exp = (bits >>> 10) & 0x1f
  const mant = bits & 0x03ff
  if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024)
  if (exp === 31) return mant ? NaN : sign * Infinity
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024)
}

function selectTopK(values, frac = COORDINATOR_DELTA_FRAC, minEntries = 1) {
  const arr = values instanceof Float32Array ? values : Float32Array.from(values)
  const n = arr.length
  const k = Math.max(minEntries, Math.min(n, Math.round(frac * n)))
  if (k >= n) {
    const idx = new Uint32Array(n)
    for (let i = 0; i < n; i++) idx[i] = i
    return { indices: idx, values: arr }
  }
  const heap = []
  const less = (a, b) => a.abs < b.abs
  const push = (item) => {
    heap.push(item)
    let i = heap.length - 1
    while (i > 0) {
      const p = (i - 1) >> 1
      if (!less(heap[i], heap[p])) break
      ;[heap[i], heap[p]] = [heap[p], heap[i]]
      i = p
    }
  }
  const replaceRoot = (item) => {
    heap[0] = item
    let i = 0
    for (;;) {
      const l = i * 2 + 1
      const r = l + 1
      let m = i
      if (l < heap.length && less(heap[l], heap[m])) m = l
      if (r < heap.length && less(heap[r], heap[m])) m = r
      if (m === i) break
      ;[heap[i], heap[m]] = [heap[m], heap[i]]
      i = m
    }
  }
  for (let i = 0; i < n; i++) {
    const v = arr[i]
    const item = { idx: i, abs: Math.abs(v) }
    if (heap.length < k) push(item)
    else if (item.abs > heap[0].abs) replaceRoot(item)
  }
  const indices = new Uint32Array(k)
  const outValues = new Float32Array(k)
  for (let i = 0; i < heap.length; i++) {
    indices[i] = heap[i].idx
    outValues[i] = arr[heap[i].idx]
  }
  return { indices, values: outValues }
}

function sparseBlockBuffer(pairs, total) {
  let count = 0
  for (const p of pairs) count += p.indices.length
  const out = new Uint8Array(SPARSE_HEADER_BYTES + count * ENTRY_BYTES)
  out.set(SPARSE_MAGIC, 0)
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength)
  dv.setUint32(4, count, true)
  dv.setUint32(8, total >>> 0, true)
  const u32 = new Uint32Array(out.buffer, out.byteOffset + SPARSE_HEADER_BYTES, count)
  let pos = 0
  for (const p of pairs) {
    u32.set(p.indices, pos)
    pos += p.indices.length
  }
  const u16 = new Uint16Array(out.buffer, out.byteOffset + SPARSE_HEADER_BYTES + count * 4, count)
  return { out, u16, count }
}

function encodeSparseBlock(pairs, total) {
  const { out, u16, count } = sparseBlockBuffer(pairs, total)
  let at = 0
  for (const p of pairs) {
    const vals = p.values
    for (let i = 0; i < vals.length; i++) u16[at++] = f32ToBf16Bits(vals[i])
  }
  return out
}

async function encodeSparseBlockAsync(pairs, total, opts = {}) {
  const { out, u16, count } = sparseBlockBuffer(pairs, total)
  let at = 0
  let sinceYield = 0
  for (const p of pairs) {
    const vals = p.values
    for (let i = 0; i < vals.length; i++) {
      u16[at++] = f32ToBf16Bits(vals[i])
      if ((++sinceYield & 0x7ffff) === 0 && opts.yield) await opts.yield()
    }
  }
  if (opts.yield) await opts.yield()
  return out
}

function buildSparseBaseBlock(paramDeltas, frac = COORDINATOR_DELTA_FRAC, minEntries = 1) {
  const pairs = []
  let offset = 0
  for (const delta of paramDeltas) {
    const flat = delta instanceof Float32Array ? delta : Float32Array.from(delta)
    const top = selectTopK(flat, frac, minEntries)
    const global = new Uint32Array(top.indices.length)
    for (let i = 0; i < top.indices.length; i++) global[i] = offset + top.indices[i]
    pairs.push({ indices: global, values: top.values })
    offset += flat.length
  }
  return { block: encodeSparseBlock(pairs, offset), total: offset, pairs }
}

function selectEngramRows(rowMasses, maxFrac = 0.10, massFrac = 0.995) {
  const n = rowMasses.length
  if (!n) return { indices: [], covered: 0, omitted: 0 }
  let total = 0
  for (let i = 0; i < n; i++) total += rowMasses[i]
  if (!Number.isFinite(total) || total <= 0) return { indices: [], covered: 0, omitted: 0 }
  const maxRows = Math.max(1, Math.floor(n * Math.min(1, Math.max(0, maxFrac))))
  const target = total * Math.min(1, Math.max(0, massFrac))
  const order = Array.from({ length: n }, (_, i) => i)
  order.sort((a, b) => rowMasses[b] - rowMasses[a] || a - b)
  let need = maxRows
  let running = 0
  for (let k = 0; k < maxRows; k++) {
    running += rowMasses[order[k]]
    if (running >= target) { need = k + 1; break }
  }
  const keep = Math.min(n, maxRows, Math.max(1, need))
  const selected = order.slice(0, keep).filter(i => rowMasses[i] > 1e-8)
  if (!selected.length) return { indices: [], covered: 0, omitted: 0 }
  let coveredMass = 0
  for (const i of selected) coveredMass += rowMasses[i]
  const covered = coveredMass / total
  return { indices: selected, covered, omitted: Math.max(0, 1 - covered) }
}

function engramQ4RowBytes(dim) {
  const nBlocks = Math.ceil(dim / ENGRAM_Q4_BLOCK)
  return nBlocks * 2 + Math.ceil(dim / 2)
}

function engramQ4EncodeRows(rows, nRows, dim) {
  const rowBytes = engramQ4RowBytes(dim)
  const nBlocks = Math.ceil(dim / ENGRAM_Q4_BLOCK)
  const out = new Uint8Array(nRows * rowBytes)
  const dv = new DataView(out.buffer)
  for (let r = 0; r < nRows; r++) {
    const src = r * dim
    const dst = r * rowBytes
    for (let b = 0; b < nBlocks; b++) {
      const start = b * ENGRAM_Q4_BLOCK
      const end = Math.min(dim, start + ENGRAM_Q4_BLOCK)
      let maxAbs = 0
      for (let c = start; c < end; c++) {
        const a = Math.abs(rows[src + c])
        if (a > maxAbs) maxAbs = a
      }
      const scaleBits = f32ToF16Bits(Math.min(65504, maxAbs / ENGRAM_Q4_LEVELS))
      const scale = f16BitsToF32(scaleBits)
      const inv = scale > 0 ? 1 / scale : 0
      dv.setUint16(dst + b * 2, scaleBits, true)
      const packedStart = dst + nBlocks * 2
      for (let c = start; c < end; c++) {
        const q = Math.max(-ENGRAM_Q4_LEVELS, Math.min(ENGRAM_Q4_LEVELS, Math.round(rows[src + c] * inv)))
        const u = q + 8
        const byteIdx = packedStart + (c >> 1)
        if ((c & 1) === 0) out[byteIdx] |= u
        else out[byteIdx] |= (u << 4)
      }
    }
    if (dim % 2 === 1) {
      const packedStart = dst + nBlocks * 2
      out[packedStart + ((dim - 1) >> 1)] |= (8 << 4)
    }
  }
  return out
}

function encodeEngramDelta(entries, dim, opts = {}) {
  const rows = entries instanceof Map ? [...entries.entries()] : entries
  if (!rows.length) {
    return { indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(dim), data: new Uint8Array(0), covered: 0 }
  }
  const masses = new Float32Array(rows.length)
  for (let i = 0; i < rows.length; i++) {
    const vals = rows[i][1]
    let m = 0
    for (let d = 0; d < dim; d++) m += Math.abs(vals[d])
    masses[i] = m
  }
  const sel = selectEngramRows(masses, opts.maxFrac ?? 0.10, opts.massFrac ?? 0.995)
  if (!sel.indices.length) {
    return { indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(dim), data: new Uint8Array(0), covered: 0 }
  }
  const flat = new Float32Array(sel.indices.length * dim)
  const indices = new Uint32Array(sel.indices.length)
  for (let r = 0; r < sel.indices.length; r++) {
    const pick = sel.indices[r]
    indices[r] = rows[pick][0]
    flat.set(rows[pick][1].subarray(0, dim), r * dim)
  }
  return {
    indices,
    rowBytes: engramQ4RowBytes(dim),
    data: engramQ4EncodeRows(flat, sel.indices.length, dim),
    covered: sel.covered,
  }
}

class StreamingTopK {
  constructor(k) {
    this.k = Math.max(1, k)
    this.n = 0
    this.idx = new Uint32Array(this.k)
    this.vals = new Float32Array(this.k)
    this.abs = new Float32Array(this.k)
  }
  push(idx, val) {
    const a = Math.abs(val)
    if (this.n < this.k) {
      let i = this.n++
      this.idx[i] = idx
      this.vals[i] = val
      this.abs[i] = a
      while (i > 0) {
        const p = (i - 1) >> 1
        if (this.abs[i] >= this.abs[p]) break
        ;[this.idx[i], this.idx[p]] = [this.idx[p], this.idx[i]]
        ;[this.vals[i], this.vals[p]] = [this.vals[p], this.vals[i]]
        ;[this.abs[i], this.abs[p]] = [this.abs[p], this.abs[i]]
        i = p
      }
    } else if (a > this.abs[0]) {
      this.idx[0] = idx
      this.vals[0] = val
      this.abs[0] = a
      let i = 0
      for (;;) {
        const l = i * 2 + 1
        const r = l + 1
        let m = i
        if (l < this.n && this.abs[l] < this.abs[m]) m = l
        if (r < this.n && this.abs[r] < this.abs[m]) m = r
        if (m === i) break
        ;[this.idx[i], this.idx[m]] = [this.idx[m], this.idx[i]]
        ;[this.vals[i], this.vals[m]] = [this.vals[m], this.vals[i]]
        ;[this.abs[i], this.abs[m]] = [this.abs[m], this.abs[i]]
        i = m
      }
    }
  }
  result() {
    return { indices: this.idx.slice(0, this.n), values: this.vals.slice(0, this.n) }
  }
}

async function readGpuSlice(device, buffer, byteOffset, byteLength) {
  const size = Math.ceil(byteLength / 4) * 4
  const stage = device.createBuffer({
    size: Math.max(4, size),
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  })
  try {
    const enc = device.createCommandEncoder()
    enc.copyBufferToBuffer(buffer, byteOffset, stage, 0, byteLength)
    device.queue.submit([enc.finish()])
    await stage.mapAsync(GPUMapMode.READ)
    return new Uint8Array(stage.getMappedRange()).slice(0, byteLength)
  } finally {
    try { stage.unmap() } catch {}
    stage.destroy()
  }
}

async function readBf16Rows(device, buffer, rowIds, dim) {
  const rowBytes = dim * 2
  const chunkRows = Math.max(1, Math.floor((8 * 1024 * 1024) / rowBytes))
  const result = new Map()
  for (let start = 0; start < rowIds.length; start += chunkRows) {
    const ids = rowIds.slice(start, start + chunkRows)
    const rows = ids.length
    const bytesLen = rows * rowBytes
    const stage = device.createBuffer({
      size: Math.max(4, Math.ceil(bytesLen / 4) * 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    try {
      const enc = device.createCommandEncoder()
      for (let i = 0; i < rows; i++) {
        const offset = Number(ids[i]) * rowBytes
        enc.copyBufferToBuffer(buffer, offset, stage, i * rowBytes, rowBytes)
      }
      device.queue.submit([enc.finish()])
      await stage.mapAsync(GPUMapMode.READ)
      const bytes = new Uint8Array(stage.getMappedRange()).slice(0, bytesLen)
      const view = new Uint16Array(bytes.buffer, bytes.byteOffset, rows * dim)
      for (let r = 0; r < rows; r++) {
        const row = new Float32Array(dim)
        const base = r * dim
        for (let d = 0; d < dim; d++) row[d] = bf16Lut[view[base + d]]
        result.set(Number(ids[r]), row)
      }
    } finally {
      try { stage.unmap() } catch {}
      stage.destroy()
    }
  }
  return result
}

async function openSafetensorsData(url, opts = {}) {
  let response = null
  try {
    if (typeof caches !== 'undefined' && location.protocol !== 'file:') {
      const cache = await caches.open('crowdgpt-weights-v1')
      response = await cache.match(url)
    }
  } catch {}
  if (!response) response = await fetch(url, { signal: opts.signal })
  if (!response.ok) throw new Error(`base weights HTTP ${response.status}`)
  if (!response.body) throw new Error('base weights response is not streamable')
  const reader = response.body.getReader()
  let prefix = new Uint8Array(0)
  let header = null
  while (!header) {
    const { done, value } = await reader.read()
    if (value) prefix = concatBytes([prefix, value])
    if (prefix.length >= 8) {
      const headerLen = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true))
      if (headerLen > 4 * 1024 * 1024) throw new Error('base weights safetensors header too large')
      if (prefix.length >= 8 + headerLen) {
        header = window.CrowdGPTWebGPUModel.parseSafetensorsHeader(prefix)
        break
      }
    }
    if (done) throw new Error('base weights safetensors header truncated')
  }
  if (header.dtype !== 'BF16') throw new Error(`base weights must be BF16, got ${header.dtype}`)
  const absoluteStart = 8 + header.headerLen + header.start
  let carry = prefix.length > absoluteStart ? prefix.subarray(absoluteStart) : new Uint8Array(0)
  const totalBytes = header.end - header.start
  return {
    totalBytes,
    async readExact(n) {
      const out = new Uint8Array(n)
      let off = 0
      while (off < n) {
        if (carry.length) {
          const take = Math.min(n - off, carry.length)
          out.set(carry.subarray(0, take), off)
          carry = carry.subarray(take)
          off += take
        } else {
          const { done, value } = await reader.read()
          if (done) throw new Error('base weights stream truncated')
          carry = value
        }
      }
      return out
    },
  }
}

const EMB_SHARED_ALPHA = 0.1
const EMB_SHARED_AT = Date.parse('2026-12-05T18:00:00Z')

function embSharedBeta(meta, opts = {}) {
  let beta = Number(opts.embShared ?? meta?.modelConfig?.embShared ?? EMB_SHARED_ALPHA)
  if (!Number.isFinite(beta)) beta = EMB_SHARED_ALPHA
  beta = Math.min(1, Math.max(0, beta))
  if (beta >= 1) return 1
  const created = Number(meta?.createdAt)
  if (!Number.isFinite(created) || created < EMB_SHARED_AT) return 1
  return beta
}

async function computeWteDeltaMean(kernels, weights, baseUrl, layout, opts = {}) {
  const param = layout.byName.get('wte.weight') || layout.params[0]
  if (!param || param.name !== 'wte.weight' || param.shape.length !== 2) return null
  const rows = param.shape[0]
  const dim = param.shape[1]
  const modelStore = weights.model || weights
  const device = kernels.device
  const chunkElems = Math.max(2, (opts.chunkElems || 1_000_000) & ~1)
  const stream = await openSafetensorsData(baseUrl, opts)
  const mean = new Float64Array(dim)
  let offset = 0
  let chunks = 0
  while (offset < param.numel) {
    const n = Math.min(chunkElems, param.numel - offset)
    const bytesLen = n * 2
    const baseBytes = await stream.readExact(bytesLen)
    const ref = modelStore.resolveByteRange((param.offset + offset) * 2, bytesLen)
    const curBytes = await readGpuSlice(device, ref.buffer, ref.byteOffset, bytesLen)
    const baseU16 = new Uint16Array(baseBytes.buffer, baseBytes.byteOffset, n)
    const curU16 = new Uint16Array(curBytes.buffer, curBytes.byteOffset, n)
    let col = offset % dim
    for (let j = 0; j < n; j++) {
      mean[col] += bf16Lut[curU16[j]] - bf16Lut[baseU16[j]]
      if (++col === dim) col = 0
    }
    offset += n
    if ((++chunks & 3) === 0 && opts.yield) await opts.yield()
  }
  for (let d = 0; d < dim; d++) mean[d] /= rows
  return mean
}

async function computeDenseDelta(kernels, weights, baseUrl, opts = {}) {
  const frac = opts.frac ?? COORDINATOR_DELTA_FRAC
  const modelStore = weights.model || weights
  const layout = opts.layout || window.CrowdGPTWebGPUModel.parameterLayout()
  const stream = await openSafetensorsData(baseUrl, opts)
  const device = kernels.device
  const chunkElems = Math.max(2, (opts.chunkElems || 1_000_000) & ~1)
  const wteMean = opts.wteMean || null
  const projFactor = opts.embBeta != null && opts.embBeta < 1 ? 1 - opts.embBeta : 0
  const pairs = []
  let entries = 0
  let processed = 0
  let chunks = 0
  for (const param of layout.params) {
    const k = Math.max(1, Math.min(param.numel, Math.round(frac * param.numel)))
    const top = new StreamingTopK(k)
    const isWte = param.name === 'wte.weight'
    const dimWte = param.shape.length === 2 ? param.shape[1] : 1
    let offset = 0
    while (offset < param.numel) {
      const n = Math.min(chunkElems, param.numel - offset)
      const bytesLen = n * 2
      const baseBytes = await stream.readExact(bytesLen)
      const ref = modelStore.resolveByteRange((param.offset + offset) * 2, bytesLen)
      const curBytes = await readGpuSlice(device, ref.buffer, ref.byteOffset, bytesLen)
      const baseU16 = new Uint16Array(baseBytes.buffer, baseBytes.byteOffset, n)
      const curU16 = new Uint16Array(curBytes.buffer, curBytes.byteOffset, n)
      const globalStart = param.offset + offset
      let col = offset % dimWte
      for (let j = 0; j < n; j++) {
        let delta = bf16Lut[curU16[j]] - bf16Lut[baseU16[j]]
        if (isWte && projFactor && wteMean) delta -= projFactor * wteMean[col]
        top.push(globalStart + j, delta)
        if (++col === dimWte) col = 0
      }
      offset += n
      if ((++chunks & 3) === 0 && opts.yield) await opts.yield()
    }
    const picked = top.result()
    pairs.push({ indices: picked.indices, values: picked.values })
    entries += picked.indices.length
    processed += param.numel
    opts.onProgress?.({ phase: 'delta', loaded: processed, total: layout.size, param: param.name })
    if (opts.yield) await opts.yield()
  }
  return { block: await encodeSparseBlockAsync(pairs, layout.size, opts), pairs, entries, total: layout.size }
}

async function computeEngramDelta(kernels, engramStore, baseRows, dim, opts = {}) {
  if (!engramStore || !baseRows || !baseRows.size) {
    return { indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(dim), data: new Uint8Array(0), covered: 0 }
  }
  const rowIds = [...baseRows.keys()]
  const current = await readBf16Rows(kernels.device, engramStore.buffer, rowIds, dim)
  const entries = new Map()
  for (const id of rowIds) {
    const base = baseRows.get(id)
    const cur = current.get(id)
    const diff = new Float32Array(dim)
    let any = false
    for (let d = 0; d < dim; d++) {
      const v = cur[d] - base[d]
      diff[d] = v
      if (v !== 0) any = true
    }
    if (any) entries.set(id, diff)
  }
  return encodeEngramDelta(entries, dim, opts)
}

async function buildDeltaBundle(kernels, weights, optimizer, meta, opts = {}) {
  const cfg = opts.config || window.CrowdGPTWebGPUModel.CONFIG
  const cc = meta?.crossCheck || {}
  const frac = Number(cc.targetSparseFrac || opts.frac || COORDINATOR_DELTA_FRAC)
  const urls = window.CrowdGPTBrowserClient.weightUrls(meta)
  const modelUrl = urls.find(f => f.role === 'model')?.url
  if (!modelUrl) throw new Error('model weights URL missing for delta')
  const embBeta = embSharedBeta(meta, opts)
  const layout = window.CrowdGPTWebGPUModel.parameterLayout()
  const wteMean = embBeta < 1
    ? await computeWteDeltaMean(kernels, weights, modelUrl, layout, {
        chunkElems: opts.chunkElems, signal: opts.signal, yield: opts.yield,
      })
    : null
  const dense = await computeDenseDelta(kernels, weights, modelUrl, {
    frac, chunkElems: opts.chunkElems, signal: opts.signal, onProgress: opts.onProgress,
    yield: opts.yield, embBeta, wteMean, layout,
  })
  const engramStore = weights.engram || null
  const engram = engramStore && optimizer?.baseEngramRows?.size
    ? await computeEngramDelta(kernels, engramStore, optimizer.baseEngramRows, cfg.dim, {
        maxFrac: opts.engramMaxFrac, massFrac: opts.engramMassFrac,
      })
    : { indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(cfg.dim), data: new Uint8Array(0), covered: 0 }
  const steps = Number(opts.steps || 0)
  const tokens = Number(opts.tokens || 0)
  const header = {
    taskId: meta?.taskId, loss: opts.loss ?? 0, localSteps: steps, tokensProcessed: tokens,
    loraRank: 0, isDelta: true, weightFormat: 'bf16',
    hasEngram: engram.indices.length > 0,
    engramSparseCount: engram.indices.length,
    engramCodec: 'q4',
    deltaCodec: 'sparse',
    baseCodec: 'sparse',
    baseBytes: dense.block.length,
    baseCount: dense.entries,
    paradigm: 'backprop',
    deltaSchema: embBeta < 1 ? 'embproj1' : 'plain',
    dilocoInner: 0,
    optimizerSteps: steps,
    accum: 1,
    crossCheckUsed: Boolean(cc.enabled),
    actualSeed: cc.enabled ? (cc.targetSeed ?? null) : null,
    actualSteps: steps,
    actualBatchSize: opts.batchSize ?? null,
    declaredBatchSize: opts.batchSize ?? null,
    oomDownscales: 0,
    lastLoss: opts.lastLoss ?? null,
    lossStd: opts.lossStd ?? 0,
    lossSamples: opts.lossSamples ?? 0,
    ...(opts.metaFields || {}),
  }
  const file = await buildDeltaFile(header, dense.block, engram, { compress: opts.compress })
  return { ...file, header, dense, engram }
}

function concatBytes(parts) {
  let total = 0
  for (const p of parts) total += p.byteLength
  const out = new Uint8Array(total)
  let o = 0
  for (const p of parts) { out.set(p, o); o += p.byteLength }
  return out
}

function u32Bytes(values) {
  const arr = values instanceof Uint32Array ? values : Uint32Array.from(values)
  const out = new Uint8Array(arr.byteLength)
  new Uint32Array(out.buffer).set(arr)
  return out
}

async function gzipBytes(bytes) {
  if (typeof CompressionStream === 'undefined') {
    throw new Error('CompressionStream(gzip) is unavailable in this browser')
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream('gzip'))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}

async function buildDeltaFile(meta, baseBlock, engram, opts = {}) {
  const header = new TextEncoder().encode(JSON.stringify(meta))
  const len = new Uint8Array(4)
  new DataView(len.buffer).setUint32(0, header.byteLength, true)
  const parts = [len, header, baseBlock]
  if (engram && engram.indices.length) {
    parts.push(u32Bytes(engram.indices), engram.data)
  }
  const rawPayload = concatBytes(parts)
  const compressed = opts.compress === false ? rawPayload : await gzipBytes(rawPayload)
  return { bytes: compressed, rawBytes: rawPayload, meta }
}

window.CrowdGPTWebGPUDelta = {
  SPARSE_MAGIC,
  SPARSE_HEADER_BYTES,
  ENTRY_BYTES,
  COORDINATOR_DELTA_FRAC,
  f32ToBf16Bits,
  f32ToF16Bits,
  f16BitsToF32,
  selectTopK,
  StreamingTopK,
  encodeSparseBlock,
  encodeSparseBlockAsync,
  embSharedBeta,
  buildSparseBaseBlock,
  selectEngramRows,
  engramQ4RowBytes,
  engramQ4EncodeRows,
  encodeEngramDelta,
  readBf16Rows,
  openSafetensorsData,
  computeDenseDelta,
  computeEngramDelta,
  buildDeltaBundle,
  gzipBytes,
  buildDeltaFile,
}
}
