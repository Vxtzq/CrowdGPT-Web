/* Sparse delta encoding for the browser trainer: SPK1 base block and q4 engram rows. */
{
const SPARSE_MAGIC = [0x53, 0x50, 0x4b, 0x31]
const SPARSE_HEADER_BYTES = 12
const ENTRY_BYTES = 6
const ENGRAM_Q4_BLOCK = 128
const ENGRAM_Q4_LEVELS = 7
const COORDINATOR_DELTA_FRAC = 0.02
const SPK3_TAG = 'v17-fp32-1'
const SPK3_MODEL = 661049233
const SPK3_CONTROLS = 151441
const SPK3_COMPACT = SPK3_MODEL - SPK3_CONTROLS
const SPK3_MAX_CONTROL = 6144
const SPK3_CHUNK = 4096
const SPK3_FRAC = 1 / 16
const SPK2_CHUNK_BYTES = 256 * 2 + 64 + 8
const SPK2_HEADER_BYTES = 24
const SPK3_PREFIX_BYTES = 8 + 124 * 8 + 4 * SPK3_CONTROLS
const SPK3_BLOCK_BYTES = SPK3_PREFIX_BYTES + SPK2_HEADER_BYTES + (SPK3_COMPACT / SPK3_CHUNK) * SPK2_CHUNK_BYTES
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
  if ((bits & 0x7f800000) === 0x7f800000) return ((bits >>> 16) | ((bits & 0x007fffff) ? 0x0040 : 0)) & 0xffff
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
    // Ties go to even, like numpy and torch.
    if (((mant >>> (shift - 1)) & 1) && ((mant & ((1 << (shift - 1)) - 1)) || (half & 1))) half += 1
    return sign | half
  }
  if (exp >= 31) return sign | ((((x >>> 23) & 0xff) === 0xff && mant) ? 0x7e00 : 0x7c00)
  let half = (exp << 10) | (mant >>> 13)
  if (((mant >>> 12) & 1) && ((mant & 0xfff) || (half & 1))) half += 1
  return (sign | half) & 0xffff
}

// The coordinator bans the sender's whole subnet for a day when the SPK1 block or the Engram
// rows hold NaN or Inf, and answers 400 to an SPK3 block that does. So a delta like that is
// never sent. The desktop client refuses the same way.
function nonFinite(where) {
  return new Error(`Not sending this delta, it would hold NaN or Inf (${where}).`)
}

function checkFiniteBf16(u16, where) {
  for (let j = 0; j < u16.length; j++) {
    if ((u16[j] & 0x7f80) === 0x7f80) throw nonFinite(where)
  }
}

function f16BitsToF32(bits) {
  const sign = (bits & 0x8000) ? -1 : 1
  const exp = (bits >>> 10) & 0x1f
  const mant = bits & 0x03ff
  if (exp === 0) return sign * Math.pow(2, -14) * (mant / 1024)
  if (exp === 31) return mant ? NaN : sign * Infinity
  return sign * Math.pow(2, exp - 15) * (1 + mant / 1024)
}

function splitMagnitudes(a) {
  const n = a.length
  let total = 0
  for (let i = 0; i < n; i++) total += a[i]
  let t = total / n
  for (let it = 0; it < 3; it++) {
    let nb = 0, sBig = 0
    for (let i = 0; i < n; i++) if (a[i] >= t) { nb++; sBig += a[i] }
    if (!nb || nb === n) break
    t = 0.5 * ((total - sBig) / (n - nb) + sBig / nb)
  }
  let nb = 0, sBig = 0
  for (let i = 0; i < n; i++) if (a[i] >= t) { nb++; sBig += a[i] }
  if (!nb || nb === n) {
    const m = total / n
    return { big: new Uint8Array(n).fill(1), small: m, large: m }
  }
  return { big: Uint8Array.from(a, v => v >= t ? 1 : 0), small: (total - sBig) / (n - nb), large: sBig / nb }
}

function quantise2bitStat(v) {
  const n = v.length
  let sum = 0
  for (let i = 0; i < n; i++) sum += v[i]
  const mu = sum / n
  let varSum = 0
  for (let i = 0; i < n; i++) { const d = v[i] - mu; varSum += d * d }
  const sd = Math.sqrt(varSum / n) || 1
  const e1 = mu - 3 * sd, e2 = mu, e3 = mu + 3 * sd
  const codes = new Uint8Array(n)
  let sum0 = 0, n0 = 0, sum1 = 0, n1 = 0, sum2 = 0, n2 = 0, sum3 = 0, n3 = 0
  for (let i = 0; i < n; i++) {
    const c = (v[i] >= e1 ? 1 : 0) + (v[i] >= e2 ? 1 : 0) + (v[i] >= e3 ? 1 : 0)
    codes[i] = c
    if (c === 0) { sum0 += v[i]; n0++ } else if (c === 1) { sum1 += v[i]; n1++ } else if (c === 2) { sum2 += v[i]; n2++ } else { sum3 += v[i]; n3++ }
  }
  const cents = new Float32Array([(mu - 6 * sd + e1) / 2, (e1 + e2) / 2, (e2 + e3) / 2, (e3 + mu + 6 * sd) / 2])
  if (n0) cents[0] = sum0 / n0
  if (n1) cents[1] = sum1 / n1
  if (n2) cents[2] = sum2 / n2
  if (n3) cents[3] = sum3 / n3
  return { codes, cents }
}

function quantise2bit(vals) {
  const n = vals.length
  let nNeg = 0
  for (let i = 0; i < n; i++) if (vals[i] < 0) nNeg++
  if (nNeg === 0 || nNeg === n) return quantise2bitStat(vals)
  const neg = new Float32Array(nNeg), pos = new Float32Array(n - nNeg)
  let ni = 0, pi = 0
  for (let i = 0; i < n; i++) {
    if (vals[i] < 0) neg[ni++] = -vals[i]
    else pos[pi++] = vals[i]
  }
  const sn = splitMagnitudes(neg), sp = splitMagnitudes(pos)
  const codes = new Uint8Array(n)
  let cneg = 0, cpos = 0
  for (let i = 0; i < n; i++) {
    if (vals[i] < 0) codes[i] = sn.big[cneg++] ? 0 : 1
    else codes[i] = sp.big[cpos++] ? 3 : 2
  }
  return { codes, cents: new Float32Array([-sn.large, -sn.small, sp.small, sp.large]) }
}

function selectChunkTop(vals, m) {
  const n = vals.length
  const idx = new Uint16Array(n)
  for (let i = 0; i < n; i++) idx[i] = i
  const target = m - 1
  let lo = 0, hi = n - 1
  while (lo < hi) {
    const pivot = Math.abs(vals[idx[(lo + hi) >> 1]])
    let i = lo, j = hi
    while (i <= j) {
      while (Math.abs(vals[idx[i]]) > pivot) i++
      while (Math.abs(vals[idx[j]]) < pivot) j--
      if (i <= j) { const t = idx[i]; idx[i] = idx[j]; idx[j] = t; i++; j-- }
    }
    if (target <= j) hi = j
    else if (target >= i) lo = i
    else break
  }
  const picked = Array.from(idx.subarray(0, m)).sort((a, b) => a - b)
  return Uint16Array.from(picked)
}

function writeSpk2Chunk(out, off, vals) {
  const m = 256
  const picked = selectChunkTop(vals, m)
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength)
  for (let i = 0; i < m; i++) dv.setUint16(off + i * 2, picked[i], true)
  const sel = new Float32Array(m)
  for (let i = 0; i < m; i++) sel[i] = vals[picked[i]]
  const { codes, cents } = quantise2bit(sel)
  const codeOff = off + m * 2
  for (let i = 0; i < m; i += 4) {
    out[codeOff + (i >> 2)] = (codes[i] & 3) | ((codes[i + 1] & 3) << 2) | ((codes[i + 2] & 3) << 4) | ((codes[i + 3] & 3) << 6)
  }
  const centOff = codeOff + m / 4
  for (let j = 0; j < 4; j++) {
    const bits = f32ToF16Bits(cents[j])
    if ((bits & 0x7c00) === 0x7c00) throw nonFinite('a 2-bit centroid')
    dv.setUint16(centOff + j * 2, bits, true)
  }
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

// maxFrac caps the rows at a share of the whole table, like the desktop does. Only touched rows
// have a mass here, so tableRows must be the table size, or the cap falls on the touched rows.
function selectEngramRows(rowMasses, maxFrac = 0.10, massFrac = 0.995, tableRows = 0) {
  const n = rowMasses.length
  if (!n) return { indices: [], covered: 0, omitted: 0 }
  let total = 0
  for (let i = 0; i < n; i++) total += rowMasses[i]
  if (!Number.isFinite(total) || total <= 0) return { indices: [], covered: 0, omitted: 0 }
  const maxRows = Math.max(1, Math.floor(Math.max(n, Number(tableRows) || 0) * Math.min(1, Math.max(0, maxFrac))))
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

// torch.round sends ties to even, where Math.round sends them up.
function roundHalfEven(x) {
  const r = Math.round(x)
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r
}

// Works in fp32 like the desktop encoder (transfer/engram_delta.py), so both give the same bytes.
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
      const inv = scale > 0 ? Math.fround(1 / scale) : 0
      dv.setUint16(dst + b * 2, scaleBits, true)
      const packedStart = dst + nBlocks * 2
      for (let c = start; c < end; c++) {
        const q = Math.max(-ENGRAM_Q4_LEVELS, Math.min(ENGRAM_Q4_LEVELS, roundHalfEven(Math.fround(rows[src + c] * inv))))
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
    if (!Number.isFinite(m)) throw nonFinite(`Engram row ${rows[i][0]}`)
    masses[i] = m
  }
  const sel = selectEngramRows(masses, opts.maxFrac ?? 0.10, opts.massFrac ?? 0.995, opts.tableRows)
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
    enc.copyBufferToBuffer(buffer, byteOffset, stage, 0, size)
    device.queue.submit([enc.finish()])
    await stage.mapAsync(GPUMapMode.READ)
    return new Uint8Array(stage.getMappedRange()).slice(0, byteLength)
  } finally {
    try { stage.unmap() } catch {}
    stage.destroy()
  }
}

// Reads whole bf16 rows of a GPU table 8 MB at a time and hands each one to fn(id, bits) in the
// order given. bits is only valid during the call.
async function forEachBf16Row(device, buffer, rowIds, dim, fn) {
  const rowBytes = dim * 2
  const chunkRows = Math.max(1, Math.floor((8 * 1024 * 1024) / rowBytes))
  for (let start = 0; start < rowIds.length; start += chunkRows) {
    const rows = Math.min(chunkRows, rowIds.length - start)
    const bytesLen = rows * rowBytes
    const stage = device.createBuffer({
      size: Math.max(4, Math.ceil(bytesLen / 4) * 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    })
    try {
      const enc = device.createCommandEncoder()
      for (let i = 0; i < rows; i++) {
        const offset = Number(rowIds[start + i]) * rowBytes
        enc.copyBufferToBuffer(buffer, offset, stage, i * rowBytes, rowBytes)
      }
      device.queue.submit([enc.finish()])
      await stage.mapAsync(GPUMapMode.READ)
      const view = new Uint16Array(stage.getMappedRange(), 0, rows * dim)
      for (let r = 0; r < rows; r++) fn(Number(rowIds[start + r]), view.subarray(r * dim, (r + 1) * dim))
    } finally {
      try { stage.unmap() } catch {}
      stage.destroy()
    }
  }
}
async function readBf16Rows(device, buffer, rowIds, dim) {
  const result = new Map()
  await forEachBf16Row(device, buffer, rowIds, dim, (id, bits) => {
    const row = new Float32Array(dim)
    for (let d = 0; d < dim; d++) row[d] = bf16Lut[bits[d]]
    result.set(id, row)
  })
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
  const param = layout.byName.get('wte.weight') || layout.byName.get('embed_tokens.weight') || layout.params[0]
  if (!param || (param.name !== 'wte.weight' && param.name !== 'embed_tokens.weight') || param.shape.length !== 2) return null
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
  const layout = opts.layout || window.CrowdGPTWebGPUModel.parameterLayout(opts.config)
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
    const isWte = param.name === 'wte.weight' || param.name === 'embed_tokens.weight'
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
      checkFiniteBf16(curU16, param.name)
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

async function computeSpk3Delta(kernels, weights, baseUrl, opts = {}) {
  const modelStore = weights.model || weights
  const layout = opts.layout || window.CrowdGPTWebGPUModel.parameterLayout(opts.config)
  if (!layout.v17 || layout.size !== SPK3_MODEL) throw new Error('SPK3 requires the pinned Crowd-1.7 layout')
  const controlParams = layout.params.filter(p => p.numel <= SPK3_MAX_CONTROL)
  const totalControls = controlParams.reduce((a, p) => a + p.numel, 0)
  if (controlParams.length !== 124 || totalControls !== SPK3_CONTROLS || SPK3_COMPACT % SPK3_CHUNK !== 0) throw new Error('unexpected v1.7 SPK3 layout')
  const nChunks = SPK3_COMPACT / SPK3_CHUNK
  if (SPK3_PREFIX_BYTES + SPK2_HEADER_BYTES + nChunks * SPK2_CHUNK_BYTES !== SPK3_BLOCK_BYTES) throw new Error('bad SPK3 block size')
  const out = new Uint8Array(SPK3_BLOCK_BYTES)
  const dv = new DataView(out.buffer)
  out.set([0x53, 0x50, 0x4b, 0x33], 0)
  dv.setFloat32(4, 1, true)
  let spanOff = 8
  for (const p of controlParams) {
    dv.setUint32(spanOff, p.offset, true)
    dv.setUint32(spanOff + 4, p.numel, true)
    spanOff += 8
  }
  const controlsStart = 8 + 8 * controlParams.length
  const compactStart = controlsStart + 4 * totalControls
  const chunksStart = compactStart + SPK2_HEADER_BYTES
  out.set([0x53, 0x50, 0x4b, 0x32], compactStart)
  dv.setUint32(compactStart + 4, SPK3_CHUNK, true)
  dv.setUint32(compactStart + 8, nChunks, true)
  dv.setUint32(compactStart + 12, SPK3_COMPACT, true)
  dv.setUint32(compactStart + 16, 256, true)
  dv.setUint32(compactStart + 20, 256, true)
  const controls = new Float32Array(totalControls)
  const chunk = new Float32Array(SPK3_CHUNK)
  const stream = await openSafetensorsData(baseUrl, opts)
  const device = kernels.device
  const chunkElems = Math.max(2, (opts.chunkElems || 1_000_000) & ~1)
  const wteMean = opts.wteMean || null
  const projFactor = opts.embBeta != null && opts.embBeta < 1 ? 1 - opts.embBeta : 0
  let ctlWrite = 0, chunkFill = 0, chunkIndex = 0, entries = totalControls, chunks = 0
  for (const param of layout.params) {
    const isControl = param.numel <= SPK3_MAX_CONTROL
    const isWte = param.name === 'wte.weight' || param.name === 'embed_tokens.weight'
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
      checkFiniteBf16(curU16, param.name)
      let col = offset % dimWte
      for (let j = 0; j < n; j++) {
        let delta = bf16Lut[curU16[j]] - bf16Lut[baseU16[j]]
        if (isWte && projFactor && wteMean) delta -= projFactor * wteMean[col]
        if (++col === dimWte) col = 0
        if (isControl) controls[ctlWrite++] = delta
        else {
          chunk[chunkFill++] = delta
          if (chunkFill === SPK3_CHUNK) {
            writeSpk2Chunk(out, chunksStart + chunkIndex * SPK2_CHUNK_BYTES, chunk)
            chunkIndex++
            entries += 256
            chunkFill = 0
          }
        }
      }
      offset += n
      if ((++chunks & 3) === 0 && opts.yield) await opts.yield()
    }
    opts.onProgress?.({ phase: 'delta', loaded: param.offset + param.numel, total: layout.size, param: param.name })
    if (opts.yield) await opts.yield()
  }
  if (ctlWrite !== totalControls || chunkFill !== 0 || chunkIndex !== nChunks) throw new Error('incomplete SPK3 delta')
  for (let i = 0; i < totalControls; i++) dv.setFloat32(controlsStart + i * 4, controls[i], true)
  return { block: out, pairs: [], entries, total: layout.size, controls: totalControls, chunks: nChunks }
}

// The starting value of a row, from the optimizer's bf16 slots or from a Map of float rows.
function engramBaseReader(baseRows, dim) {
  if (typeof baseRows.baseBits === 'function') {
    return (id, out) => { const b = baseRows.baseBits(id); for (let d = 0; d < dim; d++) out[d] = bf16Lut[b[d]] }
  }
  return (id, out) => { const b = baseRows.get(id); for (let d = 0; d < dim; d++) out[d] = b[d] }
}
// Two passes keep the memory small. The first reads every touched row and keeps only the mass of
// each row that changed, the second reads again just the rows that are sent. Nothing trains in
// between, so both see the same table, and the result is what encodeEngramDelta gives.
async function computeEngramDelta(kernels, engramStore, baseRows, dim, opts = {}) {
  const empty = () => ({ indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(dim), data: new Uint8Array(0), covered: 0 })
  if (!engramStore || !baseRows || !baseRows.size) return empty()
  const baseOf = engramBaseReader(baseRows, dim)
  const rowIds = Uint32Array.from(baseRows.keys())
  const base = new Float32Array(dim)
  const diff = new Float32Array(dim)
  const changed = []
  const massList = []
  await forEachBf16Row(kernels.device, engramStore.buffer, rowIds, dim, (id, bits) => {
    baseOf(id, base)
    let any = false
    for (let d = 0; d < dim; d++) {
      const v = bf16Lut[bits[d]] - base[d]
      diff[d] = v
      if (v !== 0) any = true
    }
    if (!any) return
    let m = 0
    for (let d = 0; d < dim; d++) m += Math.abs(diff[d])
    if (!Number.isFinite(m)) throw nonFinite(`Engram row ${id}`)
    changed.push(id)
    massList.push(m)
  })
  if (!changed.length) return empty()
  const sel = selectEngramRows(Float32Array.from(massList), opts.maxFrac ?? 0.10, opts.massFrac ?? 0.995, opts.tableRows)
  if (!sel.indices.length) return empty()
  const indices = Uint32Array.from(sel.indices, i => changed[i])
  const flat = new Float32Array(indices.length * dim)
  let r = 0
  await forEachBf16Row(kernels.device, engramStore.buffer, indices, dim, (id, bits) => {
    baseOf(id, base)
    const off = r * dim
    for (let d = 0; d < dim; d++) flat[off + d] = bf16Lut[bits[d]] - base[d]
    r += 1
  })
  return {
    indices,
    rowBytes: engramQ4RowBytes(dim),
    data: engramQ4EncodeRows(flat, indices.length, dim),
    covered: sel.covered,
  }
}

async function buildDeltaBundle(kernels, weights, optimizer, meta, opts = {}) {
  const cfg = opts.config || window.CrowdGPTWebGPUModel.configFromMeta(meta)
  const cc = meta?.crossCheck || {}
  const layout = window.CrowdGPTWebGPUModel.parameterLayout(cfg)
  const spk3Tag = cc.controlCodec === SPK3_TAG
  const frac = spk3Tag ? SPK3_FRAC : Number(cc.targetSparseFrac || opts.frac || COORDINATOR_DELTA_FRAC)
  const urls = window.CrowdGPTBrowserClient.weightUrls(meta)
  const modelUrl = urls.find(f => f.role === 'model')?.url
  if (!modelUrl) throw new Error('model weights URL missing for delta')
  const embBeta = embSharedBeta(meta, opts)
  const wteMean = embBeta < 1
    ? await computeWteDeltaMean(kernels, weights, modelUrl, layout, {
        chunkElems: opts.chunkElems, signal: opts.signal, yield: opts.yield,
      })
    : null
  const dense = spk3Tag
    ? await computeSpk3Delta(kernels, weights, modelUrl, {
        chunkElems: opts.chunkElems, signal: opts.signal, onProgress: opts.onProgress,
        yield: opts.yield, embBeta, wteMean, layout, config: cfg,
      })
    : await computeDenseDelta(kernels, weights, modelUrl, {
        frac, chunkElems: opts.chunkElems, signal: opts.signal, onProgress: opts.onProgress,
        yield: opts.yield, embBeta, wteMean, layout, config: cfg,
      })
  const cfgEngDim = Number(cfg.engramDim || cfg.dim)
  const engramStore = weights.engram || null
  const engram = engramStore && optimizer?.baseEngramRows?.size
    ? await computeEngramDelta(kernels, engramStore, optimizer.baseEngramRows, cfgEngDim, {
        maxFrac: opts.engramMaxFrac, massFrac: opts.engramMassFrac, tableRows: Number(cfg.engramBuckets || 0),
      })
    : { indices: new Uint32Array(0), rowBytes: engramQ4RowBytes(cfgEngDim), data: new Uint8Array(0), covered: 0 }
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
    ...(spk3Tag ? { controlCodec: SPK3_TAG } : {}),
    paradigm: 'backprop',
    deltaSchema: embBeta < 1 ? 'embproj1' : 'plain',
    dilocoInner: 0,
    optimizerSteps: Number(opts.optimizerSteps ?? steps),
    accum: Number(opts.accum ?? 1),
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
  SPK3_TAG,
  SPK3_BLOCK_BYTES,
  SPK3_CONTROLS,
  SPK3_MODEL,
  f32ToBf16Bits,
  f32ToF16Bits,
  f16BitsToF32,
  quantise2bit,
  writeSpk2Chunk,
  computeSpk3Delta,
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
  forEachBf16Row,
  openSafetensorsData,
  computeDenseDelta,
  computeEngramDelta,
  buildDeltaBundle,
  gzipBytes,
  buildDeltaFile,
}
}
