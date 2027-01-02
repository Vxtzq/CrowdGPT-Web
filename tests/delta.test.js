'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const zlib = require('node:zlib')
const { load } = require('./load.js')
const desktop = require('./fixtures/desktop.json')

const { checkFiniteBf16 } = load('static/webgpu_delta.js', ['checkFiniteBf16'])
const D = window.CrowdGPTWebGPUDelta

const bf16ToF32 = bits => new Float32Array(new Uint32Array([bits << 16]).buffer)[0]

test('bf16 rounds to the nearest value and ties go to even', () => {
  const f32 = bits => new Float32Array(new Uint32Array([bits]).buffer)[0]
  assert.equal(D.f32ToBf16Bits(1), 0x3f80)
  assert.equal(D.f32ToBf16Bits(-2), 0xc000)
  assert.equal(D.f32ToBf16Bits(f32(0x3f808000)), 0x3f80)
  assert.equal(D.f32ToBf16Bits(f32(0x3f818000)), 0x3f82)
  assert.equal(D.f32ToBf16Bits(f32(0x3f808001)), 0x3f81)
  assert.equal(D.f32ToBf16Bits(Infinity), 0x7f80)
  assert.ok(Number.isNaN(bf16ToF32(D.f32ToBf16Bits(NaN))))
})

test('f16 rounds to the nearest value and ties go to even, like numpy', () => {
  const f32 = bits => new Float32Array(new Uint32Array([bits]).buffer)[0]
  assert.equal(D.f32ToF16Bits(f32(0x3f801000)), 0x3c00)
  assert.equal(D.f32ToF16Bits(f32(0x3f803000)), 0x3c02)
  assert.equal(D.f32ToF16Bits(f32(0x3f801001)), 0x3c01)
  // Subnormal f16, 2^-25 is half of the smallest one and 3 * 2^-25 sits between 1 and 2 of them.
  assert.equal(D.f32ToF16Bits(2 ** -25), 0x0000)
  assert.equal(D.f32ToF16Bits(3 * 2 ** -25), 0x0002)
  assert.equal(D.f32ToF16Bits(-(3 * 2 ** -25)), 0x8002)
})

test('q4 Engram levels send ties to even, like torch.round', () => {
  // The block's max 7 gives scale 1, so every value is its own level.
  const rows = Float32Array.from([7, 2.5, -1.5, 0.5, -2.5, 1.5])
  const q = D.engramQ4EncodeRows(rows, 1, rows.length)
  const levels = [...q.subarray(2)].flatMap(b => [(b & 15) - 8, (b >> 4) - 8])
  assert.deepEqual(levels, [7, 2, -2, 0, -2, 2])
})

test('every finite f16 value survives a round trip', () => {
  for (let bits = 0; bits < 65536; bits++) {
    if ((bits & 0x7c00) === 0x7c00) continue
    const back = D.f32ToF16Bits(D.f16BitsToF32(bits))
    if (back !== bits) assert.equal(back, bits)
  }
  assert.equal(D.f32ToF16Bits(1e6), 0x7c00)
  assert.equal(D.f32ToF16Bits(NaN) & 0x7e00, 0x7e00)
})

test('top-k keeps the largest magnitudes, in both versions', () => {
  const values = Float32Array.from({ length: 1000 }, (_, i) => ((i * 37) % 1000 + 1) * (i % 2 ? -1 : 1))
  const want = Array.from(values.keys()).sort((a, b) => Math.abs(values[b]) - Math.abs(values[a])).slice(0, 20).sort((a, b) => a - b)
  const whole = D.selectTopK(values, 0.02)
  const stream = new D.StreamingTopK(20)
  values.forEach((v, i) => stream.push(i, v))
  for (const got of [whole, stream.result()]) {
    assert.deepEqual(Array.from(got.indices).sort((a, b) => a - b), want)
    got.indices.forEach((idx, i) => assert.equal(got.values[i], values[idx]))
  }
})

test('top-k always sends something from a small tensor', () => {
  assert.deepEqual(Array.from(D.selectTopK(new Float32Array([1, -3, 2]), 0.02).indices), [1])
})

test('SPK1 block has the layout the coordinator decodes', async () => {
  const { block, total, pairs } = D.buildSparseBaseBlock([new Float32Array([0, 5, 0]), new Float32Array([0, 0, 0, -2])], 0.02)
  const dv = new DataView(block.buffer, block.byteOffset, block.byteLength)
  assert.equal(Buffer.from(block.subarray(0, 4)).toString(), 'SPK1')
  assert.equal(dv.getUint32(4, true), 2)
  assert.equal(dv.getUint32(8, true), 7)
  assert.equal(block.length, 12 + 2 * 6)
  assert.deepEqual([dv.getUint32(12, true), dv.getUint32(16, true)], [1, 6])
  assert.deepEqual([dv.getUint16(20, true), dv.getUint16(22, true)].map(bf16ToF32), [5, -2])
  assert.deepEqual(await D.encodeSparseBlockAsync(pairs, total), block)
})

for (const c of desktop.chunks) {
  test(`SPK3 chunk matches the desktop client, ${c.name}`, () => {
    const out = new Uint8Array(584)
    D.writeSpk2Chunk(out, 0, Float32Array.from(c.scaled, v => v / 65536))
    assert.equal(Buffer.from(out).toString('hex'), c.block)
  })
}

test('weights with NaN or Inf and chunks with Inf are refused', () => {
  const ok = Uint16Array.from([0, 0x3f80, 0x8000, 0x7f7f])
  checkFiniteBf16(ok, 'x')
  for (const bad of [0x7f80, 0xff80, 0x7fc0]) assert.throws(() => checkFiniteBf16(Uint16Array.from([0, bad]), 'x'), /NaN or Inf/)
  const vals = Float32Array.from({ length: 4096 }, (_, i) => i / 4096)
  vals[7] = Infinity
  assert.throws(() => D.writeSpk2Chunk(new Uint8Array(584), 0, vals), /NaN or Inf/)
})

test('Engram rows decode back within half a step', () => {
  for (const dim of [512, 130, 5]) {
    const rows = Float32Array.from({ length: dim * 2 }, (_, i) => Math.sin(i * 1.7) * (i < dim ? 1 : 0.01))
    const raw = D.engramQ4EncodeRows(rows, 2, dim)
    const rowBytes = D.engramQ4RowBytes(dim)
    const blocks = Math.ceil(dim / 128)
    assert.equal(raw.length, rowBytes * 2)
    const dv = new DataView(raw.buffer)
    for (let r = 0; r < 2; r++) {
      for (let c = 0; c < dim; c++) {
        const scale = D.f16BitsToF32(dv.getUint16(r * rowBytes + (c >> 7) * 2, true))
        const byte = raw[r * rowBytes + blocks * 2 + (c >> 1)]
        const q = ((c & 1) ? byte >> 4 : byte & 15) - 8
        assert.ok(Math.abs(q * scale - rows[r * dim + c]) <= scale * 0.51, `dim ${dim} row ${r} col ${c}`)
      }
    }
  }
})

test('Engram row choice caps on the whole table and drops empty rows', () => {
  assert.deepEqual(D.selectEngramRows([1, 1, 1, 1], 0.5, 1, 4).indices, [0, 1])
  assert.deepEqual(D.selectEngramRows([1, 1, 1, 1], 0.5, 1, 100).indices, [0, 1, 2, 3])
  assert.deepEqual(D.selectEngramRows([0, 3, 0], 1, 1, 100).indices, [1])
  assert.deepEqual(D.selectEngramRows([0, 0]).indices, [])
})

test('an Engram row with NaN is refused', () => {
  assert.throws(() => D.encodeEngramDelta([[9, new Float32Array([1, NaN])]], 2), /NaN or Inf/)
})

test('the delta file is length, JSON, base block, row ids, rows', async () => {
  const base = new Uint8Array([1, 2, 3])
  const engram = { indices: new Uint32Array([258]), data: new Uint8Array([7, 8]) }
  const { bytes } = await D.buildDeltaFile({ a: 'é' }, base, engram)
  const raw = zlib.gunzipSync(bytes)
  const len = raw.readUInt32LE(0)
  assert.deepEqual(JSON.parse(raw.subarray(4, 4 + len).toString('utf8')), { a: 'é' })
  assert.deepEqual([...raw.subarray(4 + len)], [1, 2, 3, 2, 1, 0, 0, 7, 8])
})
