'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { load } = require('./load.js')

load('static/webgpu_model.js')
load('static/webgpu_tokenizer.js')
const M = window.CrowdGPTWebGPUModel
const T = window.CrowdGPTWebGPUTokenizer

const file = (header, pad = 0) => {
  const json = Buffer.from(typeof header === 'string' ? header : JSON.stringify(header))
  const out = Buffer.alloc(8 + json.length + pad)
  out.writeBigUInt64LE(BigInt(json.length))
  json.copy(out, 8)
  return new Uint8Array(out)
}

for (const [name, cfg, size] of [['v1.6', M.CONFIG, M.EXPECTED_MODEL_SIZE], ['v1.7', M.V17_CONFIG, M.V17_MODEL_SIZE]]) {
  test(`${name} layout has no gaps and the right size`, () => {
    const layout = M.parameterLayout(cfg)
    let at = 0
    for (const p of layout.params) {
      assert.equal(p.offset, at, p.name)
      assert.equal(p.numel, p.shape.reduce((a, b) => a * b, 1), p.name)
      at += p.numel
    }
    assert.equal(at, size)
    assert.equal(layout.byName.size, layout.params.length)
  })

  test(`${name} weights split into buffers that cover every parameter once`, () => {
    const layout = M.parameterLayout(cfg)
    const biggest = Math.max(...layout.params.map(p => p.numel * 2))
    // 256 MiB is the smallest maxBufferSize a WebGPU device may have.
    for (const limit of [256, 300, 512, 1024, 2048].map(mib => mib * 1024 * 1024)) {
      if (limit < biggest) continue
      const segs = M.buildSegmentSpecs(size * 2, limit, layout)
      let at = 0
      for (const s of segs) {
        assert.equal(s.startByte, at)
        assert.equal(s.startByte % 4, 0)
        assert.ok(s.endByte - s.startByte <= limit)
        at = s.endByte
      }
      assert.equal(at, size * 2)
      for (const p of layout.params) {
        assert.ok(segs.some(s => p.offset * 2 >= s.startByte && (p.offset + p.numel) * 2 <= s.endByte), p.name)
      }
    }
    assert.throws(() => M.buildSegmentSpecs(size * 2, biggest - 4, layout), /exceeds maxBufferSize/)
  })
}

test('the task picks the model config', () => {
  assert.equal(M.isV17Config(M.configFromMeta({ modelVersion: 'v1.7' })), true)
  assert.equal(M.isV17Config(M.configFromMeta({ modelVersion: 'v1.6' })), false)
  assert.equal(M.configFromMeta({ modelConfig: { architecture: 'CrowdV17', maxSeqLen: 128 } }).maxSeqLen, 128)
})

test('safetensors header', () => {
  const entry = { dtype: 'bf16', shape: [2], data_offsets: [0, 4] }
  const h = M.parseSafetensorsHeader(file({ __metadata__: { a: 'b' }, flat: entry }, 4))
  assert.deepEqual([h.name, h.dtype, h.start, h.end, h.dataStart], ['flat', 'BF16', 0, 4, 8 + h.headerLen])
  const whole = file({ flat: entry })
  assert.throws(() => M.parseSafetensorsHeader(whole.subarray(0, 4)), /truncated/)
  assert.throws(() => M.parseSafetensorsHeader(whole.subarray(0, 20)), /incomplete/)
  assert.throws(() => M.parseSafetensorsHeader(new Uint8Array(8).fill(255)), /length is invalid/)
  assert.throws(() => M.parseSafetensorsHeader(file({ a: entry, b: entry })), /cannot identify/)
  assert.throws(() => M.parseSafetensorsHeader(file({ a: { dtype: 'BF16' } })), /data_offsets/)
})

test('token ids turn into text', async () => {
  const json = { model: { vocab: { Hi: 0, 'Ġyou': 1, 'Ã': 2, '©': 3, 'Ċ': 4 } }, added_tokens: [{ id: 5, content: '<|end|>' }] }
  const realFetch = globalThis.fetch
  globalThis.fetch = async () => new Response(JSON.stringify(json))
  try { await T.load('https://example.com/tokenizer.json') } finally { globalThis.fetch = realFetch }
  assert.equal(T.decodeIds([0, 1, 2, 3, 5]), 'Hi youé<|end|>')
  assert.equal(T.tokenText(4), '↵')
  assert.equal(T.tokenText(99), '#99')
})
