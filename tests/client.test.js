'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const crypto = require('node:crypto')
const { load } = require('./load.js')
const desktop = require('./fixtures/desktop.json')

const { Sha256, saveSession, savedToken, cachedWeightsOk } =
  load('static/browser_client.js', ['Sha256', 'saveSession', 'savedToken', 'cachedWeightsOk'])
const C = window.CrowdGPTBrowserClient
const MIB = 1024 * 1024

test.beforeEach(() => { localStorage.clear(); sessionStorage.clear() })

test('cohort windows come in the same order as on the desktop', () => {
  for (const p of desktop.permutations) {
    const got = C.cohortPermutation(p.n, p.slot, p.epoch)
    assert.deepEqual(Array.from(got.slice(0, 4)), p.first)
    assert.equal(crypto.createHash('sha256').update(new Uint8Array(got.buffer)).digest('hex'), p.sha256)
  }
})

test('SHA-256 matches Node for every padding case and for split input', () => {
  for (const n of [0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 100003]) {
    const data = Uint8Array.from({ length: n }, (_, i) => (i * 31) & 255)
    const want = crypto.createHash('sha256').update(data).digest('hex')
    for (const step of [Math.max(1, n), 61]) {
      const h = new Sha256()
      for (let i = 0; i < n; i += step) h.update(data.subarray(i, i + step))
      assert.equal(h.hex(), want, `${n} bytes in steps of ${step}`)
    }
  }
})

test('server addresses', () => {
  assert.equal(C.normalizeServer('example.com/path'), 'https://example.com')
  assert.equal(C.normalizeServer(' https://example.com:8443/ '), 'https://example.com:8443')
  assert.equal(C.normalizeServer('http://localhost:8000'), 'http://localhost:8000')
  for (const bad of ['', null, 'http://example.com', 'ftp://example.com', 'https://user:pw@example.com', 'https://']) {
    assert.equal(C.normalizeServer(bad), null, String(bad))
  }
})

test('a sign-in token only goes to the server that issued it', () => {
  saveSession('https://a.example', 'tok')
  assert.equal(savedToken('https://a.example'), 'tok')
  assert.equal(savedToken('https://b.example'), null)
  C.saveServer('https://b.example')
  assert.deepEqual(C.storedSession(), { token: 'tok', server: 'https://a.example' })
})

test('without remember the token stays in the tab', () => {
  saveSession('https://a.example', 'old')
  saveSession('https://a.example', 'new', false)
  assert.equal(localStorage.getItem('crowdgpt_token'), null)
  assert.equal(savedToken('https://a.example'), 'new')
  C.forgetSession('other')
  assert.equal(savedToken('https://a.example'), 'new')
  C.forgetSession()
  assert.equal(C.storedSession(), null)
})

test('a token from an older build that fits no server is dropped', () => {
  localStorage.setItem('crowdgpt_token', 'tok')
  localStorage.setItem('crowdgpt_server', 'example.com')
  assert.equal(C.storedSession(), null)
  assert.equal(localStorage.getItem('crowdgpt_token'), null)
})

test('dataset slices', () => {
  const solo = C.datasetSliceSpec({ modelVersion: 'v1.7', shardConfig: { slot: 11 } }, 100 * MIB)
  assert.equal(solo.tokenBytes, 2)
  assert.equal(solo.slice, 10 * MIB)
  assert.equal(solo.off, 10 * MIB)
  assert.equal(solo.end, 20 * MIB - 1)
  const md = { crossCheck: { enabled: true, targetSeed: 3, targetLocalSteps: 1000, targetBatchSize: 8 },
    datasetConfig: { tokensPerSample: 2049, tokenBytes: 2 } }
  const pool = C.datasetSliceSpec(md, 1024 * MIB)
  assert.equal(pool.slice, 32 * MIB)
  assert.equal(pool.off, 96 * MIB)
  md.crossCheck.targetLocalSteps = 1e6
  assert.equal(C.datasetSliceSpec(md, 1024 * MIB).slice, 64 * MIB)
  const small = C.datasetSliceSpec(md, 5 * MIB)
  assert.deepEqual([small.off, small.end], [0, 5 * MIB - 1])
})

test('weights only come from Hugging Face, at a fixed revision', () => {
  const weights = { source: 'huggingface', revision: 'abc', files: { model: { size: 5, sha256: 'AB' } } }
  const urls = C.weightUrls({ modelVersion: 'v1.7', weights })
  assert.deepEqual(urls.map(u => u.url), [
    'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/abc/model_bf16.safetensors',
    'https://huggingface.co/CrowdGPT/Crowd-v1.7/resolve/abc/engram_bf16.safetensors',
  ])
  assert.equal(urls[0].sha256, 'ab')
  assert.equal(C.weightUrls({ weights: { ...weights, engram: false } }).length, 1)
  assert.throws(() => C.weightUrls({ weights: { source: 'coordinator' } }), /not on Hugging Face/)
  const evil = { model: { url: 'https://huggingface.co.example/x' } }
  assert.throws(() => C.weightUrls({ weights: { ...weights, files: evil } }), /Unexpected weights URL/)
})

test('cached weights are used only when size and hash match the task', () => {
  const res = new Response('', { headers: { 'x-crowdgpt-size': '5', 'x-crowdgpt-sha256': 'ab' } })
  assert.equal(cachedWeightsOk(res, { size: 5, sha256: 'ab' }), true)
  assert.equal(cachedWeightsOk(res, { size: 6, sha256: 'ab' }), false)
  assert.equal(cachedWeightsOk(res, { size: 5, sha256: 'cd' }), false)
  assert.equal(cachedWeightsOk(new Response(''), { size: 0, sha256: null }), false)
})

// A fake coordinator for the chunked upload. chunkStatus says what each upload's chunk gets.
function fakeUploads(chunkStatus) {
  const calls = []
  let n = 0
  globalThis.fetch = async (url, init = {}) => {
    const u = new URL(url)
    calls.push(u.pathname)
    if (u.pathname === '/fl/submit/init') return Response.json({ uploadId: `u${++n}` })
    if (u.pathname === '/fl/submit/chunk') return new Response('{}', { status: chunkStatus(u.searchParams.get('uploadId')) })
    if (u.pathname === '/fl/submit/finalize') return Response.json({ ok: true, body: JSON.parse(init.body) })
    throw new Error(`unexpected ${url}`)
  }
  return calls
}

test('a chunked upload the coordinator forgot starts again, like on the desktop', async () => {
  const realFetch = globalThis.fetch
  try {
    const calls = fakeUploads(id => id === 'u3' ? 200 : 404)
    const phases = []
    const c = new C.Coordinator({ server: 'https://a.example', token: null, deviceId: 'd' })
    const res = await c._submitChunkedDelta(new Uint8Array(10), { taskId: 't' }, { onProgress: p => phases.push(p.phase) })
    assert.equal(res.body.uploadId, 'u3')
    assert.equal(calls.filter(p => p === '/fl/submit/init').length, 3)
    assert.equal(phases.filter(p => p === 'restart').length, 2)

    fakeUploads(() => 404)
    await assert.rejects(c._submitChunkedDelta(new Uint8Array(10), { taskId: 't' }), e => e.status === 404)

    const closed = fakeUploads(() => 409)
    await assert.rejects(c._submitChunkedDelta(new Uint8Array(10), { taskId: 't' }), e => e.status === 409)
    assert.equal(closed.filter(p => p === '/fl/submit/init').length, 1)
  } finally {
    globalThis.fetch = realFetch
  }
})
