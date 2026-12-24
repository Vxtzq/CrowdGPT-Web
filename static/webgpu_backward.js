/* CrowdGPT backward pass on the browser WebGPU backend.
   Recomputes one block at a time from cached block inputs to keep VRAM low,
   and chunks the LM head so logits are never materialised for all tokens at once. */
{
const FWD = () => window.CrowdGPTWebGPUForward

function addSparseRow(map, row, values, offset, dim) {
  let dst = map.get(row)
  if (!dst) {
    dst = new Float32Array(dim)
    map.set(row, dst)
  }
  for (let d = 0; d < dim; d++) dst[d] += values[offset + d]
}

async function normBackward(kernels, modelStore, name, x, dy, rows, dim) {
  const gamma = await FWD().normF32(kernels, modelStore, name + '.weight', dim)
  const res = await kernels.layernormBackward(x, gamma, dy, rows, dim, 1e-5)
  const pgrad = await kernels.normParamGrad(x, dy, res.stats, rows, dim)
  res.stats.destroy()
  return { dx: res.dx, dgamma: pgrad.dgamma, dbeta: pgrad.dbeta }
}

function destroyCache(cache) {
  if (!cache) return
  const seen = new Set()
  const kill = (t) => {
    if (!t || seen.has(t)) return
    seen.add(t)
    if (t._owner) return
    if (t.buffer && typeof t.buffer.destroy === 'function') { try { t.destroy() } catch {} }
  }
  for (const t of cache._alive || []) kill(t)
  for (const t of cache.loop_xprev || []) kill(t)
  kill(cache.cos); kill(cache.sin); kill(cache.preFinal); kill(cache.finalHidden)
  kill(cache.idsTensor); kill(cache.v0); kill(cache.x_entry)
  for (const t of cache.lmLogits || []) kill(t)
  for (const lc of cache.layers || []) {
    for (const k of Object.keys(lc)) kill(lc[k])
  }
}

async function backward(kernels, weights, cache, opts = {}) {
  const cfg = opts.config || window.CrowdGPTWebGPUModel?.configFromMeta(opts.meta) || window.CrowdGPTWebGPUModel?.CONFIG
  if (!cfg) throw new Error('CrowdGPT model config missing')
  if (cfg.architecture === 'CrowdV17') {
    if (!window.CrowdGPTWebGPUV17 || typeof window.CrowdGPTWebGPUV17.backward !== 'function') {
      throw new Error('Crowd-v1.7 backward runtime is not loaded')
    }
    return window.CrowdGPTWebGPUV17.backward(kernels, weights, cache, { ...opts, config: cfg })
  }
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const batch = cache.batch
  const seq = cache.seq
  const tokens = cache.tokens
  const dim = cfg.dim
  const nh = cfg.nHeads
  const nkv = cfg.nKvHeads
  const hd = cfg.headDim
  const mlp = cfg.mlpHidden
  const vocab = cfg.vocabSize
  const scale = 1 / Math.sqrt(hd)

  const temp = new Set()
  const keep = (t) => { if (t) temp.add(t); return t }
  const drop = (t) => { if (t && temp.delete(t)) t.destroy() }
  const grads = {}
  const bf16Grads = opts.bf16Grads !== false
  let succeeded = false
  let scratch = null

  const CONTROL_MAX_ELEMS = 6144
  async function storeGrad(name, tensor) {
    if (!bf16Grads || tensor.length <= CONTROL_MAX_ELEMS) {
      tensor._f32 = true
      grads[name] = tensor
      return tensor
    }
    const packed = await kernels.packF32ToBf16(tensor)
    tensor.destroy()
    grads[name] = packed
    return packed
  }

  async function linearBackward(W, x, dy, rows, kin, nout, name) {
    const dx = keep(await kernels.matmulBf16BNT(dy, W, rows, kin, nout))
    const dW = await kernels.matmul(dy, x, nout, kin, rows, { transposeA: true })
    await storeGrad(name, dW)
    return dx
  }

  try {
    const wte = modelStore.viewModel('wte.weight')
    const dfinal = keep(kernels.empty([tokens, dim]))
    const dWteF32 = kernels.empty([vocab, dim])
    scratch = dWteF32
    const rowBytes = dim * 4
    const aligned = (rowBytes % 256) === 0
    const chunkBytes = Number(opts.chunkBytes || 32 * 1024 * 1024)
    const rawChunk = Math.max(1, Math.floor(chunkBytes / (vocab * 4)))
    let chunkTokens = rawChunk >= 64 ? Math.floor(rawChunk / 64) * 64 : rawChunk
    if (!aligned) chunkTokens = tokens
    chunkTokens = Math.max(1, Math.min(tokens, chunkTokens))
    let chunkIndex = 0
    for (let start = 0; start < tokens; start += chunkTokens) {
      const n = Math.min(chunkTokens, tokens - start)
      const hiddenChunk = start === 0
        ? cache.finalHidden
        : kernels.viewF32(cache.finalHidden, start * dim, [n, dim])
      const cachedLogits = cache.lmLogits ? cache.lmLogits[chunkIndex] : null
      const logitsChunk = cachedLogits || keep(await kernels.matmulBf16B(hiddenChunk, wte, n, vocab, dim, { transposeB: true }))
      const targetChunk = keep(kernels.u32Tensor(Uint32Array.from(cache.targets.slice(start, start + n))))
      const dlogitsChunk = keep(await kernels.crossEntropyBackward(logitsChunk, targetChunk, n, vocab))
      const dfinalChunk = keep(await kernels.matmulBf16BNT(dlogitsChunk, wte, n, dim, vocab))
      kernels.copyInto(dfinal, start * dim, dfinalChunk)
      await kernels.matmul(dlogitsChunk, hiddenChunk, vocab, dim, n, {
        transposeA: true, accumulate: true, out: dWteF32,
      })
      if (cachedLogits) {
        cache.lmLogits[chunkIndex] = null
        try { cachedLogits.destroy() } catch {}
      } else {
        drop(logitsChunk)
      }
      drop(targetChunk); drop(dlogitsChunk); drop(dfinalChunk)
      chunkIndex += 1
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }
    await storeGrad('wte.weight', dWteF32)
    scratch = null

    const lnf = await normBackward(kernels, modelStore, 'ln_f', cache.preFinal, dfinal, tokens, dim)
    drop(dfinal)
    await storeGrad('ln_f.weight', lnf.dgamma)
    await storeGrad('ln_f.bias', lnf.dbeta)
    let dx = keep(lnf.dx)

    for (let layer = cfg.nLayers - 1; layer >= 0; layer--) {
      const p = `blocks.${layer}.`
      const lc = cache.layers[layer]
      const data = await FWD().recomputeLayer(
        kernels, modelStore, cfg, lc.x0, cache.cos, cache.sin, batch, seq, tokens, layer,
      )
      for (const t of Object.values(data)) keep(t)

      const w3 = modelStore.viewModel(p + 'mlp.w3.weight')
      await storeGrad(p + 'mlp.w3.weight', await kernels.matmul(dx, data.gated, dim, mlp, tokens, { transposeA: true }))
      const dgated = keep(await kernels.matmulBf16BNT(dx, w3, tokens, mlp, dim))
      const dact = keep(await kernels.mul(dgated, data.gate))
      const dgate = keep(await kernels.mul(dgated, data.act))
      drop(dgated)
      const dup = keep(await kernels.siluBackward(dact, data.up))
      drop(dact)

      const w1 = modelStore.viewModel(p + 'mlp.w1.weight')
      const w2 = modelStore.viewModel(p + 'mlp.w2.weight')
      await storeGrad(p + 'mlp.w1.weight', await kernels.matmul(dup, data.mlpIn, mlp, dim, tokens, { transposeA: true }))
      await storeGrad(p + 'mlp.w2.weight', await kernels.matmul(dgate, data.mlpIn, mlp, dim, tokens, { transposeA: true }))
      const dmlp1 = keep(await kernels.matmulBf16BNT(dup, w1, tokens, dim, mlp))
      const dmlp2 = keep(await kernels.matmulBf16BNT(dgate, w2, tokens, dim, mlp))
      const dmlp = keep(await kernels.add(dmlp1, dmlp2))
      drop(dup); drop(dgate); drop(dmlp1); drop(dmlp2)

      const ln2 = await normBackward(kernels, modelStore, p + 'ln_2', data.x1, dmlp, tokens, dim)
      ln2.dx = keep(ln2.dx)
      drop(dmlp)
      await storeGrad(p + 'ln_2.weight', ln2.dgamma)
      await storeGrad(p + 'ln_2.bias', ln2.dbeta)
      const dx1 = keep(await kernels.add(dx, ln2.dx))
      drop(ln2.dx)

      const wo = modelStore.viewModel(p + 'attn.wo.weight')
      await storeGrad(p + 'attn.wo.weight', await kernels.matmul(dx1, data.attended, dim, nh * hd, tokens, { transposeA: true }))
      const dAttended = keep(await kernels.matmulBf16BNT(dx1, wo, tokens, nh * hd, dim))
      const dProbs = keep(await kernels.attentionProbsBackward(dAttended, data.v, batch, seq, nh, nkv, hd))
      const dV = keep(await kernels.attentionVBackward(dAttended, data.probs, batch, seq, nh, nkv, hd))
      drop(dAttended)
      const dScores = keep(await kernels.softmaxBackward(data.probs, dProbs, batch * nh * seq, seq))
      drop(dProbs)
      const dQr = keep(await kernels.attentionQBackward(dScores, data.kr, batch, seq, nh, nkv, hd, scale))
      const dKr = keep(await kernels.attentionKBackward(dScores, data.qr, batch, seq, nh, nkv, hd, scale))
      drop(dScores)
      const dQ = keep(await kernels.ropeBackward(dQr, cache.cos, cache.sin, tokens, nh, seq, hd))
      const dK = keep(await kernels.ropeBackward(dKr, cache.cos, cache.sin, tokens, nkv, seq, hd))
      drop(dQr); drop(dKr)

      const wq = modelStore.viewModel(p + 'attn.wq.weight')
      const wk = modelStore.viewModel(p + 'attn.wk.weight')
      const wv = modelStore.viewModel(p + 'attn.wv.weight')
      const gq = await linearBackward(wq, data.attnIn, dQ, tokens, dim, nh * hd, p + 'attn.wq.weight')
      const gk = await linearBackward(wk, data.attnIn, dK, tokens, dim, nkv * hd, p + 'attn.wk.weight')
      const gv = await linearBackward(wv, data.attnIn, dV, tokens, dim, nkv * hd, p + 'attn.wv.weight')
      drop(dQ); drop(dK); drop(dV)
      const gsum = keep(await kernels.add(gq, gk))
      drop(gq); drop(gk)
      const dAttnIn = keep(await kernels.add(gsum, gv))
      drop(gsum); drop(gv)

      const ln1 = await normBackward(kernels, modelStore, p + 'ln_1', lc.x0, dAttnIn, tokens, dim)
      ln1.dx = keep(ln1.dx)
      drop(dAttnIn)
      await storeGrad(p + 'ln_1.weight', ln1.dgamma)
      await storeGrad(p + 'ln_1.bias', ln1.dbeta)
      const dx0 = keep(await kernels.add(dx1, ln1.dx))
      drop(ln1.dx); drop(dx1); drop(dx)
      dx = dx0

      for (const t of Object.values(data)) drop(t)
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }

    const gradVals = await dx.read()
    drop(dx)
    const wteRows = new Map()
    const engramRows = new Map()
    const engramIds = engramStore && opts.useEngram !== false
      ? FWD().engramIndices(cache.ids, batch, seq, cfg.engramBuckets)
      : null
    for (let i = 0; i < tokens; i++) {
      const off = i * dim
      addSparseRow(wteRows, cache.ids[i], gradVals, off, dim)
      if (engramIds) addSparseRow(engramRows, engramIds[i], gradVals, off, dim)
    }

    if (opts.destroyCache !== false) destroyCache(cache)
    succeeded = true
    return { grads, wteRows, engramRows }
  } finally {
    for (const t of temp) { try { t.destroy() } catch {} }
    if (scratch) { try { scratch.destroy() } catch {} }
    if (!succeeded) {
      if (opts.destroyCache !== false) destroyCache(cache)
      for (const g of Object.values(grads)) { try { g?.destroy?.() } catch {} }
    }
  }
}

window.CrowdGPTWebGPUForward.backward = backward
window.CrowdGPTWebGPUForward.destroyCache = destroyCache
}
