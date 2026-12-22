/* AdamW for the browser trainer: fp32 moments, packed bf16 weights, sparse engram rows. */
{
async function createOptimizer(kernels, weights, opts = {}) {
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const denseState = new Map()
  const engramState = new Map()
  const baseEngramRows = new Map()
  let stepCount = 0

  async function step(grads, wteRows, engramRows, stepOpts = {}) {
    const cfg = stepOpts.config || window.CrowdGPTWebGPUModel?.CONFIG
    if (!cfg) throw new Error('CrowdGPT model config missing')
    const dim = cfg.dim
    const engDim = Number(cfg.engramDim || cfg.dim)
    stepCount += 1
    const hyper = {
      lr: stepOpts.lr ?? opts.lr ?? 1e-4,
      beta1: stepOpts.beta1 ?? opts.beta1 ?? 0.9,
      beta2: stepOpts.beta2 ?? opts.beta2 ?? 0.95,
      eps: stepOpts.eps ?? opts.eps ?? 1e-8,
      weightDecay: stepOpts.weightDecay ?? opts.weightDecay ?? 0.01,
      step: stepCount,
    }

    const wteName = grads['wte.weight'] ? 'wte.weight' : (grads['embed_tokens.weight'] ? 'embed_tokens.weight' : null)
    if (wteRows && wteRows.size && wteName) {
      const ids = []
      const values = new Float32Array(wteRows.size * dim)
      let i = 0
      for (const [row, arr] of wteRows) {
        ids.push(row)
        values.set(arr, i * dim)
        i += 1
      }
      const idTensor = kernels.u32Tensor(new Uint32Array(ids))
      const valueTensor = kernels.tensor(values, [ids.length, dim])
      await kernels.scatterRowsAddBf16(idTensor, valueTensor, grads[wteName], ids.length, dim)
      idTensor.destroy()
      valueTensor.destroy()
    }

    let gradIndex = 0
    for (const [name, grad] of Object.entries(grads)) {
      const weight = modelStore.viewModel(name)
      if (weight.length !== grad.length) throw new Error(`gradient/weight size mismatch for ${name}`)
      let st = denseState.get(name)
      if (!st) {
        st = { m: kernels.emptyBf16(grad.shape), v: kernels.emptyBf16(grad.shape) }
        denseState.set(name, st)
      }
      await kernels.adamwBf16(weight, grad, st.m, st.v, hyper)
      gradIndex += 1
      if (stepOpts.yield && (gradIndex & 15) === 0) await stepOpts.yield()
    }

    if (engramRows && engramRows.size && engramStore) {
      const table = engramStore.viewEngram()
      const rowIds = []
      const gradsArr = new Float32Array(engramRows.size * engDim)
      let i = 0
      for (const [row, arr] of engramRows) {
        rowIds.push(row)
        gradsArr.set(arr, i * engDim)
        i += 1
      }
      const freshRows = rowIds.filter(id => !baseEngramRows.has(id))
      if (freshRows.length && window.CrowdGPTWebGPUDelta) {
        const base = await window.CrowdGPTWebGPUDelta.readBf16Rows(kernels.device, table.buffer, freshRows, engDim)
        for (const [id, row] of base) baseEngramRows.set(id, row)
      }
      const mArr = new Float32Array(rowIds.length * engDim)
      const vArr = new Float32Array(rowIds.length * engDim)
      for (let r = 0; r < rowIds.length; r++) {
        const st = engramState.get(rowIds[r])
        if (st) {
          mArr.set(st.m, r * engDim)
          vArr.set(st.v, r * engDim)
        }
      }
      const idTensor = kernels.u32Tensor(new Uint32Array(rowIds))
      const gradTensor = kernels.tensor(gradsArr, [rowIds.length, engDim])
      const mTensor = kernels.tensor(mArr, [rowIds.length, engDim])
      const vTensor = kernels.tensor(vArr, [rowIds.length, engDim])
      await kernels.adamwBf16Sparse(table, idTensor, gradTensor, mTensor, vTensor, rowIds.length, engDim, hyper)
      const newM = await mTensor.read()
      const newV = await vTensor.read()
      for (let r = 0; r < rowIds.length; r++) {
        engramState.set(rowIds[r], {
          m: newM.slice(r * engDim, (r + 1) * engDim),
          v: newV.slice(r * engDim, (r + 1) * engDim),
        })
      }
      idTensor.destroy()
      gradTensor.destroy()
      mTensor.destroy()
      vTensor.destroy()
    }

    if (stepOpts.destroyGrads !== false) {
      for (const grad of Object.values(grads)) grad.destroy()
    }
    window.CrowdGPTWebGPUForward.clearNormCache(modelStore)
    return { step: stepCount }
  }

  function destroy() {
    for (const st of denseState.values()) {
      try { st.m?.destroy?.() } catch {}
      try { st.v?.destroy?.() } catch {}
    }
    denseState.clear()
    engramState.clear()
    baseEngramRows.clear()
  }

  return {
    step,
    destroy,
    get stepCount() { return stepCount },
    denseState,
    engramState,
    baseEngramRows,
  }
}

window.CrowdGPTWebGPUOptimizer = { createOptimizer }
}
