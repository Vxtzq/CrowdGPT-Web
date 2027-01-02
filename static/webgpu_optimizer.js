/* AdamW for the browser trainer: packed bf16 weights and dense moments, sparse engram rows with fp32 moments. */
{
// Engram Adam state, kept the way the desktop keeps it (training/engram_adam.py). A row gets a slot
// the first time it is touched, and its m, v and starting value sit in a few big blocks instead of
// three small arrays per row. The starting value stays in bf16, which is exactly what the table
// held, and the delta needs only that and the trained table.
function createEngramSlots() {
  const PER_BLOCK = 4096
  let dim = 0
  let slotOf = null
  const slotMap = new Map()
  const ids = []
  const base = [], ms = [], vs = []
  let moments = true
  const f32 = new Float32Array(1)
  const u32 = new Uint32Array(f32.buffer)
  const view = (blocks, s) => {
    const off = (s % PER_BLOCK) * dim
    return blocks[Math.floor(s / PER_BLOCK)].subarray(off, off + dim)
  }
  const slot = id => (slotOf && id < slotOf.length) ? slotOf[id] : (slotMap.get(id) ?? -1)
  return {
    init(rowDim, tableRows) {
      if (dim) return
      dim = rowDim
      if (tableRows > 0) slotOf = new Int32Array(tableRows).fill(-1)
    },
    get size() { return ids.length },
    get hasMoments() { return moments },
    keys() { return ids[Symbol.iterator]() },
    has(id) { return slot(id) >= 0 },
    slot,
    add(id) {
      const s = ids.length
      if (s % PER_BLOCK === 0) {
        base.push(new Uint16Array(PER_BLOCK * dim))
        ms.push(new Float32Array(PER_BLOCK * dim))
        vs.push(new Float32Array(PER_BLOCK * dim))
      }
      ids.push(id)
      if (slotOf && id < slotOf.length) slotOf[id] = s
      else slotMap.set(id, s)
      return s
    },
    baseAt(s) { return view(base, s) },
    mAt(s) { return view(ms, s) },
    vAt(s) { return view(vs, s) },
    baseBits(id) { const s = slot(id); return s < 0 ? undefined : view(base, s) },
    get(id) {
      const bits = this.baseBits(id)
      if (!bits) return undefined
      const row = new Float32Array(dim)
      for (let d = 0; d < dim; d++) { u32[0] = bits[d] << 16; row[d] = f32[0] }
      return row
    },
    dropMoments() { ms.length = 0; vs.length = 0; moments = false },
    clear() {
      ids.length = 0; base.length = 0; ms.length = 0; vs.length = 0
      slotMap.clear(); slotOf = null; dim = 0
    },
  }
}

async function createOptimizer(kernels, weights, opts = {}) {
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const denseState = new Map()
  const densePools = []
  let denseLayout = null
  const MOMENT_ALIGN = 256
  const engram = createEngramSlots()
  let stepCount = 0
  function ensureDensePools(grads) {
    if (denseLayout) return
    const limits = kernels.device?.limits || {}
    const lims = [limits.maxStorageBufferBindingSize, limits.maxBufferSize].map(Number).filter(v => v > 0)
    const cap = lims.length ? Math.max(MOMENT_ALIGN, Math.floor(Math.min(...lims) * 0.98 / MOMENT_ALIGN) * MOMENT_ALIGN) : Infinity
    const segs = []
    const offsets = new Map()
    let seg = null, off = 0
    for (const [name, grad] of Object.entries(grads)) {
      const bytes = Math.max(4, Math.ceil(grad.length / 2) * 4)
      off = Math.ceil(off / MOMENT_ALIGN) * MOMENT_ALIGN
      if (!seg || off + bytes > cap) {
        seg = { used: 0 }
        segs.push(seg)
        off = 0
      }
      offsets.set(name, { seg: segs.length - 1, off })
      seg.used = off + bytes
      off = seg.used
    }
    for (const s of segs) {
      const size = Math.max(MOMENT_ALIGN, Math.ceil(s.used / 4) * 4)
      const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
      s.m = kernels.device.createBuffer({ size, usage })
      s.v = kernels.device.createBuffer({ size, usage })
      densePools.push(s.m, s.v)
    }
    denseLayout = { segs, offsets }
  }
  // Weight decay groups of the desktop client (training/adamw.py): no decay on 1-D tensors,
  // embeddings, loop FiLM and loop embeddings, or the DeltaNet alpha/beta projections.
  const decays = (name) => {
    const shape = modelStore.layout?.byName?.get(name)?.shape || [0, 0]
    return !(shape.length < 2 || /(^|\.)(wte|embed_tokens|lm_head)\.weight$/.test(name) ||
      name.includes('loop_film') || name.includes('loop_emb') ||
      name.includes('alpha_proj') || name.includes('beta_proj'))
  }
  const dropGrads = (grads) => { for (const grad of Object.values(grads)) { try { grad.destroy() } catch {} } }
  async function denseNorm(grads) {
    const entries = Object.values(grads)
    const groups = 64
    const out = kernels.empty([Math.max(1, entries.length * groups)])
    for (let k = 0; k < entries.length; k++) {
      await kernels.sumSquaresBf16(entries[k], entries[k].length, out, k * groups, groups)
    }
    const parts = await out.read()
    out.destroy()
    let sq = 0
    for (const v of parts) sq += v
    return Math.sqrt(sq)
  }
  // stepOpts.desktop follows the desktop client's optimizer step (training/guard.py): the
  // summed gradients are scaled by gradScale (1 / rows in the accumulation window), the dense
  // ones are clipped to clipNorm, a non-finite step is skipped, and Engram uses its own Adam
  // (betas 0.9/0.999, no weight decay, training/engram_adam.py).
  async function step(grads, wteRows, engramRows, stepOpts = {}) {
    const cfg = stepOpts.config || window.CrowdGPTWebGPUModel?.CONFIG
    if (!cfg) throw new Error('CrowdGPT model config missing')
    const dim = cfg.dim
    const engDim = Number(cfg.engramDim || cfg.dim)
    const desktop = Boolean(stepOpts.desktop)
    const rowScale = desktop ? Number(stepOpts.gradScale ?? 1) : 1
    let gradScale = rowScale
    let norm = null
    if (desktop) {
      const wteName0 = grads['wte.weight'] ? 'wte.weight' : (grads['embed_tokens.weight'] ? 'embed_tokens.weight' : null)
      if (wteRows && wteRows.size && wteName0) {
        const ids = [], values = new Float32Array(wteRows.size * dim)
        let i = 0
        for (const [row, arr] of wteRows) { ids.push(row); values.set(arr, i * dim); i += 1 }
        const idTensor = kernels.u32Tensor(new Uint32Array(ids))
        const valueTensor = kernels.tensor(values, [ids.length, dim])
        await kernels.scatterRowsAddBf16(idTensor, valueTensor, grads[wteName0], ids.length, dim)
        idTensor.destroy()
        valueTensor.destroy()
        wteRows = null
      }
      norm = (await denseNorm(grads)) * rowScale
      let engramFinite = true
      if (engramRows) for (const arr of engramRows.values()) { if (!arr.every(Number.isFinite)) { engramFinite = false; break } }
      if (!Number.isFinite(norm) || !engramFinite) {
        dropGrads(grads)
        return { step: stepCount, skipped: true, norm }
      }
      const clip = Number(stepOpts.clipNorm || 0)
      if (clip > 0) gradScale *= Math.min(1, clip / (norm + 1e-6))
    }
    stepCount += 1
    const hyper = {
      lr: (stepOpts.lr ?? opts.lr ?? 1e-4) * Number(stepOpts.lrScale ?? 1),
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
    ensureDensePools(grads)
    for (const [name, grad] of Object.entries(grads)) {
      const weight = modelStore.viewModel(name)
      if (weight.length !== grad.length) throw new Error(`gradient/weight size mismatch for ${name}`)
      let st = denseState.get(name)
      if (!st) {
        const loc = denseLayout?.offsets.get(name)
        if (loc) {
          const seg = denseLayout.segs[loc.seg]
          const GpuTensor = window.CrowdGPTWebGPUKernels?.GpuTensor
          const view = buf => {
            const t = new GpuTensor(kernels, buf, grad.shape, loc.off)
            t.destroy = () => {}
            return t
          }
          st = { m: view(seg.m), v: view(seg.v), pooled: true }
        } else {
          st = { m: kernels.emptyBf16(grad.shape), v: kernels.emptyBf16(grad.shape) }
        }
        denseState.set(name, st)
      }
      await kernels.adamwBf16(weight, grad, st.m, st.v, desktop
        ? { ...hyper, weightDecay: decays(name) ? 0.01 : 0, gradScale }
        : hyper)
      gradIndex += 1
      if (stepOpts.yield && (gradIndex & 15) === 0) {
        await kernels.device.queue.onSubmittedWorkDone()
        await stepOpts.yield()
      }
    }

    if (engramRows && engramRows.size && engramStore) {
      if (!engram.hasMoments) throw new Error('The Engram moments were already let go, so this optimizer cannot step again.')
      engram.init(engDim, Number(cfg.engramBuckets || 0))
      const table = engramStore.viewEngram()
      const rowIds = new Uint32Array(engramRows.size)
      const gradsArr = new Float32Array(engramRows.size * engDim)
      let i = 0
      for (const [row, arr] of engramRows) {
        rowIds[i] = row
        gradsArr.set(arr, i * engDim)
        i += 1
      }
      if (rowScale !== 1) for (let k = 0; k < gradsArr.length; k++) gradsArr[k] *= rowScale
      const freshRows = []
      for (const id of rowIds) if (!engram.has(id)) freshRows.push(id)
      if (freshRows.length) {
        const D = window.CrowdGPTWebGPUDelta
        if (!D?.forEachBf16Row) throw new Error('The delta module must be loaded before Engram rows are trained.')
        // New rows get their slots in the order they were first seen, as in the desktop.
        await D.forEachBf16Row(kernels.device, table.buffer, freshRows, engDim, (id, bits) => {
          engram.baseAt(engram.add(id)).set(bits)
        })
      }
      // A new slot starts with m and v at zero, like a row that has no state yet.
      const mArr = new Float32Array(rowIds.length * engDim)
      const vArr = new Float32Array(rowIds.length * engDim)
      for (let r = 0; r < rowIds.length; r++) {
        const s = engram.slot(rowIds[r])
        mArr.set(engram.mAt(s), r * engDim)
        vArr.set(engram.vAt(s), r * engDim)
      }
      const idTensor = kernels.u32Tensor(rowIds)
      const gradTensor = kernels.tensor(gradsArr, [rowIds.length, engDim])
      const mTensor = kernels.tensor(mArr, [rowIds.length, engDim])
      const vTensor = kernels.tensor(vArr, [rowIds.length, engDim])
      await kernels.adamwBf16Sparse(table, idTensor, gradTensor, mTensor, vTensor, rowIds.length, engDim,
        desktop ? { ...hyper, beta2: 0.999, weightDecay: 0 } : hyper)
      const newM = await mTensor.read()
      const newV = await vTensor.read()
      for (let r = 0; r < rowIds.length; r++) {
        const s = engram.slot(rowIds[r])
        engram.mAt(s).set(newM.subarray(r * engDim, (r + 1) * engDim))
        engram.vAt(s).set(newV.subarray(r * engDim, (r + 1) * engDim))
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
    return { step: stepCount, norm }
  }

  function destroy() {
    for (const st of denseState.values()) {
      if (st.pooled) continue
      try { st.m?.destroy?.() } catch {}
      try { st.v?.destroy?.() } catch {}
    }
    for (const buf of densePools) { try { buf.destroy() } catch {} }
    densePools.length = 0
    denseLayout = null
    denseState.clear()
    engram.clear()
  }

  // The delta needs only the starting rows and the trained table, so the trainer lets the Engram
  // moments go before it builds the delta. On a long task they take about 2.8 GB.
  function dropEngramMoments() {
    engram.dropMoments()
  }

  return {
    step,
    destroy,
    dropEngramMoments,
    get stepCount() { return stepCount },
    denseState,
    engramState: engram,
    baseEngramRows: engram,
  }
}

window.CrowdGPTWebGPUOptimizer = { createOptimizer }
}
