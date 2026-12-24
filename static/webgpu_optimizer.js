/* AdamW for the browser trainer:
   - Small control tensors (numel <= 6144, matching SPK3's 124 protected v1.7 control
     tensors: norms, loop FiLM/embeddings/alphas, v_res_alpha, DeltaNet alpha/beta
     biases, engram.gate) keep true fp32 master weights, fp32 gradients and fp32
     AdamW moments (~2.4 MB VRAM total), synced back to bf16 after each step.
   - Large weight matrices keep packed bf16 weights & moments with deterministic,
     cohort-seed-keyed stochastic rounding so small updates at lr=4e-4 never freeze
     against bf16 ULP while staying bit-identical across peers in the same cohort.
   - Sparse Engram rows keep fp32 moments and stochastic-rounded bf16 weights. */
{
const CONTROL_MAX_ELEMS = 6144

function hashNameSeed(baseSeed, name, step) {
  let h = (2166136261 ^ (baseSeed >>> 0)) >>> 0
  for (let i = 0; i < name.length; i++) {
    h ^= name.charCodeAt(i)
    h = Math.imul(h, 16777619) >>> 0
  }
  h ^= Math.imul((step >>> 0) + 1, 0x9E3779B9) >>> 0
  h ^= h >>> 16
  h = Math.imul(h, 0x7feb352d) >>> 0
  h ^= h >>> 15
  h = Math.imul(h, 0x846ca68b) >>> 0
  return (h ^ (h >>> 16)) >>> 0
}

async function createOptimizer(kernels, weights, opts = {}) {
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const denseState = new Map()
  const controlMasters = new Map()
  if (!modelStore._fp32Masters) modelStore._fp32Masters = controlMasters
  const densePools = []
  let denseLayout = null
  const MOMENT_ALIGN = 256
  const engramState = new Map()
  const baseEngramRows = new Map()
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
      if (grad.length <= CONTROL_MAX_ELEMS) continue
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
      if (entries[k]._f32) {
        await kernels.sumSquaresF32(entries[k], entries[k].length, out, k * groups, groups)
      } else {
        await kernels.sumSquaresBf16(entries[k], entries[k].length, out, k * groups, groups)
      }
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
    const srBaseSeed = Number(stepOpts.seed ?? opts.seed ?? 0) >>> 0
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
      const isControl = weight.length <= CONTROL_MAX_ELEMS
      let st = denseState.get(name)
      if (!st) {
        if (isControl) {
          const wF32 = await kernels.unpackBf16(weight, weight.length)
          wF32.shape = [...weight.shape]
          wF32._owner = 'optimizer'
          st = { wF32, m: kernels.empty(grad.shape), v: kernels.empty(grad.shape), f32: true }
          controlMasters.set(name, wF32)
        } else {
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
        }
        denseState.set(name, st)
      }
      if (st.f32) {
        const gradF32 = grad._f32 ? grad : await kernels.unpackBf16(grad, grad.length)
        await kernels.adamw(st.wF32, gradF32, st.m, st.v, desktop
          ? { ...hyper, weightDecay: decays(name) ? 0.01 : 0, gradScale }
          : { ...hyper, gradScale })
        if (gradF32 !== grad) gradF32.destroy()
        await kernels.packF32IntoBf16(st.wF32, weight)
      } else {
        const srOpts = { stochasticRounding: true, srSeed: hashNameSeed(srBaseSeed, name, stepCount) }
        await kernels.adamwBf16(weight, grad, st.m, st.v, desktop
          ? { ...hyper, weightDecay: decays(name) ? 0.01 : 0, gradScale, ...srOpts }
          : { ...hyper, ...srOpts })
      }
      gradIndex += 1
      if (stepOpts.yield && (gradIndex & 15) === 0) {
        await kernels.device.queue.onSubmittedWorkDone()
        await stepOpts.yield()
      }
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
      if (rowScale !== 1) for (let k = 0; k < gradsArr.length; k++) gradsArr[k] *= rowScale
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
      const engSr = { stochasticRounding: true, srSeed: hashNameSeed(srBaseSeed, 'engram.table', stepCount) }
      await kernels.adamwBf16Sparse(table, idTensor, gradTensor, mTensor, vTensor, rowIds.length, engDim,
        desktop ? { ...hyper, beta2: 0.999, weightDecay: 0, ...engSr } : { ...hyper, ...engSr })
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
    return { step: stepCount, norm }
  }

  function destroy() {
    for (const st of denseState.values()) {
      if (st.f32) { try { st.wF32?.destroy?.() } catch {} }
      if (st.pooled) continue
      try { st.m?.destroy?.() } catch {}
      try { st.v?.destroy?.() } catch {}
    }
    for (const buf of densePools) { try { buf.destroy() } catch {} }
    densePools.length = 0
    denseLayout = null
    denseState.clear()
    controlMasters.clear()
    if (modelStore._fp32Masters === controlMasters) delete modelStore._fp32Masters
    engramState.clear()
    baseEngramRows.clear()
  }

  return {
    step,
    destroy,
    get stepCount() { return stepCount },
    denseState,
    controlMasters,
    engramState,
    baseEngramRows,
  }
}

window.CrowdGPTWebGPUOptimizer = { createOptimizer }
}
