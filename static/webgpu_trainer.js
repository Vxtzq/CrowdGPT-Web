/* Real WebGPU training loop for the browser trainer. */
{
const DEFAULT_LR = 1e-4
const DEFAULT_STEPS = 20

// Text for the page in the chosen language (i18n.js), or the English key without it.
const tr = (key, vars) => window.CrowdGPTI18N
  ? window.CrowdGPTI18N.t(key, vars)
  : String(key).replace(/\{(\w+)\}/g, (_, k) => (vars && vars[k] !== undefined ? vars[k] : `{${k}}`))
// A number written the way the page language does it.
const fmtNum = (n, digits = 0) => {
  const v = Number(n) || 0
  try { return v.toLocaleString(document.documentElement.lang || 'en', { minimumFractionDigits: digits, maximumFractionDigits: digits }) }
  catch { return v.toFixed(digits) }
}

function concatBatch(rows, tokens, seq) {
  const out = new Uint32Array(tokens * seq)
  for (let b = 0; b < rows.length; b++) out.set(rows[b], b * seq)
  return out
}

function createTrainer({ gpu, weights, dataset, meta, client, opts = {} }) {
  const kernels = gpu.kernels
  const config = window.CrowdGPTWebGPUModel.configFromMeta(meta)
  const cc = meta?.crossCheck || {}
  const maxBatch = config.v17 || window.CrowdGPTWebGPUModel.isV17Config(config) ? 1 : 2
  const batchSize = Math.max(1, Math.min(maxBatch, Number(cc.targetBatchSize || dataset?.bs || maxBatch)))
  const totalSteps = Math.max(1, Number(opts.steps || cc.targetLocalSteps || DEFAULT_STEPS))
  const lr = Number(opts.lr || cc.targetLr || DEFAULT_LR)
  // Crowd-v1.7 trains the way the desktop client does, so its delta can be compared with a
  // desktop member's: targetBatchSize rows per micro-step (one row per pass, gradients summed),
  // targetAccumSteps micro-steps per optimizer step, linear warmup over targetWarmupSteps, and
  // the dense gradients clipped to 1.0 before the step (training/guard.py).
  const desktop = Boolean(config.v17 || window.CrowdGPTWebGPUModel.isV17Config(config))
  const rowsPerStep = desktop ? Math.max(1, Number(cc.targetBatchSize || dataset?.spec?.bs || dataset?.bs || 1)) : batchSize
  const accumSteps = desktop ? Math.max(1, Number(cc.targetAccumSteps || 1)) : 1
  const warmupSteps = desktop ? Math.max(0, Number(cc.targetWarmupSteps || 0)) : 0
  const NONFINITE_LIMIT = 3
  const seqLen = Math.max(1, Number(dataset?.tps ? dataset.tps - 1 : (dataset?.spec?.tps ? dataset.spec.tps - 1 : 64)))
  const maxBuf = Number(gpu.device?.limits?.maxBufferSize || 0)
  const maxBind = Number(gpu.device?.limits?.maxStorageBufferBindingSize || 0)
  const limitBytes = Math.min(maxBuf || Infinity, maxBind || Infinity)
  const deviceCapMb = Number.isFinite(limitBytes) ? Math.max(64, Math.floor(limitBytes * 0.9 / 1048576)) : 1024
  const getVramBudgetGb = () => {
    if (typeof opts.getVramBudgetGb === 'function') return Number(opts.getVramBudgetGb()) || 8
    return Number(opts.vramBudgetGb || 8)
  }
  const getChunkBytes = () => {
    const budget = Math.min(Number(gpu.vramTotal || 12), getVramBudgetGb())
    const chunkMb = Math.min(1024, deviceCapMb, Math.max(64, Math.round((budget - 7.67) * 240)))
    return Number(opts.chunkBytes || chunkMb * 1024 * 1024)
  }
  const state = {
    running: false,
    paused: false,
    busy: false,
    step: 0,
    totalSteps,
    elapsed: 0,
    startedAt: 0,
    lossSum: 0,
    lossSq: 0,
    lossCount: 0,
    lastLoss: null,
    tokensProcessed: 0,
    uploaded: false,
    applied: 0,
    skipped: 0,
    windowMicro: 0,
    // A trainer runs one task. After the upload, a failure or Reset, it is spent, and the page
    // asks the coordinator for a new task (with freshly loaded weights) on the next Start.
    spent: false,
    uploading: false,
  }
  let acc = null
  const dropAcc = () => {
    if (acc) for (const g of Object.values(acc.grads)) { try { g.destroy() } catch {} }
    acc = null
    state.windowMicro = 0
  }
  // With embShared below 1 the desktop takes (1 - embShared) of each optimizer step's change of
  // the embedding row mean off every row (training/guard.py). The trainer keeps that offset as one
  // vector that the forward adds to the rows it looks up. The delta takes the same share of the
  // mean off at the end, so only the training in between changes.
  const embBeta = desktop && window.CrowdGPTWebGPUDelta?.embSharedBeta ? window.CrowdGPTWebGPUDelta.embSharedBeta(meta) : 1
  let embBase = null
  const pendingShifts = []
  const embStore = () => (weights && (weights.model || weights)) || null
  const embMean = () => kernels.columnMeanBf16(embStore().viewModel('embed_tokens.weight'), config.vocabSize, config.dim)
  const setEmbShift = (vec) => {
    const store = embStore()
    if (!store) return
    const old = store._embShift
    if (vec) store._embShift = vec
    else delete store._embShift
    if (!old) return
    if (!vec && state.busy) pendingShifts.push(old)
    else { try { old.destroy() } catch {} }
  }
  const updateEmbShift = async () => {
    if (!embBase) return
    const mean = await embMean()
    const shift = new Float32Array(config.dim)
    for (let c = 0; c < shift.length; c++) shift[c] = -(1 - embBeta) * (mean[c] - embBase[c])
    setEmbShift(kernels.tensor(shift, [config.dim]))
  }
  let optimizer = null
  let tokenizer = null
  let ticker = 0
  let stepStartedAt = 0
  let generation = 0
  const disposeOptimizer = async (opt, report = false) => {
    if (!opt || typeof opt.destroy !== 'function') return
    const before = Number(gpu.vramUsedGb || 0)
    const queue = kernels?.device?.queue
    if (queue && typeof queue.onSubmittedWorkDone === 'function') {
      try { await queue.onSubmittedWorkDone() } catch {}
    }
    try { opt.destroy() } catch {}
    if (!report) return
    const used = Number(gpu.vramUsedGb || 0)
    const freed = Math.max(0, before - used)
    const message = freed >= 0.005
      ? (window.CrowdGPTI18N
          ? window.CrowdGPTI18N.t('Reset freed {gb} GB of VRAM.', { gb: freed.toFixed(2) })
          : `Reset freed ${freed.toFixed(2)} GB of VRAM.`)
      : (window.CrowdGPTI18N
          ? window.CrowdGPTI18N.t('Reset done; optimizer buffers were already free.')
          : 'Reset done; optimizer buffers were already free.')
    window.CrowdGPTBrowserTrainer?.update({ vram: used, log: message })
  }
  const yieldUi = () => {
    if (document.visibilityState !== 'visible') return Promise.resolve()
    return new Promise(resolve => setTimeout(resolve, 0))
  }
  // The device reports out-of-memory and validation errors as events (webgpu_backend.js), and
  // the work that hit one is dropped. So a step with an error must not count, and no delta may
  // be built from it. Reading the flag costs nothing, so it is checked a few times per step.
  const checkGpu = () => { if (typeof gpu.checkGpuError === 'function') gpu.checkGpuError() }
  const dropCache = cache => {
    try { (desktop ? window.CrowdGPTWebGPUV17?.destroyCache : window.CrowdGPTWebGPUForward?.destroyCache)?.(cache) } catch {}
  }

  const snapshot = (extra = {}) => ({
    status: state.running ? (state.paused ? 'paused' : 'running') : 'idle',
    step: state.step,
    totalSteps: state.totalSteps,
    elapsed: state.elapsed,
    tps: extra.tps ?? 0,
    loss: extra.loss ?? null,
    vram: extra.vram ?? Number(gpu.vramUsedGb || 0),
    vramPeak: Number(gpu.vramPeakGb || 0),
    vramTotal: gpu.vramTotal || 12,
    temp: null,
    precision: 'fp32',
    adapter: gpu.name,
    ...extra,
  })

  async function ensureOptimizer() {
    if (!optimizer) {
      optimizer = await window.CrowdGPTWebGPUOptimizer.createOptimizer(kernels, weights, {
        lr, beta1: 0.9, beta2: 0.95, eps: 1e-8, weightDecay: 0.01,
      })
    }
    return optimizer
  }

  async function stepOnce() {
    if (!dataset || typeof dataset.getBatch !== 'function') throw new Error('No dataset loaded for training.')
    const myGeneration = generation
    // Only a live step fails on a GPU error. A step that Reset cancelled can hit errors on
    // buffers that were freed under it, and it just ends.
    const gpuCheck = () => { if (myGeneration === generation) checkGpu() }
    gpuCheck()
    const batch = dataset.getBatch(state.step, rowsPerStep)
    const rows = batch?.input || []
    if (!rows.length) throw new Error('Dataset returned an empty batch.')
    const passes = desktop ? rows.length : 1
    const currentBatch = desktop ? 1 : rows.length
    const currentSeq = Number(rows[0].length || seqLen)
    const tokens = rows.length * currentSeq
    const promptIds = concatBatch(rows.slice(-1), 1, currentSeq).slice(-16)
    const prompt = tokenizer ? tokenizer.decodeIds(promptIds).slice(-120) : ''
    const opt = await ensureOptimizer()
    const t0 = performance.now()
    stepStartedAt = t0
    if (state.step === 0) {
      const started = window.CrowdGPTI18N
        ? window.CrowdGPTI18N.t('Training step {n} started ({tokens} tokens).', { n: 1, tokens })
        : `Training step 1 started (${tokens} tokens).`
      window.CrowdGPTBrowserTrainer?.update({ log: started })
    }
    const phaseLog = (key) => {
      if (state.step !== 0) return
      const text = window.CrowdGPTI18N ? window.CrowdGPTI18N.t(key) : key
      window.CrowdGPTBrowserTrainer?.update({ log: text })
    }
    const vramBudgetGb = getVramBudgetGb()
    const chunkBytes = getChunkBytes()
    const logitsBudgetBytes = Math.max(0, (vramBudgetGb - 6.4) * 1073741824)
    const cacheLogits = opts.logitsCache != null ? Boolean(opts.logitsCache) : vramBudgetGb > 6
    let f = null
    let lossTotal = 0
    for (let r = 0; r < passes; r++) {
      const passRows = desktop ? [rows[r]] : rows
      const passTargets = desktop ? [batch.target[r]] : (batch.target || [])
      const inputIds = concatBatch(passRows, currentBatch, currentSeq)
      const targets = concatBatch(passTargets, currentBatch, currentSeq)
      f = await window.CrowdGPTWebGPUForward.forward(kernels, weights, {
        config, batch: currentBatch, seq: currentSeq, inputIds, targets,
        returnCache: true, yield: yieldUi,
        capturePredictions: r === passes - 1, chunkBytes,
        cacheLogits, logitsBudgetBytes,
      })
      if (myGeneration !== generation) {
        try { (desktop ? window.CrowdGPTWebGPUV17?.destroyCache : window.CrowdGPTWebGPUForward?.destroyCache)?.(f.cache) } catch {}
        return { cancelled: true }
      }
      // Free the activations of a pass that hit an error before the step stops.
      if (gpu.gpuError && myGeneration === generation) {
        dropCache(f.cache)
        checkGpu()
      }
      if (r === 0) phaseLog('Forward pass done; starting backward.')
      if (desktop && !acc) acc = { grads: {}, wteRows: new Map(), engramRows: new Map() }
      const b = await window.CrowdGPTWebGPUForward.backward(kernels, weights, f.cache, {
        config, yield: yieldUi, chunkBytes,
        ...(desktop ? { grads: acc.grads, wteRows: acc.wteRows, engramRows: acc.engramRows } : {}),
      })
      gpuCheck()
      lossTotal += f.loss
      if (!desktop) {
        phaseLog('Backward pass done; updating weights.')
        await opt.step(b.grads, b.wteRows, b.engramRows, { config, lr, yield: yieldUi })
      }
      if (myGeneration !== generation) return { cancelled: true }
    }
    if (desktop) {
      state.windowMicro += 1
      if (state.windowMicro >= accumSteps || state.step + 1 >= state.totalSteps) {
        phaseLog('Backward pass done; updating weights.')
        const lrScale = warmupSteps > 0 ? Math.min(1, (state.applied + 1) / warmupSteps) : 1
        if (embBeta < 1 && !embBase) embBase = await embMean()
        const res = await opt.step(acc.grads, acc.wteRows, acc.engramRows, {
          config, lr, yield: yieldUi, desktop: true, clipNorm: 1, lrScale,
          gradScale: 1 / (rows.length * state.windowMicro),
        })
        acc = null
        state.windowMicro = 0
        if (myGeneration !== generation) return { cancelled: true }
        if (res.skipped) {
          state.skipped += 1
          window.CrowdGPTBrowserTrainer?.update({ log: tr('Non-finite gradients at step {n}, optimizer step skipped ({skipped}/{limit}).', { n: state.step + 1, skipped: state.skipped, limit: NONFINITE_LIMIT }) })
          if (state.skipped >= NONFINITE_LIMIT) throw new Error('Too many non-finite gradient steps.')
        } else {
          state.applied += 1
          if (embBeta < 1) await updateEmbShift()
        }
      }
    }
    gpuCheck()
    const dt = Math.max(1e-3, (performance.now() - t0) / 1000)
    state.step += 1
    state.elapsed += dt
    stepStartedAt = 0
    state.tokensProcessed += tokens
    const loss = lossTotal / passes
    // Like the desktop, a step whose loss is NaN or Inf stays out of what the delta reports.
    if (Number.isFinite(loss)) {
      state.lossSum += loss
      state.lossSq += loss * loss
      state.lossCount += 1
      state.lastLoss = loss
    }
    const point = { step: state.step, loss }
    const tps = tokens / dt
    if (client) {
      const prev = Number(client.tokensPerSec) || tps
      client.tokensPerSec = prev * 0.7 + tps * 0.3
      try { localStorage.setItem('crowdgpt_webgpu_tps', String(Math.round(client.tokensPerSec))) } catch {}
    }
    const predictions = (f.predictions || []).map(t => ({
      word: tokenizer ? tokenizer.tokenText(t.id) : `#${t.id}`,
      p: Number((t.probability * 100).toFixed(1)),
    }))
    window.CrowdGPTBrowserTrainer?.update({
      status: state.running ? (state.paused ? 'paused' : 'running') : 'idle',
      step: state.step,
      totalSteps: state.totalSteps,
      elapsed: state.elapsed,
      tps,
      loss,
      tokens: state.tokensProcessed,
      predictions,
      prompt,
      vram: Number(gpu.vramUsedGb || 0),
      vramPeak: Number(gpu.vramPeakGb || 0),
      vramTotal: gpu.vramTotal || 12,
      precision: 'fp32',
      adapter: gpu.name,
      points: Array.isArray(window.CrowdGPTBrowserTrainer?.state?.points)
        ? [...window.CrowdGPTBrowserTrainer.state.points, point]
        : [point],
    })
    return { loss, tps, tokens }
  }

  async function uploadDelta() {
    if (state.uploaded) return 'sent'
    if (!optimizer || !client || !window.CrowdGPTWebGPUDelta) return 'failed'
    const D = window.CrowdGPTWebGPUDelta
    const count = state.lossCount
    const mean = count ? state.lossSum / count : NaN
    const variance = count ? Math.max(0, state.lossSq / count - mean * mean) : 0
    const ui = () => window.CrowdGPTBrowserTrainer
    ui()?.showProgress?.({
      kicker: tr('Finishing task'),
      title: tr('Building sparse delta'),
      detail: tr('Packing your training progress for the coordinator...'),
      pct: 0,
    })
    ui()?.update?.({ log: tr('Building sparse delta…') })
    try {
      // An error from the last steps can still be on its way. Wait for it, so that no delta is
      // built from weights the GPU did not really update.
      if (typeof gpu.settleGpuError === 'function') await gpu.settleGpuError()
      // The delta needs only the Engram rows as they started and the trained table, and on a
      // long task the Engram moments hold about 2.8 GB, so they go first.
      optimizer.dropEngramMoments?.()
      const file = await D.buildDeltaBundle(kernels, weights, optimizer, meta, {
        steps: state.step,
        optimizerSteps: desktop ? state.applied : state.step,
        accum: accumSteps,
        tokens: state.tokensProcessed,
        batchSize: rowsPerStep,
        loss: mean,
        lastLoss: state.lastLoss,
        lossStd: Math.sqrt(variance),
        lossSamples: state.lossCount,
        yield: yieldUi,
        config,
        onProgress(p) {
          if (!p || !p.total) return
          const pct = Math.min(95, Math.round(100 * Number(p.loaded || 0) / Number(p.total)))
          ui()?.updateProgress?.({
            kicker: tr('Finishing task'),
            title: tr('Building sparse delta'),
            detail: tr('{pct}% of the model compared', { pct }),
            pct,
          })
        },
      })
      const mb = fmtNum(file.bytes.length / 1048576, 2)
      ui()?.update({
        log: tr('Uploading sparse delta ({mb} MB, {entries} entries)…', { mb, entries: fmtNum(file.header.baseCount) }),
      })
      ui()?.updateProgress?.({
        kicker: tr('Finishing task'),
        title: tr('Uploading sparse delta'),
        detail: tr('Sending {mb} MB to the coordinator...', { mb }),
        pct: 0,
      })
      checkGpu()
      const resp = await client.submitDelta(file.bytes, file.header, {
        onProgress(p) {
          if (p?.phase === 'retry') {
            ui()?.update({
              log: p.status
                ? tr('Coordinator busy (HTTP {status}), trying again in {s} s.', { status: p.status, s: p.waitS })
                : tr('Coordinator busy (no answer), trying again in {s} s.', { s: p.waitS }),
            })
            return
          }
          if (p?.phase === 'restart') {
            ui()?.update({
              log: tr('The coordinator no longer knows this upload. Starting it again ({n}/{max}).', { n: p.restarts, max: p.maxRestarts }),
            })
            return
          }
          const phase = p?.phase || 'upload'
          const total = Number(p?.total || 0)
          const rawPct = total > 0 ? Math.round(100 * Number(p?.loaded || 0) / total) : 0
          const finalizing = phase === 'finalize'
          const initializing = phase === 'init'
          const chunks = Math.max(1, Number(p?.chunks || 1))
          const index = Math.min(Number(p?.index || 0), chunks)
          ui()?.updateProgress?.({
            kicker: tr('Finishing task'),
            title: finalizing ? tr('Finalizing delta upload') : tr('Uploading sparse delta'),
            detail: initializing
              ? tr('Preparing upload of {mb} MB...', { mb })
              : finalizing
                ? tr('Waiting for the coordinator to finish receiving your contribution...')
                : tr('Sending {mb} MB ({index}/{chunks})...', { mb, index, chunks }),
            pct: finalizing ? 99 : initializing ? 0 : Math.min(98, rawPct),
          })
        },
      })
      state.uploaded = true
      const duplicate = resp && resp.duplicate
      ui()?.update({
        log: duplicate ? tr('Delta not counted again ({reason}).', { reason: resp.reason || 'duplicate' }) : tr('Delta submitted to the coordinator.'),
      })
      ui()?.updateProgress?.({
        kicker: tr('Done'),
        title: tr('Delta sent'),
        detail: tr('Your delta is in. Thanks for training CrowdGPT.'),
        pct: 100,
      })
      setTimeout(() => ui()?.hideProgress?.(), 2200)
      return duplicate ? 'duplicate' : 'sent'
    } catch (e) {
      ui()?.hideProgress?.()
      if (e?.gpuError) window.dispatchEvent(new CustomEvent('crowdgpt-training-failed', { detail: { message: e.message } }))
      const detail = typeof e?.detail === 'string' ? e.detail : (e?.detail ? JSON.stringify(e.detail) : '')
      window.CrowdGPTBrowserTrainer?.update({ log: tr('Delta upload failed. {message}', { message: `${e.message}${detail ? ` ${detail}` : ''}` }) })
      console.error('Delta upload failed:', e)
      return 'failed'
    }
  }

  // Frees the gradient accumulator and the optimizer once no step is in flight. It runs once,
  // and released() hands its promise to the page.
  let freeing = null
  function releaseGpuState(report = false) {
    if (!freeing) freeing = (async () => {
      while (state.busy) await new Promise(resolve => setTimeout(resolve, 25))
      dropAcc()
      embBase = null
      setEmbShift(null)
      const opt = optimizer
      optimizer = null
      if (opt) await disposeOptimizer(opt, report)
      else if (report) {
        const message = window.CrowdGPTI18N
          ? window.CrowdGPTI18N.t('Reset done; optimizer buffers were already free.')
          : 'Reset done; optimizer buffers were already free.'
        window.CrowdGPTBrowserTrainer?.update({ log: message })
      }
    })()
    return freeing
  }

  // Ends this trainer's task without an upload (Reset, a closed task, a lost device).
  async function retire(status, message) {
    if (state.spent) return
    generation += 1
    state.running = false
    state.paused = false
    state.spent = true
    window.CrowdGPTBrowserTrainer?.hideProgress?.()
    client?.stopHeartbeat?.()
    if (ticker) { clearInterval(ticker); ticker = 0 }
    stepStartedAt = 0
    if (status === 'idle') {
      window.CrowdGPTBrowserTrainer?.update({
        status: 'idle',
        step: 0,
        totalSteps: state.totalSteps,
        elapsed: 0,
        tps: 0,
        loss: null,
        predictions: [],
        prompt: '',
        points: [],
        vram: Number(gpu.vramUsedGb || 0),
        vramPeak: Number(gpu.vramPeakGb || 0),
      })
    } else {
      window.CrowdGPTBrowserTrainer?.update({ status, tps: 0, ...(message ? { log: message } : {}) })
    }
    await releaseGpuState(status === 'idle')
  }

  async function loop() {
    if (state.busy) return
    state.busy = true
    const myGeneration = generation
    let completed = false
    let failed = null
    try {
      while (state.running && !state.paused && state.step < state.totalSteps) {
        const r = await stepOnce()
        if (r?.cancelled) break
        if (state.running && !state.paused && state.step < state.totalSteps && document.visibilityState === 'visible') {
          await new Promise(resolve => setTimeout(resolve, 0))
        }
      }
      if (state.running && !state.paused && state.step >= state.totalSteps) completed = true
    } catch (e) {
      // A step cancelled by Reset can throw on buffers freed under it, which is not a failure.
      if (myGeneration === generation) failed = e
    } finally {
      state.busy = false
      while (pendingShifts.length) { try { pendingShifts.shift().destroy() } catch {} }
    }
    if (failed) {
      state.running = false
      state.spent = true
      client?.stopHeartbeat?.()
      if (ticker) { clearInterval(ticker); ticker = 0 }
      window.CrowdGPTBrowserTrainer?.update({ status: 'failed', tps: 0, log: tr('Training failed: {message}', { message: failed.message }) })
      window.dispatchEvent(new CustomEvent('crowdgpt-training-failed', { detail: { message: failed.message || String(failed) } }))
      console.error('WebGPU training failed:', failed)
      await releaseGpuState()
      return
    }
    if (completed) {
      state.running = false
      state.uploading = true
      if (ticker) { clearInterval(ticker); ticker = 0 }
      window.CrowdGPTBrowserTrainer?.update({
        status: 'uploading',
        step: state.step,
        totalSteps: state.totalSteps,
        elapsed: state.elapsed,
        tps: 0,
        log: tr('WebGPU training task complete.'),
      })
      const result = await uploadDelta()
      client?.stopHeartbeat?.()
      state.uploading = false
      state.spent = true
      window.CrowdGPTBrowserTrainer?.update({ status: result === 'failed' ? 'failed' : 'done' })
      await releaseGpuState()
    }
  }

  return {
    name: 'WebGPU trainer',
    precision: 'fp32',
    get spent() { return state.spent },
    get uploading() { return state.uploading },
    // Resolves once a spent trainer has freed its optimizer and gradients. Its last step can
    // still be running when Reset ends it, so the page waits for this before the next task.
    released() { return freeing || Promise.resolve() },
    async start() {
      if (state.running || state.spent) return
      while (state.busy) await new Promise(resolve => setTimeout(resolve, 50))
      if (state.running || state.spent) return
      state.running = true
      state.paused = false
      // A new run starts with a clean GPU error state. No older step is running at this point,
      // and the page checked the weight load already.
      gpu.clearGpuError?.()
      if (!state.startedAt) state.startedAt = performance.now()
      state.elapsed = 0
      window.CrowdGPTBrowserTrainer?.update({
        status: 'running',
        step: state.step,
        totalSteps: state.totalSteps,
        elapsed: state.elapsed,
        tps: 0,
        loss: null,
        predictions: [],
        prompt: '',
        points: [],
        vram: Number(gpu.vramUsedGb || 0),
      vramPeak: Number(gpu.vramPeakGb || 0),
        vramTotal: gpu.vramTotal || 12,
        precision: 'fp32',
        adapter: gpu.name,
        log: tr('WebGPU training started.'),
      })
      if (!tokenizer && window.CrowdGPTWebGPUTokenizer) {
        const isV17 = config.v17 || window.CrowdGPTWebGPUModel.isV17Config(config)
        const tokUrl = isV17 ? window.CrowdGPTWebGPUTokenizer.TOKENIZER_URL_V17 : window.CrowdGPTWebGPUTokenizer.TOKENIZER_URL
        window.CrowdGPTWebGPUTokenizer.load(tokUrl)
          .then(tok => { tokenizer = tok })
          .catch(e => console.warn('Tokenizer unavailable:', e))
      }
      if (ticker) clearInterval(ticker)
      ticker = setInterval(() => {
        if (!state.running || state.paused || !stepStartedAt) return
        const live = state.elapsed + (performance.now() - stepStartedAt) / 1000
        window.CrowdGPTBrowserTrainer?.update({
          status: 'running',
          step: state.step,
          totalSteps: state.totalSteps,
          elapsed: live,
          vram: Number(gpu.vramUsedGb || 0),
      vramPeak: Number(gpu.vramPeakGb || 0),
        })
      }, 500)
      await loop()
    },
    pause() {
      if (!state.running) return
      state.paused = true
      window.CrowdGPTBrowserTrainer?.update({
        status: 'paused',
        step: state.step,
        totalSteps: state.totalSteps,
        elapsed: state.elapsed,
        log: tr('WebGPU training paused.'),
      })
    },
    resume() {
      if (!state.running || !state.paused) return
      state.paused = false
      window.CrowdGPTBrowserTrainer?.update({
        status: 'running',
        step: state.step,
        totalSteps: state.totalSteps,
        elapsed: state.elapsed,
        log: tr('WebGPU training resumed.'),
      })
      return loop()
    },
    // Reset ends the task. The page then hands it back to the coordinator.
    async reset() {
      if (state.uploading) return
      await retire('idle')
    },
    // The coordinator closed the task or the device is gone. Stop without an upload.
    async abandon(message) {
      if (state.uploading) return
      await retire('failed', message)
    },
  }
}

window.CrowdGPTWebGPUTrainer = { createTrainer }
}
