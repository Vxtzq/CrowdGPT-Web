/* WebGPU backend for the browser trainer.
   Always fp32: no optional shader-f16 feature is requested, and no bf16 type exists in WGSL. */
{
const tr = (key, vars) => window.CrowdGPTI18N ? window.CrowdGPTI18N.t(key, vars)
  : String(key).replace(/\{(\w+)\}/g, (_, k) => vars && vars[k] !== undefined ? vars[k] : `{${k}}`)
function gpuErrorKind(err) {
  if (typeof GPUOutOfMemoryError === 'function' && err instanceof GPUOutOfMemoryError) return 'out-of-memory'
  if (typeof GPUValidationError === 'function' && err instanceof GPUValidationError) return 'validation'
  return 'internal'
}
// The error a step throws once the device reported one. It says what to do, and keeps the
// browser's own text for anything that is not out of memory.
function gpuErrorException(rec) {
  const text = rec.kind === 'out-of-memory'
    ? tr('The GPU ran out of memory. Lower the VRAM budget or close other apps that use the GPU, then start again.')
    : tr('WebGPU reported an error ({message}).', { message: rec.message })
  const e = new Error(text)
  e.gpuError = rec
  return e
}
const WebGpuBackend = {
  async init(opts = {}) {
    if (!('gpu' in navigator)) throw new Error('WebGPU is not available in this browser.')
    let adapter = await navigator.gpu.requestAdapter({ powerPreference: opts.powerPreference || 'high-performance' })
    if (!adapter) adapter = await navigator.gpu.requestAdapter()
    if (!adapter) throw new Error('No WebGPU adapter found. On Linux Chrome, retry with --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan.')
    let info = {}
    try {
      info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : {}) || {}
    } catch {}
    const requiredLimits = {}
    for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize']) {
      const v = Number(adapter.limits?.[key] || 0)
      if (v > 0) requiredLimits[key] = v
    }
    const device = await adapter.requestDevice(Object.keys(requiredLimits).length ? { requiredLimits } : {})
    const name = [info.description, info.device, info.vendor, info.architecture].filter(Boolean).join(' ').trim() || 'WebGPU adapter'
    const software = /swiftshader|llvmpipe|software/i.test(name) || /swiftshader/i.test(String(info.architecture || ''))
    let vramTotal = opts.vramGb || 12
    try {
      const saved = Number(localStorage.getItem('crowdgpt_vram_gb') || 0)
      if (saved > 0) vramTotal = saved
      else if (!opts.vramGb) {
        const param = Number(new URLSearchParams(location.search).get('vram_gb') || 0)
        if (param > 0) vramTotal = param
      }
    } catch {}
    try {
      device.lost.then(info => {
        const message = info?.message || info?.reason || 'unknown reason'
        console.error('WebGPU device lost:', info)
        window.dispatchEvent(new CustomEvent('crowdgpt-gpu-lost', { detail: { message } }))
      })
    } catch {}
    // Out-of-memory and validation errors do not throw in WebGPU. The buffer or command is just
    // invalid and the error comes here later. Keep the first one until a new run clears it, so
    // the trainer can stop instead of training on buffers that do not exist.
    const gpuErrors = { first: null }
    const onGpuError = ev => {
      if (gpuErrors.first) return
      const err = ev?.error
      const raw = String(err?.message || '').replace(/\s+/g, ' ').trim()
      gpuErrors.first = { kind: gpuErrorKind(err), message: (raw || 'unknown error').slice(0, 300) }
      console.error('WebGPU error:', err)
    }
    try {
      if (typeof device.addEventListener === 'function') device.addEventListener('uncapturederror', onGpuError)
      else device.onuncapturederror = onGpuError
    } catch {}
    const checkGpuError = () => { if (gpuErrors.first) throw gpuErrorException(gpuErrors.first) }
    const limits = adapter.limits
    const vram = { allocated: 0, peak: 0, buffers: 0 }
    const rawCreateBuffer = device.createBuffer.bind(device)
    device.createBuffer = (desc = {}) => {
      const size = Math.max(4, Number(desc?.size) || 0)
      const buffer = rawCreateBuffer(desc)
      vram.allocated += size
      vram.buffers += 1
      if (vram.allocated > vram.peak) vram.peak = vram.allocated
      let released = false
      const rawDestroy = buffer.destroy.bind(buffer)
      try {
        Object.defineProperty(buffer, 'destroy', {
          configurable: true,
          value() {
            if (!released) {
              released = true
              vram.allocated = Math.max(0, vram.allocated - size)
              vram.buffers = Math.max(0, vram.buffers - 1)
            }
            rawDestroy()
          },
        })
      } catch {}
      return buffer
    }
    return {
      kind: 'webgpu',
      backend: 'WEBGPU',
      precision: 'fp32',
      name,
      software,
      info,
      adapter,
      device,
      features: new Set(adapter.features || []),
      shaderF16: adapter.features ? adapter.features.has('shader-f16') : false,
      limits: {
        maxBufferSize: Number(device.limits?.maxBufferSize || limits?.maxBufferSize || 0),
        maxStorageBufferBindingSize: Number(device.limits?.maxStorageBufferBindingSize || limits?.maxStorageBufferBindingSize || 0),
        maxComputeWorkgroupStorageSize: Number(device.limits?.maxComputeWorkgroupStorageSize || limits?.maxComputeWorkgroupStorageSize || 0),
      },
      vramTotal,
      vramStats: vram,
      get vramUsedGb() { return vram.allocated / 1073741824 },
      get vramPeakGb() { return vram.peak / 1073741824 },
      // { kind, message } of the first GPU error since clearGpuError(), or null.
      get gpuError() { return gpuErrors.first },
      clearGpuError() { gpuErrors.first = null },
      checkGpuError,
      // Waits for the queued work and its errors, then checks. Use it before trusting what the
      // GPU did, for example before a delta is built from the weights.
      async settleGpuError() {
        try { await device.queue.onSubmittedWorkDone() } catch {}
        // The error events of that work get a turn to come in before the check.
        await new Promise(resolve => setTimeout(resolve, 0))
        checkGpuError()
      },
      createBuffer(bytesOrView, usage) {
        const view = bytesOrView instanceof ArrayBuffer ? new Uint8Array(bytesOrView) : bytesOrView
        const size = Math.ceil(Math.max(4, view.byteLength) / 4) * 4
        const buffer = device.createBuffer({ size, usage: usage || (GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) })
        device.queue.writeBuffer(buffer, 0, view)
        return buffer
      },
    }
  },
}
window.CrowdGPTWebGPU = WebGpuBackend
}
