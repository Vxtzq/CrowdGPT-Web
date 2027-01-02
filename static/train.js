/* Browser trainer preview. A future WebGPU or Rust backend can drive this page with
   window.CrowdGPTBrowserTrainer.attachBackend(backend) and update(snapshot). */
{
const $ = (s, r = document) => r.querySelector(s)
const t = (key, vars) => {
  const translated = window.CrowdGPTI18N?.t(key, vars)
  if (translated !== undefined) return translated
  return String(key).replace(/\{(\w+)\}/g, (_, k) => vars && vars[k] !== undefined ? vars[k] : `{${k}}`)
}
const NS = 'http://www.w3.org/2000/svg'
const TOTAL_STEPS = 120
const candidates = []
const state = {
  status: 'idle',
  step: 0,
  // 0 until a task says how many steps it has
  totalSteps: 0,
  elapsed: 0,
  points: [],
  tps: 0,
  loss: null,
  vram: 0,
  vramPeak: 0,
  vramBudget: 8,
  vramTotal: 12,
  tokens: 0,
  precision: 'fp32',
  predictions: candidates,
  prompt: '',
  adapter: 'Not connected',
  backendName: 'WebGPU',
  timer: 0,
  sim: false,
  seed: 1,
}
let backend = null
let gpu = null
let liveController = null
let latestPrep = null // the controller of the newest startPrepare, running or not
let pendingStart = false
let webgpuFailed = false
let lossNoteState = { key: 'Live curve during training', vars: null }
const DEVICE_STATE_KEYS = { idle: 'Waiting', running: 'Running', paused: 'Paused', uploading: 'Running', done: 'Done', failed: 'Error' }
const TASK_TITLE_KEYS = {
  idle: 'Ready when you are',
  running: 'Training in progress',
  paused: 'Training paused',
  uploading: 'Sending the delta',
  done: 'Task complete',
  failed: 'Training stopped',
}
// The task this tab holds and has not delivered yet. It goes back to the coordinator on Reset,
// on a failure and when the page is closed, so the pool does not wait for a delta that won't come.
let openTask = null
function releaseOpenTask(opts = {}) {
  const task = openTask
  openTask = null
  if (task) Promise.resolve(task.client.releaseTask?.(task.id, opts)).catch(() => {})
}
// A trainer that was let go can still be in its last step and still hold its optimizer and
// gradients. The next task waits for gpuFree, as Start did before, so two trainers never share
// the GPU. Stop a trainer (reset or abandon) before you detach it.
let gpuFree = Promise.resolve()
function detachBackend() {
  const b = backend
  backend = null
  if (b?.released) gpuFree = Promise.all([gpuFree, Promise.resolve(b.released()).catch(() => {})])
}
// The coordinator dropped the task, or this client. Stop working on it. A delta that is being
// built or sent carries on, as the desktop does after its hand-over.
function taskClosed(id, message) {
  if (!openTask || openTask.id !== id) return
  const b = backend
  if (b?.uploading) return
  openTask = null
  if (liveController) { liveController.abort(); liveController = null }
  if (b && !b.spent) {
    // The trainer logs the message as it stops.
    if (b.abandon) b.abandon(message)
    else log(message)
    detachBackend()
  } else {
    log(message)
  }
}
function setLossNote(key, vars = null) {
  lossNoteState = { key, vars }
  const el = $('#loss-note')
  if (el) el.textContent = t(key, vars)
}

function fmtTime(seconds) {
  const s = Math.max(0, Math.floor(seconds))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
// A number written the way the page language does it (80,659 in English is 80.659 in German).
function fmtNum(n, digits = 0) {
  const v = Number(n) || 0
  try { return v.toLocaleString(document.documentElement.lang || 'en', { minimumFractionDigits: digits, maximumFractionDigits: digits }) }
  catch { return v.toFixed(digits) }
}
function clock() {
  return new Date().toTimeString().slice(0, 8)
}
function errorText(e) {
  if (!e) return t('Unknown error')
  if (typeof e === 'string') return e
  return e.detail || e.message || String(e)
}
window.addEventListener('error', ev => {
  if (ev?.message) log(t('Error: {message}', { message: ev.message }))
})
window.addEventListener('unhandledrejection', ev => {
  const e = ev?.reason
  if (e?.name === 'AbortError') return
  log(t('Error: {message}', { message: errorText(e) }))
})
// The crash dialog is only for a GPU that ran out of memory or stopped responding. Any other
// failure is not about the hardware, so it goes to the log and the note under the buttons.
function crashKind(message) {
  const text = String(message || '')
  if (/device (?:was |is |has been )?lost|device removed|device hung/i.test(text)) return 'lost'
  if (/out of memory|out_of_device_memory|outofmemory|not enough memory|createBuffer/i.test(text)) return 'memory'
  // An out-of-memory error event from the device counts too, when the backend keeps one.
  if (gpu?.gpuError?.kind === 'out-of-memory') return 'memory'
  return null
}
const CRASH_TITLES = { memory: 'The GPU ran out of memory.', lost: 'The GPU stopped responding.' }
let crashReturnFocus = null
// While the dialog is open, Tab and screen readers stay out of the page behind it.
function setPageInert(on) {
  for (const sel of ['.tr-top', '#login-view', '#trainer', '.tr-foot-global']) {
    const el = $(sel); if (el) el.inert = on
  }
}
function showGpuCrash(message) {
  const kind = crashKind(message)
  if (kind) showCrashModal(message, kind)
}
function showCrashModal(detail = '', kind = 'lost') {
  const modal = $('#crash-modal')
  if (!modal) return
  const title = $('#crash-title')
  const key = CRASH_TITLES[kind] || CRASH_TITLES.lost
  // data-i18n keeps the title in the chosen language if the language changes while it is open
  if (title) { title.setAttribute('data-i18n', key); title.textContent = t(key) }
  const detailEl = $('#crash-detail')
  if (detailEl) {
    detailEl.textContent = detail ? String(detail) : ''
    detailEl.hidden = !detail
  }
  if (modal.hidden) crashReturnFocus = document.activeElement
  modal.hidden = false
  setPageInert(true)
  $('#crash-close')?.focus()
}
function hideCrashModal() {
  const modal = $('#crash-modal')
  if (!modal || modal.hidden) return
  modal.hidden = true
  setPageInert(false)
  const back = crashReturnFocus
  crashReturnFocus = null
  if (back && typeof back.focus === 'function') back.focus()
}
window.addEventListener('crowdgpt-gpu-lost', ev => {
  const reason = ev?.detail?.message || t('unknown reason')
  log(t('GPU device lost: {reason}', { reason }))
  gpu = null
  const b = backend
  // A spent trainer holds a finished task, which keeps its result.
  const active = Boolean(liveController || (b && !b.spent))
  if (liveController) { liveController.abort(); liveController = null }
  // A delta that is being built or sent carries on. Anything else stops here.
  if (!b?.uploading) {
    if (b && !b.spent) {
      b.abandon?.()
      detachBackend()
    }
    if (active) window.CrowdGPTBrowserTrainer?.update({ status: 'failed' })
  }
  showCrashModal(reason, 'lost')
})
window.addEventListener('pagehide', () => releaseOpenTask({ keepalive: true }))
window.addEventListener('beforeunload', ev => {
  if (!openTask) return
  ev.preventDefault()
  ev.returnValue = ''
})
window.addEventListener('crowdgpt-training-failed', ev => {
  showGpuCrash(ev?.detail?.message || '')
})
// Error lines also go to the note under the buttons. A translated line has no English word like
// "failed" in it, so it is known by how its template starts in the current language.
const ERROR_KEYS = ['Error: {message}', 'GPU device lost: {reason}', 'Task preparation failed: {message}', 'Training failed: {message}', 'WebGPU unavailable: {message}', 'Delta upload failed. {message}']
function isErrorLine(message) {
  const text = String(message)
  if (/unsafe attempt|failed|error|network error|device lost/i.test(text)) return true
  return ERROR_KEYS.some(key => {
    const head = t(key).split('{')[0]
    return head.length > 0 && text.startsWith(head)
  })
}
function log(message) {
  const list = $('#activity')
  const li = document.createElement('li')
  const time = document.createElement('time'); time.textContent = clock()
  const text = document.createElement('span'); text.textContent = message
  li.append(time, text)
  list.prepend(li)
  while (list.children.length > 5) list.lastElementChild.remove()
  if (isErrorLine(message)) {
    const note = $('#control-note')
    if (note) note.textContent = message
  }
}
function setStatus(status) {
  state.status = status
  $('#run-title').textContent = t(TASK_TITLE_KEYS[status] || status)
  const start = $('#btn-start')
  const pause = $('#btn-pause')
  const reset = $('#btn-reset')
  if (status === 'idle' || status === 'failed') {
    if (liveController) {
      start.disabled = true; start.textContent = t('Preparing…')
      reset.disabled = false
    } else {
      start.disabled = false; start.textContent = t('Start training')
      reset.disabled = status === 'idle'
    }
    pause.disabled = true; pause.textContent = t('Pause')
  } else if (status === 'uploading') {
    start.disabled = true; start.textContent = t('Sending…')
    pause.disabled = true; pause.textContent = t('Pause')
    reset.disabled = true
  } else if (status === 'running') {
    start.disabled = true; start.textContent = t('Running…')
    pause.disabled = false; pause.textContent = t('Pause')
    reset.disabled = false
  } else if (status === 'paused') {
    start.disabled = true; start.textContent = t('Running…')
    pause.disabled = false; pause.textContent = t('Resume')
    reset.disabled = false
  } else {
    start.disabled = false; start.textContent = t('Run again')
    pause.disabled = true; pause.textContent = t('Pause')
    reset.disabled = false
  }
  if (status === 'done' && state.loss != null) setLossNote('Final loss {loss}', { loss: state.loss.toFixed(3) })
  else if (status !== 'done' && lossNoteState.key !== 'Live curve during training') setLossNote('Live curve during training')
  syncTrainLock()
}
function fmtCount(n) {
  n = Number(n) || 0
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`
  return String(Math.round(n))
}
function renderMetrics() {
  const pct = state.totalSteps ? Math.min(100, Math.round(100 * state.step / state.totalSteps)) : 0
  $('#progress-number').textContent = `${pct}%`
  $('#progress-fill').style.width = `${pct}%`
  $('#progress-track')?.setAttribute('aria-valuenow', String(pct))
  $('#progress-step').textContent = state.totalSteps ? t('Step {n} of {total}', { n: state.step, total: state.totalSteps }) : ''
  const perStep = state.step > 0 ? state.elapsed / state.step : 0
  $('#progress-time').textContent = state.status === 'running'
    ? (perStep ? t('About {time} left', { time: fmtTime(Math.max(0, (state.totalSteps - state.step) * perStep)) }) : t('Running…'))
    : state.status === 'paused' ? t('Paused')
      : state.status === 'uploading' ? t('Sending the delta')
        : state.status === 'done' ? t('Task finished')
          : state.status === 'failed' ? t('Training stopped') : t('No task running')
  $('#metric-tps').textContent = state.tps ? fmtNum(state.tps) : '0'
  $('#metric-loss').textContent = state.loss == null ? '–' : state.loss.toFixed(3)
  const live = Number(state.vram) || 0
  const peak = Math.max(live, Number(state.vramPeak) || 0, Number(gpu?.vramPeakGb) || 0)
  const budget = Math.max(1, Number(state.vramBudget) || 8)
  // WebGPU does not tell how much VRAM the card has, so the bar is measured against the budget.
  $('#metric-vram').textContent = peak.toFixed(1)
  $('#metric-vram').title = t('Peak WebGPU buffers allocated by the trainer ({live} GB now)', { live: live.toFixed(1) })
  $('#metric-tokens').textContent = fmtCount(state.tokens)
  $('#metric-tokens').title = t('{n} tokens', { n: fmtNum(state.tokens) })
  const vramText = t('{used} of {budget} GB budget', { used: peak.toFixed(1), budget })
  const vramPct = Math.min(100, Math.round(peak / budget * 100))
  $('#vram-label').textContent = vramText
  $('#vram-label').title = t('Peak WebGPU buffers against the VRAM budget ({live} GB now)', { live: live.toFixed(1) })
  $('#vram-track').hidden = !budget
  $('#vram-track').setAttribute('aria-valuenow', String(vramPct))
  $('#vram-track').setAttribute('aria-valuetext', vramText)
  $('#vram-fill').style.width = budget ? `${Math.min(100, peak / budget * 100)}%` : '0%'
  $('#device-precision').textContent = state.precision || 'fp32'
  $('#device-uptime').textContent = fmtTime(state.elapsed)
  $('#device-state').textContent = t(DEVICE_STATE_KEYS[state.status] || 'Waiting')
  $('#device-adapter').textContent = state.adapter === 'Not connected' ? t('Not connected')
    : state.adapter === 'Not supported' ? t('Not supported') : state.adapter
  $('#backend-summary').textContent = state.status === 'running' ? t('Task running')
    : state.status === 'paused' ? t('Task paused')
      : state.status === 'uploading' ? t('Sending the delta')
        : state.status === 'done' ? t('Task complete')
          : state.status === 'failed' ? t('Training stopped')
            : gpu ? t('WebGPU ready ({precision})', { precision: gpu.precision })
              : backend ? t('Backend connected') : t('Not connected yet')
}
function renderPredictions() {
  const started = state.status !== 'idle'
  $('#prediction-body').hidden = !started
  $('#prediction-empty').hidden = started
  if (!started) return
  const promptEl = $('#pred-prompt')
  if (promptEl) promptEl.textContent = state.prompt || '…'
  const list = $('#candidates')
  list.replaceChildren(...state.predictions.map((item, i) => {
    const li = document.createElement('li')
    const rank = document.createElement('span'); rank.className = 'tr-rank'; rank.textContent = String(i + 1)
    const body = document.createElement('div')
    const top = document.createElement('div'); top.className = 'tr-cand-top'
    const word = document.createElement('b'); word.textContent = item.word
    const pct = document.createElement('span'); pct.textContent = `${item.p}%`
    top.append(word, pct)
    const bar = document.createElement('div'); bar.className = 'tr-cand-bar'
    const fill = document.createElement('i'); fill.style.width = `${Math.min(100, item.p)}%`
    bar.append(fill)
    body.append(top, bar)
    li.append(rank, body)
    return li
  }))
}
function renderChart() {
  const box = $('#loss-chart')
  const svg = $('#loss-svg')
  const empty = $('#chart-empty')
  const w = Math.max(260, box.clientWidth || 600)
  const h = Math.max(190, box.clientHeight || 260)
  const left = 48, right = 16, top = 16, bottom = 28
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`)
  svg.replaceChildren()
  const pts = state.points
  empty.hidden = pts.length > 0
  const minV = pts.length ? Math.min(...pts.map(p => p.loss)) : 2
  const maxV = pts.length ? Math.max(...pts.map(p => p.loss)) : 5
  const pad = Math.max(0.08, (maxV - minV) * 0.12)
  const lo = Math.floor((minV - pad) * 2) / 2
  const hi = Math.ceil((maxV + pad) * 2) / 2
  const span = Math.max(0.5, hi - lo)
  const x = i => left + (pts.length <= 1 ? 0 : (i / Math.max(1, state.totalSteps - 1)) * (w - left - right))
  const y = v => top + ((hi - v) / span) * (h - top - bottom)
  const add = (tag, attrs = {}, text) => {
    const e = document.createElementNS(NS, tag)
    for (const k in attrs) e.setAttribute(k, attrs[k])
    if (text != null) e.textContent = text
    svg.append(e)
    return e
  }
  for (let i = 0; i <= 4; i++) {
    const v = lo + (span * i) / 4
    const yy = y(v)
    add('line', { x1: left, y1: yy, x2: w - right, y2: yy, class: 'tr-grid-line' })
    add('text', { x: left - 8, y: yy + 4, 'text-anchor': 'end' }, v.toFixed(1))
  }
  add('line', { x1: left, y1: top, x2: left, y2: h - bottom, class: 'tr-axis-line' })
  add('line', { x1: left, y1: h - bottom, x2: w - right, y2: h - bottom, class: 'tr-axis-line' })
  add('text', { x: left, y: h - 7 }, '0')
  if (state.totalSteps) add('text', { x: w - right, y: h - 7, 'text-anchor': 'end' }, t('step {n}', { n: state.totalSteps }))
  if (pts.length) {
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.loss).toFixed(1)}`).join(' ')
    add('path', { d, class: 'tr-loss-line' })
    const last = pts[pts.length - 1]
    add('circle', { cx: x(pts.length - 1).toFixed(1), cy: y(last.loss).toFixed(1), r: 4, class: 'tr-loss-dot' })
  }
}
function render() {
  renderMetrics()
  renderPredictions()
  renderChart()
}
function clearTimer() {
  if (state.timer) { clearInterval(state.timer); state.timer = 0 }
}
function resetPreview() {
  clearTimer()
  state.step = 0
  state.elapsed = 0
  state.points = []
  state.tps = 0
  state.loss = null
  state.vram = gpu ? Number(gpu.vramUsedGb || 0) : 0
  state.vramPeak = 0
  state.vramBudget = loadVramBudget()
  state.vramTotal = 12
  state.tokens = 0
  state.precision = 'fp32'
  state.sim = false
  state.seed = 1
  state.predictions = []
  state.prompt = ''
  state.adapter = gpu ? gpu.name : 'Not connected'
  state.vramTotal = gpu ? (gpu.vramTotal || 12) : 12
  setStatus('idle')
  setLossNote('Live curve during training')
  render()
}
function nextRand() {
  state.seed = (state.seed * 1664525 + 1013904223) >>> 0
  return state.seed / 4294967296
}
function tick() {
  if (state.status !== 'running') return
  if (!state.totalSteps) state.totalSteps = TOTAL_STEPS
  state.step = Math.min(state.totalSteps, state.step + 2)
  state.elapsed += 0.6
  const progress = state.step / state.totalSteps
  const base = 2.65 + 2.65 * Math.exp(-3.8 * progress)
  state.loss = base + (nextRand() - 0.5) * 0.14
  state.tps = 1840 + Math.sin(state.step / 7) * 55 + nextRand() * 25
  state.vram = 4.2 + 1.3 * Math.min(1, state.step / 24) + Math.sin(state.step / 9) * 0.08
  state.tokens = state.step * 4096
  state.points.push({ step: state.step, loss: state.loss })
  state.predictions = candidates.map((c, i) => ({
    word: c.word,
    p: Math.max(4, Math.round(c.p + (i === 0 ? (nextRand() - 0.5) * 8 : (nextRand() - 0.5) * 4))),
  }))
  if (state.step >= state.totalSteps) {
    clearTimer()
    state.tps = 0
    state.elapsed = state.totalSteps * 0.3
    state.sim = false
    setStatus('done')
    setLossNote('Final loss {loss}', { loss: state.loss.toFixed(3) })
    log(t('Preview task finished.'))
  }
  renderMetrics()
  renderPredictions()
  renderChart()
}
function startPreview() {
  if (backend?.spent) detachBackend()
  if (backend && typeof backend.start === 'function') return backend.start()
  if (liveController) return
  return startPrepare()
}
function pausePreview() {
  if (state.status === 'paused') return resumePreview()
  if (backend && typeof backend.pause === 'function') return backend.pause()
  if (state.status !== 'running') return
  clearTimer()
  setStatus('paused')
  log(t('Preview paused.'))
  render()
}
function resumePreview() {
  if (backend && typeof backend.resume === 'function') return claimTraining(() => backend.resume())
  if (state.status !== 'paused') return
  setStatus('running')
  log(t('Preview resumed.'))
  render()
  state.timer = setInterval(tick, 600)
}
function resetAll() {
  if (liveController) { liveController.abort(); liveController = null }
  const b = backend
  if (b?.uploading) return
  releaseOpenTask()
  resetDataCard()
  if (b && typeof b.reset === 'function') {
    const stopping = b.spent ? null : b.reset()
    detachBackend()
    if (stopping) return stopping
  }
  // Only the preview simulation gets this line, not a task that already stopped.
  const preview = !b && state.status !== 'idle' && state.status !== 'failed'
  resetPreview()
  if (preview) log(t('Preview reset.'))
}

function isLinuxDesktop() {
  const ua = navigator.userAgent || ''
  const platform = navigator.userAgentData?.platform || navigator.platform || ''
  return (/linux/i.test(platform) || /X11; Linux/i.test(ua)) && !/android|cros/i.test(ua)
}
function showUnsupported(software = false) {
  webgpuFailed = true
  const generic = $('#webgpu-unsupported')
  const setup = $('#linux-setup')
  if (!generic && !setup) return
  const linuxSetup = Boolean(software && isLinuxDesktop())
  if (generic) generic.hidden = linuxSetup
  if (setup) setup.hidden = !linuxSetup
  const login = $('#login-view')
  if (login) login.hidden = true
  const trainer = $('#trainer')
  if (trainer) trainer.hidden = false
  for (const sel of ['.tr-intro', '.tr-grid', '.tr-foot']) {
    const el = $(sel); if (el) el.hidden = true
  }
}
// The real reason the device can't train. It is kept so a language switch shows it again
// instead of the generic text in the page. t() also turns the backend's own messages into the
// chosen language when the tables have them.
let unsupportedReason = null
function setUnsupportedDetail(key, vars) {
  unsupportedReason = { key, vars }
  renderUnsupportedDetail()
}
function renderUnsupportedDetail() {
  const el = $('#unsupported-detail')
  if (!el || !unsupportedReason) return
  el.removeAttribute('data-i18n')
  el.textContent = t(unsupportedReason.key, unsupportedReason.vars)
}
// One WebGPU init at a time. A Start clicked while the page is still compiling the kernels
// waits for that init instead of creating a second device.
let gpuInit = null
function ensureGpu() {
  if (gpu && gpu.kernels) return Promise.resolve(gpu)
  if (!gpuInit) gpuInit = initGpuDevice().finally(() => { gpuInit = null })
  return gpuInit
}
async function initGpuDevice() {
  if (!window.CrowdGPTWebGPU) throw new Error(t('WebGPU backend script missing.'))
  if (!window.CrowdGPTWebGPUKernels) throw new Error(t('WebGPU kernels script missing.'))
  gpu = await window.CrowdGPTWebGPU.init()
  gpu.vramBudgetGb = loadVramBudget()
  if (gpu.software) {
    throw new Error(t('WebGPU is using SwiftShader software rendering. Restart Chrome with --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan.'))
  }
  const kernels = await window.CrowdGPTWebGPUKernels.create(gpu)
  const test = await kernels.selfTest()
  const required = ['matmul', 'matmulBf16', 'layernorm', 'softmax', 'silu', 'scale', 'add', 'mul', 'adamw']
  const failed = required.filter(name => !test[name])
  if (failed.length) throw new Error(t('WebGPU kernel self-test failed: {names}', { names: failed.join(', ') }))
  gpu.kernels = kernels
  state.adapter = gpu.name
  state.precision = 'fp32'
  state.vramTotal = gpu.vramTotal || 12
  log(t('WebGPU ready: {name} (fp32 kernels ok)', { name: gpu.name }))
  renderMetrics()
  return gpu
}
async function initWebGPU() {
  try { await ensureGpu() }
  catch (e) {
    const software = /swiftshader/i.test(String(e?.message || ''))
    log(t('WebGPU unavailable: {message}', { message: e.message }))
    if (e?.message && !(software && isLinuxDesktop())) setUnsupportedDetail(e.message)
    console.error('WebGPU unavailable:', e)
    state.adapter = 'Not supported'
    renderMetrics()
    showUnsupported(software)
  }
}

let dataStateKey = 'Idle'
let dataProgressKey = 'Download'
function setDataState(key) {
  dataStateKey = key
  const el = $('#data-state')
  if (el) el.textContent = t(key)
}
function setDataProgress(label, loaded, total) {
  dataProgressKey = label || 'Download'
  const pct = total > 0 ? Math.min(100, Math.round(100 * loaded / total)) : 0
  $('#data-progress-label').textContent = t(dataProgressKey)
  $('#data-progress-pct').textContent = `${pct}%`
  $('#data-progress-fill').style.width = `${pct}%`
  $('#data-progress-track')?.setAttribute('aria-valuenow', String(pct))
}
function showProgressPopup({ kicker = 'Working', title = '', detail = '', pct = 0 } = {}) {
  const modal = $('#progress-modal')
  if (!modal) return
  modal.hidden = false
  updateProgressPopup({ kicker, title, detail, pct })
}
function updateProgressPopup({ kicker, title, detail, pct } = {}) {
  const modal = $('#progress-modal')
  if (!modal) return
  if (kicker !== undefined) { const el = $('#progress-kicker'); if (el) el.textContent = kicker }
  if (title !== undefined) { const el = $('#progress-title'); if (el) el.textContent = title }
  if (detail !== undefined) { const el = $('#progress-detail'); if (el) el.textContent = detail }
  if (pct !== undefined) {
    const v = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)))
    const pctEl = $('#progress-modal-pct'); if (pctEl) pctEl.textContent = `${v}%`
    const fill = $('#progress-modal-fill'); if (fill) fill.style.width = `${v}%`
  }
}
function hideProgressPopup() {
  const modal = $('#progress-modal')
  if (modal) modal.hidden = true
}
function resetDataCard() {
  setDataState('Idle')
  $('#data-pool').textContent = t('Not connected')
  $('#data-task').textContent = t('None')
  $('#data-dataset').textContent = t('Not loaded')
  $('#data-weights').textContent = t('Not loaded')
  setDataProgress('Download', 0, 0)
}
let signedInName = ''
let accountNote = ''
let anonymousMode = false
const DEFAULT_SERVER_URL = window.CrowdGPTBrowserClient?.DEFAULT_SERVER || 'https://server.crowdgpt.net'
// The coordinator client of the latest task. A task keeps the account it was assigned to, so the
// account can only change before a task is assigned or after it ends.
let taskClient = null
function accountLocked() {
  return Boolean(taskClient?.holdsTask)
}
function accountLockedText() {
  return t('You can change the account when this task ends, or after Reset.')
}
function currentServer() {
  return window.CrowdGPTBrowserClient?.savedServer?.() || DEFAULT_SERVER_URL
}
function storedSession() {
  return window.CrowdGPTBrowserClient?.storedSession?.() || null
}
function hasStoredToken() {
  return storedSession()?.server === currentServer()
}
// The server typed in a form, as an origin. Empty means the default server, null a bad address.
function typedServer(value) {
  const raw = String(value || '').trim()
  if (!raw) return DEFAULT_SERVER_URL
  const normalize = window.CrowdGPTBrowserClient?.normalizeServer
  return normalize ? normalize(raw) : raw.replace(/\/+$/, '')
}
function fillServerFields() {
  const server = currentServer()
  for (const id of ['#login-server', '#reg-server']) {
    const input = $(id); if (input) input.value = server
  }
}
// Ends a session on the server that issued it. The token is forgotten here at once.
function endSession(session) {
  const C = window.CrowdGPTBrowserClient
  if (!session?.token || !C) return
  const c = new C.Coordinator({ server: session.server, token: session.token })
  if (typeof c.logout !== 'function') return
  c.logout().then(ok => { if (!ok) log(t('The server did not confirm the sign-out.')) })
}
// Before a task is assigned, a new account applies at once. A wait for a pool starts again with
// it, and a Start that waited for a sign-in goes ahead.
function accountChanged() {
  if (liveController) {
    const old = liveController
    liveController = null
    old.abort()
    setTimeout(() => { if (!liveController) startPrepare() }, 120)
  } else if (pendingStart && !backend) {
    pendingStart = false
    startPrepare()
  }
}
function setAccount(name, note = '') {
  signedInName = name || ''
  accountNote = note || ''
  renderAccount()
}
// The Account row names the server too when it is not the default one. While a task runs it shows
// that task's server, and its buttons are off and say why.
function renderAccount() {
  const locked = accountLocked()
  const server = locked ? taskClient.server : currentServer()
  const host = server === DEFAULT_SERVER_URL ? '' : server.replace(/^[a-z]+:\/\//, '')
  const who = signedInName || (anonymousMode ? t('Anonymous') : t('Not signed in'))
  const el = $('#data-account')
  if (el) el.textContent = [who, signedInName && accountNote, host].filter(Boolean).join(' - ')
  const sw = $('#btn-signin')
  if (sw) {
    sw.hidden = !(signedInName || anonymousMode)
    sw.textContent = signedInName ? t('Switch') : t('Sign in')
    sw.disabled = locked
    sw.title = locked ? accountLockedText() : ''
  }
  const out = $('#btn-signout')
  if (out) {
    out.hidden = !signedInName
    out.disabled = locked
    out.title = locked ? accountLockedText() : ''
  }
}
function setLoginMode(mode) {
  const reg = mode === 'register'
  const loginPanel = $('#login-screen')
  const registerPanel = $('#register-screen')
  if (loginPanel) loginPanel.classList.toggle('active', !reg)
  if (registerPanel) registerPanel.classList.toggle('active', reg)
  for (const id of ['#login-error', '#reg-error']) {
    const box = $(id); if (box) box.hidden = true
  }
  const focus = reg ? $('#reg-user') : $('#login-user')
  if (focus) setTimeout(() => focus.focus(), 0)
}
function showLogin(show) {
  if (webgpuFailed) {
    const login = $('#login-view'); if (login) login.hidden = true
    const trainer = $('#trainer'); if (trainer) trainer.hidden = false
    return
  }
  const loginView = $('#login-view')
  const trainer = $('#trainer')
  if (!loginView || !trainer) return
  loginView.hidden = !show
  trainer.hidden = show
  const backRow = $('#login-back-row')
  if (backRow) backRow.hidden = !(show && (hasStoredToken() || anonymousMode))
  if (show) {
    setLoginMode('signin')
    fillServerFields()
  }
}
function showLoginError(boxId, message) {
  const box = $(boxId)
  if (!box) return
  box.textContent = message || ''
  box.hidden = !message
}
// The reply texts matched here are the ones /auth/register and /auth/login send (server.py).
function authErrorText(e, isRegister) {
  const status = Number(e?.status || 0)
  const detail = String(e?.detail || e?.message || '').toLowerCase()
  if (!status || /failed to fetch|network|load failed|reach server/.test(detail)) return t('Cannot reach server.')
  if (status === 429) return t('Too many attempts. Try again later.')
  if (status === 401) return t('Invalid username or password.')
  // At sign-up a suspended account only means the name is not free.
  if (status === 403 && /suspended/.test(detail)) return isRegister ? t('Username taken.') : t('This account is suspended.')
  if (status === 400 || status === 409) {
    if (/password/.test(detail)) return t('Password must be at least 8 characters.')
    if (/email/.test(detail)) return /registered|taken|exists|already/.test(detail) ? t('Email already registered.') : t('Enter a valid email.')
    if (status === 409 || /taken|exists|already/.test(detail)) return t('Username taken.')
    if (/invalid chars|3-20/.test(detail)) return t('Usernames are 3 to 20 letters, digits, _ or -.')
    if (/prohibited/.test(detail)) return t('Choose another username.')
  }
  if (status === 400 || status === 422) return t('Check your input.')
  return isRegister ? t('Registration failed.') : t('Login failed.')
}
async function submitAuth(isRegister) {
  const form = isRegister ? $('#register-form') : $('#login-form')
  const boxId = isRegister ? '#reg-error' : '#login-error'
  const submit = isRegister ? $('#btn-register') : $('#btn-login')
  const serverInput = isRegister ? $('#reg-server') : $('#login-server')
  const usernameInput = isRegister ? $('#reg-user') : $('#login-user')
  const emailInput = $('#reg-email')
  const passInput = isRegister ? $('#reg-pass') : $('#login-pass')
  const rememberInput = isRegister ? $('#reg-remember') : $('#login-remember')
  if (!form || !window.CrowdGPTBrowserClient) return
  showLoginError(boxId, '')
  if (accountLocked()) {
    showLoginError(boxId, accountLockedText())
    return
  }
  const server = typedServer(serverInput?.value)
  if (!server) {
    showLoginError(boxId, t('Use an https server address.'))
    return
  }
  const username = usernameInput?.value.trim() || ''
  const email = emailInput?.value.trim() || ''
  const password = passInput?.value || ''
  const remember = Boolean(rememberInput?.checked)
  if (!username || !password || (isRegister && !email)) {
    showLoginError(boxId, t('Check your input.'))
    return
  }
  submit.disabled = true
  submit.textContent = t(isRegister ? 'Creating account…' : 'Signing in…')
  try {
    const c = new window.CrowdGPTBrowserClient.Coordinator({ server, token: null })
    const res = isRegister ? await c.register(username, email, password) : await c.login(username, password)
    if (accountLocked()) {
      // A task was assigned while the request was out. It keeps its account, so the new
      // session ends right away.
      endSession({ server: c.server, token: c.token })
      showLoginError(boxId, accountLockedText())
      return
    }
    // The session this one replaces ends on its own server.
    const previous = storedSession()
    c.keepSession?.(remember)
    if (previous && previous.token !== c.token) endSession(previous)
    const name = res?.username || username
    anonymousMode = false
    setAccount(name)
    form.reset()
    if (rememberInput) rememberInput.checked = true
    fillServerFields()
    showLogin(false)
    log(isRegister ? t('Account created: {name}.', { name }) : t('Signed in as {name}.', { name }))
    accountChanged()
  } catch (e) {
    showLoginError(boxId, authErrorText(e, isRegister))
  } finally {
    submit.disabled = false
    submit.textContent = t(isRegister ? 'Create account' : 'Sign in')
  }
}
async function refreshAccount() {
  if (!window.CrowdGPTBrowserClient) return
  const c = new window.CrowdGPTBrowserClient.Coordinator({})
  if (!c.token) {
    anonymousMode = false
    setAccount('')
    showLogin(true)
    return
  }
  try {
    const me = await c.me()
    if (me?.username) {
      anonymousMode = false
      setAccount(me.username)
      showLogin(false)
    } else {
      window.CrowdGPTBrowserClient.forgetSession?.(c.token)
      setAccount('')
      showLogin(true)
    }
  } catch (e) {
    setAccount('')
    showLogin(true)
    showLoginError('#login-error', authErrorText(e, false))
  }
}
function initAuth() {
  setLoginMode('signin')
  $('#login-form')?.addEventListener('submit', ev => { ev.preventDefault(); submitAuth(false) })
  $('#register-form')?.addEventListener('submit', ev => { ev.preventDefault(); submitAuth(true) })
  $('#go-register')?.addEventListener('click', () => setLoginMode('register'))
  $('#go-login')?.addEventListener('click', () => setLoginMode('signin'))
  $('#btn-login-back')?.addEventListener('click', () => showLogin(false))
  $('#btn-signin')?.addEventListener('click', () => { showLogin(true) })
  $('#btn-anon')?.addEventListener('click', () => {
    showLoginError('#login-error', '')
    if (accountLocked()) {
      showLoginError('#login-error', accountLockedText())
      return
    }
    const server = typedServer($('#login-server')?.value)
    if (!server) {
      showLoginError('#login-error', t('Use an https server address.'))
      return
    }
    endSession(storedSession())
    window.CrowdGPTBrowserClient?.forgetSession?.()
    window.CrowdGPTBrowserClient?.saveServer?.(server)
    anonymousMode = true
    setAccount('')
    showLogin(false)
    log(t('Training anonymously.'))
    accountChanged()
  })
  // Sign out ends the session on the server too. A wait for a pool stops with it.
  $('#btn-signout')?.addEventListener('click', () => {
    if (accountLocked()) return
    endSession(storedSession())
    window.CrowdGPTBrowserClient?.forgetSession?.()
    anonymousMode = false
    pendingStart = false
    if (liveController) {
      const old = liveController
      liveController = null
      old.abort()
    }
    setAccount('')
    showLogin(true)
    log(t('Signed out.'))
  })
  fillServerFields()
}
// Tabs of one browser profile share a device id, so the coordinator would give them the same
// task and both would train it on one GPU. A Web Lock lets one tab prepare or train at a time.
// Without navigator.locks every tab starts, as before.
const TRAIN_LOCK = 'crowdgpt-trainer'
let trainLockRelease = null
let trainLockRequest = null
let trainClaims = 0
let trainFailed = false
function takeTrainLock() {
  if (trainLockRelease) return Promise.resolve(true)
  const locks = navigator.locks
  if (!locks || typeof locks.request !== 'function') return Promise.resolve(true)
  if (!trainLockRequest) {
    trainLockRequest = new Promise(resolve => {
      try {
        locks.request(TRAIN_LOCK, { ifAvailable: true }, lock => {
          if (!lock) { resolve(false); return null }
          // The lock stays with this tab until this promise resolves.
          return new Promise(release => { trainLockRelease = release; resolve(true) })
        }).catch(() => resolve(true))
      } catch { resolve(true) }
    }).finally(() => { trainLockRequest = null })
  }
  return trainLockRequest
}
// The lock is kept while the tab prepares, trains, is paused or sends its delta. A paused run
// still holds its task. A run that failed cannot go on, so it lets the lock go.
function trainingActive() {
  if (trainClaims > 0 || liveController) return true
  if (state.status === 'running') return true
  return state.status === 'paused' && !trainFailed
}
function syncTrainLock() {
  if (!trainLockRelease || trainingActive()) return
  const release = trainLockRelease
  trainLockRelease = null
  release()
}
// Keeps the lock until a trainer's start() or resume() returns, which is after the upload. The
// claim counts before the call, because Run again first resets the trainer to idle.
function claimTraining(run) {
  trainClaims += 1
  let pending
  try { pending = Promise.resolve(run()) } catch (e) { pending = Promise.reject(e) }
  return pending
    .catch(e => { trainFailed = true; throw e })
    .finally(() => { trainClaims -= 1; syncTrainLock() })
}
function otherTabNotice() {
  const message = t('Another tab is already training. Use that tab or stop it first.')
  log(message)
  const note = $('#control-note')
  if (note) note.textContent = message
}
window.addEventListener('crowdgpt-training-failed', () => { trainFailed = true; syncTrainLock() })
window.addEventListener('crowdgpt-gpu-lost', () => { trainFailed = true; syncTrainLock() })
// Start and Run again. With no trainer attached, startPrepare takes the lock itself, also when
// it runs after a sign-in.
async function startClicked() {
  const start = $('#btn-start')
  if (start) start.disabled = true
  try {
    await claimTraining(async () => {
      if (!(await takeTrainLock())) { otherTabNotice(); return }
      trainFailed = false
      await startPreview()
    })
  } finally {
    // Start was disabled above. Give it back its normal state if nothing started, for example
    // when another tab trains or this one has to sign in first.
    if (!liveController && !webgpuFailed) setStatus(state.status)
  }
}
async function startPrepare() {
  if (liveController) return
  const startBtn = $('#btn-start')
  if (!window.CrowdGPTBrowserClient) { log(t('Browser client script missing.')); return }
  const account = new CrowdGPTBrowserClient.Coordinator({})
  if (!account.token && !anonymousMode) {
    pendingStart = true
    showLogin(true)
    log(t('Sign in or create an account to start training.'))
    return
  }
  pendingStart = false
  // Set before the first await, so a second Start while the kernels compile finds it.
  const ctrl = new AbortController()
  liveController = ctrl
  latestPrep = ctrl
  // The claim counts while the lock is asked for, so that a fresh lock cannot go before this
  // preparation is under way. Every way out of this preparation gives it back once.
  trainClaims += 1
  let claimed = true
  const unclaim = () => {
    if (!claimed) return
    claimed = false
    trainClaims -= 1
    syncTrainLock()
  }
  const locked = await takeTrainLock()
  if (!locked || ctrl.signal.aborted) {
    if (liveController === ctrl) liveController = null
    unclaim()
    if (!locked && !ctrl.signal.aborted) {
      otherTabNotice()
      if (startBtn) { startBtn.disabled = false; startBtn.textContent = t('Start training') }
    }
    return
  }
  trainFailed = false
  // Run again and Start after a failure begin a new run, so clear what the last one left.
  if (state.status !== 'idle') resetPreview()
  if (startBtn) {
    startBtn.disabled = true
    startBtn.textContent = t('Preparing…')
  }
  let g
  try { g = await ensureGpu() }
  catch (e) {
    if (liveController === ctrl) liveController = null
    unclaim()
    if (ctrl.signal.aborted) return
    log(t('WebGPU unavailable: {message}', { message: e.message }))
    setDataState('Error')
    showUnsupported()
    if (startBtn) { startBtn.disabled = true; startBtn.textContent = t('Start training') }
    return
  }
  if (ctrl.signal.aborted) { unclaim(); return }
  const resetBtn = $('#btn-reset')
  if (resetBtn) resetBtn.disabled = false
  await gpuFree
  if (ctrl.signal.aborted) { unclaim(); return }
  // Only now, as the trainer before can report errors until it has freed its buffers.
  g.clearGpuError?.()
  let readyTrainer = null
  let client = null
  // The task this preparation got. A preparation that Reset stopped only ever hands back this
  // one, and leaves the card, the popup and Start alone once a newer preparation runs.
  let myTask = null
  $('#data-pool').textContent = t('Connecting…')
  $('#data-task').textContent = t('None')
  $('#data-dataset').textContent = t('Not loaded')
  $('#data-weights').textContent = t('Not loaded')
  setDataProgress('Download', 0, 0)
  setDataState('Matching')
  log(t('Connecting to the coordinator…'))
  try {
    // Anonymous means no token, even if another tab signed in meanwhile.
    client = new CrowdGPTBrowserClient.Coordinator({ backend: g, token: anonymousMode ? null : undefined, onTaskChange: renderAccount })
    taskClient = client
    if (client.token) {
      // A late answer for a wait that was stopped or started again must not bring back the old name.
      client.me().then(me => {
        if (me?.username && !ctrl.signal.aborted && taskClient === client) setAccount(me.username)
      }).catch(() => {})
    } else {
      setAccount('')
      log(t('Not signed in: waiting in the public pool. Sign in with a power-user account to train solo.'))
    }
    let waitNotice = false
    let pairNotice = false
    const md = await client.pollTask({
      signal: ctrl.signal,
      onWait({ fill, size, message, down, status }) {
        setDataState('Matching')
        const label = fill && size
          ? t('Pool {fill}/{size}', { fill, size })
          : down
            ? (status ? t('Coordinator busy (HTTP {status})', { status }) : t('Coordinator not reachable'))
            : (message || t('Waiting'))
        $('#data-pool').textContent = label
        if (startBtn) startBtn.textContent = fill && size ? t('Waiting {fill}/{size}…', { fill, size }) : t('Waiting…')
        // Only another browser tab can join. The coordinator keeps the 'desktop' recipe this tab
        // sends away from desktop pools. Only 'desktop-v2' may pair with one, and only when the
        // operator turns that fallback on.
        if (fill && size && !pairNotice) {
          pairNotice = true
          log(t('Waiting for a partner. Only another browser tab can join this pool. Press Reset to stop waiting.'))
        }
        if (!client.token && !waitNotice) {
          waitNotice = true
          log(t('Still waiting for a pool. Sign in with a power-user account to skip pooling.'))
        }
      },
    })
    if (ctrl.signal.aborted) return
    const task = String(md.taskId || 'assigned')
    if (md.taskId) {
      const id = String(md.taskId)
      myTask = { client, id }
      openTask = myTask
      client.startHeartbeat(id, {
        onGone: () => taskClosed(id, t('The coordinator closed this task.')),
        onBlocked: () => taskClosed(id, t('The coordinator has blocked this client for now.')),
      })
    } else {
      client.startHeartbeat(task)
    }
    $('#data-task').textContent = task.length > 14 ? `${task.slice(0, 12)}…` : task
    const total = Number(md.shardConfig?.total || 2)
    $('#data-pool').textContent = total === 1 ? t('Solo (power)') : t('Pool {fill}/{size}', { fill: total, size: total })
    if (total === 1 && client.token) {
      setAccount(signedInName || '', t('power solo'))
    }
    if (window.CrowdGPTWebGPUModel) {
      const cfg = CrowdGPTWebGPUModel.configFromMeta(md)
      const layout = CrowdGPTWebGPUModel.parameterLayout(cfg)
      let need = 0
      for (const p of layout.params) need = Math.max(need, p.numel * 2)
      if (cfg.engramBuckets > 0) need = Math.max(need, cfg.engramBuckets * CrowdGPTWebGPUModel.engramDim(cfg) * 2)
      const maxBuf = Number(g.device?.limits?.maxBufferSize || 0)
      const maxBind = Number(g.device?.limits?.maxStorageBufferBindingSize || 0)
      const limit = Math.min(maxBuf || Infinity, maxBind || Infinity)
      if (Number.isFinite(limit) && limit < need) {
        const reason = "This device's WebGPU buffer limit ({limit} MB) is too small for the CrowdGPT model (needs about {need} MB). Use a computer or the desktop app."
        const vars = { limit: Math.floor(limit / 1048576), need: Math.ceil(need / 1048576) }
        log(t(reason, vars))
        setUnsupportedDetail(reason, vars)
        setDataState('Error')
        releaseOpenTask()
        showUnsupported()
        return
      }
    }
    setDataState('Dataset')
    const ds = await CrowdGPTBrowserClient.downloadDataset(md, {
      signal: ctrl.signal,
      onProgress(p) { setDataProgress(p.label || 'Dataset', p.loaded, p.total) },
    })
    if (ctrl.signal.aborted) return
    $('#data-dataset').textContent = t('{id} - {mb} MB - {n} windows', {
      id: ds.chunkIdx,
      mb: fmtNum(ds.slice / 1048576, 1),
      n: fmtNum(ds.windows),
    })
    setDataState('Weights')
    showProgressPopup({
      kicker: t('Preparing task'),
      title: t('Downloading model weights'),
      detail: t('Fetching the model and Engram weights for local WebGPU training...'),
      pct: 0,
    })
    const w = await CrowdGPTBrowserClient.downloadWeights(md, {
      signal: ctrl.signal,
      onProgress(p) {
        setDataProgress(p.label || 'Weights', p.loaded, p.total)
        const pct = p.total > 0 ? Math.min(100, Math.round(100 * p.loaded / p.total)) : 0
        const total = Number(p.total || p.loaded || 0)
        updateProgressPopup({
          kicker: t('Preparing task'),
          title: t('Downloading model weights'),
          detail: `${(p.loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`,
          pct,
        })
      },
    })
    if (ctrl.signal.aborted) return
    if (!w.cached && !w.skipped) log(t('The browser could not store the weights, so they are read from the network.'))
    $('#data-weights').textContent = w.totalBytes
      ? t('{n} MB cached', { n: (w.totalBytes / 1048576).toFixed(0) })
      : t('Ready')
    if (window.CrowdGPTWebGPUModel) {
      if (g.weights && typeof g.weights.destroy === 'function') {
        try { window.CrowdGPTWebGPUForward?.clearNormCache?.(g.weights.model || g.weights) } catch {}
        try { g.weights.destroy() } catch {}
        g.weights = null
      }
      setDataState('Loading')
      setDataProgress('model weights', 0, 1)
      updateProgressPopup({
        kicker: t('Preparing task'),
        title: t('Loading model into WebGPU'),
        detail: t('Packing bf16 weights into GPU buffers...'),
        pct: 0,
      })
      const urls = {}
      for (const f of CrowdGPTBrowserClient.weightUrls(md)) urls[f.role] = f.url
      const loaded = await CrowdGPTWebGPUModel.loadWeightsFromUrls(g.kernels, {
        urls,
        config: CrowdGPTWebGPUModel.configFromMeta(md),
        signal: ctrl.signal,
        onProgress(p) {
          setDataProgress(p.label || 'weights', p.loaded, p.total)
          const pct = p.total > 0 ? Math.min(100, Math.round(100 * p.loaded / p.total)) : 0
          const total = Number(p.total || p.loaded || 0)
          updateProgressPopup({
            kicker: t('Preparing task'),
            title: t('Loading model into WebGPU'),
            detail: `${(p.loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`,
            pct,
          })
        },
        onRetry(label, attempt, e) {
          setDataProgress(label || 'weights', 0, 1)
          updateProgressPopup({
            kicker: t('Preparing task'),
            title: t('Loading model into WebGPU'),
            detail: t('Retrying {label} (attempt {n})...', { label: label || t('weights'), n: attempt + 1 }),
            pct: 0,
          })
          log(t('Retrying {label} (attempt {n}): {message}', {
            label: label || t('weights'),
            n: attempt + 1,
            message: errorText(e),
          }))
        },
      })
      // The loader can finish after Reset. Then these weights belong to no task.
      if (ctrl.signal.aborted) {
        try { loaded?.destroy?.() } catch {}
        throw new DOMException('Aborted', 'AbortError')
      }
      g.weights = loaded
      // A buffer the GPU could not create shows up only as an error event, so check before
      // training on these weights. Free them right away if the load failed.
      try { await g.settleGpuError?.() }
      catch (e) {
        try { g.weights.destroy() } catch {}
        g.weights = null
        throw e
      }
      // Reset can come during that check too, and then no trainer may start.
      if (ctrl.signal.aborted) throw new DOMException('Aborted', 'AbortError')
      hideProgressPopup()
      $('#data-weights').textContent = t('Loaded on GPU (bf16)')
      window.CrowdGPTBrowserTrainer?.update({
        vram: Number(g.vramUsedGb || 0),
        vramTotal: g.vramTotal || 12,
        precision: 'fp32',
        adapter: g.name,
      })
      log(t('Weights loaded into WebGPU buffers (bf16 packed).'))
    }
    if (window.CrowdGPTWebGPUTrainer && g.weights) {
      const trainer = window.CrowdGPTWebGPUTrainer.createTrainer({ gpu: g, weights: g.weights, dataset: ds, meta: md, client, opts: { getVramBudgetGb: loadVramBudget, vramBudgetGb: loadVramBudget() } })
      window.CrowdGPTBrowserTrainer.attachBackend(trainer)
      readyTrainer = trainer
    }
    setDataProgress('Ready', 1, 1)
    setDataState('Ready')
    log(t('Task {id} ready: {n} windows, WebGPU fp32.', {
      id: task.slice(0, 8),
      n: fmtNum(ds.windows),
    }))
  } catch (e) {
    client?.stopHeartbeat?.()
    if (latestPrep === ctrl) {
      hideProgressPopup()
      if (e.name === 'AbortError') {
        log(t('Task preparation stopped.'))
        resetDataCard()
      } else {
        const message = errorText(e)
        log(t('Task preparation failed: {message}', { message }))
        setDataState('Error')
        showGpuCrash(message)
      }
    }
  } finally {
    const current = latestPrep === ctrl
    if (current) hideProgressPopup()
    if (liveController === ctrl) liveController = null
    // No trainer came out of it. Hand the task back if this preparation still holds it.
    if (!readyTrainer && myTask && openTask === myTask) releaseOpenTask()
    if (readyTrainer) {
      claimTraining(() => readyTrainer.start()).catch(e => {
        const message = errorText(e)
        client?.stopHeartbeat?.()
        log(t('Training failed: {message}', { message }))
        window.CrowdGPTBrowserTrainer?.update({ status: 'failed' })
        showGpuCrash(message)
      })
    } else {
      client?.stopHeartbeat?.()
      if (startBtn && current) {
        startBtn.disabled = false
        startBtn.textContent = t('Start training')
      }
    }
    unclaim()
  }
}

function setTheme(theme, save = true) {
  if (theme !== 'dark' && theme !== 'light') return
  document.documentElement.dataset.theme = theme
  for (const btn of document.querySelectorAll('[data-theme-choice]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.themeChoice === theme))
  }
  if (save) {
    try { localStorage.setItem('theme', theme) } catch {}
  }
}
function initTheme() {
  let saved = ''
  try { saved = localStorage.getItem('theme') || '' } catch {}
  if (saved !== 'light' && saved !== 'dark') {
    saved = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  }
  setTheme(saved, false)
}
function refreshLanguageUi() {
  document.title = t('Browser trainer - CrowdGPT')
  const meta = document.querySelector('meta[name="description"]')
  if (meta) meta.content = t('A browser training tab for CrowdGPT. No install, powered by WebGPU when the backend is connected.')
  window.CrowdGPTI18N?.apply()
  renderUnsupportedDetail()
  setStatus(state.status)
  setAccount(signedInName, accountNote)
  if (state.status === 'idle' && !liveController) {
    resetDataCard()
  } else {
    const ds = $('#data-state'); if (ds) ds.textContent = t(dataStateKey)
    const pl = $('#data-progress-label'); if (pl) pl.textContent = t(dataProgressKey)
  }
  const note = $('#loss-note')
  if (note && lossNoteState.key) note.textContent = t(lossNoteState.key, lossNoteState.vars)
  for (const id of ['#login-error', '#reg-error']) {
    const box = $(id)
    if (box) { box.hidden = true; box.textContent = '' }
  }
  render()
}
function initLanguage() {
  const i18n = window.CrowdGPTI18N
  const sel = $('#lang-select')
  if (!i18n) return
  const supported = i18n.languages || ['en']
  let saved = ''
  try { saved = localStorage.getItem('crowdgpt_lang') || '' } catch {}
  const nav = ((navigator.languages && navigator.languages[0]) || navigator.language || 'en').toLowerCase().split('-')[0]
  const code = supported.includes(saved) ? saved : (supported.includes(nav) ? nav : 'en')
  i18n.setLang(code, false)
  if (sel) {
    sel.value = code
    sel.addEventListener('change', () => {
      i18n.setLang(sel.value, true)
      refreshLanguageUi()
    })
  }
}
function loadVramBudget() {
  try {
    const saved = Number(localStorage.getItem('crowdgpt_vram_budget') || 0)
    if ([6, 8, 10, 12].includes(saved)) return saved
    return localStorage.getItem('crowdgpt_vram_mode') === 'high' ? 12 : 8
  } catch { return 8 }
}
function initVramBudget() {
  const sel = $('#vram-mode')
  if (!sel) return
  state.vramBudget = loadVramBudget()
  sel.value = String(state.vramBudget)
  sel.addEventListener('change', () => {
    const gb = Number(sel.value) || 8
    state.vramBudget = gb
    try { localStorage.setItem('crowdgpt_vram_budget', String(gb)) } catch {}
    if (gpu) gpu.vramBudgetGb = gb
    renderMetrics()
    log(t('VRAM budget set to {gb} GB; applied on the next step.', { gb }))
  })
}
$('#crash-close')?.addEventListener('click', hideCrashModal)
$('#crash-modal')?.addEventListener('click', e => { if (e.target === e.currentTarget) hideCrashModal() })
window.addEventListener('keydown', e => { if (e.key === 'Escape') hideCrashModal() })
for (const btn of document.querySelectorAll('[data-theme-choice]')) {
  btn.addEventListener('click', () => setTheme(btn.dataset.themeChoice))
}

$('#btn-start').addEventListener('click', startClicked)
$('#btn-pause').addEventListener('click', pausePreview)
$('#btn-reset').addEventListener('click', resetAll)
$('#copy-linux-cmd')?.addEventListener('click', async () => {
  const btn = $('#copy-linux-cmd')
  const code = $('#linux-cmd')?.textContent?.trim() || ''
  let copied = false
  try { await navigator.clipboard.writeText(code); copied = true } catch {}
  if (!copied && code) {
    const range = document.createRange()
    const node = $('#linux-cmd')
    if (node) { range.selectNodeContents(node); const sel = getSelection(); sel?.removeAllRanges(); sel?.addRange(range) }
    try { copied = document.execCommand('copy') } catch {}
  }
  if (btn) {
    const label = $('#copy-linux-label')
    const setLabel = (text) => { if (label) label.textContent = text; else btn.textContent = text }
    setLabel(t(copied ? 'Copied' : 'Copy'))
    setTimeout(() => setLabel(t('Copy')), 1600)
  }
})
window.addEventListener('resize', renderChart)
if ('ResizeObserver' in window) new ResizeObserver(renderChart).observe($('#loss-chart'))
initTheme()
initLanguage()
initAuth()
initVramBudget()
refreshLanguageUi()
refreshAccount()
initWebGPU()

window.CrowdGPTBrowserTrainer = {
  attachBackend(next) {
    backend = next
    state.adapter = next.name || 'Connected'
    if (next.precision) state.precision = next.precision
    const start = $('#btn-start')
    if (start) start.disabled = false
    log(t('{name} backend connected.', { name: next.name || t('Browser') }))
    renderMetrics()
  },
  showProgress(snapshot = {}) { showProgressPopup(snapshot) },
  updateProgress(snapshot = {}) { updateProgressPopup(snapshot) },
  hideProgress() { hideProgressPopup() },
  update(snapshot = {}) {
    const fields = ['status', 'step', 'totalSteps', 'elapsed', 'tps', 'loss', 'vram', 'vramPeak', 'vramTotal', 'tokens', 'precision', 'predictions', 'prompt', 'adapter', 'backendName']
    let metricsChanged = false
    let predictionsChanged = false
    let pointsChanged = false
    for (const k of fields) {
      if (snapshot[k] === undefined) continue
      if (k === 'predictions') {
        state.predictions = snapshot[k]
        predictionsChanged = true
      } else if (k === 'prompt') {
        state.prompt = snapshot[k]
        predictionsChanged = true
      } else if (k === 'status') {
        setStatus(snapshot[k])
        if (snapshot[k] === 'done') openTask = null
        else if (snapshot[k] === 'failed') releaseOpenTask()
        metricsChanged = true
      } else {
        if (k === 'totalSteps' && state.totalSteps !== snapshot[k]) pointsChanged = true
        state[k] = snapshot[k]
        metricsChanged = true
      }
    }
    if (Array.isArray(snapshot.points)) {
      const prev = state.points
      const next = snapshot.points
      const a = prev[prev.length - 1], b = next[next.length - 1]
      if (prev !== next && (prev.length !== next.length || a?.step !== b?.step || a?.loss !== b?.loss)) {
        pointsChanged = true
      }
      state.points = next
    } else if (snapshot.step !== undefined && snapshot.loss !== undefined) {
      state.points = state.points.filter(p => p.step < state.step)
      if (state.step > 0) state.points.push({ step: state.step, loss: snapshot.loss })
      pointsChanged = true
    }
    if (snapshot.log) log(snapshot.log)
    if (metricsChanged) renderMetrics()
    if (predictionsChanged) renderPredictions()
    if (pointsChanged) renderChart()
  },
  state,
}
}
