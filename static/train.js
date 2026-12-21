/* Browser trainer preview. A future WebGPU or Rust backend can drive this page with
   window.CrowdGPTBrowserTrainer.attachBackend(backend) and update(snapshot). */
{
const $ = (s, r = document) => r.querySelector(s)
const NS = 'http://www.w3.org/2000/svg'
const TOTAL_STEPS = 120
const candidates = []
const state = {
  status: 'idle',
  step: 0,
  totalSteps: TOTAL_STEPS,
  elapsed: 0,
  points: [],
  tps: 0,
  loss: null,
  vram: 0,
  vramTotal: 12,
  temp: null,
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
let pendingStart = false
const statusText = { idle: 'Idle', running: 'Training', paused: 'Paused', done: 'Complete' }
const deviceStateText = { idle: 'Waiting', running: 'Running', paused: 'Paused', done: 'Done' }

function fmtTime(seconds) {
  const s = Math.max(0, Math.floor(seconds))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
function clock() {
  return new Date().toTimeString().slice(0, 8)
}
function errorText(e) {
  if (!e) return 'Unknown error'
  if (typeof e === 'string') return e
  return e.detail || e.message || String(e)
}
window.addEventListener('error', ev => {
  if (ev?.message) log(`Error: ${ev.message}`)
})
window.addEventListener('unhandledrejection', ev => {
  const e = ev?.reason
  if (e?.name === 'AbortError') return
  log(`Error: ${errorText(e)}`)
})
window.addEventListener('crowdgpt-gpu-lost', ev => {
  log(`GPU device lost: ${ev?.detail?.message || 'unknown reason'}`)
  window.CrowdGPTBrowserTrainer?.update({ status: 'paused' })
})
function log(message) {
  const list = $('#activity')
  const li = document.createElement('li')
  const time = document.createElement('time'); time.textContent = clock()
  const text = document.createElement('span'); text.textContent = message
  li.append(time, text)
  list.prepend(li)
  while (list.children.length > 5) list.lastElementChild.remove()
  if (/unsafe attempt|failed|error|network error|device lost/i.test(String(message))) {
    const note = $('#control-note')
    if (note) note.textContent = message
  }
}
function setStatus(status) {
  state.status = status
  $('#status-pill').dataset.state = status
  $('#status-text').textContent = statusText[status] || status
  $('#run-title').textContent = {
    idle: 'Ready when you are',
    running: 'Training in progress',
    paused: 'Training paused',
    done: 'Task complete',
  }[status]
  $('.tr-backend-note').dataset.state = status
  const start = $('#btn-start')
  const pause = $('#btn-pause')
  const reset = $('#btn-reset')
  if (status === 'idle') {
    start.disabled = false; start.textContent = 'Start training'
    pause.disabled = true; pause.textContent = 'Pause'
    reset.disabled = true
  } else if (status === 'running') {
    start.disabled = true; start.textContent = 'Running…'
    pause.disabled = false; pause.textContent = 'Pause'
    reset.disabled = false
  } else if (status === 'paused') {
    start.disabled = true; start.textContent = 'Running…'
    pause.disabled = false; pause.textContent = 'Resume'
    reset.disabled = false
  } else {
    start.disabled = false; start.textContent = 'Run again'
    pause.disabled = true; pause.textContent = 'Pause'
    reset.disabled = false
  }
}
function renderMetrics() {
  const pct = state.totalSteps ? Math.min(100, Math.round(100 * state.step / state.totalSteps)) : 0
  $('#progress-number').textContent = `${pct}%`
  $('#progress-fill').style.width = `${pct}%`
  $('#progress-step').textContent = `Step ${state.step} of ${state.totalSteps}`
  $('#progress-time').textContent = state.status === 'running' ? `About ${fmtTime(Math.max(0, (state.totalSteps - state.step) * 0.3))} left` : state.status === 'paused' ? 'Paused' : state.status === 'done' ? 'Task finished' : 'No task running'
  $('#metric-tps').textContent = state.tps ? Math.round(state.tps).toLocaleString('en-US') : '0'
  $('#metric-loss').textContent = state.loss == null ? '–' : state.loss.toFixed(3)
  $('#metric-vram').textContent = state.vram.toFixed(1)
  $('#metric-vram').title = 'WebGPU buffers currently allocated by the trainer'
  $('#metric-temp').textContent = state.temp == null ? '–' : Math.round(state.temp)
  const total = Number(state.vramTotal) > 0 ? Number(state.vramTotal) : 0
  $('#vram-label').textContent = total ? `${state.vram.toFixed(1)} / ${total.toFixed(1)} GB` : `${state.vram.toFixed(1)} GB used`
  $('#vram-track').hidden = !total
  $('#vram-fill').style.width = total ? `${Math.min(100, state.vram / total * 100)}%` : '0%'
  $('#device-precision').textContent = state.precision || 'fp32'
  $('#device-uptime').textContent = fmtTime(state.elapsed)
  $('#device-state').textContent = deviceStateText[state.status] || 'Waiting'
  $('#device-adapter').textContent = state.adapter
  $('#backend-summary').textContent = state.status === 'running' ? 'Task running' : state.status === 'paused' ? 'Task paused' : state.status === 'done' ? 'Task complete' : gpu ? `WebGPU ready (${gpu.precision})` : backend ? 'Backend connected' : 'Not connected yet'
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
  const x = i => left + (pts.length <= 1 ? 0 : (i / (state.totalSteps - 1)) * (w - left - right))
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
  add('text', { x: w - right, y: h - 7, 'text-anchor': 'end' }, `step ${state.totalSteps}`)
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
  state.vramTotal = 12
  state.temp = null
  state.precision = 'fp32'
  state.sim = false
  state.seed = 1
  state.predictions = []
  state.prompt = ''
  state.adapter = gpu ? gpu.name : 'Not connected'
  state.vramTotal = gpu ? (gpu.vramTotal || 12) : 12
  setStatus('idle')
  $('#loss-note').textContent = 'Live curve during training'
  render()
}
function nextRand() {
  state.seed = (state.seed * 1664525 + 1013904223) >>> 0
  return state.seed / 4294967296
}
function tick() {
  if (state.status !== 'running') return
  state.step = Math.min(state.totalSteps, state.step + 2)
  state.elapsed += 0.6
  const t = state.step / state.totalSteps
  const base = 2.65 + 2.65 * Math.exp(-3.8 * t)
  state.loss = base + (nextRand() - 0.5) * 0.14
  state.tps = 1840 + Math.sin(state.step / 7) * 55 + nextRand() * 25
  state.vram = 4.2 + 1.3 * Math.min(1, state.step / 24) + Math.sin(state.step / 9) * 0.08
  state.temp = 49 + 7 * Math.min(1, state.step / 24) + Math.sin(state.step / 8) * 1.4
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
    $('#loss-note').textContent = `Final loss ${state.loss.toFixed(3)}`
    log('Preview task finished.')
  }
  renderMetrics()
  renderPredictions()
  renderChart()
}
function startPreview() {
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
  log('Preview paused.')
  render()
}
function resumePreview() {
  if (backend && typeof backend.resume === 'function') return backend.resume()
  if (state.status !== 'paused') return
  setStatus('running')
  log('Preview resumed.')
  render()
  state.timer = setInterval(tick, 600)
}
function resetAll() {
  if (liveController) { liveController.abort(); liveController = null }
  if (backend && typeof backend.reset === 'function') return backend.reset()
  resetDataCard()
  const wasActive = state.status !== 'idle'
  resetPreview()
  if (wasActive) log('Preview reset.')
}

function showUnsupported() {
  const section = $('#webgpu-unsupported')
  if (!section) return
  section.hidden = false
  for (const sel of ['.tr-intro', '.tr-auth', '.tr-grid', '.tr-foot']) {
    const el = $(sel); if (el) el.hidden = true
  }
}
async function ensureGpu() {
  if (gpu && gpu.kernels) return gpu
  if (!window.CrowdGPTWebGPU) throw new Error('WebGPU backend script missing.')
  if (!window.CrowdGPTWebGPUKernels) throw new Error('WebGPU kernels script missing.')
  gpu = await window.CrowdGPTWebGPU.init()
  const kernels = await window.CrowdGPTWebGPUKernels.create(gpu)
  const test = await kernels.selfTest()
  const required = ['matmul', 'matmulBf16', 'layernorm', 'softmax', 'silu', 'scale', 'add', 'mul', 'adamw']
  const failed = required.filter(name => !test[name])
  if (failed.length) throw new Error(`WebGPU kernel self-test failed: ${failed.join(', ')}`)
  gpu.kernels = kernels
  state.adapter = gpu.name
  state.precision = 'fp32'
  state.vramTotal = gpu.vramTotal || 12
  log(`WebGPU ready: ${gpu.name} (fp32 kernels ok)`)
  renderMetrics()
  return gpu
}
async function initWebGPU() {
  try { await ensureGpu() }
  catch (e) {
    log(`WebGPU unavailable: ${e.message}`)
    const detail = $('#unsupported-detail')
    if (detail && e?.message) detail.textContent = e.message
    console.error('WebGPU unavailable:', e)
    state.adapter = 'Not supported'
    renderMetrics()
    showUnsupported()
  }
}

function setDataState(text) { $('#data-state').textContent = text }
function setDataProgress(label, loaded, total) {
  const pct = total > 0 ? Math.min(100, Math.round(100 * loaded / total)) : 0
  $('#data-progress-label').textContent = label
  $('#data-progress-pct').textContent = `${pct}%`
  $('#data-progress-fill').style.width = `${pct}%`
}
function resetDataCard() {
  setDataState('Idle')
  $('#data-pool').textContent = 'Not connected'
  $('#data-task').textContent = 'None'
  $('#data-dataset').textContent = 'Not loaded'
  $('#data-weights').textContent = 'Not loaded'
  setDataProgress('Download', 0, 0)
}
let authMode = 'signin'
function setAccount(name, note = '') {
  const el = $('#data-account')
  if (el) el.textContent = name ? (note ? `${name} - ${note}` : name) : 'Not signed in'
  const sw = $('#btn-signin')
  if (sw) sw.hidden = !name
  const card = $('#auth-card')
  if (card) card.hidden = !!name
}
function setAuthMode(mode) {
  authMode = mode === 'register' ? 'register' : 'signin'
  const reg = authMode === 'register'
  for (const btn of document.querySelectorAll('[data-auth-mode]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.authMode === authMode))
  }
  const emailRow = $('#signin-email-row')
  const email = $('#signin-email')
  if (emailRow) emailRow.hidden = !reg
  if (email) email.required = reg
  const title = $('#auth-title')
  const lead = $('#auth-lead')
  const submit = $('#signin-submit')
  const pass = $('#signin-pass')
  if (title) title.textContent = reg ? 'Create an account' : 'Sign in to train solo'
  if (lead) lead.textContent = reg
    ? 'New accounts can train in the public pool. To skip pooling and get a solo task, use a power-user account.'
    : 'Use your CrowdGPT account. Power-user accounts receive a solo task instead of waiting for a pool.'
  if (submit) submit.textContent = reg ? 'Create account' : 'Sign in'
  if (pass) pass.autocomplete = reg ? 'new-password' : 'current-password'
  const err = $('#signin-error')
  if (err) err.hidden = true
}
function showAuth(show) {
  const card = $('#auth-card')
  if (!card) return
  card.hidden = !show
  const cancel = $('#auth-cancel')
  const canCancel = Boolean($('#btn-signin') && !$('#btn-signin').hidden)
  if (cancel) cancel.hidden = !show || !canCancel
  if (!show) return
  const err = $('#signin-error')
  if (err) err.hidden = true
  const input = $('#signin-user')
  if (input) input.focus()
}
async function refreshAccount() {
  if (!window.CrowdGPTBrowserClient) return
  try {
    const c = new window.CrowdGPTBrowserClient.Coordinator({})
    if (!c.token) { setAccount(''); setAuthMode('signin'); showAuth(true); return }
    const me = await c.me()
    if (me?.username) { setAccount(me.username); showAuth(false) }
    else {
      try { localStorage.removeItem('crowdgpt_token'); sessionStorage.removeItem('crowdgpt_token') } catch {}
      setAccount('')
      setAuthMode('signin')
      showAuth(true)
    }
  } catch {}
}
function initSignin() {
  const form = $('#signin-form')
  const err = $('#signin-error')
  if (!form) return
  setAuthMode('signin')
  for (const btn of document.querySelectorAll('[data-auth-mode]')) {
    btn.addEventListener('click', () => setAuthMode(btn.dataset.authMode))
  }
  const switchBtn = $('#btn-signin')
  switchBtn?.addEventListener('click', () => { setAuthMode('signin'); showAuth(true) })
  $('#auth-cancel')?.addEventListener('click', () => showAuth(false))
  form.addEventListener('submit', async ev => {
    ev.preventDefault()
    err.hidden = true
    const isRegister = authMode === 'register'
    const username = $('#signin-user').value.trim()
    const email = $('#signin-email').value.trim()
    const password = $('#signin-pass').value
    const remember = Boolean($('#signin-remember')?.checked)
    const submit = $('#signin-submit')
    submit.disabled = true
    submit.textContent = isRegister ? 'Creating account…' : 'Signing in…'
    try {
      const c = new window.CrowdGPTBrowserClient.Coordinator({})
      const res = isRegister
        ? await c.register(username, email, password, remember)
        : await c.login(username, password, remember)
      const name = res?.username || username
      setAccount(name)
      form.reset()
      const rem = $('#signin-remember')
      if (rem) rem.checked = true
      setAuthMode('signin')
      showAuth(false)
      log(isRegister ? `Account created: ${name}.` : `Signed in as ${name}.`)
      if (liveController) {
        const old = liveController
        liveController = null
        old.abort()
        setTimeout(() => { if (!liveController) startPrepare() }, 120)
      } else if (pendingStart && !backend) {
        pendingStart = false
        startPrepare()
      }
    } catch (e) {
      err.textContent = e?.detail || e?.message || (isRegister ? 'Registration failed.' : 'Sign in failed.')
      err.hidden = false
    } finally {
      submit.disabled = false
      submit.textContent = authMode === 'register' ? 'Create account' : 'Sign in'
    }
  })
}
async function startPrepare() {
  if (liveController) return
  const startBtn = $('#btn-start')
  if (!window.CrowdGPTBrowserClient) { log('Browser client script missing.'); return }
  const account = new CrowdGPTBrowserClient.Coordinator({})
  if (!account.token) {
    pendingStart = true
    setAuthMode('signin')
    showAuth(true)
    log('Sign in or create an account to start training.')
    return
  }
  pendingStart = false
  if (startBtn) {
    startBtn.disabled = true
    startBtn.textContent = 'Preparing…'
  }
  let g
  try { g = await ensureGpu() }
  catch (e) {
    log(`WebGPU unavailable: ${e.message}`)
    setDataState('Error')
    showUnsupported()
    if (startBtn) { startBtn.disabled = true; startBtn.textContent = 'Start training' }
    return
  }
  const ctrl = new AbortController()
  liveController = ctrl
  let readyTrainer = null
  $('#data-pool').textContent = 'Connecting…'
  $('#data-task').textContent = 'None'
  $('#data-dataset').textContent = 'Not loaded'
  $('#data-weights').textContent = 'Not loaded'
  setDataProgress('Download', 0, 0)
  setDataState('Matching')
  log('Connecting to the coordinator…')
  try {
    const client = new CrowdGPTBrowserClient.Coordinator({ backend: g })
    if (client.token) {
      client.me().then(me => { if (me?.username) setAccount(me.username) }).catch(() => {})
    } else {
      setAccount('')
      log('Not signed in: waiting in the public pool. Sign in with a power-user account to train solo.')
    }
    let waitNotice = false
    const md = await client.pollTask({
      signal: ctrl.signal,
      onWait({ fill, size, message }) {
        setDataState('Matching')
        const label = fill && size ? `Pool ${fill}/${size}` : (message || 'Waiting')
        $('#data-pool').textContent = label
        if (startBtn) startBtn.textContent = fill && size ? `Waiting ${fill}/${size}…` : 'Waiting…'
        if (!client.token && !waitNotice) {
          waitNotice = true
          log('Still waiting for a pool. Sign in with a power-user account to skip pooling.')
        }
      },
    })
    if (ctrl.signal.aborted) return
    const task = String(md.taskId || 'assigned')
    $('#data-task').textContent = task.length > 14 ? `${task.slice(0, 12)}…` : task
    const total = Number(md.shardConfig?.total || 2)
    $('#data-pool').textContent = total === 1 ? 'Solo (power)' : `Pool ${total}/${total}`
    if (total === 1 && client.token) {
      const acc = $('#data-account')
      if (acc) acc.textContent = `${acc.textContent.split(' - ')[0]} - power solo`
    }
    setDataState('Dataset')
    const ds = await CrowdGPTBrowserClient.downloadDataset(md, {
      signal: ctrl.signal,
      onProgress(p) { setDataProgress(p.label || 'Dataset', p.loaded, p.total) },
    })
    if (ctrl.signal.aborted) return
    $('#data-dataset').textContent = `${ds.chunkIdx} - ${(ds.slice / 1048576).toFixed(1)} MB - ${ds.windows.toLocaleString('en-US')} windows`
    setDataState('Weights')
    const w = await CrowdGPTBrowserClient.downloadWeights(md, {
      signal: ctrl.signal,
      onProgress(p) { setDataProgress(p.label || 'Weights', p.loaded, p.total) },
    })
    if (ctrl.signal.aborted) return
    $('#data-weights').textContent = w.totalBytes ? `${(w.totalBytes / 1048576).toFixed(0)} MB cached` : 'Ready'
    if (window.CrowdGPTWebGPUModel) {
      setDataState('Loading')
      setDataProgress('model weights', 0, 1)
      const urls = {}
      for (const f of CrowdGPTBrowserClient.weightUrls(md)) urls[f.role] = f.url
      g.weights = await CrowdGPTWebGPUModel.loadWeightsFromUrls(g.kernels, {
        urls,
        signal: ctrl.signal,
        onProgress(p) { setDataProgress(p.label || 'weights', p.loaded, p.total) },
        onRetry(label, attempt, e) {
          setDataProgress(label || 'weights', 0, 1)
          log(`Retrying ${label || 'weights'} (attempt ${attempt + 1}): ${errorText(e)}`)
        },
      })
      $('#data-weights').textContent = 'Loaded on GPU (bf16)'
      window.CrowdGPTBrowserTrainer?.update({
        vram: Number(g.vramUsedGb || 0),
        vramTotal: g.vramTotal || 12,
        precision: 'fp32',
        adapter: g.name,
      })
      log('Weights loaded into WebGPU buffers (bf16 packed).')
    }
    if (window.CrowdGPTWebGPUTrainer && g.weights) {
      const trainer = window.CrowdGPTWebGPUTrainer.createTrainer({ gpu: g, weights: g.weights, dataset: ds, meta: md, client })
      window.CrowdGPTBrowserTrainer.attachBackend(trainer)
      readyTrainer = trainer
    }
    setDataProgress('Ready', 1, 1)
    setDataState('Ready')
    log(`Task ${task.slice(0, 8)} ready: ${ds.windows.toLocaleString('en-US')} windows, WebGPU fp32.`)
  } catch (e) {
    if (e.name === 'AbortError') {
      log('Task preparation stopped.')
      resetDataCard()
    } else {
      log(`Task preparation failed: ${errorText(e)}`)
      setDataState('Error')
    }
  } finally {
    if (liveController === ctrl) liveController = null
    if (readyTrainer) {
      Promise.resolve(readyTrainer.start()).catch(e => {
        log(`Training failed: ${errorText(e)}`)
        window.CrowdGPTBrowserTrainer?.update({ status: 'paused' })
      })
    } else if (startBtn) {
      startBtn.disabled = false
      startBtn.textContent = 'Start training'
    }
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
for (const btn of document.querySelectorAll('[data-theme-choice]')) {
  btn.addEventListener('click', () => setTheme(btn.dataset.themeChoice))
}

$('#btn-start').addEventListener('click', startPreview)
$('#btn-pause').addEventListener('click', pausePreview)
$('#btn-reset').addEventListener('click', resetAll)
window.addEventListener('resize', renderChart)
if ('ResizeObserver' in window) new ResizeObserver(renderChart).observe($('#loss-chart'))
initTheme()
initSignin()
refreshAccount()
render()
initWebGPU()

window.CrowdGPTBrowserTrainer = {
  attachBackend(next) {
    backend = next
    state.adapter = next.name || 'Connected'
    if (next.precision) state.precision = next.precision
    const start = $('#btn-start')
    if (start) start.disabled = false
    log(`${next.name || 'Browser'} backend connected.`)
    renderMetrics()
  },
  update(snapshot = {}) {
    const fields = ['status', 'step', 'totalSteps', 'elapsed', 'tps', 'loss', 'vram', 'vramTotal', 'temp', 'precision', 'predictions', 'prompt', 'adapter', 'backendName']
    for (const k of fields) {
      if (snapshot[k] === undefined) continue
      if (k === 'predictions') state.predictions = snapshot[k]
      else if (k === 'status') setStatus(snapshot[k])
      else state[k] = snapshot[k]
    }
    if (Array.isArray(snapshot.points)) state.points = snapshot.points
    else if (snapshot.step !== undefined && snapshot.loss !== undefined) {
      state.points = state.points.filter(p => p.step < state.step)
      if (state.step > 0) state.points.push({ step: state.step, loss: snapshot.loss })
    }
    if (snapshot.log) {
      log(snapshot.log)
      if (/failed|error|device lost/i.test(snapshot.log)) {
        const note = $('#control-note')
        if (note) note.textContent = snapshot.log
      }
    }
    render()
  },
  state,
}
}
