/* Crowd-v1.7 backward pass for the browser WebGPU backend. */
{
const V17 = window.CrowdGPTWebGPUV17
const K = window.CrowdGPTWebGPUKernels.Kernels
const FWD = window.CrowdGPTWebGPUForward
const MDL = window.CrowdGPTWebGPUModel

const SHADERS = {
v17_rmsnorm_b: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32, eps: f32, p2: f32, p3: f32, p4: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> gradY: array<f32>;
@group(0) @binding(4) var<storage, read_write> gradX: array<f32>;
@group(0) @binding(5) var<storage, read_write> invs: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.dim;
  var s = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) { let v = x[base + i]; s = s + v * v; }
  sh[tid] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(sh[0] / f32(p.dim) + p.eps);
  workgroupBarrier();
  var dot = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) {
    dot = dot + gradY[base + i] * gamma[i] * x[base + i];
  }
  sh[tid] = dot;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let dotAll = sh[0];
  if (tid == 0u) { invs[row] = inv; }
  let inv3 = inv * inv * inv;
  for (var i = tid; i < p.dim; i = i + 256u) {
    gradX[base + i] = gamma[i] * gradY[base + i] * inv - inv3 * x[base + i] * dotAll / f32(p.dim);
  }
}`,
v17_rmsnorm_gamma: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gradY: array<f32>;
@group(0) @binding(3) var<storage, read> invs: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgamma: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (idx >= p.dim) { return; }
  var dg = 0.0;
  for (var r = 0u; r < p.rows; r = r + 1u) {
    dg = dg + gradY[r * p.dim + idx] * x[r * p.dim + idx] * invs[r];
  }
  dgamma[idx] = dg;
}`,
v17_l2norm_b: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32, eps: f32, p2: f32, p3: f32, p4: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gradY: array<f32>;
@group(0) @binding(3) var<storage, read_write> gradX: array<f32>;
var<workgroup> sh: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.dim;
  var s = 0.0;
  for (var i = tid; i < p.dim; i = i + 128u) { let v = x[base + i]; s = s + v * v; }
  sh[tid] = s;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let nrm = sqrt(sh[0]);
  workgroupBarrier();
  let inv = 1.0 / max(nrm, p.eps);
  var dot = 0.0;
  for (var i = tid; i < p.dim; i = i + 128u) { dot = dot + gradY[base + i] * x[base + i]; }
  sh[tid] = dot;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let dotAll = sh[0];
  let inv3 = inv * inv * inv;
  for (var i = tid; i < p.dim; i = i + 128u) {
    if (nrm <= p.eps) { gradX[base + i] = gradY[base + i] * inv; }
    else { gradX[base + i] = gradY[base + i] * inv - inv3 * x[base + i] * dotAll; }
  }
}`,
v17_rope_b: `
struct P { n: u32, gridX: u32, heads: u32, half: u32, hd: u32, seq: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cosv: array<f32>;
@group(0) @binding(2) var<storage, read> sinv: array<f32>;
@group(0) @binding(3) var<storage, read> gradY: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let d = i % p.half;
  let h = (i / p.half) % p.heads;
  let tok = i / (p.half * p.heads);
  let pos = tok % p.seq;
  let base = (tok * p.heads + h) * p.hd;
  let c = cosv[pos * p.half + d];
  let s = sinv[pos * p.half + d];
  let a = gradY[base + 2u * d];
  let b = gradY[base + 2u * d + 1u];
  out[base + 2u * d] = a * c + b * s;
  out[base + 2u * d + 1u] = -a * s + b * c;
}`,
v17_cez_b: `
struct P { rows: u32, cols: u32, gridX: u32, zWeight: f32, scale: f32, p5: f32, p6: f32, p7: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> dlogits: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;
  let tgt = targets[row];
  if (tgt == 0xFFFFFFFFu) {
    for (var i = tid; i < p.cols; i = i + 256u) { dlogits[base + i] = 0.0; }
    return;
  }
  var mx = -3.402823e38;
  for (var i = tid; i < p.cols; i = i + 256u) { mx = max(mx, logits[base + i]); }
  sh[tid] = mx;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); }
    workgroupBarrier();
  }
  let rowMax = sh[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = tid; i < p.cols; i = i + 256u) { sum = sum + exp(logits[base + i] - rowMax); }
  sh[tid] = sum;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let denom = sh[0];
  let logZ = rowMax + log(denom);
  let factor = 1.0 + 2.0 * p.zWeight * logZ;
  for (var i = tid; i < p.cols; i = i + 256u) {
    var grad = factor * exp(logits[base + i] - rowMax) / denom;
    if (i == tgt) { grad = grad - 1.0; }
    dlogits[base + i] = p.scale * grad;
  }
}`,
v17_rowsum: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (idx >= p.dim) { return; }
  var s = 0.0;
  for (var r = 0u; r < p.rows; r = r + 1u) { s = s + x[r * p.dim + idx]; }
  out[idx] = s;
}`,
v17_concat_b: `
struct P { n: u32, gridX: u32, dim: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> din: array<f32>;
@group(0) @binding(2) var<storage, read_write> da: array<f32>;
@group(0) @binding(3) var<storage, read_write> db: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (idx >= p.n) { return; }
  let row = idx / p.dim;
  let col = idx % p.dim;
  da[idx] = din[row * (2u * p.dim) + col];
  db[idx] = din[row * (2u * p.dim) + p.dim + col];
}`,
v17_add_into: `
struct P { n: u32, dstOff: u32, srcOff: u32, alpha: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let i = id.x + id.y * (nw.x * 64u);
  if (i >= p.n) { return; }
  dst[p.dstOff + i] = dst[p.dstOff + i] + p.alpha * src[p.srcOff + i];
}`,
v17_sub: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  out[i] = a[i] - b[i];
}`,
v17_dot: `
struct P { n: u32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var s = 0.0;
  for (var i = tid; i < p.n; i = i + 256u) { s = s + a[i] * b[i]; }
  sh[tid] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  if (tid == 0u) { out[0] = sh[0]; }
}`,
v17_film: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> base: array<f32>;
@group(0) @binding(2) var<storage, read> film: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  out[i] = base[i] * (1.0 + film[i]);
}`,
v17_film_b: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> dgamma: array<f32>;
@group(0) @binding(2) var<storage, read> base: array<f32>;
@group(0) @binding(3) var<storage, read> film: array<f32>;
@group(0) @binding(4) var<storage, read_write> dbase: array<f32>;
@group(0) @binding(5) var<storage, read_write> dfilm: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let g = dgamma[i];
  dbase[i] = g * (1.0 + film[i]);
  dfilm[i] = g * base[i];
}`,
v17_delta_b: `
struct P { batch: u32, seq: u32, nh: u32, hd: u32, inner: u32, chunk: u32, nChunks: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read> dO: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<storage, read> extCkpt: array<f32>;
var<workgroup> sh0: array<f32, 128>;
var<workgroup> sh1: array<f32, 128>;
var<workgroup> sh2: array<f32, 128>;
var<workgroup> sh3: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let hd = p.hd;
  let matSize = hd * hd;
  let widHead = wid.x;
  let b = widHead / p.nh;
  let h = widHead % p.nh;
  let tokens = p.batch * p.seq;
  let decStride = tokens * p.nh;
  let extCkptBase = widHead * p.nChunks * matSize;
  let inner = p.inner;
  let tokInner = tokens * inner;
  let outDqOff = 0u;
  let outDkOff = ((tokInner + 63u) / 64u) * 64u;
  let outDvOff = ((outDkOff + tokInner + 63u) / 64u) * 64u;
  let outDaOff = ((outDvOff + tokInner + 63u) / 64u) * 64u;
  let outDbOff = ((outDaOff + tokens * p.nh + 63u) / 64u) * 64u;
  let headStride = (p.nChunks + p.chunk + 2u) * matSize;
  let sBase = widHead * headStride;
  let ckptBase = sBase;
  let saveBase = ckptBase + p.nChunks * matSize;
  let dBase = saveBase + p.chunk * matSize;
  let stBase = dBase + matSize;

  // Forward pass: save state at the start of each chunk.
  if (p.pad == 0u) {
    if (tid < hd) {
      let col = tid;
      for (var r = 0u; r < hd; r = r + 1u) { scratch[stBase + r * hd + col] = 0.0; }
      for (var c = 0u; c < p.nChunks; c = c + 1u) {
        let cstart = c * p.chunk;
        let clen = min(p.chunk, p.seq - cstart);
        for (var r = 0u; r < hd; r = r + 1u) {
          scratch[ckptBase + c * matSize + r * hd + col] = scratch[stBase + r * hd + col];
        }
        for (var lt = 0u; lt < clen; lt = lt + 1u) {
          let t = cstart + lt;
          let tok = b * p.seq + t;
          let hi = tok * p.nh + h;
          let decay = decPack[hi];
          let bt = decPack[decStride + hi];
          let qb = tok * inner + h * hd;
          var pred = 0.0;
          for (var r = 0u; r < hd; r = r + 1u) {
            pred = pred + k[qb + r] * scratch[stBase + r * hd + col];
          }
          let err = bt * (v[qb + col] - decay * pred);
          for (var r = 0u; r < hd; r = r + 1u) {
            let idx = stBase + r * hd + col;
            scratch[idx] = decay * scratch[idx] + k[qb + r] * err;
          }
        }
      }
    }
  }
  storageBarrier();
  workgroupBarrier();
  if (tid < hd) {
    for (var r = 0u; r < hd; r = r + 1u) { scratch[dBase + tid * hd + r] = 0.0; }
  }
  storageBarrier();
  workgroupBarrier();

  for (var cc = p.nChunks; cc > 0u; cc = cc - 1u) {
    let c = cc - 1u;
    let cstart = c * p.chunk;
    let clen = min(p.chunk, p.seq - cstart);
    if (tid < hd) {
      let col = tid;
      for (var r = 0u; r < hd; r = r + 1u) {
        if (p.pad == 0u) {
          scratch[stBase + r * hd + col] = scratch[ckptBase + c * matSize + r * hd + col];
        } else {
          scratch[stBase + r * hd + col] = extCkpt[extCkptBase + c * matSize + r * hd + col];
        }
      }
      for (var lt = 0u; lt < clen; lt = lt + 1u) {
        for (var r = 0u; r < hd; r = r + 1u) {
          scratch[saveBase + (lt * hd + r) * hd + col] = scratch[stBase + r * hd + col];
        }
        let t = cstart + lt;
        let tok = b * p.seq + t;
        let hi = tok * p.nh + h;
        let decay = decPack[hi];
        let bt = decPack[decStride + hi];
        let qb = tok * inner + h * hd;
        var pred = 0.0;
        for (var r = 0u; r < hd; r = r + 1u) {
          pred = pred + k[qb + r] * scratch[stBase + r * hd + col];
        }
        let err = bt * (v[qb + col] - decay * pred);
        for (var r = 0u; r < hd; r = r + 1u) {
          let idx = stBase + r * hd + col;
          scratch[idx] = decay * scratch[idx] + k[qb + r] * err;
        }
      }
    }
    storageBarrier();
    workgroupBarrier();
    for (var lti = clen; lti > 0u; lti = lti - 1u) {
      let lt = lti - 1u;
      let t = cstart + lt;
      let tok = b * p.seq + t;
      let hi = tok * p.nh + h;
      let decay = decPack[hi];
      let bt = decPack[decStride + hi];
      let qb = tok * inner + h * hd;
      if (tid < hd) {
        let col = tid;
        let do_c = dO[qb + col];
        var pred = 0.0;
        var Dk = 0.0;
        var qk = 0.0;
        var gsum = 0.0;
        for (var r = 0u; r < hd; r = r + 1u) {
          let Sp = scratch[saveBase + (lt * hd + r) * hd + col];
          let Dv = scratch[dBase + col * hd + r];
          let kr = k[qb + r];
          pred = pred + kr * Sp;
          Dk = Dk + Dv * kr;
          qk = qk + q[qb + r] * kr;
          let G = Dv + q[qb + r] * do_c;
          gsum = gsum + G * Sp;
        }
        let err = bt * (v[qb + col] - decay * pred);
        let berr = Dk + do_c * qk;
        sh0[col] = gsum;
        sh1[col] = err;
        sh2[col] = berr;
        sh3[col] = pred;
        out[outDvOff + qb + col] = bt * berr;
      }
      storageBarrier();
      workgroupBarrier();
      if (tid == 0u) {
        var sumG = 0.0;
        var sumBP = 0.0;
        var sumBV = 0.0;
        for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
          let berr = sh2[c2];
          sumG = sumG + sh0[c2];
          sumBP = sumBP + berr * sh3[c2];
          sumBV = sumBV + berr * (v[qb + c2] - decay * sh3[c2]);
        }
        let ddecay = sumG - bt * sumBP;
        let dbeta = sumBV;
        let dDecayDa = decPack[2u * decStride + hi];
        out[outDaOff + hi] = ddecay * dDecayDa;
        out[outDbOff + hi] = dbeta * bt * (1.0 - bt);
      }
      if (tid < hd) {
        let r = tid;
        let qr = q[qb + r];
        let kr = k[qb + r];
        var dq = 0.0;
        var dk = 0.0;
        for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
          let do_c = dO[qb + c2];
          let Sp = scratch[saveBase + (lt * hd + r) * hd + c2];
          let Dv = scratch[dBase + c2 * hd + r];
          let err = sh1[c2];
          let berr = sh2[c2];
          let Snew = decay * Sp + kr * err;
          dq = dq + do_c * Snew;
          let G = Dv + qr * do_c;
          dk = dk + G * err - bt * decay * berr * Sp;
          scratch[dBase + c2 * hd + r] = decay * G - kr * bt * decay * berr;
        }
        out[outDqOff + qb + r] = dq;
        out[outDkOff + qb + r] = dk;
      }
      storageBarrier();
      workgroupBarrier();
    }
  }
}`,
v17_delta_b_chunk: `
struct P { batch: u32, seq: u32, nh: u32, hd: u32, inner: u32, chunk: u32, nChunks: u32, cIndex: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read> dO: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<storage, read> extCkpt: array<f32>;
var<workgroup> sh0: array<f32, 128>;
var<workgroup> sh1: array<f32, 128>;
var<workgroup> sh2: array<f32, 128>;
var<workgroup> sh3: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let hd = p.hd;
  let matSize = hd * hd;
  let widHead = wid.x;
  let b = widHead / p.nh;
  let h = widHead % p.nh;
  let tokens = p.batch * p.seq;
  let decStride = tokens * p.nh;
  let extCkptBase = widHead * p.nChunks * matSize;
  let inner = p.inner;
  let tokInner = tokens * inner;
  let outDqOff = 0u;
  let outDkOff = ((tokInner + 63u) / 64u) * 64u;
  let outDvOff = ((outDkOff + tokInner + 63u) / 64u) * 64u;
  let outDaOff = ((outDvOff + tokInner + 63u) / 64u) * 64u;
  let outDbOff = ((outDaOff + tokens * p.nh + 63u) / 64u) * 64u;
  let headStride = (p.chunk + 2u) * matSize;
  let sBase = widHead * headStride;
  let saveBase = sBase;
  let dBase = saveBase + p.chunk * matSize;
  let stBase = dBase + matSize;
  let c = p.cIndex;
  let cstart = c * p.chunk;
  let clen = min(p.chunk, p.seq - cstart);

  if (tid < hd) {
    let col = tid;
    if (c == p.nChunks - 1u) {
      for (var r = 0u; r < hd; r = r + 1u) { scratch[dBase + col * hd + r] = 0.0; }
    }
    for (var r = 0u; r < hd; r = r + 1u) {
      scratch[stBase + r * hd + col] = extCkpt[extCkptBase + c * matSize + r * hd + col];
    }
    for (var lt = 0u; lt < clen; lt = lt + 1u) {
      for (var r = 0u; r < hd; r = r + 1u) {
        scratch[saveBase + (lt * hd + r) * hd + col] = scratch[stBase + r * hd + col];
      }
      let t = cstart + lt;
      let tok = b * p.seq + t;
      let hi = tok * p.nh + h;
      let decay = decPack[hi];
      let bt = decPack[decStride + hi];
      let qb = tok * inner + h * hd;
      var pred = 0.0;
      for (var r = 0u; r < hd; r = r + 1u) {
        pred = pred + k[qb + r] * scratch[stBase + r * hd + col];
      }
      let err = bt * (v[qb + col] - decay * pred);
      for (var r = 0u; r < hd; r = r + 1u) {
        let idx = stBase + r * hd + col;
        scratch[idx] = decay * scratch[idx] + k[qb + r] * err;
      }
    }
  }
  storageBarrier();
  workgroupBarrier();

  for (var lti = clen; lti > 0u; lti = lti - 1u) {
    let lt = lti - 1u;
    let t = cstart + lt;
    let tok = b * p.seq + t;
    let hi = tok * p.nh + h;
    let decay = decPack[hi];
    let bt = decPack[decStride + hi];
    let qb = tok * inner + h * hd;
    if (tid < hd) {
      let col = tid;
      let do_c = dO[qb + col];
      var pred = 0.0;
      var Dk = 0.0;
      var qk = 0.0;
      var gsum = 0.0;
      for (var r = 0u; r < hd; r = r + 1u) {
        let Sp = scratch[saveBase + (lt * hd + r) * hd + col];
        let Dv = scratch[dBase + col * hd + r];
        let kr = k[qb + r];
        pred = pred + kr * Sp;
        Dk = Dk + Dv * kr;
        qk = qk + q[qb + r] * kr;
        let G = Dv + q[qb + r] * do_c;
        gsum = gsum + G * Sp;
      }
      let err = bt * (v[qb + col] - decay * pred);
      let berr = Dk + do_c * qk;
      sh0[col] = gsum;
      sh1[col] = err;
      sh2[col] = berr;
      sh3[col] = pred;
      out[outDvOff + qb + col] = bt * berr;
    }
    storageBarrier();
    workgroupBarrier();
    if (tid == 0u) {
      var sumG = 0.0;
      var sumBP = 0.0;
      var sumBV = 0.0;
      for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
        let berr = sh2[c2];
        sumG = sumG + sh0[c2];
        sumBP = sumBP + berr * sh3[c2];
        sumBV = sumBV + berr * (v[qb + c2] - decay * sh3[c2]);
      }
      let ddecay = sumG - bt * sumBP;
      let dbeta = sumBV;
      let dDecayDa = decPack[2u * decStride + hi];
      out[outDaOff + hi] = ddecay * dDecayDa;
      out[outDbOff + hi] = dbeta * bt * (1.0 - bt);
    }
    if (tid < hd) {
      let r = tid;
      let qr = q[qb + r];
      let kr = k[qb + r];
      var dq = 0.0;
      var dk = 0.0;
      for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
        let do_c = dO[qb + c2];
        let Sp = scratch[saveBase + (lt * hd + r) * hd + c2];
        let Dv = scratch[dBase + c2 * hd + r];
        let err = sh1[c2];
        let berr = sh2[c2];
        let Snew = decay * Sp + kr * err;
        dq = dq + do_c * Snew;
        let G = Dv + qr * do_c;
        dk = dk + G * err - bt * decay * berr * Sp;
        scratch[dBase + c2 * hd + r] = decay * G - kr * bt * decay * berr;
      }
      out[outDqOff + qb + r] = dq;
      out[outDkOff + qb + r] = dk;
    }
    storageBarrier();
    workgroupBarrier();
  }
}`,
v17_delta_b_shared: `
struct P { batch: u32, seq: u32, nh: u32, hd: u32, inner: u32, chunk: u32, nChunks: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read> dO: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
var<workgroup> mat: array<f32, 9312>;
var<workgroup> sh0: array<f32, 128>;
var<workgroup> sh1: array<f32, 128>;
var<workgroup> sh2: array<f32, 128>;
var<workgroup> sh3: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let hd = p.hd;
  let stride = hd + 1u;
  let matSize = hd * hd;
  let matStrideLen = hd * stride;
  let widHead = wid.x;
  let b = widHead / p.nh;
  let h = widHead % p.nh;
  let tokens = p.batch * p.seq;
  let decStride = tokens * p.nh;
  let inner = p.inner;
  let tokInner = tokens * inner;
  let outDqOff = 0u;
  let outDkOff = ((tokInner + 63u) / 64u) * 64u;
  let outDvOff = ((outDkOff + tokInner + 63u) / 64u) * 64u;
  let outDaOff = ((outDvOff + tokInner + 63u) / 64u) * 64u;
  let outDbOff = ((outDaOff + tokens * p.nh + 63u) / 64u) * 64u;
  let headStride = (p.nChunks + p.chunk) * matSize + matStrideLen;
  let sBase = widHead * headStride;
  let ckptBase = sBase;
  let saveBase = ckptBase + p.nChunks * matSize;
  let carryBase = saveBase + p.chunk * matSize;

  if (tid < hd) {
    let col = tid;
    for (var r = 0u; r < hd; r = r + 1u) { mat[r * stride + col] = 0.0; }
    for (var c = 0u; c < p.nChunks; c = c + 1u) {
      let cstart = c * p.chunk;
      let clen = min(p.chunk, p.seq - cstart);
      for (var r = 0u; r < hd; r = r + 1u) {
        scratch[ckptBase + c * matSize + r * hd + col] = mat[r * stride + col];
      }
      for (var lt = 0u; lt < clen; lt = lt + 1u) {
        let t = cstart + lt;
        let tok = b * p.seq + t;
        let hi = tok * p.nh + h;
        let decay = decPack[hi];
        let bt = decPack[decStride + hi];
        let qb = tok * inner + h * hd;
        var pred = 0.0;
        for (var r = 0u; r < hd; r = r + 1u) {
          pred = pred + k[qb + r] * mat[r * stride + col];
        }
        let err = bt * (v[qb + col] - decay * pred);
        for (var r = 0u; r < hd; r = r + 1u) {
          let idx = r * stride + col;
          mat[idx] = decay * mat[idx] + k[qb + r] * err;
        }
      }
    }
  }
  storageBarrier();
  workgroupBarrier();

  for (var cc = p.nChunks; cc > 0u; cc = cc - 1u) {
    let c = cc - 1u;
    let cstart = c * p.chunk;
    let clen = min(p.chunk, p.seq - cstart);
    if (tid < hd) {
      let col = tid;
      for (var r = 0u; r < hd; r = r + 1u) {
        mat[r * stride + col] = scratch[ckptBase + c * matSize + r * hd + col];
      }
      for (var lt = 0u; lt < clen; lt = lt + 1u) {
        for (var r = 0u; r < hd; r = r + 1u) {
          scratch[saveBase + (lt * hd + r) * hd + col] = mat[r * stride + col];
        }
        let t = cstart + lt;
        let tok = b * p.seq + t;
        let hi = tok * p.nh + h;
        let decay = decPack[hi];
        let bt = decPack[decStride + hi];
        let qb = tok * inner + h * hd;
        var pred = 0.0;
        for (var r = 0u; r < hd; r = r + 1u) {
          pred = pred + k[qb + r] * mat[r * stride + col];
        }
        let err = bt * (v[qb + col] - decay * pred);
        for (var r = 0u; r < hd; r = r + 1u) {
          let idx = r * stride + col;
          mat[idx] = decay * mat[idx] + k[qb + r] * err;
        }
      }
      if (c == p.nChunks - 1u) {
        for (var r = 0u; r < hd; r = r + 1u) { mat[r * stride + col] = 0.0; }
      } else {
        for (var r = 0u; r < hd; r = r + 1u) {
          mat[r * stride + col] = scratch[carryBase + r * stride + col];
        }
      }
    }
    storageBarrier();
    workgroupBarrier();
    for (var lti = clen; lti > 0u; lti = lti - 1u) {
      let lt = lti - 1u;
      let t = cstart + lt;
      let tok = b * p.seq + t;
      let hi = tok * p.nh + h;
      let decay = decPack[hi];
      let bt = decPack[decStride + hi];
      let qb = tok * inner + h * hd;
      if (tid < hd) {
        let col = tid;
        let do_c = dO[qb + col];
        var pred = 0.0;
        var Dk = 0.0;
        var qk = 0.0;
        var gsum = 0.0;
        for (var r = 0u; r < hd; r = r + 1u) {
          let Sp = scratch[saveBase + (lt * hd + r) * hd + col];
          let Dv = mat[r * stride + col];
          let kr = k[qb + r];
          pred = pred + kr * Sp;
          Dk = Dk + Dv * kr;
          qk = qk + q[qb + r] * kr;
          let G = Dv + q[qb + r] * do_c;
          gsum = gsum + G * Sp;
        }
        let err = bt * (v[qb + col] - decay * pred);
        let berr = Dk + do_c * qk;
        sh0[col] = gsum;
        sh1[col] = err;
        sh2[col] = berr;
        sh3[col] = pred;
        out[outDvOff + qb + col] = bt * berr;
      }
      storageBarrier();
      workgroupBarrier();
      if (tid == 0u) {
        var sumG = 0.0;
        var sumBP = 0.0;
        var sumBV = 0.0;
        for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
          let berr = sh2[c2];
          sumG = sumG + sh0[c2];
          sumBP = sumBP + berr * sh3[c2];
          sumBV = sumBV + berr * (v[qb + c2] - decay * sh3[c2]);
        }
        let ddecay = sumG - bt * sumBP;
        let dbeta = sumBV;
        let dDecayDa = decPack[2u * decStride + hi];
        out[outDaOff + hi] = ddecay * dDecayDa;
        out[outDbOff + hi] = dbeta * bt * (1.0 - bt);
      }
      if (tid < hd) {
        let r = tid;
        let qr = q[qb + r];
        let kr = k[qb + r];
        var dq = 0.0;
        var dk = 0.0;
        for (var c2 = 0u; c2 < hd; c2 = c2 + 1u) {
          let do_c = dO[qb + c2];
          let Sp = scratch[saveBase + (lt * hd + r) * hd + c2];
          let Dv = mat[r * stride + c2];
          let err = sh1[c2];
          let berr = sh2[c2];
          let Snew = decay * Sp + kr * err;
          dq = dq + do_c * Snew;
          let G = Dv + qr * do_c;
          dk = dk + G * err - bt * decay * berr * Sp;
          mat[r * stride + c2] = decay * G - kr * bt * decay * berr;
        }
        out[outDqOff + qb + r] = dq;
        out[outDkOff + qb + r] = dk;
      }
      storageBarrier();
      workgroupBarrier();
    }
    if (tid < hd) {
      let col = tid;
      for (var r = 0u; r < hd; r = r + 1u) {
        scratch[carryBase + r * stride + col] = mat[r * stride + col];
      }
    }
  }
}`,
}

if (V17 && V17.SHADERS) Object.assign(V17.SHADERS, SHADERS)

const linearGrid = (n, threads = 64) => {
  const groups = Math.ceil(n / threads)
  const x = Math.min(65535, Math.max(1, groups))
  return [x, Math.ceil(groups / x)]
}
const rowGrid = (rows) => {
  const x = Math.min(65535, Math.max(1, rows))
  return [x, Math.ceil(rows / x)]
}

if (K && !K.prototype._v17BackwardPatched) {
  K.prototype.v17RmsNormBackward = async function(x, gamma, dy, rows, dim, eps = 1e-6) {
    const dx = this.empty([rows, dim])
    const invs = this.empty([rows])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g[0]], [12, 'u32', 0],
      [16, 'f32', eps], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_rmsnorm_b', [p, x, gamma, dy, dx, invs], g)
    p.destroy()
    const dgamma = this.empty([dim])
    const g2 = linearGrid(dim, 64)
    const p2 = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g2[0]], [12, 'u32', 0]], 16)
    await this._run('v17_rmsnorm_gamma', [p2, x, dy, invs, dgamma], g2)
    p2.destroy()
    invs.destroy()
    return { dx, dgamma }
  }
  K.prototype.v17L2NormBackward = async function(x, dy, rows, dim, eps = 1e-6) {
    const dx = this.empty([rows, dim])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g[0]], [12, 'u32', 0],
      [16, 'f32', eps], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_l2norm_b', [p, x, dy, dx], g)
    p.destroy()
    return dx
  }
  K.prototype.v17RopeBackward = async function(dy, cos, sin, tokens, heads, seq, hd) {
    const out = this.empty(dy.shape)
    const half = hd / 2
    const n = tokens * heads * half
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', heads], [12, 'u32', half],
      [16, 'u32', hd], [20, 'u32', seq], [24, 'u32', 0], [28, 'u32', 0]], 32)
    await this._run('v17_rope_b', [p, cos, sin, dy, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17CezBackward = async function(logits, targets, rows, cols, zWeight, scale) {
    const out = this.empty([rows, cols])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols], [8, 'u32', g[0]],
      [12, 'f32', zWeight], [16, 'f32', scale], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_cez_b', [p, logits, targets, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17RowSum = async function(x, rows, dim) {
    const out = this.empty([dim])
    const g = linearGrid(dim, 64)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g[0]], [12, 'u32', 0]], 16)
    await this._run('v17_rowsum', [p, x, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17ConcatBackward = async function(din, rows, dim) {
    const da = this.empty([rows, dim])
    const db = this.empty([rows, dim])
    const n = rows * dim
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', dim], [12, 'u32', 0]], 16)
    await this._run('v17_concat_b', [p, din, da, db], g)
    p.destroy()
    return { da, db }
  }
  K.prototype.v17AddInto = async function(dst, dstOffset, src, srcOffset, n, alpha = 1) {
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', dstOffset], [8, 'u32', srcOffset], [12, 'f32', alpha]], 16)
    await this._run('v17_add_into', [p, dst, src], g)
    p.destroy()
    return dst
  }
  K.prototype.v17Sub = async function(a, b, n) {
    const out = this.empty([n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_sub', [p, a, b, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17Dot = async function(a, b, n) {
    const out = this.empty([1])
    const p = this._uniform([[0, 'u32', n], [4, 'u32', 0], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_dot', [p, a, b, out], [1])
    p.destroy()
    return out
  }
  K.prototype.v17FilmApply = async function(base, film, n) {
    const out = this.empty([n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_film', [p, base, film, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17FilmChain = async function(dgamma, base, film, n) {
    const dbase = this.empty([n])
    const dfilm = this.empty([n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_film_b', [p, dgamma, base, film, dbase, dfilm], g)
    p.destroy()
    return { dbase, dfilm }
  }
  K.prototype.v17DeltaNetBackward = async function(qn, kn, v, alpha, beta, dO, batch, seq, nh, hd, chunkSize, cachedCkpts = null) {
    const tokens = batch * seq
    const inner = nh * hd
    const heads = batch * nh
    const chunk = Math.max(1, Math.min(seq, Math.floor(chunkSize || 64)))
    const nChunks = Math.ceil(seq / chunk)
    const matSize = hd * hd
    const sharedBytes = Number(this.device?.limits?.maxComputeWorkgroupStorageSize || 0)
    const useShared = !cachedCkpts && window.__v17UseShared === true && hd <= 96 && sharedBytes >= 39296
    const scratchFloats = useShared
      ? heads * ((nChunks + chunk) * matSize + hd * (hd + 1))
      : heads * (nChunks + chunk + 2) * matSize
    const align64 = (n) => Math.ceil(n / 64) * 64
    const outDkOff = align64(tokens * inner)
    const outDvOff = align64(outDkOff + tokens * inner)
    const outDaOff = align64(outDvOff + tokens * inner)
    const outDbOff = align64(outDaOff + tokens * nh)
    const outFloats = align64(outDbOff + tokens * nh)
    const scratch = this.empty([scratchFloats])
    const outOwner = this.empty([outFloats])
    const mk = (off, shape) => {
      const t = this.viewF32(outOwner, off, shape)
      t._owner = outOwner
      t.destroy = () => {}
      return t
    }
    const dq = mk(0, [tokens, inner])
    const dk = mk(outDkOff, [tokens, inner])
    const dv = mk(outDvOff, [tokens, inner])
    const dalpha = mk(outDaOff, [tokens, nh])
    const dbeta = mk(outDbOff, [tokens, nh])
    const decPack = await this.v17DecPack(alpha, beta, tokens * nh)
    const p = this._uniform([[0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', hd],
      [16, 'u32', inner], [20, 'u32', chunk], [24, 'u32', nChunks], [28, 'u32', cachedCkpts ? 1 : 0]], 32)
    const extCkpt = cachedCkpts || this.empty([1])
    if (useShared) {
      await this._run('v17_delta_b_shared', [p, qn, kn, v, decPack, dO, scratch, outOwner], [heads])
    } else {
      await this._run('v17_delta_b', [p, qn, kn, v, decPack, dO, scratch, outOwner, extCkpt], [heads])
    }
    if (!cachedCkpts) extCkpt.destroy()
    p.destroy()
    return { dq, dk, dv, dalpha, dbeta, owners: [scratch, outOwner, decPack] }
  }
  K.prototype.v17DeltaNetBackwardChunked = async function(qn, kn, v, alpha, beta, dO, batch, seq, nh, hd, chunkSize, cachedCkpts) {
    const tokens = batch * seq
    const inner = nh * hd
    const heads = batch * nh
    const chunk = Math.max(1, Math.min(seq, Math.floor(chunkSize || 256)))
    const nChunks = Math.ceil(seq / chunk)
    const matSize = hd * hd
    const scratchFloats = heads * (chunk + 2) * matSize
    const align64 = (n) => Math.ceil(n / 64) * 64
    const outDkOff = align64(tokens * inner)
    const outDvOff = align64(outDkOff + tokens * inner)
    const outDaOff = align64(outDvOff + tokens * inner)
    const outDbOff = align64(outDaOff + tokens * nh)
    const outFloats = align64(outDbOff + tokens * nh)
    const scratch = this.empty([scratchFloats])
    const outOwner = this.empty([outFloats])
    const mk = (off, shape) => {
      const t = this.viewF32(outOwner, off, shape)
      t._owner = outOwner
      t.destroy = () => {}
      return t
    }
    const dq = mk(0, [tokens, inner])
    const dk = mk(outDkOff, [tokens, inner])
    const dv = mk(outDvOff, [tokens, inner])
    const dalpha = mk(outDaOff, [tokens, nh])
    const dbeta = mk(outDbOff, [tokens, nh])
    const decPack = await this.v17DecPack(alpha, beta, tokens * nh)
    const p = this._uniform([[0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', hd],
      [16, 'u32', inner], [20, 'u32', chunk], [24, 'u32', nChunks], [28, 'u32', 0]], 32)
    const u32 = new Uint32Array(8)
    u32[0] = batch; u32[1] = seq; u32[2] = nh; u32[3] = hd
    u32[4] = inner; u32[5] = chunk; u32[6] = nChunks
    const run = await this._prepareRun('v17_delta_b_chunk', [p, qn, kn, v, decPack, dO, scratch, outOwner, cachedCkpts])
    for (let ci = nChunks - 1; ci >= 0; ci--) {
      u32[7] = ci
      this.device.queue.writeBuffer(p, 0, u32)
      this._submitPrepared(run, [heads])
    }
    p.destroy()
    return { dq, dk, dv, dalpha, dbeta, owners: [scratch, outOwner, decPack] }
  }
  K.prototype._v17BackwardPatched = true
}

function addSparseRow(map, row, values, offset, dim, scale = 1) {
  let dst = map.get(row)
  if (!dst) {
    dst = new Float32Array(dim)
    map.set(row, dst)
  }
  for (let d = 0; d < dim; d++) dst[d] += values[offset + d] * scale
}

async function readTensorF32(kernels, t) {
  const out = new Float32Array(t.length)
  if (t.offset) await kernels.readSlice(t.buffer, t.offset, out)
  else await kernels.readInto(t.buffer, out)
  return out
}
async function readScalar(kernels, t) {
  const a = await readTensorF32(kernels, t)
  return a[0]
}

function destroyCacheV17(cache) {
  if (!cache) return
  const seen = new Set()
  const kill = (t) => {
    if (!t || seen.has(t)) return
    seen.add(t)
    if (t._owner) return
    if (t.buffer && typeof t.buffer.destroy === 'function') { try { t.buffer.destroy() } catch {} }
  }
  for (const t of cache._alive || []) kill(t)
  kill(cache.cos); kill(cache.sin); kill(cache.preFinal); kill(cache.finalHidden)
  kill(cache.idsTensor); kill(cache.v0); kill(cache.x_entry)
  for (const lc of cache.layers || []) {
    for (const k of Object.keys(lc)) kill(lc[k])
  }
  for (const t of cache.loop_xprev || []) kill(t)
  cache._alive = []
  cache.layers = []
  cache.loop_xprev = []
}

async function backward(kernels, weights, cache, opts = {}) {
  const cfg = opts.config || MDL.configFromMeta(opts.meta) || MDL.CONFIG
  if (!cfg || cfg.architecture !== 'CrowdV17') throw new Error('Crowd-v1.7 config missing')
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const batch = cache.batch, seq = cache.seq, tokens = cache.tokens
  const dim = cfg.dim, nh = cfg.nHeads, nkv = cfg.nKvHeads, hd = cfg.headDim
  const inner = nh * hd, mlp = cfg.mlpHidden, vocab = cfg.vocabSize
  const eps = cfg.rmsNormEps || 1e-6
  const maxLoops = cfg.maxLoops || 3
  const numLoops = cfg.numLoops || 1
  const useEngram = Boolean(engramStore && opts.useEngram !== false && cfg.engramBuckets > 0)
  const engramDim = Number(cfg.engramDim || 512)
  const ids = Uint32Array.from(cache.ids)
  const targets = Uint32Array.from(cache.targets)
  const cos = cache.cos, sin = cache.sin
  const wte = modelStore.viewModel('embed_tokens.weight')
  const scaleAttn = 1 / Math.sqrt(hd)
  const bf16Grads = opts.bf16Grads !== false

  // A caller accumulating several rows or micro-steps passes its own maps, and every
  // gradient of this pass is added into them (the desktop client's loss.backward()).
  const grads = opts.grads || {}
  const wteRows = opts.wteRows || new Map()
  const engramRows = opts.engramRows || new Map()
  const temps = new Set()
  const filmGrads = new Map()
  const alphaGrads = new Map()
  const alphaGradTensors = new Map()
  const loopAlphaGrads = new Float32Array(maxLoops)
  let dLoopEmbFull = null
  let dv0Accum = null
  let succeeded = false
  let engramHashesCache = null

  const keep = (t) => { if (t) temps.add(t); return t }
  const drop = (t) => {
    if (!t || t._keep) return
    const had = temps.delete(t)
    if (had || !t._owner) { try { t.destroy() } catch {} }
  }
  const destroyUntracked = (t) => {
    if (!t) return
    temps.delete(t)
    if (t._owner) return
    try { t.destroy() } catch {}
  }
  const releaseCacheTensor = (t) => {
    if (!t) return
    if (cache._alive) cache._alive = cache._alive.filter(x => x !== t)
    if (cache.loop_xprev) cache.loop_xprev = cache.loop_xprev.map(x => x === t ? null : x)
    try { if (!t._owner) t.destroy() } catch {}
  }
  async function storeGrad(name, tensor) {
    if (!tensor) return null
    if (!bf16Grads) {
      if (grads[name]) {
        const sum = await kernels.add(tensor, grads[name])
        destroyUntracked(tensor)
        destroyUntracked(grads[name])
        sum._keep = true
        grads[name] = sum
        return sum
      }
      temps.delete(tensor)
      tensor._keep = true
      grads[name] = tensor
      return tensor
    }
    if (!grads[name]) {
      const packed = await kernels.packF32ToBf16(tensor)
      destroyUntracked(tensor)
      grads[name] = packed
      return packed
    }
    await kernels.addF32IntoBf16(grads[name], tensor)
    destroyUntracked(tensor)
    return grads[name]
  }
  async function addAlphaGrad(name, value) {
    alphaGrads.set(name, (alphaGrads.get(name) || 0) + value)
  }
  async function addAlphaGradTensor(name, tensor) {
    const cur = alphaGradTensors.get(name)
    if (!cur) {
      alphaGradTensors.set(name, keep(tensor))
      return
    }
    await kernels.v17AddInto(cur, 0, tensor, 0, 1, 1)
    tensor.destroy()
  }
  function accumulateFilmGrad(name, lp, dfilm) {
    let full = filmGrads.get(name)
    if (!full) {
      full = kernels.tensor(new Float32Array(maxLoops * dim), [maxLoops, dim])
      filmGrads.set(name, full)
    }
    kernels.copyInto(full, lp * dim, dfilm)
    try { dfilm.destroy() } catch {}
  }
  async function filmSliceFor(full, lp, dimN, kp) {
    const elemOff = lp * dimN
    if ((elemOff * 4) % 256 === 0) return kernels.viewF32(full, elemOff, [dimN])
    return kp(await kernels.v17SliceF32(full, elemOff, dimN))
  }
  async function rmsBackward(kp, x, dy, rows, dimN, normName, filmName, lp, pre) {
    let gammaEff = null
    let base = null
    let filmSlice = null
    let ownGamma = false
    const useFilm = Boolean(filmName && lp >= 0 && cfg.useLoopFilm)
    if (pre && pre.gammaEff) {
      gammaEff = pre.gammaEff
      base = pre.base
      filmSlice = pre.filmSlice
    } else if (useFilm) {
      base = await V17.normGamma(kernels, modelStore, normName, dimN)
      const filmFull = await V17.vecF32(kernels, modelStore, filmName, maxLoops * dimN)
      filmSlice = await filmSliceFor(filmFull, lp, dimN, kp)
      gammaEff = kp(await kernels.v17FilmApply(base, filmSlice, dimN))
      ownGamma = false
    } else {
      gammaEff = await V17.normGamma(kernels, modelStore, normName, dimN)
    }
    const res = await kernels.v17RmsNormBackward(x, gammaEff, dy, rows, dimN, eps)
    kp(res.dx)
    kp(res.dgamma)
    if (useFilm) {
      const ch = await kernels.v17FilmChain(res.dgamma, base, filmSlice, dimN)
      await storeGrad(normName, ch.dbase)
      accumulateFilmGrad(filmName, lp, ch.dfilm)
      drop(res.dgamma)
      if (ownGamma) drop(gammaEff)
    } else {
      await storeGrad(normName, res.dgamma)
    }
    return res.dx
  }

  async function ceBackwardChunks(hidden, tgtIds, rows, zWeight, scale, dWteF32, firstOverwrite, kp, chunkBytes) {
    const dHidden = kp(kernels.empty([rows, dim]))
    const rowBytes = dim * 4
    const aligned = (rowBytes % 256) === 0
    const chunkBytesN = Number(chunkBytes || 32 * 1024 * 1024)
    const rawChunk = Math.max(1, Math.floor(chunkBytesN / (vocab * 4)))
    let chunkTokens = rawChunk >= 64 ? Math.floor(rawChunk / 64) * 64 : rawChunk
    chunkTokens = Math.min(chunkTokens, 512)
    if (!aligned) chunkTokens = rows
    chunkTokens = Math.max(1, Math.min(rows, chunkTokens))
    let initialized = !firstOverwrite
    for (let start = 0; start < rows; start += chunkTokens) {
      const n = Math.min(chunkTokens, rows - start)
      const hiddenChunk = start === 0 ? hidden : kernels.viewF32(hidden, start * dim, [n, dim])
      const logits = kp(await kernels.matmulBf16B(hiddenChunk, wte, n, vocab, dim, { transposeB: true }))
      const tgtT = kp(kernels.u32Tensor(tgtIds.subarray(start, start + n)))
      const dlogits = kp(await kernels.v17CezBackward(logits, tgtT, n, vocab, zWeight, scale))
      const dHiddenChunk = kp(await kernels.matmulBf16BNT(dlogits, wte, n, dim, vocab))
      kernels.copyInto(dHidden, start * dim, dHiddenChunk)
      await kernels.matmul(dlogits, hiddenChunk, vocab, dim, n, {
        transposeA: true, accumulate: initialized, out: dWteF32,
      })
      initialized = true
      drop(logits); drop(tgtT); drop(dlogits); drop(dHiddenChunk)
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }
    return dHidden
  }

  async function backwardGQA(lc, prefix, loopIdx, dxOut, kp) {
    const x0 = lc.x0
    const useFilm1 = loopIdx >= 0 && cfg.useLoopFilm
    let g1Eff, baseGamma1 = null, filmSlice1 = null
    if (useFilm1) {
      baseGamma1 = await V17.normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
      const ff = await V17.vecF32(kernels, modelStore, prefix + 'loop_film_attn', maxLoops * dim)
      filmSlice1 = await filmSliceFor(ff, loopIdx, dim, kp)
      g1Eff = kp(await kernels.v17FilmApply(baseGamma1, filmSlice1, dim))
    } else {
      g1Eff = await V17.normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
    }
    const h = kp(await kernels.v17RmsNorm(x0, g1Eff, tokens, dim, eps))
    const Wq = modelStore.viewModel(prefix + 'q_proj.weight')
    const Wk = modelStore.viewModel(prefix + 'k_proj.weight')
    const Wv = modelStore.viewModel(prefix + 'v_proj.weight')
    const Wo = modelStore.viewModel(prefix + 'o_proj.weight')
    const Wgate = modelStore.viewModel(prefix + 'gate_proj.weight')
    const Wup = modelStore.viewModel(prefix + 'up_proj.weight')
    const Wdown = modelStore.viewModel(prefix + 'down_proj.weight')
    const q0 = kp(await kernels.matmulBf16B(h, Wq, tokens, inner, dim, { transposeB: true }))
    const k0 = kp(await kernels.matmulBf16B(h, Wk, tokens, nkv * hd, dim, { transposeB: true }))
    const v0p = kp(await kernels.matmulBf16B(h, Wv, tokens, nkv * hd, dim, { transposeB: true }))
    let q = q0, k = k0
    if (cfg.qkNorm) {
      const qg = await V17.normGamma(kernels, modelStore, prefix + 'q_norm.weight', hd)
      const kg = await V17.normGamma(kernels, modelStore, prefix + 'k_norm.weight', hd)
      q = kp(await kernels.v17RmsNorm(q0, qg, tokens * nh, hd, eps))
      k = kp(await kernels.v17RmsNorm(k0, kg, tokens * nkv, hd, eps))
    }
    const qr = kp(await kernels.v17Rope(q, cos, sin, tokens, nh, seq, hd))
    const kr = kp(await kernels.v17Rope(k, cos, sin, tokens, nkv, seq, hd))
    let v = v0p
    let isResidual = false
    let alphaF = null
    const v0 = cache.v0
    if (cfg.useValueResidual && v0 && !prefix.endsWith('entry_blocks.0.')) {
      isResidual = true
      alphaF = await V17.vecF32(kernels, modelStore, prefix + 'v_res_alpha', 1)
      v = kp(await kernels.v17VResMix(v0p, v0, alphaF, v0p.length))
    }
    const scores = kp(await kernels.attentionScores(qr, kr, batch, seq, nh, nkv, hd, scaleAttn))
    const probs = await kernels.v17SoftmaxInPlace(scores, batch * nh * seq, seq)
    const attended = kp(await kernels.attentionApply(probs, v, batch, seq, nh, nkv, hd))
    const proj = kp(await kernels.matmulBf16B(attended, Wo, tokens, dim, inner, { transposeB: true }))
    const x1 = kp(await kernels.add(x0, proj))
    drop(proj)
    const useFilm2 = loopIdx >= 0 && cfg.useLoopFilm
    let g2Eff, baseGamma2 = null, filmSlice2 = null
    if (useFilm2) {
      baseGamma2 = await V17.normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
      const ff = await V17.vecF32(kernels, modelStore, prefix + 'loop_film_mlp', maxLoops * dim)
      filmSlice2 = await filmSliceFor(ff, loopIdx, dim, kp)
      g2Eff = kp(await kernels.v17FilmApply(baseGamma2, filmSlice2, dim))
    } else {
      g2Eff = await V17.normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
    }
    const h2 = kp(await kernels.v17RmsNorm(x1, g2Eff, tokens, dim, eps))
    const gate = kp(await kernels.matmulBf16B(h2, Wgate, tokens, mlp, dim, { transposeB: true }))
    const up = kp(await kernels.matmulBf16B(h2, Wup, tokens, mlp, dim, { transposeB: true }))
    const act = kp(await kernels.silu(gate))
    const gated = kp(await kernels.mul(act, up))

    // MLP backward
    const d_gated = kp(await kernels.matmulBf16BNT(dxOut, Wdown, tokens, mlp, dim))
    await storeGrad(prefix + 'down_proj.weight', await kernels.matmul(dxOut, gated, dim, mlp, tokens, { transposeA: true }))
    const d_act = kp(await kernels.mul(d_gated, up))
    const d_up = kp(await kernels.mul(d_gated, act))
    const d_gate = kp(await kernels.siluBackward(d_act, gate))
    const d_h2_gate = kp(await kernels.matmulBf16BNT(d_gate, Wgate, tokens, dim, mlp))
    const d_h2_up = kp(await kernels.matmulBf16BNT(d_up, Wup, tokens, dim, mlp))
    await storeGrad(prefix + 'gate_proj.weight', await kernels.matmul(d_gate, h2, mlp, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'up_proj.weight', await kernels.matmul(d_up, h2, mlp, dim, tokens, { transposeA: true }))
    const d_h2 = kp(await kernels.add(d_h2_gate, d_h2_up))
    const d_x1_norm = await rmsBackward(kp, x1, d_h2, tokens, dim, prefix + 'norm2.weight',
      useFilm2 ? prefix + 'loop_film_mlp' : null, useFilm2 ? loopIdx : -1,
      useFilm2 ? { gammaEff: g2Eff, base: baseGamma2, filmSlice: filmSlice2 } : null)
    const d_x1_total = kp(await kernels.add(dxOut, d_x1_norm))
    drop(gated); drop(gate); drop(up); drop(act); drop(h2); drop(x1)

    // Attention output projection backward
    const d_attended = kp(await kernels.matmulBf16BNT(d_x1_total, Wo, tokens, inner, dim))
    await storeGrad(prefix + 'o_proj.weight', await kernels.matmul(d_x1_total, attended, dim, inner, tokens, { transposeA: true }))
    const d_probs = kp(await kernels.attentionProbsBackward(d_attended, v, batch, seq, nh, nkv, hd))
    const d_v = kp(await kernels.attentionVBackward(d_attended, probs, batch, seq, nh, nkv, hd))
    await kernels.v17SoftmaxBackwardInPlace(probs, d_probs, batch * nh * seq, seq)
    const d_scores = d_probs
    const d_qr = kp(await kernels.attentionQBackward(d_scores, kr, batch, seq, nh, nkv, hd, scaleAttn))
    const d_kr = kp(await kernels.attentionKBackward(d_scores, qr, batch, seq, nh, nkv, hd, scaleAttn))
    drop(probs); drop(d_probs)
    const d_q = kp(await kernels.v17RopeBackward(d_qr, cos, sin, tokens, nh, seq, hd))
    const d_k = kp(await kernels.v17RopeBackward(d_kr, cos, sin, tokens, nkv, seq, hd))
    let d_q0 = d_q, d_k0 = d_k
    if (cfg.qkNorm) {
      const qg = await V17.normGamma(kernels, modelStore, prefix + 'q_norm.weight', hd)
      const kg = await V17.normGamma(kernels, modelStore, prefix + 'k_norm.weight', hd)
      const qres = await kernels.v17RmsNormBackward(q0, qg, d_q, tokens * nh, hd, eps)
      kp(qres.dx); kp(qres.dgamma)
      await storeGrad(prefix + 'q_norm.weight', qres.dgamma)
      const kres = await kernels.v17RmsNormBackward(k0, kg, d_k, tokens * nkv, hd, eps)
      kp(kres.dx); kp(kres.dgamma)
      await storeGrad(prefix + 'k_norm.weight', kres.dgamma)
      d_q0 = qres.dx; d_k0 = kres.dx
    }
    const d_h_q = kp(await kernels.matmulBf16BNT(d_q0, Wq, tokens, dim, inner))
    const d_h_k = kp(await kernels.matmulBf16BNT(d_k0, Wk, tokens, dim, nkv * hd))
    await storeGrad(prefix + 'q_proj.weight', await kernels.matmul(d_q0, h, inner, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'k_proj.weight', await kernels.matmul(d_k0, h, nkv * hd, dim, tokens, { transposeA: true }))

    let d_v0p
    if (isResidual) {
      const gv = await kernels.v17VResGrad(d_v, alphaF, d_v.length)
      kp(gv.d0); kp(gv.d1)
      if (dv0Accum) await kernels.v17AddInto(dv0Accum, 0, gv.d1, 0, gv.d1.length, 1)
      d_v0p = gv.d0
      const ag = await kernels.v17VResAlphaGrad(d_v, v0, v0p, alphaF, d_v.length)
      await addAlphaGradTensor(prefix + 'v_res_alpha', ag)
    } else if (prefix.endsWith('entry_blocks.0.') && dv0Accum) {
      d_v0p = kp(await kernels.add(d_v, dv0Accum))
    } else {
      d_v0p = d_v
    }
    const d_h_v = kp(await kernels.matmulBf16BNT(d_v0p, Wv, tokens, dim, nkv * hd))
    await storeGrad(prefix + 'v_proj.weight', await kernels.matmul(d_v0p, h, nkv * hd, dim, tokens, { transposeA: true }))

    const d_h_sum = kp(await kernels.add(d_h_q, d_h_k))
    const d_h = kp(await kernels.add(d_h_sum, d_h_v))
    const d_x0_norm = await rmsBackward(kp, x0, d_h, tokens, dim, prefix + 'norm1.weight',
      useFilm1 ? prefix + 'loop_film_attn' : null, useFilm1 ? loopIdx : -1,
      useFilm1 ? { gammaEff: g1Eff, base: baseGamma1, filmSlice: filmSlice1 } : null)
    return await kernels.add(d_x1_total, d_x0_norm)
  }

  async function backwardDelta(lc, prefix, loopIdx, dxOut, kp) {
    const x0 = lc.x0
    const useFilm1 = loopIdx >= 0 && cfg.useLoopFilm
    let g1Eff, baseGamma1 = null, filmSlice1 = null
    if (useFilm1) {
      baseGamma1 = await V17.normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
      const ff = await V17.vecF32(kernels, modelStore, prefix + 'loop_film_attn', maxLoops * dim)
      filmSlice1 = await filmSliceFor(ff, loopIdx, dim, kp)
      g1Eff = kp(await kernels.v17FilmApply(baseGamma1, filmSlice1, dim))
    } else {
      g1Eff = await V17.normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
    }
    const h = kp(await kernels.v17RmsNorm(x0, g1Eff, tokens, dim, eps))
    const Wq = modelStore.viewModel(prefix + 'deltanet.q_proj.weight')
    const Wk = modelStore.viewModel(prefix + 'deltanet.k_proj.weight')
    const Wv = modelStore.viewModel(prefix + 'deltanet.v_proj.weight')
    const Wg = modelStore.viewModel(prefix + 'deltanet.g_proj.weight')
    const Walpha = modelStore.viewModel(prefix + 'deltanet.alpha_proj.weight')
    const Wbeta = modelStore.viewModel(prefix + 'deltanet.beta_proj.weight')
    const Wproj = modelStore.viewModel(prefix + 'deltanet.proj.weight')
    const Wgate = modelStore.viewModel(prefix + 'gate_proj.weight')
    const Wup = modelStore.viewModel(prefix + 'up_proj.weight')
    const Wdown = modelStore.viewModel(prefix + 'down_proj.weight')
    const qraw = kp(await kernels.matmulBf16B(h, Wq, tokens, inner, dim, { transposeB: true }))
    const kraw = kp(await kernels.matmulBf16B(h, Wk, tokens, inner, dim, { transposeB: true }))
    const vraw = kp(await kernels.matmulBf16B(h, Wv, tokens, inner, dim, { transposeB: true }))
    const graw = kp(await kernels.matmulBf16B(h, Wg, tokens, inner, dim, { transposeB: true }))
    const araw = kp(await kernels.matmulBf16B(h, Walpha, tokens, nh, dim, { transposeB: true }))
    const braw = kp(await kernels.matmulBf16B(h, Wbeta, tokens, nh, dim, { transposeB: true }))
    const abT = await V17.vecF32(kernels, modelStore, prefix + 'deltanet.alpha_proj.bias', nh)
    const bbT = await V17.vecF32(kernels, modelStore, prefix + 'deltanet.beta_proj.bias', nh)
    const alphaRaw = kp(await kernels.v17Bias(araw, abT, tokens, nh))
    const betaRaw = kp(await kernels.v17Bias(braw, bbT, tokens, nh))
    const qn = kp(await kernels.v17L2Norm(qraw, tokens * nh, hd, 1e-6))
    const kn = kp(await kernels.v17L2Norm(kraw, tokens * nh, hd, 1e-6))
    // Same 128-token slices as the forward, so no dispatch walks all 4096 tokens in one go.
    const o = kp(await kernels.v17DeltaNetChunked(qn, kn, vraw, alphaRaw, betaRaw, batch, seq, nh, hd, 128, false))
    const oNormW = await V17.normGamma(kernels, modelStore, prefix + 'deltanet.o_norm.weight', hd)
    const onorm = kp(await kernels.v17RmsNorm(o, oNormW, tokens * nh, hd, eps))
    const gout = kp(await kernels.silu(graw))
    const mul = kp(await kernels.mul(onorm, gout))
    const projAttn = kp(await kernels.matmulBf16B(mul, Wproj, tokens, dim, inner, { transposeB: true }))
    const xattn = kp(await kernels.add(x0, projAttn))
    drop(projAttn)
    const useFilm2 = loopIdx >= 0 && cfg.useLoopFilm
    let g2Eff, baseGamma2 = null, filmSlice2 = null
    if (useFilm2) {
      baseGamma2 = await V17.normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
      const ff = await V17.vecF32(kernels, modelStore, prefix + 'loop_film_mlp', maxLoops * dim)
      filmSlice2 = await filmSliceFor(ff, loopIdx, dim, kp)
      g2Eff = kp(await kernels.v17FilmApply(baseGamma2, filmSlice2, dim))
    } else {
      g2Eff = await V17.normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
    }
    const h2 = kp(await kernels.v17RmsNorm(xattn, g2Eff, tokens, dim, eps))
    const gate = kp(await kernels.matmulBf16B(h2, Wgate, tokens, mlp, dim, { transposeB: true }))
    const up = kp(await kernels.matmulBf16B(h2, Wup, tokens, mlp, dim, { transposeB: true }))
    const act = kp(await kernels.silu(gate))
    const gated = kp(await kernels.mul(act, up))

    // MLP backward
    const d_gated = kp(await kernels.matmulBf16BNT(dxOut, Wdown, tokens, mlp, dim))
    await storeGrad(prefix + 'down_proj.weight', await kernels.matmul(dxOut, gated, dim, mlp, tokens, { transposeA: true }))
    const d_act = kp(await kernels.mul(d_gated, up))
    const d_up = kp(await kernels.mul(d_gated, act))
    const d_gate = kp(await kernels.siluBackward(d_act, gate))
    const d_h2_gate = kp(await kernels.matmulBf16BNT(d_gate, Wgate, tokens, dim, mlp))
    const d_h2_up = kp(await kernels.matmulBf16BNT(d_up, Wup, tokens, dim, mlp))
    await storeGrad(prefix + 'gate_proj.weight', await kernels.matmul(d_gate, h2, mlp, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'up_proj.weight', await kernels.matmul(d_up, h2, mlp, dim, tokens, { transposeA: true }))
    const d_h2 = kp(await kernels.add(d_h2_gate, d_h2_up))
    const d_xattn_norm = await rmsBackward(kp, xattn, d_h2, tokens, dim, prefix + 'norm2.weight',
      useFilm2 ? prefix + 'loop_film_mlp' : null, useFilm2 ? loopIdx : -1,
      useFilm2 ? { gammaEff: g2Eff, base: baseGamma2, filmSlice: filmSlice2 } : null)
    const d_xattn_total = kp(await kernels.add(dxOut, d_xattn_norm))
    drop(gated); drop(gate); drop(up); drop(act); drop(h2); drop(xattn)

    // proj backward
    const d_mul = kp(await kernels.matmulBf16BNT(d_xattn_total, Wproj, tokens, inner, dim))
    await storeGrad(prefix + 'deltanet.proj.weight', await kernels.matmul(d_xattn_total, mul, dim, inner, tokens, { transposeA: true }))
    const d_onorm = kp(await kernels.mul(d_mul, gout))
    const d_gout = kp(await kernels.mul(d_mul, onorm))
    const d_graw = kp(await kernels.siluBackward(d_gout, graw))
    const onRes = await kernels.v17RmsNormBackward(o, oNormW, d_onorm, tokens * nh, hd, eps)
    kp(onRes.dx); kp(onRes.dgamma)
    await storeGrad(prefix + 'deltanet.o_norm.weight', onRes.dgamma)
    const deltaRes = lc.deltaCkpts
      ? await kernels.v17DeltaNetBackwardChunked(qn, kn, vraw, alphaRaw, betaRaw, onRes.dx,
          batch, seq, nh, hd, 128, lc.deltaCkpts)
      : await kernels.v17DeltaNetBackward(qn, kn, vraw, alphaRaw, betaRaw, onRes.dx,
          batch, seq, nh, hd, cfg.deltanetChunkSize || 64, null)
    for (const owner of deltaRes.owners) kp(owner)
    const d_qraw = kp(await kernels.v17L2NormBackward(qraw, deltaRes.dq, tokens * nh, hd, 1e-6))
    const d_kraw = kp(await kernels.v17L2NormBackward(kraw, deltaRes.dk, tokens * nh, hd, 1e-6))
    const d_alpha_bias = kp(await kernels.v17RowSum(deltaRes.dalpha, tokens, nh))
    const d_beta_bias = kp(await kernels.v17RowSum(deltaRes.dbeta, tokens, nh))
    await storeGrad(prefix + 'deltanet.alpha_proj.bias', d_alpha_bias)
    await storeGrad(prefix + 'deltanet.beta_proj.bias', d_beta_bias)

    const d_h_q = kp(await kernels.matmulBf16BNT(d_qraw, Wq, tokens, dim, inner))
    const d_h_k = kp(await kernels.matmulBf16BNT(d_kraw, Wk, tokens, dim, inner))
    const d_h_v = kp(await kernels.matmulBf16BNT(deltaRes.dv, Wv, tokens, dim, inner))
    const d_h_g = kp(await kernels.matmulBf16BNT(d_graw, Wg, tokens, dim, inner))
    const d_h_a = kp(await kernels.matmulBf16BNT(deltaRes.dalpha, Walpha, tokens, dim, nh))
    const d_h_b = kp(await kernels.matmulBf16BNT(deltaRes.dbeta, Wbeta, tokens, dim, nh))
    await storeGrad(prefix + 'deltanet.q_proj.weight', await kernels.matmul(d_qraw, h, inner, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'deltanet.k_proj.weight', await kernels.matmul(d_kraw, h, inner, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'deltanet.v_proj.weight', await kernels.matmul(deltaRes.dv, h, inner, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'deltanet.g_proj.weight', await kernels.matmul(d_graw, h, inner, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'deltanet.alpha_proj.weight', await kernels.matmul(deltaRes.dalpha, h, nh, dim, tokens, { transposeA: true }))
    await storeGrad(prefix + 'deltanet.beta_proj.weight', await kernels.matmul(deltaRes.dbeta, h, nh, dim, tokens, { transposeA: true }))
    let d_h = kp(await kernels.add(d_h_q, d_h_k))
    d_h = kp(await kernels.add(d_h, d_h_v))
    d_h = kp(await kernels.add(d_h, d_h_g))
    d_h = kp(await kernels.add(d_h, d_h_a))
    d_h = kp(await kernels.add(d_h, d_h_b))
    const d_x0_norm = await rmsBackward(kp, x0, d_h, tokens, dim, prefix + 'norm1.weight',
      useFilm1 ? prefix + 'loop_film_attn' : null, useFilm1 ? loopIdx : -1,
      useFilm1 ? { gammaEff: g1Eff, base: baseGamma1, filmSlice: filmSlice1 } : null)
    return await kernels.add(d_xattn_total, d_x0_norm)
  }

  async function backwardEngram(dx, kp) {
    if (!engramHashesCache) engramHashesCache = V17.engramHashes(ids, cfg.engramBuckets)
    const [h2i, h3i] = engramHashesCache
    const t2 = kp(kernels.u32Tensor(h2i))
    const t3 = kp(kernels.u32Tensor(h3i))
    const table = engramStore.viewEngram()
    const r2 = kp(await kernels.embeddingBf16(t2, table, tokens, engramDim))
    const r3 = kp(await kernels.embeddingBf16(t3, table, tokens, engramDim))
    const sum = kp(await kernels.add(r2, r3))
    const e = kp(await kernels.scale(sum, 0.5))
    const eg = await V17.normGamma(kernels, modelStore, 'engram.norm.weight', engramDim)
    const en = kp(await kernels.v17RmsNorm(e, eg, tokens, engramDim, eps))
    const Wproj = modelStore.viewModel('engram.proj.weight')
    const ep = kp(await kernels.matmulBf16B(en, Wproj, tokens, dim, engramDim, { transposeB: true }))
    const gateRaw = await V17.scalarBf16(kernels, modelStore, 'engram.gate')
    const gate = Math.tanh(gateRaw)
    const d_ep = kp(await kernels.scale(dx, gate))
    const dotT = kp(await kernels.v17Dot(dx, ep, dx.length))
    const dGate = await readScalar(kernels, dotT)
    await addAlphaGrad('engram.gate', dGate * (1 - gate * gate))
    await storeGrad('engram.proj.weight', await kernels.matmul(d_ep, en, dim, engramDim, tokens, { transposeA: true }))
    const d_en = kp(await kernels.matmulBf16BNT(d_ep, Wproj, tokens, engramDim, dim))
    const enRes = await kernels.v17RmsNormBackward(e, eg, d_en, tokens, engramDim, eps)
    kp(enRes.dx); kp(enRes.dgamma)
    await storeGrad('engram.norm.weight', enRes.dgamma)
    const deVals = await readTensorF32(kernels, enRes.dx)
    for (let i = 0; i < tokens; i++) {
      addSparseRow(engramRows, h2i[i], deVals, i * engramDim, engramDim, 0.5)
      addSparseRow(engramRows, h3i[i], deVals, i * engramDim, engramDim, 0.5)
    }
    return dx
  }

  try {
    const dWteF32 = keep(kernels.empty([vocab, dim]))
    const dFinal = keep(await ceBackwardChunks(cache.finalHidden, targets, tokens,
      cfg.zLossWeight || 0, 1 / tokens, dWteF32, true, keep, opts.chunkBytes))

    if ((cfg.mtpWeight || 0) > 0 && seq > 1) {
      const mtpTemps = []
      const mkp = (t) => { if (t) { temps.add(t); mtpTemps.push(t) } return t }
      try {
        const rows = seq - 1
        const hMtp = kernels.viewF32(cache.finalHidden, 0, [rows, dim])
        const nextIds = ids.subarray(1)
        const nextIdsT = mkp(kernels.u32Tensor(nextIds))
        const nextEmb = mkp(await V17.shiftedEmbedding(kernels, modelStore, nextIdsT, wte, rows, dim))
        const nhW = await V17.normGamma(kernels, modelStore, 'mtp_head.norm_h.weight', dim)
        const neW = await V17.normGamma(kernels, modelStore, 'mtp_head.norm_e.weight', dim)
        const nhOut = mkp(await kernels.v17RmsNorm(hMtp, nhW, rows, dim, eps))
        const neOut = mkp(await kernels.v17RmsNorm(nextEmb, neW, rows, dim, eps))
        const fused = mkp(await kernels.v17Concat(nhOut, neOut, rows, dim))
        const WprojM = modelStore.viewModel('mtp_head.proj.weight')
        const projM = mkp(await kernels.matmulBf16B(fused, WprojM, rows, dim, 2 * dim, { transposeB: true }))
        const plus = mkp(await kernels.add(hMtp, projM))
        const outNmW = await V17.normGamma(kernels, modelStore, 'mtp_head.out_norm.weight', dim)
        const mtpHidden = mkp(await kernels.v17RmsNorm(plus, outNmW, rows, dim, eps))
        const dMtpHidden = await ceBackwardChunks(mtpHidden, targets.subarray(1), rows, 0,
          (cfg.mtpWeight || 0) / rows, dWteF32, false, mkp, opts.chunkBytes)
        const outRes = await kernels.v17RmsNormBackward(plus, outNmW, dMtpHidden, rows, dim, eps)
        mkp(outRes.dx); mkp(outRes.dgamma)
        await storeGrad('mtp_head.out_norm.weight', outRes.dgamma)
        const dPlus = outRes.dx
        const dFused = mkp(await kernels.matmulBf16BNT(dPlus, WprojM, rows, 2 * dim, dim))
        await storeGrad('mtp_head.proj.weight', await kernels.matmul(dPlus, fused, dim, 2 * dim, rows, { transposeA: true }))
        const concatB = await kernels.v17ConcatBackward(dFused, rows, dim)
        mkp(concatB.da); mkp(concatB.db)
        const nhRes = await kernels.v17RmsNormBackward(hMtp, nhW, concatB.da, rows, dim, eps)
        mkp(nhRes.dx); mkp(nhRes.dgamma)
        await storeGrad('mtp_head.norm_h.weight', nhRes.dgamma)
        const neRes = await kernels.v17RmsNormBackward(nextEmb, neW, concatB.db, rows, dim, eps)
        mkp(neRes.dx); mkp(neRes.dgamma)
        await storeGrad('mtp_head.norm_e.weight', neRes.dgamma)
        const nMtpElems = rows * dim
        await kernels.v17AddInto(dFinal, 0, nhRes.dx, 0, nMtpElems, 1)
        await kernels.v17AddInto(dFinal, 0, dPlus, 0, nMtpElems, 1)
        const neVals = await readTensorF32(kernels, neRes.dx)
        for (let i = 0; i < rows; i++) addSparseRow(wteRows, nextIds[i], neVals, i * dim, dim, 1)
      } finally {
        for (const t of mtpTemps) drop(t)
      }
    }
    releaseCacheTensor(cache.finalHidden); cache.finalHidden = null
    await storeGrad('embed_tokens.weight', dWteF32)
    drop(dWteF32)

    const normW = await V17.normGamma(kernels, modelStore, 'norm.weight', dim)
    const normRes = await kernels.v17RmsNormBackward(cache.preFinal, normW, dFinal, tokens, dim, eps)
    const dPreFinal = keep(normRes.dx)
    await storeGrad('norm.weight', normRes.dgamma)
    drop(dFinal)
    releaseCacheTensor(cache.preFinal); cache.preFinal = null
    let dx = dPreFinal

    if (cfg.useValueResidual) {
      dv0Accum = keep(kernels.tensor(new Float32Array(tokens * nkv * hd)))
    }
    dLoopEmbFull = kernels.tensor(new Float32Array(maxLoops * dim), [maxLoops, dim])
    const loopAlphaRaw = await V17.readBf16Values(kernels, modelStore, 'loop_cond.loop_alpha', [maxLoops])
    let dxEntry = null

    const layers = cache.layers || []
    let li = layers.length - 1
    const expectLayer = (lc, kind, index, lp) => {
      if (!lc || lc.kind !== kind || lc.index !== index || (lp !== undefined && lc.lp !== lp)) {
        throw new Error(`v17 cache layer mismatch: expected ${kind} ${index} ${lp}, got ${lc && lc.kind} ${lc && lc.index} ${lc && lc.lp}`)
      }
    }
    async function runLayerBackward(lc, dxIn) {
      const local = []
      const kp = (t) => { if (t) { temps.add(t); local.push(t) } return t }
      let out = null
      try {
        let prefix
        if (lc.kind === 'entry') prefix = `entry_blocks.${lc.index}.`
        else if (lc.kind === 'exit') prefix = `exit_blocks.${lc.index}.`
        else prefix = `core_blocks.${lc.index}.`
        const isDN = lc.kind === 'core' && cfg.useDeltanet && ((lc.index + 1) % cfg.deltanetFullEvery !== 0)
        if (isDN) out = await backwardDelta(lc, prefix, lc.lp, dxIn, kp)
        else out = await backwardGQA(lc, prefix, lc.kind === 'core' ? lc.lp : -1, dxIn, kp)
      } finally {
        for (const t of local) drop(t)
      }
      return keep(out)
    }

    for (let ei = cfg.numExitLayers - 1; ei >= 0; ei--) {
      const lc = layers[li--]
      expectLayer(lc, 'exit', ei)
      const old = dx
      dx = await runLayerBackward(lc, old)
      drop(old)
      releaseCacheTensor(lc.x0); lc.x0 = null
      if (lc.deltaCkpts) { releaseCacheTensor(lc.deltaCkpts); lc.deltaCkpts = null }
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }

    for (let lp = numLoops - 1; lp >= 0; lp--) {
      for (let ci = cfg.numCoreLayers - 1; ci >= 0; ci--) {
        const lc = layers[li--]
        expectLayer(lc, 'core', ci, lp)
        const old = dx
        dx = await runLayerBackward(lc, old)
        drop(old)
        releaseCacheTensor(lc.x0); lc.x0 = null
        if (lc.deltaCkpts) { releaseCacheTensor(lc.deltaCkpts); lc.deltaCkpts = null }
        if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
        if (opts.yield) await opts.yield()
      }
      const embGrad = await kernels.v17RowSum(dx, tokens, dim)
      kernels.copyInto(dLoopEmbFull, lp * dim, embGrad)
      embGrad.destroy()
      if (lp > 0) {
        const alpha = 1 / (1 + Math.exp(-loopAlphaRaw[lp]))
        const xPrev = cache.loop_xprev && cache.loop_xprev[lp]
        if (!xPrev) throw new Error('v17 loop cache missing')
        const a = await kernels.scale(xPrev, alpha)
        const b = await kernels.scale(cache.x_entry, 1 - alpha)
        const mix = await kernels.add(a, b)
        a.destroy(); b.destroy()
        const loopNormW = await V17.normGamma(kernels, modelStore, 'loop_cond.loop_norm.weight', dim)
        const mixRes = await kernels.v17RmsNormBackward(mix, loopNormW, dx, tokens, dim, eps)
        mix.destroy()
        const dMix = mixRes.dx
        await storeGrad('loop_cond.loop_norm.weight', mixRes.dgamma)
        const diff = await kernels.v17Sub(xPrev, cache.x_entry, tokens * dim)
        const dotT = await kernels.v17Dot(dMix, diff, tokens * dim)
        const dAlpha = await readScalar(kernels, dotT)
        diff.destroy(); dotT.destroy()
        loopAlphaGrads[lp] += dAlpha * alpha * (1 - alpha)
        const dXPrev = await kernels.scale(dMix, alpha)
        const dEntryContribution = await kernels.scale(dMix, 1 - alpha)
        dMix.destroy()
        if (!dxEntry) {
          temps.add(dEntryContribution)
          dxEntry = dEntryContribution
        } else {
          await kernels.v17AddInto(dxEntry, 0, dEntryContribution, 0, tokens * dim, 1)
          dEntryContribution.destroy()
        }
        releaseCacheTensor(xPrev)
        drop(dx)
        dx = keep(dXPrev)
      } else {
        if (!dxEntry) {
          dxEntry = dx
          dx = null
        } else {
          await kernels.v17AddInto(dxEntry, 0, dx, 0, tokens * dim, 1)
          drop(dx)
          dx = null
        }
      }
    }
    await storeGrad('loop_cond.loop_emb', dLoopEmbFull)
    dLoopEmbFull = null
    await storeGrad('loop_cond.loop_alpha', kernels.tensor(loopAlphaGrads))
    dx = dxEntry
    dxEntry = null
    releaseCacheTensor(cache.x_entry); cache.x_entry = null

    const engramIdx = (cfg.engramLayer || 2) - 1
    for (let ei = cfg.numEntryLayers - 1; ei >= 0; ei--) {
      if (useEngram && ei === engramIdx) {
        const local = []
        const kp = (t) => { if (t) { temps.add(t); local.push(t) } return t }
        try {
          dx = await backwardEngram(dx, kp)
        } finally {
          for (const t of local) drop(t)
        }
      }
      const lc = layers[li--]
      expectLayer(lc, 'entry', ei)
      const old = dx
      dx = await runLayerBackward(lc, old)
      drop(old)
      releaseCacheTensor(lc.x0); lc.x0 = null
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }
    if (li !== -1) throw new Error(`v17 cache has ${li + 1} unmatched layers`)
    releaseCacheTensor(cache.v0); cache.v0 = null

    const dxVals = await readTensorF32(kernels, dx)
    for (let i = 0; i < tokens; i++) addSparseRow(wteRows, ids[i], dxVals, i * dim, dim, 1)
    drop(dx)

    for (const [name, val] of alphaGrads) {
      await storeGrad(name, kernels.tensor(new Float32Array([val]), [1]))
    }
    for (const [name, tensor] of alphaGradTensors) {
      await storeGrad(name, tensor)
    }
    alphaGradTensors.clear()
    for (const [name, full] of filmGrads) {
      await storeGrad(name, full)
    }
    filmGrads.clear()

    if (opts.destroyCache !== false) destroyCacheV17(cache)
    succeeded = true
    return { grads, wteRows, engramRows }
  } finally {
    for (const t of temps) {
      try { if (t && !t._owner && !t._keep) t.destroy() } catch {}
    }
    temps.clear()
    if (dLoopEmbFull) { try { dLoopEmbFull.destroy() } catch {} dLoopEmbFull = null }
    for (const full of filmGrads.values()) { try { full.destroy() } catch {} }
    filmGrads.clear()
    if (!succeeded) {
      if (opts.destroyCache !== false) destroyCacheV17(cache)
      for (const g of Object.values(grads)) {
        try { if (g && !g._owner) g.destroy() } catch {}
      }
    }
  }
}

window.CrowdGPTWebGPUV17 = Object.assign(window.CrowdGPTWebGPUV17 || {}, {
  backward, destroyCache: destroyCacheV17,
})
}
