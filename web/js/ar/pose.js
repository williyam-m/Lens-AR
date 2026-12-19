// Head pose for the live studio: the same canonical-face -> observed similarity fit the server uses
// (app/core/geometry.py), solved in closed form with Horn's quaternion method, plus temporal smoothing.
//
// Observed ("Q") space is the video pixel grid lifted to 3D: Q = (x*W, -y*H, -z*W), so it shares
// handedness with MediaPipe's canonical face model and Q = s*R*C + t.

// Landmarks that barely move with expression (identical to RIGID_IDS on the server).
export const RIGID_IDS = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 33, 133, 362, 263, 130, 359,
  127, 356, 234, 454, 162, 389, 21, 251, 54, 284, 116, 345, 123, 352, 50, 280, 103, 332, 67, 297];
export const R_IRIS_RING = [469, 470, 471, 472];
export const L_IRIS_RING = [474, 475, 476, 477];
export const IRIS_MM = 11.7;

/** Jacobi eigen-decomposition of a symmetric matrix (array of rows). Returns {values, vectors(cols)}. */
function jacobiEigen(A) {
  const n = A.length;
  const a = A.map((r) => r.slice());
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 24; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-30) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: a.map((r, i) => r[i]), vectors: v };
}

/**
 * Weighted least-squares similarity src -> dst (arrays of [x,y,z]).
 * Returns {s, q:[x,y,z,w], R (3x3 rows), t:[x,y,z]}.
 */
export function similarity(src, dst, w = null) {
  const n = src.length;
  const wt = w || new Array(n).fill(1);
  const W = wt.reduce((a, b) => a + b, 0);
  const ms = [0, 0, 0], md = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { ms[k] += wt[i] * src[i][k] / W; md[k] += wt[i] * dst[i][k] / W; }
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let varS = 0;
  for (let i = 0; i < n; i++) {
    const a = [src[i][0] - ms[0], src[i][1] - ms[1], src[i][2] - ms[2]];
    const b = [dst[i][0] - md[0], dst[i][1] - md[1], dst[i][2] - md[2]];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r][c] += wt[i] * a[r] * b[c];
    varS += wt[i] * (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  }
  const [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = S;
  const N = [
    [xx + yy + zz, yz - zy, zx - xz, xy - yx],
    [yz - zy, xx - yy - zz, xy + yx, zx + xz],
    [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
    [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
  ];
  const { values, vectors } = jacobiEigen(N);
  let best = 0;
  for (let i = 1; i < 4; i++) if (values[i] > values[best]) best = i;
  let [qw, qx, qy, qz] = [vectors[0][best], vectors[1][best], vectors[2][best], vectors[3][best]];
  const qn = Math.hypot(qw, qx, qy, qz); qw /= qn; qx /= qn; qy /= qn; qz /= qn;
  const R = quatToMat([qx, qy, qz, qw]);
  let num = 0;
  for (let i = 0; i < n; i++) {
    const a = [src[i][0] - ms[0], src[i][1] - ms[1], src[i][2] - ms[2]];
    const b = [dst[i][0] - md[0], dst[i][1] - md[1], dst[i][2] - md[2]];
    const ra = matVec(R, a);
    num += wt[i] * (ra[0] * b[0] + ra[1] * b[1] + ra[2] * b[2]);
  }
  const s = num / varS;
  const rms = matVec(R, ms);
  return { s, q: [qx, qy, qz, qw], R, t: [md[0] - s * rms[0], md[1] - s * rms[1], md[2] - s * rms[2]] };
}

/** Huber-reweighted fit so a few bad landmarks (blink, occlusion) cannot skew the pose. */
export function robustSimilarity(src, dst, iters = 2) {
  let sim = similarity(src, dst);
  for (let it = 0; it < iters; it++) {
    const res = src.map((p, i) => dist3(apply(sim, p), dst[i]));
    const med = [...res].sort((a, b) => a - b)[res.length >> 1];
    const sc = 1.4826 * med + 1e-6;
    sim = similarity(src, dst, res.map((r) => 1 / Math.max(1, r / (2 * sc))));
  }
  return sim;
}

export function quatToMat([x, y, z, w]) {
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}
export const matVec = (R, v) => [0, 1, 2].map((r) => R[r][0] * v[0] + R[r][1] * v[1] + R[r][2] * v[2]);
export const apply = (sim, p) => { const r = matVec(sim.R, p); return [sim.s * r[0] + sim.t[0], sim.s * r[1] + sim.t[1], sim.s * r[2] + sim.t[2]]; };
export function inverse(sim, p) {
  const d = [(p[0] - sim.t[0]) / sim.s, (p[1] - sim.t[1]) / sim.s, (p[2] - sim.t[2]) / sim.s];
  const R = sim.R; // R^T d
  return [R[0][0] * d[0] + R[1][0] * d[1] + R[2][0] * d[2], R[0][1] * d[0] + R[1][1] * d[1] + R[2][1] * d[2],
    R[0][2] * d[0] + R[1][2] * d[1] + R[2][2] * d[2]];
}
const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export function eulerDeg(R) {
  const yaw = Math.asin(Math.max(-1, Math.min(1, R[0][2]))) * 180 / Math.PI;
  const pitch = Math.atan2(R[1][2], R[2][2]) * 180 / Math.PI;
  const roll = Math.atan2(R[1][0], R[0][0]) * 180 / Math.PI;
  return { yaw, pitch, roll };
}

function slerp(a, b, t) {
  let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const bb = d < 0 ? b.map((v) => -v) : b; d = Math.abs(d);
  if (d > 0.9995) { const r = a.map((v, i) => v + (bb[i] - v) * t); const n = Math.hypot(...r); return r.map((v) => v / n); }
  const th = Math.acos(d), s = Math.sin(th);
  const ka = Math.sin((1 - t) * th) / s, kb = Math.sin(t * th) / s;
  return a.map((v, i) => ka * v + kb * bb[i]);
}

/**
 * Speed-adaptive smoothing (One-Euro style): heavy smoothing when the head is still (kills jitter),
 * light smoothing when it moves (no lag).
 */
export class PoseFilter {
  constructor() { this.state = null; }
  reset() { this.state = null; }
  update(sim, faceSizePx) {
    if (!this.state) { this.state = { ...sim }; return this.state; }
    const p = this.state;
    const moved = Math.hypot(sim.t[0] - p.t[0], sim.t[1] - p.t[1]) / Math.max(faceSizePx, 1);
    const dq = 1 - Math.abs(p.q[0] * sim.q[0] + p.q[1] * sim.q[1] + p.q[2] * sim.q[2] + p.q[3] * sim.q[3]);
    const a = Math.min(0.92, 0.22 + moved * 25 + dq * 400);
    const q = slerp(p.q, sim.q, a);
    this.state = {
      s: p.s + (sim.s - p.s) * a, q, R: quatToMat(q),
      t: p.t.map((v, i) => v + (sim.t[i] - v) * a),
    };
    return this.state;
  }
}

/** Running median - the face's metric scale is constant, so we can afford a long, outlier-proof window. */
export class RunningMedian {
  constructor(n = 45) { this.n = n; this.buf = []; }
  push(v) { if (Number.isFinite(v)) { this.buf.push(v); if (this.buf.length > this.n) this.buf.shift(); } return this.value; }
  get value() { if (!this.buf.length) return null; const s = [...this.buf].sort((a, b) => a - b); return s[s.length >> 1]; }
  reset() { this.buf = []; }
}
