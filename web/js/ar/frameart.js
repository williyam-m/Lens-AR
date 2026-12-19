// Parametric eyewear rasteriser for the live studio: shape x structure x material x colour -> RGBA
// front texture + lens mask, in true millimetres. JS port of app/core/frames.py::lens_outline so
// a design customised live renders identically on the server's photo-real path.

export const PPM = 8; // texture pixels per millimetre

export const SHAPES = ['round', 'oval', 'rectangle', 'square', 'wayfarer', 'aviator', 'cat-eye',
  'hexagon', 'panto', 'browline', 'geometric'];
export const RIMS = ['full', 'half', 'rimless'];
export const MATERIALS = ['acetate', 'tr90', 'metal', 'titanium'];
export const COLORS = [
  ['Gloss Black', '#17171a'], ['Tortoise', 'tortoise'], ['Havana Brown', '#4a2c17'],
  ['Crystal Clear', 'clear'], ['Navy Blue', '#16254d'], ['Wine Red', '#5e1626'],
  ['Gold', '#c9a14a'], ['Silver', '#b9bdc4'], ['Gunmetal', '#4d5259'], ['Rose Gold', '#c88d79'],
  ['Electric Blue', '#2a56b0'], ['Olive', '#3d4a2a'], ['Blush Pink', '#e48aa5'], ['Ruby Red', '#b8262f'],
  ['Pearl White', '#efefef'],
];

const SHAPE_PARAMS = {
  round: { n: 2.0 }, oval: { n: 2.35 }, rectangle: { n: 4.6 }, square: { n: 4.0 },
  wayfarer: { n: 3.4, taper: -0.14, top_flat: 0.18 }, aviator: { n: 2.25, taper: 0.24, drop: 0.10 },
  'cat-eye': { n: 2.7, taper: 0.12, lift: 0.30 }, hexagon: { sides: 6 }, panto: { n: 2.1, top_flat: 0.22 },
  browline: { n: 3.0, taper: -0.06, top_flat: 0.10 }, geometric: { sides: 8 },
};

const smooth = (e0, e1, x) => { const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };

/** Closed lens outline in mm, centred on the lens, +x towards the temple, +y up. */
export function lensOutline(shape, w, h, n = 120) {
  const p = SHAPE_PARAMS[shape] || SHAPE_PARAMS.oval;
  let xs = [], ys = [];
  if (p.sides) {
    const k = p.sides;
    const verts = [];
    for (let i = 0; i < k; i++) {
      const a = k === 6 ? (i + 0.5) * 2 * Math.PI / k : i * 2 * Math.PI / k + Math.PI / k;
      verts.push([Math.cos(a), Math.sin(a)]);
    }
    const mx = Math.max(...verts.map((v) => Math.abs(v[0]))), my = Math.max(...verts.map((v) => Math.abs(v[1])));
    verts.forEach((v) => { v[0] /= mx; v[1] /= my; });
    const per = Math.floor(n / k);
    for (let i = 0; i < k; i++) for (let j = 0; j < per; j++) {
      const t = j / per, a = verts[i], b = verts[(i + 1) % k];
      xs.push(a[0] * (1 - t) + b[0] * t); ys.push(a[1] * (1 - t) + b[1] * t);
    }
    // soften corners (5-tap circular moving average)
    const sm = (arr) => arr.map((_, i) => [-2, -1, 0, 1, 2].reduce((s, d) => s + arr[(i + d + arr.length) % arr.length], 0) / 5);
    xs = sm(xs); ys = sm(ys);
  } else {
    for (let i = 0; i < n; i++) {
      const th = (i / n) * 2 * Math.PI, c = Math.cos(th), s = Math.sin(th);
      xs.push(Math.sign(c) * Math.abs(c) ** (2 / p.n)); ys.push(Math.sign(s) * Math.abs(s) ** (2 / p.n));
    }
  }
  const pts = xs.map((x, i) => {
    let y = ys[i];
    const t = (y + 1) / 2;
    x *= 1 + (p.taper || 0) * (t - 0.5) * 2;
    if (p.top_flat && y > 0) y *= 1 - p.top_flat * Math.min(1, Math.abs(x));
    if (p.lift) y += p.lift * smooth(0.1, 1.0, x) * smooth(-0.4, 0.8, y);
    if (p.drop) y -= p.drop * smooth(-0.2, -1, x) * smooth(0, -1, y);
    return [x * w / 2, y * h / 2];
  });
  const ymax = Math.max(...pts.map((q) => q[1])), ymin = Math.min(...pts.map((q) => q[1]));
  pts.forEach((q) => { q[1] -= (ymax + ymin) / 2; });
  return pts;
}

export const rimWidth = (material, rim) => (rim === 'rimless' ? 0.8 : { acetate: 4.2, tr90: 3.4, metal: 1.5, titanium: 1.3 }[material]);
export const frameWidth = (d) => 2 * d.lens_w + d.bridge + 2 * rimWidth(d.material, d.rim) + 2;

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const rgba = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const shade = (c, k) => c.map((v) => Math.max(0, Math.min(255, Math.round(k > 0 ? v + (255 - v) * k : v * (1 + k)))));

/** Base colour used for temples and for recolouring; 'tortoise'/'clear' resolve to representative values. */
export function swatchRGB(color) {
  if (color === 'tortoise') return [92, 52, 24];
  if (color === 'clear') return [214, 220, 226];
  return hex(color);
}

function seeded(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

/**
 * Rasterise a design. Returns {front, lens, ppm, cy, width} where front/lens are canvases, cy is
 * the lens-centre row in texture pixels and width the hinge-to-hinge width in mm.
 */
export function drawFrame(d) {
  const r = rimWidth(d.material, d.rim);
  const W = frameWidth(d);
  const Hmm = d.lens_h + 2 * r + 12;
  const w = Math.round(W * PPM), h = Math.round(Hmm * PPM);
  const cx = w / 2, cy = h / 2;
  const front = Object.assign(document.createElement('canvas'), { width: w, height: h });
  const lens = Object.assign(document.createElement('canvas'), { width: w, height: h });
  const g = front.getContext('2d'), gl = lens.getContext('2d');
  const P = (x, y) => [cx + x * PPM, cy - y * PPM];
  const path = (ctx, pts, close = true) => {
    pts.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    if (close) ctx.closePath();
  };
  const base = swatchRGB(d.color);
  const clear = d.color === 'clear';
  const off = d.bridge / 2 + d.lens_w / 2;
  const lenses = [-1, 1].map((side) => {
    const inner = lensOutline(d.shape, d.lens_w, d.lens_h).map(([x, y]) => [side * x + side * off, y]);
    const c = [side * off, 0];
    const sx = (d.lens_w + 2 * r) / d.lens_w, sy = (d.lens_h + 2 * r) / d.lens_h;
    const outer = inner.map(([x, y]) => [(x - c[0]) * sx + c[0], (y - c[1]) * sy + c[1]]);
    return { side, inner, outer };
  });

  g.fillStyle = rgba(base, clear ? 0.55 : 1);
  g.strokeStyle = rgba(base, clear ? 0.55 : 1);
  // --- rims ---
  for (const L of lenses) {
    if (d.rim === 'rimless') continue;
    g.save();
    if (d.rim === 'half') { g.beginPath(); g.rect(0, 0, w, cy + 0.06 * d.lens_h * PPM); g.clip(); }
    g.beginPath(); path(g, L.outer); path(g, [...L.inner].reverse()); g.fill('evenodd');
    g.restore();
    if (d.rim === 'half') { // nylon thread holding the lower half of the lens
      g.save(); g.beginPath(); g.rect(0, cy, w, h); g.clip();
      g.beginPath(); path(g, L.inner); g.lineWidth = 0.45 * PPM; g.strokeStyle = 'rgba(230,232,236,0.55)'; g.stroke();
      g.restore();
    }
  }
  // --- end pieces / hinge blocks ---
  for (const L of lenses) {
    const xs = L.inner.map((p) => p[0]);
    const xo = L.side > 0 ? Math.max(...xs) : Math.min(...xs);
    const top = Math.max(...L.inner.map((p) => p[1])) * 0.55;
    const eh = Math.max(2.6, r * 0.9);
    const xe = L.side * (W / 2);
    g.beginPath(); path(g, [[xo, top + eh / 2], [xe, top + eh / 2], [xe, top - eh / 2], [xo, top - eh / 2]]); g.fill();
  }
  // --- bridge ---
  const metal = d.material === 'metal' || d.material === 'titanium';
  g.lineCap = 'round';
  g.lineWidth = Math.max(1.6, r * 0.75) * PPM;
  g.beginPath(); path(g, [[-d.bridge / 2 - 1, d.lens_h * 0.22], [d.bridge / 2 + 1, d.lens_h * 0.22]], false); g.stroke();
  if (d.shape === 'aviator' || d.shape === 'browline' && metal) {
    g.lineWidth = 1.2 * PPM;
    g.beginPath(); path(g, [[-d.bridge / 2 - 4, d.lens_h * 0.48], [d.bridge / 2 + 4, d.lens_h * 0.48]], false); g.stroke();
  }
  // --- rimless: bevelled lens edge catches light ---
  if (d.rim === 'rimless') {
    for (const L of lenses) {
      g.beginPath(); path(g, L.inner); g.lineWidth = 0.7 * PPM; g.strokeStyle = 'rgba(255,255,255,0.45)'; g.stroke();
      g.lineWidth = 0.3 * PPM; g.strokeStyle = 'rgba(40,50,60,0.25)'; g.stroke();
    }
  }
  // --- nose pads on metal frames ---
  if (metal) {
    g.fillStyle = 'rgba(235,240,240,0.45)';
    for (const s of [-1, 1]) {
      const [px, py] = P(s * (d.bridge / 2 + 1.5), -d.lens_h * 0.12);
      g.beginPath(); g.ellipse(px, py, 1.6 * PPM, 3.2 * PPM, s * 0.3, 0, 2 * Math.PI); g.fill();
    }
  }

  // --- material finish, painted only where frame already exists ---
  g.globalCompositeOperation = 'source-atop';
  const grad = g.createLinearGradient(0, cy - (d.lens_h / 2 + r) * PPM, 0, cy + (d.lens_h / 2 + r) * PPM);
  grad.addColorStop(0, rgba(shade(base, 0.22), clear ? 0.5 : 1));
  grad.addColorStop(0.5, rgba(base, clear ? 0.45 : 1));
  grad.addColorStop(1, rgba(shade(base, -0.25), clear ? 0.55 : 1));
  if (d.color === 'tortoise') {
    g.fillStyle = '#5a3416'; g.fillRect(0, 0, w, h);
    const rnd = seeded(7);
    g.filter = `blur(${1.2 * PPM}px)`;
    for (let i = 0; i < 260; i++) {
      g.fillStyle = rnd() > 0.5 ? 'rgba(196,128,52,0.75)' : 'rgba(30,14,6,0.8)';
      g.beginPath(); g.ellipse(rnd() * w, rnd() * h, (1 + rnd() * 3) * PPM, (0.6 + rnd() * 2) * PPM, rnd() * 3, 0, 7); g.fill();
    }
    g.filter = 'none';
    g.globalAlpha = 0.35; g.fillStyle = grad; g.fillRect(0, 0, w, h); g.globalAlpha = 1;
  } else {
    g.fillStyle = grad; g.fillRect(0, 0, w, h);
  }
  const hl = g.createLinearGradient(0, cy - (d.lens_h / 2 + r) * PPM, 0, cy + (d.lens_h / 2 + r) * PPM);
  if (metal) { // sharp specular band typical of polished metal
    hl.addColorStop(0.18, 'rgba(255,255,255,0)'); hl.addColorStop(0.3, 'rgba(255,255,255,0.55)');
    hl.addColorStop(0.42, 'rgba(255,255,255,0)'); hl.addColorStop(0.62, 'rgba(0,0,0,0.25)'); hl.addColorStop(0.8, 'rgba(0,0,0,0)');
  } else if (d.material === 'acetate') { // glossy acetate: thin bright line near the top edge
    hl.addColorStop(0.02, 'rgba(255,255,255,0)'); hl.addColorStop(0.08, 'rgba(255,255,255,0.38)'); hl.addColorStop(0.16, 'rgba(255,255,255,0)');
  } else { // tr90: matte, only a broad soft sheen
    hl.addColorStop(0, 'rgba(255,255,255,0.12)'); hl.addColorStop(0.4, 'rgba(255,255,255,0)');
  }
  g.fillStyle = hl; g.fillRect(0, 0, w, h);
  if (d.material === 'titanium') { // brushed finish
    const rnd = seeded(3);
    for (let i = 0; i < 400; i++) { g.fillStyle = `rgba(255,255,255,${0.04 + rnd() * 0.06})`; g.fillRect(rnd() * w, rnd() * h, (4 + rnd() * 20) * PPM, 0.15 * PPM); }
  }
  g.globalCompositeOperation = 'source-over';

  gl.fillStyle = '#fff';
  for (const L of lenses) { gl.beginPath(); path(gl, L.inner); gl.fill(); }
  // keep the lens strictly inside the rim so tints never paint over the frame
  gl.globalCompositeOperation = 'destination-out';
  gl.drawImage(front, 0, 0);
  gl.globalCompositeOperation = 'source-over';
  return { front, lens, ppm: PPM, cy, width: W, baseColor: base };
}
