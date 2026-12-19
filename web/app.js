import { setupCommunity } from './js/community.js';
import { setupSelfie } from './js/selfie.js';
// Lens AI front-end.
//  * Live studio: camera/photo -> on-device 3D try-on, instant frame/design/lens/light/background swaps,
//    capture looks and compare them side by side (like lenskart.com/compare-looks).
//  * 10 picks: one selfie -> server-side photo-real renders of 10 recommended frames.
import { BACKGROUNDS, LENSES, LIGHT_PRESETS, Studio } from './js/ar/studio.js';
import { COLORS, MATERIALS, RIMS, SHAPES, frameWidth } from './js/ar/frameart.js';

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const state = { sid: null, picks: [], photos: [], selfieUrls: [], active: null, photo: 0, cart: [] };
const inr = (n) => '₹' + n.toLocaleString('en-IN');
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function toast(msg, err = false) {
  const t = $('#toast');
  t.textContent = msg; t.className = 'toast' + (err ? ' err' : ''); t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), 3500);
}
function busy(on, text = 'Measuring your face…') {
  let b = document.querySelector('.busy');
  if (on && !b) { b = document.createElement('div'); b.className = 'busy'; b.innerHTML = `<div class="spinner"></div><span>${text}</span>`; document.body.append(b); }
  if (!on && b) b.remove();
}
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) { let d; try { d = (await r.json()).detail; } catch { d = r.statusText; } throw new Error(d || 'Request failed'); }
  return r.json();
}
let community;
function renderCart() {
  $('#cartCount').textContent = state.cart.length;
  $('#items').textContent = state.cart.length ? '' : 'Your cart is empty.';
  state.cart.forEach(({ name, price }, index) => {
    const row = document.createElement('p');
    row.textContent = name + ' · ' + inr(price);
    const remove = document.createElement('button');
    remove.className = 'link';
    remove.textContent = 'Remove';
    remove.onclick = () => { state.cart.splice(index, 1); renderCart(); };
    row.append(remove);
    $('#items').append(row);
  });
  community?.cartOffers();
}
function addToCart(name, price) {
  state.cart.push({ name, price });
  renderCart();
  toast(name + ' added to cart');
}
$('#cart').onclick = () => { renderCart(); $('#cartDialog').showModal(); community.refresh().then(renderCart).catch(() => {}); };

function show(view) {
  community?.stop();
  $('#community').hidden = view !== 'community';
  $('#watch').hidden = view !== 'watch';
  $('#navCommunity').classList.toggle('active', ['community', 'watch'].includes(view));
  $('#stepUpload').hidden = view !== 'home';
  $('#studio').hidden = view !== 'studio';
  $('#stepResults').hidden = view !== 'picks';
  $('#navHome').classList.toggle('active', view === 'home');
  $('#navPicks').hidden = !state.sid;
  $('#navLive').classList.toggle('active', view === 'studio');
  $('#navPicks').classList.toggle('active', view === 'picks');
  if (view !== 'studio' && studio) { studio.stop(); S.source = null; }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

// =============================================================================================
// Landing
// =============================================================================================
async function loadSamples() {
  const list = await api('/api/samples');
  $('#samples').innerHTML = '';
  $('.models').hidden = !list.length;
  for (const [i, sample] of list.entries()) {
    const button = document.createElement('button');
    button.dataset.group = sample.group || '';
    const im = new Image();
    im.src = sample.url;
    im.alt = 'Try model ' + (i + 1);
    button.append(im);
    button.onclick = async () => {
      try { await startPicks(await (await fetch(sample.url)).blob(), sample.url); }
      catch { toast('Could not load this photo.', true); }
    };
    $('#samples').append(button);
  }
  const filter = $('#gender');
  filter.onchange = () => {
    const buttons = $$('#samples button');
    for (const button of buttons) {
      button.hidden = !!filter.value && button.dataset.group !== filter.value;
    }
    $('#galleryEmpty').hidden = buttons.some(button => !button.hidden);
  };
  filter.onchange();
}
const slides = [['253968', 'Tortoise Wayfarer'], ['303278', 'Square eyeglasses'], ['301404', 'Wayfarer sunglasses']];
let slide = 0;
function changeSlide(direction) {
  slide = (slide + direction + slides.length) % slides.length;
  const [id, name] = slides[slide];
  $('#featured').src = '/images/' + id + '.png';
  $('#featured').alt = $('#slideName').textContent = name;
}
$('#prev').onclick = () => changeSlide(-1);
$('#next').onclick = () => changeSlide(1);
$('.brand').onclick = e => { e.preventDefault(); show('home'); };
$('#navHome').onclick = () => show('home');
$('#uploadBtn').onclick = () => $('#fileInput').click();
function acceptPhoto(file) { return startPicks(file, URL.createObjectURL(file)); }
setupSelfie(acceptPhoto, $('#fileInput'));
$('#fileInput').onchange = (e) => { const f = e.target.files[0]; if (f) acceptPhoto(f); e.target.value = ''; };
$('#liveBtn').onclick = () => openStudio({ camera: true });
$('#navLive').onclick = () => openStudio({ camera: true });
$('#navPicks').onclick = () => (state.sid ? show('picks') : toast('Upload a selfie first to get your 10 picks'));

// =============================================================================================
// Live studio
// =============================================================================================
let studio = null;
let studioReady = null;
const S = {
  mode: 'catalog', frame: null, face: null, filters: { kind: '', shape: '', rim: '', material: '', color: '' },
  offset: 0, total: 0, frames: [], looks: [], source: null, fitSort: true,
  design: { shape: 'wayfarer', rim: 'full', material: 'acetate', color: '#17171a', colorName: 'Gloss Black', lens_w: 52, bridge: 18 },
};

function setStatus(text, actions = '') {
  const el = $('#arStatus');
  if (!text) { el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `${actions ? '' : '<div class="spinner"></div>'}<span>${text}</span>${actions}`;
}

async function openStudio({ camera = false, image = null } = {}) {
  show('studio');
  if (!studio) {
    studio = new Studio($('#arCanvas'), { onStatus: setStatus, onFace, onError: msg => toast(msg, true) });
    studioReady = (async () => {
      buildStudioUI();
      await studio.init();
      await loadFrames(true);
    })().catch((e) => { console.error(e); setStatus('Could not start the 3D try-on: ' + esc(e.message), ' '); throw e; });
  }
  try { await studioReady; } catch { return; }
  if ($('#studio').hidden) return;
  try {
    if (image) await useImage(image);
    else if (camera) await useCamera();
    else if (!S.source) await useCamera();
  } catch (e) {
    console.warn(e);
    if (image) return setStatus('Could not open this photo. Choose another image.', ' ');
    setStatus('Camera unavailable or permission denied.',
      `<div class="cta-row"><button class="btn btn--primary sm" id="retryCam">Retry camera</button>
       <button class="btn btn--ghost sm" id="usePhoto" style="background:#fff">Use a photo</button></div>`);
    $('#retryCam').onclick = () => openStudio({ camera: true });
    $('#usePhoto').onclick = () => $('#studioFile').click();
  }
}

async function useCamera() {
  setStatus('Starting camera…');
  resetFace();
  if (!await studio.useCamera()) return;
  S.source = 'camera';
  $('#live').classList.remove('still');
  afterSource();
}
async function useImage(url) {
  setStatus('Finding your face…');
  resetFace();
  if (!await studio.useImage(url)) return;
  S.source = 'image';
  $('#live').classList.add('still');
  afterSource();
}
function resetFace() {
  community?.stop();
  $('#broadcastTools').hidden = true;
  S.face = S.source = null;
  $('#freeze').hidden = true;
  S._calibratedOnce = false;
  $('#captureBtn').disabled = $('#freeze').disabled = true;
  $('#poseChip').hidden = $('#fitChip').hidden = true;
}
function afterSource() {
  $('#broadcastTools').hidden = S.source !== 'camera';
  $('#freeze').hidden = S.source !== 'camera';
  $('#freeze').disabled = !S.face;
  if (S.mode === 'catalog' && S.frames.length && (!S.frame || !S.userPicked)) selectFrame(S.frames[0], false);
  if (!S.face) onFace(null);
}

$('#freeze').onclick = async () => {
  if (!S.face || S.source !== 'camera') return;
  const blob = await studio.rawFrameBlob(true);
  if (blob && S.source === 'camera' && !$('#studio').hidden) await acceptPhoto(blob);
};
$('#srcCamBtn').onclick = () => openStudio({ camera: true });
$('#srcPhotoBtn').onclick = () => $('#studioFile').click();
$('#studioFile').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  e.target.value = '';
  const url = URL.createObjectURL(f);
  try { await useImage(url); }
  catch { setStatus('Could not open this photo. Choose another image.', ' '); }
  finally { URL.revokeObjectURL(url); }
};

function onFace(face) {
  const had = !!S.face;
  S.face = face;
  $('#freeze').disabled = !face;
  $('#captureBtn').disabled = !face || !studio.parts;
  if (!face) {
    if (S.source === 'image') setStatus('No face found. Choose another photo or switch to live.', ' ');
    else if (S.source) setStatus('Looking for your face… face the camera in good light.');
    $('#fitChip').hidden = $('#poseChip').hidden = true;
    return;
  }
  setStatus(null);
  const yaw = Math.round(face.yaw);
  $('#poseChip').hidden = false;
  $('#poseChip').textContent = Math.abs(yaw) < 10 ? 'Front view' : `Turned ${Math.abs(yaw)}° ${yaw > 0 ? 'left' : 'right'}`;
  updateFitChip();
  if (!had) renderFrameGrid();
  if (face.calibrated && !S._calibratedOnce) { // first reliable measurement: re-rank best-fit first
    S._calibratedOnce = true;
    if (S.fitSort) loadFrames(true);
  }
}

function currentWidth() { return S.mode === 'design' ? frameWidth(S.design) : S.frame?.width; }
function fitVerdict(width) {
  if (!S.face || !width) return null;
  const diff = width - S.face.idealMm;
  const v = Math.abs(diff) <= 3.5 ? 'Perfect fit' : diff > 0 ? (diff <= 7 ? 'Slightly wide' : 'Too wide') : (diff >= -7 ? 'Slightly narrow' : 'Too narrow');
  return { diff, v, ok: Math.abs(diff) <= 3.5, close: Math.abs(diff) <= 7 };
}
function updateFitChip() {
  const f = fitVerdict(currentWidth());
  const chip = $('#fitChip');
  if (!f) { chip.hidden = true; return; }
  chip.hidden = false;
  chip.className = 'chip chip--glass ' + (f.ok ? 'perfect' : 'warn');
  chip.textContent = `${f.v} · ${currentWidth().toFixed(0)} mm frame on ${S.face.faceWidthMm.toFixed(0)} mm face`;
}

// ---------------- panel UI ----------------
function chipGroup(el, items, current, onPick, fmt = (x) => x) {
  el.innerHTML = '';
  for (const it of items) {
    const b = document.createElement('button');
    b.className = 'fchip' + (it === current ? ' active' : ''); b.textContent = fmt(it); b.dataset.v = it;
    b.onclick = () => { el.querySelectorAll('.fchip').forEach((x) => x.classList.toggle('active', x === b)); onPick(it); };
    el.append(b);
  }
}

function buildStudioUI() {
  $$('.tab').forEach((t) => (t.onclick = () => {
    $$('.tab').forEach((x) => x.classList.toggle('active', x === t));
    $$('.tabpane').forEach((p) => (p.hidden = p.dataset.pane !== t.dataset.tab));
    if (t.dataset.tab === 'design') applyDesign();
    if (t.dataset.tab === 'frames' && S.mode === 'design' && S.frame) selectFrame(S.frame);
  }));

  // light: side bar on the live view + chips in the Scene tab, kept in sync
  $('.filter-panel').open = matchMedia('(min-width: 961px)').matches;
  const lightKeys = Object.keys(LIGHT_PRESETS);
  const setLight = (k) => {
    studio.setLight(k);
    $$('#lightBar button').forEach((b) => b.classList.toggle('active', b.dataset.v === k));
    $$('#optLight .fchip').forEach((b) => b.classList.toggle('active', b.dataset.v === k));
  };
  $('#lightBar').innerHTML = lightKeys.map((k) => `<button data-v="${k}" title="${LIGHT_PRESETS[k].label}" class="${k === 'studio' ? 'active' : ''}">${LIGHT_PRESETS[k].icon}</button>`).join('');
  $$('#lightBar button').forEach((b) => (b.onclick = () => setLight(b.dataset.v)));
  chipGroup($('#optLight'), lightKeys, 'studio', setLight, (k) => `${LIGHT_PRESETS[k].icon} ${LIGHT_PRESETS[k].label}`);

  const bgPreview = {
    original: '#ddd', blur: 'linear-gradient(135deg,#9aa,#ccd)', studio: 'radial-gradient(#fff,#c9cedb)',
    office: 'linear-gradient(#dfe6ee,#8d97a3)', cafe: 'radial-gradient(circle at 30% 30%,#ffc478 0 10%,transparent 11%),linear-gradient(#3b2a20,#6b4a33)',
    beach: 'linear-gradient(#7cc4ef 0 45%,#3aa0c8 45% 68%,#f0dcb0 68%)', city: 'radial-gradient(circle at 60% 60%,#ffc85a 0 8%,transparent 9%),linear-gradient(#0b1030,#311b3f)'
  };
  $('#optBg').innerHTML = BACKGROUNDS.map((b) => `<div class="bg ${b === 'original' ? 'active' : ''}" data-v="${b}" style="background:${bgPreview[b]}">${b}</div>`).join('');
  $$('#optBg .bg').forEach((el) => (el.onclick = () => {
    $$('#optBg .bg').forEach((x) => x.classList.toggle('active', x === el));
    studio.setBackground(el.dataset.v);
  }));
  $('#bgFile').onchange = (e) => {
    const f = e.target.files[0]; if (!f) return;
    $$('#optBg .bg').forEach((x) => x.classList.remove('active'));
    const url = URL.createObjectURL(f);
    studio.setBackground('custom', url)
      .catch(() => toast('Could not open this background.', true))
      .finally(() => URL.revokeObjectURL(url));
    e.target.value = '';
  };

  const lensKeys = Object.keys(LENSES);
  const setLens = (k) => {
    studio.setLens(k);
    $$('#optLens .fchip, #optLens2 .fchip').forEach((b) => b.classList.toggle('active', b.dataset.v === k));
    S.design.lens = k;
    renderCurrent();
  };
  chipGroup($('#optLens'), lensKeys, 'clear', setLens, (k) => LENSES[k].label);
  chipGroup($('#optLens2'), lensKeys, 'clear', setLens, (k) => LENSES[k].label);

  // design tab
  const d = S.design;
  chipGroup($('#optShape'), SHAPES, d.shape, (v) => { d.shape = v; applyDesign(); });
  chipGroup($('#optRim'), RIMS, d.rim, (v) => { d.rim = v; applyDesign(); }, (v) => ({ full: 'Full rim', half: 'Half rim', rimless: 'Rimless' }[v]));
  chipGroup($('#optMaterial'), MATERIALS, d.material, (v) => { d.material = v; applyDesign(); }, (v) => ({ acetate: 'Acetate', tr90: 'TR90', metal: 'Metal', titanium: 'Titanium' }[v]));
  $('#optColor').innerHTML = COLORS.map(([n, c]) => `<button class="sw ${c === d.color ? 'active' : ''}" title="${n}" data-c="${c}" style="background:${c.startsWith('#') ? c : ''}"></button>`).join('');
  $$('#optColor .sw').forEach((b) => (b.onclick = () => {
    $$('#optColor .sw').forEach((x) => x.classList.toggle('active', x === b));
    d.color = b.dataset.c; d.colorName = b.title; applyDesign();
  }));
  const lw = $('#optLensW');
  lw.oninput = () => { d.lens_w = +lw.value; applyDesign(); };

  $('#captureBtn').onclick = capture;
  $('#clearLooks').onclick = () => { S.looks = []; renderLooks(); };
  renderLooks();
}

// ---------------- design mode (instant customisation) ----------------
const LENS_H_RATIO = { round: 1, oval: 0.78, rectangle: 0.67, square: 0.85, wayfarer: 0.81, aviator: 0.86, 'cat-eye': 0.79, hexagon: 0.88, panto: 0.86, browline: 0.79, geometric: 0.86 };
let designRaf = 0;
function applyDesign() {
  const d = S.design;
  d.lens_h = Math.round(d.lens_w * LENS_H_RATIO[d.shape] * 10) / 10;
  $('#lensWVal').textContent = `${d.lens_w} mm · frame ${frameWidth(d).toFixed(0)} mm`;
  S.mode = 'design';
  $$('.fcard').forEach((c) => c.classList.remove('active'));
  // coalesce slider drags into one rebuild per animation frame
  cancelAnimationFrame(designRaf);
  designRaf = requestAnimationFrame(() => { studio.setLook({ type: 'design', design: { ...d } }); updateFitChip(); });
  const f = fitVerdict(frameWidth(d));
  $('#designSum').innerHTML = `<b>${d.colorName} ${d.material.toUpperCase()} ${d.shape}</b>, ${d.rim} rim · ${frameWidth(d).toFixed(0)} mm wide` +
    (f ? ` · <span class="${f.ok ? 'tag perfect' : 'tag'}">${f.v}</span>` : '');
  renderCurrent();
}

// ---------------- catalogue ----------------
async function loadFacets() {
  let f = await api('/api/frames/facets');
  S.catalogSource = 'photo';
  if (!f.kind.length) {
    S.catalogSource = 'procedural';
    f = await api('/api/frames/facets?source=procedural');
  }
  const rows = [['kind', 'kind'], ['shape', 'shape'], ['rim', 'rim'], ['material', 'material'], ['color', 'color_name']];
  $('#filters').innerHTML = '';
  for (const [key, facet] of rows) {
    const row = document.createElement('div'); row.className = 'filterrow';
    const all = [['', f[facet].reduce((a, [, n]) => a + n, 0)], ...f[facet]];
    for (const [v, n] of all) {
      const b = document.createElement('button');
      b.className = 'fchip' + (S.filters[key] === v ? ' active' : '');
      b.innerHTML = `${esc(v || 'All ' + (key === 'color' ? 'colours' : key === 'kind' ? 'types' : key + 's'))}<small>${n}</small>`;
      b.onclick = () => { S.filters[key] = v; row.querySelectorAll('.fchip').forEach((x) => x.classList.toggle('active', x === b)); loadFrames(true); };
      row.append(b);
    }
    $('#filters').append(row);
  }
}

let frameRequest = 0;
async function loadFrames(reset) {
  const request = ++frameRequest;
  if (reset) { S.offset = 0; S.frames = []; if (!$('#filters').children.length) await loadFacets(); }
  const q = new URLSearchParams({ source: S.catalogSource, limit: 30, offset: S.offset });
  for (const [k, v] of Object.entries(S.filters)) if (v) q.set(k, v);
  if (S.fitSort && S.face?.calibrated) q.set('fit_mm', S.face.idealMm.toFixed(1));
  const res = await api('/api/frames?' + q);
  if (request !== frameRequest) return;
  S.total = res.total;
  S.frames.push(...res.items);
  S.offset += res.items.length;
  renderFrameGrid();
  // Until the shopper picks something themselves, keep wearing the best-fitting frame of the list.
  if (reset && S.mode === 'catalog' && S.frames.length && studio?.src && (!S.frame || !S.userPicked)) selectFrame(S.frames[0], false);
}
$('#moreFrames').onclick = () => loadFrames(false);

function renderFrameGrid() {
  const g = $('#frameGrid');
  g.classList.toggle('no-results', !S.total);
  g.textContent = S.total ? '' : 'No matches. Try a different filter.';
  for (const f of S.frames) {
    const c = document.createElement('button');
    c.className = 'fcard' + (S.mode === 'catalog' && S.frame?.id === f.id ? ' active' : '');
    const fit = fitVerdict(f.width);
    c.innerHTML = `<img src="${f.thumb_url}" alt="" loading="lazy"><span>${esc(f.color_name)} ${esc(f.shape)}</span>` +
      (fit ? `<span class="fit ${fit.ok ? 'ok' : fit.close ? 'meh' : ''}">${fit.ok ? 'Fits you' : fit.v}</span>` : `<span class="muted">${f.band}</span>`);
    c.onclick = () => selectFrame(f);  // explicit pick
    g.append(c);
  }
  $('#frameCount').innerHTML = `${S.total} frames · <label><input type="checkbox" id="fitSort" ${S.fitSort ? 'checked' : ''}> best fit first</label>`;
  $('#fitSort').onchange = (e) => { S.fitSort = e.target.checked; loadFrames(true); };
  $('#moreFrames').hidden = S.frames.length >= S.total;
}

async function selectFrame(f, byUser = true) {
  S.frame = f; S.mode = 'catalog';
  if (byUser) S.userPicked = true;
  $$('.fcard').forEach((c, i) => c.classList.toggle('active', S.frames[i]?.id === f.id));
  renderCurrent();
  try { await studio.setLook({ type: 'catalog', frame: f }); } catch (e) { toast('Could not load frame', true); console.error(e); }
  // sunglasses come with their own tint; switch the lens chip back so it does not double-tint
  if (f.kind === 'sunglasses' && studio.lensKey !== 'clear') studio.setLens('clear');
  updateFitChip();
  $('#captureBtn').disabled = !S.face || !studio.parts;
}

function customPrice() {
  return 1500 + (S.design.material === 'titanium' ? 2500 : S.design.material === 'metal' ? 1000 : 0);
}
function renderCurrent() {
  const el = $('#current');
  if (S.mode === 'design') {
    const d = S.design;
    el.innerHTML = `<div><b>Custom ${esc(d.colorName)} ${d.shape}</b><span class="muted">${d.material} · ${d.rim} rim · ${LENSES[studio?.lensKey || 'clear'].label}</span></div>
      <div class="price">${inr(customPrice())}</div>
      <button class="btn btn--primary" id="buyCur">Add to cart</button>`;
  } else if (S.frame) {
    const f = S.frame;
    el.innerHTML = `<img src="${f.thumb_url}" alt=""><div><b>${esc(f.name)}</b><span class="muted">${f.band} · ${f.width} mm</span><div class="price">${inr(f.price)}</div></div>
      <button class="btn btn--primary" id="buyCur">Add to cart</button>`;
  } else { el.innerHTML = ''; return; }
  $('#buyCur').onclick = () => {
    const { title, price } = describeLook();
    addToCart(title, price);
  };
}

// ---------------- capture & compare looks ----------------
function describeLook() {
  const lightLabel = LIGHT_PRESETS[studio.light].label;
  if (S.mode === 'design') {
    const d = S.design;
    return { kind: 'design', design: { ...d, lens: studio.lensKey }, title: `Custom ${d.colorName} ${d.shape}`, sub: `${d.material} · ${d.rim} rim · ${lightLabel}`, price: customPrice() };
  }
  return { kind: 'catalog', frame: S.frame, title: S.frame.name, sub: `${S.frame.band} · ${lightLabel}`, price: S.frame.price };
}

async function capture() {
  if (!S.face || !studio.parts) return toast('Waiting for your face…', true);
  const btn = $('#captureBtn');
  btn.classList.add('flash'); setTimeout(() => btn.classList.remove('flash'), 180);
  // Snapshot synchronously so the card appears instantly; the raw frame (for the photo-real
  // render) is encoded in the background.
  const look = {
    id: Date.now(), img: studio.snapshot(S.source === 'camera'), ...describeLook(),
    light: studio.light, bg: studio.bgMode, lens: studio.lensKey, raw: studio.rawFrameBlob(),
  };
  S.looks.unshift(look);
  if (S.looks.length > 4) S.looks.pop();
  renderLooks();
  toast('Look captured - capture more to compare');
}

function renderLooks() {
  const box = $('#looks');
  box.innerHTML = '';
  for (const L of S.looks) {
    const el = document.createElement('div'); el.className = 'look';
    el.innerHTML = `<img src="${L.img}" alt=""><button class="look__x" title="Remove">×</button>
      <div class="look__body"><b>${esc(L.title)}</b><span class="muted">${esc(L.sub)}</span>
      <div class="look__actions"><button class="chip" data-a="wear">Wear</button><button class="chip" data-a="hd">Photo-real</button><button class="chip" data-a="buy">Buy</button></div></div>`;
    el.querySelector('img').onclick = () => openModal(L.img, `${L.title} · ${L.sub}`);
    el.querySelector('.look__x').onclick = () => { S.looks = S.looks.filter((x) => x !== L); renderLooks(); };
    el.querySelector('[data-a=wear]').onclick = () => wearLook(L);
    el.querySelector('[data-a=hd]').onclick = () => photoReal(L);
    el.querySelector('[data-a=buy]').onclick = () => addToCart(L.title, L.price);
    box.append(el);
  }
  $('.compare').hidden = !S.looks.length;
  $('#compareCount').textContent = S.looks.length ? `${S.looks.length} of 4 looks` : 'Capture up to 4 looks';
  $('#clearLooks').hidden = !S.looks.length;
}

function wearLook(L) { // re-applies a captured look instantly - no restart of camera or tracking
  if (L.kind === 'design') {
    Object.assign(S.design, L.design);
    S.mode = 'design';
    applyDesign();
  } else selectFrame(L.frame);
  studio.setLens(L.lens);
  studio.setLight(L.light);
  $$('#lightBar button').forEach((b) => b.classList.toggle('active', b.dataset.v === L.light));
  studio.setBackground(L.bg === 'custom' ? 'original' : L.bg);
}

async function photoReal(L) {
  busy(true, 'Rendering photo-real try-on…');
  try {
    const fd = new FormData(); fd.append('file', await L.raw, 'frame.jpg');
    const sess = await api('/api/session', { method: 'POST', body: fd });
    const url = L.kind === 'design'
      ? `/api/custom-tryon/${sess.session}?` + new URLSearchParams({ shape: L.design.shape, rim: L.design.rim, material: L.design.material, color: L.design.color, lens: L.design.lens, lens_w: L.design.lens_w })
      : `/api/tryon/${sess.session}/${encodeURIComponent(L.frame.id)}`;
    const r = await fetch(url);
    if (!r.ok) throw new Error((await r.json()).detail || 'Render failed');
    const img = URL.createObjectURL(await r.blob());
    openModal(img, L.title);
  } catch (e) { toast(e.message, true); }
  finally { busy(false); }
}

function openModal(src, meta) { $('#modalImg').src = src; $('#modalMeta').textContent = meta; $('#modal').hidden = false; }
$('#modalX').onclick = () => ($('#modal').hidden = true);
$('#modal').onclick = (e) => { if (e.target.id === 'modal') $('#modal').hidden = true; };

// =============================================================================================
// 10 photo-real picks (selfie flow)
// =============================================================================================
function tryonUrl(fid, photo) {
  const view = state.photos[photo].view;
  const query = view ? 'view=' + view : 'photo=' + state.photos[photo].index;
  return `/api/tryon/${state.sid}/${encodeURIComponent(fid)}?${query}`;
}

function viewStatus(text) {
  $('#aiStatus').hidden = !text;
  $('#aiStatus').textContent = text;
}

$('#generateViews').onclick = async () => {
  const sid = state.sid;
  const guided = state.photos.some(p => p.view === 'front');
  $('#generateViews').disabled = true;
  viewStatus('Preparing the portrait and generating both turns… You can keep browsing frames.');
  try {
    const views = await api('/api/session/' + sid + '/portraits' + (guided ? '?guided=true' : ''), { method: 'POST' });
    if (state.sid !== sid) return;
    const additions = views.filter(v => !state.photos.some(p => p.view === v.view));
    state.photos.push(...additions);
    state.selfieUrls.push(...additions.map(v => v.url));
    const complete = views.length === 3;
    $('#generateViews').hidden = complete;
    $('#generateViews').disabled = false;
    $('#generateViews').textContent = 'Try guided turns';
    $('#aiNotice').hidden = complete;
    $('#aiHeading').textContent = 'AI studio views';
    $('#aiDescription').textContent = complete
      ? 'Choose another frame to update all three views. Generated angles are estimates.'
      : 'Your front view is ready. Stable Diffusion could not verify both turns.';
    viewStatus(complete ? '' : 'Try guided turns with a 3D face mesh, or add your own side photos below.');
    switchPhoto(state.photos.findIndex(p => p.view === 'front'));
  } catch (e) {
    if (state.sid !== sid) return;
    $('#generateViews').disabled = false;
    viewStatus(e.message);
  }
};

async function startPicks(blob, previewUrl) {
  busy(true);
  const fd = new FormData(); fd.append('file', blob, 'selfie.jpg');
  try {
    const res = await api('/api/session', { method: 'POST', body: fd });
    for (const entry of blobCache.values()) entry.then(({ url }) => URL.revokeObjectURL(url), () => {});
    for (const url of state.selfieUrls) URL.revokeObjectURL(url);
    blobCache.clear();
    Object.assign(state, { sid: res.session, picks: res.picks, photos: [res.photo], selfieUrls: [previewUrl], photo: 0 });
    $('#aiHeading').textContent = 'See both sides';
    $('#aiDescription').textContent = 'Generate front, right and left studio views. AI removes existing glasses before fitting your chosen pair.';
    $('#aiNotice').hidden = !res.ai_enabled;
    $('#generateViews').textContent = 'Generate AI views';
    $('#generateViews').hidden = !res.ai_enabled;
    $('#generateViews').disabled = false;
    viewStatus(res.ai_enabled ? '' : 'AI views are unavailable on this server. You can still add your own photos below.');
    showResults();
  } catch (e) { URL.revokeObjectURL(previewUrl); toast(e.message, true); }
  finally { busy(false); }
}

function showResults() {
  show('picks');
  const p = state.photos[0];
  $('#selfieThumb').src = state.selfieUrls[0];
  const band = state.picks[0]?.fit.face_band ?? '-';
  $('#facts').innerHTML = [
    ['Face shape', p.face_shape], ['Face width', p.face_width_mm + ' mm'], ['Your size', band, 'band'],
    ['Pupil distance', p.ipd_mm + ' mm'], ['Light', p.light.kind],
  ].map(([k, v, c]) => `<div class="fact"><small>${k}</small><b class="${c || ''}">${v}</b></div>`).join('');
  $('#warnings').innerHTML = (p.quality.warnings || []).map((w) => `<div>${esc(w)}</div>`).join('');
  renderPicks(); renderAngles();
  select(state.picks[0].id);
}

function renderPicks() {
  const box = $('#picks'); box.innerHTML = '';
  state.picks.forEach((f) => {
    const el = document.createElement('button'); el.className = 'pick'; el.dataset.id = f.id;
    el.innerHTML = `<div class="pick__img"><div class="spinner"></div></div>
      <div class="pick__body"><div class="pick__name">${esc(f.name)}</div>
      <div class="pick__row"><b>${inr(f.price)}</b><span class="tag ${f.fit.verdict === 'perfect' ? 'perfect' : ''}">${f.band}</span></div>
      </div>`;
    el.classList.toggle('active', f.id === state.active);
    el.onclick = () => {
      select(f.id);
      $('.viewer').scrollIntoView({ block: 'start' });
    };
    box.append(el);
    // All 10 requested at once; the server renders them in parallel on its worker pool.
    fetchTryon(f.id, state.photo).then(({ url }) => {
      const img = new Image(); img.src = url; img.alt = f.name;
      el.querySelector('.pick__img').replaceChildren(img);
    }).catch((e) => { el.querySelector('.pick__img').innerHTML = `<p class="muted" style="padding:12px">${esc(e.message)}</p>`; });
  });
}

const blobCache = new Map();
function fetchTryon(fid, photo) {
  const key = state.sid + '|' + fid + '|' + photo;
  if (blobCache.has(key)) return blobCache.get(key);
  const p = (async () => {
    const r = await fetch(tryonUrl(fid, photo));
    if (!r.ok) throw new Error('Render failed');
    return { url: URL.createObjectURL(await r.blob()) };
  })();
  blobCache.set(key, p);
  p.catch(() => blobCache.delete(key));
  return p;
}

async function select(fid) {
  state.active = fid;
  $$('.pick').forEach((el) => el.classList.toggle('active', el.dataset.id === fid));
  renderDetail(state.picks.find((x) => x.id === fid));
  renderStudioViews();
  await showStage();
}

async function showStage() {
  const fid = state.active, photo = state.photo, sid = state.sid;
  const current = () => sid === state.sid && fid === state.active && photo === state.photo;
  $('#stageLoading').hidden = false;
  $('#dlBtn').disabled = true;
  $('#stageImg').removeAttribute('src');
  try {
    const { url } = await fetchTryon(fid, photo);
    if (!current()) return;
    $('#stageImg').src = url;
    $('#dlBtn').disabled = false;
    const ang = state.photos[photo];
    $('#stageMeta').textContent = ang.view ? ang.angle : ang.angle === 'front' ? 'Front view' : 'Turned ' + Math.abs(ang.yaw) + '°';
  } catch (e) { toast(e.message, true); }
  finally { if (current()) $('#stageLoading').hidden = true; }

}

function renderDetail(f) {
  const fit = f.fit;
  const cls = fit.verdict === 'perfect' ? 'perfect' : fit.verdict.startsWith('slightly') ? 'slightly' : 'too';
  // Most recommended widths are very close. Give the central ±3.5 mm
  // half the track, then map each wider band to its verdict colour.
  const mm = Math.abs(fit.diff_mm);
  const distance = mm <= 3.5 ? mm / 3.5 * 25
    : mm <= 7 ? 25 + (mm - 3.5) / 3.5 * 15
    : 40 + Math.min(1, (mm - 7) / 7) * 10;
  const pos = 50 + Math.sign(fit.diff_mm) * distance;
  const delta = mm ? mm.toFixed(1) + ' mm ' + (fit.diff_mm > 0 ? 'wider' : 'narrower') : 'Exact match';
  $('#detail').innerHTML = `
    <div class="brandline">${esc(f.brand)}</div>
    <h2>${esc(f.name)}</h2>
    <img class="prod" src="${f.thumb_url}" alt="">
    <div class="price">${inr(f.price)}</div>
    <div class="fit-summary" aria-live="polite">
      <span class="verdict ${cls}">${fit.verdict === 'perfect' ? 'Perfect fit' : 'Fit · ' + fit.verdict}</span>
      <strong>${delta}</strong>
    </div>
    <div class="fit-widths"><span>Frame ${fit.frame_width_mm} mm · ${f.band}</span><span>Ideal ${fit.ideal_width_mm} mm</span></div>
    <div class="fitbar" role="meter" aria-label="Frame width compared with ideal" aria-valuemin="-14" aria-valuemax="14"
      aria-valuenow="${Math.max(-14, Math.min(14, fit.diff_mm))}" aria-valuetext="${delta}" style="--position:${pos}%"><i></i></div>
    <div class="fitlabels"><span>Too narrow</span><span>Ideal fit</span><span>Too wide</span></div>
    <div class="specs"><div><b>${f.lens_w}</b>Lens</div><div><b>${f.bridge}</b>Bridge</div><div><b>${f.temple_len}</b>Temple</div><div><b>${f.shape}</b>Shape</div></div>
    <div class="why">✓ ${esc(f.why)}</div>
    <button class="btn btn--primary" id="addCart">Add to cart</button>
    <button class="btn btn--ghost" id="liveThis">Try this frame live</button>
    <button class="btn btn--ghost" id="dlBtn">Download try-on photo</button>`;
  $('#addCart').onclick = () => addToCart(f.name, f.price);
  $('#liveThis').onclick = async () => { await openStudio({ camera: true }); if (studio?.src) selectFrame(f); };
  $('#dlBtn').onclick = () => { const a = document.createElement('a'); a.href = $('#stageImg').src; a.download = `lenskart-tryon-${f.id}-${state.photos[state.photo].view || state.photo}.jpg`; a.click(); };
}

function renderStudioViews() {
  const box = $('#aiViews');
  box.replaceChildren();
  const fid = state.active;
  state.photos.forEach((p, i) => {
    if (!p.view) return;
    const item = document.createElement('button');
    item.className = 'angle';
    item.setAttribute('aria-pressed', String(i === state.photo));
    const label = document.createElement('span');
    label.textContent = p.angle;
    item.append(label);
    item.onclick = () => switchPhoto(i);
    box.append(item);
    fetchTryon(fid, i).then(({ url }) => {
      const image = new Image();
      image.alt = '';
      image.src = url;
      item.prepend(image);
    }).catch(() => { label.textContent = p.angle + ' · Retry'; });
  });
  box.hidden = !box.children.length;
}

function renderAngles() {
  const row = $('#angleRow'); row.innerHTML = '';
  state.photos.forEach((p, i) => {
    if (p.view) return;
    const el = document.createElement('button'); el.className = 'angle' + (i === state.photo ? ' active' : '');
    el.innerHTML = `<img src="${state.selfieUrls[i]}" alt="angle ${i + 1}"><span>${p.angle} (${p.yaw}°)</span>`;
    el.onclick = () => switchPhoto(i);
    row.append(el);
  });
  if (state.photos.filter(p => !p.view).length < 3) {
    const add = document.createElement('label'); add.className = 'angle add';
    add.innerHTML = `<span>+ Add angle<br><small class="muted">turn head ~30°</small></span><input type="file" accept="image/*" hidden>`;
    add.querySelector('input').onchange = async (e) => {
      const file = e.target.files[0]; if (!file) return;
      busy(true, 'Reading the new angle…');
      const fd = new FormData(); fd.append('file', file);
      try {
        const p = await api(`/api/session/${state.sid}/photo`, { method: 'POST', body: fd });
        state.photos.push(p); state.selfieUrls.push(URL.createObjectURL(file));
        switchPhoto(state.photos.length - 1);
      } catch (err) { toast(err.message, true); }
      finally { busy(false); }
    };
    row.append(add);
  }
}

function switchPhoto(i) { state.photo = i; renderAngles(); renderStudioViews(); showStage(); renderPicks(); }

const hold = $('#holdOrig');
hold.addEventListener('pointerdown', () => { hold._prev = $('#stageImg').src; $('#stageImg').src = state.selfieUrls[state.photo]; });
['pointerup', 'pointerleave'].forEach((ev) => hold.addEventListener(ev, () => { if (hold._prev) $('#stageImg').src = hold._prev; hold._prev = null; }));
$('#restartBtn').onclick = () => show('home');
$('#browsePhoto').onclick = async () => {
  const frame = state.picks.find(f => f.id === state.active);
  await openStudio({ image: state.selfieUrls[state.photo] });
  if (frame && studio?.src) selectFrame(frame);
};
$('#toLiveBtn').onclick = () => openStudio({ camera: true });

community = setupCommunity({
  show, openCamera: () => openStudio({ camera: true }), studio: () => studio,
  api, toast, cart: state.cart, renderCart,
});
loadSamples().catch(() => { });

// Test hook for automated end-to-end checks (headless browsers have no camera).
window.__lensai = { openStudio, S, get studio() { return studio; }, selectFrame, applyDesign, capture };
