// Live AR try-on engine: webcam (or a still photo) -> on-device face tracking -> 3D glasses rendered
// with Three.js in true millimetres, with face occlusion, real-time environment reflections,
// background replacement and time-of-day relighting. Frames, colours and lenses swap instantly:
// only materials/textures change, the camera, tracker and render loop keep running.
import * as THREE from 'three';
import { RoomEnvironment } from '/vendor/three/addons/RoomEnvironment.js';
import { Tracker } from './tracker.js';
import { IRIS_MM, L_IRIS_RING, PoseFilter, R_IRIS_RING, RunningMedian, eulerDeg, inverse, robustSimilarity } from './pose.js';
import { drawFrame, swatchRGB } from './frameart.js';

// Same placement constants as the photo-real server renderer (app/core/render.py).
const WRAP_MM = 7.0;
const PANTO_TAN = 0.14;
const PUPIL_ABOVE_MM = 2.5;
const FIT_RATIO = 0.985;

const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

// Time-of-day simulation. `grade` drives the camera-image shader, the rest drives the 3D lights so
// the glasses and the shopper are always lit by the same sun / lamp.
export const LIGHT_PRESETS = {
  studio: {
    label: 'As is', icon: '◐',
    grade: { exposure: 1, tint: [1, 1, 1], contrast: 1, sat: 1, lift: 0, vignette: 0, grain: 0 },
    key: { dir: [0.2, 0.4, 1], color: [1, 1, 1], strength: 0 },
    hemi: { sky: 0xffffff, ground: 0x8a8a8a, intensity: 2.6 }, sun: { color: 0xffffff, intensity: 1.1, dir: [0.3, 0.6, 1] }, env: 0.9,
  },
  morning: {
    label: 'Morning', icon: '🌅',
    grade: { exposure: 1.06, tint: [1.03, 1.0, 0.95], contrast: 0.95, sat: 1.0, lift: 0.05, vignette: 0.1, grain: 0 },
    key: { dir: [-0.65, 0.45, 0.6], color: [1.0, 0.94, 0.84], strength: 0.28 },
    hemi: { sky: 0xeef4ff, ground: 0x9b8f80, intensity: 2.6 }, sun: { color: 0xfff1d8, intensity: 1.6, dir: [-0.7, 0.5, 0.6] }, env: 1.0,
  },
  day: {
    label: 'Afternoon', icon: '☀️',
    grade: { exposure: 1.1, tint: [1.0, 1.0, 1.01], contrast: 1.08, sat: 1.06, lift: 0.02, vignette: 0.06, grain: 0 },
    key: { dir: [0.1, 0.9, 0.45], color: [1, 1, 0.97], strength: 0.25 },
    hemi: { sky: 0xffffff, ground: 0x9a9a9a, intensity: 2.8 }, sun: { color: 0xffffff, intensity: 2.0, dir: [0.1, 0.9, 0.5] }, env: 1.1,
  },
  evening: {
    label: 'Evening', icon: '🌇',
    grade: { exposure: 0.92, tint: [1.16, 0.96, 0.74], contrast: 1.08, sat: 1.12, lift: 0.0, vignette: 0.32, grain: 0.01 },
    key: { dir: [0.85, 0.15, 0.5], color: [1.25, 0.82, 0.48], strength: 0.45 },
    hemi: { sky: 0xffc89a, ground: 0x5a4060, intensity: 2.0 }, sun: { color: 0xffa860, intensity: 2.2, dir: [0.9, 0.15, 0.4] }, env: 0.8,
  },
  night: {
    label: 'Night', icon: '🌙',
    grade: { exposure: 0.62, tint: [0.78, 0.86, 1.22], contrast: 1.12, sat: 0.82, lift: 0.0, vignette: 0.5, grain: 0.035 },
    key: { dir: [-0.6, 0.3, 0.75], color: [1.3, 0.95, 0.65], strength: 0.42 },
    hemi: { sky: 0x445a9a, ground: 0x151520, intensity: 1.4 }, sun: { color: 0xffc98a, intensity: 1.5, dir: [-0.6, 0.3, 0.8] }, env: 0.55,
  },
};

export const LENSES = {
  clear: { label: 'Clear', color: [0.86, 0.92, 0.97], opacity: 0.10, metal: 0, rough: 0.04, env: 1.0 },
  bluecut: { label: 'Blue Cut', color: [0.72, 0.84, 1.0], opacity: 0.16, metal: 0, rough: 0.03, env: 1.6 },
  grey: { label: 'Grey Sun', color: [0.16, 0.17, 0.18], opacity: 0.74, metal: 0, rough: 0.05, env: 1.0 },
  brown: { label: 'Brown Sun', color: [0.36, 0.21, 0.10], opacity: 0.68, metal: 0, rough: 0.05, env: 1.0 },
  green: { label: 'G-15 Green', color: [0.18, 0.27, 0.18], opacity: 0.72, metal: 0, rough: 0.05, env: 1.0 },
  gradient: { label: 'Gradient', color: [0.22, 0.2, 0.22], opacity: 0.82, metal: 0, rough: 0.05, env: 1.0, gradient: true },
  mirror: { label: 'Mirror Blue', color: [0.3, 0.55, 1.0], opacity: 0.8, metal: 1, rough: 0.12, env: 2.0 },
};

export const BACKGROUNDS = ['original', 'blur', 'studio', 'office', 'cafe', 'beach', 'city'];

// ---------------------------------------------------------------------------------------------
// Procedural backgrounds (bokeh scenes drawn once on a canvas; no stock assets needed)
// ---------------------------------------------------------------------------------------------
function bokehScene(name) {
  const c = Object.assign(document.createElement('canvas'), { width: 960, height: 720 });
  const g = c.getContext('2d');
  let s = 17;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const grad = (stops, x0 = 0, y0 = 0, x1 = 0, y1 = 720) => {
    const lg = g.createLinearGradient(x0, y0, x1, y1);
    stops.forEach(([o, col]) => lg.addColorStop(o, col));
    g.fillStyle = lg; g.fillRect(0, 0, 960, 720);
  };
  const bokeh = (n, cols, rmin, rmax, ymin = 0, ymax = 720, a = 0.35) => {
    for (let i = 0; i < n; i++) {
      const x = rnd() * 960, y = ymin + rnd() * (ymax - ymin), r = rmin + rnd() * (rmax - rmin);
      const rg = g.createRadialGradient(x, y, 0, x, y, r);
      const col = cols[Math.floor(rnd() * cols.length)];
      rg.addColorStop(0, `rgba(${col},${a})`); rg.addColorStop(0.75, `rgba(${col},${a * 0.8})`); rg.addColorStop(1, `rgba(${col},0)`);
      g.fillStyle = rg; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
    }
  };
  if (name === 'studio') {
    const rg = g.createRadialGradient(480, 300, 40, 480, 360, 700);
    rg.addColorStop(0, '#ffffff'); rg.addColorStop(0.6, '#e9ecf4'); rg.addColorStop(1, '#c9cedb');
    g.fillStyle = rg; g.fillRect(0, 0, 960, 720);
  } else if (name === 'office') {
    grad([[0, '#dfe6ee'], [0.55, '#c7d2dc'], [1, '#8d97a3']]);
    g.fillStyle = 'rgba(255,255,255,0.55)';
    for (let i = 0; i < 6; i++) g.fillRect(40 + i * 150, 60, 110, 330); // windows
    g.filter = 'blur(18px)'; g.drawImage(c, 0, 0); g.filter = 'none';
    bokeh(18, ['255,255,255', '200,220,255'], 20, 60, 40, 380, 0.25);
    grad([[0, 'rgba(0,0,0,0)'], [0.7, 'rgba(60,70,80,0.0)'], [1, 'rgba(60,70,80,0.35)']]);
  } else if (name === 'cafe') {
    grad([[0, '#3b2a20'], [0.5, '#6b4a33'], [1, '#2a1c14']]);
    bokeh(70, ['255,196,120', '255,160,80', '255,220,170'], 12, 46, 0, 520, 0.45);
    g.filter = 'blur(6px)'; g.drawImage(c, 0, 0); g.filter = 'none';
  } else if (name === 'beach') {
    grad([[0, '#7cc4ef'], [0.45, '#bfe5f7'], [0.55, '#3aa0c8'], [0.68, '#7fd0d8'], [0.72, '#f0dcb0'], [1, '#e3c48d']]);
    bokeh(20, ['255,255,255'], 20, 50, 380, 520, 0.25);
    g.filter = 'blur(10px)'; g.drawImage(c, 0, 0); g.filter = 'none';
  } else if (name === 'city') {
    grad([[0, '#0b1030'], [0.6, '#1d1f4a'], [1, '#311b3f']]);
    bokeh(90, ['255,200,90', '255,90,120', '90,200,255', '255,255,255'], 8, 38, 120, 720, 0.55);
    g.filter = 'blur(5px)'; g.drawImage(c, 0, 0); g.filter = 'none';
  }
  return c;
}

// ---------------------------------------------------------------------------------------------
// Shaders
// ---------------------------------------------------------------------------------------------
const BG_VERT = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
const BG_FRAG = `
precision highp float;
varying vec2 vUv;
uniform sampler2D uVideo, uMask, uBg, uBlur;
uniform int uBgMode;            // 0 original, 1 blur, 2 image
uniform float uHasMask, uAspect, uTime;
uniform vec2 uBgScale, uStep;
uniform vec3 uTint;
uniform float uExposure, uContrast, uSat, uLift, uVignette, uGrain;
uniform vec3 uKeyDir, uKeyColor;
uniform float uKeyStrength;
uniform vec2 uFaceC;
uniform float uFaceR;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233)) + uTime) * 43758.5453); }
// Upsample uncertain edges using nearby pixels of similar colour. Keep
// solid foreground and background cheap and avoid feathering across hair.
float matte(vec2 uv, vec3 colour) {
  float a = texture2D(uMask, vec2(uv.x, 1.0 - uv.y)).r;
  if (a < 0.02 || a > 0.98) return step(0.5, a);
  float sum = a, weights = 1.0;
  for (int y = -1; y <= 1; ++y) {
    for (int x = -1; x <= 1; ++x) {
      if (x == 0 && y == 0) continue;
      vec2 p = uv + vec2(float(x), float(y)) * uStep;
      vec3 delta = texture2D(uVideo, p).rgb - colour;
      float weight = 1.0 / (1.0 + 60.0 * dot(delta, delta));
      sum += texture2D(uMask, vec2(p.x, 1.0 - p.y)).r * weight;
      weights += weight;
    }
  }
  return smoothstep(0.18, 0.84, sum / weights);
}
void main(){
  vec3 cam = texture2D(uVideo, vUv).rgb;
  float m = 1.0;
  if (uHasMask > 0.5) m = matte(vUv, cam);
  vec3 bg = cam;
  if (uBgMode == 1) bg = texture2D(uBlur, vUv).rgb;
  else if (uBgMode == 2) bg = texture2D(uBg, (vUv - 0.5) * uBgScale + 0.5).rgb;
  // Directional key light on the person, using the face as a sphere proxy for normals.
  vec2 d = (vUv - uFaceC) * vec2(uAspect, 1.0) / uFaceR;
  float r2 = dot(d, d);
  vec3 n = normalize(vec3(d * vec2(1.0, 1.0), sqrt(max(0.0, 1.0 - min(r2, 0.98)))));
  float lam = max(dot(n, normalize(uKeyDir)), 0.0);
  float near = exp(-max(r2 - 1.0, 0.0) * 0.35);
  vec3 lit = cam * ((1.0 - uKeyStrength * 0.6) + uKeyColor * uKeyStrength * (lam * 1.35 * near + 0.25 * (1.0 - near)));
  vec3 c = mix(bg, lit, m);
  c = c * uExposure * uTint;
  c = (c - 0.5) * uContrast + 0.5;
  float l = dot(c, vec3(0.299, 0.587, 0.114));
  c = mix(vec3(l), c, uSat);
  c = c * (1.0 - uLift) + uLift;
  vec2 q = vUv - 0.5;
  c *= 1.0 - uVignette * smoothstep(0.25, 0.85, length(q * vec2(uAspect, 1.0)) / max(uAspect, 1.0) * 1.4);
  c += (hash(vUv * 512.0) - 0.5) * uGrain;
  gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}`;

const lerp = (a, b, t) => a + (b - a) * t;
const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

// ---------------------------------------------------------------------------------------------
export class Studio {
  constructor(canvas, { onStatus = () => { }, onFace = () => { }, onError = console.warn } = {}) {
    this.canvas = canvas;
    this.onStatus = onStatus;
    this.onFace = onFace;
    this.onError = onError;
    this.tracker = new Tracker();
    this.poseFilter = new PoseFilter();
    this.scaleMed = new RunningMedian(60);
    this.running = false;
    this.light = 'studio';
    this.bgMode = 'original';
    this.lensKey = 'clear';
    this.look = null;
    this.grade = structuredClone(LIGHT_PRESETS.studio.grade);
    this.key = structuredClone(LIGHT_PRESETS.studio.key);
    this.origin = null;
    this.ears = null;
    this.fps = 0;
    this._frameToken = 0;
  }

  async init() {
    this.onStatus('Loading face tracker…');
    const [canon] = await Promise.all([fetch('/api/canonical').then((r) => r.json()), this.tracker.init()]);
    this.canon = canon.vertices;
    this.rigid = canon.rigid;
    this.tris = canon.triangles;
    this._setupThree();
  }

  // ---------------- sources ----------------
  async useCamera() {
    this.stopSource();
    const id = this.sourceId;
    this.onStatus('Starting camera…');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
    });
    if (id !== this.sourceId) { stream.getTracks().forEach(t => t.stop()); return false; }
    this.stream = stream;
    const video = document.createElement('video');
    Object.assign(video, { playsInline: true, muted: true, srcObject: stream });
    try { await video.play(); }
    catch (err) {
      if (id !== this.sourceId) return false;
      this.stopSource();
      throw err;
    }
    if (id !== this.sourceId) return false;
    this._setSource(video, video.videoWidth, video.videoHeight, false);
    return true;
  }

  async useImage(url) {
    this.stopSource();
    const id = this.sourceId;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = url;
    await img.decode();
    if (id !== this.sourceId) return false;
    const s = Math.min(1, 1280 / Math.max(img.naturalWidth, img.naturalHeight));
    const c = Object.assign(document.createElement('canvas'), {
      width: Math.round(img.naturalWidth * s), height: Math.round(img.naturalHeight * s),
    });
    c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
    this._setSource(c, c.width, c.height, true);
    return true;
  }

  _setSource(el, w, h, still) {
    this.src = { el, w, h, still };
    this.tracker.mask = null;
    this._hasMask = this._maskFresh = this._blurFresh = false;
    this._lastVideoTime = -1;
    this.poseFilter.reset();
    this.scaleMed.reset();
    this.origin = null; this.ears = null; this.landmarks = null; this._stillDone = false;
    this.renderer.setSize(w, h, false);
    Object.assign(this.camera, { left: 0, right: w, top: 0, bottom: -h });
    this.camera.updateProjectionMatrix();
    if (this.videoTex) this.videoTex.dispose();
    this.videoTex = still ? new THREE.CanvasTexture(el) : new THREE.VideoTexture(el);
    this.videoTex.colorSpace = THREE.NoColorSpace;
    this.videoTex.minFilter = THREE.LinearFilter;
    this.bgMat.uniforms.uVideo.value = this.videoTex;
    this.bgMat.uniforms.uAspect.value = w / h;
    this.blurCanvas.width = 240; this.blurCanvas.height = Math.round(240 * h / w);
    this._fitBgImage();
    this.sun.target.position.set(w / 2, -h / 2, 0);
    if (!this.running) { this.running = true; this._loop(); }
  }

  stopSource() {
    this.sourceId = (this.sourceId || 0) + 1;
    this.src = null;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.loopId);
    this.stopSource();
  }

  // ---------------- three.js scene ----------------
  _setupThree() {
    const r = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, preserveDrawingBuffer: true });
    r.autoClear = false;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.setPixelRatio(1);
    this.renderer = r;

    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(0, 1, 0, -1, 1, 200000);
    this.camera.position.z = 100000;
    const pmrem = new THREE.PMREMGenerator(r);
    this.envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envTex;
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x888888, 2.6);
    this.sun = new THREE.DirectionalLight(0xffffff, 1.1);
    this.scene.add(this.hemi, this.sun, this.sun.target);

    // Camera image + background replacement + relighting, drawn first as a full-screen quad.
    this.blurCanvas = document.createElement('canvas');
    this.blurTex = new THREE.CanvasTexture(this.blurCanvas);
    this.blurTex.colorSpace = THREE.NoColorSpace;
    this.maskTex = new THREE.DataTexture(new Uint8Array(4), 1, 1, THREE.RedFormat);
    this.bgMat = new THREE.ShaderMaterial({
      vertexShader: BG_VERT, fragmentShader: BG_FRAG, depthTest: false, depthWrite: false,
      uniforms: {
        uStep: { value: new THREE.Vector2() }, uVideo: { value: null }, uMask: { value: this.maskTex }, uBg: { value: null }, uBlur: { value: this.blurTex },
        uBgMode: { value: 0 }, uHasMask: { value: 0 }, uAspect: { value: 1 }, uTime: { value: 0 }, uBgScale: { value: new THREE.Vector2(1, 1) },
        uTint: { value: new THREE.Vector3(1, 1, 1) }, uExposure: { value: 1 }, uContrast: { value: 1 }, uSat: { value: 1 },
        uLift: { value: 0 }, uVignette: { value: 0 }, uGrain: { value: 0 },
        uKeyDir: { value: new THREE.Vector3(0, 0, 1) }, uKeyColor: { value: new THREE.Vector3(1, 1, 1) }, uKeyStrength: { value: 0 },
        uFaceC: { value: new THREE.Vector2(0.5, 0.5) }, uFaceR: { value: 0.3 },
      },
    });
    this.bgScene = new THREE.Scene();
    this.bgScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.bgMat));
    this.bgCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    // Invisible face mesh that writes depth only: hides the temple arms behind the head/cheeks.
    const occGeo = new THREE.BufferGeometry();
    occGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(468 * 3), 3));
    occGeo.setIndex(this.tris.flat());
    this.occluder = new THREE.Mesh(occGeo, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide }));
    this.occluder.renderOrder = 0;
    this.occluder.frustumCulled = false;
    this.scene.add(this.occluder);

    // Glasses rig: children are authored in millimetres in the head's frame.
    this.rig = new THREE.Group();
    this.rig.matrixAutoUpdate = false;
    this.rig.visible = false;
    this.scene.add(this.rig);
  }

  // ---------------- look management (instant swaps) ----------------
  /**
   * look = {type:'catalog', frame} | {type:'design', design}
   * Builds textures/materials only - tracking and camera keep running.
   */
  async setLook(look) {
    const token = ++this._frameToken;
    let asset;
    if (look.type === 'catalog' && look.frame.texture_url) {
      const f = look.frame;
      const [front, lens] = await Promise.all([loadImage(f.texture_url), loadImage(f.lens_url)]);
      if (token !== this._frameToken) return; // a newer selection won
      const W = f.width;
      const ppm = front.naturalWidth / W;
      const frontC = toCanvas(front);
      const sunglass = f.kind === 'sunglasses';
      if (sunglass) fadeLensArea(frontC, lens, 0.22); // real tinted lenses still show the eyes a little
      asset = {
        front: frontC, lens: toCanvas(lens), ppm, cy: f.lens_cy * front.naturalHeight, width: W,
        baseColor: hexRGB(f.color), material: f.material, sunglass, rim: f.rim,
      };
    } else {
      const d = look.design ?? look.frame;
      const a = drawFrame(d);
      asset = { ...a, material: d.material, sunglass: false, rim: d.rim };
    }
    this.look = look;
    this._buildGlasses(asset);
  }

  _buildGlasses(a) {
    for (const ch of [...this.rig.children]) {
      this.rig.remove(ch);
      ch.geometry?.dispose();
      if (ch.material) { ch.material.map?.dispose(); ch.material.alphaMap?.dispose(); ch.material.dispose(); }
    }
    this.asset = a;
    const tw = a.front.width, th = a.front.height;
    const W = tw / a.ppm;
    const topY = a.cy / a.ppm, botY = (a.cy - th) / a.ppm;
    const geo = frontGeometry(W, topY, botY, a.width / 2);
    const metal = a.material === 'metal' || a.material === 'titanium';

    // contact shadow (blurred silhouette, pushed back towards the skin)
    const shadowC = blurredSilhouette(a.front, Math.max(4, a.ppm * 1.4));
    const shadowTex = new THREE.CanvasTexture(shadowC);
    const shadow = new THREE.Mesh(geo.clone(), new THREE.MeshBasicMaterial({
      color: 0x000000, map: shadowTex, transparent: true, opacity: 0.28, depthTest: false, depthWrite: false,
    }));
    shadow.position.set(0, -1.6, -6);
    shadow.renderOrder = 1;

    // lenses
    const lensTex = new THREE.CanvasTexture(lensAlphaCanvas(a.lens, false));
    const lens = new THREE.Mesh(geo.clone(), new THREE.MeshStandardMaterial({
      transparent: true, depthTest: false, depthWrite: false, alphaMap: lensTex, side: THREE.DoubleSide,
    }));
    lens.position.z = -0.6;
    lens.renderOrder = 3;
    lens.visible = !a.sunglass;

    // frame front
    const tex = new THREE.CanvasTexture(a.front);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    const front = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      map: tex, transparent: true, alphaTest: 0.03, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      roughness: metal ? 0.3 : 0.38, metalness: metal ? 0.25 : 0.0, envMapIntensity: 1,
    }));
    front.renderOrder = 4;

    // temples: one ribbon per side, positions updated every frame to reach the ears
    const temples = [-1, 1].map((side) => {
      const g = new THREE.BufferGeometry();
      const n = 12;
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array((n + 1) * 4 * 3), 3));
      g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array((n + 1) * 4 * 3), 3));
      const col = new Float32Array((n + 1) * 4 * 4);
      for (let i = 0; i <= n; i++) {
        const t = i / n, alpha = Math.min(1, Math.max(0, (0.97 - t) / 0.22)), sh = 1 - 0.4 * t;
        for (let k = 0; k < 4; k++) col.set([sh, sh, sh, alpha], (i * 4 + k) * 4);
      }
      g.setAttribute('color', new THREE.BufferAttribute(col, 4));
      const idx = [];
      for (let i = 0; i < n; i++) {
        const b = i * 4, c = (i + 1) * 4;
        idx.push(b, c, b + 1, b + 1, c, c + 1); // outer face
        idx.push(b + 2, c + 2, b + 3, b + 3, c + 2, c + 3); // top face
      }
      g.setIndex(idx);
      const [cr, cg, cb] = a.baseColor.map((v) => v / 255);
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({
        color: new THREE.Color().setRGB(cr, cg, cb, THREE.SRGBColorSpace), vertexColors: true, transparent: true,
        side: THREE.DoubleSide, roughness: metal ? 0.3 : 0.45, metalness: metal ? 0.6 : 0,
      }));
      m.userData = { side, n, thick: { acetate: 4.5, tr90: 3.8, metal: 1.8, titanium: 1.6 }[a.material] || 3 };
      m.renderOrder = 2;
      m.frustumCulled = false;
      return m;
    });
    this.parts = { front, lens, shadow, temples };
    this.rig.add(shadow, ...temples, lens, front);
    this.setLens(this.lensKey);
    this._applyLight(true);
  }

  setLens(key) {
    this.lensKey = key;
    if (!this.parts) return;
    const L = LENSES[key];
    const m = this.parts.lens.material;
    const sunglassFrame = this.asset.sunglass;
    this.parts.lens.visible = !sunglassFrame || key !== 'clear';
    m.color.setRGB(...L.color, THREE.SRGBColorSpace);
    m.opacity = L.opacity;
    m.metalness = L.metal;
    m.roughness = L.rough;
    m.envMapIntensity = L.env * LIGHT_PRESETS[this.light].env;
    if (m.alphaMap) m.alphaMap.dispose();
    m.alphaMap = new THREE.CanvasTexture(lensAlphaCanvas(this.asset.lens, !!L.gradient));
    m.needsUpdate = true;
  }

  setLight(name) { this.light = name; this._applyLight(); }

  _applyLight() {
    const P = LIGHT_PRESETS[this.light];
    this.hemi.color.set(P.hemi.sky); this.hemi.groundColor.set(P.hemi.ground); this.hemi.intensity = P.hemi.intensity;
    this.sun.color.set(P.sun.color); this.sun.intensity = P.sun.intensity;
    if (this.src) {
      const d = v3(P.sun.dir).normalize().multiplyScalar(5000);
      this.sun.position.set(this.src.w / 2 + d.x, -this.src.h / 2 + d.y, d.z);
    }
    if (this.parts) {
      this.parts.front.material.envMapIntensity = P.env;
      this.parts.temples.forEach((t) => (t.material.envMapIntensity = P.env));
      this.parts.lens.material.envMapIntensity = LENSES[this.lensKey].env * P.env;
    }
  }

  async setBackground(mode, imageUrl = null) {
    const change = this.bgChange = Symbol();
    if (mode === 'custom' && imageUrl) {
      const img = new Image();
      img.src = imageUrl;
      await img.decode();
      if (this.bgChange !== change) return;
      this._setBgCanvas(toCanvas(img));
    } else if (!['original', 'blur'].includes(mode)) {
      this._setBgCanvas(bokehScene(mode));
    }
    this._blurFresh = false;
    this.bgMode = mode;
    this.bgMat.uniforms.uBgMode.value = mode === 'original' ? 0 : mode === 'blur' ? 1 : 2;
  }

  _setBgCanvas(c) {
    this.bgMat.uniforms.uBg.value?.dispose();
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.NoColorSpace;
    this.bgMat.uniforms.uBg.value = t;
    this._bgAspect = c.width / c.height;
    this._fitBgImage();
  }

  _fitBgImage() { // cover-fit the background image to the video aspect
    if (!this.src || !this._bgAspect) return;
    const va = this.src.w / this.src.h, ba = this._bgAspect;
    this.bgMat.uniforms.uBgScale.value.set(va > ba ? 1 : va / ba, va > ba ? ba / va : 1);
  }

  // ---------------- per-frame ----------------
  _loop() {
    if (!this.running) return;
    this.loopId = requestAnimationFrame(() => this._loop());
    if (!this.src) return;
    const t0 = performance.now();
    try { this._tick(); } catch (e) { console.error(e); }
    const dt = performance.now() - (this._lastT || t0);
    this._lastT = performance.now();
    this.fps = lerp(this.fps || 30, 1000 / Math.max(dt, 1), 0.08);
  }

  _tick() {
    const { el, w, h, still } = this.src;
    if (!still && el.readyState < 2) return;
    const fresh = still ? !this._stillDone : el.currentTime !== this._lastVideoTime;
    // Segmentation only runs when a background/light effect actually needs the person mask.
    const needSeg = this.bgMode !== 'original' || this.light !== 'studio';
    if (fresh) {
      this._lastVideoTime = el.currentTime;
      const lm = this.tracker.detect(el);
      this.landmarks = lm;
      if (lm) this._updateFace(lm, w, h);
      else this.onFace(null);
      if (still) { this._stillDone = true; this.videoTex.needsUpdate = true; }
      this._maskFresh = false;
    }
    if (!needSeg) this._maskFresh = false;
    if (needSeg && !this.tracker.segmenter && !this._loadingMask) {
      this._loadingMask = true;
      this.tracker.prepareMask().catch(() => {
        this.setBackground('original');
        this.setLight('studio');
        this.onError('Could not load background effects. Please retry.');
      }).finally(() => { this._loadingMask = false; });
    }
    if (needSeg && this.tracker.segmenter && !this._maskFresh) {
      const m = this.tracker.segment(this.src);
      this._hasMask = !!m;
      if (m) this._uploadMask(m);
      this._maskFresh = !!m;
    }
    this.bgMat.uniforms.uHasMask.value = needSeg && this._hasMask ? 1 : 0;
    if (this.bgMode === 'blur' && (fresh || !this._blurFresh)) {
      const g = this.blurCanvas.getContext('2d');
      // Replace the previous frame entirely so moving subjects leave no trails.
      const { width, height } = this.blurCanvas;
      g.clearRect(0, 0, width, height);
      g.filter = 'blur(7px)';
      g.drawImage(el, 0, 0, width, height);
      g.filter = 'none';
      this.blurTex.needsUpdate = true;
      this._blurFresh = true;
    }
    this._animateGrade();
    this.rig.visible = !!(this.landmarks && this.pose && this.parts);
    if (this.rig.visible) this._placeGlasses();
    this.renderer.clear();
    this.renderer.render(this.bgScene, this.bgCam);
    this.renderer.render(this.scene, this.camera);
  }

  _uploadMask(m) {
    if (this.maskTex.image.width !== m.width || this.maskTex.image.height !== m.height) {
      this.maskTex.dispose();
      this.maskTex = new THREE.DataTexture(m.data, m.width, m.height, THREE.RedFormat);
      this.maskTex.minFilter = this.maskTex.magFilter = THREE.LinearFilter;
      this.bgMat.uniforms.uMask.value = this.maskTex;
    } else {
      this.maskTex.image.data = m.data;
    }
    this.bgMat.uniforms.uStep.value.set(2 / m.width, 2 / m.height);
    this.maskTex.needsUpdate = true;
    this._hasMask = true;
  }

  _animateGrade() { // smooth 0.4 s transitions between time-of-day presets
    const P = LIGHT_PRESETS[this.light], k = 0.12, g = this.grade, u = this.bgMat.uniforms;
    for (const key of ['exposure', 'contrast', 'sat', 'lift', 'vignette', 'grain']) g[key] = lerp(g[key], P.grade[key], k);
    g.tint = g.tint.map((v, i) => lerp(v, P.grade.tint[i], k));
    this.key.strength = lerp(this.key.strength, P.key.strength, k);
    this.key.color = this.key.color.map((v, i) => lerp(v, P.key.color[i], k));
    this.key.dir = this.key.dir.map((v, i) => lerp(v, P.key.dir[i], k));
    u.uExposure.value = g.exposure; u.uContrast.value = g.contrast; u.uSat.value = g.sat;
    u.uLift.value = g.lift; u.uVignette.value = g.vignette; u.uGrain.value = g.grain;
    u.uTint.value.set(...g.tint);
    u.uKeyStrength.value = this.key.strength;
    u.uKeyColor.value.set(...this.key.color);
    u.uKeyDir.value.set(...this.key.dir);
    u.uTime.value = (performance.now() % 1000) / 1000;
  }

  _updateFace(lm, w, h) {
    const Q = new Array(478);
    for (let i = 0; i < lm.length; i++) Q[i] = [lm[i].x * w, -lm[i].y * h, -lm[i].z * w];
    const src = this.rigid.map((i) => this.canon[i]);
    const dst = this.rigid.map((i) => Q[i]);
    const raw = robustSimilarity(src, dst);
    const faceW = Math.hypot(Q[234][0] - Q[454][0], Q[234][1] - Q[454][1]);
    const sim = this.src.still ? raw : this.poseFilter.update(raw, faceW);
    const { yaw, pitch, roll } = eulerDeg(raw.R);

    // Metric scale from the iris, held in a long running median (it is a per-person constant).
    const irisD = (ring) => Math.max(
      Math.hypot(Q[ring[0]][0] - Q[ring[2]][0], Q[ring[0]][1] - Q[ring[2]][1]),
      Math.hypot(Q[ring[1]][0] - Q[ring[3]][0], Q[ring[1]][1] - Q[ring[3]][1]));
    if (Math.abs(yaw) < 28) {
      let mmPx = IRIS_MM / ((irisD(R_IRIS_RING) + irisD(L_IRIS_RING)) / 2);
      const ipdPx = Math.hypot(Q[468][0] - Q[473][0], Q[468][1] - Q[473][1], Q[468][2] - Q[473][2]);
      const ipd = ipdPx * mmPx;
      if (ipd < 50 || ipd > 76) mmPx *= Math.min(76, Math.max(50, ipd)) / ipd;
      this.scaleMed.push(raw.s * mmPx);
    }
    const mmPerUnit = this.scaleMed.value || 10; // canonical units are ~cm
    const upm = 1 / mmPerUnit;

    // Glasses anchor in the canonical head frame (same rule as the server renderer).
    const inv = (i) => inverse(raw, Q[i]);
    const p1 = inv(468), p2 = inv(473), n1 = inv(168), n2 = inv(6), b1 = inv(105), b2 = inv(334);
    const o = [
      ((p1[0] + p2[0]) / 2 + (n1[0] + n2[0]) / 2) / 2,
      (p1[1] + p2[1]) / 2 - PUPIL_ABOVE_MM * upm,
      Math.max((n1[2] + n2[2]) / 2 + 3 * upm, Math.max(b1[2], b2[2]) + 2 * upm),
    ];
    const k = this.origin && !this.src.still ? 0.15 : 1;
    this.origin = this.origin ? this.origin.map((v, i) => lerp(v, o[i], k)) : o;
    const earL = mid(inv(234), inv(127)), earR = mid(inv(454), inv(356));
    const toMm = (p) => p.map((v, i) => (v - this.origin[i]) / upm);
    const ears = [toMm(earL), toMm(earR)];
    this.ears = this.ears ? this.ears.map((e, j) => e.map((v, i) => lerp(v, ears[j][i], k))) : ears;

    // Occluder follows the live mesh.
    const pos = this.occluder.geometry.attributes.position;
    for (let i = 0; i < 468; i++) pos.setXYZ(i, Q[i][0], Q[i][1], Q[i][2] - 2);
    pos.needsUpdate = true;
    this.occluder.geometry.computeBoundingSphere();

    // Face centre/radius for the relighting shader (uv space).
    const cx = (Q[234][0] + Q[454][0]) / 2, cy = (Q[10][1] + Q[152][1]) / 2;
    this.bgMat.uniforms.uFaceC.value.set(cx / w, 1 + cy / h);
    this.bgMat.uniforms.uFaceR.value = Math.abs(Q[10][1] - Q[152][1]) / h * 0.62;

    this.pose = { sim, mmPerUnit, upm };
    const mmPx = mmPerUnit / raw.s;
    const faceWidthMm = Math.hypot(Q[234][0] - Q[454][0], Q[234][1] - Q[454][1], Q[234][2] - Q[454][2]) * mmPx;
    this.face = {
      yaw, pitch, roll, faceWidthMm, idealMm: faceWidthMm * FIT_RATIO, calibrated: this.scaleMed.buf.length >= (this.src.still ? 1 : 5),
      oval: FACE_OVAL.map((i) => [Q[i][0], -Q[i][1]])
    };
    this.onFace(this.face);
  }

  _placeGlasses() {
    const { sim, upm } = this.pose;
    const R = sim.R;
    const m = new THREE.Matrix4();
    const k = sim.s * upm; // px per mm
    const o = this.origin;
    const so = [0, 1, 2].map((r) => sim.s * (R[r][0] * o[0] + R[r][1] * o[1] + R[r][2] * o[2]) + sim.t[r]);
    m.set(
      R[0][0] * k, R[0][1] * k, R[0][2] * k, so[0],
      R[1][0] * k, R[1][1] * k, R[1][2] * k, so[1],
      R[2][0] * k, R[2][1] * k, R[2][2] * k, so[2],
      0, 0, 0, 1);
    this.rig.matrix.copy(m);
    this.rig.matrixWorldNeedsUpdate = true;
    this._updateTemples();
  }

  _updateTemples() {
    const a = this.asset;
    const half = a.width / 2;
    const hingeY = Math.min(a.cy / a.ppm * 0.55, 12);
    for (const t of this.parts.temples) {
      const { side, n, thick } = t.userData;
      const ear = this.ears[side < 0 ? 0 : 1];
      const hinge = [side * (half - 1.0), hingeY, -WRAP_MM];
      const end = [side * Math.max(Math.abs(ear[0]) + 3, half - 4), hingeY - 4, Math.min(ear[2] - 10, -40)];
      const pos = t.geometry.attributes.position, nor = t.geometry.attributes.normal;
      const tw = thick * 0.45;
      for (let i = 0; i <= n; i++) {
        const u = i / n;
        const x = lerp(hinge[0], end[0], u) + side * Math.sin(Math.PI * u) * 2.5;
        const y = lerp(hinge[1], end[1], u), z = lerp(hinge[2], end[2], u);
        const hh = thick * (1 - 0.35 * u) / 2;
        const b = i * 4;
        pos.setXYZ(b, x + side * tw, y + hh, z); pos.setXYZ(b + 1, x + side * tw, y - hh, z); // outer face
        pos.setXYZ(b + 2, x - side * tw, y + hh, z); pos.setXYZ(b + 3, x + side * tw, y + hh, z); // top face
        nor.setXYZ(b, side, 0, 0); nor.setXYZ(b + 1, side, 0, 0);
        nor.setXYZ(b + 2, 0, 1, 0); nor.setXYZ(b + 3, 0, 1, 0);
      }
      pos.needsUpdate = true; nor.needsUpdate = true;
    }
  }

  // ---------------- capture ----------------
  /** Current composited view (what the shopper sees), mirrored like the preview when asked. */
  snapshot(mirror = true, maxSide = 960) {
    const { w, h } = this.src;
    const s = Math.min(1, maxSide / Math.max(w, h));
    const c = Object.assign(document.createElement('canvas'), { width: Math.round(w * s), height: Math.round(h * s) });
    const g = c.getContext('2d');
    if (mirror) { g.translate(c.width, 0); g.scale(-1, 1); }
    g.drawImage(this.canvas, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.9);
  }

  /** The raw camera frame without glasses (input for the server's photo-real renderer). */
  rawFrameBlob(mirror = false) {
    const { el, w, h } = this.src;
    const c = Object.assign(document.createElement('canvas'), { width: w, height: h });
    const ctx = c.getContext('2d');
    if (mirror) ctx.setTransform(-1, 0, 0, 1, w, 0);
    ctx.drawImage(el, 0, 0, w, h);
    return new Promise((res) => c.toBlob(res, 'image/jpeg', 0.92));
  }
}

// ---------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------
function mid(a, b) { return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]; }
function hexRGB(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }

const _imgCache = new Map();
function loadImage(url) {
  if (!_imgCache.has(url)) {
    const p = new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
    _imgCache.set(url, p);
    p.catch(() => _imgCache.delete(url));
  }
  return _imgCache.get(url);
}
function toCanvas(img) {
  const c = Object.assign(document.createElement('canvas'), { width: img.naturalWidth || img.width, height: img.naturalHeight || img.height });
  c.getContext('2d').drawImage(img, 0, 0);
  return c;
}
function fadeLensArea(frontC, lensImg, amount) {
  const g = frontC.getContext('2d');
  const id = g.getImageData(0, 0, frontC.width, frontC.height);
  const l = toCanvas(lensImg).getContext('2d').getImageData(0, 0, frontC.width, frontC.height).data;
  for (let i = 3; i < id.data.length; i += 4) id.data[i] *= 1 - amount * (l[i - 3] / 255);
  g.putImageData(id, 0, 0);
}
/** Opaque greyscale canvas (alphaMap reads the green channel). */
function lensAlphaCanvas(lens, gradient) {
  const c = Object.assign(document.createElement('canvas'), { width: lens.width, height: lens.height });
  const g = c.getContext('2d');
  g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height);
  g.drawImage(lens, 0, 0);
  if (gradient) {
    g.globalCompositeOperation = 'multiply';
    const lg = g.createLinearGradient(0, 0, 0, c.height);
    lg.addColorStop(0.15, '#fff'); lg.addColorStop(0.85, '#333');
    g.fillStyle = lg; g.fillRect(0, 0, c.width, c.height);
  }
  return c;
}
function blurredSilhouette(front, blurPx) {
  const pad = Math.ceil(blurPx * 2);
  const c = Object.assign(document.createElement('canvas'), { width: front.width, height: front.height });
  const g = c.getContext('2d');
  g.filter = `blur(${blurPx}px)`;
  g.drawImage(front, 0, 0);
  g.filter = 'none';
  g.globalCompositeOperation = 'source-in';
  g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height);
  void pad;
  return c;
}
/** Curved (face-form wrap) and pantoscopically tilted frame-front surface, in mm. */
function frontGeometry(W, topY, botY, half) {
  const nx = 36, pos = [], uv = [], idx = [];
  for (let i = 0; i <= nx; i++) {
    const u = i / nx, X = -W / 2 + u * W, wrap = WRAP_MM * (X / half) ** 2;
    pos.push(X, topY, -wrap + PANTO_TAN * topY, X, botY, -wrap + PANTO_TAN * botY);
    uv.push(u, 1, u, 0);
  }
  for (let i = 0; i < nx; i++) { const a = 2 * i; idx.push(a, a + 1, a + 2, a + 2, a + 1, a + 3); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
export { swatchRGB };
