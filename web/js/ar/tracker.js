// On-device face tracking + person segmentation for the live studio (MediaPipe Tasks, WASM/WebGL).
// Everything runs in the shopper's browser: zero server cost per frame.
import { FaceLandmarker, FilesetResolver, ImageSegmenter } from '/vendor/tasks-vision/vision_bundle.mjs';

const WASM = '/vendor/tasks-vision/wasm';

async function create(Cls, opts) {
  // Prefer the GPU delegate; some browsers / headless setups only support CPU.
  try {
    return await Cls.createFromOptions(await FilesetResolver.forVisionTasks(WASM), {
      ...opts, baseOptions: { ...opts.baseOptions, delegate: 'GPU' },
    });
  } catch (e) {
    console.warn(`${Cls.name}: GPU delegate unavailable, using CPU`, e);
    return Cls.createFromOptions(await FilesetResolver.forVisionTasks(WASM), {
      ...opts, baseOptions: { ...opts.baseOptions, delegate: 'CPU' },
    });
  }
}

export class Tracker {
  constructor() { this.landmarker = null; this.segmenter = null; this.lastTs = 0; this.mask = null; }

  async init() {
    this.landmarker = await create(FaceLandmarker, {
      baseOptions: { modelAssetPath: '/models/face_landmarker.task' },
      runningMode: 'VIDEO', numFaces: 1,
      minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
    });
    this.input = document.createElement('canvas');
  }

  // Load the larger hair/skin/clothes model only when an effect needs it.
  prepareMask() {
    const load = file => create(ImageSegmenter, {
      baseOptions: { modelAssetPath: '/models/' + file },
      runningMode: 'VIDEO', outputConfidenceMasks: true, outputCategoryMask: false,
    });
    return this.loading ??= load('selfie_multiclass.tflite')
      .catch(() => load('selfie_segmenter.tflite'))
      .then(model => { this.segmenter = model; })
      .catch(err => { this.loading = null; throw err; });
  }

  _ts() { // MediaPipe requires strictly increasing timestamps
    const t = Math.max(performance.now(), this.lastTs + 1);
    this.lastTs = t;
    return t;
  }

  /** Returns 478 normalised landmarks [{x,y,z}] or null. */
  detect(source) {
    const res = this.landmarker.detectForVideo(source, this._ts());
    return res.faceLandmarks && res.faceLandmarks.length ? res.faceLandmarks[0] : null;
  }

  /** Person confidence mask as {data: Uint8Array, width, height} (0..255), or null. */
  segment({ el, w, h, still }) {
    // Bound the mask readback even when the camera delivers HD video.
    const scale = Math.min(1, 512 / Math.max(w, h));
    const width = Math.max(1, Math.round(w * scale));
    const height = Math.max(1, Math.round(h * scale));
    if (this.input.width !== width || this.input.height !== height) {
      Object.assign(this.input, { width, height });
    }
    this.input.getContext('2d').drawImage(el, 0, 0, width, height);
    let out = null;
    this.segmenter.segmentForVideo(this.input, this._ts(), (res) => {
      const m = res.confidenceMasks?.[0];
      if (!m) return;
      // Class zero is background in the multiclass model and foreground
      // in the single-channel fallback.
      const invert = res.confidenceMasks.length > 1;
      const f = m.getAsFloat32Array();
      const reuse = this.mask?.width === m.width && this.mask.height === m.height;
      if (!reuse) this.mask = { data: new Uint8ClampedArray(f.length), width: m.width, height: m.height };
      const d = this.mask.data;
      for (let i = 0; i < f.length; i++) {
        const next = (invert ? 1 - f[i] : f[i]) * 255;
        // Smooth small confidence changes without leaving trails behind motion.
        const stable = reuse && !still && Math.abs(d[i] - next) < 55;
        d[i] = stable ? d[i] * .55 + next * .45 : next;
      }
      out = this.mask;
    });
    return out;
  }
}
