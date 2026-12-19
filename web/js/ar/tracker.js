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
    [this.landmarker, this.segmenter] = await Promise.all([
      create(FaceLandmarker, {
        baseOptions: { modelAssetPath: '/models/face_landmarker.task' },
        runningMode: 'VIDEO', numFaces: 1,
        minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
      }),
      create(ImageSegmenter, {
        baseOptions: { modelAssetPath: '/models/selfie_segmenter.tflite' },
        runningMode: 'VIDEO', outputConfidenceMasks: true, outputCategoryMask: false,
      }),
    ]);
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
  segment(source) {
    let out = null;
    this.segmenter.segmentForVideo(source, this._ts(), (res) => {
      const m = res.confidenceMasks && res.confidenceMasks[0];
      if (!m) return;
      const f = m.getAsFloat32Array();
      if (!this.mask || this.mask.data.length !== f.length) {
        this.mask = { data: new Uint8Array(f.length), width: m.width, height: m.height };
      }
      const d = this.mask.data;
      for (let i = 0; i < f.length; i++) d[i] = f[i] * 255;
      out = this.mask;
    });
    return out;
  }
}
