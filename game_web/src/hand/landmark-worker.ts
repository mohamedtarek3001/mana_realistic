/**
 * Runs MediaPipe's Hand Landmarker off the main thread. Loaded as a classic worker because
 * MediaPipe loads its WASM glue with importScripts. The main thread sends camera frames as
 * ImageBitmaps (transferred, not copied) and gets raw landmarks back; smoothing and hand
 * assignment stay in tracker.ts so behaviour matches the main-thread path exactly.
 */
import { FilesetResolver, HandLandmarker, type HandLandmarkerOptions } from '@mediapipe/tasks-vision';

export type WorkerIn =
  | { type: 'init'; wasmBase: string; model: { buffer: ArrayBuffer } | { url: string }; options: Omit<HandLandmarkerOptions, 'baseOptions'> }
  | { type: 'frame'; t: number; bitmap: ImageBitmap };

type Pt = { x: number; y: number; z: number };
export type WorkerOut =
  | { type: 'ready'; delegate: 'GPU' | 'CPU' }
  | { type: 'error'; message: string }
  | { type: 'result'; t: number; ms: number; landmarks: Pt[][]; worldLandmarks: Pt[][] };

const scope = self as unknown as { postMessage(m: WorkerOut): void; onmessage: ((e: MessageEvent<WorkerIn>) => void) | null };
let landmarker: HandLandmarker | null = null;

const strip = (hands: { x: number; y: number; z: number }[][]): Pt[][] => hands.map((h) => h.map((p) => ({ x: p.x, y: p.y, z: p.z })));

scope.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    try {
      const fileset = await FilesetResolver.forVisionTasks(m.wasmBase);
      const asset = 'buffer' in m.model ? { modelAssetBuffer: new Uint8Array(m.model.buffer) } : { modelAssetPath: m.model.url };
      const make = (delegate: 'GPU' | 'CPU') => HandLandmarker.createFromOptions(fileset, { ...m.options, baseOptions: { ...asset, delegate } });
      let delegate: 'GPU' | 'CPU' = 'GPU';
      try { landmarker = await make('GPU'); } catch { delegate = 'CPU'; landmarker = await make('CPU'); }
      scope.postMessage({ type: 'ready', delegate });
    } catch (err) {
      scope.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  const t0 = performance.now();
  try {
    const res = landmarker ? landmarker.detectForVideo(m.bitmap, m.t) : null;
    scope.postMessage({ type: 'result', t: m.t, ms: performance.now() - t0, landmarks: res ? strip(res.landmarks) : [], worldLandmarks: res ? strip(res.worldLandmarks) : [] });
  } catch {
    scope.postMessage({ type: 'result', t: m.t, ms: performance.now() - t0, landmarks: [], worldLandmarks: [] });
  } finally {
    m.bitmap.close();
  }
};
