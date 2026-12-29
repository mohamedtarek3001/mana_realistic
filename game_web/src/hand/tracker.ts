import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import type { WorkerIn, WorkerOut } from './landmark-worker.ts';

/**
 * Webcam hand tracking with MediaPipe's Hand Landmarker (21 landmarks per hand).
 * Runs on the GPU delegate in VIDEO mode and tracks two hands: the casting hand (`latest`) and the
 * movement hand (`other`), which can also cast. Landmarks are mirrored so
 * they match what the player sees (a selfie view).
 */

/** Keep following the same hand by position for this long after it was seen. */
const CONTINUITY_MS = 320;
/** How far (image units) a hand can jump between frames and still keep continuity. */
const CONTINUITY_DIST = 0.28;
/** Bridge tracking gaps up to this long (fast moves blur the hand out). */
const DROPOUT_MS = 180;
/** Minimum interval between MediaPipe detectForVideo calls (~30 Hz keeps a loaded Mac silky smooth). */
const INFER_INTERVAL_MS = 32;
/** Forget a hand after this long without fresh detections, even if the video stalls. */
const STALE_MS = 450;

/**
 * One Euro filter over 3D landmarks: strong smoothing when the hand is still
 * (no jitter), almost none when it moves fast (no lag on a swipe).
 */
class LandmarkFilter {
  private prev: Float64Array | null = null;
  /** Previous raw (unfiltered) sample, for the derivative (One Euro). */
  private prevRaw: Float64Array | null = null;
  private dprev: Float64Array | null = null;
  private t = 0;
  constructor(private minCutoff = 1.4, private beta = 8, private dCutoff = 1.2, private mode: 'image' | 'world' = 'image') {}
  reset(): void { this.prev = null; this.prevRaw = null; this.dprev = null; }
  apply(lm: { x: number; y: number; z: number }[], now: number): { x: number; y: number; z: number }[] {
    const raw = new Float64Array(lm.length * 3);
    if (this.mode === 'image') {
      lm.forEach((p, i) => { raw[i * 3] = 1 - p.x; raw[i * 3 + 1] = p.y; raw[i * 3 + 2] = p.z; });
    } else {
      lm.forEach((p, i) => { raw[i * 3] = -p.x; raw[i * 3 + 1] = p.y; raw[i * 3 + 2] = p.z; });
    }
    const alpha = (cutoff: number, dt: number): number => { const r = 2 * Math.PI * cutoff * dt; return r / (r + 1); };
    if (!this.prev || !this.prevRaw || !this.dprev) {
      this.prev = raw.slice(); this.dprev = new Float64Array(raw.length); this.t = now;
    } else {
      const dt = Math.max(1e-3, Math.min(0.15, (now - this.t) / 1000));
      this.t = now;
      const ad = alpha(this.dCutoff, dt);
      for (let i = 0; i < raw.length; i++) {
        const dx = (raw[i]! - this.prevRaw[i]!) / dt;
        const ed = this.dprev[i]! + ad * (dx - this.dprev[i]!);
        this.dprev[i] = ed;
        const a = alpha(this.minCutoff + this.beta * Math.abs(ed), dt);
        this.prev[i] = this.prev[i]! + a * (raw[i]! - this.prev[i]!);
      }
    }
    this.prevRaw = raw;
    const out: { x: number; y: number; z: number }[] = [];
    for (let i = 0; i < lm.length; i++) out.push({ x: this.prev[i * 3]!, y: this.prev[i * 3 + 1]!, z: this.prev[i * 3 + 2]! });
    return out;
  }
}

const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
/** Bundled copy (tools/copy-mediapipe.mjs), so the game and the desktop app track hands offline. */
const LOCAL_MODEL = 'mediapipe/hand_landmarker.task';

async function handModel(): Promise<{ buffer: ArrayBuffer } | { url: string }> {
  try {
    const r = await fetch(new URL(LOCAL_MODEL, document.baseURI));
    // The dev server answers missing files with index.html, so check it is really the model.
    if (r.ok && !(r.headers.get('content-type') ?? '').includes('text/html')) {
      return { buffer: await r.arrayBuffer() };
    }
  } catch { /* fall back to the hosted model */ }
  return { url: MODEL_URL };
}

const LANDMARKER_OPTIONS = {
  runningMode: 'VIDEO' as const,
  numHands: 2,
  minHandDetectionConfidence: 0.55, // fewer phantom hands from faces & clutter
  minHandPresenceConfidence: 0.42,
  minTrackingConfidence: 0.38, // moderate so a hand survives motion blur once found
};
/** Give up on the worker (and track on the main thread) if it is not ready by then. */
const WORKER_START_MS = 25_000;
/** Auto: let the worker warm up, then measure it for this long. */
const PROBE_WARMUP_MS = 1500;
const PROBE_MS = 3000;
/** Auto: the worker must detect at least this often (Hz) to keep the job. */
const AUTO_MIN_HZ = 15;

type RawHands = { landmarks: { x: number; y: number; z: number }[][]; worldLandmarks: { x: number; y: number; z: number }[][] };

/** Start the landmark worker; resolves once its model is loaded, rejects on any failure. */
function startWorker(wasmBase: string, model: { buffer: ArrayBuffer } | { url: string }): Promise<{ worker: Worker; delegate: 'GPU' | 'CPU' }> {
  return new Promise((resolve, reject) => {
    let worker: Worker;
    try {
      worker = new Worker(new URL('./landmark-worker.ts', import.meta.url));
    } catch (e) { reject(e); return; }
    const fail = (why: unknown): void => { clearTimeout(timer); worker.terminate(); reject(why instanceof Error ? why : new Error(String(why))); };
    const timer = setTimeout(() => fail('hand worker timed out'), WORKER_START_MS);
    worker.onerror = (e) => { e.preventDefault(); fail(e.message || 'hand worker failed to load'); };
    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      if (e.data.type === 'ready') { clearTimeout(timer); worker.onerror = null; worker.onmessage = null; resolve({ worker, delegate: e.data.delegate }); }
      else if (e.data.type === 'error') fail(e.data.message);
    };
    const msg: WorkerIn = { type: 'init', wasmBase, model, options: LANDMARKER_OPTIONS };
    worker.postMessage(msg, 'buffer' in model ? [model.buffer] : []);
  });
}

export interface HandFrame {
  /** Time of the video frame, ms. */
  t: number;
  /** Image-space landmarks, mirrored: x right, y down, both 0..1. */
  image: { x: number; y: number; z: number }[];
  /** Metric landmarks around the hand centre, mirrored to match. */
  world: { x: number; y: number; z: number }[];
}

export class HandTracker {
  video: HTMLVideoElement;
  latest: HandFrame | null = null;
  /** Time the hand was last seen, ms. */
  lastSeen = -1e9;
  running = false;
  /**
   * Where to run inference: 'worker' keeps the main thread free for rendering, 'main' runs it
   * between frames, and 'auto' starts in the worker and moves to the main thread if the worker
   * detects too few frames (a busy integrated GPU starves the worker's GL context).
   */
  mode: 'auto' | 'worker' | 'main' = 'auto';
  /** Called once Auto has measured the worker and settled on a place to run. */
  onAutoDecision: ((use: 'worker' | 'main', workerHz: number) => void) | null = null;
  /** Where inference runs now. */
  inference: 'worker' | 'main' | null = null;
  delegate: 'GPU' | 'CPU' | null = null;
  /** Inferences completed (debug readout and tests). */
  inferences = 0;
  /** Smoothed inference time, ms. */
  inferMs = 0;
  /** Smoothed capture-to-result time with the worker, ms. */
  latencyMs = 0;
  private wasmBase = '';
  private modelSource: { buffer: ArrayBuffer } | { url: string } | null = null;
  private switching = false;
  /** Auto's measurement window: inferences and new camera frames counted after `from`. */
  private probe: { from: number; inferences: number; frames: number; videoTime: number } | null = null;
  private landmarker: HandLandmarker | null = null;
  private worker: Worker | null = null;
  /** A frame is with the worker; never queue more than one (results would only arrive later). */
  private inFlight = false;
  private inFlightSince = 0;
  private lastVideoTime = -1;
  private lastInfer = -1e9;
  private opening: Promise<void> | null = null;
  private listeners: ((f: HandFrame | null) => void)[] = [];
  private otherListeners: ((f: HandFrame | null) => void)[] = [];
  /**
   * MediaPipe's handedness label for the hand we follow. It labels hands as if
   * the image were a mirrored selfie; we feed the raw (unmirrored) camera, so
   * the player's real right hand comes back as "Left". J swaps it if a camera
   * already mirrors its feed.
   */
  followLabel: 'Left' | 'Right' = 'Left';
  /** Seen this frame but ignored (the other hand), for the overlay label. */
  otherHandVisible = false;
  /** The other (movement) hand, mirrored like `latest`; null when not seen. */
  other: HandFrame | null = null;
  private otherSeen = -1e9;
  private filter = new LandmarkFilter(1.4, 8, 1.2, 'image');
  private worldFilter = new LandmarkFilter(1.8, 12, 1.2, 'world');
  private otherFilter = new LandmarkFilter(1.4, 8, 1.2, 'image');
  private otherWorldFilter = new LandmarkFilter(1.8, 12, 1.2, 'world');

  constructor() {
    this.video = document.createElement('video');
    this.video.playsInline = true;
    this.video.muted = true;
    try {
      const saved = localStorage.getItem('wizard.followLabel');
      if (saved === 'Left' || saved === 'Right') this.followLabel = saved;
    } catch { /* storage blocked: keep the default */ }
  }

  /**
   * The hand the player picked to cast with. "right" is the right hand on an
   * unmirrored camera; on a camera that mirrors its own feed the player picks
   * the other one.
   */
  get castingHand(): 'left' | 'right' { return this.followLabel === 'Left' ? 'right' : 'left'; }

  setCastingHand(hand: 'left' | 'right'): void {
    if (hand !== this.castingHand) this.swapHand();
  }

  /** Follow the other hand instead (for cameras that mirror their own feed). */
  swapHand(): void {
    this.followLabel = this.followLabel === 'Left' ? 'Right' : 'Left';
    // Drop the recognizer's history so the jump between palms cannot read as a gesture.
    // Clearing `latest` also stops position continuity from re-picking the old hand.
    this.latest = null;
    this.filter.reset();
    this.worldFilter.reset();
    // The movement hand changes identity too: its filter must not blend from the old hand.
    this.otherFilter.reset();
    this.otherWorldFilter.reset();
    // Drop the cached movement frame too, or poll() keeps it through the dropout window and steering reads it as fresh.
    this.other = null;
    this.otherSeen = -1e9;
    for (const l of this.listeners) l(null);
    for (const l of this.otherListeners) l(null);
    try { localStorage.setItem('wizard.followLabel', this.followLabel); } catch { /* ignore */ }
  }

  onFrame(fn: (f: HandFrame | null) => void): void { this.listeners.push(fn); }

  /** Frames of the movement hand (null when it is lost), so it can cast too. */
  onOtherFrame(fn: (f: HandFrame | null) => void): void { this.otherListeners.push(fn); }

  /**
   * Drop hands that have not been seen for a while even when no new video frames arrive
   * (camera unplugged or frozen), so a stale hand can never keep steering or charging a spell.
   */
  private expireStale(now: number): void {
    if (this.latest && now - this.lastSeen > STALE_MS) {
      this.latest = null;
      for (const l of this.listeners) l(null);
    }
    if (this.other && now - this.otherSeen > STALE_MS) {
      this.other = null;
      for (const l of this.otherListeners) l(null);
    }
    if (now - Math.max(this.lastSeen, this.otherSeen) > STALE_MS) this.otherHandVisible = false;
  }

  /** Overlapping calls (e.g. a second click while the model loads) share one attempt. */
  start(): Promise<void> {
    if (!this.opening) this.opening = this.open().finally(() => { this.opening = null; });
    return this.opening;
  }

  private async open(): Promise<void> {
    // 640x480 gives the landmark model a sharper hand crop (finger joints read far more reliably,
    // especially at arm's length) at the cost of a slightly larger texture upload per inference.
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user', frameRate: { ideal: 30 } },
      audio: false,
    });
    try {
      this.video.srcObject = stream;
      await this.video.play();
      this.wasmBase = new URL('mediapipe/wasm', document.baseURI).href.replace(/\/$/, '');
      this.modelSource = await handModel();
      let ready = false;
      if (this.mode !== 'main') {
        try {
          await this.useWorker();
          ready = true;
          if (this.mode === 'auto') this.beginProbe();
        } catch (e) {
          console.warn('Hand tracking worker unavailable, tracking on the main thread:', e);
        }
      }
      if (!ready) await this.useMain();
    } catch (e) {
      // Release the camera (and any worker) so a retry does not leak them.
      stream.getTracks().forEach((t) => t.stop());
      this.video.srcObject = null;
      this.worker?.terminate();
      this.worker = null;
      this.probe = null;
      throw e;
    }
    this.running = true;
  }

  /** Start the worker and route inference to it (throws if it cannot start). */
  private async useWorker(): Promise<void> {
    const src = this.modelSource!;
    // The buffer is transferred to the worker, so send a copy and keep ours for the main thread.
    const { worker, delegate } = await startWorker(this.wasmBase, 'buffer' in src ? { buffer: src.buffer.slice(0) } : src);
    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      if (e.data.type !== 'result' || worker !== this.worker) return;
      this.inFlight = false;
      this.inferMs += (e.data.ms - this.inferMs) * 0.1;
      this.latencyMs += (performance.now() - e.data.t - this.latencyMs) * 0.1;
      if (this.running) this.handle(e.data, e.data.t);
    };
    worker.onerror = () => { this.inFlight = false; };
    this.worker = worker;
    this.inFlight = false;
    this.inference = 'worker';
    this.delegate = delegate;
    if (this.landmarker) { this.landmarker.close(); this.landmarker = null; }
  }

  /** Create the main-thread landmarker and route inference to it; the worker (if any) keeps serving until then. */
  private async useMain(): Promise<void> {
    const src = this.modelSource!;
    const fileset = await FilesetResolver.forVisionTasks(this.wasmBase);
    const asset = 'buffer' in src ? { modelAssetBuffer: new Uint8Array(src.buffer) } : { modelAssetPath: src.url };
    const options = (delegate: 'GPU' | 'CPU') => ({ ...LANDMARKER_OPTIONS, baseOptions: { ...asset, delegate } });
    let delegate: 'GPU' | 'CPU' = 'GPU';
    let lm: HandLandmarker;
    try { lm = await HandLandmarker.createFromOptions(fileset, options('GPU')); } catch { delegate = 'CPU'; lm = await HandLandmarker.createFromOptions(fileset, options('CPU')); }
    this.landmarker = lm;
    this.worker?.terminate();
    this.worker = null;
    this.inFlight = false;
    this.inference = 'main';
    this.delegate = delegate;
  }

  /** Change where inference runs; takes effect live if tracking is already running. */
  async setMode(mode: 'auto' | 'worker' | 'main'): Promise<void> {
    this.mode = mode;
    this.probe = null;
    if (!this.running || this.switching) return;
    this.switching = true;
    try {
      if (mode === 'main' && this.inference !== 'main') await this.useMain();
      else if (mode !== 'main' && this.inference !== 'worker') await this.useWorker();
      if (mode === 'auto') this.beginProbe();
    } catch (e) {
      console.warn('Could not switch hand tracking:', e);
    } finally {
      this.switching = false;
    }
  }

  /** Auto: measure the worker for a few seconds once it has warmed up. */
  private beginProbe(): void {
    this.probe = { from: performance.now() + PROBE_WARMUP_MS, inferences: 0, frames: 0, videoTime: -1 };
  }

  /** Auto: count camera frames and inferences, then keep the worker or move to the main thread. */
  private stepProbe(now: number): void {
    const p = this.probe;
    if (!p || now < p.from) return;
    if (this.video.currentTime !== p.videoTime) { p.videoTime = this.video.currentTime; p.frames++; }
    if (now - p.from < PROBE_MS) return;
    this.probe = null;
    const secs = (now - p.from) / 1000;
    const hz = p.inferences / secs;
    const cameraHz = p.frames / secs;
    // The main thread manages about one detection per rendered frame; a worker below this misses gestures.
    const tooSlow = hz < Math.min(AUTO_MIN_HZ, cameraHz * 0.6);
    if (!tooSlow) { this.onAutoDecision?.('worker', hz); return; }
    this.switching = true;
    this.useMain()
      .then(() => this.onAutoDecision?.('main', hz))
      .catch((e: unknown) => console.warn('Could not move hand tracking to the main thread:', e))
      .finally(() => { this.switching = false; });
  }

  /** Feed synthetic landmarks (tests and the debug hook). */
  inject(frame: HandFrame | null): void {
    this.latest = frame;
    if (frame) this.lastSeen = frame.t;
    for (const l of this.listeners) l(frame);
  }

  /**
   * Assign detected hands to the casting and movement roles by position, never by MediaPipe's
   * Left/Right label (it flickers whenever a hand tilts or curls). Both roles can cast; only the
   * movement hand's pinch steers instead of drawing a Cleave.
   */
  assignHands(palms: { x: number; y: number }[], now: number): { pick: number; otherIdx: number } {
    if (palms.length === 0) return { pick: -1, otherIdx: -1 };
    const castRight = this.castingHand === 'right';
    if (palms.length >= 2) {
      // Two hands visible: keep each hand in the role it had by following positions, so crossing
      // hands (or a casting swipe over the middle) never swaps casting and steering.
      const palmOf = (f: HandFrame): { x: number; y: number } => ({ x: (f.image[0]!.x + f.image[9]!.x) * 0.5, y: (f.image[0]!.y + f.image[9]!.y) * 0.5 });
      const d = (a: { x: number; y: number }, b: { x: number; y: number }): number => Math.hypot(a.x - b.x, a.y - b.y);
      const castPrev = this.latest && now - this.lastSeen < CONTINUITY_MS ? palmOf(this.latest) : null;
      const otherPrev = this.other && now - this.otherSeen < CONTINUITY_MS ? palmOf(this.other) : null;
      const a = palms[0]!, b = palms[1]!;
      if (castPrev && otherPrev) {
        return d(a, castPrev) + d(b, otherPrev) <= d(b, castPrev) + d(a, otherPrev) ? { pick: 0, otherIdx: 1 } : { pick: 1, otherIdx: 0 };
      }
      const ref = castPrev ?? otherPrev;
      if (ref) {
        const near = d(a, ref) <= d(b, ref) ? 0 : 1;
        if (Math.min(d(a, ref), d(b, ref)) < CONTINUITY_DIST) return castPrev ? { pick: near, otherIdx: 1 - near } : { pick: 1 - near, otherIdx: near };
      }
      // No recent history: the hand on the casting side casts.
      const rightIdx = a.x >= b.x ? 0 : 1;
      const leftIdx = rightIdx === 0 ? 1 : 0;
      return castRight ? { pick: rightIdx, otherIdx: leftIdx } : { pick: leftIdx, otherIdx: rightIdx };
    }
    // Single hand visible: honor tight position continuity (with a wide central hysteresis band
    // so a casting slash that crosses x = 0.5 mid-swipe doesn't drop), otherwise strictly anchor
    // to the screen half it lives on!
    const p = palms[0]!;
    const hasCast = !!this.latest && now - this.lastSeen < CONTINUITY_MS;
    const hasOther = !!this.other && now - this.otherSeen < CONTINUITY_MS;
    const dCast = hasCast
      ? Math.hypot(p.x - (this.latest!.image[0]!.x + this.latest!.image[9]!.x) * 0.5, p.y - (this.latest!.image[0]!.y + this.latest!.image[9]!.y) * 0.5)
      : Infinity;
    const dOther = hasOther
      ? Math.hypot(p.x - (this.other!.image[0]!.x + this.other!.image[9]!.x) * 0.5, p.y - (this.other!.image[0]!.y + this.other!.image[9]!.y) * 0.5)
      : Infinity;
    // Allow generous cross-center swing while casting (up to 0.30/0.70), then snap back to side zone.
    const deepInOtherZone = castRight ? p.x < 0.30 : p.x > 0.70;
    const deepInCastZone = castRight ? p.x > 0.70 : p.x < 0.30;
    if (dCast < CONTINUITY_DIST && dCast <= dOther && !deepInOtherZone) return { pick: 0, otherIdx: -1 };
    if (dOther < CONTINUITY_DIST && dOther < dCast && !deepInCastZone) return { pick: -1, otherIdx: 0 };
    const inCastHalf = castRight ? p.x >= 0.5 : p.x < 0.5;
    return inCastHalf ? { pick: 0, otherIdx: -1 } : { pick: -1, otherIdx: 0 };
  }

  /** Call once per animation frame. */
  poll(): void {
    if (!this.running || (!this.landmarker && !this.worker)) return;
    const now = performance.now();
    this.expireStale(now);
    if (this.probe && this.worker && !this.switching) this.stepProbe(now);
    if (this.video.readyState < 2) return;
    if (this.video.currentTime === this.lastVideoTime) return;
    if (now - this.lastInfer < INFER_INTERVAL_MS) return;
    if (this.worker) {
      // A lost reply (worker crash) must not stall tracking forever.
      if (this.inFlight && now - this.inFlightSince < 1000) return;
      this.inFlight = true;
      this.inFlightSince = now;
      this.lastInfer = now;
      this.lastVideoTime = this.video.currentTime;
      const worker = this.worker;
      createImageBitmap(this.video).then((bitmap) => {
        const msg: WorkerIn = { type: 'frame', t: now, bitmap };
        worker.postMessage(msg, [bitmap]);
      }, () => { this.inFlight = false; });
      return;
    }
    this.lastInfer = now;
    this.lastVideoTime = this.video.currentTime;
    const t0 = performance.now();
    const res = this.landmarker!.detectForVideo(this.video, now);
    this.inferMs += (performance.now() - t0 - this.inferMs) * 0.1;
    this.handle(res, now);
  }

  /** Smooth and route one detection result (from the worker or the main-thread landmarker). */
  private handle(res: RawHands, now: number): void {
    this.inferences++;
    if (this.probe && now >= this.probe.from) this.probe.inferences++;
    const palms = res.landmarks.map((lm) => ({
      x: 1 - (lm[0]!.x + lm[9]!.x) * 0.5,
      y: (lm[0]!.y + lm[9]!.y) * 0.5,
    }));
    const { pick, otherIdx } = this.assignHands(palms, now);
    this.otherHandVisible = res.landmarks.length > 0 && pick < 0;
    const oImg = otherIdx >= 0 ? res.landmarks[otherIdx] : undefined;
    const oWld = otherIdx >= 0 ? res.worldLandmarks[otherIdx] : undefined;
    if (oImg && oWld) {
      if (!this.other || now - this.otherSeen > DROPOUT_MS) { this.otherFilter.reset(); this.otherWorldFilter.reset(); }
      this.other = { t: now, image: this.otherFilter.apply(oImg, now), world: this.otherWorldFilter.apply(oWld, now) };
      this.otherSeen = now;
      for (const l of this.otherListeners) l(this.other);
    } else if (this.other && now - this.otherSeen > DROPOUT_MS) {
      this.other = null;
      for (const l of this.otherListeners) l(null);
    }
    const img = pick >= 0 ? res.landmarks[pick] : undefined;
    const wld = pick >= 0 ? res.worldLandmarks[pick] : undefined;
    if (!img || !wld) {
      // A fast move can blur the hand out for a few frames; keep the gesture
      // going through a short dropout instead of resetting it.
      if (this.latest && now - this.lastSeen < DROPOUT_MS) return;
      this.latest = null;
      for (const l of this.listeners) l(null);
      return;
    }
    if (!this.latest) { this.filter.reset(); this.worldFilter.reset(); }
    const frame: HandFrame = {
      t: now,
      image: this.filter.apply(img, now),
      world: this.worldFilter.apply(wld, now),
    };
    this.latest = frame;
    this.lastSeen = now;
    for (const l of this.listeners) l(frame);
  }
}
