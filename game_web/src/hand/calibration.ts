import { DEFAULT_PINCH, DEFAULT_THRESHOLDS, PINCH, THRESHOLDS, pinchRatio, type GestureState } from './gestures.ts';
import type { HandFrame } from './tracker.ts';

/**
 * Per-player gesture calibration: measures how wide this player's pinch opens and closes and how
 * fast they flick, slam and push, then sets the recogniser's limits from that. Without a saved
 * calibration every limit keeps its default.
 */
export interface Calibration {
  pinchOn: number;
  pinchOff: number;
  flickSpeed: number;
  slamSpeed: number;
  pushGrowth: number;
  /** When it was measured (ms since epoch). */
  at: number;
}

const LIMITS = {
  pinchOn: [0.18, 0.38],
  pinchOff: [0.3, 0.62],
  flickSpeed: [3.4, 6.5],
  slamSpeed: [3.6, 7],
  pushGrowth: [0.95, 2.1],
} as const;
const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

export function defaultCalibration(): Calibration {
  return {
    pinchOn: DEFAULT_PINCH.on,
    pinchOff: DEFAULT_PINCH.off,
    flickSpeed: DEFAULT_THRESHOLDS.flickSpeed,
    slamSpeed: DEFAULT_THRESHOLDS.slamSpeed,
    pushGrowth: DEFAULT_THRESHOLDS.pushGrowth,
    at: 0,
  };
}

/** Validate a stored calibration; anything malformed counts as none. */
export function parseCalibration(raw: unknown): Calibration | null {
  if (!raw || typeof raw !== 'object') return null;
  const r = raw as Record<string, unknown>;
  const out = defaultCalibration();
  for (const k of Object.keys(LIMITS) as (keyof typeof LIMITS)[]) {
    const v = r[k];
    if (typeof v !== 'number' || !Number.isFinite(v)) return null;
    out[k] = clamp(v, LIMITS[k][0], LIMITS[k][1]);
  }
  out.pinchOff = Math.max(out.pinchOff, out.pinchOn + 0.08);
  out.at = typeof r['at'] === 'number' ? r['at'] : 0;
  return out;
}

/** Point the recogniser at a calibration, or back at the defaults with null. */
export function applyCalibration(c: Calibration | null): void {
  const v = c ?? defaultCalibration();
  PINCH.on = v.pinchOn;
  PINCH.off = v.pinchOff;
  THRESHOLDS.flickSpeed = v.flickSpeed;
  THRESHOLDS.slamSpeed = v.slamSpeed;
  THRESHOLDS.pushGrowth = v.pushGrowth;
}

export type CalibStep = 'open' | 'pinch' | 'flick' | 'slam' | 'push' | 'done';
const STEPS: CalibStep[] = ['open', 'pinch', 'flick', 'slam', 'push', 'done'];

export interface CalibView {
  step: CalibStep;
  index: number;
  count: number;
  title: string;
  text: string;
  /** 0..1 for the current step. */
  progress: number;
  /** A short live reading ("Hand not seen", "2 of 3 flicks"…). */
  live: string;
  /** For the summary: what changed. */
  summary?: { label: string; from: string; to: string }[];
}

const HOLD_SEC = 1.2;
const REPS = 3;
const STEP_TIMEOUT_MS = 25000;
const CALM = 2.6;

interface MotionSpec {
  /** The reading a rep is measured by. */
  metric: (st: GestureState) => number;
  /** A rep starts above this and ends when the metric falls back below 60% of it. */
  start: number;
}
const MOTION: Record<'flick' | 'slam' | 'push', MotionSpec> = {
  flick: { metric: (st) => st.speed, start: 3.0 },
  slam: { metric: (st) => (st.vy > Math.abs(st.vx) * 0.85 ? st.vy : 0), start: 3.0 },
  push: { metric: (st) => st.growth, start: 0.8 },
};
/** The limit is this share of the player's typical (median) rep, so casual casts still count. */
const MOTION_SHARE = 0.55;

const TEXT: Record<CalibStep, { title: string; text: string }> = {
  open: { title: 'Open palm', text: 'Hold your casting hand up, all five fingers spread, and keep it still.' },
  pinch: { title: 'Pinch', text: 'Touch your thumb and index fingertips together and hold still.' },
  flick: { title: 'Flick', text: 'Point your index finger and flick it quickly to the side, three times.' },
  slam: { title: 'Slam', text: 'Make a fist and slam it straight down, three times.' },
  push: { title: 'Push', text: 'Open your palm and push it toward the camera, three times.' },
  done: { title: 'All set', text: 'Save to use these limits from now on.' },
};

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};
const quantile = (xs: number[], q: number): number => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round((s.length - 1) * q)))]!;
};

/** Walks the player through the steps; fed the casting hand's frames while active. */
export class Calibrator {
  active = false;
  private stepIdx = 0;
  private stepStart = 0;
  private held = 0;
  private lastT = -1;
  private lastSeen = -1e9;
  private lastTick = -1;
  private samples: number[] = [];
  private openRatio: number | null = null;
  private closedRatio: number | null = null;
  private peaks: Record<'flick' | 'slam' | 'push', number[]> = { flick: [], slam: [], push: [] };
  private repPeak = 0;
  private inRep = false;
  private live = '';
  private result: Calibration | null = null;
  private base: Calibration = defaultCalibration();

  get step(): CalibStep { return STEPS[this.stepIdx]!; }

  /** `base` is what is in use now; steps that are skipped keep its values. */
  start(base: Calibration | null, now: number): void {
    this.active = true;
    this.base = base ?? defaultCalibration();
    this.openRatio = this.closedRatio = null;
    this.peaks = { flick: [], slam: [], push: [] };
    this.result = null;
    this.lastTick = -1;
    this.lastSeen = -1e9;
    this.goTo(0, now);
  }

  cancel(): void { this.active = false; }

  /** Move past the current step, keeping the current values for it. */
  skip(now: number): void {
    if (this.step === 'done') return;
    this.goTo(this.stepIdx + 1, now);
  }

  /** The measured calibration (valid once the summary step is reached). */
  finish(): Calibration | null {
    this.active = false;
    return this.result;
  }

  feed(f: HandFrame | null, st: GestureState, now: number): void {
    if (!this.active || this.step === 'done') return;
    if (!f) { this.inRep = false; return; }
    this.lastSeen = now;
    const dt = this.lastT > 0 ? Math.min(0.15, Math.max(0, (f.t - this.lastT) / 1000)) : 0;
    this.lastT = f.t;
    const step = this.step;
    if (step === 'open' || step === 'pinch') {
      const r = pinchRatio(f.world);
      const calm = st.speed < CALM && st.growth < 0.9;
      const ok = step === 'open'
        ? st.pose === 'open'
        : r < Math.max(0.2, (this.openRatio ?? 0.8) * 0.55);
      if (!calm) this.live = 'Hold still';
      else if (!ok) this.live = step === 'open' ? 'Spread all five fingers' : 'Bring the fingertips together';
      else this.live = 'Hold…';
      if (ok && calm) {
        this.samples.push(r);
        this.held += dt;
      }
      if (this.held >= HOLD_SEC && this.samples.length >= 8) {
        if (step === 'open') this.openRatio = median(this.samples);
        else this.closedRatio = quantile(this.samples, 0.3);
        this.goTo(this.stepIdx + 1, now);
      }
      return;
    }
    const spec = MOTION[step];
    const m = spec.metric(st);
    if (!this.inRep && m > spec.start) { this.inRep = true; this.repPeak = m; }
    else if (this.inRep) {
      this.repPeak = Math.max(this.repPeak, m);
      if (m < spec.start * 0.6) {
        this.inRep = false;
        this.peaks[step].push(this.repPeak);
      }
    }
    const n = this.peaks[step].length;
    this.live = `${n} of ${REPS}`;
    if (n >= REPS) this.goTo(this.stepIdx + 1, now);
  }

  /** Call every game frame: skips a step nobody completes and notices a missing hand. */
  tick(now: number): void {
    const gap = this.lastTick > 0 ? now - this.lastTick : 0;
    this.lastTick = now;
    if (!this.active || this.step === 'done') return;
    if (now - this.lastSeen > 300) {
      // The step timer only runs while the hand is in view, so getting into position never skips a step.
      this.stepStart += gap;
      this.live = 'Show your casting hand to the camera';
      this.lastT = -1;
    } else if (now - this.stepStart > STEP_TIMEOUT_MS) this.skip(now);
  }

  view(now: number): CalibView {
    const step = this.step;
    const t = TEXT[step];
    let progress = 0;
    if (step === 'open' || step === 'pinch') progress = Math.min(1, this.held / HOLD_SEC);
    else if (step !== 'done') progress = this.peaks[step].length / REPS;
    else progress = 1;
    const left = Math.max(0, Math.ceil((STEP_TIMEOUT_MS - (now - this.stepStart)) / 1000));
    const v: CalibView = {
      step,
      index: Math.min(this.stepIdx + 1, STEPS.length - 1),
      count: STEPS.length - 1,
      title: t.title,
      text: t.text,
      progress,
      live: step === 'done' ? '' : `${this.live}${left <= 10 ? ` · skipping in ${left}s` : ''}`,
    };
    if (step === 'done' && this.result) {
      const b = this.base, r = this.result;
      const f = (x: number): string => x.toFixed(2);
      v.summary = [
        { label: 'Pinch closes / opens', from: `${f(b.pinchOn)} / ${f(b.pinchOff)}`, to: `${f(r.pinchOn)} / ${f(r.pinchOff)}` },
        { label: 'Flick speed', from: f(b.flickSpeed), to: f(r.flickSpeed) },
        { label: 'Slam speed', from: f(b.slamSpeed), to: f(r.slamSpeed) },
        { label: 'Push', from: f(b.pushGrowth), to: f(r.pushGrowth) },
      ];
    }
    return v;
  }

  private goTo(i: number, now: number): void {
    this.stepIdx = Math.min(i, STEPS.length - 1);
    this.stepStart = now;
    this.held = 0;
    this.samples = [];
    this.inRep = false;
    this.repPeak = 0;
    this.live = '';
    if (this.step === 'done') this.result = this.compute();
  }

  private compute(): Calibration {
    const c: Calibration = { ...this.base, at: Date.now() };
    if (this.openRatio !== null && this.closedRatio !== null && this.openRatio - this.closedRatio > 0.15) {
      const span = this.openRatio - this.closedRatio;
      c.pinchOn = clamp(this.closedRatio + span * 0.22, ...LIMITS.pinchOn);
      c.pinchOff = clamp(Math.max(this.closedRatio + span * 0.4, c.pinchOn + 0.1), ...LIMITS.pinchOff);
    }
    const fromPeaks = (xs: number[], lim: readonly [number, number], cur: number): number =>
      xs.length >= 2 ? clamp(median(xs) * MOTION_SHARE, lim[0], lim[1]) : cur;
    c.flickSpeed = fromPeaks(this.peaks.flick, LIMITS.flickSpeed, c.flickSpeed);
    c.slamSpeed = fromPeaks(this.peaks.slam, LIMITS.slamSpeed, c.slamSpeed);
    c.pushGrowth = fromPeaks(this.peaks.push, LIMITS.pushGrowth, c.pushGrowth);
    return c;
  }
}
