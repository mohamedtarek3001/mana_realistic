/**
 * Player settings (graphics, audio, controls) saved in localStorage, plus the
 * graphics quality levels and the auto-quality tuner that picks one from frame times.
 */

import { parseCalibration, type Calibration } from './hand/calibration.ts';

export type QualityPreset = 'auto' | 'low' | 'medium' | 'high' | 'ultra';
export type ViewPref = 'first' | 'third' | null;

export interface Settings {
  quality: QualityPreset;
  /** Multiplier on the quality level's resolution, 0.5..1. */
  renderScale: number;
  showFps: boolean;
  /** Volumes, 0..1. */
  master: number;
  effects: number;
  music: number;
  /** Mouse look multiplier, 0.3..2.5. */
  sensitivity: number;
  mood: 'meadow' | 'sunset' | 'twilight';
  /** Last camera view the player chose with V (null = not chosen yet). */
  view: ViewPref;
  /** Auto quality level reached last session, so a slow PC does not start at the top again. */
  autoLevel: number;
  /** Where hand tracking runs (see HandTracker.mode). */
  handTracking: 'auto' | 'worker' | 'main';
  /** What Auto hand tracking settled on for this PC (null = not measured yet). */
  handAuto: 'worker' | 'main' | null;
  /** The player's measured gesture limits (null = defaults). */
  calibration: Calibration | null;
}

export const DEFAULT_SETTINGS: Settings = {
  quality: 'auto',
  renderScale: 1,
  showFps: false,
  master: 1,
  effects: 1,
  music: 1,
  sensitivity: 1,
  mood: 'meadow',
  view: null,
  autoLevel: 0,
  handTracking: 'auto',
  handAuto: null,
  calibration: null,
};

const KEY = 'wizard.settings';
const clamp = (v: unknown, lo: number, hi: number, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d);
const oneOf = <T extends string | null>(v: unknown, opts: readonly T[], d: T): T => (opts.includes(v as T) ? (v as T) : d);

export function loadSettings(): Settings {
  let raw: Record<string, unknown> = {};
  try { raw = JSON.parse(localStorage.getItem(KEY) ?? '{}') as Record<string, unknown>; } catch { /* storage blocked or corrupt */ }
  const d = DEFAULT_SETTINGS;
  return {
    quality: oneOf(raw['quality'], ['auto', 'low', 'medium', 'high', 'ultra'] as const, d.quality),
    renderScale: clamp(raw['renderScale'], 0.5, 1, d.renderScale),
    showFps: typeof raw['showFps'] === 'boolean' ? raw['showFps'] : d.showFps,
    master: clamp(raw['master'], 0, 1, d.master),
    effects: clamp(raw['effects'], 0, 1, d.effects),
    music: clamp(raw['music'], 0, 1, d.music),
    sensitivity: clamp(raw['sensitivity'], 0.3, 2.5, d.sensitivity),
    mood: oneOf(raw['mood'], ['meadow', 'sunset', 'twilight'] as const, d.mood),
    view: oneOf(raw['view'], ['first', 'third', null] as const, d.view),
    autoLevel: Math.round(clamp(raw['autoLevel'], 0, AUTO_LADDER.length - 1, d.autoLevel)),
    handTracking: oneOf(raw['handTracking'], ['auto', 'worker', 'main'] as const, d.handTracking),
    handAuto: oneOf(raw['handAuto'], ['worker', 'main', null] as const, d.handAuto),
    calibration: parseCalibration(raw['calibration']),
  };
}

export function saveSettings(s: Settings): void {
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* storage blocked */ }
}

/** One graphics level. Every field can change at runtime without recompiling shaders. */
export interface QualityLevel {
  name: string;
  /** Pixel ratio before the player's resolution scale (capped by the screen's own ratio above 1). */
  dpr: number;
  /** Fraction of grass and flower instances drawn. */
  grass: number;
  shadowSize: number;
  /** Re-render the shadow map every N frames. */
  shadowEvery: number;
  bloom: boolean;
}

export const PRESETS: Record<Exclude<QualityPreset, 'auto'>, QualityLevel> = {
  low: { name: 'Low', dpr: 0.7, grass: 0.35, shadowSize: 1024, shadowEvery: 4, bloom: false },
  medium: { name: 'Medium', dpr: 1, grass: 0.6, shadowSize: 1024, shadowEvery: 2, bloom: true },
  high: { name: 'High', dpr: 1.25, grass: 1, shadowSize: 2048, shadowEvery: 2, bloom: true },
  ultra: { name: 'Ultra', dpr: 2, grass: 1, shadowSize: 4096, shadowEvery: 1, bloom: true },
};

/** Auto quality steps, best first: resolution goes first, then grass, shadows, and bloom. */
export const AUTO_LADDER: QualityLevel[] = [
  { name: 'Auto 7', dpr: 1.25, grass: 1, shadowSize: 2048, shadowEvery: 2, bloom: true },
  { name: 'Auto 6', dpr: 1.1, grass: 1, shadowSize: 2048, shadowEvery: 2, bloom: true },
  { name: 'Auto 5', dpr: 1, grass: 0.8, shadowSize: 2048, shadowEvery: 2, bloom: true },
  { name: 'Auto 4', dpr: 0.9, grass: 0.6, shadowSize: 1024, shadowEvery: 2, bloom: true },
  { name: 'Auto 3', dpr: 0.8, grass: 0.45, shadowSize: 1024, shadowEvery: 3, bloom: true },
  { name: 'Auto 2', dpr: 0.7, grass: 0.35, shadowSize: 1024, shadowEvery: 4, bloom: false },
  { name: 'Auto 1', dpr: 0.6, grass: 0.25, shadowSize: 512, shadowEvery: 4, bloom: false },
];

/**
 * Steps down the auto ladder after a second of slow frames (under ~50 FPS) and back up
 * after a stretch of fast ones (over ~70 FPS). Climbing back waits longer after each drop
 * so it does not bounce between two levels.
 */
export class AutoQuality {
  index = 0;
  private slowFor = 0;
  private fastFor = 0;
  private upWait = 4;

  /** Feed one frame time (s); returns true when the level changed. */
  step(raw: number): boolean {
    if (raw > 0.25) return false; // a hitch (tab switch, load) says nothing about steady speed
    if (raw > 1 / 50) { this.slowFor += raw; this.fastFor = 0; } else if (raw < 1 / 70) { this.fastFor += raw; this.slowFor = 0; } else { this.slowFor = this.fastFor = 0; }
    if (this.slowFor > 1 && this.index < AUTO_LADDER.length - 1) {
      this.index++;
      this.upWait = Math.min(20, this.upWait * 1.5);
      this.slowFor = this.fastFor = 0;
      return true;
    }
    if (this.fastFor > this.upWait && this.index > 0) {
      this.index--;
      this.slowFor = this.fastFor = 0;
      return true;
    }
    return false;
  }

  reset(): void {
    this.index = 0;
    this.slowFor = this.fastFor = 0;
    this.upWait = 4;
  }

  get level(): QualityLevel { return AUTO_LADDER[this.index]!; }
}
