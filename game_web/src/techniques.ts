import type { SpellKind, TechniqueKind } from './hand/gestures.ts';
import type { HandPose } from './hand/poses.ts';

/**
 * The Jujutsu Kaisen cursed techniques carried over from the Python game.
 *
 * Holding a pose still casts its technique, while moving the same pose still casts the web
 * spell (hold a point for Red, flick it for a Fireball). Two-hand seals cast the fusions.
 */

export interface TechniqueMeta {
  name: string;
  colour: string;
  cooldown: number;
  /** Kanji shown on the spell bar. */
  glyph: string;
  /** Keyboard code that casts it, and its label. */
  keyCode: string;
  key: string;
  /** HDR colour for charge sparks and the staff glow. */
  glow: [number, number, number];
  /** Charge tier names (chargeable techniques only). */
  tiers?: [string, string, string];
  fusion?: boolean;
  /** How to cast it with hands, for the spell manual. */
  how: string;
}

export const TECHNIQUES: Record<TechniqueKind, TechniqueMeta> = {
  red: { name: 'Reversal: Red', colour: '#ff5a5a', cooldown: 0.55, glyph: '赫', keyCode: 'KeyZ', key: 'Z', glow: [5, 0.6, 0.5], tiers: ['Reversal: Red', 'Maximum Output: Red', 'Crimson Reversal Star'], how: 'Hold point ☝ still' },
  blue: { name: 'Lapse: Blue', colour: '#4aa8ff', cooldown: 0.7, glyph: '蒼', keyCode: 'KeyX', key: 'X', glow: [0.5, 1.6, 6], tiers: ['Lapse: Blue', 'Maximum Output: Blue', 'Azure Singularity'], how: 'Hold L-sign (index + thumb out) still' },
  purple: { name: 'Hollow Purple', colour: '#c85cff', cooldown: 1.6, glyph: '茈', keyCode: 'KeyC', key: 'C', glow: [3.2, 0.9, 5.5], tiers: ['Hollow Purple', 'Imaginary Mass: Purple', 'Hollow Purple: Max Output'], how: 'Hold horns 🤘 or an OK sign 👌 still' },
  infinity: { name: 'Infinity', colour: '#bdf4ff', cooldown: 1.0, glyph: '無', keyCode: 'KeyI', key: 'I', glow: [1.6, 3.2, 4.2], how: 'Hold open palm 🖐 still' },
  black_flash: { name: 'Black Flash', colour: '#ff3a52', cooldown: 0.75, glyph: '黒', keyCode: 'KeyK', key: 'K', glow: [4.5, 0.4, 0.6], tiers: ['Divergent Fist', 'Black Flash', 'Zone: Black Flash'], how: 'Hold fist ✊ still' },
  six_eyes: { name: 'Six Eyes', colour: '#9ff0ff', cooldown: 1.0, glyph: '眼', keyCode: 'KeyL', key: 'L', glow: [1.4, 3.6, 5], tiers: ['Six Eyes', 'Sensory Overload', 'Six Eyes: Awakened'], how: 'Hold three fingers up' },
  rct: { name: 'Reverse Cursed Technique', colour: '#8dffae', cooldown: 2.0, glyph: '反', keyCode: 'KeyU', key: 'U', glow: [1.2, 4.5, 1.8], how: 'Hold shaka 🤙 — restores the valley' },
  dismantle: { name: 'Dismantle', colour: '#e6f0ff', cooldown: 0.5, glyph: '解', keyCode: 'KeyY', key: 'Y', glow: [3, 3.4, 4.2], how: 'Hold Vulcan split 🖖' },
  sukuna_cleave: { name: 'Cleave (Hachi)', colour: '#ff6a7c', cooldown: 0.6, glyph: '捌', keyCode: 'KeyN', key: 'N', glow: [4.6, 0.8, 1.1], how: 'Hold middle + ring up (twin fang)' },
  void: { name: 'Domain: Unlimited Void', colour: '#a5c8ff', cooldown: 6, glyph: '域', keyCode: 'KeyO', key: 'O', glow: [1.6, 2.4, 5.5], how: 'Cross index & middle 🤞 (or two peace signs)' },
  purple200: { name: '200% Hollow Purple', colour: '#e070ff', cooldown: 2.6, glyph: '紫', keyCode: 'Digit8', key: '8', glow: [4.4, 1.2, 6.4], tiers: ['Convergence: Purple', 'Chanted Hollow Purple', '200% Hollow Purple'], fusion: true, how: 'Two hands: point + L-sign, point + three fingers, or L-sign + open palm' },
  shrine: { name: 'Domain: Malevolent Shrine', colour: '#ff4040', cooldown: 6, glyph: '廚', keyCode: 'Digit9', key: '9', glow: [5, 0.5, 0.4], fusion: true, how: 'Two hands: horns on both' },
  piercing_blood: { name: 'Piercing Blood', colour: '#ff2a3c', cooldown: 1.2, glyph: '血', keyCode: 'KeyP', key: 'P', glow: [5, 0.25, 0.35], fusion: true, how: 'Two hands: press open palms together' },
  barrage: { name: 'Black Flash Barrage', colour: '#ff4058', cooldown: 1.8, glyph: '閃', keyCode: 'Equal', key: '=', glow: [4.8, 0.4, 0.7], fusion: true, how: 'Two hands: both fists' },
  fuga: { name: 'Divine Flame: Fuga', colour: '#ffae3a', cooldown: 3.0, glyph: '開', keyCode: 'Digit0', key: '0', glow: [5, 2.2, 0.4], tiers: ['Flame Arrow', 'Kamino Pillar', 'Divine Flame: Fuga'], fusion: true, how: 'Two hands: both thumbs-up, or both L-signs' },
  nuke: { name: 'Unlimited Hollow Nuke', colour: '#ff66f2', cooldown: 3.5, glyph: '虚', keyCode: 'BracketLeft', key: '[', glow: [4.6, 1.0, 5.2], tiers: ['Remote Convergence', 'Ad-Lib Hollow Sphere', 'Unlimited Hollow Nuke'], fusion: true, how: 'Two hands: both spider signs' },
  rift: { name: 'Black Hole Rift', colour: '#ff7ac8', cooldown: 2.2, glyph: '穴', keyCode: 'BracketRight', key: ']', glow: [4, 1, 3.4], fusion: true, how: 'Two hands: both shakas, or both pinkies' },
};

export const TECHNIQUE_KINDS = Object.keys(TECHNIQUES) as TechniqueKind[];

export function isTechnique(k: SpellKind): k is TechniqueKind {
  return k in TECHNIQUES;
}

/** The tier a 0..1 charge reaches, for chargeable techniques. */
export function tierLabel(k: SpellKind, charge: number): string | undefined {
  if (!isTechnique(k)) return undefined;
  const tiers = TECHNIQUES[k].tiers;
  if (!tiers) return undefined;
  return tiers[charge < 0.45 ? 0 : charge < 0.9 ? 1 : 2];
}

export interface HoldSpec {
  spell: SpellKind;
  /** How long the pose must be held still before it casts. */
  holdMs: number;
  /** Chargeable: keep holding to charge for this many seconds, release or flick to unleash. */
  chargeSec?: number;
  /** A pose a hand often rests in: the movement hand does not cast it by holding. */
  resting?: boolean;
}

/**
 * Single-hand pose -> technique. Poses that also have a motion spell (point, palm, fist, horns)
 * need a longer still hold, so priming and flicking them still casts the web spell.
 */
export const POSE_TECHNIQUE: Partial<Record<HandPose, HoldSpec>> = {
  point: { spell: 'red', holdMs: 850, chargeSec: 1.2 },
  l_sign: { spell: 'blue', holdMs: 850, chargeSec: 1.2 },
  open_palm: { spell: 'infinity', holdMs: 950, resting: true },
  fist: { spell: 'black_flash', holdMs: 850, chargeSec: 1.1, resting: true },
  horns: { spell: 'purple', holdMs: 900, chargeSec: 1.3 },
  spider: { spell: 'purple', holdMs: 900, chargeSec: 1.3 },
  three_fingers: { spell: 'six_eyes', holdMs: 520, chargeSec: 1.1 },
  shaka: { spell: 'rct', holdMs: 650 },
  vulcan_blade: { spell: 'dismantle', holdMs: 460 },
  claw_thorn: { spell: 'sukuna_cleave', holdMs: 460 },
  crossed_fingers: { spell: 'void', holdMs: 650 },
  pinky_spark: { spell: 'bolt', holdMs: 460 },
};

/** Holding an OK sign (a pinch with the other three fingers up) still this long casts Hollow Purple. */
export const STAR_PINCH_HOLD_MS = 760;

type P2 = { x: number; y: number };

/** Both palms pressed together: palm centres within about one palm length (Python's check). */
function palmsPressed(a: P2[] | null, b: P2[] | null): boolean {
  if (!a || !b || a.length < 21 || b.length < 21) return false;
  const palm = Math.max(1e-4, Math.hypot(a[0]!.x - a[9]!.x, a[0]!.y - a[9]!.y));
  const ca = { x: (a[0]!.x + a[9]!.x) / 2, y: (a[0]!.y + a[9]!.y) / 2 };
  const cb = { x: (b[0]!.x + b[9]!.x) / 2, y: (b[0]!.y + b[9]!.y) / 2 };
  return Math.hypot(ca.x - cb.x, ca.y - cb.y) / palm < 1.1;
}

/**
 * Two simultaneous poses -> a two-hand technique (port of Python's resolve_dual_hand_gesture).
 * Point + open palm is left out: the movement hand often rests open while the other points.
 */
export function resolveFusion(a: HandPose, b: HandPose, pa: P2[] | null, pb: P2[] | null): SpellKind | null {
  const has = (x: HandPose, y: HandPose): boolean => (a === x && b === y) || (a === y && b === x);
  if (has('point', 'l_sign') || has('point', 'three_fingers') || has('l_sign', 'open_palm')) return 'purple200';
  if (has('horns', 'horns') || has('horns', 'spider')) return 'shrine';
  if (has('open_palm', 'open_palm') && palmsPressed(pa, pb)) return 'piercing_blood';
  if (has('fist', 'fist')) return 'barrage';
  if (a === 'crossed_fingers' || b === 'crossed_fingers' || has('peace', 'peace')) return 'void';
  if (has('thumbs_up', 'thumbs_up') || has('l_sign', 'l_sign')) return 'fuga';
  if (has('spider', 'spider') || has('star_pinch', 'star_pinch')) return 'nuke';
  if (has('shaka', 'shaka') || has('pinky_spark', 'pinky_spark')) return 'rift';
  if (has('three_fingers', 'three_fingers')) return 'zenith';
  return null;
}

const FUSION_HOLD_MS = 800;
const FUSION_CHARGE: Partial<Record<SpellKind, number>> = { purple200: 1.3, fuga: 1.3, nuke: 1.3 };

export interface FusionCast { spell: SpellKind; power: number; label?: string }

/** Tracks a two-hand seal being held, charged and released. */
export class FusionTracker {
  spell: SpellKind | null = null;
  /** 0..1 hold progress before the seal casts (or starts charging). */
  progress = 0;
  /** 0..1 charge of a chargeable seal. */
  charge = 0;
  charging = false;
  private grace = 0;
  private cooldownUntil = 0;

  /** The seal is far enough along that single-hand holds should wait for it. */
  get pending(): boolean { return this.charging || (this.spell !== null && this.progress > 0.04); }

  reset(): void { this.spell = null; this.progress = 0; this.charge = 0; this.charging = false; this.grace = 0; }

  update(tMs: number, dt: number, a: HandPose | null, b: HandPose | null, pa: P2[] | null, pb: P2[] | null, moving: boolean): FusionCast | null {
    const pair = a && b && a !== 'unknown' && b !== 'unknown' ? resolveFusion(a, b, pa, pb) : null;
    if (this.charging && this.spell) {
      if (pair === this.spell) this.grace = 0.2; else this.grace -= dt;
      if ((pair === this.spell || this.grace > 0) && this.charge < 1) {
        this.charge = Math.min(1, this.charge + dt / (FUSION_CHARGE[this.spell] ?? 1.3));
        return null;
      }
      return this.fire(tMs, this.spell, 0.35 + 0.65 * this.charge, tierLabel(this.spell, this.charge));
    }
    if (pair && tMs > this.cooldownUntil) {
      if (pair !== this.spell) { this.spell = pair; this.progress = 0; }
      this.grace = 0.2;
      if (!moving) this.progress = Math.min(1, this.progress + (dt * 1000) / FUSION_HOLD_MS);
      if (this.progress < 1) return null;
      if (FUSION_CHARGE[pair]) { this.charging = true; this.charge = 0; return null; }
      return this.fire(tMs, pair, pair === 'zenith' ? 1 : 0.75);
    }
    // Brief tracking dropouts keep the seal; a real release lets it fade.
    this.grace -= dt;
    if (this.grace <= 0) {
      this.progress = Math.max(0, this.progress - dt * 3);
      if (this.progress === 0) this.spell = null;
    }
    return null;
  }

  private fire(tMs: number, spell: SpellKind, power: number, label?: string): FusionCast {
    this.reset();
    this.cooldownUntil = tMs + 900;
    return label ? { spell, power, label } : { spell, power };
  }
}
