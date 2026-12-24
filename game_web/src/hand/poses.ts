import type { Pose } from './gestures.ts';

/**
 * Hand pose classifier ported from the Python game's detector (spellcaster/gesture_detector.py).
 * It reads 2D image landmarks with rotation-invariant joint angles and palm-normalised distances,
 * and recognises 15 poses instead of the web recogniser's 7.
 */

export type HandPose =
  | 'point' | 'l_sign' | 'peace' | 'three_fingers' | 'open_palm' | 'fist' | 'horns' | 'thumbs_up'
  | 'shaka' | 'spider' | 'star_pinch' | 'pinky_spark' | 'vulcan_blade' | 'claw_thorn' | 'crossed_fingers'
  | 'unknown';

export interface FingerStates { thumb: boolean; index: boolean; middle: boolean; ring: boolean; pinky: boolean }

export interface PoseReading { pose: HandPose; confidence: number; fingers: FingerStates }

export const HAND_POSE_LABEL: Record<HandPose, string> = {
  point: 'Point',
  l_sign: 'L-Sign',
  peace: 'Peace',
  three_fingers: 'Three Fingers',
  open_palm: 'Open Palm',
  fist: 'Fist',
  horns: 'Horns',
  thumbs_up: 'Thumbs Up',
  shaka: 'Shaka',
  spider: 'Spider (Thumb + Index + Pinky)',
  star_pinch: 'Star Pinch',
  pinky_spark: 'Pinky',
  vulcan_blade: 'Vulcan Split',
  claw_thorn: 'Twin Fang',
  crossed_fingers: 'Crossed Fingers',
  unknown: 'Hand tracked',
};

type P2 = { x: number; y: number };

const dist = (a: P2, b: P2): number => Math.hypot(a.x - b.x, a.y - b.y);

/** Interior angle ABC in degrees. */
function angleDeg(a: P2, b: P2, c: P2): number {
  const bax = a.x - b.x, bay = a.y - b.y;
  const bcx = c.x - b.x, bcy = c.y - b.y;
  const nba = Math.hypot(bax, bay), nbc = Math.hypot(bcx, bcy);
  if (nba < 1e-6 || nbc < 1e-6) return 0;
  const cos = Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / (nba * nbc)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function palmSize(p: P2[]): number {
  return Math.max(dist(p[0]!, p[9]!), dist(p[5]!, p[17]!), 1);
}

export function extractFingerStates(p: P2[]): FingerStates {
  const wrist = p[0]!;
  const palm = palmSize(p);
  const extended = (mcp: number, pip: number, dip: number, tip: number): boolean => {
    const pipAngle = angleDeg(p[mcp]!, p[pip]!, p[dip]!);
    const dipAngle = angleDeg(p[pip]!, p[dip]!, p[tip]!);
    const tipToWrist = dist(p[tip]!, wrist);
    const pipToWrist = dist(p[pip]!, wrist);
    const tipToMcp = dist(p[tip]!, p[mcp]!);
    const pipToMcp = Math.max(dist(p[pip]!, p[mcp]!), 1e-4);
    return pipAngle > 135 && dipAngle > 120 && tipToWrist > pipToWrist * 1.06 && tipToMcp / pipToMcp > 1.25;
  };

  const thumbStraight = angleDeg(p[1]!, p[2]!, p[4]!) > 142 && angleDeg(p[2]!, p[3]!, p[4]!) > 138;
  const thumbAbducted =
    dist(p[4]!, p[5]!) / palm > 0.56 &&
    dist(p[4]!, p[6]!) / palm > 0.46 &&
    dist(p[4]!, p[9]!) / palm > 0.65 &&
    dist(p[4]!, p[17]!) / palm > (dist(p[2]!, p[17]!) / palm) * 0.95;

  return {
    thumb: thumbStraight && thumbAbducted,
    index: extended(5, 6, 7, 8),
    middle: extended(9, 10, 11, 12),
    ring: extended(13, 14, 15, 16),
    pinky: extended(17, 18, 19, 20),
  };
}

/** True when the middle fingertip has swung over to (or past) the index fingertip's side of the hand. */
function middleCrossesIndex(p: P2[], palm: number): boolean {
  let ax = p[9]!.x - p[5]!.x, ay = p[9]!.y - p[5]!.y;
  const len = Math.hypot(ax, ay);
  if (len < 1e-4) return false;
  ax /= len; ay /= len;
  const mx = (p[5]!.x + p[9]!.x) * 0.5, my = (p[5]!.y + p[9]!.y) * 0.5;
  const idx = (p[8]!.x - mx) * ax + (p[8]!.y - my) * ay;
  const mid = (p[12]!.x - mx) * ax + (p[12]!.y - my) * ay;
  return (mid - idx) / palm < 0.06;
}

/** Classify 21 landmarks given in pixels (or any units where 1 is about one camera pixel). */
export function classifyHandPose(p: P2[]): PoseReading {
  if (p.length !== 21) throw new Error(`Expected 21 hand landmarks, got ${p.length}`);
  const fingers = extractFingerStates(p);
  const { thumb, index, middle, ring, pinky } = fingers;
  const palm = palmSize(p);
  const out = (pose: HandPose, confidence: number): PoseReading => ({ pose, confidence, fingers });

  const pinchDist = dist(p[4]!, p[8]!) / palm;
  if (middle && ring && pinky && (!index || pinchDist < 0.42) && (pinchDist < 0.55 || !index)) return out('star_pinch', 0.95);

  if (index && middle && ring && pinky) {
    const midRing = dist(p[12]!, p[16]!) / palm;
    const idxMid = dist(p[8]!, p[12]!) / palm;
    const ringPinky = dist(p[16]!, p[20]!) / palm;
    if (midRing > Math.max(0.42, Math.max(idxMid, ringPinky) * 1.45)) return out('vulcan_blade', 0.94);
    return out('open_palm', thumb ? 0.98 : 0.88);
  }
  if (!index && !middle && !ring && !pinky) return out(thumb ? 'thumbs_up' : 'fist', 0.95);
  if (!index && !middle && !ring && pinky) return thumb ? out('shaka', 0.94) : out('pinky_spark', 0.93);
  if (!index && middle && ring && !pinky) return out('claw_thorn', 0.92);
  if (index && !middle && !ring && pinky) return thumb ? out('spider', 0.95) : out('horns', 0.94);
  if (index && middle && ring && !pinky) return out('three_fingers', 0.94);
  if (index && !ring && !pinky && middleCrossesIndex(p, palm)) {
    const middleReach = dist(p[12]!, p[0]!) / Math.max(dist(p[8]!, p[0]!), 1e-4);
    if (middle || middleReach > 0.82) return out('crossed_fingers', 0.92);
  }
  if (index && middle && !ring && !pinky) return out('peace', 0.94);
  if (index && !middle && !ring && !pinky) {
    if (thumb && dist(p[4]!, p[5]!) / palm > 0.64) return out('l_sign', 0.94);
    return out('point', 0.94);
  }
  return out('unknown', 0.4);
}

/** Mirrored 0..1 image landmarks to camera-pixel units, so the Python thresholds apply unchanged. */
export function toPixels(image: { x: number; y: number }[], width: number, height: number): P2[] {
  return image.map((q) => ({ x: q.x * width, y: q.y * height }));
}

/** Temporal majority vote: a pose must win at least half of the recent frames before it is reported. */
export class PoseSmoother {
  private history: HandPose[] = [];
  constructor(private windowSize = 5) {}

  reset(): void { this.history = []; }

  update(raw: HandPose): { pose: HandPose; stability: number } {
    this.history.push(raw);
    if (this.history.length > this.windowSize) this.history.shift();
    const counts = new Map<HandPose, number>();
    for (const h of this.history) counts.set(h, (counts.get(h) ?? 0) + 1);
    // Map iteration follows first insertion, so ties go to the earliest pose like Python's Counter.
    let best = raw, votes = 0;
    for (const [h, c] of counts) if (c > votes) { votes = c; best = h; }
    const stability = votes / this.history.length;
    const pose = best !== 'unknown' && votes < Math.ceil(this.history.length * 0.5) ? 'unknown' : best;
    return { pose, stability };
  }
}

/**
 * The web spell family a detailed pose belongs to, so the existing motion spells keep working
 * (an L-sign still flicks a Fireball, the thumb-out horns still flick Lightning).
 */
export function poseFamily(pose: HandPose): Pose {
  switch (pose) {
    case 'point': case 'l_sign': return 'point';
    case 'open_palm': return 'open';
    case 'fist': return 'fist';
    case 'peace': return 'peace';
    case 'horns': case 'spider': return 'horns';
    case 'thumbs_up': return 'thumb';
    default: return 'other';
  }
}
