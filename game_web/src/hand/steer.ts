import { PINCH, PinchDetector, pinchPoint, pinchRatio } from './gestures.ts';
import type { HandFrame } from './tracker.ts';

/**
 * The movement hand (the one that does not cast) works a virtual joystick:
 * pinch thumb and index to grab the stick where your hand is, then drag.
 *
 *   drag up / down     -> walk forward / back
 *   drag left / right  -> turn
 *   let go             -> stop
 *   pinch twice fast   -> take off / land
 *   while flying, pull the pinch toward the camera to climb, push it away to sink
 *
 * A pinch is the most reliable pose to track, and nothing moves unless you
 * are pinching, so a resting or mic-holding hand never walks you anywhere.
 */

export type SteerMode = 'idle' | 'grab';

const DEAD = 0.022;       // image heights the pinch can drift before anything moves
const SPAN = 0.13;        // drag for full speed
const MAX_TURN = 2.4;     // rad/s
const SMOOTH = 11;        // 1/s, how fast outputs follow the hand
const STALE_MS = 260;     // treat the hand as gone after this long unseen
const TAP_MS = 320;       // a pinch shorter than this (that barely moves) is a tap
const DOUBLE_TAP_MS = 520; // two taps within this toggle flight
const LIFT_DEAD = 0.08;   // hand size change (toward / away from camera) ignored
const LIFT_SPAN = 0.25;   // size change for full climb / sink

export class HandSteer {
  mode: SteerMode = 'idle';
  /** -1..1, right positive (unused by the joystick; kept for the player API). */
  strafe = 0;
  /** -1..1, forward positive. */
  forward = 0;
  /** rad/s, positive turns left (adds to the player's yaw). */
  yawRate = 0;
  /** rad/s, positive looks up. */
  pitchRate = 0;
  /** Where the stick was grabbed and where the pinch is now (mirrored image coords), for the HUD. */
  anchor: { x: number; y: number } | null = null;
  knob = { x: 0, y: 0 };
  /** Stick deflection, -1..1 each (x right, y down), for the HUD. */
  stick = { x: 0, y: 0 };
  aspect = 4 / 3;
  /** Set by the game: while flying, pulling the pinch toward the camera climbs and pushing it away sinks. */
  flying = false;
  /** -1..1 climb rate (flying only). */
  lift = 0;

  // Steering hand uses a slightly wider, ultra-forgiving pinch so holding the joystick never drops!
  // It scales with the (calibrated) casting pinch: 0.42 / 0.62 at the defaults.
  private pinchOn = (): number => PINCH.on * (0.42 / 0.27);
  private pinch = new PinchDetector(() => ({ on: this.pinchOn(), off: PINCH.off * (0.62 / 0.44) }), 2);
  private lastT = -1;
  /** Hand size when the stick was grabbed (depth reference for lift). */
  private anchorScale = 0;
  private grabT = -1;
  private grabMaxStick = 0;
  private lastTapT = -1e9;
  private doubleTap = false;

  /** True once after two quick pinches in a row (a tap is a short pinch that barely moves). */
  takeDoubleTap(): boolean {
    const d = this.doubleTap;
    this.doubleTap = false;
    return d;
  }

  update(frame: HandFrame | null, now: number, dt: number): void {
    let forward = 0, yawRate = 0, lift = 0;
    let grabbed = false;
    if (frame && now - frame.t < STALE_MS) {
      if (frame.t !== this.lastT) {
        this.lastT = frame.t;
        grabbed = this.pinch.update(frame.world);
      } else grabbed = this.pinch.down;
      if (grabbed) {
        const p = pinchPoint(frame.image);
        const im = frame.image;
        const scale = Math.hypot((im[0]!.x - im[9]!.x) * this.aspect, im[0]!.y - im[9]!.y);
        if (!this.anchor) { this.anchor = p; this.anchorScale = scale; this.grabT = now; this.grabMaxStick = 0; }
        this.knob = p;
        const k = (o: number): number => {
          const lin = Math.min(1, Math.max(0, Math.abs(o) - DEAD) / SPAN);
          // Smooth quadratic curve gives fine control near center and snappy full speed at the rim.
          return Math.sign(o) * (lin * 0.45 + lin * lin * 0.55);
        };
        const sx = k((p.x - this.anchor.x) * this.aspect), sy = k(p.y - this.anchor.y);
        this.stick = { x: sx, y: sy };
        // Only while the fingers really touch: opening them moves the pinch point before the release registers.
        if (pinchRatio(frame.world) < this.pinchOn()) this.grabMaxStick = Math.max(this.grabMaxStick, Math.hypot(sx, sy));
        forward = -sy;
        yawRate = -sx * MAX_TURN;
        if (this.flying && this.anchorScale > 0) {
          const g = scale / this.anchorScale - 1;
          lift = Math.sign(g) * Math.min(1, Math.max(0, Math.abs(g) - LIFT_DEAD) / LIFT_SPAN);
        }
      }
    } else this.pinch.reset();
    if (!grabbed && this.anchor) {
      // Let go: a short, still pinch is a tap; two taps close together toggle flight.
      if (now - this.grabT < TAP_MS && this.grabMaxStick < 0.15) {
        if (now - this.lastTapT < DOUBLE_TAP_MS) { this.doubleTap = true; this.lastTapT = -1e9; }
        else this.lastTapT = now;
      } else this.lastTapT = -1e9;
    }
    if (!grabbed) { this.anchor = null; this.stick = { x: 0, y: 0 }; }
    this.mode = grabbed ? 'grab' : 'idle';
    const a = 1 - Math.exp(-SMOOTH * dt);
    this.forward += (forward - this.forward) * a;
    this.yawRate += (yawRate - this.yawRate) * a;
    this.lift += (lift - this.lift) * a;
    this.strafe += (0 - this.strafe) * a;
    this.pitchRate += (0 - this.pitchRate) * a;
  }

  reset(): void {
    this.mode = 'idle';
    this.strafe = this.forward = this.yawRate = this.pitchRate = this.lift = 0;
    this.anchor = null;
    this.stick = { x: 0, y: 0 };
    this.doubleTap = false;
    this.lastTapT = -1e9;
    this.pinch.reset();
  }
}
