import * as THREE from 'three';
import { RAPIER, type Physics } from './physics.ts';
import type { Destructibles, Prop } from './destructibles.ts';
import type { Chunks } from './chunks.ts';
import type { Effects } from './fx/effects.ts';
import { randomInSphere } from './fx/effects.ts';
import type { Sfx } from './audio.ts';
import type { CastRequest } from './spells.ts';
import { heightAt } from './world/terrain.ts';

/**
 * The cursed techniques' effects. They are built from the same particles, lights, rings,
 * craters, slicing and carving the web spells use, so they break the valley the same way.
 */

interface Active { update(dt: number): boolean }

export interface JjkContext {
  scene: THREE.Scene;
  physics: Physics;
  props: Destructibles;
  chunks: Chunks;
  fx: Effects;
  sfx: Sfx;
  run(a: Active): void;
  playerCollider(): RAPIER.Collider;
  playerPos(): THREE.Vector3;
  breakChunks(at: THREE.Vector3, radius: number, hole: THREE.Vector3, burst: number, maxCarves: number): void;
  explode(at: THREE.Vector3, radius: number, strength: number): void;
  impact(at: THREE.Vector3, radius: number): void;
  crater(x: number, z: number, r: number, depth: number): void;
  slash(ax: number, az: number, bx: number, bz: number, width: number, depth: number): void;
  /** Cast one of the web spells. */
  base(c: CastRequest): void;
  slashMaterial(): THREE.ShaderMaterial;
  arc: THREE.BufferGeometry;
  /** Undo the destruction (Reverse Cursed Technique). */
  restore(): void;
}

const UP = new THREE.Vector3(0, 1, 0);
const rgb = (r: number, g: number, b: number): THREE.Color => new THREE.Color(r, g, b);
const v3 = (): THREE.Vector3 => new THREE.Vector3();
const ADD = THREE.AdditiveBlending;

function glowMat(colour: THREE.Color, opacity: number, side: THREE.Side = THREE.FrontSide): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity, blending: ADD, depthWrite: false, side, fog: false });
}

function dispose(o: THREE.Object3D): void {
  o.removeFromParent();
  o.traverse((m) => {
    if (m instanceof THREE.Mesh || m instanceof THREE.Points) {
      m.geometry.dispose();
      for (const mat of [m.material].flat()) mat.dispose();
    }
  });
}

export class Jjk {
  constructor(private x: JjkContext) {}

  /** One of each material the techniques make, so the loading warm-up compiles their shaders. */
  warmMaterials(): THREE.Material[] {
    return [
      new THREE.MeshBasicMaterial({ color: 0xffffff, fog: false }),
      glowMat(rgb(1, 1, 1), 0.5),
      glowMat(rgb(1, 1, 1), 0.5, THREE.BackSide),
      glowMat(rgb(1, 1, 1), 0.5, THREE.DoubleSide),
      new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide, transparent: true, opacity: 0.5, depthWrite: false, fog: false }),
      new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true, transparent: true, opacity: 0.2, blending: ADD, depthWrite: false, fog: false }),
      new THREE.PointsMaterial({ size: 0.3, color: 0xffffff, transparent: true, blending: ADD, depthWrite: false, fog: false }),
    ];
  }

  /** Casts the technique; false if `c.spell` is a web spell. */
  cast(c: CastRequest): boolean {
    switch (c.spell) {
      case 'red': this.red(c); break;
      case 'blue': this.blue(c); break;
      case 'purple': this.purple(c, false); break;
      case 'purple200': this.purple(c, true); break;
      case 'infinity': this.infinity(); break;
      case 'black_flash': this.blackFlash(c); break;
      case 'barrage': this.barrage(c); break;
      case 'six_eyes': this.sixEyes(c); break;
      case 'rct': this.rct(); break;
      case 'dismantle': this.dismantle(c); break;
      case 'sukuna_cleave': this.sukunaCleave(c); break;
      case 'void': this.unlimitedVoid(); break;
      case 'shrine': this.shrine(c); break;
      case 'piercing_blood': this.piercingBlood(c); break;
      case 'fuga': this.fuga(c); break;
      case 'nuke': this.nuke(c); break;
      case 'rift': this.rift(c); break;
      default: return false;
    }
    return true;
  }

  // ---- shared pieces --------------------------------------------------------------------------

  /** A bright core with an additive halo. */
  private orb(radius: number, core: THREE.Color, halo: THREE.Color, haloOpacity = 0.5): THREE.Mesh {
    const m = new THREE.Mesh(new THREE.SphereGeometry(radius, 24, 16), new THREE.MeshBasicMaterial({ color: core, fog: false }));
    m.add(new THREE.Mesh(new THREE.SphereGeometry(radius * 1.8, 20, 14), glowMat(halo, haloOpacity, THREE.BackSide)));
    return m;
  }

  /** Throw everything near `at` outward (props shatter close in, buildings lose a bite). */
  private blast(at: THREE.Vector3, radius: number, strength: number, o: { lift?: number; shatter?: number; carve?: number; hole?: number } = {}): void {
    const lift = o.lift ?? 0.55;
    const hole = o.hole ?? radius * 0.36;
    this.x.breakChunks(at, radius * 1.25, new THREE.Vector3(hole, hole, hole), 10 * strength, o.carve ?? 2);
    for (const b of this.x.props.bodiesNear(at, radius * 1.7)) {
      if (b.kind === 'chunk' || !this.x.props.isLive(b)) continue;
      const off = this.x.props.centreOf(b).sub(at);
      const d = off.length();
      const fall = 1 - Math.min(1, d / (radius * 1.7));
      const dir = d > 1e-3 ? off.normalize() : randomInSphere(v3(), 1).normalize();
      dir.y = Math.abs(dir.y) + lift;
      dir.normalize();
      const dv = dir.multiplyScalar((10 + 18 * fall) * strength);
      if (b.kind === 'prop' && d < radius * (o.shatter ?? 0.8)) this.x.props.shatter(b.ref as Prop, dv, 6 + 6 * fall, 6 + Math.round(fall * 4));
      else this.x.props.push(b, dv, 2);
    }
  }

  /** A moving object that stops on the first thing (or the ground) in its way. */
  private fly(o: {
    pos: THREE.Vector3; vel: THREE.Vector3; maxLife: number; mesh: THREE.Object3D; gravity?: number;
    light?: { set(p: THREE.Vector3): void; release(): void };
    trail?(pos: THREE.Vector3, vel: THREE.Vector3, life: number): void;
    hit(at: THREE.Vector3): void;
  }): void {
    const { pos, vel, mesh } = o;
    mesh.position.copy(pos);
    mesh.quaternion.setFromUnitVectors(UP, vel.clone().normalize());
    this.x.scene.add(mesh);
    const ray = new RAPIER.Ray({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 });
    let life = 0;
    this.x.run({
      update: (dt) => {
        life += dt;
        vel.y -= (o.gravity ?? 0) * dt;
        const n = vel.clone().normalize();
        ray.origin = { x: pos.x, y: pos.y, z: pos.z };
        ray.dir = { x: n.x, y: n.y, z: n.z };
        const hit = this.x.physics.world.castRay(ray, vel.length() * dt + 0.3, true, undefined, undefined, this.x.playerCollider());
        let stop: THREE.Vector3 | null = null;
        if (hit) stop = pos.clone().addScaledVector(n, Math.max(0, hit.timeOfImpact - 0.1));
        else if (pos.y < heightAt(pos.x, pos.z) + 0.25) stop = pos.clone().setY(heightAt(pos.x, pos.z) + 0.25);
        else if (life > o.maxLife) stop = pos.clone();
        if (!stop) pos.addScaledVector(vel, dt);
        mesh.position.copy(stop ?? pos);
        mesh.quaternion.setFromUnitVectors(UP, n);
        o.light?.set(mesh.position);
        o.trail?.(mesh.position, vel, life);
        if (!stop) return true;
        o.light?.release();
        dispose(mesh);
        o.hit(stop);
        return false;
      },
    });
  }

  /** A jagged crackle from one point to another, with a solid core and an additive glow. */
  private crackle(from: THREE.Vector3, to: THREE.Vector3, jag: number, radius: number, core: THREE.Color, glow: THREE.Color): THREE.Group {
    const segs = 10;
    const dir = to.clone().sub(from);
    const len = Math.max(0.3, dir.length());
    const n = dir.divideScalar(len);
    const u = new THREE.Vector3(Math.abs(n.y) < 0.9 ? 0 : 1, Math.abs(n.y) < 0.9 ? 1 : 0, 0).cross(n).normalize();
    const w = new THREE.Vector3().crossVectors(n, u);
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i <= segs; i++) {
      const k = i / segs;
      const p = from.clone().lerp(to, k);
      if (i > 0 && i < segs) {
        const amp = jag * Math.sin(k * Math.PI);
        p.addScaledVector(u, (Math.random() - 0.5) * 2 * amp).addScaledVector(w, (Math.random() - 0.5) * 2 * amp);
      }
      pts.push(p);
    }
    const curve = new THREE.CatmullRomCurve3(pts);
    const g = new THREE.Group();
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, segs * 2, radius, 5, false), new THREE.MeshBasicMaterial({ color: core, fog: false })));
    g.add(new THREE.Mesh(new THREE.TubeGeometry(curve, segs * 2, radius * 3, 5, false), glowMat(glow, 0.55)));
    return g;
  }

  /** A thin bright streak in the air (a slash's afterimage), facing the camera. */
  private streak(at: THREE.Vector3, along: THREE.Vector3, eye: THREE.Vector3, len: number, width: number, colour: THREE.Color, life: number): void {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(len, width), glowMat(colour, 1, THREE.DoubleSide));
    const xAxis = along.clone().normalize();
    const zAxis = eye.clone().sub(at);
    zAxis.addScaledVector(xAxis, -zAxis.dot(xAxis));
    if (zAxis.lengthSq() < 1e-6) zAxis.set(0, 1, 0).addScaledVector(xAxis, -xAxis.y);
    zAxis.normalize();
    const yAxis = new THREE.Vector3().crossVectors(zAxis, xAxis);
    mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis));
    mesh.position.copy(at);
    mesh.renderOrder = 20;
    this.x.scene.add(mesh);
    const mat = mesh.material;
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const k = t / life;
        mesh.scale.set(Math.min(1, 0.25 + k * 4), 1 + k * 3, 1);
        mat.opacity = Math.max(0, 1 - Math.max(0, k - 0.3) / 0.7);
        if (k < 1) return true;
        dispose(mesh);
        return false;
      },
    });
  }

  /** Runs `fn(i)` for i = 0..count-1, `gap` seconds apart. */
  private repeat(count: number, gap: number, fn: (i: number) => void): void {
    let t = 0, next = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        while (next < count && t >= next * gap) fn(next++);
        return next < count;
      },
    });
  }

  private feet(): THREE.Vector3 {
    const p = this.x.playerPos().clone();
    return p.setY(heightAt(p.x, p.z) + 0.15);
  }

  // ---- Gojo ------------------------------------------------------------------------------------

  /** Reversal: Red — a crimson star that blasts everything away from where it lands. */
  private red(c: CastRequest): void {
    const p = 0.75 + c.power * 0.75;
    const dir = c.target.clone().sub(c.origin).normalize();
    this.x.fx.light(c.origin, 0xff3030, 140, 0.25, 10);
    this.x.fx.punch(0.25, 0.55, 0.05, 0.1, 0xff4040);
    this.x.sfx.whoosh(0.4, 900, 2600, 0.8, 1.2);
    this.x.sfx.shimmer(880, 0.1, 0.5);
    this.fly({
      pos: c.origin.clone().addScaledVector(dir, 0.5),
      vel: dir.multiplyScalar(74),
      maxLife: 1.5,
      mesh: this.orb(0.3 * p, rgb(9, 1.6, 1.4), rgb(4.5, 0.35, 0.3), 0.55),
      light: this.x.fx.attachLight(0xff3a3a, 120, 18),
      trail: (pos, _vel, life) => {
        for (let i = 0; i < 4; i++) {
          const a = life * 40 + i * Math.PI / 2;
          const off = new THREE.Vector3(Math.cos(a), Math.sin(a), Math.cos(a * 0.7)).multiplyScalar(0.35 * p);
          this.x.fx.glow.spawn({ pos: pos.clone().add(off), vel: randomInSphere(v3(), 1.2), life: 0.32, size: 0.5 * p, sizeEnd: 0, colour: rgb(5, 0.7, 0.5), drag: 2 });
        }
      },
      hit: (at) => {
        const r = 7.5 * p;
        this.x.fx.light(at, 0xff3a30, 560 * p, 0.55, r * 4);
        this.x.fx.ring(at, UP, rgb(5, 0.6, 0.5), 0.4, r * 2.2, 0.45, 0.3);
        this.x.fx.ring(at, c.aim.clone().negate(), rgb(4, 0.9, 0.8), 0.3, r * 1.4, 0.35, 0.22);
        this.x.fx.sparks(at, rgb(5, 0.8, 0.6), 90, 22, 0.4, 4);
        this.x.fx.scorch(at, r * 0.3);
        this.x.fx.blast(at.x, at.z, r * 2.2, 1.8);
        this.x.fx.shake(0.75 * p);
        this.x.fx.freeze(0.08);
        this.x.fx.punch(0.6, 1.1, 0.12, 0.25, 0xff3a3a);
        this.x.fx.fogBurst(0.005, 0xff4a40, 0.35);
        this.x.sfx.boom(p, at);
        this.blast(at, r, 1.3 * p, { lift: 0.45, shatter: 0.7 });
      },
    });
  }

  /** Lapse: Blue — a point of negative space that drags everything in and crushes it. */
  private blue(c: CastRequest): void {
    const p = 0.75 + c.power * 0.75;
    const toT = c.target.clone().sub(c.eye);
    const pos = c.eye.clone().addScaledVector(toT.clone().normalize(), Math.min(24, Math.max(8, toT.length())));
    pos.y = Math.max(pos.y, heightAt(pos.x, pos.z) + 2.4);
    const R = 10 * p;
    const dur = 1.7 + 0.9 * c.power;
    const orb = this.orb(0.55 * p, rgb(0.02, 0.05, 0.16), rgb(0.6, 1.8, 6), 0.6);
    orb.position.copy(pos);
    orb.scale.setScalar(0.01);
    this.x.scene.add(orb);
    const light = this.x.fx.attachLight(0x3a8cff, 280, 30);
    light.set(pos);
    this.x.fx.sigil(pos.clone().setY(heightAt(pos.x, pos.z) + 0.2), rgb(0.6, 1.8, 5), 1, R * 0.8, dur);
    this.x.fx.punch(0.3, 0.7, 0.1, -0.08, 0x4aa8ff);
    this.x.sfx.whoosh(dur, 160, 50, 0.9, 0.6);
    this.x.sfx.shimmer(330, 0.12, dur);
    // Buildings it opens in lose a round bite straight away.
    this.x.breakChunks(pos, 3.5 * p, new THREE.Vector3(2, 2, 2).multiplyScalar(p), 3, 1);
    let t = 0, tick = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        orb.scale.setScalar(Math.min(1, t / 0.25) * (1 + Math.sin(t * 30) * 0.08));
        for (let i = 0; i < 9; i++) {
          const from = randomInSphere(v3(), 1).normalize().multiplyScalar(R * (0.5 + Math.random() * 0.4)).add(pos);
          const inward = pos.clone().sub(from);
          const tangent = new THREE.Vector3().crossVectors(inward, UP).normalize().multiplyScalar(4);
          this.x.fx.glow.spawn({ pos: from, vel: inward.multiplyScalar(1.6).add(tangent), life: 0.55, size: 0.3, sizeEnd: 0.05, colour: Math.random() < 0.5 ? rgb(0.6, 1.8, 6) : rgb(1.6, 2.6, 5), drag: 0.6 });
        }
        tick += dt;
        if (tick >= 0.06) {
          tick = 0;
          for (const b of this.x.props.bodiesNear(pos, R)) {
            if (!this.x.props.isLive(b) || !b.body.isDynamic()) continue;
            const off = pos.clone().sub(this.x.props.centreOf(b));
            const d = off.length();
            if (b.kind === 'prop' && d < 1.7 * p) { this.x.props.shatter(b.ref as Prop, randomInSphere(v3(), 3), 6, 6); continue; }
            const dv = off.normalize().multiplyScalar(2.2 + 4 * (1 - d / R));
            if (b.kind === 'chunk') { const ch = this.x.chunks.chunkOf(b); if (ch && !ch.fixed) this.x.chunks.push(ch, dv, 0.6); }
            else this.x.props.push(b, dv, 0.6);
          }
        }
        if (t < dur) return true;
        // Collapse: a final crush and a small shock out.
        light.release();
        dispose(orb);
        this.x.fx.light(pos, 0x5ab0ff, 520 * p, 0.45, R * 3);
        this.x.fx.ring(pos, c.aim.clone().negate(), rgb(1, 2.5, 6), 0.5, R * 1.3, 0.35, 0.25);
        this.x.fx.sparks(pos, rgb(1, 2.4, 6), 80, 14, 0.35, 2);
        this.x.fx.shake(0.5 * p);
        this.x.fx.freeze(0.06);
        this.x.sfx.boom(0.7 * p, pos);
        this.blast(pos, 3.8 * p, 0.7 * p, { lift: 0.3, carve: 1 });
        return false;
      },
    });
  }

  /** Hollow Purple — Red and Blue collide into imaginary mass that erases a path through the valley. */
  private purple(c: CastRequest, big: boolean): void {
    const p = (0.75 + c.power * 0.6) * (big ? 1.6 : 1);
    const fwd = c.aim.clone();
    fwd.y = Math.min(fwd.y, 0.25);
    fwd.normalize();
    const right = c.camRight.clone();
    const up = new THREE.Vector3().crossVectors(right, fwd).normalize();
    const centre = c.origin.clone().addScaledVector(fwd, big ? 2.6 : 1.7);
    const red = this.orb(0.26 * p, rgb(9, 1.4, 1.2), rgb(4, 0.3, 0.3));
    const blue = this.orb(0.26 * p, rgb(1, 2.6, 9), rgb(0.2, 0.8, 4));
    this.x.scene.add(red, blue);
    const redLight = this.x.fx.attachLight(0xff3a3a, 90, 10);
    const blueLight = this.x.fx.attachLight(0x3a8cff, 90, 10);
    this.x.sfx.shimmer(440, 0.12, 0.6);
    this.x.sfx.shimmer(660, 0.1, 0.6);
    if (big) this.x.sfx.zenithCharge();
    const gather = big ? 0.75 : 0.45;
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const k = Math.min(1, t / gather);
        const a = k * Math.PI * 1.6;
        const off = right.clone().multiplyScalar(Math.cos(a)).addScaledVector(up, Math.sin(a)).multiplyScalar((1 - k * k) * 1.7 * p);
        red.position.copy(centre).add(off);
        blue.position.copy(centre).sub(off);
        redLight.set(red.position);
        blueLight.set(blue.position);
        this.x.fx.glow.spawn({ pos: red.position.clone(), vel: randomInSphere(v3(), 0.8), life: 0.3, size: 0.4 * p, sizeEnd: 0, colour: rgb(5, 0.6, 0.5), drag: 2 });
        this.x.fx.glow.spawn({ pos: blue.position.clone(), vel: randomInSphere(v3(), 0.8), life: 0.3, size: 0.4 * p, sizeEnd: 0, colour: rgb(0.6, 1.6, 6), drag: 2 });
        if (k < 1) return true;
        redLight.release();
        blueLight.release();
        dispose(red);
        dispose(blue);
        this.launchPurple(centre, fwd, p, big);
        return false;
      },
    });
  }

  private launchPurple(start: THREE.Vector3, fwd: THREE.Vector3, p: number, big: boolean): void {
    const rS = 1.45 * p;
    const range = big ? 130 : 85;
    const speed = big ? 40 : 48;
    const sphere = this.orb(rS, rgb(4.5, 2.2, 7), rgb(2.4, 0.4, 4.2), 0.6);
    const halo = new THREE.Mesh(new THREE.SphereGeometry(rS * 2.7, 20, 14), glowMat(rgb(1.2, 0.3, 2.2), 0.18, THREE.BackSide));
    sphere.add(halo);
    sphere.position.copy(start);
    this.x.scene.add(sphere);
    const light = this.x.fx.attachLight(0xc05cff, big ? 520 : 320, big ? 60 : 40);
    this.x.fx.punch(1.0, 1.8, 0.35, 0.3, 0xd070ff);
    this.x.fx.freeze(big ? 0.16 : 0.1);
    this.x.fx.shake(big ? 1.2 : 0.85);
    this.x.fx.fogBurst(big ? 0.011 : 0.007, 0xb050ff, 0.5);
    this.x.fx.light(start, 0xd070ff, big ? 1400 : 800, 0.5, 60);
    this.x.fx.ring(start, fwd, rgb(3.4, 1, 5.5), 0.5, rS * 6, 0.45, 0.3);
    this.x.sfx.boom(big ? 1.7 : 1.2, start);
    this.x.sfx.whoosh(range / speed, 220, 70, 1, 0.5);
    const pos = start.clone();
    let travelled = 0, sinceCarve = 0;
    let groundFrom: THREE.Vector3 | null = null;
    const done = new Set<unknown>();
    const endTrench = (): void => {
      if (!groundFrom) return;
      if (groundFrom.distanceTo(pos) > 2) this.x.slash(groundFrom.x, groundFrom.z, pos.x, pos.z, rS * 1.5, rS * 0.9);
      groundFrom = null;
    };
    this.x.run({
      update: (dt) => {
        const step = speed * dt;
        travelled += step;
        sinceCarve += step;
        pos.addScaledVector(fwd, step);
        // It rides along the ground rather than burrowing out of sight, gouging a trench.
        const floor = heightAt(pos.x, pos.z);
        const grounded = pos.y - rS < floor + 0.6;
        if (pos.y < floor + rS * 0.35) pos.y = floor + rS * 0.35;
        if (grounded && !groundFrom) groundFrom = pos.clone();
        else if (!grounded) endTrench();
        sphere.position.copy(pos);
        sphere.rotation.y += dt * 6;
        light.set(pos);
        const fade = Math.min(1, (range - travelled) / 10);
        sphere.scale.setScalar(Math.max(0.05, fade) * (1 + Math.sin(travelled) * 0.05));
        for (let i = 0; i < 8; i++) {
          const q = randomInSphere(v3(), rS * 1.1).add(pos);
          const col = i % 3 === 0 ? rgb(5, 0.8, 0.8) : i % 3 === 1 ? rgb(0.8, 1.6, 6) : rgb(3.6, 1.2, 5.5);
          this.x.fx.glow.spawn({ pos: q, vel: fwd.clone().multiplyScalar(-6).add(randomInSphere(v3(), 3)), life: 0.5, size: 0.7 * p, sizeEnd: 0, colour: col, drag: 1.5 });
        }
        if (grounded && Math.random() < 0.5) this.x.fx.dust(pos.clone().setY(floor), rS, 6, rgb(0.5, 0.42, 0.36));
        // Erase what it passes through.
        for (const b of this.x.props.bodiesNear(pos, rS * 1.9)) {
          if (done.has(b) || b.kind === 'chunk' || !this.x.props.isLive(b)) continue;
          done.add(b);
          const dv = fwd.clone().multiplyScalar(14).add(randomInSphere(v3(), 5)).add(new THREE.Vector3(0, 4, 0));
          if (b.kind === 'prop') this.x.props.shatter(b.ref as Prop, dv, 10, 8);
          else this.x.props.push(b, dv, 3);
        }
        if (sinceCarve > 1.8) {
          sinceCarve = 0;
          this.x.breakChunks(pos, rS * 1.6, new THREE.Vector3(rS, rS, rS).multiplyScalar(1.25), 14, 1);
          if (Math.random() < 0.6) this.x.fx.blast(pos.x, pos.z, rS * 2.4, 1.3, 0.7);
          this.x.fx.shake(big ? 0.25 : 0.14);
        }
        if (travelled < range) return true;
        endTrench();
        light.release();
        dispose(sphere);
        this.x.fx.light(pos, 0xc05cff, 400, 0.4, 30);
        this.x.fx.sparks(pos, rgb(3.6, 1.2, 5.5), 60, 10, 0.35, 2);
        return false;
      },
    });
  }

  /** Infinity — a barrier around you that stops anything flying at you dead in mid-air. */
  private infinity(): void {
    const R = 5.5, dur = 5;
    const group = new THREE.Group();
    const shell = new THREE.Mesh(new THREE.IcosahedronGeometry(R, 3), new THREE.MeshBasicMaterial({ color: rgb(0.6, 1.4, 2.0), wireframe: true, transparent: true, opacity: 0.1, blending: ADD, depthWrite: false, fog: false }));
    const inner = new THREE.Mesh(new THREE.SphereGeometry(R * 0.98, 32, 20), glowMat(rgb(0.5, 1.3, 2.2), 0.05, THREE.BackSide));
    group.add(shell, inner);
    this.x.scene.add(group);
    const centre = (): THREE.Vector3 => this.x.playerPos().clone().add(new THREE.Vector3(0, 0.9, 0));
    group.position.copy(centre());
    this.x.fx.punch(0.2, 0.6, 0.18, 0.05, 0xbff4ff);
    this.x.fx.ring(this.feet(), UP, rgb(1.4, 3, 4), 0.4, R * 1.6, 0.6, 0.18);
    this.x.sfx.shimmer(1320, 0.1, 0.9);
    this.x.sfx.shimmer(990, 0.08, 1.2);
    const stopped = new Set<unknown>();
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const c = centre();
        group.position.copy(c);
        group.rotation.y += dt * 0.4;
        const k = Math.min(1, t / 0.25) * Math.min(1, (dur - t) / 0.4);
        group.scale.setScalar(0.6 + 0.4 * Math.min(1, t / 0.25));
        shell.material.opacity = 0.1 * k;
        inner.material.opacity = 0.05 * k;
        // Whatever reaches the barrier hangs there: its motion is divided away every frame.
        for (const b of this.x.props.bodiesNear(c, R * 1.25)) {
          if (!b.body.isDynamic() || b.body.isSleeping()) continue;
          const v = b.body.linvel();
          if (!stopped.has(b) && Math.hypot(v.x, v.y, v.z) < 1.5) continue;
          if (!stopped.has(b)) {
            stopped.add(b);
            const at = this.x.props.centreOf(b);
            this.x.fx.sparks(at, rgb(1.4, 3, 4.2), 10, 3, 0.25, 0);
            this.x.fx.ring(at, c.clone().sub(at).normalize(), rgb(1.2, 2.6, 3.8), 0.1, 1.2, 0.3, 0.2);
          }
          b.body.setLinvel({ x: v.x * 0.04, y: v.y * 0.04, z: v.z * 0.04 }, true);
          const w = b.body.angvel();
          b.body.setAngvel({ x: w.x * 0.9, y: w.y * 0.9, z: w.z * 0.9 }, true);
        }
        if (t < dur) return true;
        dispose(group);
        return false;
      },
    });
  }

  /** Six Eyes — the world slows to a crawl and everything around you is laid bare. */
  private sixEyes(c: CastRequest): void {
    const R = 18 + 22 * c.power;
    const feet = this.feet();
    this.x.fx.bulletTime(1.0 + 1.8 * c.power, 0.3);
    this.x.fx.punch(0.4, 0.9, 0.45, 0.12, 0xcff8ff);
    this.x.fx.fogBurst(0.004, 0x9fe8ff, 0.4);
    this.x.sfx.shimmer(1760, 0.14, 1.2);
    this.x.sfx.shimmer(2640, 0.08, 1.4);
    this.x.fx.ring(feet, UP, rgb(1.4, 3.6, 5), 0.5, R, 0.9, 0.12);
    this.x.fx.sigil(feet, rgb(1.2, 3, 4.6), 1, 5, 1.2);
    this.repeat(3, 0.18, (i) => this.x.fx.ring(feet.clone().setY(feet.y + 0.3 * i), UP, rgb(0.9, 2.6, 4.4), 0.3, R * (0.6 + 0.2 * i), 0.7, 0.08));
    let n = 0;
    for (const b of this.x.props.bodiesNear(feet, R)) {
      if (b.kind === 'chunk' || !this.x.props.isLive(b) || n++ > 40) continue;
      const at = this.x.props.centreOf(b);
      this.x.fx.sparks(at, rgb(1.2, 3.4, 5), 8, 3, 0.22, -1);
      this.x.props.push(b, new THREE.Vector3(0, 2.5 + 2 * c.power, 0), 0.4);
    }
  }

  /** Unlimited Void — a domain of infinite information: the valley goes dark and everything hangs still. */
  private unlimitedVoid(): void {
    const centre = this.x.playerPos().clone();
    const R = 34, dur = 5;
    const group = new THREE.Group();
    group.position.copy(centre);
    const domeMat = new THREE.MeshBasicMaterial({ color: 0x000000, side: THREE.BackSide, transparent: true, opacity: 0, depthWrite: false, fog: false });
    const dome = new THREE.Mesh(new THREE.SphereGeometry(R, 48, 32), domeMat);
    dome.renderOrder = -5;
    const n = 1800;
    const starPos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const d = randomInSphere(v3(), 1).normalize().multiplyScalar(R * (i < n * 0.7 ? 0.95 : 0.2 + Math.random() * 0.7));
      starPos.set([d.x, d.y, d.z], i * 3);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({ size: 0.28, color: rgb(2, 2.6, 4), transparent: true, opacity: 0, blending: ADD, depthWrite: false, fog: false });
    const stars = new THREE.Points(starGeo, starMat);
    const ringA = new THREE.Mesh(new THREE.RingGeometry(9, 30, 96), glowMat(rgb(0.5, 0.8, 2.2), 0, THREE.DoubleSide));
    ringA.rotation.x = -Math.PI / 2 + 0.3;
    ringA.position.y = 14;
    const ringB = new THREE.Mesh(new THREE.RingGeometry(4, 6.5, 64), glowMat(rgb(2.4, 2.8, 4.4), 0, THREE.DoubleSide));
    ringB.rotation.x = -Math.PI / 2 + 0.3;
    ringB.position.y = 14;
    group.add(dome, stars, ringA, ringB);
    this.x.scene.add(group);
    this.x.fx.punch(0.6, 1.4, 0.6, 0.3, 0xffffff);
    this.x.fx.bulletTime(dur * 0.8, 0.35);
    this.x.fx.shake(0.4);
    this.x.sfx.boom(0.8);
    this.x.sfx.shimmer(220, 0.15, 3);
    this.x.sfx.shimmer(1100, 0.08, 3);
    let t = 0, tick = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const open = Math.min(1, t / 0.6) * Math.min(1, (dur - t) / 0.6);
        domeMat.opacity = 0.93 * open;
        starMat.opacity = open;
        (ringA.material as THREE.MeshBasicMaterial).opacity = 0.22 * open;
        (ringB.material as THREE.MeshBasicMaterial).opacity = 0.5 * open;
        group.scale.setScalar(0.2 + 0.8 * Math.min(1, t / 0.6));
        stars.rotation.y += dt * 0.05;
        ringA.rotation.z += dt * 0.25;
        ringB.rotation.z -= dt * 0.6;
        tick += dt;
        if (tick > 0.25) {
          tick = 0;
          let k = 0;
          for (const b of this.x.props.bodiesNear(centre, R)) {
            if (!b.body.isDynamic() || k++ > 60) continue;
            if (b.kind === 'prop') { this.x.props.push(b, new THREE.Vector3(0, 0.9, 0), 0.2); continue; }
            const v = b.body.linvel();
            b.body.setLinvel({ x: v.x * 0.2, y: v.y * 0.2 + 0.9, z: v.z * 0.2 }, true);
          }
        }
        if (t < dur) return true;
        dispose(group);
        this.x.fx.punch(0.3, 0.8, 0.4, 0.1, 0xcfe0ff);
        return false;
      },
    });
  }

  /** 200% Hollow Purple's bigger brother: Red and Blue meet high above the target and fall as one. */
  private nuke(c: CastRequest): void {
    const p = 0.8 + 0.6 * c.power;
    const target = c.target.clone();
    target.y = heightAt(target.x, target.z);
    const above = target.clone().add(new THREE.Vector3(0, 34, 0));
    const red = this.orb(0.9 * p, rgb(9, 1.4, 1.2), rgb(4, 0.3, 0.3));
    const blue = this.orb(0.9 * p, rgb(1, 2.6, 9), rgb(0.2, 0.8, 4));
    this.x.scene.add(red, blue);
    const side = c.camRight.clone().multiplyScalar(14);
    this.x.fx.sigil(target.clone().setY(target.y + 0.2), rgb(3.2, 0.9, 5), 4, 14 * p, 1.6);
    this.x.sfx.zenithCharge();
    let t = 0;
    let sphere: THREE.Mesh | null = null;
    const light = this.x.fx.attachLight(0xc05cff, 600, 80);
    this.x.run({
      update: (dt) => {
        t += dt;
        if (t < 0.8) {
          const k = t / 0.8;
          red.position.copy(above).addScaledVector(side, 1 - k * k);
          blue.position.copy(above).addScaledVector(side, -(1 - k * k));
          light.set(above);
          for (const o of [red, blue]) this.x.fx.glow.spawn({ pos: o.position.clone(), vel: randomInSphere(v3(), 2), life: 0.4, size: 1.2 * p, sizeEnd: 0, colour: o === red ? rgb(5, 0.6, 0.5) : rgb(0.6, 1.6, 6), drag: 1.5 });
          return true;
        }
        if (!sphere) {
          dispose(red);
          dispose(blue);
          sphere = this.orb(2.6 * p, rgb(4.5, 2.2, 7), rgb(2.4, 0.4, 4.2), 0.6);
          sphere.position.copy(above);
          this.x.scene.add(sphere);
          this.x.fx.punch(0.6, 1.4, 0.3, 0.2, 0xd070ff);
          this.x.sfx.boom(1.0, above);
        }
        const k = Math.min(1, (t - 0.8) / 0.55);
        sphere.position.lerpVectors(above, target, k * k);
        light.set(sphere.position);
        for (let i = 0; i < 10; i++) this.x.fx.glow.spawn({ pos: randomInSphere(v3(), 2.6 * p).add(sphere.position), vel: new THREE.Vector3(0, 8, 0).add(randomInSphere(v3(), 3)), life: 0.5, size: 1.4 * p, sizeEnd: 0, colour: rgb(3.6, 1.2, 5.5), drag: 1.2 });
        if (k < 1) return true;
        light.release();
        dispose(sphere);
        const R = 12 * p;
        this.x.impact(target, R);
        this.x.fx.light(target.clone().add(new THREE.Vector3(0, 4, 0)), 0xd060ff, 1800 * p, 1.2, 90);
        this.x.fx.ring(target.clone().setY(target.y + 1), UP, rgb(3.6, 1, 5.6), 1, R * 4.5, 0.9, 0.3);
        this.x.fx.ring(target.clone().setY(target.y + 4), UP, rgb(5, 1.6, 5), 1, R * 3, 0.7, 0.2);
        this.x.fx.sparks(target, rgb(3.6, 1.2, 5.5), 160, 26, 0.5, 6);
        this.x.fx.fogBurst(0.012, 0xb050ff, 0.55);
        this.x.fx.punch(1.2, 2.2, 0.5, 0.5, 0xe090ff);
        this.blast(target, R, 1.6, { carve: 2, hole: R * 0.5 });
        // A dome of light swelling out from the impact.
        const dome = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 20), glowMat(rgb(2.6, 0.8, 4.2), 0.5));
        dome.position.copy(target);
        this.x.scene.add(dome);
        let dt2 = 0;
        this.x.run({
          update: (d) => {
            dt2 += d;
            const s = dt2 / 0.7;
            dome.scale.setScalar(1 + s * R * 1.6);
            dome.material.opacity = 0.5 * Math.max(0, 1 - s);
            if (s < 1) return true;
            dispose(dome);
            return false;
          },
        });
        return false;
      },
    });
  }

  // ---- Yuji ------------------------------------------------------------------------------------

  /** Black Flash — space itself buckles in a black-and-crimson spark where the blow lands. */
  private blackFlash(c: CastRequest, at?: THREE.Vector3, scale = 1): void {
    const p = (0.75 + c.power * 0.75) * scale;
    const toT = c.target.distanceTo(c.eye);
    const point = at ? at.clone() : toT < 16 ? c.target.clone() : c.eye.clone().addScaledVector(c.aim, 9);
    point.y = Math.max(point.y, heightAt(point.x, point.z) + 0.6);
    this.x.fx.freeze(0.12 * Math.min(1.4, scale));
    this.x.fx.punch(0.8, 2.0, 0.25, 0.28, 0xff1030);
    this.x.fx.shake(0.8 * p);
    this.x.fx.light(point, 0xff1a30, 720 * p, 0.3, 26);
    this.x.fx.ring(point, c.eye.clone().sub(point).normalize(), rgb(5, 0.3, 0.5), 0.3, 6 * p, 0.3, 0.35);
    this.x.fx.sparks(point, rgb(5, 0.5, 0.6), 70, 18, 0.4, 5);
    for (let i = 0; i < 26; i++) {
      this.x.fx.smoke.spawn({ pos: point.clone().add(randomInSphere(v3(), 0.6)), vel: randomInSphere(v3(), 7), life: 0.5 + Math.random() * 0.3, size: 0.8, sizeEnd: 2.2, colour: rgb(0.03, 0, 0.02), alpha: 0.85, drag: 3 });
    }
    this.x.sfx.boom(1.1 * p, point);
    this.x.sfx.lightning(point);
    const container = new THREE.Group();
    this.x.scene.add(container);
    const rebuild = (): void => {
      for (const ch of [...container.children]) dispose(ch);
      for (let i = 0; i < 7; i++) {
        const end = point.clone().add(randomInSphere(v3(), 1).normalize().multiplyScalar((2.5 + Math.random() * 3.5) * p));
        container.add(this.crackle(point, end, 0.7 * p, 0.05 * p, rgb(0.02, 0, 0.02), rgb(4.5, 0.25, 0.5)));
      }
    };
    rebuild();
    let t = 0, next = 0.04;
    this.x.run({
      update: (dt) => {
        t += dt;
        if (t > next && t < 0.24) { next += 0.04; rebuild(); }
        if (t < 0.3) return true;
        dispose(container);
        return false;
      },
    });
    this.blast(point, 5.5 * p, 1.6 * p, { lift: 0.5, shatter: 0.85, hole: 2.4 * p });
  }

  /** Black Flash Barrage — four Black Flashes in a row, each on the next thing in front of you. */
  private barrage(c: CastRequest): void {
    const from = this.x.playerPos();
    const fwd = c.aim.clone().setY(0).normalize();
    const targets: THREE.Vector3[] = [];
    const near = this.x.props.bodiesNear(from, 22)
      .filter((b) => b.kind === 'prop' && this.x.props.isLive(b))
      .map((b) => this.x.props.centreOf(b))
      .filter((q) => q.clone().sub(from).setY(0).normalize().dot(fwd) > 0.35)
      .sort((a, b) => a.distanceTo(from) - b.distanceTo(from));
    for (const q of near) if (targets.length < 4 && targets.every((t) => t.distanceTo(q) > 2.5)) targets.push(q);
    const side = new THREE.Vector3(-fwd.z, 0, fwd.x);
    for (let i = targets.length; i < 4; i++) {
      const q = from.clone().addScaledVector(fwd, 5 + i * 3.2).addScaledVector(side, (i % 2 ? 1 : -1) * 1.6);
      q.y = heightAt(q.x, q.z) + 1.2;
      targets.push(q);
    }
    this.repeat(4, 0.17, (i) => this.blackFlash(c, targets[i]!, i === 3 ? 1.35 : 0.85));
  }

  /** Piercing Blood — blood compressed between the palms, fired as a line that goes through everything. */
  private piercingBlood(c: CastRequest): void {
    const start = c.origin.clone();
    const dir = c.aim.clone().normalize();
    const orb = this.orb(0.32, rgb(6, 0.4, 0.5), rgb(3, 0.1, 0.15), 0.6);
    orb.position.copy(start);
    this.x.scene.add(orb);
    this.x.sfx.shimmer(1200, 0.08, 0.25);
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        orb.scale.setScalar(Math.max(0.2, 1 - t / 0.22));
        if (t < 0.22) return true;
        dispose(orb);
        this.fireBlood(start, dir);
        return false;
      },
    });
  }

  private fireBlood(start: THREE.Vector3, dir: THREE.Vector3): void {
    let len = 2;
    while (len < 110) {
      const q = start.clone().addScaledVector(dir, len);
      if (q.y < heightAt(q.x, q.z)) break;
      len += 1;
    }
    const end = start.clone().addScaledVector(dir, len);
    const mid = start.clone().lerp(end, 0.5);
    const beam = new THREE.Group();
    const core = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, len, 8, 1, true), new THREE.MeshBasicMaterial({ color: rgb(6, 0.5, 0.6), fog: false }));
    const glow = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, len, 10, 1, true), glowMat(rgb(3, 0.1, 0.15), 0.55));
    beam.add(core, glow);
    beam.position.copy(mid);
    beam.quaternion.setFromUnitVectors(UP, dir);
    this.x.scene.add(beam);
    this.x.sfx.whoosh(0.25, 4000, 1500, 0.9, 2);
    this.x.sfx.boom(0.6, end);
    this.x.fx.shake(0.45);
    this.x.fx.freeze(0.06);
    this.x.fx.punch(0.4, 1.2, 0.15, 0.18, 0xff2030);
    // Everything along the line is pierced.
    const hitProps = new Set<unknown>();
    let carves = 0;
    for (let s = 1; s < len; s += 2) {
      const q = start.clone().addScaledVector(dir, s);
      for (const b of this.x.props.bodiesNear(q, 1.5)) {
        if (hitProps.has(b) || b.kind === 'chunk' || !this.x.props.isLive(b)) continue;
        hitProps.add(b);
        const dv = dir.clone().multiplyScalar(18).add(randomInSphere(v3(), 3));
        if (b.kind === 'prop') this.x.props.shatter(b.ref as Prop, dv, 6, 6);
        else this.x.props.push(b, dv, 2);
        this.x.fx.sparks(q, rgb(5, 0.3, 0.4), 14, 8, 0.25, 6);
      }
      if (carves < 4 && this.x.chunks.near(q, 1.5).some((ch) => ch.alive)) {
        carves++;
        this.x.breakChunks(q, 2.2, new THREE.Vector3(0.8, 0.8, 0.8), 8, 1);
        this.x.fx.sparks(q, rgb(5, 0.3, 0.4), 30, 10, 0.3, 6);
      }
      if (s % 6 === 1) this.x.fx.glow.spawn({ pos: q, vel: randomInSphere(v3(), 1.5), life: 0.4, size: 0.5, sizeEnd: 0, colour: rgb(5, 0.3, 0.4), drag: 2 });
    }
    this.x.fx.light(end, 0xff2030, 380, 0.4, 20);
    this.x.fx.ring(end, dir.clone().negate(), rgb(5, 0.3, 0.4), 0.2, 3.5, 0.3, 0.3);
    this.x.fx.sparks(end, rgb(5, 0.4, 0.5), 50, 14, 0.35, 6);
    this.x.fx.scorch(end, 1.2);
    this.blast(end, 3, 0.8, { carve: 1 });
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const k = t / 0.45;
        const w = 1 + Math.sin(t * 60) * 0.15;
        beam.scale.set(w * (1 - k * 0.6), 1, w * (1 - k * 0.6));
        glow.material.opacity = 0.55 * (1 - k);
        if (k < 1) return true;
        dispose(beam);
        return false;
      },
    });
  }

  // ---- Sukuna ----------------------------------------------------------------------------------

  /** A crescent slash that flies down its plane, cutting what it passes cleanly in two. */
  private flyingSlash(origin: THREE.Vector3, eye: THREE.Vector3, fwd: THREE.Vector3, swipe: THREE.Vector3, colour: THREE.Color, range: number, p: number): void {
    const normal = new THREE.Vector3().crossVectors(fwd, swipe).normalize();
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, eye);
    const mat = this.x.slashMaterial();
    mat.uniforms['uColour']!.value = colour;
    const mesh = new THREE.Mesh(this.x.arc, mat);
    mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(fwd, swipe, normal)).premultiply(new THREE.Quaternion().setFromAxisAngle(swipe, 0.65));
    mesh.position.copy(plane.projectPoint(origin, v3()));
    mesh.renderOrder = 12;
    this.x.scene.add(mesh);
    const hit = new Set<Prop>();
    const done = new Set<number>();
    const speed = 72;
    let travelled = 0, t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const step = speed * dt;
        travelled += step;
        mesh.position.addScaledVector(fwd, step);
        const grow = Math.min(4, (1 + travelled / 9) * 1.3);
        mesh.scale.setScalar(grow * p);
        mat.uniforms['uAlpha']!.value = Math.min(1, t * 20) * (1 - Math.max(0, (travelled - range * 0.75) / (range * 0.25)));
        const reach = 3.3 * grow * p;
        const edge = mesh.position.clone().addScaledVector(fwd, reach * 0.75);
        let cuts = 0;
        for (const ch of this.x.chunks.near(edge, reach * 1.4 + 4)) {
          if (!ch.alive || done.has(ch.id) || cuts >= 1) continue;
          const pc = this.x.chunks.centre(ch);
          if (Math.abs(plane.distanceToPoint(pc)) > ch.radius) continue;
          const rel = pc.clone().sub(mesh.position);
          if (Math.abs(rel.dot(swipe)) > reach * 1.5 + ch.radius || rel.dot(fwd) < -ch.radius || rel.dot(fwd) > reach + ch.radius) continue;
          done.add(ch.id);
          const pieces = this.x.chunks.cut(ch, plane, swipe.clone().multiplyScalar(1.2 * p).add(new THREE.Vector3(0, 0.25, 0)), 0.6 * p, swipe);
          if (!pieces) continue;
          cuts++;
          for (const n of pieces) done.add(n.id);
          this.x.fx.freeze(ch.extent > 3.5 ? 0.06 : 0.03);
          this.x.fx.shake(ch.extent > 3.5 ? 0.35 : 0.12);
        }
        for (const b of this.x.props.bodiesNear(edge, reach)) {
          if (b.kind !== 'prop' || !this.x.props.isLive(b)) continue;
          const prop = b.ref as Prop;
          const pc = this.x.props.centreOf(b);
          if (hit.has(prop) || Math.abs(plane.distanceToPoint(pc)) > 1.1 * grow) continue;
          hit.add(prop);
          this.x.props.slice(prop, plane, swipe.clone().multiplyScalar(5 * p).add(new THREE.Vector3(0, 2, 0)), 4 * p);
          this.x.fx.sparks(pc, colour, 18, 9, 0.3);
        }
        if (travelled < range) return true;
        this.x.scene.remove(mesh);
        mat.dispose();
        return false;
      },
    });
  }

  /** Dismantle — three spatial slashes fanned out in front of you. */
  private dismantle(c: CastRequest): void {
    const p = 0.9 + c.power * 0.4;
    const fwd = c.cut.ray.clone();
    this.x.fx.punch(0.3, 0.7, 0.06, 0.12, 0xe6f0ff);
    this.x.fx.shake(0.3);
    this.repeat(3, 0.07, (i) => {
      const swipe = c.cut.along.clone().applyAxisAngle(fwd, (i - 1) * 0.5);
      this.flyingSlash(c.origin, c.eye, fwd, swipe, rgb(2.6, 2.9, 3.6), 60, p);
      this.x.sfx.whoosh(0.35, 3200, 600, 0.75, 1.4);
    });
  }

  /** Cleave (Hachi) — whatever is under the crosshair is carved apart in one stroke. */
  private sukunaCleave(c: CastRequest): void {
    const p = 0.9 + c.power * 0.4;
    const centre = c.target.distanceTo(c.eye) < 32 ? c.target.clone() : c.eye.clone().addScaledVector(c.aim, 12);
    const dv = (): THREE.Vector3 => randomInSphere(v3(), 2.5).add(new THREE.Vector3(0, 1.5, 0));
    this.x.sfx.shimmer(1500, 0.08, 0.3);
    const cuts = 4;
    let landed = false;
    this.repeat(cuts, 0.065, (i) => {
      const a = (i / cuts) * Math.PI + Math.random() * 0.4;
      const normal = c.camRight.clone().multiplyScalar(Math.cos(a)).addScaledVector(c.camUp, Math.sin(a)).normalize();
      const along = new THREE.Vector3().crossVectors(normal, c.aim).normalize();
      // The biggest thing still standing near the target takes this cut.
      let best: { ch?: ReturnType<Chunks['near']>[number]; prop?: Prop; at: THREE.Vector3; size: number } | null = null;
      for (const ch of this.x.chunks.near(centre, 5)) {
        if (!ch.alive || (best && best.size >= ch.extent)) continue;
        best = { ch, at: this.x.chunks.centre(ch), size: ch.extent };
      }
      for (const b of this.x.props.bodiesNear(centre, 5)) {
        if (b.kind !== 'prop' || !this.x.props.isLive(b)) continue;
        if (!best || best.size < 2.5) { best = { prop: b.ref as Prop, at: this.x.props.centreOf(b), size: 2.5 }; break; }
      }
      const at = best ? best.at : centre;
      const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, at);
      if (best?.ch) { if (this.x.chunks.cut(best.ch, plane, dv(), 0.5 * p, along)) landed = true; }
      else if (best?.prop) { this.x.props.slice(best.prop, plane, dv(), 3 * p); landed = true; }
      this.streak(at, along, c.eye, 6 * p, 0.09, rgb(5, 1.2, 1.4), 0.22);
      this.x.fx.sparks(at, rgb(5, 0.8, 1), 24, 10, 0.3, 5);
      this.x.fx.freeze(0.035);
      this.x.fx.shake(0.18);
      this.x.sfx.whoosh(0.16, 3600, 900, 0.7, 1.6);
      // Nothing to cut: it scores the ground instead.
      if (i === cuts - 1 && !landed) {
        const g = centre.clone().setY(heightAt(centre.x, centre.z));
        const s = new THREE.Vector3(c.aim.z, 0, -c.aim.x).normalize().multiplyScalar(3);
        const f = new THREE.Vector3(c.aim.x, 0, c.aim.z).normalize().multiplyScalar(3);
        this.x.slash(g.x - s.x - f.x, g.z - s.z - f.z, g.x + s.x + f.x, g.z + s.z + f.z, 0.5, 0.8);
        this.x.slash(g.x + s.x - f.x, g.z + s.z - f.z, g.x - s.x + f.x, g.z - s.z + f.z, 0.5, 0.8);
      }
    });
  }

  /** Malevolent Shrine — a storm of Cleave and Dismantle slashes across everything around you. */
  private shrine(c: CastRequest): void {
    const centre = this.x.playerPos().clone();
    const feet = this.feet();
    const R = 30, dur = 3.4;
    this.x.fx.sigil(feet, rgb(5, 0.4, 0.3), 2, R * 0.9, dur);
    this.x.fx.sigil(feet.clone().setY(feet.y + 0.05), rgb(3, 0.2, 0.2), 1, R * 0.45, dur);
    this.x.fx.ring(feet, UP, rgb(5, 0.5, 0.4), 1, R * 1.2, 0.8, 0.2);
    this.x.fx.fogBurst(0.009, 0xff2a2a, 0.5);
    this.x.fx.punch(0.7, 1.4, 0.3, 0.3, 0xff3030);
    this.x.fx.shake(0.6);
    this.x.sfx.boom(1.2);
    this.x.sfx.whoosh(dur, 90, 60, 0.6, 0.5);
    let t = 0, tick = 0, n = 0, groundCuts = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        tick += dt;
        if (tick < 0.06) return t < dur;
        tick = 0;
        n++;
        const normal = randomInSphere(v3(), 1).normalize();
        let at: THREE.Vector3;
        const bodies = this.x.props.bodiesNear(centre, R).filter((b) => this.x.props.isLive(b));
        const pick = bodies.length && Math.random() < 0.7 ? bodies[Math.floor(Math.random() * bodies.length)]! : null;
        if (pick && this.x.props.centreOf(pick).distanceTo(centre) > 3.5) {
          at = this.x.props.centreOf(pick);
          const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, at);
          const dv = randomInSphere(v3(), 3).add(new THREE.Vector3(0, 1.5, 0));
          if (pick.kind === 'prop') this.x.props.slice(pick.ref as Prop, plane, dv, 2.5);
          else { const ch = this.x.chunks.chunkOf(pick); if (ch && ch.alive) this.x.chunks.cut(ch, plane, dv, 0.5); }
        } else {
          const a = Math.random() * Math.PI * 2, r = 5 + Math.random() * (R - 5);
          at = new THREE.Vector3(centre.x + Math.cos(a) * r, 0, centre.z + Math.sin(a) * r);
          at.y = heightAt(at.x, at.z) + 0.5 + Math.random() * 4;
          // Buildings caught in the storm get cut too.
          const ch = this.x.chunks.near(at, 6).find((k) => k.alive);
          if (ch) this.x.chunks.cut(ch, new THREE.Plane().setFromNormalAndCoplanarPoint(normal, this.x.chunks.centre(ch)), randomInSphere(v3(), 2), 0.5);
          if (groundCuts < 8 && Math.random() < 0.35) {
            groundCuts++;
            const d = new THREE.Vector3(Math.random() - 0.5, 0, Math.random() - 0.5).normalize().multiplyScalar(3);
            this.x.slash(at.x - d.x, at.z - d.z, at.x + d.x, at.z + d.z, 0.35, 0.5);
          }
        }
        const along = new THREE.Vector3().crossVectors(normal, UP).normalize();
        if (along.lengthSq() < 0.5) along.set(1, 0, 0);
        this.streak(at, along, c.eye, 5 + Math.random() * 4, 0.08, n % 2 ? rgb(5, 1.6, 1.6) : rgb(3.4, 3.4, 3.8), 0.2);
        this.x.fx.sparks(at, rgb(5, 0.8, 0.8), 10, 8, 0.25, 6);
        if (n % 2) this.x.sfx.whoosh(0.12, 3000 + Math.random() * 1500, 800, 0.35, 1.6);
        if (n % 5 === 0) this.x.fx.shake(0.15);
        return t < dur;
      },
    });
  }

  /** Divine Flame: Fuga — a drawn arrow of cursed fire that erupts into a pillar of flame. */
  private fuga(c: CastRequest): void {
    const p = 0.8 + 0.6 * c.power;
    const start = c.origin.clone();
    const stopLoop = this.x.sfx.fireLoop();
    const light = this.x.fx.attachLight(0xff9a3a, 160, 16);
    light.set(start);
    this.x.sfx.shimmer(330, 0.1, 0.4);
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        // Drawing the bow: flame spirals in to the hand.
        for (let i = 0; i < 6; i++) {
          const a = t * 14 + i * (Math.PI / 3);
          const q = start.clone().addScaledVector(c.camRight, Math.cos(a) * (1.1 - t * 2)).addScaledVector(c.camUp, Math.sin(a) * (1.1 - t * 2));
          this.x.fx.glow.spawn({ pos: q, vel: start.clone().sub(q).multiplyScalar(2), life: 0.25, size: 0.5 * p, sizeEnd: 0, colour: i % 2 ? rgb(5, 2.4, 0.5) : rgb(4, 1, 0.1), drag: 1 });
        }
        if (t < 0.35) return true;
        light.release();
        const dir = c.target.clone().sub(start).normalize();
        const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.2 * p, 2.2 * p, 12), new THREE.MeshBasicMaterial({ color: rgb(6, 3.2, 0.8), fog: false }));
        arrow.add(new THREE.Mesh(new THREE.ConeGeometry(0.5 * p, 3.2 * p, 12), glowMat(rgb(4, 1.2, 0.1), 0.45)));
        this.x.sfx.whoosh(0.5, 400, 2200, 0.9, 0.8);
        this.x.fx.punch(0.3, 0.6, 0.1, 0.12, 0xffa040);
        this.fly({
          pos: start.clone().addScaledVector(dir, 0.8),
          vel: dir.multiplyScalar(60),
          gravity: 1.5,
          maxLife: 2,
          mesh: arrow,
          light: this.x.fx.attachLight(0xff8a2a, 200, 22),
          trail: (pos, vel) => {
            for (let i = 0; i < 8; i++) this.x.fx.glow.spawn({ pos: randomInSphere(v3(), 0.3 * p).add(pos), vel: vel.clone().multiplyScalar(-0.06).add(randomInSphere(v3(), 1.5)), life: 0.35 + Math.random() * 0.25, size: 0.9 * p, sizeEnd: 0.1, colour: Math.random() < 0.5 ? rgb(5, 2.4, 0.6) : rgb(4, 0.8, 0.1), colourEnd: rgb(0.5, 0.08, 0.02), gravity: -2, drag: 2 });
          },
          hit: (at) => { stopLoop(); this.inferno(at, p); },
        });
        return false;
      },
    });
  }

  private inferno(at: THREE.Vector3, p: number): void {
    const floor = at.clone().setY(heightAt(at.x, at.z));
    this.x.explode(at, 8.5 * p, 1.5 * p);
    this.x.crater(at.x, at.z, 4.5 * p, 1.4 * p);
    this.x.fx.light(floor.clone().add(new THREE.Vector3(0, 6, 0)), 0xff8a2a, 1000 * p, 2.2, 70);
    this.x.fx.fogBurst(0.008, 0xff8a3a, 0.5);
    this.x.fx.shake(1.1);
    this.x.fx.punch(0.9, 1.5, 0.3, 0.35, 0xffa040);
    this.x.sfx.boom(1.8 * p, at);
    this.repeat(8, 0.05, (k) => {
      const a = (k / 8) * Math.PI * 2;
      const q = floor.clone().add(new THREE.Vector3(Math.cos(a) * 7 * p, 1, Math.sin(a) * 7 * p));
      this.x.fx.fireBurst(q, 2.4 * p);
      this.x.fx.scorch(q, 1.6 * p);
    });
    this.blast(at, 11 * p, 1.2 * p, { lift: 0.8, carve: 2 });
    let t = 0;
    this.x.run({
      update: (dt) => {
        t += dt;
        const k = 1 - t / 2.8;
        for (let i = 0; i < 22 * k; i++) {
          const a = Math.random() * Math.PI * 2, r = Math.random() * 2.6 * p;
          this.x.fx.glow.spawn({ pos: floor.clone().add(new THREE.Vector3(Math.cos(a) * r, Math.random() * 2, Math.sin(a) * r)), vel: new THREE.Vector3((Math.random() - 0.5) * 2, 14 + Math.random() * 10, (Math.random() - 0.5) * 2), life: 0.8 + Math.random() * 0.5, size: 1.8 * p, sizeEnd: 0.3, colour: Math.random() < 0.5 ? rgb(5, 2.4, 0.5) : rgb(4.2, 1, 0.12), colourEnd: rgb(0.6, 0.1, 0.02), gravity: -2, drag: 0.6 });
        }
        if (Math.random() < 0.6) this.x.fx.smoke.spawn({ pos: floor.clone().add(new THREE.Vector3(0, 10 + Math.random() * 8, 0)), vel: new THREE.Vector3((Math.random() - 0.5) * 3, 4, (Math.random() - 0.5) * 3), life: 2.4, size: 4, sizeEnd: 9, colour: rgb(0.12, 0.1, 0.09), alpha: 0.4, gravity: -0.4, drag: 0.8 });
        return t < 2.8;
      },
    });
  }

  // ---- others ----------------------------------------------------------------------------------

  /** Reverse Cursed Technique — green energy turned back on itself: the valley is made whole. */
  private rct(): void {
    const feet = this.feet();
    this.x.fx.punch(0.2, 0.4, 0.25, 0.05, 0x9dffb4);
    this.x.fx.light(feet.clone().add(new THREE.Vector3(0, 2, 0)), 0x7dff9a, 380, 1.4, 24);
    this.x.sfx.chime(1.5);
    this.x.sfx.shimmer(523, 0.12, 1.2);
    this.repeat(3, 0.3, (i) => this.x.fx.ring(feet.clone().setY(feet.y + 0.2 + i * 0.6), UP, rgb(1.2, 4.5, 1.8), 0.4, 6 + i * 6, 0.8, 0.2));
    let t = 0, restored = false;
    this.x.run({
      update: (dt) => {
        t += dt;
        const at = this.x.playerPos();
        for (let i = 0; i < 12; i++) {
          const a = Math.random() * Math.PI * 2, r = 0.5 + Math.random() * 1.1;
          this.x.fx.glow.spawn({ pos: new THREE.Vector3(at.x + Math.cos(a) * r, heightAt(at.x, at.z) + Math.random() * 0.4, at.z + Math.sin(a) * r), vel: new THREE.Vector3(0, 2.5 + Math.random() * 2.5, 0), life: 0.8, size: 0.25, sizeEnd: 0, colour: Math.random() < 0.6 ? rgb(1.2, 4.5, 1.8) : rgb(3, 4, 3), drag: 0.5 });
        }
        if (!restored && t > 0.45) { restored = true; this.x.restore(); }
        return t < 1.6;
      },
    });
  }

  /** Black Hole Rift — the web Black Hole, torn open with a pink-violet rift around it. */
  private rift(c: CastRequest): void {
    this.x.base({ ...c, spell: 'blackhole' });
    const fwd = c.aim.clone().setY(Math.max(-0.1, c.aim.y * 0.4)).normalize();
    const at = c.eye.clone().addScaledVector(fwd, 9.5);
    at.y = Math.max(at.y, heightAt(at.x, at.z) + 2.6);
    this.x.fx.punch(0.6, 1.4, 0.2, 0.25, 0xff7ac8);
    this.repeat(3, 0.1, (i) => this.x.fx.ring(at, fwd.clone().negate(), rgb(4, 1, 3.4), 0.5, 8 + i * 4, 0.6, 0.25));
    this.x.fx.sparks(at, rgb(4, 1, 3.4), 90, 16, 0.4, 0);
  }
}
