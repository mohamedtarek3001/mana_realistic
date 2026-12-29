import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RAPIER, type Physics } from './physics.ts';
import type { Input } from './input.ts';
import { clamp, damp, Spring } from './util.ts';
import { heightAt } from './world/terrain.ts';
import { buildStylizedStaff } from './fp-staff.ts';
import type { SpellKind } from './hand/gestures.ts';
import { TECHNIQUE_KINDS, TECHNIQUES } from './techniques.ts';

const SPAWN_X = 0, SPAWN_Z = 36;

/**
 * The wizard: the Movement Lab hero rig with a pointed hat and a curved staff,
 * a Rapier kinematic capsule, full jump/cast/levitation animations, and a camera
 * that springs between third and first person.
 */

const HALF_HEIGHT = 0.55;
const RADIUS = 0.33;
const WALK = 4.8;
const RUN = 8.8;
const JUMP = 9.4;
const AIR_JUMP = 8.2;
const GRAVITY = 26;
const HEIGHT = 1.8;
/** Grace after walking off a ledge where a jump still counts as grounded. */
const COYOTE = 0.12;
/** A jump pressed this long before landing fires on touchdown. */
const JUMP_BUFFER = 0.14;
/** Releasing Space while rising keeps this much upward speed (short hop). */
const JUMP_CUT = 0.5;
const DASH_SPEED = 21;
const DASH_TIME = 0.2;
const DASH_COOLDOWN = 0.75;
const DOUBLE_TAP = 0.25;
const DASH_KEYS = ['AltLeft', 'AltRight'];
/** Free flight (Tab, or double-pinch the movement hand). */
const FLY = 10;
const FLY_FAST = 22;
const FLY_CLIMB = 8;
const FLY_BOOST = 16;
/** Highest you can fly above the ground. */
const FLY_CEILING = 90;

const UPPER = /spine00[23]|neck|head|shoulder|upper_arm|forearm|hand|f_|thumb/i;

type Loco = 'idle' | 'walk' | 'jog' | 'sprint' | 'air';
export type CastAnim = SpellKind;

const SPELL_HEX = {
  cleave: 0x6ce0ff,
  fireball: 0xff7b2e,
  push: 0xc295ff,
  meteor: 0xffb838,
  zenith: 0xffe44d,
  bolt: 0x8be4ff,
  blackhole: 0xc26eff,
  ...Object.fromEntries(TECHNIQUE_KINDS.map((k) => [k, new THREE.Color(TECHNIQUES[k].colour).getHex()])),
} as Record<SpellKind, number>;

interface LocoPair { lower: THREE.AnimationAction; upper: THREE.AnimationAction; weight: number }

export class Player {
  readonly root = new THREE.Group();
  readonly position = new THREE.Vector3(SPAWN_X, heightAt(SPAWN_X, SPAWN_Z) + 1.2, SPAWN_Z);
  readonly velocity = new THREE.Vector3();
  yaw = 0;
  /** Movement from the hand (strafe right, forward), each -1..1; lift is the climb rate while flying. */
  handMove = { strafe: 0, forward: 0, lift: 0 };
  /** View turn rates from the hand, rad/s (yaw left, pitch up). */
  handLook = { yaw: 0, pitch: 0 };
  /** Mouse look multiplier (settings menu). */
  lookSensitivity = 1;
  pitch = -0.08;
  grounded = false;
  /** 0 = third person, 1 = first person. */
  readonly view = new Spring(0, 120, 20);
  firstPerson = false;
  /** Planetary gravity multiplier (1.0 Earth Meadow, 0.68 Mars, 0.56 Aetheria). */
  gravityScale = 1.0;
  /** Called when the player bumps into blocking props so resting barrels/fences give way cleanly. */
  onBump: ((pos: THREE.Vector3, dir: THREE.Vector3) => void) | null = null;
  private stuckTime = 0;

  private model!: THREE.Object3D;
  private mixer!: THREE.AnimationMixer;
  private loco = new Map<Loco, LocoPair>();
  private castAction: THREE.AnimationAction | null = null;
  private castActions = new Map<CastAnim, THREE.AnimationAction>();
  private chargeAction: THREE.AnimationAction | null = null;
  private landAction: THREE.AnimationAction | null = null;
  private castWeight = 0;
  private chargeWeight = 0;
  private castUntil = 0;
  private time = 0;
  private facing = Math.PI;
  private staffTip = new THREE.Object3D();
  private crystal!: THREE.Mesh;
  private crystalMat!: THREE.MeshStandardMaterial;
  private staffHalo!: THREE.Mesh;
  private staffHaloMat!: THREE.MeshBasicMaterial;
  private staffGlowCol = new THREE.Color(0x6ce0ff);
  private levitateRing!: THREE.Mesh;
  private levitateRingMat!: THREE.MeshBasicMaterial;
  private body!: RAPIER.RigidBody;
  collider!: RAPIER.Collider;
  private controller!: RAPIER.KinematicCharacterController;
  private camDist = new Spring(4.2, 140, 22);
  private bob = 0;
  private lastCameraSubject = this.position.clone();
  private travelLens = 0;
  private strafeRoll = 0;
  private reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  landKick = 0;
  /** True while rising/hovering to charge Zenith. */
  levitating = false;
  /** Free flight: no gravity, move where you look, land by touching down. */
  flying = false;
  onFlight: ((flying: boolean, pos: THREE.Vector3) => void) | null = null;
  private flyStart = 0;
  /** Zenith charged in flight keeps at least this height. */
  private levitateFloor = -Infinity;
  private levitateHeight = 0;
  private featherFallUntil = 0;
  private chargingZenith = false;
  private headBone: THREE.Object3D | null = null;
  private wasGrounded = true;
  /** Movement events for dust, sound, and camera punch. */
  onDash: ((pos: THREE.Vector3, dir: THREE.Vector3) => void) | null = null;
  onJump: ((pos: THREE.Vector3, airJump: boolean) => void) | null = null;
  onLand: ((pos: THREE.Vector3, impact: number) => void) | null = null;
  /** 1 at dash start, eases to 0 (camera FOV/pull-back). */
  dashKick = 0;
  private sinceGrounded = 0;
  private jumpBufferedAt = -1;
  private jumpHeld = false;
  private airJumps = 1;
  private moveSpeed = WALK;
  private dashUntil = 0;
  private dashReadyAt = 0;
  private dashDir = new THREE.Vector3();
  private airDashUsed = false;
  private lastTap = new Map<string, number>();
  private fallSpeed = 0;
  private lean = 0;
  private pitchLean = 0;
  private prevHoriz = new THREE.Vector2();

  constructor(private physics: Physics) {}

  async load(): Promise<void> {
    const gltf = await new GLTFLoader().loadAsync('assets/character.glb');
    this.model = gltf.scene;
    const box = new THREE.Box3().setFromObject(this.model, true);
    const s = HEIGHT / Math.max(0.01, box.max.y - box.min.y);
    this.model.scale.setScalar(s);
    this.model.position.y = -box.min.y * s;
    this.model.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.castShadow = true;
        o.receiveShadow = true;
        o.frustumCulled = false;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats) {
          if (m instanceof THREE.MeshStandardMaterial && m.name === 'M_Char') {
            // Robe tint: the hero's coat in wizard violet.
            m.color.setRGB(0.62, 0.52, 0.95, THREE.SRGBColorSpace);
          }
        }
      }
    });
    this.root.add(this.model);

    this.mixer = new THREE.AnimationMixer(this.model);
    const clip = (name: string): THREE.AnimationClip => {
      const c = THREE.AnimationClip.findByName(gltf.animations, name);
      if (!c) throw new Error(`Animation ${name} missing`);
      // Keep the character in place: drop root translation.
      c.tracks = c.tracks.filter((t) => !/^root\.position/.test(t.name));
      return c;
    };
    const split = (c: THREE.AnimationClip): [THREE.AnimationClip, THREE.AnimationClip] => [
      new THREE.AnimationClip(c.name + '_lower', c.duration, c.tracks.filter((t) => !UPPER.test(t.name))),
      new THREE.AnimationClip(c.name + '_upper', c.duration, c.tracks.filter((t) => UPPER.test(t.name))),
    ];
    const locoClips: Record<Loco, string> = { idle: 'Idle_Loop', walk: 'Walk_Loop', jog: 'Jog_Fwd_Loop', sprint: 'Sprint_Loop', air: 'Jump_Loop' };
    for (const [k, name] of Object.entries(locoClips) as [Loco, string][]) {
      const [lo, up] = split(clip(name));
      const lower = this.mixer.clipAction(lo), upper = this.mixer.clipAction(up);
      for (const a of [lower, upper]) { a.play(); a.setEffectiveWeight(k === 'idle' ? 1 : 0); }
      this.loco.set(k, { lower, upper, weight: k === 'idle' ? 1 : 0 });
    }
    const castClips: Record<CastAnim, string> = {
      cleave: 'Sword_Attack',
      fireball: 'Spell_Simple_Shoot',
      push: 'Push_Loop',
      meteor: 'Punch_Cross',
      zenith: 'Spell_Simple_Shoot',
      bolt: 'Spell_Simple_Shoot',
      blackhole: 'Spell_Simple_Shoot',
      red: 'Spell_Simple_Shoot',
      blue: 'Spell_Simple_Shoot',
      purple: 'Spell_Simple_Shoot',
      purple200: 'Spell_Simple_Shoot',
      infinity: 'Push_Loop',
      black_flash: 'Punch_Cross',
      barrage: 'Punch_Cross',
      six_eyes: 'Spell_Simple_Shoot',
      rct: 'Spell_Simple_Shoot',
      dismantle: 'Sword_Attack',
      sukuna_cleave: 'Sword_Attack',
      shrine: 'Sword_Attack',
      void: 'Spell_Simple_Shoot',
      piercing_blood: 'Push_Loop',
      fuga: 'Spell_Simple_Shoot',
      nuke: 'Spell_Simple_Shoot',
      rift: 'Spell_Simple_Shoot',
    };
    for (const [k, name] of Object.entries(castClips) as [CastAnim, string][]) {
      const [, up] = split(clip(name));
      const a = this.mixer.clipAction(up);
      a.setLoop(THREE.LoopOnce, 1);
      a.clampWhenFinished = true;
      this.castActions.set(k, a);
    }
    {
      const [, up] = split(clip('Spell_Simple_Idle_Loop'));
      this.chargeAction = this.mixer.clipAction(up);
      this.chargeAction.play();
      this.chargeAction.setEffectiveWeight(0);
    }
    {
      const [lo] = split(clip('Jump_Land'));
      this.landAction = this.mixer.clipAction(lo);
      this.landAction.setLoop(THREE.LoopOnce, 1);
      this.landAction.clampWhenFinished = false;
    }

    this.dressUp();
    this.createBody();
  }

  private bone(pattern: RegExp): THREE.Object3D | null {
    let found: THREE.Object3D | null = null;
    this.model.traverse((o) => { if (!found && (o as THREE.Bone).isBone && pattern.test(o.name)) found = o; });
    return found;
  }

  private dressUp(): void {
    this.model.updateMatrixWorld(true);
    const ws = new THREE.Vector3();
    // Hat on the head bone.
    const head = this.bone(/DEF-head/);
    this.headBone = head;
    if (head) {
      head.getWorldScale(ws);
      const hat = new THREE.Group();
      const felt = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.3, 0.2, 0.62, THREE.SRGBColorSpace), roughness: 0.85 });
      const band = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(0.95, 0.75, 0.3, THREE.SRGBColorSpace), roughness: 0.4, metalness: 0.6 });
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.32, 0.03, 32), felt);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.5, 24, 6, true), felt);
      // Bend the cone tip back a little.
      const p = cone.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let i = 0; i < p.count; i++) {
        const t = (p.getY(i) + 0.25) / 0.5;
        p.setZ(i, p.getZ(i) - t * t * 0.14);
      }
      cone.geometry.computeVertexNormals();
      cone.position.y = 0.26;
      const ring = new THREE.Mesh(new THREE.CylinderGeometry(0.165, 0.17, 0.05, 24, 1, true), band);
      ring.position.y = 0.04;
      hat.add(brim, cone, ring);
      hat.traverse((o) => { if (o instanceof THREE.Mesh) o.castShadow = true; });
      hat.scale.setScalar(1 / ws.x);
      hat.position.set(0, 0.17 / ws.x, 0.01 / ws.x);
      hat.rotation.x = -0.12;
      head.add(hat);
    }
    // Stylized gnarled wizard staff in the right hand.
    const hand = this.bone(/DEF-hand\.?R$/) ?? this.bone(/hand.*R/);
    if (hand) {
      hand.getWorldScale(ws);
      const built = buildStylizedStaff();
      this.crystal = built.crystal;
      this.crystalMat = built.crystalMat;
      this.staffHalo = built.halo;
      this.staffHaloMat = built.haloMat;
      this.staffTip = built.tip;
      const staff = built.group;
      staff.scale.setScalar(1.02 / ws.x);
      // The hand bone's +y runs along the fingers; the staff points the other way, crystal up.
      staff.rotation.x = Math.PI;
      staff.position.set(0, 0.08 / ws.x, 0.02 / ws.x);
      hand.add(staff);
    }
    // Glowing golden levitation ring beneath the wizard's feet when casting Zenith.
    this.levitateRingMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(3.2, 2.2, 0.45),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.levitateRing = new THREE.Mesh(new THREE.RingGeometry(0.65, 1.05, 32), this.levitateRingMat);
    this.levitateRing.rotation.x = -Math.PI / 2;
    this.levitateRing.position.y = 0.08;
    this.root.add(this.levitateRing);
  }

  private createBody(): void {
    const w = this.physics.world;
    this.body = w.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(this.position.x, this.position.y, this.position.z));
    this.collider = w.createCollider(RAPIER.ColliderDesc.capsule(HALF_HEIGHT, RADIUS), this.body);
    this.controller = w.createCharacterController(0.03);
    this.controller.enableAutostep(0.78, 0.18, true);
    this.controller.enableSnapToGround(0.5);
    this.controller.setMaxSlopeClimbAngle(THREE.MathUtils.degToRad(62));
    this.controller.setApplyImpulsesToDynamicBodies(true);
    this.controller.setCharacterMass(70);
  }

  toggleView(): void {
    this.firstPerson = !this.firstPerson;
    this.view.target = this.firstPerson ? 1 : 0;
  }

  cast(kind: CastAnim): void {
    const a = this.castActions.get(kind);
    if (!a) return;
    if (this.castAction && this.castAction !== a) this.castAction.stop();
    a.reset();
    a.timeScale = kind === 'cleave' ? 1.65 : kind === 'push' ? 1.5 : 1.3;
    a.setEffectiveWeight(1);
    a.play();
    this.castAction = a;
    this.castUntil = this.time + a.getClip().duration / a.timeScale * 0.78;
    this.facing = this.yaw + Math.PI;
    this.staffGlowCol.setHex(SPELL_HEX[kind]);
    this.crystalMat.emissiveIntensity = 15;
    if (kind === 'zenith') {
      this.levitating = false;
      this.chargingZenith = false;
      this.featherFallUntil = this.time + 2.8;
    }
  }

  /** Levitate smoothly skyward while charging Zenith (0..1); release triggers cushioned feather-fall. */
  setZenithCharge(charge: number): void {
    const active = charge > 0.02;
    if (active && !this.levitating) {
      this.levitateFloor = this.flying ? this.position.y : -Infinity;
      this.levitateHeight = Math.max(this.position.y, heightAt(this.position.x, this.position.z) + 1.5);
    } else if (!active && this.levitating) {
      this.featherFallUntil = Math.max(this.featherFallUntil, this.time + 2.6);
    }
    this.levitating = active;
    this.chargingZenith = active;
    if (active) {
      this.levitateHeight = Math.max(this.levitateFloor, heightAt(this.position.x, this.position.z) + 3.2 + charge * 13.5);
      this.staffGlowCol.setHex(SPELL_HEX.zenith);
    }
  }

  /** Take off or stop flying (stopping in the air drifts down under feather fall). */
  setFlying(on: boolean): void {
    if (on === this.flying) return;
    this.flying = on;
    if (on) {
      this.flyStart = this.time;
      if (this.grounded) this.velocity.y = Math.max(this.velocity.y, 6.5);
      this.grounded = false;
      this.wasGrounded = false;
      this.jumpHeld = false;
      this.jumpBufferedAt = -1;
      this.dashUntil = 0;
    } else if (!this.grounded) {
      this.featherFallUntil = Math.max(this.featherFallUntil, this.time + 1.4);
    }
    this.onFlight?.(on, this.feet());
  }

  toggleFlight(): void { this.setFlying(!this.flying); }

  /** Where the camera looks, as a unit vector. */
  private lookDir(out = new THREE.Vector3()): THREE.Vector3 {
    return out.set(-Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), -Math.cos(this.yaw) * Math.cos(this.pitch));
  }

  setStaffSpell(spell: SpellKind | null): void {
    if (spell) this.staffGlowCol.setHex(SPELL_HEX[spell]);
  }

  /** Launch the wizard upward/outward (e.g. giant bouncy fairy mushroom or Guardian slam). */
  launch(vel: THREE.Vector3, featherSec = 2.6): void {
    this.velocity.copy(vel);
    this.grounded = false;
    this.wasGrounded = false;
    this.sinceGrounded = COYOTE;
    this.jumpHeld = false;
    if (featherSec > 0) this.featherFallUntil = Math.max(this.featherFallUntil, this.time + featherSec);
  }

  horizSpeed(): number {
    return Math.hypot(this.velocity.x, this.velocity.z);
  }

  /** Seconds until the dash is ready again (0 = ready). */
  dashCooldown(): number {
    return Math.max(0, this.dashReadyAt - this.time);
  }

  private jump(v: number, airJump: boolean): void {
    this.velocity.y = airJump ? v : Math.max(this.velocity.y, v);
    this.grounded = false;
    this.jumpHeld = true;
    this.jumpBufferedAt = -1;
    this.sinceGrounded = COYOTE;
    this.onJump?.(this.feet(), airJump);
  }

  /** Burst in the movement direction (or forward when standing): Left Alt, or double-tap W/A/S/D. */
  private tryDash(input: Input, wish: THREE.Vector3, f: THREE.Vector3, r: THREE.Vector3): void {
    let dir: THREE.Vector3 | null = null;
    for (const [code, d] of [['KeyW', f], ['KeyS', f.clone().negate()], ['KeyD', r], ['KeyA', r.clone().negate()]] as const) {
      if (!input.wasPressed(code)) continue;
      const last = this.lastTap.get(code) ?? -1;
      this.lastTap.set(code, this.time);
      if (last >= 0 && this.time - last < DOUBLE_TAP) { dir = d.clone(); this.lastTap.delete(code); }
    }
    if (!dir && DASH_KEYS.some((k) => input.wasPressed(k))) dir = wish.lengthSq() > 0.02 ? wish.clone() : f.clone();
    if (!dir || this.levitating || this.time < this.dashReadyAt) return;
    if (this.flying) {
      // In flight a dash is a boost along the view (or the double-tapped direction).
      const boost = DASH_KEYS.some((k) => input.wasPressed(k)) ? this.lookDir() : dir.normalize();
      this.velocity.addScaledVector(boost, FLY_BOOST);
      this.dashReadyAt = this.time + DASH_COOLDOWN;
      this.dashKick = 1;
      this.onDash?.(this.feet(), boost.clone().setY(0).normalize());
      return;
    }
    if (!this.grounded && this.airDashUsed) return;
    if (!this.grounded) this.airDashUsed = true;
    this.dashDir.copy(dir.setY(0).normalize());
    this.dashUntil = this.time + DASH_TIME;
    this.dashReadyAt = this.time + DASH_COOLDOWN;
    this.dashKick = 1;
    this.moveSpeed = Math.max(this.moveSpeed, RUN * 0.85);
    this.facing = Math.atan2(this.dashDir.x, this.dashDir.z);
    this.onDash?.(this.feet(), this.dashDir);
  }

  /** World position spells come from in third person. */
  staffTipWorld(out = new THREE.Vector3()): THREE.Vector3 {
    return this.staffTip.getWorldPosition(out);
  }

  feet(out = new THREE.Vector3()): THREE.Vector3 {
    return out.copy(this.position).setY(this.position.y - HALF_HEIGHT - RADIUS);
  }

  update(dt: number, input: Input | null, lookEnabled: boolean): void {
    this.time += dt;
    if (input && lookEnabled) {
      this.yaw -= input.dx * 0.0024 * this.lookSensitivity;
      this.pitch = clamp(this.pitch - input.dy * 0.0022 * this.lookSensitivity, -1.25, 1.1);
    }

    // Wish direction from keys, relative to the camera yaw.
    const f = new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw));
    const r = new THREE.Vector3(-f.z, 0, f.x);
    const wish = new THREE.Vector3();
    if (input) {
      if (input.keys.has('KeyW')) wish.add(f);
      if (input.keys.has('KeyS')) wish.sub(f);
      if (input.keys.has('KeyD')) wish.add(r);
      if (input.keys.has('KeyA')) wish.sub(r);
      this.yaw += this.handLook.yaw * dt;
      this.pitch = clamp(this.pitch + this.handLook.pitch * dt, -1.25, 1.1);
      wish.addScaledVector(f, this.handMove.forward).addScaledVector(r, this.handMove.strafe);
    }
    // Hand steering eases in and out, so tiny leftovers do not count as walking.
    const moving = wish.lengthSq() > 0.02;
    if (!moving) wish.set(0, 0, 0);
    else if (wish.lengthSq() > 1) wish.normalize();
    const run = input?.keys.has('ShiftLeft') || input?.keys.has('ShiftRight') || this.handMove.forward > 0.88;
    const strafeInput = (input?.keys.has('KeyD') ? 1 : 0) - (input?.keys.has('KeyA') ? 1 : 0) + this.handMove.strafe;
    this.strafeRoll = this.reducedMotion.matches ? 0 : damp(this.strafeRoll, -strafeInput * 0.022, 8, dt);
    // Top speed builds into a sprint and settles back, instead of snapping between walk and run.
    const targetSpeed = this.levitating ? WALK * 1.15 : this.flying ? (run ? FLY_FAST : FLY) : run ? RUN : WALK;
    this.moveSpeed = damp(this.moveSpeed, targetSpeed, targetSpeed > this.moveSpeed ? 2.6 : 5, dt);
    const speed = this.moveSpeed;

    if (input?.wasPressed('Tab')) this.toggleFlight();
    if (input) this.tryDash(input, wish, f, r);
    const dashing = this.time < this.dashUntil;
    const soaring = this.flying && !this.levitating;
    if (soaring) {
      // Fly where you look: forward follows the view's pitch, strafe stays level, Space (or the hand) climbs.
      const fwd = (input?.keys.has('KeyW') ? 1 : 0) - (input?.keys.has('KeyS') ? 1 : 0) + this.handMove.forward;
      const side = (input?.keys.has('KeyD') ? 1 : 0) - (input?.keys.has('KeyA') ? 1 : 0) + this.handMove.strafe;
      const climb = (input?.keys.has('Space') ? 1 : 0) + this.handMove.lift;
      // A view within ~11° of level flies level (the resting camera looks slightly down).
      const p = Math.sign(this.pitch) * Math.max(0, Math.abs(this.pitch) - 0.2) * (Math.PI / 2) / (Math.PI / 2 - 0.2);
      const look = new THREE.Vector3(-Math.sin(this.yaw) * Math.cos(p), Math.sin(p), -Math.cos(this.yaw) * Math.cos(p));
      const want = look.multiplyScalar(fwd).addScaledVector(r, side);
      if (want.lengthSq() > 1) want.normalize();
      want.multiplyScalar(speed);
      want.y = clamp(want.y + climb * FLY_CLIMB, -FLY_FAST, FLY_FAST);
      // Idle: a gentle hover bob.
      if (Math.abs(fwd) + Math.abs(side) + Math.abs(climb) < 0.05) want.y += Math.sin(this.time * 2.4) * 0.35;
      if (this.feet().y - heightAt(this.position.x, this.position.z) > FLY_CEILING) want.y = Math.min(want.y, -1);
      const k = want.lengthSq() > 0.5 ? 3.4 : 2.2;
      this.velocity.x = damp(this.velocity.x, want.x, k, dt);
      this.velocity.y = damp(this.velocity.y, want.y, k, dt);
      this.velocity.z = damp(this.velocity.z, want.z, k, dt);
    } else if (dashing) {
      // Burst that eases out, so the dash blends back into normal running.
      const k = (this.dashUntil - this.time) / DASH_TIME;
      const s = speed + (DASH_SPEED - speed) * Math.min(1, k * 1.6);
      this.velocity.x = this.dashDir.x * s;
      this.velocity.z = this.dashDir.z * s;
    } else {
      // Momentum: build speed with some weight, brake firmly, and turn around quickly.
      const vx = this.velocity.x, vz = this.velocity.z;
      const reversing = moving && vx * wish.x + vz * wish.z < 0;
      const accel = this.levitating ? 6
        : !this.grounded ? (moving ? 4.2 : 1.2)
        : !moving ? 13 : reversing ? 18 : 9.5;
      this.velocity.x = damp(vx, wish.x * speed, accel, dt);
      this.velocity.z = damp(vz, wish.z * speed, accel, dt);
    }

    this.sinceGrounded = this.grounded ? 0 : this.sinceGrounded + dt;
    if (input?.wasPressed('Space')) this.jumpBufferedAt = this.time;
    const wantJump = this.jumpBufferedAt >= 0 && this.time - this.jumpBufferedAt <= JUMP_BUFFER;
    const spaceDown = !!input?.keys.has('Space');
    if (this.levitating) {
      const targetY = this.levitateHeight + Math.sin(this.time * 3.2) * 0.25;
      this.velocity.y = damp(this.velocity.y, (targetY - this.position.y) * 3.8, 6, dt);
      this.grounded = false;
      this.jumpHeld = false;
    } else if (soaring) {
      this.jumpHeld = false;
      this.jumpBufferedAt = -1;
    } else if (wantJump && (this.grounded || this.sinceGrounded < COYOTE)) {
      this.jump(JUMP, false);
    } else if (this.grounded) {
      this.velocity.y = -2;
    } else if (input?.wasPressed('Space') && this.airJumps > 0 && this.feet().y - heightAt(this.position.x, this.position.z) > 0.6) {
      this.airJumps--;
      this.jump(AIR_JUMP, true);
    } else {
      // Short hop: letting go of Space while rising trims the jump.
      if (this.jumpHeld && !spaceDown && this.velocity.y > 0) this.velocity.y *= JUMP_CUT;
      if (!spaceDown || this.velocity.y <= 0) this.jumpHeld = false;
      const g = (this.time < this.featherFallUntil ? GRAVITY * 0.34 : GRAVITY) * this.gravityScale;
      // Slightly heavier on the way down gives a snappier arc.
      const fallG = this.velocity.y < 0 && this.time >= this.featherFallUntil ? g * 1.22 : g;
      this.velocity.y = Math.max(this.time < this.featherFallUntil ? -7.5 : -45, this.velocity.y - fallG * dt);
      if (dashing) this.velocity.y = Math.max(this.velocity.y, 0.5);
    }
    if (!this.grounded) this.fallSpeed = Math.max(0, -this.velocity.y);

    const desired = this.velocity.clone().multiplyScalar(dt);
    this.controller.computeColliderMovement(this.collider, desired, RAPIER.QueryFilterFlags.EXCLUDE_SENSORS);
    const m = this.controller.computedMovement();
    this.position.x += m.x; this.position.y += m.y; this.position.z += m.z;
    // Auto-unstuck & prop-shove: if moving forward gets snagged on a resting prop, fence, or seam, knock props aside and smoothly clear!
    const wantH = Math.hypot(desired.x, desired.z);
    const gotH = Math.hypot(m.x, m.z);
    if (moving && wantH > 0.005 && gotH < wantH * 0.22) {
      this.onBump?.(this.position, wish);
      this.stuckTime += dt;
      if (this.stuckTime > 0.16) {
        // Gently slide over low obstructions / un-wedge from any fixed edge so the player NEVER gets stuck!
        const slide = Math.min(wantH, speed * dt * 0.72);
        this.position.x += wish.x * slide;
        this.position.z += wish.z * slide;
        const floorY = heightAt(this.position.x, this.position.z) + HALF_HEIGHT + RADIUS + 0.04;
        if (this.position.y < floorY) this.position.y = floorY;
      }
    } else {
      this.stuckTime = 0;
    }
    const minGroundY = heightAt(this.position.x, this.position.z) + HALF_HEIGHT + RADIUS - 0.15;
    if (this.position.y < minGroundY - 2) this.position.y = minGroundY + 0.35;
    this.body.setNextKinematicTranslation(this.position);
    const touching = !this.levitating && this.controller.computedGrounded();
    // Flying into the ground lands (not right after taking off, and not while climbing).
    if (this.flying && touching && this.time - this.flyStart > 0.5 && this.velocity.y <= 0.5) this.setFlying(false);
    this.grounded = touching && !this.flying;
    if (this.grounded && !this.wasGrounded) {
      const impact = clamp(this.fallSpeed / 16, 0, 1.4);
      this.landKick = clamp(0.35 + impact * 0.75, 0, 1);
      this.airJumps = 1;
      this.airDashUsed = false;
      if (this.landAction) { this.landAction.reset().setEffectiveWeight(0.45 + Math.min(0.4, impact * 0.4)).play(); }
      this.onLand?.(this.feet(), impact);
      this.fallSpeed = 0;
    }
    this.wasGrounded = this.grounded;
    if (this.grounded && this.velocity.y > 0) this.velocity.y = 0;

    // Face where we move, or where we aim while casting / charging / in first person.
    const casting = this.time < this.castUntil;
    if (casting || this.chargingZenith || this.firstPerson) this.facing = this.yaw + Math.PI;
    else if (dashing) this.facing = Math.atan2(this.dashDir.x, this.dashDir.z);
    else if (moving) this.facing = Math.atan2(wish.x, wish.z);
    const cur = this.root.rotation.y;
    let delta = this.facing - cur;
    delta = Math.atan2(Math.sin(delta), Math.cos(delta));
    this.root.rotation.y = cur + delta * (1 - Math.exp(-(dashing ? 22 : 14) * dt));
    this.root.position.copy(this.feet());

    // Body lean: bank into turns and tip forward when speeding up (back when braking).
    const hx = this.velocity.x, hz = this.velocity.z;
    const accelAlong = dt > 0 ? ((Math.hypot(hx, hz) - this.prevHoriz.length()) / dt) : 0;
    this.prevHoriz.set(hx, hz);
    const calm = this.reducedMotion.matches || !this.grounded && !dashing && !soaring;
    const hs = Math.hypot(hx, hz);
    if (soaring && !this.reducedMotion.matches) {
      // Superhero pose: tip forward with speed and bank hard into turns.
      const k = Math.min(1, this.velocity.length() / FLY_FAST);
      this.lean = damp(this.lean, clamp(-delta * 0.7 * Math.min(1, hs / FLY), -0.5, 0.5), 6, dt);
      this.pitchLean = damp(this.pitchLean, k * 0.75 - clamp(this.velocity.y / FLY_FAST, -0.4, 0.4) * 0.5 * k, 4, dt);
    } else {
      this.lean = damp(this.lean, calm ? 0 : clamp(-delta * 0.32 * Math.min(1, hs / RUN), -0.2, 0.2), 9, dt);
      this.pitchLean = damp(this.pitchLean, calm ? 0 : clamp(accelAlong * 0.012 + (dashing ? 0.16 : 0), -0.1, 0.2), 8, dt);
    }
    if (this.model) { this.model.rotation.z = this.lean; this.model.rotation.x = this.pitchLean; }
    this.dashKick = damp(this.dashKick, 0, 5.5, dt);

    this.animate(dt, moving || dashing, !!run || dashing, casting);
    this.crystalMat.color.lerp(this.staffGlowCol, 1 - Math.exp(-8 * dt));
    this.crystalMat.emissive.lerp(this.staffGlowCol, 1 - Math.exp(-8 * dt));
    this.crystalMat.emissiveIntensity = damp(this.crystalMat.emissiveIntensity, (this.chargingZenith ? 10 : 3.2) + Math.sin(this.time * 3.4) * 0.8, 5, dt);
    this.crystal.rotation.y += dt * (this.chargingZenith ? 9 : 2.2);
    if (this.staffHalo) {
      this.staffHalo.rotation.z += dt * (this.chargingZenith ? 7 : 1.8);
      this.staffHalo.rotation.x = Math.PI * 0.35 + Math.sin(this.time * 2) * 0.25;
      this.staffHaloMat.color.copy(this.crystalMat.emissive).multiplyScalar(2.6);
    }
    if (this.levitateRing) {
      const ringAlpha = damp(this.levitateRingMat.opacity, this.levitating ? 0.88 : this.flying ? 0.55 : this.time < this.featherFallUntil && !this.grounded ? 0.35 : 0, 7, dt);
      this.levitateRingMat.opacity = ringAlpha;
      this.levitateRing.visible = ringAlpha > 0.02;
      this.levitateRing.rotation.z += dt * 2.4;
      this.levitateRing.scale.setScalar(1 + Math.sin(this.time * 6) * 0.08);
    }
  }

  private animate(dt: number, moving: boolean, run: boolean, casting: boolean): void {
    const hs = Math.hypot(this.velocity.x, this.velocity.z);
    const target: Record<Loco, number> = { idle: 0, walk: 0, jog: 0, sprint: 0, air: 0 };
    if (!this.grounded) target.air = 1;
    else if (!moving && hs < 0.6) target.idle = 1;
    else if (run && hs > 6) target.sprint = 1;
    else if (hs > 3.2) target.jog = 1;
    else target.walk = 1;
    this.castWeight = damp(this.castWeight, casting ? 1 : 0, casting ? 22 : 7, dt);
    this.chargeWeight = damp(this.chargeWeight, this.chargingZenith && !casting ? 1 : 0, 10, dt);
    const upperOverride = Math.min(1, this.castWeight + this.chargeWeight);
    for (const [k, pair] of this.loco) {
      pair.weight = damp(pair.weight, target[k], 10, dt);
      pair.lower.setEffectiveWeight(pair.weight);
      pair.upper.setEffectiveWeight(pair.weight * (1 - upperOverride));
    }
    if (this.castAction) this.castAction.setEffectiveWeight(this.castWeight);
    if (this.chargeAction) this.chargeAction.setEffectiveWeight(this.chargeWeight * (1 - this.castWeight));
    this.mixer.update(dt);
  }

  /** Place the camera: shoulder view, first person, or anywhere between. */
  updateCamera(camera: THREE.PerspectiveCamera, dt: number, shakeOffset: THREE.Vector3, shakeRot: THREE.Euler, fovKick: number): number {
    const v = this.view.update(dt);
    const t = clamp(v, 0, 1);
    const hs = Math.hypot(this.velocity.x, this.velocity.z);
    this.bob += dt * (this.grounded ? hs * 1.7 : 0);
    this.landKick = damp(this.landKick, 0, 8, dt);
    const dir = new THREE.Vector3(-Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), -Math.cos(this.yaw) * Math.cos(this.pitch));
    const right = new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw));

    const eye = this.feet().add(new THREE.Vector3(0, 1.64, 0));
    eye.y += Math.sin(this.bob) * 0.035 * t * Math.min(1, hs / 4) - this.landKick * 0.12 * t;
    eye.addScaledVector(right, Math.cos(this.bob * 0.5) * 0.03 * t * Math.min(1, hs / 4));
    eye.addScaledVector(dir, 0.12 * t);

    const pivot = this.feet().add(new THREE.Vector3(0, 1.62, 0)).addScaledVector(right, this.levitating ? 0.25 : 0.6);
    // Pull back dramatically in third person during Zenith levitation so the blazing sun frames the scene!
    let dist = (this.levitating ? 6.8 : this.flying ? 5.6 : 4.3) + this.travelLens * 0.45 + this.dashKick * 0.6;
    const ray = new RAPIER.Ray(pivot, { x: -dir.x, y: -dir.y, z: -dir.z });
    const hit = this.physics.world.castRay(ray, dist + 0.3, true, RAPIER.QueryFilterFlags.EXCLUDE_DYNAMIC | RAPIER.QueryFilterFlags.EXCLUDE_KINEMATIC);
    if (hit) dist = Math.max(0.8, hit.timeOfImpact - 0.3);
    this.camDist.target = dist;
    if (this.camDist.value > dist) this.camDist.value = dist;
    const d = this.camDist.update(dt);
    const third = pivot.clone().addScaledVector(dir, -d);

    camera.position.lerpVectors(third, eye, t).add(shakeOffset);
    camera.quaternion.setFromEuler(new THREE.Euler(this.pitch + shakeRot.x, this.yaw + shakeRot.y, shakeRot.z + this.strafeRoll * t, 'YXZ'));
    // Measure horizontal distance actually covered so a blocked player settles back to rest.
    const distance = Math.hypot(this.position.x - this.lastCameraSubject.x, this.position.z - this.lastCameraSubject.z);
    this.lastCameraSubject.copy(this.position);
    const speed = dt > 0 && distance < DASH_SPEED * dt * 1.5 ? distance / dt : 0;
    const travel = THREE.MathUtils.smoothstep(speed, 0.5, RUN);
    this.travelLens = this.reducedMotion.matches ? 0 : damp(this.travelLens, travel, travel > this.travelLens ? 3.5 : 5.5, dt);
    const dashLens = this.reducedMotion.matches ? 0 : this.dashKick;
    camera.fov = 68 + t * 6 + this.travelLens * (3.8 + t) + dashLens * 7 + fovKick * 14;
    camera.updateProjectionMatrix();

    // Hide the body once the camera is inside the head.
    this.model.visible = t < 0.55;
    void this.headBone;
    return this.travelLens;
  }
}
