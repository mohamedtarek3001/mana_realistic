import * as THREE from 'three';
import { Physics, RAPIER } from './physics.ts';
import { buildTerrain, commitGrass, heightAt, STREAM_HALF_WIDTH, streamInfo } from './world/terrain.ts';
import { Ground } from './world/ground.ts';
import { setupSky, type PlanetId, type SkyMood } from './world/sky.ts';
import { loadKits, loadTrimAtlas } from './world/kit.ts';
import { buildTown } from './world/town.ts';
import { createFieldUniforms, createMeadow } from './world/grass.ts';
import { loadNature, natureTime } from './world/nature.ts';
import { NATURE_MODELS, scatterNature } from './world/scatter.ts';
import { createStream } from './world/water.ts';
import { ValleyLife } from './world/life.ts';
import { GUARDIAN_ENABLED, ValleyCreatures } from './world/creatures.ts';
import { buildMonuments } from './world/monuments.ts';
import { createPost } from './fx/post.ts';
import { Effects, randomInSphere } from './fx/effects.ts';
import { Destructibles, placeDestructibles } from './destructibles.ts';
import { Chunks } from './chunks.ts';
import { coolCuts } from './slice.ts';
import { Player } from './player.ts';
import { Input } from './input.ts';
import { SPELL_INFO, Spells, type CastRequest } from './spells.ts';
import { ComboTracker, type ComboDef } from './combos.ts';
import { Hud } from './hud.ts';
import { Sfx } from './audio.ts';
import { HandTracker, type HandFrame } from './hand/tracker.ts';
import { GestureRecognizer, type GestureEvent, type GestureState, type SpellKind, type TechniqueKind, type WebSpell } from './hand/gestures.ts';
import { FusionTracker, isTechnique, TECHNIQUE_KINDS, TECHNIQUES, tierLabel } from './techniques.ts';
import { CamOverlay } from './hand/overlay.ts';
import { HandSteer } from './hand/steer.ts';
import { MagicHand } from './magic-hand.ts';
import { FirstPersonStaff } from './fp-staff.ts';
import { playGesture } from './hand/synthetic.ts';
import { installUiSprings } from './util.ts';
import { AutoQuality, DEFAULT_SETTINGS, loadSettings, PRESETS, saveSettings, type QualityLevel } from './settings.ts';
import { applyCalibration, Calibrator } from './hand/calibration.ts';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

/** Which web spell the valley's animals react to each technique as (null: no reaction). */
const REACT_AS: Record<TechniqueKind, WebSpell | null> = {
  red: 'fireball', blue: 'blackhole', purple: 'meteor', purple200: 'zenith', infinity: null, black_flash: 'meteor',
  barrage: 'meteor', six_eyes: null, rct: null, dismantle: 'cleave', sukuna_cleave: 'cleave', void: null,
  shrine: 'zenith', piercing_blood: 'bolt', fuga: 'zenith', nuke: 'zenith', rift: 'blackhole',
};
const SPELL_NAME = (k: SpellKind): string => SPELL_INFO[k].name;

async function main(): Promise<void> {
  installUiSprings();
  const loadingBar = document.querySelector<HTMLElement>('#loading .bar i')!;
  const loadingMsg = document.querySelector<HTMLElement>('#loading .load-msg')!;
  const progress = (k: number, msg?: string): void => {
    loadingBar.style.width = `${Math.round(k * 100)}%`;
    if (msg) loadingMsg.textContent = msg;
  };

  const canvas = $<HTMLCanvasElement>('game');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  const MAX_DPR = Math.min(devicePixelRatio, 1.25);
  renderer.setPixelRatio(MAX_DPR);
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, innerWidth / innerHeight, 0.05, 1500);
  scene.add(camera);

  const physics = new Physics();
  await physics.init();
  progress(0.12, 'Shaping the sunlit meadow…');

  const terrain = buildTerrain();
  scene.add(terrain.mesh);
  const lighting = setupSky(scene, renderer);
  progress(0.22, 'Carving ancient ruins & windmill…');

  await loadTrimAtlas(renderer);
  const kit = await loadKits({
    forest: 'assets/props/forest.glb',
    buildings: 'assets/props/gothic_buildings.glb',
    street: 'assets/props/gothic_street.glb',
    town: 'assets/props/town_props.glb',
    rocks: 'assets/props/rocks.glb',
    tower: 'assets/props/watchtower.glb',
    wilds: 'assets/props/gothic_wilds.glb',
    cover: 'assets/props/ground_cover.glb',
    chapel: 'assets/props/gothic_chapel.glb',
    monument: 'assets/props/monument.glb',
    gothic: 'assets/props/gothic.glb',
  }, (d, t) => progress(0.22 + 0.34 * d / t));
  progress(0.58, 'Planting wildflowers & forest…');
  const nature = await loadNature(NATURE_MODELS, (d, t) => progress(0.58 + 0.18 * d / t));

  const town = buildTown(kit, terrain, physics);
  scene.add(town.group);
  scene.add(scatterNature(nature, terrain, physics, town));
  commitGrass(terrain);
  // After the layout has cleared grass, so the ground remembers the post-layout grass baseline.
  const ground = new Ground(physics, terrain);
  const field = createFieldUniforms();
  field.uSunDir.value.copy(lighting.sunDir);
  // The grass shades itself; feed it the same light the rest of the scene gets (three divides by pi).
  field.uSunColour.value.copy(lighting.sun.color).multiplyScalar(lighting.sun.intensity / Math.PI);
  field.uSkyColour.value.copy(lighting.hemi.color).multiplyScalar(lighting.hemi.intensity / Math.PI);
  field.uGroundColour.value.copy(lighting.hemi.groundColor).multiplyScalar(lighting.hemi.intensity / Math.PI);
  const meadow = createMeadow(terrain.heightTexture, field);
  scene.add(meadow.group);
  const stream = createStream(lighting.sunDir, field.uSunColour.value);
  scene.add(stream.mesh);
  const life = new ValleyLife();
  scene.add(life.group);
  const monuments = buildMonuments();
  scene.add(monuments.group);

  const post = createPost(renderer, scene, camera);
  const fx = new Effects(scene, post, field);
  const sfx = new Sfx();
  const chunks = new Chunks(physics, fx, sfx);
  chunks.addBuildings(town.buildings);
  scene.add(chunks.group);
  const creatures = new ValleyCreatures(fx, sfx, chunks);
  scene.add(creatures.group);
  const props = new Destructibles(kit, physics, fx, sfx, chunks);
  placeDestructibles(props, town.blocked);
  scene.add(props.group);

  progress(0.86, 'Waking the meadow sheep…');
  const player = new Player(physics);
  await player.load();
  player.onBump = (pos, dir) => props.bumpNear(pos, dir, 1.75);
  scene.add(player.root);
  progress(0.96, 'Igniting arcane spells…');

  const spells = new Spells(scene, physics, props, chunks, fx, sfx, kit, () => player.collider);
  spells.onCrater = (x, z, r, depth) => ground.addCrater(x, z, r, depth);
  spells.onSlash = (ax, az, bx, bz, w, d) => ground.addSlash(ax, az, bx, bz, w, d);
  const hud = new Hud();
  hud.setBossEnabled(GUARDIAN_ENABLED);
  chunks.onBreak = (pieces) => hud.addBreak(pieces, now);
  chunks.onCollapse = (at, extent) => fx.shakeAt(at, camera.position, Math.min(0.65, extent * 0.085), 55);
  creatures.onEvent = (ev) => hud.banner(ev.banner, ev.colour);
  creatures.onPlayerLaunch = (vel, feather) => player.launch(vel, feather);
  creatures.onCrystalNova = (at) => spells.arcaneNova(at);
  // Movement feedback: dust, whooshes, and a light camera punch.
  player.onDash = (at, dir) => {
    fx.dust(at.clone().addScaledVector(dir, -0.4), 1.1, 14);
    fx.sparks(at.clone().setY(at.y + 0.9), new THREE.Color(1.4, 1.6, 2.6), 10, 5, 0.22, 2);
    fx.punch(0.35, 0.6, 0, 0.06);
    sfx.whoosh(0.28, 1300, 320, 0.45);
  };
  player.onJump = (at, airJump) => {
    if (!airJump) { fx.dust(at, 0.6, 5); return; }
    fx.ring(at, new THREE.Vector3(0, 1, 0), new THREE.Color(1.6, 1.9, 3.2), 0.3, 1.8, 0.35, 0.12);
    fx.sparks(at, new THREE.Color(1.4, 1.7, 3), 12, 3.5, 0.2, 1);
    sfx.whoosh(0.22, 500, 1400, 0.3);
  };
  player.onLand = (at, impact) => {
    if (impact < 0.25) return;
    fx.dust(at, 0.7 + impact * 0.9, Math.round(4 + impact * 12));
    if (impact > 0.75) fx.shake(Math.min(0.5, (impact - 0.6) * 0.5));
  };
  const hintFly = $('hint-fly');
  player.onFlight = (flying, at) => {
    hintFly.innerHTML = flying ? '<b>Tab</b> land' : '<b>Tab</b> fly';
    hintFly.classList.toggle('on', flying);
    if (flying) {
      fx.ring(at, new THREE.Vector3(0, 1, 0), new THREE.Color(1.5, 1.8, 3.2), 0.4, 3.2, 0.5, 0.16);
      fx.sparks(at, new THREE.Color(1.4, 1.7, 3), 18, 4.5, 0.22, -1);
      fx.dust(at, 1.2, 10);
      fx.punch(0.25, 0.4, 0, 0.05);
      sfx.whoosh(0.5, 380, 1500, 0.4);
      hud.banner('Flight', '#8fd8ff');
    } else {
      sfx.whoosh(0.3, 1100, 420, 0.25);
      hud.banner('Landed', '#c9ecff');
    }
  };
  let flyTrail = 0;

  // ---- Interplanetary Black Hole Warp (3 distinct worlds!) -----------------
  const PLANET_ORDER: PlanetId[] = ['meadow', 'mars', 'aether'];
  const PLANET_META: Record<PlanetId, { name: string; grav: string; gravityScale: number; colour: string; terrainTint: number; banner: string }> = {
    meadow: { name: 'VERDANT MEADOW', grav: '1.0G', gravityScale: 1.0, colour: '#7ce8a0', terrainTint: 0xffffff, banner: 'VERDANT MEADOW 🌿' },
    mars:   { name: 'CRIMSON ARES',   grav: '0.68G', gravityScale: 0.68, colour: '#ff8a48', terrainTint: 0xe68862, banner: 'CRIMSON ARES 🪐' },
    aether: { name: 'AETHERIA PRIME', grav: '0.56G', gravityScale: 0.56, colour: '#78f2ff', terrainTint: 0x6280c8, banner: 'AETHERIA PRIME ✨' },
  };
  let warping = false;
  const terrainMat = terrain.mesh.material as THREE.MeshStandardMaterial;
  const applyPlanet = (p: PlanetId, restoreWorld = true): void => {
    const meta = PLANET_META[p];
    lighting.setPlanet(p);
    meadow.setPlanet(p);
    life.setPlanet(p);
    monuments.setPlanet(p);
    creatures.setPlanet(p);
    terrainMat.color.setHex(meta.terrainTint);
    player.gravityScale = meta.gravityScale;
    hud.setPlanet(meta.name, meta.grav, meta.colour);
    if (restoreWorld) {
      ground.reset();
      props.resetAll();
      spells.cancelCarves(); chunks.rebuild();
      windmillShattered = false;
    }
  };
  const warpToNextPlanet = (swallowed = 4, fromStargate = false): void => {
    if (warping) return;
    warping = true;
    const next = PLANET_ORDER[(PLANET_ORDER.indexOf(lighting.planet) + 1) % PLANET_ORDER.length]!;
    sfx.planetWarp();
    fx.setWarp(1);
    fx.punch(1.1, 1.4, 0.24, 0.42, 0xd8a8ff);
    fx.fogBurst(0.02, 0x48208a, 0.72);
    setTimeout(() => {
      applyPlanet(next, true);
      if (fromStargate) {
        // Emerge cleanly in the open clearing facing the transformed valley (unobstructed panoramic reveal!).
        const ex = 15, ez = 6;
        player.position.set(ex, heightAt(ex, ez) + 2.2, ez);
        player.yaw = 0.52;
        player.pitch = 0.04;
      }
      const fwd = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize();
      spells.spawnExitPortal(player.position, fwd, swallowed);
      player.launch(fwd.clone().multiplyScalar(6.5).add(new THREE.Vector3(0, 7.5, 0)), 2.8);
      hud.banner(PLANET_META[next].banner, PLANET_META[next].colour);
    }, 360);
    setTimeout(() => {
      fx.setWarp(0);
      warping = false;
    }, 580);
  };
  spells.onBlackHoleWarp = (_pos, swallowed) => warpToNextPlanet(swallowed);
  const input = new Input(canvas);
  const tracker = new HandTracker();
  const gestures = new GestureRecognizer();
  const overlay = new CamOverlay($<HTMLCanvasElement>('cam'), $('cam-label'), tracker.video);
  const magicHand = new MagicHand(camera);
  const fpStaff = new FirstPersonStaff(camera);
  const steer = new HandSteer();
  const pendingGestures: GestureEvent[] = [];
  let handFrame: HandFrame | null = null;
  // The movement hand casts too (everything except the pinch-drawn Cleave, since its pinch steers).
  const offGestures = new GestureRecognizer(false);
  /** Two-hand seals (both hands' poses together cast the fusion techniques). */
  const fusion = new FusionTracker();
  /** Measures the player's pinch and cast speeds; nothing casts while it runs. */
  const calib = new Calibrator();
  let lastSteerGrabMs = -1e9;
  const syncCameraShape = (r: GestureRecognizer): void => {
    if (!tracker.video.videoWidth) return;
    r.aspect = tracker.video.videoWidth / tracker.video.videoHeight;
    r.frameHeight = tracker.video.videoHeight;
  };
  tracker.onFrame((f) => {
    handFrame = f;
    if (!f) {
      const ev = gestures.release();
      if (ev && !calib.active) pendingGestures.push(ev);
      gestures.reset();
      calib.feed(null, gestures.state, performance.now());
      return;
    }
    syncCameraShape(gestures);
    const ev = gestures.update(f);
    if (calib.active) { calib.feed(f, gestures.state, performance.now()); return; }
    if (ev) pendingGestures.push(ev);
  });
  tracker.onOtherFrame((f) => {
    // Hold off while steering and briefly after letting go, so reaching for the stick never casts.
    if (!f || steer.mode === 'grab' || f.t - lastSteerGrabMs < 450) {
      const ev = f ? null : offGestures.release();
      if (ev && !calib.active) pendingGestures.push(ev);
      offGestures.reset();
      return;
    }
    syncCameraShape(offGestures);
    const ev = offGestures.update(f);
    if (ev && !calib.active) pendingGestures.push(ev);
  });
  /** Which hand's gesture state drives the HUD: the one currently priming or charging a spell. */
  const activeHand = (): { state: GestureState; frame: HandFrame | null } => {
    const main = gestures.state, off = offGestures.state;
    const busy = (s: GestureState): boolean => !!s.readySpell || s.zenithCharge > 0.02 || s.blackHoleCharge > 0.04 || s.techCharging || s.techProgress > 0.3;
    if (tracker.other && busy(off) && !(handFrame && busy(main))) return { state: off, frame: tracker.other };
    if (!handFrame && tracker.other) return { state: off, frame: tracker.other };
    return { state: main, frame: handFrame };
  };

  // Warm the shaders so the first spell, and the first break of each material, does not hitch.
  renderer.compile(scene, camera);
  {
    const mats = new Set<THREE.Material>();
    const collect = (o: THREE.Object3D): void => o.traverse((m) => { if (m instanceof THREE.Mesh) for (const x of [m.material].flat()) mats.add(x); });
    for (const o of kit.values()) collect(o);
    if (town.windmillRotor) collect(town.windmillRotor);
    collect(creatures.group); // the stone guardian shatters into chunks too
    chunks.prewarm(renderer, scene, camera, mats, () => post.composer.render(0), [...fx.warmMaterials(), ...spells.warmMaterials()]);
  }
  progress(1, 'Ready to cast');
  const loading = $('loading');
  setTimeout(() => { loading.style.opacity = '0'; }, 220);
  setTimeout(() => loading.remove(), 1050);

  // ---- menu ----------------------------------------------------------------
  const settings = loadSettings();
  const menu = $('menu'), hudEl = $('hud'), camWrap = $('cam-wrap'), status = $('menu-status');
  const hintSky = $('hint-sky'), hintSound = $('hint-sound');
  let playing = false;
  let handMode = false;
  let startingCamera = false;
  const syncSoundHint = (): void => {
    hintSound.classList.toggle('muted', sfx.muted);
    hintSound.innerHTML = sfx.muted ? '<b>M</b> muted' : '<b>M</b> sound';
  };
  syncSoundHint();
  // Camera inset size: H cycles small, medium, large, hidden (remembered).
  const CAM_SIZES = ['s', 'm', 'l', 'off'] as const;
  type CamSize = typeof CAM_SIZES[number];
  let camSize: CamSize = 'm';
  try { const v = localStorage.getItem('wizard.camSize'); if ((CAM_SIZES as readonly string[]).includes(v ?? '')) camSize = v as CamSize; } catch { /* storage blocked */ }
  let showCam = camSize !== 'off';
  const applyCamSize = (): void => {
    camWrap.classList.toggle('size-m', camSize === 'm');
    camWrap.classList.toggle('size-l', camSize === 'l');
  };
  applyCamSize();
  camWrap.classList.add('off');
  const openMenu = (): void => {
    playing = false;
    menu.classList.remove('hidden');
    if (document.pointerLockElement) {
      try { document.exitPointerLock(); } catch { /* ignore */ }
    }
  };
  const begin = async (withHand: boolean, calibrating = false): Promise<void> => {
    sfx.unlock();
    sfx.chime();
    if (withHand && !tracker.running) {
      if (startingCamera) return;
      startingCamera = true;
      status.textContent = 'Opening webcam & loading hand tracker…';
      status.classList.add('show');
      try {
        await tracker.start();
        handMode = true;
        syncSettingsUi();
        status.classList.remove('show');
        camWrap.classList.toggle('off', !showCam);
        if (!player.firstPerson && settings.view !== 'third') player.toggleView();
      } catch (e) {
        handMode = false;
        status.textContent = `Camera unavailable: ${e instanceof Error ? e.message : String(e)}. Mouse and keys still work.`;
        status.classList.add('show');
      } finally {
        startingCamera = false;
      }
    } else if (withHand) {
      handMode = true;
      camWrap.classList.toggle('off', !showCam);
    } else {
      handMode = false;
      camWrap.classList.add('off');
    }
    playing = true;
    menu.classList.add('hidden');
    hudEl.classList.remove('hidden');
    // Calibration needs the mouse free for its buttons.
    if (!calibrating) input.lock();
  };
  const handSeg = $('hand-seg');
  const showHand = (): void => {
    const h = tracker.castingHand;
    handSeg.dataset.hand = h;
    overlay.hand = h;
    for (const b of handSeg.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-checked', String(b.dataset.hand === h));
  };
  showHand();
  for (const b of handSeg.querySelectorAll<HTMLButtonElement>('button')) {
    b.addEventListener('click', () => { tracker.setCastingHand(b.dataset.hand === 'left' ? 'left' : 'right'); showHand(); });
  }
  const controlsFold = $('controls-fold');
  const toggleControls = $('toggle-controls');
  const settingsFold = $('settings-fold');
  const toggleSettings = $('toggle-settings');
  const setFold = (fold: HTMLElement, btn: HTMLElement, open: boolean): void => {
    fold.classList.toggle('open', open);
    fold.setAttribute('aria-hidden', String(!open));
    btn.setAttribute('aria-expanded', String(open));
  };
  toggleControls.addEventListener('click', () => {
    const open = !controlsFold.classList.contains('open');
    setFold(settingsFold, toggleSettings, false);
    setFold(controlsFold, toggleControls, open);
  });
  toggleSettings.addEventListener('click', () => {
    const open = !settingsFold.classList.contains('open');
    setFold(controlsFold, toggleControls, false);
    setFold(settingsFold, toggleSettings, open);
  });

  // ---- settings (saved between sessions) -----------------------------------
  const fpsEl = $('fps');
  const qualityPills = $('quality-pills');
  const qualityNote = $('quality-note');
  const sliders = {
    renderScale: { el: $<HTMLInputElement>('set-scale'), out: $('set-scale-out'), k: 100 },
    master: { el: $<HTMLInputElement>('set-master'), out: $('set-master-out'), k: 100 },
    effects: { el: $<HTMLInputElement>('set-effects'), out: $('set-effects-out'), k: 100 },
    music: { el: $<HTMLInputElement>('set-music'), out: $('set-music-out'), k: 100 },
    sensitivity: { el: $<HTMLInputElement>('set-sens'), out: $('set-sens-out'), k: 100 },
  } as const;
  const fpsBox = $<HTMLInputElement>('set-fps');
  const trackPills = $('track-pills');
  const trackNote = $('track-note');
  const calibNote = $('calib-note');
  const calibReset = $<HTMLButtonElement>('calib-reset');
  applyCalibration(settings.calibration);
  const trackerModeFor = (): 'auto' | 'worker' | 'main' => (settings.handTracking === 'auto' ? settings.handAuto ?? 'auto' : settings.handTracking);
  tracker.mode = trackerModeFor();
  const trackNoteText = (): string => {
    const live = tracker.inference ? ` Running: ${tracker.inference === 'worker' ? 'background' : 'main thread'}.` : '';
    if (settings.handTracking === 'worker') return `Runs beside the game so it never stalls a frame; can detect less often on integrated graphics.${live}`;
    if (settings.handTracking === 'main') return `Runs between frames: the most detections per second, at some FPS cost.${live}`;
    if (settings.handAuto === 'worker') return `Auto picked background on this PC.${live}`;
    if (settings.handAuto === 'main') return `Auto picked the main thread: background tracking detected too few frames on this PC.${live}`;
    return `Tries background tracking first and keeps it only if it detects often enough.${live}`;
  };
  const QUALITY_NOTE = {
    auto: 'Adjusts resolution, grass, shadows and bloom to hold a smooth frame rate.',
    low: 'Lower resolution, sparse grass, no bloom. For integrated graphics.',
    medium: 'Native resolution, lighter grass and shadows.',
    high: 'Full grass, sharp shadows, slight supersampling on high-DPI screens.',
    ultra: 'Supersampled, 4K shadows updated every frame. Needs a strong GPU.',
  } as const;
  const applySettings = (): void => {
    sfx.setVolumes(settings.master, settings.effects, settings.music);
    player.lookSensitivity = settings.sensitivity;
    fpsEl.classList.toggle('hidden', !settings.showFps);
  };
  const syncSettingsUi = (): void => {
    for (const b of qualityPills.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-checked', String(b.dataset.q === settings.quality));
    qualityNote.textContent = QUALITY_NOTE[settings.quality];
    for (const [key, s] of Object.entries(sliders) as [keyof typeof sliders, typeof sliders[keyof typeof sliders]][]) {
      const v = settings[key];
      s.el.value = String(Math.round(v * s.k));
      s.out.textContent = key === 'sensitivity' ? `${v.toFixed(1)}×` : `${Math.round(v * 100)}%`;
    }
    fpsBox.checked = settings.showFps;
    for (const b of trackPills.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-checked', String(b.dataset.t === settings.handTracking));
    trackNote.textContent = trackNoteText();
    const c = settings.calibration;
    calibNote.textContent = c
      ? `Calibrated ${c.at ? new Date(c.at).toLocaleDateString() : ''}: pinch ${c.pinchOn.toFixed(2)}/${c.pinchOff.toFixed(2)}, flick ${c.flickSpeed.toFixed(1)}, slam ${c.slamSpeed.toFixed(1)}, push ${c.pushGrowth.toFixed(2)}.`
      : 'Using the default limits. Calibrate to fit gestures to your hand, camera and casting speed.';
    calibReset.disabled = !c;
  };
  const changed = (): void => { saveSettings(settings); applySettings(); syncSettingsUi(); };
  for (const b of qualityPills.querySelectorAll<HTMLButtonElement>('button')) {
    b.addEventListener('click', () => {
      settings.quality = (b.dataset.q as typeof settings.quality) || 'auto';
      if (settings.quality === 'auto') { autoQuality.reset(); settings.autoLevel = 0; }
      changed();
      applyQuality();
    });
  }
  for (const [key, s] of Object.entries(sliders) as [keyof typeof sliders, typeof sliders[keyof typeof sliders]][]) {
    s.el.addEventListener('input', () => {
      settings[key] = Number(s.el.value) / s.k;
      changed();
      if (key === 'renderScale') applyQuality();
    });
  }
  fpsBox.addEventListener('change', () => { settings.showFps = fpsBox.checked; changed(); });
  const applyTrackingMode = (): void => { void tracker.setMode(trackerModeFor()).then(syncSettingsUi); };
  tracker.onAutoDecision = (use, hz) => {
    console.info(`Auto hand tracking: ${use} (background detected ${hz.toFixed(1)}/s)`);
    settings.handAuto = use;
    saveSettings(settings);
    syncSettingsUi();
  };
  for (const b of trackPills.querySelectorAll<HTMLButtonElement>('button')) {
    b.addEventListener('click', () => {
      settings.handTracking = (b.dataset.t as typeof settings.handTracking) || 'auto';
      if (settings.handTracking === 'auto') settings.handAuto = null;
      changed();
      applyTrackingMode();
    });
  }
  $('set-reset').addEventListener('click', () => {
    const { mood, view, calibration } = settings;
    Object.assign(settings, DEFAULT_SETTINGS, { mood, view, calibration });
    autoQuality.reset();
    changed();
    applyQuality();
    applyTrackingMode();
  });
  applySettings();
  syncSettingsUi();

  // ---- hand calibration ----------------------------------------------------
  const calibEl = $('calib');
  const calibEls = {
    step: $('calib-step'), title: $('calib-title'), text: $('calib-text'), bar: $('calib-bar'),
    live: $('calib-live'), sum: $<HTMLTableElement>('calib-sum'), skip: $('calib-skip'), save: $('calib-save'),
  };
  let calibShown = '';
  const renderCalib = (t: number): void => {
    const v = calib.view(t);
    calibEls.bar.style.width = `${Math.round(v.progress * 100)}%`;
    const key = `${v.step}|${v.live}`;
    if (key === calibShown) return;
    calibShown = key;
    calibEls.step.textContent = v.step === 'done' ? 'Hand calibration' : `Hand calibration · step ${v.index} of ${v.count}`;
    calibEls.title.textContent = v.title;
    calibEls.text.textContent = v.text;
    calibEls.live.textContent = v.live;
    const done = v.step === 'done';
    calibEls.skip.classList.toggle('hidden', done);
    calibEls.save.classList.toggle('hidden', !done);
    calibEls.sum.classList.toggle('hidden', !done);
    calibEls.sum.replaceChildren(...(v.summary ?? []).map((r) => {
      const tr = document.createElement('tr');
      for (const s of [r.label, r.from, `→ ${r.to}`]) { const td = document.createElement('td'); td.textContent = s; tr.append(td); }
      return tr;
    }));
  };
  const endCalibration = (): void => {
    calib.cancel();
    calibEl.classList.add('hidden');
    camWrap.classList.toggle('off', !showCam);
    pendingGestures.length = 0;
  };
  const startCalibration = async (): Promise<void> => {
    if (calib.active) return;
    await begin(true, true);
    if (!handMode) { openMenu(); return; }
    camWrap.classList.remove('off');
    gestures.reset();
    calib.start(settings.calibration, performance.now());
    calibShown = '';
    renderCalib(performance.now());
    calibEl.classList.remove('hidden');
  };
  $('calib-start').addEventListener('click', () => { void startCalibration(); });
  calibReset.addEventListener('click', () => {
    settings.calibration = null;
    applyCalibration(null);
    changed();
  });
  calibEls.skip.addEventListener('click', () => calib.skip(performance.now()));
  calibEls.save.addEventListener('click', () => {
    const c = calib.finish();
    if (c) {
      settings.calibration = c;
      applyCalibration(c);
      changed();
      hud.banner('Calibration saved', '#8fd8ff');
    }
    endCalibration();
  });
  $('calib-cancel').addEventListener('click', endCalibration);
  const moodPills = $('mood-pills');
  const syncMoodPills = (m: SkyMood): void => {
    for (const b of moodPills.querySelectorAll<HTMLButtonElement>('button')) b.setAttribute('aria-checked', String(b.dataset.mood === m));
    hintSky.innerHTML = `<b>T</b> ${m}`;
  };
  for (const b of moodPills.querySelectorAll<HTMLButtonElement>('button')) {
    b.addEventListener('click', () => {
      const m = (b.dataset.mood as SkyMood) || 'meadow';
      lighting.setMood(m);
      syncMoodPills(m);
      settings.mood = m;
      saveSettings(settings);
    });
  }
  if (settings.mood !== lighting.mood) { lighting.setMood(settings.mood); syncMoodPills(settings.mood); }
  if (settings.view && (settings.view === 'first') !== player.firstPerson) player.toggleView();
  const toggleView = (): void => {
    player.toggleView();
    settings.view = player.firstPerson ? 'first' : 'third';
    saveSettings(settings);
  };
  $('play-hand').addEventListener('click', () => { void begin(true); });
  $('play-mouse').addEventListener('click', () => { void begin(false); });
  document.addEventListener('pointerlockchange', () => {
    // In hand tracking mode, losing pointer lock (e.g. OS popup) keeps hand casting active; Esc opens menu.
    if (!document.pointerLockElement && playing && !handMode && !startingCamera) {
      playing = false;
      menu.classList.remove('hidden');
    }
  });
  addEventListener('keydown', (e) => {
    if (e.code === 'Escape' && calib.active) { endCalibration(); return; }
    if (e.code === 'Escape' && playing && !document.pointerLockElement) openMenu();
  });
  canvas.addEventListener('click', () => { if (playing && !input.locked && !calib.active) input.lock(); });

  // ---- casting -------------------------------------------------------------
  const ray = new RAPIER.Ray({ x: 0, y: 0, z: 0 }, { x: 0, y: 0, z: 1 });
  const aimTarget = (out: THREE.Vector3): THREE.Vector3 => {
    const dir = camera.getWorldDirection(new THREE.Vector3());
    ray.origin = { x: camera.position.x, y: camera.position.y, z: camera.position.z };
    ray.dir = { x: dir.x, y: dir.y, z: dir.z };
    const hit = physics.world.castRay(ray, 140, true, undefined, undefined, player.collider);
    return out.copy(camera.position).addScaledVector(dir, hit ? hit.timeOfImpact : 70);
  };
  let now = 0;
  /** Hand image coords (mirrored, 0..1) to screen NDC, matching where the spectral hand is drawn. */
  const handToNdc = (p: { x: number; y: number }): { x: number; y: number } => {
    const hy = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.72;
    return { x: (p.x - 0.5) * 2 * 0.9, y: -(p.y - 0.5) * 2 * 0.9 - 0.04 / hy };
  };

  /** The plane through the eye whose image is the swipe's line on screen. */
  const cutThrough = (at: { x: number; y: number }, screenDir: { x: number; y: number }): { plane: THREE.Plane; ray: THREE.Vector3; along: THREE.Vector3 } => {
    let dx = screenDir.x / camera.aspect, dy = -screenDir.y;
    const l = Math.hypot(dx, dy);
    if (l < 1e-3) { dx = 1; dy = 0; } else { dx /= l; dy /= l; }
    const rayAt = (x: number, y: number): THREE.Vector3 => new THREE.Vector3(x, y, 0.5).unproject(camera).sub(camera.position).normalize();
    const ray = rayAt(at.x, at.y);
    const next = rayAt(at.x + dx * 0.1, at.y + dy * 0.1);
    const normal = new THREE.Vector3().crossVectors(ray, next).normalize();
    const along = next.clone().addScaledVector(ray, -next.dot(ray)).normalize();
    return { plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, camera.position), ray, along };
  };

  const cast = (spell: SpellKind, screenDir: { x: number; y: number }, power: number, at: { x: number; y: number } = { x: 0, y: 0 }, label?: string): void => {
    if (!hud.ready(spell, now)) return;
    const aim = camera.getWorldDirection(new THREE.Vector3());
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).normalize();
    const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1).normalize();
    let origin: THREE.Vector3;
    if (player.firstPerson && magicHand.visible()) origin = magicHand.palmWorld();
    else if (player.firstPerson) origin = fpStaff.tipWorld();
    else origin = player.staffTipWorld();
    const target = aimTarget(new THREE.Vector3());
    player.cast(spell);
    fpStaff.triggerCast(spell, screenDir);
    const req: CastRequest = { spell, origin, aim, target, camRight: right, camUp: up, screenDir, power, eye: camera.position.clone(), cut: cutThrough(at, screenDir) };
    spells.cast(req);
    const reactAs = isTechnique(spell) ? REACT_AS[spell] : spell;
    if (reactAs) creatures.onSpell(reactAs, origin, target, 10, player.position);
    hud.cast(spell, now, label);
    const combo = combos.register(spell, now);
    if (combo) runCombo(combo, req, at);
  };

  // ---- spell combos ----------------------------------------------------------
  const combos = new ComboTracker();
  /** Combo extras that land a moment after the cast (game time). */
  const comboQueue: { t: number; run: () => void }[] = [];
  const comboHint = $('combo-hint');
  let comboHintText = '';
  const later = (delay: number, run: () => void): void => { comboQueue.push({ t: now + delay, run }); };
  const extra = (req: CastRequest, spell: SpellKind, target: THREE.Vector3, power: number, more: Partial<CastRequest> = {}): void => {
    spells.cast({ ...req, spell, target, power, aim: target.clone().sub(req.eye).normalize(), ...more });
  };
  const onGround = (p: THREE.Vector3): THREE.Vector3 => p.setY(heightAt(p.x, p.z));
  const runCombo = (combo: ComboDef, req: CastRequest, at: { x: number; y: number }): void => {
    const col = new THREE.Color(combo.colour);
    hud.banner(`${combo.name}!`, combo.colour);
    fx.punch(0.42, 0.75, 0.06, 0.12, col);
    sfx.chime(1.45);
    sfx.shimmer(990, 0.1, 0.7);
    const { origin, target, camRight, camUp, aim } = req;
    switch (combo.id) {
      case 'firestorm': {
        const toward = target.clone().sub(origin);
        [-24, 24, -12, 12].forEach((deg, i) => {
          const t = origin.clone().add(toward.clone().applyAxisAngle(camUp, THREE.MathUtils.degToRad(deg)));
          later(0.05 + i * 0.07, () => extra(req, 'fireball', t, 0.6));
        });
        break;
      }
      case 'thunderfall': {
        [-1, 1].forEach((side, i) => {
          const t = onGround(target.clone().addScaledVector(camRight, side * 7).addScaledVector(aim, i * 3));
          later(0.3 + i * 0.28, () => extra(req, 'meteor', t, 0.7));
          later(0.95 + i * 0.28, () => extra(req, 'bolt', t.clone(), 0.8, { origin: t.clone().add(new THREE.Vector3(0, 30, 0)) }));
        });
        break;
      }
      case 'supernova': {
        const c = (spells.blackHolePos() ?? target).clone();
        later(0.15, () => spells.arcaneNova(c, 16));
        for (let i = 0; i < 3; i++) {
          const a = (i / 3) * Math.PI * 2;
          later(0.45 + i * 0.2, () => spells.arcaneNova(c.clone().add(new THREE.Vector3(Math.cos(a) * 9, 0, Math.sin(a) * 9)), 9));
        }
        break;
      }
      case 'shockwave':
        later(0.08, () => spells.arcaneNova(player.feet(), 13));
        break;
      case 'stormblade': {
        const pts = [target.clone().addScaledVector(aim, -6), target.clone().addScaledVector(camRight, 5), target.clone().addScaledVector(aim, 6)];
        pts.forEach((p, i) => later(0.12 + i * 0.12, () => extra(req, 'bolt', onGround(p), 0.75)));
        break;
      }
      case 'trislash': {
        const base = Math.atan2(req.screenDir.y, req.screenDir.x);
        [-0.7, 0.7].forEach((off, i) => {
          const dir = { x: Math.cos(base + off), y: Math.sin(base + off) };
          later(0.1 + i * 0.1, () => extra(req, 'cleave', target.clone(), 0.75, { screenDir: dir, cut: cutThrough(at, dir) }));
        });
        break;
      }
    }
  };

  // Test hooks for headless checks and tuning.
  (window as unknown as Record<string, unknown>)['__wizard'] = {
    cast: (k: SpellKind, power = 0.5) => cast(k, { x: 1, y: 0.2 }, power),
    fusion,
    gesture: (k: SpellKind) => playGesture(k, (f) => tracker.inject(f)),
    toggleView: () => player.toggleView(),
    setMood: (m: SkyMood) => { lighting.setMood(m); syncMoodPills(m); },
    setPlanet: (p: PlanetId) => applyPlanet(p, true),
    warp: () => warpToNextPlanet(5),
    player, camera, props, chunks, spells, ground, gestures, renderer, scene, post, fx, creatures, lighting, monuments,
    slash: (x: number, y: number, dx: number, dy: number) => cast('cleave', { x: dx, y: dy }, 0.6, { x, y }),
    look: (yaw: number, pitch: number) => { player.yaw = yaw; player.pitch = pitch; },
    steer,
    tracker,
    teleport: (x: number, z: number) => { player.position.set(x, heightAt(x, z) + 1.5, z); },
    start: (hand: boolean) => begin(hand),
    pinResolution: (r: number | null) => pinResolution(r),
    resolution: () => dpr,
    quality: () => ({ preset: settings.quality, level: currentLevel().name, dpr, shadowEvery, bloom: post.bloom.enabled }),
    tracking: () => ({ running: tracker.running, inference: tracker.inference, delegate: tracker.delegate, inferences: tracker.inferences, inferMs: Math.round(tracker.inferMs * 10) / 10, latencyMs: Math.round(tracker.latencyMs) }),
  };

  addEventListener('resize', () => {
    renderer.setSize(innerWidth, innerHeight);
    post.resize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
  });

  // ---- loop ------------------------------------------------------------------
  let lastFrameMs = performance.now();
  const sparkle = new THREE.Color(1, 1.8, 3.2);
  const moteCol = new THREE.Color(1.4, 1.3, 0.7);
  const fireflyCol = new THREE.Color(2.4, 4.8, 1.4);
  const smokeCol = new THREE.Color(0.86, 0.88, 0.92);
  let menuCamBlend = 1;
  const menuCamPos = new THREE.Vector3();
  const menuCamLook = new THREE.Vector3();
  const menuCamQuat = new THREE.Quaternion();
  const menuCamMat = new THREE.Matrix4();
  let keyZenithHold = 0;
  let keyZenithHeld = false;
  let wasDrawingCut = false;
  let windmillShattered = false;
  let chimneyTimer = 0;
  let moteTimer = 0;
  let stepDustTimer = 0;
  let splashTimer = 0;
  let portalCooldown = 0;
  let frameCount = 0;
  const aimCheckDir = new THREE.Vector3();
  const sunWorldTmp = new THREE.Vector3();
  const petalCol = new THREE.Color(1.6, 1.15, 1.35);
  const dewCol = new THREE.Color(1.85, 2.35, 2.85);
  const CHARGE_COL = {
    cleave: new THREE.Color(0.7, 2.2, 4.0),
    fireball: new THREE.Color(4.2, 1.7, 0.35),
    push: new THREE.Color(1.9, 1.1, 3.8),
    meteor: new THREE.Color(4.0, 2.2, 0.45),
    zenith: new THREE.Color(5.0, 3.4, 0.6),
    bolt: new THREE.Color(1.1, 2.8, 5.5),
    blackhole: new THREE.Color(2.8, 1.0, 5.2),
    ...Object.fromEntries(TECHNIQUE_KINDS.map((k) => [k, new THREE.Color(...TECHNIQUES[k].glow)])),
  } as Record<SpellKind, THREE.Color>;
  // Graphics quality: a fixed preset, or Auto, which walks a ladder of levels from frame times.
  let dpr = MAX_DPR;
  let shadowEvery = 2;
  // Test hook: hold the render resolution fixed so a performance harness compares like with like.
  let pinnedDpr: number | null = null;
  const autoQuality = new AutoQuality();
  autoQuality.index = settings.autoLevel;
  const setDpr = (r: number): void => {
    if (Math.abs(r - dpr) < 1e-3) return;
    dpr = r;
    renderer.setPixelRatio(dpr);
    renderer.setSize(innerWidth, innerHeight);
    post.resize(innerWidth, innerHeight);
  };
  const currentLevel = (): QualityLevel => (settings.quality === 'auto' ? autoQuality.level : PRESETS[settings.quality]);
  const applyQuality = (): void => {
    const q = currentLevel();
    // Ultra supersamples on standard screens (the canvas has no MSAA); other levels never exceed the screen's ratio.
    const base = settings.quality === 'ultra' ? Math.min(2, Math.max(devicePixelRatio, 1.5)) : Math.min(q.dpr, devicePixelRatio);
    if (pinnedDpr === null) setDpr(Math.max(0.35, base * settings.renderScale));
    meadow.setDensity(q.grass);
    shadowEvery = q.shadowEvery;
    post.bloom.enabled = q.bloom;
    const sun = lighting.sun;
    if (sun.shadow.mapSize.x !== q.shadowSize) {
      sun.shadow.mapSize.set(q.shadowSize, q.shadowSize);
      sun.shadow.map?.dispose();
      (sun.shadow as { map: THREE.WebGLRenderTarget | null }).map = null;
      renderer.shadowMap.needsUpdate = true;
    }
  };
  const pinResolution = (r: number | null): void => {
    pinnedDpr = r;
    if (r === null) applyQuality(); else setDpr(r);
  };
  const adaptQuality = (raw: number): void => {
    if (document.hidden || pinnedDpr !== null || settings.quality !== 'auto') return;
    if (autoQuality.step(raw)) {
      applyQuality();
      settings.autoLevel = autoQuality.index;
      saveSettings(settings);
    }
  };
  applyQuality();
  const CUE_LABEL = {
    cleave: 'Pinch · Drag Wide to Slice',
    fireball: 'Point · Flick Fireball · Hold still for Red',
    push: 'Open Palm · Push Forward · Hold still for Infinity',
    meteor: 'Fist · Slam Down · Hold still for Black Flash',
    zenith: 'Peace · Charging Zenith',
    bolt: 'Horns · Flick Lightning · Hold still for Hollow Purple',
    blackhole: 'Thumbs Up · Opening Black Hole',
    ...Object.fromEntries(TECHNIQUE_KINDS.map((k) => [k, `${TECHNIQUES[k].name} · Keep Holding`])),
  } as Record<SpellKind, string>;
  /** Re-raises everything broken (the R key and Reverse Cursed Technique). */
  const restoreValley = (): void => {
    ground.reset(); props.resetAll(); spells.cancelCarves(); chunks.rebuild(); creatures.reset(); windmillShattered = false;
  };
  spells.onRestore = restoreValley;
  spells.playerPos = () => player.position;
  let fpsFrames = 0, fpsTime = 0;
  const frame = (): void => {
    const tMs = performance.now();
    const raw = Math.max(0, (tMs - lastFrameMs) / 1000);
    lastFrameMs = tMs;
    adaptQuality(raw);
    if (settings.showFps) {
      fpsFrames++;
      fpsTime += raw;
      if (fpsTime >= 0.5) {
        fpsEl.textContent = `${Math.round(fpsFrames / fpsTime)} FPS · ${currentLevel().name} · ${Math.round(dpr * 100)}%${handMode && tracker.inference ? ` · hands: ${tracker.inference}` : ''}`;
        fpsFrames = 0;
        fpsTime = 0;
      }
    }
    const dt = Math.min(raw, 1 / 20);
    const gdt = dt * fx.timeScale();
    now += dt;
    spells.beginFrame();
    if (comboQueue.length) {
      const due = comboQueue.filter((q) => q.t <= now);
      if (due.length) {
        comboQueue.splice(0, comboQueue.length, ...comboQueue.filter((q) => q.t > now));
        for (const q of due) q.run();
      }
    }
    {
      // While a combo starter is fresh, show what to cast next.
      const open = playing ? combos.open(now) : [];
      const text = open.map((o) => `${SPELL_INFO[o.combo.then].name} → ${o.combo.name}`).join(' · ');
      if (text !== comboHintText) {
        comboHintText = text;
        comboHint.textContent = text;
        comboHint.style.color = open[0]?.combo.colour ?? '';
        comboHint.classList.toggle('on', !!text);
      }
    }

    tracker.poll();
    if (calib.active) { calib.tick(tMs); renderCalib(tMs); }
    steer.flying = player.flying;
    if (playing && handMode) steer.update(tracker.other, tMs, dt);
    else if (steer.mode !== 'idle' || steer.forward || steer.yawRate || steer.lift) steer.reset();
    if (steer.mode === 'grab') lastSteerGrabMs = tMs;
    if (steer.takeDoubleTap() && playing && !calib.active) player.toggleFlight();
    player.handMove.strafe = steer.strafe;
    player.handMove.forward = steer.forward;
    player.handMove.lift = steer.lift;
    player.handLook.yaw = steer.yawRate;
    player.handLook.pitch = steer.pitchRate;
    if (playing) {
      if (input.wasPressed('KeyV')) toggleView();
      if (input.wasPressed('KeyT')) {
        const next = lighting.cycleMood();
        syncMoodPills(next);
        settings.mood = next;
        saveSettings(settings);
        sfx.chime(next === 'twilight' ? 0.82 : next === 'sunset' ? 1.05 : 1.2);
        const label = next === 'meadow' ? 'Sunlit Meadow' : next === 'sunset' ? 'Golden Sunset' : 'Enchanted Twilight';
        const col = next === 'meadow' ? '#8fd8ff' : next === 'sunset' ? '#ffae52' : '#c9a2ff';
        hud.banner(label, col);
      }
      if (input.wasPressed('KeyR')) {
        restoreValley();
        sfx.chime(1.25);
        fx.punch(0.22, 0.35, 0.12, 0.08, 0xb8eeff);
        hud.banner('Valley Restored', '#8fd8ff');
      }
      if (input.wasPressed('KeyM')) {
        sfx.toggleMute();
        syncSoundHint();
        hud.banner(sfx.muted ? 'Sound Muted' : 'Sound On', sfx.muted ? '#ff9f87' : '#8fd8ff');
      }
      if (input.wasPressed('KeyJ')) { tracker.swapHand(); pendingGestures.length = 0; offGestures.reset(); showHand(); hud.banner(`${tracker.castingHand} hand`); }
      if (input.wasPressed('KeyH')) {
        camSize = CAM_SIZES[(CAM_SIZES.indexOf(camSize) + 1) % CAM_SIZES.length]!;
        try { localStorage.setItem('wizard.camSize', camSize); } catch { /* ignore */ }
        if (camSize !== 'off') applyCamSize();
        showCam = camSize !== 'off';
        camWrap.classList.toggle('off', !showCam || !handMode);
        hud.banner(`camera ${({ s: 'small', m: 'medium', l: 'large', off: 'hidden' } as const)[camSize]}`);
      }
      const keyed: [string, SpellKind][] = [
        ['Digit1', 'cleave'], ['Digit2', 'fireball'], ['Digit3', 'push'],
        ['Digit4', 'meteor'], ['Digit6', 'bolt'], ['Digit7', 'blackhole'],
        ['KeyE', 'push'], ['KeyQ', 'meteor'], ['KeyG', 'bolt'], ['KeyB', 'blackhole'],
      ];
      for (const [code, k] of keyed) if (input.wasPressed(code)) cast(k, { x: Math.random() < 0.5 ? 1 : -1, y: (Math.random() - 0.5) * 0.8 }, 0.55);
      // Cursed techniques; hold Shift for full output.
      const full = input.keys.has('ShiftLeft') || input.keys.has('ShiftRight');
      for (const k of TECHNIQUE_KINDS) {
        if (!input.wasPressed(TECHNIQUES[k].keyCode)) continue;
        const power = full ? 1 : 0.55;
        cast(k, { x: Math.random() < 0.5 ? 1 : -1, y: (Math.random() - 0.5) * 0.6 }, power, { x: 0, y: 0 }, tierLabel(k, full ? 1 : 0.3));
      }

      // Hold 5 / F / Minus to levitate & charge Zenith, release to hurl (or quick-tap for auto buildup).
      const zenithKeyDown = input.keys.has('Digit5') || input.keys.has('KeyF') || input.keys.has('Minus');
      if (zenithKeyDown && hud.ready('zenith', now)) {
        keyZenithHeld = true;
        keyZenithHold = Math.min(1.5, keyZenithHold + dt);
      } else if (keyZenithHeld) {
        const held = keyZenithHold;
        keyZenithHeld = false;
        keyZenithHold = 0;
        const power = held < 0.22 ? 0.85 : Math.min(1, held / 1.4);
        cast('zenith', { x: 0, y: 1 }, power);
      }

      for (const c of input.takeClicks()) {
        if (c.button === 0) {
          if (c.drawn && c.fromNdc && c.toNdc) {
            const dx = (c.toNdc.x - c.fromNdc.x) * camera.aspect;
            const dy = -(c.toNdc.y - c.fromNdc.y);
            const len = Math.hypot(dx, dy);
            cast('cleave', len > 0.02 ? { x: dx / len, y: dy / len } : { x: 1, y: 0.1 }, Math.min(1, 0.5 + len * 0.8), c.fromNdc);
          } else {
            const len = Math.hypot(c.dx, c.dy);
            cast('cleave', len > 4 ? { x: c.dx / len, y: c.dy / len } : { x: 1, y: 0.15 }, Math.min(1, 0.35 + len / 120));
          }
        } else if (c.button === 2) cast('fireball', { x: 0, y: -1 }, 0.6);
        else if (c.button === 1) cast('bolt', { x: 0, y: 0 }, 0.7);
      }
    } else {
      input.takeClicks();
      keyZenithHeld = false;
      keyZenithHold = 0;
    }
    // Gesture dirs are already scaled by the webcam aspect; undo that here so cutThrough's viewport conversion yields the tracked swipe direction.
    for (const g of pendingGestures.splice(0)) {
      if (!playing) continue;
      if (g.to) {
        // A drawn cut: the plane goes exactly through both ends of the line on screen.
        const a = handToNdc(g.at), b = handToNdc(g.to);
        cast(g.spell, { x: (b.x - a.x) * camera.aspect, y: -(b.y - a.y) }, g.power, a);
      } else cast(g.spell, { x: g.dir.x / gestures.aspect * camera.aspect, y: g.dir.y }, g.power, handToNdc(g.at), g.label);
    }

    // Two-hand seals: both hands' detailed poses together (a pinching movement hand is the joystick, never a seal).
    {
      const offFree = !!tracker.other && steer.mode !== 'grab' && tMs - lastSteerGrabMs > 450;
      const both = playing && handMode && !!handFrame && offFree && !calib.active;
      const pts = (f: HandFrame | null): { x: number; y: number }[] | null => f ? f.image.map((q) => ({ x: q.x * gestures.aspect, y: q.y })) : null;
      const moving = Math.max(gestures.state.speed, offGestures.state.speed) > 2.6;
      const seal = fusion.update(tMs, dt, both ? gestures.state.handPose : null, both ? offGestures.state.handPose : null, pts(handFrame), pts(tracker.other), moving);
      gestures.fusionPending = offGestures.fusionPending = fusion.pending;
      if (seal) {
        gestures.cancelHolds();
        offGestures.cancelHolds();
        cast(seal.spell, { x: 0, y: -1 }, seal.power, { x: 0, y: 0 }, seal.label);
      }
    }

    // The cut being drawn (hand pinch OR mouse hold-drag) engages precision Cleave time-slow!
    const handDraw = playing ? gestures.state.draw : null;
    const mouseCut = playing ? input.mouseCut : null;
    if (handDraw) {
      const px = (p: { x: number; y: number }): { x: number; y: number } => { const n = handToNdc(p); return { x: (n.x + 1) / 2 * innerWidth, y: (1 - n.y) / 2 * innerHeight }; };
      hud.drawCut(px(handDraw.from), px(handDraw.to));
    } else if (mouseCut) {
      hud.drawCut(mouseCut.from, mouseCut.to);
    } else {
      hud.drawCut(null);
    }
    const drawingCut = !!(handDraw || mouseCut);
    if (drawingCut !== wasDrawingCut) {
      wasDrawingCut = drawingCut;
      sfx.timeSlow(drawingCut);
    }
    fx.setSlowMo(drawingCut ? 1 : 0);

    // Interactive Zenith solar charge (from Peace hand gesture OR holding 5/F/- key).
    const keyZenithCharge = keyZenithHeld && keyZenithHold > 0.14 ? Math.min(1, (keyZenithHold - 0.14) / 1.3) : 0;
    const zenithCharge = playing ? Math.max(gestures.state.zenithCharge, offGestures.state.zenithCharge, keyZenithCharge) : 0;
    player.setZenithCharge(zenithCharge);
    fx.setSolarGlow(zenithCharge);

    steer.aspect = gestures.aspect;
    hud.stick(handMode && playing && steer.mode === 'grab', steer.stick.x, steer.stick.y);

    // Player moves in real-ish time during precision Cleave aim (only world slows!).
    player.update(drawingCut ? dt * 0.45 : gdt, playing ? input : null, playing && input.locked);
    if (player.flying) {
      // A faint arcane trail behind a fast flight.
      const v = player.velocity.length();
      flyTrail -= dt;
      if (v > 9 && flyTrail <= 0) {
        flyTrail = 0.05;
        fx.sparks(player.feet().addScaledVector(player.velocity, -0.04), new THREE.Color(1.2, 1.5, 2.8), 2, 1.2, 0.16, 0);
      }
    }
    physics.step(gdt, () => {});
    props.update(gdt, player.position);
    chunks.update(gdt);
    coolCuts(gdt);
    spells.update(gdt);
    fx.update(dt, gdt, camera);
    post.impact.uniforms['uTravel']!.value = player.updateCamera(camera, dt, fx.shakeOffset, fx.shakeRot, fx.fov());
    // Smooth cinematic aerial sweep across the sunlit valley while on the title screen, swooping into the wizard on Play!
    menuCamBlend += ((playing ? 0 : 1) - menuCamBlend) * (1 - Math.exp(-dt * (playing ? 5.5 : 2.8)));
    if (menuCamBlend > 0.002) {
      const a = now * 0.11;
      const sx = Math.sin(a) * 26 - 2;
      const sz = 28 + Math.cos(a * 0.7) * 8;
      menuCamPos.set(sx, heightAt(sx, sz) + 9.2 + Math.sin(a * 1.3) * 1.4, sz);
      menuCamLook.set(-4 + Math.sin(a * 0.6) * 10, heightAt(-4, -10) + 3.8, -10);
      menuCamMat.lookAt(menuCamPos, menuCamLook, camera.up);
      menuCamQuat.setFromRotationMatrix(menuCamMat);
      const b = menuCamBlend * menuCamBlend * (3 - 2 * menuCamBlend);
      camera.position.lerp(menuCamPos, b);
      camera.quaternion.slerp(menuCamQuat, b);
      if (menuCamBlend > 0.5) player.root.visible = true;
    }
    lighting.setEventFog(fx.fogBoost, fx.fogTint, fx.fogBlend);
    lighting.follow(player.position);
    lighting.tick(camera, dt);
    // Project sun direction to screen UV for volumetric crepuscular god-rays!
    camera.getWorldDirection(aimCheckDir);
    const sunDot = aimCheckDir.dot(lighting.sunDir);
    const sunVis = lighting.planet === 'aether' || lighting.mood === 'twilight'
      ? Math.max(0, sunDot - 0.15) * 0.35
      : Math.max(0, Math.min(1, (sunDot - 0.05) * 1.45));
    sunWorldTmp.copy(camera.position).addScaledVector(lighting.sunDir, 400).project(camera);
    (post.impact.uniforms['uSunScreen']!.value as THREE.Vector2).set(sunWorldTmp.x * 0.5 + 0.5, sunWorldTmp.y * 0.5 + 0.5);
    post.impact.uniforms['uSunVis']!.value = sunVis;
    // Keep grass & stream lighting synchronized live with Sunset / Twilight sky shifts!
    field.uSunDir.value.copy(lighting.sunDir);
    field.uSunColour.value.copy(lighting.sun.color).multiplyScalar(lighting.sun.intensity / Math.PI);
    field.uSkyColour.value.copy(lighting.hemi.color).multiplyScalar(lighting.hemi.intensity / Math.PI);
    field.uGroundColour.value.copy(lighting.hemi.groundColor).multiplyScalar(lighting.hemi.intensity / Math.PI);
    stream.material.uniforms['uSunDir']!.value.copy(lighting.sunDir);
    stream.material.uniforms['uSunColour']!.value.copy(field.uSunColour.value);
    natureTime.value += gdt;
    stream.material.uniforms['uTime']!.value += gdt;
    sfx.setListener(camera.position);

    // Live Zenith sun orb overhead + giant rotating golden magic circle on the ground!
    if (zenithCharge > 0.02) {
      const target = aimTarget(new THREE.Vector3());
      const sunOrigin = player.firstPerson
        ? camera.position.clone().add(camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(9)).add(new THREE.Vector3(0, 4.8, 0))
        : player.position.clone().add(new THREE.Vector3(0, 6.2 + zenithCharge * 3.5, 0));
      spells.updateZenithPreview(zenithCharge, sunOrigin, target, dt);
    } else {
      spells.updateZenithPreview(0, player.position, player.position, dt);
    }

    // Spin windmill sails while intact; snap all 4 sails off into tumbling physics chunks when the tower breaks!
    if (town.windmillRotor) {
      const intact = chunks.hasIntact(town.windmillTowerName);
      if (intact) {
        town.windmillRotor.visible = true;
        windmillShattered = false;
        town.windmillRotor.rotation.z -= gdt * 0.65;
      } else if (!windmillShattered) {
        windmillShattered = true;
        town.windmillRotor.visible = false;
        const sailCol = new THREE.Color(0.86, 0.78, 0.62);
        // Spawn each of the 4 sail arms (children 1..4) as its own tumbling physics chunk!
        for (let i = 1; i < town.windmillRotor.children.length; i++) {
          const arm = town.windmillRotor.children[i]!;
          const vel = new THREE.Vector3((Math.random() - 0.5) * 9, 4 + Math.random() * 5, 3 + Math.random() * 5);
          const ang = new THREE.Vector3((Math.random() - 0.5) * 6, (Math.random() - 0.5) * 6, (Math.random() - 0.5) * 8);
          chunks.spawnObject(arm, 'wood', sailCol, vel, ang);
        }
      }
    }
    const nightFactor = lighting.planet === 'aether' || lighting.mood === 'twilight' ? 1 : lighting.planet === 'mars' || lighting.mood === 'sunset' ? 0.55 : 0;
    town.updateAmbience(now, nightFactor, chunks.hasIntact('stone tower'));
    life.update(gdt);
    const portalDist = Math.hypot(player.position.x - monuments.portalPos.x, player.position.z - monuments.portalPos.z);
    if (portalCooldown > 0) portalCooldown = Math.max(0, portalCooldown - dt);
    monuments.setPortalProximity(portalCooldown > 0 ? 0 : Math.max(0, 1 - portalDist / 16));
    monuments.update(now, gdt);
    if (playing) {
      spells.checkHoleWalkIn(player.position);
      if (portalCooldown <= 0 && portalDist < 3.8 && !warping) {
        portalCooldown = 4.5;
        warpToNextPlanet(6, true);
      }
    }
    creatures.update(gdt, player.position, player.horizSpeed(), spells.blackHolePos());

    // Stream wading splashes (with glistening camera lens droplets!) OR meadow sprint footstep dust!
    const inStream = streamInfo(player.position.x, player.position.z).d < STREAM_HALF_WIDTH + 0.3;
    if (player.grounded && inStream && player.horizSpeed() > 1.2) {
      splashTimer += gdt;
      if (splashTimer > (player.horizSpeed() > 5.5 ? 0.14 : 0.28)) {
        splashTimer = 0;
        const foot = player.feet().add(new THREE.Vector3(0, 0.14, 0));
        sfx.splash(player.horizSpeed() > 5.5 ? 0.55 : 0.32, foot);
        fx.splashLens(0.95);
        for (let k = 0; k < 10; k++) {
          fx.glow.spawn({
            pos: foot.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.45, 0.1, (Math.random() - 0.5) * 0.45)),
            vel: new THREE.Vector3((Math.random() - 0.5) * 2.8, 3.2 + Math.random() * 3.4, (Math.random() - 0.5) * 2.8),
            life: 0.46, size: 0.12, sizeEnd: 0.02, colour: dewCol, gravity: 13, drag: 0.6,
          });
        }
        for (let k = 0; k < 5; k++) {
          fx.smoke.spawn({
            pos: foot.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.4, 0, (Math.random() - 0.5) * 0.4)),
            vel: new THREE.Vector3((Math.random() - 0.5) * 2.2, 2.5 + Math.random() * 2.5, (Math.random() - 0.5) * 2.2),
            life: 0.48, size: 0.22, sizeEnd: 0.5, colour: new THREE.Color(0.86, 0.96, 1), alpha: 0.65, gravity: 11, drag: 1.2,
          });
        }
      }
    } else if (player.grounded && player.horizSpeed() > 6.2) {
      stepDustTimer += gdt;
      if (stepDustTimer > 0.16) {
        stepDustTimer = 0;
        const foot = player.feet().add(new THREE.Vector3((Math.random() - 0.5) * 0.3, 0.08, (Math.random() - 0.5) * 0.3));
        fx.smoke.spawn({ pos: foot, vel: new THREE.Vector3((Math.random() - 0.5) * 0.9, 0.6, (Math.random() - 0.5) * 0.9), life: 0.75, size: 0.35, sizeEnd: 0.95, colour: new THREE.Color(0.65, 0.58, 0.45), alpha: 0.28, gravity: -0.2, drag: 2.2 });
      }
    }

    // Gentle storybook chimney smoke & sunlit meadow pollen / blossom / twilight fireflies.
    chimneyTimer += gdt;
    if (chimneyTimer > 0.28) {
      chimneyTimer = 0;
      for (const ch of town.chimneys) {
        fx.smoke.spawn({
          pos: ch.clone().add(new THREE.Vector3((Math.random() - 0.5) * 0.3, 0, (Math.random() - 0.5) * 0.3)),
          vel: new THREE.Vector3(0.45 + Math.random() * 0.25, 1.3 + Math.random() * 0.4, -0.25),
          life: 3.4,
          size: 0.65,
          sizeEnd: 2.3,
          colour: smokeCol,
          alpha: 0.22,
          gravity: -0.15,
          drag: 0.3,
        });
      }
    }
    moteTimer += gdt;
    const isTwilight = lighting.mood === 'twilight';
    if (moteTimer > (isTwilight ? 0.06 : 0.095)) {
      moteTimer = 0;
      const mp = player.position.clone().add(new THREE.Vector3((Math.random() - 0.5) * 32, Math.random() * 5 - 0.5, (Math.random() - 0.5) * 32));
      mp.y = Math.max(mp.y, heightAt(mp.x, mp.z) + 0.38);
      const rM = Math.random();
      const isDew = !isTwilight && rM < 0.38;
      const isPetal = !isTwilight && rM >= 0.38 && rM < 0.62;
      fx.glow.spawn({
        pos: mp,
        vel: isPetal
          ? new THREE.Vector3(1.1 + Math.random() * 0.6, -0.35 - Math.random() * 0.25, -0.4 + Math.random() * 0.5)
          : isDew
            ? new THREE.Vector3((Math.random() - 0.5) * 0.4, -0.15 + Math.random() * 0.35, (Math.random() - 0.5) * 0.4)
            : new THREE.Vector3((Math.random() - 0.5) * (isTwilight ? 1.4 : 0.7), 0.25 + Math.random() * 0.45, (Math.random() - 0.5) * (isTwilight ? 1.4 : 0.7)),
        life: isDew ? 1.6 + Math.random() * 0.9 : 2.6 + Math.random() * 1.4,
        size: isTwilight ? 0.22 : isDew ? 0.085 : isPetal ? 0.14 : 0.11,
        sizeEnd: 0,
        colour: isTwilight ? fireflyCol : isDew ? dewCol : isPetal ? petalCol : moteCol,
        drag: 0.4,
      });
    }

    // Live Guardian boss HP bar & reactive crosshair aim feedback!
    const gs = creatures.guardianStatus();
    hud.setBoss(playing && gs.awake, gs.hp);
    if (playing) {
      camera.getWorldDirection(aimCheckDir);
      const cAim = creatures.aimQuery(camera.position, aimCheckDir, 52);
      if (cAim) {
        hud.setTarget(cAim);
      } else {
        ray.origin = { x: camera.position.x, y: camera.position.y, z: camera.position.z };
        ray.dir = { x: aimCheckDir.x, y: aimCheckDir.y, z: aimCheckDir.z };
        const hit = physics.world.castRay(ray, 46, true, undefined, undefined, player.collider);
        const hitBody = hit ? physics.bodyOfCollider(hit.collider.handle) : undefined;
        hud.setTarget(hitBody && (hitBody.kind === 'prop' || hitBody.kind === 'chunk') ? 'hit' : '');
      }
    } else {
      hud.setTarget('');
    }

    field.uTime.value += gdt;
    field.uCenter.value.set(camera.position.x, camera.position.z);
    field.uPlayer.value.copy(player.feet());

    const { state: st, frame: castFrame } = activeHand();
    // A held pose shows its technique once the hold is well under way; a forming seal outranks both.
    const sealing = handMode && playing && fusion.spell !== null && (fusion.charging || fusion.progress > 0.12) ? fusion.spell : null;
    const techShown = handMode && castFrame && st.techSpell && (st.techCharging || st.techProgress > 0.3) ? st.techSpell : null;
    const charge = Math.max(zenithCharge, Math.min(1, st.speed / 8 + Math.max(0, st.growth) / 3), techShown ? st.techProgress : 0);
    const readySpell: SpellKind | null = zenithCharge > 0.02 ? 'zenith' : drawingCut ? 'cleave' : sealing ?? techShown ?? (handMode && castFrame ? st.readySpell : null);
    player.setStaffSpell(readySpell);
    fpStaff.update(
      dt,
      player.view.value > 0.45,
      player.yaw,
      player.pitch,
      player.horizSpeed(),
      player.grounded,
      player.landKick,
      readySpell,
      charge,
      drawingCut,
      zenithCharge,
    );
    magicHand.update(castFrame, st.pose, charge, player.firstPerson && handMode, camera, dt);
    if (readySpell && (magicHand.visible() || player.view.value > 0.5) && Math.random() < dt * (24 + charge * 40)) {
      const emitAt = magicHand.visible()
        ? (readySpell === 'fireball' || readySpell === 'bolt' ? magicHand.tipWorld(8) : magicHand.palmWorld())
        : fpStaff.tipWorld();
      fx.glow.spawn({
        pos: emitAt.clone().add(randomInSphere(new THREE.Vector3(), 0.04)),
        vel: randomInSphere(new THREE.Vector3(), 0.35).add(new THREE.Vector3(0, 0.25, 0)),
        life: 0.28 + Math.random() * 0.18,
        size: 0.045 + charge * 0.04,
        sizeEnd: 0,
        colour: CHARGE_COL[readySpell],
        drag: 2.2,
      });
    } else if (magicHand.visible() && charge > 0.45) {
      const tip = magicHand.tipWorld(8);
      fx.glow.spawn({ pos: tip, vel: randomInSphere(new THREE.Vector3(), 0.4), life: 0.3, size: 0.04, sizeEnd: 0, colour: sparkle, drag: 2 });
    }
    const sealCue = sealing
      ? fusion.charging
        ? `${tierLabel(sealing, fusion.charge) ?? SPELL_NAME(sealing)} · Release to Unleash`
        : `${SPELL_NAME(sealing)} · Hold Both Hands`
      : null;
    const techCue = techShown
      ? st.techCharging
        ? `${tierLabel(techShown, st.techCharge) ?? SPELL_NAME(techShown)} · Release or Flick to Unleash`
        : CUE_LABEL[techShown]
      : null;
    const cue = zenithCharge > 0.02
      ? 'Zenith · Release to Hurl Sun'
      : st.blackHoleCharge > 0.04
        ? 'Black Hole · Keep Holding 👍'
        : drawingCut
          ? 'Cleave · Drag Wide & Release'
          : sealCue ?? techCue ?? (spells.blackHolePos()
            ? 'Black Hole Open · Force Push (🖐 / E) or Walk In to Warp!'
            : portalDist < 19 && portalCooldown <= 0
              ? 'Ancient Dimensional Stargate · Step Inside to Shift Worlds!'
              : handMode && castFrame && st.readySpell
                ? CUE_LABEL[st.readySpell]
                : null);
    const ringCharge = zenithCharge > 0.02 ? zenithCharge
      : st.blackHoleCharge > 0.04 ? st.blackHoleCharge
        : drawingCut ? 1
          : sealing ? (fusion.charging ? fusion.charge : fusion.progress)
            : techShown ? (st.techCharging ? st.techCharge : st.techProgress)
              : (handMode && castFrame ? st.primeProgress : 0);
    hud.setPoseFeedback(readySpell, ringCharge, cue);
    overlay.otherHand = tracker.otherHandVisible;
        if (handMode && showCam) overlay.draw(handFrame, gestures.state, tMs, tracker.other, steer.mode, steer.anchor, steer.knob, offGestures.state);
    hud.update(now);

    fx.glow.setViewportHeight(renderer.domElement.height);
    fx.smoke.setViewportHeight(renderer.domElement.height);
    // Amortize shadow map renders across frames (every 2nd by default; the quality level sets the cadence).
    if (frameCount++ % shadowEvery === 0) renderer.shadowMap.needsUpdate = true;
    chunks.draw();
    post.composer.render(dt);
    input.endFrame();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch((e: unknown) => {
  console.error(e);
  const l = document.getElementById('loading');
  if (l) l.querySelector('span')!.textContent = `Could not start: ${e instanceof Error ? e.message : String(e)}`;
});
