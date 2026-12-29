# Wizard

A wizard game you play with your hand. Raise your hand to the webcam and cast spells in a Three.js world. Hand tracking runs in the browser with Google's MediaPipe Hand Landmarker; physics is Rapier.

If you enjoy the game or find the code useful, please [star the repository](https://github.com/marginsystems/wizard-game): it helps other players and developers find it.

## Run it

```bash
npm install
npm run dev
```

Open http://localhost:8793, pick **Play with hand tracking**, and allow the camera.

`npm install` also downloads the MediaPipe hand model into `public/mediapipe/`, so hand tracking works offline. If that download fails, the game loads the model online instead.

### Windows desktop app

```bash
npm run desktop    # build and run the game in its own window
npm run dist:win   # build the installer and portable exe into release/
```

`release/ManaRealistic-Setup-<version>.exe` installs the game with a Start-menu entry; `release/ManaRealistic-Portable-<version>.exe` runs without installing. Both run fully offline. The app:
- prefers the discrete GPU
- grants the webcam without a prompt
- starts maximized; F11 toggles fullscreen and Ctrl+Shift+I opens DevTools

The exes are unsigned, so Windows SmartScreen may ask you to confirm (More info → Run anyway).

## Spells

| Spell | Gesture | Key |
| --- | --- | --- |
| Cleave | Pinch & drag a line in time-slow, release to slice (or fast open-hand chop) | 1 / hold & drag left click |
| Fireball | Point an index finger and flick forward: blasts through walls | 2 / right click |
| Force Push | Push an open palm at the camera: telekinetic shockwave | 3 / E |
| Meteor | Make a fist and slam it down: digs a crater, throws everything around | 4 / Q |
| Zenith | Hold a Peace sign ✌ to levitate & summon a blazing sun over a golden sigil, release to hurl | 5 / F / - (hold & release) |
| Lightning | Horns sign 🤘 (index & pinky) and flick: branching chain lightning bolt | 6 / G / middle click |
| Black Hole | Hold a thumbs-up 👍: opens a singularity; Force Push it or walk in to warp planets | 7 / B |

### Cursed techniques (Jujutsu Kaisen)

Holding a pose **still** casts its technique; moving the same pose still casts the spell above (hold a point for Red, flick it for a Fireball). Techniques marked *charge* keep charging after they start (the reticle ring fills through three tiers): change the pose, flick, or lower the hand to unleash. Hold Shift with the key for full output.

| Technique | Gesture (hold still) | Key |
| --- | --- | --- |
| Reversal: Red (charge) | Point ☝: a crimson star that blasts everything away | Z |
| Lapse: Blue (charge) | L-sign (index + thumb out): drags everything into a crushing point | X |
| Hollow Purple (charge) | Horns 🤘, spider, or an OK sign 👌: erases a path through the valley | C |
| Infinity | Open palm 🖐: a barrier that stops anything flying at you in mid-air | I |
| Black Flash (charge) | Fist ✊: a black-and-crimson space distortion where the blow lands | K |
| Six Eyes (charge) | Three fingers up: the world slows and everything nearby is lifted | L |
| Reverse Cursed Technique | Shaka 🤙: restores the valley (like R) | U |
| Dismantle | Vulcan split 🖖: three slashes that cut what they pass | Y |
| Cleave (Hachi) | Middle + ring up: carves whatever is under the crosshair apart | N |
| Domain: Unlimited Void | Crossed index & middle 🤞 | O |

Two-hand seals (hand tracking, movement hand not pinching):

| Seal | Both hands | Key |
| --- | --- | --- |
| 200% Hollow Purple (charge) | Point + L-sign, point + three fingers, or L-sign + open palm | 8 |
| Domain: Malevolent Shrine | Horns + horns (or spider) | 9 |
| Piercing Blood | Open palms pressed together | P |
| Black Flash Barrage | Fist + fist | = |
| Divine Flame: Fuga (charge) | Thumbs-up + thumbs-up, or L-sign + L-sign | 0 |
| Unlimited Hollow Nuke (charge) | Spider + spider | [ |
| Black Hole Rift | Shaka + shaka, or pinky + pinky | ] |
| Domain: Unlimited Void | Peace + peace (or crossed fingers on either hand) | O |
| Zenith | Three fingers + three fingers | 5 |

### Combos

Cast a second spell soon after the first and the pair adds an extra effect on top of both. Gestures, keys and the mouse all count. While a combo is open, a hint under the crosshair shows what to cast next. A finished combo doesn't start another.

| Combo | First, then | Within | Extra effect |
| --- | --- | --- | --- |
| Firestorm | Fireball, Force Push | 1.6 s | Four more fireballs fan out |
| Thunderfall | Lightning, Meteor | 1.8 s | Two more meteors fall beside the target, then lightning strikes each |
| Supernova | Zenith, Black Hole | 3.2 s | A big arcane nova at the hole, then three more around it |
| Shockwave | Meteor, Force Push | 2.0 s | An arcane nova bursts out from you |
| Storm Blade | Cleave, Lightning | 1.4 s | Three more bolts strike along the view |
| Tri-Slash | Force Push, Cleave | 1.4 s | Two more blades cut at about 40° to yours |

The combos are defined in `src/combos.ts`.

WASD to move, Shift to run, Space to jump, V switches first and third person (with stylized first-person wizard staff), R rebuilds the valley and fills the craters, M turns sound on.

Movement has momentum (speed builds into a sprint, brakes firmly, turns around fast) and the wizard leans into turns. Space again in mid-air for a magic double jump; tap Space for a short hop or hold it for full height. Jumps still count just after running off a ledge and when pressed just before landing. Left Alt (or double-tap W/A/S/D) dashes, once more in mid-air, with a 0.75 s cooldown. Hard landings kick up dust and dip the camera.

**Flying:** Tab takes off or stops flying.
- W/S fly toward or away from where you look. A view within about 11° of level flies level.
- A/D strafe, Space climbs, Shift flies fast (22 m/s instead of 10).
- Alt (or double-tap W/A/S/D) boosts along the view.
- Fly into the ground to land. Stopping in mid-air drifts down slowly.
- With hand tracking, pinch the movement hand twice quickly to take off or land. The joystick steers as usual; while flying, pull the pinch toward the camera to climb and push it away to sink.
- Flight tops out 90 m above the ground. Zenith charged in flight never pulls you lower.

### Settings

**Settings** on the title screen (Esc in game) holds:
- **Graphics:** Auto, Low, Medium, High or Ultra. Auto watches the frame rate: below about 50 FPS it steps down through seven levels (resolution first, then grass density, shadow detail and update rate, then bloom). Above about 70 FPS it climbs back up. It remembers where it settled for next time.
- **Resolution:** a 50–100% slider on top of any preset.
- **Show FPS:** a corner readout of the frame rate, quality level and render resolution.
- **Hand tracking:** where MediaPipe runs.
  - **Background:** a Web Worker, so detection never stalls a frame.
  - **Main thread:** between frames.
  - **Auto (default):** measures the background worker the first time tracking starts and keeps it only if it detects at least about 15 frames a second. Otherwise it moves to the main thread and remembers that for this PC. On integrated graphics, the worker's GPU work runs behind the game's, so the main thread usually wins there.
- **Hand calibration:** fits the gesture limits to your hand, camera and casting speed. **Calibrate** starts the camera and walks you through five steps with your casting hand. Nothing casts while it runs.
  1. **Open palm:** hold all five fingers spread, still.
  2. **Pinch:** hold your thumb and index fingertips together, still.
  3. **Flick:** point and flick three times.
  4. **Slam:** slam a fist down three times.
  5. **Push:** push an open palm toward the camera three times.

  Steps 1 and 2 set where a pinch closes and opens, for casting and for the movement-hand joystick. Steps 3–5 set the speeds that cast Fireball and Lightning, Meteor, and Force Push, to about half of your usual motion. Every value stays within a safe range around the default.

  **Skip step** keeps a step's current value. A step also skips itself after 25 seconds, counting only while your hand is in view. The last screen compares old and new values; **Save** keeps them and **Cancel** (or Esc) discards them. **Use defaults** clears the calibration. **Reset to defaults** leaves it alone.
- **Volumes:** master, effects, and music & ambience.
- **Mouse sensitivity.**

Everything is saved in the browser (or the desktop app), along with the sky mood, the first/third-person view, the casting hand, the webcam size and mute.

Tracking follows only your right hand, so the other one can hold a mic. If your camera mirrors its own feed and it follows the wrong hand, press J to swap (remembered in the browser).

## Layout

- `src/hand/`: webcam tracking (`tracker.ts`, with `landmark-worker.ts` for background inference), gesture rules (`gestures.ts`), per-player calibration (`calibration.ts`), the webcam inset, and a synthetic hand for testing (`window.__wizard.gesture('cleave')`).
- `src/spells.ts`: the web spells.
- `src/techniques.ts`: the cursed techniques' names, keys, pose bindings and two-hand seals; `src/jjk.ts`: their effects.
- `src/slice.ts`: exact plane cutting. Triangles crossing the plane are clipped with every attribute interpolated, and each cut face gets a cap that glows and cools.
- `src/chunks.ts`: everything breakable after it first breaks. Buildings are one mesh each, fixed until cut; a cut leaves the grounded stump standing and slides the loose part off; explosions carve a box out and shatter it; big pieces crumble when they land hard, then sink away. Every piece can be cut again.
- `src/destructibles.ts`: the props (barrels, crates, fences) and where they stand; their pieces become chunks.
- `src/world/ground.ts`: craters. The terrain mesh, its colours, the grass field and a tiled physics collider are updated in place.
- `src/world/`: the valley. `terrain.ts` (spawn rise, stream channel, paths, ground colour), `grass.ts` (instanced grass and flower drifts that wrap around the camera), `sky.ts` (painted sky dome, clouds, haze, far mountains, lights), `water.ts` (the stream), `nature.ts` and `scatter.ts` (Quaternius trees, bushes, flowers and rocks), `town.ts` (cottage, stone house, stone tower and well).
- `src/fx/`: particles, screen shake, hitstop, bloom and the impact pass.
- `src/settings.ts`: saved settings, graphics quality levels, and the Auto quality tuner.
- `desktop/main.cjs`: the Electron shell for the Windows app (serves `dist/` from `app://`, GPU flags, camera permission).

## Credits

Trees, bushes, flowers, ferns, rocks and pebbles in `public/assets/nature` are from Quaternius' [Stylized Nature MegaKit](https://quaternius.com/packs/stylizednaturemegakit.html) (free Standard version, CC0 1.0; see `LICENSE-Quaternius.txt` there). The glTF files are unchanged except that normal maps were dropped and textures downscaled to 512 or 1024 px.

The path and riverbank use the colour and OpenGL normal maps from [Rocky Trail 02 by Amal Kumar, Poly Haven](https://polyhaven.com/a/rocky_trail_02), CC0 1.0.

The grass shading follows SimonDev's [Quick_Grass](https://github.com/simondevyoutube/Quick_Grass) (MIT License, Copyright (c) 2023 simondevyoutube): curved multi-segment blades, normals rounded across the blade and blended toward the sky, wrap lighting, back-scatter, and view-space thickening of edge-on blades.

The other 3D models in `public/assets` come from Movement Lab's kits: CC0 1.0 or made for that project (Quaternius rig and animations, MakeHuman clothing, ambientCG and Poly Haven sources). The trim atlas texture is CC0. Sound effects, the meadow ambience and the music in `public/assets/audio` were generated with the ElevenLabs sound effects and music APIs. If a sound effect fails to load, the game falls back to WebAudio synthesis; the ambience and music have no synthesized fallback and stay silent if their file fails to load.
