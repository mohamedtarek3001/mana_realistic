# Jujutsu Kaisen: Six Eyes & Limitless 3D HD — Panda3D GLSL CV Sorcerer Emulator (`jujutsu-kaisen` Branch)

A **1600x900 / 1080p HD OpenGL 3D First-Person Jujutsu Kaisen Sorcerer Emulator** built with **Panda3D**, custom **GLSL 150 Shaders**, **GPU HDR Bloom**, **2048x2048 Real-Time Shadow Mapping**, and **2-Hand MediaPipe CV (`num_hands=2`)**.

- **Satoru Gojo's Full Limitless & Six-Eyes Kit**:
  - **Lapse: Blue (`[1]` — `L-Sign`)**: Spawns a roaring azure negative-space sphere that **gravitationally drags Cursed Spirits and debris inward** before imploding!
  - **Reversal: Red (`[2]` — `Index Point`)**: Condenses a glowing crimson star directly on Gojo's **index fingertip**, then fires a Mach shockwave that blasts curses violently down Shibuya Avenue!
  - **Hollow Technique: Purple (`[E]` — `Gojo 👌 Pinch-Flick` or `[B]` — `2-Hand Point [Red] + L-Sign/Palm [Blue]`)**: Watch **spinning Blue (left) and Red (right) orbs orbit and collide** between Gojo's bare hands into **Imaginary Mass: Hollow Purple**, carving a glowing violet erasure trench straight through terrain and curses!
  - **Neutral Limitless: Infinity (`[3]` — `Open Palm`)**: Asymptotically divides space so incoming Cursed Spirits slow to a halt mid-air and take zero-damage knockback!
  - **Domain Expansion: Unlimited Void (`[5]` 1-Hand Taishakuten Mudra / `[V]` Dual Mudra)**: Transforms the entire 3D Shibuya Curtain sky into Gojo's **cosmic black-hole event horizon & starfield** (`u_domain_void`) while paralyzing all Cursed Spirits in infinite sensory overload!
- **Pitch-Black & Crimson 3D Fractal Black Flash (`electricity_vfx.py`)**: Custom GLSL 150 midpoint-displacement 3D spatial cracks with a **pitch-black core and blazing crimson-red corona** (`黒閃 — Kokusen`), alongside **Hollow Purple** violet lightning & **Kashimo's Mythical Beast Amber** bolts!
- **Shibuya Cursed Veil (`帳 — Tobari`) & Jujutsu High 3D World (`panda_world.py`)**: Wet slate-asphalt Shibuya Avenue with yellow/white lane markings, vermilion **Torii Gate**, **5-story Jujutsu High Pagoda**, neon Shibuya high-rise towers, cherry-blossom **Sakura trees**, conductive **Cursed Veil Pylons**, and 8 Special-Grade / Disaster Cursed Spirit archetypes (**Jogo, Hanami, Dagon, Mahito, Finger Bearer, Eight-Handled Mahoraga**, etc.).

## 23 Unlimited Cursed & Arcane Valley Spells (JJK + `game_web` Combined!)

Press **`[M]`** or **`[TAB]`** anytime in-game to open the **Illustrated Compendium & Live Mudra Trainer** (`ALL`, `GOJO`, `SUKUNA`, `YUJI`, `ARCANE`, `CHARGEABLE`)!

### 7 Newly Added `game_web` Arcane Valley Spells & Skills (`[7]–[0], [U], [J], [O]`, Drag LMB)
| Key | Hand Gesture / Skill | Technique | Effect |
|---|---|---|---|
| **`[7]` / Drag LMB** | **Trident (`3` Fingers) / Hold & Drag LMB** | **Arcane Cleave** | Enters **Bullet-Time Slow-Mo**, slices 3D trees, monuments & cottages cleanly along an exact 3D plane with glowing cooling cut-caps, shears sheep wool, and carves a **72m glowing cyan canyon trench**! |
| **`[8]` ★** | **Shaka (`Thumb + Pinky`)** | **Solar Fireball** | Boiling FBM magma sphere with smoke & ember wake, scorch crater, and stream water-spray fountain! |
| **`[9]` ★** | **Arcane Conduit (`Pinky`)** | **Chain Lightning** | Flickering forked 3D bolt jumping across 3 nearby targets, energizing pylons & electro-poofing sheep! |
| **`[0]`** | **Dual Shaka (`2 Hands`)** | **Black Hole Rift** | Relativistic event horizon + swirling GLSL accretion disk; **walk into it or fire Force Push `[J]` into it to warp across 3 Planets**! |
| **`[U]` ★** | **Dual Trident (`2 Hands`)** | **Zenith: Solar Sun** | **Levitates you skyward** while growing a miniature Sun overhead & a giant rotating golden hexagram sigil below, then hurls it down! |
| **`[J]`** | **Push Open Palm at Camera** | **Force Push** | Triple telekinetic shockwave rings + hexagram sigil; hurls curses & triggers Black Hole Planet Warps! |
| **`[O]`** | **Slam Fist Downward** | **Arcane Meteor** | Drops a flaming 3D Quaternius boulder onto a warning rune sigil, digging a bowl crater & rolling a seismic wave! |

### Sunlit Valley Environment, Landmarks & Movement Skills (Ported from `game_web`)
- **Free-Roam Locomotion**: **`W / A / S / D`** walk, **`Shift`** sprint, **`Space`** jump, **Zenith Levitation**, and **Feather Fall**.
- **3 Sky Moods (`[K]`) & 3 Interplanetary Worlds (`[P]`, Black Hole, or Ancient Ruins Stargate)**:
  - **Verdant Meadow (`1.0G`)**, **Crimson Ares (`0.68G`)** with ringed gas giant in the sky, and **Aetheria Prime (`0.56G`)**.
- **Living Valley World**: Painted GLSL sky dome, 2 distant mountain rings, sparkling GLSL valley stream, GPU wind-swaying & blast-flattening grass/wildflower meadow, Quaternius 3D forest, village cottages & spinning windmill, **Floating Sky Citadel with animated waterfalls**, **Dimensional Stargate**, **Celestial Astrolabe**, **Roman Aqueduct**, **Bouncy Fairy Toadstools**, **Volatile Arcane Mana Crystals**, **Meadow Sheep** (including a Golden Sheep!), soaring bird flocks, butterflies, and the **Ancient Stone Guardian** mini-boss!

### Single-Hand Mudras & Techniques (`1`–`0`, `E, K, T, Y`)
| Key | Hand Sign / Mudra | Finger Pattern | Technique (Hold to Charge ★) | Type |
|---|---|---|---|---|
| **`[1]` ★** | **Azure Open-L Sign** | Thumb + Index (`L`) | **Lapse: Blue → Maximum Output: Blue → AZURE SINGULARITY** | `LAPSE ATTRACTION` |
| **`[2]` ★** | **Gojo Index Point** | Single Index Up | **Reversal: Red → Maximum Output: Red → CRIMSON REVERSAL STAR** | `LIMITLESS / OFFENSE` |
| **`[E]` ★** | **Gojo Pinch-Flick (`👌`)** | Pinch Thumb+Index; 3 Up | **Hollow Purple → Imaginary Mass → 200% HOLLOW PURPLE** | `HOLLOW PURPLE` |
| **`[3]`** | **Infinity Open Palm** | All 5 fingers open | **Limitless: Infinity** (*stops curses asymptotically!*) | `INFINITY BARRIER` |
| **`[4]` ★** | **Cursed Fist** | Closed Fist | **Divergent Fist → Black Flash (`黒閃`) → ZONE BLACK FLASH** | `BLACK FLASH` |
| **`[5]` ★** | **Taishakuten Mudra** | Index + Middle Up | **0.2s Void Flash → Sensory Overload → UNLIMITED VOID RIFT** | `CURSED STASIS` |
| **`[6]`** | **Positive Core Sign** | Only Thumb extended | **Reverse Cursed Technique (RCT)** (*+32 HP & restores ground*) | `REVERSE CURSED` |
| **`[7]` ★** | **Curse Seal (ILY)** | Thumb + Index + Pinky | **Maximum: Uzumaki** (*Geto / Kenjaku gravity vortex*) | `MAXIMUM TECHNIQUE` |
| **`[8]`** | **Ice Seal (Horns)** | Index + Pinky up | **Frost Calm** (*Uraume flash-freeze spires*) | `CURSED STASIS` |
| **`[9]`** | **Snake & Fangs (`3`)** | Index + Middle + Ring | **Cursed Speech: "Blast Away!"** (*Inumaki sonic shockwave*) | `CURSED STASIS` |
| **`[0]`** | **Wing Shadow (Shaka)** | Thumb + Pinky out | **Ten Shadows: Nue** (*Megumi 5x purple lightning swoop*) | `LIMITLESS / OFFENSE` |
| **`[K]` ★** | **Nyoi Conduit (Pinky)** | Only Pinky up | **Kashimo Lightning → Nyoi Discharge → MYTHICAL BEAST AMBER** | `HOLLOW PURPLE` |
| **`[T]`** | **Shrine Split-V (`🖖`)** | 4 Fingers + Mid/Ring Split | **Sukuna: Dismantle (`解`)** (*3 spatial slashes — shreds armor!*) | `LIMITLESS / OFFENSE` |
| **`[Y]`** | **Crimson Claw** | Middle + Ring up | **Piercing Blood Bind** (*Choso blood snare + HP siphon!*) | `CURSED STASIS` |

### Two-Handed Convergences & Domain Expansions (`B, V, Z, F, G, X, N, U`)
| Key | Two-Hand Mudra | Technique | Cursed Cataclysm |
|---|---|---|---|
| **`[B]` ★** | **Point (`Red`) + L-Sign/Palm (`Blue`)** | **200% Hollow Purple** | Left hand forms **Blue**, Right hand forms **Red** — hold to collide both orbs into 200% Imaginary Mass! |
| **`[V]`** | **Both Hands: Taishakuten (`Peace`)** | **Domain: Unlimited Void** | Unveils Gojo's cosmic event horizon across the sky & stuns all curses |
| **`[Z]`** | **Both Hands: Open Palm** | **Domain: Malevolent Shrine** | Sukuna's relentless tempest of Cleave & Dismantle slashes across Shibuya |
| **`[F]` ★** | **Both Hands: Thumbs Up / L** | **Divine Flame: Open (`Fuga`)** | Sukuna's chargeable thermobaric solar arrow & fire pillar |
| **`[G]` ★** | **Both Hands: Curse Seal (`ILY`)** | **Unlimited Hollow Nuke** | Gojo's Shinjuku remote Red + Blue omnidirectional Purple detonation |
| **`[X]`** | **Both Hands: Closed Fist** | **Maximum: Meteor** | Jogo's 6 blazing volcanic meteors cratering Shibuya Avenue |
| **`[N]`** | **Both Hands: Horns** | **Maximum: Dead Calm** | Uraume's ward-wide supercooled blizzard & glacier wall |
| **`[U]`** | **Both Hands: Shaka / Pinky** | **Death Painting: Rot** | Eso & Kechizu's corrosive crimson decay miasma |

## Run the HD 3D JJK Emulator

Enemy spawning, including the Stone Guardian mini-boss, is temporarily disabled in all three game modes. Spells and environmental effects remain active.

If the webcam stops delivering frames in Panda3D or Pygame, mouse and keyboard controls remain available while capture retries.

```powershell
.\.venv\Scripts\python.exe main.py
# Or launch in 1920x1080 Full HD:
.\.venv\Scripts\python.exe main.py --fullhd
```

### Controls
- **`F11`** — Toggle Fullscreen HD.
- **`M` / `TAB`** — Open/Close Jujutsu High Mudra Compendium & Live Pose Trainer.
- **`1–0, E, K, T, Y, Z, X, V, B, N, G, F, U`** — Hold to charge / unleash all 22 Cursed Techniques anytime alongside webcam.
- **`C`** / **`H`** / **`R`** / **`ESC`** — Toggle Camera PiP / Toggle Technique Bar / Restart / Quit.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Android Flutter Edition (`flutter_spellcaster/` — 3D World / Live AR / Stereo VR)

An Android-ready Flutter + Native MediaPipe 2-Hand CV (`com.google.mediapipe:tasks-vision`) + CameraX + Gyroscope mobile project is included in `flutter_spellcaster/`, featuring:
- **Both Switchable Universes**: **Jujutsu Kaisen (Gojo Red/Blue/Purple, Infinity, Unlimited Void, Black Flash)** and **Medieval Arcane Highland** (22 unlimited techniques/spells each).
- **3 Reality Modes**: **Simulated 3D World**, **Live Rear-Camera AR Pass-Through**, and **Stereoscopic Split-Screen VR Headset Mode** (with optional MR Camera Pass-Through & 360° Gyroscope head tracking).

```powershell
cd flutter_spellcaster
flutter test
flutter build apk --debug
```
