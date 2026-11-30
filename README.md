# Arcane Hand Caster 3D HD — Panda3D GLSL Medieval Highland CV Spell Game

A **1600x900 / 1080p HD OpenGL 3D First-Person Mage Duel** built with **Panda3D**, custom **GLSL 150 Shaders**, **GPU HDR Bloom**, **2048x2048 Real-Time Shadow Mapping**, and **2-Hand MediaPipe CV (`num_hands=2`)**.
- **HD Procedural Textures, Shadows & Atmospheric Sky (`hd_shaders.py`, `panda_world.py`)**: Mipmapped 8x-anisotropic cobblestone/grass/bark/masonry textures, specular gold & leather materials, real directional sun shadows, GPU Bloom post-processing, and a GLSL Rayleigh/Mie sky shader with drifting volumetric clouds & solar corona.
- **Authentic High-Voltage 3D Fractal Electricity (`electricity_vfx.py`)**: Real-time recursive midpoint-displacement 3D lightning trunks, forked tendrils, ground Lichtenberg spider-bursts, and spherical Tesla plasma cages rendered via a custom GLSL 150 ionized-core + cobalt/cyan/violet corona shader — re-arcing dynamically every single frame!
- **Rich Combat Diversity (22 Unlimited Spells, 8 3D Monster Archetypes & Conductive Tesla Pylons)**: Battle **Infernal Imps, Storm Specters, Powder-Keg Goblin Bombers** (explosive chain-reactions!), **Dread Plate Knights** (conductive armor weak to electricity & glaives), **Glacier Wyverns**, **Void Beholders**, **Blight Liches** (summoners), and **Obsidian Golems**, while supercharging roadside **Copper Tesla Pylons** into live arcing lightning sentries!
- **Multi-Tier Chargeable Attacks (`Tier I -> Tier II -> Tier III OVERCHARGE`)**: Hold poses like **Peace Sign (`[2]` — Giga-Volt Tempest)**, **Pinky Conduit (`[K]` — Tesla Ball Lightning)**, **Star-Pinch `👌` (`[E]` — Supernova Star)**, or **Dual Thumbs-Up (`[F]` — Solar Spirit Sun)** to swell live energy between your hands, then **release or flick** to unleash!

## 22 Unlimited Spells (14 Single-Hand + 8 Two-Hand Fusions — Zero Mana Cost!)

Press **`[M]`** or **`[TAB]`** anytime in-game to open the **Interactive Illustrated Spell Manual & Live Pose Trainer** (including the **CHARGEABLE** filter tab)!

### Single-Hand Spells (`1`–`0`, `E, K, T, Y`)
| Key | Hand Gesture | Finger Pattern | Spell (Hold to Charge ★) | Category |
|---|---|---|---|---|
| **`[1]` ★** | **Index Point** | Index up | **Fireball → Greater Pyroblast → Hellfire Sun** | `OFFENSE` |
| **`[2]` ★** | **Peace Sign** | Index + Middle up | **Chain Lightning → Arc Overdrive → GIGA-VOLT TEMPEST** | `OFFENSE` |
| **`[3]`** | **Open Palm** | All 5 fingers open | **Arcane Shield** | `DEFENSE` |
| **`[4]` ★** | **Closed Fist** | All fingers curled | **Meteor Slam → Twin Bolide → Extinction Asteroid** | `AOE OFFENSE` |
| **`[5]`** | **Rock / Horns** | Index + Pinky up | **Frost Nova** | `CROWD CONTROL` |
| **`[6]`** | **Thumbs Up** | Only Thumb extended | **Nature's Blessing** | `SUPPORT` |
| **`[7]` ★** | **Arcane Sign (ILY)** | Thumb + Index + Pinky | **Void Singularity → Event Horizon → Quasar Collapse** | `ULTIMATE` |
| **`[8]` ★** | **Solar L-Sign** | Thumb + Index (`L`) | **Solar Lance → Sunburst Beam → Hyperion Obliterator** | `SOLAR BEAM` |
| **`[9]`** | **Trident Three** | Index + Middle + Ring | **Cyclone Tempest** | `CROWD CONTROL` |
| **`[0]`** | **Astral Shaka** | Thumb + Pinky out | **Arcane Missiles** | `OFFENSE` |
| **`[E]` ★** | **Star-Pinch (`👌`)** | Pinch Thumb+Index; 3 Up | **Supernova Star** (*White Dwarf → Red Giant → SUPERNOVA STAR*) | `CHARGEABLE STAR` |
| **`[K]` ★** | **Pinky Conduit** | Only Pinky up | **Tesla Ball Lightning** (*Spark Orb → Tesla Sphere → THUNDERHEAD CORE*) | `CHARGEABLE STAR` |
| **`[T]`** | **Vulcan Split-V** | 4 Fingers Up + Mid/Ring Split | **Phantom Glaives** (*3 boomerang blades — pierces knight armor!*) | `OFFENSE` |
| **`[Y]`** | **Twin Fang** | Middle + Ring up | **Crimson Bramble** (*Thorny root snare + vitality siphon!*) | `CROWD CONTROL` |

### Two-Handed Archmage Fusion & Chargeable Spells (`Z, X, V, B, N, G, F, U`)
| Key | Two-Hand Pose | Spell | Animated Cataclysm |
|---|---|---|---|
| **`[Z]`** | **Both Hands: Open Palm** | **Tidal Tsunami** | Valley-wide foaming ocean wave + shield + douses fires |
| **`[X]`** | **Both Hands: Closed Fist** | **Cataclysm Starfall** | 6 blazing meteors cratering hills & road |
| **`[V]`** | **Both Hands: Peace Sign** | **Heaven's Judgment** | Sky-splitting fractal thunderbolts + energizes all Tesla Pylons |
| **`[B]`** | **Point + Open Palm** | **Dragon Firestorm** | Colossal roaring fire-tornado column |
| **`[N]`** | **Both Hands: Horns** | **Absolute Zero** | Diamond-dust blizzard + glacier monolith wall |
| **`[G]` ★** | **Both Hands: Arcane Sign** | **Astral Hypernova** | Chargeable twin-beam convergence into a cosmic hypernova |
| **`[F]` ★** | **Both Hands: Thumbs Up / L** | **Solar Spirit Sun** | Chargeable overhead Spirit Sun crashing down in golden bloom |
| **`[U]`** | **Both Hands: Shaka / Pinky** | **Emerald Plague Storm** | Corrosive alchemical acid miasma clouds melting armor & poisoning foes |

## Run the HD 3D Game

```powershell
.\.venv\Scripts\python.exe main.py
# Or launch in 1920x1080 Full HD:
.\.venv\Scripts\python.exe main.py --fullhd
```

### Controls
- **`F11`** — Toggle Fullscreen HD.
- **`M` / `TAB`** — Open/Close Illustrated Spell Manual & Live Pose Trainer.
- **`1–0, E, K, T, Y, Z, X, V, B, N, G, F, U`** — Hold to charge / cast all 22 spells anytime alongside webcam.
- **`C`** / **`H`** / **`R`** / **`ESC`** — Toggle Camera PiP / Toggle Spellbar / Restart / Quit.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
