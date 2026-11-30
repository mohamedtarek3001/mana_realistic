# Arcane Hand Caster 3D — Panda3D GPU Medieval Highland CV Spell Game

A hardware-accelerated **3D OpenGL First-Person Medieval Highland Mage Duel** built with **Panda3D**, **MediaPipe HandLandmarker (`num_hands=2`)**, **OpenCV**, and **Pygame-CE**.
- **True GPU 3D World & Deformable Terrain (`panda_world.py`, `mesh_builder.py`)**: Per-pixel lit 3D heightmap hills, winding cobblestone King's Road, 3D hilltop castle, 3D spinning windmill, 3D articulated monsters, 3D camera-rigged mage gauntlets (with 5 articulated 3D fingers!) & crystal staff, and dynamic GPU `PointLight` spell illumination.
- **Real 3D Crater Deformation & Environmental Destruction**: Meteors, fireballs, and exploding 3D gunpowder barrels physically carve sunken 3D craters into the terrain mesh, shatter barrels into tumbling 3D wooden planks, ignite 3D oak/pine trees, freeze hills in snow, or heal craters & regrow trees (*Nature's Blessing*).
- **Hand-Speed Ballistic Pointer & 3D Camera Free-Look**: Real-time CV velocity sensing drives smooth 3D camera yaw/pitch/roll, glowing comet trails, and **+30% Kinetic Sling** power.

## 16 Unlimited Spells (10 Single-Hand + 6 Two-Hand Fusions — Zero Mana Cost!)

Press **`[M]`** or **`[TAB]`** anytime in-game to open the **Interactive Illustrated Spell Manual & Live Pose Trainer** with visual finger diagrams and live webcam pose-matching!

### Single-Hand Spells (`1`–`0`)
| Key | Hand Gesture | Finger Pattern | Spell | Category |
|---|---|---|---|---|
| **`[1]`** | **Index Point** | Index up | **Fireball** | `OFFENSE` |
| **`[2]`** | **Peace Sign** | Index + Middle up | **Chain Lightning** | `OFFENSE` |
| **`[3]`** | **Open Palm** | All 5 fingers open | **Arcane Shield** | `DEFENSE` |
| **`[4]`** | **Closed Fist** | All fingers curled | **Meteor Slam** | `AOE OFFENSE` |
| **`[5]`** | **Rock / Horns** | Index + Pinky up | **Frost Nova** | `CROWD CONTROL` |
| **`[6]`** | **Thumbs Up** | Only Thumb extended | **Nature's Blessing** | `SUPPORT` |
| **`[7]`** | **Arcane Sign (ILY)** | Thumb + Index + Pinky | **Void Singularity** | `ULTIMATE` |
| **`[8]`** | **Solar L-Sign** | Thumb + Index (`L`) | **Solar Lance** | `SOLAR BEAM` |
| **`[9]`** | **Trident Three** | Index + Middle + Ring | **Cyclone Tempest** | `CROWD CONTROL` |
| **`[0]`** | **Astral Shaka** | Thumb + Pinky out | **Arcane Missiles** | `OFFENSE` |

### Two-Handed Archmage Fusion Spells (`Z, X, V, B, N, G`)
| Key | Two-Hand Pose | Spell | Animated Cataclysm |
|---|---|---|---|
| **`[Z]`** | **Both Hands: Open Palm** | **Tidal Tsunami** | Valley-wide foaming ocean wave + shield + douses fires |
| **`[X]`** | **Both Hands: Closed Fist** | **Cataclysm Starfall** | 6 blazing meteors cratering hills & road |
| **`[V]`** | **Both Hands: Peace Sign** | **Heaven's Judgment** | 5 sky-splitting divine lightning pillars |
| **`[B]`** | **Point + Open Palm** | **Dragon Firestorm** | Colossal roaring fire-tornado column |
| **`[N]`** | **Both Hands: Horns** | **Absolute Zero** | Diamond-dust blizzard + glacier monolith wall |
| **`[G]`** | **Both Hands: Arcane Sign** | **Astral Supernova** | Twin hand beams converge into a cosmic shockwave |

## Run the Graphical Video Game

```powershell
.\.venv\Scripts\python.exe main.py
```

### Options & In-Game Controls
- `--camera 0` — Webcam device index (default `0`).
- `--demo` — Play without a webcam using mouse aim + hold keys `1`–`7`.
- `--ar-overlay` — Launch classic full-screen OpenCV webcam AR mode.
- **`1`–`7`** — Hold any number key to charge & cast spells anytime (works alongside webcam too).
- **`C`** — Toggle Picture-in-Picture webcam mirror.
- **`H`** — Toggle bottom Spell Grimoire hotbar.
- **`R`** — Restart duel.
- **`Q` / `ESC`** — Quit.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
