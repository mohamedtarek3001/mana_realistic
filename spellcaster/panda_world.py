"""3D Medieval Highland World: Sky dome, per-pixel sun/fog lighting, 3D castle, windmill, and destructible 3D props."""

from dataclasses import dataclass, field
import math
import random
from typing import List, Tuple

from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    Fog,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Vec3,
    Vec4,
)

from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    make_box_node,
    make_cylinder_node,
    make_sphere_node,
)


def make_sky_dome_node(radius: float = 220.0, rings: int = 16, slices: int = 24) -> NodePath:
    """Create an unlit vibrant golden-hour gradient 3D sky hemisphere."""
    vdata = GeomVertexData("sky_dome", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    for r in range(rings + 1):
        # Elevation from slightly below horizon (-0.08 rad) up to zenith (pi/2)
        elev = -0.10 + (math.pi * 0.5 + 0.10) * (r / rings)
        t = max(0.0, min(1.0, r / rings))
        # Horizon warm apricot-gold -> mid turquoise -> zenith royal sapphire
        if t < 0.28:
            k = t / 0.28
            col = (0.98 - 0.32 * k, 0.78 + 0.06 * k, 0.48 + 0.44 * k, 1.0)
        else:
            k = (t - 0.28) / 0.72
            col = (0.66 - 0.54 * (k ** 0.8), 0.84 - 0.46 * (k ** 0.85), 0.92 - 0.06 * k, 1.0)

        ce, se = math.cos(elev), math.sin(elev)
        for s in range(slices + 1):
            az = 2.0 * math.pi * s / slices
            vw.addData3(ce * math.cos(az) * radius, ce * math.sin(az) * radius, se * radius)
            cw.addData4(*col)

    stride = slices + 1
    for r in range(rings):
        for s in range(slices):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = (r + 1) * stride + s
            i3 = i2 + 1
            # Inward-facing winding so inside of sky dome renders
            tris.addVertices(i0, i1, i2)
            tris.addVertices(i1, i3, i2)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("sky_dome")
    node.addGeom(geom)
    np_sky = NodePath(node)
    np_sky.setTwoSided(True)
    np_sky.setShaderOff(1)
    np_sky.setLightOff(1)
    np_sky.setFogOff(1)
    np_sky.setBin("background", 0)
    np_sky.setDepthWrite(False)
    np_sky.setDepthTest(False)
    return np_sky


@dataclass
class WorldProp3D:
    """Interactive 3D medieval prop (tree, barrel, banner, stone ruin) placed on the highland terrain."""

    kind: str  # "oak_tree", "pine_tree", "powder_barrel", "herald_banner", "stone_ruin"
    x: float
    y: float
    hp: float
    max_hp: float
    root_np: NodePath
    intact_np: NodePath
    stump_np: NodePath
    foliage_np: NodePath
    fire_np: NodePath
    blossom_np: NodePath
    destroyed: bool = False
    burn_timer: float = 0.0
    frost_timer: float = 0.0
    bloom_timer: float = 0.0
    sway_kick: float = 0.0
    seed: float = 0.0


@dataclass
class DebrisChunk3D:
    """Flying 3D tumbling splinter/rock physics particle."""

    np: NodePath
    vel: Vec3
    ang_vel: Vec3
    life: float


class MedievalHighlandWorld3D:
    """Manages the 3D terrain, sky, lights, castle, spinning windmill, props, and 3D debris."""

    def __init__(self, render_root: NodePath, rng_seed: int = 42) -> None:
        self.render = render_root
        self.rng = random.Random(rng_seed)

        # Enable hardware per-pixel shader generator across the 3D world!
        self.render.setShaderAuto()

        # 1. Sky Dome + Sun Orb + Drifting 3D Puffy Clouds
        self.sky_np = make_sky_dome_node()
        self.sky_np.reparentTo(self.render)

        self.sun_np = make_sphere_node("sun_orb", radius=9.5, rings=12, slices=16, color=(1.0, 0.96, 0.78, 1.0))
        self.sun_np.setPos(14.0, 175.0, 52.0)
        self.sun_np.setLightOff(1)
        self.sun_np.setFogOff(1)
        self.sun_np.reparentTo(self.render)

        self.clouds: List[Tuple[NodePath, float, float]] = []
        self._build_3d_clouds()

        # 2. Per-Pixel Golden-Hour Sunlight + Sky Ambient + Warm Horizon Fog
        self._setup_lighting_and_fog()

        # 3. Deformable 3D Highland Terrain & Winding King's Road
        self.terrain = DeformableHighlandTerrain()
        self.terrain.node_path.reparentTo(self.render)

        # 4. Scenic 3D Medieval Architecture (Hilltop Castle, Spinning Windmill, Valley Gatehouse)
        self.windmill_sails_np = self._build_scenic_architecture()

        # 5. Interactive 3D Roadside & Hillside Props + Tumbling 3D Debris
        self.props_root = self.render.attachNewNode("props_root")
        self.debris_root = self.render.attachNewNode("debris_root")
        self.props: List[WorldProp3D] = []
        self.debris: List[DebrisChunk3D] = []
        self.populate_props()

    def _setup_lighting_and_fog(self) -> None:
        amb = AmbientLight("sky_ambient")
        amb.setColor(Vec4(0.42, 0.46, 0.56, 1.0))
        amb_np = self.render.attachNewNode(amb)
        self.render.setLight(amb_np)

        sun_light = DirectionalLight("golden_sun")
        sun_light.setColor(Vec4(1.05, 0.92, 0.72, 1.0))
        sun_np = self.render.attachNewNode(sun_light)
        sun_np.setHpr(-18.0, -34.0, 0.0)
        self.render.setLight(sun_np)

        # Subtle warm backlit rim light from the valley horizon
        rim_light = DirectionalLight("horizon_rim")
        rim_light.setColor(Vec4(0.32, 0.24, 0.16, 1.0))
        rim_np = self.render.attachNewNode(rim_light)
        rim_np.setHpr(165.0, -12.0, 0.0)
        self.render.setLight(rim_np)

        fog = Fog("highland_aerial_fog")
        fog.setColor(0.86, 0.80, 0.68)
        fog.setExpDensity(0.0052)
        self.render.setFog(fog)

    def _build_3d_clouds(self) -> None:
        cloud_root = self.render.attachNewNode("clouds_3d")
        cloud_root.setLightOff(1)
        cloud_root.setFogOff(1)
        for i in range(8):
            c_np = cloud_root.attachNewNode(f"cloud_{i}")
            cx = -65.0 + i * 19.0
            cy = 105.0 + (i % 3) * 18.0
            cz = 34.0 + (i % 4) * 5.5
            for px, pz, pr in ((0.0, 0.0, 5.2), (-4.2, -0.8, 3.8), (4.4, -0.6, 4.0), (1.5, 1.4, 3.5)):
                puff = make_sphere_node("puff", radius=pr, rings=8, slices=10, color=(0.99, 0.96, 0.91, 1.0))
                puff.setScale(1.6, 0.9, 0.75)
                puff.setPos(px, 0.0, pz)
                puff.reparentTo(c_np)
            c_np.setPos(cx, cy, cz)
            self.clouds.append((c_np, cy, cz))

    def _build_scenic_architecture(self) -> NodePath:
        arch = self.render.attachNewNode("medieval_architecture")

        # A. 3D Hilltop Castle Keep on Left Highland Ridge
        cx, cy = -26.0, 98.0
        cz = self.terrain.get_height_at(cx, cy) - 1.2
        castle = arch.attachNewNode("hilltop_castle")
        castle.setPos(cx, cy, cz)

        keep = make_box_node("keep", 9.0, 9.0, 13.5, color=(0.58, 0.56, 0.60, 1.0))
        keep.reparentTo(castle)
        wall = make_box_node("curtain_wall", 16.5, 13.0, 7.5, color=(0.63, 0.61, 0.65, 1.0))
        wall.reparentTo(castle)

        # 4 Corner Towers + Conical Crimson Roofs + Central Spire
        tower_spots = [(-8.2, -6.5, 10.5), (8.2, -6.5, 10.5), (-8.2, 6.5, 10.5), (8.2, 6.5, 10.5), (0.0, 0.0, 16.5)]
        for tx, ty, th in tower_spots:
            rad = 2.1 if th < 14 else 2.6
            twr = make_cylinder_node("tower", rad, rad * 0.95, th, slices=14, color=(0.64, 0.62, 0.66, 1.0))
            twr.setPos(tx, ty, 0.0)
            twr.reparentTo(castle)
            roof = make_cylinder_node("spire", rad * 1.28, 0.0, 4.6, slices=14, color=(0.72, 0.18, 0.20, 1.0))
            roof.setPos(tx, ty, th)
            roof.reparentTo(castle)

        # Warm glowing hall windows on castle facade
        for wx in (-2.2, 2.2):
            win = make_box_node("win", 1.1, 0.4, 2.0, color=(1.0, 0.85, 0.35, 1.0))
            win.setLightOff(1)
            win.setPos(wx, -6.6, 8.2)
            win.reparentTo(castle)

        # B. 3D Spinning Medieval Windmill on Right Sunlit Meadow Hill
        mx, my = 24.5, 78.0
        mz = self.terrain.get_height_at(mx, my) - 0.8
        mill = arch.attachNewNode("windmill")
        mill.setPos(mx, my, mz)
        mill.setH(22.0)

        mill_body = make_cylinder_node("mill_tower", 3.1, 2.1, 10.5, slices=14, color=(0.86, 0.80, 0.68, 1.0))
        mill_body.reparentTo(mill)
        mill_cap = make_cylinder_node("mill_roof", 2.45, 0.0, 3.4, slices=14, color=(0.56, 0.26, 0.16, 1.0))
        mill_cap.setPos(0.0, 0.0, 10.5)
        mill_cap.reparentTo(mill)

        sails_hub = mill.attachNewNode("windmill_sails_hub")
        sails_hub.setPos(0.0, -2.35, 8.8)
        hub_knob = make_sphere_node("hub", 0.55, 8, 10, color=(0.35, 0.22, 0.12, 1.0))
        hub_knob.reparentTo(sails_hub)
        for k in range(4):
            arm = sails_hub.attachNewNode(f"sail_{k}")
            arm.setR(k * 90.0)
            spar = make_box_node("spar", 0.26, 0.22, 7.6, color=(0.40, 0.25, 0.14, 1.0))
            spar.reparentTo(arm)
            canvas = make_box_node("canvas", 1.45, 0.08, 6.2, color=(0.96, 0.93, 0.85, 1.0))
            canvas.setPos(0.82, -0.06, 1.2)
            canvas.reparentTo(arm)

        # C. 3D Medieval Stone Gatehouse Spanning Far Valley Pass
        gy = 116.0
        gx = self.terrain.road_center_x(gy)
        gz = self.terrain.get_height_at(gx, gy)
        gate = arch.attachNewNode("valley_gatehouse")
        gate.setPos(gx, gy, gz)
        for side in (-5.6, 5.6):
            pil = make_box_node("gate_pillar", 2.8, 3.2, 9.5, color=(0.52, 0.50, 0.55, 1.0))
            pil.setPos(side, 0.0, 0.0)
            pil.reparentTo(gate)
            brazier = make_sphere_node("gate_flame", 0.9, 8, 10, color=(1.0, 0.62, 0.18, 1.0))
            brazier.setLightOff(1)
            brazier.setPos(side, -1.7, 9.8)
            brazier.reparentTo(gate)
        lintel = make_box_node("gate_lintel", 14.4, 3.0, 2.2, color=(0.55, 0.53, 0.58, 1.0))
        lintel.setPos(0.0, 0.0, 8.8)
        lintel.reparentTo(gate)

        return sails_hub

    def populate_props(self) -> None:
        """Clear and populate interactive 3D trees, explosive powder barrels, banners, and ruins."""
        for p in self.props:
            p.root_np.removeNode()
        self.props.clear()

        specs = [
            ("oak_tree", -10.5, 22.0, 70.0),
            ("herald_banner", -5.4, 26.0, 40.0),
            ("powder_barrel", 5.0, 30.0, 25.0),
            ("pine_tree", 12.0, 34.0, 70.0),
            ("stone_ruin", -13.0, 40.0, 95.0),
            ("powder_barrel", -4.9, 46.0, 25.0),
            ("oak_tree", 10.8, 50.0, 70.0),
            ("herald_banner", 5.4, 56.0, 40.0),
            ("pine_tree", -11.8, 62.0, 70.0),
            ("powder_barrel", 4.9, 68.0, 25.0),
            ("oak_tree", 13.5, 74.0, 70.0),
            ("stone_ruin", -10.5, 80.0, 95.0),
            ("herald_banner", -5.5, 86.0, 40.0),
            ("powder_barrel", -4.8, 92.0, 25.0),
            ("pine_tree", 11.5, 98.0, 70.0),
            ("oak_tree", -12.5, 104.0, 70.0),
        ]
        for idx, (kind, off_x, wy, hp) in enumerate(specs):
            wx = self.terrain.road_center_x(wy) + off_x
            self.props.append(self._create_prop_3d(kind, wx, wy, hp, seed=idx * 1.7))

    def _create_prop_3d(self, kind: str, wx: float, wy: float, hp: float, seed: float) -> WorldProp3D:
        wz = self.terrain.get_height_at(wx, wy)
        root = self.props_root.attachNewNode(f"prop_{kind}")
        root.setPos(wx, wy, wz)

        intact = root.attachNewNode("intact")
        stump = root.attachNewNode("stump")
        stump.hide()
        foliage = intact.attachNewNode("foliage")

        fire_np = make_sphere_node("prop_fire", 1.9, 8, 10, color=(1.0, 0.52, 0.12, 0.78))
        fire_np.setLightOff(1)
        fire_np.setPos(0.0, 0.0, 4.2)
        fire_np.reparentTo(intact)
        fire_np.hide()

        blossom_np = intact.attachNewNode("blossoms")
        blossom_np.hide()

        if kind == "oak_tree":
            trunk = make_cylinder_node("trunk", 0.62, 0.38, 3.8, slices=10, color=(0.42, 0.26, 0.14, 1.0))
            trunk.reparentTo(intact)
            for ox, oy, oz, rad, col in (
                (0.0, 0.0, 5.2, 2.5, (0.20, 0.62, 0.22, 1.0)),
                (-1.3, 0.4, 4.4, 1.85, (0.16, 0.52, 0.18, 1.0)),
                (1.3, -0.3, 4.5, 1.9, (0.24, 0.68, 0.24, 1.0)),
                (0.2, 0.9, 5.9, 1.65, (0.32, 0.74, 0.26, 1.0)),
            ):
                sp = make_sphere_node("canopy", rad, 10, 12, color=col)
                sp.setPos(ox, oy, oz)
                sp.reparentTo(foliage)
            for bx, by, bz in ((-1.2, -1.1, 5.2), (1.3, -0.9, 5.0), (0.0, -1.6, 5.8)):
                bl = make_sphere_node("blossom", 0.42, 6, 8, color=(1.0, 0.65, 0.82, 1.0))
                bl.setPos(bx, by, bz)
                bl.reparentTo(blossom_np)
            st = make_cylinder_node("char_stump", 0.65, 0.52, 1.3, slices=10, color=(0.16, 0.12, 0.10, 1.0))
            st.reparentTo(stump)

        elif kind == "pine_tree":
            trunk = make_cylinder_node("trunk", 0.50, 0.28, 3.2, slices=10, color=(0.38, 0.24, 0.13, 1.0))
            trunk.reparentTo(intact)
            for tz, rb, ht, col in (
                (2.2, 2.5, 3.4, (0.12, 0.44, 0.18, 1.0)),
                (4.2, 2.0, 3.2, (0.16, 0.52, 0.22, 1.0)),
                (6.0, 1.4, 2.8, (0.22, 0.62, 0.26, 1.0)),
            ):
                cone = make_cylinder_node("pine_tier", rb, 0.05, ht, slices=12, color=col)
                cone.setPos(0.0, 0.0, tz)
                cone.reparentTo(foliage)
            st = make_cylinder_node("char_stump", 0.52, 0.42, 1.2, slices=10, color=(0.16, 0.12, 0.10, 1.0))
            st.reparentTo(stump)

        elif kind == "powder_barrel":
            cask = make_cylinder_node("cask", 0.78, 0.78, 1.85, slices=14, color=(0.56, 0.33, 0.16, 1.0))
            cask.reparentTo(intact)
            for hz in (0.35, 1.35):
                hoop = make_cylinder_node("hoop", 0.82, 0.82, 0.16, slices=14, color=(0.24, 0.25, 0.28, 1.0))
                hoop.setPos(0.0, 0.0, hz)
                hoop.reparentTo(intact)
            glyph = make_sphere_node("hazard", 0.28, 6, 8, color=(0.95, 0.22, 0.16, 1.0))
            glyph.setLightOff(1)
            glyph.setPos(0.0, -0.76, 0.92)
            glyph.reparentTo(intact)
            ash = make_cylinder_node("ash", 0.95, 0.7, 0.18, slices=10, color=(0.14, 0.11, 0.10, 1.0))
            ash.reparentTo(stump)

        elif kind == "herald_banner":
            pole = make_cylinder_node("pole", 0.12, 0.10, 5.8, slices=8, color=(0.48, 0.34, 0.18, 1.0))
            pole.reparentTo(intact)
            finial = make_sphere_node("finial", 0.26, 8, 10, color=(0.95, 0.78, 0.24, 1.0))
            finial.setPos(0.0, 0.0, 5.9)
            finial.reparentTo(intact)
            cloth = make_box_node("cloth", 1.55, 0.10, 2.4, color=(0.84, 0.14, 0.18, 1.0))
            cloth.setPos(0.85, 0.0, 3.2)
            cloth.reparentTo(foliage)
            broken = make_cylinder_node("broken_pole", 0.12, 0.10, 1.4, slices=8, color=(0.30, 0.22, 0.14, 1.0))
            broken.setR(32.0)
            broken.reparentTo(stump)

        else:  # "stone_ruin"
            pillar = make_box_node("monolith", 1.7, 1.3, 4.6, color=(0.54, 0.55, 0.58, 1.0))
            pillar.reparentTo(foliage)
            rune = make_sphere_node("rune", 0.34, 8, 10, color=(0.35, 0.85, 1.0, 1.0))
            rune.setLightOff(1)
            rune.setPos(0.0, -0.68, 2.8)
            rune.reparentTo(intact)
            rubble = make_box_node("rubble", 2.1, 1.8, 1.1, color=(0.44, 0.45, 0.48, 1.0))
            rubble.reparentTo(stump)

        return WorldProp3D(
            kind=kind,
            x=wx,
            y=wy,
            hp=hp,
            max_hp=hp,
            root_np=root,
            intact_np=intact,
            stump_np=stump,
            foliage_np=foliage,
            fire_np=fire_np,
            blossom_np=blossom_np,
            seed=seed,
        )

    def spawn_3d_debris(
        self,
        wx: float,
        wy: float,
        wz: float,
        color: Tuple[float, float, float, float],
        count: int = 12,
        speed: float = 13.0,
    ) -> None:
        """Spawn 3D tumbling physical chunks (splinters, rocks, ice shards, embers)."""
        for _ in range(count):
            chunk = make_box_node(
                "debris",
                self.rng.uniform(0.18, 0.45),
                self.rng.uniform(0.14, 0.32),
                self.rng.uniform(0.22, 0.65),
                color=color,
            )
            chunk.setPos(wx, wy, wz + 0.5)
            chunk.reparentTo(self.debris_root)
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            horiz = self.rng.uniform(speed * 0.25, speed)
            vel = Vec3(math.cos(ang) * horiz, math.sin(ang) * horiz, self.rng.uniform(speed * 0.45, speed * 1.05))
            ang_vel = Vec3(self.rng.uniform(-320, 320), self.rng.uniform(-320, 320), self.rng.uniform(-320, 320))
            self.debris.append(DebrisChunk3D(np=chunk, vel=vel, ang_vel=ang_vel, life=self.rng.uniform(0.7, 1.35)))

    def update(self, dt: float, time_sec: float) -> List[WorldProp3D]:
        """Animate windmill, clouds, swaying 3D trees, burning props, and 3D physics debris.
        Returns any props whose burn timer killed them this tick."""
        # Rotate 3D windmill sails
        self.windmill_sails_np.setR((time_sec * 42.0) % 360.0)

        # Drift 3D clouds gently across the golden sky
        for idx, (c_np, cy, cz) in enumerate(self.clouds):
            cx = ((idx * 19.0 + time_sec * 1.6) % 152.0) - 76.0
            c_np.setPos(cx, cy, cz)

        newly_burned_out: List[WorldProp3D] = []
        for p in self.props:
            # Keep prop grounded if terrain underneath was cratered or healed!
            p.root_np.setZ(self.terrain.get_height_at(p.x, p.y))

            p.sway_kick = max(0.0, p.sway_kick - dt * 2.6)
            wind_deg = math.sin(time_sec * 2.2 + p.seed) * 2.8 + math.sin(time_sec * 15.0) * p.sway_kick * 12.0
            p.intact_np.setR(wind_deg)

            if p.frost_timer > 0.0:
                p.frost_timer = max(0.0, p.frost_timer - dt)
                p.foliage_np.setColorScale(0.65, 0.92, 1.15, 1.0)
            elif p.burn_timer > 0.0 and not p.destroyed:
                p.burn_timer = max(0.0, p.burn_timer - dt)
                p.hp -= 7.0 * dt
                p.foliage_np.setColorScale(1.15, 0.48, 0.22, 1.0)
                p.fire_np.show()
                flicker = 0.85 + 0.28 * math.sin(time_sec * 18.0 + p.seed)
                p.fire_np.setScale(flicker, flicker, flicker * 1.25)
                if p.hp <= 0.0:
                    newly_burned_out.append(p)
            else:
                p.foliage_np.setColorScale(1.0, 1.0, 1.0, 1.0)
                p.fire_np.hide()

            if p.bloom_timer > 0.0:
                p.bloom_timer = max(0.0, p.bloom_timer - dt)
                p.blossom_np.show()
            else:
                p.blossom_np.hide()

        # Simulate 3D gravity & ground-bounce physics on flying debris chunks
        for chunk in list(self.debris):
            chunk.life -= dt
            chunk.vel.z -= 26.0 * dt
            pos = chunk.np.getPos() + chunk.vel * dt
            ground_z = self.terrain.get_height_at(pos.x, pos.y)
            if pos.z < ground_z + 0.15:
                pos.z = ground_z + 0.15
                chunk.vel.z = abs(chunk.vel.z) * 0.35
                chunk.vel.x *= 0.65
                chunk.vel.y *= 0.65
            chunk.np.setPos(pos)
            chunk.np.setHpr(chunk.np.getHpr() + chunk.ang_vel * dt)
            if chunk.life <= 0.0:
                chunk.np.removeNode()
                self.debris.remove(chunk)

        return newly_burned_out
