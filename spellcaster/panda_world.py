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

from spellcaster.hd_shaders import HDAssetLibrary, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    make_box_node,
    make_cylinder_node,
    make_sphere_node,
)


def make_sky_dome_node(radius: float = 240.0, rings: int = 24, slices: int = 36) -> NodePath:
    """Create a GLSL-shaded atmospheric sky dome with procedural volumetric clouds & solar corona."""
    lib = HDAssetLibrary.get()
    vdata = GeomVertexData("sky_dome", GeomVertexFormat.getV3(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    tris = GeomTriangles(Geom.UHStatic)

    for r in range(rings + 1):
        elev = -0.14 + (math.pi * 0.5 + 0.14) * (r / rings)
        ce, se = math.cos(elev), math.sin(elev)
        for s in range(slices + 1):
            az = 2.0 * math.pi * s / slices
            vw.addData3(ce * math.cos(az) * radius, ce * math.sin(az) * radius, se * radius)

    stride = slices + 1
    for r in range(rings):
        for s in range(slices):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = (r + 1) * stride + s
            i3 = i2 + 1
            tris.addVertices(i0, i1, i2)
            tris.addVertices(i1, i3, i2)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("sky_dome")
    node.addGeom(geom)
    np_sky = NodePath(node)
    np_sky.setTwoSided(True)
    np_sky.setShader(lib.sky_shader, 10)
    np_sky.setShaderInput("u_time", 0.0)
    np_sky.setShaderInput("u_domain_void", 0.0)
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
    electrified_timer: float = 0.0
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

    def __init__(self, render_root: NodePath, rng_seed: int = 42, enable_shadows: bool = True) -> None:
        self.render = render_root
        self.rng = random.Random(rng_seed)
        self.assets = HDAssetLibrary.get()

        # Enable hardware per-pixel shader generator (shadows + normal/specular + dynamic lights)
        self.render.setShaderAuto()

        # 1. GLSL Atmospheric Sky Dome (volumetric clouds + Mie sun corona)
        self.sky_np = make_sky_dome_node()
        self.sky_np.reparentTo(self.render)
        self.clouds: List[Tuple[NodePath, float, float]] = []

        # 2. Per-Pixel Golden-Hour Sunlight + Real-Time 2048x2048 Shadow Map + Aerial Perspective Fog
        self._setup_lighting_and_fog(enable_shadows=enable_shadows)

        # 3. Deformable HD Textured 3D Highland Terrain & Winding King's Road
        self.terrain = DeformableHighlandTerrain()
        self.terrain.node_path.setTexture(self.assets.textures["terrain_detail"])
        self.terrain.node_path.setMaterial(self.assets.materials["terrain"])
        self.terrain.node_path.reparentTo(self.render)

        # 4. Scenic 3D Medieval Architecture (Textured Hilltop Castle, Windmill, Gatehouse & Roadside Boulders)
        self.brazier_flames: List[NodePath] = []
        self.windmill_sails_np = self._build_scenic_architecture()

        # 5. Interactive 3D Roadside & Hillside Props + Tumbling 3D Debris
        self.props_root = self.render.attachNewNode("props_root")
        self.debris_root = self.render.attachNewNode("debris_root")
        self.props: List[WorldProp3D] = []
        self.debris: List[DebrisChunk3D] = []
        self.populate_props()

    def _setup_lighting_and_fog(self, enable_shadows: bool = True) -> None:
        amb = AmbientLight("curtain_ambient")
        amb.setColor(Vec4(0.42, 0.46, 0.64, 1.0))
        amb_np = self.render.attachNewNode(amb)
        self.render.setLight(amb_np)

        sun_light = DirectionalLight("cursed_moonlight")
        sun_light.setColor(Vec4(0.78, 0.84, 1.0, 1.0))
        if enable_shadows:
            sun_light.setShadowCaster(True, 2048, 2048)
            lens = sun_light.getLens()
            lens.setFilmSize(155.0, 175.0)
            lens.setNearFar(5.0, 240.0)
        sun_np = self.render.attachNewNode(sun_light)
        sun_np.setPos(34.0, 52.0, 88.0)
        sun_np.lookAt(0.0, 56.0, 0.0)
        self.render.setLight(sun_np)

        rim_light = DirectionalLight("shibuya_neon_rim")
        rim_light.setColor(Vec4(0.32, 0.18, 0.42, 1.0))
        rim_np = self.render.attachNewNode(rim_light)
        rim_np.setHpr(165.0, -12.0, 0.0)
        self.render.setLight(rim_np)

        fog = Fog("tobari_curtain_fog")
        fog.setColor(0.18, 0.14, 0.30)
        fog.setExpDensity(0.0040)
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
        arch = self.render.attachNewNode("jjk_shibuya_architecture")

        # A. 3D Tokyo Jujutsu High 5-Story Pagoda & Sanctuary Hall on Left Ridge
        cx, cy = -26.0, 96.0
        cz = self.terrain.get_height_at(cx, cy) - 1.2
        pagoda = arch.attachNewNode("jujutsu_high_pagoda")
        pagoda.setPos(cx, cy, cz)

        base_hall = make_box_node("sanctuary_base", 15.0, 12.0, 4.2, color=(0.24, 0.22, 0.26, 1.0))
        base_hall.setTexture(self.assets.textures["stone_masonry"])
        base_hall.reparentTo(pagoda)

        for tier in range(4):
            tz = 4.2 + tier * 4.2
            span = 11.2 - tier * 1.9
            core_b = make_box_node(f"pagoda_core_{tier}", span * 0.68, span * 0.68, 3.6, color=(0.86, 0.82, 0.76, 1.0))
            core_b.setPos(0.0, 0.0, tz)
            core_b.reparentTo(pagoda)
            eave = make_cylinder_node(f"pagoda_roof_{tier}", span * 0.76, span * 0.28, 1.7, slices=4, color=(0.76, 0.14, 0.18, 1.0))
            eave.setH(45.0)
            eave.setPos(0.0, 0.0, tz + 3.2)
            eave.reparentTo(pagoda)
            win = make_box_node(f"lantern_win_{tier}", 1.4, 0.3, 1.4, color=(1.0, 0.82, 0.38, 1.0))
            win.setLightOff(1)
            win.setPos(0.0, -span * 0.35, tz + 1.2)
            win.reparentTo(pagoda)

        spire_finial = make_cylinder_node("sorin_spire", 0.35, 0.06, 5.2, slices=10, color=(0.95, 0.82, 0.32, 1.0))
        spire_finial.setMaterial(self.assets.materials["gold"])
        spire_finial.setPos(0.0, 0.0, 21.0)
        spire_finial.reparentTo(pagoda)

        # B. 3D Shibuya Skyscraper Skyline & Spinning Cursed Veil Emitter on Right Ridge
        mx, my = 25.5, 82.0
        mz = self.terrain.get_height_at(mx, my) - 1.0
        shibuya_cluster = arch.attachNewNode("shibuya_towers")
        shibuya_cluster.setPos(mx, my, mz)

        tower_defs = [
            (0.0, 0.0, 6.8, 6.8, 22.0, (0.16, 0.78, 1.0, 1.0)),
            (8.2, 7.5, 5.8, 5.8, 17.5, (0.88, 0.24, 0.96, 1.0)),
            (-6.5, 9.0, 5.2, 5.2, 15.0, (1.0, 0.38, 0.48, 1.0)),
        ]
        for bx, by_t, bw, bd, bh, neon_c in tower_defs:
            bld = make_box_node("shibuya_tower", bw, bd, bh, color=(0.16, 0.18, 0.26, 1.0))
            bld.setPos(bx, by_t, 0.0)
            bld.reparentTo(shibuya_cluster)
            for wz_band in range(3, int(bh) - 1, 3):
                neon = make_box_node("neon_strip", bw + 0.18, bd + 0.18, 0.42, color=neon_c)
                neon.setLightOff(1)
                neon.setPos(bx, by_t, float(wz_band))
                neon.reparentTo(shibuya_cluster)

        sails_hub = shibuya_cluster.attachNewNode("cursed_veil_rotor")
        sails_hub.setPos(0.0, 0.0, 23.8)
        veil_core = make_sphere_node("veil_core", 1.15, 12, 14, color=(0.45, 0.78, 1.0, 0.95))
        veil_core.setLightOff(1)
        veil_core.reparentTo(sails_hub)
        for k in range(3):
            ring_bar = make_box_node(f"veil_ring_{k}", 5.2, 0.22, 0.22, color=(0.35, 0.85, 1.0, 1.0))
            ring_bar.setLightOff(1)
            ring_bar.setR(k * 60.0)
            ring_bar.reparentTo(sails_hub)

        # C. 3D Colossal Vermilion Torii Gate Spanning Far Shibuya / Sanctuary Avenue
        gy = 116.0
        gx = self.terrain.road_center_x(gy)
        gz = self.terrain.get_height_at(gx, gy)
        gate = arch.attachNewNode("shrine_torii_gate")
        gate.setPos(gx, gy, gz)
        for side in (-5.8, 5.8):
            pil = make_cylinder_node("torii_pillar", 0.95, 0.82, 11.2, slices=16, color=(0.86, 0.14, 0.16, 1.0))
            pil.setPos(side, 0.0, 0.0)
            pil.reparentTo(gate)
            brazier = make_sphere_node("cursed_lantern", 1.05, 12, 14, color=(0.35, 0.78, 1.0, 1.0))
            apply_plasma_orb_shader(brazier, (0.85, 0.96, 1.0, 0.95), (0.18, 0.45, 1.0, 0.9), intensity=1.7, turbulence=1.4, additive=True)
            brazier.setPos(side, -1.5, 8.6)
            brazier.reparentTo(gate)
            self.brazier_flames.append(brazier)
        kasagi = make_box_node("torii_kasagi", 16.8, 1.6, 1.25, color=(0.88, 0.14, 0.16, 1.0))
        kasagi.setPos(0.0, 0.0, 10.8)
        kasagi.reparentTo(gate)
        nuki = make_box_node("torii_nuki", 14.2, 1.1, 0.85, color=(0.82, 0.12, 0.14, 1.0))
        nuki.setPos(0.0, 0.0, 8.6)
        nuki.reparentTo(gate)
        tablet = make_box_node("torii_tablet", 1.8, 1.3, 2.2, color=(0.14, 0.12, 0.18, 1.0))
        tablet.setPos(0.0, 0.0, 9.0)
        tablet.reparentTo(gate)

        # D. Scenic Mossy Highland Boulders & Wildflower Shrubs along Road Verges
        scenic_rng = random.Random(314)
        for b_i in range(22):
            by = 12.0 + b_i * 4.6
            side = -1.0 if b_i % 2 == 0 else 1.0
            bx = self.terrain.road_center_x(by) + side * scenic_rng.uniform(5.2, 9.5)
            bz = self.terrain.get_height_at(bx, by) - 0.15
            rock = make_sphere_node("boulder", scenic_rng.uniform(0.55, 1.15), 8, 10, color=(0.56, 0.56, 0.58, 1.0))
            rock.setTexture(self.assets.textures["stone_masonry"])
            rock.setScale(scenic_rng.uniform(1.1, 1.6), scenic_rng.uniform(0.9, 1.3), scenic_rng.uniform(0.55, 0.85))
            rock.setH(scenic_rng.uniform(0, 360))
            rock.setPos(bx, by, bz)
            rock.reparentTo(arch)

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
            ("tesla_pylon", -4.7, 36.0, 999.0),
            ("pine_tree", 12.0, 34.0, 70.0),
            ("stone_ruin", -13.0, 40.0, 95.0),
            ("powder_barrel", -4.9, 46.0, 25.0),
            ("oak_tree", 10.8, 50.0, 70.0),
            ("tesla_pylon", 4.8, 58.0, 999.0),
            ("herald_banner", 5.4, 54.0, 40.0),
            ("pine_tree", -11.8, 62.0, 70.0),
            ("powder_barrel", 4.9, 68.0, 25.0),
            ("oak_tree", 13.5, 74.0, 70.0),
            ("tesla_pylon", -4.8, 82.0, 999.0),
            ("stone_ruin", -10.5, 80.0, 95.0),
            ("herald_banner", -5.5, 88.0, 40.0),
            ("powder_barrel", -4.8, 94.0, 25.0),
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

        fire_np = make_sphere_node("prop_fire", 2.1, 14, 16, color=(1.0, 0.62, 0.14, 0.85))
        apply_plasma_orb_shader(fire_np, (1.0, 0.95, 0.35, 0.92), (1.0, 0.25, 0.03, 0.85), intensity=1.6, turbulence=1.8, additive=True)
        fire_np.setPos(0.0, 0.0, 4.2)
        fire_np.reparentTo(intact)
        fire_np.hide()

        blossom_np = intact.attachNewNode("blossoms")
        blossom_np.hide()

        if kind == "oak_tree":
            trunk = make_cylinder_node("trunk", 0.64, 0.38, 4.0, slices=14, color=(0.36, 0.24, 0.20, 1.0))
            trunk.setTexture(self.assets.textures["wood_bark"])
            trunk.reparentTo(intact)
            # Jujutsu High Sakura Cherry-Blossom Canopy!
            for ox, oy, oz, rad, col in (
                (0.0, 0.0, 5.2, 2.45, (0.96, 0.64, 0.78, 1.0)),
                (-1.45, 0.45, 4.4, 1.85, (0.88, 0.52, 0.68, 1.0)),
                (1.45, -0.35, 4.5, 1.92, (0.98, 0.72, 0.84, 1.0)),
                (0.25, 1.05, 5.95, 1.72, (1.0, 0.78, 0.88, 1.0)),
                (-0.75, -0.95, 4.85, 1.78, (0.92, 0.58, 0.74, 1.0)),
                (0.80, 0.75, 4.95, 1.70, (0.96, 0.68, 0.82, 1.0)),
            ):
                sp = make_sphere_node("canopy", rad, 14, 18, color=col)
                sp.setMaterial(self.assets.materials["sakura"])
                sp.setScale(1.12, 1.05, 0.88)
                sp.setPos(ox, oy, oz)
                sp.reparentTo(foliage)
            for bx, by, bz in ((-1.2, -1.1, 5.2), (1.3, -0.9, 5.0), (0.0, -1.6, 5.8)):
                bl = make_sphere_node("blossom", 0.42, 8, 10, color=(1.0, 0.72, 0.88, 1.0))
                bl.setMaterial(self.assets.materials["sakura"])
                bl.setPos(bx, by, bz)
                bl.reparentTo(blossom_np)
            st = make_cylinder_node("char_stump", 0.65, 0.52, 1.3, slices=12, color=(0.18, 0.14, 0.12, 1.0))
            st.setTexture(self.assets.textures["wood_bark"])
            st.reparentTo(stump)

        elif kind == "pine_tree":
            trunk = make_cylinder_node("trunk", 0.50, 0.28, 3.2, slices=12, color=(0.48, 0.30, 0.18, 1.0))
            trunk.setTexture(self.assets.textures["wood_bark"])
            trunk.reparentTo(intact)
            for tz, rb, ht, col in (
                (2.0, 2.7, 3.4, (0.15, 0.50, 0.21, 1.0)),
                (3.8, 2.25, 3.2, (0.19, 0.58, 0.24, 1.0)),
                (5.4, 1.75, 2.9, (0.24, 0.66, 0.28, 1.0)),
                (6.8, 1.15, 2.4, (0.30, 0.72, 0.30, 1.0)),
            ):
                cone = make_cylinder_node("pine_tier", rb, 0.05, ht, slices=16, color=col)
                cone.setTexture(self.assets.textures["foliage"])
                cone.setPos(0.0, 0.0, tz)
                cone.reparentTo(foliage)
            st = make_cylinder_node("char_stump", 0.52, 0.42, 1.2, slices=12, color=(0.18, 0.14, 0.12, 1.0))
            st.setTexture(self.assets.textures["wood_bark"])
            st.reparentTo(stump)

        elif kind == "powder_barrel":
            cask = make_cylinder_node("cask", 0.78, 0.78, 1.85, slices=16, color=(0.68, 0.42, 0.22, 1.0))
            cask.setTexture(self.assets.textures["wood_bark"])
            cask.reparentTo(intact)
            for hz in (0.35, 1.35):
                hoop = make_cylinder_node("hoop", 0.82, 0.82, 0.16, slices=16, color=(0.26, 0.28, 0.32, 1.0))
                hoop.setMaterial(self.assets.materials["stone"])
                hoop.setPos(0.0, 0.0, hz)
                hoop.reparentTo(intact)
            glyph = make_sphere_node("hazard", 0.28, 8, 10, color=(1.0, 0.32, 0.16, 1.0))
            glyph.setLightOff(1)
            glyph.setPos(0.0, -0.76, 0.92)
            glyph.reparentTo(intact)
            ash = make_cylinder_node("ash", 0.95, 0.7, 0.18, slices=12, color=(0.14, 0.11, 0.10, 1.0))
            ash.reparentTo(stump)

        elif kind == "herald_banner":
            pole = make_cylinder_node("pole", 0.12, 0.10, 5.8, slices=10, color=(0.56, 0.40, 0.22, 1.0))
            pole.setTexture(self.assets.textures["wood_bark"])
            pole.reparentTo(intact)
            finial = make_sphere_node("finial", 0.26, 10, 12, color=(0.98, 0.82, 0.28, 1.0))
            finial.setMaterial(self.assets.materials["gold"])
            finial.setPos(0.0, 0.0, 5.9)
            finial.reparentTo(intact)
            cloth = make_box_node("cloth", 1.55, 0.10, 2.4, color=(0.86, 0.15, 0.20, 1.0))
            cloth.setPos(0.85, 0.0, 3.2)
            cloth.reparentTo(foliage)
            broken = make_cylinder_node("broken_pole", 0.12, 0.10, 1.4, slices=8, color=(0.30, 0.22, 0.14, 1.0))
            broken.setR(32.0)
            broken.reparentTo(stump)

        elif kind == "tesla_pylon":
            base_ped = make_cylinder_node("pylon_pedestal", 1.05, 0.85, 1.2, slices=12, color=(0.56, 0.58, 0.64, 1.0))
            base_ped.setTexture(self.assets.textures["stone_masonry"])
            base_ped.reparentTo(intact)
            shaft_p = make_cylinder_node("iron_rod", 0.32, 0.20, 4.8, slices=12, color=(0.28, 0.32, 0.40, 1.0))
            shaft_p.setMaterial(self.assets.materials["stone"])
            shaft_p.setPos(0.0, 0.0, 1.1)
            shaft_p.reparentTo(intact)
            for ring_z in (2.8, 3.8, 4.8):
                coil = make_cylinder_node("copper_coil", 0.56, 0.56, 0.16, slices=14, color=(0.88, 0.58, 0.24, 1.0))
                coil.setMaterial(self.assets.materials["gold"])
                coil.setPos(0.0, 0.0, ring_z)
                coil.reparentTo(intact)
            orb_top = make_sphere_node("tesla_globe", 0.62, 14, 16, color=(0.45, 0.90, 1.0, 1.0))
            orb_top.setLightOff(1)
            orb_top.setPos(0.0, 0.0, 6.15)
            orb_top.reparentTo(foliage)

        else:  # "stone_ruin"
            pillar = make_box_node("monolith", 1.7, 1.3, 4.6, color=(0.72, 0.73, 0.76, 1.0))
            pillar.setTexture(self.assets.textures["stone_masonry"])
            pillar.setMaterial(self.assets.materials["stone"])
            pillar.reparentTo(foliage)
            rune = make_sphere_node("rune", 0.34, 10, 12, color=(0.40, 0.92, 1.0, 1.0))
            rune.setLightOff(1)
            rune.setPos(0.0, -0.68, 2.8)
            rune.reparentTo(intact)
            rubble = make_box_node("rubble", 2.1, 1.8, 1.1, color=(0.60, 0.62, 0.65, 1.0))
            rubble.setTexture(self.assets.textures["stone_masonry"])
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
        # Update procedural GLSL sky clouds & shader fire time uniforms
        self.sky_np.setShaderInput("u_time", float(time_sec))
        for bf in self.brazier_flames:
            bf.setShaderInput("u_time", float(time_sec))

        # Rotate 3D windmill sails
        self.windmill_sails_np.setR((time_sec * 42.0) % 360.0)

        newly_burned_out: List[WorldProp3D] = []
        for p in self.props:
            # Keep prop grounded if terrain underneath was cratered or healed!
            p.root_np.setZ(self.terrain.get_height_at(p.x, p.y))

            p.sway_kick = max(0.0, p.sway_kick - dt * 2.6)
            wind_deg = math.sin(time_sec * 2.2 + p.seed) * 2.8 + math.sin(time_sec * 15.0) * p.sway_kick * 12.0
            p.intact_np.setR(wind_deg)

            if p.electrified_timer > 0.0:
                p.electrified_timer = max(0.0, p.electrified_timer - dt)
                pulse_e = 1.15 + 0.35 * math.sin(time_sec * 24.0 + p.seed)
                p.foliage_np.setColorScale(0.55 * pulse_e, 0.98 * pulse_e, 1.35 * pulse_e, 1.0)
            elif p.frost_timer > 0.0:
                p.frost_timer = max(0.0, p.frost_timer - dt)
                p.foliage_np.setColorScale(0.65, 0.92, 1.15, 1.0)
            elif p.burn_timer > 0.0 and not p.destroyed:
                p.burn_timer = max(0.0, p.burn_timer - dt)
                p.hp -= 7.0 * dt
                p.foliage_np.setColorScale(1.15, 0.48, 0.22, 1.0)
                p.fire_np.show()
                p.fire_np.setShaderInput("u_time", float(time_sec + p.seed))
                flicker = 0.85 + 0.22 * math.sin(time_sec * 14.0 + p.seed)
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
