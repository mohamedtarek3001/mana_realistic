"""Sunlit Arcane & Cursed Valley World (ported from game_web/src/world/*):
Painted GLSL Sky Dome (3 Moods + 3 Planets + Unlimited Void), Distant Mountain Rings, Ringed Sky Planet,
Sparkling Valley Stream, GPU Wind/Blast Grass & Wildflower Meadow, Quaternius 3D Forest, Village Windmill,
Watchtower, Sanctuary Torii Gate, Sky Citadel with Waterfalls, and Dimensional Stargate."""

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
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

from spellcaster.gltf_loader import ValleyAssetKit, get_packed_v3n3c4t2_format
from spellcaster.hd_shaders import HDAssetLibrary, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    STREAM_HALF_WIDTH,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
)
from spellcaster.valley_life import ValleyGrassField, ValleyMonuments3D, ValleyStream3D


SKY_PRESETS: Dict[str, dict] = {
    "meadow": {
        "zenith": (0.14, 0.36, 0.76),
        "mid": (0.36, 0.62, 0.90),
        "haze": (0.68, 0.82, 0.94),
        "sun_tint": (1.0, 0.92, 0.68),
        "sun_col": (1.16, 1.08, 0.92),
        "amb_col": (0.60, 0.66, 0.72),
        "sun_dir": (0.42, 0.54, 0.73),
        "stars": 0.0,
        "cloud_bright": 1.0,
        "fog_density": 0.0020,
        "terrain_tint": (1.0, 1.0, 1.0),
    },
    "sunset": {
        "zenith": (0.18, 0.20, 0.48),
        "mid": (0.76, 0.40, 0.42),
        "haze": (0.96, 0.64, 0.42),
        "sun_tint": (1.20, 0.60, 0.25),
        "sun_col": (1.0, 0.68, 0.40),
        "amb_col": (0.54, 0.42, 0.46),
        "sun_dir": (0.62, 0.66, 0.42),
        "stars": 0.22,
        "cloud_bright": 0.85,
        "fog_density": 0.0024,
        "terrain_tint": (1.06, 0.92, 0.82),
    },
    "twilight": {
        "zenith": (0.05, 0.07, 0.22),
        "mid": (0.16, 0.20, 0.44),
        "haze": (0.34, 0.28, 0.54),
        "sun_tint": (0.58, 0.72, 1.0),
        "sun_col": (0.68, 0.78, 1.0),
        "amb_col": (0.36, 0.40, 0.56),
        "sun_dir": (0.25, 0.78, 0.56),
        "stars": 1.0,
        "cloud_bright": 0.42,
        "fog_density": 0.0026,
        "terrain_tint": (0.82, 0.86, 1.04),
    },
    "mars": {
        "zenith": (0.28, 0.09, 0.06),
        "mid": (0.72, 0.30, 0.16),
        "haze": (0.94, 0.54, 0.32),
        "sun_tint": (1.25, 0.68, 0.32),
        "sun_col": (1.0, 0.72, 0.46),
        "amb_col": (0.56, 0.38, 0.30),
        "sun_dir": (0.52, 0.60, 0.61),
        "stars": 0.35,
        "cloud_bright": 0.72,
        "fog_density": 0.0028,
        "terrain_tint": (1.32, 0.76, 0.52),
    },
    "aether": {
        "zenith": (0.05, 0.06, 0.24),
        "mid": (0.16, 0.38, 0.68),
        "haze": (0.34, 0.76, 0.88),
        "sun_tint": (0.55, 0.96, 1.15),
        "sun_col": (0.72, 0.95, 1.0),
        "amb_col": (0.40, 0.52, 0.68),
        "sun_dir": (-0.38, 0.68, 0.62),
        "stars": 0.92,
        "cloud_bright": 0.68,
        "fog_density": 0.0023,
        "terrain_tint": (0.66, 0.88, 1.24),
    },
}

PLANET_META: Dict[str, Tuple[str, float, Tuple[int, int, int]]] = {
    "meadow": ("VERDANT MEADOW (1.0G)", 1.0, (124, 235, 160)),
    "mars": ("CRIMSON ARES (0.68G)", 0.68, (255, 145, 78)),
    "aether": ("AETHERIA PRIME (0.56G)", 0.56, (120, 242, 255)),
}


def make_sky_dome_node(radius: float = 420.0, rings: int = 24, slices: int = 36) -> NodePath:
    """Create a GLSL-shaded painted sky dome with volumetric clouds, sun disk, stars & Unlimited Void."""
    lib = HDAssetLibrary.get()
    vdata = GeomVertexData("sky_dome", GeomVertexFormat.getV3(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    tris = GeomTriangles(Geom.UHStatic)

    for r in range(rings + 1):
        elev = -0.18 + (math.pi * 0.5 + 0.18) * (r / rings)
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
    p = SKY_PRESETS["meadow"]
    np_sky.setShaderInput("u_zenith", Vec3(*p["zenith"]))
    np_sky.setShaderInput("u_mid", Vec3(*p["mid"]))
    np_sky.setShaderInput("u_haze", Vec3(*p["haze"]))
    np_sky.setShaderInput("u_sun_dir", Vec3(*p["sun_dir"]))
    np_sky.setShaderInput("u_sun_tint", Vec3(*p["sun_tint"]))
    np_sky.setShaderInput("u_stars", float(p["stars"]))
    np_sky.setShaderInput("u_cloud_bright", float(p["cloud_bright"]))
    np_sky.setLightOff(1)
    np_sky.setFogOff(1)
    np_sky.setBin("background", 0)
    np_sky.setDepthWrite(False)
    np_sky.setDepthTest(False)
    return np_sky


def make_mountain_ring_node(distant: bool) -> NodePath:
    """Vectorized port of game_web/src/world/sky.ts mountains(): distant aerial-perspective peak ring."""
    seg_a, seg_r = 128, 10
    j_g, i_g = np.meshgrid(np.linspace(0.0, 1.0, seg_r + 1), np.linspace(0.0, 2.0 * math.pi, seg_a + 1), indexing="ij")
    rad = (280.0 if distant else 165.0) + j_g * (95.0 if distant else 70.0)
    phase = 1.7 if distant else 0.5

    broad = np.power(0.5 + 0.5 * np.sin(np.cos(i_g) * 2.4 + phase) * np.cos(np.sin(i_g) * 2.4 - phase), 1.3)
    crags = 0.5 * np.sin(i_g * 9.0 + j_g * 2.2) + 0.35 * np.cos(i_g * 17.0 - phase)
    amp = (68.0 if distant else 32.0) + broad * (74.0 if distant else 44.0) + crags * (26.0 if distant else 14.0)
    h = np.maximum(0.0, amp * np.sin(math.pi * np.power(j_g, 0.82)) - 6.0)

    px = np.cos(i_g) * rad
    py = 48.0 + np.sin(i_g) * rad
    pz = h - 8.0

    # Blend lush foothill green -> alpine slate rock -> snow peaks -> horizon aerial haze
    rock_k = np.clip(h / 65.0, 0.0, 1.0)
    snow_k = np.clip((h - 78.0) / 36.0, 0.0, 1.0) * (0.82 if distant else 0.22)
    cr = 0.30 * (1.0 - rock_k) + 0.40 * rock_k
    cg = 0.52 * (1.0 - rock_k) + 0.48 * rock_k
    cb = 0.38 * (1.0 - rock_k) + 0.62 * rock_k
    cr = cr * (1.0 - snow_k) + 0.96 * snow_k
    cg = cg * (1.0 - snow_k) + 0.98 * snow_k
    cb = cb * (1.0 - snow_k) + 1.00 * snow_k

    haze_k = (0.64 if distant else 0.40) + 0.16 * j_g
    cr = cr * (1.0 - haze_k) + 0.68 * haze_k
    cg = cg * (1.0 - haze_k) + 0.82 * haze_k
    cb = cb * (1.0 - haze_k) + 0.94 * haze_k

    total = (seg_r + 1) * (seg_a + 1)
    packed = np.zeros((total, 12), dtype=np.float32)
    packed[:, 0] = px.reshape(-1)
    packed[:, 1] = py.reshape(-1)
    packed[:, 2] = pz.reshape(-1)
    packed[:, 5] = 1.0
    packed[:, 6] = cr.reshape(-1)
    packed[:, 7] = cg.reshape(-1)
    packed[:, 8] = cb.reshape(-1)
    packed[:, 9] = 1.0

    vdata = GeomVertexData("mountains", get_packed_v3n3c4t2_format(), Geom.UHStatic)
    vdata.uncleanSetNumRows(total)
    vdata.modifyArray(0).modifyHandle().setData(packed.tobytes())

    jr, ir = np.meshgrid(np.arange(seg_r, dtype=np.uint32), np.arange(seg_a, dtype=np.uint32), indexing="ij")
    row = seg_a + 1
    a0 = (jr * row + ir).reshape(-1)
    tri_idx = np.empty(len(a0) * 6, dtype=np.uint32)
    tri_idx[0::6] = a0
    tri_idx[1::6] = a0 + 1
    tri_idx[2::6] = a0 + row
    tri_idx[3::6] = a0 + 1
    tri_idx[4::6] = a0 + row + 1
    tri_idx[5::6] = a0 + row

    tris = GeomTriangles(Geom.UHStatic)
    tris.setIndexType(Geom.NTUint32)
    tris.modifyVertices().uncleanSetNumRows(len(tri_idx))
    tris.modifyVertices().modifyHandle().setData(tri_idx.tobytes())

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    gn = GeomNode("high_peaks" if distant else "foothills")
    gn.addGeom(geom)
    np_m = NodePath(gn)
    np_m.setLightOff(1)
    np_m.setFogOff(1)
    np_m.setTwoSided(True)
    return np_m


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
    """Manages the Sunlit Valley terrain, sky moods, 3 planets, stream, grass, Quaternius forest, village, monuments & props."""

    def __init__(self, render_root: NodePath, rng_seed: int = 42, enable_shadows: bool = True, headless: bool = False) -> None:
        self.render = render_root
        self.rng = random.Random(rng_seed)
        self.assets = HDAssetLibrary.get()
        self.kit = ValleyAssetKit.get()
        self.headless = headless

        self.mood: str = "meadow"
        self.planet: str = "meadow"
        self.sun_dir = Vec3(*SKY_PRESETS["meadow"]["sun_dir"])
        self.fog_color = Vec3(*SKY_PRESETS["meadow"]["haze"])
        self.fog_density: float = float(SKY_PRESETS["meadow"]["fog_density"])

        self.render.setShaderAuto()

        # 1. Painted GLSL Sky Dome + Distant Foothills & Snow Peaks + Cosmic Ringed Sky Planet
        self.sky_np = make_sky_dome_node()
        self.sky_np.reparentTo(self.render)
        self.mountains_root = self.render.attachNewNode("distant_mountains")
        make_mountain_ring_node(distant=False).reparentTo(self.mountains_root)
        make_mountain_ring_node(distant=True).reparentTo(self.mountains_root)
        self.sky_planet_np = self._build_cosmic_sky_planet()
        self.clouds: List[Tuple[NodePath, float, float]] = []

        # 2. Sunlit Meadow Lighting + Real-Time 2048x2048 Shadow Map + Soft Aerial Haze Fog
        self._setup_lighting_and_fog(enable_shadows=enable_shadows)

        # 3. Deformable Sunlit Valley Terrain (with Rocky Trail texture from game_web if present)
        self.terrain = DeformableHighlandTerrain()
        trail_tex = self.kit.load_image_texture(Path("tex") / "trail_color.webp", repeat=True, flip_y=True)
        # Keep subtle micro-grain detail so vertex colors (meadow green, golden dirt path, sandy stream) read vividly
        self.terrain.node_path.setTexture(self.assets.textures["terrain_detail"])
        self.terrain.node_path.setMaterial(self.assets.materials["terrain"])
        self.terrain.node_path.reparentTo(self.render)
        self._trail_tex = trail_tex

        # 4. Sparkling GLSL Stream, GPU Wind/Blast Grass & Wildflower Meadow, and Epic Monuments
        self.stream = ValleyStream3D(self.render, self.terrain)
        grass_blades = 900 if headless else 11000
        self.grass = ValleyGrassField(self.render, self.terrain, blade_count=grass_blades)
        self.monuments = ValleyMonuments3D(self.render, self.terrain)

        # 5. Scenic Architecture, Village Windmill, Stone Watchtower, Sanctuary Gate & Quaternius 3D Forest
        self.brazier_flames: List[NodePath] = []
        self.windmill_sails_np = self._build_scenic_architecture_and_forest()

        # 6. Interactive 3D Roadside & Meadow Props + Tumbling 3D Debris
        self.props_root = self.render.attachNewNode("props_root")
        self.debris_root = self.render.attachNewNode("debris_root")
        self.props: List[WorldProp3D] = []
        self.debris: List[DebrisChunk3D] = []
        self.populate_props()

    def _build_cosmic_sky_planet(self) -> NodePath:
        """Giant ringed gas giant + moon looming on the horizon when warped to Crimson Ares or Aetheria Prime."""
        grp = self.render.attachNewNode("cosmic_sky_planet")
        grp.setPos(-140.0, 290.0, 125.0)
        grp.setLightOff(1)
        grp.setFogOff(1)
        orb = make_sphere_node("gas_giant", 34.0, 18, 24, color=(0.96, 0.56, 0.42, 1.0))
        orb.reparentTo(grp)
        ring = make_ring_disc_node("planet_rings", 46.0, 74.0, slices=40, color=(1.0, 0.82, 0.62, 0.55))
        ring.setHpr(18.0, 68.0, -22.0)
        ring.reparentTo(grp)
        moon = make_sphere_node("planet_moon", 8.5, 12, 16, color=(0.82, 0.90, 1.0, 1.0))
        moon.setPos(72.0, -18.0, 24.0)
        moon.reparentTo(grp)
        grp.hide()
        return grp

    def _setup_lighting_and_fog(self, enable_shadows: bool = True) -> None:
        p = SKY_PRESETS["meadow"]
        self.amb_light = AmbientLight("valley_ambient")
        self.amb_light.setColor(Vec4(*p["amb_col"], 1.0))
        amb_np = self.render.attachNewNode(self.amb_light)
        self.render.setLight(amb_np)

        self.sun_light = DirectionalLight("valley_sunlight")
        self.sun_light.setColor(Vec4(*p["sun_col"], 1.0))
        if enable_shadows:
            self.sun_light.setShadowCaster(True, 2048, 2048)
            lens = self.sun_light.getLens()
            lens.setFilmSize(165.0, 185.0)
            lens.setNearFar(5.0, 260.0)
        self.sun_np = self.render.attachNewNode(self.sun_light)
        self.sun_np.setPos(58.0, -28.0, 96.0)
        self.sun_np.lookAt(0.0, 48.0, 0.0)
        self.render.setLight(self.sun_np)

        rim_light = DirectionalLight("sky_fill_rim")
        rim_light.setColor(Vec4(0.24, 0.30, 0.38, 1.0))
        rim_np = self.render.attachNewNode(rim_light)
        rim_np.setHpr(165.0, -18.0, 0.0)
        self.render.setLight(rim_np)

        self.fog = Fog("valley_aerial_haze")
        self.fog.setColor(*p["haze"])
        self.fog.setExpDensity(float(p["fog_density"]))
        self.render.setFog(self.fog)

    def _apply_sky_preset(self, key: str) -> None:
        p = SKY_PRESETS[key]
        self.sun_dir = Vec3(*p["sun_dir"])
        self.fog_color = Vec3(*p["haze"])
        self.fog_density = float(p["fog_density"])
        self.sky_np.setShaderInput("u_zenith", Vec3(*p["zenith"]))
        self.sky_np.setShaderInput("u_mid", Vec3(*p["mid"]))
        self.sky_np.setShaderInput("u_haze", Vec3(*p["haze"]))
        self.sky_np.setShaderInput("u_sun_dir", self.sun_dir)
        self.sky_np.setShaderInput("u_sun_tint", Vec3(*p["sun_tint"]))
        self.sky_np.setShaderInput("u_stars", float(p["stars"]))
        self.sky_np.setShaderInput("u_cloud_bright", float(p["cloud_bright"]))
        self.amb_light.setColor(Vec4(*p["amb_col"], 1.0))
        self.sun_light.setColor(Vec4(*p["sun_col"], 1.0))
        self.fog.setColor(*p["haze"])
        self.fog.setExpDensity(self.fog_density)
        tt = p["terrain_tint"]
        self.terrain.node_path.setColorScale(tt[0], tt[1], tt[2], 1.0)
        self.mountains_root.setColorScale(tt[0], tt[1], tt[2], 1.0)

    def cycle_mood(self) -> str:
        """Cycle Sunlit Meadow -> Golden Sunset -> Enchanted Twilight (when on Verdant Meadow)."""
        order = ("meadow", "sunset", "twilight")
        self.mood = order[(order.index(self.mood) + 1) % len(order)] if self.mood in order else "meadow"
        if self.planet == "meadow":
            self._apply_sky_preset(self.mood)
        return self.mood.upper()

    def set_planet(self, planet: str) -> Tuple[str, float, Tuple[int, int, int]]:
        """Switch planetary world (Verdant Meadow, Crimson Ares, Aetheria Prime) & return `(title, grav_scale, rgb)`."""
        self.planet = planet if planet in PLANET_META else "meadow"
        preset_key = self.mood if self.planet == "meadow" else self.planet
        self._apply_sky_preset(preset_key)
        self.stream.set_planet(self.planet)
        self.grass.set_planet(self.planet)
        self.monuments.set_planet(self.planet)
        if self.planet == "meadow":
            self.sky_planet_np.hide()
        else:
            self.sky_planet_np.show()
            if self.planet == "mars":
                self.sky_planet_np.setColorScale(1.05, 0.72, 0.55, 1.0)
            else:
                self.sky_planet_np.setColorScale(0.62, 0.92, 1.15, 1.0)
        return PLANET_META[self.planet]

    def _build_scenic_architecture_and_forest(self) -> NodePath:
        arch = self.render.attachNewNode("valley_architecture_and_forest")

        # A. Stone Village Windmill with Spinning Wooden Sails on Left Meadow Rise (-25, 40)
        wx_m, wy_m = -25.0, 40.0
        wz_m = self.terrain.get_height_at(wx_m, wy_m) - 0.5
        mill = arch.attachNewNode("village_windmill")
        mill.setPos(wx_m, wy_m, wz_m)
        tower_m = make_cylinder_node("mill_tower", 3.6, 2.5, 11.5, slices=16, color=(0.88, 0.84, 0.76, 1.0))
        tower_m.setTexture(self.assets.textures["stone_masonry"])
        tower_m.reparentTo(mill)
        cap_m = make_cylinder_node("mill_cap", 2.85, 0.1, 3.8, slices=16, color=(0.72, 0.24, 0.18, 1.0))
        cap_m.setPos(0.0, 0.0, 11.5)
        cap_m.reparentTo(mill)
        sails_hub = mill.attachNewNode("windmill_rotor")
        sails_hub.setPos(0.0, -2.75, 10.2)
        boss = make_sphere_node("mill_boss", 0.52, 10, 12, color=(0.36, 0.24, 0.16, 1.0))
        boss.reparentTo(sails_hub)
        for k in range(4):
            arm_p = sails_hub.attachNewNode(f"sail_{k}")
            arm_p.setR(k * 90.0)
            spar = make_box_node("spar", 0.18, 0.16, 6.8, color=(0.42, 0.28, 0.16, 1.0))
            spar.reparentTo(arm_p)
            canvas = make_box_node("sail_cloth", 1.35, 0.06, 5.2, color=(0.96, 0.92, 0.84, 1.0))
            canvas.setPos(0.75, -0.05, 1.2)
            canvas.reparentTo(arm_p)

        # B. Stone Bridge Crossing the Crystal Valley Stream on the Main Road
        by_br = 60.0
        bx_br = self.terrain.road_center_x(by_br)
        _, wz_st = self.terrain.stream_info(bx_br, by_br)
        bridge = arch.attachNewNode("stone_stream_bridge")
        bridge.setPos(bx_br, by_br, wz_st + 0.15)
        deck = make_box_node("bridge_deck", 7.4, 9.6, 0.65, color=(0.64, 0.62, 0.58, 1.0))
        deck.setTexture(self.assets.textures["stone_masonry"])
        deck.reparentTo(bridge)
        for sx in (-3.45, 3.45):
            parapet = make_box_node("bridge_wall", 0.48, 9.6, 1.05, color=(0.58, 0.56, 0.52, 1.0))
            parapet.setTexture(self.assets.textures["stone_masonry"])
            parapet.setPos(sx, 0.0, 0.55)
            parapet.reparentTo(bridge)

        # C. Movement Lab Stone Watchtower, Village Well & Gothic Fountain (when kit available)
        wt_proto = self.kit.get_kit_node("Watchtower")
        if wt_proto is not None:
            wt = wt_proto.copyTo(arch)
            wt.setPos(24.0, 74.0, self.terrain.get_height_at(24.0, 74.0) - 0.3)
            wt.setH(-35.0)
        well_proto = self.kit.get_kit_node("Well_Stone")
        if well_proto is not None:
            wl = well_proto.copyTo(arch)
            wl.setPos(-11.5, 34.0, self.terrain.get_height_at(-11.5, 34.0))

        # D. Sanctuary Pagoda & Vermilion Torii Gate on Far Valley Ridge (uniting JJK & Arcane Valley!)
        cx, cy = -30.0, 108.0
        cz = self.terrain.get_height_at(cx, cy) - 1.0
        pagoda = arch.attachNewNode("jujutsu_high_pagoda")
        pagoda.setPos(cx, cy, cz)
        base_hall = make_box_node("sanctuary_base", 13.0, 10.5, 3.8, color=(0.34, 0.32, 0.36, 1.0))
        base_hall.setTexture(self.assets.textures["stone_masonry"])
        base_hall.reparentTo(pagoda)
        for tier in range(4):
            tz = 3.8 + tier * 3.8
            span = 10.2 - tier * 1.7
            core_b = make_box_node(f"pagoda_core_{tier}", span * 0.68, span * 0.68, 3.2, color=(0.92, 0.88, 0.80, 1.0))
            core_b.setPos(0.0, 0.0, tz)
            core_b.reparentTo(pagoda)
            eave = make_cylinder_node(f"pagoda_roof_{tier}", span * 0.76, span * 0.26, 1.5, slices=4, color=(0.78, 0.20, 0.20, 1.0))
            eave.setH(45.0)
            eave.setPos(0.0, 0.0, tz + 2.9)
            eave.reparentTo(pagoda)

        gy = 116.0
        gx = self.terrain.road_center_x(gy)
        gz = self.terrain.get_height_at(gx, gy)
        gate = arch.attachNewNode("shrine_torii_gate")
        gate.setPos(gx, gy, gz)
        for side in (-5.8, 5.8):
            pil = make_cylinder_node("torii_pillar", 0.92, 0.80, 11.0, slices=16, color=(0.86, 0.18, 0.18, 1.0))
            pil.setPos(side, 0.0, 0.0)
            pil.reparentTo(gate)
            brazier = make_sphere_node("cursed_lantern", 0.95, 12, 14, color=(1.0, 0.78, 0.32, 1.0))
            apply_plasma_orb_shader(brazier, (1.0, 0.96, 0.75, 0.95), (1.0, 0.48, 0.12, 0.9), intensity=1.6, turbulence=1.4, additive=True)
            brazier.setPos(side, -1.4, 8.5)
            brazier.reparentTo(gate)
            self.brazier_flames.append(brazier)
        kasagi = make_box_node("torii_kasagi", 16.5, 1.5, 1.2, color=(0.88, 0.18, 0.18, 1.0))
        kasagi.setPos(0.0, 0.0, 10.6)
        kasagi.reparentTo(gate)

        # E. Quaternius Stylized Nature Forest, Hero Trees, Twisted Trees, Bushes, Flowers & Stream Rocks!
        scenic_rng = random.Random(314)
        broadleaf_names = ["CommonTree_1", "CommonTree_2", "CommonTree_1", "CommonTree_2", "CommonTree_5"]
        pine_names = ["Pine_1", "Pine_2", "Pine_3", "Pine_4"]
        twisted_names = ["TwistedTree_1", "TwistedTree_2", "TwistedTree_3"]
        rock_names = ["Rock_Medium_1", "Rock_Medium_2", "Rock_Medium_3"]

        # Hero trees & outer forest perimeter
        tree_count = 16 if self.headless else 82
        placed_xy: List[Tuple[float, float]] = []
        for t_i in range(tree_count * 4):
            if len(placed_xy) >= tree_count:
                break
            tx = scenic_rng.uniform(-78.0, 78.0)
            ty = scenic_rng.uniform(-8.0, 126.0)
            # Keep main road & foreground view corridor clear
            if abs(tx - self.terrain.road_center_x(ty)) < (16.5 if ty < 48.0 else 11.5):
                continue
            sd, _ = self.terrain.stream_info(tx, ty)
            if sd < STREAM_HALF_WIDTH + 2.5:
                continue
            if math.hypot(tx - 30.0, ty - 46.0) < 9.5 or math.hypot(tx + 25.0, ty - 40.0) < 9.0:
                continue
            if any(math.hypot(tx - ox, ty - oy) < 6.2 for ox, oy in placed_xy):
                continue
            placed_xy.append((tx, ty))
            tz = self.terrain.get_height_at(tx, ty) - 0.15
            if tz > 8.5 and scenic_rng.random() < 0.55:
                tname = scenic_rng.choice(pine_names)
            elif scenic_rng.random() < 0.18:
                tname = scenic_rng.choice(twisted_names)
            else:
                tname = scenic_rng.choice(broadleaf_names)
            proto = self.kit.get_nature_node(tname)
            if proto is not None:
                inst = proto.copyTo(arch)
                sc = scenic_rng.uniform(1.55, 2.35)
                inst.setScale(sc)
                inst.setH(scenic_rng.uniform(0.0, 360.0))
                inst.setPos(tx, ty, tz)
                tint_v = scenic_rng.uniform(0.92, 1.08)
                inst.setColorScale(tint_v, min(1.12, tint_v * 1.03), tint_v * 0.95, 1.0)

        # Stream-bank boulders & path flower clusters
        deco_count = 8 if self.headless else 38
        for d_i in range(deco_count):
            sx = scenic_rng.uniform(-58.0, 58.0)
            sy = self.terrain.stream_center_y(sx) + scenic_rng.choice((-1.0, 1.0)) * scenic_rng.uniform(2.6, 5.2)
            sz = self.terrain.get_height_at(sx, sy) - 0.08
            rproto = self.kit.get_nature_node(scenic_rng.choice(rock_names))
            if rproto is not None:
                rk = rproto.copyTo(arch)
                rk.setScale(scenic_rng.uniform(0.75, 1.45))
                rk.setH(scenic_rng.uniform(0.0, 360.0))
                rk.setPos(sx, sy, sz)

        flower_count = 6 if self.headless else 34
        for f_i in range(flower_count):
            fy = scenic_rng.uniform(4.0, 102.0)
            fx = self.terrain.road_center_x(fy) + scenic_rng.choice((-1.0, 1.0)) * scenic_rng.uniform(3.4, 7.5)
            fz = self.terrain.get_height_at(fx, fy) - 0.04
            fname = scenic_rng.choice(["Bush_Common_Flowers", "Flower_3_Group", "Flower_4_Group", "Fern_1"])
            fproto = self.kit.get_nature_node(fname)
            if fproto is not None:
                fl = fproto.copyTo(arch)
                fl.setScale(0.42 if "Flower" in fname else 0.95)
                fl.setH(scenic_rng.uniform(0.0, 360.0))
                fl.setPos(fx, fy, fz)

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
            q_tree = self.kit.get_nature_node(f"CommonTree_{1 + int(seed) % 5}")
            if q_tree is not None:
                inst = q_tree.copyTo(foliage)
                inst.setScale(1.85)
                inst.setH((seed * 57.0) % 360.0)
            else:
                trunk = make_cylinder_node("trunk", 0.64, 0.38, 4.0, slices=14, color=(0.36, 0.24, 0.20, 1.0))
                trunk.setTexture(self.assets.textures["wood_bark"])
                trunk.reparentTo(intact)
                for ox, oy, oz, rad, col in (
                    (0.0, 0.0, 5.2, 2.45, (0.32, 0.72, 0.28, 1.0)),
                    (-1.45, 0.45, 4.4, 1.85, (0.28, 0.64, 0.24, 1.0)),
                    (1.45, -0.35, 4.5, 1.92, (0.38, 0.76, 0.32, 1.0)),
                ):
                    sp = make_sphere_node("canopy", rad, 14, 18, color=col)
                    sp.setPos(ox, oy, oz)
                    sp.reparentTo(foliage)
            for bx, by, bz in ((-1.2, -1.1, 5.2), (1.3, -0.9, 5.0), (0.0, -1.6, 5.8)):
                bl = make_sphere_node("blossom", 0.42, 8, 10, color=(1.0, 0.78, 0.88, 1.0))
                bl.setMaterial(self.assets.materials["sakura"])
                bl.setPos(bx, by, bz)
                bl.reparentTo(blossom_np)
            st = make_cylinder_node("char_stump", 0.65, 0.52, 1.3, slices=12, color=(0.24, 0.18, 0.14, 1.0))
            st.setTexture(self.assets.textures["wood_bark"])
            st.reparentTo(stump)

        elif kind == "pine_tree":
            q_pine = self.kit.get_nature_node(f"Pine_{1 + int(seed) % 5}")
            if q_pine is not None:
                inst = q_pine.copyTo(foliage)
                inst.setScale(1.95)
                inst.setH((seed * 73.0) % 360.0)
            else:
                trunk = make_cylinder_node("trunk", 0.50, 0.28, 3.2, slices=12, color=(0.48, 0.30, 0.18, 1.0))
                trunk.setTexture(self.assets.textures["wood_bark"])
                trunk.reparentTo(intact)
                for tz, rb, ht, col in (
                    (2.0, 2.7, 3.4, (0.15, 0.50, 0.21, 1.0)),
                    (3.8, 2.25, 3.2, (0.19, 0.58, 0.24, 1.0)),
                    (5.4, 1.75, 2.9, (0.24, 0.66, 0.28, 1.0)),
                ):
                    cone = make_cylinder_node("pine_tier", rb, 0.05, ht, slices=16, color=col)
                    cone.setTexture(self.assets.textures["foliage"])
                    cone.setPos(0.0, 0.0, tz)
                    cone.reparentTo(foliage)
            st = make_cylinder_node("char_stump", 0.52, 0.42, 1.2, slices=12, color=(0.24, 0.18, 0.14, 1.0))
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

    def update(
        self,
        dt: float,
        time_sec: float,
        player_pos: Optional[Vec3] = None,
        cam_pos: Optional[Vec3] = None,
        gravity_scale: float = 1.0,
    ) -> List[WorldProp3D]:
        """Animate sky, stream, grass, monuments, windmill, swaying 3D trees, burning props, and debris."""
        p_pos = player_pos if player_pos is not None else Vec3(0.0, 0.0, 0.0)
        c_pos = cam_pos if cam_pos is not None else Vec3(0.0, 0.0, 4.4)

        self.sky_np.setPos(c_pos.x, c_pos.y, 0.0)
        self.sky_np.setShaderInput("u_time", float(time_sec))
        for bf in self.brazier_flames:
            bf.setShaderInput("u_time", float(time_sec))

        self.stream.update(time_sec, c_pos, self.sun_dir, self.fog_color, self.fog_density)
        self.grass.update(dt, time_sec, p_pos, c_pos, self.sun_dir, self.fog_color, self.fog_density)

        # Rotate 3D village windmill sails
        self.windmill_sails_np.setR((time_sec * 36.0) % 360.0)

        newly_burned_out: List[WorldProp3D] = []
        for p in self.props:
            p.root_np.setZ(self.terrain.get_height_at(p.x, p.y))

            p.sway_kick = max(0.0, p.sway_kick - dt * 2.6)
            wind_deg = math.sin(time_sec * 1.8 + p.seed) * 2.0 + math.sin(time_sec * 15.0) * p.sway_kick * 12.0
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

        for chunk in list(self.debris):
            chunk.life -= dt
            chunk.vel.z -= 26.0 * gravity_scale * dt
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
