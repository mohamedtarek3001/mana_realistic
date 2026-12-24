"""Living Valley Environment from game_web: Sparkling Stream, GPU Grass & Wildflowers, Sky Citadel,
Dimensional Stargate, Astrolabe, Aqueduct, Bird Flocks, Butterflies, Sheep, Chickens, Bouncy Toadstools,
Volatile Arcane Crystals, and Ancient Stone Guardian Mini-Boss."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from panda3d.core import (
    ColorBlendAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from spellcaster.gltf_loader import get_packed_v3n3c4t2_format
from spellcaster.hd_shaders import HDAssetLibrary, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    STREAM_HALF_WIDTH,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
    make_uv_quad_node,
)


PlanetId = str  # "meadow" | "mars" | "aether"


# ---------------------------------------------------------------------------
# 1. Sparkling Flowing Valley Stream (port of game_web/src/world/water.ts)
# ---------------------------------------------------------------------------

class ValleyStream3D:
    """Stylized GLSL stream ribbon winding across the valley floor."""

    def __init__(self, parent: NodePath, terrain: DeformableHighlandTerrain) -> None:
        self.terrain = terrain
        self.lib = HDAssetLibrary.get()
        self.node_path = self._build_ribbon(parent)
        self.set_planet("meadow")

    def _build_ribbon(self, parent: NodePath) -> NodePath:
        half_w = STREAM_HALF_WIDTH + 1.05
        xs = np.linspace(-98.0, 98.0, 96)
        vdata = GeomVertexData("valley_stream", GeomVertexFormat.getV3c4t2(), Geom.UHStatic)
        vw = GeomVertexWriter(vdata, "vertex")
        cw = GeomVertexWriter(vdata, "color")
        tw = GeomVertexWriter(vdata, "texcoord")
        tris = GeomTriangles(Geom.UHStatic)

        along = 0.0
        prev_pt: Optional[Tuple[float, float]] = None
        for i, x in enumerate(xs):
            xf = float(x)
            yf = self.terrain.stream_center_y(xf)
            xm = float(xs[max(0, i - 1)])
            xp = float(xs[min(len(xs) - 1, i + 1)])
            tx = xp - xm
            ty = self.terrain.stream_center_y(xp) - self.terrain.stream_center_y(xm)
            tl = max(1e-4, math.hypot(tx, ty))
            fx, fy = tx / tl, ty / tl
            nx, ny = -fy, fx
            if prev_pt is not None:
                along += math.hypot(xf - prev_pt[0], yf - prev_pt[1])
            prev_pt = (xf, yf)
            _, wz = self.terrain.stream_info(xf, yf)

            # Encode unit flow direction in RG [0..1]
            cr, cg = fx * 0.5 + 0.5, fy * 0.5 + 0.5
            vw.addData3(xf - nx * half_w, yf - ny * half_w, wz)
            cw.addData4(cr, cg, 1.0, 1.0)
            tw.addData2(-1.0, along / (half_w * 2.0))

            vw.addData3(xf + nx * half_w, yf + ny * half_w, wz)
            cw.addData4(cr, cg, 1.0, 1.0)
            tw.addData2(1.0, along / (half_w * 2.0))

            if i > 0:
                k = (i - 1) * 2
                tris.addVertices(k, k + 2, k + 1)
                tris.addVertices(k + 1, k + 2, k + 3)

        geom = Geom(vdata)
        geom.addPrimitive(tris)
        gn = GeomNode("valley_stream")
        gn.addGeom(geom)
        np_w = parent.attachNewNode(gn)
        np_w.setShader(self.lib.water_shader, 10)
        np_w.setTwoSided(True)
        np_w.setLightOff(10)
        np_w.setFogOff(10)
        np_w.setTransparency(TransparencyAttrib.MAlpha)
        np_w.setDepthWrite(False)
        np_w.setBin("fixed", 18)
        np_w.setShaderInput("u_time", 0.0)
        np_w.setShaderInput("u_cam_pos", Vec3(0.0, 0.0, 4.4))
        np_w.setShaderInput("u_sun_dir", Vec3(0.45, 0.55, 0.70))
        np_w.setShaderInput("u_fog_col", Vec3(0.68, 0.82, 0.94))
        np_w.setShaderInput("u_fog_density", 0.0028)
        return np_w

    def set_planet(self, planet: PlanetId) -> None:
        if planet == "mars":
            self.node_path.setShaderInput("u_deep", Vec3(0.55, 0.14, 0.05))
            self.node_path.setShaderInput("u_shallow", Vec3(0.95, 0.42, 0.12))
            self.node_path.setShaderInput("u_sky", Vec3(0.96, 0.62, 0.36))
            self.node_path.setShaderInput("u_foam", Vec3(1.0, 0.84, 0.48))
        elif planet == "aether":
            self.node_path.setShaderInput("u_deep", Vec3(0.14, 0.12, 0.58))
            self.node_path.setShaderInput("u_shallow", Vec3(0.22, 0.82, 0.96))
            self.node_path.setShaderInput("u_sky", Vec3(0.48, 0.35, 0.88))
            self.node_path.setShaderInput("u_foam", Vec3(0.75, 0.96, 1.0))
        else:
            self.node_path.setShaderInput("u_deep", Vec3(0.08, 0.36, 0.48))
            self.node_path.setShaderInput("u_shallow", Vec3(0.26, 0.66, 0.64))
            self.node_path.setShaderInput("u_sky", Vec3(0.62, 0.80, 0.92))
            self.node_path.setShaderInput("u_foam", Vec3(0.90, 0.96, 0.99))

    def update(self, time_sec: float, cam_pos: Vec3, sun_dir: Vec3, fog_col: Vec3, fog_density: float) -> None:
        self.node_path.setShaderInput("u_time", float(time_sec))
        self.node_path.setShaderInput("u_cam_pos", cam_pos)
        self.node_path.setShaderInput("u_sun_dir", sun_dir)
        self.node_path.setShaderInput("u_fog_col", fog_col)
        self.node_path.setShaderInput("u_fog_density", float(fog_density))


# ---------------------------------------------------------------------------
# 2. GPU Wind-Swaying Grass & Wildflower Meadow (port of game_web/src/world/grass.ts)
# ---------------------------------------------------------------------------

@dataclass
class GrassBlast:
    x: float
    y: float
    r0: float
    r1: float
    strength: float
    age: float = 0.0
    life: float = 0.85


class ValleyGrassField:
    """Single-draw-call vectorized multi-segment curved grass & wildflower meadow with blast flattening."""

    def __init__(self, parent: NodePath, terrain: DeformableHighlandTerrain, blade_count: int = 5800) -> None:
        self.terrain = terrain
        self.lib = HDAssetLibrary.get()
        self.blasts: List[GrassBlast] = []
        self.node_path = self._build_meadow(parent, blade_count)
        self.set_planet("meadow")

    def _build_meadow(self, parent: NodePath, count: int) -> NodePath:
        rng = np.random.default_rng(707)
        # Concentrate lush grass & wildflower drifts across the visible sunlit valley floor!
        xs = rng.uniform(-48.0, 48.0, count * 2).astype(np.float32)
        ys = rng.uniform(2.0, 96.0, count * 2).astype(np.float32)

        kept_x: List[float] = []
        kept_y: List[float] = []
        kept_z: List[float] = []
        for x, y in zip(xs, ys):
            dens = self.terrain.grass_density(float(x), float(y))
            if dens > 0.25 and rng.random() < dens:
                kept_x.append(float(x))
                kept_y.append(float(y))
                kept_z.append(self.terrain.get_height_at(float(x), float(y)))
                if len(kept_x) >= count:
                    break

        n = len(kept_x)
        if n == 0:
            return parent.attachNewNode("empty_grass")

        bx = np.array(kept_x, dtype=np.float32)
        by = np.array(kept_y, dtype=np.float32)
        bz = np.array(kept_z, dtype=np.float32)
        ang = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)
        ca, sa = np.cos(ang), np.sin(ang)
        tall = rng.uniform(0.52, 1.05, n).astype(np.float32)
        wid = rng.uniform(0.065, 0.11, n).astype(np.float32)
        lean = rng.uniform(0.10, 0.26, n).astype(np.float32)

        # 12% of tufts become vibrant wildflower blossoms in natural meadow drifts!
        drift = np.sin(bx * 0.14 + 1.7) * np.cos(by * 0.16 - 0.9)
        is_flower = (drift + rng.uniform(-0.25, 0.25, n)) > 0.56

        # Each blade is a 2-segment curved tapered ribbon (5 vertices -> 3 triangles = 9 non-indexed or indexed!)
        # Using indexed 5 vertices per blade = super compact memory & GPU cache hit!
        total_v = n * 5
        packed = np.empty((total_v, 12), dtype=np.float32)

        dx_s = ca * wid
        dy_s = sa * wid
        lx_s = -sa * lean
        ly_s = ca * lean

        # Root colors vs sunlit lime/emerald tip colors (or wildflower petals)
        patch = 0.5 + 0.5 * np.sin(bx * 0.08 + by * 0.07)
        root_r = 0.14 + 0.06 * patch
        root_g = 0.34 + 0.08 * patch
        root_b = 0.11 + 0.04 * patch

        tip_r = 0.38 + 0.22 * patch
        tip_g = 0.68 + 0.14 * patch
        tip_b = 0.22 + 0.06 * (1.0 - patch)

        flower_palette = np.array(
            [
                [1.0, 0.86, 0.24],
                [0.98, 0.96, 0.92],
                [0.88, 0.52, 0.98],
                [0.45, 0.78, 1.0],
                [1.0, 0.52, 0.66],
            ],
            dtype=np.float32,
        )
        f_idx = rng.integers(0, len(flower_palette), size=n)
        fl_col = flower_palette[f_idx]
        tip_r = np.where(is_flower, fl_col[:, 0], tip_r)
        tip_g = np.where(is_flower, fl_col[:, 1], tip_g)
        tip_b = np.where(is_flower, fl_col[:, 2], tip_b)
        wid_top = np.where(is_flower, wid * 1.65, wid * 0.42)

        # v0, v1: base left/right (h=0); v2, v3: mid left/right (h=0.52); v4: tip (h=1.0)
        v_offs = [
            (-dx_s, -dy_s, np.zeros_like(bz), 0.0, 0.0, root_r, root_g, root_b),
            (dx_s, dy_s, np.zeros_like(bz), 1.0, 0.0, root_r, root_g, root_b),
            (-ca * wid_top + lx_s * 0.35, -sa * wid_top + ly_s * 0.35, tall * 0.54, 0.0, 0.54, (root_r + tip_r) * 0.5, (root_g + tip_g) * 0.5, (root_b + tip_b) * 0.5),
            (ca * wid_top + lx_s * 0.35, sa * wid_top + ly_s * 0.35, tall * 0.54, 1.0, 0.54, (root_r + tip_r) * 0.5, (root_g + tip_g) * 0.5, (root_b + tip_b) * 0.5),
            (lx_s, ly_s, tall, 0.5, 1.0, tip_r, tip_g, tip_b),
        ]
        for vi, (ox, oy, oz, u_c, v_c, cr, cg, cb) in enumerate(v_offs):
            sl = slice(vi, total_v, 5)
            packed[sl, 0] = bx + ox
            packed[sl, 1] = by + oy
            packed[sl, 2] = bz + oz - 0.03
            packed[sl, 3] = -sa
            packed[sl, 4] = ca
            packed[sl, 5] = 0.45
            packed[sl, 6] = cr
            packed[sl, 7] = cg
            packed[sl, 8] = cb
            packed[sl, 9] = 1.0
            packed[sl, 10] = u_c
            packed[sl, 11] = v_c

        vdata = GeomVertexData("valley_grass", get_packed_v3n3c4t2_format(), Geom.UHStatic)
        vdata.uncleanSetNumRows(total_v)
        vdata.modifyArray(0).modifyHandle().setData(packed.tobytes())

        base = (np.arange(n, dtype=np.uint32) * 5)[:, None]
        local_tris = np.array([0, 1, 2, 1, 3, 2, 2, 3, 4], dtype=np.uint32)[None, :]
        tri_idx = (base + local_tris).reshape(-1)

        tris = GeomTriangles(Geom.UHStatic)
        tris.setIndexType(Geom.NTUint32)
        tris.modifyVertices().uncleanSetNumRows(len(tri_idx))
        tris.modifyVertices().modifyHandle().setData(tri_idx.tobytes())

        geom = Geom(vdata)
        geom.addPrimitive(tris)
        gn = GeomNode("valley_grass")
        gn.addGeom(geom)
        np_g = parent.attachNewNode(gn)
        np_g.setTwoSided(True)
        np_g.setShader(self.lib.grass_shader, 10)
        np_g.setLightOff(10)
        np_g.setFogOff(10)
        np_g.setShaderInput("u_time", 0.0)
        np_g.setShaderInput("u_player", Vec3(0.0, 0.0, 0.0))
        np_g.setShaderInput("u_cam_pos", Vec3(0.0, 0.0, 4.4))
        np_g.setShaderInput("u_sun_dir", Vec3(0.45, 0.55, 0.70))
        np_g.setShaderInput("u_fog_col", Vec3(0.68, 0.82, 0.94))
        np_g.setShaderInput("u_fog_density", 0.0028)
        for bi in range(4):
            np_g.setShaderInput(f"u_blast{bi}", Vec4(0.0, 0.0, 0.0, 0.0))
        return np_g

    def add_blast(self, x: float, y: float, radius: float, strength: float = 1.2, life: float = 0.85) -> None:
        if len(self.blasts) >= 4:
            self.blasts.pop(0)
        self.blasts.append(GrassBlast(x=x, y=y, r0=radius * 0.25, r1=radius, strength=strength, life=life))

    def set_planet(self, planet: PlanetId) -> None:
        if planet == "mars":
            self.node_path.setShaderInput("u_tint", Vec3(1.45, 0.72, 0.42))
        elif planet == "aether":
            self.node_path.setShaderInput("u_tint", Vec3(0.55, 1.05, 1.48))
        else:
            self.node_path.setShaderInput("u_tint", Vec3(1.0, 1.0, 1.0))

    def update(self, dt: float, time_sec: float, player_pos: Vec3, cam_pos: Vec3, sun_dir: Vec3, fog_col: Vec3, fog_density: float) -> None:
        for b in list(self.blasts):
            b.age += dt
            if b.age >= b.life:
                self.blasts.remove(b)
        self.node_path.setShaderInput("u_time", float(time_sec))
        self.node_path.setShaderInput("u_player", player_pos)
        self.node_path.setShaderInput("u_cam_pos", cam_pos)
        self.node_path.setShaderInput("u_sun_dir", sun_dir)
        self.node_path.setShaderInput("u_fog_col", fog_col)
        self.node_path.setShaderInput("u_fog_density", float(fog_density))
        for i in range(4):
            if i < len(self.blasts):
                bl = self.blasts[i]
                k = bl.age / max(1e-4, bl.life)
                rad = bl.r0 + (bl.r1 - bl.r0) * math.sqrt(k)
                amp = bl.strength * (1.0 - k)
                self.node_path.setShaderInput(f"u_blast{i}", Vec4(bl.x, bl.y, rad, amp))
            else:
                self.node_path.setShaderInput(f"u_blast{i}", Vec4(0.0, 0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# 3. Epic Landmarks & Interactive Stargate (port of game_web/src/world/monuments.ts)
# ---------------------------------------------------------------------------

class ValleyMonuments3D:
    """Floating Sky Citadel with animated waterfalls, Dimensional Stargate, Astrolabe, and Roman Aqueduct."""

    def __init__(self, parent: NodePath, terrain: DeformableHighlandTerrain) -> None:
        self.terrain = terrain
        self.lib = HDAssetLibrary.get()
        self.root = parent.attachNewNode("valley_monuments")
        self.sky_islands: List[Tuple[NodePath, float, float]] = []
        self.waterfalls: List[NodePath] = []
        self.astrolabe_rings: List[NodePath] = []

        # Interactive Ancient Ruins Dimensional Stargate at (30, 46)
        sg_x, sg_y = 30.0, 46.0
        sg_z = self.terrain.get_height_at(sg_x, sg_y)
        self.portal_pos = Vec3(sg_x, sg_y, sg_z + 3.4)
        self.portal_vortex_np = self._build_stargate(sg_x, sg_y, sg_z)

        self._build_sky_citadel_islands()
        self._build_celestial_astrolabe(-32.0, 56.0)
        self._build_roman_aqueduct()

    def _build_stargate(self, x: float, y: float, z: float) -> NodePath:
        sg = self.root.attachNewNode("dimensional_stargate")
        sg.setPos(x, y, z)
        sg.setH(-28.0)

        # Tiered carved stone dais
        for r_i, (rad, ht, z0) in enumerate(((4.8, 0.45, 0.0), (3.8, 0.45, 0.42))):
            step = make_cylinder_node(f"sg_step_{r_i}", rad, rad * 0.95, ht, slices=20, color=(0.56, 0.58, 0.64, 1.0))
            step.setTexture(self.lib.textures["stone_masonry"])
            step.setPos(0.0, 0.0, z0)
            step.reparentTo(sg)

        # Sculpted stone arch ring + glowing rune pillars
        arch = make_ring_disc_node("sg_arch", 3.1, 4.05, slices=32, color=(0.48, 0.50, 0.58, 1.0))
        arch.setP(90.0)
        arch.setPos(0.0, 0.0, 3.6)
        arch.reparentTo(sg)
        for k in range(8):
            ang = (k / 8.0) * math.pi * 1.3 - math.pi * 0.15
            rx = math.cos(ang) * 3.55
            rz = 3.6 + math.sin(ang) * 3.55
            rune = make_sphere_node("sg_rune", 0.22, 8, 10, color=(0.32, 0.88, 1.0, 1.0))
            rune.setLightOff(1)
            rune.setPos(rx, -0.18, rz)
            rune.reparentTo(sg)

        vortex = make_uv_quad_node("sg_vortex", 6.4, 6.4, vertical=True)
        vortex.setPos(0.0, 0.0, 3.6)
        vortex.setShader(self.lib.portal_shader, 10)
        vortex.setLightOff(10)
        vortex.setFogOff(10)
        vortex.setTransparency(TransparencyAttrib.MAlpha)
        vortex.setDepthWrite(False)
        vortex.setShaderInput("u_time", 0.0)
        vortex.setShaderInput("u_prox", 0.0)
        vortex.setShaderInput("u_col_a", Vec3(0.14, 0.68, 1.0))
        vortex.setShaderInput("u_col_b", Vec3(0.58, 0.24, 1.0))
        vortex.reparentTo(sg)
        return vortex

    def _build_sky_citadel_islands(self) -> None:
        configs = [
            (0.0, 128.0, 56.0, 15.5, 19.0, True, True),
            (-26.0, 116.0, 46.0, 8.2, 11.5, False, True),
            (28.0, 122.0, 50.0, 9.0, 12.5, False, False),
        ]
        for idx, (cx, cy, cz, rx, depth, has_citadel, has_fall) in enumerate(configs):
            isl = self.root.attachNewNode(f"sky_island_{idx}")
            isl.setPos(cx, cy, cz)

            # Inverted craggy rock cone + emerald terrace cap
            crag = make_cylinder_node("island_crag", 0.2, rx, depth, slices=16, color=(0.48, 0.52, 0.60, 1.0))
            crag.setTexture(self.lib.textures["stone_masonry"])
            crag.setPos(0.0, 0.0, -depth)
            crag.reparentTo(isl)
            cap = make_cylinder_node("island_cap", rx * 0.96, rx * 1.02, 1.9, slices=20, color=(0.32, 0.68, 0.28, 1.0))
            cap.setPos(0.0, 0.0, -0.3)
            cap.reparentTo(isl)

            # Glowing levitation crystal veins underneath
            for k in range(4):
                ang = k * (math.pi * 0.5) + 0.3
                crys = make_cylinder_node("sky_crys", 0.55, 0.05, 3.2, slices=6, color=(0.28, 0.85, 1.0, 0.95))
                crys.setLightOff(1)
                crys.setP(180.0)
                crys.setPos(math.cos(ang) * rx * 0.45, math.sin(ang) * rx * 0.45, -depth * 0.45)
                crys.reparentTo(isl)

            if has_citadel:
                keep = make_cylinder_node("citadel_keep", 5.2, 4.6, 13.0, slices=18, color=(0.90, 0.86, 0.78, 1.0))
                keep.setTexture(self.lib.textures["stone_masonry"])
                keep.setPos(0.0, 0.0, 1.4)
                keep.reparentTo(isl)
                spire = make_cylinder_node("citadel_spire", 5.4, 0.1, 9.5, slices=18, color=(0.18, 0.34, 0.68, 1.0))
                spire.setPos(0.0, 0.0, 14.4)
                spire.reparentTo(isl)
                for t_k in range(4):
                    ta = t_k * (math.pi * 0.5) + 0.4
                    tx, ty = math.cos(ta) * 6.4, math.sin(ta) * 6.4
                    tur = make_cylinder_node("turret", 1.8, 1.6, 9.5, slices=12, color=(0.88, 0.84, 0.76, 1.0))
                    tur.setPos(tx, ty, 1.4)
                    tur.reparentTo(isl)
                    t_roof = make_cylinder_node("turret_roof", 2.1, 0.05, 4.8, slices=12, color=(0.20, 0.38, 0.74, 1.0))
                    t_roof.setPos(tx, ty, 10.9)
                    t_roof.reparentTo(isl)
                    win = make_box_node("cit_win", 0.7, 0.3, 1.4, color=(1.0, 0.84, 0.45, 1.0))
                    win.setLightOff(1)
                    win.setPos(tx, ty - 1.55, 6.2)
                    win.reparentTo(isl)

            if has_fall:
                wf = make_uv_quad_node("waterfall", 3.6, 26.0, vertical=True)
                wf.setPos(rx * 0.35, -rx * 0.85, -12.5)
                wf.setShader(self.lib.waterfall_shader, 10)
                wf.setLightOff(10)
                wf.setFogOff(10)
                wf.setTransparency(TransparencyAttrib.MAlpha)
                wf.setDepthWrite(False)
                wf.setShaderInput("u_time", 0.0)
                wf.setShaderInput("u_col_a", Vec3(0.28, 0.72, 0.96))
                wf.setShaderInput("u_col_b", Vec3(0.84, 0.96, 1.0))
                wf.reparentTo(isl)
                self.waterfalls.append(wf)

            self.sky_islands.append((isl, cz, idx * 1.7))

    def _build_celestial_astrolabe(self, x: float, y: float) -> None:
        z = self.terrain.get_height_at(x, y)
        ast = self.root.attachNewNode("celestial_astrolabe")
        ast.setPos(x, y, z)
        ped = make_cylinder_node("ast_ped", 2.6, 1.9, 2.4, slices=16, color=(0.56, 0.56, 0.62, 1.0))
        ped.setTexture(self.lib.textures["stone_masonry"])
        ped.reparentTo(ast)
        hub = ast.attachNewNode("ast_hub")
        hub.setPos(0.0, 0.0, 6.2)
        star = make_sphere_node("ast_star", 0.85, 12, 16, color=(1.0, 0.88, 0.42, 1.0))
        apply_plasma_orb_shader(star, (1.0, 0.96, 0.72, 1.0), (1.0, 0.58, 0.12, 1.0), intensity=1.6, turbulence=1.2)
        star.reparentTo(hub)
        self.astrolabe_rings.append(star)
        for r_i, rad in enumerate((2.2, 3.1, 4.0)):
            ring = make_ring_disc_node(f"ast_ring_{r_i}", rad - 0.16, rad, slices=32, color=(0.95, 0.78, 0.32, 0.98))
            ring.setMaterial(self.lib.materials["gold"])
            ring.setP(35.0 + r_i * 28.0)
            ring.reparentTo(hub)
            self.astrolabe_rings.append(ring)

    def _build_roman_aqueduct(self) -> None:
        aq = self.root.attachNewNode("shattered_aqueduct")
        y_aq = 98.0
        for k, ax in enumerate((-38.0, -30.0, -22.0, 22.0, 30.0, 38.0)):
            az = self.terrain.get_height_at(ax, y_aq) - 0.8
            pier = make_box_node(f"aq_pier_{k}", 2.2, 2.4, 12.5, color=(0.66, 0.64, 0.60, 1.0))
            pier.setTexture(self.lib.textures["stone_masonry"])
            pier.setPos(ax, y_aq, az)
            pier.reparentTo(aq)
            deck = make_box_node(f"aq_deck_{k}", 8.2, 2.8, 1.6, color=(0.70, 0.68, 0.64, 1.0))
            deck.setTexture(self.lib.textures["stone_masonry"])
            deck.setPos(ax, y_aq, az + 12.2)
            deck.reparentTo(aq)
        # Shimmering crystal energy bridge across the shattered middle span
        span_z = self.terrain.get_height_at(0.0, y_aq) + 12.2
        beam = make_box_node("aq_energy_span", 36.0, 1.4, 0.55, color=(0.32, 0.86, 1.0, 0.65))
        beam.setLightOff(1)
        beam.setPos(0.0, y_aq, span_z)
        beam.reparentTo(aq)

    def set_planet(self, planet: PlanetId) -> None:
        if planet == "mars":
            self.portal_vortex_np.setShaderInput("u_col_a", Vec3(1.0, 0.45, 0.14))
            self.portal_vortex_np.setShaderInput("u_col_b", Vec3(1.0, 0.82, 0.28))
            for wf in self.waterfalls:
                wf.setShaderInput("u_col_a", Vec3(0.95, 0.36, 0.08))
                wf.setShaderInput("u_col_b", Vec3(1.0, 0.78, 0.35))
        elif planet == "aether":
            self.portal_vortex_np.setShaderInput("u_col_a", Vec3(0.25, 0.95, 1.0))
            self.portal_vortex_np.setShaderInput("u_col_b", Vec3(0.85, 0.32, 1.0))
            for wf in self.waterfalls:
                wf.setShaderInput("u_col_a", Vec3(0.38, 0.32, 0.98))
                wf.setShaderInput("u_col_b", Vec3(0.55, 0.96, 1.0))
        else:
            self.portal_vortex_np.setShaderInput("u_col_a", Vec3(0.14, 0.68, 1.0))
            self.portal_vortex_np.setShaderInput("u_col_b", Vec3(0.58, 0.24, 1.0))
            for wf in self.waterfalls:
                wf.setShaderInput("u_col_a", Vec3(0.28, 0.72, 0.96))
                wf.setShaderInput("u_col_b", Vec3(0.84, 0.96, 1.0))

    def update(self, time_sec: float, player_pos: Vec3) -> bool:
        """Update floating islands, waterfalls, astrolabe, and return True if player stepped into the Stargate!"""
        for isl, base_z, ph in self.sky_islands:
            isl.setZ(base_z + math.sin(time_sec * 0.65 + ph) * 0.85)
        for wf in self.waterfalls:
            wf.setShaderInput("u_time", float(time_sec))
        if self.astrolabe_rings:
            self.astrolabe_rings[0].setShaderInput("u_time", float(time_sec))
            for idx, r_np in enumerate(self.astrolabe_rings[1:]):
                spd = (38.0 if idx % 2 == 0 else -46.0) * (1.0 + idx * 0.22)
                r_np.setH((time_sec * spd) % 360.0)
                r_np.setR((time_sec * spd * 0.6) % 360.0)

        dist_sg = (player_pos - self.portal_pos).length()
        prox = max(0.0, min(1.0, 1.0 - (dist_sg - 3.5) / 14.0))
        self.portal_vortex_np.setShaderInput("u_time", float(time_sec))
        self.portal_vortex_np.setShaderInput("u_prox", float(prox))
        return dist_sg < 3.4


# ---------------------------------------------------------------------------
# 4. Valley Wildlife, Sheep, Chickens, Bouncy Toadstools, Volatile Crystals & Guardian
# ---------------------------------------------------------------------------

@dataclass
class BouncyToadstool:
    np: NodePath
    cap_np: NodePath
    x: float
    y: float
    bounce_anim: float = 0.0
    cooldown: float = 0.0


@dataclass
class VolatileCrystal:
    np: NodePath
    gem_np: NodePath
    x: float
    y: float
    alive: bool = True
    respawn_timer: float = 0.0
    phase: float = 0.0


@dataclass
class MeadowSheep:
    root: NodePath
    wool_np: NodePath
    x: float
    y: float
    home_x: float
    home_y: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    golden: bool = False
    sheared_timer: float = 0.0
    electro_timer: float = 0.0
    flee_timer: float = 0.0
    phase: float = 0.0


class ValleyLifeAndToys3D:
    """Flocking birds, butterflies, reactive sheep, bouncy fairy toadstools, volatile crystals & Stone Guardian."""

    def __init__(self, parent: NodePath, terrain: DeformableHighlandTerrain, particles) -> None:
        self.terrain = terrain
        self.particles = particles
        self.lib = HDAssetLibrary.get()
        self.root = parent.attachNewNode("valley_life_and_toys")
        self.rng = random.Random(2026)

        self.birds: List[Tuple[NodePath, NodePath, NodePath, float, float, float, float, float, float]] = []
        self.butterflies: List[Tuple[NodePath, float, float, float, float, float]] = []
        self.toadstools: List[BouncyToadstool] = []
        self.crystals: List[VolatileCrystal] = []
        self.sheep: List[MeadowSheep] = []

        # Slumbering Ancient Stone Guardian Mini-Boss in the meadow clearing (18, 42)
        self.guardian_home = (18.0, 42.0)
        self.guardian_x = 18.0
        self.guardian_y = 42.0
        self.guardian_hp = 380.0
        self.guardian_max_hp = 380.0
        self.guardian_state = "sleep"  # sleep | chase | slam | dead
        self.guardian_timer = 0.0
        self.guardian_slam_cd = 3.5
        self.guardian_enabled = True
        self.guardian_root, self.guardian_arms, self.guardian_eyes = self._build_guardian()

        self._spawn_birds_and_butterflies()
        self._spawn_toadstools()
        self._spawn_crystals()
        self._spawn_sheep()

    def _spawn_birds_and_butterflies(self) -> None:
        flocks = [(-14.0, 46.0, 26.0, 24.0, 0.24, 7), (18.0, 74.0, 34.0, 32.0, -0.19, 7)]
        for cx, cy, rad, alt, spd, cnt in flocks:
            base_ph = self.rng.uniform(0.0, math.pi * 2.0)
            for i in range(cnt):
                b_root = self.root.attachNewNode("bird")
                body = make_box_node("b_body", 0.14, 0.56, 0.10, color=(0.16, 0.20, 0.26, 1.0))
                body.reparentTo(b_root)
                wl = make_box_node("b_wl", 0.75, 0.22, 0.04, color=(0.20, 0.24, 0.32, 1.0))
                wl.setX(-0.38)
                wl_p = b_root.attachNewNode("wl_p")
                wl.reparentTo(wl_p)
                wr = make_box_node("b_wr", 0.75, 0.22, 0.04, color=(0.20, 0.24, 0.32, 1.0))
                wr.setX(0.38)
                wr_p = b_root.attachNewNode("wr_p")
                wr.reparentTo(wr_p)
                self.birds.append((b_root, wl_p, wr_p, cx, cy, rad + i * 1.4, alt + (i % 3) * 1.6, spd, base_ph - i * 0.09))

        palette = [(0.48, 0.82, 1.0, 1.0), (1.0, 0.88, 0.35, 1.0), (0.92, 0.58, 1.0, 1.0), (1.0, 0.62, 0.74, 1.0)]
        for i in range(20):
            bf = make_box_node(f"butterfly_{i}", 0.26, 0.18, 0.03, color=palette[i % len(palette)])
            bf.setLightOff(1)
            bf.reparentTo(self.root)
            cx = self.rng.uniform(-28.0, 28.0)
            cy = self.rng.uniform(8.0, 74.0)
            self.butterflies.append((bf, cx, cy, self.rng.uniform(1.4, 3.2), self.rng.uniform(0.7, 1.4), self.rng.uniform(0, 6.28)))

    def _spawn_toadstools(self) -> None:
        spots = [(-7.5, 16.0), (13.5, 32.0), (-15.0, 52.0)]
        for idx, (x, y) in enumerate(spots):
            z = self.terrain.get_height_at(x, y)
            root = self.root.attachNewNode(f"bouncy_toadstool_{idx}")
            root.setPos(x, y, z)
            stem = make_cylinder_node("ts_stem", 0.62, 0.46, 1.65, slices=14, color=(0.97, 0.93, 0.86, 1.0))
            stem.reparentTo(root)
            cap = root.attachNewNode("ts_cap")
            cap.setPos(0.0, 0.0, 1.65)
            dome = make_sphere_node("ts_dome", 1.85, 12, 18, color=(0.92, 0.24, 0.36, 1.0))
            dome.setScale(1.0, 1.0, 0.48)
            dome.reparentTo(cap)
            for k in range(6):
                ang = k * (math.pi / 3.0)
                spot = make_sphere_node("ts_spot", 0.26, 8, 10, color=(1.0, 0.97, 0.88, 1.0))
                spot.setLightOff(1)
                spot.setPos(math.cos(ang) * 1.05, math.sin(ang) * 1.05, 0.58)
                spot.reparentTo(cap)
            ring = make_ring_disc_node("ts_ring", 1.85, 2.25, slices=24, color=(0.78, 0.48, 1.0, 0.72))
            ring.setLightOff(1)
            ring.setPos(0.0, 0.0, 0.12)
            ring.reparentTo(root)
            self.toadstools.append(BouncyToadstool(np=root, cap_np=cap, x=x, y=y))

    def _spawn_crystals(self) -> None:
        spots = [(-11.0, 28.0), (11.5, 22.0), (-13.5, 66.0), (14.0, 62.0), (2.5, 84.0)]
        for idx, (x, y) in enumerate(spots):
            z = self.terrain.get_height_at(x, y)
            root = self.root.attachNewNode(f"volatile_crystal_{idx}")
            root.setPos(x, y, z)
            base = make_cylinder_node("cr_base", 0.95, 0.75, 0.45, slices=8, color=(0.36, 0.34, 0.44, 1.0))
            base.reparentTo(root)
            gem = make_cylinder_node("cr_gem", 0.65, 0.04, 2.45, slices=6, color=(0.86, 0.36, 1.0, 0.96))
            gem.setLightOff(1)
            gem.setPos(0.0, 0.0, 0.45)
            gem.reparentTo(root)
            self.crystals.append(VolatileCrystal(np=root, gem_np=gem, x=x, y=y, phase=idx * 1.3))

    def _spawn_sheep(self) -> None:
        for i in range(10):
            sx = self.rng.uniform(-24.0, 22.0)
            sy = self.rng.uniform(14.0, 72.0)
            if abs(sx - self.terrain.road_center_x(sy)) < 5.5:
                sx += 7.5 if sx >= 0 else -7.5
            sz = self.terrain.get_height_at(sx, sy)
            golden = i == 0
            s_root = self.root.attachNewNode(f"sheep_{i}")
            s_root.setPos(sx, sy, sz)
            body = make_sphere_node("s_body", 0.48, 10, 12, color=(0.94, 0.82, 0.68, 1.0))
            body.setScale(0.85, 1.25, 0.82)
            body.setPos(0.0, 0.0, 0.58)
            body.reparentTo(s_root)
            wool_col = (1.0, 0.86, 0.28, 1.0) if golden else (0.97, 0.96, 0.93, 1.0)
            wool = make_sphere_node("s_wool", 0.62, 10, 14, color=wool_col)
            if golden:
                wool.setMaterial(self.lib.materials["gold"])
            wool.setScale(0.95, 1.28, 0.92)
            wool.setPos(0.0, 0.0, 0.64)
            wool.reparentTo(s_root)
            head = make_sphere_node("s_head", 0.28, 8, 10, color=(0.24, 0.20, 0.18, 1.0))
            head.setPos(0.0, -0.68, 0.78)
            head.reparentTo(s_root)
            for lx in (-0.24, 0.24):
                for ly in (-0.36, 0.36):
                    leg = make_cylinder_node("s_leg", 0.07, 0.06, 0.48, slices=6, color=(0.22, 0.18, 0.16, 1.0))
                    leg.setPos(lx, ly, 0.0)
                    leg.reparentTo(s_root)
            self.sheep.append(MeadowSheep(root=s_root, wool_np=wool, x=sx, y=sy, home_x=sx, home_y=sy, golden=golden, phase=i * 0.9))

    def _build_guardian(self) -> Tuple[NodePath, List[NodePath], NodePath]:
        gx, gy = self.guardian_home
        gz = self.terrain.get_height_at(gx, gy)
        g_root = self.root.attachNewNode("ancient_stone_guardian")
        g_root.setPos(gx, gy, gz)

        torso = make_box_node("g_torso", 2.8, 1.9, 2.9, color=(0.52, 0.55, 0.58, 1.0))
        torso.setTexture(self.lib.textures["stone_masonry"])
        torso.setPos(0.0, 0.0, 1.4)
        torso.reparentTo(g_root)
        moss = make_box_node("g_moss", 2.95, 2.0, 0.55, color=(0.30, 0.58, 0.26, 1.0))
        moss.setPos(0.0, 0.0, 3.85)
        moss.reparentTo(g_root)
        head = make_box_node("g_head", 1.35, 1.25, 1.15, color=(0.48, 0.50, 0.54, 1.0))
        head.setTexture(self.lib.textures["stone_masonry"])
        head.setPos(0.0, -0.1, 4.35)
        head.reparentTo(g_root)
        eyes = make_box_node("g_eyes", 0.95, 0.16, 0.22, color=(0.35, 0.88, 1.0, 1.0))
        eyes.setLightOff(1)
        eyes.setPos(0.0, -0.74, 4.82)
        eyes.reparentTo(g_root)
        core = make_sphere_node("g_core", 0.62, 12, 14, color=(0.32, 0.88, 1.0, 1.0))
        apply_plasma_orb_shader(core, (0.85, 0.98, 1.0, 1.0), (0.18, 0.62, 1.0, 1.0), intensity=1.6, turbulence=1.1)
        core.setPos(0.0, -0.82, 2.85)
        core.reparentTo(g_root)

        arms: List[NodePath] = []
        for sx in (-1.0, 1.0):
            arm_p = g_root.attachNewNode(f"g_arm_{sx}")
            arm_p.setPos(sx * 1.95, 0.0, 3.8)
            arm = make_box_node("g_arm_m", 0.88, 0.88, 2.6, color=(0.48, 0.50, 0.54, 1.0))
            arm.setTexture(self.lib.textures["stone_masonry"])
            arm.setPos(0.0, 0.0, -2.3)
            arm.reparentTo(arm_p)
            arms.append(arm_p)
            leg = make_box_node("g_leg", 0.95, 0.95, 1.5, color=(0.44, 0.46, 0.50, 1.0))
            leg.setTexture(self.lib.textures["stone_masonry"])
            leg.setPos(sx * 0.82, 0.0, 0.0)
            leg.reparentTo(g_root)
        return g_root, arms, eyes

    def reset(self) -> None:
        self.guardian_x, self.guardian_y = self.guardian_home
        self.guardian_hp = self.guardian_max_hp
        self.guardian_state = "sleep"
        self.guardian_slam_cd = 3.5
        self.guardian_root.show()
        self.guardian_root.setPos(self.guardian_x, self.guardian_y, self.terrain.get_height_at(self.guardian_x, self.guardian_y))
        if not self.guardian_enabled:
            self.guardian_state = "dead"
            self.guardian_root.hide()
        for cr in self.crystals:
            cr.alive = True
            cr.respawn_timer = 0.0
            cr.gem_np.show()
            cr.np.setZ(self.terrain.get_height_at(cr.x, cr.y))
        for sh in self.sheep:
            sh.x, sh.y = sh.home_x, sh.home_y
            sh.vx = sh.vy = sh.vz = 0.0
            sh.sheared_timer = 0.0
            sh.electro_timer = 0.0
            sh.wool_np.show()
            sh.wool_np.setScale(0.95, 1.28, 0.92)

    def react_to_spell(
        self,
        wx: float,
        wy: float,
        radius: float,
        damage: float,
        is_cleave: bool = False,
        is_lightning: bool = False,
    ) -> Tuple[List[Tuple[float, float]], List[Tuple[str, Tuple[int, int, int]]]]:
        """
        Apply spell reactions to Volatile Arcane Crystals, Meadow Sheep, and the Stone Guardian!
        Returns `(detonated_crystal_coords, hud_banners)`.
        """
        novas: List[Tuple[float, float]] = []
        banners: List[Tuple[str, Tuple[int, int, int]]] = []

        # 1. Volatile Arcane Mana Crystals -> chain-detonate into Arcane Nova!
        for cr in self.crystals:
            if cr.alive and math.hypot(cr.x - wx, cr.y - wy) <= radius + 1.8:
                cr.alive = False
                cr.respawn_timer = 14.0
                cr.gem_np.hide()
                novas.append((cr.x, cr.y))
                banners.append(("ARCANE CRYSTAL NOVA!", (225, 125, 255)))

        # 2. Fluffy Meadow Sheep: Cleave shears wool, Lightning electro-poofs, blasts send them hopping!
        for sh in self.sheep:
            dist = math.hypot(sh.x - wx, sh.y - wy)
            if dist <= radius + 2.5:
                dx, dy = sh.x - wx, sh.y - wy
                dl = max(0.1, math.hypot(dx, dy))
                sh.vx = (dx / dl) * 9.5
                sh.vy = (dy / dl) * 9.5
                sh.vz = 7.5
                sh.flee_timer = 4.5
                if is_cleave and sh.sheared_timer <= 0.0:
                    sh.sheared_timer = 14.0
                    sh.wool_np.hide()
                    cz = self.terrain.get_height_at(sh.x, sh.y) + 0.8
                    self.particles.emit_burst(Vec3(sh.x, sh.y, cz), (1.0, 0.98, 0.92, 0.95), count=14, speed=7.5, start_scale=0.65, end_scale=1.2)
                    banners.append(("GOLDEN FLEECE SHEARED! +500" if sh.golden else "SHEEP WOOL SHEARED!", (255, 225, 95)))
                elif is_lightning:
                    sh.electro_timer = 5.0
                    sh.wool_np.show()
                    sh.wool_np.setScale(1.42, 1.65, 1.42)
                    banners.append(("STATIC FLOOF SHEEP!", (130, 235, 255)))
            elif dist <= radius * 2.1:
                sh.flee_timer = max(sh.flee_timer, 3.0)

        # 3. Slumbering Ancient Stone Guardian Mini-Boss
        if self.guardian_state != "dead":
            gd = math.hypot(self.guardian_x - wx, self.guardian_y - wy)
            if gd <= radius + 2.5 and damage > 0.0:
                if self.guardian_state == "sleep":
                    self.guardian_state = "chase"
                    banners.append(("ANCIENT STONE GUARDIAN AWAKENED!", (255, 185, 75)))
                self.guardian_hp -= damage
                if self.guardian_hp <= 0.0:
                    self.guardian_hp = 0.0
                    self.guardian_state = "dead"
                    self.guardian_root.hide()
                    gz = self.terrain.get_height_at(self.guardian_x, self.guardian_y)
                    self.particles.emit_burst(Vec3(self.guardian_x, self.guardian_y, gz + 2.5), (0.45, 0.92, 1.0, 1.0), count=36, speed=16.0, start_scale=1.6, end_scale=4.2)
                    banners.append(("ANCIENT STONE GUARDIAN SHATTERED! +1000", (120, 245, 255)))

        return novas, banners

    def update(
        self,
        dt: float,
        time_sec: float,
        player_pos: Vec3,
    ) -> Tuple[Optional[Vec3], Optional[Tuple[float, float, float]]]:
        """
        Tick wildlife, sheep, bouncy toadstools, crystals, and Stone Guardian.
        Returns `(player_launch_vel_if_boinged, guardian_slam_wave_xy_dmg_if_slammed)`.
        """
        # 1. Soaring thermal bird flocks & meadow butterflies
        for b_root, wl_p, wr_p, cx, cy, rad, alt, spd, ph in self.birds:
            ang = time_sec * spd + ph
            bx = cx + math.cos(ang) * rad
            by = cy + math.sin(ang) * rad
            bz = self.terrain.get_height_at(bx, by) + alt + math.sin(ang * 2.0) * 1.8
            b_root.setPos(bx, by, bz)
            yaw = math.degrees(math.atan2(math.cos(ang) * spd, -math.sin(ang) * spd))
            b_root.setHpr(yaw, 0.0, -18.0 if spd > 0 else 18.0)
            flap = math.sin(time_sec * 8.5 + ph * 4.0) * 28.0
            wl_p.setR(flap)
            wr_p.setR(-flap)

        for bf, cx, cy, rad, spd, ph in self.butterflies:
            ang = time_sec * spd + ph
            bx = cx + math.cos(ang) * rad
            by = cy + math.sin(ang * 1.3) * rad
            bz = self.terrain.get_height_at(bx, by) + 1.05 + 0.35 * math.sin(time_sec * 4.2 + ph)
            bf.setPos(bx, by, bz)
            bf.setH((time_sec * 95.0 + ph * 40.0) % 360.0)
            bf.setScale(0.8 + 0.35 * abs(math.sin(time_sec * 16.0 + ph)), 1.0, 1.0)

        # 2. Bouncy Fairy Toadstools -> launch wizard skyward on contact!
        launch_vel: Optional[Vec3] = None
        for ts in self.toadstools:
            ts.np.setZ(self.terrain.get_height_at(ts.x, ts.y))
            ts.cooldown = max(0.0, ts.cooldown - dt)
            if ts.bounce_anim > 0.0:
                ts.bounce_anim = max(0.0, ts.bounce_anim - dt * 3.2)
                sq = 1.0 + math.sin(ts.bounce_anim * math.pi * 3.0) * 0.28 * ts.bounce_anim
                ts.cap_np.setScale(sq, sq, 1.0 / sq)
            if ts.cooldown <= 0.0 and math.hypot(player_pos.x - ts.x, player_pos.y - ts.y) < 2.35:
                gz = self.terrain.get_height_at(ts.x, ts.y)
                if abs(player_pos.z - gz) < 4.5:
                    ts.cooldown = 0.85
                    ts.bounce_anim = 1.0
                    launch_vel = Vec3(0.0, 3.5, 17.5)
                    self.particles.emit_burst(Vec3(ts.x, ts.y, gz + 1.8), (1.0, 0.72, 0.95, 0.95), count=18, speed=8.5, start_scale=0.8, end_scale=2.2)

        # 3. Volatile Arcane Mana Crystals hover & respawn
        for cr in self.crystals:
            cr.np.setZ(self.terrain.get_height_at(cr.x, cr.y))
            if not cr.alive:
                cr.respawn_timer -= dt
                if cr.respawn_timer <= 0.0:
                    cr.alive = True
                    cr.gem_np.show()
            else:
                cr.gem_np.setH((time_sec * 55.0 + cr.phase * 30.0) % 360.0)
                cr.gem_np.setZ(0.45 + 0.22 * math.sin(time_sec * 2.6 + cr.phase))

        # 4. Meadow Sheep grazing & fleeing
        for sh in self.sheep:
            if sh.sheared_timer > 0.0:
                sh.sheared_timer = max(0.0, sh.sheared_timer - dt)
                if sh.sheared_timer == 0.0:
                    sh.wool_np.show()
                    sh.wool_np.setScale(0.95, 1.28, 0.92)
            if sh.electro_timer > 0.0:
                sh.electro_timer = max(0.0, sh.electro_timer - dt)
                if sh.electro_timer == 0.0:
                    sh.wool_np.setScale(0.95, 1.28, 0.92)

            if sh.flee_timer > 0.0:
                sh.flee_timer = max(0.0, sh.flee_timer - dt)
                sh.x += sh.vx * dt
                sh.y += sh.vy * dt
                sh.vx *= math.exp(-2.2 * dt)
                sh.vy *= math.exp(-2.2 * dt)
            else:
                # Gentle wander back near home meadow patch
                ang = time_sec * 0.45 + sh.phase
                tx = sh.home_x + math.cos(ang) * 2.8
                ty = sh.home_y + math.sin(ang) * 2.8
                sh.x += (tx - sh.x) * min(1.0, dt * 0.8)
                sh.y += (ty - sh.y) * min(1.0, dt * 0.8)

            gz = self.terrain.get_height_at(sh.x, sh.y)
            cur_z = sh.root.getZ()
            if sh.vz != 0.0 or cur_z > gz + 0.05:
                sh.vz -= 24.0 * dt
                nz = cur_z + sh.vz * dt
                if nz <= gz:
                    nz = gz
                    sh.vz = 0.0
                sh.root.setPos(sh.x, sh.y, nz)
            else:
                hop = abs(math.sin(time_sec * 6.5 + sh.phase)) * (0.22 if sh.flee_timer > 0.0 else 0.03)
                sh.root.setPos(sh.x, sh.y, gz + hop)

        # 5. Ancient Stone Guardian AI
        slam_hit: Optional[Tuple[float, float, float]] = None
        if self.guardian_state != "dead":
            dx = player_pos.x - self.guardian_x
            dy = player_pos.y - self.guardian_y
            dist_p = math.hypot(dx, dy)
            if self.guardian_state == "sleep":
                self.guardian_eyes.setColorScale(0.28, 0.55, 0.65, 1.0)
                if dist_p < 14.0:
                    self.guardian_state = "chase"
            elif self.guardian_state == "chase":
                self.guardian_eyes.setColorScale(1.0, 0.42, 0.16, 1.0)
                if dist_p > 5.2:
                    spd = 4.6
                    self.guardian_x += (dx / max(0.1, dist_p)) * spd * dt
                    self.guardian_y += (dy / max(0.1, dist_p)) * spd * dt
                yaw = math.degrees(math.atan2(-dx, -dy))
                self.guardian_root.setH(yaw)
                swing = math.sin(time_sec * 5.2) * 28.0
                self.guardian_arms[0].setP(swing)
                self.guardian_arms[1].setP(-swing)
                self.guardian_slam_cd -= dt
                if dist_p < 8.5 and self.guardian_slam_cd <= 0.0:
                    self.guardian_state = "slam"
                    self.guardian_timer = 0.58
                    self.guardian_slam_cd = 4.2
            elif self.guardian_state == "slam":
                self.guardian_timer -= dt
                # Raise both stone arms overhead, then slam!
                self.guardian_arms[0].setP(-115.0 if self.guardian_timer > 0.12 else 35.0)
                self.guardian_arms[1].setP(-115.0 if self.guardian_timer > 0.12 else 35.0)
                if self.guardian_timer <= 0.0:
                    self.guardian_state = "chase"
                    gz = self.terrain.get_height_at(self.guardian_x, self.guardian_y)
                    self.particles.emit_burst(Vec3(self.guardian_x, self.guardian_y, gz + 1.0), (1.0, 0.62, 0.22, 0.95), count=24, speed=14.0, start_scale=1.2, end_scale=3.4)
                    if dist_p < 10.5:
                        slam_hit = (self.guardian_x, self.guardian_y, 16.0)

            gz = self.terrain.get_height_at(self.guardian_x, self.guardian_y)
            self.guardian_root.setPos(self.guardian_x, self.guardian_y, gz)

        return launch_vel, slam_hit
