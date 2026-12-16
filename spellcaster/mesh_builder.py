"""Procedural 3D lit mesh primitives and real-time deformable sunlit valley terrain with stream, paths, craters & Cleave trenches."""

import math
from typing import List, Optional, Tuple

import numpy as np
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexRewriter,
    GeomVertexWriter,
    NodePath,
    TransparencyAttrib,
    Vec3,
)

from spellcaster.gltf_loader import get_packed_v3n3c4t2_format

RGBA = Tuple[float, float, float, float]


def make_sphere_node(
    name: str,
    radius: float = 1.0,
    rings: int = 18,
    slices: int = 24,
    color: RGBA = (1.0, 1.0, 1.0, 1.0),
) -> NodePath:
    """Create a smooth-shaded HD UV sphere NodePath with normals, vertex colors, and UVs."""
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4t2(), Geom.UHStatic)
    vdata.setNumRows((rings + 1) * (slices + 1))
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tw = GeomVertexWriter(vdata, "texcoord")

    for r in range(rings + 1):
        v = r / rings
        phi = math.pi * v
        sin_p, cos_p = math.sin(phi), math.cos(phi)
        for s in range(slices + 1):
            u = s / slices
            theta = 2.0 * math.pi * u
            nx = sin_p * math.cos(theta)
            ny = sin_p * math.sin(theta)
            nz = cos_p
            vw.addData3(nx * radius, ny * radius, nz * radius)
            nw.addData3(nx, ny, nz)
            cw.addData4(*color)
            tw.addData2(u * 2.0, v * 2.0)

    tris = GeomTriangles(Geom.UHStatic)
    stride = slices + 1
    for r in range(rings):
        for s in range(slices):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = (r + 1) * stride + s
            i3 = i2 + 1
            tris.addVertices(i0, i2, i1)
            tris.addVertices(i1, i2, i3)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    if color[3] < 0.999:
        np_out.setTransparency(TransparencyAttrib.MAlpha)
    return np_out


def make_cylinder_node(
    name: str,
    r_bottom: float = 0.5,
    r_top: float = 0.5,
    height: float = 2.0,
    slices: int = 20,
    color: RGBA = (1.0, 1.0, 1.0, 1.0),
    capped: bool = True,
) -> NodePath:
    """Create a 3D UV-mapped cylinder or cone (set `r_top=0.0` for cone) from z=0 to z=height."""
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4t2(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UHStatic)

    slope_z = (r_bottom - r_top) / max(1e-4, height)
    v_scale = max(1.0, height * 0.45)
    for s in range(slices + 1):
        u = (s / slices) * 2.0
        ang = 2.0 * math.pi * s / slices
        ca, sa = math.cos(ang), math.sin(ang)
        nvec = Vec3(ca, sa, slope_z)
        nvec.normalize()
        vw.addData3(ca * r_bottom, sa * r_bottom, 0.0)
        nw.addData3(nvec)
        cw.addData4(*color)
        tw.addData2(u, 0.0)
        vw.addData3(ca * r_top, sa * r_top, height)
        nw.addData3(nvec)
        cw.addData4(*color)
        tw.addData2(u, v_scale)

    for s in range(slices):
        b0 = s * 2
        t0 = b0 + 1
        b1 = b0 + 2
        t1 = b0 + 3
        tris.addVertices(b0, b1, t0)
        tris.addVertices(t0, b1, t1)

    if capped and r_top > 1e-4:
        center_idx = vdata.getNumRows()
        vw.addData3(0.0, 0.0, height)
        nw.addData3(0.0, 0.0, 1.0)
        cw.addData4(*color)
        tw.addData2(0.5, 0.5)
        for s in range(slices + 1):
            ang = 2.0 * math.pi * s / slices
            ca, sa = math.cos(ang), math.sin(ang)
            vw.addData3(ca * r_top, sa * r_top, height)
            nw.addData3(0.0, 0.0, 1.0)
            cw.addData4(*color)
            tw.addData2(0.5 + ca * 0.5, 0.5 + sa * 0.5)
        for s in range(slices):
            tris.addVertices(center_idx, center_idx + 1 + s, center_idx + 2 + s)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    if color[3] < 0.999:
        np_out.setTransparency(TransparencyAttrib.MAlpha)
    return np_out


def make_box_node(
    name: str,
    sx: float = 1.0,
    sy: float = 1.0,
    sz: float = 1.0,
    color: RGBA = (1.0, 1.0, 1.0, 1.0),
) -> NodePath:
    """Create a UV-mapped 3D box centered on X/Y and spanning z=[0..sz]."""
    hx, hy = sx * 0.5, sy * 0.5
    faces = [
        ((0, -1, 0), sx, sz, [(-hx, -hy, 0), (hx, -hy, 0), (hx, -hy, sz), (-hx, -hy, sz)]),
        ((0, 1, 0), sx, sz, [(hx, hy, 0), (-hx, hy, 0), (-hx, hy, sz), (hx, hy, sz)]),
        ((-1, 0, 0), sy, sz, [(-hx, hy, 0), (-hx, -hy, 0), (-hx, -hy, sz), (-hx, hy, sz)]),
        ((1, 0, 0), sy, sz, [(hx, -hy, 0), (hx, hy, 0), (hx, hy, sz), (hx, -hy, sz)]),
        ((0, 0, 1), sx, sy, [(-hx, -hy, sz), (hx, -hy, sz), (hx, hy, sz), (-hx, hy, sz)]),
        ((0, 0, -1), sx, sy, [(-hx, hy, 0), (hx, hy, 0), (hx, -hy, 0), (-hx, -hy, 0)]),
    ]
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4t2(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UHStatic)

    uv_quad = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    idx = 0
    for norm, us, vs, corners in faces:
        u_rep = max(0.5, us * 0.35)
        v_rep = max(0.5, vs * 0.35)
        for (cx, cy, cz), (uu, vv) in zip(corners, uv_quad):
            vw.addData3(cx, cy, cz)
            nw.addData3(*norm)
            cw.addData4(*color)
            tw.addData2(uu * u_rep, vv * v_rep)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    if color[3] < 0.999:
        np_out.setTransparency(TransparencyAttrib.MAlpha)
    return np_out


def make_ring_disc_node(
    name: str,
    inner_r: float = 0.7,
    outer_r: float = 1.0,
    slices: int = 28,
    color: RGBA = (1.0, 1.0, 1.0, 0.85),
) -> NodePath:
    """Create a flat 3D ring/annulus in the X-Y plane (double-sided for magic runes/shockwaves)."""
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)

    for s in range(slices + 1):
        ang = 2.0 * math.pi * s / slices
        ca, sa = math.cos(ang), math.sin(ang)
        vw.addData3(ca * inner_r, sa * inner_r, 0.0)
        nw.addData3(0.0, 0.0, 1.0)
        cw.addData4(*color)
        vw.addData3(ca * outer_r, sa * outer_r, 0.0)
        nw.addData3(0.0, 0.0, 1.0)
        cw.addData4(*color)

    for s in range(slices):
        i0 = s * 2
        o0 = i0 + 1
        i1 = i0 + 2
        o1 = i0 + 3
        tris.addVertices(i0, o0, i1)
        tris.addVertices(i1, o0, o1)
        # Backface so tilted 3D rings are visible from both sides
        tris.addVertices(i0, i1, o0)
        tris.addVertices(i1, o1, o0)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    np_out.setTransparency(TransparencyAttrib.MAlpha)
    return np_out


def make_uv_quad_node(
    name: str,
    width: float = 2.0,
    length: float = 2.0,
    vertical: bool = False,
) -> NodePath:
    """Create a flat UV [0..1] quad in XY (ground rune/disk) or XZ (standing portal/waterfall)."""
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4t2(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tw = GeomVertexWriter(vdata, "texcoord")
    hw, hl = width * 0.5, length * 0.5
    if vertical:
        corners = [(-hw, 0.0, -hl), (hw, 0.0, -hl), (hw, 0.0, hl), (-hw, 0.0, hl)]
        nrm = (0.0, -1.0, 0.0)
    else:
        corners = [(-hw, -hl, 0.0), (hw, -hl, 0.0), (hw, hl, 0.0), (-hw, hl, 0.0)]
        nrm = (0.0, 0.0, 1.0)
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for (cx, cy, cz), (u, v) in zip(corners, uvs):
        vw.addData3(cx, cy, cz)
        nw.addData3(*nrm)
        cw.addData4(1.0, 1.0, 1.0, 1.0)
        tw.addData2(u, v)
    tris = GeomTriangles(Geom.UHStatic)
    tris.addVertices(0, 1, 2)
    tris.addVertices(0, 2, 3)
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    np_out.setTwoSided(True)
    return np_out


def make_crescent_arc_node(
    name: str,
    inner_r: float = 2.1,
    outer_r: float = 3.4,
    sweep_rad: float = math.pi * 0.95,
    segments: int = 36,
) -> NodePath:
    """Port of game_web/src/spells.ts arcGeometry(): tapered crescent Cleave slash mesh in XY plane."""
    vdata = GeomVertexData(name, GeomVertexFormat.getV3n3c4t2(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    cw = GeomVertexWriter(vdata, "color")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UHStatic)

    for i in range(segments + 1):
        u = i / segments
        ang = -sweep_rad * 0.5 + sweep_rad * u
        thick = math.sin(u * math.pi)
        ri = outer_r - (outer_r - inner_r) * (0.25 + 0.75 * thick)
        ca, sa = math.cos(ang), math.sin(ang)
        vw.addData3(sa * ri, ca * ri, 0.0)
        nw.addData3(0.0, 0.0, 1.0)
        cw.addData4(1.0, 1.0, 1.0, 1.0)
        tw.addData2(u, 0.0)

        vw.addData3(sa * outer_r, ca * outer_r, 0.0)
        nw.addData3(0.0, 0.0, 1.0)
        cw.addData4(1.0, 1.0, 1.0, 1.0)
        tw.addData2(u, 1.0)

    for i in range(segments):
        b = i * 2
        tris.addVertices(b, b + 1, b + 2)
        tris.addVertices(b + 1, b + 3, b + 2)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np_out = NodePath(node)
    np_out.setTwoSided(True)
    return np_out


def _smoothstep_scalar(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(1e-6, e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


STREAM_HALF_WIDTH = 2.8


class DeformableHighlandTerrain:
    """
    Sunlit Valley Terrain (ported from game_web/src/world/terrain.ts & ground.ts):
    - Gentle spawn rise overlooking a sunlit emerald meadow
    - Winding golden dirt paths + village/ruins branch trails
    - Crystal valley stream channel with grassy banks & sandy pebble bed
    - Real-time 3D bowl craters, Nature's Blessing regrowth, AND 72m Cleave canyon trenches!
    """

    def __init__(
        self,
        nx: int = 128,
        ny: int = 136,
        width_x: float = 200.0,
        length_y: float = 204.0,
        y_start: float = -24.0,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.width_x = width_x
        self.length_y = length_y
        self.y_start = y_start
        self.dx = width_x / (nx - 1)
        self.dy = length_y / (ny - 1)

        self._base_heights: List[float] = [0.0] * (nx * ny)
        self._cur_heights: List[float] = [0.0] * (nx * ny)
        self._base_colors: List[RGBA] = [(0.34, 0.62, 0.24, 1.0)] * (nx * ny)
        self._cur_colors: List[RGBA] = [(0.34, 0.62, 0.24, 1.0)] * (nx * ny)

        self.vdata = GeomVertexData("highland_terrain", get_packed_v3n3c4t2_format(), Geom.UHDynamic)
        self.vdata.uncleanSetNumRows(nx * ny)
        self.node_path = self._build_mesh_fast()

    @staticmethod
    def road_center_x(world_y: float) -> float:
        """Main winding sunlit dirt path through the valley."""
        return 5.6 * math.sin(world_y * 0.044 - 0.25)

    @staticmethod
    def stream_center_y(world_x: float) -> float:
        """Winding crystal stream crossing the meadow behind the village & looping past the ruins."""
        return 60.0 + 14.5 * math.sin(world_x * 0.038 + 0.55) + 4.0 * math.cos(world_x * 0.085)

    @classmethod
    def stream_info(cls, world_x: float, world_y: float) -> Tuple[float, float]:
        """Return `(distance_to_stream_center, water_level_z)` at `(world_x, world_y)`."""
        sy = cls.stream_center_y(world_x)
        dydx = 14.5 * 0.038 * math.cos(world_x * 0.038 + 0.55) - 4.0 * 0.085 * math.sin(world_x * 0.085)
        perp_d = abs(world_y - sy) / math.sqrt(1.0 + dydx * dydx)
        water_z = 0.35 - 0.006 * max(-90.0, min(90.0, world_x))
        return perp_d, water_z

    @classmethod
    def path_distance(cls, world_x: float, world_y: float) -> float:
        """Distance to nearest dirt path (main valley road + branch to ruins/stargate + branch to cottage)."""
        d_main = abs(world_x - cls.road_center_x(world_y))
        if 24.0 <= world_y <= 58.0 and world_x >= -2.0:
            target_y = 34.0 + (world_x / 36.0) * 14.0
            d_main = min(d_main, abs(world_y - target_y))
        if 20.0 <= world_y <= 52.0 and world_x <= 4.0:
            target_y2 = 30.0 + (-world_x / 28.0) * 8.0
            d_main = min(d_main, abs(world_y - target_y2))
        return d_main

    @classmethod
    def grass_density(cls, world_x: float, world_y: float) -> float:
        """0 on dirt paths and stream water, 1 in lush open meadow."""
        pd = cls.path_distance(world_x, world_y)
        sd, _ = cls.stream_info(world_x, world_y)
        return _smoothstep_scalar(2.1, 3.6, pd) * _smoothstep_scalar(STREAM_HALF_WIDTH - 0.3, STREAM_HALF_WIDTH + 0.9, sd)

    @classmethod
    def sample_base_height(cls, world_x: float, world_y: float) -> float:
        """Analytic height of the sunlit meadow, gentle spawn rise, stream bed, and outer hills."""
        rc = cls.road_center_x(world_y)
        dist_road = abs(world_x - rc)

        spawn_rise = 2.4 * math.exp(-((world_x * world_x) / (2.0 * 18.0 * 18.0) + (world_y * world_y) / (2.0 * 14.0 * 14.0)))
        gentle = (
            1.15 * math.sin(world_x * 0.055 + world_y * 0.042)
            + 0.65 * math.cos(world_x * 0.11 - world_y * 0.068)
            + 0.35 * math.sin(world_y * 0.12)
        )
        slope_d = max(0.0, dist_road - 5.2)
        outer_r = math.hypot(world_x, world_y - 54.0)
        rim = _smoothstep_scalar(54.0, 108.0, outer_r) * (11.5 + 4.5 * math.sin(world_x * 0.07) * math.cos(world_y * 0.06))
        hill_rise = min(18.5, (slope_d ** 1.24) * 0.13) + rim
        road_blend = _smoothstep_scalar(2.6, 8.5, dist_road)
        h = max(0.0, spawn_rise * (0.45 + 0.55 * road_blend) + hill_rise + gentle * road_blend)

        sd, w_level = cls.stream_info(world_x, world_y)
        if sd < STREAM_HALF_WIDTH + 9.0:
            bank_blend = _smoothstep_scalar(STREAM_HALF_WIDTH + 0.8, STREAM_HALF_WIDTH + 9.0, sd)
            h = (w_level + 0.42) + (h - (w_level + 0.42)) * bank_blend
            bed = w_level - 1.05 - 0.30 * _smoothstep_scalar(STREAM_HALF_WIDTH * 0.85, 0.0, sd)
            bed_blend = _smoothstep_scalar(STREAM_HALF_WIDTH + 0.8, STREAM_HALF_WIDTH - 0.7, sd)
            bridge_keep = 1.0 - 0.75 * (1.0 - _smoothstep_scalar(2.4, 4.8, dist_road))
            h += (bed - h) * bed_blend * bridge_keep

        return h

    @classmethod
    def _compute_base_color(cls, world_x: float, world_y: float, h: float) -> RGBA:
        n = 0.5 + 0.5 * math.sin(world_x * 0.21 + world_y * 0.17)
        m = 0.5 + 0.5 * math.cos(world_x * 0.055 - world_y * 0.062)
        q = 0.5 + 0.5 * math.sin(world_x * 0.12 - world_y * 0.14 + 2.1)

        # Lush vibrant sunlit Studio-Ghibli / game_web meadow green (compensating for detail texture modulation)
        r = 0.34 + 0.16 * m + 0.07 * n
        g = 0.72 + 0.14 * n + 0.06 * m
        b = 0.24 + 0.06 * q

        lime_k = _smoothstep_scalar(0.52, 0.88, m) * 0.46
        r = r * (1.0 - lime_k) + 0.64 * lime_k
        g = g * (1.0 - lime_k) + 0.82 * lime_k
        b = b * (1.0 - lime_k) + 0.22 * lime_k

        if h > 9.5:
            rock_k = min(0.88, (h - 9.5) / 8.5)
            r = r * (1.0 - rock_k) + 0.52 * rock_k
            g = g * (1.0 - rock_k) + 0.51 * rock_k
            b = b * (1.0 - rock_k) + 0.47 * rock_k

        sd, _ = cls.stream_info(world_x, world_y)
        bed_k = _smoothstep_scalar(STREAM_HALF_WIDTH + 0.9, STREAM_HALF_WIDTH - 0.5, sd)
        if bed_k > 0.001:
            r = r * (1.0 - bed_k) + (0.48 + 0.06 * n) * bed_k
            g = g * (1.0 - bed_k) + (0.45 + 0.05 * n) * bed_k
            b = b * (1.0 - bed_k) + 0.34 * bed_k

        pd = cls.path_distance(world_x, world_y) + (n - 0.5) * 0.55
        dirt_k = 1.0 - _smoothstep_scalar(1.65, 3.15, pd)
        if dirt_k > 0.001:
            r = r * (1.0 - dirt_k) + (0.74 + 0.05 * n) * dirt_k
            g = g * (1.0 - dirt_k) + (0.63 + 0.05 * n) * dirt_k
            b = b * (1.0 - dirt_k) + (0.44 + 0.04 * q) * dirt_k

        return (r, g, b, 1.0)

    def _grid_x(self, ix: int) -> float:
        return -self.width_x * 0.5 + ix * self.dx

    def _grid_y(self, iy: int) -> float:
        return self.y_start + iy * self.dy

    def _build_mesh_fast(self) -> NodePath:
        total = self.nx * self.ny
        packed = np.empty((total, 12), dtype=np.float32)

        for iy in range(self.ny):
            wy = self._grid_y(iy)
            row_off = iy * self.nx
            for ix in range(self.nx):
                wx = self._grid_x(ix)
                idx = row_off + ix
                h = self.sample_base_height(wx, wy)
                col = self._compute_base_color(wx, wy, h)
                self._base_heights[idx] = h
                self._cur_heights[idx] = h
                self._base_colors[idx] = col
                self._cur_colors[idx] = col
                packed[idx, 0] = wx
                packed[idx, 1] = wy
                packed[idx, 2] = h
                packed[idx, 3:6] = (0.0, 0.0, 1.0)
                packed[idx, 6:10] = col
                packed[idx, 10] = wx * 0.28
                packed[idx, 11] = wy * 0.28

        h_grid = packed[:, 2].reshape((self.ny, self.nx))
        hl = np.pad(h_grid[:, :-1], ((0, 0), (1, 0)), mode="edge")
        hr = np.pad(h_grid[:, 1:], ((0, 0), (0, 1)), mode="edge")
        hd = np.pad(h_grid[:-1, :], ((1, 0), (0, 0)), mode="edge")
        hu = np.pad(h_grid[1:, :], ((0, 1), (0, 0)), mode="edge")
        nx_arr = (hl - hr) / (2.0 * self.dx)
        ny_arr = (hd - hu) / (2.0 * self.dy)
        n_len = np.sqrt(nx_arr * nx_arr + ny_arr * ny_arr + 1.0)
        packed[:, 3] = (nx_arr / n_len).reshape(-1)
        packed[:, 4] = (ny_arr / n_len).reshape(-1)
        packed[:, 5] = (1.0 / n_len).reshape(-1)

        self._base_packed_bytes = packed.tobytes()
        self.vdata.modifyArray(0).modifyHandle().setData(self._base_packed_bytes)

        iy_g, ix_g = np.meshgrid(np.arange(self.ny - 1, dtype=np.uint32), np.arange(self.nx - 1, dtype=np.uint32), indexing="ij")
        i0 = (iy_g * self.nx + ix_g).reshape(-1)
        i1 = i0 + 1
        i2 = i0 + self.nx
        i3 = i2 + 1
        tri_idx = np.empty(len(i0) * 6, dtype=np.uint32)
        tri_idx[0::6] = i0
        tri_idx[1::6] = i1
        tri_idx[2::6] = i2
        tri_idx[3::6] = i1
        tri_idx[4::6] = i3
        tri_idx[5::6] = i2

        tris = GeomTriangles(Geom.UHStatic)
        tris.setIndexType(Geom.NTUint32)
        tris.modifyVertices().uncleanSetNumRows(len(tri_idx))
        tris.modifyVertices().modifyHandle().setData(tri_idx.tobytes())

        geom = Geom(self.vdata)
        geom.addPrimitive(tris)
        node = GeomNode("highland_terrain")
        node.addGeom(geom)
        return NodePath(node)

    def _recompute_normals_range(self, ix0: int, ix1: int, iy0: int, iy1: int) -> None:
        nw = GeomVertexRewriter(self.vdata, "normal")
        for iy in range(max(0, iy0), min(self.ny, iy1 + 1)):
            ym = max(0, iy - 1)
            yp = min(self.ny - 1, iy + 1)
            for ix in range(max(0, ix0), min(self.nx, ix1 + 1)):
                xm = max(0, ix - 1)
                xp = min(self.nx - 1, ix + 1)
                hl = self._cur_heights[iy * self.nx + xm]
                hr = self._cur_heights[iy * self.nx + xp]
                hd = self._cur_heights[ym * self.nx + ix]
                hu = self._cur_heights[yp * self.nx + ix]
                nvec = Vec3((hl - hr) / (2.0 * self.dx), (hd - hu) / (2.0 * self.dy), 1.0)
                nvec.normalize()
                nw.setRow(iy * self.nx + ix)
                nw.setData3(nvec)

    def get_height_at(self, world_x: float, world_y: float) -> float:
        """Bilinear lookup of current (deformed!) 3D terrain height at `(world_x, world_y)`."""
        fx = (world_x + self.width_x * 0.5) / self.dx
        fy = (world_y - self.y_start) / self.dy
        ix = max(0, min(self.nx - 2, int(fx)))
        iy = max(0, min(self.ny - 2, int(fy)))
        tx = max(0.0, min(1.0, fx - ix))
        ty = max(0.0, min(1.0, fy - iy))
        h00 = self._cur_heights[iy * self.nx + ix]
        h10 = self._cur_heights[iy * self.nx + ix + 1]
        h01 = self._cur_heights[(iy + 1) * self.nx + ix]
        h11 = self._cur_heights[(iy + 1) * self.nx + ix + 1]
        return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty

    def reset_terrain(self) -> None:
        """Instant vectorized restore of all craters & Cleave trenches back to pristine valley."""
        self._cur_heights = list(self._base_heights)
        self._cur_colors = list(self._base_colors)
        self.vdata.modifyArray(0).modifyHandle().setData(self._base_packed_bytes)

    def apply_spell_impact(
        self,
        world_x: float,
        world_y: float,
        radius: float,
        crater_depth: float,
        inner_color: RGBA,
        rim_color: RGBA,
        restore_height: bool = False,
    ) -> int:
        """Physically deform and/or paint the 3D terrain mesh around `(world_x, world_y)`."""
        ix_min = max(0, int((world_x - radius + self.width_x * 0.5) / self.dx) - 1)
        ix_max = min(self.nx - 1, int((world_x + radius + self.width_x * 0.5) / self.dx) + 1)
        iy_min = max(0, int((world_y - radius - self.y_start) / self.dy) - 1)
        iy_max = min(self.ny - 1, int((world_y + radius - self.y_start) / self.dy) + 1)

        if ix_min > ix_max or iy_min > iy_max:
            return 0

        vw = GeomVertexRewriter(self.vdata, "vertex")
        cw = GeomVertexRewriter(self.vdata, "color")
        modified = 0

        for iy in range(iy_min, iy_max + 1):
            wy = self._grid_y(iy)
            for ix in range(ix_min, ix_max + 1):
                wx = self._grid_x(ix)
                dist = math.hypot(wx - world_x, wy - world_y)
                if dist > radius:
                    continue
                modified += 1
                idx = iy * self.nx + ix
                norm_d = dist / max(1e-4, radius)

                if restore_height:
                    target_h = self._base_heights[idx]
                    new_h = self._cur_heights[idx] + (target_h - self._cur_heights[idx]) * (1.0 - norm_d * 0.6)
                elif abs(crater_depth) > 1e-3:
                    if norm_d < 0.76:
                        bowl = math.cos((norm_d / 0.76) * math.pi * 0.5)
                        delta = -crater_depth * bowl
                    else:
                        rim_t = (norm_d - 0.76) / 0.24
                        delta = crater_depth * 0.22 * math.sin(rim_t * math.pi)
                    new_h = max(self._base_heights[idx] - 4.8, self._cur_heights[idx] + delta)
                else:
                    new_h = self._cur_heights[idx]

                self._cur_heights[idx] = new_h
                vw.setRow(idx)
                vw.setData3(wx, wy, new_h)

                paint = inner_color if norm_d < 0.48 else rim_color
                strength = (1.0 - norm_d ** 1.4) * 0.85
                old_c = self._cur_colors[idx]
                nc = (
                    old_c[0] * (1.0 - strength) + paint[0] * strength,
                    old_c[1] * (1.0 - strength) + paint[1] * strength,
                    old_c[2] * (1.0 - strength) + paint[2] * strength,
                    1.0,
                )
                self._cur_colors[idx] = nc
                cw.setRow(idx)
                cw.setData4(*nc)

        if modified > 0:
            self._recompute_normals_range(ix_min - 1, ix_max + 1, iy_min - 1, iy_max + 1)
        return modified

    def apply_slash_trench(
        self,
        ax: float,
        ay: float,
        bx: float,
        by: float,
        width: float = 2.4,
        depth: float = 2.1,
        inner_color: RGBA = (0.18, 0.58, 0.92, 1.0),
        rim_color: RGBA = (0.24, 0.18, 0.14, 1.0),
    ) -> int:
        """
        Port of game_web/src/world/ground.ts addSlash(): carves a continuous 72m+ earth-rending
        V-canyon trench with raised dirt shoulders along segment (ax, ay) -> (bx, by).
        """
        pad = width * 1.65
        min_x, max_x = min(ax, bx) - pad, max(ax, bx) + pad
        min_y, max_y = min(ay, by) - pad, max(ay, by) + pad
        ix_min = max(0, int((min_x + self.width_x * 0.5) / self.dx) - 1)
        ix_max = min(self.nx - 1, int((max_x + self.width_x * 0.5) / self.dx) + 1)
        iy_min = max(0, int((min_y - self.y_start) / self.dy) - 1)
        iy_max = min(self.ny - 1, int((max_y - self.y_start) / self.dy) + 1)
        if ix_min > ix_max or iy_min > iy_max:
            return 0

        abx, aby = bx - ax, by - ay
        ab_len2 = max(1e-5, abx * abx + aby * aby)

        vw = GeomVertexRewriter(self.vdata, "vertex")
        cw = GeomVertexRewriter(self.vdata, "color")
        modified = 0

        for iy in range(iy_min, iy_max + 1):
            wy = self._grid_y(iy)
            for ix in range(ix_min, ix_max + 1):
                wx = self._grid_x(ix)
                t = max(0.0, min(1.0, ((wx - ax) * abx + (wy - ay) * aby) / ab_len2))
                px = ax + abx * t
                py = ay + aby * t
                dist = math.hypot(wx - px, wy - py)
                if dist > pad:
                    continue
                modified += 1
                idx = iy * self.nx + ix
                end_taper = math.sin(min(1.0, min(t, 1.0 - t) * 7.0) * math.pi * 0.5)
                u = dist / max(1e-4, width)
                if u < 1.0:
                    delta = -depth * (1.0 - u * u) * end_taper
                else:
                    rim_u = min(1.0, (u - 1.0) / 0.65)
                    delta = depth * 0.24 * math.sin(rim_u * math.pi) * end_taper

                new_h = max(self._base_heights[idx] - 5.2, self._cur_heights[idx] + delta)
                self._cur_heights[idx] = new_h
                vw.setRow(idx)
                vw.setData3(wx, wy, new_h)

                paint = inner_color if u < 0.52 else rim_color
                strength = max(0.0, 1.0 - (dist / pad) ** 1.3) * 0.88 * max(0.25, end_taper)
                old_c = self._cur_colors[idx]
                nc = (
                    old_c[0] * (1.0 - strength) + paint[0] * strength,
                    old_c[1] * (1.0 - strength) + paint[1] * strength,
                    old_c[2] * (1.0 - strength) + paint[2] * strength,
                    1.0,
                )
                self._cur_colors[idx] = nc
                cw.setRow(idx)
                cw.setData4(*nc)

        if modified > 0:
            self._recompute_normals_range(ix_min - 1, ix_max + 1, iy_min - 1, iy_max + 1)
        return modified
