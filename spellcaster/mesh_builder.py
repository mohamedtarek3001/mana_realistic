"""Procedural 3D lit mesh primitives and real-time deformable 3D highland terrain for Panda3D."""

import math
from typing import List, Tuple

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


class DeformableHighlandTerrain:
    """
    Real 3D heightmap mesh of a Medieval Highland Valley with a winding cobblestone
    King's Road and rolling emerald hills. Supports real-time 3D crater deformation
    and elemental vertex-color scarring (fire craters, frost sheets, wildflower regrowth).
    """

    def __init__(
        self,
        nx: int = 108,
        ny: int = 124,
        width_x: float = 104.0,
        length_y: float = 142.0,
        y_start: float = -4.0,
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
        self._base_colors: List[RGBA] = [(0.3, 0.6, 0.25, 1.0)] * (nx * ny)
        self._cur_colors: List[RGBA] = [(0.3, 0.6, 0.25, 1.0)] * (nx * ny)

        self.vdata = GeomVertexData("highland_terrain", GeomVertexFormat.getV3n3c4t2(), Geom.UHDynamic)
        self.vdata.setNumRows(nx * ny)
        self.node_path = self._build_mesh()

    @staticmethod
    def road_center_x(world_y: float) -> float:
        """Winding medieval King's Road S-curve through the valley."""
        return 5.6 * math.sin(world_y * 0.044 - 0.25)

    @classmethod
    def sample_base_height(cls, world_x: float, world_y: float) -> float:
        """Analytic height of the valley floor, road shoulders, and rolling hills."""
        rc = cls.road_center_x(world_y)
        dist_road = abs(world_x - rc)

        # Smooth roadbed with slight crown
        if dist_road <= 4.6:
            return 0.08 * math.cos((dist_road / 4.6) * math.pi * 0.5)

        slope_d = dist_road - 4.6
        # Multi-octave rolling medieval highland hills
        undulation = (
            2.4 * math.sin(world_x * 0.09 + world_y * 0.055)
            + 1.6 * math.cos(world_x * 0.14 - world_y * 0.07)
            + 0.9 * math.sin(world_y * 0.13)
        )
        hill_rise = min(19.5, (slope_d ** 1.28) * 0.24)
        blend = min(1.0, slope_d / 7.0)
        return max(0.0, hill_rise + undulation * blend)

    @classmethod
    def _compute_base_color(cls, world_x: float, world_y: float, h: float) -> RGBA:
        rc = cls.road_center_x(world_y)
        dist_road = abs(world_x - rc)

        if dist_road <= 4.25:
            # Shibuya / Jujutsu Ward dark wet slate-asphalt avenue with painted center dashed line!
            grain = 0.025 * math.sin(world_x * 3.1) * math.cos(world_y * 2.7)
            center_dash = dist_road < 0.20 and (int(world_y * 0.35) % 2 == 0)
            edge_line = 3.75 < dist_road < 3.98
            if center_dash:
                return (0.92, 0.78, 0.26, 1.0)
            if edge_line:
                return (0.78, 0.82, 0.90, 1.0)
            return (0.20 + grain, 0.22 + grain, 0.28 + grain, 1.0)
        if dist_road <= 4.85:
            # Concrete sidewalk curb
            return (0.50, 0.52, 0.58, 1.0)

        # Jujutsu High sanctuary cedar hills & twilight shrine grounds
        patch = 0.5 + 0.5 * math.sin(world_x * 0.17 + world_y * 0.11)
        sakura_tint = max(0.0, math.sin(world_x * 0.41) * math.cos(world_y * 0.37))
        if h > 13.0:
            rock_t = min(1.0, (h - 13.0) / 5.5)
            r = 0.16 * (1 - rock_t) + 0.34 * rock_t
            g = 0.38 * (1 - rock_t) + 0.34 * rock_t
            b = 0.26 * (1 - rock_t) + 0.44 * rock_t
            return (r, g, b, 1.0)

        r = 0.12 + 0.09 * patch + 0.08 * sakura_tint
        g = 0.34 + 0.14 * patch + 0.02 * sakura_tint
        b = 0.22 + 0.08 * patch + 0.06 * sakura_tint
        return (r, g, b, 1.0)

    def _grid_x(self, ix: int) -> float:
        return -self.width_x * 0.5 + ix * self.dx

    def _grid_y(self, iy: int) -> float:
        return self.y_start + iy * self.dy

    def _build_mesh(self) -> NodePath:
        vw = GeomVertexWriter(self.vdata, "vertex")
        nw = GeomVertexWriter(self.vdata, "normal")
        cw = GeomVertexWriter(self.vdata, "color")
        tw = GeomVertexWriter(self.vdata, "texcoord")

        for iy in range(self.ny):
            wy = self._grid_y(iy)
            for ix in range(self.nx):
                wx = self._grid_x(ix)
                idx = iy * self.nx + ix
                h = self.sample_base_height(wx, wy)
                col = self._compute_base_color(wx, wy, h)
                self._base_heights[idx] = h
                self._cur_heights[idx] = h
                self._base_colors[idx] = col
                self._cur_colors[idx] = col
                vw.addData3(wx, wy, h)
                nw.addData3(0.0, 0.0, 1.0)
                cw.addData4(*col)
                tw.addData2(wx * 0.28, wy * 0.28)

        self._recompute_normals_range(0, self.nx - 1, 0, self.ny - 1)

        tris = GeomTriangles(Geom.UHStatic)
        for iy in range(self.ny - 1):
            for ix in range(self.nx - 1):
                i0 = iy * self.nx + ix
                i1 = i0 + 1
                i2 = i0 + self.nx
                i3 = i2 + 1
                tris.addVertices(i0, i1, i2)
                tris.addVertices(i1, i3, i2)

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
        """Restore all craters and elemental scars back to pristine highland valley."""
        vw = GeomVertexRewriter(self.vdata, "vertex")
        cw = GeomVertexRewriter(self.vdata, "color")
        for iy in range(self.ny):
            wy = self._grid_y(iy)
            for ix in range(self.nx):
                wx = self._grid_x(ix)
                idx = iy * self.nx + ix
                bh = self._base_heights[idx]
                bc = self._base_colors[idx]
                self._cur_heights[idx] = bh
                self._cur_colors[idx] = bc
                vw.setRow(idx)
                vw.setData3(wx, wy, bh)
                cw.setRow(idx)
                cw.setData4(*bc)
        self._recompute_normals_range(0, self.nx - 1, 0, self.ny - 1)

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
        """
        Physically deform and/or paint the 3D terrain mesh around `(world_x, world_y)`.
        Returns number of vertices modified.
        """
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
                    # Nature's Blessing heals craters back toward natural hillside height
                    target_h = self._base_heights[idx]
                    new_h = self._cur_heights[idx] + (target_h - self._cur_heights[idx]) * (1.0 - norm_d * 0.6)
                elif abs(crater_depth) > 1e-3:
                    # Bowl-shaped crater depression with subtle raised ejecta rim
                    if norm_d < 0.76:
                        bowl = math.cos((norm_d / 0.76) * math.pi * 0.5)
                        delta = -crater_depth * bowl
                    else:
                        rim_t = (norm_d - 0.76) / 0.24
                        delta = crater_depth * 0.22 * math.sin(rim_t * math.pi)
                    new_h = max(self._base_heights[idx] - 3.4, self._cur_heights[idx] + delta)
                else:
                    new_h = self._cur_heights[idx]

                self._cur_heights[idx] = new_h
                vw.setRow(idx)
                vw.setData3(wx, wy, new_h)

                # Blend vertex color between inner magma/frost/bloom and outer scorched/snowy rim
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
