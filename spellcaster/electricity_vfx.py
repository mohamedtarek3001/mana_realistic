"""Real-time 3D Fractal Midpoint-Displacement Electricity & Lichtenberg Arc Generator for Panda3D."""

from dataclasses import dataclass, field
import math
import random
from typing import List, Optional, Tuple

from panda3d.core import (
    ColorBlendAttrib,
    Geom,
    GeomNode,
    GeomTristrips,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Shader,
    TransparencyAttrib,
    Vec3,
)

RGBA = Tuple[float, float, float, float]

ELECTRICITY_ARC_VERT = """#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
in vec2 p3d_MultiTexCoord0;

out vec4 v_color;
out vec2 v_uv;

void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    v_color = p3d_Color;
    v_uv = p3d_MultiTexCoord0;
}
"""

ELECTRICITY_ARC_FRAG = """#version 150
in vec4 v_color;
in vec2 v_uv;
out vec4 fragColor;

void main() {
    float d = abs(v_uv.x);
    float edge_fade = smoothstep(1.0, 0.05, d);
    float len_t = abs(v_uv.y);

    float core = exp(-d * d * 54.0);
    float mid_plasma = exp(-d * d * 8.2);
    float outer_corona = pow(max(0.0, 1.0 - d), 2.7);
    float bead = 0.88 + 0.12 * sin(len_t * 48.0);

    // Negative v_uv.y encodes JJK BLACK FLASH (Kokusen): pitch-black core + blazing crimson-scarlet sheath!
    if (v_uv.y < -0.5) {
        vec3 crimson = vec3(1.0, 0.05, 0.14);
        vec3 dark_core = vec3(0.015, 0.0, 0.02);
        vec3 sheath = crimson * (mid_plasma * 1.35 + outer_corona * 0.65) * bead;
        vec3 col = mix(sheath, dark_core, clamp(core * 1.25, 0.0, 1.0));
        float alpha = clamp((outer_corona * 0.45 + mid_plasma * 0.88 + core * 0.98) * edge_fade * v_color.a, 0.0, 1.0);
        fragColor = vec4(col, alpha);
        return;
    }

    vec3 corona_tint = mix(vec3(0.24, 0.16, 0.96), v_color.rgb, 0.45);
    vec3 plasma_col = mix(corona_tint, v_color.rgb, 0.78) * mid_plasma * 1.05;
    vec3 core_white = vec3(1.0, 0.99, 1.0) * core * 1.22;
    vec3 col = (corona_tint * outer_corona * 0.38 + plasma_col + core_white) * bead;

    float alpha = clamp((outer_corona * 0.36 + mid_plasma * 0.64 + core * 0.95) * edge_fade * v_color.a, 0.0, 1.0);
    fragColor = vec4(col, alpha);
}
"""


@dataclass
class BoltPath3D:
    points: List[Vec3]
    width: float
    core_rgba: RGBA
    halo_rgba: RGBA


class LiveElectricityArcSystem:
    """
    Renders razor-sharp, jittering 3D electrical plasma arcs using recursive midpoint
    displacement, crossed perpendicular billboard ribbons (visible from every 3D camera
    angle), white-hot ionized cores, outer electric cyan/violet corona sheaths, recursive
    forked tendrils, and ground Lichtenberg spider-arcs.
    """

    def __init__(self, parent: NodePath, seed: int = 707) -> None:
        self.root = parent.attachNewNode("live_electricity_3d")
        self.arc_shader = Shader.make(Shader.SL_GLSL, vertex=ELECTRICITY_ARC_VERT, fragment=ELECTRICITY_ARC_FRAG)
        self.root.setShader(self.arc_shader, 10)
        self.root.setLightOff(10)
        self.root.setFogOff(10)
        self.root.setMaterialOff(10)
        self.root.setTextureOff(10)
        self.root.setTwoSided(True)
        self.root.setDepthWrite(False)
        self.root.setBin("fixed", 45)
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.rng = random.Random(seed)
        self._geom_node = GeomNode("electricity_ribbons")
        self._geom_np = self.root.attachNewNode(self._geom_node)

    def clear(self) -> None:
        self._geom_node.removeAllGeoms()

    def generate_fractal_arc(
        self,
        p_start: Vec3,
        p_end: Vec3,
        generations: int = 4,
        chaos: float = 0.17,
        branch_prob: float = 0.55,
        base_width: float = 0.22,
        core_rgba: RGBA = (0.97, 0.99, 1.0, 1.0),
        halo_rgba: RGBA = (0.18, 0.72, 1.0, 0.78),
    ) -> List[BoltPath3D]:
        """
        Build a main high-voltage arc from `p_start` to `p_end` via recursive midpoint
        displacement plus jagged secondary/tertiary forked tendrils.
        """
        results: List[BoltPath3D] = []
        span = (p_end - p_start).length()
        if span < 0.05:
            return results

        main_pts = self._subdivide_segment(p_start, p_end, generations, span * chaos)
        results.append(BoltPath3D(main_pts, base_width, core_rgba, halo_rgba))

        # Spawn jagged offshoot forks branching outward along the main lightning trunk
        n_pts = len(main_pts)
        if branch_prob > 0.0 and n_pts >= 5:
            forward_dir = p_end - p_start
            forward_dir.normalize()
            for idx in range(2, n_pts - 2, max(2, n_pts // 5)):
                if self.rng.random() > branch_prob:
                    continue
                origin = main_pts[idx]
                fork_len = span * self.rng.uniform(0.22, 0.42)
                rand_offset = Vec3(
                    self.rng.uniform(-1.0, 1.0),
                    self.rng.uniform(-1.0, 1.0),
                    self.rng.uniform(-0.85, 0.65),
                )
                fork_dir = forward_dir * 0.68 + rand_offset * 0.72
                if fork_dir.lengthSquared() < 1e-4:
                    continue
                fork_dir.normalize()
                fork_end = origin + fork_dir * fork_len
                fork_pts = self._subdivide_segment(origin, fork_end, max(2, generations - 1), fork_len * (chaos * 1.25))
                results.append(
                    BoltPath3D(
                        fork_pts,
                        base_width * 0.52,
                        (core_rgba[0], core_rgba[1], core_rgba[2], core_rgba[3] * 0.85),
                        (halo_rgba[0], halo_rgba[1] * 0.85, halo_rgba[2], halo_rgba[3] * 0.68),
                    )
                )

                # Occasional micro-twig offshoot from fork
                if len(fork_pts) >= 4 and self.rng.random() < 0.45:
                    sub_o = fork_pts[len(fork_pts) // 2]
                    sub_end = sub_o + (fork_dir + Vec3(self.rng.uniform(-0.8, 0.8), self.rng.uniform(-0.8, 0.8), -0.3)) * (fork_len * 0.45)
                    twig_pts = self._subdivide_segment(sub_o, sub_end, 2, fork_len * chaos * 0.6)
                    results.append(
                        BoltPath3D(
                            twig_pts,
                            base_width * 0.28,
                            (core_rgba[0], core_rgba[1], core_rgba[2], core_rgba[3] * 0.65),
                            (halo_rgba[0] * 1.1, halo_rgba[1] * 0.6, halo_rgba[2], halo_rgba[3] * 0.5),
                        )
                    )

        return results

    def generate_ground_lichtenberg_burst(
        self,
        center: Vec3,
        radius: float = 4.2,
        spokes: int = 6,
        core_rgba: RGBA = (0.95, 0.99, 1.0, 0.92),
        halo_rgba: RGBA = (0.28, 0.68, 1.0, 0.72),
    ) -> List[BoltPath3D]:
        """Generate spider-web ground electricity crawling across the cobblestones/grass around an impact."""
        arcs: List[BoltPath3D] = []
        for k in range(spokes):
            ang = (k / max(1, spokes)) * 2.0 * math.pi + self.rng.uniform(-0.35, 0.35)
            r_len = radius * self.rng.uniform(0.65, 1.15)
            end_pt = center + Vec3(math.cos(ang) * r_len, math.sin(ang) * r_len, 0.12)
            pts = self._subdivide_segment(center + Vec3(0, 0, 0.22), end_pt, 3, r_len * 0.22, flatten_z=True)
            arcs.append(BoltPath3D(pts, 0.14, core_rgba, halo_rgba))
        return arcs

    def generate_spherical_cage_arcs(
        self,
        center: Vec3,
        radius: float,
        arc_count: int = 7,
        core_rgba: RGBA = (0.96, 0.99, 1.0, 0.96),
        halo_rgba: RGBA = (0.25, 0.78, 1.0, 0.80),
    ) -> List[BoltPath3D]:
        """Generate crackling plasma-globe filaments snapping from a Ball-Lightning core to its outer shell."""
        arcs: List[BoltPath3D] = []
        for _ in range(arc_count):
            theta = self.rng.uniform(0.0, 2.0 * math.pi)
            phi = math.acos(self.rng.uniform(-0.92, 0.92))
            dir_v = Vec3(
                math.sin(phi) * math.cos(theta),
                math.sin(phi) * math.sin(theta),
                math.cos(phi),
            )
            rim = center + dir_v * radius
            pts = self._subdivide_segment(center, rim, 3, radius * 0.28)
            arcs.append(BoltPath3D(pts, max(0.09, radius * 0.065), core_rgba, halo_rgba))
        return arcs

    def _subdivide_segment(
        self,
        a: Vec3,
        b: Vec3,
        generations: int,
        max_offset: float,
        flatten_z: bool = False,
    ) -> List[Vec3]:
        pts = [a, b]
        offset = max_offset
        for _ in range(generations):
            next_pts: List[Vec3] = [pts[0]]
            for i in range(len(pts) - 1):
                p0, p1 = pts[i], pts[i + 1]
                seg = p1 - p0
                mid = (p0 + p1) * 0.5
                # Build two orthogonal axes perpendicular to segment for realistic 3D zig-zag
                up = Vec3(0, 0, 1) if abs(seg.normalized().z) < 0.9 else Vec3(1, 0, 0)
                perp1 = seg.cross(up)
                if perp1.lengthSquared() < 1e-6:
                    perp1 = Vec3(1, 0, 0)
                perp1.normalize()
                perp2 = seg.cross(perp1)
                perp2.normalize()

                j1 = self.rng.uniform(-offset, offset)
                j2 = self.rng.uniform(-offset, offset) * (0.25 if flatten_z else 1.0)
                displaced = mid + perp1 * j1 + perp2 * j2
                if flatten_z:
                    displaced.z = max(min(a.z, b.z) - 0.05, displaced.z)
                next_pts.append(displaced)
                next_pts.append(p1)
            pts = next_pts
            offset *= 0.52
        return pts

    def rebuild_geometry(self, bolts: List[BoltPath3D]) -> None:
        """Compile all active 3D electrical paths into a single fast dynamic GLSL-shaded GPU Geom."""
        self._geom_node.removeAllGeoms()
        if not bolts:
            return

        vdata = GeomVertexData("elec_vdata", GeomVertexFormat.getV3c4t2(), Geom.UHDynamic)
        vw = GeomVertexWriter(vdata, "vertex")
        cw = GeomVertexWriter(vdata, "color")
        tw = GeomVertexWriter(vdata, "texcoord")
        strips = GeomTristrips(Geom.UHDynamic)

        v_idx = 0
        for bolt in bolts:
            pts = bolt.points
            n = len(pts)
            if n < 2:
                continue

            # Crossed perpendicular 3D ribbons (visible from every angle); GLSL renders the white core + cyan/violet sheath!
            half_w = bolt.width * 1.48
            rgba = (bolt.halo_rgba[0], bolt.halo_rgba[1], bolt.halo_rgba[2], bolt.core_rgba[3])
            for axis_mode in (0, 1):
                for i, pt in enumerate(pts):
                    if i == 0:
                        tangent = pts[1] - pts[0]
                    elif i == n - 1:
                        tangent = pts[-1] - pts[-2]
                    else:
                        tangent = pts[i + 1] - pts[i - 1]
                    if tangent.lengthSquared() < 1e-6:
                        tangent = Vec3(0, 1, 0)
                    tangent.normalize()

                    ref = Vec3(0, 0, 1) if axis_mode == 0 else Vec3(1, 0, 0)
                    if abs(tangent.dot(ref)) > 0.92:
                        ref = Vec3(0, 1, 0)
                    side = tangent.cross(ref)
                    side.normalize()

                    v_coord = i / max(1, n - 1)
                    enc_v = -(v_coord + 1.0) if bolt.core_rgba[0] < 0.25 else v_coord
                    # Taper to whip-sharp tip on forked endings
                    taper = 1.0 - 0.58 * (v_coord ** 2)
                    off = side * (half_w * taper)
                    vw.addData3(pt - off)
                    cw.addData4(*rgba)
                    tw.addData2(-1.0, enc_v)
                    vw.addData3(pt + off)
                    cw.addData4(*rgba)
                    tw.addData2(1.0, enc_v)

                strips.addConsecutiveVertices(v_idx, n * 2)
                strips.closePrimitive()
                v_idx += n * 2

        if v_idx > 0:
            geom = Geom(vdata)
            geom.addPrimitive(strips)
            self._geom_node.addGeom(geom)
