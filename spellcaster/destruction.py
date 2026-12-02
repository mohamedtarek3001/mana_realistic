"""Destructible Shibuya district: collapsible multi-floor buildings, chain-exploding cars,
toppling street lamps, persistent rubble physics, smoke columns, shockwave rings and blast flashes."""

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Tuple

from panda3d.core import (
    CardMaker,
    ColorBlendAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    PointLight,
    Shader,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from spellcaster.hd_shaders import HDAssetLibrary, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
)

RGBA = Tuple[float, float, float, float]
GRAVITY = 26.0

SMOKE_VERT = """#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec4 p3d_ColorScale;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 v_uv;
out vec4 v_col;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    v_uv = p3d_MultiTexCoord0 * 2.0 - 1.0;
    v_col = p3d_ColorScale;
}
"""

SMOKE_FRAG = """#version 150
in vec2 v_uv;
in vec4 v_col;
out vec4 fragColor;
void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;
    float puff = pow(1.0 - r2, 1.8);
    float swirl = 0.82 + 0.18 * sin(v_uv.x * 7.0 + v_uv.y * 5.0);
    fragColor = vec4(v_col.rgb * swirl, puff * v_col.a);
}
"""


@dataclass
class RigidBody3D:
    np: NodePath
    vel: Vec3
    ang_vel: Vec3
    half_h: float
    mass: float = 1.0
    resting: bool = False
    rest_time: float = 0.0
    life: Optional[float] = None
    owner: Optional[object] = None
    landed_hard: bool = False


@dataclass
class BuildingChunk:
    np: NodePath
    window_np: Optional[NodePath]
    floor: int
    col: int
    size: Vec3
    attached: bool = True
    erased: bool = False


@dataclass
class DestructibleBuilding:
    name: str
    x: float
    y: float
    base_z: float
    w: float
    d: float
    h: float
    floors: int
    root: NodePath
    chunks: Dict[Tuple[int, int], BuildingChunk] = field(default_factory=dict)
    collapsed: bool = False
    burn_timer: float = 0.0
    fire_nodes: List[NodePath] = field(default_factory=list)

    def attached_ratio(self) -> float:
        total = len(self.chunks)
        if total == 0:
            return 0.0
        return sum(1 for c in self.chunks.values() if c.attached) / total


@dataclass
class StreetVehicle:
    np: NodePath
    x: float
    y: float
    hp: float
    color: RGBA
    state: str = "parked"  # parked | flying | wreck | gone
    explode_timer: float = -1.0
    exploded: bool = False
    fire_np: Optional[NodePath] = None
    burn_timer: float = 0.0


@dataclass
class StreetLamp:
    np: NodePath
    x: float
    y: float
    toppled: bool = False


@dataclass
class TimedFx:
    np: NodePath
    life: float
    max_life: float
    kind: str
    scale0: float = 1.0
    scale1: float = 1.0
    color: RGBA = (1.0, 1.0, 1.0, 1.0)
    vel: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))


def _make_window_panel(w: float, d: float, h: float, faces: List[str], rng: random.Random) -> NodePath:
    """Single unlit GeomNode with glowing window strips on the requested outer faces of a floor chunk."""
    vdata = GeomVertexData("windows", GeomVertexFormat.getV3c4(), Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    tris = GeomTriangles(Geom.UHStatic)
    hx, hy = w * 0.5, d * 0.5
    eps = 0.04
    palette = [
        (1.0, 0.82, 0.46, 1.0),
        (0.62, 0.86, 1.0, 1.0),
        (0.95, 0.42, 0.88, 1.0),
        (1.0, 0.94, 0.78, 1.0),
        (0.10, 0.11, 0.15, 1.0),
        (0.10, 0.11, 0.15, 1.0),
    ]
    idx = 0
    z0, z1 = -h * 0.5 + h * 0.30, -h * 0.5 + h * 0.72
    for face in faces:
        span = w if face in ("-y", "+y") else d
        panes = max(2, int(span / 1.15))
        pane_w = span / panes
        for k in range(panes):
            col = rng.choice(palette)
            a = -span * 0.5 + k * pane_w + pane_w * 0.16
            b = a + pane_w * 0.68
            if face == "-y":
                quad = [(a, -hy - eps, z0), (b, -hy - eps, z0), (b, -hy - eps, z1), (a, -hy - eps, z1)]
            elif face == "+y":
                quad = [(b, hy + eps, z0), (a, hy + eps, z0), (a, hy + eps, z1), (b, hy + eps, z1)]
            elif face == "-x":
                quad = [(-hx - eps, b, z0), (-hx - eps, a, z0), (-hx - eps, a, z1), (-hx - eps, b, z1)]
            else:
                quad = [(hx + eps, a, z0), (hx + eps, b, z0), (hx + eps, b, z1), (hx + eps, a, z1)]
            for p in quad:
                vw.addData3(*p)
                cw.addData4(*col)
            tris.addVertices(idx, idx + 1, idx + 2)
            tris.addVertices(idx, idx + 2, idx + 3)
            idx += 4
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    gn = GeomNode("window_panel")
    gn.addGeom(geom)
    np_w = NodePath(gn)
    np_w.setLightOff(1)
    return np_w


class CityDestruction3D:
    """Owns every destructible city object and the physics/FX that make destruction feel heavy."""

    MAX_RUBBLE = 240

    def __init__(self, render_root: NodePath, terrain: DeformableHighlandTerrain, particles, rng_seed: int = 77) -> None:
        self.render = render_root
        self.terrain = terrain
        self.particles = particles
        self.assets = HDAssetLibrary.get()
        self.rng = random.Random(rng_seed)
        self.root: Optional[NodePath] = None

        self.buildings: List[DestructibleBuilding] = []
        self.vehicles: List[StreetVehicle] = []
        self.lamps: List[StreetLamp] = []
        self.bodies: List[RigidBody3D] = []
        self.fx: List[TimedFx] = []
        self.events: List[Tuple] = []
        self.destroyed_chunks = 0
        self.total_chunks = 0

        # Shared FX roots
        self.fx_root = render_root.attachNewNode("city_fx")
        self.smoke_root = render_root.attachNewNode("city_smoke")
        self.smoke_root.setShader(Shader.make(Shader.SL_GLSL, vertex=SMOKE_VERT, fragment=SMOKE_FRAG), 10)
        self.smoke_root.setLightOff(10)
        self.smoke_root.setMaterialOff(10)
        self.smoke_root.setTextureOff(10)
        self.smoke_root.setDepthWrite(False)
        self.smoke_root.setTransparency(TransparencyAttrib.MAlpha)
        self.smoke_root.setBin("fixed", 36)
        cm = CardMaker("smoke_quad")
        cm.setFrame(-0.5, 0.5, -0.5, 0.5)
        self._smoke_proto = NodePath(cm.generate())
        self._smoke_proto.setBillboardPointEye()

        self._ring_proto = make_ring_disc_node("shock_ring", 0.82, 1.0, slices=40, color=(1.0, 1.0, 1.0, 1.0))
        self._ring_proto.setLightOff(1)
        self._ring_proto.setFogOff(1)
        self._ring_proto.setDepthWrite(False)
        self._ring_proto.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))

        self._fire_proto = make_sphere_node("city_fire", 1.0, 12, 14, color=(1.0, 0.6, 0.15, 0.9))
        apply_plasma_orb_shader(self._fire_proto, (1.0, 0.92, 0.42, 0.92), (1.0, 0.26, 0.04, 0.86), intensity=1.65, turbulence=2.0, additive=True)

        # Single pooled blast light for explosion flashes
        self.blast_light = PointLight("blast_flash")
        self.blast_light.setColor(Vec4(0, 0, 0, 1))
        self.blast_light.setAttenuation(Vec3(1.0, 0.02, 0.006))
        self.blast_light_np = render_root.attachNewNode(self.blast_light)
        render_root.setLight(self.blast_light_np)
        self.blast_flash = 0.0
        self.blast_color = Vec3(1.0, 0.6, 0.25)

        self.build()

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        if self.root is not None:
            self.root.removeNode()
        for fx in self.fx:
            fx.np.removeNode()
        self.fx.clear()
        self.bodies.clear()
        self.buildings.clear()
        self.vehicles.clear()
        self.lamps.clear()
        self.events.clear()
        self.destroyed_chunks = 0
        self.rng = random.Random(77)
        self.root = self.render.attachNewNode("shibuya_destructible_city")

        specs = [
            (-1, 28.0, 16.5, 6.2, 6.0, 14.5),
            (1, 36.0, 16.8, 6.0, 6.2, 16.5),
            (-1, 46.0, 17.5, 7.0, 6.2, 18.5),
            (1, 54.0, 17.2, 7.0, 6.0, 13.0),
            (-1, 64.0, 16.2, 6.2, 7.0, 12.5),
            (1, 70.0, 16.8, 6.2, 6.2, 19.5),
            (-1, 80.0, 18.0, 7.0, 7.0, 20.5),
            (1, 100.0, 17.2, 6.4, 7.0, 15.5),
        ]
        for i, (side, wy, off, w, d, h) in enumerate(specs):
            wx = DeformableHighlandTerrain.road_center_x(wy) + side * off
            self._build_building(f"tower_{i}", wx, wy, w, d, h, side)

        for side, wy, col in (
            (1, 18.0, (0.96, 0.78, 0.20, 1.0)),
            (-1, 24.0, (0.88, 0.90, 0.92, 1.0)),
            (1, 41.0, (0.70, 0.10, 0.12, 1.0)),
            (-1, 50.0, (0.12, 0.13, 0.16, 1.0)),
            (1, 63.0, (0.96, 0.78, 0.20, 1.0)),
            (-1, 74.0, (0.20, 0.34, 0.70, 1.0)),
            (1, 90.0, (0.88, 0.90, 0.92, 1.0)),
        ):
            self._build_vehicle(wy, side, col)

        for side, wy in ((-1, 20.0), (1, 31.0), (-1, 42.0), (1, 47.0), (-1, 58.0), (1, 66.0), (-1, 72.0), (1, 86.0)):
            self._build_lamp(wy, side)

        self.total_chunks = sum(len(b.chunks) for b in self.buildings)

    def _build_building(self, name: str, wx: float, wy: float, w: float, d: float, h: float, side: int) -> None:
        corners = [(wx + sx * w * 0.5, wy + sy * d * 0.5) for sx in (-1, 1) for sy in (-1, 1)]
        base_z = min(self.terrain.get_height_at(cx, cy) for cx, cy in corners) - 0.7
        floors = max(3, int(round(h / 3.3)))
        fh = h / floors
        root = self.root.attachNewNode(name)
        bld = DestructibleBuilding(name=name, x=wx, y=wy, base_z=base_z, w=w, d=d, h=h, floors=floors, root=root)
        base_tone = self.rng.uniform(0.26, 0.40)
        tint = self.rng.choice([(0.95, 0.98, 1.08), (1.04, 0.98, 0.96), (0.98, 1.0, 1.04)])
        concrete = (base_tone * tint[0], base_tone * tint[1], base_tone * tint[2], 1.0)
        cw, cd = w * 0.5, d * 0.5
        for f in range(floors):
            for col in range(4):
                i, j = col % 2, col // 2
                lx = -w * 0.25 + i * cw
                ly = -d * 0.25 + j * cd
                pivot = root.attachNewNode(f"chunk_{f}_{col}")
                pivot.setPos(wx + lx, wy + ly, base_z + f * fh + fh * 0.5)
                shade = 0.92 + 0.08 * ((f + col) % 2)
                c = (concrete[0] * shade, concrete[1] * shade, concrete[2] * shade, 1.0)
                box = make_box_node("slab", cw * 0.985, cd * 0.985, fh * 0.985, color=c)
                box.setTexture(self.assets.textures["terrain_detail"])
                box.setMaterial(self.assets.materials["stone"])
                box.setZ(-fh * 0.5)
                box.reparentTo(pivot)
                faces = ["-x" if i == 0 else "+x", "-y" if j == 0 else "+y"]
                win = _make_window_panel(cw * 0.985, cd * 0.985, fh, faces, self.rng) if f > 0 else None
                if win is not None:
                    win.reparentTo(pivot)
                bld.chunks[(f, col)] = BuildingChunk(np=pivot, window_np=win, floor=f, col=col, size=Vec3(cw, cd, fh))

        # Rooftop neon billboard on the road-facing side + water tank
        top = bld.chunks[(floors - 1, 0 if side > 0 else 1)].np
        sign_col = self.rng.choice([(0.25, 0.92, 1.0, 1.0), (1.0, 0.30, 0.68, 1.0), (1.0, 0.82, 0.28, 1.0), (0.66, 0.36, 1.0, 1.0)])
        frame = make_box_node("sign_frame", cw * 0.95, 0.28, 1.7, color=(0.06, 0.06, 0.09, 1.0))
        frame.setPos(0.0, -cd * 0.2, fh * 0.5)
        frame.reparentTo(top)
        sign = make_box_node("neon_sign", cw * 0.86, 0.32, 1.35, color=sign_col)
        sign.setLightOff(1)
        sign.setPos(0.0, -cd * 0.2 - 0.04, fh * 0.5 + 0.17)
        sign.reparentTo(top)
        tank_host = bld.chunks[(floors - 1, 3 if side > 0 else 2)].np
        tank = make_cylinder_node("water_tank", 0.9, 0.9, 1.6, slices=12, color=(0.42, 0.40, 0.38, 1.0))
        tank.setMaterial(self.assets.materials["stone"])
        tank.setPos(0.0, 0.0, fh * 0.5)
        tank.reparentTo(tank_host)
        self.buildings.append(bld)

    def _road_heading(self, wy: float) -> float:
        slope = 5.6 * 0.044 * math.cos(wy * 0.044 - 0.25)
        return -math.degrees(math.atan(slope))

    def _build_vehicle(self, wy: float, side: int, color: RGBA) -> None:
        wx = DeformableHighlandTerrain.road_center_x(wy) + side * 3.15
        gz = self.terrain.get_height_at(wx, wy)
        car = self.root.attachNewNode("car")
        car.setPos(wx, wy, gz + 0.62)
        car.setH(self._road_heading(wy) + (180.0 if side < 0 else 0.0))
        body = make_box_node("car_body", 1.9, 4.3, 0.78, color=color)
        body.setMaterial(self.assets.materials["gold"])
        body.setZ(-0.32)
        body.reparentTo(car)
        cabin = make_box_node("car_cabin", 1.62, 2.2, 0.62, color=(0.16, 0.22, 0.30, 1.0))
        cabin.setMaterial(self.assets.materials["gold"])
        cabin.setPos(0.0, -0.25, 0.42)
        cabin.reparentTo(car)
        for wxo in (-0.92, 0.92):
            for wyo in (-1.35, 1.35):
                wheel = make_cylinder_node("wheel", 0.38, 0.38, 0.32, slices=12, color=(0.05, 0.05, 0.06, 1.0))
                wheel.setR(90.0)
                wheel.setPos(wxo - 0.16 * (1 if wxo > 0 else -1), wyo, -0.24)
                wheel.reparentTo(car)
        for hx in (-0.62, 0.62):
            hl = make_box_node("headlight", 0.36, 0.08, 0.18, color=(1.0, 0.96, 0.82, 1.0))
            hl.setLightOff(1)
            hl.setPos(hx, 2.16, 0.02)
            hl.reparentTo(car)
            tl = make_box_node("taillight", 0.36, 0.08, 0.16, color=(1.0, 0.10, 0.14, 1.0))
            tl.setLightOff(1)
            tl.setPos(hx, -2.16, 0.02)
            tl.reparentTo(car)
        self.vehicles.append(StreetVehicle(np=car, x=wx, y=wy, hp=60.0, color=color))

    def _build_lamp(self, wy: float, side: int) -> None:
        wx = DeformableHighlandTerrain.road_center_x(wy) + side * 5.7
        gz = self.terrain.get_height_at(wx, wy)
        lamp = self.root.attachNewNode("street_lamp")
        lamp.setPos(wx, wy, gz)
        pole = make_cylinder_node("lamp_pole", 0.11, 0.08, 6.0, slices=10, color=(0.20, 0.22, 0.26, 1.0))
        pole.setMaterial(self.assets.materials["stone"])
        pole.reparentTo(lamp)
        arm = make_box_node("lamp_arm", 1.7, 0.12, 0.12, color=(0.20, 0.22, 0.26, 1.0))
        arm.setPos(-side * 0.8, 0.0, 5.9)
        arm.reparentTo(lamp)
        head = make_sphere_node("lamp_head", 0.30, 10, 12, color=(1.0, 0.92, 0.70, 1.0))
        head.setLightOff(1)
        head.setPos(-side * 1.55, 0.0, 5.75)
        head.reparentTo(lamp)
        self.lamps.append(StreetLamp(np=lamp, x=wx, y=wy))

    # ---------------------------------------------------------------- helpers
    def destruction_ratio(self) -> float:
        if self.total_chunks == 0:
            return 0.0
        return min(1.0, self.destroyed_chunks / self.total_chunks)

    def _add_body(self, np_: NodePath, vel: Vec3, half_h: float, mass: float = 1.0, owner=None, spin: float = 260.0) -> RigidBody3D:
        np_.wrtReparentTo(self.root)
        body = RigidBody3D(
            np=np_,
            vel=vel,
            ang_vel=Vec3(self.rng.uniform(-spin, spin), self.rng.uniform(-spin, spin), self.rng.uniform(-spin, spin)),
            half_h=half_h,
            mass=mass,
            owner=owner,
        )
        self.bodies.append(body)
        return body

    def _destroy_body(self, body: RigidBody3D) -> None:
        if isinstance(body.owner, BuildingChunk):
            body.owner.erased = True
            body.owner.attached = False
        elif isinstance(body.owner, StreetVehicle):
            body.owner.state = "gone"
        elif isinstance(body.owner, StreetLamp):
            body.owner.toppled = True
        if not body.np.isEmpty():
            body.np.removeNode()
        if body in self.bodies:
            self.bodies.remove(body)

    def _detach_chunk(self, bld: DestructibleBuilding, chunk: BuildingChunk, vel: Vec3, spin: float = 160.0) -> None:
        if not chunk.attached or chunk.erased or chunk.np.isEmpty():
            chunk.attached = False
            return
        chunk.attached = False
        self.destroyed_chunks += 1
        if chunk.window_np is not None:
            chunk.window_np.setColorScale(0.35, 0.30, 0.28, 1.0)
        self._add_body(chunk.np, vel, half_h=chunk.size.z * 0.42, mass=2.5, owner=chunk, spin=spin)
        p = chunk.np.getPos(self.render)
        self.emit_smoke(p, (0.30, 0.28, 0.30, 0.40), count=2, size=3.2, rise=2.5)

    def _propagate_support(self, bld: DestructibleBuilding) -> None:
        """Chunks lose support when the chunk below them is gone; collapse cascades upward."""
        changed = True
        while changed:
            changed = False
            for f in range(1, bld.floors):
                for col in range(4):
                    c = bld.chunks.get((f, col))
                    below = bld.chunks.get((f - 1, col))
                    if c is not None and c.attached and below is not None and not below.attached:
                        self._detach_chunk(bld, c, Vec3(self.rng.uniform(-1.5, 1.5), self.rng.uniform(-1.5, 1.5), -1.0), spin=70.0)
                        changed = True
        if not bld.collapsed and bld.attached_ratio() < 0.45:
            bld.collapsed = True
            for c in bld.chunks.values():
                if c.attached:
                    self._detach_chunk(bld, c, Vec3(self.rng.uniform(-2.5, 2.5), self.rng.uniform(-2.5, 2.5), self.rng.uniform(-2.0, 1.0)), spin=90.0)
            self.emit_smoke(Vec3(bld.x, bld.y, bld.base_z + 2.0), (0.32, 0.30, 0.32, 0.55), count=14, size=7.0, rise=4.0, spread=5.0)
            self.events.append(("collapse", bld.x, bld.y, bld.base_z + bld.h * 0.5, bld.name))

    def emit_smoke(self, pos: Vec3, color: RGBA, count: int = 6, size: float = 3.0, rise: float = 3.0, spread: float = 1.5, life: float = 2.8) -> None:
        live_smoke = sum(1 for f in self.fx if f.kind == "smoke")
        for _ in range(count):
            if live_smoke >= 170:
                break
            live_smoke += 1
            card = self._smoke_proto.copyTo(self.smoke_root)
            card.setPos(pos + Vec3(self.rng.uniform(-spread, spread), self.rng.uniform(-spread, spread), self.rng.uniform(0, spread)))
            l = life * self.rng.uniform(0.75, 1.25)
            self.fx.append(
                TimedFx(
                    np=card, life=l, max_life=l, kind="smoke",
                    scale0=size * 0.45, scale1=size * self.rng.uniform(1.4, 2.1), color=color,
                    vel=Vec3(self.rng.uniform(-0.7, 0.7), self.rng.uniform(-0.7, 0.7), rise * self.rng.uniform(0.7, 1.3)),
                )
            )

    def spawn_shockwave(self, pos: Vec3, radius: float, color: RGBA, life: float = 0.5) -> None:
        ring = self._ring_proto.copyTo(self.fx_root)
        ring.setPos(pos + Vec3(0, 0, 0.35))
        self.fx.append(TimedFx(np=ring, life=life, max_life=life, kind="ring", scale0=0.6, scale1=radius * 1.25, color=color))

    def spawn_fire(self, parent: NodePath, offset: Vec3, size: float, life: float) -> NodePath:
        fire = self._fire_proto.copyTo(parent)
        fire.setPos(offset)
        fire.setScale(size)
        self.fx.append(TimedFx(np=fire, life=life, max_life=life, kind="fire", scale0=size, scale1=size * 0.5))
        return fire

    def flash(self, pos: Vec3, color: Tuple[float, float, float], strength: float = 1.0) -> None:
        self.blast_light_np.setPos(pos + Vec3(0, 0, 3.0))
        self.blast_color = Vec3(*color)
        self.blast_flash = max(self.blast_flash, min(2.5, strength))

    # ----------------------------------------------------------- interactions
    def apply_blast(
        self,
        wx: float,
        wy: float,
        wz: Optional[float],
        radius: float,
        power: float = 1.0,
        mode: str = "blast",
        color: RGBA = (1.0, 0.55, 0.20, 1.0),
        fx: bool = True,
    ) -> int:
        """Blast / freeze / burn / shock the city around a point. Returns number of chunks torn loose."""
        if wz is None:
            wz = self.terrain.get_height_at(wx, wy)
        center = Vec3(wx, wy, wz)
        torn = 0

        if fx and mode in ("blast", "burn", "shock") and power >= 0.4:
            self.spawn_shockwave(center, radius, color)
            self.flash(center, (color[0], color[1], color[2]), strength=power)

        for bld in self.buildings:
            if math.hypot(bld.x - wx, bld.y - wy) > radius + max(bld.w, bld.d):
                continue
            touched = False
            for chunk in bld.chunks.values():
                if not chunk.attached or chunk.erased or chunk.np.isEmpty():
                    continue
                cp = chunk.np.getPos(self.render)
                horiz = math.hypot(cp.x - wx, cp.y - wy)
                vert = max(0.0, abs(cp.z - wz) - 2.0) * 0.6
                dist = math.hypot(horiz, vert)
                if dist > radius:
                    continue
                falloff = 1.0 - dist / radius
                if mode == "freeze":
                    chunk.np.setColorScale(0.72, 0.92, 1.25, 1.0)
                    continue
                if mode == "shock":
                    if chunk.window_np is not None and self.rng.random() < 0.5:
                        chunk.window_np.setColorScale(0.6, 1.4, 2.0, 1.0)
                    if self.rng.random() > falloff * power * 0.35:
                        continue
                if mode == "burn":
                    chunk.np.setColorScale(0.52, 0.44, 0.40, 1.0)
                    if len(bld.fire_nodes) < 4 and self.rng.random() < 0.45:
                        bld.fire_nodes.append(self.spawn_fire(chunk.np, Vec3(0, 0, chunk.size.z * 0.3), 1.6, 9.0))
                        bld.burn_timer = max(bld.burn_timer, 9.0)
                if self.rng.random() > min(1.0, (falloff ** 0.55) * power):
                    continue
                d = cp - center
                d.z = 0.0
                if d.length() < 0.01:
                    d = Vec3(self.rng.uniform(-1, 1), self.rng.uniform(-1, 1), 0)
                d.normalize()
                speed = (9.0 + 12.0 * falloff) * power
                vel = d * speed + Vec3(0, 0, (4.0 + 9.0 * falloff) * power)
                self._detach_chunk(bld, chunk, vel)
                touched = True
                torn += 1
            if touched:
                self._propagate_support(bld)

        for car in self.vehicles:
            if car.state == "gone" or car.np.isEmpty():
                continue
            cp = car.np.getPos(self.render)
            dist = math.hypot(cp.x - wx, cp.y - wy)
            if dist > radius * 1.1:
                continue
            falloff = max(0.0, 1.0 - dist / (radius * 1.1))
            if mode == "freeze":
                car.np.setColorScale(0.72, 0.92, 1.25, 1.0)
                continue
            car.hp -= 95.0 * power * (0.35 + falloff)
            if mode == "burn":
                car.burn_timer = max(car.burn_timer, 6.0)
            if car.state == "parked" and power * falloff > 0.18:
                d = cp - center
                d.z = 0.0
                if d.length() < 0.01:
                    d = Vec3(0, 1, 0)
                d.normalize()
                vel = d * (10.0 + 14.0 * falloff) * power + Vec3(0, 0, (7.0 + 12.0 * falloff) * power)
                car.state = "flying"
                self._add_body(car.np, vel, half_h=0.6, mass=4.0, owner=car, spin=320.0 * power)
            if car.hp <= 0.0 and not car.exploded and car.explode_timer < 0.0:
                car.explode_timer = self.rng.uniform(0.18, 0.75)

        for lamp in self.lamps:
            if lamp.toppled or lamp.np.isEmpty():
                continue
            dist = math.hypot(lamp.x - wx, lamp.y - wy)
            if dist > radius * 1.15 or mode == "freeze":
                continue
            lamp.toppled = True
            d = Vec3(lamp.x - wx, lamp.y - wy, 0.0)
            if d.length() < 0.01:
                d = Vec3(1, 0, 0)
            d.normalize()
            self._add_body(lamp.np, d * 9.0 * power + Vec3(0, 0, 5.0 * power), half_h=0.4, mass=1.0, owner=lamp, spin=200.0)

        # Kick loose rubble already on the ground
        for body in list(self.bodies):
            if body.np.isEmpty():
                self._destroy_body(body)
                continue
            p = body.np.getPos()
            dist = (p - center).length()
            if dist < radius and mode in ("blast", "burn"):
                falloff = 1.0 - dist / radius
                d = p - center
                if d.length() > 0.01:
                    d.normalize()
                body.vel += d * 10.0 * falloff * power + Vec3(0, 0, 6.0 * falloff * power)
                body.resting = False
        return torn

    def erase(self, wx: float, wy: float, radius: float) -> int:
        """Hollow Purple: imaginary mass deletes matter outright (no rubble left behind)."""
        erased = 0
        for bld in self.buildings:
            if math.hypot(bld.x - wx, bld.y - wy) > radius + max(bld.w, bld.d):
                continue
            hit = False
            for chunk in bld.chunks.values():
                if chunk.erased or chunk.np.isEmpty():
                    chunk.erased = True
                    continue
                cp = chunk.np.getPos(self.render)
                if math.hypot(cp.x - wx, cp.y - wy) <= radius:
                    if chunk.attached:
                        chunk.attached = False
                        self.destroyed_chunks += 1
                    chunk.erased = True
                    self.particles.emit_burst(cp, (0.78, 0.30, 1.0, 0.9), count=3, speed=6.0, start_scale=1.4, end_scale=0.2, life_range=(0.25, 0.55), upward_bias=1.0)
                    self.bodies = [b for b in self.bodies if b.owner is not chunk]
                    chunk.np.removeNode()
                    erased += 1
                    hit = True
            if hit:
                self._propagate_support(bld)
        for car in self.vehicles:
            if car.state != "gone" and not car.np.isEmpty() and math.hypot(car.np.getX(self.render) - wx, car.np.getY(self.render) - wy) <= radius:
                self.bodies = [b for b in self.bodies if b.owner is not car]
                car.np.removeNode()
                car.state = "gone"
                erased += 1
        for lamp in self.lamps:
            if not lamp.np.isEmpty() and math.hypot(lamp.np.getX(self.render) - wx, lamp.np.getY(self.render) - wy) <= radius:
                self.bodies = [b for b in self.bodies if b.owner is not lamp]
                lamp.np.removeNode()
                lamp.toppled = True
        for body in list(self.bodies):
            if body.np.isEmpty():
                self._destroy_body(body)
                continue
            p = body.np.getPos()
            if math.hypot(p.x - wx, p.y - wy) <= radius:
                self._destroy_body(body)
                erased += 1
        return erased

    def pull(self, center: Vec3, radius: float, strength: float, dt: float) -> None:
        """Lapse: Blue rips chunks off buildings and drags all debris into a crushing singularity."""
        for bld in self.buildings:
            if math.hypot(bld.x - center.x, bld.y - center.y) > radius + max(bld.w, bld.d):
                continue
            touched = False
            for chunk in bld.chunks.values():
                if not chunk.attached or chunk.erased or chunk.np.isEmpty():
                    continue
                cp = chunk.np.getPos(self.render)
                dist = (cp - center).length()
                if dist < radius * 0.75 and self.rng.random() < dt * 2.2 * strength:
                    d = center - cp
                    d.normalize()
                    self._detach_chunk(bld, chunk, d * 6.0 + Vec3(0, 0, 3.0), spin=220.0)
                    touched = True
            if touched:
                self._propagate_support(bld)
        for car in self.vehicles:
            if car.state == "parked" and not car.np.isEmpty() and (car.np.getPos(self.render) - center).length() < radius * 0.85:
                car.state = "flying"
                self._add_body(car.np, Vec3(0, 0, 4.0), half_h=0.6, mass=4.0, owner=car, spin=200.0)
        for body in list(self.bodies):
            if body.np.isEmpty():
                self._destroy_body(body)
                continue
            p = body.np.getPos()
            d = center - p
            dist = d.length()
            if dist > radius:
                continue
            if dist < 1.6:
                self.particles.emit_burst(p, (0.35, 0.75, 1.0, 0.9), count=2, speed=4.0, start_scale=1.0, end_scale=0.2, life_range=(0.2, 0.4), upward_bias=0.5)
                self._destroy_body(body)
                continue
            d.normalize()
            tangent = Vec3(-d.y, d.x, 0.0)
            body.vel += (d * 38.0 + tangent * 14.0) * strength * dt
            body.vel *= 1.0 - min(0.5, dt * 1.2)
            body.vel.z += GRAVITY * dt * 0.95
            body.resting = False

    def slash(self, x0: float, y0: float, x1: float, y1: float, width: float, cut_z: Optional[float] = None) -> int:
        """Sukuna Cleave/Dismantle: clean cuts — everything above the cut slides off along the slash."""
        seg = Vec3(x1 - x0, y1 - y0, 0.0)
        seg_len = max(0.01, seg.length())
        dir_v = seg / seg_len
        cut = 0
        for bld in self.buildings:
            t = max(0.0, min(1.0, ((bld.x - x0) * dir_v.x + (bld.y - y0) * dir_v.y) / seg_len))
            px, py = x0 + dir_v.x * seg_len * t, y0 + dir_v.y * seg_len * t
            if math.hypot(bld.x - px, bld.y - py) > width + max(bld.w, bld.d) * 0.5:
                continue
            cut_floor = self.rng.randint(1, max(1, bld.floors - 1)) if cut_z is None else max(1, int((cut_z - bld.base_z) / (bld.h / bld.floors)))
            for (f, col), chunk in bld.chunks.items():
                if chunk.attached and not chunk.erased and not chunk.np.isEmpty() and f >= cut_floor:
                    side = Vec3(-dir_v.y, dir_v.x, 0.0) * self.rng.uniform(-2.0, 2.0)
                    self._detach_chunk(bld, chunk, dir_v * self.rng.uniform(7.0, 13.0) + side + Vec3(0, 0, 1.5), spin=40.0)
                    cut += 1
            self._propagate_support(bld)
        for car in self.vehicles:
            if car.state == "parked" and not car.np.isEmpty():
                cp = car.np.getPos(self.render)
                t = max(0.0, min(1.0, ((cp.x - x0) * dir_v.x + (cp.y - y0) * dir_v.y) / seg_len))
                if math.hypot(cp.x - (x0 + dir_v.x * seg_len * t), cp.y - (y0 + dir_v.y * seg_len * t)) <= width:
                    car.hp = 0.0
                    car.explode_timer = self.rng.uniform(0.2, 0.6)
        return cut

    # ------------------------------------------------------------------ update
    def update(self, dt: float, time_sec: float, monsters_xy: Optional[List[Tuple[float, float]]] = None) -> List[Tuple]:
        """Advance rigid-body rubble, burning cars, smoke and FX. Returns gameplay events."""
        events = self.events
        self.events = []

        if self.blast_flash > 0.0:
            self.blast_flash = max(0.0, self.blast_flash - dt * 5.5)
            k = self.blast_flash * 6.0
            self.blast_light.setColor(Vec4(self.blast_color.x * k, self.blast_color.y * k, self.blast_color.z * k, 1.0))

        # Rigid bodies: gravity, terrain collision, bounce, friction, rest
        for body in list(self.bodies):
            if body.np.isEmpty():
                self._destroy_body(body)
                continue
            if body.resting:
                continue
            body.vel.z -= GRAVITY * dt
            pos = body.np.getPos() + body.vel * dt
            ground = self.terrain.get_height_at(pos.x, pos.y) + body.half_h
            if pos.z < ground:
                impact_speed = -body.vel.z
                pos.z = ground
                if impact_speed > 5.5:
                    body.vel.z = impact_speed * 0.28
                    if body.mass >= 2.0 and not body.landed_hard:
                        body.landed_hard = True
                        self.emit_smoke(pos, (0.33, 0.31, 0.32, 0.42), count=2, size=3.0, rise=1.8)
                        events.append(("crush", pos.x, pos.y, pos.z, 2.6 + body.mass * 0.4, 14.0 * body.mass))
                else:
                    body.vel.z = 0.0
                body.vel.x *= 0.62
                body.vel.y *= 0.62
                body.ang_vel *= 0.55
                if body.vel.length() < 0.9:
                    body.resting = True
                    body.vel = Vec3(0, 0, 0)
            body.np.setPos(pos)
            body.np.setHpr(body.np.getHpr() + body.ang_vel * dt)

        # Cap persistent rubble (oldest resting pieces sink away)
        resting = [b for b in self.bodies if b.resting and isinstance(b.owner, BuildingChunk)]
        if len(resting) > self.MAX_RUBBLE:
            for b in resting[: len(resting) - self.MAX_RUBBLE]:
                self._destroy_body(b)

        # Burning / exploding vehicles (chain reactions!)
        for car in self.vehicles:
            if car.state == "gone" or car.np.isEmpty():
                continue
            if car.explode_timer >= 0.0:
                car.explode_timer -= dt
                if car.explode_timer < 0.0 and not car.exploded:
                    car.exploded = True
                    p = car.np.getPos(self.render)
                    car.np.setColorScale(0.16, 0.14, 0.14, 1.0)
                    car.burn_timer = 7.0
                    self.particles.emit_burst(p, (1.0, 0.55, 0.15, 0.95), count=22, speed=14.0, start_scale=2.4, end_scale=0.4, life_range=(0.3, 0.8), upward_bias=6.0)
                    self.emit_smoke(p, (0.16, 0.14, 0.14, 0.75), count=8, size=4.0, rise=4.5, spread=1.0)
                    self.flash(p, (1.0, 0.55, 0.2), strength=1.6)
                    self.spawn_shockwave(p, 9.0, (1.0, 0.6, 0.2, 1.0))
                    events.append(("explosion", p.x, p.y, p.z, 9.5, 70.0))
                    body = next((b for b in self.bodies if b.owner is car), None)
                    kick = Vec3(self.rng.uniform(-3, 3), self.rng.uniform(-3, 3), 11.0)
                    if body is None:
                        car.state = "wreck"
                        self._add_body(car.np, kick, half_h=0.6, mass=4.0, owner=car, spin=180.0)
                    else:
                        body.vel += kick
                        body.resting = False
                    self.apply_blast(p.x, p.y, p.z, 8.5, power=0.9, mode="blast", color=(1.0, 0.55, 0.2, 1.0))
            if car.burn_timer > 0.0 and not car.np.isEmpty():
                car.burn_timer -= dt
                if car.fire_np is None or car.fire_np.isEmpty():
                    car.fire_np = self.spawn_fire(car.np, Vec3(0, 0, 0.6), 1.3, car.burn_timer)
                if self.rng.random() < dt * 4.0:
                    self.emit_smoke(car.np.getPos(self.render) + Vec3(0, 0, 1.2), (0.12, 0.11, 0.11, 0.6), count=1, size=3.0, rise=4.0, spread=0.4, life=3.4)

        # Burning buildings keep belching smoke
        for bld in self.buildings:
            if bld.burn_timer > 0.0:
                bld.burn_timer -= dt
                if self.rng.random() < dt * 5.0:
                    live = [c for c in bld.chunks.values() if c.attached and not c.erased and not c.np.isEmpty()]
                    if live:
                        c = self.rng.choice(live)
                        self.emit_smoke(c.np.getPos(self.render) + Vec3(0, 0, 1.0), (0.14, 0.13, 0.13, 0.6), count=1, size=4.0, rise=4.5, life=3.6)

        # Timed FX: smoke puffs, shockwave rings, fires
        for fx in list(self.fx):
            fx.life -= dt
            if fx.life <= 0.0 or fx.np.isEmpty():
                if not fx.np.isEmpty():
                    fx.np.removeNode()
                self.fx.remove(fx)
                continue
            t = 1.0 - fx.life / fx.max_life
            if fx.kind == "smoke":
                fx.np.setPos(fx.np.getPos() + fx.vel * dt)
                fx.vel *= 1.0 - min(0.6, dt * 0.6)
                s = fx.scale0 + (fx.scale1 - fx.scale0) * (t ** 0.6)
                fx.np.setScale(s)
                alpha = fx.color[3] * min(1.0, t * 6.0) * (1.0 - t) ** 1.3
                fx.np.setColorScale(fx.color[0], fx.color[1], fx.color[2], alpha)
            elif fx.kind == "ring":
                s = fx.scale0 + (fx.scale1 - fx.scale0) * (1.0 - (1.0 - t) ** 3)
                fx.np.setScale(s)
                fx.np.setColorScale(fx.color[0], fx.color[1], fx.color[2], (1.0 - t) * 0.95)
            elif fx.kind == "fire":
                flick = 0.85 + 0.25 * math.sin(time_sec * 15.0 + id(fx) % 7)
                s = (fx.scale0 + (fx.scale1 - fx.scale0) * t) * flick
                fx.np.setScale(s, s, s * 1.35)
                fx.np.setShaderInput("u_time", float(time_sec + (id(fx) % 13)))
        return events
