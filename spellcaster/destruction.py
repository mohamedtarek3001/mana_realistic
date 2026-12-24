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

from spellcaster.gltf_loader import TriangleSoup, ValleyAssetKit, soup_to_nodepath
from spellcaster.hd_shaders import HDAssetLibrary, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
)
from spellcaster.slice_3d import (
    CoolingCutCap,
    build_piece_node_with_glow_cap,
    recenter_piece,
    shatter_soups,
    split_soups_by_plane,
    update_cooling_caps,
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
    hang_timer: float = 0.0
    pending_vel: Optional[Vec3] = None


@dataclass(eq=False)
class SlicableProp3D:
    """Real 3D mesh (tree, monument, crate, barrel, rock) that can be sliced along any 3D plane!"""

    name: str
    np: NodePath
    soups: List[TriangleSoup]
    x: float
    y: float
    z: float
    radius: float
    fixed: bool = True
    gen: int = 0
    alive: bool = True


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
        self.slicables: List[SlicableProp3D] = []
        self.cooling_caps: List[CoolingCutCap] = []
        self.bodies: List[RigidBody3D] = []
        self.fx: List[TimedFx] = []
        self.events: List[Tuple] = []
        self.destroyed_chunks = 0
        self.total_chunks = 0
        self.gravity_scale: float = 1.0
        self.kit = ValleyAssetKit.get()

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
        self.slicables.clear()
        self.cooling_caps.clear()
        self.events.clear()
        self.destroyed_chunks = 0
        self.rng = random.Random(77)
        self.root = self.render.attachNewNode("valley_destructible_hamlet")

        specs = [
            (-1, 30.0, 21.5, 7.2, 6.0, 7.8),
            (1, 38.0, 22.0, 7.0, 6.2, 8.2),
            (-1, 50.0, 23.0, 6.6, 6.2, 10.5),
            (1, 56.0, 22.5, 7.2, 6.0, 8.0),
            (-1, 70.0, 22.0, 6.4, 6.6, 10.5),
            (1, 78.0, 23.0, 6.4, 6.2, 12.5),
            (-1, 88.0, 23.5, 7.0, 6.8, 11.5),
            (1, 100.0, 22.5, 6.4, 6.6, 11.0),
        ]
        for i, (side, wy, off, w, d, h) in enumerate(specs):
            wx = DeformableHighlandTerrain.road_center_x(wy) + side * off
            self._build_building(f"cottage_{i}", wx, wy, w, d, h, side)

        for side, wy, col in (
            (1, 18.0, (0.62, 0.42, 0.24, 1.0)),
            (-1, 26.0, (0.56, 0.38, 0.22, 1.0)),
            (1, 41.0, (0.68, 0.36, 0.20, 1.0)),
            (-1, 50.0, (0.52, 0.36, 0.22, 1.0)),
            (1, 66.0, (0.64, 0.44, 0.26, 1.0)),
            (-1, 76.0, (0.58, 0.40, 0.24, 1.0)),
            (1, 90.0, (0.62, 0.42, 0.24, 1.0)),
        ):
            self._build_vehicle(wy, side, col)

        for side, wy in ((-1, 20.0), (1, 31.0), (-1, 42.0), (1, 47.0), (-1, 55.0), (1, 67.0), (-1, 73.0), (1, 86.0)):
            self._build_lamp(wy, side)

        self._populate_slicable_props_and_trees()
        self.total_chunks = sum(len(b.chunks) for b in self.buildings)

    def _populate_slicable_props_and_trees(self) -> None:
        """Place real 3D slicable Quaternius trees, monuments, crate pyramids, barrels & boulders."""
        if not self.kit.available:
            return
        placements = [
            ("nature", "CommonTree_1", -11.5, 19.0, 1.75),
            ("nature", "CommonTree_2", 12.2, 27.0, 1.70),
            ("nature", "TwistedTree_1", -13.0, 36.0, 1.65),
            ("nature", "CommonTree_1", 13.0, 46.0, 1.75),
            ("nature", "Pine_1", -12.0, 56.0, 1.85),
            ("nature", "TwistedTree_2", 12.0, 68.0, 1.70),
            ("kit", "Monument", 8.5, 36.0, 1.0),
            ("kit", "Barrel_Stack", -6.2, 22.0, 1.15),
            ("kit", "Crate_Old", 6.2, 24.0, 1.25),
            ("kit", "Crate_Old", 6.2, 25.4, 1.25),
            ("kit", "Haystack", -8.0, 30.0, 1.1),
            ("kit", "Fence_Wood", -6.8, 16.0, 1.1),
            ("kit", "Rock_A", 9.0, 16.0, 1.2),
            ("kit", "Rock_B", -9.5, 43.0, 1.2),
        ]
        for src_kind, name, off_x, wy, scale in placements:
            base_soups = self.kit.get_nature_soups(name) if src_kind == "nature" else self.kit.get_kit_soups(name)
            if not base_soups:
                continue
            wx = DeformableHighlandTerrain.road_center_x(wy) + off_x
            wz = self.terrain.get_height_at(wx, wy) - 0.06
            yaw = self.rng.uniform(0.0, 360.0)
            local_soups = [s.transformed(scale=(scale, scale, scale), yaw_deg=yaw) for s in base_soups]
            np_obj = soup_to_nodepath(f"slicable_{name}", local_soups)
            np_obj.setPos(wx, wy, wz)
            np_obj.reparentTo(self.root)
            ext = max((s.extent for s in local_soups), default=2.0)
            self.slicables.append(
                SlicableProp3D(
                    name=name,
                    np=np_obj,
                    soups=local_soups,
                    x=wx,
                    y=wy,
                    z=wz,
                    radius=ext * 0.55,
                    fixed=True,
                )
            )

    def _build_building(self, name: str, wx: float, wy: float, w: float, d: float, h: float, side: int) -> None:
        """Build a destructible Half-Timbered Storybook Cottage / Stone Inn with pitched gable roof & chimney."""
        corners = [(wx + sx * w * 0.5, wy + sy * d * 0.5) for sx in (-1, 1) for sy in (-1, 1)]
        base_z = min(self.terrain.get_height_at(cx, cy) for cx, cy in corners) - 0.5
        floors = max(2, int(round(h / 3.4)))
        fh = h / floors
        root = self.root.attachNewNode(name)
        bld = DestructibleBuilding(name=name, x=wx, y=wy, base_z=base_z, w=w, d=d, h=h, floors=floors, root=root)

        is_stone = (floors >= 3) and (side > 0)
        wall_col = (0.64, 0.62, 0.58, 1.0) if is_stone else self.rng.choice([
            (0.92, 0.86, 0.74, 1.0),
            (0.89, 0.82, 0.70, 1.0),
            (0.94, 0.89, 0.80, 1.0),
        ])
        timber_col = (0.28, 0.19, 0.13, 1.0)
        cw, cd = w * 0.5, d * 0.5
        for f in range(floors):
            for col in range(4):
                i, j = col % 2, col // 2
                lx = -w * 0.25 + i * cw
                ly = -d * 0.25 + j * cd
                pivot = root.attachNewNode(f"chunk_{f}_{col}")
                pivot.setPos(wx + lx, wy + ly, base_z + f * fh + fh * 0.5)
                c = wall_col if f > 0 else (0.58, 0.56, 0.52, 1.0)
                box = make_box_node("slab", cw * 0.985, cd * 0.985, fh * 0.985, color=c)
                box.setTexture(self.assets.textures["stone_masonry" if (is_stone or f == 0) else "terrain_detail"])
                box.setMaterial(self.assets.materials["stone"])
                box.setZ(-fh * 0.5)
                box.reparentTo(pivot)

                # Oak half-timber cornice beam along upper storeys
                if not is_stone and f > 0:
                    beam = make_box_node("timber_beam", cw * 1.01, cd * 1.01, 0.18, color=timber_col)
                    beam.setZ(fh * 0.42)
                    beam.reparentTo(pivot)

                faces = ["-x" if i == 0 else "+x", "-y" if j == 0 else "+y"]
                win = _make_window_panel(cw * 0.985, cd * 0.985, fh, faces, self.rng) if f > 0 else None
                if win is not None:
                    win.reparentTo(pivot)
                bld.chunks[(f, col)] = BuildingChunk(np=pivot, window_np=win, floor=f, col=col, size=Vec3(cw, cd, fh))

        # Pitched terracotta / slate gable roof + stone chimney attached to top floor chunks!
        roof_col = (0.35, 0.44, 0.60, 1.0) if is_stone else self.rng.choice([(0.72, 0.24, 0.16, 1.0), (0.76, 0.33, 0.18, 1.0)])
        for col in range(4):
            top_p = bld.chunks[(floors - 1, col)].np
            i_side = -1.0 if (col % 2 == 0) else 1.0
            slope = make_box_node("roof_slope", cw * 1.18, cd * 1.10, 0.28, color=roof_col)
            slope.setR(i_side * 32.0)
            slope.setPos(i_side * 0.12, 0.0, fh * 0.5 + 0.68)
            slope.reparentTo(top_p)

        chim_host = bld.chunks[(floors - 1, 0 if side > 0 else 1)].np
        chim = make_box_node("chimney", 0.85, 0.85, 2.4, color=(0.52, 0.48, 0.46, 1.0))
        chim.setTexture(self.assets.textures["stone_masonry"])
        chim.setPos(0.0, 0.0, fh * 0.5 + 0.6)
        chim.reparentTo(chim_host)
        self.buildings.append(bld)

    def _road_heading(self, wy: float) -> float:
        slope = 5.6 * 0.044 * math.cos(wy * 0.044 - 0.25)
        return -math.degrees(math.atan(slope))

    def _build_vehicle(self, wy: float, side: int, color: RGBA) -> None:
        """Build an explosive Alchemical Supply Wagon loaded with volatile mana kegs."""
        wx = DeformableHighlandTerrain.road_center_x(wy) + side * 3.35
        gz = self.terrain.get_height_at(wx, wy)
        car = self.root.attachNewNode("supply_wagon")
        car.setPos(wx, wy, gz + 0.58)
        car.setH(self._road_heading(wy) + (180.0 if side < 0 else 0.0))

        cart_proto = self.kit.get_kit_node("Cart_Broken")
        if cart_proto is not None:
            cp = cart_proto.copyTo(car)
            cp.setZ(-0.55)
        else:
            body = make_box_node("wagon_bed", 1.85, 3.8, 0.65, color=color)
            body.setTexture(self.assets.textures["wood_bark"])
            body.setZ(-0.22)
            body.reparentTo(car)
            for wxo in (-0.95, 0.95):
                for wyo in (-1.2, 1.2):
                    wheel = make_cylinder_node("wheel", 0.45, 0.45, 0.18, slices=12, color=(0.28, 0.18, 0.12, 1.0))
                    wheel.setR(90.0)
                    wheel.setPos(wxo, wyo, -0.22)
                    wheel.reparentTo(car)

        # Glowing volatile mana/powder cask in the wagon bed
        keg = make_cylinder_node("volatile_keg", 0.48, 0.48, 1.05, slices=12, color=(0.76, 0.32, 0.16, 1.0))
        keg.setPos(0.0, 0.0, 0.15)
        keg.reparentTo(car)
        rune = make_sphere_node("keg_rune", 0.22, 8, 10, color=(1.0, 0.58, 0.18, 1.0))
        rune.setLightOff(1)
        rune.setPos(0.0, 0.0, 1.25)
        rune.reparentTo(car)
        self.vehicles.append(StreetVehicle(np=car, x=wx, y=wy, hp=60.0, color=color))

    def _build_lamp(self, wy: float, side: int) -> None:
        wx = DeformableHighlandTerrain.road_center_x(wy) + side * 5.7
        gz = self.terrain.get_height_at(wx, wy)
        lamp = self.root.attachNewNode("village_lantern")
        lamp.setPos(wx, wy, gz)
        lamp_proto = self.kit.get_kit_node("Lamp_Gothic")
        if lamp_proto is not None:
            lp = lamp_proto.copyTo(lamp)
            lp.setScale(1.15)
        else:
            pole = make_cylinder_node("lamp_pole", 0.11, 0.08, 4.8, slices=10, color=(0.20, 0.22, 0.26, 1.0))
            pole.setMaterial(self.assets.materials["stone"])
            pole.reparentTo(lamp)
            head = make_sphere_node("lamp_head", 0.30, 10, 12, color=(1.0, 0.86, 0.48, 1.0))
            head.setLightOff(1)
            head.setPos(0.0, 0.0, 4.9)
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
        elif isinstance(body.owner, SlicableProp3D):
            body.owner.alive = False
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

    def slice_plane_3d(
        self,
        plane_pt: Tuple[float, float, float],
        plane_norm: Tuple[float, float, float],
        swipe_vel: Vec3,
        max_dist: float = 36.0,
        hot_rgb: Tuple[float, float, float] = (0.55, 1.45, 2.2),
    ) -> int:
        """
        Fruit-Ninja style exact 3D mesh plane clipping (port of game_web/src/chunks.ts cut()):
        Slices any SlicableProp3D (trees, monuments, crates, barrels, boulders) crossed by the plane,
        leaves the grounded bottom stump standing, gives both cut faces glowing cooling caps, and
        suspends the severed upper half briefly (`hang_timer`) before sliding it off!
        """
        slices_done = 0
        px, py, pz = plane_pt
        nx, ny, nz = plane_norm
        nl = max(1e-5, math.sqrt(nx * nx + ny * ny + nz * nz))
        nx, ny, nz = nx / nl, ny / nl, nz / nl

        for sp in list(self.slicables):
            if not sp.alive or sp.gen >= 3 or sp.np.isEmpty():
                continue
            if math.hypot(sp.x - px, sp.y - py) > max_dist + sp.radius:
                continue
            # Transform world plane into object's local frame (accounting for current NodePath pos)
            cur_pos = sp.np.getPos(self.root)
            local_pt = (px - cur_pos.x, py - cur_pos.y, pz - cur_pos.z)
            res = split_soups_by_plane(sp.soups, local_pt, (nx, ny, nz))
            if res is None:
                continue
            pa, ca, pb, cb = res
            sp.alive = False
            sp.np.removeNode()
            self.slicables.remove(sp)
            slices_done += 1

            parts_pos, cap_pos, cen_pos = recenter_piece(pa, ca)
            parts_neg, cap_neg, cen_neg = recenter_piece(pb, cb)

            # Determine which half is lower (stays grounded as a stump if sp.fixed)
            pos_world_z = cur_pos.z + float(cen_pos[2])
            neg_world_z = cur_pos.z + float(cen_neg[2])
            pos_is_lower = pos_world_z < neg_world_z

            for is_pos, p_list, cap_s, cen in (
                (True, parts_pos, cap_pos, cen_pos),
                (False, parts_neg, cap_neg, cen_neg),
            ):
                if not p_list:
                    continue
                np_half = build_piece_node_with_glow_cap(
                    f"{sp.name}_cut",
                    p_list,
                    cap_s,
                    hot_rgb=hot_rgb,
                    cooling_list=self.cooling_caps,
                )
                wx_h = cur_pos.x + float(cen[0])
                wy_h = cur_pos.y + float(cen[1])
                wz_h = cur_pos.z + float(cen[2])
                np_half.setPos(wx_h, wy_h, wz_h)
                np_half.reparentTo(self.root)
                ext = max((s.extent for s in p_list), default=1.2)
                keep_fixed = sp.fixed and ((is_pos and pos_is_lower) or ((not is_pos) and (not pos_is_lower)))
                new_sp = SlicableProp3D(
                    name=sp.name,
                    np=np_half,
                    soups=p_list,
                    x=wx_h,
                    y=wy_h,
                    z=wz_h,
                    radius=ext * 0.5,
                    fixed=keep_fixed,
                    gen=sp.gen + 1,
                )
                self.slicables.append(new_sp)
                if not keep_fixed:
                    sign = 1.0 if is_pos else -1.0
                    kick = swipe_vel + Vec3(nx * 2.5 * sign, ny * 2.5 * sign, 2.4)
                    rb = self._add_body(np_half, Vec3(kick.x * 0.08, kick.y * 0.08, 0.65), half_h=max(0.25, ext * 0.25), mass=1.8, owner=new_sp, spin=85.0)
                    rb.hang_timer = 0.22
                    rb.pending_vel = kick

            self.particles.emit_burst(
                Vec3(cur_pos.x, cur_pos.y, cur_pos.z + 1.8),
                (min(1.0, hot_rgb[0]), min(1.0, hot_rgb[1]), min(1.0, hot_rgb[2]), 0.95),
                count=16,
                speed=9.5,
                start_scale=0.65,
                end_scale=1.6,
            )
            if slices_done >= 4:
                break
        return slices_done

    def slash(self, x0: float, y0: float, x1: float, y1: float, width: float, cut_z: Optional[float] = None) -> int:
        """Sukuna / Arcane Cleave: slices buildings AND exact-clips 3D trees/props along the slash line."""
        seg = Vec3(x1 - x0, y1 - y0, 0.0)
        seg_len = max(0.01, seg.length())
        dir_v = seg / seg_len
        cut = 0

        # Also slice any real 3D SlicableProp3D near the slash plane!
        mid_x, mid_y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        mid_z = cut_z if cut_z is not None else (self.terrain.get_height_at(mid_x, mid_y) + 2.2)
        p_norm = (-dir_v.y * 0.35, dir_v.x * 0.35, 0.92)
        cut += self.slice_plane_3d(
            (mid_x, mid_y, mid_z),
            p_norm,
            dir_v * 8.5 + Vec3(-dir_v.y * 4.5, dir_v.x * 4.5, 1.8),
            max_dist=seg_len * 0.55 + width,
            hot_rgb=(0.55, 1.45, 2.2),
        )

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
        """Advance rigid-body rubble, cooling cut caps, burning wagons, smoke and FX. Returns gameplay events."""
        events = self.events
        self.events = []
        update_cooling_caps(self.cooling_caps, dt)
        eff_grav = GRAVITY * self.gravity_scale

        if self.blast_flash > 0.0:
            self.blast_flash = max(0.0, self.blast_flash - dt * 5.5)
            k = self.blast_flash * 6.0
            self.blast_light.setColor(Vec4(self.blast_color.x * k, self.blast_color.y * k, self.blast_color.z * k, 1.0))

        # Rigid bodies: dramatic Cleave hang-time, gravity, terrain collision, bounce, friction, rest
        for body in list(self.bodies):
            if body.np.isEmpty():
                self._destroy_body(body)
                continue
            if body.resting:
                continue
            if body.hang_timer > 0.0:
                body.hang_timer -= dt
                body.np.setPos(body.np.getPos() + body.vel * dt)
                if body.hang_timer <= 0.0 and body.pending_vel is not None:
                    body.vel = body.pending_vel
                    body.pending_vel = None
                continue
            body.vel.z -= eff_grav * dt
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
