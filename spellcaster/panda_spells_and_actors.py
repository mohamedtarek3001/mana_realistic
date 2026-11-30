"""3D articulated monsters, 3D camera-rigged Archmage hands/staff, and 16 GPU-lit 3D spell animations."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, List, Optional, Tuple

from panda3d.core import (
    CardMaker,
    ColorBlendAttrib,
    NodePath,
    PointLight,
    Shader,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from spellcaster.electricity_vfx import BoltPath3D, LiveElectricityArcSystem
from spellcaster.hd_shaders import (
    HDAssetLibrary,
    apply_energy_flow_shader,
    apply_plasma_orb_shader,
)
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    RGBA,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
)
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellSpec


@dataclass
class SoftGlowParticle:
    np: NodePath
    vel: Vec3
    life: float
    max_life: float
    start_scale: float
    end_scale: float
    color: RGBA


SOFT_PARTICLE_VERT = """#version 150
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

SOFT_PARTICLE_FRAG = """#version 150
in vec2 v_uv;
in vec4 v_col;
out vec4 fragColor;
void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;
    float falloff = pow(1.0 - r2, 2.6);
    float core = exp(-r2 * 8.5) * 0.45;
    vec3 col = v_col.rgb * falloff + vec3(1.0, 0.98, 0.95) * core;
    fragColor = vec4(col, falloff * v_col.a * 0.55);
}
"""


class SoftParticleEmitter3D:
    """High-performance additive billboarded GLSL soft-glow volumetric particle system."""

    def __init__(self, parent: NodePath, max_particles: int = 260) -> None:
        self.root = parent.attachNewNode("soft_particles_3d")
        self._shader = Shader.make(Shader.SL_GLSL, vertex=SOFT_PARTICLE_VERT, fragment=SOFT_PARTICLE_FRAG)
        self.root.setShader(self._shader, 10)
        self.root.setLightOff(10)
        self.root.setFogOff(10)
        self.root.setMaterialOff(10)
        self.root.setTextureOff(10)
        self.root.setDepthWrite(False)
        self.root.setBin("fixed", 38)
        self.root.setTransparency(TransparencyAttrib.MAlpha)
        self.root.setAttrib(
            ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne)
        )
        self.max_particles = max_particles
        self.rng = random.Random(515)
        self.particles: List[SoftGlowParticle] = []

        cm = CardMaker("soft_glow_quad")
        cm.setFrame(-0.5, 0.5, -0.5, 0.5)
        self._proto = NodePath(cm.generate())
        self._proto.setBillboardPointEye()

    def clear(self) -> None:
        for p in self.particles:
            p.np.removeNode()
        self.particles.clear()

    def emit_burst(
        self,
        pos: Vec3,
        color: RGBA,
        count: int = 16,
        speed: float = 9.0,
        start_scale: float = 1.2,
        end_scale: float = 3.2,
        life_range: Tuple[float, float] = (0.35, 0.85),
        upward_bias: float = 3.5,
    ) -> None:
        for _ in range(count):
            if len(self.particles) >= self.max_particles:
                oldest = self.particles.pop(0)
                oldest.np.removeNode()
            p_np = self._proto.copyTo(self.root)
            p_np.setPos(
                pos.x + self.rng.uniform(-0.45, 0.45),
                pos.y + self.rng.uniform(-0.45, 0.45),
                pos.z + self.rng.uniform(-0.35, 0.45),
            )
            p_np.setScale(start_scale)
            p_np.setColorScale(*color)

            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            elev = self.rng.uniform(-0.4, 0.9)
            spd = self.rng.uniform(speed * 0.25, speed)
            vel = Vec3(
                math.cos(ang) * math.cos(elev) * spd,
                math.sin(ang) * math.cos(elev) * spd,
                math.sin(elev) * spd + upward_bias,
            )
            lf = self.rng.uniform(*life_range)
            self.particles.append(
                SoftGlowParticle(
                    np=p_np,
                    vel=vel,
                    life=lf,
                    max_life=lf,
                    start_scale=start_scale,
                    end_scale=end_scale,
                    color=color,
                )
            )

    def update(self, dt: float) -> None:
        for p in list(self.particles):
            p.life -= dt
            if p.life <= 0.0:
                p.np.removeNode()
                self.particles.remove(p)
                continue
            frac = 1.0 - (p.life / max(1e-4, p.max_life))
            p.np.setPos(p.np.getPos() + p.vel * dt)
            sc = p.start_scale + (p.end_scale - p.start_scale) * frac
            p.np.setScale(sc)
            fade = math.sin((1.0 - frac) * math.pi * 0.5)
            p.np.setColorScale(p.color[0], p.color[1], p.color[2], p.color[3] * fade)


def bgr_to_rgba(bgr: Tuple[int, int, int], alpha: float = 1.0) -> RGBA:
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0, alpha)


class Monster3DActor:
    """Articulated 3D monster marching/flying down the 3D Highland Valley."""

    def __init__(
        self,
        parent: NodePath,
        kind: str,
        name: str,
        x: float,
        y: float,
        hp: float,
        speed_y: float,
        attack_damage: float,
        score_value: int,
        phase: float = 0.0,
    ) -> None:
        self.kind = kind
        self.name = name
        self.x = x
        self.y = y
        self.hp = hp
        self.max_hp = hp
        self.speed_y = speed_y
        self.attack_damage = attack_damage
        self.score_value = score_value
        self.phase = phase

        self.frozen_timer: float = 0.0
        self.shocked_timer: float = 0.0
        self.rooted_timer: float = 0.0
        self.poison_timer: float = 0.0
        self.hit_flash: float = 0.0
        self.attack_cooldown: float = 1.3
        self.strafe_offset: float = x

        self.root = parent.attachNewNode(f"monster_{kind}")
        self.body_pivot = self.root.attachNewNode("body_pivot")
        self.parts: dict = {}
        self._build_model()

        # Translucent 3D ice crystal cage (shown when frozen)
        self.ice_cage = make_cylinder_node("ice_cage", 1.75, 0.35, 4.2, slices=7, color=(0.55, 0.92, 1.0, 0.48))
        self.ice_cage.reparentTo(self.root)
        self.ice_cage.hide()

        # Thorny 3D crimson bramble snare (shown when rooted)
        self.thorn_ring = make_ring_disc_node("thorn_snare", 0.85, 1.65, slices=14, color=(0.75, 0.14, 0.25, 0.88))
        self.thorn_ring.setPos(0.0, 0.0, 0.35)
        self.thorn_ring.reparentTo(self.root)
        self.thorn_ring.hide()

        # Billboarded 3D overhead health bar
        hp_z = 5.4 if kind == "frost_wyvern" else (4.6 if kind in ("golem", "dark_knight", "necromancer") else 3.5)
        self.hp_billboard = self.root.attachNewNode("hp_billboard")
        self.hp_billboard.setPos(0.0, 0.0, hp_z)
        self.hp_billboard.setBillboardPointEye()
        self.hp_billboard.setLightOff(1)
        bg = make_box_node("hp_bg", 2.6, 0.10, 0.28, color=(0.12, 0.10, 0.14, 0.9))
        bg.reparentTo(self.hp_billboard)
        self.hp_fill = make_box_node("hp_fill", 2.5, 0.14, 0.22, color=(0.25, 0.92, 0.38, 1.0))
        self.hp_fill.setPos(0.0, -0.02, 0.03)
        self.hp_fill.reparentTo(self.hp_billboard)

    def _build_model(self) -> None:
        if self.kind == "imp":
            torso = make_sphere_node("imp_torso", 1.05, 12, 14, color=(0.88, 0.18, 0.16, 1.0))
            torso.setPos(0.0, 0.0, 1.9)
            torso.reparentTo(self.body_pivot)
            for side in (-1, 1):
                horn = make_cylinder_node("horn", 0.22, 0.0, 1.1, slices=8, color=(0.22, 0.10, 0.10, 1.0))
                horn.setPos(side * 0.48, -0.1, 2.65)
                horn.setR(side * -24.0)
                horn.reparentTo(self.body_pivot)

                eye = make_sphere_node("eye", 0.18, 6, 8, color=(1.0, 0.95, 0.25, 1.0))
                eye.setLightOff(1)
                eye.setPos(side * 0.36, -0.92, 2.05)
                eye.reparentTo(self.body_pivot)

                wing_hinge = self.body_pivot.attachNewNode(f"wing_{side}")
                wing_hinge.setPos(side * 0.75, 0.2, 2.1)
                wing = make_box_node("wing_blade", 1.85, 0.12, 0.95, color=(0.62, 0.10, 0.18, 1.0))
                wing.setPos(side * 0.9, 0.0, -0.2)
                wing.reparentTo(wing_hinge)
                self.parts[f"wing_{side}"] = wing_hinge

        elif self.kind == "specter":
            cloak = make_cylinder_node("cloak", 1.25, 0.42, 3.1, slices=12, color=(0.18, 0.24, 0.56, 0.92))
            cloak.setPos(0.0, 0.0, 0.3)
            cloak.reparentTo(self.body_pivot)
            hood = make_sphere_node("hood", 0.68, 10, 12, color=(0.10, 0.12, 0.28, 1.0))
            hood.setPos(0.0, -0.1, 2.85)
            hood.reparentTo(self.body_pivot)
            for side in (-1, 1):
                eye = make_sphere_node("eye", 0.14, 6, 8, color=(0.35, 0.95, 1.0, 1.0))
                eye.setLightOff(1)
                eye.setPos(side * 0.24, -0.65, 2.88)
                eye.reparentTo(self.body_pivot)
            orbit = self.body_pivot.attachNewNode("orb_ring")
            orbit.setPos(0.0, 0.0, 1.95)
            for k in range(3):
                ang = k * (2.0 * math.pi / 3.0)
                orb = make_sphere_node("plasma_orb", 0.26, 8, 10, color=(0.45, 0.95, 1.0, 1.0))
                orb.setLightOff(1)
                orb.setPos(math.cos(ang) * 1.65, math.sin(ang) * 1.65, 0.0)
                orb.reparentTo(orbit)
            self.parts["orbit"] = orbit

        elif self.kind == "golem":
            assets = HDAssetLibrary.get()
            chest = make_box_node("chest", 2.3, 1.5, 2.4, color=(0.56, 0.58, 0.64, 1.0))
            chest.setTexture(assets.textures["stone_masonry"])
            chest.setMaterial(assets.materials["stone"])
            chest.setPos(0.0, 0.0, 1.35)
            chest.reparentTo(self.body_pivot)
            head = make_box_node("head", 1.15, 1.05, 0.95, color=(0.50, 0.52, 0.58, 1.0))
            head.setTexture(assets.textures["stone_masonry"])
            head.setMaterial(assets.materials["stone"])
            head.setPos(0.0, -0.1, 3.75)
            head.reparentTo(self.body_pivot)
            visor = make_box_node("visor", 0.85, 0.16, 0.22, color=(1.0, 0.55, 0.14, 1.0))
            visor.setLightOff(1)
            visor.setPos(0.0, -0.62, 4.12)
            visor.reparentTo(self.body_pivot)
            core = make_sphere_node("magma_core", 0.54, 12, 14, color=(1.0, 0.65, 0.15, 1.0))
            apply_plasma_orb_shader(core, (1.0, 0.92, 0.35, 1.0), (1.0, 0.28, 0.04, 1.0), intensity=1.7, turbulence=0.9)
            core.setPos(0.0, -0.65, 2.55)
            core.reparentTo(self.body_pivot)

            for side in (-1, 1):
                arm_h = self.body_pivot.attachNewNode(f"arm_{side}")
                arm_h.setPos(side * 1.55, 0.0, 3.35)
                arm = make_box_node("arm_mesh", 0.72, 0.72, 2.1, color=(0.52, 0.54, 0.60, 1.0))
                arm.setTexture(assets.textures["stone_masonry"])
                arm.setPos(0.0, 0.0, -1.9)
                arm.reparentTo(arm_h)
                self.parts[f"arm_{side}"] = arm_h

                leg_h = self.body_pivot.attachNewNode(f"leg_{side}")
                leg_h.setPos(side * 0.65, 0.0, 1.45)
                leg = make_box_node("leg_mesh", 0.78, 0.82, 1.45, color=(0.48, 0.50, 0.56, 1.0))
                leg.setTexture(assets.textures["stone_masonry"])
                leg.setPos(0.0, 0.0, -1.45)
                leg.reparentTo(leg_h)
                self.parts[f"leg_{side}"] = leg_h

        elif self.kind == "dark_knight":
            assets = HDAssetLibrary.get()
            torso = make_box_node("knight_plate", 1.75, 1.15, 2.2, color=(0.24, 0.26, 0.34, 1.0))
            torso.setMaterial(assets.materials["stone"])
            torso.setPos(0.0, 0.0, 1.35)
            torso.reparentTo(self.body_pivot)
            cape = make_box_node("knight_cape", 1.85, 0.14, 2.5, color=(0.68, 0.10, 0.14, 1.0))
            cape.setPos(0.0, 0.65, 1.1)
            cape.reparentTo(self.body_pivot)
            helm = make_cylinder_node("helm", 0.52, 0.46, 0.92, slices=12, color=(0.28, 0.30, 0.38, 1.0))
            helm.setMaterial(assets.materials["gold"])
            helm.setPos(0.0, 0.0, 3.55)
            helm.reparentTo(self.body_pivot)
            plume = make_box_node("plume", 0.22, 0.85, 0.55, color=(0.88, 0.14, 0.18, 1.0))
            plume.setPos(0.0, 0.15, 4.35)
            plume.reparentTo(self.body_pivot)
            visor = make_box_node("k_visor", 0.68, 0.14, 0.16, color=(0.35, 0.92, 1.0, 1.0))
            visor.setLightOff(1)
            visor.setPos(0.0, -0.48, 3.95)
            visor.reparentTo(self.body_pivot)
            # Shield on left arm + swinging greatsword on right arm
            shield = make_box_node("tower_shield", 1.25, 0.22, 2.15, color=(0.34, 0.36, 0.44, 1.0))
            shield.setMaterial(assets.materials["gold"])
            shield.setPos(-1.15, -0.55, 1.35)
            shield.reparentTo(self.body_pivot)
            sword_h = self.body_pivot.attachNewNode("sword_arm")
            sword_h.setPos(1.15, -0.2, 2.85)
            blade = make_box_node("greatsword", 0.22, 0.12, 2.65, color=(0.82, 0.88, 0.96, 1.0))
            blade.setMaterial(assets.materials["gold"])
            blade.reparentTo(sword_h)
            self.parts["sword"] = sword_h

        elif self.kind == "frost_wyvern":
            body = make_sphere_node("wyvern_body", 1.35, 14, 16, color=(0.38, 0.78, 0.96, 1.0))
            body.setScale(0.95, 1.55, 0.85)
            body.setPos(0.0, 0.0, 3.45)
            body.reparentTo(self.body_pivot)
            head = make_cylinder_node("wyvern_snout", 0.58, 0.22, 1.45, slices=10, color=(0.52, 0.88, 1.0, 1.0))
            head.setP(75.0)
            head.setPos(0.0, -1.65, 3.85)
            head.reparentTo(self.body_pivot)
            tail = make_cylinder_node("wyvern_tail", 0.45, 0.06, 2.6, slices=10, color=(0.32, 0.68, 0.92, 1.0))
            tail.setP(-75.0)
            tail.setPos(0.0, 1.55, 3.35)
            tail.reparentTo(self.body_pivot)
            for side in (-1, 1):
                wh = self.body_pivot.attachNewNode(f"wyvern_wing_{side}")
                wh.setPos(side * 0.95, 0.0, 3.65)
                w_mem = make_box_node("ice_wing", 3.1, 1.35, 0.14, color=(0.62, 0.94, 1.0, 0.86))
                w_mem.setPos(side * 1.55, 0.15, 0.0)
                w_mem.reparentTo(wh)
                self.parts[f"wing_{side}"] = wh

        elif self.kind == "necromancer":
            robe = make_cylinder_node("lich_robe", 1.15, 0.48, 3.65, slices=14, color=(0.14, 0.10, 0.20, 1.0))
            robe.setPos(0.0, 0.0, 0.15)
            robe.reparentTo(self.body_pivot)
            skull = make_sphere_node("skull", 0.52, 12, 14, color=(0.88, 0.86, 0.78, 1.0))
            skull.setPos(0.0, -0.12, 3.95)
            skull.reparentTo(self.body_pivot)
            crown = make_cylinder_node("lich_crown", 0.54, 0.62, 0.42, slices=8, color=(0.92, 0.76, 0.24, 1.0))
            crown.setPos(0.0, -0.12, 4.28)
            crown.reparentTo(self.body_pivot)
            lantern_h = self.body_pivot.attachNewNode("soul_staff")
            lantern_h.setPos(1.15, -0.45, 2.65)
            soul = make_sphere_node("soul_orb", 0.48, 12, 14, color=(0.28, 1.0, 0.55, 0.95))
            apply_plasma_orb_shader(soul, (0.75, 1.0, 0.75, 1.0), (0.12, 0.88, 0.35, 0.95), intensity=1.8, turbulence=1.5, additive=True)
            soul.reparentTo(lantern_h)
            self.parts["soul"] = soul

        elif self.kind == "goblin_bomber":
            assets = HDAssetLibrary.get()
            gob = make_sphere_node("gob_body", 0.82, 12, 14, color=(0.32, 0.68, 0.24, 1.0))
            gob.setPos(0.0, 0.0, 1.15)
            gob.reparentTo(self.body_pivot)
            for side in (-1, 1):
                ear = make_cylinder_node("ear", 0.18, 0.02, 0.75, slices=6, color=(0.28, 0.62, 0.20, 1.0))
                ear.setR(side * -72.0)
                ear.setPos(side * 0.65, 0.0, 1.45)
                ear.reparentTo(self.body_pivot)
            # Explosive powder keg carried overhead!
            keg = make_cylinder_node("bomber_keg", 0.82, 0.82, 1.65, slices=14, color=(0.66, 0.38, 0.18, 1.0))
            keg.setTexture(assets.textures["wood_bark"])
            keg.setR(90.0)
            keg.setPos(0.82, 0.0, 2.35)
            keg.reparentTo(self.body_pivot)
            spark = make_sphere_node("fuse_spark", 0.34, 8, 10, color=(1.0, 0.75, 0.18, 1.0))
            spark.setLightOff(1)
            spark.setPos(0.0, -0.45, 2.95)
            spark.reparentTo(self.body_pivot)
            self.parts["spark"] = spark

        else:  # "beholder"
            sphere = make_sphere_node("beholder_body", 1.35, 14, 16, color=(0.56, 0.16, 0.66, 1.0))
            sphere.setPos(0.0, 0.0, 2.35)
            sphere.reparentTo(self.body_pivot)
            sclera = make_sphere_node("sclera", 0.72, 10, 12, color=(0.96, 0.95, 0.98, 1.0))
            sclera.setPos(0.0, -0.92, 2.40)
            sclera.reparentTo(self.body_pivot)
            iris = make_sphere_node("iris", 0.42, 8, 10, color=(0.95, 0.18, 0.62, 1.0))
            iris.setLightOff(1)
            iris.setPos(0.0, -1.32, 2.42)
            iris.reparentTo(self.body_pivot)
            stalks = []
            for k in range(6):
                ang = (k / 6.0) * 2.0 * math.pi
                st_h = self.body_pivot.attachNewNode(f"stalk_{k}")
                st_h.setPos(math.cos(ang) * 0.95, 0.15, 2.35 + math.sin(ang) * 0.95)
                cyl = make_cylinder_node("tentacle", 0.18, 0.07, 1.45, slices=7, color=(0.68, 0.22, 0.78, 1.0))
                cyl.setR(math.degrees(ang) - 90.0)
                cyl.reparentTo(st_h)
                stalks.append(st_h)
            self.parts["stalks"] = stalks

    def update(self, dt: float, time_sec: float, terrain: DeformableHighlandTerrain) -> bool:
        """Advance monster position & 3D limb animations. Returns True if ready to strike player."""
        self.hit_flash = max(0.0, self.hit_flash - dt)
        if self.hit_flash > 0.0:
            self.body_pivot.setColorScale(2.2, 2.2, 2.2, 1.0)
        else:
            self.body_pivot.setColorScale(1.0, 1.0, 1.0, 1.0)

        mult = 1.0
        if self.frozen_timer > 0.0:
            self.frozen_timer = max(0.0, self.frozen_timer - dt)
            mult *= 0.20
            self.ice_cage.show()
        else:
            self.ice_cage.hide()

        if self.rooted_timer > 0.0:
            self.rooted_timer = max(0.0, self.rooted_timer - dt)
            mult = 0.0
            self.thorn_ring.show()
            self.thorn_ring.setH((time_sec * 60.0) % 360.0)
        else:
            self.thorn_ring.hide()

        if self.shocked_timer > 0.0:
            self.shocked_timer = max(0.0, self.shocked_timer - dt)
            mult *= 0.35

        if self.poison_timer > 0.0:
            self.poison_timer = max(0.0, self.poison_timer - dt)
            self.hp -= 14.0 * dt
            if self.hit_flash <= 0.0:
                self.body_pivot.setColorScale(0.65, 1.35, 0.65, 1.0)

        # Advance toward player (camera at y = 0) along the winding King's Road
        struck_player = False
        if self.y > 10.5:
            self.y = max(10.0, self.y - self.speed_y * mult * dt)
            rc = terrain.road_center_x(self.y)
            weave = math.sin(time_sec * 1.8 + self.phase) * (2.4 if self.kind != "golem" else 0.7)
            self.x = rc + max(-4.2, min(4.2, self.strafe_offset + weave))
        else:
            self.attack_cooldown -= dt * mult
            if self.attack_cooldown <= 0.0:
                self.attack_cooldown = 1.45
                struck_player = True

        gz = terrain.get_height_at(self.x, self.y)
        self.root.setPos(self.x, self.y, gz)

        # Articulated 3D animations
        t = time_sec + self.phase
        if self.kind == "imp":
            self.body_pivot.setZ(math.sin(t * 6.5) * 0.35)
            flap = math.sin(t * 14.0) * 34.0
            self.parts["wing_-1"].setR(-flap)
            self.parts["wing_1"].setR(flap)
        elif self.kind == "specter":
            self.body_pivot.setZ(math.sin(t * 4.5) * 0.28)
            self.parts["orbit"].setH((t * 140.0) % 360.0)
        elif self.kind == "golem":
            swing = math.sin(t * 4.8) * 28.0 * mult
            self.parts["arm_-1"].setP(swing)
            self.parts["arm_1"].setP(-swing)
            self.parts["leg_-1"].setP(-swing * 0.75)
            self.parts["leg_1"].setP(swing * 0.75)
            self.body_pivot.setZ(abs(math.sin(t * 4.8)) * 0.14)
        elif self.kind == "dark_knight":
            self.parts["sword"].setP(math.sin(t * 4.2) * 32.0)
            self.body_pivot.setZ(abs(math.sin(t * 4.2)) * 0.12)
        elif self.kind == "frost_wyvern":
            self.body_pivot.setZ(math.sin(t * 5.2) * 0.55)
            flap_w = math.sin(t * 9.5) * 36.0
            self.parts["wing_-1"].setR(-flap_w)
            self.parts["wing_1"].setR(flap_w)
        elif self.kind == "necromancer":
            self.body_pivot.setZ(0.35 + math.sin(t * 3.8) * 0.28)
            self.parts["soul"].setShaderInput("u_time", float(time_sec))
        elif self.kind == "goblin_bomber":
            self.body_pivot.setZ(abs(math.sin(t * 11.0)) * 0.36)
            sc_f = 0.8 + 0.4 * math.sin(t * 24.0)
            self.parts["spark"].setScale(sc_f)
        else:
            self.body_pivot.setZ(math.sin(t * 5.0) * 0.32)
            for idx, st_h in enumerate(self.parts["stalks"]):
                st_h.setP(math.sin(t * 6.0 + idx) * 22.0)

        # High-voltage micro-jitter convulsion while shocked by electricity!
        if self.shocked_timer > 0.0:
            self.body_pivot.setX(math.sin(time_sec * 55.0 + self.phase) * 0.18)
        else:
            self.body_pivot.setX(0.0)

        # Update 3D HP bar scale
        ratio = max(0.01, min(1.0, self.hp / max(1.0, self.max_hp)))
        self.hp_fill.setScale(ratio, 1.0, 1.0)
        self.hp_fill.setX(-(1.0 - ratio) * 1.25)
        return struck_player

    def destroy(self) -> None:
        self.root.removeNode()


class FirstPersonMageRig3D:
    """Camera-parented 3D Archmage Gauntlet (with 5 articulated 3D fingers) & Levitating Crystal Staff."""

    def __init__(self, camera_np: NodePath, render_root: NodePath) -> None:
        self.rig = camera_np.attachNewNode("fp_mage_rig")
        assets = HDAssetLibrary.get()

        # 1. Right Hand: Ornate HD Darkwood & Burnished Gold Crystal Staff
        self.staff_pivot = self.rig.attachNewNode("staff_pivot")
        self.staff_pivot.setPos(0.88, 2.35, -0.92)
        self.staff_pivot.setHpr(8.0, 14.0, -8.0)

        shaft = make_cylinder_node("shaft", 0.065, 0.052, 1.55, slices=16, color=(0.46, 0.28, 0.16, 1.0))
        shaft.setTexture(assets.textures["wood_bark"])
        shaft.setMaterial(assets.materials["leather"])
        shaft.setPos(0.0, 0.0, -0.95)
        shaft.reparentTo(self.staff_pivot)

        collar = make_cylinder_node("collar", 0.095, 0.11, 0.16, slices=16, color=(0.94, 0.78, 0.30, 1.0))
        collar.setMaterial(assets.materials["gold"])
        collar.setPos(0.0, 0.0, 0.52)
        collar.reparentTo(self.staff_pivot)

        for side in (-1, 1):
            prong = make_cylinder_node("prong", 0.038, 0.018, 0.42, slices=12, color=(0.94, 0.78, 0.30, 1.0))
            prong.setMaterial(assets.materials["gold"])
            prong.setPos(side * 0.08, 0.0, 0.62)
            prong.setR(side * -22.0)
            prong.reparentTo(self.staff_pivot)

        # Levitating 3D Faceted Crystal Gem
        self.crystal_np = self.staff_pivot.attachNewNode("staff_crystal")
        self.crystal_np.setPos(0.0, 0.0, 0.92)
        top_pyr = make_cylinder_node("gem_top", 0.14, 0.0, 0.24, slices=8, color=(1.0, 1.0, 1.0, 0.95))
        top_pyr.reparentTo(self.crystal_np)
        bot_pyr = make_cylinder_node("gem_bot", 0.14, 0.0, 0.20, slices=8, color=(1.0, 1.0, 1.0, 0.95))
        bot_pyr.setP(180.0)
        bot_pyr.reparentTo(self.crystal_np)
        self.crystal_np.setLightOff(1)

        # Dual Counter-Rotating 3D Holographic Charge Rings
        self.ring_outer = make_ring_disc_node("charge_ring_outer", 0.24, 0.30, slices=28, color=(1.0, 1.0, 1.0, 0.85))
        self.ring_outer.setLightOff(1)
        self.ring_outer.setPos(0.0, 0.0, 0.92)
        self.ring_outer.setP(65.0)
        self.ring_outer.reparentTo(self.staff_pivot)

        self.ring_inner = make_ring_disc_node("charge_ring_inner", 0.16, 0.20, slices=24, color=(1.0, 1.0, 1.0, 0.9))
        self.ring_inner.setLightOff(1)
        self.ring_inner.setPos(0.0, 0.0, 0.92)
        self.ring_inner.setR(55.0)
        self.ring_inner.reparentTo(self.staff_pivot)

        # Live GPU PointLight on staff crystal illuminating gauntlets & foreground
        self.staff_light = PointLight("staff_point_light")
        self.staff_light.setColor(Vec4(0.9, 0.75, 0.4, 1.0))
        self.staff_light.setAttenuation(Vec3(1.0, 0.08, 0.018))
        self.staff_light_np = self.crystal_np.attachNewNode(self.staff_light)
        render_root.setLight(self.staff_light_np)

        # 2. Left Hand: Articulated HD Leather & Gold Spell-Weaving Gauntlet
        self.hand_pivot = self.rig.attachNewNode("left_gauntlet")
        self.hand_pivot.setPos(-0.82, 2.15, -0.78)
        self.hand_pivot.setHpr(-12.0, 18.0, 8.0)

        bracer = make_cylinder_node("bracer", 0.20, 0.16, 0.65, slices=16, color=(0.56, 0.13, 0.17, 1.0))
        bracer.setMaterial(assets.materials["leather"])
        bracer.setPos(0.0, 0.0, -0.58)
        bracer.reparentTo(self.hand_pivot)
        trim = make_cylinder_node("gold_trim", 0.17, 0.17, 0.08, slices=16, color=(0.95, 0.78, 0.30, 1.0))
        trim.setMaterial(assets.materials["gold"])
        trim.setPos(0.0, 0.0, 0.02)
        trim.reparentTo(self.hand_pivot)

        palm = make_box_node("palm", 0.34, 0.12, 0.32, color=(0.48, 0.30, 0.18, 1.0))
        palm.setMaterial(assets.materials["leather"])
        palm.setPos(0.0, 0.0, 0.06)
        palm.reparentTo(self.hand_pivot)

        self.palm_sigil = make_ring_disc_node("palm_sigil", 0.07, 0.13, slices=22, color=(1.0, 0.9, 0.5, 0.9))
        self.palm_sigil.setLightOff(1)
        self.palm_sigil.setPos(0.0, -0.08, 0.22)
        self.palm_sigil.setP(90.0)
        self.palm_sigil.reparentTo(self.hand_pivot)

        # 5 Hinged 3D Finger Joints: [thumb, index, middle, ring, pinky]
        self.finger_joints: List[NodePath] = []
        self._finger_curls: List[float] = [0.0] * 5

        th_j = self.hand_pivot.attachNewNode("finger_thumb")
        th_j.setPos(0.18, 0.0, 0.16)
        th_j.setR(-42.0)
        th_mesh = make_cylinder_node("th_seg", 0.045, 0.036, 0.24, slices=10, color=(0.50, 0.32, 0.20, 1.0))
        th_mesh.setMaterial(assets.materials["leather"])
        th_mesh.reparentTo(th_j)
        self.finger_joints.append(th_j)

        f_specs = [(0.12, 0.29), (0.04, 0.32), (-0.04, 0.30), (-0.12, 0.24)]
        for idx, (fx, flen) in enumerate(f_specs):
            fj = self.hand_pivot.attachNewNode(f"finger_{idx + 1}")
            fj.setPos(fx, 0.0, 0.36)
            fmesh = make_cylinder_node("f_seg", 0.042, 0.032, flen, slices=10, color=(0.50, 0.32, 0.20, 1.0))
            fmesh.setMaterial(assets.materials["leather"])
            fmesh.reparentTo(fj)
            self.finger_joints.append(fj)

        # 3. LIVE GROWING 3D CHARGEABLE STAR CORE (inflates between hands during Hold-to-Charge!)
        self.charge_star_pivot = self.rig.attachNewNode("live_charge_star_pivot")
        self.charge_star_pivot.setPos(0.04, 2.45, -0.08)
        self.charge_star_orb = make_sphere_node("live_star_core", 0.42, 22, 28, color=(1.0, 0.95, 0.8, 1.0))
        apply_plasma_orb_shader(
            self.charge_star_orb,
            core_rgba=(1.0, 0.96, 0.72, 0.98),
            edge_rgba=(1.0, 0.42, 0.12, 0.92),
            intensity=2.1,
            turbulence=1.6,
        )
        self.charge_star_orb.reparentTo(self.charge_star_pivot)

        self.charge_corona_halo = make_sphere_node("live_star_corona", 0.62, 18, 22, color=(1.0, 0.7, 0.3, 0.5))
        apply_plasma_orb_shader(
            self.charge_corona_halo,
            core_rgba=(1.0, 0.82, 0.45, 0.55),
            edge_rgba=(0.85, 0.25, 1.0, 0.55),
            intensity=1.6,
            turbulence=2.4,
            additive=True,
        )
        self.charge_corona_halo.reparentTo(self.charge_star_pivot)

        self.charge_orbit_a = make_ring_disc_node("star_orbit_a", 0.62, 0.74, slices=32, color=(1.0, 0.92, 0.65, 0.85))
        apply_energy_flow_shader(self.charge_orbit_a, (1.0, 0.92, 0.55, 1.0), (1.0, 0.38, 0.12, 1.0), alpha=0.85, additive=True)
        self.charge_orbit_a.setP(72.0)
        self.charge_orbit_a.reparentTo(self.charge_star_pivot)

        self.charge_orbit_b = make_ring_disc_node("star_orbit_b", 0.68, 0.78, slices=32, color=(0.55, 0.88, 1.0, 0.75))
        apply_energy_flow_shader(self.charge_orbit_b, (0.55, 0.92, 1.0, 1.0), (0.95, 0.35, 1.0, 1.0), alpha=0.75, additive=True)
        self.charge_orbit_b.setR(-58.0)
        self.charge_orbit_b.reparentTo(self.charge_star_pivot)
        self.charge_star_pivot.hide()

        # 3D Fusion Conduit Beam linking Left Gauntlet to Staff Crystal on 2-hand spells
        self.fusion_beam = make_cylinder_node("fusion_conduit", 0.055, 0.055, 1.0, slices=12, color=(1.0, 1.0, 1.0, 0.88))
        apply_energy_flow_shader(self.fusion_beam, (1.0, 0.95, 0.75, 1.0), (0.45, 0.85, 1.0, 1.0), alpha=0.9, additive=True)
        self.fusion_beam.reparentTo(self.rig)
        self.fusion_beam.hide()

        # 3D Translucent Foreground Ward Dome when Arcane Shield is active
        self.ward_dome = make_sphere_node("ward_dome", 1.85, 16, 22, color=(0.30, 0.82, 1.0, 0.22))
        apply_energy_flow_shader(self.ward_dome, (0.35, 0.90, 1.0, 1.0), (0.15, 0.45, 0.95, 1.0), alpha=0.26, additive=True)
        self.ward_dome.setPos(0.0, 2.2, -0.2)
        self.ward_dome.reparentTo(self.rig)
        self.ward_dome.hide()

    def update(
        self,
        dt: float,
        time_sec: float,
        norm_aim: Tuple[float, float],
        active_gesture: GestureType,
        active_spell: Optional[SpellSpec],
        charge_ratio: float,
        cast_recoil: float,
        shield_active: bool,
        render_root: NodePath,
    ) -> Vec3:
        """Animate 3D gauntlets, fingers, crystal rings, and return world-space crystal position."""
        sway_x = (norm_aim[0] - 0.5) * 0.55
        sway_z = (0.5 - norm_aim[1]) * 0.35
        bob = math.sin(time_sec * 2.8) * 0.03
        thrust_y = math.sin(cast_recoil * math.pi) * 0.42

        self.staff_pivot.setPos(0.88 + sway_x * 0.7, 2.35 + thrust_y, -0.92 + sway_z * 0.6 + bob)
        self.hand_pivot.setPos(-0.82 + sway_x * 0.8, 2.15 + thrust_y * 0.9, -0.78 + sway_z * 0.7 + bob)

        col = bgr_to_rgba(active_spell.color_bgr) if active_spell else (0.95, 0.84, 0.45, 1.0)
        self.crystal_np.setColorScale(*col)
        self.crystal_np.setZ(0.92 + math.sin(time_sec * 5.0) * 0.04)
        self.crystal_np.setH((time_sec * (75.0 + 280.0 * charge_ratio)) % 360.0)
        self.staff_light.setColor(Vec4(col[0] * 1.2, col[1] * 1.2, col[2] * 1.2, 1.0))

        ring_scale = 0.65 + 0.65 * charge_ratio + 0.35 * cast_recoil
        self.ring_outer.setColorScale(col[0], col[1], col[2], 0.35 + 0.65 * max(charge_ratio, cast_recoil))
        self.ring_inner.setColorScale(1.0, 1.0, 1.0, 0.35 + 0.65 * max(charge_ratio, cast_recoil))
        self.ring_outer.setScale(ring_scale)
        self.ring_inner.setScale(ring_scale * 0.9)
        self.ring_outer.setH((time_sec * 160.0) % 360.0)
        self.ring_inner.setP((time_sec * -210.0) % 360.0)

        self.palm_sigil.setColorScale(*col)
        self.palm_sigil.setR((time_sec * 120.0) % 360.0)

        # Smoothly articulate all 5 3D fingers to match the active gesture!
        target_states = active_spell.hand_diagrams[0] if active_spell else (True, True, True, True, True)
        lerp_f = min(1.0, dt * 14.0)
        for i, is_open in enumerate(target_states):
            goal_curl = 0.0 if is_open else 1.0
            self._finger_curls[i] += (goal_curl - self._finger_curls[i]) * lerp_f
            c_val = self._finger_curls[i]
            if i == 0:
                self.finger_joints[0].setR(-42.0 + c_val * 58.0)
                self.finger_joints[0].setP(c_val * -35.0)
            else:
                self.finger_joints[i].setP(c_val * -82.0)

        # Live Growing 3D Chargeable Star Core when charging a Chargeable Spell!
        if active_spell is not None and active_spell.is_chargeable and charge_ratio > 0.04:
            self.charge_star_pivot.show()
            is_overhead = active_spell.gesture == GestureType.SOLAR_SPIRIT
            star_z = (0.38 if is_overhead else -0.16) + sway_z * 0.50 + math.sin(time_sec * 8.0) * 0.025
            self.charge_star_pivot.setPos(0.05 + sway_x * 0.60, 3.15, star_z)

            # Swell cleanly from compact quantum seed (0.22x) to dramatic Star Core (0.92x) without blocking view!
            star_sc = 0.22 + (charge_ratio ** 0.92) * (0.76 if is_overhead else 0.68)
            self.charge_star_pivot.setScale(star_sc)

            edge_c = (max(0.25, col[0]), max(0.15, col[1] * 0.48), min(1.0, col[2] * 0.95), 0.96)
            core_c = (1.0, 0.92, 0.55, 0.98)
            self.charge_star_orb.setShaderInput("u_time", float(time_sec * (1.3 + charge_ratio * 1.8)))
            self.charge_star_orb.setShaderInput("u_intensity", float(1.15 + charge_ratio * 0.55))
            self.charge_star_orb.setShaderInput("u_core_color", Vec4(*core_c))
            self.charge_star_orb.setShaderInput("u_edge_color", Vec4(*edge_c))

            self.charge_corona_halo.setShaderInput("u_time", float(time_sec * 2.1))
            self.charge_corona_halo.setShaderInput("u_intensity", float(0.65 + charge_ratio * 0.45))
            self.charge_corona_halo.setShaderInput("u_core_color", Vec4(col[0], col[1], col[2], 0.36))
            self.charge_corona_halo.setShaderInput("u_edge_color", Vec4(*edge_c[:3], 0.28))

            self.charge_orbit_a.setShaderInput("u_time", float(time_sec))
            self.charge_orbit_b.setShaderInput("u_time", float(time_sec * 1.3))
            self.charge_orbit_a.setH((time_sec * (180.0 + 260.0 * charge_ratio)) % 360.0)
            self.charge_orbit_b.setH((time_sec * -(210.0 + 280.0 * charge_ratio)) % 360.0)
            self.staff_light.setColor(Vec4(col[0] * (0.9 + 0.9 * charge_ratio), col[1] * (0.9 + 0.9 * charge_ratio), col[2] * (0.9 + 0.9 * charge_ratio), 1.0))
        else:
            self.charge_star_pivot.hide()

        # Dual-Hand 3D Fusion Conduit
        if active_spell is not None and active_spell.is_two_handed:
            p_left = self.hand_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.25)
            p_right = self.staff_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.92)
            diff = p_right - p_left
            length = max(0.05, diff.length())
            self.fusion_beam.show()
            self.fusion_beam.setShaderInput("u_time", float(time_sec))
            self.fusion_beam.setPos(p_left)
            self.fusion_beam.lookAt(p_right)
            self.fusion_beam.setP(self.fusion_beam.getP() - 90.0)
            self.fusion_beam.setScale(1.0, 1.0, length)
        else:
            self.fusion_beam.hide()

        if shield_active:
            self.ward_dome.show()
            self.ward_dome.setShaderInput("u_time", float(time_sec))
            self.ward_dome.setH((time_sec * 35.0) % 360.0)
        else:
            self.ward_dome.hide()

        if active_spell is not None and active_spell.is_chargeable and charge_ratio > 0.04:
            return self.charge_star_pivot.getPos(render_root)
        return self.crystal_np.getPos(render_root)


@dataclass
class ActiveSpell3D:
    gesture: GestureType
    root_np: NodePath
    sub_nodes: List[NodePath]
    start_pos: Vec3
    target_pos: Vec3
    color_rgba: RGBA
    duration: float
    power_scale: float = 1.0
    elapsed: float = 0.0
    impact_threshold: float = 0.42
    impact_triggered: bool = False
    on_impact: Optional[Callable[[], None]] = None
    extra_targets: List[Vec3] = field(default_factory=list)
    current_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))


class SpellVFXManager3D:
    """Manages GLSL shader-driven natural 3D spells, volumetric soft particles, and GPU PointLights."""

    def __init__(self, render_root: NodePath) -> None:
        self.render = render_root
        self.vfx_root = render_root.attachNewNode("spells_vfx_3d")
        self.particles = SoftParticleEmitter3D(render_root, max_particles=280)
        self.electricity = LiveElectricityArcSystem(render_root)
        self.active: List[ActiveSpell3D] = []
        self.rng = random.Random(99)

        # Pool of 3 dynamic GPU PointLights illuminating the 3D terrain & monsters during spells!
        self.light_pool: List[Tuple[NodePath, PointLight]] = []
        for i in range(3):
            pl = PointLight(f"spell_dyn_light_{i}")
            pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))
            pl.setAttenuation(Vec3(1.0, 0.020, 0.0016))
            pl_np = render_root.attachNewNode(pl)
            render_root.setLight(pl_np)
            self.light_pool.append((pl_np, pl))

    def clear(self) -> None:
        for sp in self.active:
            sp.root_np.removeNode()
        self.active.clear()
        self.particles.clear()
        self.electricity.clear()
        for _, pl in self.light_pool:
            pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))

    def spawn_spell_3d(
        self,
        spell: SpellSpec,
        start_pos: Vec3,
        target_pos: Vec3,
        duration: float,
        power_scale: float = 1.0,
        on_impact: Optional[Callable[[], None]] = None,
        extra_targets: Optional[List[Vec3]] = None,
    ) -> ActiveSpell3D:
        col = bgr_to_rgba(spell.color_bgr, 0.94)
        ps = max(0.85, power_scale)
        root = self.vfx_root.attachNewNode(f"vfx_{spell.gesture.value}")
        root.setLightOff(1)
        subs: List[NodePath] = []
        g = spell.gesture
        threshold = 0.42

        if g == GestureType.POINT:
            orb = make_sphere_node("fireball_orb", 1.05 * ps, 18, 24, color=(1.0, 0.72, 0.18, 0.98))
            apply_plasma_orb_shader(orb, (1.0, 0.96, 0.55, 0.98), (1.0, 0.25, 0.02, 0.95), intensity=1.9 * (0.8 + 0.3 * ps), turbulence=1.6)
            orb.reparentTo(root)
            halo = make_sphere_node("fireball_corona", 1.75 * ps, 14, 18, color=(1.0, 0.42, 0.06, 0.55))
            apply_plasma_orb_shader(halo, (1.0, 0.65, 0.15, 0.52), (0.95, 0.18, 0.02, 0.45), intensity=1.5, turbulence=2.2, additive=True)
            halo.reparentTo(orb)
            ring = make_ring_disc_node("blast_ring", 0.55, 1.05, 32, color=(1.0, 0.62, 0.14, 0.9))
            apply_energy_flow_shader(ring, (1.0, 0.92, 0.45, 1.0), (1.0, 0.28, 0.04, 1.0), alpha=0.92, additive=True)
            ring.reparentTo(root)
            ring.hide()
            subs = [orb, ring, halo]

        elif g in (GestureType.STAR_PINCH, GestureType.SOLAR_SPIRIT):
            # SUPERNOVA STAR & SOLAR SPIRIT SUN: Boiling Stellar Plasma Star + Dual Accretion Corona + Implosion/Nova Dome!
            threshold = 0.46
            star_rad = (2.15 if g == GestureType.STAR_PINCH else 3.25) * ps
            edge_col = (0.92, 0.28, 1.0, 0.96) if g == GestureType.STAR_PINCH else (1.0, 0.48, 0.12, 0.96)
            star = make_sphere_node("supernova_star", star_rad, 24, 30, color=(1.0, 0.96, 0.82, 1.0))
            apply_plasma_orb_shader(star, (1.0, 0.98, 0.78, 1.0), edge_col, intensity=2.45, turbulence=1.9)
            star.reparentTo(root)

            corona = make_sphere_node("stellar_corona", star_rad * 1.48, 18, 22, color=(1.0, 0.75, 0.35, 0.55))
            apply_plasma_orb_shader(corona, (1.0, 0.88, 0.45, 0.55), (0.42, 0.88, 1.0, 0.55), intensity=1.8, turbulence=2.6, additive=True)
            corona.reparentTo(star)

            flare_ring = make_ring_disc_node("flare_ring", star_rad * 1.15, star_rad * 1.85, 36, color=(1.0, 0.85, 0.4, 0.85))
            apply_energy_flow_shader(flare_ring, (1.0, 0.95, 0.65, 1.0), edge_col, alpha=0.88, additive=True)
            flare_ring.setP(22.0)
            flare_ring.reparentTo(star)

            nova_dome = make_sphere_node("supernova_shock_dome", 1.4, 22, 28, color=(1.0, 0.9, 0.6, 0.85))
            apply_plasma_orb_shader(nova_dome, (1.0, 0.98, 0.85, 0.85), edge_col, intensity=2.6, turbulence=2.2, additive=True)
            nova_dome.reparentTo(root)
            nova_dome.hide()

            shock_wave = make_ring_disc_node("supernova_ground_wave", 0.65, 1.05, 36, color=(1.0, 0.9, 0.5, 0.95))
            apply_energy_flow_shader(shock_wave, (1.0, 0.96, 0.75, 1.0), (0.45, 0.90, 1.0, 1.0), alpha=0.95, additive=True)
            shock_wave.reparentTo(root)
            shock_wave.hide()
            subs = [star, corona, flare_ring, nova_dome, shock_wave]

        elif g == GestureType.L_SIGN:
            beam = make_cylinder_node("solar_beam", 0.62 * ps, 0.62 * ps, 1.0, slices=18, color=(1.0, 0.92, 0.35, 0.92))
            apply_energy_flow_shader(beam, (1.0, 0.98, 0.75, 1.0), (1.0, 0.58, 0.12, 1.0), alpha=0.95, additive=True)
            beam.reparentTo(root)
            subs = [beam]

        elif g in (GestureType.PEACE, GestureType.DUAL_PEACE):
            # Live per-frame fractal electricity is synthesized in `update()` via `self.electricity`!
            pts = extra_targets if extra_targets else [target_pos]
            for pt in pts:
                self.particles.emit_burst(pt, (0.55, 0.92, 1.0, 0.95), count=int(14 * ps), speed=13.5, start_scale=1.0, end_scale=2.4)

        elif g == GestureType.PINKY_SPARK:
            # Tesla Ball Lightning: glowing translucent plasma globe whose interior & exterior crackle with live 3D arcs!
            globe_r = 1.45 * ps
            core = make_sphere_node("tesla_core", globe_r * 0.48, 16, 20, color=(0.95, 0.99, 1.0, 0.96))
            apply_plasma_orb_shader(core, (0.98, 1.0, 1.0, 0.98), (0.20, 0.78, 1.0, 0.95), intensity=1.6, turbulence=1.8)
            core.reparentTo(root)
            shell = make_sphere_node("tesla_shell", globe_r, 16, 20, color=(0.25, 0.78, 1.0, 0.28))
            apply_energy_flow_shader(shell, (0.65, 0.96, 1.0, 1.0), (0.45, 0.22, 1.0, 1.0), alpha=0.32, additive=True)
            shell.reparentTo(core)
            subs = [core, shell]

        elif g == GestureType.VULCAN_BLADE:
            # Phantom Glaives: 3 razor crescent spinning aether-steel glaive discs
            for k in range(3):
                disc = make_ring_disc_node(f"glaive_{k}", 0.55, 1.55, slices=18, color=(0.75, 1.0, 0.92, 0.95))
                apply_energy_flow_shader(disc, (0.95, 1.0, 0.98, 1.0), (0.22, 0.92, 0.78, 1.0), alpha=0.95, additive=True)
                disc.reparentTo(root)
                subs.append(disc)

        elif g == GestureType.CLAW_THORN:
            # Crimson Bramble: 9 twisted thorny blood-briar spikes erupting around target
            for k in range(9):
                ang = (k / 9.0) * 2.0 * math.pi
                rad = 1.6 + (k % 2) * 2.4
                spike = make_cylinder_node(f"briar_{k}", 0.42, 0.03, 4.8 - (k % 3) * 0.7, slices=7, color=(0.72, 0.12, 0.24, 0.92))
                apply_energy_flow_shader(spike, (0.98, 0.28, 0.42, 1.0), (0.35, 0.05, 0.12, 1.0), alpha=0.90, additive=False)
                spike.setPos(target_pos.x + math.cos(ang) * rad, target_pos.y + math.sin(ang) * rad, target_pos.z - 0.3)
                spike.setR(math.cos(ang) * 22.0)
                spike.setP(math.sin(ang) * 22.0)
                spike.reparentTo(root)
                subs.append(spike)
            self.particles.emit_burst(target_pos + Vec3(0, 0, 1.2), (0.92, 0.18, 0.32, 0.9), count=20, speed=9.0, start_scale=1.1, end_scale=2.6)

        elif g == GestureType.VENOM_MIASMA:
            # Emerald Plague Storm: billowing alchemical acid miasma spheres rolling across the valley
            for k in range(8):
                ox = -10.5 + k * 3.0
                oy = (k % 3 - 1) * 4.5
                cloud = make_sphere_node(f"miasma_{k}", 3.2, 14, 18, color=(0.35, 0.95, 0.32, 0.55))
                apply_plasma_orb_shader(cloud, (0.68, 1.0, 0.42, 0.52), (0.12, 0.65, 0.22, 0.48), intensity=1.15, turbulence=2.2, additive=True)
                cloud.setPos(target_pos.x + ox, target_pos.y + oy, target_pos.z + 1.8)
                cloud.reparentTo(root)
                subs.append(cloud)

        elif g in (GestureType.THREE_FINGERS, GestureType.FIRESTORM_FUSION):
            is_fire = g == GestureType.FIRESTORM_FUSION
            ca = (1.0, 0.92, 0.42, 1.0) if is_fire else (0.78, 0.98, 0.92, 1.0)
            cb = (1.0, 0.26, 0.04, 1.0) if is_fire else (0.32, 0.78, 0.88, 1.0)
            funnel = make_cylinder_node("cyclone_funnel", 1.35, 5.6 if is_fire else 4.2, 17.0 if is_fire else 13.5, slices=24, capped=False)
            apply_energy_flow_shader(funnel, ca, cb, alpha=0.82, additive=True)
            funnel.reparentTo(root)
            subs.append(funnel)
            for k in range(8):
                frac = k / 7.0
                rad = 1.5 + frac * (5.6 if is_fire else 4.1)
                rg = make_ring_disc_node(f"vortex_{k}", rad * 0.76, rad, 24)
                apply_energy_flow_shader(rg, ca, cb, alpha=0.72, additive=True)
                rg.setPos(0.0, 0.0, frac * (16.5 if is_fire else 13.0))
                rg.reparentTo(root)
                subs.append(rg)

        elif g == GestureType.SHAKA:
            threshold = 0.74
            for k in range(5):
                star = make_sphere_node(f"missile_{k}", 0.58, 12, 16, color=(0.98, 0.58, 1.0, 0.96))
                apply_plasma_orb_shader(star, (1.0, 0.92, 1.0, 1.0), (0.85, 0.22, 1.0, 0.95), intensity=2.0, turbulence=1.4, additive=True)
                star.reparentTo(root)
                subs.append(star)

        elif g == GestureType.OPEN_PALM:
            ring = make_ring_disc_node("ward_wave", 0.72, 1.05, 32, color=(0.35, 0.88, 1.0, 0.88))
            apply_energy_flow_shader(ring, (0.65, 0.96, 1.0, 1.0), (0.18, 0.58, 1.0, 1.0), alpha=0.88, additive=True)
            ring.reparentTo(root)
            subs = [ring]

        elif g in (GestureType.FIST, GestureType.DUAL_FIST):
            threshold = 0.42
            count = 6 if g == GestureType.DUAL_FIST else 1
            m_rad = (2.15 * ps) if count == 1 else 1.75
            for k in range(count):
                boulder = make_sphere_node(f"meteor_{k}", m_rad, 16, 20, color=(1.0, 0.52, 0.12, 0.98))
                apply_plasma_orb_shader(boulder, (1.0, 0.92, 0.42, 1.0), (0.85, 0.18, 0.02, 0.98), intensity=2.0, turbulence=1.7)
                boulder.reparentTo(root)
                blast = make_sphere_node(f"m_blast_{k}", 1.1 * ps, 16, 20, color=(1.0, 0.65, 0.20, 0.68))
                apply_plasma_orb_shader(blast, (1.0, 0.95, 0.65, 0.75), (1.0, 0.28, 0.04, 0.65), intensity=2.1, turbulence=2.0, additive=True)
                blast.reparentTo(root)
                blast.hide()
                subs.extend([boulder, blast])

        elif g in (GestureType.HORNS, GestureType.DUAL_HORNS):
            n_spires = 12 if g == GestureType.DUAL_HORNS else 7
            span = 14.0 if g == GestureType.DUAL_HORNS else 6.5
            for k in range(n_spires):
                ox = (k - (n_spires - 1) * 0.5) * (span / max(1, n_spires - 1)) * 2.0
                oy = ((k % 3) - 1) * 2.4
                spire = make_cylinder_node(f"spire_{k}", 0.98, 0.04, 6.4 - (k % 2) * 1.4, slices=7, color=(0.68, 0.96, 1.0, 0.88))
                apply_energy_flow_shader(spire, (0.92, 0.99, 1.0, 1.0), (0.35, 0.82, 1.0, 1.0), alpha=0.86, additive=False)
                spire.setPos(target_pos.x + ox, target_pos.y + oy, target_pos.z - 0.5)
                spire.reparentTo(root)
                subs.append(spire)
            self.particles.emit_burst(target_pos + Vec3(0, 0, 1.2), (0.72, 0.96, 1.0, 0.85), count=26, speed=12.0, start_scale=1.6, end_scale=4.2)

        elif g == GestureType.THUMBS_UP:
            for k in range(12):
                orb = make_sphere_node(f"heal_{k}", 0.38, 10, 12, color=(0.42, 1.0, 0.52, 0.92))
                apply_plasma_orb_shader(orb, (0.85, 1.0, 0.75, 0.95), (0.18, 0.92, 0.38, 0.9), intensity=1.8, turbulence=1.2, additive=True)
                orb.reparentTo(root)
                subs.append(orb)
            self.particles.emit_burst(Vec3(0, 7.0, 1.5), (0.45, 1.0, 0.55, 0.9), count=22, speed=6.5, start_scale=1.0, end_scale=2.5, upward_bias=5.5)

        elif g == GestureType.SPIDER:
            threshold = 0.85
            core = make_sphere_node("void_bh", 2.35 * ps, 18, 22, color=(0.06, 0.01, 0.12, 0.98))
            core.setPos(target_pos + Vec3(0, 0, 2.8))
            core.reparentTo(root)
            r1 = make_ring_disc_node("acc_1", 2.7 * ps, 5.4 * ps, 32, color=(0.88, 0.28, 0.98, 0.85))
            apply_energy_flow_shader(r1, (0.98, 0.52, 1.0, 1.0), (0.42, 0.12, 0.88, 1.0), alpha=0.88, additive=True)
            r1.setPos(target_pos + Vec3(0, 0, 2.8))
            r1.setP(25.0)
            r1.reparentTo(root)
            r2 = make_ring_disc_node("acc_2", 3.1 * ps, 6.0 * ps, 32, color=(0.45, 0.85, 1.0, 0.72))
            apply_energy_flow_shader(r2, (0.55, 0.94, 1.0, 1.0), (0.88, 0.25, 1.0, 1.0), alpha=0.76, additive=True)
            r2.setPos(target_pos + Vec3(0, 0, 2.8))
            r2.setR(-30.0)
            r2.reparentTo(root)
            subs = [core, r1, r2]

        elif g == GestureType.DUAL_PALM:
            wave = make_cylinder_node("tidal_crest", 3.2, 1.4, 28.0, slices=20, capped=False)
            wave.setR(90.0)
            wave.setX(14.0)
            apply_energy_flow_shader(wave, (0.85, 0.98, 1.0, 1.0), (0.08, 0.54, 0.96, 1.0), alpha=0.84, additive=True)
            wave.reparentTo(root)
            subs = [wave]

        elif g == GestureType.DUAL_SPIDER:
            threshold = 0.36
            b1 = self._oriented_beam(root, start_pos + Vec3(-1.6, 0, 0), target_pos + Vec3(0, 0, 3.0), 0.34 * ps, (0.98, 0.42, 1.0, 0.94))
            b2 = self._oriented_beam(root, start_pos, target_pos + Vec3(0, 0, 3.0), 0.34 * ps, (0.38, 0.94, 1.0, 0.94))
            apply_energy_flow_shader(b1, (1.0, 0.75, 1.0, 1.0), (0.85, 0.18, 1.0, 1.0), alpha=0.95, additive=True)
            apply_energy_flow_shader(b2, (0.82, 0.98, 1.0, 1.0), (0.18, 0.75, 1.0, 1.0), alpha=0.95, additive=True)
            nova = make_sphere_node("hypernova", 1.35 * ps, 20, 26, color=(1.0, 0.58, 0.98, 0.75))
            apply_plasma_orb_shader(nova, (1.0, 0.96, 0.85, 0.88), (0.92, 0.24, 1.0, 0.78), intensity=2.5, turbulence=2.2, additive=True)
            nova.setPos(target_pos + Vec3(0, 0, 3.0))
            nova.reparentTo(root)
            subs = [b1, b2, nova]

        entry = ActiveSpell3D(
            gesture=g,
            root_np=root,
            sub_nodes=subs,
            start_pos=start_pos,
            target_pos=target_pos,
            color_rgba=col,
            duration=duration,
            power_scale=ps,
            impact_threshold=threshold,
            on_impact=on_impact,
            extra_targets=extra_targets or [],
        )
        self.active.append(entry)
        return entry

    @staticmethod
    def _oriented_beam(parent: NodePath, p0: Vec3, p1: Vec3, radius: float, color: RGBA) -> NodePath:
        diff = p1 - p0
        length = max(0.05, diff.length())
        cyl = make_cylinder_node("beam_seg", radius, radius, 1.0, slices=8, color=color)
        cyl.reparentTo(parent)
        cyl.setPos(p0)
        cyl.lookAt(p1)
        cyl.setP(cyl.getP() - 90.0)
        cyl.setScale(1.0, 1.0, length)
        return cyl

    def update(
        self,
        dt: float,
        time_sec: float,
        ambient_bolts: Optional[List[BoltPath3D]] = None,
    ) -> List[ActiveSpell3D]:
        """Advance all GLSL 3D spell animations, live fractal electricity, particles, and GPU lights."""
        self.particles.update(dt)
        light_sources: List[Tuple[Vec3, RGBA, float]] = []
        frame_bolts: List[BoltPath3D] = list(ambient_bolts) if ambient_bolts else []

        for sp in list(self.active):
            sp.elapsed += dt
            p = max(0.0, min(1.0, sp.elapsed / max(1e-4, sp.duration)))
            g = sp.gesture
            ps = sp.power_scale

            # Update GLSL shader time uniform on all child spell nodes
            for sn in sp.sub_nodes:
                sn.setShaderInput("u_time", float(time_sec * 1.4))

            if not sp.impact_triggered and sp.on_impact is not None and p >= sp.impact_threshold:
                sp.impact_triggered = True
                sp.on_impact()

            if g == GestureType.POINT:
                orb, ring, halo = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                if p < 0.42:
                    ft = p / 0.42
                    pos = sp.start_pos + (sp.target_pos - sp.start_pos) * ft
                    pos.z += math.sin(ft * math.pi) * (4.5 + ps * 1.2) + 1.2
                    orb.setPos(pos)
                    if self.rng.random() < 0.75:
                        self.particles.emit_burst(pos, (1.0, 0.58, 0.14, 0.85), count=2, speed=3.5, start_scale=0.9 * ps, end_scale=2.2 * ps, life_range=(0.18, 0.36), upward_bias=1.8)
                    light_sources.append((pos, sp.color_rgba, 2.4 * ps))
                else:
                    if not ring.isHidden() is False:
                        pass
                    if not orb.isHidden():
                        orb.hide()
                        ring.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 1.0), (1.0, 0.65, 0.18, 0.95), count=int(22 * ps), speed=13.0 * ps, start_scale=1.5 * ps, end_scale=4.2 * ps)
                    et = (p - 0.42) / 0.58
                    ring.setPos(sp.target_pos + Vec3(0, 0, 0.45))
                    ring.setScale((1.2 + et * 10.5) * ps)
                    ring.setShaderInput("u_alpha", float(max(0.0, 1.0 - et)))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), sp.color_rgba, 3.6 * ps * (1.0 - et)))

            elif g in (GestureType.STAR_PINCH, GestureType.SOLAR_SPIRIT):
                star, corona, flare_ring, nova_dome, shock_wave = sp.sub_nodes
                if p < 0.36:
                    # Stage 1: Blazing Star / Spirit Sun travels to target
                    ft = p / 0.36
                    origin = sp.start_pos + (Vec3(0, 4.0, 18.0) if g == GestureType.SOLAR_SPIRIT else Vec3(0, 0, 0))
                    pos = origin + (sp.target_pos + Vec3(0, 0, 3.2) - origin) * ft
                    if g == GestureType.STAR_PINCH:
                        pos.z += math.sin(ft * math.pi) * 7.5
                    star.setPos(pos)
                    flare_ring.setH((time_sec * 240.0) % 360.0)
                    if self.rng.random() < 0.85:
                        self.particles.emit_burst(pos, (1.0, 0.85, 0.42, 0.9), count=3, speed=6.5, start_scale=1.6 * ps, end_scale=3.8 * ps, life_range=(0.22, 0.45))
                    light_sources.append((pos, (1.0, 0.9, 0.65, 1.0), 4.2 * ps))
                elif p < 0.46:
                    # Stage 2: Gravitational Stellar Core Implosion!
                    it = (p - 0.36) / 0.10
                    collapse = max(0.12, 1.0 - it * 0.88)
                    star.setPos(sp.target_pos + Vec3(0, 0, 3.2))
                    star.setScale(collapse)
                    light_sources.append((sp.target_pos + Vec3(0, 0, 3.2), (1.0, 0.95, 0.85, 1.0), 5.0 * ps))
                else:
                    # Stage 3: Blinding SUPERNOVA STAR / SOLAR SPIRIT Detonation!
                    if not star.isHidden():
                        star.hide()
                        nova_dome.show()
                        shock_wave.show()
                        self.particles.emit_burst(
                            sp.target_pos + Vec3(0, 0, 2.5),
                            (1.0, 0.88, 0.48, 1.0),
                            count=int(46 * min(2.2, ps)),
                            speed=22.0 * ps,
                            start_scale=2.4 * ps,
                            end_scale=6.5 * ps,
                            life_range=(0.45, 1.05),
                        )
                    et = (p - 0.46) / 0.54
                    fade = max(0.0, 1.0 - et)
                    nova_dome.setPos(sp.target_pos + Vec3(0, 0, 2.0))
                    nova_dome.setScale((1.8 + (et ** 0.55) * 8.5) * min(1.55, ps))
                    nova_dome.setShaderInput("u_intensity", float(1.45 * fade))
                    nova_dome.setShaderInput("u_core_color", Vec4(1.0, 0.92, 0.58, 0.58 * fade))
                    shock_wave.setPos(sp.target_pos + Vec3(0, 0, 0.6))
                    shock_wave.setScale((2.2 + et * 16.5) * min(1.65, ps))
                    shock_wave.setShaderInput("u_alpha", float(0.92 * fade))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 5.0), (1.0, 0.9, 0.65, 1.0), 3.4 * fade))

            elif g == GestureType.L_SIGN:
                beam = sp.sub_nodes[0]
                end_p = Vec3(sp.target_pos.x, 122.0, sp.target_pos.z + 1.8)
                diff = end_p - sp.start_pos
                beam.setPos(sp.start_pos)
                beam.lookAt(end_p)
                beam.setP(beam.getP() - 90.0)
                fade = math.sin(p * math.pi)
                beam.setScale(max(0.1, fade * 1.45 * ps), max(0.1, fade * 1.45 * ps), max(1.0, diff.length()))
                beam.setShaderInput("u_alpha", float(fade))
                light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), sp.color_rgba, 3.0 * ps * fade))

            elif g in (GestureType.PEACE, GestureType.DUAL_PEACE):
                # Re-synthesize live flickering fractal midpoint-displacement electricity EVERY frame!
                fade = max(0.08, (1.0 - p) ** 0.75)
                pts = sp.extra_targets if sp.extra_targets else [sp.target_pos]
                core_c = (0.98, 0.99, 1.0, fade)
                halo_c = (0.22, 0.74, 1.0, 0.85 * fade) if ps < 1.8 else (0.52, 0.42, 1.0, 0.92 * fade)

                if g == GestureType.PEACE:
                    prev_pt = sp.start_pos
                    # Dual-strand intertwined high-voltage arcs for authentic Tesla discharge!
                    strands = 2 if ps < 1.6 else 3
                    for idx, pt in enumerate(pts):
                        for s_k in range(strands):
                            chaos_amt = 0.16 + s_k * 0.05
                            w_arc = (0.16 if s_k == 0 else 0.09) * min(1.7, ps)
                            frame_bolts.extend(
                                self.electricity.generate_fractal_arc(
                                    prev_pt,
                                    pt,
                                    generations=4,
                                    chaos=chaos_amt,
                                    branch_prob=0.65 if s_k == 0 else 0.25,
                                    base_width=w_arc,
                                    core_rgba=core_c,
                                    halo_rgba=halo_c,
                                )
                            )
                        frame_bolts.extend(
                            self.electricity.generate_ground_lichtenberg_burst(
                                Vec3(pt.x, pt.y, pt.z - 1.4),
                                radius=3.8 * ps,
                                spokes=5,
                                core_rgba=core_c,
                                halo_rgba=halo_c,
                            )
                        )
                        prev_pt = pt
                else:
                    # Heaven's Judgment: towering jagged sky-to-ground thunderbolts + Lichtenberg spider-webs
                    for pt in pts:
                        sky_origin = Vec3(pt.x + self.rng.uniform(-3.0, 3.0), pt.y + self.rng.uniform(-2.0, 2.0), 46.0)
                        frame_bolts.extend(
                            self.electricity.generate_fractal_arc(
                                sky_origin,
                                pt + Vec3(0, 0, 0.6),
                                generations=5,
                                chaos=0.15,
                                branch_prob=0.78,
                                base_width=0.34,
                                core_rgba=core_c,
                                halo_rgba=(0.28, 0.78, 1.0, 0.90 * fade),
                            )
                        )
                        frame_bolts.extend(
                            self.electricity.generate_ground_lichtenberg_burst(
                                pt, radius=5.6, spokes=7, core_rgba=core_c, halo_rgba=halo_c
                            )
                        )
                # Strobe light flicker like real lightning!
                flicker = 1.4 + 1.8 * self.rng.random()
                light_sources.append((pts[0] + Vec3(0, 0, 3.5), (0.45, 0.85, 1.0, 1.0), flicker * fade))

            elif g == GestureType.PINKY_SPARK:
                # Drifting Tesla Ball-Lightning sphere snapping live electric tendrils outward!
                core = sp.sub_nodes[0]
                end_goal = sp.target_pos + Vec3(0.0, 18.0, 2.6)
                cur_pos = sp.start_pos + (end_goal - sp.start_pos) * min(1.0, p * 1.15)
                cur_pos.z = max(cur_pos.z, sp.target_pos.z + 2.4 + math.sin(time_sec * 6.0) * 0.4)
                core.setPos(cur_pos)
                sp.current_pos = Vec3(cur_pos)
                fade = 1.0 if p < 0.84 else (1.0 - p) / 0.16
                core.setScale(max(0.05, fade))
                frame_bolts.extend(
                    self.electricity.generate_spherical_cage_arcs(
                        cur_pos,
                        radius=2.2 * ps * fade,
                        arc_count=6 + int(ps * 3),
                        core_rgba=(0.98, 1.0, 1.0, 0.95 * fade),
                        halo_rgba=(0.22, 0.78, 1.0, 0.82 * fade),
                    )
                )
                # Live tendrils zapping any nearby targets stored in extra_targets
                for zap_pt in sp.extra_targets:
                    frame_bolts.extend(
                        self.electricity.generate_fractal_arc(
                            cur_pos,
                            zap_pt,
                            generations=4,
                            chaos=0.19,
                            branch_prob=0.55,
                            base_width=0.17 * ps,
                            core_rgba=(0.98, 1.0, 1.0, 0.96 * fade),
                            halo_rgba=(0.25, 0.78, 1.0, 0.86 * fade),
                        )
                    )
                light_sources.append((cur_pos, (0.35, 0.85, 1.0, 1.0), 2.8 * ps * fade))

            elif g == GestureType.VULCAN_BLADE:
                # 3 Boomerang crescent glaives slicing down the valley and curving wide
                for idx, disc in enumerate(sp.sub_nodes):
                    spread = (idx - 1) * 4.2 * math.sin(p * math.pi)
                    pos = sp.start_pos + (sp.target_pos + Vec3(spread, 16.0 * p, 2.0) - sp.start_pos) * min(1.0, p * 1.35)
                    disc.setPos(pos)
                    disc.setH((time_sec * 720.0 + idx * 120.0) % 360.0)
                    disc.setR((idx - 1) * 18.0)
                    disc.setShaderInput("u_alpha", float(1.0 if p < 0.78 else (1.0 - p) / 0.22))

            elif g == GestureType.CLAW_THORN:
                grow = min(1.0, p / 0.22) * (1.0 if p < 0.76 else (1.0 - p) / 0.24)
                for spike in sp.sub_nodes:
                    spike.setScale(1.0, 1.0, max(0.02, grow))
                    spike.setShaderInput("u_alpha", float(0.92 * max(0.0, grow)))

            elif g == GestureType.VENOM_MIASMA:
                fade = math.sin(p * math.pi)
                for idx, cloud in enumerate(sp.sub_nodes):
                    cloud.setScale(0.8 + p * 0.75)
                    cloud.setZ(sp.target_pos.z + 1.8 + math.sin(time_sec * 3.2 + idx) * 0.45)
                    cloud.setShaderInput("u_intensity", float(1.25 * fade))
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), (0.35, 1.0, 0.42, 1.0), 2.2 * fade))

            elif g in (GestureType.THREE_FINGERS, GestureType.FIRESTORM_FUSION):
                cur_y = sp.target_pos.y + p * 18.0
                sp.root_np.setPos(sp.target_pos.x, cur_y, sp.target_pos.z)
                fade = math.sin(min(1.0, p * 1.05) * math.pi) if p > 0.72 else 1.0
                sp.sub_nodes[0].setH((time_sec * 340.0) % 360.0)
                sp.sub_nodes[0].setShaderInput("u_alpha", float(0.82 * fade))
                for idx, rg in enumerate(sp.sub_nodes[1:]):
                    rg.setH((time_sec * 380.0 + idx * 32.0) % 360.0)
                    rg.setX(math.sin(time_sec * 10.0 + idx * 0.6) * 0.7)
                    rg.setShaderInput("u_alpha", float(0.72 * fade))
                if self.rng.random() < 0.65:
                    p_col = (1.0, 0.55, 0.14, 0.85) if g == GestureType.FIRESTORM_FUSION else (0.75, 0.98, 0.9, 0.7)
                    self.particles.emit_burst(Vec3(sp.target_pos.x, cur_y, sp.target_pos.z + 2.0), p_col, count=2, speed=8.0, upward_bias=9.0)
                light_sources.append((Vec3(sp.target_pos.x, cur_y, sp.target_pos.z + 4.0), sp.color_rgba, 2.8))

            elif g == GestureType.SHAKA:
                targets = sp.extra_targets if sp.extra_targets else [
                    sp.target_pos + Vec3((k - 2) * 2.5, 0, 1.5) for k in range(5)
                ]
                for k, star in enumerate(sp.sub_nodes):
                    tgt = targets[k % len(targets)] + Vec3(0, 0, 1.8)
                    lp = max(0.0, min(1.0, p * 1.25 - k * 0.05))
                    mid = (sp.start_pos + tgt) * 0.5 + Vec3((-1 if k % 2 == 0 else 1) * (3.5 + k), 0, 5.5 + k)
                    inv = 1.0 - lp
                    pos = sp.start_pos * (inv * inv) + mid * (2 * inv * lp) + tgt * (lp * lp)
                    star.setPos(pos)
                    if self.rng.random() < 0.35:
                        self.particles.emit_burst(pos, (0.95, 0.55, 1.0, 0.75), count=1, speed=2.0, start_scale=0.6, end_scale=1.4, life_range=(0.15, 0.3))
                light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), sp.color_rgba, 1.8))

            elif g == GestureType.OPEN_PALM:
                ring = sp.sub_nodes[0]
                ring.setPos(0.0, 8.0 + p * 36.0, 1.5)
                ring.setP(90.0)
                ring.setScale(2.0 + p * 11.0)
                ring.setShaderInput("u_alpha", float(1.0 - p))

            elif g in (GestureType.FIST, GestureType.DUAL_FIST):
                pairs = len(sp.sub_nodes) // 2
                for k in range(pairs):
                    boulder = sp.sub_nodes[k * 2]
                    blast = sp.sub_nodes[k * 2 + 1]
                    tgt = (
                        sp.target_pos
                        if pairs == 1
                        else Vec3(-12.0 + k * 4.8, 28.0 + (k % 3) * 22.0, sp.target_pos.z)
                    )
                    sky_start = tgt + Vec3(-9.0, 8.0, 36.0)
                    if p < 0.42:
                        ft = p / 0.42
                        cur_p = sky_start + (tgt - sky_start) * ft
                        boulder.setPos(cur_p)
                        boulder.setHpr(time_sec * 220, time_sec * 180, 0)
                        if self.rng.random() < 0.6:
                            self.particles.emit_burst(cur_p, (1.0, 0.55, 0.14, 0.85), count=2, speed=4.0, start_scale=1.4 * ps, end_scale=3.2 * ps, life_range=(0.2, 0.4))
                    else:
                        if not boulder.isHidden():
                            boulder.hide()
                            blast.show()
                            self.particles.emit_burst(tgt + Vec3(0, 0, 1.0), (1.0, 0.62, 0.16, 0.95), count=int(24 * ps), speed=16.0 * ps, start_scale=1.8 * ps, end_scale=4.8 * ps)
                        et = (p - 0.42) / 0.58
                        blast.setPos(tgt + Vec3(0, 0, 0.5))
                        blast.setScale((1.5 + et * 12.0) * ps)
                        blast.setShaderInput("u_intensity", float(2.2 * (1.0 - et)))
                light_sources.append((sp.target_pos + Vec3(0, 0, 4.0), sp.color_rgba, 3.8 * ps))

            elif g in (GestureType.HORNS, GestureType.DUAL_HORNS):
                grow = min(1.0, p / 0.25) * (1.0 if p < 0.75 else (1.0 - p) / 0.25)
                for spire in sp.sub_nodes:
                    spire.setScale(1.0, 1.0, max(0.02, grow))
                    spire.setShaderInput("u_alpha", float(0.86 * max(0.0, grow)))
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), sp.color_rgba, 2.2 * grow))

            elif g == GestureType.THUMBS_UP:
                for k, orb in enumerate(sp.sub_nodes):
                    ang = time_sec * 5.5 + k * 0.55
                    rad = 2.8 * (1.0 - p * 0.4)
                    orb.setPos(math.cos(ang) * rad, 6.5 + math.sin(ang) * rad, p * 7.5 + (k % 3) * 0.6)
                light_sources.append((Vec3(0, 6.5, 2.5), sp.color_rgba, 2.0))

            elif g == GestureType.SPIDER:
                core, r1, r2 = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                collapse = 1.0 if p < 0.85 else max(0.08, (1.0 - p) / 0.15)
                core.setScale(collapse)
                r1.setH((time_sec * 220.0) % 360.0)
                r2.setH((time_sec * -180.0) % 360.0)
                r1.setScale(collapse)
                r2.setScale(collapse)
                if p < 0.85 and self.rng.random() < 0.7:
                    ang = self.rng.uniform(0, 2 * math.pi)
                    rim_pt = sp.target_pos + Vec3(math.cos(ang) * 7.5 * ps, math.sin(ang) * 7.5 * ps, 2.8)
                    self.particles.emit_burst(rim_pt, (0.88, 0.35, 1.0, 0.85), count=1, speed=2.0, start_scale=1.2, end_scale=0.3, upward_bias=0.0)
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), sp.color_rgba, 3.2 * ps))

            elif g == GestureType.DUAL_PALM:
                wave = sp.sub_nodes[0]
                wy = 10.0 + p * 95.0
                wave.setPos(-14.0, wy, sp.target_pos.z + 2.2)
                if self.rng.random() < 0.8:
                    self.particles.emit_burst(Vec3(self.rng.uniform(-12, 12), wy, sp.target_pos.z + 4.5), (0.85, 0.98, 1.0, 0.85), count=3, speed=7.0, start_scale=1.6, end_scale=3.5)
                light_sources.append((Vec3(0, wy, 4.0), sp.color_rgba, 2.6))

            elif g == GestureType.DUAL_SPIDER:
                b1, b2, nova = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                if p < 0.36:
                    nova.setScale((0.5 + (p / 0.36) * 2.5) * ps)
                else:
                    if not b1.isHidden():
                        b1.hide()
                        b2.hide()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 3.0), (0.95, 0.55, 1.0, 1.0), count=int(42 * ps), speed=22.0 * ps, start_scale=2.2 * ps, end_scale=6.0 * ps)
                    st = (p - 0.36) / 0.64
                    nova.setScale((2.5 + st * 26.0) * ps)
                    nova.setShaderInput("u_intensity", float(2.6 * (1.0 - st)))
                light_sources.append((sp.target_pos + Vec3(0, 0, 4.0), sp.color_rgba, 4.5 * ps))

            if sp.elapsed >= sp.duration:
                sp.root_np.removeNode()
                self.active.remove(sp)

        # Compile all live 3D electrical bolts for this frame onto GPU!
        self.electricity.rebuild_geometry(frame_bolts)

        # Assign brightest active spells to GPU PointLight pool (clamped to warm natural HDR range)
        for i, (pl_np, pl) in enumerate(self.light_pool):
            if i < len(light_sources):
                pos, col, intensity = light_sources[i]
                clamped_i = min(1.85, intensity * 0.45)
                pl_np.setPos(pos)
                pl.setColor(Vec4(col[0] * clamped_i, col[1] * clamped_i, col[2] * clamped_i, 1.0))
            else:
                pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))

        return self.active
