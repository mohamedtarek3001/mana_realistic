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
from spellcaster.gltf_loader import ValleyAssetKit
from spellcaster.hd_shaders import (
    HDAssetLibrary,
    apply_accretion_shader,
    apply_energy_flow_shader,
    apply_plasma_orb_shader,
    apply_sigil_shader,
)
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    RGBA,
    make_box_node,
    make_crescent_arc_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
    make_uv_quad_node,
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
    """Camera-parented 3D Satoru Gojo Dual-Hand Sorcerer Rig (Jujutsu High navy sleeves, 10 articulated fingers, Red+Blue->Purple fusion)."""

    # Per-joint flexion (degrees) when a finger is fully curled: MCP, PIP, DIP
    FINGER_CURL_DEG = (74.0, 98.0, 64.0)
    THUMB_BASE_ROLL = 40.0

    @staticmethod
    def _build_anatomical_hand(
        palm_root: NodePath,
        is_right: bool,
        assets: "HDAssetLibrary",
        skin_col: RGBA,
    ) -> Tuple[List[List[NodePath]], NodePath]:
        """Rounded palm, knuckles, 3-phalanx fingers with joint caps and nails.
        Returns joint chains ([thumb, index, middle, ring, pinky]) and the index fingertip node."""
        skin_mat = assets.materials["skin"]
        nail_col = (1.0, 0.88, 0.86, 1.0)
        knuckle_col = (skin_col[0] * 0.97, skin_col[1] * 0.93, skin_col[2] * 0.92, 1.0)
        sx = 1.0 if is_right else -1.0  # thumb sits on -X for the right hand, +X for the left

        def skin_part(np_: NodePath) -> NodePath:
            np_.setMaterial(skin_mat)
            return np_

        # Palm: slab + rounded heel + softened sides
        palm = skin_part(make_box_node("palm_slab", 0.30, 0.095, 0.25, color=skin_col))
        palm.setPos(0.0, 0.0, 0.07)
        palm.reparentTo(palm_root)
        heel = skin_part(make_sphere_node("palm_heel", 0.5, 10, 14, color=skin_col))
        heel.setScale(0.17, 0.062, 0.09)
        heel.setPos(0.0, 0.0, 0.08)
        heel.reparentTo(palm_root)
        for side_x in (-0.145, 0.145):
            edge = skin_part(make_cylinder_node("palm_edge", 0.048, 0.044, 0.24, slices=10, color=skin_col))
            edge.setScale(1.0, 0.98, 1.0)
            edge.setPos(side_x, 0.0, 0.07)
            edge.reparentTo(palm_root)
        thenar = skin_part(make_sphere_node("thenar", 0.5, 10, 12, color=skin_col))
        thenar.setScale(0.085, 0.07, 0.12)
        thenar.setPos(-0.10 * sx, 0.01, 0.13)
        thenar.reparentTo(palm_root)

        chains: List[List[NodePath]] = []

        # Thumb: CMC (abduct + curl) -> proximal -> IP -> distal + nail
        cmc = palm_root.attachNewNode("thumb_cmc")
        cmc.setPos(-0.14 * sx, -0.005, 0.11)
        cmc.setR(FirstPersonMageRig3D.THUMB_BASE_ROLL * sx)
        seg1 = skin_part(make_cylinder_node("thumb_prox", 0.047, 0.041, 0.13, slices=12, color=skin_col))
        seg1.reparentTo(cmc)
        ip = cmc.attachNewNode("thumb_ip")
        ip.setPos(0.0, 0.0, 0.13)
        skin_part(make_sphere_node("thumb_ip_cap", 0.041, 10, 12, color=knuckle_col)).reparentTo(ip)
        seg2 = skin_part(make_cylinder_node("thumb_dist", 0.040, 0.034, 0.10, slices=12, color=skin_col))
        seg2.reparentTo(ip)
        tip_cap = skin_part(make_sphere_node("thumb_tip", 0.034, 10, 12, color=skin_col))
        tip_cap.setPos(0.0, 0.0, 0.10)
        tip_cap.reparentTo(ip)
        nail = make_box_node("thumb_nail", 0.046, 0.012, 0.05, color=nail_col)
        nail.setMaterial(skin_mat)
        nail.setPos(0.0, -0.036, 0.055)
        nail.reparentTo(ip)
        chains.append([cmc, ip])

        # Index / Middle / Ring / Pinky (x offset, phalanx lengths, base radius)
        finger_specs = [
            (-0.105, (0.135, 0.090, 0.075), 0.043),
            (-0.035, (0.150, 0.100, 0.080), 0.044),
            (0.035, (0.140, 0.095, 0.075), 0.042),
            (0.102, (0.110, 0.072, 0.064), 0.037),
        ]
        index_tip: Optional[NodePath] = None
        for f_i, (fx, lengths, rad) in enumerate(finger_specs):
            base_x = fx * sx
            knuckle = skin_part(make_sphere_node("knuckle", rad * 1.12, 10, 12, color=knuckle_col))
            knuckle.setPos(base_x, -0.006, 0.205)
            knuckle.reparentTo(palm_root)

            joints: List[NodePath] = []
            parent = palm_root
            z_off = 0.205
            r0 = rad
            for seg_i, seg_len in enumerate(lengths):
                joint = parent.attachNewNode(f"finger{f_i}_j{seg_i}")
                joint.setPos(base_x if seg_i == 0 else 0.0, 0.0, z_off)
                r1 = r0 * 0.86
                seg = skin_part(make_cylinder_node("phalanx", r0, r1, seg_len, slices=12, color=skin_col))
                seg.reparentTo(joint)
                if seg_i > 0:
                    skin_part(make_sphere_node("joint_cap", r0 * 1.02, 10, 12, color=knuckle_col)).reparentTo(joint)
                joints.append(joint)
                parent = joint
                z_off = seg_len
                r0 = r1
            tip = parent.attachNewNode("fingertip")
            tip.setPos(0.0, 0.0, z_off)
            skin_part(make_sphere_node("tip_cap", r0, 10, 12, color=skin_col)).reparentTo(tip)
            f_nail = make_box_node("nail", r0 * 1.55, 0.010, 0.045, color=nail_col)
            f_nail.setMaterial(skin_mat)
            f_nail.setPos(0.0, -r0 * 0.92, -0.045)
            f_nail.reparentTo(tip)
            if f_i == 0:
                index_tip = tip
            chains.append(joints)

        assert index_tip is not None
        return chains, index_tip

    def _pose_chain(self, chains: List[List[NodePath]], curls: List[float], is_right: bool, cross: float = 0.0) -> None:
        """Distribute each finger's curl across its joints so fists and pinches look natural."""
        sx = 1.0 if is_right else -1.0
        thumb = chains[0]
        tc = curls[0]
        thumb[0].setHpr(0.0, -tc * 28.0, (self.THUMB_BASE_ROLL - tc * 62.0) * sx)
        thumb[1].setP(-tc * 58.0)
        mcp_d, pip_d, dip_d = self.FINGER_CURL_DEG
        for f in range(1, 5):
            c = curls[f]
            j0, j1, j2 = chains[f]
            spread = (-6.0, -2.0, 2.0, 7.0)[f - 1] * sx * (1.0 - c)
            roll = spread
            if cross > 0.0 and f in (1, 2):
                # Gojo's Unlimited Void sign: middle finger crosses over the index finger
                roll += (14.0 if f == 1 else -16.0) * sx * cross
            j0.setHpr(0.0, -c * mcp_d, roll)
            j1.setP(-c * pip_d)
            j2.setP(-c * dip_d)
            if f == 2:
                j0.setY(-0.035 * cross)

    def __init__(self, camera_np: NodePath, render_root: NodePath) -> None:
        self.rig = camera_np.attachNewNode("fp_gojo_rig")
        assets = HDAssetLibrary.get()

        navy_col = (0.09, 0.11, 0.20, 1.0)
        skin_col = (0.94, 0.78, 0.68, 1.0)
        btn_gold = (0.95, 0.78, 0.28, 1.0)

        # 1. Right Hand: Gojo's Primary Technique Hand (Index Red, Pinch Purple, Void Mudra)
        self.staff_pivot = self.rig.attachNewNode("right_sorcerer_hand")
        self.staff_pivot.setPos(0.78, 2.22, -0.78)
        self.staff_pivot.setHpr(10.0, 18.0, -8.0)

        r_sleeve = make_cylinder_node("r_sleeve", 0.20, 0.16, 0.68, slices=16, color=navy_col)
        r_sleeve.setMaterial(assets.materials["uniform"])
        r_sleeve.setPos(0.0, 0.0, -0.60)
        r_sleeve.reparentTo(self.staff_pivot)
        r_cuff = make_cylinder_node("r_cuff", 0.165, 0.165, 0.06, slices=16, color=(0.14, 0.16, 0.28, 1.0))
        r_cuff.setMaterial(assets.materials["uniform"])
        r_cuff.setPos(0.0, 0.0, 0.04)
        r_cuff.reparentTo(self.staff_pivot)
        r_btn = make_sphere_node("jjk_swirl_btn_r", 0.038, 8, 10, color=btn_gold)
        r_btn.setMaterial(assets.materials["gold"])
        r_btn.setPos(-0.15, -0.05, -0.06)
        r_btn.reparentTo(self.staff_pivot)

        r_palm_root = self.staff_pivot.attachNewNode("r_palm_root")
        r_chains, r_index_tip = self._build_anatomical_hand(r_palm_root, is_right=True, assets=assets, skin_col=skin_col)

        # 5 articulated Right-Hand fingers: chains of [MCP, PIP, DIP] joints ([CMC, IP] for thumb)
        self._r_chains: List[List[NodePath]] = r_chains
        self.right_finger_joints: List[NodePath] = [ch[0] for ch in r_chains]
        self._right_finger_curls: List[float] = [0.0] * 5

        # Index-Fingertip Cursed Focal Anchor (glows crimson right on fingertip during Reversal: Red!)
        self.crystal_np = r_index_tip.attachNewNode("cursed_focus_tip")
        self.crystal_np.setPos(0.0, 0.0, 0.03)
        self.fingertip_spark = make_sphere_node("fingertip_cursed_orb", 0.095, 14, 16, color=(0.45, 0.85, 1.0, 0.95))
        apply_plasma_orb_shader(
            self.fingertip_spark,
            (1.0, 0.96, 0.92, 0.95),
            (0.22, 0.72, 1.0, 0.92),
            intensity=1.65,
            turbulence=1.5,
            additive=True,
        )
        self.fingertip_spark.reparentTo(self.crystal_np)

        # Six-Eyes Holographic Cursed Rings around primary hand
        self.ring_outer = make_ring_disc_node("six_eyes_ring_outer", 0.20, 0.25, slices=28, color=(0.45, 0.85, 1.0, 0.8))
        self.ring_outer.setLightOff(1)
        self.ring_outer.setPos(0.0, -0.05, 0.28)
        self.ring_outer.setP(68.0)
        self.ring_outer.reparentTo(self.staff_pivot)

        self.ring_inner = make_ring_disc_node("six_eyes_ring_inner", 0.13, 0.16, slices=24, color=(1.0, 1.0, 1.0, 0.85))
        self.ring_inner.setLightOff(1)
        self.ring_inner.setPos(0.0, -0.05, 0.28)
        self.ring_inner.setR(55.0)
        self.ring_inner.reparentTo(self.staff_pivot)

        self.staff_light = PointLight("cursed_hand_light")
        self.staff_light.setColor(Vec4(0.45, 0.78, 1.0, 1.0))
        self.staff_light.setAttenuation(Vec3(1.0, 0.08, 0.018))
        self.staff_light_np = self.crystal_np.attachNewNode(self.staff_light)
        render_root.setLight(self.staff_light_np)

        # 2. Left Hand: Gojo's Secondary Cursed Hand (Jujutsu High sleeve + 5 articulated fingers)
        self.hand_pivot = self.rig.attachNewNode("left_sorcerer_hand")
        self.hand_pivot.setPos(-0.78, 2.18, -0.78)
        self.hand_pivot.setHpr(-10.0, 18.0, 8.0)

        bracer = make_cylinder_node("l_sleeve", 0.20, 0.16, 0.68, slices=16, color=navy_col)
        bracer.setMaterial(assets.materials["uniform"])
        bracer.setPos(0.0, 0.0, -0.60)
        bracer.reparentTo(self.hand_pivot)
        trim = make_cylinder_node("l_cuff", 0.165, 0.165, 0.06, slices=16, color=(0.14, 0.16, 0.28, 1.0))
        trim.setMaterial(assets.materials["uniform"])
        trim.setPos(0.0, 0.0, 0.04)
        trim.reparentTo(self.hand_pivot)
        l_btn = make_sphere_node("jjk_swirl_btn_l", 0.038, 8, 10, color=btn_gold)
        l_btn.setMaterial(assets.materials["gold"])
        l_btn.setPos(0.15, -0.05, -0.06)
        l_btn.reparentTo(self.hand_pivot)

        l_palm_root = self.hand_pivot.attachNewNode("l_palm_root")
        l_chains, _l_index_tip = self._build_anatomical_hand(l_palm_root, is_right=False, assets=assets, skin_col=skin_col)

        self.palm_sigil = make_ring_disc_node("palm_sigil", 0.07, 0.12, slices=22, color=(0.35, 0.82, 1.0, 0.85))
        self.palm_sigil.setLightOff(1)
        self.palm_sigil.setPos(0.0, -0.08, 0.20)
        self.palm_sigil.setP(90.0)
        self.palm_sigil.reparentTo(self.hand_pivot)

        # 5 articulated Left-Hand fingers
        self._l_chains: List[List[NodePath]] = l_chains
        self.finger_joints: List[NodePath] = [ch[0] for ch in l_chains]
        self._finger_curls: List[float] = [0.0] * 5

        # 3. LIVE GROWING CURSED CORE + GOJO RED & BLUE CONVERGENCE ORBS (for Hollow Purple!)
        self.charge_star_pivot = self.rig.attachNewNode("live_charge_star_pivot")
        self.charge_star_pivot.setPos(0.0, 2.85, -0.10)
        self.charge_star_orb = make_sphere_node("live_star_core", 0.42, 22, 28, color=(1.0, 0.95, 0.8, 1.0))
        apply_plasma_orb_shader(
            self.charge_star_orb,
            core_rgba=(1.0, 0.96, 0.98, 0.98),
            edge_rgba=(0.72, 0.16, 1.0, 0.94),
            intensity=1.8,
            turbulence=1.6,
        )
        self.charge_star_orb.reparentTo(self.charge_star_pivot)

        self.charge_corona_halo = make_sphere_node("live_star_corona", 0.62, 18, 22, color=(0.8, 0.4, 1.0, 0.5))
        apply_plasma_orb_shader(
            self.charge_corona_halo,
            core_rgba=(0.85, 0.55, 1.0, 0.50),
            edge_rgba=(0.35, 0.78, 1.0, 0.45),
            intensity=1.4,
            turbulence=2.4,
            additive=True,
        )
        self.charge_corona_halo.reparentTo(self.charge_star_pivot)

        self.charge_orbit_a = make_ring_disc_node("star_orbit_a", 0.62, 0.74, slices=32, color=(0.85, 0.45, 1.0, 0.85))
        apply_energy_flow_shader(self.charge_orbit_a, (0.95, 0.75, 1.0, 1.0), (0.68, 0.14, 1.0, 1.0), alpha=0.85, additive=True)
        self.charge_orbit_a.setP(72.0)
        self.charge_orbit_a.reparentTo(self.charge_star_pivot)

        self.charge_orbit_b = make_ring_disc_node("star_orbit_b", 0.68, 0.78, slices=32, color=(0.35, 0.82, 1.0, 0.75))
        apply_energy_flow_shader(self.charge_orbit_b, (0.35, 0.88, 1.0, 1.0), (1.0, 0.18, 0.28, 1.0), alpha=0.75, additive=True)
        self.charge_orbit_b.setR(-58.0)
        self.charge_orbit_b.reparentTo(self.charge_star_pivot)
        self.charge_star_pivot.hide()

        # Dedicated 3D Lapse: Blue (left) & Reversal: Red (right) orbs that collide into Hollow Purple!
        self.conv_blue_orb = make_sphere_node("gojo_conv_blue", 0.30, 18, 22, color=(0.15, 0.68, 1.0, 0.96))
        apply_plasma_orb_shader(
            self.conv_blue_orb,
            core_rgba=(0.88, 0.98, 1.0, 0.96),
            edge_rgba=(0.06, 0.48, 1.0, 0.94),
            intensity=1.65,
            turbulence=1.7,
        )
        self.conv_blue_orb.reparentTo(self.rig)
        self.conv_blue_orb.hide()

        self.conv_red_orb = make_sphere_node("gojo_conv_red", 0.30, 18, 22, color=(1.0, 0.16, 0.22, 0.96))
        apply_plasma_orb_shader(
            self.conv_red_orb,
            core_rgba=(1.0, 0.92, 0.88, 0.96),
            edge_rgba=(1.0, 0.08, 0.16, 0.94),
            intensity=1.75,
            turbulence=1.7,
        )
        self.conv_red_orb.reparentTo(self.rig)
        self.conv_red_orb.hide()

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

        is_two_h = bool(active_spell is not None and active_spell.is_two_handed)
        inward_x = 0.24 if is_two_h else 0.0
        tech = active_spell.gesture if active_spell is not None else GestureType.NONE
        lerp_pose = min(1.0, dt * 9.0)
        # Joined-hand mudras: Enmaten (Malevolent Shrine) and Piercing Blood (palms pressed together)
        goal_join = 1.0 if tech in (GestureType.DUAL_PALM, GestureType.DUAL_HORNS) else 0.0
        # Black Flash Barrage: both fists thrust forward
        goal_thrust = 1.0 if tech == GestureType.DUAL_FIST else 0.0
        self._join_amt = getattr(self, "_join_amt", 0.0)
        self._thrust_amt = getattr(self, "_thrust_amt", 0.0)
        self._join_amt += (goal_join - self._join_amt) * lerp_pose
        self._thrust_amt += (goal_thrust - self._thrust_amt) * lerp_pose
        j, t = self._join_amt, self._thrust_amt
        inward_x = inward_x * (1.0 - j) + 0.60 * j
        lift_z = 0.26 * j + 0.20 * t
        push_y = 0.10 * j + 0.48 * t
        cross_wrist = 0.0
        self.staff_pivot.setPos(0.76 - inward_x - cross_wrist + sway_x * 0.7, 2.22 + thrust_y + push_y, -0.78 + lift_z + sway_z * 0.6 + bob)
        self.hand_pivot.setPos(-0.76 + inward_x + cross_wrist + sway_x * 0.8, 2.18 + thrust_y * 0.9 + push_y, -0.78 + lift_z + sway_z * 0.7 + bob)
        # Rotate palms to face each other when joined; pitch fists forward for Mahoraga
        self.staff_pivot.setHpr(10.0 + 74.0 * j, 18.0 - 6.0 * j - 62.0 * t, -8.0 + 8.0 * j)
        self.hand_pivot.setHpr(-10.0 - 74.0 * j, 18.0 - 6.0 * j - 62.0 * t, 8.0 - 8.0 * j)

        col = bgr_to_rgba(active_spell.color_bgr) if active_spell else (0.35, 0.82, 1.0, 1.0)
        self.fingertip_spark.setShaderInput("u_time", float(time_sec * 2.0))
        self.fingertip_spark.setShaderInput("u_core_color", Vec4(1.0, 0.97, 0.95, 0.95))
        self.fingertip_spark.setShaderInput("u_edge_color", Vec4(col[0], col[1], col[2], 0.92))
        if active_gesture == GestureType.POINT:
            tip_sc = 1.45 + charge_ratio * 1.55
        elif active_gesture == GestureType.L_SIGN:
            tip_sc = 0.85 + charge_ratio * 0.95
        else:
            tip_sc = 0.28 + 0.38 * cast_recoil
        self.fingertip_spark.setScale(tip_sc)
        self.staff_light.setColor(Vec4(col[0] * 1.15, col[1] * 1.15, col[2] * 1.15, 1.0))

        ring_scale = 0.65 + 0.65 * charge_ratio + 0.35 * cast_recoil
        self.ring_outer.setColorScale(col[0], col[1], col[2], 0.35 + 0.65 * max(charge_ratio, cast_recoil))
        self.ring_inner.setColorScale(1.0, 1.0, 1.0, 0.35 + 0.65 * max(charge_ratio, cast_recoil))
        self.ring_outer.setScale(ring_scale)
        self.ring_inner.setScale(ring_scale * 0.9)
        self.ring_outer.setH((time_sec * 160.0) % 360.0)
        self.ring_inner.setP((time_sec * -210.0) % 360.0)

        self.palm_sigil.setColorScale(*col)
        self.palm_sigil.setR((time_sec * 120.0) % 360.0)

        # Articulate BOTH Right & Left 3D Sorcerer Hands to match Gojo / JJK Mudras!
        right_states = active_spell.hand_diagrams[0] if active_spell else (True, True, True, True, True)
        left_states = (
            active_spell.hand_diagrams[1]
            if (active_spell and len(active_spell.hand_diagrams) > 1)
            else ((True, True, True, True, True) if active_spell is None else right_states)
        )
        lerp_f = min(1.0, dt * 14.0)
        for i, is_open in enumerate(right_states):
            goal_curl = 0.0 if is_open else 1.0
            self._right_finger_curls[i] += (goal_curl - self._right_finger_curls[i]) * lerp_f
        for i, is_open in enumerate(left_states):
            goal_curl = 0.0 if is_open else 1.0
            self._finger_curls[i] += (goal_curl - self._finger_curls[i]) * lerp_f

        # Gojo's Domain sign (Unlimited Void): middle finger crossed over index on both hands
        goal_cross = 1.0 if (active_spell is not None and active_spell.gesture == GestureType.DUAL_PEACE) else 0.0
        self._cross_amt = getattr(self, "_cross_amt", 0.0)
        self._cross_amt += (goal_cross - self._cross_amt) * lerp_f
        self._pose_chain(self._r_chains, self._right_finger_curls, is_right=True, cross=self._cross_amt)
        self._pose_chain(self._l_chains, self._finger_curls, is_right=False, cross=self._cross_amt)

        # Live Growing Cursed Technique Core + RED & BLUE CONVERGENCE into HOLLOW PURPLE!
        is_purple_fusion = active_gesture in (
            GestureType.STAR_PINCH,
            GestureType.FIRESTORM_FUSION,
            GestureType.DUAL_SPIDER,
        )
        if active_spell is not None and active_spell.is_chargeable and charge_ratio > 0.04:
            is_overhead = active_spell.gesture in (GestureType.SOLAR_SPIRIT, GestureType.DUAL_SPIDER)
            star_z = (0.38 if is_overhead else -0.10) + sway_z * 0.50 + math.sin(time_sec * 8.0) * 0.025
            center_pt = Vec3(0.0 + sway_x * 0.55, 3.05, star_z)
            self.charge_star_pivot.setPos(center_pt)

            if is_purple_fusion:
                # Phase 1 (0..0.55): Blue (Left) and Red (Right) spiral inward and collide!
                merge_t = min(1.0, charge_ratio / 0.58)
                sep = (1.0 - merge_t) * 0.92
                orbit_ang = time_sec * (5.5 + charge_ratio * 9.0)
                off_vec = Vec3(math.cos(orbit_ang) * sep, 0.0, math.sin(orbit_ang) * sep * 0.38)
                if sep > 0.03:
                    self.conv_blue_orb.show()
                    self.conv_red_orb.show()
                    self.conv_blue_orb.setPos(center_pt - off_vec)
                    self.conv_red_orb.setPos(center_pt + off_vec)
                    orb_s = 0.62 + 0.45 * (1.0 - merge_t * 0.3)
                    self.conv_blue_orb.setScale(orb_s)
                    self.conv_red_orb.setScale(orb_s)
                    self.conv_blue_orb.setShaderInput("u_time", float(time_sec * 2.2))
                    self.conv_red_orb.setShaderInput("u_time", float(time_sec * 2.2))
                else:
                    self.conv_blue_orb.hide()
                    self.conv_red_orb.hide()

                # As Blue & Red overlap (charge_ratio >= 0.25), Imaginary Mass Hollow Purple blooms at the collision point!
                purple_grow = max(0.08, (charge_ratio - 0.15) / 0.85)
                self.charge_star_pivot.show()
                self.charge_star_pivot.setScale(0.18 + (purple_grow ** 0.88) * 0.82)
                core_c = (0.98, 0.90, 1.0, 0.98)
                edge_c = (0.68, 0.10, 1.0, 0.96)
            else:
                self.conv_blue_orb.hide()
                self.conv_red_orb.hide()
                self.charge_star_pivot.show()
                star_sc = 0.20 + (charge_ratio ** 0.92) * (0.76 if is_overhead else 0.66)
                self.charge_star_pivot.setScale(star_sc)
                if active_gesture == GestureType.FIST:
                    # Black Flash: pitch-dark obsidian core with blazing crimson rim!
                    core_c = (1.0, 0.14, 0.22, 0.98)
                    edge_c = (0.08, 0.01, 0.03, 0.98)
                elif active_gesture == GestureType.L_SIGN:
                    # Lapse Blue: deep cobalt-azure gravitational sphere!
                    core_c = (0.85, 0.97, 1.0, 0.98)
                    edge_c = (0.04, 0.44, 1.0, 0.96)
                elif active_gesture == GestureType.POINT:
                    # Reversal Red: condensed scarlet-white star!
                    core_c = (1.0, 0.92, 0.92, 0.98)
                    edge_c = (1.0, 0.06, 0.16, 0.96)
                else:
                    core_c = (1.0, 0.94, 0.72, 0.98)
                    edge_c = (max(0.22, col[0]), max(0.14, col[1] * 0.55), min(1.0, col[2]), 0.96)

            self.charge_star_orb.setShaderInput("u_time", float(time_sec * (1.3 + charge_ratio * 1.8)))
            self.charge_star_orb.setShaderInput("u_intensity", float(1.18 + charge_ratio * 0.52))
            self.charge_star_orb.setShaderInput("u_core_color", Vec4(*core_c))
            self.charge_star_orb.setShaderInput("u_edge_color", Vec4(*edge_c))

            self.charge_corona_halo.setShaderInput("u_time", float(time_sec * 2.1))
            self.charge_corona_halo.setShaderInput("u_intensity", float(0.62 + charge_ratio * 0.42))
            self.charge_corona_halo.setShaderInput("u_core_color", Vec4(col[0], col[1], col[2], 0.34))
            self.charge_corona_halo.setShaderInput("u_edge_color", Vec4(*edge_c[:3], 0.26))

            self.charge_orbit_a.setShaderInput("u_time", float(time_sec))
            self.charge_orbit_b.setShaderInput("u_time", float(time_sec * 1.3))
            self.charge_orbit_a.setH((time_sec * (180.0 + 260.0 * charge_ratio)) % 360.0)
            self.charge_orbit_b.setH((time_sec * -(210.0 + 280.0 * charge_ratio)) % 360.0)
            self.staff_light.setColor(Vec4(col[0] * (0.9 + 0.9 * charge_ratio), col[1] * (0.9 + 0.9 * charge_ratio), col[2] * (0.9 + 0.9 * charge_ratio), 1.0))
        else:
            self.charge_star_pivot.hide()
            self.conv_blue_orb.hide()
            self.conv_red_orb.hide()

        # Dual-Hand 3D Cursed Energy Conduit
        if active_spell is not None and active_spell.is_two_handed:
            p_left = self.hand_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.22)
            p_right = self.staff_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.22)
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

        # Live Zenith Solar Charge Preview (overhead miniature sun + ground rotating golden hexagram sigil)
        self.zenith_preview_sun = make_sphere_node("zenith_preview_sun", 1.0, 22, 28, color=(1.0, 0.88, 0.35, 1.0))
        apply_plasma_orb_shader(self.zenith_preview_sun, (1.0, 0.96, 0.72, 1.0), (1.0, 0.32, 0.04, 0.96), intensity=1.85, turbulence=1.8)
        self.zenith_preview_sun.reparentTo(self.vfx_root)
        self.zenith_preview_sun.hide()

        self.zenith_preview_sigil = make_uv_quad_node("zenith_preview_sigil", 2.0, 2.0, vertical=False)
        apply_sigil_shader(self.zenith_preview_sigil, (1.0, 0.78, 0.22, 1.0), alpha=0.85)
        self.zenith_preview_sigil.reparentTo(self.vfx_root)
        self.zenith_preview_sigil.hide()

    def update_zenith_preview(self, charge: float, sun_pos: Vec3, ground_pos: Vec3, time_sec: float) -> None:
        """Port of game_web/src/spells.ts updateZenithPreview(): growing overhead sun + ground rune circle!"""
        if charge <= 0.02:
            self.zenith_preview_sun.hide()
            self.zenith_preview_sigil.hide()
            return
        self.zenith_preview_sun.show()
        self.zenith_preview_sigil.show()
        ease = 1.0 - (1.0 - charge) * (1.0 - charge)
        sun_r = 0.8 + ease * 3.8
        self.zenith_preview_sun.setPos(sun_pos)
        self.zenith_preview_sun.setScale(sun_r)
        self.zenith_preview_sun.setShaderInput("u_time", float(time_sec * 1.6))

        sig_r = 4.2 + ease * 11.5
        self.zenith_preview_sigil.setPos(ground_pos + Vec3(0.0, 0.0, 0.22))
        self.zenith_preview_sigil.setScale(sig_r)
        self.zenith_preview_sigil.setShaderInput("u_time", float(time_sec * 1.5))
        self.zenith_preview_sigil.setShaderInput("u_alpha", float(0.55 + charge * 0.45))

        if self.rng.random() < 0.75:
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            rr = sig_r * self.rng.uniform(0.4, 0.95)
            p_em = ground_pos + Vec3(math.cos(ang) * rr, math.sin(ang) * rr, 0.3)
            self.particles.emit_burst(p_em, (1.0, 0.82, 0.28, 0.9), count=1, speed=2.5, start_scale=0.55 + charge * 0.4, end_scale=0.1, upward_bias=6.5)

    def spawn_transient_sigil(self, pos: Vec3, color_rgba: RGBA, start_r: float, end_r: float, duration: float = 0.75) -> None:
        """Spawn an expanding dual-hexagram arcane magic circle on the valley floor."""
        root = self.vfx_root.attachNewNode("transient_sigil")
        quad = make_uv_quad_node("sigil_quad", 2.0, 2.0, vertical=False)
        apply_sigil_shader(quad, color_rgba, alpha=0.92)
        quad.setPos(pos + Vec3(0.0, 0.0, 0.22))
        quad.setScale(start_r)
        quad.reparentTo(root)
        self.active.append(
            ActiveSpell3D(
                gesture=GestureType.NONE,
                root_np=root,
                sub_nodes=[quad],
                start_pos=Vec3(start_r, end_r, 0.0),
                target_pos=pos,
                color_rgba=color_rgba,
                duration=duration,
                impact_triggered=True,
            )
        )

    def spawn_arcane_nova(self, pos: Vec3) -> None:
        """Chain-reaction crystalline blast when shattering a Volatile Arcane Mana Crystal."""
        self.spawn_transient_sigil(pos, (0.85, 0.35, 1.0, 1.0), 1.6, 10.5, duration=0.72)
        self.particles.emit_burst(pos + Vec3(0, 0, 1.5), (0.88, 0.35, 1.0, 0.98), count=32, speed=16.5, start_scale=1.2, end_scale=3.4)
        self.particles.emit_burst(pos + Vec3(0, 0, 1.5), (0.30, 0.90, 1.0, 0.95), count=20, speed=13.0, start_scale=0.9, end_scale=2.6)

    def spawn_water_spray(self, pos: Vec3, radius: float = 6.0) -> None:
        """Tall white-turquoise splash fountain whenever an explosion strikes the valley stream!"""
        cnt = min(38, int(16 + radius * 2.0))
        self.particles.emit_burst(pos + Vec3(0, 0, 0.4), (0.86, 0.97, 1.0, 0.92), count=cnt, speed=8.5, start_scale=0.85, end_scale=2.4, life_range=(0.55, 1.05), upward_bias=11.5)

    def spawn_exit_portal(self, pos: Vec3, fwd_dir: Vec3) -> None:
        """Radiant White-Hole emergence portal on the newly arrived planet!"""
        portal_at = pos + fwd_dir * 6.0 + Vec3(0.0, 0.0, 2.6)
        self.spawn_transient_sigil(pos, (0.45, 0.95, 1.0, 1.0), 1.5, 11.0, duration=0.95)
        self.particles.emit_burst(portal_at, (0.45, 0.95, 1.0, 1.0), count=36, speed=16.0, start_scale=1.4, end_scale=3.8)
        self.particles.emit_burst(portal_at, (0.88, 0.42, 1.0, 0.95), count=24, speed=13.0, start_scale=1.1, end_scale=3.0)

    def clear(self) -> None:
        for sp in self.active:
            sp.root_np.removeNode()
        self.active.clear()
        self.particles.clear()
        self.electricity.clear()
        self.zenith_preview_sun.hide()
        self.zenith_preview_sigil.hide()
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
            # Gojo Cursed Technique Reversal: RED (Aka) — Blazing Crimson-Scarlet Repulsion Star & Mach Shockwave!
            orb = make_sphere_node("reversal_red_orb", 1.02 * ps, 18, 24, color=(1.0, 0.14, 0.22, 0.98))
            apply_plasma_orb_shader(orb, (1.0, 0.95, 0.95, 0.98), (1.0, 0.05, 0.15, 0.96), intensity=1.75 * (0.8 + 0.25 * ps), turbulence=1.6)
            orb.reparentTo(root)
            halo = make_sphere_node("red_corona", 1.68 * ps, 14, 18, color=(1.0, 0.12, 0.24, 0.50))
            apply_plasma_orb_shader(halo, (1.0, 0.35, 0.42, 0.48), (0.95, 0.02, 0.12, 0.42), intensity=1.35, turbulence=2.2, additive=True)
            halo.reparentTo(orb)
            ring = make_ring_disc_node("red_mach_ring", 0.55, 1.08, 32, color=(1.0, 0.18, 0.28, 0.92))
            apply_energy_flow_shader(ring, (1.0, 0.92, 0.92, 1.0), (1.0, 0.06, 0.18, 1.0), alpha=0.92, additive=True)
            ring.reparentTo(root)
            ring.hide()
            subs = [orb, ring, halo]

        elif g in (GestureType.STAR_PINCH, GestureType.FIRESTORM_FUSION):
            # Gojo HOLLOW TECHNIQUE: PURPLE & 200% HOLLOW PURPLE — Imaginary Mass Erasure Sphere ploughing down Shibuya!
            threshold = 0.24
            p_rad = (2.35 if g == GestureType.STAR_PINCH else 3.10) * min(1.65, ps)
            core_p = make_sphere_node("hollow_purple_core", p_rad, 24, 30, color=(0.78, 0.18, 1.0, 0.98))
            apply_plasma_orb_shader(
                core_p,
                (1.0, 0.94, 1.0, 0.98),
                (0.62, 0.06, 1.0, 0.96),
                intensity=1.75,
                turbulence=2.1,
            )
            core_p.reparentTo(root)

            sheath = make_sphere_node("purple_corona", p_rad * 1.42, 18, 22, color=(0.75, 0.25, 1.0, 0.45))
            apply_plasma_orb_shader(
                sheath,
                (0.92, 0.55, 1.0, 0.42),
                (0.28, 0.65, 1.0, 0.38),
                intensity=1.25,
                turbulence=2.6,
                additive=True,
            )
            sheath.reparentTo(core_p)

            ring_red = make_ring_disc_node("purple_ring_red", p_rad * 1.08, p_rad * 1.55, 36, color=(1.0, 0.18, 0.35, 0.85))
            apply_energy_flow_shader(ring_red, (1.0, 0.65, 0.85, 1.0), (1.0, 0.08, 0.28, 1.0), alpha=0.82, additive=True)
            ring_red.setP(32.0)
            ring_red.reparentTo(core_p)

            ring_blue = make_ring_disc_node("purple_ring_blue", p_rad * 1.15, p_rad * 1.65, 36, color=(0.20, 0.72, 1.0, 0.85))
            apply_energy_flow_shader(ring_blue, (0.75, 0.95, 1.0, 1.0), (0.12, 0.52, 1.0, 1.0), alpha=0.82, additive=True)
            ring_blue.setR(-36.0)
            ring_blue.reparentTo(core_p)
            subs = [core_p, sheath, ring_red, ring_blue]

        elif g == GestureType.SOLAR_SPIRIT:
            # Sukuna DIVINE FLAME: OPEN (FUGA) — Thermobaric Cursed Fire Arrow & Incineration Column!
            threshold = 0.44
            star_rad = 2.85 * min(1.55, ps)
            edge_col = (1.0, 0.36, 0.06, 0.96)
            star = make_sphere_node("fuga_fire_core", star_rad, 22, 28, color=(1.0, 0.95, 0.75, 1.0))
            apply_plasma_orb_shader(star, (1.0, 0.98, 0.78, 1.0), edge_col, intensity=1.9, turbulence=1.9)
            star.reparentTo(root)
            corona = make_sphere_node("fuga_corona", star_rad * 1.4, 18, 22, color=(1.0, 0.65, 0.25, 0.45))
            apply_plasma_orb_shader(corona, (1.0, 0.88, 0.45, 0.45), (1.0, 0.22, 0.04, 0.42), intensity=1.35, turbulence=2.4, additive=True)
            corona.reparentTo(star)
            flare_ring = make_ring_disc_node("fuga_ring", star_rad * 1.1, star_rad * 1.75, 34, color=(1.0, 0.8, 0.3, 0.85))
            apply_energy_flow_shader(flare_ring, (1.0, 0.95, 0.65, 1.0), edge_col, alpha=0.85, additive=True)
            flare_ring.reparentTo(star)
            nova_dome = make_sphere_node("fuga_pillar", 1.4, 20, 26, color=(1.0, 0.85, 0.5, 0.78))
            apply_plasma_orb_shader(nova_dome, (1.0, 0.95, 0.72, 0.72), edge_col, intensity=1.55, turbulence=2.2, additive=True)
            nova_dome.reparentTo(root)
            nova_dome.hide()
            shock_wave = make_ring_disc_node("fuga_wave", 0.65, 1.05, 36, color=(1.0, 0.85, 0.4, 0.92))
            apply_energy_flow_shader(shock_wave, (1.0, 0.96, 0.75, 1.0), edge_col, alpha=0.92, additive=True)
            shock_wave.reparentTo(root)
            shock_wave.hide()
            subs = [star, corona, flare_ring, nova_dome, shock_wave]

        elif g == GestureType.L_SIGN:
            # Gojo Cursed Technique Lapse: BLUE (Ao) — Hovering Azure Gravitational Implosion Sphere!
            threshold = 0.86
            b_rad = 1.95 * min(1.6, ps)
            core_b = make_sphere_node("lapse_blue_core", b_rad, 20, 24, color=(0.06, 0.48, 1.0, 0.98))
            apply_plasma_orb_shader(
                core_b,
                (0.88, 0.98, 1.0, 0.96),
                (0.03, 0.36, 0.98, 0.96),
                intensity=1.65,
                turbulence=1.9,
            )
            core_b.setPos(target_pos + Vec3(0, 0, 2.8))
            core_b.reparentTo(root)

            lens_a = make_ring_disc_node("blue_lens_a", b_rad * 1.15, b_rad * 2.25, 32, color=(0.22, 0.78, 1.0, 0.85))
            apply_energy_flow_shader(lens_a, (0.85, 0.98, 1.0, 1.0), (0.06, 0.52, 1.0, 1.0), alpha=0.84, additive=True)
            lens_a.setPos(target_pos + Vec3(0, 0, 2.8))
            lens_a.setP(28.0)
            lens_a.reparentTo(root)

            lens_b = make_ring_disc_node("blue_lens_b", b_rad * 1.25, b_rad * 2.45, 32, color=(0.55, 0.92, 1.0, 0.75))
            apply_energy_flow_shader(lens_b, (0.95, 1.0, 1.0, 1.0), (0.18, 0.68, 1.0, 1.0), alpha=0.74, additive=True)
            lens_b.setPos(target_pos + Vec3(0, 0, 2.8))
            lens_b.setR(-34.0)
            lens_b.reparentTo(root)
            subs = [core_b, lens_a, lens_b]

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
            # Sukuna DISMANTLE (Kai): 3 invisible-edged flying crescents, white cores with crimson trails
            for k in range(3):
                disc = make_ring_disc_node(f"dismantle_{k}", 1.25, 1.75, slices=20, color=(1.0, 0.94, 0.94, 0.95))
                apply_energy_flow_shader(disc, (1.0, 0.98, 0.98, 1.0), (0.92, 0.05, 0.16, 1.0), alpha=0.95, additive=True)
                disc.setScale(1.0, 0.18, 1.0)
                disc.reparentTo(root)
                subs.append(disc)

        elif g == GestureType.CLAW_THORN:
            # Sukuna CLEAVE (Hachi): adapts to the target's toughness and carves it with a criss-cross of cuts.
            # The cuts are drawn per-frame as razor-straight fractal slash arcs in update().
            threshold = 0.18
            self.particles.emit_burst(target_pos + Vec3(0, 0, 2.0), (1.0, 0.12, 0.22, 0.9), count=int(14 * ps), speed=8.0, start_scale=0.9, end_scale=0.3)

        elif g == GestureType.DUAL_FIST:
            # Yuji BLACK FLASH BARRAGE: consecutive Black Flashes, each a pitch-black core blooming in crimson
            threshold = 0.10
            hits = extra_targets if extra_targets else [target_pos]
            for k in range(len(hits)):
                core = make_sphere_node(f"bf_core_{k}", 1.0, 16, 20, color=(0.05, 0.0, 0.02, 0.98))
                apply_plasma_orb_shader(core, (1.0, 0.10, 0.20, 0.96), (0.04, 0.0, 0.02, 0.98), intensity=1.7, turbulence=2.2, additive=False)
                core.reparentTo(root)
                core.hide()
                subs.append(core)

        elif g == GestureType.DUAL_HORNS:
            # Yuji PIERCING BLOOD: blood compressed between pressed palms fired as a supersonic crimson line
            threshold = 0.12
            flat_dir = Vec3(target_pos.x - start_pos.x, target_pos.y - start_pos.y, 0.0)
            if flat_dir.length() < 0.01:
                flat_dir = Vec3(0, 1, 0)
            flat_dir.normalize()
            # Descend toward the target's chest height so the line reads clearly in perspective
            far_end = start_pos + flat_dir * 110.0
            far_end.z = target_pos.z + 0.6
            core_b = self._oriented_beam(root, start_pos, far_end, 0.09 * ps, (1.0, 0.86, 0.86, 1.0))
            sheath = self._oriented_beam(root, start_pos, far_end, 0.30 * ps, (0.95, 0.04, 0.12, 0.75))
            for beam_np in (core_b, sheath):
                beam_np.setLightOff(1)
                beam_np.setFogOff(1)
                beam_np.setDepthWrite(False)
                beam_np.setTransparency(TransparencyAttrib.MAlpha)
                beam_np.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            subs = [core_b, sheath]

        elif g == GestureType.OPEN_PALM:
            ring = make_ring_disc_node("ward_wave", 0.72, 1.05, 32, color=(0.35, 0.88, 1.0, 0.88))
            apply_energy_flow_shader(ring, (0.65, 0.96, 1.0, 1.0), (0.18, 0.58, 1.0, 1.0), alpha=0.88, additive=True)
            ring.reparentTo(root)
            subs = [ring]

        elif g == GestureType.FIST:
            threshold = 0.42
            boulder = make_sphere_node("bf_orb", 2.15 * ps, 16, 20, color=(1.0, 0.52, 0.12, 0.98))
            apply_plasma_orb_shader(boulder, (1.0, 0.92, 0.42, 1.0), (0.85, 0.18, 0.02, 0.98), intensity=2.0, turbulence=1.7)
            boulder.reparentTo(root)
            blast = make_sphere_node("bf_blast", 1.1 * ps, 16, 20, color=(1.0, 0.65, 0.20, 0.68))
            apply_plasma_orb_shader(blast, (1.0, 0.95, 0.65, 0.75), (1.0, 0.28, 0.04, 0.65), intensity=2.1, turbulence=2.0, additive=True)
            blast.reparentTo(root)
            blast.hide()
            subs.extend([boulder, blast])

        elif g == GestureType.HORNS:
            n_spires = 7
            span = 6.5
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
            wave = make_cylinder_node("shrine_slash_wall", 3.4, 1.8, 28.0, slices=20, capped=False)
            wave.setR(90.0)
            wave.setX(14.0)
            apply_energy_flow_shader(wave, (1.0, 0.92, 0.92, 1.0), (0.92, 0.04, 0.14, 1.0), alpha=0.84, additive=True)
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

        elif g == GestureType.THREE_FINGERS:
            # game_web ARCANE CLEAVE: Expanding GLSL Crescent Blade + 72m Glowing Ground Cleft Ribbon!
            threshold = 0.18
            lib = HDAssetLibrary.get()
            arc = make_crescent_arc_node("cleave_crescent", 2.1, 3.4, math.pi * 0.95)
            arc.setShader(lib.slash_shader, 10)
            arc.setShaderInput("u_color", Vec4(0.35, 0.85, 1.0, 1.0))
            arc.setShaderInput("u_alpha", 1.0)
            arc.setTransparency(TransparencyAttrib.MAlpha)
            arc.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            arc.setDepthWrite(False)
            arc.reparentTo(root)

            cleft = make_uv_quad_node("cleave_ground_cleft", 2.6 * ps, 68.0 * ps, vertical=False)
            cleft.setShader(lib.cleft_shader, 10)
            cleft.setShaderInput("u_color", Vec4(0.28, 0.82, 1.0, 1.0))
            cleft.setShaderInput("u_alpha", 0.95)
            cleft.setTransparency(TransparencyAttrib.MAlpha)
            cleft.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            cleft.setDepthWrite(False)
            cleft.reparentTo(root)
            subs = [arc, cleft]

        elif g == GestureType.SHAKA:
            # game_web SOLAR FIREBALL: Boiling displaced FBM magma core + corona shell + impact burst & sigil!
            threshold = 0.42
            orb = make_sphere_node("solar_fireball_core", 0.65 * ps, 20, 26, color=(1.0, 0.62, 0.12, 1.0))
            apply_plasma_orb_shader(orb, (1.0, 0.96, 0.68, 1.0), (0.95, 0.24, 0.02, 0.98), intensity=1.85, turbulence=1.9)
            orb.reparentTo(root)
            shell = make_sphere_node("solar_fireball_shell", 1.08 * ps, 16, 20, color=(1.0, 0.42, 0.08, 0.48))
            apply_plasma_orb_shader(shell, (1.0, 0.75, 0.25, 0.46), (1.0, 0.18, 0.02, 0.40), intensity=1.4, turbulence=2.3, additive=True)
            shell.reparentTo(orb)
            ring = make_uv_quad_node("fireball_sigil", 2.0, 2.0, vertical=False)
            apply_sigil_shader(ring, (1.0, 0.55, 0.15, 1.0), alpha=0.92)
            ring.reparentTo(root)
            ring.hide()
            subs = [orb, ring, shell]

        elif g == GestureType.VENOM_MIASMA:
            # game_web RELATIVISTIC BLACK HOLE: Pitch-black event horizon + photon rim + GLSL Accretion Disk!
            threshold = 0.15
            bh_pos = target_pos + Vec3(0.0, 0.0, 3.0)
            core_bh = make_sphere_node("bh_horizon", 1.65 * ps, 22, 26, color=(0.0, 0.0, 0.0, 1.0))
            core_bh.setPos(bh_pos)
            core_bh.reparentTo(root)
            rim_bh = make_sphere_node("bh_photon_rim", 1.98 * ps, 18, 22, color=(0.72, 0.32, 1.0, 0.42))
            rim_bh.setTransparency(TransparencyAttrib.MAlpha)
            rim_bh.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            rim_bh.setDepthWrite(False)
            rim_bh.setPos(bh_pos)
            rim_bh.reparentTo(root)

            disk_bh = make_uv_quad_node("bh_accretion_disk", 9.6 * ps, 9.6 * ps, vertical=False)
            apply_accretion_shader(disk_bh, alpha=1.0)
            disk_bh.setPos(bh_pos)
            disk_bh.setP(22.0)
            disk_bh.reparentTo(root)

            lens_bh = make_uv_quad_node("bh_lens_disk", 8.8 * ps, 8.8 * ps, vertical=True)
            apply_accretion_shader(lens_bh, alpha=0.72)
            lens_bh.setPos(bh_pos)
            lens_bh.reparentTo(root)

            sig_bh = make_uv_quad_node("bh_ground_sigil", 11.0 * ps, 11.0 * ps, vertical=False)
            apply_sigil_shader(sig_bh, (0.72, 0.30, 1.0, 1.0), alpha=0.85)
            sig_bh.setPos(target_pos + Vec3(0.0, 0.0, 0.22))
            sig_bh.reparentTo(root)
            subs = [core_bh, rim_bh, disk_bh, lens_bh, sig_bh]

        elif g == GestureType.ARCANE_ZENITH:
            # game_web ZENITH SOLAR CATACLYSM: Miniature Sun + Giant Golden Hexagram Sigil + Solar Pillar!
            threshold = 0.44
            sun_r = 3.6 * min(1.6, ps)
            sun = make_sphere_node("zenith_sun", sun_r, 24, 30, color=(1.0, 0.90, 0.38, 1.0))
            apply_plasma_orb_shader(sun, (1.0, 0.98, 0.78, 1.0), (1.0, 0.34, 0.04, 0.98), intensity=2.0, turbulence=1.9)
            sun.reparentTo(root)
            sig = make_uv_quad_node("zenith_sigil", 22.0 * min(1.5, ps), 22.0 * min(1.5, ps), vertical=False)
            apply_sigil_shader(sig, (1.0, 0.78, 0.22, 1.0), alpha=0.95)
            sig.setPos(target_pos + Vec3(0.0, 0.0, 0.25))
            sig.reparentTo(root)
            pillar = make_cylinder_node("zenith_pillar", sun_r * 1.15, sun_r * 0.65, 28.0, slices=20, capped=False)
            apply_energy_flow_shader(pillar, (1.0, 0.96, 0.68, 1.0), (1.0, 0.36, 0.05, 1.0), alpha=0.88, additive=True)
            pillar.reparentTo(root)
            pillar.hide()
            wave_r = make_ring_disc_node("zenith_wave", 0.72, 1.05, 36, color=(1.0, 0.85, 0.35, 0.94))
            apply_energy_flow_shader(wave_r, (1.0, 0.96, 0.75, 1.0), (1.0, 0.38, 0.08, 1.0), alpha=0.94, additive=True)
            wave_r.reparentTo(root)
            wave_r.hide()
            subs = [sun, sig, pillar, wave_r]

        elif g == GestureType.FORCE_PUSH:
            # game_web FORCE PUSH: Triple staggered telekinetic shockwave rings + violet hexagram sigil!
            threshold = 0.15
            for r_i in range(3):
                ring_p = make_ring_disc_node(f"push_ring_{r_i}", 0.74, 1.0, 32, color=(0.76, 0.56, 1.0, 0.90))
                apply_energy_flow_shader(ring_p, (0.90, 0.80, 1.0, 1.0), (0.55, 0.32, 1.0, 1.0), alpha=0.88, additive=True)
                ring_p.reparentTo(root)
                subs.append(ring_p)
            sig_p = make_uv_quad_node("push_sigil", 7.5 * ps, 7.5 * ps, vertical=False)
            apply_sigil_shader(sig_p, (0.72, 0.48, 1.0, 1.0), alpha=0.85)
            sig_p.setPos(start_pos.x, start_pos.y + 3.0, target_pos.z + 0.22)
            sig_p.reparentTo(root)
            subs.append(sig_p)

        elif g == GestureType.ARCANE_METEOR:
            # game_web METEOR: Tumbling 3D Quaternius Rock_B wrapped in solar fire + warning ground sigil!
            threshold = 0.56
            rock_holder = root.attachNewNode("meteor_boulder")
            kit_rock = ValleyAssetKit.get().get_kit_node("Rock_B")
            if kit_rock is not None:
                rk = kit_rock.copyTo(rock_holder)
                rk.setScale(2.1 * ps)
            else:
                rk = make_sphere_node("meteor_fallback", 2.1 * ps, 14, 18, color=(0.45, 0.35, 0.28, 1.0))
                rk.reparentTo(rock_holder)
            glow_m = make_sphere_node("meteor_glow", 2.4 * ps, 16, 20, color=(1.0, 0.48, 0.10, 0.55))
            apply_plasma_orb_shader(glow_m, (1.0, 0.90, 0.45, 0.62), (1.0, 0.24, 0.04, 0.52), intensity=1.7, turbulence=2.0, additive=True)
            glow_m.reparentTo(rock_holder)

            warn_sig = make_uv_quad_node("meteor_warn_sigil", 9.5 * ps, 9.5 * ps, vertical=False)
            apply_sigil_shader(warn_sig, (1.0, 0.45, 0.12, 1.0), alpha=0.90)
            warn_sig.setPos(target_pos + Vec3(0.0, 0.0, 0.24))
            warn_sig.reparentTo(root)

            ring_m = make_ring_disc_node("meteor_shock", 0.68, 1.04, 36, color=(1.0, 0.62, 0.20, 0.92))
            apply_energy_flow_shader(ring_m, (1.0, 0.94, 0.65, 1.0), (1.0, 0.32, 0.06, 1.0), alpha=0.92, additive=True)
            ring_m.reparentTo(root)
            ring_m.hide()
            subs = [rock_holder, warn_sig, ring_m, glow_m]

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
                # Reversal: Red — blazing scarlet star streaks from index fingertip & explodes in crimson Mach wave!
                orb, ring, halo = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                if p < 0.40:
                    ft = p / 0.40
                    pos = sp.start_pos + (sp.target_pos + Vec3(0, 0, 1.8) - sp.start_pos) * ft
                    orb.setPos(pos)
                    if self.rng.random() < 0.75:
                        self.particles.emit_burst(pos, (1.0, 0.14, 0.24, 0.85), count=2, speed=4.0, start_scale=0.85 * ps, end_scale=2.0 * ps, life_range=(0.16, 0.32), upward_bias=1.0)
                    light_sources.append((pos, (1.0, 0.14, 0.25, 1.0), 2.8 * ps))
                else:
                    if not orb.isHidden():
                        orb.hide()
                        ring.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 1.4), (1.0, 0.18, 0.28, 0.95), count=int(24 * ps), speed=16.0 * ps, start_scale=1.6 * ps, end_scale=4.6 * ps)
                    et = (p - 0.40) / 0.60
                    ring.setPos(sp.target_pos + Vec3(0, 0, 0.55))
                    ring.setScale((1.5 + et * 13.5) * ps)
                    ring.setShaderInput("u_alpha", float(max(0.0, 1.0 - et)))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), (1.0, 0.15, 0.26, 1.0), 3.8 * ps * (1.0 - et)))

            elif g in (GestureType.STAR_PINCH, GestureType.FIRESTORM_FUSION):
                # HOLLOW TECHNIQUE: PURPLE & 200% HOLLOW PURPLE — Imaginary Mass Sphere ploughing down the avenue!
                core_p, sheath, ring_red, ring_blue = sp.sub_nodes
                end_far = Vec3(sp.target_pos.x, 122.0, sp.target_pos.z + 3.0)
                cur_pos = sp.start_pos + (end_far - sp.start_pos) * (p ** 0.85)
                cur_pos.z = max(cur_pos.z, sp.target_pos.z + 2.8)
                core_p.setPos(cur_pos)
                sp.current_pos = Vec3(cur_pos)
                ring_red.setH((time_sec * 320.0) % 360.0)
                ring_blue.setH((time_sec * -360.0) % 360.0)
                fade = 1.0 if p < 0.85 else (1.0 - p) / 0.15
                core_p.setScale(max(0.1, fade))

                # Crackling Imaginary-Mass Violet-White fractal lightning snapping off Hollow Purple!
                frame_bolts.extend(
                    self.electricity.generate_spherical_cage_arcs(
                        cur_pos,
                        radius=3.8 * min(1.6, ps) * fade,
                        arc_count=7 + int(ps * 2),
                        core_rgba=(1.0, 0.96, 1.0, 0.96 * fade),
                        halo_rgba=(0.78, 0.14, 1.0, 0.92 * fade),
                    )
                )
                frame_bolts.extend(
                    self.electricity.generate_ground_lichtenberg_burst(
                        Vec3(cur_pos.x, cur_pos.y, cur_pos.z - 2.4),
                        radius=5.2 * min(1.5, ps),
                        spokes=5,
                        core_rgba=(1.0, 0.95, 1.0, 0.90 * fade),
                        halo_rgba=(0.72, 0.14, 1.0, 0.86 * fade),
                    )
                )
                if self.rng.random() < 0.85:
                    self.particles.emit_burst(cur_pos, (0.82, 0.25, 1.0, 0.85), count=3, speed=8.5, start_scale=1.8 * ps, end_scale=4.2 * ps, life_range=(0.20, 0.42))
                light_sources.append((cur_pos, (0.82, 0.28, 1.0, 1.0), 4.2 * fade))

            elif g == GestureType.SOLAR_SPIRIT:
                star, corona, flare_ring, nova_dome, shock_wave = sp.sub_nodes
                if p < 0.36:
                    ft = p / 0.36
                    origin = sp.start_pos + Vec3(0, 2.0, 14.0)
                    pos = origin + (sp.target_pos + Vec3(0, 0, 3.0) - origin) * ft
                    star.setPos(pos)
                    flare_ring.setH((time_sec * 240.0) % 360.0)
                    light_sources.append((pos, (1.0, 0.82, 0.45, 1.0), 4.0 * ps))
                else:
                    if not star.isHidden():
                        star.hide()
                        nova_dome.show()
                        shock_wave.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 2.5), (1.0, 0.78, 0.32, 1.0), count=int(42 * min(2.0, ps)), speed=20.0 * ps, start_scale=2.2 * ps, end_scale=6.0 * ps)
                    et = (p - 0.36) / 0.64
                    fade = max(0.0, 1.0 - et)
                    nova_dome.setPos(sp.target_pos + Vec3(0, 0, 2.0))
                    nova_dome.setScale((1.8 + (et ** 0.55) * 7.5) * min(1.5, ps), (1.8 + (et ** 0.55) * 7.5) * min(1.5, ps), (3.5 + et * 18.0))
                    nova_dome.setShaderInput("u_intensity", float(1.45 * fade))
                    shock_wave.setPos(sp.target_pos + Vec3(0, 0, 0.6))
                    shock_wave.setScale((2.2 + et * 16.5) * min(1.65, ps))
                    shock_wave.setShaderInput("u_alpha", float(0.92 * fade))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 5.0), (1.0, 0.82, 0.45, 1.0), 3.6 * fade))

            elif g == GestureType.L_SIGN:
                # Lapse: Blue — spinning azure negative-space orb pulling debris & curses inward!
                core_b, lens_a, lens_b = sp.sub_nodes
                collapse = 1.0 if p < 0.86 else max(0.08, (1.0 - p) / 0.14)
                bob_z = math.sin(time_sec * 7.0) * 0.3
                b_center = sp.target_pos + Vec3(0, 0, 2.8 + bob_z)
                sp.current_pos = Vec3(b_center)
                core_b.setPos(b_center)
                lens_a.setPos(b_center)
                lens_b.setPos(b_center)
                core_b.setScale(collapse)
                lens_a.setScale(collapse)
                lens_b.setScale(collapse)
                lens_a.setH((time_sec * 280.0) % 360.0)
                lens_b.setH((time_sec * -240.0) % 360.0)
                if p < 0.86 and self.rng.random() < 0.78:
                    ang = self.rng.uniform(0.0, 2.0 * math.pi)
                    rim_pt = b_center + Vec3(math.cos(ang) * 8.5 * ps, math.sin(ang) * 8.5 * ps, self.rng.uniform(-1.5, 1.5))
                    self.particles.emit_burst(rim_pt, (0.18, 0.72, 1.0, 0.85), count=1, speed=1.8, start_scale=1.3, end_scale=0.25, upward_bias=0.0)
                light_sources.append((b_center, (0.15, 0.68, 1.0, 1.0), 3.4 * ps * collapse))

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
                # Dismantle: three flat crescents shear down the avenue, fanning slightly apart
                for idx, disc in enumerate(sp.sub_nodes):
                    spread = (idx - 1) * 4.2 * math.sin(p * math.pi)
                    pos = sp.start_pos + (sp.target_pos + Vec3(spread, 16.0 * p, 2.0 + (idx - 1) * 1.2) - sp.start_pos) * min(1.0, p * 1.35)
                    disc.setPos(pos)
                    disc.setHpr((idx - 1) * 12.0, 0.0, (idx - 1) * 14.0)
                    disc.setShaderInput("u_alpha", float(1.0 if p < 0.78 else (1.0 - p) / 0.22))
                    if self.rng.random() < 0.5:
                        self.particles.emit_burst(pos, (1.0, 0.15, 0.25, 0.7), count=1, speed=1.5, start_scale=0.8, end_scale=0.2, life_range=(0.15, 0.3), upward_bias=0.0)

            elif g == GestureType.CLAW_THORN:
                # Cleave: a flurry of razor-straight cuts criss-crossing the target, then a crimson spray
                if p < 0.62:
                    center = sp.target_pos + Vec3(0, 0, 2.2)
                    for _ in range(2):
                        ang = self.rng.uniform(0.0, math.pi)
                        half = Vec3(math.cos(ang) * 3.4, self.rng.uniform(-0.6, 0.6), math.sin(ang) * 3.4) * min(1.4, ps)
                        off = Vec3(self.rng.uniform(-0.8, 0.8), 0.0, self.rng.uniform(-1.0, 1.0))
                        frame_bolts.extend(
                            self.electricity.generate_fractal_arc(
                                center + off - half,
                                center + off + half,
                                generations=1,
                                chaos=0.0,
                                branch_prob=0.0,
                                base_width=0.12,
                                core_rgba=(1.0, 0.98, 0.98, 0.98),
                                halo_rgba=(1.0, 0.06, 0.18, 0.92),
                            )
                        )
                    if self.rng.random() < 0.6:
                        self.particles.emit_burst(center, (0.85, 0.03, 0.10, 0.9), count=2, speed=6.0, start_scale=0.7, end_scale=0.2, life_range=(0.2, 0.45), upward_bias=1.0)
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), (1.0, 0.12, 0.2, 1.0), 2.4 * (1.0 - p)))

            elif g == GestureType.DUAL_FIST:
                # Black Flash Barrage: each strike lands in turn — black core, crimson bloom, black lightning
                hits = sp.extra_targets if sp.extra_targets else [sp.target_pos]
                n = len(hits)
                for k, core in enumerate(sp.sub_nodes):
                    t0 = 0.08 + k * (0.70 / max(1, n))
                    lt = (p - t0) / 0.22
                    hit = hits[k] + Vec3(0, 0, 2.0)
                    if 0.0 <= lt <= 1.0:
                        if core.isHidden():
                            core.show()
                            self.particles.emit_burst(hit, (1.0, 0.06, 0.16, 0.95), count=int(16 * ps), speed=14.0, start_scale=1.6, end_scale=0.3, life_range=(0.2, 0.5))
                        core.setPos(hit)
                        core.setScale((0.8 + lt * 4.5) * min(1.4, ps))
                        core.setShaderInput("u_intensity", float(1.8 * (1.0 - lt)))
                        if lt < 0.6:
                            for b_i in range(4):
                                ang_b = self.rng.uniform(0.0, 2.0 * math.pi)
                                end_bf = hit + Vec3(math.cos(ang_b) * 7.0, math.sin(ang_b) * 4.0, self.rng.uniform(-1.0, 7.0))
                                frame_bolts.extend(
                                    self.electricity.generate_fractal_arc(
                                        hit, end_bf, generations=3, chaos=0.24, branch_prob=0.5, base_width=0.22,
                                        core_rgba=(0.02, 0.0, 0.02, 0.98),
                                        halo_rgba=(1.0, 0.05, 0.14, 0.96),
                                    )
                                )
                        light_sources.append((hit + Vec3(0, 0, 1.5), (1.0, 0.08, 0.18, 1.0), 3.6 * (1.0 - lt)))
                    elif lt > 1.0 and not core.isHidden():
                        core.hide()

            elif g == GestureType.DUAL_HORNS:
                # Piercing Blood: the line snaps out instantly, then thins and bleeds away
                core_b, sheath = sp.sub_nodes[0], sp.sub_nodes[1]
                thin = max(0.05, 1.0 - p)
                pulse = 1.0 + 0.25 * math.sin(time_sec * 60.0)
                sheath.setSx(thin * pulse)
                sheath.setSy(thin * pulse)
                core_b.setColorScale(1.0, 1.0, 1.0, thin)
                sheath.setColorScale(1.0, 1.0, 1.0, thin)
                if self.rng.random() < 0.8:
                    flat = Vec3(sp.target_pos.x - sp.start_pos.x, sp.target_pos.y - sp.start_pos.y, 0.0)
                    if flat.length() > 0.01:
                        flat.normalize()
                    along = sp.start_pos + flat * self.rng.uniform(4.0, 90.0)
                    self.particles.emit_burst(along, (0.9, 0.04, 0.12, 0.8), count=1, speed=2.5, start_scale=0.6, end_scale=0.2, life_range=(0.2, 0.4), upward_bias=-1.0)
                light_sources.append((sp.target_pos + Vec3(0, 0, 2.0), (1.0, 0.06, 0.12, 1.0), 2.6 * thin))

            elif g == GestureType.OPEN_PALM:
                ring = sp.sub_nodes[0]
                ring.setPos(0.0, 8.0 + p * 36.0, 1.5)
                ring.setP(90.0)
                ring.setScale(2.0 + p * 11.0)
                ring.setShaderInput("u_alpha", float(1.0 - p))

            elif g == GestureType.FIST:
                # JJK BLACK FLASH (Kokusen)! Pitch-black spatial core + blazing crimson-black 3D fractal lightning!
                boulder, blast = sp.sub_nodes[0], sp.sub_nodes[1]
                if p < 0.36:
                    ft = p / 0.36
                    cur_p = sp.start_pos + (sp.target_pos + Vec3(0, 0, 2.0) - sp.start_pos) * ft
                    boulder.setPos(cur_p)
                    boulder.setShaderInput("u_core_color", Vec4(1.0, 0.12, 0.22, 0.98))
                    boulder.setShaderInput("u_edge_color", Vec4(0.05, 0.0, 0.02, 0.98))
                    frame_bolts.extend(
                        self.electricity.generate_spherical_cage_arcs(
                            cur_p,
                            radius=2.2 * ps,
                            arc_count=5,
                            core_rgba=(0.02, 0.0, 0.02, 0.98),
                            halo_rgba=(1.0, 0.05, 0.14, 0.96),
                        )
                    )
                else:
                    if not boulder.isHidden():
                        boulder.hide()
                        blast.show()
                    et = (p - 0.36) / 0.64
                    fade_bf = max(0.05, 1.0 - et)
                    blast.setPos(sp.target_pos + Vec3(0, 0, 1.2))
                    blast.setScale((1.4 + et * 8.5) * min(1.5, ps))
                    blast.setShaderInput("u_core_color", Vec4(1.0, 0.10, 0.20, 0.65 * fade_bf))
                    blast.setShaderInput("u_edge_color", Vec4(0.04, 0.0, 0.02, 0.72 * fade_bf))
                    blast.setShaderInput("u_intensity", float(1.55 * fade_bf))
                    # Towering Black-Flash pitch-black & crimson lightning bolts tearing through space!
                    bf_center = sp.target_pos + Vec3(0, 0, 2.2)
                    for b_i in range(6):
                        ang_b = (b_i / 6.0) * 2.0 * math.pi + self.rng.uniform(-0.3, 0.3)
                        reach = (9.5 + et * 11.0) * min(1.5, ps)
                        end_bf = bf_center + Vec3(math.cos(ang_b) * reach, math.sin(ang_b) * reach * 0.6, self.rng.uniform(2.0, 14.0))
                        frame_bolts.extend(
                            self.electricity.generate_fractal_arc(
                                bf_center,
                                end_bf,
                                generations=4,
                                chaos=0.22,
                                branch_prob=0.65,
                                base_width=0.26 * min(1.5, ps),
                                core_rgba=(0.02, 0.0, 0.02, 0.98 * fade_bf),
                                halo_rgba=(1.0, 0.05, 0.14, 0.96 * fade_bf),
                            )
                        )
                light_sources.append((sp.target_pos + Vec3(0, 0, 4.0), (1.0, 0.08, 0.18, 1.0), 3.8 * ps * (1.0 - p * 0.5)))

            elif g == GestureType.HORNS:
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
                # Sukuna's Domain Expansion: MALEVOLENT SHRINE — relentless Cleave & Dismantle slashes across the avenue!
                wave = sp.sub_nodes[0]
                wy = 10.0 + p * 95.0
                wave.setPos(-14.0, wy, sp.target_pos.z + 2.2)
                for _ in range(4):
                    sx_a = self.rng.uniform(-11.0, 11.0)
                    sy_a = wy + self.rng.uniform(-8.0, 8.0)
                    sz_a = sp.target_pos.z + self.rng.uniform(0.5, 6.5)
                    slash_dir = Vec3(self.rng.uniform(-5.5, 5.5), self.rng.uniform(-2.0, 2.0), self.rng.uniform(-3.5, 3.5))
                    frame_bolts.extend(
                        self.electricity.generate_fractal_arc(
                            Vec3(sx_a, sy_a, sz_a) - slash_dir,
                            Vec3(sx_a, sy_a, sz_a) + slash_dir,
                            generations=2,
                            chaos=0.05,
                            branch_prob=0.0,
                            base_width=0.22,
                            core_rgba=(1.0, 0.96, 0.96, 0.95),
                            halo_rgba=(1.0, 0.06, 0.18, 0.90),
                        )
                    )
                light_sources.append((Vec3(0, wy, 4.0), (1.0, 0.12, 0.20, 1.0), 3.2))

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

            elif g == GestureType.NONE and sp.sub_nodes:
                # Transient expanding ground rune sigil
                quad = sp.sub_nodes[0]
                r0, r1 = sp.start_pos.x, sp.start_pos.y
                quad.setScale(r0 + (r1 - r0) * math.sqrt(p))
                quad.setShaderInput("u_alpha", float((1.0 - p) * 0.95))

            elif g == GestureType.THREE_FINGERS:
                # game_web ARCANE CLEAVE: Expanding crescent blade sweeping 72m + glowing ground cleft!
                arc, cleft = sp.sub_nodes[0], sp.sub_nodes[1]
                fwd = sp.target_pos - sp.start_pos
                fwd.z = 0.0
                if fwd.length() < 0.1:
                    fwd = Vec3(0.0, 1.0, 0.0)
                fwd.normalize()
                yaw = math.degrees(math.atan2(-fwd.x, fwd.y))
                blade_pos = sp.start_pos + fwd * (p * 74.0 * ps)
                blade_pos.z = max(blade_pos.z, sp.target_pos.z + 1.8)
                arc.setPos(blade_pos)
                arc.setHpr(yaw, 18.0, 16.0)
                grow = (1.0 + p * 4.8) * ps
                arc.setScale(grow)
                arc.setShaderInput("u_alpha", float(max(0.0, 1.0 - max(0.0, p - 0.65) / 0.35)))

                mid_c = sp.start_pos + fwd * (34.0 * ps)
                cleft.setPos(mid_c.x, mid_c.y, sp.target_pos.z + 0.25)
                cleft.setH(yaw)
                cleft.setShaderInput("u_alpha", float((1.0 - p) ** 1.4))
                if self.rng.random() < 0.75:
                    self.particles.emit_burst(blade_pos, (0.35, 0.88, 1.0, 0.9), count=2, speed=6.5, start_scale=0.65, end_scale=0.15)
                light_sources.append((blade_pos, (0.35, 0.88, 1.0, 1.0), 3.2 * (1.0 - p)))

            elif g == GestureType.SHAKA:
                # game_web SOLAR FIREBALL: Parabolic magma flight -> sigil & lingering ember detonation!
                orb, ring, _shell = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                if p < 0.42:
                    ft = p / 0.42
                    pos = sp.start_pos + (sp.target_pos + Vec3(0, 0, 1.4) - sp.start_pos) * ft
                    pos.z += math.sin(ft * math.pi) * 3.2
                    orb.setPos(pos)
                    if self.rng.random() < 0.85:
                        self.particles.emit_burst(pos, (1.0, 0.58, 0.12, 0.9), count=2, speed=3.8, start_scale=0.8 * ps, end_scale=0.15)
                    light_sources.append((pos, (1.0, 0.58, 0.16, 1.0), 3.0 * ps))
                else:
                    if not orb.isHidden():
                        orb.hide()
                        ring.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 1.2), (1.0, 0.58, 0.14, 1.0), count=int(28 * ps), speed=16.5 * ps, start_scale=1.6 * ps, end_scale=4.4 * ps)
                    et = (p - 0.42) / 0.58
                    ring.setPos(sp.target_pos + Vec3(0, 0, 0.24))
                    ring.setScale((1.8 + et * 10.5) * ps)
                    ring.setShaderInput("u_alpha", float(max(0.0, 1.0 - et)))
                    if self.rng.random() < 0.55:
                        ang = self.rng.uniform(0.0, 2.0 * math.pi)
                        rr = self.rng.uniform(0.0, 3.8 * ps)
                        self.particles.emit_burst(sp.target_pos + Vec3(math.cos(ang) * rr, math.sin(ang) * rr, 0.25), (1.0, 0.65, 0.18, 0.9), count=1, speed=2.0, start_scale=0.5, end_scale=0.08, upward_bias=4.2)
                    light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), (1.0, 0.58, 0.18, 1.0), 3.6 * ps * (1.0 - et)))

            elif g == GestureType.VENOM_MIASMA:
                # game_web RELATIVISTIC BLACK HOLE: Swirling accretion disk + inward particle spiral!
                core_bh, rim_bh, disk_bh, lens_bh, sig_bh = sp.sub_nodes
                open_k = min(1.0, p / 0.10)
                close_k = max(0.02, (1.0 - p) / 0.12) if p > 0.88 else 1.0
                sc_bh = open_k * close_k * (1.0 + 0.04 * math.sin(time_sec * 6.0))
                bh_pos = sp.target_pos + Vec3(0.0, 0.0, 3.0)
                sp.current_pos = Vec3(bh_pos)
                for n_bh in (core_bh, rim_bh, disk_bh, lens_bh):
                    n_bh.setScale(sc_bh)
                disk_bh.setH((time_sec * 110.0) % 360.0)
                disk_bh.setShaderInput("u_Alpha" if False else "u_alpha", float(close_k))
                lens_bh.setShaderInput("u_alpha", float(close_k * 0.72))
                sig_bh.setShaderInput("u_alpha", float(close_k * 0.85))
                if self.rng.random() < 0.85:
                    ang = self.rng.uniform(0.0, 2.0 * math.pi)
                    rim_p = bh_pos + Vec3(math.cos(ang) * 7.2, math.sin(ang) * 7.2, self.rng.uniform(-1.5, 1.5))
                    self.particles.emit_burst(rim_p, (0.75, 0.30, 1.0, 0.9), count=1, speed=2.2, start_scale=0.65, end_scale=0.1, upward_bias=0.0)
                light_sources.append((bh_pos, (0.72, 0.30, 1.0, 1.0), 3.8 * close_k))

            elif g == GestureType.ARCANE_ZENITH:
                # game_web ZENITH: Colossal Sun plummets into towering solar light pillar & shockwave!
                sun, sig, pillar, wave_r = sp.sub_nodes
                if p < 0.44:
                    ft = (p / 0.44) ** 2.4
                    sky_start = sp.target_pos + Vec3(0.0, -4.0, 28.0)
                    cur_s = sky_start + (sp.target_pos + Vec3(0.0, 0.0, 2.4) - sky_start) * ft
                    sun.setPos(cur_s)
                    sig.setShaderInput("u_alpha", 1.0)
                    if self.rng.random() < 0.9:
                        self.particles.emit_burst(cur_s, (1.0, 0.82, 0.28, 0.95), count=3, speed=6.5, start_scale=1.6 * ps, end_scale=0.25)
                    light_sources.append((cur_s, (1.0, 0.82, 0.32, 1.0), 4.6 * ps))
                else:
                    if not sun.isHidden():
                        sun.hide()
                        pillar.show()
                        wave_r.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 2.5), (1.0, 0.85, 0.35, 1.0), count=int(48 * min(1.8, ps)), speed=22.0 * ps, start_scale=2.4 * ps, end_scale=6.2 * ps, upward_bias=9.0)
                    et = (p - 0.44) / 0.56
                    fade = max(0.0, 1.0 - et)
                    pillar.setPos(sp.target_pos)
                    pillar.setScale(1.0 + et * 2.2, 1.0 + et * 2.2, 1.0 + et * 0.5)
                    pillar.setShaderInput("u_alpha", float(0.88 * fade))
                    wave_r.setPos(sp.target_pos + Vec3(0.0, 0.0, 0.65))
                    wave_r.setScale((2.5 + et * 24.0) * min(1.6, ps))
                    wave_r.setShaderInput("u_alpha", float(0.94 * fade))
                    sig.setShaderInput("u_alpha", float(fade))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 6.0), (1.0, 0.84, 0.36, 1.0), 4.8 * fade))

            elif g == GestureType.FORCE_PUSH:
                # game_web FORCE PUSH: Triple staggered rings blasting down the aim vector!
                fwd = sp.target_pos - sp.start_pos
                if fwd.length() < 0.1:
                    fwd = Vec3(0.0, 1.0, 0.0)
                fwd.normalize()
                yaw = math.degrees(math.atan2(-fwd.x, fwd.y))
                for r_i in range(3):
                    ring_p = sp.sub_nodes[r_i]
                    rp = max(0.0, min(1.0, (p - r_i * 0.10) / 0.80))
                    rpos = sp.start_pos + fwd * (1.8 + rp * 24.0 * ps)
                    ring_p.setPos(rpos)
                    ring_p.setHpr(yaw, 90.0, 0.0)
                    ring_p.setScale((1.2 + rp * 8.5) * ps)
                    ring_p.setShaderInput("u_alpha", float(max(0.0, (1.0 - rp) * 0.90)))
                sp.sub_nodes[3].setShaderInput("u_alpha", float(1.0 - p))

            elif g == GestureType.ARCANE_METEOR:
                # game_web METEOR: Flaming 3D boulder falls from sky onto warning sigil!
                rock_h, warn_sig, ring_m, _glow_m = sp.sub_nodes
                if p < 0.56:
                    ft = (p / 0.56) ** 2.0
                    sky_m = sp.target_pos + Vec3(-14.0, 16.0, 56.0)
                    cur_m = sky_m + (sp.target_pos + Vec3(0.0, 0.0, 1.2) - sky_m) * ft
                    rock_h.setPos(cur_m)
                    rock_h.setHpr((time_sec * 210.0) % 360.0, (time_sec * 165.0) % 360.0, 0.0)
                    if self.rng.random() < 0.9:
                        self.particles.emit_burst(cur_m, (1.0, 0.55, 0.12, 0.95), count=3, speed=4.8, start_scale=1.6 * ps, end_scale=0.25)
                    light_sources.append((cur_m, (1.0, 0.55, 0.16, 1.0), 3.6 * ps))
                else:
                    if not rock_h.isHidden():
                        rock_h.hide()
                        ring_m.show()
                        self.particles.emit_burst(sp.target_pos + Vec3(0, 0, 1.2), (1.0, 0.58, 0.16, 1.0), count=int(36 * ps), speed=19.0 * ps, start_scale=2.0 * ps, end_scale=5.2 * ps)
                    et = (p - 0.56) / 0.44
                    fade = max(0.0, 1.0 - et)
                    ring_m.setPos(sp.target_pos + Vec3(0.0, 0.0, 0.55))
                    ring_m.setScale((2.2 + et * 18.5) * ps)
                    ring_m.setShaderInput("u_alpha", float(0.92 * fade))
                    warn_sig.setShaderInput("u_alpha", float(fade))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 3.5), (1.0, 0.58, 0.18, 1.0), 4.0 * fade))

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
