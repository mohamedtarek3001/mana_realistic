"""3D articulated monsters, 3D camera-rigged Archmage hands/staff, and 16 GPU-lit 3D spell animations."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, List, Optional, Tuple

from panda3d.core import (
    NodePath,
    PointLight,
    TransparencyAttrib,
    Vec3,
    Vec4,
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

        # Billboarded 3D overhead health bar
        self.hp_billboard = self.root.attachNewNode("hp_billboard")
        self.hp_billboard.setPos(0.0, 0.0, 4.4 if kind == "golem" else 3.5)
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
            chest = make_box_node("chest", 2.3, 1.5, 2.4, color=(0.42, 0.44, 0.50, 1.0))
            chest.setPos(0.0, 0.0, 1.35)
            chest.reparentTo(self.body_pivot)
            head = make_box_node("head", 1.15, 1.05, 0.95, color=(0.36, 0.38, 0.44, 1.0))
            head.setPos(0.0, -0.1, 3.75)
            head.reparentTo(self.body_pivot)
            visor = make_box_node("visor", 0.85, 0.16, 0.22, color=(1.0, 0.45, 0.12, 1.0))
            visor.setLightOff(1)
            visor.setPos(0.0, -0.62, 4.12)
            visor.reparentTo(self.body_pivot)
            core = make_sphere_node("magma_core", 0.52, 8, 10, color=(1.0, 0.58, 0.14, 1.0))
            core.setLightOff(1)
            core.setPos(0.0, -0.65, 2.55)
            core.reparentTo(self.body_pivot)

            for side in (-1, 1):
                arm_h = self.body_pivot.attachNewNode(f"arm_{side}")
                arm_h.setPos(side * 1.55, 0.0, 3.35)
                arm = make_box_node("arm_mesh", 0.72, 0.72, 2.1, color=(0.38, 0.40, 0.46, 1.0))
                arm.setPos(0.0, 0.0, -1.9)
                arm.reparentTo(arm_h)
                self.parts[f"arm_{side}"] = arm_h

                leg_h = self.body_pivot.attachNewNode(f"leg_{side}")
                leg_h.setPos(side * 0.65, 0.0, 1.45)
                leg = make_box_node("leg_mesh", 0.78, 0.82, 1.45, color=(0.34, 0.36, 0.42, 1.0))
                leg.setPos(0.0, 0.0, -1.45)
                leg.reparentTo(leg_h)
                self.parts[f"leg_{side}"] = leg_h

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
            mult = 0.20
            self.ice_cage.show()
        else:
            self.ice_cage.hide()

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
        else:
            self.body_pivot.setZ(math.sin(t * 5.0) * 0.32)
            for idx, st_h in enumerate(self.parts["stalks"]):
                st_h.setP(math.sin(t * 6.0 + idx) * 22.0)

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

        # 1. Right Hand: Ornate 3D Darkwood & Gold Crystal Staff
        self.staff_pivot = self.rig.attachNewNode("staff_pivot")
        self.staff_pivot.setPos(0.88, 2.35, -0.92)
        self.staff_pivot.setHpr(8.0, 14.0, -8.0)

        shaft = make_cylinder_node("shaft", 0.065, 0.052, 1.55, slices=12, color=(0.34, 0.20, 0.12, 1.0))
        shaft.setPos(0.0, 0.0, -0.95)
        shaft.reparentTo(self.staff_pivot)

        collar = make_cylinder_node("collar", 0.095, 0.11, 0.16, slices=12, color=(0.90, 0.74, 0.26, 1.0))
        collar.setPos(0.0, 0.0, 0.52)
        collar.reparentTo(self.staff_pivot)

        # Prongs cradling crystal
        for side in (-1, 1):
            prong = make_cylinder_node("prong", 0.038, 0.018, 0.42, slices=8, color=(0.90, 0.74, 0.26, 1.0))
            prong.setPos(side * 0.08, 0.0, 0.62)
            prong.setR(side * -22.0)
            prong.reparentTo(self.staff_pivot)

        # Levitating 3D Faceted Crystal Gem
        self.crystal_np = self.staff_pivot.attachNewNode("staff_crystal")
        self.crystal_np.setPos(0.0, 0.0, 0.92)
        top_pyr = make_cylinder_node("gem_top", 0.14, 0.0, 0.24, slices=6, color=(1.0, 1.0, 1.0, 0.95))
        top_pyr.reparentTo(self.crystal_np)
        bot_pyr = make_cylinder_node("gem_bot", 0.14, 0.0, 0.20, slices=6, color=(1.0, 1.0, 1.0, 0.95))
        bot_pyr.setP(180.0)
        bot_pyr.reparentTo(self.crystal_np)
        self.crystal_np.setLightOff(1)

        # Dual Counter-Rotating 3D Holographic Charge Rings
        self.ring_outer = make_ring_disc_node("charge_ring_outer", 0.24, 0.30, slices=24, color=(1.0, 1.0, 1.0, 0.85))
        self.ring_outer.setLightOff(1)
        self.ring_outer.setPos(0.0, 0.0, 0.92)
        self.ring_outer.setP(65.0)
        self.ring_outer.reparentTo(self.staff_pivot)

        self.ring_inner = make_ring_disc_node("charge_ring_inner", 0.16, 0.20, slices=20, color=(1.0, 1.0, 1.0, 0.9))
        self.ring_inner.setLightOff(1)
        self.ring_inner.setPos(0.0, 0.0, 0.92)
        self.ring_inner.setR(55.0)
        self.ring_inner.reparentTo(self.staff_pivot)

        # Live GPU PointLight on staff crystal illuminating gauntlets & foreground
        self.staff_light = PointLight("staff_point_light")
        self.staff_light.setColor(Vec4(0.9, 0.75, 0.4, 1.0))
        self.staff_light.setAttenuation(Vec3(1.0, 0.09, 0.02))
        self.staff_light_np = self.crystal_np.attachNewNode(self.staff_light)
        render_root.setLight(self.staff_light_np)

        # 2. Left Hand: Articulated 3D Crimson & Gold Leather Spell-Weaving Gauntlet
        self.hand_pivot = self.rig.attachNewNode("left_gauntlet")
        self.hand_pivot.setPos(-0.82, 2.15, -0.78)
        self.hand_pivot.setHpr(-12.0, 18.0, 8.0)

        bracer = make_cylinder_node("bracer", 0.20, 0.16, 0.65, slices=12, color=(0.54, 0.12, 0.16, 1.0))
        bracer.setPos(0.0, 0.0, -0.58)
        bracer.reparentTo(self.hand_pivot)
        trim = make_cylinder_node("gold_trim", 0.17, 0.17, 0.08, slices=12, color=(0.92, 0.76, 0.28, 1.0))
        trim.setPos(0.0, 0.0, 0.02)
        trim.reparentTo(self.hand_pivot)

        palm = make_box_node("palm", 0.34, 0.12, 0.32, color=(0.44, 0.27, 0.16, 1.0))
        palm.setPos(0.0, 0.0, 0.06)
        palm.reparentTo(self.hand_pivot)

        self.palm_sigil = make_ring_disc_node("palm_sigil", 0.07, 0.13, slices=18, color=(1.0, 0.9, 0.5, 0.9))
        self.palm_sigil.setLightOff(1)
        self.palm_sigil.setPos(0.0, -0.08, 0.22)
        self.palm_sigil.setP(90.0)
        self.palm_sigil.reparentTo(self.hand_pivot)

        # 5 Hinged 3D Finger Joints: [thumb, index, middle, ring, pinky]
        self.finger_joints: List[NodePath] = []
        self._finger_curls: List[float] = [0.0] * 5

        # Thumb joint on right side of left hand
        th_j = self.hand_pivot.attachNewNode("finger_thumb")
        th_j.setPos(0.18, 0.0, 0.16)
        th_j.setR(-42.0)
        th_mesh = make_cylinder_node("th_seg", 0.045, 0.036, 0.24, slices=8, color=(0.48, 0.30, 0.18, 1.0))
        th_mesh.reparentTo(th_j)
        self.finger_joints.append(th_j)

        # Index, Middle, Ring, Pinky (from inner +x to outer -x)
        f_specs = [(0.12, 0.29), (0.04, 0.32), (-0.04, 0.30), (-0.12, 0.24)]
        for idx, (fx, flen) in enumerate(f_specs):
            fj = self.hand_pivot.attachNewNode(f"finger_{idx + 1}")
            fj.setPos(fx, 0.0, 0.36)
            fmesh = make_cylinder_node("f_seg", 0.042, 0.032, flen, slices=8, color=(0.48, 0.30, 0.18, 1.0))
            fmesh.reparentTo(fj)
            self.finger_joints.append(fj)

        # 3D Fusion Conduit Beam linking Left Gauntlet to Staff Crystal on 2-hand spells
        self.fusion_beam = make_cylinder_node("fusion_conduit", 0.045, 0.045, 1.0, slices=10, color=(1.0, 1.0, 1.0, 0.88))
        self.fusion_beam.setLightOff(1)
        self.fusion_beam.reparentTo(self.rig)
        self.fusion_beam.hide()

        # 3D Translucent Foreground Ward Dome when Arcane Shield is active
        self.ward_dome = make_sphere_node("ward_dome", 1.85, 12, 16, color=(0.30, 0.82, 1.0, 0.18))
        self.ward_dome.setLightOff(1)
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

        # Dual-Hand 3D Fusion Conduit
        if active_spell is not None and active_spell.is_two_handed:
            p_left = self.hand_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.25)
            p_right = self.staff_pivot.getPos(self.rig) + Vec3(0.0, 0.0, 0.92)
            diff = p_right - p_left
            length = max(0.05, diff.length())
            self.fusion_beam.show()
            self.fusion_beam.setPos(p_left)
            self.fusion_beam.lookAt(p_right)
            # Cylinder extends along +Z, so pitch -90 to align with +Y lookAt
            self.fusion_beam.setP(self.fusion_beam.getP() - 90.0)
            self.fusion_beam.setScale(1.0, 1.0, length)
            self.fusion_beam.setColorScale(*col)
        else:
            self.fusion_beam.hide()

        if shield_active:
            self.ward_dome.show()
            self.ward_dome.setH((time_sec * 35.0) % 360.0)
        else:
            self.ward_dome.hide()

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
    elapsed: float = 0.0
    impact_threshold: float = 0.42
    impact_triggered: bool = False
    on_impact: Optional[Callable[[], None]] = None
    extra_targets: List[Vec3] = field(default_factory=list)


class SpellVFXManager3D:
    """Manages 3D mesh spell animations and a dynamic GPU PointLight pool."""

    def __init__(self, render_root: NodePath) -> None:
        self.render = render_root
        self.vfx_root = render_root.attachNewNode("spells_vfx_3d")
        self.active: List[ActiveSpell3D] = []
        self.rng = random.Random(99)

        # Pool of 3 dynamic GPU PointLights illuminating the 3D terrain & monsters during spells!
        self.light_pool: List[Tuple[NodePath, PointLight]] = []
        for i in range(3):
            pl = PointLight(f"spell_dyn_light_{i}")
            pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))
            pl.setAttenuation(Vec3(1.0, 0.025, 0.0022))
            pl_np = render_root.attachNewNode(pl)
            render_root.setLight(pl_np)
            self.light_pool.append((pl_np, pl))

    def clear(self) -> None:
        for sp in self.active:
            sp.root_np.removeNode()
        self.active.clear()
        for _, pl in self.light_pool:
            pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))

    def spawn_spell_3d(
        self,
        spell: SpellSpec,
        start_pos: Vec3,
        target_pos: Vec3,
        duration: float,
        on_impact: Optional[Callable[[], None]] = None,
        extra_targets: Optional[List[Vec3]] = None,
    ) -> ActiveSpell3D:
        col = bgr_to_rgba(spell.color_bgr, 0.92)
        root = self.vfx_root.attachNewNode(f"vfx_{spell.gesture.value}")
        root.setLightOff(1)
        subs: List[NodePath] = []
        g = spell.gesture
        threshold = 0.42

        if g == GestureType.POINT:
            orb = make_sphere_node("fireball_orb", 0.95, 10, 12, color=(1.0, 0.65, 0.15, 0.96))
            orb.reparentTo(root)
            halo = make_sphere_node("fireball_halo", 1.65, 10, 12, color=(1.0, 0.35, 0.05, 0.42))
            halo.reparentTo(orb)
            ring = make_ring_disc_node("blast_ring", 0.6, 1.0, 24, color=(1.0, 0.55, 0.12, 0.85))
            ring.reparentTo(root)
            ring.hide()
            subs = [orb, ring]

        elif g == GestureType.L_SIGN:
            beam = make_cylinder_node("solar_beam", 0.55, 0.55, 1.0, slices=12, color=(1.0, 0.92, 0.35, 0.88))
            beam.reparentTo(root)
            core = make_cylinder_node("solar_core", 0.22, 0.22, 1.0, slices=10, color=(1.0, 1.0, 0.92, 0.98))
            core.reparentTo(beam)
            subs = [beam]

        elif g in (GestureType.PEACE, GestureType.DUAL_PEACE):
            pts = extra_targets if extra_targets else [target_pos]
            prev = start_pos if g == GestureType.PEACE else Vec3(target_pos.x, target_pos.y, 38.0)
            for idx, pt in enumerate(pts):
                if g == GestureType.DUAL_PEACE:
                    prev = Vec3(pt.x + self.rng.uniform(-2.0, 2.0), pt.y, 40.0)
                segs = 6
                for s_i in range(segs):
                    t0, t1 = s_i / segs, (s_i + 1) / segs
                    p0 = prev + (pt - prev) * t0
                    p1 = prev + (pt - prev) * t1
                    if 0 < s_i < segs:
                        p0 += Vec3(self.rng.uniform(-0.8, 0.8), self.rng.uniform(-0.8, 0.8), self.rng.uniform(-0.5, 0.5))
                    seg_np = self._oriented_beam(root, p0, p1, 0.28 if g == GestureType.DUAL_PEACE else 0.16, (0.45, 0.92, 1.0, 0.95))
                    subs.append(seg_np)
                prev = pt

        elif g in (GestureType.THREE_FINGERS, GestureType.FIRESTORM_FUSION):
            is_fire = g == GestureType.FIRESTORM_FUSION
            ring_col = (1.0, 0.48, 0.12, 0.82) if is_fire else (0.65, 0.96, 0.88, 0.72)
            for k in range(11):
                frac = k / 10.0
                rad = 1.2 + frac * (5.2 if is_fire else 3.8)
                rg = make_ring_disc_node(f"vortex_{k}", rad * 0.72, rad, 20, color=ring_col)
                rg.setPos(0.0, 0.0, frac * (16.0 if is_fire else 12.0))
                rg.reparentTo(root)
                subs.append(rg)

        elif g == GestureType.SHAKA:
            threshold = 0.74
            for k in range(5):
                star = make_sphere_node(f"missile_{k}", 0.52, 8, 10, color=(0.95, 0.48, 1.0, 0.95))
                star.reparentTo(root)
                subs.append(star)

        elif g == GestureType.OPEN_PALM:
            ring = make_ring_disc_node("ward_wave", 0.75, 1.0, 28, color=(0.35, 0.88, 1.0, 0.82))
            ring.reparentTo(root)
            subs = [ring]

        elif g in (GestureType.FIST, GestureType.DUAL_FIST):
            threshold = 0.42
            count = 6 if g == GestureType.DUAL_FIST else 1
            for k in range(count):
                boulder = make_sphere_node(f"meteor_{k}", 2.1 if count == 1 else 1.65, 10, 12, color=(1.0, 0.48, 0.12, 0.96))
                boulder.reparentTo(root)
                blast = make_sphere_node(f"m_blast_{k}", 1.0, 10, 12, color=(1.0, 0.62, 0.18, 0.52))
                blast.reparentTo(root)
                blast.hide()
                subs.extend([boulder, blast])

        elif g in (GestureType.HORNS, GestureType.DUAL_HORNS):
            n_spires = 12 if g == GestureType.DUAL_HORNS else 7
            span = 14.0 if g == GestureType.DUAL_HORNS else 6.5
            for k in range(n_spires):
                ox = (k - (n_spires - 1) * 0.5) * (span / max(1, n_spires - 1)) * 2.0
                oy = ((k % 3) - 1) * 2.4
                spire = make_cylinder_node(f"spire_{k}", 0.95, 0.04, 6.2 - (k % 2) * 1.4, slices=6, color=(0.62, 0.94, 1.0, 0.86))
                spire.setPos(target_pos.x + ox, target_pos.y + oy, target_pos.z - 0.5)
                spire.reparentTo(root)
                subs.append(spire)

        elif g == GestureType.THUMBS_UP:
            for k in range(10):
                orb = make_sphere_node(f"heal_{k}", 0.35, 8, 10, color=(0.38, 0.98, 0.48, 0.90))
                orb.reparentTo(root)
                subs.append(orb)

        elif g == GestureType.SPIDER:
            threshold = 0.85
            core = make_sphere_node("void_bh", 2.4, 12, 14, color=(0.08, 0.02, 0.14, 0.96))
            core.setPos(target_pos + Vec3(0, 0, 2.8))
            core.reparentTo(root)
            r1 = make_ring_disc_node("acc_1", 2.8, 5.2, 24, color=(0.88, 0.28, 0.98, 0.78))
            r1.setPos(target_pos + Vec3(0, 0, 2.8))
            r1.setP(25.0)
            r1.reparentTo(root)
            r2 = make_ring_disc_node("acc_2", 3.2, 5.8, 24, color=(0.45, 0.85, 1.0, 0.58))
            r2.setPos(target_pos + Vec3(0, 0, 2.8))
            r2.setR(-30.0)
            r2.reparentTo(root)
            subs = [core, r1, r2]

        elif g == GestureType.DUAL_PALM:
            wave = make_box_node("tidal_wall", 28.0, 2.6, 7.5, color=(0.14, 0.62, 0.96, 0.64))
            wave.reparentTo(root)
            for k in range(-6, 7):
                foam = make_sphere_node("foam", 1.25, 8, 10, color=(0.94, 0.99, 1.0, 0.88))
                foam.setPos(k * 2.2, 0.0, 7.4)
                foam.reparentTo(wave)
            subs = [wave]

        elif g == GestureType.DUAL_SPIDER:
            threshold = 0.36
            b1 = self._oriented_beam(root, start_pos + Vec3(-1.6, 0, 0), target_pos + Vec3(0, 0, 3.0), 0.28, (0.98, 0.42, 1.0, 0.92))
            b2 = self._oriented_beam(root, start_pos, target_pos + Vec3(0, 0, 3.0), 0.28, (0.38, 0.94, 1.0, 0.92))
            nova = make_sphere_node("supernova", 1.2, 14, 16, color=(1.0, 0.58, 0.98, 0.65))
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

    def update(self, dt: float, time_sec: float) -> List[ActiveSpell3D]:
        """Advance all 3D spell meshes, trigger impact callbacks, and update dynamic GPU lights."""
        light_sources: List[Tuple[Vec3, RGBA, float]] = []

        for sp in list(self.active):
            sp.elapsed += dt
            p = max(0.0, min(1.0, sp.elapsed / max(1e-4, sp.duration)))
            g = sp.gesture

            if not sp.impact_triggered and sp.on_impact is not None and p >= sp.impact_threshold:
                sp.impact_triggered = True
                sp.on_impact()

            if g == GestureType.POINT:
                orb, ring = sp.sub_nodes[0], sp.sub_nodes[1]
                if p < 0.42:
                    ft = p / 0.42
                    pos = sp.start_pos + (sp.target_pos - sp.start_pos) * ft
                    pos.z += math.sin(ft * math.pi) * 4.5 + 1.2
                    orb.setPos(pos)
                    light_sources.append((pos, sp.color_rgba, 2.2))
                else:
                    orb.hide()
                    ring.show()
                    et = (p - 0.42) / 0.58
                    ring.setPos(sp.target_pos + Vec3(0, 0, 0.45))
                    ring.setScale(1.0 + et * 9.5)
                    ring.setColorScale(1.0, 1.0, 1.0, max(0.0, 1.0 - et))
                    light_sources.append((sp.target_pos + Vec3(0, 0, 2.0), sp.color_rgba, 3.0 * (1.0 - et)))

            elif g == GestureType.L_SIGN:
                beam = sp.sub_nodes[0]
                end_p = Vec3(sp.target_pos.x, 122.0, sp.target_pos.z + 1.8)
                diff = end_p - sp.start_pos
                beam.setPos(sp.start_pos)
                beam.lookAt(end_p)
                beam.setP(beam.getP() - 90.0)
                fade = math.sin(p * math.pi)
                beam.setScale(max(0.1, fade * 1.4), max(0.1, fade * 1.4), max(1.0, diff.length()))
                light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), sp.color_rgba, 2.6 * fade))

            elif g in (GestureType.PEACE, GestureType.DUAL_PEACE):
                fade = max(0.05, 1.0 - p)
                sp.root_np.setColorScale(1.0, 1.0, 1.0, fade)
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), sp.color_rgba, 2.8 * fade))

            elif g in (GestureType.THREE_FINGERS, GestureType.FIRESTORM_FUSION):
                cur_y = sp.target_pos.y + p * 18.0
                sp.root_np.setPos(sp.target_pos.x, cur_y, sp.target_pos.z)
                for idx, rg in enumerate(sp.sub_nodes):
                    rg.setH((time_sec * 380.0 + idx * 32.0) % 360.0)
                    rg.setX(math.sin(time_sec * 10.0 + idx * 0.6) * 0.7)
                light_sources.append((Vec3(sp.target_pos.x, cur_y, sp.target_pos.z + 4.0), sp.color_rgba, 2.5))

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
                light_sources.append((sp.target_pos + Vec3(0, 0, 2.5), sp.color_rgba, 1.8))

            elif g == GestureType.OPEN_PALM:
                ring = sp.sub_nodes[0]
                ring.setPos(0.0, 8.0 + p * 36.0, 1.5)
                ring.setP(90.0)
                ring.setScale(2.0 + p * 11.0)
                ring.setColorScale(1.0, 1.0, 1.0, 1.0 - p)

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
                        boulder.setPos(sky_start + (tgt - sky_start) * ft)
                        boulder.setHpr(time_sec * 220, time_sec * 180, 0)
                    else:
                        boulder.hide()
                        blast.show()
                        et = (p - 0.42) / 0.58
                        blast.setPos(tgt + Vec3(0, 0, 0.5))
                        blast.setScale(1.5 + et * 11.5)
                        blast.setColorScale(1.0, 1.0, 1.0, max(0.0, 1.0 - et))
                light_sources.append((sp.target_pos + Vec3(0, 0, 4.0), sp.color_rgba, 3.2))

            elif g in (GestureType.HORNS, GestureType.DUAL_HORNS):
                grow = min(1.0, p / 0.25) * (1.0 if p < 0.75 else (1.0 - p) / 0.25)
                for spire in sp.sub_nodes:
                    spire.setScale(1.0, 1.0, max(0.02, grow))
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), sp.color_rgba, 2.2 * grow))

            elif g == GestureType.THUMBS_UP:
                for k, orb in enumerate(sp.sub_nodes):
                    ang = time_sec * 5.5 + k * 0.65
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
                light_sources.append((sp.target_pos + Vec3(0, 0, 3.0), sp.color_rgba, 2.8))

            elif g == GestureType.DUAL_PALM:
                wave = sp.sub_nodes[0]
                wy = 10.0 + p * 95.0
                wave.setPos(0.0, wy, sp.target_pos.z)
                light_sources.append((Vec3(0, wy, 4.0), sp.color_rgba, 2.4))

            elif g == GestureType.DUAL_SPIDER:
                b1, b2, nova = sp.sub_nodes[0], sp.sub_nodes[1], sp.sub_nodes[2]
                if p < 0.36:
                    nova.setScale(0.5 + (p / 0.36) * 2.5)
                else:
                    b1.hide()
                    b2.hide()
                    st = (p - 0.36) / 0.64
                    nova.setScale(2.5 + st * 26.0)
                    nova.setColorScale(1.0, 1.0, 1.0, max(0.0, 1.0 - st))
                light_sources.append((sp.target_pos + Vec3(0, 0, 4.0), sp.color_rgba, 3.6))

            if sp.elapsed >= sp.duration:
                sp.root_np.removeNode()
                self.active.remove(sp)

        # Assign brightest active spells to GPU PointLight pool
        for i, (pl_np, pl) in enumerate(self.light_pool):
            if i < len(light_sources):
                pos, col, intensity = light_sources[i]
                pl_np.setPos(pos)
                pl.setColor(Vec4(col[0] * intensity, col[1] * intensity, col[2] * intensity, 1.0))
            else:
                pl.setColor(Vec4(0.0, 0.0, 0.0, 1.0))

        return self.active
