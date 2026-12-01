"""Ten Shadows shikigami summons: Divine General Mahoraga, Divine Dogs (White & Black) and Nue."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, List, Optional

from panda3d.core import NodePath, Vec3

from spellcaster.hd_shaders import HDAssetLibrary, apply_energy_flow_shader, apply_plasma_orb_shader
from spellcaster.mesh_builder import (
    DeformableHighlandTerrain,
    make_box_node,
    make_cylinder_node,
    make_ring_disc_node,
    make_sphere_node,
)

SlamCallback = Callable[[float, float, float], None]
BiteCallback = Callable[[float, float], None]


@dataclass
class _Summon:
    kind: str
    root: NodePath
    age: float = 0.0
    duration: float = 3.0
    parts: dict = field(default_factory=dict)
    start: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    target: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    lane_x: float = 0.0
    slams_done: int = 0
    bite_timer: float = 0.0
    on_slam: Optional[SlamCallback] = None
    on_bite: Optional[BiteCallback] = None


class ShikigamiSummons3D:
    """Builds and animates Megumi's shikigami as lit 3D models with shadow-pool entrances."""

    def __init__(self, render_root: NodePath, terrain: DeformableHighlandTerrain, particles, rng_seed: int = 10) -> None:
        self.render = render_root
        self.terrain = terrain
        self.particles = particles
        self.assets = HDAssetLibrary.get()
        self.rng = random.Random(rng_seed)
        self.root = render_root.attachNewNode("shikigami_root")
        self.active: List[_Summon] = []

    def clear(self) -> None:
        for s in self.active:
            s.root.removeNode()
        self.active.clear()

    # ------------------------------------------------------------- helpers
    def _shadow_pool(self, parent: NodePath, radius: float) -> NodePath:
        pool = make_ring_disc_node("shadow_pool", 0.0, radius, slices=36, color=(0.02, 0.01, 0.04, 0.88))
        pool.setLightOff(1)
        pool.setDepthWrite(False)
        pool.setZ(0.12)
        pool.reparentTo(parent)
        rim = make_ring_disc_node("shadow_rim", radius * 0.92, radius * 1.05, slices=36, color=(0.45, 0.20, 0.85, 0.85))
        apply_energy_flow_shader(rim, (0.55, 0.30, 1.0, 1.0), (0.05, 0.02, 0.12, 1.0), alpha=0.8, additive=True)
        rim.setZ(0.14)
        rim.reparentTo(parent)
        return pool

    def _lit(self, np_: NodePath, mat: str = "stone") -> NodePath:
        np_.setMaterial(self.assets.materials[mat])
        return np_

    # ------------------------------------------------------------ Mahoraga
    def summon_mahoraga(self, target: Vec3, on_slam: SlamCallback) -> None:
        wy = min(64.0, max(30.0, target.y + 6.0))
        wx = max(-8.0, min(8.0, target.x))
        gz = self.terrain.get_height_at(wx, wy)
        root = self.root.attachNewNode("mahoraga")
        root.setPos(wx, wy, gz)  # Unrotated Panda models already face the camera (-Y)
        root.setScale(1.25)
        pool = self._shadow_pool(root, 6.5)
        body = root.attachNewNode("body")
        body.setZ(-11.0)

        white = (0.84, 0.82, 0.80, 1.0)
        dark = (0.08, 0.08, 0.11, 1.0)
        gold = (0.98, 0.78, 0.26, 1.0)
        for side in (-1.0, 1.0):
            leg = self._lit(make_cylinder_node("leg", 0.75, 0.55, 4.4, slices=14, color=white))
            leg.setPos(side * 1.1, 0.0, 0.0)
            leg.reparentTo(body)
        skirt = self._lit(make_cylinder_node("hakama", 2.3, 1.6, 2.4, slices=16, color=dark), "leather")
        skirt.setPos(0.0, 0.0, 3.0)
        skirt.reparentTo(body)
        torso = self._lit(make_box_node("torso", 3.2, 1.8, 3.6, color=white))
        torso.setPos(0.0, 0.0, 5.0)
        torso.reparentTo(body)
        for side in (-1.0, 1.0):
            pec = self._lit(make_sphere_node("pec", 0.9, 12, 14, color=white))
            pec.setScale(1.0, 0.55, 0.75)
            pec.setPos(side * 0.75, -0.85, 7.6)
            pec.reparentTo(body)
        neck = self._lit(make_cylinder_node("neck", 0.6, 0.5, 0.9, slices=12, color=white))
        neck.setPos(0.0, 0.0, 8.5)
        neck.reparentTo(body)
        head = self._lit(make_sphere_node("head", 0.95, 14, 16, color=white))
        head.setScale(0.9, 1.0, 1.15)
        head.setPos(0.0, 0.0, 9.9)
        head.reparentTo(body)
        # Head wings (Mahoraga's feathered crown) — fold outward from the temples
        for side in (-1.0, 1.0):
            for k in range(3):
                wing = self._lit(make_box_node("head_wing", 0.18, 1.5 - k * 0.3, 0.45, color=(0.96, 0.95, 0.92, 1.0)))
                wing.setPos(side * (0.95 + k * 0.05), 0.2, 9.6 + k * 0.42)
                wing.setR(side * (55.0 + k * 12.0))
                wing.reparentTo(body)
        for side in (-1.0, 1.0):
            eye = make_sphere_node("eye", 0.13, 8, 10, color=(1.0, 0.95, 0.75, 1.0))
            eye.setLightOff(1)
            eye.setPos(side * 0.32, -0.86, 10.05)
            eye.reparentTo(body)

        # Eight-Handled Dharma Wheel floating above the head
        wheel = body.attachNewNode("dharma_wheel")
        wheel.setPos(0.0, 0.0, 12.4)
        rim = self._lit(make_ring_disc_node("wheel_rim", 1.55, 1.85, slices=40, color=gold), "gold")
        rim.setP(90.0)
        rim.reparentTo(wheel)
        hub = self._lit(make_sphere_node("wheel_hub", 0.35, 10, 12, color=gold), "gold")
        hub.reparentTo(wheel)
        for k in range(8):
            spoke = wheel.attachNewNode("spoke")
            spoke.setR(k * 45.0)
            bar = self._lit(make_box_node("spoke_bar", 0.12, 0.12, 1.6, color=gold), "gold")
            bar.reparentTo(spoke)
            knob = self._lit(make_sphere_node("handle", 0.22, 8, 10, color=gold), "gold")
            knob.setZ(2.15)
            knob.reparentTo(spoke)

        # Left arm hanging, right arm = Sword of Extermination (raised, then slammed)
        l_arm = self._lit(make_cylinder_node("l_arm", 0.55, 0.45, 3.6, slices=12, color=white))
        l_arm.setPos(-2.0, 0.0, 4.0)
        l_arm.setR(12.0)
        l_arm.reparentTo(body)
        shoulder = body.attachNewNode("sword_shoulder")
        shoulder.setPos(2.0, 0.0, 7.6)
        upper = self._lit(make_cylinder_node("r_arm", 0.6, 0.48, 3.4, slices=12, color=white))
        upper.setP(180.0)
        upper.reparentTo(shoulder)
        blade = make_box_node("extermination_blade", 0.55, 0.22, 7.5, color=(0.95, 0.96, 1.0, 1.0))
        apply_energy_flow_shader(blade, (1.0, 0.98, 0.85, 1.0), (0.55, 0.85, 1.0, 1.0), alpha=0.95, additive=True)
        blade.setPos(0.0, 0.0, -3.2)
        blade.setP(180.0)
        blade.reparentTo(shoulder)
        blade_core = make_box_node("blade_core", 0.22, 0.2, 7.3, color=(1.0, 1.0, 0.95, 1.0))
        blade_core.setLightOff(1)
        blade_core.setPos(0.0, 0.0, -3.3)
        blade_core.setP(180.0)
        blade_core.reparentTo(shoulder)

        self.particles.emit_burst(Vec3(wx, wy, gz + 1.0), (0.45, 0.25, 0.95, 0.9), count=26, speed=10.0, start_scale=2.4, end_scale=0.4, life_range=(0.4, 0.9), upward_bias=6.0)
        self.active.append(
            _Summon(
                kind="mahoraga", root=root, duration=4.4, target=Vec3(target),
                parts={"body": body, "wheel": wheel, "shoulder": shoulder, "pool": pool},
                on_slam=on_slam,
            )
        )

    def _update_mahoraga(self, s: _Summon, dt: float, time_sec: float) -> None:
        body, wheel, shoulder = s.parts["body"], s.parts["wheel"], s.parts["shoulder"]
        rise = min(1.0, s.age / 0.7)
        sink = max(0.0, (s.age - (s.duration - 0.6)) / 0.6)
        body.setZ(-11.0 * (1.0 - rise) ** 2 - 11.0 * sink ** 2)
        # Three slams at 1.0s, 1.9s, 2.8s: raise sword overhead, then chop toward the sorcerer
        slam_times = (1.0, 1.9, 2.8)
        swing = 30.0
        for i, ts in enumerate(slam_times):
            if ts - 0.55 <= s.age < ts:
                swing = 30.0 + 150.0 * ((s.age - (ts - 0.55)) / 0.55)  # wind-up overhead
            elif ts <= s.age < ts + 0.12:
                swing = 180.0 - 170.0 * ((s.age - ts) / 0.12)  # chop
            elif ts + 0.12 <= s.age < ts + 0.35:
                swing = 10.0
            if s.slams_done == i and s.age >= ts + 0.1:
                s.slams_done += 1
                offsets = (0.0, -7.0, 7.0)
                tx = s.target.x + offsets[i]
                ty = max(14.0, s.target.y - 2.0 + i * 1.5)
                if s.on_slam is not None:
                    s.on_slam(tx, ty, 1.0 + 0.25 * i)
        shoulder.setP(-swing)
        # Wheel turns one notch after every adaptation (each slam)
        goal_r = s.slams_done * 45.0
        cur_r = wheel.getR()
        wheel.setR(cur_r + (goal_r - cur_r) * min(1.0, dt * 10.0))
        wheel.setH(math.sin(time_sec * 1.3) * 6.0)

    # --------------------------------------------------------- Divine Dogs
    def summon_divine_dogs(self, on_bite: BiteCallback) -> None:
        for lane, col, eye in ((-2.6, (0.94, 0.94, 0.96, 1.0), (0.35, 0.85, 1.0, 1.0)), (2.6, (0.07, 0.07, 0.09, 1.0), (1.0, 0.25, 0.25, 1.0))):
            y0 = 12.0
            x0 = DeformableHighlandTerrain.road_center_x(y0) + lane
            root = self.root.attachNewNode("divine_dog")
            root.setPos(x0, y0, self.terrain.get_height_at(x0, y0))
            pool_holder = self.root.attachNewNode("dog_pool")
            pool_holder.setPos(root.getPos())
            self._shadow_pool(pool_holder, 2.8)
            body = root.attachNewNode("dog_body")
            torso = self._lit(make_cylinder_node("dog_torso", 0.9, 0.75, 3.4, slices=14, color=col), "leather")
            torso.setP(90.0)
            torso.setPos(0.0, 1.7, 1.9)
            torso.reparentTo(body)
            chest = self._lit(make_sphere_node("dog_chest", 1.0, 12, 14, color=col), "leather")
            chest.setScale(0.95, 1.0, 1.05)
            chest.setPos(0.0, 1.5, 2.1)
            chest.reparentTo(body)
            head = body.attachNewNode("dog_head")
            head.setPos(0.0, 2.5, 3.0)
            skull = self._lit(make_sphere_node("skull", 0.72, 12, 14, color=col), "leather")
            skull.reparentTo(head)
            snout = self._lit(make_cylinder_node("snout", 0.42, 0.22, 1.2, slices=10, color=col), "leather")
            snout.setP(-90.0)
            snout.setPos(0.0, 0.4, -0.15)
            snout.reparentTo(head)
            for side in (-1.0, 1.0):
                ear = self._lit(make_cylinder_node("ear", 0.22, 0.0, 0.8, slices=6, color=col), "leather")
                ear.setPos(side * 0.38, -0.1, 0.5)
                ear.setR(side * 14.0)
                ear.reparentTo(head)
                e = make_sphere_node("eye", 0.11, 8, 10, color=eye)
                e.setLightOff(1)
                e.setPos(side * 0.3, 0.55, 0.18)
                e.reparentTo(head)
            legs = []
            for lx, ly in ((-0.55, 1.4), (0.55, 1.4), (-0.55, -1.5), (0.55, -1.5)):
                hip = body.attachNewNode("hip")
                hip.setPos(lx, ly, 1.9)
                leg = self._lit(make_cylinder_node("leg", 0.26, 0.18, 1.9, slices=8, color=col), "leather")
                leg.setP(180.0)
                leg.reparentTo(hip)
                legs.append(hip)
            tail = self._lit(make_cylinder_node("tail", 0.22, 0.05, 1.6, slices=8, color=col), "leather")
            tail.setPos(0.0, -1.8, 2.3)
            tail.setP(50.0)
            tail.reparentTo(body)
            self.active.append(
                _Summon(
                    kind="dog", root=root, duration=2.6, lane_x=lane,
                    start=Vec3(x0, y0, 0), parts={"body": body, "legs": legs, "head": head, "pool": pool_holder},
                    on_bite=on_bite,
                )
            )

    def _update_dog(self, s: _Summon, dt: float, time_sec: float) -> None:
        t = s.age / s.duration
        emerge = min(1.0, s.age / 0.35)
        y = s.start.y + (112.0 - s.start.y) * max(0.0, (s.age - 0.25) / (s.duration - 0.25)) ** 1.15
        x = DeformableHighlandTerrain.road_center_x(y) + s.lane_x
        gz = self.terrain.get_height_at(x, y)
        gallop = time_sec * 15.0 + (0.0 if s.lane_x < 0 else 1.7)
        s.root.setPos(x, y, gz - 3.5 * (1.0 - emerge) + abs(math.sin(gallop)) * 0.9)
        s.root.setH(math.degrees(math.atan2(-(5.6 * 0.044 * math.cos(y * 0.044 - 0.25)), 1.0)))
        body = s.parts["body"]
        body.setP(math.sin(gallop) * 7.0)
        for i, hip in enumerate(s.parts["legs"]):
            phase = gallop + (0.0 if i < 2 else math.pi)
            hip.setP(math.sin(phase) * 38.0)
        s.parts["head"].setP(math.sin(gallop * 2.0) * 5.0)
        if t > 0.85:
            fade = max(0.0, 1.0 - (t - 0.85) / 0.15)
            s.root.setScale(max(0.01, fade))
        s.bite_timer -= dt
        if s.bite_timer <= 0.0 and s.age > 0.3:
            s.bite_timer = 0.14
            if s.on_bite is not None:
                s.on_bite(x, y)
            self.particles.emit_burst(Vec3(x, y, gz + 0.4), (0.35, 0.30, 0.35, 0.7), count=2, speed=4.0, start_scale=1.4, end_scale=0.3, life_range=(0.25, 0.5), upward_bias=1.5)

    # ---------------------------------------------------------------- Nue
    def summon_nue(self, target: Vec3) -> None:
        root = self.root.attachNewNode("nue")
        black = (0.06, 0.05, 0.08, 1.0)
        body = self._lit(make_sphere_node("nue_body", 1.0, 12, 14, color=black), "leather")
        body.setScale(1.0, 1.9, 0.9)
        body.reparentTo(root)
        mask = make_sphere_node("nue_mask", 0.62, 12, 14, color=(0.95, 0.94, 0.90, 1.0))
        mask.setPos(0.0, 1.9, 0.25)
        mask.setScale(1.0, 0.8, 1.0)
        mask.reparentTo(root)
        for side in (-1.0, 1.0):
            e = make_sphere_node("nue_eye", 0.12, 8, 10, color=(1.0, 0.85, 0.2, 1.0))
            e.setLightOff(1)
            e.setPos(side * 0.24, 2.35, 0.32)
            e.reparentTo(root)
        wings = []
        for side in (-1.0, 1.0):
            hinge = root.attachNewNode("wing_hinge")
            hinge.setPos(side * 0.8, 0.2, 0.3)
            for k in range(4):
                feather = self._lit(make_box_node("feather", 2.0, 0.9 - k * 0.12, 0.10, color=(0.10, 0.08, 0.14, 1.0)), "leather")
                feather.setPos(side * (1.0 + k * 1.6), -k * 0.25, 0.0)
                feather.reparentTo(hinge)
            wings.append((hinge, side))
        start = Vec3(target.x * 0.3, 6.0, 15.0)
        root.setPos(start)
        self.active.append(_Summon(kind="nue", root=root, duration=1.35, start=start, target=Vec3(target), parts={"wings": wings}))

    def _update_nue(self, s: _Summon, dt: float, time_sec: float) -> None:
        t = min(1.0, s.age / s.duration)
        dive = s.target + Vec3(0.0, 0.0, 5.0)
        if t < 0.55:
            k = t / 0.55
            pos = s.start + (dive - s.start) * (k * k)
        else:
            k = (t - 0.55) / 0.45
            pos = dive + Vec3(0.0, 18.0 * k, 22.0 * k * k)
        s.root.setPos(pos)
        s.root.setP(-25.0 if t < 0.55 else 35.0)
        flap = math.sin(time_sec * 18.0) * 35.0
        for hinge, side in s.parts["wings"]:
            hinge.setR(side * flap)
        if t > 0.9:
            s.root.setScale(max(0.01, (1.0 - t) * 10.0))

    # -------------------------------------------------------------- update
    def update(self, dt: float, time_sec: float) -> None:
        for s in list(self.active):
            s.age += dt
            if s.kind == "mahoraga":
                self._update_mahoraga(s, dt, time_sec)
                s.parts["pool"].setScale(max(0.01, 1.0 - max(0.0, s.age - (s.duration - 0.5)) * 2.0))
            elif s.kind == "dog":
                self._update_dog(s, dt, time_sec)
                pool = s.parts["pool"]
                pool.setScale(max(0.01, 1.0 - s.age * 1.4))
            elif s.kind == "nue":
                self._update_nue(s, dt, time_sec)
            if s.age >= s.duration:
                if "pool" in s.parts and s.kind == "dog":
                    s.parts["pool"].removeNode()
                s.root.removeNode()
                self.active.remove(s)
