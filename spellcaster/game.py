"""AR webcam spell-casting game engine, visual effects, enemies, and HUD."""

from contextlib import ExitStack
from dataclasses import dataclass, field
import math
import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from spellcaster.gesture_detector import HandDetection, HandGestureDetector
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellCategory, SpellSpec


@dataclass
class Enemy:
    x: float
    y: float
    vx: float
    vy: float
    hp: float
    max_hp: float
    speed: float
    radius: int
    name: str
    color_bgr: Tuple[int, int, int]
    damage: float
    score_value: int
    frozen_timer: float = 0.0
    hit_flash: float = 0.0


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    size: float
    color_bgr: Tuple[int, int, int]


@dataclass
class Projectile:
    x: float
    y: float
    target_x: float
    target_y: float
    vx: float
    vy: float
    speed: float
    damage: float
    blast_radius: float
    color_bgr: Tuple[int, int, int]
    life: float = 1.6


@dataclass
class RingEffect:
    x: float
    y: float
    max_radius: float
    color_bgr: Tuple[int, int, int]
    duration: float
    elapsed: float = 0.0
    thickness: int = 3


@dataclass
class LightningBolt:
    points: List[Tuple[int, int]]
    color_bgr: Tuple[int, int, int]
    life: float = 0.28
    max_life: float = 0.28


@dataclass
class SingularityZone:
    x: float
    y: float
    radius: float
    dps: float
    remaining: float = 2.0
    duration: float = 2.0


@dataclass
class FloatingText:
    text: str
    x: float
    y: float
    color_bgr: Tuple[int, int, int]
    life: float = 0.9
    max_life: float = 0.9


DEMO_KEY_MAP: Dict[int, GestureType] = {
    ord("1"): GestureType.POINT,
    ord("2"): GestureType.PEACE,
    ord("3"): GestureType.OPEN_PALM,
    ord("4"): GestureType.FIST,
    ord("5"): GestureType.HORNS,
    ord("6"): GestureType.THUMBS_UP,
    ord("7"): GestureType.SPIDER,
}


class SpellCasterGame:
    """Real-time AR spell-casting game driven by hand gesture categorization."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        rng_seed: Optional[int] = None,
        *,
        spawn_enemies: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(rng_seed)
        self.spawn_enemies = spawn_enemies

        self.show_spellbook: bool = True
        self.phase_rad: float = 0.0
        self.reset()

    @property
    def crystal_pos(self) -> Tuple[int, int]:
        return (self.width // 2, self.height - 54)

    def reset(self) -> None:
        self.hp: float = 100.0
        self.max_hp: float = 100.0
        self.mana: float = 100.0
        self.max_mana: float = 100.0
        self.mana_regen_per_sec: float = 10.5

        self.score: int = 0
        self.wave: int = 1
        self.kills: int = 0
        self.game_over: bool = False

        self.shield_timer: float = 0.0
        self.cooldowns: Dict[GestureType, float] = {g: 0.0 for g in SPELLS_BY_GESTURE}

        self.charging_gesture: GestureType = GestureType.NONE
        self.charge_elapsed: float = 0.0

        self.enemies: List[Enemy] = []
        self.particles: List[Particle] = []
        self.projectiles: List[Projectile] = []
        self.rings: List[RingEffect] = []
        self.bolts: List[LightningBolt] = []
        self.singularities: List[SingularityZone] = []
        self.floating_texts: List[FloatingText] = []

        self.spawn_timer: float = 0.8
        self.last_cast_banner: Tuple[str, Tuple[int, int, int], float] = ("", (255, 255, 255), 0.0)

    def get_charge_ratio(self, detection: Optional[HandDetection]) -> float:
        if detection is None or detection.spell is None:
            return 0.0
        if detection.spell.gesture != self.charging_gesture:
            return 0.0
        return min(1.0, self.charge_elapsed / max(0.05, detection.spell.charge_time))

    def step(self, dt: float, detection: Optional[HandDetection]) -> Optional[SpellSpec]:
        """Advance game simulation by `dt` seconds. Returns `SpellSpec` if a spell was cast this tick."""
        dt = max(0.0, min(dt, 0.1))
        self.phase_rad = (self.phase_rad + dt * 2.6) % (2.0 * math.pi)

        if self.game_over:
            self._update_particles_and_fx(dt)
            return None

        # Regenerate mana and tick timers
        self.mana = min(self.max_mana, self.mana + self.mana_regen_per_sec * dt)
        self.shield_timer = max(0.0, self.shield_timer - dt)
        for g in self.cooldowns:
            self.cooldowns[g] = max(0.0, self.cooldowns[g] - dt)

        if self.last_cast_banner[2] > 0:
            txt, col, rem = self.last_cast_banner
            self.last_cast_banner = (txt, col, max(0.0, rem - dt))

        cast_spell = self._handle_gesture_casting(dt, detection)
        self._update_spawning(dt)
        self._update_projectiles(dt)
        self._update_singularities(dt)
        self._update_enemies(dt)
        self._update_particles_and_fx(dt)

        if self.hp <= 0.0:
            self.hp = 0.0
            self.game_over = True

        return cast_spell

    def _handle_gesture_casting(
        self,
        dt: float,
        detection: Optional[HandDetection],
    ) -> Optional[SpellSpec]:
        if detection is None or detection.spell is None:
            self.charging_gesture = GestureType.NONE
            self.charge_elapsed = 0.0
            return None

        gesture = detection.spell.gesture
        spell = detection.spell

        if gesture != self.charging_gesture:
            self.charging_gesture = gesture
            self.charge_elapsed = 0.0

        # Only charge when off cooldown and sufficient mana
        if self.cooldowns[gesture] > 0.0 or self.mana < spell.mana_cost:
            self.charge_elapsed = max(0.0, self.charge_elapsed - dt * 0.5)
            return None

        self.charge_elapsed += dt
        if self.charge_elapsed >= spell.charge_time:
            self.charge_elapsed = 0.0
            self._execute_spell(spell, detection)
            return spell
        return None

    def _execute_spell(self, spell: SpellSpec, detection: HandDetection) -> None:
        self.mana = max(0.0, self.mana - spell.mana_cost)
        self.cooldowns[spell.gesture] = spell.cooldown
        ax, ay = detection.aim_point
        px, py = detection.palm_center

        self.last_cast_banner = (
            f"{spell.spell_name.upper()} [{spell.category.value}]",
            spell.color_bgr,
            1.25,
        )

        if spell.gesture == GestureType.POINT:
            # Fireball: launch from palm toward closest enemy near aim, or toward aim point directly
            target = self._find_nearest_enemy(ax, ay, max_dist=220.0)
            tx, ty = (target.x, target.y) if target else (float(ax), float(ay))
            dx, dy = tx - px, ty - py
            dist = math.hypot(dx, dy)
            if dist < 12.0:
                dx, dy, dist = 0.0, -1.0, 1.0
            speed = 820.0
            self.projectiles.append(
                Projectile(
                    x=float(px),
                    y=float(py),
                    target_x=tx,
                    target_y=ty,
                    vx=(dx / dist) * speed,
                    vy=(dy / dist) * speed,
                    speed=speed,
                    damage=spell.damage,
                    blast_radius=spell.radius,
                    color_bgr=spell.color_bgr,
                )
            )
            self._burst_particles(px, py, spell.color_bgr, count=14, speed=180.0)

        elif spell.gesture == GestureType.PEACE:
            # Chain Lightning: jump across up to 3 enemies starting near aim
            candidates = sorted(
                self.enemies,
                key=lambda e: math.hypot(e.x - ax, e.y - ay),
            )
            in_range = [e for e in candidates if math.hypot(e.x - ax, e.y - ay) <= spell.radius]
            if not in_range:
                # Visual crackle at aim even if missed
                end_pt = (ax + self.rng.randint(-45, 45), max(40, ay - 90))
                self.bolts.append(
                    LightningBolt(
                        points=self._jagged_line((px, py), end_pt, segments=6),
                        color_bgr=spell.color_bgr,
                    )
                )
            else:
                chain = in_range[:3]
                prev_pt = (ax, ay)
                for idx, enemy in enumerate(chain):
                    cur_pt = (int(round(enemy.x)), int(round(enemy.y)))
                    self.bolts.append(
                        LightningBolt(
                            points=self._jagged_line(prev_pt, cur_pt, segments=7),
                            color_bgr=spell.color_bgr,
                        )
                    )
                    falloff = 1.0 - idx * 0.15
                    self._damage_enemy(enemy, spell.damage * falloff, spell.color_bgr)
                    prev_pt = cur_pt

        elif spell.gesture == GestureType.OPEN_PALM:
            # Arcane Shield: protect crystal + shockwave knockback around palm and crystal
            self.shield_timer = 3.0
            cx, cy = self.crystal_pos
            self.rings.append(RingEffect(px, py, spell.radius, spell.color_bgr, duration=0.45, thickness=4))
            self.rings.append(RingEffect(cx, cy, 130.0, spell.color_bgr, duration=0.55, thickness=3))
            for enemy in self.enemies:
                for ox, oy, rad in ((px, py, spell.radius), (cx, cy, 150.0)):
                    d = math.hypot(enemy.x - ox, enemy.y - oy)
                    if d <= rad:
                        nx = (enemy.x - ox) / max(d, 1.0)
                        ny = (enemy.y - oy) / max(d, 1.0)
                        enemy.x += nx * 65.0
                        enemy.y += ny * 65.0
                        self._damage_enemy(enemy, spell.damage, spell.color_bgr)
            self.floating_texts.append(FloatingText("SHIELD UP!", cx - 45, cy - 55, spell.color_bgr))

        elif spell.gesture == GestureType.FIST:
            # Meteor Slam: heavy AoE blast around fist
            self.rings.append(RingEffect(ax, ay, spell.radius, spell.color_bgr, duration=0.48, thickness=6))
            self.rings.append(RingEffect(ax, ay, spell.radius * 0.65, (80, 230, 255), duration=0.35, thickness=3))
            self._burst_particles(ax, ay, spell.color_bgr, count=36, speed=320.0)
            for enemy in list(self.enemies):
                if math.hypot(enemy.x - ax, enemy.y - ay) <= spell.radius:
                    self._damage_enemy(enemy, spell.damage, spell.color_bgr)

        elif spell.gesture == GestureType.HORNS:
            # Frost Nova: freeze + chill enemies in radius
            self.rings.append(RingEffect(ax, ay, spell.radius, spell.color_bgr, duration=0.55, thickness=4))
            self._burst_particles(ax, ay, spell.color_bgr, count=28, speed=240.0)
            for enemy in list(self.enemies):
                if math.hypot(enemy.x - ax, enemy.y - ay) <= spell.radius:
                    enemy.frozen_timer = max(enemy.frozen_timer, 3.6)
                    self._damage_enemy(enemy, spell.damage, spell.color_bgr)
                    self.floating_texts.append(
                        FloatingText("FROZEN", enemy.x - 28, enemy.y - enemy.radius - 10, spell.color_bgr)
                    )

        elif spell.gesture == GestureType.THUMBS_UP:
            # Nature's Blessing: heal HP and grant bonus mana
            heal_amt = 25.0
            mana_bonus = 24.0
            self.hp = min(self.max_hp, self.hp + heal_amt)
            self.mana = min(self.max_mana, self.mana + mana_bonus)
            self.rings.append(RingEffect(px, py, spell.radius, spell.color_bgr, duration=0.60, thickness=3))
            self._burst_particles(px, py, spell.color_bgr, count=26, speed=170.0)
            self.floating_texts.append(
                FloatingText(f"+{int(heal_amt)} HP  +{int(mana_bonus)} MP", px - 60, py - 35, spell.color_bgr)
            )

        elif spell.gesture == GestureType.SPIDER:
            # Void Singularity: gravity well pulling enemies inward + heavy burst
            self.singularities.append(
                SingularityZone(
                    x=float(ax),
                    y=float(ay),
                    radius=spell.radius,
                    dps=spell.damage * 0.55,
                    remaining=2.1,
                    duration=2.1,
                )
            )
            self.rings.append(RingEffect(ax, ay, spell.radius, spell.color_bgr, duration=0.65, thickness=4))
            self._burst_particles(ax, ay, spell.color_bgr, count=40, speed=260.0)

        else:
            # Expanded single-hand & two-hand fusion spells in classic AR mode
            self.rings.append(RingEffect(ax, ay, spell.radius, spell.color_bgr, duration=0.55, thickness=5))
            self._burst_particles(ax, ay, spell.color_bgr, count=32, speed=260.0)
            for enemy in list(self.enemies):
                if math.hypot(enemy.x - ax, enemy.y - ay) <= spell.radius:
                    if "Ice" in spell.element or "Glacier" in spell.element:
                        enemy.frozen_timer = max(enemy.frozen_timer, 3.6)
                    self._damage_enemy(enemy, max(15.0, spell.damage), spell.color_bgr)

    def _find_nearest_enemy(self, x: float, y: float, max_dist: float) -> Optional[Enemy]:
        best: Optional[Enemy] = None
        best_d = max_dist
        for enemy in self.enemies:
            d = math.hypot(enemy.x - x, enemy.y - y)
            if d < best_d:
                best_d = d
                best = enemy
        return best

    def _damage_enemy(self, enemy: Enemy, amount: float, color_bgr: Tuple[int, int, int]) -> None:
        if amount <= 0 or enemy not in self.enemies:
            return
        enemy.hp -= amount
        enemy.hit_flash = 0.15
        self.floating_texts.append(
            FloatingText(f"-{int(round(amount))}", enemy.x - 12, enemy.y - enemy.radius - 4, color_bgr)
        )
        self._burst_particles(enemy.x, enemy.y, color_bgr, count=8, speed=150.0)
        if enemy.hp <= 0.0:
            self._burst_particles(enemy.x, enemy.y, enemy.color_bgr, count=22, speed=230.0)
            self.score += enemy.score_value
            self.kills += 1
            self.wave = 1 + self.kills // 6
            self.enemies.remove(enemy)

    def _update_spawning(self, dt: float) -> None:
        if not self.spawn_enemies:
            return
        self.spawn_timer -= dt
        if self.spawn_timer > 0.0 or len(self.enemies) >= 12:
            return

        interval = max(0.75, 2.35 - self.wave * 0.14)
        self.spawn_timer = interval

        edge = self.rng.choice(["top", "top", "left", "right"])
        if edge == "top":
            sx = self.rng.uniform(80, self.width - 300 if self.show_spellbook else self.width - 80)
            sy = -25.0
        elif edge == "left":
            sx = -25.0
            sy = self.rng.uniform(70, self.height * 0.55)
        else:
            sx = float(self.width + 25)
            sy = self.rng.uniform(70, self.height * 0.55)

        archetypes = [
            ("Ember Imp", (50, 95, 245), 38.0, 96.0, 20, 12.0, 100),
            ("Storm Wisp", (240, 220, 75), 30.0, 125.0, 17, 10.0, 115),
            ("Gloom Stalker", (200, 85, 175), 58.0, 82.0, 24, 15.0, 140),
            ("Iron Golem", (145, 160, 175), 95.0, 58.0, 29, 20.0, 190),
        ]
        max_idx = min(len(archetypes) - 1, 1 + self.wave // 2)
        name, color, base_hp, speed, radius, dmg, pts = archetypes[self.rng.randint(0, max_idx)]
        hp_scale = 1.0 + (self.wave - 1) * 0.12

        cx, cy = self.crystal_pos
        dx, dy = cx - sx, cy - sy
        dist = max(1.0, math.hypot(dx, dy))
        self.enemies.append(
            Enemy(
                x=sx,
                y=sy,
                vx=(dx / dist) * speed,
                vy=(dy / dist) * speed,
                hp=base_hp * hp_scale,
                max_hp=base_hp * hp_scale,
                speed=speed,
                radius=radius,
                name=name,
                color_bgr=color,
                damage=dmg,
                score_value=pts,
            )
        )

    def _update_projectiles(self, dt: float) -> None:
        for proj in list(self.projectiles):
            proj.life -= dt
            proj.x += proj.vx * dt
            proj.y += proj.vy * dt

            # Trail particle
            self.particles.append(
                Particle(
                    x=proj.x + self.rng.uniform(-4, 4),
                    y=proj.y + self.rng.uniform(-4, 4),
                    vx=self.rng.uniform(-25, 25),
                    vy=self.rng.uniform(-25, 25),
                    life=0.22,
                    max_life=0.22,
                    size=5.0,
                    color_bgr=proj.color_bgr,
                )
            )

            hit_enemy = next(
                (e for e in self.enemies if math.hypot(e.x - proj.x, e.y - proj.y) <= e.radius + 14),
                None,
            )
            reached_target = math.hypot(proj.target_x - proj.x, proj.target_y - proj.y) <= 18.0
            out_of_bounds = not (-50 <= proj.x <= self.width + 50 and -50 <= proj.y <= self.height + 50)

            if hit_enemy is not None or reached_target or proj.life <= 0.0 or out_of_bounds:
                if hit_enemy is not None or reached_target:
                    self.rings.append(
                        RingEffect(proj.x, proj.y, proj.blast_radius, proj.color_bgr, duration=0.30, thickness=3)
                    )
                    self._burst_particles(proj.x, proj.y, proj.color_bgr, count=20, speed=230.0)
                    for enemy in list(self.enemies):
                        if math.hypot(enemy.x - proj.x, enemy.y - proj.y) <= proj.blast_radius:
                            self._damage_enemy(enemy, proj.damage, proj.color_bgr)
                self.projectiles.remove(proj)

    def _update_singularities(self, dt: float) -> None:
        for zone in list(self.singularities):
            zone.remaining -= dt
            if self.rng.random() < 0.65:
                ang = self.rng.uniform(0.0, 2.0 * math.pi)
                dist = self.rng.uniform(35.0, zone.radius)
                px = zone.x + math.cos(ang) * dist
                py = zone.y + math.sin(ang) * dist
                self.particles.append(
                    Particle(
                        x=px,
                        y=py,
                        vx=(zone.x - px) * 2.8,
                        vy=(zone.y - py) * 2.8,
                        life=0.30,
                        max_life=0.30,
                        size=4.0,
                        color_bgr=(235, 75, 195),
                    )
                )

            for enemy in list(self.enemies):
                dx, dy = zone.x - enemy.x, zone.y - enemy.y
                d = math.hypot(dx, dy)
                if d <= zone.radius:
                    pull = 190.0 * dt
                    enemy.x += (dx / max(d, 1.0)) * pull
                    enemy.y += (dy / max(d, 1.0)) * pull
                    enemy.hp -= zone.dps * dt
                    if enemy.hp <= 0.0:
                        self._damage_enemy(enemy, 1.0, (235, 75, 195))

            if zone.remaining <= 0.0:
                # Final implosion burst
                self.rings.append(RingEffect(zone.x, zone.y, zone.radius * 0.8, (255, 140, 230), duration=0.35, thickness=4))
                for enemy in list(self.enemies):
                    if math.hypot(enemy.x - zone.x, enemy.y - zone.y) <= zone.radius * 0.85:
                        self._damage_enemy(enemy, 32.0, (235, 75, 195))
                self.singularities.remove(zone)

    def _update_enemies(self, dt: float) -> None:
        cx, cy = self.crystal_pos
        for enemy in list(self.enemies):
            enemy.hit_flash = max(0.0, enemy.hit_flash - dt)
            speed_mult = 1.0
            if enemy.frozen_timer > 0.0:
                enemy.frozen_timer = max(0.0, enemy.frozen_timer - dt)
                speed_mult = 0.25

            dx, dy = cx - enemy.x, cy - enemy.y
            dist = max(1.0, math.hypot(dx, dy))
            enemy.vx = (dx / dist) * enemy.speed * speed_mult
            enemy.vy = (dy / dist) * enemy.speed * speed_mult
            enemy.x += enemy.vx * dt
            enemy.y += enemy.vy * dt

            # Collision with Arcane Crystal
            if dist <= enemy.radius + 34:
                if self.shield_timer > 0.0:
                    self._burst_particles(enemy.x, enemy.y, (255, 200, 70), count=18, speed=220.0)
                    self.floating_texts.append(FloatingText("BLOCKED!", cx - 38, cy - 48, (255, 210, 80)))
                else:
                    self.hp = max(0.0, self.hp - enemy.damage)
                    self._burst_particles(cx, cy, (50, 50, 255), count=22, speed=240.0)
                    self.floating_texts.append(
                        FloatingText(f"-{int(enemy.damage)} HP", cx - 32, cy - 48, (70, 70, 255))
                    )
                self.enemies.remove(enemy)

    def _update_particles_and_fx(self, dt: float) -> None:
        for p in list(self.particles):
            p.life -= dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            if p.life <= 0.0:
                self.particles.remove(p)

        for r in list(self.rings):
            r.elapsed += dt
            if r.elapsed >= r.duration:
                self.rings.remove(r)

        for b in list(self.bolts):
            b.life -= dt
            if b.life <= 0.0:
                self.bolts.remove(b)

        for ft in list(self.floating_texts):
            ft.life -= dt
            ft.y -= 32.0 * dt
            if ft.life <= 0.0:
                self.floating_texts.remove(ft)

    def _burst_particles(
        self,
        x: float,
        y: float,
        color_bgr: Tuple[int, int, int],
        count: int = 16,
        speed: float = 200.0,
    ) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, 2.0 * math.pi)
            spd = self.rng.uniform(speed * 0.25, speed)
            life = self.rng.uniform(0.25, 0.55)
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    life=life,
                    max_life=life,
                    size=self.rng.uniform(3.0, 6.5),
                    color_bgr=color_bgr,
                )
            )

    def _jagged_line(
        self,
        start: Tuple[int, int],
        end: Tuple[int, int],
        segments: int = 6,
    ) -> List[Tuple[int, int]]:
        pts = [start]
        sx, sy = start
        ex, ey = end
        for i in range(1, segments):
            t = i / segments
            bx = sx + (ex - sx) * t + self.rng.uniform(-18.0, 18.0)
            by = sy + (ey - sy) * t + self.rng.uniform(-18.0, 18.0)
            pts.append((int(round(bx)), int(round(by))))
        pts.append(end)
        return pts

    def render(self, frame: np.ndarray, detection: Optional[HandDetection], demo_mode: bool = False) -> np.ndarray:
        """Render world entities, spell FX, hand rune overlay, and HUD onto `frame`."""
        # Slight atmospheric vignette/tint so glowing spells pop clearly over webcam video
        canvas = cv2.convertScaleAbs(frame, alpha=0.86, beta=-6)

        # 1. Draw Void Singularities
        for zone in self.singularities:
            zx, zy = int(round(zone.x)), int(round(zone.y))
            pulse = int(round(zone.radius * (0.88 + 0.12 * math.sin(self.phase_rad * 4.0))))
            overlay = canvas.copy()
            cv2.circle(overlay, (zx, zy), pulse, (110, 25, 95), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
            cv2.circle(canvas, (zx, zy), pulse, (235, 75, 195), 2, cv2.LINE_AA)
            cv2.circle(canvas, (zx, zy), 18, (25, 0, 30), -1, cv2.LINE_AA)

        # 2. Draw Arcane Crystal (player base at bottom center)
        cx, cy = self.crystal_pos
        diamond = np.array(
            [[cx, cy - 30], [cx + 24, cy], [cx, cy + 26], [cx - 24, cy]],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [diamond], (230, 175, 55), cv2.LINE_AA)
        cv2.polylines(canvas, [diamond], True, (255, 240, 190), 2, cv2.LINE_AA)
        if self.shield_timer > 0.0:
            shield_rad = int(round(58 + 5 * math.sin(self.phase_rad * 5.0)))
            cv2.circle(canvas, (cx, cy), shield_rad, (255, 205, 75), 3, cv2.LINE_AA)

        # 3. Draw Enemies
        for enemy in self.enemies:
            ex, ey = int(round(enemy.x)), int(round(enemy.y))
            fill_col = (255, 255, 255) if enemy.hit_flash > 0 else enemy.color_bgr
            cv2.circle(canvas, (ex, ey), enemy.radius + 3, (20, 20, 25), -1, cv2.LINE_AA)
            cv2.circle(canvas, (ex, ey), enemy.radius, fill_col, -1, cv2.LINE_AA)
            if enemy.frozen_timer > 0.0:
                cv2.circle(canvas, (ex, ey), enemy.radius + 5, (255, 245, 165), 2, cv2.LINE_AA)
            # Enemy inner eye/core
            cv2.circle(canvas, (ex, ey), max(4, enemy.radius // 3), (25, 25, 35), -1, cv2.LINE_AA)

            # Health bar
            bar_w = enemy.radius * 2
            bx = ex - enemy.radius
            by = ey - enemy.radius - 12
            hp_ratio = max(0.0, min(1.0, enemy.hp / enemy.max_hp))
            cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 5), (35, 35, 40), -1)
            cv2.rectangle(
                canvas,
                (bx, by),
                (bx + int(round(bar_w * hp_ratio)), by + 5),
                (80, 230, 100),
                -1,
            )

        # 4. Draw Projectiles, Rings, Bolts, Particles
        for proj in self.projectiles:
            px, py = int(round(proj.x)), int(round(proj.y))
            cv2.circle(canvas, (px, py), 13, proj.color_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 6, (240, 250, 255), -1, cv2.LINE_AA)

        for ring in self.rings:
            t = ring.elapsed / max(1e-4, ring.duration)
            rad = max(2, int(round(ring.max_radius * t)))
            cv2.circle(canvas, (int(round(ring.x)), int(round(ring.y))), rad, ring.color_bgr, ring.thickness, cv2.LINE_AA)

        for bolt in self.bolts:
            pts_arr = np.array(bolt.points, dtype=np.int32)
            cv2.polylines(canvas, [pts_arr], False, bolt.color_bgr, 4, cv2.LINE_AA)
            cv2.polylines(canvas, [pts_arr], False, (255, 255, 255), 1, cv2.LINE_AA)

        for p in self.particles:
            rad = max(1, int(round(p.size * (p.life / max(1e-4, p.max_life)))))
            cv2.circle(canvas, (int(round(p.x)), int(round(p.y))), rad, p.color_bgr, -1, cv2.LINE_AA)

        # 5. Hand Skeleton + Arcane Charge Ring
        if detection is not None:
            HandGestureDetector.draw_hand_magic_overlay(
                canvas,
                detection,
                charge_ratio=self.get_charge_ratio(detection),
                phase_rad=self.phase_rad,
            )

        # 6. Floating Damage / Status Texts
        for ft in self.floating_texts:
            cv2.putText(
                canvas,
                ft.text,
                (int(round(ft.x)), int(round(ft.y))),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                (15, 15, 15),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                ft.text,
                (int(round(ft.x)), int(round(ft.y))),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                ft.color_bgr,
                1,
                cv2.LINE_AA,
            )

        # 7. Top HUD & Optional Spellbook Sidebar
        self._draw_hud(canvas, detection, demo_mode=demo_mode)
        return canvas

    def _draw_hud(
        self,
        canvas: np.ndarray,
        detection: Optional[HandDetection],
        demo_mode: bool = False,
    ) -> None:
        # Top status bar background
        hud_overlay = canvas.copy()
        cv2.rectangle(hud_overlay, (0, 0), (self.width, 76), (18, 18, 26), -1)
        if self.show_spellbook:
            cv2.rectangle(hud_overlay, (self.width - 285, 84), (self.width - 10, 480), (18, 18, 26), -1)
        cv2.addWeighted(hud_overlay, 0.76, canvas, 0.24, 0, canvas)

        # HP Bar
        cv2.putText(canvas, f"HP {int(round(self.hp))}/{int(self.max_hp)}", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 230), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (18, 34), (218, 52), (45, 45, 55), -1)
        hp_w = int(round(200 * (self.hp / self.max_hp)))
        cv2.rectangle(canvas, (18, 34), (18 + hp_w, 52), (75, 85, 235), -1)

        # Mana Bar
        cv2.putText(canvas, f"MANA {int(round(self.mana))}/{int(self.max_mana)}", (238, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 230), 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (238, 34), (438, 52), (45, 45, 55), -1)
        mp_w = int(round(200 * (self.mana / self.max_mana)))
        cv2.rectangle(canvas, (238, 34), (238 + mp_w, 52), (245, 175, 55), -1)

        # Score & Wave
        cv2.putText(
            canvas,
            f"SCORE: {self.score}   WAVE: {self.wave}",
            (465, 48),
            cv2.FONT_HERSHEY_DUPLEX,
            0.68,
            (240, 240, 245),
            1,
            cv2.LINE_AA,
        )

        # Current Categorized Hand Gesture Readout
        if detection is None:
            status_text = "HAND: None detected" if not demo_mode else "DEMO MODE: Hold keys 1-7 + Move Mouse"
            status_col = (165, 165, 175)
        elif detection.spell is not None:
            sp = detection.spell
            status_text = f"{sp.gesture_label} -> {sp.spell_name} [{sp.category.value}] ({int(detection.confidence * 100)}%)"
            status_col = sp.color_bgr
        else:
            status_text = "HAND: Neutral / Unassigned Pose"
            status_col = (190, 190, 200)

        cv2.putText(
            canvas,
            status_text,
            (760, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            status_col,
            2,
            cv2.LINE_AA,
        )

        # Cast announcement banner
        banner_txt, banner_col, banner_rem = self.last_cast_banner
        if banner_rem > 0.0 and banner_txt:
            cv2.putText(
                canvas,
                banner_txt,
                (self.width // 2 - 170, 114),
                cv2.FONT_HERSHEY_DUPLEX,
                0.82,
                (15, 15, 20),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                banner_txt,
                (self.width // 2 - 170, 114),
                cv2.FONT_HERSHEY_DUPLEX,
                0.82,
                banner_col,
                2,
                cv2.LINE_AA,
            )

        # Spellbook Sidebar
        if self.show_spellbook:
            sx = self.width - 275
            sy = 108
            cv2.putText(
                canvas,
                "SPELLBOOK [H to hide]",
                (sx, sy),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                (235, 235, 245),
                1,
                cv2.LINE_AA,
            )
            sy += 16
            for idx, (gesture, sp) in enumerate(SPELLS_BY_GESTURE.items(), start=1):
                sy += 48
                active = detection is not None and detection.spell is not None and detection.spell.gesture == gesture
                cd = self.cooldowns[gesture]
                box_col = sp.color_bgr if active else (55, 55, 68)
                thickness = 2 if active else 1
                cv2.rectangle(canvas, (sx - 4, sy - 28), (self.width - 18, sy + 12), box_col, thickness)

                key_prefix = f"[{idx}] " if demo_mode else ""
                title = f"{key_prefix}{sp.spell_name} ({int(sp.mana_cost)}MP)"
                cv2.putText(canvas, title, (sx + 4, sy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.47, sp.color_bgr, 1, cv2.LINE_AA)

                sub = f"{sp.gesture_label} | {sp.category.value}"
                if cd > 0.0:
                    sub = f"COOLDOWN: {cd:.1f}s"
                cv2.putText(canvas, sub, (sx + 4, sy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (205, 205, 215), 1, cv2.LINE_AA)

        # Footer controls hint
        cv2.putText(
            canvas,
            "[H] Toggle Spellbook   [R] Restart   [Q / ESC] Quit",
            (18, self.height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 210),
            1,
            cv2.LINE_AA,
        )

        # Game Over overlay
        if self.game_over:
            go_overlay = canvas.copy()
            cv2.rectangle(go_overlay, (0, 0), (self.width, self.height), (10, 10, 18), -1)
            cv2.addWeighted(go_overlay, 0.72, canvas, 0.28, 0, canvas)
            cv2.putText(
                canvas,
                "ARCANE CRYSTAL SHATTERED",
                (self.width // 2 - 250, self.height // 2 - 30),
                cv2.FONT_HERSHEY_DUPLEX,
                1.1,
                (75, 85, 245),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Final Score: {self.score}   Waves Survived: {self.wave}   Press [R] to Play Again",
                (self.width // 2 - 305, self.height // 2 + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (235, 235, 245),
                2,
                cv2.LINE_AA,
            )


def build_synthetic_hand_detection(
    gesture: GestureType,
    cursor_xy: Tuple[int, int],
) -> Optional[HandDetection]:
    """Build a synthetic `HandDetection` for keyboard/mouse demo fallback."""
    if gesture in (GestureType.NONE, GestureType.UNKNOWN):
        return None
    spell = SPELLS_BY_GESTURE.get(gesture)
    cx, cy = cursor_xy
    # Simple radial synthetic landmarks so the magic rune + skeleton still render cleanly in demo mode
    pts = [(cx, cy + 28)]
    for i in range(1, 21):
        ang = -math.pi / 2.0 + ((i - 10) / 10.0) * 1.1
        dist = 18 + (i % 4) * 12
        pts.append((int(round(cx + math.cos(ang) * dist)), int(round(cy + math.sin(ang) * dist))))

    return HandDetection(
        landmarks_px=pts,
        raw_gesture=gesture,
        gesture=gesture,
        confidence=1.0,
        handedness="Demo",
        finger_states={},
        palm_center=(cx, cy + 10),
        aim_point=(cx, cy),
        spell=spell,
    )


def run_app(camera_index: int = 0, width: int = 1280, height: int = 720, force_demo: bool = False) -> None:
    """Launch the webcam CV gesture spell-casting game loop."""
    cap: Optional[cv2.VideoCapture] = None
    demo_mode = force_demo

    with ExitStack() as resources:
        if not demo_mode:
            cap = cv2.VideoCapture(camera_index)
            if cap is not None:
                resources.callback(cap.release)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                ok, sample = cap.read()
                if ok and sample is not None:
                    height, width = sample.shape[:2]
                else:
                    demo_mode = True
            else:
                demo_mode = True
            if demo_mode:
                resources.close()
                cap = None

        game = SpellCasterGame(width=width, height=height, spawn_enemies=False)
        detector = None if demo_mode else HandGestureDetector(num_hands=1)
        if detector is not None:
            resources.callback(detector.close)

        window_name = "Arcane Hand Caster - CV Spell Game"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        resources.callback(cv2.destroyAllWindows)

        mouse_xy = [width // 2, height // 2]
        active_demo_gesture = [GestureType.NONE]

        def on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
            mouse_xy[0] = x
            mouse_xy[1] = y

        cv2.setMouseCallback(window_name, on_mouse)

        prev_time = time.perf_counter()
        demo_hold_timer = 0.0

        while True:
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now

            if not demo_mode and cap is not None:
                ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    demo_mode = True
                else:
                    frame = cv2.flip(raw_frame, 1)
                    if frame.shape[1] != game.width or frame.shape[0] != game.height:
                        frame = cv2.resize(frame, (game.width, game.height))

            if demo_mode:
                frame = np.full((game.height, game.width, 3), (28, 22, 36), dtype=np.uint8)
                # Subtle background grid
                for gx in range(0, game.width, 64):
                    cv2.line(frame, (gx, 0), (gx, game.height), (36, 30, 46), 1)
                for gy in range(0, game.height, 64):
                    cv2.line(frame, (0, gy), (game.width, gy), (36, 30, 46), 1)

            if not demo_mode and detector is not None:
                ts_ms = int(now * 1000)
                detection = detector.detect(frame, timestamp_ms=ts_ms)
            else:
                if demo_hold_timer > 0.0:
                    demo_hold_timer = max(0.0, demo_hold_timer - dt)
                else:
                    active_demo_gesture[0] = GestureType.NONE
                detection = build_synthetic_hand_detection(active_demo_gesture[0], (mouse_xy[0], mouse_xy[1]))

            game.step(dt, detection)
            rendered = game.render(frame, detection, demo_mode=demo_mode)
            cv2.imshow(window_name, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("h"), ord("H")):
                game.show_spellbook = not game.show_spellbook
            elif key in (ord("r"), ord("R")):
                game.reset()
            elif key in DEMO_KEY_MAP:
                active_demo_gesture[0] = DEMO_KEY_MAP[key]
                demo_hold_timer = 0.65
