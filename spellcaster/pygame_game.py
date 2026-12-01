"""60 FPS Pygame First-Person Mage Duel video game controlled by real-time CV hand gestures."""

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import pygame

from spellcaster.camera_worker import CameraGestureWorker
from spellcaster.fp_renderer import (
    ActiveSpellAnim,
    EnvProp3D,
    FirstPersonArenaRenderer,
    Monster3D,
    RGB,
    Spark3D,
    TerrainScar,
    bgr_to_rgb,
    clamp_rgb,
)
from spellcaster.gesture_detector import HandDetection
from spellcaster.spell_manual import SpellManualUI
from spellcaster.spells import (
    GestureType,
    SINGLE_HAND_SPELLS,
    SPELLS_BY_GESTURE,
    SpellSpec,
    TWO_HAND_SPELLS,
)
from spellcaster.sfx import SpellSoundBank


KEY_TO_GESTURE: Dict[int, GestureType] = {
    # 14 Single-Hand Sorcerer Techniques
    pygame.K_1: GestureType.L_SIGN,
    pygame.K_2: GestureType.POINT,
    pygame.K_3: GestureType.OPEN_PALM,
    pygame.K_4: GestureType.FIST,
    pygame.K_5: GestureType.PEACE,
    pygame.K_6: GestureType.THUMBS_UP,
    pygame.K_7: GestureType.SPIDER,
    pygame.K_8: GestureType.HORNS,
    pygame.K_9: GestureType.THREE_FINGERS,
    pygame.K_0: GestureType.SHAKA,
    pygame.K_e: GestureType.STAR_PINCH,
    pygame.K_k: GestureType.PINKY_SPARK,
    pygame.K_t: GestureType.VULCAN_BLADE,
    pygame.K_y: GestureType.CLAW_THORN,
    # 8 Two-Handed Domain Expansions & Convergence Fusions
    pygame.K_b: GestureType.FIRESTORM_FUSION,
    pygame.K_v: GestureType.DUAL_PEACE,
    pygame.K_z: GestureType.DUAL_PALM,
    pygame.K_x: GestureType.DUAL_FIST,
    pygame.K_n: GestureType.DUAL_HORNS,
    pygame.K_g: GestureType.DUAL_SPIDER,
    pygame.K_f: GestureType.SOLAR_SPIRIT,
    pygame.K_u: GestureType.VENOM_MIASMA,
}


@dataclass
class CombatPopup:
    text: str
    x: float
    y: float
    color_rgb: RGB
    life: float = 0.95
    max_life: float = 0.95
    large: bool = False


class FirstPersonMageGame:
    """Core simulation and HUD state for the First-Person Mage Duel graphical video game."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        enable_audio: bool = True,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.rng = random.Random(rng_seed)

        self.renderer = FirstPersonArenaRenderer(width, height)
        self.sfx = SpellSoundBank(enabled=enable_audio)
        self.manual = SpellManualUI(width, height)
        self.manual_btn_rect = pygame.Rect(30, 56, 220, 26)

        pygame.font.init()
        self.font_xs = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 22, bold=True)
        self.font_lg = pygame.font.SysFont("segoeui", 34, bold=True)
        self.font_xl = pygame.font.SysFont("segoeui", 50, bold=True)

        self.show_pip: bool = True
        self.show_hotbar: bool = True
        self.time_sec: float = 0.0
        self.reset()

    def reset(self) -> None:
        self.hp: float = 100.0
        self.max_hp: float = 100.0
        self.mana: float = 100.0
        self.max_mana: float = 100.0
        self.mana_regen: float = 11.5

        self.score: int = 0
        self.wave: int = 1
        self.kills: int = 0
        self.combo: int = 0
        self.combo_timer: float = 0.0
        self.game_over: bool = False

        self.shield_timer: float = 0.0
        self.hurt_flash: float = 0.0
        self.screen_shake: float = 0.0
        self.cast_recoil: float = 0.0

        self.cooldowns: Dict[GestureType, float] = {g: 0.0 for g in SPELLS_BY_GESTURE}
        self.charging_gesture: GestureType = GestureType.NONE
        self.charge_elapsed: float = 0.0

        self.smooth_aim_norm: Tuple[float, float] = (0.5, 0.48)
        self._prev_input_aim: Optional[Tuple[float, float]] = None
        self.pointer_vel: Tuple[float, float] = (0.0, 0.0)
        self.current_hand_speed: float = 0.0
        self.cam_yaw: float = 0.0
        self.cam_pitch: float = 0.0
        self.pointer_trail: Deque[Tuple[int, int, float]] = deque(maxlen=18)
        self.staff_crystal_screen: Tuple[int, int] = (int(self.width * 0.68), int(self.height * 0.70))

        self.monsters: List[Monster3D] = []
        self.env_props: List[EnvProp3D] = []
        self.terrain_scars: List[TerrainScar] = []
        self.spell_anims: List[ActiveSpellAnim] = []
        self.sparks_3d: List[Spark3D] = []
        self.popups: List[CombatPopup] = []
        self._populate_medieval_valley()

        self.spawn_timer: float = 0.6
        self.prop_respawn_timer: float = 8.0
        self.banner_text: str = "HIGHLAND REALM - SWEEP YOUR HAND TO AIM & CAST!"
        self.banner_color: RGB = (255, 235, 130)
        self.banner_timer: float = 2.8

    def _populate_medieval_valley(self) -> None:
        """Place interactive medieval trees, explosive barrels, banners, and stone ruins along the valley."""
        self.env_props.clear()
        layout = [
            ("oak_tree", -0.78, 0.88, 70.0),
            ("pine_tree", 0.84, 0.84, 70.0),
            ("herald_banner", -0.44, 0.76, 40.0),
            ("powder_barrel", 0.42, 0.72, 25.0),
            ("stone_ruin", -0.88, 0.66, 95.0),
            ("oak_tree", 0.76, 0.60, 70.0),
            ("powder_barrel", -0.40, 0.54, 25.0),
            ("herald_banner", 0.45, 0.50, 40.0),
            ("pine_tree", -0.82, 0.44, 70.0),
            ("powder_barrel", 0.39, 0.38, 25.0),
            ("oak_tree", 0.82, 0.32, 70.0),
            ("stone_ruin", -0.70, 0.26, 95.0),
            ("herald_banner", -0.44, 0.20, 40.0),
            ("oak_tree", 0.68, 0.16, 70.0),
        ]
        for idx, (kind, offset_x, z_pos, hp) in enumerate(layout):
            rc = self.renderer.proj.road_center(z_pos)
            self.env_props.append(
                EnvProp3D(
                    kind=kind,
                    lane_x=rc + offset_x,
                    z=z_pos,
                    hp=hp,
                    max_hp=hp,
                    seed=idx * 17 + 5,
                )
            )

    def get_charge_ratio(self, active_gesture: GestureType) -> float:
        spell = SPELLS_BY_GESTURE.get(active_gesture)
        if spell is None or active_gesture != self.charging_gesture:
            return 0.0
        return max(0.0, min(1.0, self.charge_elapsed / max(0.05, spell.charge_time)))

    def aim_screen_px(self) -> Tuple[int, int]:
        ax = int(round(self.smooth_aim_norm[0] * self.width))
        # Map vertical hand range comfortably across the battlefield viewport
        ay = int(round((0.18 + self.smooth_aim_norm[1] * 0.58) * self.height))
        return ax, ay

    def find_locked_monster(self, aim_px: Tuple[int, int]) -> Optional[Monster3D]:
        """Find monster closest to the player's 2D aim reticle for assisted 3D targeting."""
        best: Optional[Monster3D] = None
        best_dist = 155.0
        for m in self.monsters:
            mx, my, sc = self.renderer.proj.project(m.lane_x, 0.25, m.z)
            d = math.hypot(mx - aim_px[0], my - aim_px[1])
            # Slight priority to closer threats
            score_d = d - (1.0 - m.z) * 18.0
            if d <= max(95.0, 165.0 * sc) and score_d < best_dist:
                best_dist = score_d
                best = m
        return best

    def step(
        self,
        dt: float,
        active_gesture: GestureType,
        target_norm_aim: Tuple[float, float],
        hand_velocity: Optional[Tuple[float, float]] = None,
        hand_speed: Optional[float] = None,
        hand_tracked: bool = True,
    ) -> Optional[SpellSpec]:
        """Advance 3D valley simulation, speed-correlated pointer drag, environmental FX, and casting."""
        dt = max(0.0, min(dt, 0.1))
        self.time_sec += dt

        self._update_velocity_pointer(
            dt=dt,
            target_norm_aim=target_norm_aim,
            hand_velocity=hand_velocity,
            hand_speed=hand_speed,
            hand_tracked=hand_tracked,
        )

        self.hurt_flash = max(0.0, self.hurt_flash - dt * 2.2)
        self.screen_shake = max(0.0, self.screen_shake - dt * 28.0)
        self.cast_recoil = max(0.0, self.cast_recoil - dt * 2.8)
        self.banner_timer = max(0.0, self.banner_timer - dt)

        if self.combo_timer > 0.0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            if self.combo_timer == 0.0:
                self.combo = 0

        if self.game_over or self.manual.is_open:
            self._update_fx(dt)
            return None

        self.shield_timer = max(0.0, self.shield_timer - dt)
        for g in self.cooldowns:
            self.cooldowns[g] = max(0.0, self.cooldowns[g] - dt)

        cast_spell = self._update_gesture_charging(dt, active_gesture)
        self._update_spawning(dt)
        self._update_spell_animations(dt)
        self._update_environment(dt)
        self._update_monsters(dt)
        self._update_fx(dt)

        if self.hp <= 0.0:
            self.hp = 0.0
            self.game_over = True

        return cast_spell

    def _update_velocity_pointer(
        self,
        dt: float,
        target_norm_aim: Tuple[float, float],
        hand_velocity: Optional[Tuple[float, float]],
        hand_speed: Optional[float],
        hand_tracked: bool,
    ) -> None:
        """
        Ballistic hand-speed-correlated pointer dragging + 3D camera parallax look.
        Slow hand movement yields fine precision; fast sweeps accelerate with momentum.
        """
        if dt <= 1e-5:
            return

        if hand_velocity is None:
            if self._prev_input_aim is not None:
                vx = (target_norm_aim[0] - self._prev_input_aim[0]) / dt
                vy = (target_norm_aim[1] - self._prev_input_aim[1]) / dt
            else:
                vx, vy = 0.0, 0.0
        else:
            vx, vy = hand_velocity

        self._prev_input_aim = target_norm_aim
        spd = math.hypot(vx, vy) if hand_speed is None else hand_speed
        self.current_hand_speed = self.current_hand_speed * 0.70 + spd * 0.30

        if hand_tracked:
            # Micro-tremor deadzone keeps aim rock-solid when holding a spell gesture still
            if spd < 0.035:
                eff_vx, eff_vy = 0.0, 0.0
            else:
                # Non-linear ballistic gain correlated to hand speed
                gain = 0.72 + 1.55 * min(2.4, (spd ** 1.15))
                eff_vx = vx * gain
                eff_vy = vy * gain

            # Blend velocity impulse into pointer momentum + soft ergonomic centering toward physical hand
            self.pointer_vel = (
                self.pointer_vel[0] * 0.62 + eff_vx * 0.38,
                self.pointer_vel[1] * 0.62 + eff_vy * 0.38,
            )
            anchor_pull = min(1.0, dt * (2.6 + spd * 2.2))
            nx = self.smooth_aim_norm[0] + self.pointer_vel[0] * dt + (target_norm_aim[0] - self.smooth_aim_norm[0]) * anchor_pull
            ny = self.smooth_aim_norm[1] + self.pointer_vel[1] * dt + (target_norm_aim[1] - self.smooth_aim_norm[1]) * anchor_pull
        else:
            # Glide with damping when hand leaves camera view
            damping = math.exp(-6.5 * dt)
            self.pointer_vel = (self.pointer_vel[0] * damping, self.pointer_vel[1] * damping)
            nx = self.smooth_aim_norm[0] + self.pointer_vel[0] * dt
            ny = self.smooth_aim_norm[1] + self.pointer_vel[1] * dt

        self.smooth_aim_norm = (max(0.03, min(0.97, nx)), max(0.03, min(0.97, ny)))

        # Drive 3D valley camera parallax yaw & pitch from pointer drag + hand speed lean
        target_yaw = (self.smooth_aim_norm[0] - 0.5) * 1.15 + max(-0.25, min(0.25, self.pointer_vel[0] * 0.09))
        target_pitch = (0.48 - self.smooth_aim_norm[1]) * 0.70
        cam_lerp = min(1.0, dt * 7.5)
        self.cam_yaw += (target_yaw - self.cam_yaw) * cam_lerp
        self.cam_pitch += (target_pitch - self.cam_pitch) * cam_lerp
        self.renderer.proj.set_camera_look(self.cam_yaw, self.cam_pitch)

        # Record pointer comet trail scaled by hand speed
        ax, ay = self.aim_screen_px()
        self.pointer_trail.append((ax, ay, self.current_hand_speed))

    def _update_gesture_charging(self, dt: float, gesture: GestureType) -> Optional[SpellSpec]:
        spell = SPELLS_BY_GESTURE.get(gesture)
        if spell is None:
            self.charging_gesture = GestureType.NONE
            self.charge_elapsed = 0.0
            return None

        if gesture != self.charging_gesture:
            self.charging_gesture = gesture
            self.charge_elapsed = 0.0

        if self.cooldowns[gesture] > 0.0:
            self.charge_elapsed = max(0.0, self.charge_elapsed - dt * 0.6)
            return None

        self.charge_elapsed += dt
        if self.charge_elapsed >= spell.charge_time:
            self.charge_elapsed = 0.0
            self._cast_spell(spell)
            return spell
        return None

    def _cast_spell(self, spell: SpellSpec) -> None:
        self.cooldowns[spell.gesture] = spell.cooldown
        self.cast_recoil = 1.0
        self.sfx.play_spell(spell.gesture)

        spell_rgb = bgr_to_rgb(spell.color_bgr)
        # Kinetic spell-slinging bonus when dragging hand rapidly!
        kinetic_mult = 1.0 + min(0.30, max(0.0, self.current_hand_speed - 0.75) * 0.22)
        eff_damage = spell.damage * kinetic_mult

        kinetic_tag = "  [KINETIC SLING!]" if kinetic_mult >= 1.12 else ""
        self.banner_text = f"{spell.spell_name.upper()}  [{spell.category.value}]{kinetic_tag}"
        self.banner_color = spell_rgb
        self.banner_timer = 1.15

        aim_px = self.aim_screen_px()
        locked = self.find_locked_monster(aim_px)
        locked_barrel = None if locked is not None else self._find_aimed_barrel(aim_px)
        if locked is not None:
            target_lane, target_z = locked.lane_x, locked.z
        elif locked_barrel is not None:
            target_lane, target_z = locked_barrel.lane_x, locked_barrel.z
        else:
            target_lane, target_z = self.renderer.proj.screen_to_arena(*aim_px)

        if spell.gesture == GestureType.POINT:
            # Fireball: projectile flies into depth and explodes at impact split (0.42 * duration)
            def impact_fireball(tl: float = target_lane, tz: float = target_z, dmg: float = eff_damage) -> None:
                self.screen_shake = max(self.screen_shake, 9.0)
                self._spawn_3d_sparks(tl, 0.25, tz, spell_rgb, count=26)
                self._apply_environmental_spell_effect(GestureType.POINT, tl, tz, radius=0.38)
                for m in list(self.monsters):
                    if abs(m.lane_x - tl) <= 0.38 and abs(m.z - tz) <= 0.24:
                        self._damage_monster(m, dmg, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=max(0.54, 0.72 / kinetic_mult),
                    on_impact=impact_fireball,
                )
            )

        elif spell.gesture == GestureType.PEACE:
            # Chain Lightning: strikes primary target + up to 2 nearby monsters immediately
            ranked = sorted(
                self.monsters,
                key=lambda m: math.hypot(m.lane_x - target_lane, (m.z - target_z) * 1.4),
            )
            in_arc = [
                m for m in ranked if math.hypot(m.lane_x - target_lane, (m.z - target_z) * 1.2) <= 0.65
            ][:3]
            chain_coords = [(m.lane_x, 0.28, m.z) for m in in_arc]
            self._apply_environmental_spell_effect(GestureType.PEACE, target_lane, target_z, radius=0.45)
            for idx, m in enumerate(in_arc):
                self._spawn_3d_sparks(m.lane_x, 0.3, m.z, spell_rgb, count=14)
                self._apply_environmental_spell_effect(GestureType.PEACE, m.lane_x, m.z, radius=0.25)
                self._damage_monster(m, eff_damage * (1.0 - idx * 0.15), spell_rgb)

            self.screen_shake = max(self.screen_shake, 6.0)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.42,
                    impact_triggered=True,
                    chain_targets=chain_coords,
                )
            )

        elif spell.gesture == GestureType.OPEN_PALM:
            # Arcane Shield: 3.4s barrier + pushes close monsters & sways roadside props
            self.shield_timer = 3.4
            self._apply_environmental_spell_effect(GestureType.OPEN_PALM, 0.0, 0.32, radius=0.85)
            for m in list(self.monsters):
                if m.z < 0.58:
                    m.z = min(0.95, m.z + 0.24)
                    self._damage_monster(m, eff_damage, spell_rgb)
            self.popups.append(
                CombatPopup("ARCANE WARD ACTIVE!", self.width * 0.5, self.height * 0.62, spell_rgb, large=True)
            )
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.35,
                    duration=0.68,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.FIST:
            # Meteor Slam: delayed sky-meteor crash with heavy environmental cratering & AoE damage
            def impact_meteor(tl: float = target_lane, tz: float = target_z, dmg: float = eff_damage) -> None:
                self.screen_shake = max(self.screen_shake, 20.0)
                self._spawn_3d_sparks(tl, 0.15, tz, spell_rgb, count=40)
                self._apply_environmental_spell_effect(GestureType.FIST, tl, tz, radius=0.58)
                for m in list(self.monsters):
                    if abs(m.lane_x - tl) <= 0.54 and abs(m.z - tz) <= 0.30:
                        self._damage_monster(m, dmg, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.88,
                    on_impact=impact_meteor,
                )
            )

        elif spell.gesture == GestureType.HORNS:
            # Frost Nova: erupts ice spires, freezes terrain & trees, and encases monsters
            self._apply_environmental_spell_effect(GestureType.HORNS, target_lane, target_z, radius=0.58)
            for m in list(self.monsters):
                if abs(m.lane_x - target_lane) <= 0.58 and abs(m.z - target_z) <= 0.34:
                    m.frozen_timer = max(m.frozen_timer, 3.8)
                    self._spawn_3d_sparks(m.lane_x, 0.2, m.z, spell_rgb, count=14)
                    self._damage_monster(m, eff_damage, spell_rgb)
                    mx, my, _ = self.renderer.proj.project(m.lane_x, 0.45, m.z)
                    self.popups.append(CombatPopup("FROZEN!", mx, my, (170, 245, 255)))

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.85,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.THUMBS_UP:
            # Nature's Blessing: heal HP + regrow burned medieval trees & bloom wildflowers!
            heal_hp = 30.0
            self.hp = min(self.max_hp, self.hp + heal_hp)
            self._apply_environmental_spell_effect(GestureType.THUMBS_UP, target_lane, target_z, radius=0.85)
            self.popups.append(
                CombatPopup(f"+{int(heal_hp)} HP  &  VERDANT REGROWTH!", self.width * 0.5, self.height * 0.56, spell_rgb, large=True)
            )
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.25,
                    duration=0.90,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.SPIDER:
            # Void Singularity: 2.1s black hole tearing open terrain + pulling monsters inward
            def collapse_void(tl: float = target_lane, tz: float = target_z, dmg: float = eff_damage) -> None:
                self.screen_shake = max(self.screen_shake, 17.0)
                self._spawn_3d_sparks(tl, 0.3, tz, spell_rgb, count=42)
                self._apply_environmental_spell_effect(GestureType.SPIDER, tl, tz, radius=0.62)
                for m in list(self.monsters):
                    if abs(m.lane_x - tl) <= 0.60 and abs(m.z - tz) <= 0.35:
                        self._damage_monster(m, dmg * 0.65, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=2.10,
                    on_impact=collapse_void,
                )
            )

        elif spell.gesture == GestureType.L_SIGN:
            # Solar Lance: instant piercing sunbeam down the aimed lane from foreground to horizon
            self.screen_shake = max(self.screen_shake, 8.0)
            for z_sc in (0.28, 0.55, 0.82):
                self._apply_environmental_spell_effect(GestureType.POINT, target_lane, z_sc, radius=0.26)
            for m in list(self.monsters):
                if abs(m.lane_x - target_lane) <= 0.30:
                    self._spawn_3d_sparks(m.lane_x, 0.3, m.z, spell_rgb, count=18)
                    self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=0.95,
                    duration=0.52,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.THREE_FINGERS:
            # Cyclone Tempest: hurls monsters far back along the valley & sways hillside trees
            self.screen_shake = max(self.screen_shake, 7.0)
            self._apply_environmental_spell_effect(GestureType.OPEN_PALM, target_lane, target_z, radius=0.65)
            for m in list(self.monsters):
                if abs(m.lane_x - target_lane) <= 0.52:
                    m.z = min(0.98, m.z + 0.34)
                    self._spawn_3d_sparks(m.lane_x, 0.35, m.z, spell_rgb, count=14)
                    self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.88,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.SHAKA:
            # Arcane Missiles: 5 homing star-bolts locking onto up to 5 monsters
            targets_m = sorted(self.monsters, key=lambda m: m.z)[:5]
            missile_coords = [
                (
                    targets_m[i % len(targets_m)].lane_x if targets_m else target_lane + (i - 2) * 0.14,
                    0.28,
                    targets_m[i % len(targets_m)].z if targets_m else target_z,
                )
                for i in range(5)
            ]

            def impact_missiles(dmg: float = eff_damage) -> None:
                if not self.monsters:
                    return
                pool = sorted(self.monsters, key=lambda m: m.z)
                for i in range(5):
                    if not pool:
                        break
                    victim = pool[i % len(pool)]
                    if victim in self.monsters:
                        self._spawn_3d_sparks(victim.lane_x, 0.28, victim.z, spell_rgb, count=10)
                        self._damage_monster(victim, dmg, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.62,
                    chain_targets=missile_coords,
                    on_impact=impact_missiles,
                )
            )

        elif spell.gesture == GestureType.DUAL_PALM:
            # Tidal Tsunami (2-Hand Fusion): valley-wide ocean wave + shield + douses fires
            self.shield_timer = max(self.shield_timer, 4.0)
            self.screen_shake = max(self.screen_shake, 12.0)
            for p_obj in self.env_props:
                p_obj.burn_timer = 0.0
                p_obj.sway_kick = 1.0
            for m in list(self.monsters):
                m.z = min(0.98, m.z + 0.36)
                self._spawn_3d_sparks(m.lane_x, 0.25, m.z, (80, 210, 255), count=16)
                self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.5,
                    duration=0.95,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.DUAL_FIST:
            # Cataclysm Starfall (2-Hand Fusion): 6 meteors cratering hills & blasting all foes
            def impact_starfall(dmg: float = eff_damage) -> None:
                self.screen_shake = max(self.screen_shake, 24.0)
                for k in (-0.55, 0.0, 0.55):
                    self._apply_environmental_spell_effect(GestureType.FIST, k, 0.48, radius=0.55)
                for m in list(self.monsters):
                    self._spawn_3d_sparks(m.lane_x, 0.25, m.z, (255, 130, 35), count=20)
                    self._damage_monster(m, dmg, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.5,
                    duration=1.05,
                    on_impact=impact_starfall,
                )
            )

        elif spell.gesture == GestureType.DUAL_PEACE:
            # Heaven's Judgment (2-Hand Fusion): sky-pillars striking across the valley
            self.screen_shake = max(self.screen_shake, 16.0)
            for k in (-0.45, 0.0, 0.45):
                self._apply_environmental_spell_effect(GestureType.PEACE, k, 0.45, radius=0.45)
            for m in list(self.monsters):
                self._spawn_3d_sparks(m.lane_x, 0.35, m.z, spell_rgb, count=18)
                self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.5,
                    duration=0.68,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.FIRESTORM_FUSION:
            # Dragon Firestorm (2-Hand Fusion): massive flame-cyclone scorching wide valley swath
            self.screen_shake = max(self.screen_shake, 16.0)
            self._apply_environmental_spell_effect(GestureType.FIST, target_lane, target_z, radius=0.72)
            for m in list(self.monsters):
                if abs(m.lane_x - target_lane) <= 0.72:
                    self._spawn_3d_sparks(m.lane_x, 0.35, m.z, (255, 120, 35), count=22)
                    self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.98,
                    impact_triggered=True,
                )
            )

        elif spell.gesture == GestureType.DUAL_HORNS:
            # Absolute Zero (2-Hand Fusion): freezes every monster & prop across the valley
            self.screen_shake = max(self.screen_shake, 14.0)
            for k in (-0.5, 0.0, 0.5):
                self._apply_environmental_spell_effect(GestureType.HORNS, k, 0.48, radius=0.65)
            for m in list(self.monsters):
                m.frozen_timer = max(m.frozen_timer, 5.2)
                self._spawn_3d_sparks(m.lane_x, 0.28, m.z, (185, 245, 255), count=16)
                self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=0.0,
                    target_z=0.45,
                    duration=0.95,
                    impact_triggered=True,
                )
            )

        elif spell.gesture in (GestureType.DUAL_SPIDER, GestureType.STAR_PINCH, GestureType.SOLAR_SPIRIT):
            # Supernova Star / Solar Spirit Sun / Astral Hypernova
            def impact_supernova(dmg: float = eff_damage) -> None:
                self.screen_shake = max(self.screen_shake, 26.0)
                self._apply_environmental_spell_effect(GestureType.FIST, target_lane, target_z, radius=0.85)
                for m in list(self.monsters):
                    self._spawn_3d_sparks(m.lane_x, 0.35, m.z, (255, 215, 110), count=24)
                    self._damage_monster(m, dmg, spell_rgb)

            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=1.12,
                    on_impact=impact_supernova,
                )
            )

        elif spell.gesture in (GestureType.PINKY_SPARK, GestureType.VULCAN_BLADE, GestureType.CLAW_THORN, GestureType.VENOM_MIASMA):
            if spell.gesture == GestureType.CLAW_THORN:
                self.hp = min(self.max_hp, self.hp + 12.0)
            self._apply_environmental_spell_effect(
                GestureType.PEACE if spell.gesture == GestureType.PINKY_SPARK else GestureType.POINT,
                target_lane,
                target_z,
                radius=0.55,
            )
            for m in list(self.monsters):
                if spell.gesture == GestureType.VENOM_MIASMA or (abs(m.lane_x - target_lane) <= 0.58 and abs(m.z - target_z) <= 0.36):
                    if spell.gesture == GestureType.CLAW_THORN:
                        m.frozen_timer = max(m.frozen_timer, 2.6)
                    self._spawn_3d_sparks(m.lane_x, 0.28, m.z, spell_rgb, count=16)
                    self._damage_monster(m, eff_damage, spell_rgb)
            self.spell_anims.append(
                ActiveSpellAnim(
                    gesture=spell.gesture,
                    color_rgb=spell_rgb,
                    origin_screen=self.staff_crystal_screen,
                    target_lane_x=target_lane,
                    target_z=target_z,
                    duration=0.78,
                    impact_triggered=True,
                )
            )

    def _update_spell_animations(self, dt: float) -> None:
        for anim in list(self.spell_anims):
            anim.elapsed += dt
            p = anim.elapsed / max(1e-4, anim.duration)

            # Continuous gravitational pull + DoT for Void Singularity
            if anim.gesture == GestureType.SPIDER and p < 0.85:
                for m in list(self.monsters):
                    dl = anim.target_lane_x - m.lane_x
                    dz = anim.target_z - m.z
                    if abs(dl) <= 0.75 and abs(dz) <= 0.45:
                        m.lane_x += dl * dt * 1.9
                        m.z += dz * dt * 1.6
                        m.hp -= 28.0 * dt
                        if m.hp <= 0.0:
                            self._damage_monster(m, 1.0, anim.color_rgb)

            # Trigger delayed impact callback at exact impact keyframe
            if anim.gesture == GestureType.SPIDER:
                impact_threshold = 0.85
            elif anim.gesture == GestureType.SHAKA:
                impact_threshold = 0.72
            elif anim.gesture in (GestureType.DUAL_SPIDER, GestureType.STAR_PINCH, GestureType.SOLAR_SPIRIT):
                impact_threshold = 0.36
            elif anim.gesture in (GestureType.FIST, GestureType.DUAL_FIST):
                impact_threshold = 0.42
            else:
                impact_threshold = 0.42
            if not anim.impact_triggered and anim.on_impact is not None and p >= impact_threshold:
                anim.impact_triggered = True
                anim.on_impact()

            if anim.elapsed >= anim.duration:
                self.spell_anims.remove(anim)

    def _damage_monster(self, monster: Monster3D, amount: float, color_rgb: RGB) -> None:
        if monster not in self.monsters or amount <= 0:
            return
        monster.hp -= amount
        monster.hit_flash = 0.14
        monster.z = min(0.98, monster.z + 0.03)

        mx, my, _ = self.renderer.proj.project(monster.lane_x, 0.35, monster.z)
        self.popups.append(
            CombatPopup(f"-{int(round(amount))}", mx + self.rng.uniform(-16, 16), my - 18, color_rgb)
        )

        if monster.hp <= 0.0:
            self._spawn_3d_sparks(monster.lane_x, 0.25, monster.z, monster.color_rgb, count=26)
            self.combo += 1
            self.combo_timer = 4.0
            mult = min(3.0, 1.0 + (self.combo - 1) * 0.15)
            pts = int(round(monster.score_value * mult))
            self.score += pts
            self.kills += 1
            new_wave = 1 + self.kills // 6
            if new_wave > self.wave:
                self.wave = new_wave
                self.banner_text = f"WAVE {self.wave} - DEMONS SURGE!"
                self.banner_color = (255, 200, 85)
                self.banner_timer = 2.2
            self.monsters.remove(monster)

    def _update_spawning(self, dt: float) -> None:
        self.spawn_timer -= dt
        if self.spawn_timer > 0.0 or len(self.monsters) >= 9:
            return

        self.spawn_timer = max(0.85, 2.5 - self.wave * 0.14)
        roster = [
            ("imp", "Infernal Imp", 40.0, 0.135, 0.20, 2.4, 34, (240, 75, 50), 11.0, 100),
            ("specter", "Storm Specter", 34.0, 0.155, 0.26, 3.0, 32, (70, 205, 255), 10.0, 120),
            ("golem", "Obsidian Golem", 92.0, 0.085, 0.07, 1.2, 46, (125, 134, 158), 18.0, 185),
            ("beholder", "Void Beholder", 68.0, 0.110, 0.18, 2.0, 40, (215, 65, 240), 15.0, 160),
        ]
        max_idx = min(len(roster) - 1, 1 + self.wave // 2)
        kind, name, hp, spd_z, s_amp, s_freq, rad, col, dmg, pts = roster[self.rng.randint(0, max_idx)]
        hp_scaled = hp * (1.0 + (self.wave - 1) * 0.14)
        rc = self.renderer.proj.road_center(0.98)

        self.monsters.append(
            Monster3D(
                kind=kind,
                name=name,
                lane_x=rc + self.rng.uniform(-0.48, 0.48),
                z=0.98,
                hp=hp_scaled,
                max_hp=hp_scaled,
                speed_z=spd_z * self.rng.uniform(0.9, 1.12),
                strafe_amp=s_amp,
                strafe_freq=s_freq,
                base_radius=rad,
                color_rgb=col,
                attack_damage=dmg,
                score_value=pts,
                anim_phase=self.rng.uniform(0.0, math.pi * 2.0),
            )
        )

    def _find_aimed_barrel(self, aim_px: Tuple[int, int]) -> Optional[EnvProp3D]:
        """Allow aiming directly at intact medieval powder barrels for tactical explosions."""
        best: Optional[EnvProp3D] = None
        best_d = 95.0
        for prop in self.env_props:
            if prop.kind != "powder_barrel" or prop.destroyed:
                continue
            px, py, sc = self.renderer.proj.project(prop.lane_x, 0.12, prop.z)
            d = math.hypot(px - aim_px[0], py - aim_px[1])
            if d < max(52.0, 110.0 * sc) and d < best_d:
                best_d = d
                best = prop
        return best

    def _add_terrain_scar(self, kind: str, lane_x: float, z: float, radius: float) -> None:
        if len(self.terrain_scars) >= 24:
            self.terrain_scars.pop(0)
        self.terrain_scars.append(
            TerrainScar(
                kind=kind,
                lane_x=lane_x,
                z=max(0.06, min(0.96, z)),
                radius=radius,
                life=22.0,
                max_life=22.0,
                seed=self.rng.randint(1, 9999),
            )
        )

    def _apply_environmental_spell_effect(
        self,
        gesture: GestureType,
        lane_x: float,
        z: float,
        radius: float,
    ) -> None:
        """Damage, ignite, freeze, shatter, or regrow 3D medieval props & leave persistent terrain scars."""
        if gesture == GestureType.POINT:
            self._add_terrain_scar("crater", lane_x, z, radius=0.22)
        elif gesture == GestureType.FIST:
            self._add_terrain_scar("crater", lane_x, z, radius=0.34)
        elif gesture == GestureType.PEACE:
            self._add_terrain_scar("scorch", lane_x, z, radius=0.24)
        elif gesture == GestureType.HORNS:
            self._add_terrain_scar("frost", lane_x, z, radius=0.34)
        elif gesture == GestureType.THUMBS_UP:
            self._add_terrain_scar("bloom", lane_x, z, radius=0.36)
        elif gesture == GestureType.SPIDER:
            self._add_terrain_scar("void_rift", lane_x, z, radius=0.36)

        for prop in list(self.env_props):
            dist = math.hypot(prop.lane_x - lane_x, (prop.z - z) * 1.25)
            if dist > radius:
                continue

            prop.sway_kick = 1.0
            if gesture == GestureType.THUMBS_UP:
                # Nature's Blessing extinguishes fire and regrows destroyed/burned trees!
                prop.burn_timer = 0.0
                if prop.kind in ("oak_tree", "pine_tree"):
                    prop.destroyed = False
                    prop.hp = prop.max_hp
                    prop.bloom_timer = 12.0
                continue

            if prop.destroyed:
                continue

            if gesture in (GestureType.POINT, GestureType.FIST):
                dmg = 48.0 if gesture == GestureType.POINT else 85.0
                prop.frost_timer = 0.0
                if prop.kind in ("oak_tree", "pine_tree", "herald_banner"):
                    prop.burn_timer = max(prop.burn_timer, 7.5)
                prop.hp -= dmg
                if prop.hp <= 0.0:
                    self._destroy_env_prop(prop)

            elif gesture == GestureType.PEACE:
                prop.hp -= 38.0
                if prop.kind == "powder_barrel" or prop.hp <= 0.0:
                    self._destroy_env_prop(prop)

            elif gesture == GestureType.HORNS:
                prop.burn_timer = 0.0
                prop.frost_timer = 9.0

            elif gesture == GestureType.SPIDER:
                prop.hp -= 95.0
                if prop.hp <= 0.0:
                    self._destroy_env_prop(prop)

    def _destroy_env_prop(self, prop: EnvProp3D) -> None:
        if prop.destroyed:
            return
        prop.destroyed = True
        prop.burn_timer = 0.0
        px, py, _ = self.renderer.proj.project(prop.lane_x, 0.25, prop.z)

        if prop.kind == "powder_barrel":
            # Chain-reaction medieval gunpowder barrel explosion!
            self.screen_shake = max(self.screen_shake, 16.0)
            self.sfx.play_spell(GestureType.FIST)
            self._add_terrain_scar("crater", prop.lane_x, prop.z, radius=0.30)
            self._spawn_3d_sparks(prop.lane_x, 0.22, prop.z, (255, 145, 35), count=34)
            self.popups.append(CombatPopup("BARREL EXPLOSION!", px, py - 24, (255, 175, 55), large=True))
            for m in list(self.monsters):
                if abs(m.lane_x - prop.lane_x) <= 0.52 and abs(m.z - prop.z) <= 0.28:
                    self._damage_monster(m, 58.0, (255, 140, 40))
        elif prop.kind in ("oak_tree", "pine_tree"):
            self._spawn_3d_sparks(prop.lane_x, 0.35, prop.z, (245, 120, 35), count=20)
            self.popups.append(CombatPopup("TIMBER CHARRED!", px, py - 18, (255, 155, 70)))
        elif prop.kind == "stone_ruin":
            self._spawn_3d_sparks(prop.lane_x, 0.28, prop.z, (165, 168, 178), count=22)
            self.popups.append(CombatPopup("RUIN SHATTERED!", px, py - 18, (205, 210, 225)))

    def _update_environment(self, dt: float) -> None:
        for scar in list(self.terrain_scars):
            scar.life -= dt
            # Hot craters slightly scorch monsters walking directly over them; frost patches chill them
            if scar.kind == "crater" and scar.life > 14.0:
                for m in list(self.monsters):
                    if abs(m.lane_x - scar.lane_x) <= scar.radius and abs(m.z - scar.z) <= 0.12:
                        m.hp -= 9.5 * dt
                        if m.hp <= 0.0:
                            self._damage_monster(m, 1.0, (255, 130, 40))
            elif scar.kind == "frost":
                for m in self.monsters:
                    if abs(m.lane_x - scar.lane_x) <= scar.radius and abs(m.z - scar.z) <= 0.12:
                        m.frozen_timer = max(m.frozen_timer, 0.35)
            if scar.life <= 0.0:
                self.terrain_scars.remove(scar)

        for prop in self.env_props:
            prop.sway_kick = max(0.0, prop.sway_kick - dt * 2.5)
            prop.frost_timer = max(0.0, prop.frost_timer - dt)
            prop.bloom_timer = max(0.0, prop.bloom_timer - dt)
            if prop.burn_timer > 0.0 and not prop.destroyed:
                prop.burn_timer = max(0.0, prop.burn_timer - dt)
                prop.hp -= 6.5 * dt
                if self.rng.random() < 0.22:
                    self._spawn_3d_sparks(prop.lane_x, 0.42, prop.z, (255, 140, 40), count=1)
                if prop.hp <= 0.0:
                    self._destroy_env_prop(prop)

        # Periodically restock an intact powder barrel so environmental combos stay available across waves
        self.prop_respawn_timer -= dt
        if self.prop_respawn_timer <= 0.0:
            self.prop_respawn_timer = 11.0
            destroyed_barrels = [p for p in self.env_props if p.kind == "powder_barrel" and p.destroyed]
            if destroyed_barrels:
                b = self.rng.choice(destroyed_barrels)
                b.destroyed = False
                b.hp = b.max_hp

    def _update_monsters(self, dt: float) -> None:
        for m in list(self.monsters):
            m.hit_flash = max(0.0, m.hit_flash - dt)
            mult = 1.0
            if m.frozen_timer > 0.0:
                m.frozen_timer = max(0.0, m.frozen_timer - dt)
                mult = 0.22

            if m.z > 0.10:
                m.z = max(0.08, m.z - m.speed_z * mult * dt)
                m.lane_x += math.cos(self.time_sec * m.strafe_freq + m.anim_phase) * m.strafe_amp * mult * dt
                m.lane_x = max(-0.82, min(0.82, m.lane_x))
            else:
                # Monster is in melee/close range — attacks the mage periodically!
                m.attack_cooldown -= dt * mult
                if m.attack_cooldown <= 0.0:
                    m.attack_cooldown = 1.45
                    if self.shield_timer > 0.0:
                        m.z = min(0.95, m.z + 0.28)
                        self.popups.append(
                            CombatPopup("WARD BLOCKED!", self.width * 0.5, self.height * 0.45, (110, 225, 255), large=True)
                        )
                    else:
                        self.hp = max(0.0, self.hp - m.attack_damage)
                        self.hurt_flash = 0.65
                        self.screen_shake = max(self.screen_shake, 12.0)
                        self.sfx.play_hurt()
                        self.popups.append(
                            CombatPopup(f"-{int(m.attack_damage)} HP!", self.width * 0.5, self.height * 0.42, (255, 75, 80), large=True)
                        )

    def _spawn_3d_sparks(self, lane_x: float, height_y: float, z: float, color_rgb: RGB, count: int = 18) -> None:
        for _ in range(count):
            life = self.rng.uniform(0.28, 0.62)
            self.sparks_3d.append(
                Spark3D(
                    lane_x=lane_x,
                    height_y=height_y,
                    z=z,
                    vx=self.rng.uniform(-0.85, 0.85),
                    vy=self.rng.uniform(-0.25, 0.95),
                    vz=self.rng.uniform(-0.35, 0.35),
                    color_rgb=color_rgb,
                    size=self.rng.uniform(4.0, 9.0),
                    life=life,
                    max_life=life,
                )
            )

    def _update_fx(self, dt: float) -> None:
        for sp in list(self.sparks_3d):
            sp.life -= dt
            sp.lane_x += sp.vx * dt
            sp.height_y = max(0.0, sp.height_y + sp.vy * dt)
            sp.vy -= 1.4 * dt
            sp.z = max(0.02, min(1.05, sp.z + sp.vz * dt))
            if sp.life <= 0.0:
                self.sparks_3d.remove(sp)

        for pop in list(self.popups):
            pop.life -= dt
            pop.y -= 42.0 * dt
            if pop.life <= 0.0:
                self.popups.remove(pop)

    def render(
        self,
        target_surface: pygame.Surface,
        active_gesture: GestureType,
        detection: Optional[HandDetection],
        preview_rgb: Optional[np.ndarray],
        camera_active: bool,
        hands: Optional[List[HandDetection]] = None,
    ) -> None:
        """Render complete 3D graphical scene, spell animations, foreground mage, PiP cam, and HUD."""
        scene = pygame.Surface((self.width, self.height))
        self.renderer.draw_arena_background(scene, self.time_sec)

        # 1. Persistent environmental ground scars (craters, scorch, frost, wildflowers, void rifts)
        for scar in sorted(self.terrain_scars, key=lambda s: s.z, reverse=True):
            self.renderer.draw_terrain_scar(scene, scar, self.time_sec)

        # 2. Unified painter's algorithm depth-sort of 3D medieval props + approaching monsters
        renderables: List[Tuple[float, str, object]] = [
            (p.z, "prop", p) for p in self.env_props
        ] + [
            (m.z, "monster", m) for m in self.monsters
        ]
        renderables.sort(key=lambda item: item[0], reverse=True)
        for _, kind_tag, obj in renderables:
            if kind_tag == "prop":
                self.renderer.draw_env_prop_3d(scene, obj, self.time_sec)  # type: ignore[arg-type]
            else:
                self.renderer.draw_monster_3d(scene, obj, self.time_sec)  # type: ignore[arg-type]

        # 3. 3D sparks & debris
        for sp in self.sparks_3d:
            px, py, sc = self.renderer.proj.project(sp.lane_x, sp.height_y, sp.z)
            rad = max(2, int(round(sp.size * sc * (sp.life / max(1e-4, sp.max_life)))))
            pygame.draw.circle(scene, sp.color_rgb, (px, py), rad)

        # 4. Active multi-stage spell animations
        for anim in self.spell_anims:
            self.renderer.draw_spell_animation(scene, anim, self.time_sec)

        # 5. Velocity-scaled comet trail + aiming crosshair + target/barrel lock diamond
        aim_px = self.aim_screen_px()
        active_spell = SPELLS_BY_GESTURE.get(active_gesture)
        charge_ratio = self.get_charge_ratio(active_gesture)
        self._draw_aim_reticle(scene, aim_px, active_spell, charge_ratio)

        # 6. Swaying foreground meadow grass + First-Person Archmage Hands & Staff
        self.renderer.draw_foreground_foliage(scene, self.time_sec)
        self.staff_crystal_screen = self.renderer.draw_first_person_mage(
            scene,
            norm_aim=self.smooth_aim_norm,
            active_gesture=active_gesture,
            active_spell=active_spell,
            charge_ratio=charge_ratio,
            cast_recoil=self.cast_recoil,
            shield_active=(self.shield_timer > 0.0),
            time_sec=self.time_sec,
        )

        # Apply camera shake offset when blitting scene to window
        ox, oy = 0, 0
        if self.screen_shake > 0.5:
            s_amt = int(round(self.screen_shake))
            ox = self.rng.randint(-s_amt, s_amt)
            oy = self.rng.randint(-s_amt, s_amt)
        target_surface.fill((12, 8, 20))
        target_surface.blit(scene, (ox, oy))

        # Red damage flash overlay when struck
        if self.hurt_flash > 0.01:
            flash = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            pygame.draw.rect(flash, (220, 30, 40, int(115 * self.hurt_flash)), (0, 0, self.width, self.height), 26)
            target_surface.blit(flash, (0, 0))

        # Combat popups
        for pop in self.popups:
            font = self.font_md if pop.large else self.font_sm
            shadow = font.render(pop.text, True, (12, 10, 18))
            label = font.render(pop.text, True, pop.color_rgb)
            lx = int(round(pop.x - label.get_width() // 2))
            ly = int(round(pop.y))
            target_surface.blit(shadow, (lx + 2, ly + 2))
            target_surface.blit(label, (lx, ly))

        # HUD, Unlimited Spell Strip, Live 2-Hand Webcam PiP, and Interactive Spell Manual
        hand_list = hands if hands is not None else ([detection] if detection is not None else [])
        self._draw_hud(target_surface, active_gesture, detection, hand_list, preview_rgb, camera_active)
        self.manual.render(
            target_surface,
            active_gesture=active_gesture,
            hands=hand_list,
            preview_rgb=preview_rgb,
            camera_active=camera_active,
            time_sec=self.time_sec,
        )

    def _draw_aim_reticle(
        self,
        scene: pygame.Surface,
        aim_px: Tuple[int, int],
        active_spell: Optional[SpellSpec],
        charge_ratio: float,
    ) -> None:
        col = bgr_to_rgb(active_spell.color_bgr) if active_spell else (255, 235, 130)

        # Draw speed-correlated magical comet ribbon behind pointer
        if len(self.pointer_trail) >= 2:
            pts = list(self.pointer_trail)
            for idx in range(len(pts) - 1):
                x1, y1, _ = pts[idx]
                x2, y2, spd2 = pts[idx + 1]
                frac = (idx + 1) / len(pts)
                width_px = max(1, int(round((2.0 + min(12.0, spd2 * 5.5)) * frac)))
                trail_col = clamp_rgb(
                    col[0] * (0.45 + 0.55 * frac),
                    col[1] * (0.45 + 0.55 * frac),
                    col[2] * (0.45 + 0.55 * frac),
                )
                pygame.draw.line(scene, trail_col, (x1, y1), (x2, y2), width_px)

        locked = self.find_locked_monster(aim_px)
        if locked is not None:
            lx, ly, sc = self.renderer.proj.project(locked.lane_x, 0.25, locked.z)
            d_rad = max(20, int(52 * sc))
            diamond = [(lx, ly - d_rad), (lx + d_rad, ly), (lx, ly + d_rad), (lx - d_rad, ly)]
            pygame.draw.polygon(scene, (255, 235, 95), diamond, 2)
        else:
            barrel = self._find_aimed_barrel(aim_px)
            if barrel is not None:
                bx, by, sc = self.renderer.proj.project(barrel.lane_x, 0.14, barrel.z)
                b_rad = max(16, int(36 * sc))
                pygame.draw.circle(scene, (255, 145, 45), (bx, by), b_rad, 2)

        ax, ay = aim_px
        outer_r = 18 + int(min(10.0, self.current_hand_speed * 4.5))
        pygame.draw.circle(scene, col, (ax, ay), outer_r, 2)
        pygame.draw.circle(scene, (255, 255, 255), (ax, ay), 4)
        if charge_ratio > 0.02:
            arc_rect = pygame.Rect(ax - (outer_r + 7), ay - (outer_r + 7), (outer_r + 7) * 2, (outer_r + 7) * 2)
            pygame.draw.arc(scene, col, arc_rect, math.pi / 2, math.pi / 2 + charge_ratio * math.pi * 2.0, 4)

    def _draw_hud(
        self,
        screen: pygame.Surface,
        active_gesture: GestureType,
        detection: Optional[HandDetection],
        hands: List[HandDetection],
        preview_rgb: Optional[np.ndarray],
        camera_active: bool,
    ) -> None:
        # Top-Left Medieval Archmage Status Panel (HP, Unlimited Magic Badge, Manual Button, Wave, Score)
        panel = pygame.Surface((436, 112), pygame.SRCALPHA)
        pygame.draw.rect(panel, (26, 19, 14, 215), (0, 0, 436, 112), border_radius=12)
        pygame.draw.rect(panel, (218, 182, 92, 235), (0, 0, 436, 112), 2, border_radius=12)
        screen.blit(panel, (16, 14))

        # HP Bar (No Magic/Mana Meter — Unlimited Spellcasting!)
        pygame.draw.rect(screen, (48, 24, 28), (30, 26, 224, 22), border_radius=6)
        hp_w = int(224 * (self.hp / self.max_hp))
        if hp_w > 0:
            pygame.draw.rect(screen, (230, 58, 72), (30, 26, hp_w, 22), border_radius=6)
        screen.blit(self.font_xs.render(f"VITALITY {int(round(self.hp))}/{int(self.max_hp)}", True, (255, 245, 245)), (38, 28))

        # Clickable Golden [M] SPELL MANUAL Button (replaces old mana bar!)
        self.manual_btn_rect = pygame.Rect(30, 54, 224, 26)
        pygame.draw.rect(screen, (92, 66, 30), self.manual_btn_rect, border_radius=6)
        pygame.draw.rect(screen, (245, 205, 95), self.manual_btn_rect, 2, border_radius=6)
        screen.blit(
            self.font_xs.render("[M / TAB] SPELL MANUAL (16)", True, (255, 242, 185)),
            (40, 58),
        )

        # Wave, Score & Combo
        screen.blit(self.font_md.render(f"WAVE {self.wave}", True, (250, 215, 95)), (270, 22))
        screen.blit(self.font_sm.render(f"SCORE: {self.score}", True, (235, 235, 245)), (270, 50))
        if self.combo > 1:
            screen.blit(self.font_xs.render(f"{self.combo}x ARCANE COMBO!", True, (255, 165, 70)), (270, 75))
        else:
            screen.blit(self.font_xs.render("UNLIMITED ARCANA", True, (115, 240, 155)), (270, 75))

        ctrl = "1-Hand [1-0]  |  2-Hand Fusions [Z X V B N G]  |  [M] Manual"
        screen.blit(self.font_xs.render(ctrl, True, (205, 192, 162)), (30, 88))

        # Center Banner Announcement
        if self.banner_timer > 0.0 and self.banner_text:
            lbl = self.font_lg.render(self.banner_text, True, self.banner_color)
            shd = self.font_lg.render(self.banner_text, True, (10, 8, 18))
            bx = self.width // 2 - lbl.get_width() // 2
            screen.blit(shd, (bx + 2, 26))
            screen.blit(lbl, (bx, 24))

        # Top-Right Picture-in-Picture (PiP) Dual-Hand Webcam Mirror + Hand Speed Bar
        if self.show_pip:
            pw, ph = 260, 165
            px, py = self.width - pw - 18, 14
            pip_box = pygame.Rect(px - 4, py - 4, pw + 8, ph + 62)
            pip_bg = pygame.Surface((pip_box.width, pip_box.height), pygame.SRCALPHA)
            pygame.draw.rect(pip_bg, (24, 18, 14, 215), (0, 0, pip_box.width, pip_box.height), border_radius=10)
            screen.blit(pip_bg, (pip_box.x, pip_box.y))

            active_sp = SPELLS_BY_GESTURE.get(active_gesture)
            border_col = bgr_to_rgb(active_sp.color_bgr) if active_sp else (218, 182, 92)
            pygame.draw.rect(screen, border_col, pip_box, 2, border_radius=10)

            if preview_rgb is not None and camera_active:
                cam_surf = pygame.image.frombuffer(preview_rgb.tobytes(), (preview_rgb.shape[1], preview_rgb.shape[0]), "RGB")
                screen.blit(cam_surf, (px, py))
            else:
                pygame.draw.rect(screen, (34, 28, 24), (px, py, pw, ph))
                msg = "MOUSE + KEYS [1-0 / Z-G]" if not camera_active else "Initializing Camera..."
                t_surf = self.font_sm.render(msg, True, (240, 225, 185))
                screen.blit(t_surf, (px + pw // 2 - t_surf.get_width() // 2, py + ph // 2 - 10))

            # Hand Count Pill on top corner of PiP
            n_hands = len(hands)
            pill_col = (46, 138, 68) if n_hands >= 2 else ((45, 95, 145) if n_hands == 1 else (70, 58, 48))
            pill_txt = f"{n_hands} HAND{'S' if n_hands != 1 else ''} TRACKED" + (" [FUSION!]" if n_hands >= 2 else "")
            pygame.draw.rect(screen, pill_col, (px + 6, py + 6, 152 if n_hands >= 2 else 112, 20), border_radius=5)
            screen.blit(self.font_xs.render(pill_txt, True, (255, 255, 255)), (px + 11, py + 7))

            if active_sp is not None:
                mode_tag = "2H" if active_sp.is_two_handed else "1H"
                cap_txt = f"[{mode_tag}] {active_sp.spell_name} ({active_sp.gesture_label})"
                cap_col = bgr_to_rgb(active_sp.color_bgr)
            else:
                cap_txt = "1 or 2 Hands Ready | [M] Learn Spells"
                cap_col = (235, 225, 195)
            screen.blit(self.font_xs.render(cap_txt, True, cap_col), (px + 4, py + ph + 6))

            spd_ratio = min(1.0, self.current_hand_speed / 2.2)
            spd_col = (255, 185, 55) if self.current_hand_speed >= 0.85 else (95, 225, 245)
            spd_label = f"HAND SPEED {self.current_hand_speed:.1f}x" + (" KINETIC!" if self.current_hand_speed >= 0.85 else "")
            screen.blit(self.font_xs.render(spd_label, True, spd_col), (px + 4, py + ph + 26))
            pygame.draw.rect(screen, (48, 42, 38), (px + 148, py + ph + 30, 108, 10), border_radius=4)
            if spd_ratio > 0.01:
                pygame.draw.rect(screen, spd_col, (px + 148, py + ph + 30, int(108 * spd_ratio), 10), border_radius=4)

        # Compact Bottom Quick-Reference Strip (18 Unlimited Spells: 2 rows of 9)
        if self.show_hotbar and not self.manual.is_open:
            all_spells = list(SPELLS_BY_GESTURE.items())
            cols = 9
            gap_x, gap_y = 6, 5
            card_w = max(82, min(158, (self.width - 28 - (cols - 1) * gap_x) // cols))
            card_h = 34
            total_w = cols * card_w + (cols - 1) * gap_x
            start_x = (self.width - total_w) // 2
            base_y = self.height - (card_h * 2 + gap_y + 10)

            for idx, (gest, sp) in enumerate(all_spells):
                r_i = idx // cols
                c_i = idx % cols
                cx = start_x + c_i * (card_w + gap_x)
                cy = base_y + r_i * (card_h + gap_y)
                is_active = active_gesture == gest
                sp_rgb = bgr_to_rgb(sp.color_bgr)
                cd = self.cooldowns[gest]

                card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
                bg_col = (44, 34, 24, 232) if is_active else (24, 18, 14, 190)
                pygame.draw.rect(card, bg_col, (0, 0, card_w, card_h), border_radius=7)
                if cd > 0.0:
                    cd_w = int(card_w * min(1.0, cd / max(0.1, sp.cooldown)))
                    pygame.draw.rect(card, (10, 8, 8, 175), (0, 0, cd_w, card_h), border_radius=7)
                b_col = sp_rgb if is_active else ((165, 118, 55) if sp.is_two_handed else (105, 88, 62))
                pygame.draw.rect(card, (*b_col, 245), (0, 0, card_w, card_h), 2 if is_active else 1, border_radius=7)
                screen.blit(card, (cx, cy))

                tag = "2H" if sp.is_two_handed else "1H"
                line = f"[{sp.key_hint}] {sp.spell_name}"
                screen.blit(self.font_xs.render(line, True, sp_rgb), (cx + 6, cy + 2))
                sub = f"CD {cd:.1f}s" if cd > 0.0 else f"{tag}: {sp.gesture_label}"
                screen.blit(self.font_xs.render(sub, True, (220, 212, 195)), (cx + 6, cy + 17))

        # Game Over Screen
        if self.game_over:
            veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            veil.fill((10, 6, 18, 195))
            screen.blit(veil, (0, 0))

            t1 = self.font_xl.render("YOU HAVE FALLEN IN DUEL", True, (245, 75, 90))
            t2 = self.font_md.render(
                f"Final Score: {self.score}   |   Waves Reached: {self.wave}   |   Monsters Banished: {self.kills}",
                True,
                (235, 235, 245),
            )
            t3 = self.font_md.render("Press [R] to Rise Again   or   [ESC / Q] to Exit", True, (130, 220, 255))
            screen.blit(t1, (self.width // 2 - t1.get_width() // 2, self.height // 2 - 75))
            screen.blit(t2, (self.width // 2 - t2.get_width() // 2, self.height // 2 - 5))
            screen.blit(t3, (self.width // 2 - t3.get_width() // 2, self.height // 2 + 45))


def run_graphical_game(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    force_demo: bool = False,
) -> None:
    """Launch the 60 FPS Pygame First-Person Mage Duel with live threaded webcam CV."""
    pygame.init()
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Arcane Hand Caster - First-Person CV Mage Duel")
    clock = pygame.time.Clock()

    game = FirstPersonMageGame(width=width, height=height, enable_audio=True)
    cam_worker = CameraGestureWorker(
        camera_index=camera_index,
        preview_size=(260, 165),
        enabled=not force_demo,
    )
    cam_worker.start()

    running = True
    try:
        while running:
            dt = clock.tick(60) / 1000.0

            manual_test_cast: Optional[GestureType] = None
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if game.manual.is_open:
                            game.manual.is_open = False
                        else:
                            running = False
                    elif event.key == pygame.K_q and not game.manual.is_open:
                        running = False
                    elif event.key in (pygame.K_m, pygame.K_TAB):
                        game.manual.toggle()
                    elif game.manual.is_open:
                        manual_test_cast = game.manual.handle_event(event)
                    elif event.key == pygame.K_r:
                        game.reset()
                    elif event.key == pygame.K_h:
                        game.show_hotbar = not game.show_hotbar
                    elif event.key == pygame.K_c:
                        game.show_pip = not game.show_pip
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if game.manual.is_open:
                        game.manual.handle_event(event)
                    elif game.manual_btn_rect.collidepoint(*event.pos):
                        game.manual.toggle()

            if manual_test_cast is not None and manual_test_cast in SPELLS_BY_GESTURE:
                game.cooldowns[manual_test_cast] = 0.0
                game._cast_spell(SPELLS_BY_GESTURE[manual_test_cast])

            # Check keyboard override (holding 1..0 or Z/X/V/B/N/G works anytime!)
            pressed = pygame.key.get_pressed()
            key_gesture = GestureType.NONE
            for k_code, gest in KEY_TO_GESTURE.items():
                if pressed[k_code]:
                    key_gesture = gest
                    break

            cam_state = cam_worker.get_state()
            mx, my = pygame.mouse.get_pos()
            mouse_norm = (mx / max(1, width), my / max(1, height))

            if key_gesture != GestureType.NONE:
                active_gesture = key_gesture
                using_cam_hand = bool(cam_state.camera_active and cam_state.hands)
                aim_norm = cam_state.norm_aim if using_cam_hand else mouse_norm
                h_vel = cam_state.hand_velocity if using_cam_hand else None
                h_spd = cam_state.hand_speed if using_cam_hand else None
                tracked = True
            elif cam_state.camera_active and cam_state.hands:
                active_gesture = cam_state.resolved_gesture
                aim_norm = cam_state.norm_aim
                h_vel = cam_state.hand_velocity
                h_spd = cam_state.hand_speed
                tracked = True
            else:
                active_gesture = GestureType.NONE
                aim_norm = mouse_norm if not cam_state.camera_active else game.smooth_aim_norm
                h_vel = None if not cam_state.camera_active else (0.0, 0.0)
                h_spd = None if not cam_state.camera_active else 0.0
                tracked = not cam_state.camera_active

            game.step(
                dt,
                active_gesture=active_gesture,
                target_norm_aim=aim_norm,
                hand_velocity=h_vel,
                hand_speed=h_spd,
                hand_tracked=tracked,
            )
            cam_worker.set_visual_feedback(
                charge_ratio=game.get_charge_ratio(active_gesture),
                phase_rad=game.time_sec * 2.6,
            )
            game.render(
                screen,
                active_gesture=active_gesture,
                detection=cam_state.detection,
                preview_rgb=cam_state.preview_rgb,
                camera_active=cam_state.camera_active,
                hands=cam_state.hands,
            )
            pygame.display.flip()
    finally:
        cam_worker.stop()
        pygame.quit()
