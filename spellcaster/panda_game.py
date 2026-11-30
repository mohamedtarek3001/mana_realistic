"""Hardware-accelerated 3D Panda3D Medieval Highland Spell-Casting Game with 2-Hand CV & Unlimited Spells."""

from collections import deque
from dataclasses import dataclass
import math
import os
import random
import time
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from panda3d.core import (
    CardMaker,
    ClockObject,
    NodePath,
    Point2,
    Point3,
    Texture,
    TransparencyAttrib,
    Vec3,
    WindowProperties,
    loadPrcFileData,
)
import pygame

from spellcaster.camera_worker import CameraGestureWorker
from spellcaster.fp_renderer import RGB, bgr_to_rgb, clamp_rgb
from spellcaster.gesture_detector import HandDetection
from spellcaster.mesh_builder import make_ring_disc_node
from spellcaster.panda_spells_and_actors import (
    FirstPersonMageRig3D,
    Monster3DActor,
    SpellVFXManager3D,
    bgr_to_rgba,
)
from spellcaster.panda_world import MedievalHighlandWorld3D, WorldProp3D
from spellcaster.sfx import SpellSoundBank
from spellcaster.spell_manual import SpellManualUI
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellSpec


PANDA_KEY_TO_GESTURE: Dict[str, GestureType] = {
    "1": GestureType.POINT,
    "2": GestureType.PEACE,
    "3": GestureType.OPEN_PALM,
    "4": GestureType.FIST,
    "5": GestureType.HORNS,
    "6": GestureType.THUMBS_UP,
    "7": GestureType.SPIDER,
    "8": GestureType.L_SIGN,
    "9": GestureType.THREE_FINGERS,
    "0": GestureType.SHAKA,
    "z": GestureType.DUAL_PALM,
    "x": GestureType.DUAL_FIST,
    "v": GestureType.DUAL_PEACE,
    "b": GestureType.FIRESTORM_FUSION,
    "n": GestureType.DUAL_HORNS,
    "g": GestureType.DUAL_SPIDER,
}


@dataclass
class HudPopup:
    text: str
    nx: float
    ny: float
    color_rgb: RGB
    life: float = 1.0
    large: bool = False


class Panda3DMageDuelApp:
    """
    True GPU-accelerated 3D Medieval Highland Spell-Casting Video Game powered by Panda3D,
    dual-hand MediaPipe computer vision, velocity-correlated pointer physics, deformable 3D
    craters, and an interactive Illustrated Spell Manual.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        camera_index: int = 0,
        force_demo: bool = False,
        headless: bool = False,
        enable_audio: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.headless = headless
        self.rng = random.Random(42)

        if headless:
            loadPrcFileData("", "window-type offscreen\naudio-library-name null\nsync-video false")
        else:
            loadPrcFileData(
                "",
                f"win-size {width} {height}\n"
                "window-title Arcane Hand Caster 3D - Medieval Highland Edition\n"
                "framebuffer-multisample 1\n"
                "multisamples 4\n"
                "sync-video true\n"
                "audio-library-name null",
            )

        from direct.showbase.ShowBase import ShowBase

        self.base = ShowBase()
        self.base.disableMouse()
        self.base.setBackgroundColor(0.28, 0.62, 0.94, 1.0)
        self.base.camLens.setFov(66.0)
        self.base.camLens.setNearFar(0.30, 340.0)
        self.base.camera.setPos(0.0, 0.0, 4.4)

        # Initialize Pygame font/surface engine for crisp anti-aliased HUD & Illustrated Spell Manual
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy" if headless else os.environ.get("SDL_VIDEODRIVER", ""))
        pygame.font.init()
        self.font_xs = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 22, bold=True)
        self.font_lg = pygame.font.SysFont("segoeui", 33, bold=True)
        self.font_xl = pygame.font.SysFont("segoeui", 48, bold=True)

        self.hud_surface = pygame.Surface((width, height), pygame.SRCALPHA)
        self.manual = SpellManualUI(width, height)
        self.manual_btn_rect = pygame.Rect(30, 54, 224, 26)
        self._setup_hud_overlay_card()

        # Build 3D World, First-Person 3D Mage Rig, 3D Aim Rune, and 3D Spell VFX Manager
        self.world = MedievalHighlandWorld3D(self.base.render, rng_seed=42)
        self.mage_rig = FirstPersonMageRig3D(self.base.camera, self.base.render)
        self.vfx = SpellVFXManager3D(self.base.render)
        self.monsters_root = self.base.render.attachNewNode("monsters_3d_root")

        self.aim_ring_3d = make_ring_disc_node("aim_ring_3d", 1.35, 1.85, slices=28, color=(1.0, 0.92, 0.45, 0.92))
        self.aim_ring_3d.setLightOff(1)
        self.aim_ring_3d.reparentTo(self.base.render)

        self.sfx = SpellSoundBank(enabled=(enable_audio and not headless))

        # Background 2-Hand Webcam CV Worker
        self.cam_worker = CameraGestureWorker(
            camera_index=camera_index,
            preview_size=(260, 165),
            enabled=(not force_demo and not headless),
        )
        self.cam_worker.start()

        # Input state
        self.held_keys: set = set()
        self._bind_inputs()

        self.show_pip: bool = True
        self.show_hotbar: bool = True
        self.time_sec: float = 0.0
        self._hud_frame_counter: int = 0
        self.reset_game()

        if not headless:
            self.base.taskMgr.add(self._frame_task, "Main3DGameLoop")

    def _setup_hud_overlay_card(self) -> None:
        self.hud_tex = Texture("hud_overlay_tex")
        self.hud_tex.setup2dTexture(self.width, self.height, Texture.T_unsigned_byte, Texture.F_rgba)
        self.hud_tex.setMinfilter(Texture.FTLinear)
        self.hud_tex.setMagfilter(Texture.FTLinear)

        cm = CardMaker("hud_fullscreen_quad")
        cm.setFrame(-1.0, 1.0, -1.0, 1.0)
        self.hud_card = self.base.render2d.attachNewNode(cm.generate())
        self.hud_card.setTexture(self.hud_tex)
        self.hud_card.setTransparency(TransparencyAttrib.MAlpha)

    def _bind_inputs(self) -> None:
        for key_str in PANDA_KEY_TO_GESTURE:
            self.base.accept(key_str, self._on_key_down, [key_str])
            self.base.accept(f"{key_str}-up", self._on_key_up, [key_str])

        self.base.accept("escape", self._on_escape)
        self.base.accept("q", self._on_quit_key)
        self.base.accept("m", self._toggle_manual)
        self.base.accept("tab", self._toggle_manual)
        self.base.accept("r", self.reset_game)
        self.base.accept("c", self._toggle_pip)
        self.base.accept("h", self._toggle_hotbar)
        self.base.accept("arrow_up", self._manual_nav, [pygame.K_UP])
        self.base.accept("arrow_down", self._manual_nav, [pygame.K_DOWN])
        self.base.accept("arrow_left", self._manual_nav, [pygame.K_LEFT])
        self.base.accept("arrow_right", self._manual_nav, [pygame.K_RIGHT])
        self.base.accept("space", self._manual_nav, [pygame.K_SPACE])
        self.base.accept("enter", self._manual_nav, [pygame.K_RETURN])
        self.base.accept("mouse1", self._on_mouse_click)

    def _on_key_down(self, k: str) -> None:
        self.held_keys.add(k)

    def _on_key_up(self, k: str) -> None:
        self.held_keys.discard(k)

    def _on_escape(self) -> None:
        if self.manual.is_open:
            self.manual.is_open = False
        else:
            self.shutdown()

    def _on_quit_key(self) -> None:
        if not self.manual.is_open:
            self.shutdown()

    def _toggle_manual(self) -> None:
        self.manual.toggle()

    def _toggle_pip(self) -> None:
        self.show_pip = not self.show_pip

    def _toggle_hotbar(self) -> None:
        self.show_hotbar = not self.show_hotbar

    def _manual_nav(self, pg_key: int) -> None:
        if not self.manual.is_open:
            return
        fake_evt = pygame.event.Event(pygame.KEYDOWN, key=pg_key)
        chosen = self.manual.handle_event(fake_evt)
        if chosen is not None and chosen in SPELLS_BY_GESTURE:
            self.cooldowns[chosen] = 0.0
            self._cast_spell_3d(SPELLS_BY_GESTURE[chosen])

    def _on_mouse_click(self) -> None:
        if not self.base.mouseWatcherNode.hasMouse():
            return
        mpos = self.base.mouseWatcherNode.getMouse()
        px = int((mpos.x * 0.5 + 0.5) * self.width)
        py = int((0.5 - mpos.y * 0.5) * self.height)
        if self.manual.is_open:
            fake_evt = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(px, py))
            self.manual.handle_event(fake_evt)
        elif self.manual_btn_rect.collidepoint(px, py):
            self.manual.toggle()

    def reset_game(self) -> None:
        self.hp: float = 100.0
        self.max_hp: float = 100.0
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
        self.cam_heading: float = 0.0
        self.cam_pitch: float = -4.5
        self.pointer_trail: Deque[Tuple[int, int, float]] = deque(maxlen=18)
        self.staff_crystal_world = Vec3(0.9, 2.4, 3.8)

        if hasattr(self, "monsters"):
            for m in self.monsters:
                m.destroy()
        self.monsters: List[Monster3DActor] = []
        self.popups: List[HudPopup] = []
        self.vfx.clear()
        self.world.terrain.reset_terrain()
        self.world.populate_props()

        self.spawn_timer: float = 0.5
        self.barrel_respawn_timer: float = 11.0
        self.banner_text: str = "3D HIGHLAND REALM - 1 OR 2 HANDS UNLIMITED MAGIC!"
        self.banner_color: RGB = (255, 232, 125)
        self.banner_timer: float = 3.2

    def get_charge_ratio(self, gesture: GestureType) -> float:
        sp = SPELLS_BY_GESTURE.get(gesture)
        if sp is None or gesture != self.charging_gesture:
            return 0.0
        return max(0.0, min(1.0, self.charge_elapsed / max(0.05, sp.charge_time)))

    def aim_world_point(self) -> Vec3:
        """Map normalized 2D pointer `(smooth_aim_norm)` onto the 3D Highland Valley surface."""
        nx, ny = self.smooth_aim_norm
        # ny: 0.0 (far horizon y=108) .. 1.0 (near foreground y=14)
        wy = 108.0 - max(0.04, min(0.96, ny)) * 92.0
        spread_x = 12.0 + (wy / 108.0) * 26.0
        wx = (nx - 0.5) * 2.0 * spread_x - (self.cam_heading * 0.42)
        wx = max(-36.0, min(36.0, wx))
        wz = self.world.terrain.get_height_at(wx, wy)
        return Vec3(wx, wy, wz)

    def project_world_to_screen_norm(self, pt_world: Vec3) -> Optional[Tuple[float, float]]:
        rel = self.base.cam.getRelativePoint(self.base.render, Point3(pt_world))
        if rel.y <= 0.2:
            return None
        p2 = Point2()
        if not self.base.camLens.project(rel, p2):
            return None
        return (p2.x * 0.5 + 0.5, 0.5 - p2.y * 0.5)

    def _find_locked_target_3d(self, aim_w: Vec3) -> Tuple[Optional[Monster3DActor], Optional[WorldProp3D]]:
        best_m: Optional[Monster3DActor] = None
        best_md = 8.5
        for m in self.monsters:
            d = math.hypot(m.x - aim_w.x, (m.y - aim_w.y) * 0.65)
            if d < best_md:
                best_md = d
                best_m = m
        if best_m is not None:
            return best_m, None

        best_b: Optional[WorldProp3D] = None
        best_bd = 6.5
        for p in self.world.props:
            if p.kind == "powder_barrel" and not p.destroyed:
                d = math.hypot(p.x - aim_w.x, (p.y - aim_w.y) * 0.7)
                if d < best_bd:
                    best_bd = d
                    best_b = p
        return None, best_b

    def step(
        self,
        dt: float,
        active_gesture: GestureType,
        target_norm_aim: Tuple[float, float],
        hand_velocity: Optional[Tuple[float, float]] = None,
        hand_speed: Optional[float] = None,
        hand_tracked: bool = True,
        hands: Optional[List[HandDetection]] = None,
        preview_rgb: Optional[np.ndarray] = None,
        camera_active: bool = False,
    ) -> Optional[SpellSpec]:
        """Advance one simulation & 3D animation tick."""
        dt = max(0.0, min(dt, 0.1))
        self.time_sec += dt

        self._update_velocity_pointer_and_3d_camera(
            dt=dt,
            target_norm_aim=target_norm_aim,
            hand_velocity=hand_velocity,
            hand_speed=hand_speed,
            hand_tracked=hand_tracked,
        )

        self.hurt_flash = max(0.0, self.hurt_flash - dt * 2.2)
        self.screen_shake = max(0.0, self.screen_shake - dt * 26.0)
        self.cast_recoil = max(0.0, self.cast_recoil - dt * 2.8)
        self.banner_timer = max(0.0, self.banner_timer - dt)

        if self.combo_timer > 0.0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            if self.combo_timer == 0.0:
                self.combo = 0

        for pop in list(self.popups):
            pop.life -= dt
            pop.ny -= 0.06 * dt
            if pop.life <= 0.0:
                self.popups.remove(pop)

        active_spell = SPELLS_BY_GESTURE.get(active_gesture)
        charge_ratio = self.get_charge_ratio(active_gesture)

        # Animate 3D First-Person Archmage Gauntlet, Fingers & Crystal Staff
        self.staff_crystal_world = self.mage_rig.update(
            dt=dt,
            time_sec=self.time_sec,
            norm_aim=self.smooth_aim_norm,
            active_gesture=active_gesture,
            active_spell=active_spell,
            charge_ratio=charge_ratio,
            cast_recoil=self.cast_recoil,
            shield_active=(self.shield_timer > 0.0),
            render_root=self.base.render,
        )

        # Position 3D Aim Rune Ring on the 3D terrain (or locked target)
        aim_w = self.aim_world_point()
        locked_m, locked_b = self._find_locked_target_3d(aim_w)
        if locked_m is not None:
            ring_pos = Vec3(locked_m.x, locked_m.y, self.world.terrain.get_height_at(locked_m.x, locked_m.y) + 0.30)
        elif locked_b is not None:
            ring_pos = Vec3(locked_b.x, locked_b.y, self.world.terrain.get_height_at(locked_b.x, locked_b.y) + 0.30)
        else:
            ring_pos = aim_w + Vec3(0.0, 0.0, 0.30)
        self.aim_ring_3d.setPos(ring_pos)
        self.aim_ring_3d.setH((self.time_sec * 95.0) % 360.0)
        self.aim_ring_3d.setScale(1.0 + 0.45 * charge_ratio + min(0.5, self.current_hand_speed * 0.2))
        if active_spell is not None:
            self.aim_ring_3d.setColorScale(*bgr_to_rgba(active_spell.color_bgr, 0.92))
        else:
            self.aim_ring_3d.setColorScale(1.0, 0.92, 0.45, 0.85)

        if self.game_over or self.manual.is_open:
            self._refresh_hud_texture(active_gesture, hands or [], preview_rgb, camera_active, force=True)
            return None

        self.shield_timer = max(0.0, self.shield_timer - dt)
        for g in self.cooldowns:
            self.cooldowns[g] = max(0.0, self.cooldowns[g] - dt)

        cast_spec = self._update_charging_unlimited(dt, active_gesture)
        self._update_spawning_3d(dt)
        self._update_active_void_pull(dt)
        self.vfx.update(dt, self.time_sec)

        burned_props = self.world.update(dt, self.time_sec)
        for bp in burned_props:
            self._destroy_prop_3d(bp)

        self._update_monsters_3d(dt)

        # Periodically restock a destroyed powder barrel so environmental combos stay fresh
        self.barrel_respawn_timer -= dt
        if self.barrel_respawn_timer <= 0.0:
            self.barrel_respawn_timer = 12.0
            dead_barrels = [p for p in self.world.props if p.kind == "powder_barrel" and p.destroyed]
            if dead_barrels:
                rb = self.rng.choice(dead_barrels)
                rb.destroyed = False
                rb.hp = rb.max_hp
                rb.intact_np.show()
                rb.stump_np.hide()

        if self.hp <= 0.0:
            self.hp = 0.0
            self.game_over = True

        # Refresh 2D OpenGL HUD overlay every 2nd frame (~30 Hz) for blazing 60+ FPS 3D speed
        self._hud_frame_counter += 1
        if self._hud_frame_counter % 2 == 0 or cast_spec is not None or self.headless:
            self._refresh_hud_texture(active_gesture, hands or [], preview_rgb, camera_active)

        return cast_spec

    def _update_velocity_pointer_and_3d_camera(
        self,
        dt: float,
        target_norm_aim: Tuple[float, float],
        hand_velocity: Optional[Tuple[float, float]],
        hand_speed: Optional[float],
        hand_tracked: bool,
    ) -> None:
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
            if spd < 0.035:
                eff_vx, eff_vy = 0.0, 0.0
            else:
                gain = 0.72 + 1.55 * min(2.4, (spd ** 1.15))
                eff_vx, eff_vy = vx * gain, vy * gain

            self.pointer_vel = (
                self.pointer_vel[0] * 0.62 + eff_vx * 0.38,
                self.pointer_vel[1] * 0.62 + eff_vy * 0.38,
            )
            anchor = min(1.0, dt * (2.6 + spd * 2.2))
            nx = self.smooth_aim_norm[0] + self.pointer_vel[0] * dt + (target_norm_aim[0] - self.smooth_aim_norm[0]) * anchor
            ny = self.smooth_aim_norm[1] + self.pointer_vel[1] * dt + (target_norm_aim[1] - self.smooth_aim_norm[1]) * anchor
        else:
            damp = math.exp(-6.5 * dt)
            self.pointer_vel = (self.pointer_vel[0] * damp, self.pointer_vel[1] * damp)
            nx = self.smooth_aim_norm[0] + self.pointer_vel[0] * dt
            ny = self.smooth_aim_norm[1] + self.pointer_vel[1] * dt

        self.smooth_aim_norm = (max(0.04, min(0.96, nx)), max(0.04, min(0.96, ny)))

        # Rotate real 3D OpenGL Camera with smooth head-turn yaw, pitch, and kinetic roll!
        goal_h = -(self.smooth_aim_norm[0] - 0.5) * 26.0 - max(-4.0, min(4.0, self.pointer_vel[0] * 1.6))
        goal_p = -5.5 + (0.48 - self.smooth_aim_norm[1]) * 16.0
        lerp_c = min(1.0, dt * 7.5)
        self.cam_heading += (goal_h - self.cam_heading) * lerp_c
        self.cam_pitch += (goal_p - self.cam_pitch) * lerp_c

        shake_h = self.rng.uniform(-1, 1) * self.screen_shake * 0.14 if self.screen_shake > 0.3 else 0.0
        shake_p = self.rng.uniform(-1, 1) * self.screen_shake * 0.14 if self.screen_shake > 0.3 else 0.0
        roll_lean = max(-3.5, min(3.5, -self.pointer_vel[0] * 1.4))
        self.base.camera.setHpr(self.cam_heading + shake_h, self.cam_pitch + shake_p, roll_lean)

        px = int(round(self.smooth_aim_norm[0] * self.width))
        py = int(round((0.16 + self.smooth_aim_norm[1] * 0.62) * self.height))
        self.pointer_trail.append((px, py, self.current_hand_speed))

    def _update_charging_unlimited(self, dt: float, gesture: GestureType) -> Optional[SpellSpec]:
        sp = SPELLS_BY_GESTURE.get(gesture)
        if sp is None:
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
        if self.charge_elapsed >= sp.charge_time:
            self.charge_elapsed = 0.0
            self._cast_spell_3d(sp)
            return sp
        return None

    def _cast_spell_3d(self, spell: SpellSpec) -> None:
        self.cooldowns[spell.gesture] = spell.cooldown
        self.cast_recoil = 1.0
        self.sfx.play_spell(spell.gesture)

        kinetic_mult = 1.0 + min(0.30, max(0.0, self.current_hand_speed - 0.75) * 0.22)
        eff_dmg = spell.damage * kinetic_mult
        spell_rgb = bgr_to_rgb(spell.color_bgr)
        k_tag = "  [KINETIC SLING!]" if kinetic_mult >= 1.12 else ""
        self.banner_text = f"{spell.spell_name.upper()}  [{spell.category.value}]{k_tag}"
        self.banner_color = spell_rgb
        self.banner_timer = 1.2

        aim_w = self.aim_world_point()
        locked_m, locked_b = self._find_locked_target_3d(aim_w)
        if locked_m is not None:
            tgt = Vec3(locked_m.x, locked_m.y, self.world.terrain.get_height_at(locked_m.x, locked_m.y))
        elif locked_b is not None:
            tgt = Vec3(locked_b.x, locked_b.y, self.world.terrain.get_height_at(locked_b.x, locked_b.y))
        else:
            tgt = aim_w

        g = spell.gesture
        if g == GestureType.POINT:
            def impact_fb(tp: Vec3 = tgt, d: float = eff_dmg) -> None:
                self.screen_shake = max(self.screen_shake, 8.0)
                self._apply_3d_environmental_effect(GestureType.POINT, tp.x, tp.y, radius=7.5)
                self._damage_monsters_in_radius(tp.x, tp.y, 8.2, d, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.68, on_impact=impact_fb)

        elif g == GestureType.L_SIGN:
            self.screen_shake = max(self.screen_shake, 7.0)
            for sample_y in (28.0, 56.0, 86.0):
                self._apply_3d_environmental_effect(GestureType.PEACE, tgt.x, sample_y, radius=5.5)
            for m in list(self.monsters):
                if abs(m.x - tgt.x) <= 5.2:
                    self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.52)

        elif g == GestureType.PEACE:
            ranked = sorted(self.monsters, key=lambda m: math.hypot(m.x - tgt.x, m.y - tgt.y))
            chain = [m for m in ranked if math.hypot(m.x - tgt.x, m.y - tgt.y) <= 24.0][:4]
            pts = [Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y) + 2.0) for m in chain]
            self._apply_3d_environmental_effect(GestureType.PEACE, tgt.x, tgt.y, radius=8.5)
            for i, m in enumerate(chain):
                self._damage_monster_3d(m, eff_dmg * (1.0 - i * 0.12), spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt + Vec3(0, 0, 1.5), duration=0.42, extra_targets=pts)

        elif g == GestureType.THREE_FINGERS:
            self.screen_shake = max(self.screen_shake, 7.0)
            for p_obj in self.world.props:
                if math.hypot(p_obj.x - tgt.x, p_obj.y - tgt.y) <= 16.0:
                    p_obj.sway_kick = 1.0
                    p_obj.burn_timer = 0.0
            for m in list(self.monsters):
                if math.hypot(m.x - tgt.x, m.y - tgt.y) <= 15.0:
                    m.y = min(114.0, m.y + 22.0)
                    self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.88)

        elif g == GestureType.SHAKA:
            pool = sorted(self.monsters, key=lambda m: m.y)[:5]
            pts = [Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y)) for m in pool]

            def impact_missiles(d: float = eff_dmg) -> None:
                cur_pool = sorted(self.monsters, key=lambda m: m.y)
                for i in range(5):
                    if not cur_pool:
                        break
                    v = cur_pool[i % len(cur_pool)]
                    if v in self.monsters:
                        self._damage_monster_3d(v, d, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.62, on_impact=impact_missiles, extra_targets=pts)

        elif g == GestureType.OPEN_PALM:
            self.shield_timer = 3.5
            for m in list(self.monsters):
                if m.y < 42.0:
                    m.y = min(112.0, m.y + 18.0)
                    self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.popups.append(HudPopup("3D AEGIS WARD ACTIVE!", 0.5, 0.58, spell_rgb, large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.65)

        elif g == GestureType.FIST:
            def impact_meteor(tp: Vec3 = tgt, d: float = eff_dmg) -> None:
                self.screen_shake = max(self.screen_shake, 18.0)
                self._apply_3d_environmental_effect(GestureType.FIST, tp.x, tp.y, radius=11.5)
                self._damage_monsters_in_radius(tp.x, tp.y, 12.5, d, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.88, on_impact=impact_meteor)

        elif g == GestureType.HORNS:
            self._apply_3d_environmental_effect(GestureType.HORNS, tgt.x, tgt.y, radius=12.5)
            for m in list(self.monsters):
                if math.hypot(m.x - tgt.x, m.y - tgt.y) <= 13.5:
                    m.frozen_timer = max(m.frozen_timer, 4.0)
                    self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.85)

        elif g == GestureType.THUMBS_UP:
            self.hp = min(self.max_hp, self.hp + 30.0)
            self._apply_3d_environmental_effect(GestureType.THUMBS_UP, tgt.x, tgt.y, radius=24.0)
            self.popups.append(HudPopup("+30 HP & 3D TERRAIN REGROWTH!", 0.5, 0.54, spell_rgb, large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.90)

        elif g == GestureType.SPIDER:
            def impact_void(tp: Vec3 = tgt, d: float = eff_dmg) -> None:
                self.screen_shake = max(self.screen_shake, 16.0)
                self._apply_3d_environmental_effect(GestureType.SPIDER, tp.x, tp.y, radius=12.0)
                self._damage_monsters_in_radius(tp.x, tp.y, 15.0, d * 0.7, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=2.05, on_impact=impact_void)

        elif g == GestureType.DUAL_PALM:
            self.shield_timer = max(self.shield_timer, 4.2)
            self.screen_shake = max(self.screen_shake, 12.0)
            for p_obj in self.world.props:
                p_obj.burn_timer = 0.0
                p_obj.sway_kick = 1.0
            for m in list(self.monsters):
                m.y = min(114.0, m.y + 28.0)
                self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, Vec3(0, 20, 0), duration=0.95)

        elif g == GestureType.DUAL_FIST:
            def impact_starfall(d: float = eff_dmg) -> None:
                self.screen_shake = max(self.screen_shake, 24.0)
                for sx, sy in ((-9.0, 34.0), (0.0, 52.0), (9.0, 70.0)):
                    self._apply_3d_environmental_effect(GestureType.FIST, sx, sy, radius=12.0)
                for m in list(self.monsters):
                    self._damage_monster_3d(m, d, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=1.05, on_impact=impact_starfall)

        elif g == GestureType.DUAL_PEACE:
            self.screen_shake = max(self.screen_shake, 16.0)
            pts = [Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y)) for m in self.monsters[:5]]
            if not pts:
                pts = [Vec3(-8 + k * 4, 35 + (k % 2) * 20, 0) for k in range(5)]
            for pt in pts:
                self._apply_3d_environmental_effect(GestureType.PEACE, pt.x, pt.y, radius=7.5)
            for m in list(self.monsters):
                self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.68, extra_targets=pts)

        elif g == GestureType.FIRESTORM_FUSION:
            self.screen_shake = max(self.screen_shake, 16.0)
            self._apply_3d_environmental_effect(GestureType.FIST, tgt.x, tgt.y, radius=15.0)
            self._damage_monsters_in_radius(tgt.x, tgt.y, 18.5, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.98)

        elif g == GestureType.DUAL_HORNS:
            self.screen_shake = max(self.screen_shake, 14.0)
            for sy in (34.0, 62.0, 88.0):
                self._apply_3d_environmental_effect(GestureType.HORNS, 0.0, sy, radius=18.0)
            for m in list(self.monsters):
                m.frozen_timer = max(m.frozen_timer, 5.2)
                self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, Vec3(0, 46, 0), duration=0.95)

        elif g == GestureType.DUAL_SPIDER:
            def impact_supernova(tp: Vec3 = tgt, d: float = eff_dmg) -> None:
                self.screen_shake = max(self.screen_shake, 26.0)
                self._apply_3d_environmental_effect(GestureType.SPIDER, tp.x, tp.y, radius=16.5)
                for m in list(self.monsters):
                    self._damage_monster_3d(m, d, spell_rgb)

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=1.12, on_impact=impact_supernova)

    def _update_active_void_pull(self, dt: float) -> None:
        for sp in self.vfx.active:
            if sp.gesture == GestureType.SPIDER and sp.elapsed < sp.duration * 0.85:
                for m in list(self.monsters):
                    dx, dy = sp.target_pos.x - m.x, sp.target_pos.y - m.y
                    if math.hypot(dx, dy) <= 22.0:
                        m.x += dx * dt * 1.8
                        m.y += dy * dt * 1.8
                        m.strafe_offset = m.x - self.world.terrain.road_center_x(m.y)
                        m.hp -= 28.0 * dt
                        if m.hp <= 0.0:
                            self._damage_monster_3d(m, 1.0, (235, 95, 255))

    def _apply_3d_environmental_effect(
        self,
        gesture: GestureType,
        wx: float,
        wy: float,
        radius: float,
    ) -> None:
        """Deform the 3D terrain mesh & ignite/freeze/explode/regrow 3D medieval props."""
        gz = self.world.terrain.get_height_at(wx, wy)
        if gesture in (GestureType.POINT, GestureType.FIST):
            depth = 0.95 if gesture == GestureType.POINT else 1.85
            self.world.terrain.apply_spell_impact(
                wx, wy, radius * 0.75, crater_depth=depth,
                inner_color=(0.92, 0.34, 0.08, 1.0),
                rim_color=(0.16, 0.12, 0.10, 1.0),
            )
            self.world.spawn_3d_debris(wx, wy, gz, (0.32, 0.22, 0.14, 1.0), count=10, speed=14.0)
        elif gesture == GestureType.PEACE:
            self.world.terrain.apply_spell_impact(
                wx, wy, radius * 0.65, crater_depth=0.25,
                inner_color=(0.14, 0.16, 0.22, 1.0),
                rim_color=(0.24, 0.55, 0.72, 1.0),
            )
        elif gesture == GestureType.HORNS:
            self.world.terrain.apply_spell_impact(
                wx, wy, radius * 0.85, crater_depth=0.0,
                inner_color=(0.78, 0.96, 1.0, 1.0),
                rim_color=(0.62, 0.88, 0.98, 1.0),
            )
        elif gesture == GestureType.THUMBS_UP:
            self.world.terrain.apply_spell_impact(
                wx, wy, radius, crater_depth=0.0,
                inner_color=(0.28, 0.78, 0.30, 1.0),
                rim_color=(0.45, 0.84, 0.28, 1.0),
                restore_height=True,
            )
        elif gesture == GestureType.SPIDER:
            self.world.terrain.apply_spell_impact(
                wx, wy, radius * 0.8, crater_depth=1.55,
                inner_color=(0.58, 0.12, 0.72, 1.0),
                rim_color=(0.12, 0.04, 0.18, 1.0),
            )

        for prop in self.world.props:
            if math.hypot(prop.x - wx, prop.y - wy) > radius:
                continue
            prop.sway_kick = 1.0

            if gesture == GestureType.THUMBS_UP:
                prop.burn_timer = 0.0
                if prop.kind in ("oak_tree", "pine_tree"):
                    prop.destroyed = False
                    prop.hp = prop.max_hp
                    prop.intact_np.show()
                    prop.stump_np.hide()
                    prop.bloom_timer = 14.0
                continue

            if prop.destroyed:
                continue

            if gesture in (GestureType.POINT, GestureType.FIST):
                prop.frost_timer = 0.0
                if prop.kind in ("oak_tree", "pine_tree", "herald_banner"):
                    prop.burn_timer = max(prop.burn_timer, 7.5)
                prop.hp -= 52.0 if gesture == GestureType.POINT else 90.0
                if prop.hp <= 0.0:
                    self._destroy_prop_3d(prop)
            elif gesture == GestureType.PEACE:
                prop.hp -= 40.0
                if prop.kind == "powder_barrel" or prop.hp <= 0.0:
                    self._destroy_prop_3d(prop)
            elif gesture == GestureType.HORNS:
                prop.burn_timer = 0.0
                prop.frost_timer = 9.5
            elif gesture == GestureType.SPIDER:
                prop.hp -= 98.0
                if prop.hp <= 0.0:
                    self._destroy_prop_3d(prop)

    def _destroy_prop_3d(self, prop: WorldProp3D) -> None:
        if prop.destroyed:
            return
        prop.destroyed = True
        prop.burn_timer = 0.0
        prop.intact_np.hide()
        prop.stump_np.show()
        gz = self.world.terrain.get_height_at(prop.x, prop.y)

        if prop.kind == "powder_barrel":
            self.screen_shake = max(self.screen_shake, 17.0)
            self.sfx.play_spell(GestureType.FIST)
            self.world.terrain.apply_spell_impact(
                prop.x, prop.y, 7.2, crater_depth=1.45,
                inner_color=(0.95, 0.42, 0.10, 1.0),
                rim_color=(0.16, 0.12, 0.10, 1.0),
            )
            self.world.spawn_3d_debris(prop.x, prop.y, gz + 0.8, (0.56, 0.34, 0.16, 1.0), count=18, speed=17.0)
            self._damage_monsters_in_radius(prop.x, prop.y, 13.0, 62.0, (255, 155, 45))
            sn = self.project_world_to_screen_norm(Vec3(prop.x, prop.y, gz + 2.5))
            if sn is not None:
                self.popups.append(HudPopup("3D BARREL BLAST!", sn[0], sn[1], (255, 180, 55), large=True))
        else:
            col = (0.36, 0.24, 0.14, 1.0) if "tree" in prop.kind else (0.52, 0.53, 0.56, 1.0)
            self.world.spawn_3d_debris(prop.x, prop.y, gz + 2.0, col, count=12, speed=12.0)

    def _damage_monsters_in_radius(self, wx: float, wy: float, radius: float, dmg: float, color_rgb: RGB) -> None:
        for m in list(self.monsters):
            if math.hypot(m.x - wx, m.y - wy) <= radius:
                self._damage_monster_3d(m, dmg, color_rgb)

    def _damage_monster_3d(self, monster: Monster3DActor, amount: float, color_rgb: RGB) -> None:
        if monster not in self.monsters or amount <= 0:
            return
        monster.hp -= amount
        monster.hit_flash = 0.14
        monster.y = min(114.0, monster.y + 1.8)

        sn = self.project_world_to_screen_norm(Vec3(monster.x, monster.y, self.world.terrain.get_height_at(monster.x, monster.y) + 3.2))
        if sn is not None:
            self.popups.append(HudPopup(f"-{int(round(amount))}", sn[0], sn[1], color_rgb))

        if monster.hp <= 0.0:
            gz = self.world.terrain.get_height_at(monster.x, monster.y)
            self.world.spawn_3d_debris(
                monster.x, monster.y, gz + 1.8,
                (color_rgb[0] / 255.0, color_rgb[1] / 255.0, color_rgb[2] / 255.0, 1.0),
                count=14, speed=15.0,
            )
            self.combo += 1
            self.combo_timer = 4.2
            mult = min(3.0, 1.0 + (self.combo - 1) * 0.15)
            self.score += int(round(monster.score_value * mult))
            self.kills += 1
            new_wave = 1 + self.kills // 6
            if new_wave > self.wave:
                self.wave = new_wave
                self.banner_text = f"WAVE {self.wave} - VALLEY LEGIONS ADVANCE!"
                self.banner_color = (255, 215, 95)
                self.banner_timer = 2.4
            monster.destroy()
            self.monsters.remove(monster)

    def _update_spawning_3d(self, dt: float) -> None:
        self.spawn_timer -= dt
        if self.spawn_timer > 0.0 or len(self.monsters) >= 9:
            return
        self.spawn_timer = max(0.85, 2.45 - self.wave * 0.14)

        roster = [
            ("imp", "Infernal Imp", 42.0, 11.5, 11.0, 100),
            ("specter", "Storm Specter", 36.0, 13.0, 10.0, 120),
            ("golem", "Obsidian Golem", 96.0, 7.8, 18.0, 190),
            ("beholder", "Void Beholder", 72.0, 9.6, 15.0, 165),
        ]
        max_i = min(len(roster) - 1, 1 + self.wave // 2)
        kind, name, hp, spd, dmg, pts = roster[self.rng.randint(0, max_i)]
        hp_s = hp * (1.0 + (self.wave - 1) * 0.14)
        off_x = self.rng.uniform(-3.6, 3.6)

        self.monsters.append(
            Monster3DActor(
                parent=self.monsters_root,
                kind=kind,
                name=name,
                x=off_x,
                y=114.0,
                hp=hp_s,
                speed_y=spd * self.rng.uniform(0.92, 1.10),
                attack_damage=dmg,
                score_value=pts,
                phase=self.rng.uniform(0.0, math.pi * 2.0),
            )
        )

    def _update_monsters_3d(self, dt: float) -> None:
        for m in list(self.monsters):
            struck = m.update(dt, self.time_sec, self.world.terrain)
            if struck:
                if self.shield_timer > 0.0:
                    m.y = min(112.0, m.y + 22.0)
                    self.popups.append(HudPopup("WARD BLOCKED!", 0.5, 0.45, (110, 230, 255), large=True))
                else:
                    self.hp = max(0.0, self.hp - m.attack_damage)
                    self.hurt_flash = 0.65
                    self.screen_shake = max(self.screen_shake, 12.0)
                    self.sfx.play_hurt()
                    self.popups.append(HudPopup(f"-{int(m.attack_damage)} VITALITY!", 0.5, 0.42, (255, 75, 80), large=True))

    def _refresh_hud_texture(
        self,
        active_gesture: GestureType,
        hands: List[HandDetection],
        preview_rgb: Optional[np.ndarray],
        camera_active: bool,
        force: bool = False,
    ) -> None:
        surf = self.hud_surface
        surf.fill((0, 0, 0, 0))

        active_sp = SPELLS_BY_GESTURE.get(active_gesture)
        ret_col = bgr_to_rgb(active_sp.color_bgr) if active_sp else (255, 235, 130)

        # 1. Velocity-scaled 2D comet ribbon + aiming reticle (when manual closed)
        if not self.manual.is_open:
            if len(self.pointer_trail) >= 2:
                pts = list(self.pointer_trail)
                for idx in range(len(pts) - 1):
                    x1, y1, _ = pts[idx]
                    x2, y2, spd2 = pts[idx + 1]
                    frac = (idx + 1) / len(pts)
                    w_px = max(1, int(round((2.0 + min(12.0, spd2 * 5.5)) * frac)))
                    tc = clamp_rgb(ret_col[0] * frac, ret_col[1] * frac, ret_col[2] * frac)
                    pygame.draw.line(surf, (*tc, int(210 * frac)), (x1, y1), (x2, y2), w_px)

            ax = int(round(self.smooth_aim_norm[0] * self.width))
            ay = int(round((0.16 + self.smooth_aim_norm[1] * 0.62) * self.height))
            outer_r = 17 + int(min(10.0, self.current_hand_speed * 4.5))
            pygame.draw.circle(surf, (*ret_col, 230), (ax, ay), outer_r, 2)
            pygame.draw.circle(surf, (255, 255, 255, 245), (ax, ay), 4)
            cr = self.get_charge_ratio(active_gesture)
            if cr > 0.02:
                arc_r = pygame.Rect(ax - (outer_r + 7), ay - (outer_r + 7), (outer_r + 7) * 2, (outer_r + 7) * 2)
                pygame.draw.arc(surf, (*ret_col, 255), arc_r, math.pi / 2, math.pi / 2 + cr * math.pi * 2.0, 4)

        # 2. Damage vignette flash
        if self.hurt_flash > 0.01:
            pygame.draw.rect(surf, (225, 30, 40, int(130 * self.hurt_flash)), (0, 0, self.width, self.height), 24)

        # 3. Floating combat popups
        for pop in self.popups:
            font = self.font_md if pop.large else self.font_sm
            lbl = font.render(pop.text, True, pop.color_rgb)
            shd = font.render(pop.text, True, (12, 10, 14))
            px = int(pop.nx * self.width) - lbl.get_width() // 2
            py = int(pop.ny * self.height)
            surf.blit(shd, (px + 2, py + 2))
            surf.blit(lbl, (px, py))

        # 4. Top-Left Medieval Archmage Panel (Vitality, Unlimited Arcana, [M] Spell Manual Button)
        pygame.draw.rect(surf, (26, 19, 14, 218), (16, 14, 444, 112), border_radius=12)
        pygame.draw.rect(surf, (218, 182, 92, 240), (16, 14, 444, 112), 2, border_radius=12)

        pygame.draw.rect(surf, (48, 24, 28, 245), (30, 26, 224, 22), border_radius=6)
        hp_w = int(224 * (self.hp / self.max_hp))
        if hp_w > 0:
            pygame.draw.rect(surf, (230, 58, 72, 255), (30, 26, hp_w, 22), border_radius=6)
        surf.blit(self.font_xs.render(f"VITALITY {int(round(self.hp))}/{int(self.max_hp)}", True, (255, 245, 245)), (38, 28))

        pygame.draw.rect(surf, (96, 68, 30, 245), self.manual_btn_rect, border_radius=6)
        pygame.draw.rect(surf, (245, 205, 95, 255), self.manual_btn_rect, 2, border_radius=6)
        surf.blit(self.font_xs.render("[M / TAB] SPELL MANUAL (16)", True, (255, 242, 185)), (40, 58))

        surf.blit(self.font_md.render(f"WAVE {self.wave}", True, (250, 215, 95)), (270, 22))
        surf.blit(self.font_sm.render(f"SCORE: {self.score}", True, (235, 235, 245)), (270, 50))
        tag_txt = f"{self.combo}x ARCANE COMBO!" if self.combo > 1 else "PANDA3D GPU  •  UNLIMITED"
        tag_col = (255, 165, 70) if self.combo > 1 else (115, 245, 155)
        surf.blit(self.font_xs.render(tag_txt, True, tag_col), (270, 75))
        surf.blit(self.font_xs.render("1H [1-0]  |  2H Fusions [Z X V B N G]  |  [M] Manual", True, (208, 195, 165)), (30, 88))

        # 5. Center Banner
        if self.banner_timer > 0.0 and self.banner_text and not self.manual.is_open:
            lbl = self.font_lg.render(self.banner_text, True, self.banner_color)
            shd = self.font_lg.render(self.banner_text, True, (12, 10, 14))
            bx = self.width // 2 - lbl.get_width() // 2
            surf.blit(shd, (bx + 2, 24))
            surf.blit(lbl, (bx, 22))

        # 6. Top-Right 2-Hand Webcam PiP Mirror + Live Hand Speed Gauge
        if self.show_pip and not self.manual.is_open:
            pw, ph = 260, 165
            px, py = self.width - pw - 18, 14
            pip_box = pygame.Rect(px - 4, py - 4, pw + 8, ph + 62)
            pygame.draw.rect(surf, (24, 18, 14, 220), pip_box, border_radius=10)
            b_col = ret_col if active_sp else (218, 182, 92)
            pygame.draw.rect(surf, (*b_col, 250), pip_box, 2, border_radius=10)

            if preview_rgb is not None and camera_active:
                cam_surf = pygame.image.frombuffer(preview_rgb.tobytes(), (preview_rgb.shape[1], preview_rgb.shape[0]), "RGB")
                surf.blit(cam_surf, (px, py))
            else:
                pygame.draw.rect(surf, (34, 28, 24, 255), (px, py, pw, ph))
                t_s = self.font_sm.render("MOUSE + KEYS [1-0 / Z-G]", True, (240, 225, 185))
                surf.blit(t_s, (px + pw // 2 - t_s.get_width() // 2, py + ph // 2 - 10))

            n_h = len(hands)
            pill_col = (46, 138, 68, 240) if n_h >= 2 else ((45, 95, 145, 240) if n_h == 1 else (70, 58, 48, 240))
            pill_txt = f"{n_h} HAND{'S' if n_h != 1 else ''} TRACKED" + (" [FUSION!]" if n_h >= 2 else "")
            pygame.draw.rect(surf, pill_col, (px + 6, py + 6, 154 if n_h >= 2 else 114, 20), border_radius=5)
            surf.blit(self.font_xs.render(pill_txt, True, (255, 255, 255)), (px + 11, py + 7))

            cap_txt = (
                f"[{'2H' if active_sp.is_two_handed else '1H'}] {active_sp.spell_name} ({active_sp.gesture_label})"
                if active_sp else "1 or 2 Hands Ready | [M] Spell Manual"
            )
            surf.blit(self.font_xs.render(cap_txt, True, ret_col if active_sp else (235, 225, 195)), (px + 4, py + ph + 6))

            spd_r = min(1.0, self.current_hand_speed / 2.2)
            spd_c = (255, 185, 55) if self.current_hand_speed >= 0.85 else (95, 225, 245)
            spd_l = f"HAND SPEED {self.current_hand_speed:.1f}x" + (" KINETIC!" if self.current_hand_speed >= 0.85 else "")
            surf.blit(self.font_xs.render(spd_l, True, spd_c), (px + 4, py + ph + 26))
            pygame.draw.rect(surf, (48, 42, 38, 245), (px + 148, py + ph + 30, 108, 10), border_radius=4)
            if spd_r > 0.01:
                pygame.draw.rect(surf, (*spd_c, 255), (px + 148, py + ph + 30, int(108 * spd_r), 10), border_radius=4)

        # 7. Bottom 16-Spell Unlimited Strip
        if self.show_hotbar and not self.manual.is_open:
            all_spells = list(SPELLS_BY_GESTURE.items())
            cols = 8
            cw, ch, gx, gy = 148, 34, 8, 5
            start_x = (self.width - (cols * cw + (cols - 1) * gx)) // 2
            base_y = self.height - (ch * 2 + gy + 10)
            for idx, (gest, sp) in enumerate(all_spells):
                cx = start_x + (idx % cols) * (cw + gx)
                cy = base_y + (idx // cols) * (ch + gy)
                is_act = active_gesture == gest
                sp_rgb = bgr_to_rgb(sp.color_bgr)
                cd = self.cooldowns[gest]
                pygame.draw.rect(surf, (44, 34, 24, 235) if is_act else (24, 18, 14, 195), (cx, cy, cw, ch), border_radius=7)
                if cd > 0.0:
                    cd_w = int(cw * min(1.0, cd / max(0.1, sp.cooldown)))
                    pygame.draw.rect(surf, (10, 8, 8, 185), (cx, cy, cd_w, ch), border_radius=7)
                b_c = sp_rgb if is_act else ((165, 118, 55) if sp.is_two_handed else (105, 88, 62))
                pygame.draw.rect(surf, (*b_c, 245), (cx, cy, cw, ch), 2 if is_act else 1, border_radius=7)
                surf.blit(self.font_xs.render(f"[{sp.key_hint}] {sp.spell_name}", True, sp_rgb), (cx + 6, cy + 2))
                sub = f"CD {cd:.1f}s" if cd > 0.0 else f"{'2H' if sp.is_two_handed else '1H'}: {sp.gesture_label}"
                surf.blit(self.font_xs.render(sub, True, (220, 212, 195)), (cx + 6, cy + 17))

        # 8. Game Over Veil
        if self.game_over:
            pygame.draw.rect(surf, (12, 8, 10, 205), (0, 0, self.width, self.height))
            t1 = self.font_xl.render("FALLEN IN THE HIGHLAND REALM", True, (245, 78, 88))
            t2 = self.font_md.render(f"Score: {self.score}   |   Wave: {self.wave}   |   Banished: {self.kills}", True, (240, 235, 225))
            t3 = self.font_md.render("Press [R] to Rise Again   or   [ESC / Q] to Exit", True, (255, 220, 115))
            surf.blit(t1, (self.width // 2 - t1.get_width() // 2, self.height // 2 - 70))
            surf.blit(t2, (self.width // 2 - t2.get_width() // 2, self.height // 2))
            surf.blit(t3, (self.width // 2 - t3.get_width() // 2, self.height // 2 + 48))

        # 9. Interactive Illustrated Spell Manual & Live Webcam Pose Trainer
        if self.manual.is_open:
            self.manual.render(
                surf,
                active_gesture=active_gesture,
                hands=hands,
                preview_rgb=preview_rgb,
                camera_active=camera_active,
                time_sec=self.time_sec,
            )

        # Upload RGBA buffer flipped vertically to match OpenGL UV coordinates
        raw_rgba = pygame.image.tobytes(surf, "RGBA", True)
        self.hud_tex.setRamImageAs(raw_rgba, "RGBA")

    def _frame_task(self, task) -> int:
        dt = ClockObject.getGlobalClock().getDt()

        key_gesture = GestureType.NONE
        for k_str, gest in PANDA_KEY_TO_GESTURE.items():
            if k_str in self.held_keys:
                key_gesture = gest
                break

        cam_state = self.cam_worker.get_state()

        mouse_norm = self.smooth_aim_norm
        if self.base.mouseWatcherNode.hasMouse():
            mp = self.base.mouseWatcherNode.getMouse()
            mouse_norm = (mp.x * 0.5 + 0.5, 0.5 - mp.y * 0.5)

        if key_gesture != GestureType.NONE:
            active_gesture = key_gesture
            using_cam = bool(cam_state.camera_active and cam_state.hands)
            aim_norm = cam_state.norm_aim if using_cam else mouse_norm
            h_vel = cam_state.hand_velocity if using_cam else None
            h_spd = cam_state.hand_speed if using_cam else None
            tracked = True
        elif cam_state.camera_active and cam_state.hands:
            active_gesture = cam_state.resolved_gesture
            aim_norm = cam_state.norm_aim
            h_vel = cam_state.hand_velocity
            h_spd = cam_state.hand_speed
            tracked = True
        else:
            active_gesture = GestureType.NONE
            aim_norm = mouse_norm if not cam_state.camera_active else self.smooth_aim_norm
            h_vel = None if not cam_state.camera_active else (0.0, 0.0)
            h_spd = None if not cam_state.camera_active else 0.0
            tracked = not cam_state.camera_active

        self.step(
            dt,
            active_gesture=active_gesture,
            target_norm_aim=aim_norm,
            hand_velocity=h_vel,
            hand_speed=h_spd,
            hand_tracked=tracked,
            hands=cam_state.hands,
            preview_rgb=cam_state.preview_rgb,
            camera_active=cam_state.camera_active,
        )
        self.cam_worker.set_visual_feedback(
            charge_ratio=self.get_charge_ratio(active_gesture),
            phase_rad=self.time_sec * 2.6,
        )
        return task.cont

    def shutdown(self) -> None:
        self.cam_worker.stop()
        self.base.userExit()

    def destroy(self) -> None:
        self.cam_worker.stop()
        self.base.destroy()

    def run(self) -> None:
        try:
            self.base.run()
        finally:
            self.cam_worker.stop()


def run_panda3d_game(
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    force_demo: bool = False,
) -> None:
    app = Panda3DMageDuelApp(
        width=width,
        height=height,
        camera_index=camera_index,
        force_demo=force_demo,
        headless=False,
        enable_audio=True,
    )
    app.run()
