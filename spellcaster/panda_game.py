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
    TextureStage,
    TransparencyAttrib,
    Vec3,
    WindowProperties,
    loadPrcFileData,
)
import pygame

from spellcaster.camera_worker import CameraGestureWorker
from spellcaster.destruction import CityDestruction3D
from spellcaster.electricity_vfx import BoltPath3D
from spellcaster.fp_renderer import RGB, bgr_to_rgb, clamp_rgb
from spellcaster.gesture_detector import HandDetection
from spellcaster.mesh_builder import STREAM_HALF_WIDTH, make_ring_disc_node
from spellcaster.panda_spells_and_actors import (
    FirstPersonMageRig3D,
    Monster3DActor,
    SpellVFXManager3D,
    bgr_to_rgba,
)
from spellcaster.panda_world import MedievalHighlandWorld3D, PLANET_META, WorldProp3D
from spellcaster.sfx import SpellSoundBank
from spellcaster.spell_manual import SpellManualUI
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellSpec
from spellcaster.valley_life import ValleyLifeAndToys3D


PANDA_KEY_TO_GESTURE: Dict[str, GestureType] = {
    "1": GestureType.L_SIGN,
    "2": GestureType.POINT,
    "3": GestureType.OPEN_PALM,
    "4": GestureType.FIST,
    "5": GestureType.PEACE,
    "6": GestureType.THUMBS_UP,
    "7": GestureType.THREE_FINGERS,
    "8": GestureType.SHAKA,
    "9": GestureType.PINKY_SPARK,
    "0": GestureType.VENOM_MIASMA,
    "e": GestureType.STAR_PINCH,
    "t": GestureType.VULCAN_BLADE,
    "y": GestureType.CLAW_THORN,
    "b": GestureType.FIRESTORM_FUSION,
    "v": GestureType.DUAL_PEACE,
    "z": GestureType.DUAL_PALM,
    "x": GestureType.DUAL_FIST,
    "n": GestureType.DUAL_HORNS,
    "g": GestureType.DUAL_SPIDER,
    "f": GestureType.SOLAR_SPIRIT,
    "u": GestureType.ARCANE_ZENITH,
    "j": GestureType.FORCE_PUSH,
    "o": GestureType.ARCANE_METEOR,
}

PLANET_ORDER = ("meadow", "mars", "aether")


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
        width: int = 1600,
        height: int = 900,
        camera_index: int = 0,
        force_demo: bool = False,
        headless: bool = False,
        enable_audio: bool = True,
        enable_bloom: bool = True,
        *,
        spawn_enemies: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.headless = headless
        self.is_fullscreen = False
        self.rng = random.Random(42)
        self.spawn_enemies = spawn_enemies

        if headless:
            loadPrcFileData("", "window-type offscreen\naudio-library-name null\nsync-video false")
        else:
            loadPrcFileData(
                "",
                f"win-size {width} {height}\n"
                "window-title Jujutsu Kaisen 3D HD - Six Eyes & Limitless Sorcerer Emulator\n"
                "framebuffer-multisample 1\n"
                "multisamples 8\n"
                "sync-video true\n"
                "audio-library-name null",
            )

        from direct.filter.CommonFilters import CommonFilters
        from direct.showbase.ShowBase import ShowBase

        self.base = ShowBase()
        self.base.disableMouse()
        self.base.setBackgroundColor(0.55, 0.76, 0.94, 1.0)
        self.base.camLens.setFov(68.0)
        self.base.camLens.setNearFar(0.30, 520.0)
        self.base.camera.setPos(0.0, 0.0, 4.4)

        # Enable subtle GPU HDR-style Bloom post-processing for natural spell glow without blowing out!
        self.filters: Optional[CommonFilters] = None
        if enable_bloom:
            try:
                self.filters = CommonFilters(self.base.win, self.base.cam)
                self.filters.setBloom(
                    blend=(0.30, 0.35, 0.25, 0.0),
                    mintrigger=0.88,
                    maxtrigger=1.0,
                    desat=0.0,
                    intensity=0.48,
                    size="medium",
                )
            except Exception:
                self.filters = None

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

        # Build Sunlit Valley 3D World, First-Person Sorcerer/Wizard Rig, Spell VFX, Destructible Hamlet & Living Wildlife
        self.world = MedievalHighlandWorld3D(self.base.render, rng_seed=42, enable_shadows=(not headless), headless=headless)
        self.mage_rig = FirstPersonMageRig3D(self.base.camera, self.base.render)
        self.vfx = SpellVFXManager3D(self.base.render)
        self.city = CityDestruction3D(self.base.render, self.world.terrain, self.vfx.particles)
        self.valley_toys = ValleyLifeAndToys3D(self.base.render, self.world.terrain, self.vfx.particles)
        self.valley_toys.guardian_enabled = spawn_enemies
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

        # Input state (spell hotkeys + WASD free-roam + Sprint + Jump + Sky Mood + Planet Warp + Slow-Mo Slash Drag)
        self.held_keys: set = set()
        self.move_keys: set = set()
        self.slash_draw_start: Optional[Tuple[float, float]] = None
        self.slash_draw_cur: Optional[Tuple[float, float]] = None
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
        # Panda3D stores 8-bit RGBA textures as BGRA. When Pygame already uses that layout,
        # upload its pixels directly and flip the card's texture coordinates instead of copying.
        self._hud_direct_upload = (
            self.hud_surface.get_masks() == (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
            and self.hud_surface.get_pitch() == self.width * 4
        )
        if self._hud_direct_upload:
            self.hud_card.setTexScale(TextureStage.getDefault(), 1.0, -1.0)
            self.hud_card.setTexOffset(TextureStage.getDefault(), 0.0, 1.0)

    def _bind_inputs(self) -> None:
        for key_str in PANDA_KEY_TO_GESTURE:
            self.base.accept(key_str, self._on_key_down, [key_str])
            self.base.accept(f"{key_str}-up", self._on_key_up, [key_str])

        for mv_key in ("w", "a", "s", "d", "shift", "lshift"):
            self.base.accept(mv_key, self._on_move_down, [mv_key])
            self.base.accept(f"{mv_key}-up", self._on_move_up, [mv_key])

        self.base.accept("escape", self._on_escape)
        self.base.accept("q", self._on_quit_key)
        self.base.accept("m", self._toggle_manual)
        self.base.accept("tab", self._toggle_manual)
        self.base.accept("r", self.reset_game)
        self.base.accept("c", self._toggle_pip)
        self.base.accept("h", self._toggle_hotbar)
        self.base.accept("k", self._cycle_sky_mood)
        self.base.accept("p", self._manual_planet_warp)
        self.base.accept("f11", self._toggle_fullscreen)
        self.base.accept("arrow_up", self._manual_nav, [pygame.K_UP])
        self.base.accept("arrow_down", self._manual_nav, [pygame.K_DOWN])
        self.base.accept("arrow_left", self._manual_nav, [pygame.K_LEFT])
        self.base.accept("arrow_right", self._manual_nav, [pygame.K_RIGHT])
        self.base.accept("space", self._on_space_key)
        self.base.accept("enter", self._manual_nav, [pygame.K_RETURN])
        self.base.accept("mouse1", self._on_mouse_click)
        self.base.accept("mouse1-up", self._on_mouse_release)

    def _on_move_down(self, k: str) -> None:
        self.move_keys.add(k)

    def _on_move_up(self, k: str) -> None:
        self.move_keys.discard(k)

    def _on_space_key(self) -> None:
        if self.manual.is_open:
            self._manual_nav(pygame.K_SPACE)
        elif self.player_grounded:
            self.player_vel.z = 11.2
            self.player_grounded = False

    def _cycle_sky_mood(self) -> None:
        if self.manual.is_open:
            return
        mood_name = self.world.cycle_mood()
        self.banner_text = f"SKY MOOD: {mood_name}  ([K] TO CYCLE)"
        self.banner_color = (255, 220, 130)
        self.banner_timer = 1.8

    def _manual_planet_warp(self) -> None:
        if not self.manual.is_open:
            self.warp_to_next_planet(from_stargate=False)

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

    def _toggle_fullscreen(self) -> None:
        if self.headless:
            return
        self.is_fullscreen = not self.is_fullscreen
        wp = WindowProperties()
        wp.setFullscreen(self.is_fullscreen)
        self.base.win.requestProperties(wp)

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
    def _on_mouse_click(self) -> None:
        if not self.base.mouseWatcherNode.hasMouse():
            return
        mpos = self.base.mouseWatcherNode.getMouse()
        nx, ny = mpos.x * 0.5 + 0.5, 0.5 - mpos.y * 0.5
        px = int(nx * self.width)
        py = int(ny * self.height)
        if self.manual.is_open:
            fake_evt = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(px, py))
            self.manual.handle_event(fake_evt)
        elif self.manual_btn_rect.collidepoint(px, py):
            self.manual.toggle()
        elif not self.game_over:
            # Enter game_web's Precision Slow-Mo Cleave Slash Draw!
            self.slash_draw_start = (nx, ny)
            self.slash_draw_cur = (nx, ny)

    def _on_mouse_release(self) -> None:
        if self.slash_draw_start is None:
            return
        start = self.slash_draw_start
        end = self.slash_draw_cur or start
        self.slash_draw_start = None
        self.slash_draw_cur = None
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length >= 0.08 and self.cooldowns[GestureType.THREE_FINGERS] <= 0.0 and not self.manual.is_open and not self.game_over:
            self._cast_spell_3d(
                SPELLS_BY_GESTURE[GestureType.THREE_FINGERS],
                power_scale=min(1.85, 0.85 + length * 1.6),
                tier=2 if length > 0.25 else 1,
                override_title="PRECISION ARCANE CLEAVE",
                slash_dir_2d=(dx / length, dy / length),
            )

    def reset_game(self) -> None:
        self.hp: float = 100.0
        self.max_hp: float = 100.0
        self.score: int = 0
        self.wave: int = 1
        self.kills: int = 0
        self.combo: int = 0
        self.combo_timer: float = 0.0
        self.game_over: bool = False
        self.manual.is_open = False

        self.shield_timer: float = 0.0
        self.domain_void_timer: float = 0.0
        self.hurt_flash: float = 0.0
        self.screen_shake: float = 0.0
        self.cast_recoil: float = 0.0
        self.hitstop_timer: float = 0.0
        self.bullet_time_timer: float = 0.0

        # Player free-roam locomotion, planetary gravity, Zenith levitation & Black Hole portal state
        gz0 = self.world.terrain.get_height_at(0.0, 0.0)
        self.player_pos = Vec3(0.0, 0.0, gz0)
        self.player_vel = Vec3(0.0, 0.0, 0.0)
        self.player_grounded: bool = True
        self.gravity_scale: float = PLANET_META[self.world.planet][1]
        self.levitate_offset: float = 0.0
        self.feather_fall_timer: float = 0.0
        self.walk_bob_phase: float = 0.0
        self.warp_cooldown: float = 0.0
        self.active_black_hole_pos: Optional[Vec3] = None
        self.active_black_hole_timer: float = 0.0

        self.cooldowns: Dict[GestureType, float] = {g: 0.0 for g in SPELLS_BY_GESTURE}
        self.charging_gesture: GestureType = GestureType.NONE
        self.charge_elapsed: float = 0.0
        self.slash_draw_start = None
        self.slash_draw_cur = None
        self._casting_from_camera = False

        self.smooth_aim_norm: Tuple[float, float] = (0.5, 0.48)
        self._prev_input_aim: Optional[Tuple[float, float]] = None
        self.pointer_vel: Tuple[float, float] = (0.0, 0.0)
        self.current_hand_speed: float = 0.0
        self.cam_heading: float = 0.0
        self.cam_pitch: float = -4.5
        self.walk_yaw: float = 0.0
        self.pointer_trail: Deque[Tuple[int, int, float]] = deque(maxlen=18)
        self.staff_crystal_world = Vec3(0.9, 2.4, gz0 + 3.8)

        if hasattr(self, "monsters"):
            for m in self.monsters:
                m.destroy()
        self.monsters: List[Monster3DActor] = []
        self.popups: List[HudPopup] = []
        self.vfx.clear()
        self.world.terrain.reset_terrain()
        self.world.populate_props()
        self.city.gravity_scale = self.gravity_scale
        self.city.build()
        self.valley_toys.reset()
        self._barrage_queue = []

        self.spawn_timer: float = 0.5
        self.barrel_respawn_timer: float = 11.0
        p_title, _, p_rgb = PLANET_META[self.world.planet]
        self.banner_text: str = f"{p_title} — JJK & ARCANE VALLEY UNLEASHED!"
        self.banner_color: RGB = p_rgb
        self.banner_timer: float = 3.2

    def warp_to_next_planet(self, from_stargate: bool = False) -> None:
        """Interplanetary Black Hole / Stargate Warp across Verdant Meadow, Crimson Ares & Aetheria Prime!"""
        if self.warp_cooldown > 0.0:
            return
        self.warp_cooldown = 1.6
        self.active_black_hole_pos = None
        self.active_black_hole_timer = 0.0

        cur_idx = PLANET_ORDER.index(self.world.planet) if self.world.planet in PLANET_ORDER else 0
        next_p = PLANET_ORDER[(cur_idx + 1) % len(PLANET_ORDER)]
        p_title, grav_s, p_rgb = self.world.set_planet(next_p)
        self.gravity_scale = grav_s
        self.city.gravity_scale = grav_s

        self.world.terrain.reset_terrain()
        self.world.populate_props()
        self.city.build()
        self.valley_toys.reset()

        if from_stargate:
            # Step cleanly out into the sunlit meadow clearing facing the valley!
            self.player_pos = Vec3(0.0, 12.0, self.world.terrain.get_height_at(0.0, 12.0))
        self.player_vel = Vec3(0.0, 5.5, 8.5)
        self.player_grounded = False
        self.feather_fall_timer = 2.8
        self.screen_shake = max(self.screen_shake, 18.0)
        self.bullet_time_timer = max(self.bullet_time_timer, 0.35)
        self.vfx.spawn_exit_portal(self.player_pos, Vec3(0.0, 1.0, 0.0))
        self.banner_text = f"WARPED TO {p_title}!"
        self.banner_color = p_rgb
        self.banner_timer = 2.8
        self.popups.append(HudPopup(f"WHITE-HOLE EMERGENCE: {p_title}", 0.5, 0.30, p_rgb, large=True))

    def get_charge_ratio(self, gesture: GestureType) -> float:
        sp = SPELLS_BY_GESTURE.get(gesture)
        if sp is None or gesture != self.charging_gesture:
            return 0.0
        denom = sp.max_charge_time if sp.is_chargeable else sp.charge_time
        return max(0.0, min(1.0, self.charge_elapsed / max(0.05, denom)))

    @staticmethod
    def compute_charge_tier_and_scale(sp: SpellSpec, elapsed: float) -> Tuple[int, float, str]:
        """Compute `(tier_1_to_3, power_scale, tier_title)` for a charged spell."""
        if not sp.is_chargeable:
            return 1, 1.0, sp.spell_name
        frac = max(0.0, min(1.0, elapsed / max(0.1, sp.max_charge_time)))
        t1, t2, t3 = sp.tier_names if any(sp.tier_names) else (sp.spell_name, f"Greater {sp.spell_name}", f"Overcharged {sp.spell_name}")
        if frac >= 0.82:
            return 3, 2.35 + (frac - 0.82) * 2.2, t3
        if frac >= 0.44:
            return 2, 1.55 + (frac - 0.44) * 1.4, t2
        return 1, 1.0 + max(0.0, frac - 0.12) * 0.8, t1

    def aim_world_point(self) -> Vec3:
        """Map normalized 2D pointer `(smooth_aim_norm)` onto the 3D Valley surface relative to player pose."""
        nx, ny = self.smooth_aim_norm
        dist_fwd = 108.0 - max(0.04, min(0.96, ny)) * 92.0
        spread_x = 12.0 + (dist_fwd / 108.0) * 26.0
        local_x = (nx - 0.5) * 2.0 * spread_x - ((self.cam_heading - self.walk_yaw) * 0.42)

        yaw_rad = math.radians(self.walk_yaw)
        fwd_x, fwd_y = -math.sin(yaw_rad), math.cos(yaw_rad)
        right_x, right_y = math.cos(yaw_rad), math.sin(yaw_rad)

        wx = self.player_pos.x + fwd_x * dist_fwd + right_x * local_x
        wy = self.player_pos.y + fwd_y * dist_fwd + right_y * local_x
        wx = max(-85.0, min(85.0, wx))
        wy = max(-18.0, min(168.0, wy))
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
        best_bd = 6.8
        for p in self.world.props:
            if p.kind in ("powder_barrel", "tesla_pylon") and not p.destroyed:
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
        self.warp_cooldown = max(0.0, self.warp_cooldown - dt)
        self.hitstop_timer = max(0.0, self.hitstop_timer - dt)
        self.bullet_time_timer = max(0.0, self.bullet_time_timer - dt)

        # Smooth bullet-time slow-mo while drawing a Cleave slash or during heavy Cleave/Warp glides!
        if self.slash_draw_start is not None:
            time_scale = 0.24
        elif self.hitstop_timer > 0.0:
            time_scale = 0.35
        elif self.bullet_time_timer > 0.0:
            time_scale = 0.45
        else:
            time_scale = 1.0
        sim_dt = dt * time_scale
        self.time_sec += sim_dt

        active_spell = SPELLS_BY_GESTURE.get(active_gesture)
        charge_ratio = self.get_charge_ratio(active_gesture)

        self._update_player_locomotion_and_levitation(dt, active_gesture, charge_ratio)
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
        seen = set()
        for pop in reversed(list(self.popups)):
            if pop.text in seen:
                self.popups.remove(pop)
            else:
                seen.add(pop.text)

        # Animate 3D First-Person Sorcerer Rig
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

        # Live Zenith Solar Charge Preview (overhead growing Sun + ground rotating golden hexagram sigil!)
        zenith_charge = charge_ratio if active_gesture == GestureType.ARCANE_ZENITH else 0.0
        sun_preview_pos = self.base.camera.getPos(self.base.render) + Vec3(0.0, 6.0, 8.5)
        self.vfx.update_zenith_preview(zenith_charge, sun_preview_pos, ring_pos, self.time_sec)

        if self.game_over or self.manual.is_open:
            self._refresh_hud_texture(active_gesture, hands or [], preview_rgb, camera_active, force=True)
            return None

        self.shield_timer = max(0.0, self.shield_timer - dt)
        self.domain_void_timer = max(0.0, self.domain_void_timer - dt)
        void_blend = min(1.0, self.domain_void_timer * 1.4)
        self.world.sky_np.setShaderInput("u_domain_void", float(void_blend))
        for g in self.cooldowns:
            self.cooldowns[g] = max(0.0, self.cooldowns[g] - dt)

        cast_spec = self._update_charging_unlimited(dt, active_gesture)
        self._update_spawning_3d(sim_dt)
        ambient_bolts = self._update_active_field_spells_and_electricity(sim_dt, active_gesture, charge_ratio)
        self.vfx.update(sim_dt, self.time_sec, ambient_bolts=ambient_bolts)

        cam_world = self.base.camera.getPos(self.base.render)
        burned_props = self.world.update(
            sim_dt,
            self.time_sec,
            player_pos=self.player_pos,
            cam_pos=cam_world,
            gravity_scale=self.gravity_scale,
        )
        for bp in burned_props:
            self._destroy_prop_3d(bp)

        # Check Ancient Ruins Dimensional Stargate & Open Black Hole walk-in warps!
        if self.world.monuments.update(self.time_sec, self.player_pos):
            self.warp_to_next_planet(from_stargate=True)
        elif self.active_black_hole_timer > 0.0 and self.active_black_hole_pos is not None:
            self.active_black_hole_timer = max(0.0, self.active_black_hole_timer - sim_dt)
            if math.hypot(self.player_pos.x - self.active_black_hole_pos.x, self.player_pos.y - self.active_black_hole_pos.y) < 4.5:
                self.warp_to_next_planet(from_stargate=False)

        # Update Valley Wildlife, Bouncy Toadstools, Volatile Crystals & Stone Guardian Mini-Boss
        launch_v, guardian_slam = self.valley_toys.update(sim_dt, self.time_sec, self.player_pos)
        if launch_v is not None:
            self.player_vel = launch_v
            self.player_grounded = False
            self.feather_fall_timer = 2.6
            self.banner_text = "ENCHANTED FAIRY TOADSTOOL BOING!"
            self.banner_color = (255, 165, 235)
            self.banner_timer = 1.6
        if guardian_slam is not None:
            gx_s, gy_s, g_dmg = guardian_slam
            self.screen_shake = max(self.screen_shake, 16.0)
            self.world.grass.add_blast(gx_s, gy_s, 14.0, strength=1.5)
            if self.shield_timer <= 0.0:
                self.hp = max(0.0, self.hp - g_dmg)
                self.hurt_flash = 0.55
                self.sfx.play_hurt()
                self.popups.append(HudPopup("GUARDIAN SEISMIC SLAM!", 0.5, 0.42, (255, 120, 60), large=True))

        self._handle_city_events(self.city.update(sim_dt, self.time_sec))
        self._update_black_flash_barrage()
        self._update_monsters_3d(sim_dt)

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

    def _update_player_locomotion_and_levitation(
        self,
        dt: float,
        active_gesture: GestureType,
        charge_ratio: float,
    ) -> None:
        """WASD + Sprint + Jump free-roam across the valley + Zenith Solar Levitation + Feather Fall."""
        if not self.manual.is_open and not self.game_over:
            fwd_in = (1.0 if "w" in self.move_keys else 0.0) - (1.0 if "s" in self.move_keys else 0.0)
            str_in = (1.0 if "d" in self.move_keys else 0.0) - (1.0 if "a" in self.move_keys else 0.0)
            sprinting = ("shift" in self.move_keys) or ("lshift" in self.move_keys)
            move_spd = 13.5 if sprinting else 7.5

            if abs(fwd_in) > 0.01 or abs(str_in) > 0.01:
                self.walk_yaw = self.cam_heading
                yaw_r = math.radians(self.cam_heading)
                fx, fy = -math.sin(yaw_r), math.cos(yaw_r)
                rx, ry = math.cos(yaw_r), math.sin(yaw_r)
                ml = max(1.0, math.hypot(fwd_in, str_in))
                vx = (fx * (fwd_in / ml) + rx * (str_in / ml)) * move_spd
                vy = (fy * (fwd_in / ml) + ry * (str_in / ml)) * move_spd
                self.player_pos.x = max(-82.0, min(82.0, self.player_pos.x + vx * dt))
                self.player_pos.y = max(-18.0, min(148.0, self.player_pos.y + vy * dt))
                self.walk_bob_phase += dt * (11.0 if sprinting else 7.5)

        # Zenith / Solar Spirit / Hollow Nuke Levitation Skill (game_web/src/player.ts)!
        is_levitating = (
            active_gesture in (GestureType.ARCANE_ZENITH, GestureType.SOLAR_SPIRIT, GestureType.DUAL_SPIDER)
            and charge_ratio > 0.04
        )
        if is_levitating:
            goal_lev = 2.5 + charge_ratio * 7.2
            self.levitate_offset += (goal_lev - self.levitate_offset) * min(1.0, dt * 4.5)
            self.player_vel.z = 0.0
            self.feather_fall_timer = max(self.feather_fall_timer, 1.8)
        else:
            self.levitate_offset *= math.exp(-3.5 * dt)

        self.feather_fall_timer = max(0.0, self.feather_fall_timer - dt)
        gz = self.world.terrain.get_height_at(self.player_pos.x, self.player_pos.y)
        target_floor = gz + self.levitate_offset

        if not self.player_grounded or self.player_pos.z > target_floor + 0.05:
            grav_mult = 0.28 if (self.feather_fall_timer > 0.0 and self.player_vel.z < 0.0) else 1.0
            self.player_vel.z -= 26.0 * self.gravity_scale * grav_mult * dt
            self.player_pos.x = max(-82.0, min(82.0, self.player_pos.x + self.player_vel.x * dt))
            self.player_pos.y = max(-18.0, min(148.0, self.player_pos.y + self.player_vel.y * dt))
            self.player_pos.z += self.player_vel.z * dt
            self.player_vel.x *= math.exp(-2.5 * dt)
            self.player_vel.y *= math.exp(-2.5 * dt)
            if self.player_pos.z <= target_floor:
                self.player_pos.z = target_floor
                self.player_vel.z = 0.0
                self.player_grounded = True
        else:
            self.player_pos.z = target_floor
            self.player_grounded = True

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

        # Rotate & position real 3D OpenGL Camera with panoramic horizon pitch, yaw, roll & free-roam bob!
        goal_h = self.walk_yaw - (self.smooth_aim_norm[0] - 0.5) * 26.0 - max(-4.0, min(4.0, self.pointer_vel[0] * 1.6))
        goal_p = -1.2 + (0.48 - self.smooth_aim_norm[1]) * 16.0
        lerp_c = min(1.0, dt * 7.5)
        self.cam_heading += (goal_h - self.cam_heading) * lerp_c
        self.cam_pitch += (goal_p - self.cam_pitch) * lerp_c

        bob_z = math.sin(self.walk_bob_phase) * 0.09 if (self.move_keys and self.player_grounded) else 0.0
        eye_z = max(4.4, self.player_pos.z + 2.15 + bob_z) if (abs(self.player_pos.x) < 0.01 and abs(self.player_pos.y) < 0.01 and self.levitate_offset < 0.05) else (self.player_pos.z + 2.35 + bob_z)
        self.base.camera.setPos(self.player_pos.x, self.player_pos.y, eye_z)

        shake_h = self.rng.uniform(-1, 1) * self.screen_shake * 0.14 if self.screen_shake > 0.3 else 0.0
        shake_p = self.rng.uniform(-1, 1) * self.screen_shake * 0.14 if self.screen_shake > 0.3 else 0.0
        roll_lean = max(-3.5, min(3.5, -self.pointer_vel[0] * 1.4))
        self.base.camera.setHpr(self.cam_heading + shake_h, self.cam_pitch + shake_p, roll_lean)

        px = int(round(self.smooth_aim_norm[0] * self.width))
        py = int(round((0.16 + self.smooth_aim_norm[1] * 0.62) * self.height))
        self.pointer_trail.append((px, py, self.current_hand_speed))

    def _update_charging_unlimited(self, dt: float, gesture: GestureType) -> Optional[SpellSpec]:
        prev_sp = SPELLS_BY_GESTURE.get(self.charging_gesture)

        # 1. Release-to-Unleash: if player was charging a Chargeable Spell past min charge_time and released/changed pose!
        if (
            prev_sp is not None
            and prev_sp.is_chargeable
            and gesture != self.charging_gesture
            and self.charge_elapsed >= prev_sp.charge_time
            and self.cooldowns[prev_sp.gesture] <= 0.0
        ):
            tier, p_scale, tier_title = self.compute_charge_tier_and_scale(prev_sp, self.charge_elapsed)
            self.charging_gesture = GestureType.NONE
            self.charge_elapsed = 0.0
            self._cast_spell_3d(prev_sp, power_scale=p_scale, tier=tier, override_title=tier_title)
            return prev_sp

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

        if sp.is_chargeable:
            # Emit swirling coronal energy motes & camera rumble as the 3D Star swells!
            ratio = self.get_charge_ratio(gesture)
            if ratio > 0.35 and self.rng.random() < (0.35 + ratio * 0.55):
                c_rgba = bgr_to_rgba(sp.color_bgr, 0.85)
                self.vfx.particles.emit_burst(
                    self.staff_crystal_world,
                    c_rgba,
                    count=1 + int(ratio * 2),
                    speed=3.5 + ratio * 5.0,
                    start_scale=0.35 + ratio * 0.65,
                    end_scale=0.12,
                    life_range=(0.15, 0.32),
                    upward_bias=0.8,
                )
            if ratio > 0.55:
                self.screen_shake = max(self.screen_shake, (ratio - 0.50) * 5.5)

            # Kinetic Flick-to-Throw OR 100% Critical Mass Overcharge Auto-Unleash!
            flick_throw = self.current_hand_speed >= 1.35 and self.charge_elapsed >= sp.charge_time * 1.45
            critical_mass = self.charge_elapsed >= sp.max_charge_time
            if flick_throw or critical_mass:
                tier, p_scale, tier_title = self.compute_charge_tier_and_scale(sp, self.charge_elapsed)
                self.charge_elapsed = 0.0
                self._cast_spell_3d(sp, power_scale=p_scale, tier=tier, override_title=tier_title)
                return sp
            return None

        # Instant tactical spells fire immediately upon reaching charge_time
        if self.charge_elapsed >= sp.charge_time:
            self.charge_elapsed = 0.0
            self._cast_spell_3d(sp, power_scale=1.0, tier=1, override_title=sp.spell_name)
            return sp
        return None

    def _cast_spell_3d(
        self,
        spell: SpellSpec,
        power_scale: float = 1.0,
        tier: int = 1,
        override_title: str = "",
        slash_dir_2d: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.cooldowns[spell.gesture] = spell.cooldown
        self.cast_recoil = 1.0
        self.sfx.play_spell(spell.gesture)

        kinetic_mult = 1.0 + min(0.30, max(0.0, self.current_hand_speed - 0.75) * 0.22)
        eff_dmg = spell.damage * kinetic_mult * power_scale
        spell_rgb = bgr_to_rgb(spell.color_bgr)

        disp_name = (override_title or spell.spell_name).upper()
        tier_badge = f"  [TIER {tier} OVERCHARGE!]" if tier >= 3 else (f"  [TIER {tier} CHARGED]" if tier == 2 else "")
        k_tag = "  [KINETIC!]" if kinetic_mult >= 1.12 else ""
        self.banner_text = f"{disp_name}  [{spell.sorcerer}]{tier_badge}{k_tag}"
        self.banner_color = (255, 240, 140) if tier >= 3 else spell_rgb
        self.banner_timer = 1.45 if tier >= 2 else 1.2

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
            # Gojo Cursed Technique Reversal: RED (Aka) — Crimson Star Detonation & Violent Repulsion Knockback!
            def impact_red(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 12.0 * ps)
                self._apply_3d_environmental_effect(GestureType.POINT, tp.x, tp.y, radius=9.5 * ps, depth_mult=ps)
                for m in list(self.monsters):
                    if math.hypot(m.x - tp.x, m.y - tp.y) <= 12.5 * ps:
                        m.y = min(116.0, m.y + 22.0 * ps)
                        self._damage_monster_3d(m, d, (255, 55, 75), element_tag="fire")
                self.popups.append(HudPopup("REVERSAL: RED!", 0.5, 0.36, (255, 65, 85), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.68, power_scale=power_scale, on_impact=impact_red)

        elif g in (GestureType.STAR_PINCH, GestureType.FIRESTORM_FUSION):
            # Gojo HOLLOW TECHNIQUE: PURPLE & 200% HOLLOW PURPLE — Imaginary Mass Sphere erasing avenue & curses!
            def impact_purple_launch(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 24.0 * min(1.8, ps))
                self._apply_3d_environmental_effect(GestureType.SPIDER, tp.x, tp.y, radius=13.0 * min(1.6, ps), depth_mult=1.35 * ps)
                for m in list(self.monsters):
                    if abs(m.x - tp.x) <= 9.5 * ps:
                        self._damage_monster_3d(m, d, (220, 85, 255), element_tag="purple")
                self.popups.append(HudPopup(f"{disp_name} — IMAGINARY MASS!", 0.5, 0.32, (230, 110, 255), large=True))

            entry_p = self.vfx.spawn_spell_3d(
                spell,
                self.staff_crystal_world,
                tgt,
                duration=1.38,
                power_scale=power_scale,
                on_impact=impact_purple_launch,
            )
            entry_p.current_pos = Vec3(self.staff_crystal_world)

        elif g == GestureType.SOLAR_SPIRIT:
            # Sukuna DIVINE FLAME: OPEN (FUGA) — Thermobaric Fire Pillar!
            def impact_fuga(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 24.0 * min(1.8, ps))
                self._apply_3d_environmental_effect(GestureType.FIST, tp.x, tp.y, radius=15.0 * min(1.7, ps), depth_mult=1.25 * ps)
                self.city.apply_blast(tp.x, tp.y, None, 24.0 * min(1.6, ps), power=1.5, mode="burn", color=(1.0, 0.75, 0.25, 1.0))
                self._damage_monsters_in_radius(tp.x, tp.y, 19.5 * ps, d, (255, 220, 95), element_tag="solar")
                self.popups.append(HudPopup("DIVINE FLAME: OPEN (FUGA)!", 0.5, 0.34, (255, 225, 110), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=1.28, power_scale=power_scale, on_impact=impact_fuga)

        elif g == GestureType.L_SIGN:
            # Gojo Cursed Technique Lapse: BLUE (Ao) — Persistent Azure Implosion Sphere dragging curses inward!
            def impact_blue_collapse(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 14.0 * min(1.6, ps))
                self._apply_3d_environmental_effect(GestureType.SPIDER, tp.x, tp.y, radius=11.0 * min(1.5, ps), depth_mult=0.95 * ps)
                self._damage_monsters_in_radius(tp.x, tp.y, 14.5 * ps, d * 0.85, (65, 190, 255), element_tag="storm")
                self.popups.append(HudPopup("LAPSE: BLUE IMPLOSION!", 0.5, 0.36, (80, 200, 255), large=True))

            entry_b = self.vfx.spawn_spell_3d(
                spell,
                self.staff_crystal_world,
                tgt,
                duration=1.95,
                power_scale=power_scale,
                on_impact=impact_blue_collapse,
            )
            entry_b.current_pos = tgt + Vec3(0, 0, 2.8)
            # Immediate initial magnetic yank on nearby curses
            for m in list(self.monsters):
                if math.hypot(m.x - tgt.x, m.y - tgt.y) <= 24.0 * power_scale:
                    self._damage_monster_3d(m, eff_dmg * 0.45, (65, 190, 255), element_tag="storm")

        elif g == GestureType.PEACE:
            # Gojo Taishakuten Mudra: UNLIMITED VOID SIGN — Information Overload Stasis + Cosmic Void Bolts!
            self.domain_void_timer = max(self.domain_void_timer, 1.4 * power_scale)
            max_chain = 4 + (tier - 1) * 2
            arc_range = 26.0 + (power_scale - 1.0) * 10.0
            ranked = sorted(self.monsters, key=lambda m: math.hypot(m.x - tgt.x, m.y - tgt.y))
            chain = [m for m in ranked if math.hypot(m.x - tgt.x, m.y - tgt.y) <= arc_range][:max_chain]
            pts = [Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y) + 2.0) for m in chain]

            for p_obj in self.world.props:
                if p_obj.kind == "tesla_pylon" and not p_obj.destroyed and math.hypot(p_obj.x - tgt.x, p_obj.y - tgt.y) <= arc_range:
                    p_obj.electrified_timer = max(p_obj.electrified_timer, 7.5 * power_scale)
                    pz = self.world.terrain.get_height_at(p_obj.x, p_obj.y) + 5.1
                    pts.append(Vec3(p_obj.x, p_obj.y, pz))
                    self.popups.append(HudPopup("CURSED VEIL PYLON OVERCHARGED!", 0.5, 0.36, (140, 235, 255), large=True))

            self.screen_shake = max(self.screen_shake, 7.5 * power_scale)
            self._apply_3d_environmental_effect(GestureType.PEACE, tgt.x, tgt.y, radius=8.5 * power_scale, depth_mult=power_scale)
            for i, m in enumerate(chain):
                m.rooted_timer = max(m.rooted_timer, 2.8 * power_scale)
                m.shocked_timer = max(m.shocked_timer, 2.6 * power_scale)
                self._damage_monster_3d(m, eff_dmg * max(0.45, 1.0 - i * 0.10), spell_rgb, element_tag="storm")
            self.vfx.spawn_spell_3d(
                spell,
                self.staff_crystal_world,
                tgt + Vec3(0, 0, 1.8),
                duration=0.48 + 0.12 * (tier - 1),
                power_scale=power_scale,
                extra_targets=pts,
            )

        elif g == GestureType.VULCAN_BLADE:
            # Phantom Glaives: 3 boomerang spectral crescent blades cleaving a wide lane (bonus vs armored foes!)
            self.screen_shake = max(self.screen_shake, 6.0)
            for m in list(self.monsters):
                if abs(m.x - tgt.x) <= 7.8 and abs(m.y - tgt.y) <= 22.0:
                    self._damage_monster_3d(m, eff_dmg, spell_rgb, element_tag="glaive")
            # Dismantle: three clean horizontal cuts that slice through anything in the lane
            for dy, tilt in ((-4.0, -2.5), (0.0, 1.5), (4.0, 3.0)):
                y0, y1 = tgt.y + dy - tilt, tgt.y + dy + tilt
                self.city.slash(tgt.x - 24.0, y0, tgt.x + 24.0, y1, width=3.0)
                self._city_slash_scars(tgt.x - 9.0, y0 + tilt * 0.6, tgt.x + 9.0, y1 - tilt * 0.6)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.68)

        elif g == GestureType.OPEN_PALM:
            self.shield_timer = 4.0
            for m in list(self.monsters):
                if m.y < 42.0:
                    m.y = min(112.0, m.y + 18.0)
                    self._damage_monster_3d(m, eff_dmg, spell_rgb)
            self.popups.append(HudPopup("NEUTRAL LIMITLESS: INFINITY ACTIVE!", 0.5, 0.58, (145, 240, 255), large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.65)

        elif g == GestureType.FIST:
            # BLACK FLASH (Kokusen): Crimson-Black Spatial Distortion Impact!
            def impact_black_flash(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 22.0 * min(1.8, ps))
                self._apply_3d_environmental_effect(GestureType.FIST, tp.x, tp.y, radius=12.5 * min(1.6, ps), depth_mult=1.2 * ps)
                self._damage_monsters_in_radius(tp.x, tp.y, 14.0 * ps, d, (255, 35, 65), element_tag="glaive")
                self.popups.append(HudPopup("KOKUSEN — BLACK FLASH!!", 0.5, 0.34, (255, 45, 75), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.92, power_scale=power_scale, on_impact=impact_black_flash)

        elif g == GestureType.THUMBS_UP:
            self.hp = min(self.max_hp, self.hp + 32.0)
            self._apply_3d_environmental_effect(GestureType.THUMBS_UP, tgt.x, tgt.y, radius=24.0)
            self.popups.append(HudPopup("+32 HP — REVERSE CURSED TECHNIQUE!", 0.5, 0.54, (165, 255, 185), large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.90)

        elif g == GestureType.CLAW_THORN:
            # Sukuna CLEAVE: one stroke that scales to the target — tougher / higher-HP curses take more
            victim = locked_m
            if victim is None and self.monsters:
                victim = min(self.monsters, key=lambda mm: math.hypot(mm.x - tgt.x, mm.y - tgt.y))
                if math.hypot(victim.x - tgt.x, victim.y - tgt.y) > 12.0:
                    victim = None
            self.screen_shake = max(self.screen_shake, 9.0)
            if victim is not None:
                adapt = 1.0 + min(1.5, victim.hp / 120.0)
                self._damage_monster_3d(victim, eff_dmg * adapt, (255, 40, 60), element_tag="glaive")
                tgt = Vec3(victim.x, victim.y, self.world.terrain.get_height_at(victim.x, victim.y))
            self.city.slash(tgt.x - 5.0, tgt.y - 2.0, tgt.x + 5.0, tgt.y + 2.0, width=2.2, cut_z=tgt.z + 3.0)
            self.city.slash(tgt.x - 5.0, tgt.y + 2.0, tgt.x + 5.0, tgt.y - 2.0, width=2.2, cut_z=tgt.z + 5.0)
            self._city_slash_scars(tgt.x - 3.5, tgt.y - 1.2, tgt.x + 3.5, tgt.y + 1.2)
            self._city_slash_scars(tgt.x - 3.5, tgt.y + 1.2, tgt.x + 3.5, tgt.y - 1.2)
            self.popups.append(HudPopup("CLEAVE!", 0.5, 0.36, (255, 70, 90), large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.55)

        elif g == GestureType.DUAL_FIST:
            # Yuji BLACK FLASH BARRAGE: four consecutive Black Flashes on the nearest curses (or the aim point)
            ranked = sorted(self.monsters, key=lambda mm: math.hypot(mm.x - tgt.x, mm.y - tgt.y))[:4]
            hits = [Vec3(mm.x, mm.y, self.world.terrain.get_height_at(mm.x, mm.y)) for mm in ranked]
            while len(hits) < 4:
                k = len(hits)
                hx = tgt.x + (k - 1.5) * 3.2
                hy = tgt.y + (k % 2) * 3.0
                hits.append(Vec3(hx, hy, self.world.terrain.get_height_at(hx, hy)))
            dur = 1.25
            entry_bf = self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=dur, power_scale=power_scale, extra_targets=hits)
            self._barrage_queue = [
                (self.time_sec + dur * (0.08 + k * (0.70 / len(hits))), hits[k], eff_dmg) for k in range(len(hits))
            ]
            self.popups.append(HudPopup("BLACK FLASH BARRAGE — IN THE ZONE!", 0.5, 0.30, (255, 50, 80), large=True))
            entry_bf.current_pos = Vec3(tgt)

        elif g == GestureType.DUAL_HORNS:
            # Yuji PIERCING BLOOD: a hypersonic line of compressed blood through everything in its path
            start = self.staff_crystal_world + Vec3(0.0, 0.0, -1.1)
            dir_v = Vec3(tgt.x - start.x, tgt.y - start.y, 0.0)
            if dir_v.length() < 0.01:
                dir_v = Vec3(0, 1, 0)
            dir_v.normalize()
            far = Vec3(start.x + dir_v.x * 110.0, start.y + dir_v.y * 110.0, 0.0)
            self.screen_shake = max(self.screen_shake, 8.0)
            for m in list(self.monsters):
                rel_x, rel_y = m.x - start.x, m.y - start.y
                along = rel_x * dir_v.x + rel_y * dir_v.y
                perp = abs(rel_x * dir_v.y - rel_y * dir_v.x)
                if along > 0.0 and perp <= 2.2:
                    self._damage_monster_3d(m, eff_dmg, (235, 25, 45), element_tag="glaive")
            self.city.slash(start.x, start.y, far.x, far.y, width=1.4, cut_z=None)
            for k in range(1, 12):
                bx, by = start.x + dir_v.x * k * 9.0, start.y + dir_v.y * k * 9.0
                if 6.0 < by < 120.0:
                    self.world.terrain.apply_spell_impact(
                        bx, by, 1.2, crater_depth=0.35,
                        inner_color=(0.55, 0.02, 0.06, 1.0),
                        rim_color=(0.30, 0.02, 0.05, 1.0),
                    )
            self.popups.append(HudPopup("PIERCING BLOOD!", 0.5, 0.34, (255, 40, 60), large=True))
            self.vfx.spawn_spell_3d(spell, start, tgt, duration=0.6, power_scale=power_scale)

        elif g == GestureType.DUAL_PALM:
            # Domain Expansion: MALEVOLENT SHRINE (Sukuna)
            self.shield_timer = max(self.shield_timer, 4.2)
            self.screen_shake = max(self.screen_shake, 22.0)
            for m in list(self.monsters):
                m.y = min(114.0, m.y + 18.0)
                self._damage_monster_3d(m, eff_dmg, (255, 45, 65), element_tag="glaive")
            # Cleave & Dismantle shred the whole district: every structure gets sliced
            for _ in range(6):
                cy = self.rng.uniform(16.0, 108.0)
                tilt = self.rng.uniform(-14.0, 14.0)
                self.city.slash(-34.0, cy - tilt, 34.0, cy + tilt, width=4.0)
                self._city_slash_scars(-12.0, cy - tilt * 0.35, 12.0, cy + tilt * 0.35)
            for _ in range(2):
                cx = self.rng.uniform(-22.0, 22.0)
                self.city.slash(cx - 3.0, 12.0, cx + 3.0, 112.0, width=3.0)
            self.popups.append(HudPopup("DOMAIN EXPANSION: MALEVOLENT SHRINE!", 0.5, 0.34, (255, 55, 75), large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, Vec3(0, 20, 0), duration=0.98)

        elif g == GestureType.DUAL_PEACE:
            # Domain Expansion: UNLIMITED VOID (Gojo) — Cosmic Event Horizon & Total Sensory Stasis!
            self.domain_void_timer = max(self.domain_void_timer, 4.2)
            self.screen_shake = max(self.screen_shake, 18.0)
            pts = [Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y)) for m in self.monsters[:6]]
            for p_obj in self.world.props:
                if p_obj.kind == "tesla_pylon" and not p_obj.destroyed:
                    p_obj.electrified_timer = max(p_obj.electrified_timer, 9.0)
                    pts.append(Vec3(p_obj.x, p_obj.y, self.world.terrain.get_height_at(p_obj.x, p_obj.y) + 5.1))
            if not pts:
                pts = [Vec3(-8 + k * 4, 35 + (k % 2) * 20, 0) for k in range(5)]
            for pt in pts[:6]:
                self._apply_3d_environmental_effect(GestureType.PEACE, pt.x, pt.y, radius=7.5)
            for bld in self.city.buildings:
                self.city.apply_blast(bld.x, bld.y, None, 6.0, power=0.25, mode="shock", color=(0.7, 0.95, 1.0, 1.0))
            for m in list(self.monsters):
                m.rooted_timer = max(m.rooted_timer, 5.2)
                m.shocked_timer = max(m.shocked_timer, 4.5)
                self._damage_monster_3d(m, eff_dmg, spell_rgb, element_tag="storm")
            self.popups.append(HudPopup("DOMAIN EXPANSION: UNLIMITED VOID!", 0.5, 0.32, (160, 235, 255), large=True))
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.78, extra_targets=pts)

        elif g == GestureType.DUAL_SPIDER:
            def impact_supernova(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 26.0)
                self._apply_3d_environmental_effect(GestureType.SPIDER, tp.x, tp.y, radius=16.5 * min(1.5, ps), depth_mult=ps)
                self.city.erase(tp.x, tp.y, 9.0 * min(1.6, ps))
                self.city.apply_blast(tp.x, tp.y, None, 34.0 * min(1.5, ps), power=2.0, mode="blast", color=(0.85, 0.35, 1.0, 1.0))
                for m in list(self.monsters):
                    self._damage_monster_3d(m, d, spell_rgb, element_tag="solar")

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=1.16, power_scale=power_scale, on_impact=impact_supernova)

        # =====================================================================
        # 7 ARCANE VALLEY SPELLS & SKILLS (PORTED FROM GAME_WEB)
        # =====================================================================
        elif g == GestureType.THREE_FINGERS:
            # game_web ARCANE CLEAVE: 72m Earth-Rending Canyon Trench + Exact 3D Mesh Plane Slicing + Bullet-Time!
            self.bullet_time_timer = max(self.bullet_time_timer, 0.42)
            self.hitstop_timer = max(self.hitstop_timer, 0.06)
            self.screen_shake = max(self.screen_shake, 14.0 * power_scale)

            fwd = Vec3(tgt.x - self.player_pos.x, tgt.y - self.player_pos.y, 0.0)
            if fwd.length() < 0.2:
                fwd = Vec3(0.0, 1.0, 0.0)
            fwd.normalize()

            ax = self.player_pos.x + fwd.x * 5.0
            ay = self.player_pos.y + fwd.y * 5.0
            trench_len = 72.0 * min(1.4, power_scale)
            bx = ax + fwd.x * trench_len
            by = ay + fwd.y * trench_len

            # Carve the 72m glowing cyan canyon trench straight through the valley terrain!
            self.world.terrain.apply_slash_trench(
                ax, ay, bx, by,
                width=2.3 * power_scale,
                depth=2.0 * power_scale,
                inner_color=(0.18, 0.68, 0.98, 1.0),
                rim_color=(0.28, 0.20, 0.14, 1.0),
            )
            self.world.grass.add_blast((ax + bx) * 0.5, (ay + by) * 0.5, 22.0, strength=1.4)

            # Exact 3D mesh plane clipping along the player's drawn/aimed slash plane!
            if slash_dir_2d is not None:
                sx_2d, sy_2d = slash_dir_2d
                p_norm = (-sy_2d * 0.75, 0.15, max(0.35, abs(sx_2d)))
            else:
                p_norm = (-fwd.y * 0.42, fwd.x * 0.42, 0.88)

            self.city.slice_plane_3d(
                (tgt.x, tgt.y, tgt.z + 2.2),
                p_norm,
                fwd * (8.5 * power_scale) + Vec3(-fwd.y * 4.5, fwd.x * 4.5, 2.0),
                max_dist=42.0,
                hot_rgb=(0.45, 1.45, 2.3),
            )
            self.city.slash(ax - fwd.y * 6.0, ay + fwd.x * 6.0, bx + fwd.y * 6.0, by - fwd.x * 6.0, width=4.5 * power_scale)

            for m in list(self.monsters):
                rel_x, rel_y = m.x - ax, m.y - ay
                along = rel_x * fwd.x + rel_y * fwd.y
                perp = abs(rel_x * fwd.y - rel_y * fwd.x)
                if -2.0 <= along <= trench_len + 6.0 and perp <= 7.5 * power_scale:
                    self._damage_monster_3d(m, eff_dmg, (110, 225, 255), element_tag="glaive")

            self._trigger_valley_reactions(tgt.x, tgt.y, 14.0 * power_scale, eff_dmg, is_cleave=True)
            self.popups.append(HudPopup("ARCANE CLEAVE — 72M CANYON SLASH!", 0.5, 0.34, (125, 230, 255), large=True))
            self.vfx.spawn_spell_3d(spell, Vec3(ax, ay, tgt.z + 1.6), tgt, duration=0.82, power_scale=power_scale)

        elif g == GestureType.SHAKA:
            # game_web SOLAR FIREBALL: Boiling magma sphere -> scorch crater, stream splash & building blast!
            def impact_fireball_3d(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 14.0 * ps)
                self._apply_3d_environmental_effect(GestureType.POINT, tp.x, tp.y, radius=9.5 * ps, depth_mult=ps)
                self._damage_monsters_in_radius(tp.x, tp.y, 12.5 * ps, d, (255, 155, 65), element_tag="fire")
                self._trigger_valley_reactions(tp.x, tp.y, 11.5 * ps, d)
                self.popups.append(HudPopup("SOLAR FIREBALL BLAST!", 0.5, 0.36, (255, 165, 70), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.72, power_scale=power_scale, on_impact=impact_fireball_3d)

        elif g == GestureType.PINKY_SPARK:
            # game_web CHAIN ARCANE LIGHTNING: Flickering forked bolt jumping across up to 3 nearby targets!
            max_jumps = 3 + (tier - 1)
            ranked = sorted(self.monsters, key=lambda mm: math.hypot(mm.x - tgt.x, mm.y - tgt.y))
            chain_m = [mm for mm in ranked if math.hypot(mm.x - tgt.x, mm.y - tgt.y) <= 26.0 * power_scale][:max_jumps]
            pts_l = [Vec3(mm.x, mm.y, self.world.terrain.get_height_at(mm.x, mm.y) + 2.0) for mm in chain_m]

            for p_obj in self.world.props:
                if p_obj.kind == "tesla_pylon" and not p_obj.destroyed and math.hypot(p_obj.x - tgt.x, p_obj.y - tgt.y) <= 26.0 * power_scale:
                    p_obj.electrified_timer = max(p_obj.electrified_timer, 8.0 * power_scale)
                    pts_l.append(Vec3(p_obj.x, p_obj.y, self.world.terrain.get_height_at(p_obj.x, p_obj.y) + 5.1))

            self.screen_shake = max(self.screen_shake, 9.5 * power_scale)
            self._apply_3d_environmental_effect(GestureType.PEACE, tgt.x, tgt.y, radius=8.5 * power_scale, depth_mult=power_scale)
            for idx_m, mm in enumerate(chain_m):
                mm.shocked_timer = max(mm.shocked_timer, 2.8 * power_scale)
                self._damage_monster_3d(mm, eff_dmg * max(0.5, 1.0 - idx_m * 0.14), (130, 225, 255), element_tag="storm")
            if not chain_m:
                self._damage_monsters_in_radius(tgt.x, tgt.y, 10.5 * power_scale, eff_dmg, (130, 225, 255), element_tag="storm")
            self._trigger_valley_reactions(tgt.x, tgt.y, 13.5 * power_scale, eff_dmg, is_lightning=True)
            self.vfx.spawn_transient_sigil(tgt, (0.35, 0.85, 1.0, 1.0), 1.0, 6.5 * power_scale, duration=0.55)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.45, power_scale=power_scale, extra_targets=pts_l)

        elif g == GestureType.VENOM_MIASMA:
            # game_web RELATIVISTIC BLACK HOLE: Swirling accretion disk + gravitational pull + Planet Warp Rift!
            self.screen_shake = max(self.screen_shake, 16.0)
            self.active_black_hole_pos = Vec3(tgt.x, tgt.y, tgt.z + 3.0)
            self.active_black_hole_timer = 7.5
            self._damage_monsters_in_radius(tgt.x, tgt.y, 18.0, eff_dmg * 0.65, (215, 125, 255), element_tag="purple")
            self._trigger_valley_reactions(tgt.x, tgt.y, 16.0, eff_dmg)
            self.popups.append(HudPopup("BLACK HOLE OPEN — WALK IN OR FORCE PUSH [J] TO WARP PLANETS!", 0.5, 0.30, (220, 140, 255), large=True))
            entry_bh = self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=7.5, power_scale=power_scale)
            entry_bh.current_pos = Vec3(self.active_black_hole_pos)

        elif g == GestureType.ARCANE_ZENITH:
            # game_web ZENITH SOLAR CATACLYSM: Hurls the miniature Sun into a towering solar pillar & seismic wave!
            def impact_zenith(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 28.0)
                self.hitstop_timer = max(self.hitstop_timer, 0.09)
                self._apply_3d_environmental_effect(GestureType.FIST, tp.x, tp.y, radius=18.0 * min(1.6, ps), depth_mult=1.55 * ps)
                self.city.apply_blast(tp.x, tp.y, None, 28.0 * min(1.5, ps), power=1.85, mode="burn", color=(1.0, 0.82, 0.28, 1.0))
                self._damage_monsters_in_radius(tp.x, tp.y, 24.0 * ps, d, (255, 230, 110), element_tag="solar")
                self._trigger_valley_reactions(tp.x, tp.y, 22.0 * ps, d)
                self.popups.append(HudPopup("ZENITH SOLAR CATACLYSM!", 0.5, 0.32, (255, 230, 110), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=1.35, power_scale=power_scale, on_impact=impact_zenith)

        elif g == GestureType.FORCE_PUSH:
            # game_web TELEKINETIC FORCE PUSH: Cone shockwave + Black Hole Interplanetary Warp Trigger!
            self.screen_shake = max(self.screen_shake, 11.0)
            self.shield_timer = max(self.shield_timer, 1.8)
            self.world.grass.add_blast(tgt.x, tgt.y, 16.0, strength=1.5)
            self.city.apply_blast(tgt.x, tgt.y, None, 14.0, power=1.15, mode="blast", color=(0.76, 0.55, 1.0, 1.0))
            for m in list(self.monsters):
                if math.hypot(m.x - tgt.x, m.y - tgt.y) <= 22.0 or m.y < 36.0:
                    m.y = min(124.0, m.y + 24.0)
                    self._damage_monster_3d(m, eff_dmg, (215, 175, 255))
            self._trigger_valley_reactions(tgt.x, tgt.y, 14.0, eff_dmg)
            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.58, power_scale=power_scale)

            # Black Hole Synergy: pushing Force Push toward an open Black Hole warps you across dimensions!
            if self.active_black_hole_timer > 0.0 and self.active_black_hole_pos is not None:
                if math.hypot(tgt.x - self.active_black_hole_pos.x, tgt.y - self.active_black_hole_pos.y) < 28.0:
                    self.warp_to_next_planet(from_stargate=False)
                    return
            self.popups.append(HudPopup("TELEKINETIC FORCE PUSH!", 0.5, 0.38, (215, 175, 255), large=True))

        elif g == GestureType.ARCANE_METEOR:
            # game_web ARCANE METEOR: Blazing 3D boulder -> bowl crater, shattered boulders & seismic wave!
            def impact_arcane_meteor(tp: Vec3 = tgt, d: float = eff_dmg, ps: float = power_scale) -> None:
                self.screen_shake = max(self.screen_shake, 22.0)
                self.hitstop_timer = max(self.hitstop_timer, 0.08)
                self._apply_3d_environmental_effect(GestureType.FIST, tp.x, tp.y, radius=14.0 * ps, depth_mult=1.35 * ps)
                self.world.spawn_3d_debris(tp.x, tp.y, tp.z + 1.0, (0.42, 0.34, 0.28, 1.0), count=22, speed=18.5)
                self._damage_monsters_in_radius(tp.x, tp.y, 16.5 * ps, d, (255, 195, 95), element_tag="fire")
                self._trigger_valley_reactions(tp.x, tp.y, 15.0 * ps, d)
                self.popups.append(HudPopup("CATACLYSMIC METEOR IMPACT!", 0.5, 0.34, (255, 200, 100), large=True))

            self.vfx.spawn_spell_3d(spell, self.staff_crystal_world, tgt, duration=0.96, power_scale=power_scale, on_impact=impact_arcane_meteor)

    def _trigger_valley_reactions(
        self,
        wx: float,
        wy: float,
        radius: float,
        damage: float,
        is_cleave: bool = False,
        is_lightning: bool = False,
    ) -> None:
        """Trigger Volatile Arcane Crystal chain novas, Meadow Sheep wool shearing, and Stone Guardian damage!"""
        novas, banners = self.valley_toys.react_to_spell(
            wx, wy, radius, damage, is_cleave=is_cleave, is_lightning=is_lightning
        )
        for idx_b, (txt, col) in enumerate(banners):
            if "+500" in txt:
                self.score += 500
            elif "+1000" in txt:
                self.score += 1000
            self.popups.append(HudPopup(txt, 0.5, 0.25 + idx_b * 0.045, col, large=True))

        for cx, cy in novas:
            cz = self.world.terrain.get_height_at(cx, cy)
            self.screen_shake = max(self.screen_shake, 16.0)
            self.vfx.spawn_arcane_nova(Vec3(cx, cy, cz))
            self.world.grass.add_blast(cx, cy, 16.0, strength=1.6)
            self.city.apply_blast(cx, cy, cz, 12.5, power=1.25, mode="blast", color=(0.86, 0.35, 1.0, 1.0))
            self._damage_monsters_in_radius(cx, cy, 14.5, 95.0, (225, 125, 255), element_tag="purple")

    def _update_black_flash_barrage(self) -> None:
        """Land queued Black Flash Barrage strikes as their visuals hit."""
        queue = getattr(self, "_barrage_queue", None)
        if not queue:
            return
        remaining = []
        for t_hit, pos, dmg in queue:
            if self.time_sec < t_hit:
                remaining.append((t_hit, pos, dmg))
                continue
            self.screen_shake = max(self.screen_shake, 16.0)
            self.sfx.play_spell(GestureType.FIST)
            self._apply_3d_environmental_effect(GestureType.FIST, pos.x, pos.y, radius=8.0, depth_mult=1.0)
            self._damage_monsters_in_radius(pos.x, pos.y, 6.5, dmg, (255, 35, 65), element_tag="glaive")
        self._barrage_queue = remaining

    def _update_active_field_spells_and_electricity(
        self,
        dt: float,
        active_gesture: GestureType,
        charge_ratio: float,
    ) -> List[BoltPath3D]:
        """Update Void Singularity pull, drifting Tesla Ball Lightning, energized Pylons, and live 3D arcs."""
        bolts: List[BoltPath3D] = []
        elec = self.vfx.electricity

        # 1. Live 3D hand Cursed Lightning / Black Flash / Hollow Purple crackle when holding pose!
        if active_gesture in (GestureType.PEACE, GestureType.PINKY_SPARK, GestureType.DUAL_PEACE):
            arc_r = 0.55 + charge_ratio * 1.15
            bolts.extend(
                elec.generate_spherical_cage_arcs(
                    self.staff_crystal_world,
                    radius=arc_r,
                    arc_count=3 + int(charge_ratio * 5),
                    core_rgba=(0.98, 1.0, 1.0, 0.92),
                    halo_rgba=(0.24, 0.80, 1.0, 0.82),
                )
            )
        elif active_gesture == GestureType.FIST and charge_ratio > 0.12:
            bolts.extend(
                elec.generate_spherical_cage_arcs(
                    self.staff_crystal_world,
                    radius=0.55 + charge_ratio * 1.10,
                    arc_count=4 + int(charge_ratio * 5),
                    core_rgba=(0.02, 0.0, 0.02, 0.96),
                    halo_rgba=(1.0, 0.05, 0.14, 0.94),
                )
            )
        elif active_gesture in (GestureType.STAR_PINCH, GestureType.FIRESTORM_FUSION) and charge_ratio > 0.25:
            bolts.extend(
                elec.generate_spherical_cage_arcs(
                    self.staff_crystal_world,
                    radius=0.65 + charge_ratio * 1.25,
                    arc_count=4 + int(charge_ratio * 6),
                    core_rgba=(1.0, 0.95, 1.0, 0.94),
                    halo_rgba=(0.76, 0.12, 1.0, 0.90),
                )
            )

        # 2. Active Lapse: Blue attraction, Black Hole Rift pull, Hollow Purple trench erasure & Chain Lightning!
        for sp in self.vfx.active:
            if sp.gesture in (GestureType.SPIDER, GestureType.L_SIGN, GestureType.VENOM_MIASMA) and sp.elapsed < sp.duration * 0.88:
                pull_r = (26.0 if sp.gesture in (GestureType.L_SIGN, GestureType.VENOM_MIASMA) else 22.0) * sp.power_scale
                pull_spd = (2.85 if sp.gesture in (GestureType.L_SIGN, GestureType.VENOM_MIASMA) else 1.85) * sp.power_scale
                pull_center = Vec3(sp.target_pos.x, sp.target_pos.y, self.world.terrain.get_height_at(sp.target_pos.x, sp.target_pos.y) + 3.2)
                self.city.pull(pull_center, pull_r * 0.8, sp.power_scale, dt)
                for m in list(self.monsters):
                    dx, dy = sp.target_pos.x - m.x, sp.target_pos.y - m.y
                    if math.hypot(dx, dy) <= pull_r:
                        m.x += dx * dt * pull_spd
                        m.y += dy * dt * pull_spd
                        m.strafe_offset = m.x - self.world.terrain.road_center_x(m.y)
                        m.hp -= (36.0 if sp.gesture == GestureType.L_SIGN else 30.0) * sp.power_scale * dt
                        if m.hp <= 0.0:
                            c_pop = (75, 195, 255) if sp.gesture == GestureType.L_SIGN else (235, 95, 255)
                            self._damage_monster_3d(m, 1.0, c_pop, element_tag="storm")

            elif sp.gesture in (GestureType.STAR_PINCH, GestureType.FIRESTORM_FUSION):
                # Hollow Purple continuously carves an Imaginary-Mass trench & disintegrates curses in its path!
                hp_pos = sp.current_pos
                erase_r = (6.8 if sp.gesture == GestureType.STAR_PINCH else 8.8) * min(1.5, sp.power_scale)
                if 8.0 <= hp_pos.y <= 116.0 and self.rng.random() < 0.65:
                    self.world.terrain.apply_spell_impact(
                        hp_pos.x,
                        hp_pos.y,
                        erase_r * 0.82,
                        crater_depth=0.95 * min(1.5, sp.power_scale),
                        inner_color=(0.48, 0.08, 0.72, 1.0),
                        rim_color=(0.10, 0.04, 0.18, 1.0),
                    )
                for m in list(self.monsters):
                    if math.hypot(m.x - hp_pos.x, m.y - hp_pos.y) <= erase_r + 2.5:
                        self._damage_monster_3d(m, 220.0 * sp.power_scale * dt, (225, 95, 255), element_tag="purple")
                # Imaginary mass deletes every building, car and prop it passes through
                if 6.0 <= hp_pos.y <= 120.0:
                    self.city.erase(hp_pos.x, hp_pos.y, erase_r + 1.5)
                    for prop in self.world.props:
                        if not prop.destroyed and math.hypot(prop.x - hp_pos.x, prop.y - hp_pos.y) <= erase_r + 1.0:
                            self._destroy_prop_3d(prop)

            elif sp.gesture == GestureType.PINKY_SPARK:
                orb_p = sp.current_pos
                zap_radius = 18.5 * sp.power_scale
                zap_targets: List[Vec3] = []
                # Zap nearby monsters continuously
                near_m = [
                    m for m in self.monsters
                    if math.hypot(m.x - orb_p.x, m.y - orb_p.y) <= zap_radius
                ]
                near_m.sort(key=lambda m: math.hypot(m.x - orb_p.x, m.y - orb_p.y))
                for m in near_m[:4]:
                    mz = self.world.terrain.get_height_at(m.x, m.y) + 2.0
                    zap_targets.append(Vec3(m.x, m.y, mz))
                    m.shocked_timer = max(m.shocked_timer, 1.2)
                    m.hp -= (32.0 * sp.power_scale) * dt
                    if self.rng.random() < 0.14:
                        m.hit_flash = 0.08
                    if m.hp <= 0.0:
                        self._damage_monster_3d(m, 1.0, (110, 235, 255), element_tag="storm")

                # Energize nearby Tesla Pylons as Ball Lightning drifts past!
                for p_obj in self.world.props:
                    if p_obj.kind == "tesla_pylon" and not p_obj.destroyed:
                        if math.hypot(p_obj.x - orb_p.x, p_obj.y - orb_p.y) <= zap_radius + 4.0:
                            p_obj.electrified_timer = max(p_obj.electrified_timer, 6.0)
                            pz = self.world.terrain.get_height_at(p_obj.x, p_obj.y) + 5.1
                            zap_targets.append(Vec3(p_obj.x, p_obj.y, pz))
                sp.extra_targets = zap_targets

        # 3. Energized Conductive Tesla Pylons: crown arcs + automatic lightning sentry zaps + inter-pylon bridges!
        active_pylons: List[Tuple[WorldProp3D, Vec3]] = []
        for p_obj in self.world.props:
            if p_obj.kind == "tesla_pylon" and not p_obj.destroyed and p_obj.electrified_timer > 0.0:
                coil_top = Vec3(p_obj.x, p_obj.y, self.world.terrain.get_height_at(p_obj.x, p_obj.y) + 5.1)
                active_pylons.append((p_obj, coil_top))
                bolts.extend(
                    elec.generate_spherical_cage_arcs(
                        coil_top,
                        radius=1.35,
                        arc_count=3,
                        core_rgba=(0.98, 1.0, 1.0, 0.92),
                        halo_rgba=(0.22, 0.82, 1.0, 0.82),
                    )
                )
                for m in list(self.monsters):
                    if math.hypot(m.x - p_obj.x, m.y - p_obj.y) <= 19.5:
                        m_pt = Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y) + 2.0)
                        bolts.extend(
                            elec.generate_fractal_arc(
                                coil_top, m_pt, generations=4, chaos=0.17, branch_prob=0.45, base_width=0.14
                            )
                        )
                        m.shocked_timer = max(m.shocked_timer, 0.8)
                        m.hp -= 26.0 * dt
                        if m.hp <= 0.0:
                            self._damage_monster_3d(m, 1.0, (105, 240, 255), element_tag="storm")

        # Bridge an electric fence arc between two energized Tesla Pylons within 36m!
        if len(active_pylons) >= 2:
            for i in range(len(active_pylons) - 1):
                _, c1 = active_pylons[i]
                _, c2 = active_pylons[i + 1]
                if (c2 - c1).length() <= 38.0:
                    bolts.extend(
                        elec.generate_fractal_arc(
                            c1, c2, generations=4, chaos=0.12, branch_prob=0.35, base_width=0.13
                        )
                    )

        # 4. Residual crackling 3D electricity arcs dancing over Shocked monsters!
        for m in self.monsters:
            if m.shocked_timer > 0.0:
                m_center = Vec3(m.x, m.y, self.world.terrain.get_height_at(m.x, m.y) + 2.1)
                bolts.extend(
                    elec.generate_spherical_cage_arcs(
                        m_center,
                        radius=1.55,
                        arc_count=2,
                        core_rgba=(0.96, 1.0, 1.0, 0.90),
                        halo_rgba=(0.25, 0.78, 1.0, 0.78),
                    )
                )

        return bolts

    def _handle_city_events(self, events: List[Tuple]) -> None:
        """Turn destruction events (car explosions, falling slabs, collapses) into gameplay."""
        n_collapse = 0
        n_cars = 0
        for ev in events:
            kind = ev[0]
            if kind == "explosion":
                _, ex, ey, ez, rad, dmg = ev
                n_cars += 1
                self.screen_shake = max(self.screen_shake, 15.0)
                self.sfx.play_spell(GestureType.FIST)
                self.world.terrain.apply_spell_impact(
                    ex, ey, 5.5, crater_depth=1.1,
                    inner_color=(0.95, 0.42, 0.10, 1.0),
                    rim_color=(0.12, 0.10, 0.10, 1.0),
                )
                self._damage_monsters_in_radius(ex, ey, rad, dmg, (255, 160, 50), element_tag="fire")
                for prop in self.world.props:
                    if not prop.destroyed and math.hypot(prop.x - ex, prop.y - ey) <= rad:
                        prop.burn_timer = max(prop.burn_timer, 6.0)
                        prop.sway_kick = 1.0
                        if prop.kind == "powder_barrel":
                            self._destroy_prop_3d(prop)
            elif kind == "crush":
                _, cx, cy, _cz, rad, dmg = ev
                self.screen_shake = max(self.screen_shake, 4.0)
                for m in list(self.monsters):
                    if math.hypot(m.x - cx, m.y - cy) <= rad:
                        self._damage_monster_3d(m, dmg, (210, 205, 200), element_tag="glaive")
            elif kind == "collapse":
                _, bx, by, bz, _name = ev
                n_collapse += 1
                self.screen_shake = max(self.screen_shake, 14.0)
                self.score += 250
                self.world.terrain.apply_spell_impact(
                    bx, by, 9.0, crater_depth=0.6,
                    inner_color=(0.30, 0.29, 0.30, 1.0),
                    rim_color=(0.22, 0.21, 0.23, 1.0),
                )
        # One readable popup per frame instead of a pile of overlapping ones
        if n_collapse:
            txt = "BUILDING COLLAPSED! +250" if n_collapse == 1 else f"{n_collapse} BUILDINGS COLLAPSED! +{250 * n_collapse}"
            self.popups.append(HudPopup(txt, 0.5, 0.24, (255, 215, 120), large=True))
        if n_cars:
            txt = "CAR EXPLODED!" if n_cars == 1 else f"{n_cars} CARS EXPLODED!"
            self.popups.append(HudPopup(txt, 0.5, 0.30, (255, 175, 60), large=True))

    def _city_slash_scars(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Paint thin, deep cut lines into the terrain along a Sukuna slash."""
        steps = 14
        for k in range(steps + 1):
            t = k / steps
            sx, sy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            if -50.0 < sx < 50.0 and -3.0 < sy < 136.0:
                self.world.terrain.apply_spell_impact(
                    sx, sy, 1.3, crater_depth=0.55,
                    inner_color=(0.08, 0.02, 0.03, 1.0),
                    rim_color=(0.55, 0.06, 0.10, 1.0),
                )

    def _apply_3d_environmental_effect(
        self,
        gesture: GestureType,
        wx: float,
        wy: float,
        radius: float,
        depth_mult: float = 1.0,
    ) -> None:
        """Deform the 3D valley terrain, flatten grass, spray stream fountains & blast/freeze/regrow props."""
        gz = self.world.terrain.get_height_at(wx, wy)
        dm = min(1.8, max(0.8, depth_mult))

        # Flatten nearby GPU wind-swaying grass & wildflowers!
        self.world.grass.add_blast(wx, wy, radius * 1.55, strength=1.35 * dm)

        # Tall white water spray fountain whenever an explosion hits the crystal valley stream!
        sd_st, wz_st = self.world.terrain.stream_info(wx, wy)
        if gesture != GestureType.THUMBS_UP and sd_st < STREAM_HALF_WIDTH + radius * 0.55:
            self.vfx.spawn_water_spray(Vec3(wx, wy, wz_st), radius=radius)

        # Trigger Volatile Arcane Crystals, Sheep & Guardian reactions on all blasts too!
        if gesture != GestureType.THUMBS_UP:
            self._trigger_valley_reactions(wx, wy, radius * 0.85, 45.0 * dm, is_lightning=(gesture == GestureType.PEACE))

        # Tear apart the destructible Shibuya city (buildings, cars, lamps, rubble)
        city_modes = {
            GestureType.POINT: ("blast", 1.25, (1.0, 0.25, 0.30, 1.0)),
            GestureType.FIST: ("blast", 1.55, (1.0, 0.18, 0.22, 1.0)),
            GestureType.PEACE: ("shock", 0.7, (0.45, 0.85, 1.0, 1.0)),
            GestureType.HORNS: ("freeze", 1.0, (0.7, 0.95, 1.0, 1.0)),
            GestureType.SPIDER: ("blast", 1.40, (0.78, 0.30, 1.0, 1.0)),
        }
        if gesture in city_modes:
            mode, pw, ccol = city_modes[gesture]
            self.city.apply_blast(wx, wy, gz, radius * 1.2, power=pw * dm, mode=mode, color=ccol)
        if gesture in (GestureType.POINT, GestureType.FIST):
            depth = (0.95 if gesture == GestureType.POINT else 1.85) * dm
            self.world.terrain.apply_spell_impact(
                wx, wy, radius * 0.75, crater_depth=depth,
                inner_color=(0.95, 0.38, 0.08, 1.0),
                rim_color=(0.16, 0.12, 0.10, 1.0),
            )
            self.world.spawn_3d_debris(wx, wy, gz, (0.32, 0.22, 0.14, 1.0), count=int(10 * dm), speed=14.0 * dm)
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
                if prop.kind == "tesla_pylon":
                    prop.electrified_timer = max(prop.electrified_timer, 7.5)
                    continue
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

    def _damage_monsters_in_radius(
        self,
        wx: float,
        wy: float,
        radius: float,
        dmg: float,
        color_rgb: RGB,
        element_tag: str = "fire",
    ) -> None:
        for m in list(self.monsters):
            if math.hypot(m.x - wx, m.y - wy) <= radius:
                self._damage_monster_3d(m, dmg, color_rgb, element_tag=element_tag)

    def _damage_monster_3d(
        self,
        monster: Monster3DActor,
        amount: float,
        color_rgb: RGB,
        element_tag: str = "",
    ) -> None:
        if monster not in self.monsters or amount <= 0:
            return

        # Elemental & Tactical Combat Synergies across the 8 Cursed Spirit Archetypes!
        elem_mult = 1.0
        elem_note = ""
        if element_tag == "purple":
            elem_mult = 1.55
            elem_note = " ERASED!"
        elif monster.kind in ("dark_knight", "golem"):
            if element_tag in ("storm", "glaive", "venom"):
                elem_mult = 1.45
                elem_note = " CLEAVED!" if element_tag != "storm" else " CONDUCTIVE!"
            elif element_tag == "fire":
                elem_mult = 0.85
        elif monster.kind == "frost_wyvern":
            if element_tag in ("fire", "solar", "storm"):
                elem_mult = 1.45
                elem_note = " EXORCISED!"
        elif monster.kind in ("necromancer", "specter") and element_tag in ("solar", "storm"):
            elem_mult = 1.35

        final_dmg = amount * elem_mult
        monster.hp -= final_dmg
        monster.hit_flash = 0.14
        monster.y = min(114.0, monster.y + (0.6 if monster.kind in ("golem", "dark_knight") else 1.8))

        sn = self.project_world_to_screen_norm(Vec3(monster.x, monster.y, self.world.terrain.get_height_at(monster.x, monster.y) + 3.2))
        if sn is not None:
            self.popups.append(HudPopup(f"-{int(round(final_dmg))}{elem_note}", sn[0], sn[1], color_rgb))

        if monster.hp <= 0.0:
            mx, my, m_kind = monster.x, monster.y, monster.kind
            gz = self.world.terrain.get_height_at(mx, my)
            self.world.spawn_3d_debris(
                mx, my, gz + 1.8,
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
                self.banner_text = f"WAVE {self.wave} - DIVERSE VALLEY LEGIONS ADVANCE!"
                self.banner_color = (255, 215, 95)
                self.banner_timer = 2.4
            monster.destroy()
            self.monsters.remove(monster)

            # Goblin Powder-Bomber explodes its black-powder keg on death, chain-blasting nearby monsters!
            if m_kind == "goblin_bomber":
                self.screen_shake = max(self.screen_shake, 15.0)
                self.world.terrain.apply_spell_impact(
                    mx, my, 6.8, crater_depth=1.35,
                    inner_color=(0.96, 0.44, 0.10, 1.0),
                    rim_color=(0.16, 0.12, 0.10, 1.0),
                )
                self.world.spawn_3d_debris(mx, my, gz + 1.5, (0.95, 0.45, 0.12, 1.0), count=18, speed=17.0)
                if sn is not None:
                    self.popups.append(HudPopup("BOMBER KEG BLAST!", sn[0], max(0.15, sn[1] - 0.05), (255, 185, 55), large=True))
                self._damage_monsters_in_radius(mx, my, 12.5, 58.0, (255, 165, 45), element_tag="fire")

    def _update_spawning_3d(self, dt: float) -> None:
        if not self.spawn_enemies:
            return
        self.spawn_timer -= dt
        if self.spawn_timer > 0.0 or len(self.monsters) >= 10:
            return
        self.spawn_timer = max(0.80, 2.35 - self.wave * 0.13)

        # 8 Jujutsu Kaisen Cursed Spirit Archetypes!
        roster = [
            ("imp", "Grade-3 Fly Head", 42.0, 11.6, 11.0, 100),
            ("goblin_bomber", "Transfigured Soul", 34.0, 14.8, 22.0, 135),
            ("specter", "Cursed Womb Spirit", 38.0, 13.0, 10.0, 120),
            ("dark_knight", "Disaster Curse: Hanami", 88.0, 8.8, 16.0, 175),
            ("frost_wyvern", "Dagon Tide Shikigami", 76.0, 11.2, 15.0, 185),
            ("beholder", "Disaster Curse: Jogo", 72.0, 9.6, 15.0, 165),
            ("necromancer", "Kenjaku Curse Master", 68.0, 7.6, 14.0, 195),
            ("golem", "Special Grade Finger Bearer", 104.0, 7.5, 19.0, 210),
        ]
        max_i = min(len(roster) - 1, 3 + self.wave)
        kind, name, hp, spd, dmg, pts = roster[self.rng.randint(0, max_i)]
        hp_s = hp * (1.0 + (self.wave - 1) * 0.14)
        off_x = self.rng.uniform(-4.4, 4.4)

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
            # Alchemical Venom DoT
            if m.poison_timer > 0.0:
                m.hp -= 16.0 * dt
                if m.hp <= 0.0:
                    self._damage_monster_3d(m, 1.0, (110, 255, 130), element_tag="venom")
                    continue

            # Necromancer periodically conjures an Imp minion if left alive in mid-valley!
            if self.spawn_enemies and m.kind == "necromancer" and m.frozen_timer <= 0.0 and len(self.monsters) < 10:
                if self.rng.random() < dt * 0.14 and m.y > 38.0:
                    self.monsters.append(
                        Monster3DActor(
                            parent=self.monsters_root,
                            kind="imp",
                            name="Summoned Imp",
                            x=m.x + self.rng.uniform(-2.6, 2.6),
                            y=max(24.0, m.y - 4.0),
                            hp=30.0,
                            speed_y=12.4,
                            attack_damage=9.0,
                            score_value=65,
                            phase=self.rng.uniform(0.0, math.pi * 2.0),
                        )
                    )

            # Asymptotic Neutral Limitless: Infinity slows curses to a crawl as they approach Gojo!
            eff_dt = dt * (0.12 if (self.shield_timer > 0.0 and m.y < 18.0) else 1.0)
            struck = m.update(eff_dt, self.time_sec, self.world.terrain)
            if struck:
                if self.shield_timer > 0.0:
                    m.y = min(112.0, m.y + 18.0)
                    self.popups.append(HudPopup("STOPPED BY INFINITY!", 0.5, 0.45, (120, 235, 255), large=True))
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

        # 1. Velocity-scaled 2D comet ribbon + Slow-Mo Slash Draw Line + aiming reticle
        if not self.manual.is_open:
            if self.slash_draw_start is not None and self.slash_draw_cur is not None:
                sx0, sy0 = int(self.slash_draw_start[0] * self.width), int(self.slash_draw_start[1] * self.height)
                sx1, sy1 = int(self.slash_draw_cur[0] * self.width), int(self.slash_draw_cur[1] * self.height)
                pygame.draw.line(surf, (80, 215, 255, 160), (sx0, sy0), (sx1, sy1), 10)
                pygame.draw.line(surf, (255, 255, 255, 245), (sx0, sy0), (sx1, sy1), 3)
                sl_lbl = self.font_sm.render("BULLET-TIME CLEAVE — RELEASE TO SLICE!", True, (135, 235, 255))
                surf.blit(sl_lbl, (sx1 - sl_lbl.get_width() // 2, max(20, sy1 - 28)))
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
                arc_r = pygame.Rect(ax - (outer_r + 8), ay - (outer_r + 8), (outer_r + 8) * 2, (outer_r + 8) * 2)
                pygame.draw.arc(surf, (*ret_col, 255), arc_r, math.pi / 2, math.pi / 2 + cr * math.pi * 2.0, 5)
                if active_sp is not None and active_sp.is_chargeable:
                    tier_n, p_sc, t_title = self.compute_charge_tier_and_scale(active_sp, self.charge_elapsed)
                    t_col = (255, 240, 120) if tier_n >= 3 else ((255, 195, 85) if tier_n == 2 else ret_col)
                    if tier_n >= 2:
                        arc_outer = arc_r.inflate(14, 14)
                        pygame.draw.arc(surf, (*t_col, 245), arc_outer, 0.0, cr * math.pi * 2.0, 3)
                    c_lbl = self.font_sm.render(f"CHARGING TIER {tier_n}: {t_title.upper()} ({p_sc:.1f}x) - RELEASE OR FLICK!", True, t_col)
                    c_shd = self.font_sm.render(f"CHARGING TIER {tier_n}: {t_title.upper()} ({p_sc:.1f}x) - RELEASE OR FLICK!", True, (10, 8, 12))
                    surf.blit(c_shd, (ax - c_lbl.get_width() // 2 + 1, ay + outer_r + 17))
                    surf.blit(c_lbl, (ax - c_lbl.get_width() // 2, ay + outer_r + 16))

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

        # 4. Top-Left Sorcerer & Valley Panel
        pygame.draw.rect(surf, (12, 16, 28, 224), (16, 14, 518, 122), border_radius=12)
        pygame.draw.rect(surf, (95, 205, 255, 240), (16, 14, 518, 122), 2, border_radius=12)

        pygame.draw.rect(surf, (38, 18, 28, 245), (30, 26, 224, 22), border_radius=6)
        hp_w = int(224 * (self.hp / self.max_hp))
        if hp_w > 0:
            pygame.draw.rect(surf, (235, 48, 78, 255), (30, 26, hp_w, 22), border_radius=6)
        surf.blit(self.font_xs.render(f"SORCERER HP {int(round(self.hp))}/{int(self.max_hp)}", True, (255, 245, 245)), (38, 28))

        pygame.draw.rect(surf, (24, 52, 92, 245), self.manual_btn_rect, border_radius=6)
        pygame.draw.rect(surf, (115, 220, 255, 255), self.manual_btn_rect, 2, border_radius=6)
        surf.blit(self.font_xs.render(f"[M / TAB] JJK MANUAL ({len(SPELLS_BY_GESTURE)})", True, (225, 248, 255)), (40, 58))

        surf.blit(self.font_md.render(f"WAVE {self.wave}", True, (125, 225, 255)), (270, 22))
        city_pct = int(round(self.city.destruction_ratio() * 100))
        surf.blit(self.font_xs.render(f"CITY DMG {city_pct}%", True, (255, 170, 80) if city_pct else (150, 160, 185)), (374, 28))
        surf.blit(self.font_sm.render(f"EXORCISED: {self.score}", True, (235, 240, 255)), (270, 50))
        tag_txt = f"{self.combo}x BLACK FLASH ZONE!" if self.combo > 1 else "SIX EYES  •  UNLIMITED CE"
        tag_col = (255, 65, 95) if self.combo > 1 else (115, 235, 255)
        surf.blit(self.font_xs.render(tag_txt, True, tag_col), (270, 75))
        p_title, _, p_rgb = PLANET_META[self.world.planet]
        surf.blit(self.font_xs.render(f"{p_title}  •  [WASD] Move [SPC] Jump [K] Sky [P] Warp", True, p_rgb), (26, 88))
        surf.blit(self.font_xs.render("ARCANE [7]Cleave [8]Fire [9]Bolt [0]Hole [U]Zenith [J]Push [O]Meteor | Drag LMB=Slice", True, (195, 215, 245)), (26, 105))

        # Guardian Mini-Boss HP Bar when awakened!
        if self.valley_toys.guardian_state not in ("sleep", "dead") and not self.manual.is_open:
            bw, bh = 320, 16
            bx_g = (self.width - bw) // 2
            by_g = 68
            pygame.draw.rect(surf, (20, 18, 28, 225), (bx_g - 4, by_g - 20, bw + 8, bh + 26), border_radius=7)
            pygame.draw.rect(surf, (255, 165, 70, 240), (bx_g - 4, by_g - 20, bw + 8, bh + 26), 2, border_radius=7)
            g_frac = max(0.0, self.valley_toys.guardian_hp / max(1.0, self.valley_toys.guardian_max_hp))
            pygame.draw.rect(surf, (235, 85, 45, 250), (bx_g, by_g, int(bw * g_frac), bh), border_radius=5)
            g_lbl = self.font_xs.render(f"ANCIENT STONE GUARDIAN  {int(self.valley_toys.guardian_hp)}/{int(self.valley_toys.guardian_max_hp)}", True, (255, 235, 200))
            surf.blit(g_lbl, (bx_g + (bw - g_lbl.get_width()) // 2, by_g - 18))

        # 5. Center Banner (auto-scales font so it never overlaps left panel or right PiP at any resolution!)
        if self.banner_timer > 0.0 and self.banner_text and not self.manual.is_open:
            left_edge = 490
            right_edge = (self.width - 292) if self.show_pip else (self.width - 24)
            max_banner_w = max(220, right_edge - left_edge)
            if self.font_lg.size(self.banner_text)[0] <= max_banner_w:
                b_font = self.font_lg
            elif self.font_md.size(self.banner_text)[0] <= max_banner_w:
                b_font = self.font_md
            else:
                b_font = self.font_sm
            lbl = b_font.render(self.banner_text, True, self.banner_color)
            shd = b_font.render(self.banner_text, True, (12, 10, 14))
            center_zone_x = left_edge + (right_edge - left_edge) // 2
            bx = center_zone_x - lbl.get_width() // 2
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

        # 7. Adaptive HD Bottom 23-Spell Unlimited Strip (2 sleek rows of 12 cards)
        if self.show_hotbar and not self.manual.is_open:
            all_spells = list(SPELLS_BY_GESTURE.items())
            cols = 12
            gx, gy = 5, 5
            cw = max(78, min(142, (self.width - 24 - (cols - 1) * gx) // cols))
            ch = 36
            start_x = (self.width - (cols * cw + (cols - 1) * gx)) // 2
            base_y = self.height - (ch * 2 + gy + 10)
            for idx, (gest, sp) in enumerate(all_spells):
                cx = start_x + (idx % cols) * (cw + gx)
                cy = base_y + (idx // cols) * (ch + gy)
                is_act = active_gesture == gest
                sp_rgb = bgr_to_rgb(sp.color_bgr)
                cd = self.cooldowns[gest]
                pygame.draw.rect(surf, (48, 36, 22, 238) if is_act else (24, 18, 14, 198), (cx, cy, cw, ch), border_radius=7)
                if cd > 0.0:
                    cd_w = int(cw * min(1.0, cd / max(0.1, sp.cooldown)))
                    pygame.draw.rect(surf, (10, 8, 8, 185), (cx, cy, cd_w, ch), border_radius=7)
                b_c = sp_rgb if is_act else ((215, 155, 55) if sp.is_chargeable else ((165, 118, 55) if sp.is_two_handed else (105, 88, 62)))
                pygame.draw.rect(surf, (*b_c, 245), (cx, cy, cw, ch), 2 if is_act else 1, border_radius=7)
                star_mark = "+" if sp.is_chargeable else ""
                surf.blit(self.font_xs.render(f"[{sp.key_hint}]{star_mark} {sp.spell_name}"[:16], True, sp_rgb), (cx + 4, cy + 2))
                sub = f"CD {cd:.1f}s" if cd > 0.0 else ("HOLD CHARGE" if sp.is_chargeable else ("2H FUSION" if sp.is_two_handed else sp.gesture_label[:13]))
                surf.blit(self.font_xs.render(sub, True, (228, 218, 195)), (cx + 4, cy + 18))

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

        self._upload_hud_texture()

    def _upload_hud_texture(self) -> None:
        if self._hud_direct_upload:
            self.hud_tex.setRamImage(self.hud_surface.get_buffer())
        else:
            self.hud_tex.setRamImage(pygame.image.tobytes(self.hud_surface, "BGRA", True))

    def _frame_task(self, task) -> int:
        dt = ClockObject.getGlobalClock().getDt()

        key_gesture = GestureType.NONE
        for k_str, gest in PANDA_KEY_TO_GESTURE.items():
            if k_str in self.held_keys:
                key_gesture = gest
                break

        cam_state = self.cam_worker.get_state()
        if self._casting_from_camera and not cam_state.camera_active:
            # A camera outage is not an intentional release of a charged spell.
            self.charging_gesture = GestureType.NONE
            self.charge_elapsed = 0.0
            self._casting_from_camera = False

        mouse_norm = self.smooth_aim_norm
        if self.base.mouseWatcherNode.hasMouse():
            mp = self.base.mouseWatcherNode.getMouse()
            mouse_norm = (mp.x * 0.5 + 0.5, 0.5 - mp.y * 0.5)
            if self.slash_draw_start is not None:
                self.slash_draw_cur = mouse_norm

        if key_gesture != GestureType.NONE:
            active_gesture = key_gesture
            using_cam = bool(cam_state.camera_active and cam_state.hands)
            aim_norm = cam_state.norm_aim if using_cam else mouse_norm
            h_vel = cam_state.hand_velocity if using_cam else None
            h_spd = cam_state.hand_speed if using_cam else None
            tracked = True
        elif cam_state.camera_active and cam_state.hands:
            active_gesture = cam_state.resolved_gesture
            # Kinetic Hand Motion Skills from game_web:
            # 1) Pushing Open Palm rapidly toward webcam -> Force Push!
            if active_gesture == GestureType.OPEN_PALM and cam_state.palm_growth > 1.35:
                active_gesture = GestureType.FORCE_PUSH
            # 2) Slamming Fist rapidly downward -> Arcane Meteor!
            elif active_gesture == GestureType.FIST and cam_state.hand_velocity[1] > 1.85:
                active_gesture = GestureType.ARCANE_METEOR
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
        if not self.manual.is_open and not self.game_over:
            self._casting_from_camera = (
                self.charging_gesture != GestureType.NONE and key_gesture == GestureType.NONE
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
    width: int = 1600,
    height: int = 900,
    force_demo: bool = False,
) -> None:
    app = Panda3DMageDuelApp(
        width=width,
        height=height,
        camera_index=camera_index,
        force_demo=force_demo,
        headless=False,
        enable_audio=True,
        spawn_enemies=False,
    )
    app.run()
