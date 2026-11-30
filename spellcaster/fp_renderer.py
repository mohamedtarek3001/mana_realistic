"""First-person pseudo-3D fantasy arena renderer, animated monsters, mage hands, and spell animations."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, List, Optional, Sequence, Tuple

import pygame

from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellSpec

RGB = Tuple[int, int, int]


def bgr_to_rgb(color_bgr: Tuple[int, int, int]) -> RGB:
    return (color_bgr[2], color_bgr[1], color_bgr[0])


def clamp_rgb(r: float, g: float, b: float) -> RGB:
    return (
        max(0, min(255, int(round(r)))),
        max(0, min(255, int(round(g)))),
        max(0, min(255, int(round(b)))),
    )


class ArenaProjector:
    """Projects 3D medieval valley coordinates `(lane_x, height_y, depth_z)` with hill topography & camera parallax."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.base_horizon_y = int(height * 0.35)
        self.horizon_y = self.base_horizon_y
        self.floor_span = height - self.base_horizon_y - 24
        self.half_corridor_px = width * 0.62
        self.cam_yaw: float = 0.0    # -1..+1 horizontal camera parallax look
        self.cam_pitch: float = 0.0  # -1..+1 vertical camera pitch look

    def set_camera_look(self, yaw: float, pitch: float) -> None:
        self.cam_yaw = max(-1.0, min(1.0, yaw))
        self.cam_pitch = max(-1.0, min(1.0, pitch))
        self.horizon_y = self.base_horizon_y + int(round(-self.cam_pitch * 28.0))
        self.floor_span = self.height - self.horizon_y - 20

    @staticmethod
    def road_center(depth_z: float) -> float:
        """Gentle S-curve of the medieval King's Road winding into the hills."""
        return 0.13 * math.sin(depth_z * 4.1 - 0.3)

    @classmethod
    def terrain_elevation(cls, lane_x: float, depth_z: float) -> float:
        """Height of the rolling grassy hillsides rising on either side of the valley road."""
        rc = cls.road_center(depth_z)
        dist_from_road = abs(lane_x - rc)
        if dist_from_road <= 0.34:
            return 0.0
        slope = dist_from_road - 0.34
        undulation = 0.04 * math.sin(depth_z * 9.0 + lane_x * 3.5)
        return min(0.85, (slope ** 1.32) * 0.58 + max(0.0, undulation * slope))

    def project(
        self,
        lane_x: float,
        height_y: float,
        depth_z: float,
        include_terrain: bool = True,
    ) -> Tuple[int, int, float]:
        """
        `lane_x`: -1.4 (left hillside) .. +1.4 (right hillside)
        `height_y`: height above ground surface
        `depth_z`: 0.0 (player foreground) .. 1.0 (far valley pass)
        """
        z = max(0.0, min(1.25, depth_z))
        persp = 1.0 / (1.0 + z * 3.0)
        min_p = 1.0 / 4.0
        norm_p = (persp - min_p) / (1.0 - min_p)

        ground_h = self.terrain_elevation(lane_x, z) if include_terrain else 0.0
        total_h = height_y + ground_h

        # Parallax camera yaw shifts near objects more than distant horizon
        yaw_px = -self.cam_yaw * (55.0 + 135.0 * persp)
        sx = self.width * 0.5 + yaw_px + lane_x * self.half_corridor_px * persp
        floor_y = self.horizon_y + norm_p * self.floor_span
        sy = floor_y - total_h * 295.0 * persp
        return int(round(sx)), int(round(sy)), persp

    def screen_to_arena(self, px: int, py: int) -> Tuple[float, float]:
        """Convert 2D aim reticle `(px, py)` into `(lane_x, depth_z)` accounting for camera look."""
        min_p = 1.0 / 4.0
        norm_p = (py - self.horizon_y) / max(1.0, float(self.floor_span))
        norm_p = max(0.05, min(0.96, norm_p))
        persp = min_p + norm_p * (1.0 - min_p)
        depth_z = max(0.07, min(0.96, (1.0 / persp - 1.0) / 3.0))
        yaw_px = -self.cam_yaw * (55.0 + 135.0 * persp)
        lane_x = (px - self.width * 0.5 - yaw_px) / max(1.0, self.half_corridor_px * persp)
        lane_x = max(-1.18, min(1.18, lane_x))
        return lane_x, depth_z


@dataclass
class Monster3D:
    kind: str  # "imp", "specter", "golem", "beholder"
    name: str
    lane_x: float
    z: float
    hp: float
    max_hp: float
    speed_z: float
    strafe_amp: float
    strafe_freq: float
    base_radius: int
    color_rgb: RGB
    attack_damage: float
    score_value: int
    anim_phase: float = 0.0
    frozen_timer: float = 0.0
    hit_flash: float = 0.0
    attack_cooldown: float = 1.2


@dataclass
class Spark3D:
    lane_x: float
    height_y: float
    z: float
    vx: float
    vy: float
    vz: float
    color_rgb: RGB
    size: float
    life: float
    max_life: float


@dataclass
class TerrainScar:
    """Persistent environmental ground scar left by spells on the medieval road & hills."""

    kind: str  # "crater", "scorch", "frost", "bloom", "void_rift"
    lane_x: float
    z: float
    radius: float
    life: float = 22.0
    max_life: float = 22.0
    seed: int = 0


@dataclass
class EnvProp3D:
    """Interactive & destructible 3D medieval environmental object on the hillsides/road."""

    kind: str  # "oak_tree", "pine_tree", "powder_barrel", "herald_banner", "stone_ruin"
    lane_x: float
    z: float
    hp: float
    max_hp: float
    destroyed: bool = False
    burn_timer: float = 0.0
    frost_timer: float = 0.0
    bloom_timer: float = 0.0
    sway_kick: float = 0.0
    seed: int = 0


@dataclass
class ActiveSpellAnim:
    """Multi-stage animated spell effect in 3D arena + foreground space."""

    gesture: GestureType
    color_rgb: RGB
    origin_screen: Tuple[int, int]
    target_lane_x: float
    target_z: float
    duration: float
    elapsed: float = 0.0
    impact_triggered: bool = False
    chain_targets: List[Tuple[float, float, float]] = field(default_factory=list)
    on_impact: Optional[Callable[[], None]] = None


def create_glow_circle(radius: int, color_rgb: RGB, alpha_scale: float = 1.0) -> pygame.Surface:
    """Create a soft radial additive-ready glow surface."""
    radius = max(4, radius)
    surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    layers = 5
    for i in range(layers, 0, -1):
        frac = i / layers
        r = max(2, int(round(radius * frac)))
        intensity = ((1.0 - frac * 0.75) ** 1.6) * alpha_scale
        col = clamp_rgb(color_rgb[0] * intensity, color_rgb[1] * intensity, color_rgb[2] * intensity)
        pygame.draw.circle(surf, (*col, 255), (radius, radius), r)
    return surf


class FirstPersonArenaRenderer:
    """Renders the pseudo-3D fantasy battle corridor, animated monsters, spell FX, and mage hands."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.proj = ArenaProjector(width, height)
        self.rng = random.Random(77)

        self._sky_surface = self._build_sky_backdrop()
        self._glow_cache: dict = {}
        self._ambient_motes: List[Tuple[float, float, float, float]] = [
            (
                self.rng.uniform(-1.15, 1.15),
                self.rng.uniform(0.06, 0.78),
                self.rng.uniform(0.06, 0.94),
                self.rng.uniform(0.55, 1.45),
            )
            for _ in range(38)
        ]
        self._clouds: List[Tuple[float, int, int, int]] = [
            (self.rng.uniform(0.0, 1.0), self.rng.randint(24, max(40, self.proj.base_horizon_y - 95)), self.rng.randint(110, 210), self.rng.randint(26, 46))
            for _ in range(7)
        ]

    def _get_glow(self, radius: int, color_rgb: RGB) -> pygame.Surface:
        quant_r = max(6, (radius // 6) * 6)
        key = (quant_r, color_rgb)
        if key not in self._glow_cache:
            if len(self._glow_cache) > 180:
                self._glow_cache.clear()
            self._glow_cache[key] = create_glow_circle(quant_r, color_rgb)
        return self._glow_cache[key]

    def _blit_additive_glow(self, target: pygame.Surface, cx: int, cy: int, radius: int, color_rgb: RGB) -> None:
        glow = self._get_glow(radius, color_rgb)
        target.blit(glow, (cx - glow.get_width() // 2, cy - glow.get_height() // 2), special_flags=pygame.BLEND_RGB_ADD)

    def _build_sky_backdrop(self) -> pygame.Surface:
        """Pre-render a vibrant golden-hour medieval sky gradient."""
        surf = pygame.Surface((self.width, self.height))
        sky_h = int(self.height * 0.46)

        for y in range(sky_h):
            t = y / max(1, sky_h - 1)
            if t < 0.52:
                k = t / 0.52
                r = int(24 + 46 * k)
                g = int(98 + 78 * k)
                b = int(212 + 28 * k)
            else:
                k = (t - 0.52) / 0.48
                r = int(70 + 185 * (k ** 0.85))
                g = int(176 + 38 * (1.0 - abs(k - 0.45)))
                b = int(240 - 115 * k)
            pygame.draw.line(surf, clamp_rgb(r, g, b), (0, y), (self.width, y))

        # Fill lower fallback with rich meadow green
        pygame.draw.rect(surf, (46, 128, 56), (0, sky_h, self.width, self.height - sky_h))
        return surf

    def draw_arena_background(self, screen: pygame.Surface, time_sec: float) -> None:
        """Render vibrant golden-hour sky, parallax hills, medieval castle, windmill, and 3D valley road."""
        pitch_shift = self.proj.horizon_y - self.proj.base_horizon_y
        screen.blit(self._sky_surface, (0, pitch_shift))
        if pitch_shift > 0:
            pygame.draw.rect(screen, (24, 98, 212), (0, 0, self.width, pitch_shift))

        hy = self.proj.horizon_y
        yaw = self.proj.cam_yaw

        # 1. Radiant Sun + Golden God-Rays over the distant highland valley
        sun_x = int(self.width * 0.52 - yaw * 32)
        sun_y = hy - 52
        self._blit_additive_glow(screen, sun_x, sun_y, 135, (255, 195, 85))
        pygame.draw.circle(screen, (255, 246, 205), (sun_x, sun_y), 36)

        ray_surf = pygame.Surface((self.width, hy + 40), pygame.SRCALPHA)
        for r_idx in range(-2, 3):
            spread = r_idx * 145 + int(math.sin(time_sec * 0.5 + r_idx) * 18)
            pts = [
                (sun_x - 16, sun_y),
                (sun_x + 16, sun_y),
                (sun_x + spread + 95, hy + 38),
                (sun_x + spread - 95, hy + 38),
            ]
            pygame.draw.polygon(ray_surf, (255, 230, 145, 22), pts)
        screen.blit(ray_surf, (0, 0))

        # 2. Sunlit Drifting Clouds
        for c_norm, cy_base, cw, ch in self._clouds:
            cx = int(((c_norm + time_sec * 0.008) % 1.25 - 0.12) * self.width - yaw * 24)
            cy = cy_base + pitch_shift // 2
            pygame.draw.ellipse(screen, (255, 248, 236), (cx, cy, cw, ch))
            pygame.draw.ellipse(screen, (255, 224, 185), (cx + 12, cy + ch // 3, int(cw * 0.85), int(ch * 0.78)))
            pygame.draw.ellipse(screen, (255, 252, 245), (cx + cw // 5, cy - ch // 3, int(cw * 0.58), ch))

        # Soaring medieval hawks/falcons in distance
        for b_i in range(4):
            bx = int(self.width * 0.30 + b_i * 75 + math.sin(time_sec * 0.7 + b_i) * 45 - yaw * 35)
            by = hy - 98 - b_i * 12 + int(math.cos(time_sec * 1.4 + b_i) * 6)
            flap = int(math.sin(time_sec * 7.5 + b_i * 1.4) * 5)
            pygame.draw.lines(screen, (62, 52, 74), False, [(bx - 9, by - flap), (bx, by), (bx + 9, by - flap)], 2)

        # 3. Parallax Layer 1: Distant Misty Blue-Violet Highland Peaks
        p1_shift = -yaw * 42.0
        peaks = [(0, hy + 12)]
        for i in range(-2, 21):
            px = int(i * (self.width / 16.0) + p1_shift)
            h_val = 46 + 42 * abs(math.sin(i * 0.85 + 0.4)) + 22 * math.cos(i * 1.7)
            # Carve scenic pass near center
            valley_dip = 0.45 + 0.55 * min(1.0, abs((px - self.width * 0.5) / (self.width * 0.35)))
            peaks.append((px, hy - int(h_val * valley_dip)))
        peaks.append((self.width, hy + 12))
        pygame.draw.polygon(screen, (108, 132, 182), peaks)

        # 4. Parallax Layer 2: Sunlit Emerald Ridge + Grand Medieval Hilltop Castle!
        p2_shift = -yaw * 74.0
        castle_x = int(self.width * 0.25 + p2_shift)
        castle_base_y = hy - 36
        self._draw_distant_castle(screen, castle_x, castle_base_y, time_sec)

        ridge2 = [(0, hy + 18)]
        for i in range(-2, 26):
            px = int(i * (self.width / 20.0) + p2_shift)
            rh = 24 + 26 * math.sin(i * 0.65 + 1.1) + 12 * math.cos(i * 1.3)
            dip = 0.30 + 0.70 * min(1.0, abs((px - self.width * 0.5) / (self.width * 0.28)))
            ridge2.append((px, hy - int(max(6, rh * dip))))
        ridge2.append((self.width, hy + 18))
        pygame.draw.polygon(screen, (64, 152, 86), ridge2)

        # 5. Parallax Layer 3: Near Rolling Meadow Hills + Spinning Medieval Windmill!
        p3_shift = -yaw * 108.0
        mill_x = int(self.width * 0.78 + p3_shift)
        mill_y = hy - 18
        self._draw_distant_windmill(screen, mill_x, mill_y, time_sec)

        ridge3 = [(0, hy + 26)]
        for i in range(-2, 26):
            px = int(i * (self.width / 20.0) + p3_shift)
            rh = 16 + 22 * math.cos(i * 0.75 + 0.3)
            dip = 0.18 + 0.82 * min(1.0, abs((px - self.width * 0.5) / (self.width * 0.24)))
            ridge3.append((px, hy - int(max(2, rh * dip))))
        ridge3.append((self.width, hy + 26))
        pygame.draw.polygon(screen, (78, 178, 74), ridge3)

        # 6. 3D Perspective Highland Valley Slopes & Winding Medieval Cobblestone Road
        bands = 26
        for b in range(bands):
            z_far = 1.0 - (b / bands)
            z_near = 1.0 - ((b + 1) / bands)

            # Alternate sunlit & rich emerald grass mow/contour bands for vivid depth perception
            stripe = (b % 2) == 0
            depth_fog = z_far * 0.32
            base_grass = (88, 186, 68) if stripe else (72, 166, 58)
            grass_col = clamp_rgb(
                base_grass[0] * (1.0 - depth_fog) + 150 * depth_fog,
                base_grass[1] * (1.0 - depth_fog) + 195 * depth_fog,
                base_grass[2] * (1.0 - depth_fog) + 145 * depth_fog,
            )

            # Sample hillside cross-section polygon from left ridge (-1.55) across road to right ridge (+1.55)
            samples = (-1.55, -1.10, -0.72, -0.40, 0.0, 0.40, 0.72, 1.10, 1.55)
            far_pts = [self.proj.project(lx, 0.0, z_far)[:2] for lx in samples]
            near_pts = [self.proj.project(lx, 0.0, z_near)[:2] for lx in reversed(samples)]
            poly = far_pts + near_pts
            pygame.draw.polygon(screen, grass_col, poly)

            # Winding Medieval Sandstone & Cobblestone King's Road
            rc_far = self.proj.road_center(z_far)
            rc_near = self.proj.road_center(z_near)
            rw = 0.34
            rl_f = self.proj.project(rc_far - rw, 0.0, z_far)[:2]
            rr_f = self.proj.project(rc_far + rw, 0.0, z_far)[:2]
            rr_n = self.proj.project(rc_near + rw, 0.0, z_near)[:2]
            rl_n = self.proj.project(rc_near - rw, 0.0, z_near)[:2]

            road_base = (168, 150, 122) if stripe else (154, 136, 110)
            road_col = clamp_rgb(
                road_base[0] * (1.0 - depth_fog * 0.6) + 175 * (depth_fog * 0.6),
                road_base[1] * (1.0 - depth_fog * 0.6) + 170 * (depth_fog * 0.6),
                road_base[2] * (1.0 - depth_fog * 0.6) + 150 * (depth_fog * 0.6),
            )
            pygame.draw.polygon(screen, road_col, [rl_f, rr_f, rr_n, rl_n])

            # Warm sandstone curbstones bordering the road
            curb_w = max(1, int((1.0 - z_near) * 5))
            pygame.draw.line(screen, (198, 182, 152), rl_f, rl_n, curb_w)
            pygame.draw.line(screen, (198, 182, 152), rr_f, rr_n, curb_w)

        # Distant Medieval Stone Gatehouse Arch at Valley Pass (z = 0.99)
        rc_gate = self.proj.road_center(0.98)
        gl_x, gl_y, gsc = self.proj.project(rc_gate - 0.36, 0.0, 0.98)
        gr_x, gr_y, _ = self.proj.project(rc_gate + 0.36, 0.0, 0.98)
        arch_h = max(18, int(105 * gsc))
        pygame.draw.rect(screen, (112, 106, 118), (gl_x - 8, gl_y - arch_h, 14, arch_h))
        pygame.draw.rect(screen, (112, 106, 118), (gr_x - 6, gr_y - arch_h, 14, arch_h))
        pygame.draw.arc(screen, (132, 124, 136), (gl_x - 4, gl_y - arch_h - 10, max(16, gr_x - gl_x + 8), 26), 0, math.pi, 5)

        # Sunlit golden pollen / fireflies drifting through the valley air
        for idx, (lx, hy_mote, mz, spd) in enumerate(self._ambient_motes):
            anim_y = (hy_mote + time_sec * 0.04 * spd) % 0.85
            anim_x = lx + 0.06 * math.sin(time_sec * spd + idx)
            px, py, sc = self.proj.project(anim_x, anim_y, mz)
            r = max(1, int(round(4.5 * sc)))
            pygame.draw.circle(screen, (255, 240, 145), (px, py), r)

    def _draw_distant_castle(self, screen: pygame.Surface, cx: int, base_y: int, time_sec: float) -> None:
        """Render medieval stone castle keep & fluttering royal pennants on the distant ridge."""
        stone = (126, 122, 138)
        shade = (94, 90, 108)
        roof = (168, 52, 58)
        # Main curtain wall & central keep
        pygame.draw.rect(screen, stone, (cx - 46, base_y - 34, 92, 42))
        pygame.draw.rect(screen, shade, (cx - 22, base_y - 62, 44, 66))
        # Left & right turrets + spire roofs
        for tx, th in ((cx - 48, 48), (cx + 34, 48), (cx - 8, 76)):
            pygame.draw.rect(screen, stone, (tx, base_y - th, 16, th + 6))
            pygame.draw.polygon(screen, roof, [(tx - 3, base_y - th), (tx + 8, base_y - th - 20), (tx + 19, base_y - th)])
            # Fluttering crimson pennant
            wave = int(math.sin(time_sec * 6.0 + tx) * 3)
            pygame.draw.polygon(
                screen,
                (235, 65, 70),
                [(tx + 8, base_y - th - 20), (tx + 22, base_y - th - 17 + wave), (tx + 8, base_y - th - 13)],
            )
        # Warm lit castle windows
        for wx in (cx - 10, cx + 6):
            pygame.draw.rect(screen, (255, 215, 110), (wx, base_y - 46, 5, 9))

    def _draw_distant_windmill(self, screen: pygame.Surface, mx: int, base_y: int, time_sec: float) -> None:
        """Render charming medieval timber windmill with rotating sails on the meadow hill."""
        pygame.draw.polygon(screen, (196, 182, 156), [(mx - 14, base_y + 8), (mx - 9, base_y - 34), (mx + 9, base_y - 34), (mx + 14, base_y + 8)])
        pygame.draw.polygon(screen, (142, 68, 44), [(mx - 12, base_y - 34), (mx, base_y - 48), (mx + 12, base_y - 34)])
        hub_x, hub_y = mx, base_y - 28
        for k in range(4):
            ang = time_sec * 1.35 + k * (math.pi / 2.0)
            ex = hub_x + int(math.cos(ang) * 28)
            ey = hub_y + int(math.sin(ang) * 28)
            pygame.draw.line(screen, (95, 62, 36), (hub_x, hub_y), (ex, ey), 3)
            px = hub_x + int(math.cos(ang + 0.18) * 24)
            py = hub_y + int(math.sin(ang + 0.18) * 24)
            pygame.draw.line(screen, (245, 238, 220), (hub_x, hub_y), (px, py), 2)

    def draw_terrain_scar(self, screen: pygame.Surface, scar: TerrainScar, time_sec: float) -> None:
        """Render persistent spell-caused environmental damage/growth on the 3D terrain."""
        sx, sy, sc = self.proj.project(scar.lane_x, 0.0, scar.z)
        fade = min(1.0, scar.life / min(4.0, scar.max_life))
        rx = max(8, int(round(scar.radius * 235 * sc)))
        ry = max(4, int(round(rx * 0.34)))

        scar_surf = pygame.Surface((rx * 2 + 12, ry * 2 + 16), pygame.SRCALPHA)
        cx, cy = rx + 6, ry + 8

        if scar.kind == "crater":
            pygame.draw.ellipse(scar_surf, (42, 32, 26, int(210 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2))
            pygame.draw.ellipse(scar_surf, (22, 16, 14, int(225 * fade)), (cx - int(rx * 0.72), cy - int(ry * 0.72), int(rx * 1.44), int(ry * 1.44)))
            pulse = 0.65 + 0.35 * math.sin(time_sec * 5.0 + scar.seed)
            pygame.draw.ellipse(
                scar_surf,
                (255, int(115 * pulse), 25, int(185 * fade)),
                (cx - int(rx * 0.42), cy - int(ry * 0.42), int(rx * 0.84), int(ry * 0.84)),
            )
            pygame.draw.ellipse(scar_surf, (92, 68, 52, int(200 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2), max(2, int(4 * sc)))
        elif scar.kind == "scorch":
            pygame.draw.ellipse(scar_surf, (28, 28, 34, int(180 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2))
            for k in range(5):
                ang = scar.seed + k * 1.25
                ex = cx + int(math.cos(ang) * rx * 0.95)
                ey = cy + int(math.sin(ang) * ry * 0.95)
                pygame.draw.line(scar_surf, (95, 220, 255, int(145 * fade)), (cx, cy), (ex, ey), 2)
        elif scar.kind == "frost":
            pygame.draw.ellipse(scar_surf, (175, 238, 255, int(165 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2))
            pygame.draw.ellipse(scar_surf, (238, 252, 255, int(215 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2), 2)
        elif scar.kind == "bloom":
            pygame.draw.ellipse(scar_surf, (62, 198, 78, int(165 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2))
            flower_rng = random.Random(scar.seed)
            palette = [(255, 95, 125), (255, 220, 75), (235, 135, 255), (255, 255, 255)]
            for _ in range(9):
                fx = cx + flower_rng.randint(-int(rx * 0.75), int(rx * 0.75))
                fy = cy + flower_rng.randint(-int(ry * 0.70), int(ry * 0.70))
                fc = palette[flower_rng.randint(0, len(palette) - 1)]
                pygame.draw.circle(scar_surf, (*fc, int(235 * fade)), (fx, fy), max(2, int(4 * sc)))
        else:  # "void_rift"
            pygame.draw.ellipse(scar_surf, (24, 6, 38, int(220 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2))
            pygame.draw.ellipse(scar_surf, (215, 75, 250, int(210 * fade)), (cx - rx, cy - ry, rx * 2, ry * 2), 2)

        screen.blit(scar_surf, (sx - cx, sy - cy))

    def draw_env_prop_3d(self, screen: pygame.Surface, prop: EnvProp3D, time_sec: float) -> None:
        """Render interactive 3D medieval trees, explosive barrels, banners, and stone ruins."""
        sx, sy, sc = self.proj.project(prop.lane_x, 0.0, prop.z)
        wind = math.sin(time_sec * 2.4 + prop.seed) * 5.0 * sc + math.sin(time_sec * 14.0) * prop.sway_kick * 14.0 * sc

        if prop.kind in ("oak_tree", "pine_tree"):
            trunk_h = max(10, int((78 if prop.kind == "oak_tree" else 92) * sc))
            trunk_w = max(4, int(16 * sc))
            if prop.destroyed:
                # Charred smoking stump after heavy fire/meteor destruction
                stump_h = max(6, trunk_h // 3)
                pygame.draw.rect(screen, (38, 30, 28), (sx - trunk_w // 2, sy - stump_h, trunk_w, stump_h))
                pygame.draw.ellipse(screen, (72, 48, 36), (sx - trunk_w // 2, sy - stump_h - 3, trunk_w, 6))
                return

            trunk_col = (45, 36, 32) if prop.burn_timer > 0 else (104, 68, 40)
            top_x = sx + int(wind)
            pygame.draw.polygon(
                screen,
                trunk_col,
                [
                    (sx - trunk_w // 2, sy),
                    (top_x - max(2, trunk_w // 3), sy - trunk_h),
                    (top_x + max(2, trunk_w // 3), sy - trunk_h),
                    (sx + trunk_w // 2, sy),
                ],
            )

            if prop.frost_timer > 0:
                leaf_dark, leaf_mid, leaf_hi = (115, 185, 215), (165, 225, 248), (230, 250, 255)
            elif prop.burn_timer > 0:
                leaf_dark, leaf_mid, leaf_hi = (78, 42, 28), (165, 72, 28), (245, 135, 38)
            else:
                leaf_dark, leaf_mid, leaf_hi = (36, 118, 46), (56, 158, 62), (96, 202, 78)

            if prop.kind == "oak_tree":
                cr = max(10, int(48 * sc))
                cy = sy - trunk_h - int(cr * 0.35)
                pygame.draw.circle(screen, leaf_dark, (top_x - int(cr * 0.45), cy + int(cr * 0.15)), int(cr * 0.78))
                pygame.draw.circle(screen, leaf_dark, (top_x + int(cr * 0.45), cy + int(cr * 0.15)), int(cr * 0.78))
                pygame.draw.circle(screen, leaf_mid, (top_x, cy - int(cr * 0.15)), cr)
                pygame.draw.circle(screen, leaf_hi, (top_x - int(cr * 0.2), cy - int(cr * 0.35)), int(cr * 0.62))
                if prop.bloom_timer > 0:
                    for b_i in range(4):
                        bx = top_x + int(math.cos(b_i * 1.7 + prop.seed) * cr * 0.55)
                        by = cy + int(math.sin(b_i * 1.7 + prop.seed) * cr * 0.45)
                        pygame.draw.circle(screen, (255, 165, 205), (bx, by), max(2, int(5 * sc)))
            else:
                for tier in range(3):
                    tw = max(8, int((52 - tier * 12) * sc))
                    th = max(10, int(46 * sc))
                    base_ty = sy - int(trunk_h * (0.42 + tier * 0.28))
                    pygame.draw.polygon(
                        screen,
                        leaf_mid if tier < 2 else leaf_hi,
                        [(top_x, base_ty - th), (top_x - tw, base_ty), (top_x + tw, base_ty)],
                    )

            if prop.burn_timer > 0:
                flick = int(math.sin(time_sec * 16.0 + prop.seed) * 6 * sc)
                self._blit_additive_glow(screen, top_x, sy - trunk_h, max(12, int(58 * sc)), (255, 115, 25))
                pygame.draw.circle(screen, (255, 205, 65), (top_x + flick, sy - trunk_h - int(12 * sc)), max(4, int(14 * sc)))

        elif prop.kind == "powder_barrel":
            if prop.destroyed:
                # Shattered barrel planks
                for k in (-1, 0, 1):
                    pygame.draw.line(
                        screen,
                        (92, 58, 32),
                        (sx + int(k * 14 * sc), sy),
                        (sx + int((k * 22 + 8) * sc), sy - max(2, int(5 * sc))),
                        max(2, int(4 * sc)),
                    )
                return
            bw = max(8, int(30 * sc))
            bh = max(10, int(38 * sc))
            rect = pygame.Rect(sx - bw // 2, sy - bh, bw, bh)
            pygame.draw.rect(screen, (138, 84, 42), rect, border_radius=max(2, int(6 * sc)))
            pygame.draw.rect(screen, (62, 64, 72), (sx - bw // 2, sy - int(bh * 0.75), bw, max(2, int(4 * sc))))
            pygame.draw.rect(screen, (62, 64, 72), (sx - bw // 2, sy - int(bh * 0.32), bw, max(2, int(4 * sc))))
            # Crimson explosive hazard glyph on barrel
            pygame.draw.circle(screen, (235, 68, 48), (sx, sy - bh // 2), max(2, int(5 * sc)))

        elif prop.kind == "herald_banner":
            pole_h = max(14, int(102 * sc))
            if prop.destroyed:
                pygame.draw.line(screen, (95, 72, 48), (sx, sy), (sx + int(22 * sc), sy - int(12 * sc)), max(2, int(4 * sc)))
                return
            pygame.draw.line(screen, (115, 88, 54), (sx, sy), (sx, sy - pole_h), max(2, int(4 * sc)))
            pygame.draw.circle(screen, (235, 195, 70), (sx, sy - pole_h), max(2, int(5 * sc)))
            fw = max(8, int(34 * sc))
            fh = max(10, int(44 * sc))
            flutter = int(math.sin(time_sec * 7.0 + prop.seed) * 6 * sc + wind)
            cloth_col = (210, 42, 52) if prop.burn_timer <= 0 else (245, 120, 32)
            banner_pts = [
                (sx, sy - pole_h + 4),
                (sx + fw + flutter, sy - pole_h + int(8 * sc)),
                (sx + int(fw * 0.75) + flutter, sy - pole_h + fh // 2),
                (sx + fw + flutter, sy - pole_h + fh),
                (sx, sy - pole_h + fh - 4),
            ]
            pygame.draw.polygon(screen, cloth_col, banner_pts)
            pygame.draw.polygon(screen, (245, 205, 78), banner_pts, max(1, int(2 * sc)))

        else:  # "stone_ruin"
            pw = max(10, int(38 * sc))
            ph = max(12, int((26 if prop.destroyed else 76) * sc))
            rect = pygame.Rect(sx - pw // 2, sy - ph, pw, ph)
            col = (135, 195, 225) if prop.frost_timer > 0 else (132, 134, 142)
            pygame.draw.rect(screen, col, rect, border_radius=max(2, int(4 * sc)))
            pygame.draw.rect(screen, (88, 128, 76), (sx - pw // 2, sy - int(ph * 0.28), pw, int(ph * 0.28)))
            if not prop.destroyed:
                pygame.draw.circle(screen, (95, 210, 245), (sx, sy - int(ph * 0.62)), max(2, int(5 * sc)))

    def draw_foreground_foliage(self, screen: pygame.Surface, time_sec: float) -> None:
        """Draw vibrant swaying foreground meadow grass & wildflowers for depth framing."""
        yaw_px = int(-self.proj.cam_yaw * 35)
        clusters = [
            (38, (46, 148, 52), (255, 95, 115)),
            (92, (58, 168, 60), (255, 215, 70)),
            (150, (42, 138, 48), None),
            (self.width - 155, (44, 142, 50), (195, 125, 255)),
            (self.width - 96, (58, 168, 60), (255, 215, 70)),
            (self.width - 42, (46, 148, 52), (255, 95, 115)),
        ]
        for base_x, blade_col, flower_col in clusters:
            bx = base_x + yaw_px
            by = self.height
            for k in (-2, -1, 0, 1, 2):
                sway = int(math.sin(time_sec * 3.1 + base_x * 0.05 + k) * 9) + k * 11
                bh = 58 + (2 - abs(k)) * 16
                pygame.draw.line(screen, blade_col, (bx + k * 5, by), (bx + sway, by - bh), 4)
            if flower_col is not None:
                sway0 = int(math.sin(time_sec * 3.1 + base_x * 0.05) * 9)
                pygame.draw.circle(screen, flower_col, (bx + sway0, by - 76), 6)
                pygame.draw.circle(screen, (255, 245, 160), (bx + sway0, by - 76), 2)

    def draw_monster_3d(self, screen: pygame.Surface, monster: Monster3D, time_sec: float) -> Tuple[int, int, int]:
        """Render an animated monster in 3D perspective. Returns `(cx, cy, pixel_radius)` for hit UI."""
        bob = 0.04 * math.sin(time_sec * 5.5 + monster.anim_phase)
        if monster.kind == "golem":
            bob = 0.025 * abs(math.sin(time_sec * 4.2 + monster.anim_phase))

        sx, floor_y, sc = self.proj.project(monster.lane_x, 0.0, monster.z)
        rad = max(10, int(round(monster.base_radius * sc * 1.45)))
        cy = floor_y - int(round((monster.base_radius * 1.15) * sc)) - int(round(bob * 240 * sc))

        # Floor shadow
        shadow_w = int(rad * 1.6)
        shadow_h = max(4, int(rad * 0.42))
        shadow_surf = pygame.Surface((shadow_w * 2, shadow_h * 2), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow_surf, (8, 6, 16, 150), (0, 0, shadow_w * 2, shadow_h * 2))
        screen.blit(shadow_surf, (sx - shadow_w, floor_y - shadow_h))

        body_col = (255, 255, 255) if monster.hit_flash > 0 else monster.color_rgb

        if monster.kind == "imp":
            # Animated flapping bat wings
            flap = math.sin(time_sec * 13.0 + monster.anim_phase) * rad * 0.75
            for side in (-1, 1):
                wing_pts = [
                    (sx + side * int(rad * 0.3), cy),
                    (sx + side * int(rad * 1.65), cy - int(rad * 0.55 + flap)),
                    (sx + side * int(rad * 1.25), cy + int(rad * 0.35 - flap * 0.4)),
                ]
                pygame.draw.polygon(screen, (135, 30, 45), wing_pts)
                pygame.draw.polygon(screen, (230, 80, 60), wing_pts, max(1, int(2 * sc)))

            self._blit_additive_glow(screen, sx, cy, int(rad * 1.3), (255, 95, 30))
            pygame.draw.circle(screen, body_col, (sx, cy), rad)
            # Horns
            for side in (-1, 1):
                pygame.draw.polygon(
                    screen,
                    (60, 20, 25),
                    [
                        (sx + side * int(rad * 0.35), cy - int(rad * 0.75)),
                        (sx + side * int(rad * 0.75), cy - int(rad * 1.45)),
                        (sx + side * int(rad * 0.65), cy - int(rad * 0.55)),
                    ],
                )
            # Glowing eyes
            eye_off = max(3, int(rad * 0.34))
            eye_r = max(2, int(rad * 0.18))
            pygame.draw.circle(screen, (255, 245, 90), (sx - eye_off, cy - int(rad * 0.1)), eye_r)
            pygame.draw.circle(screen, (255, 245, 90), (sx + eye_off, cy - int(rad * 0.1)), eye_r)

        elif monster.kind == "specter":
            # Swaying tattered cloak + orbiting lightning spheres
            sway = int(math.sin(time_sec * 6.0 + monster.anim_phase) * rad * 0.35)
            cloak_pts = [
                (sx, cy - int(rad * 1.15)),
                (sx + rad, cy + int(rad * 0.3)),
                (sx + int(rad * 0.7) + sway, cy + int(rad * 1.35)),
                (sx + sway // 2, cy + int(rad * 0.95)),
                (sx - int(rad * 0.7) + sway, cy + int(rad * 1.35)),
                (sx - rad, cy + int(rad * 0.3)),
            ]
            pygame.draw.polygon(screen, body_col if monster.hit_flash > 0 else (42, 55, 115), cloak_pts)
            pygame.draw.polygon(screen, (110, 215, 255), cloak_pts, max(1, int(2 * sc)))
            # Glowing hood face
            pygame.draw.circle(screen, (18, 22, 42), (sx, cy - int(rad * 0.25)), int(rad * 0.55))
            for side in (-1, 1):
                pygame.draw.circle(screen, (120, 245, 255), (sx + side * int(rad * 0.22), cy - int(rad * 0.28)), max(2, int(rad * 0.14)))
            # Orbiting plasma orbs
            for k in range(3):
                ang = time_sec * 4.5 + k * (2.0 * math.pi / 3.0)
                ox = sx + int(math.cos(ang) * rad * 1.35)
                oy = cy + int(math.sin(ang) * rad * 0.45)
                self._blit_additive_glow(screen, ox, oy, max(6, int(rad * 0.45)), (90, 220, 255))
                pygame.draw.circle(screen, (230, 255, 255), (ox, oy), max(2, int(rad * 0.16)))

        elif monster.kind == "golem":
            # Armored stone torso + swinging fists + magma core
            arm_swing = int(math.sin(time_sec * 4.2 + monster.anim_phase) * rad * 0.35)
            torso = pygame.Rect(sx - rad, cy - int(rad * 0.95), rad * 2, int(rad * 1.85))
            pygame.draw.rect(screen, body_col if monster.hit_flash > 0 else (78, 82, 98), torso, border_radius=max(4, int(8 * sc)))
            pygame.draw.rect(screen, (140, 148, 170), torso, max(2, int(3 * sc)), border_radius=max(4, int(8 * sc)))
            # Glowing magma rune on chest
            self._blit_additive_glow(screen, sx, cy, int(rad * 0.8), (255, 120, 40))
            pygame.draw.polygon(
                screen,
                (255, 195, 70),
                [(sx, cy - int(rad * 0.4)), (sx + int(rad * 0.35), cy), (sx, cy + int(rad * 0.4)), (sx - int(rad * 0.35), cy)],
            )
            # Swinging boulder fists
            for side, offset in ((-1, arm_swing), (1, -arm_swing)):
                fx = sx + side * int(rad * 1.32)
                fy = cy + int(rad * 0.2) + offset
                pygame.draw.circle(screen, (65, 70, 86), (fx, fy), int(rad * 0.48))
                pygame.draw.circle(screen, (255, 140, 55), (fx, fy), int(rad * 0.48), max(1, int(2 * sc)))
            # Visor eye
            pygame.draw.rect(screen, (255, 90, 40), (sx - int(rad * 0.45), cy - int(rad * 0.72), int(rad * 0.9), max(3, int(rad * 0.2))))

        else:  # "beholder"
            # Writhing tentacles + giant central tracking eye
            for t_idx in range(6):
                base_ang = (t_idx / 6.0) * math.pi * 2.0
                wiggle = math.sin(time_sec * 6.5 + t_idx * 1.3) * 0.35
                ang = base_ang + wiggle
                tx = sx + int(math.cos(ang) * rad * 1.65)
                ty = cy + int(math.sin(ang) * rad * 1.45)
                mx_pt = sx + int(math.cos(ang - 0.25) * rad * 0.95)
                my_pt = cy + int(math.sin(ang - 0.25) * rad * 0.95)
                pygame.draw.lines(screen, (145, 45, 165), False, [(sx, cy), (mx_pt, my_pt), (tx, ty)], max(2, int(5 * sc)))
                pygame.draw.circle(screen, (235, 110, 255), (tx, ty), max(2, int(rad * 0.18)))

            self._blit_additive_glow(screen, sx, cy, int(rad * 1.35), (210, 60, 235))
            pygame.draw.circle(screen, body_col if monster.hit_flash > 0 else (115, 32, 130), (sx, cy), rad)
            pygame.draw.circle(screen, (245, 240, 250), (sx, cy), int(rad * 0.56))
            pygame.draw.circle(screen, (220, 40, 145), (sx, cy), int(rad * 0.34))
            pygame.draw.circle(screen, (15, 5, 20), (sx, cy), int(rad * 0.17))

        # Frozen crystal encasement overlay
        if monster.frozen_timer > 0.0:
            ice_surf = pygame.Surface((rad * 3, rad * 3), pygame.SRCALPHA)
            ic = rad * 3 // 2
            prism = [
                (ic, ic - int(rad * 1.35)),
                (ic + int(rad * 1.15), ic - int(rad * 0.25)),
                (ic + int(rad * 0.85), ic + int(rad * 1.2)),
                (ic - int(rad * 0.85), ic + int(rad * 1.2)),
                (ic - int(rad * 1.15), ic - int(rad * 0.25)),
            ]
            pygame.draw.polygon(ice_surf, (130, 235, 255, 105), prism)
            pygame.draw.polygon(ice_surf, (220, 250, 255, 220), prism, 2)
            screen.blit(ice_surf, (sx - ic, cy - ic))

        # Depth-scaled overhead HP bar
        bar_w = max(36, int(rad * 2.1))
        bar_h = max(5, int(7 * sc))
        bx = sx - bar_w // 2
        by = cy - int(rad * 1.48) - 10
        hp_ratio = max(0.0, min(1.0, monster.hp / max(1.0, monster.max_hp)))
        pygame.draw.rect(screen, (22, 18, 32), (bx - 1, by - 1, bar_w + 2, bar_h + 2), border_radius=3)
        hp_col = (90, 235, 120) if hp_ratio > 0.45 else ((250, 190, 55) if hp_ratio > 0.22 else (245, 70, 75))
        pygame.draw.rect(screen, hp_col, (bx, by, int(bar_w * hp_ratio), bar_h), border_radius=2)

        return sx, cy, rad

    def draw_spell_animation(self, screen: pygame.Surface, anim: ActiveSpellAnim, time_sec: float) -> None:
        """Render multi-stage spell animations in 3D perspective with additive glow."""
        p = max(0.0, min(1.0, anim.elapsed / max(1e-4, anim.duration)))
        tx, ty, tsc = self.proj.project(anim.target_lane_x, 0.28, anim.target_z)
        fx_floor_x, fx_floor_y, _ = self.proj.project(anim.target_lane_x, 0.0, anim.target_z)
        ox, oy = anim.origin_screen

        if anim.gesture == GestureType.POINT:
            # Fireball: flies from staff crystal (0..0.42) then detonates in 3D explosion (0.42..1.0)
            split = 0.42
            if p < split:
                ft = p / split
                # Curved arc into depth
                cx = int(ox + (tx - ox) * ft)
                cy = int(oy + (ty - oy) * ft - math.sin(ft * math.pi) * 65.0)
                orb_r = max(10, int((38 * (1.0 - ft * 0.55))))
                # Volumetric fire trail
                for k in range(5, 0, -1):
                    trail_t = max(0.0, ft - k * 0.055)
                    trx = int(ox + (tx - ox) * trail_t)
                    try_ = int(oy + (ty - oy) * trail_t - math.sin(trail_t * math.pi) * 65.0)
                    tr_r = max(5, int(orb_r * (1.0 - k * 0.14)))
                    self._blit_additive_glow(screen, trx, try_, int(tr_r * 1.7), (255, 95, 20))
                self._blit_additive_glow(screen, cx, cy, int(orb_r * 2.2), (255, 130, 35))
                pygame.draw.circle(screen, (255, 165, 45), (cx, cy), orb_r)
                pygame.draw.circle(screen, (255, 250, 210), (cx, cy), max(4, orb_r // 2))
            else:
                et = (p - split) / (1.0 - split)
                max_r = max(28, int(190 * tsc))
                cur_r = max(8, int(max_r * (et ** 0.55)))
                fade = max(0.0, 1.0 - et)
                self._blit_additive_glow(screen, tx, ty, int(cur_r * 1.5), clamp_rgb(255 * fade, 115 * fade, 25 * fade))
                pygame.draw.circle(screen, clamp_rgb(255 * fade, 190 * fade, 70 * fade), (tx, ty), cur_r, max(2, int(6 * (1.0 - et * 0.7))))
                # Expanding ground fire ring
                ring_w = max(16, int(cur_r * 1.4))
                ring_h = max(6, int(cur_r * 0.42))
                pygame.draw.ellipse(screen, clamp_rgb(255 * fade, 120 * fade, 30 * fade), (fx_floor_x - ring_w, fx_floor_y - ring_h, ring_w * 2, ring_h * 2), 3)

        elif anim.gesture == GestureType.PEACE:
            # Chain Lightning: live multi-branch plasma bolts from wand through chain targets
            fade = max(0.15, 1.0 - p)
            nodes = [anim.origin_screen]
            if anim.chain_targets:
                for clx, chy, cz in anim.chain_targets:
                    nx, ny, _ = self.proj.project(clx, chy, cz)
                    nodes.append((nx, ny))
            else:
                nodes.append((tx, ty))

            for idx in range(len(nodes) - 1):
                a, b = nodes[idx], nodes[idx + 1]
                main_bolt = self._jagged_bolt_2d(a, b, segments=8, jitter=22.0 * (1.0 - idx * 0.15))
                # Outer cyan glow + crisp white core
                pygame.draw.lines(screen, clamp_rgb(60 * fade, 210 * fade, 255 * fade), False, main_bolt, 7)
                pygame.draw.lines(screen, (245, 255, 255), False, main_bolt, 2)
                # Secondary fork branch
                mid = main_bolt[len(main_bolt) // 2]
                fork_end = (mid[0] + self.rng.randint(-48, 48), mid[1] + self.rng.randint(-42, 42))
                fork = self._jagged_bolt_2d(mid, fork_end, segments=4, jitter=12.0)
                pygame.draw.lines(screen, clamp_rgb(90 * fade, 225 * fade, 255 * fade), False, fork, 2)
                self._blit_additive_glow(screen, b[0], b[1], 56, clamp_rgb(80 * fade, 220 * fade, 255 * fade))

        elif anim.gesture == GestureType.OPEN_PALM:
            # Arcane Shield: shimmering hexagonal energy matrix + advancing 3D force wave
            fade = math.sin(p * math.pi)
            hex_r = 38
            hex_surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            center_x, center_y = self.width // 2, int(self.height * 0.52)
            for row in range(-2, 3):
                for col_i in range(-4, 5):
                    hx = center_x + col_i * int(hex_r * 1.65) + (row % 2) * int(hex_r * 0.82)
                    hy_cell = center_y + row * int(hex_r * 1.42)
                    dist_norm = math.hypot(hx - center_x, hy_cell - center_y) / 360.0
                    wave = max(0.0, 1.0 - abs(p * 1.4 - dist_norm) * 2.8)
                    if wave > 0.05:
                        pts = [
                            (
                                hx + int(math.cos(math.radians(60 * k + 30)) * (hex_r - 3)),
                                hy_cell + int(math.sin(math.radians(60 * k + 30)) * (hex_r - 3)),
                            )
                            for k in range(6)
                        ]
                        alpha = int(155 * wave * fade)
                        pygame.draw.polygon(hex_surf, (70, 195, 255, alpha // 3), pts)
                        pygame.draw.polygon(hex_surf, (150, 235, 255, alpha), pts, 2)
            screen.blit(hex_surf, (0, 0))

            # Advancing floor repulsion wave
            wave_z = min(0.75, p * 0.75)
            wl, wy, _ = self.proj.project(-0.95, 0.0, wave_z)
            wr, _, _ = self.proj.project(0.95, 0.0, wave_z)
            pygame.draw.arc(screen, (110, 220, 255), (wl, wy - 28, max(20, wr - wl), 56), 0, math.pi, 4)

        elif anim.gesture == GestureType.FIST:
            # Meteor Slam: sky rift portal + falling blazing meteor (0..0.38) -> seismic crater shockwave (0.38..1.0)
            split = 0.38
            rift_x, rift_y, rsc = self.proj.project(anim.target_lane_x - 0.25, 1.25, anim.target_z)
            if p < split:
                mt = p / split
                # Sky portal
                rw, rh = max(24, int(120 * rsc)), max(10, int(36 * rsc))
                self._blit_additive_glow(screen, rift_x, rift_y, rw, (255, 95, 30))
                pygame.draw.ellipse(screen, (255, 180, 60), (rift_x - rw, rift_y - rh, rw * 2, rh * 2), 3)

                # Falling meteor boulder
                mx = int(rift_x + (fx_floor_x - rift_x) * mt)
                my = int(rift_y + (fx_floor_y - rift_y) * mt)
                mr = max(14, int(62 * tsc * (0.6 + 0.5 * mt)))
                self._blit_additive_glow(screen, mx, my, int(mr * 2.3), (255, 120, 30))
                pygame.draw.line(screen, (255, 150, 45), (rift_x, rift_y), (mx, my), max(4, mr // 2))
                pygame.draw.circle(screen, (95, 42, 25), (mx, my), mr)
                pygame.draw.circle(screen, (255, 205, 80), (mx, my), int(mr * 0.72), 4)
            else:
                et = (p - split) / (1.0 - split)
                fade = max(0.0, 1.0 - et)
                blast_w = max(24, int(290 * tsc * (et ** 0.5)))
                blast_h = max(10, int(blast_w * 0.34))
                self._blit_additive_glow(
                    screen,
                    fx_floor_x,
                    fx_floor_y - int(35 * tsc),
                    int(blast_w * 1.15),
                    clamp_rgb(255 * fade, 145 * fade, 35 * fade),
                )
                pygame.draw.ellipse(
                    screen,
                    clamp_rgb(255 * fade, 200 * fade, 75 * fade),
                    (fx_floor_x - blast_w, fx_floor_y - blast_h, blast_w * 2, blast_h * 2),
                    max(2, int(6 * fade)),
                )

        elif anim.gesture == GestureType.HORNS:
            # Frost Nova: sweeping ground frost ring + erupting crystalline ice spires
            grow = math.sin(min(1.0, p * 1.35) * math.pi) if p > 0.65 else min(1.0, p / 0.30)
            grow = max(0.0, grow)
            for idx in range(7):
                offset_lane = anim.target_lane_x + (idx - 3) * 0.16
                offset_z = max(0.08, min(0.95, anim.target_z + ((idx % 3) - 1) * 0.07))
                bx, by, sc = self.proj.project(offset_lane, 0.0, offset_z)
                spire_h = int((115 - abs(idx - 3) * 14) * sc * grow)
                spire_w = max(6, int(24 * sc))
                if spire_h > 4:
                    pts = [
                        (bx - spire_w, by),
                        (bx - int(spire_w * 0.35), by - spire_h),
                        (bx + int(spire_w * 0.15), by - int(spire_h * 0.85)),
                        (bx + spire_w, by),
                    ]
                    pygame.draw.polygon(screen, (135, 230, 255), pts)
                    pygame.draw.polygon(screen, (235, 252, 255), pts, 2)
                    self._blit_additive_glow(screen, bx, by - spire_h // 2, max(10, spire_w * 2), (90, 200, 255))

        elif anim.gesture == GestureType.THUMBS_UP:
            # Nature's Blessing: rising emerald-gold double helix & rune sparkles in foreground
            fade = math.sin(p * math.pi)
            for strand in (0, 1):
                pts = []
                for step in range(18):
                    st = step / 17.0
                    ang = time_sec * 6.0 + st * 7.5 + strand * math.pi
                    hx = int(self.width * 0.5 + math.cos(ang) * (240 * (1.0 - st * 0.35)))
                    hy_pt = int(self.height - 40 - st * (self.height * 0.68))
                    pts.append((hx, hy_pt))
                if len(pts) >= 2:
                    col = clamp_rgb(80 * fade, 245 * fade, 120 * fade) if strand == 0 else clamp_rgb(190 * fade, 255 * fade, 110 * fade)
                    pygame.draw.lines(screen, col, False, pts, 4)
                    for pt in pts[::3]:
                        self._blit_additive_glow(screen, pt[0], pt[1], 24, (70, 220, 100))

        elif anim.gesture == GestureType.SPIDER:
            # Void Singularity: spinning event horizon + spiral accretion arms + final collapse
            collapse = 1.0 if p < 0.85 else max(0.05, (1.0 - p) / 0.15)
            core_r = max(12, int(78 * tsc * collapse))
            self._blit_additive_glow(screen, tx, ty, int(core_r * 2.4), (195, 55, 235))

            # Spiral accretion arms
            for arm in range(4):
                arm_pts = []
                base_a = time_sec * 5.2 + arm * (math.pi / 2.0)
                for s in range(10):
                    frac = s / 9.0
                    rad = core_r * (0.4 + frac * 2.1)
                    ang = base_a + frac * 2.4
                    arm_pts.append((tx + int(math.cos(ang) * rad), ty + int(math.sin(ang) * rad * 0.62)))
                pygame.draw.lines(screen, (225, 95, 250), False, arm_pts, max(2, int(4 * tsc)))

            pygame.draw.circle(screen, (18, 4, 28), (tx, ty), core_r)
            pygame.draw.circle(screen, (245, 145, 255), (tx, ty), core_r, 3)

        elif anim.gesture == GestureType.L_SIGN:
            # Solar Lance: blinding celestial sunbeam piercing from crystal straight to horizon
            fade = math.sin(p * math.pi)
            beam_w = max(6, int(34 * fade))
            far_x, far_y, _ = self.proj.project(anim.target_lane_x, 0.22, 0.98)
            pygame.draw.line(screen, clamp_rgb(255 * fade, 195 * fade, 65 * fade), (ox, oy), (far_x, far_y), beam_w)
            pygame.draw.line(screen, (255, 255, 240), (ox, oy), (far_x, far_y), max(2, beam_w // 3))
            for step_t in (0.25, 0.55, 0.85):
                lx = int(ox + (far_x - ox) * step_t)
                ly = int(oy + (far_y - oy) * step_t)
                self._blit_additive_glow(screen, lx, ly, int(68 * fade), (255, 220, 90))
                pygame.draw.circle(screen, (255, 245, 185), (lx, ly), max(6, int(36 * (1.0 - step_t * 0.4) * fade)), 2)

        elif anim.gesture == GestureType.THREE_FINGERS:
            # Cyclone Tempest: towering 3D swirling whirlwind funnel sweeping forward
            fade = math.sin(min(1.0, p * 1.1) * math.pi) if p > 0.7 else min(1.0, p / 0.25)
            z_cur = min(0.95, anim.target_z * 0.5 + p * 0.48)
            base_x, base_y, sc = self.proj.project(anim.target_lane_x, 0.0, z_cur)
            rings = 15
            for r_i in range(rings):
                frac = r_i / (rings - 1)
                ry = base_y - int(frac * 290 * sc)
                wobble = int(math.sin(time_sec * 12.0 + r_i * 0.7) * 18 * sc)
                rw = max(10, int((22 + frac * 115) * sc * max(0.2, fade)))
                rh = max(4, int(rw * 0.28))
                col = clamp_rgb(130 + 95 * frac, 240, 195 + 55 * frac)
                pygame.draw.ellipse(screen, col, (base_x + wobble - rw, ry - rh, rw * 2, rh * 2), 2)
            self._blit_additive_glow(screen, base_x, base_y - int(120 * sc), max(18, int(95 * sc)), (120, 235, 200))

        elif anim.gesture == GestureType.SHAKA:
            # Arcane Missiles: 5 spiraling star-bolts curving along independent arcs
            targets = anim.chain_targets if anim.chain_targets else [
                (anim.target_lane_x + (k - 2) * 0.14, 0.28, max(0.12, min(0.92, anim.target_z + (k % 2) * 0.08)))
                for k in range(5)
            ]
            for idx, (mlx, mhy, mz) in enumerate(targets):
                end_x, end_y, _ = self.proj.project(mlx, mhy, mz)
                local_p = max(0.0, min(1.0, (p * 1.25) - idx * 0.06))
                if local_p <= 0.0:
                    continue
                arc_side = (-1 if idx % 2 == 0 else 1) * (65 + idx * 18)
                ctrl_x = (ox + end_x) * 0.5 + arc_side
                ctrl_y = min(oy, end_y) - 95 - idx * 14
                # Quadratic Bezier position
                inv = 1.0 - local_p
                bx = int(inv * inv * ox + 2 * inv * local_p * ctrl_x + local_p * local_p * end_x)
                by = int(inv * inv * oy + 2 * inv * local_p * ctrl_y + local_p * local_p * end_y)
                self._blit_additive_glow(screen, bx, by, 36 if local_p < 0.98 else 58, (235, 115, 255))
                pygame.draw.circle(screen, (255, 235, 255), (bx, by), 7 if local_p < 0.98 else 14)

        elif anim.gesture == GestureType.DUAL_PALM:
            # Tidal Tsunami (2-Hand Fusion): colossal translucent ocean wave crashing down the valley
            wave_z = min(0.96, 0.06 + p * 0.90)
            lx_w, ly_w, sc = self.proj.project(-1.25, 0.0, wave_z)
            rx_w, _, _ = self.proj.project(1.25, 0.0, wave_z)
            wave_h = max(28, int(195 * sc * math.sin(max(0.15, p) * math.pi)))
            span_w = max(40, rx_w - lx_w)
            ts_surf = pygame.Surface((span_w, wave_h + 28), pygame.SRCALPHA)
            pygame.draw.rect(ts_surf, (25, 145, 235, 155), (0, 18, span_w, wave_h), border_top_left_radius=24, border_top_right_radius=24)
            # Crashing white seafoam crests
            for crest_x in range(0, span_w, max(14, int(34 * sc))):
                bob_f = int(math.sin(time_sec * 11.0 + crest_x * 0.1) * 5)
                pygame.draw.circle(ts_surf, (235, 252, 255, 220), (crest_x, 18 + bob_f), max(6, int(18 * sc)))
            screen.blit(ts_surf, (lx_w, ly_w - wave_h - 10))

        elif anim.gesture == GestureType.DUAL_FIST:
            # Cataclysm Starfall (2-Hand Fusion): 6 staggered meteors raining across the valley
            sky_tint = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            sky_tint.fill((220, 65, 20, int(48 * math.sin(p * math.pi))))
            screen.blit(sky_tint, (0, 0))
            for m_i in range(6):
                lane_m = -0.75 + m_i * 0.30
                z_m = 0.22 + (m_i % 3) * 0.24
                mp = max(0.0, min(1.0, p * 1.45 - m_i * 0.09))
                if mp <= 0.0:
                    continue
                gx, gy, msc = self.proj.project(lane_m, 0.0, z_m)
                sx_m, sy_m = gx - int(180 * msc), gy - int(360 * msc)
                if mp < 0.55:
                    t_fall = mp / 0.55
                    cx_m = int(sx_m + (gx - sx_m) * t_fall)
                    cy_m = int(sy_m + (gy - sy_m) * t_fall)
                    mr = max(10, int(44 * msc))
                    self._blit_additive_glow(screen, cx_m, cy_m, mr * 2, (255, 115, 25))
                    pygame.draw.line(screen, (255, 175, 55), (sx_m, sy_m), (cx_m, cy_m), max(3, mr // 2))
                    pygame.draw.circle(screen, (255, 235, 150), (cx_m, cy_m), mr // 2)
                else:
                    t_exp = (mp - 0.55) / 0.45
                    rad_e = max(14, int(210 * msc * (t_exp ** 0.5)))
                    fade_e = 1.0 - t_exp
                    self._blit_additive_glow(screen, gx, gy, rad_e, clamp_rgb(255 * fade_e, 120 * fade_e, 30 * fade_e))
                    pygame.draw.ellipse(screen, clamp_rgb(255 * fade_e, 210 * fade_e, 80 * fade_e), (gx - rad_e, gy - rad_e // 3, rad_e * 2, (rad_e // 3) * 2), 3)

        elif anim.gesture == GestureType.DUAL_PEACE:
            # Heaven's Judgment (2-Hand Fusion): 5 sky-splitting divine lightning pillars
            fade = max(0.1, 1.0 - p)
            flash = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            flash.fill((95, 170, 255, int(55 * fade)))
            screen.blit(flash, (0, 0))
            for k in range(5):
                lane_l = -0.68 + k * 0.34
                z_l = 0.24 + (k % 2) * 0.32
                gx, gy, sc = self.proj.project(lane_l, 0.0, z_l)
                bolt = self._jagged_bolt_2d((gx + self.rng.randint(-28, 28), 0), (gx, gy), segments=9, jitter=24.0)
                pygame.draw.lines(screen, clamp_rgb(95 * fade, 225 * fade, 255 * fade), False, bolt, max(4, int(14 * sc)))
                pygame.draw.lines(screen, (255, 255, 255), False, bolt, max(2, int(5 * sc)))
                self._blit_additive_glow(screen, gx, gy, max(32, int(115 * sc)), (110, 235, 255))

        elif anim.gesture == GestureType.FIRESTORM_FUSION:
            # Dragon Firestorm (2-Hand Fusion): colossal spinning fire-tornado column
            fade = math.sin(p * math.pi)
            bx, by, sc = self.proj.project(anim.target_lane_x, 0.0, anim.target_z)
            self._blit_additive_glow(screen, bx, by - int(150 * sc), max(45, int(220 * sc * fade)), (255, 105, 25))
            for r_i in range(18):
                frac = r_i / 17.0
                ry = by - int(frac * 360 * sc)
                swirl = int(math.sin(time_sec * 15.0 + r_i * 0.6) * 24 * sc)
                rw = max(14, int((38 + frac * 140) * sc * max(0.25, fade)))
                rh = max(5, int(rw * 0.30))
                col = (255, int(110 + 130 * frac), int(30 + 80 * frac))
                pygame.draw.ellipse(screen, col, (bx + swirl - rw, ry - rh, rw * 2, rh * 2), 4)

        elif anim.gesture == GestureType.DUAL_HORNS:
            # Absolute Zero (2-Hand Fusion): diamond-dust blizzard + glacier monolith wall
            frost_veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            frost_veil.fill((175, 235, 255, int(68 * math.sin(p * math.pi))))
            screen.blit(frost_veil, (0, 0))
            grow = min(1.0, p / 0.28) * (1.0 if p < 0.75 else (1.0 - p) / 0.25)
            for idx in range(11):
                lx_i = -0.90 + idx * 0.18
                z_i = 0.28 + (idx % 3) * 0.18
                bx, by, sc = self.proj.project(lx_i, 0.0, z_i)
                sh = int((145 - (idx % 2) * 28) * sc * max(0.0, grow))
                sw = max(8, int(32 * sc))
                if sh > 6:
                    pts = [(bx - sw, by), (bx - sw // 3, by - sh), (bx + sw // 3, by - int(sh * 0.88)), (bx + sw, by)]
                    pygame.draw.polygon(screen, (155, 235, 255), pts)
                    pygame.draw.polygon(screen, (245, 255, 255), pts, 2)

        elif anim.gesture in (GestureType.DUAL_SPIDER, GestureType.STAR_PINCH, GestureType.SOLAR_SPIRIT):
            # Supernova Star / Solar Spirit Sun / Astral Hypernova
            if p < 0.36:
                ct = p / 0.36
                lh_origin = (int(self.width * 0.27), int(self.height * 0.78))
                pygame.draw.line(screen, (255, 195, 90), lh_origin, (tx, ty), 10)
                pygame.draw.line(screen, (110, 240, 255), (ox, oy), (tx, ty), 10)
                pygame.draw.line(screen, (255, 255, 255), lh_origin, (tx, ty), 3)
                pygame.draw.line(screen, (255, 255, 255), (ox, oy), (tx, ty), 3)
                core = max(14, int(92 * ct))
                self._blit_additive_glow(screen, tx, ty, core * 2, (255, 210, 120))
                pygame.draw.circle(screen, (255, 252, 220), (tx, ty), core // 2)
            else:
                st = (p - 0.36) / 0.64
                fade = 1.0 - st
                rad_main = int(max(30, self.width * 0.62 * (st ** 0.55)))
                self._blit_additive_glow(screen, tx, ty, min(320, rad_main), clamp_rgb(255 * fade, 210 * fade, 130 * fade))
                for off, ring_col in ((0, (255, 210, 95)), (-22, (95, 240, 255)), (-44, (255, 120, 245))):
                    rr = max(8, rad_main + off)
                    pygame.draw.circle(screen, clamp_rgb(ring_col[0] * fade, ring_col[1] * fade, ring_col[2] * fade), (tx, ty), rr, max(2, int(7 * fade)))

        elif anim.gesture == GestureType.PINKY_SPARK:
            fade = max(0.15, 1.0 - p * 0.6)
            cx_b = int(ox + (tx - ox) * min(1.0, p * 1.2))
            cy_b = int(oy + (ty - oy) * min(1.0, p * 1.2))
            orb_r = max(14, int(44 * tsc))
            self._blit_additive_glow(screen, cx_b, cy_b, orb_r * 2, (70, 210, 255))
            pygame.draw.circle(screen, (235, 252, 255), (cx_b, cy_b), orb_r // 2)
            for k in range(6):
                ang = time_sec * 8.0 + k * (math.pi / 3.0)
                ex = cx_b + int(math.cos(ang) * orb_r * 1.9)
                ey = cy_b + int(math.sin(ang) * orb_r * 1.9)
                bolt = self._jagged_bolt_2d((cx_b, cy_b), (ex, ey), segments=5, jitter=10.0)
                pygame.draw.lines(screen, clamp_rgb(100 * fade, 230 * fade, 255 * fade), False, bolt, 3)
                pygame.draw.lines(screen, (255, 255, 255), False, bolt, 1)

        elif anim.gesture in (GestureType.VULCAN_BLADE, GestureType.CLAW_THORN, GestureType.VENOM_MIASMA):
            fade = math.sin(p * math.pi)
            rad_e = max(24, int(135 * tsc * max(0.25, fade)))
            self._blit_additive_glow(screen, tx, ty, rad_e, anim.color_rgb)
            pygame.draw.circle(screen, anim.color_rgb, (tx, ty), rad_e // 2, 3)

    def _jagged_bolt_2d(
        self,
        start: Tuple[int, int],
        end: Tuple[int, int],
        segments: int = 7,
        jitter: float = 18.0,
    ) -> List[Tuple[int, int]]:
        pts = [start]
        sx, sy = start
        ex, ey = end
        for i in range(1, segments):
            t = i / segments
            jx = self.rng.uniform(-jitter, jitter)
            jy = self.rng.uniform(-jitter, jitter)
            pts.append((int(round(sx + (ex - sx) * t + jx)), int(round(sy + (ey - sy) * t + jy))))
        pts.append(end)
        return pts

    def draw_first_person_mage(
        self,
        screen: pygame.Surface,
        norm_aim: Tuple[float, float],
        active_gesture: GestureType,
        active_spell: Optional[SpellSpec],
        charge_ratio: float,
        cast_recoil: float,
        shield_active: bool,
        time_sec: float,
    ) -> Tuple[int, int]:
        """
        Draw animated first-person spell-weaving left hand + right arcane crystal staff.
        Returns `(staff_crystal_x, staff_crystal_y)` in screen pixels for spell projectile origins.
        """
        # Foreground persistent shield shimmer border when Arcane Shield is active
        if shield_active:
            pulse = int(45 + 20 * math.sin(time_sec * 6.0))
            ward = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            pygame.draw.rect(ward, (75, 200, 255, pulse), (0, 0, self.width, self.height), 14, border_radius=24)
            screen.blit(ward, (0, 0))

        sway_x = int((norm_aim[0] - 0.5) * 140)
        sway_y = int((norm_aim[1] - 0.5) * 65)
        breath_y = int(math.sin(time_sec * 2.8) * 7)
        thrust_y = -int(math.sin(cast_recoil * math.pi) * 48)
        thrust_scale = 1.0 + 0.14 * math.sin(cast_recoil * math.pi)

        spell_rgb = bgr_to_rgb(active_spell.color_bgr) if active_spell else (130, 175, 255)

        # --- RIGHT HAND: Ornate Arcane Crystal Staff ---
        staff_base_x = int(self.width * 0.76) + sway_x // 2
        staff_base_y = self.height + 35
        crystal_x = int(self.width * 0.68) + int(sway_x * 0.75)
        crystal_y = int(self.height * 0.70) + sway_y + breath_y + thrust_y

        # Wooden shaft + gold bindings
        pygame.draw.line(screen, (58, 36, 24), (staff_base_x, staff_base_y), (crystal_x, crystal_y + 34), 22)
        pygame.draw.line(screen, (96, 62, 38), (staff_base_x - 3, staff_base_y), (crystal_x - 3, crystal_y + 34), 8)
        pygame.draw.circle(screen, (215, 175, 65), (crystal_x, crystal_y + 36), 16)

        # Crescent prongs cradling the floating crystal
        prong_rect = pygame.Rect(crystal_x - 34, crystal_y - 10, 68, 56)
        pygame.draw.arc(screen, (215, 175, 65), prong_rect, math.pi * 0.95, math.pi * 2.05, 6)

        # Spinning 3D-tilted Charge Rune Circle around crystal
        if active_spell is not None and (charge_ratio > 0.01 or cast_recoil > 0.05):
            ring_r = int((46 + 26 * charge_ratio) * thrust_scale)
            self._blit_additive_glow(screen, crystal_x, crystal_y, int(ring_r * 1.4), spell_rgb)
            # Outer tilted ellipse + rotating rune nodes
            ellipse_rect = pygame.Rect(crystal_x - ring_r, crystal_y - int(ring_r * 0.58), ring_r * 2, int(ring_r * 1.16))
            pygame.draw.ellipse(screen, spell_rgb, ellipse_rect, 2)
            if charge_ratio > 0.02:
                pygame.draw.arc(
                    screen,
                    (255, 255, 255),
                    ellipse_rect.inflate(8, 6),
                    0.0,
                    charge_ratio * math.pi * 2.0,
                    4,
                )
            spin = time_sec * (3.0 + 9.0 * charge_ratio)
            poly = [
                (
                    crystal_x + int(math.cos(spin + k * math.pi * 2 / 3) * ring_r * 0.85),
                    crystal_y + int(math.sin(spin + k * math.pi * 2 / 3) * ring_r * 0.48),
                )
                for k in range(3)
            ]
            pygame.draw.polygon(screen, spell_rgb, poly, 2)

        # Levitating faceted staff crystal
        hover = int(math.sin(time_sec * 5.0) * 5)
        cy_gem = crystal_y - 8 + hover
        self._blit_additive_glow(screen, crystal_x, cy_gem, int(36 + 28 * charge_ratio + 35 * cast_recoil), spell_rgb)
        gem_h = int(28 * thrust_scale)
        gem_w = int(17 * thrust_scale)
        gem_pts = [
            (crystal_x, cy_gem - gem_h),
            (crystal_x + gem_w, cy_gem),
            (crystal_x, cy_gem + int(gem_h * 0.85)),
            (crystal_x - gem_w, cy_gem),
        ]
        pygame.draw.polygon(screen, spell_rgb, gem_pts)
        pygame.draw.polygon(screen, (255, 255, 255), gem_pts, 2)

        # --- LEFT & DUAL HAND CHANNELING ---
        lh_x = int(self.width * 0.27) + int(sway_x * 0.85)
        lh_y = int(self.height * 0.82) + sway_y + breath_y + thrust_y
        self._draw_left_spell_hand(screen, lh_x, lh_y, active_gesture, spell_rgb, charge_ratio, time_sec)

        # When casting a Two-Hand Fusion spell, arc a crackling fusion conduit between Left Hand & Staff Crystal!
        if active_spell is not None and active_spell.is_two_handed:
            arc_pts = self._jagged_bolt_2d((lh_x + 12, lh_y - 24), (crystal_x, cy_gem), segments=7, jitter=14.0)
            pygame.draw.lines(screen, spell_rgb, False, arc_pts, 6)
            pygame.draw.lines(screen, (255, 255, 255), False, arc_pts, 2)

        return crystal_x, cy_gem

    def _draw_left_spell_hand(
        self,
        screen: pygame.Surface,
        hx: int,
        hy: int,
        gesture: GestureType,
        spell_rgb: RGB,
        charge_ratio: float,
        time_sec: float,
    ) -> None:
        # Medieval crimson & gold-trimmed archmage bracer
        sleeve_pts = [
            (hx - 65, self.height + 20),
            (hx - 32, hy + 28),
            (hx + 34, hy + 28),
            (hx + 52, self.height + 20),
        ]
        pygame.draw.polygon(screen, (118, 28, 38), sleeve_pts)
        pygame.draw.polygon(screen, (228, 185, 78), sleeve_pts, 4)

        # Look up exact 5-finger diagram from SPELLS_BY_GESTURE (covers all 16 single & 2-hand spells!)
        sp = SPELLS_BY_GESTURE.get(gesture)
        thumb_up, idx_up, mid_up, ring_up, pinky_up = (
            sp.hand_diagrams[0] if sp is not None else (True, True, True, True, True)
        )

        # Leather gauntlet palm
        palm_rect = pygame.Rect(hx - 34, hy - 28, 68, 64)
        pygame.draw.rect(screen, (96, 62, 38), palm_rect, border_radius=16)
        pygame.draw.rect(screen, (218, 178, 76), palm_rect, 2, border_radius=16)

        # Thumb
        if thumb_up:
            t_end = (hx + 58, hy - 26)
            pygame.draw.line(screen, (112, 74, 46), (hx + 26, hy + 6), t_end, 15)
            pygame.draw.circle(screen, spell_rgb, t_end, 6)
        else:
            pygame.draw.line(screen, (82, 52, 32), (hx + 24, hy + 6), (hx + 10, hy - 8), 14)

        # Four fingers (Pinky -> Index from left to right on left hand palm-away/up)
        specs = [
            (-24, -0.18, 48, pinky_up),
            (-8, -0.06, 58, ring_up),
            (8, 0.05, 64, mid_up),
            (24, 0.16, 60, idx_up),
        ]
        for dx, tilt, full_len, is_open in specs:
            bx, by = hx + dx, hy - 24
            length = full_len if is_open else 20
            tx = bx + int(math.sin(tilt) * length)
            ty = by - int(math.cos(tilt) * length)
            col = (116, 76, 48) if is_open else (78, 48, 30)
            pygame.draw.line(screen, col, (bx, by), (tx, ty), 13)
            pygame.draw.circle(screen, col, (tx, ty), 6)
            if is_open and gesture not in (GestureType.NONE, GestureType.UNKNOWN):
                self._blit_additive_glow(screen, tx, ty, 16, spell_rgb)

        # Glowing arcane sigil on back/palm of glove
        glow_r = int(20 + 18 * charge_ratio + 4 * math.sin(time_sec * 6.0))
        self._blit_additive_glow(screen, hx, hy + 2, glow_r, spell_rgb)
        pygame.draw.circle(screen, spell_rgb, (hx, hy + 2), 11, 2)
