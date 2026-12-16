"""Interactive Illustrated Medieval Spell Manual & Live Webcam Pose Trainer."""

import math
from typing import List, Optional, Tuple

import numpy as np
import pygame

from spellcaster.fp_renderer import RGB, bgr_to_rgb, clamp_rgb
from spellcaster.gesture_detector import HandDetection
from spellcaster.spells import (
    FingerTuple,
    GestureType,
    SINGLE_HAND_SPELLS,
    SPELLS_BY_GESTURE,
    SpellSpec,
    TWO_HAND_SPELLS,
)


def draw_hand_pose_diagram(
    surface: pygame.Surface,
    cx: int,
    cy: int,
    fingers: FingerTuple,
    accent_rgb: RGB,
    scale: float = 1.0,
    mirror_left: bool = False,
    font_tiny: Optional[pygame.font.Font] = None,
) -> None:
    """
    Draw a clear, high-contrast anatomical hand pose illustration showing which of
    (Thumb, Index, Middle, Ring, Pinky) are extended vs curled.
    """
    thumb_up, idx_up, mid_up, ring_up, pinky_up = fingers
    s = scale
    dir_sign = -1 if mirror_left else 1

    # Soft halo behind illustrated hand
    pygame.draw.circle(surface, (46, 36, 26), (cx, cy), int(64 * s))
    pygame.draw.circle(surface, accent_rgb, (cx, cy), int(64 * s), 2)

    # Palm base
    palm_w, palm_h = int(48 * s), int(46 * s)
    palm_rect = pygame.Rect(cx - palm_w // 2, cy - int(6 * s), palm_w, palm_h)
    pygame.draw.rect(surface, (112, 78, 50), palm_rect, border_radius=int(12 * s))
    pygame.draw.rect(surface, (218, 182, 102), palm_rect, 2, border_radius=int(12 * s))

    # Wrist cuff
    pygame.draw.rect(
        surface,
        (124, 34, 42),
        (cx - int(20 * s), cy + int(36 * s), int(40 * s), int(14 * s)),
        border_radius=4,
    )

    # Thumb
    tb_x = cx - dir_sign * int(22 * s)
    tb_y = cy + int(12 * s)
    if thumb_up:
        tt_x = tb_x - dir_sign * int(28 * s)
        tt_y = tb_y - int(24 * s)
        pygame.draw.line(surface, accent_rgb, (tb_x, tb_y), (tt_x, tt_y), max(3, int(11 * s)))
        pygame.draw.circle(surface, (255, 255, 255), (tt_x, tt_y), max(3, int(5 * s)))
    else:
        tt_x = cx - dir_sign * int(6 * s)
        tt_y = cy + int(8 * s)
        pygame.draw.line(surface, (76, 52, 36), (tb_x, tb_y), (tt_x, tt_y), max(3, int(10 * s)))
        pygame.draw.circle(surface, (96, 68, 48), (tt_x, tt_y), max(2, int(4 * s)))

    # 4 Fingers: Index -> Pinky
    finger_defs = [
        ("I", -15 * dir_sign, -0.10 * dir_sign, 46, idx_up),
        ("M", -5 * dir_sign, -0.02 * dir_sign, 52, mid_up),
        ("R", 5 * dir_sign, 0.05 * dir_sign, 48, ring_up),
        ("P", 15 * dir_sign, 0.14 * dir_sign, 39, pinky_up),
    ]
    for lbl, off_x, tilt, full_len, is_open in finger_defs:
        bx = cx + int(off_x * s)
        by = cy - int(6 * s)
        if is_open:
            tx = bx + int(math.sin(tilt) * full_len * s)
            ty = by - int(math.cos(tilt) * full_len * s)
            pygame.draw.line(surface, accent_rgb, (bx, by), (tx, ty), max(3, int(10 * s)))
            pygame.draw.circle(surface, (255, 255, 255), (tx, ty), max(3, int(5 * s)))
        else:
            # Curled knuckle folded downward onto palm
            tx = bx
            ty = by + int(14 * s)
            pygame.draw.line(surface, (74, 50, 34), (bx, by), (tx, ty), max(3, int(10 * s)))
            pygame.draw.circle(surface, (95, 66, 46), (tx, ty), max(2, int(4 * s)))

        if font_tiny is not None and scale >= 0.9:
            tag = font_tiny.render(lbl, True, (255, 245, 200) if is_open else (140, 125, 110))
            surface.blit(tag, (bx - tag.get_width() // 2, cy + int(22 * s)))


class SpellManualUI:
    """Interactive Jujutsu technique manual & live pose trainer, grouped by sorcerer."""

    TABS = (
        f"ALL ({len(SPELLS_BY_GESTURE)})",
        "GOJO",
        "SUKUNA",
        "YUJI",
        "ARCANE",
        "CHARGEABLE",
    )
    _TAB_SORCERER = {1: "GOJO", 2: "SUKUNA", 3: "YUJI", 4: "ARCANE"}

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.is_open: bool = False
        self.tab_index: int = 0
        self.selected_idx: int = 0

        pygame.font.init()
        self.font_xs = pygame.font.SysFont("segoeui", 13, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 21, bold=True)
        self.font_lg = pygame.font.SysFont("segoeui", 29, bold=True)

        self._card_rects: List[Tuple[pygame.Rect, int]] = []
        self._tab_rects: List[Tuple[pygame.Rect, int]] = []
        self._close_rect = pygame.Rect(width - 140, 48, 86, 34)

    def current_spell_list(self) -> List[SpellSpec]:
        who = self._TAB_SORCERER.get(self.tab_index)
        if who is not None:
            return [sp for sp in SPELLS_BY_GESTURE.values() if sp.sorcerer == who]
        if self.tab_index == 5:
            return [sp for sp in SPELLS_BY_GESTURE.values() if sp.is_chargeable]
        return list(SPELLS_BY_GESTURE.values())

    def selected_spell(self) -> SpellSpec:
        spells = self.current_spell_list()
        self.selected_idx = max(0, min(len(spells) - 1, self.selected_idx))
        return spells[self.selected_idx]

    def toggle(self) -> None:
        self.is_open = not self.is_open

    def handle_event(self, event: pygame.event.Event) -> Optional[GestureType]:
        """
        Handle keyboard/mouse navigation inside the Spell Manual.
        Returns a `GestureType` if the user pressed SPACE/ENTER to test-cast the selected spell.
        """
        if not self.is_open:
            return None

        spells = self.current_spell_list()
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_UP, pygame.K_w):
                self.selected_idx = (self.selected_idx - 1) % len(spells)
            elif event.key in (pygame.K_DOWN, pygame.K_s):
                self.selected_idx = (self.selected_idx + 1) % len(spells)
            elif event.key in (pygame.K_LEFT, pygame.K_a):
                self.tab_index = (self.tab_index - 1) % len(self.TABS)
                self.selected_idx = 0
            elif event.key in (pygame.K_RIGHT, pygame.K_d):
                self.tab_index = (self.tab_index + 1) % len(self.TABS)
                self.selected_idx = 0
            elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                chosen = self.selected_spell().gesture
                self.is_open = False
                return chosen

        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos
            if self._close_rect.collidepoint(mx, my):
                self.is_open = False
                return None
            for rect, t_idx in self._tab_rects:
                if rect.collidepoint(mx, my):
                    self.tab_index = t_idx
                    self.selected_idx = 0
                    return None
            for rect, s_idx in self._card_rects:
                if rect.collidepoint(mx, my):
                    self.selected_idx = s_idx
                    return None

        return None

    def render(
        self,
        screen: pygame.Surface,
        active_gesture: GestureType,
        hands: List[HandDetection],
        preview_rgb: Optional[np.ndarray],
        camera_active: bool,
        time_sec: float,
    ) -> None:
        if not self.is_open:
            return

        # Dimmed golden-brown backdrop
        veil = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        veil.fill((14, 10, 8, 210))
        screen.blit(veil, (0, 0))

        # Main Grand Medieval Grimoire Frame
        bx, by = 52, 36
        bw, bh = self.width - 104, self.height - 72
        book_rect = pygame.Rect(bx, by, bw, bh)
        pygame.draw.rect(screen, (36, 26, 18), book_rect, border_radius=18)
        pygame.draw.rect(screen, (224, 186, 94), book_rect, 4, border_radius=18)

        # Inner left & right parchment-dark pages + center spine
        spine_x = bx + int(bw * 0.46)
        left_page = pygame.Rect(bx + 16, by + 64, spine_x - bx - 26, bh - 82)
        right_page = pygame.Rect(spine_x + 12, by + 64, bx + bw - spine_x - 28, bh - 82)
        pygame.draw.rect(screen, (48, 36, 26), left_page, border_radius=12)
        pygame.draw.rect(screen, (48, 36, 26), right_page, border_radius=12)
        pygame.draw.line(screen, (186, 148, 72), (spine_x, by + 58), (spine_x, by + bh - 18), 3)

        # Header & Category Filter Tabs
        title = self.font_lg.render("JUJUTSU SORCERER CURSED TECHNIQUE MANUAL & POSE TRAINER", True, (135, 228, 255))
        screen.blit(title, (bx + 24, by + 16))

        self._close_rect = pygame.Rect(bx + bw - 122, by + 16, 102, 34)
        pygame.draw.rect(screen, (145, 42, 46), self._close_rect, border_radius=8)
        pygame.draw.rect(screen, (235, 190, 105), self._close_rect, 2, border_radius=8)
        close_lbl = self.font_xs.render("[M] CLOSE", True, (255, 245, 235))
        screen.blit(close_lbl, (self._close_rect.centerx - close_lbl.get_width() // 2, self._close_rect.y + 8))

        # Tabs on top of Left Page
        self._tab_rects.clear()
        n_tabs = len(self.TABS)
        tab_w = (left_page.width - 16 - (n_tabs - 1) * 4) // n_tabs
        for t_i, tab_name in enumerate(self.TABS):
            tr = pygame.Rect(left_page.x + 8 + t_i * (tab_w + 4), left_page.y + 10, tab_w, 30)
            is_sel = t_i == self.tab_index
            pygame.draw.rect(screen, (96, 70, 38) if is_sel else (34, 25, 18), tr, border_radius=7)
            pygame.draw.rect(screen, (238, 198, 98) if is_sel else (112, 90, 58), tr, 2 if is_sel else 1, border_radius=7)
            tl = self.font_xs.render(tab_name, True, (255, 240, 185) if is_sel else (185, 170, 145))
            screen.blit(tl, (tr.centerx - tl.get_width() // 2, tr.y + 6))
            self._tab_rects.append((tr, t_i))

        # 2-Column Spell Grid inside Left Page (adaptive height for 22+ spells)
        spells = self.current_spell_list()
        selected_sp = self.selected_spell()
        self._card_rects.clear()

        cols = 2
        n_rows = max(1, (len(spells) + cols - 1) // cols)
        col_w = (left_page.width - 28) // cols
        grid_top = left_page.y + 46
        avail_h = left_page.bottom - grid_top - 8
        gap_y = 4
        row_h = min(52, max(34, (avail_h - (n_rows - 1) * gap_y) // n_rows))

        for idx, sp in enumerate(spells):
            r_i = idx // cols
            c_i = idx % cols
            cx_card = left_page.x + 10 + c_i * (col_w + 8)
            cy_card = grid_top + r_i * (row_h + gap_y)
            if cy_card + row_h > left_page.bottom - 8:
                break
            rect = pygame.Rect(cx_card, cy_card, col_w, row_h)
            is_cur = idx == self.selected_idx
            is_live_match = active_gesture == sp.gesture
            sp_rgb = bgr_to_rgb(sp.color_bgr)

            bg_col = (78, 58, 36) if is_cur else (34, 26, 20)
            if is_live_match:
                bg_col = (44, 78, 46)
            pygame.draw.rect(screen, bg_col, rect, border_radius=8)
            pygame.draw.rect(screen, sp_rgb if (is_cur or is_live_match) else (105, 86, 58), rect, 2 if is_cur else 1, border_radius=8)

            # Color gem + title + pose label (compact layout so 11 rows fit cleanly at 720p & 900p+)
            compact = row_h < 46
            pygame.draw.circle(screen, sp_rgb, (rect.x + 13, rect.y + (13 if compact else 16)), 5)
            name_txt = f"[{sp.key_hint}] {sp.spell_name}"
            screen.blit(self.font_xs.render(name_txt, True, (255, 246, 225)), (rect.x + 24, rect.y + (3 if compact else 6)))
            tag_prefix = "2H " if sp.is_two_handed else "1H "
            screen.blit(self.font_xs.render(tag_prefix + sp.gesture_label, True, sp_rgb), (rect.x + 12, rect.y + (20 if compact else 26)))
            self._card_rects.append((rect, idx))

        # --- RIGHT PAGE: Detailed Spell Blueprint + Visual Finger Diagram + Live Webcam Trainer ---
        rx = right_page.x + 20
        ry = right_page.y + 16
        rw = right_page.width - 40
        sp_rgb = bgr_to_rgb(selected_sp.color_bgr)

        # Spell Title & Unlimited Badge
        screen.blit(self.font_lg.render(selected_sp.spell_name.upper(), True, sp_rgb), (rx, ry))
        mode_badge = "TWO-HAND TECHNIQUE" if selected_sp.is_two_handed else "ONE-HAND TECHNIQUE"
        sub_line = f"{selected_sp.sorcerer}  •  {mode_badge}  •  {selected_sp.element}  •  Key [{selected_sp.key_hint}]"
        screen.blit(self.font_xs.render(sub_line, True, (245, 218, 135)), (rx, ry + 36))

        # Description (word-wrapped cleanly inside right page) & Chargeable Tier Progression Stats
        words = selected_sp.description.split()
        lines: List[str] = []
        cur_line = ""
        for w_tok in words:
            cand = f"{cur_line} {w_tok}".strip()
            if self.font_xs.size(cand)[0] <= rw or not cur_line:
                cur_line = cand
            else:
                lines.append(cur_line)
                cur_line = w_tok
        if cur_line:
            lines.append(cur_line)
        for l_idx, l_str in enumerate(lines[:2]):
            screen.blit(self.font_xs.render(l_str, True, (238, 230, 215)), (rx, ry + 58 + l_idx * 16))
        if selected_sp.is_chargeable and any(selected_sp.tier_names):
            t1, t2, t3 = selected_sp.tier_names
            stats_txt = f"HOLD TO CHARGE:  Tier I [{t1}]  ->  Tier II [{t2}]  ->  Tier III [{t3} 2.8x!]"
            stats_col = (255, 220, 110)
        else:
            stats_txt = (
                f"Power: {int(selected_sp.damage)}   |   Area Radius: {int(selected_sp.radius)}   |   "
                f"Charge: {selected_sp.charge_time:.2f}s   |   Recast: {selected_sp.cooldown:.2f}s"
            )
            stats_col = (195, 215, 185)
        screen.blit(self.font_xs.render(stats_txt, True, stats_col), (rx, ry + 94))

        # Visual Anatomical Hand Pose Blueprint Box
        diag_box = pygame.Rect(rx, ry + 118, rw, 178)
        pygame.draw.rect(screen, (30, 22, 16), diag_box, border_radius=12)
        pygame.draw.rect(screen, sp_rgb, diag_box, 2, border_radius=12)

        hdr = f"HOW TO FORM POSE:  {selected_sp.gesture_label}  ({selected_sp.finger_hint})"
        screen.blit(self.font_sm.render(hdr, True, (255, 240, 195)), (diag_box.x + 14, diag_box.y + 10))
        if selected_sp.lore:
            lore_col = (140, 235, 160) if selected_sp.lore.startswith("CANON") else (190, 180, 160)
            screen.blit(self.font_xs.render(selected_sp.lore[:120], True, lore_col), (diag_box.x + 14, diag_box.y + 32))

        if len(selected_sp.hand_diagrams) == 1:
            draw_hand_pose_diagram(
                screen,
                diag_box.centerx,
                diag_box.y + 106,
                selected_sp.hand_diagrams[0],
                sp_rgb,
                scale=1.0,
                mirror_left=False,
                font_tiny=self.font_xs,
            )
            legend = "Bright Fingers = EXTEND UP     |     Dark Folded Bars = CURL INTO PALM"
            screen.blit(self.font_xs.render(legend, True, (205, 195, 175)), (diag_box.x + 16, diag_box.bottom - 22))
        else:
            # Dual-Hand Fusion Diagram: Left Hand + Right Hand with glowing '+' fusion rune
            lx_d = diag_box.centerx - 125
            rx_d = diag_box.centerx + 125
            cy_d = diag_box.y + 106
            draw_hand_pose_diagram(screen, lx_d, cy_d, selected_sp.hand_diagrams[0], sp_rgb, scale=0.92, mirror_left=True, font_tiny=self.font_xs)
            draw_hand_pose_diagram(screen, rx_d, cy_d, selected_sp.hand_diagrams[1], sp_rgb, scale=0.92, mirror_left=False, font_tiny=self.font_xs)
            plus = self.font_lg.render("+  FUSION  +", True, (255, 230, 120))
            screen.blit(plus, (diag_box.centerx - plus.get_width() // 2, cy_d - 16))
            screen.blit(self.font_xs.render("Hold BOTH hands in view simultaneously to fuse this spell!", True, (225, 215, 185)), (diag_box.x + 16, diag_box.bottom - 22))

        # Live Webcam Pose-Matching Practice Trainer
        prac_top = diag_box.bottom + 14
        prac_h = max(140, right_page.bottom - prac_top - 14)
        prac_box = pygame.Rect(rx, prac_top, rw, prac_h)
        matched = active_gesture == selected_sp.gesture
        box_border = (95, 245, 115) if matched else (145, 120, 78)
        pygame.draw.rect(screen, (28, 22, 18), prac_box, border_radius=12)
        pygame.draw.rect(screen, box_border, prac_box, 3 if matched else 2, border_radius=12)

        # Embed Live Two-Hand Camera Preview on left side of trainer box
        cam_w, cam_h = 228, min(145, prac_h - 20)
        cam_x, cam_y = prac_box.x + 12, prac_box.centery - cam_h // 2
        if preview_rgb is not None and camera_active:
            cam_surf = pygame.image.frombuffer(preview_rgb.tobytes(), (preview_rgb.shape[1], preview_rgb.shape[0]), "RGB")
            cam_scaled = pygame.transform.smoothscale(cam_surf, (cam_w, cam_h))
            screen.blit(cam_scaled, (cam_x, cam_y))
        else:
            pygame.draw.rect(screen, (42, 34, 28), (cam_x, cam_y, cam_w, cam_h), border_radius=8)
            nc = self.font_xs.render("Webcam Inactive (Demo Keys Work!)", True, (205, 190, 165))
            screen.blit(nc, (cam_x + 12, cam_y + cam_h // 2 - 8))
        pygame.draw.rect(screen, box_border, (cam_x, cam_y, cam_w, cam_h), 2, border_radius=8)

        # Live Pose Feedback on right side of trainer box
        info_x = cam_x + cam_w + 18
        screen.blit(self.font_sm.render("LIVE HAND SENSOR PRACTICE:", True, (255, 230, 145)), (info_x, prac_box.y + 14))

        if hands:
            hand_desc = "  +  ".join(f"Hand {i+1}: {h.gesture.value}" for i, h in enumerate(hands))
        else:
            hand_desc = "No hands in camera view (or hold shortcut key)"
        screen.blit(self.font_xs.render(f"Detected: {hand_desc}", True, (215, 225, 240)), (info_x, prac_box.y + 42))

        if matched:
            pulse = int(4 * math.sin(time_sec * 8.0))
            badge = pygame.Rect(info_x, prac_box.y + 70, rw - cam_w - 44, 42 + pulse)
            pygame.draw.rect(screen, (38, 115, 52), badge, border_radius=8)
            pygame.draw.rect(screen, (130, 255, 145), badge, 2, border_radius=8)
            m_lbl = self.font_sm.render("POSE MATCHED! YOU MASTERED IT!", True, (235, 255, 235))
            screen.blit(m_lbl, (badge.x + 12, badge.y + 10))
        else:
            hint_lbl = self.font_xs.render(
                f"Match [{selected_sp.finger_hint}] in camera or press [SPACE] to test-cast!",
                True,
                (210, 195, 165),
            )
            screen.blit(hint_lbl, (info_x, prac_box.y + 78))

        nav_hint = "Controls: [Up/Down or Click] Select Spell   [Left/Right] Filter Tabs   [SPACE] Cast Selected   [M / TAB] Resume"
        screen.blit(self.font_xs.render(nav_hint, True, (190, 175, 140)), (rx, prac_box.bottom - 22))
