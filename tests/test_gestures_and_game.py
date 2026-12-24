"""Unit tests for hand gesture classification, rotation invariance, detector, and spell game engine."""

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, List, Optional, Tuple
import unittest
from unittest.mock import Mock, patch

import numpy as np

from spellcaster.camera_worker import CameraFrameState, CameraGestureWorker
from spellcaster.game import Enemy, SpellCasterGame, build_synthetic_hand_detection, run_app
from spellcaster.gesture_detector import (
    GestureSmoother,
    HandGestureDetector,
    classify_hand_landmarks,
)
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellCategory

if TYPE_CHECKING:
    from spellcaster.panda_game import Panda3DMageDuelApp


def make_hand_landmarks(
    thumb: bool,
    index: bool,
    middle: bool,
    ring: bool,
    pinky: bool,
    angle_rad: float = 0.0,
) -> List[Tuple[float, float]]:
    """Construct realistic 21-point 2D hand landmarks with optional 2D rotation."""
    pts: List[Tuple[float, float]] = [(0.0, 0.0)] * 21
    # Wrist at (300, 400)
    wx, wy = 300.0, 400.0
    pts[0] = (wx, wy)

    # Thumb chain (1..4)
    pts[1] = (wx - 32.0, wy - 20.0)
    pts[2] = (wx - 56.0, wy - 48.0)
    if thumb:
        pts[3] = (wx - 82.0, wy - 76.0)
        pts[4] = (wx - 108.0, wy - 104.0)
    else:
        # Folded across palm near index/middle MCP
        pts[3] = (wx - 30.0, wy - 72.0)
        pts[4] = (wx - 8.0, wy - 78.0)

    finger_specs = [
        (5, -34.0, -95.0, index),
        (9, -10.0, -102.0, middle),
        (13, 14.0, -98.0, ring),
        (17, 36.0, -88.0, pinky),
    ]
    for mcp_idx, dx, dy, is_open in finger_specs:
        mx, my = wx + dx, wy + dy
        pts[mcp_idx] = (mx, my)
        if is_open:
            pts[mcp_idx + 1] = (mx, my - 34.0)
            pts[mcp_idx + 2] = (mx, my - 62.0)
            pts[mcp_idx + 3] = (mx, my - 88.0)
        else:
            # Curled finger: PIP goes slightly up, DIP & TIP fold back toward palm
            pts[mcp_idx + 1] = (mx, my - 22.0)
            pts[mcp_idx + 2] = (mx + 2.0, my - 4.0)
            pts[mcp_idx + 3] = (mx + 3.0, my + 14.0)

    if abs(angle_rad) > 1e-6:
        cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
        rotated: List[Tuple[float, float]] = []
        for x, y in pts:
            rx = wx + (x - wx) * cos_a - (y - wy) * sin_a
            ry = wy + (x - wx) * sin_a + (y - wy) * cos_a
            rotated.append((rx, ry))
        return rotated
    return pts


def make_landmarker_result(
    *hands: Tuple[Optional[str], float, List[Tuple[float, float]]],
) -> SimpleNamespace:
    return SimpleNamespace(
        hand_landmarks=[
            [SimpleNamespace(x=(x + dx) / 640, y=y / 480) for x, y in points]
            for _, dx, points in hands
        ],
        handedness=[
            [SimpleNamespace(category_name=side)] if side else []
            for side, _, _ in hands
        ],
    )


class TestGestureClassification(unittest.TestCase):
    def test_all_fourteen_single_hand_poses_and_eight_dual_fusions(self) -> None:
        from spellcaster.spells import resolve_dual_hand_gesture, technique_for_pose

        # (finger flags, detected pose, technique cast or UNKNOWN for poses with no technique)
        cases = [
            ((False, True, False, False, False), GestureType.POINT, GestureType.POINT),
            ((True, True, False, False, False), GestureType.L_SIGN, GestureType.L_SIGN),
            ((False, True, True, False, False), GestureType.PEACE, GestureType.PEACE),
            ((False, True, True, True, False), GestureType.THREE_FINGERS, GestureType.THREE_FINGERS),
            ((True, True, True, True, True), GestureType.OPEN_PALM, GestureType.OPEN_PALM),
            ((False, False, False, False, False), GestureType.FIST, GestureType.FIST),
            # Canon Hollow Purple sign: index + pinky extended, rest folded
            ((False, True, False, False, True), GestureType.HORNS, GestureType.STAR_PINCH),
            ((True, False, False, False, False), GestureType.THUMBS_UP, GestureType.THUMBS_UP),
            ((True, False, False, False, True), GestureType.SHAKA, GestureType.SHAKA),
            ((True, True, False, False, True), GestureType.SPIDER, GestureType.STAR_PINCH),
            ((False, False, True, True, True), GestureType.STAR_PINCH, GestureType.STAR_PINCH),
            ((False, False, False, False, True), GestureType.PINKY_SPARK, GestureType.PINKY_SPARK),
            ((False, False, True, True, False), GestureType.CLAW_THORN, GestureType.CLAW_THORN),
        ]
        for flags, expected_pose, expected_tech in cases:
            with self.subTest(expected=expected_pose):
                pts = make_hand_landmarks(*flags)
                gesture, conf, _ = classify_hand_landmarks(pts)
                self.assertEqual(gesture, expected_pose)
                self.assertGreaterEqual(conf, 0.85)
                self.assertEqual(technique_for_pose(gesture), expected_tech)
                if expected_tech != GestureType.UNKNOWN:
                    spec = SPELLS_BY_GESTURE[expected_tech]
                    self.assertIn(spec.sorcerer, ("GOJO", "SUKUNA", "YUJI", "ARCANE"))
                    self.assertEqual(spec.mana_cost, 0.0)

        # Gojo's Unlimited Void sign: middle finger crossed over the index finger
        crossed = make_hand_landmarks(False, True, True, False, False)
        crossed[12] = (crossed[8][0] - 6.0, crossed[12][1])
        crossed[11] = (crossed[7][0] - 4.0, crossed[11][1])
        crossed[10] = ((crossed[10][0] + crossed[6][0]) * 0.5, crossed[10][1])
        c_gest, _, _ = classify_hand_landmarks(crossed)
        self.assertEqual(c_gest, GestureType.CROSSED_FINGERS)
        self.assertEqual(technique_for_pose(c_gest), GestureType.DUAL_PEACE)

        # Vulcan Split-V (🖖): 4 fingers extended with Index+Middle angled left and Ring+Pinky angled right from MCP
        vulcan_pts = make_hand_landmarks(True, True, True, True, True)
        for mcp_i, splay_x in ((5, -18.0), (9, -20.0), (13, 22.0), (17, 20.0)):
            for step_j, frac in ((1, 0.38), (2, 0.70), (3, 1.0)):
                px_orig, py_orig = vulcan_pts[mcp_i + step_j]
                vulcan_pts[mcp_i + step_j] = (px_orig + splay_x * frac, py_orig)
        v_gest, v_conf, _ = classify_hand_landmarks(vulcan_pts)
        self.assertEqual(v_gest, GestureType.VULCAN_BLADE)
        self.assertGreaterEqual(v_conf, 0.88)

        # Two-handed techniques of Gojo, Sukuna and Yuji
        fusion_pairs = [
            ((GestureType.HORNS, GestureType.HORNS), GestureType.DUAL_PALM),          # Sukuna Enmaten -> Malevolent Shrine
            ((GestureType.FIST, GestureType.FIST), GestureType.DUAL_FIST),            # Yuji Black Flash Barrage
            ((GestureType.OPEN_PALM, GestureType.OPEN_PALM), GestureType.DUAL_HORNS),  # Yuji Piercing Blood
            ((GestureType.POINT, GestureType.L_SIGN), GestureType.FIRESTORM_FUSION),  # Gojo 200% Hollow Purple
            ((GestureType.POINT, GestureType.OPEN_PALM), GestureType.FIRESTORM_FUSION),
            ((GestureType.SPIDER, GestureType.SPIDER), GestureType.DUAL_SPIDER),
            ((GestureType.THUMBS_UP, GestureType.THUMBS_UP), GestureType.SOLAR_SPIRIT),
            ((GestureType.SHAKA, GestureType.SHAKA), GestureType.VENOM_MIASMA),
            ((GestureType.THREE_FINGERS, GestureType.THREE_FINGERS), GestureType.ARCANE_ZENITH),
        ]
        for (g1, g2), expected_fusion in fusion_pairs:
            self.assertEqual(resolve_dual_hand_gesture(g1, g2), expected_fusion)
            self.assertEqual(SPELLS_BY_GESTURE[expected_fusion].mana_cost, 0.0)
            self.assertTrue(SPELLS_BY_GESTURE[expected_fusion].is_two_handed)
        # Unlimited Void works with the crossed-finger sign on either hand
        self.assertEqual(resolve_dual_hand_gesture(GestureType.CROSSED_FINGERS, GestureType.NONE), GestureType.DUAL_PEACE)

        # JJK (Gojo, Sukuna, Yuji) + Arcane Valley (game_web) spellbooks are both active
        self.assertEqual({sp.sorcerer for sp in SPELLS_BY_GESTURE.values()}, {"GOJO", "SUKUNA", "YUJI", "ARCANE"})

    def test_rotation_invariance(self) -> None:
        for deg in (-60, -30, 30, 75, 120):
            pts = make_hand_landmarks(False, True, True, False, False, angle_rad=math.radians(deg))
            gesture, _, _ = classify_hand_landmarks(pts)
            self.assertEqual(gesture, GestureType.PEACE, f"Failed at rotation {deg} deg")

    def test_temporal_smoother_filters_single_frame_glitch(self) -> None:
        smoother = GestureSmoother(window_size=5)
        for _ in range(3):
            g, _, _ = smoother.update(GestureType.OPEN_PALM, (200, 200))
        self.assertEqual(g, GestureType.OPEN_PALM)

        # Single noisy frame should not hijack the stabilized gesture
        g_glitch, _, aim = smoother.update(GestureType.HORNS, (220, 220))
        self.assertEqual(g_glitch, GestureType.OPEN_PALM)
        self.assertTrue(200 < aim[0] < 220)


class TestDetectorAndGameEngine(unittest.TestCase):
    def test_detector_keeps_history_with_each_hand_when_hands_cross_or_leave(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        point = make_hand_landmarks(False, True, False, False, False)
        fist = make_hand_landmarks(False, False, False, False, False)
        palm = make_hand_landmarks(True, True, True, True, True)

        with patch("spellcaster.gesture_detector.mp_vision.HandLandmarker.create_from_options") as create:
            create.return_value.detect_for_video.side_effect = [
                make_landmarker_result(("Left", -100, point), ("Right", 100, fist)),
            ] * 4 + [
                make_landmarker_result(("Left", 110, point), ("Right", -110, fist)),
                make_landmarker_result(("Left", 115, palm)),
                make_landmarker_result(("Left", 115, point), ("Right", -110, palm)),
            ]
            with HandGestureDetector() as detector:
                for _ in range(4):
                    left_initial, right_initial = detector.detect_hands(frame)

                right_crossed, left_crossed = detector.detect_hands(frame)
                self.assertEqual((right_crossed.handedness, right_crossed.gesture), ("Right", GestureType.FIST))
                self.assertEqual((left_crossed.handedness, left_crossed.gesture), ("Left", GestureType.POINT))
                self.assertLess(right_crossed.palm_center[0], right_crossed.aim_point[0])
                self.assertLess(right_crossed.aim_point[0], right_initial.aim_point[0])
                self.assertLess(left_initial.aim_point[0], left_crossed.aim_point[0])
                self.assertLess(left_crossed.aim_point[0], left_crossed.landmarks_px[8][0])

                left_remaining, = detector.detect_hands(frame)
                self.assertEqual(left_remaining.raw_gesture, GestureType.OPEN_PALM)
                self.assertEqual(left_remaining.gesture, GestureType.POINT)

                right_returned, _ = detector.detect_hands(frame)
                self.assertEqual(right_returned.gesture, GestureType.OPEN_PALM)
                self.assertEqual(right_returned.aim_point, right_returned.palm_center)

    def test_detector_does_not_share_history_for_ambiguous_handedness(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        point = make_hand_landmarks(False, True, False, False, False)
        fist = make_hand_landmarks(False, False, False, False, False)
        palm = make_hand_landmarks(True, True, True, True, True)

        for side in ("Left", None):
            with (
                self.subTest(side=side),
                patch("spellcaster.gesture_detector.mp_vision.HandLandmarker.create_from_options") as create,
            ):
                create.return_value.detect_for_video.side_effect = [
                    make_landmarker_result(("Left", -100, point), ("Right", 100, point)),
                ] * 4 + [
                    make_landmarker_result((side, -100, palm), (side, 100, fist)),
                    make_landmarker_result(("Left", 100, fist)),
                ]
                with HandGestureDetector() as detector:
                    for _ in range(4):
                        detector.detect_hands(frame)
                    ambiguous = detector.detect_hands(frame)
                    self.assertEqual([hand.gesture for hand in ambiguous], [GestureType.OPEN_PALM, GestureType.FIST])
                    self.assertEqual([hand.aim_point for hand in ambiguous], [hand.palm_center for hand in ambiguous])
                    resolved, = detector.detect_hands(frame)
                    self.assertEqual(resolved.gesture, GestureType.FIST)
                    self.assertEqual(resolved.aim_point, resolved.palm_center)

    def test_camera_worker_releases_capture_when_detector_startup_fails(self) -> None:
        worker = CameraGestureWorker()
        with (
            patch("spellcaster.camera_worker.cv2.VideoCapture") as capture,
            patch("spellcaster.camera_worker.HandGestureDetector", side_effect=RuntimeError("model unavailable")),
        ):
            capture.return_value.isOpened.return_value = True
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                worker._run_loop()
            capture.return_value.release.assert_called_once_with()

    def test_ar_startup_failure_releases_acquired_resources(self) -> None:
        for fail_in_detector in (True, False):
            with (
                self.subTest(fail_in_detector=fail_in_detector),
                patch("spellcaster.game.cv2") as cv,
                patch("spellcaster.game.HandGestureDetector") as detector,
            ):
                cap = cv.VideoCapture.return_value
                cap.isOpened.return_value = True
                cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
                if fail_in_detector:
                    detector.side_effect = RuntimeError("model unavailable")
                    expected_error = "model unavailable"
                else:
                    cv.setMouseCallback.side_effect = RuntimeError("window setup failed")
                    expected_error = "window setup failed"

                with self.assertRaisesRegex(RuntimeError, expected_error):
                    run_app()

                cap.release.assert_called_once_with()
                if fail_in_detector:
                    cv.namedWindow.assert_not_called()
                else:
                    detector.return_value.close.assert_called_once_with()
                    cv.destroyAllWindows.assert_called_once_with()

    def test_camera_drops_failed_and_stalled_frames_and_recovers(self) -> None:
        worker = CameraGestureWorker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detected = build_synthetic_hand_detection(GestureType.POINT, (320, 240))
        recovered = build_synthetic_hand_detection(GestureType.OPEN_PALM, (100, 100))
        snapshots = []
        clock = Mock()
        clock.perf_counter.return_value = 1.0

        def capture_frames():
            yield True, frame
            snapshots.append(worker.get_state())
            yield False, None
            snapshots.append(worker.get_state())
            clock.perf_counter.return_value = 1.1
            yield True, frame
            snapshots.append(worker.get_state())
            clock.perf_counter.return_value = 1.7
            snapshots.append(worker.get_state())
            yield True, frame
            snapshots.append(worker.get_state())
            worker.stop()
            yield False, None

        with (
            patch("spellcaster.camera_worker.cv2.VideoCapture") as capture,
            patch("spellcaster.camera_worker.HandGestureDetector") as detector,
            patch("spellcaster.camera_worker.time", clock),
            self.assertLogs("spellcaster.camera_worker", level="WARNING"),
        ):
            capture.return_value.read.side_effect = capture_frames()
            detector.return_value.detect_hands.side_effect = [[detected], [recovered], [detected]]
            worker._run_loop()

        live, failed, after_failure, stalled, after_stall = snapshots
        self.assertEqual(live.resolved_gesture, GestureType.POINT)
        for unavailable in (failed, stalled):
            self.assertFalse(unavailable.camera_active)
            self.assertEqual(unavailable.resolved_gesture, GestureType.NONE)
            self.assertFalse(unavailable.hands)
            self.assertIsNone(unavailable.preview_rgb)
        for active, gesture in ((after_failure, GestureType.OPEN_PALM), (after_stall, GestureType.POINT)):
            self.assertTrue(active.camera_active)
            self.assertEqual(active.resolved_gesture, gesture)
            self.assertEqual(active.hand_speed, 0.0)

    def _check_panda_camera_outage(self, app: "Panda3DMageDuelApp") -> None:
        gesture = GestureType.POINT
        hand = build_synthetic_hand_detection(gesture, (400, 300))
        holding = CameraFrameState(detection=hand, hands=[hand], resolved_gesture=gesture, camera_active=True)
        with (
            patch.object(app.base, "mouseWatcherNode", Mock(hasMouse=Mock(return_value=False))),
            patch("spellcaster.panda_game.ClockObject") as clock,
            patch.object(app.cam_worker, "get_state", return_value=holding) as state,
        ):
            clock.getGlobalClock.return_value.getDt.return_value = 0.1
            task = Mock()
            for camera_active in (False, True):
                with self.subTest(camera_active=camera_active):
                    state.return_value = holding
                    for _ in range(3):
                        app._frame_task(task)
                    self.assertGreaterEqual(app.charge_elapsed, SPELLS_BY_GESTURE[gesture].charge_time)

                    state.return_value = CameraFrameState(detection=None, camera_active=camera_active)
                    app._frame_task(task)
                    self.assertEqual(app.charge_elapsed, 0.0)
                    self.assertEqual(app.cooldowns[gesture] > 0.0, camera_active)

    def test_enemy_free_opencv_and_pygame_modes_still_cast_spells(self) -> None:
        from spellcaster.pygame_game import FirstPersonMageGame

        gesture = GestureType.OPEN_PALM
        spell = SPELLS_BY_GESTURE[gesture]
        detection = build_synthetic_hand_detection(gesture, (400, 300))
        overlay = SpellCasterGame(800, 600, spawn_enemies=False)
        pygame_game = FirstPersonMageGame(800, 600, enable_audio=False, spawn_enemies=False)
        for name, step, enemies in (
            ("OpenCV", lambda: overlay.step(0.1, detection), overlay.enemies),
            ("Pygame", lambda: pygame_game.step(0.1, gesture, (0.5, 0.5)), pygame_game.monsters),
        ):
            with self.subTest(mode=name):
                casts = [step() for _ in range(12)]
                self.assertIn(spell, casts)
                self.assertFalse(enemies)

    def test_mediapipe_detector_runs_on_blank_frame(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandGestureDetector(num_hands=2) as detector:
            hands = detector.detect_hands(frame, timestamp_ms=33)
            self.assertEqual(hands, [])
            res = detector.detect(frame, timestamp_ms=66)
            self.assertIsNone(res)

    def test_each_spell_casts_and_renders_cleanly(self) -> None:
        game = SpellCasterGame(width=800, height=600, rng_seed=42)
        base_frame = np.zeros((600, 800, 3), dtype=np.uint8)

        for gesture, spec in SPELLS_BY_GESTURE.items():
            game.reset()
            game.hp = 60.0
            game.mana = 100.0
            game.enemies.append(
                Enemy(
                    x=400.0,
                    y=260.0,
                    vx=0.0,
                    vy=20.0,
                    hp=100.0,
                    max_hp=100.0,
                    speed=20.0,
                    radius=22,
                    name="Test Dummy",
                    color_bgr=(100, 100, 220),
                    damage=10.0,
                    score_value=100,
                )
            )
            det = build_synthetic_hand_detection(gesture, (400, 260))
            cast_result = None
            # Step in small increments until charge completes
            for _ in range(12):
                res = game.step(0.06, det)
                if res is not None:
                    cast_result = res
                    break

            self.assertEqual(cast_result, spec, f"Spell for {gesture} did not cast")
            self.assertGreater(game.cooldowns[gesture], 0.0)

            rendered = game.render(base_frame, det, demo_mode=True)
            self.assertEqual(rendered.shape, (600, 800, 3))
            self.assertEqual(rendered.dtype, np.uint8)

    def test_first_person_pygame_duel_all_spells_and_animations(self) -> None:
        import os

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        from spellcaster.fp_renderer import Monster3D
        from spellcaster.pygame_game import FirstPersonMageGame

        pygame.init()
        surface = pygame.Surface((1280, 720))
        fp_game = FirstPersonMageGame(width=1280, height=720, enable_audio=False, rng_seed=99)
        fake_pip = np.zeros((165, 260, 3), dtype=np.uint8)

        monster_kinds = ["imp", "specter", "golem", "beholder"]
        for idx, (gesture, spec) in enumerate(SPELLS_BY_GESTURE.items()):
            fp_game.reset()
            fp_game.hp = 65.0
            fp_game.mana = 100.0
            kind = monster_kinds[idx % len(monster_kinds)]
            dummy = Monster3D(
                kind=kind,
                name=f"Test {kind}",
                lane_x=0.0,
                z=0.45,
                hp=120.0,
                max_hp=120.0,
                speed_z=0.02,
                strafe_amp=0.0,
                strafe_freq=1.0,
                base_radius=36,
                color_rgb=(220, 80, 70),
                attack_damage=12.0,
                score_value=100,
            )
            fp_game.monsters.append(dummy)

            det = build_synthetic_hand_detection(gesture, (640, 360))
            cast_spec = None
            for _ in range(14):
                res = fp_game.step(0.05, active_gesture=gesture, target_norm_aim=(0.5, 0.45))
                if res is not None:
                    cast_spec = res
                    break

            self.assertEqual(cast_spec, spec, f"First-person spell {gesture} failed to cast")
            self.assertGreaterEqual(len(fp_game.spell_anims), 1)

            # Advance through early, mid, and late animation stages & render every frame
            for _ in range(18):
                fp_game.step(0.06, active_gesture=GestureType.NONE, target_norm_aim=(0.5, 0.45))
                fp_game.render(
                    surface,
                    active_gesture=gesture,
                    detection=det,
                    preview_rgb=fake_pip,
                    camera_active=True,
                )

            if gesture in (
                GestureType.POINT,
                GestureType.L_SIGN,
                GestureType.PEACE,
                GestureType.THREE_FINGERS,
                GestureType.SHAKA,
                GestureType.FIST,
                GestureType.HORNS,
                GestureType.DUAL_FIST,
                GestureType.DUAL_PEACE,
                GestureType.FIRESTORM_FUSION,
                GestureType.DUAL_HORNS,
                GestureType.DUAL_SPIDER,
            ):
                self.assertLess(dummy.hp, 120.0, f"Monster took no damage from {spec.spell_name}")
            elif gesture == GestureType.THUMBS_UP:
                self.assertGreater(fp_game.hp, 65.0)
            elif gesture in (GestureType.OPEN_PALM, GestureType.DUAL_PALM):
                self.assertGreater(fp_game.shield_timer, 0.0)

        # Verify Interactive Illustrated Spell Manual renders all tabs & hand diagrams cleanly
        fp_game.manual.toggle()
        self.assertTrue(fp_game.manual.is_open)
        for tab_i in range(3):
            fp_game.manual.tab_index = tab_i
            for s_i in range(len(fp_game.manual.current_spell_list())):
                fp_game.manual.selected_idx = s_i
                sel = fp_game.manual.selected_spell()
                fp_game.render(
                    surface,
                    active_gesture=sel.gesture,
                    detection=det,
                    preview_rgb=fake_pip,
                    camera_active=True,
                    hands=[det, det] if sel.is_two_handed else [det],
                )

    def test_hand_speed_pointer_drag_and_environmental_damage(self) -> None:
        import os

        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        from spellcaster.fp_renderer import EnvProp3D, Monster3D
        from spellcaster.pygame_game import FirstPersonMageGame

        pygame.init()
        fp_game = FirstPersonMageGame(width=1280, height=720, enable_audio=False, rng_seed=12)

        # 1. Micro-tremor deadzone (<0.035) keeps pointer steady without jitter
        start_x = fp_game.smooth_aim_norm[0]
        fp_game.step(0.05, GestureType.NONE, (0.501, 0.48), hand_velocity=(0.01, 0.0), hand_speed=0.01)
        tiny_delta = abs(fp_game.smooth_aim_norm[0] - start_x)

        # 2. Fast hand sweep produces much larger ballistic pointer displacement + camera parallax yaw
        fp_game.reset()
        fp_game.step(0.05, GestureType.NONE, (0.72, 0.48), hand_velocity=(1.8, 0.0), hand_speed=1.8)
        fast_delta = fp_game.smooth_aim_norm[0] - 0.5
        self.assertGreater(fast_delta, tiny_delta * 15.0)
        self.assertGreater(fp_game.cam_yaw, 0.0)

        # 3. Environmental damage: powder barrel detonation + oak tree ignition + Nature's Blessing regrowth
        fp_game.reset()
        barrel = EnvProp3D(kind="powder_barrel", lane_x=0.0, z=0.45, hp=25.0, max_hp=25.0)
        oak = EnvProp3D(kind="oak_tree", lane_x=0.12, z=0.45, hp=70.0, max_hp=70.0)
        fp_game.env_props = [barrel, oak]
        monster = Monster3D(
            kind="imp",
            name="Road Imp",
            lane_x=0.05,
            z=0.45,
            hp=90.0,
            max_hp=90.0,
            speed_z=0.0,
            strafe_amp=0.0,
            strafe_freq=1.0,
            base_radius=34,
            color_rgb=(240, 75, 50),
            attack_damage=10.0,
            score_value=100,
        )
        fp_game.monsters = [monster]

        # Cast Meteor Slam at (0.0, 0.45) -> shatters barrel, ignites/chars oak, spawns craters, blasts monster
        fp_game._apply_environmental_spell_effect(GestureType.FIST, lane_x=0.0, z=0.45, radius=0.50)
        self.assertTrue(barrel.destroyed)
        self.assertTrue(oak.destroyed or oak.burn_timer > 0.0)
        self.assertGreaterEqual(len(fp_game.terrain_scars), 1)
        self.assertLess(monster.hp, 90.0, "Exploding medieval powder barrel should damage nearby monsters")

        # Cast Nature's Blessing -> regrows destroyed/burned oak tree and creates wildflower bloom scar
        fp_game._apply_environmental_spell_effect(GestureType.THUMBS_UP, lane_x=0.0, z=0.45, radius=0.80)
        self.assertFalse(oak.destroyed)
        self.assertEqual(oak.burn_timer, 0.0)
        self.assertTrue(any(s.kind == "bloom" for s in fp_game.terrain_scars))

    def test_panda3d_gpu_engine_all_16_spells_and_3d_terrain_craters(self) -> None:
        from spellcaster.panda_game import Panda3DMageDuelApp
        from spellcaster.panda_spells_and_actors import Monster3DActor

        app = Panda3DMageDuelApp(width=800, height=600, headless=True, enable_audio=False, spawn_enemies=False)
        try:
            casts = [app.step(0.1, GestureType.OPEN_PALM, (0.5, 0.5)) for _ in range(12)]
            self.assertIn(SPELLS_BY_GESTURE[GestureType.OPEN_PALM], casts)
            self.assertFalse(app.monsters)
            self.assertEqual(app.valley_toys.guardian_state, "dead")
            self._check_panda_camera_outage(app)
            app.spawn_enemies = True
            app.valley_toys.guardian_enabled = True
            app.reset_game()
            self.assertEqual(app.valley_toys.guardian_state, "sleep")

            # 1. Verify deformable 3D terrain crater carving + Nature's Blessing 3D restoration
            tx, ty = 0.0, 30.0
            orig_h = app.world.terrain.get_height_at(tx, ty)
            app._apply_3d_environmental_effect(GestureType.FIST, tx, ty, radius=11.0)
            crater_h = app.world.terrain.get_height_at(tx, ty)
            self.assertLess(crater_h, orig_h - 0.5, "3D terrain mesh should physically sink into a crater")

            app._apply_3d_environmental_effect(GestureType.THUMBS_UP, tx, ty, radius=18.0)
            healed_h = app.world.terrain.get_height_at(tx, ty)
            self.assertGreater(healed_h, crater_h + 0.3, "Nature's Blessing should heal 3D sunken craters")

            # 2. Verify all 22 single-hand & two-hand fusion spells + all 8 3D monster archetypes cast & render
            all_monster_kinds = [
                "imp",
                "specter",
                "golem",
                "beholder",
                "dark_knight",
                "frost_wyvern",
                "necromancer",
                "goblin_bomber",
            ]
            fake_pip = np.zeros((165, 260, 3), dtype=np.uint8)
            for idx, (gesture, spec) in enumerate(SPELLS_BY_GESTURE.items()):
                app.reset_game()
                app.hp = 60.0
                kind = all_monster_kinds[idx % len(all_monster_kinds)]
                m = Monster3DActor(
                    parent=app.monsters_root,
                    kind=kind,
                    name=f"3D {kind}",
                    x=0.0,
                    y=38.0,
                    hp=140.0,
                    speed_y=1.0,
                    attack_damage=10.0,
                    score_value=100,
                )
                app.monsters.append(m)

                cast_res = None
                for _ in range(10):
                    res = app.step(
                        0.05,
                        active_gesture=gesture,
                        target_norm_aim=(0.5, 0.65),
                        hand_velocity=(0.5, 0.0),
                        hand_speed=0.5,
                        preview_rgb=fake_pip,
                        camera_active=True,
                    )
                    if res is not None:
                        cast_res = res
                        break

                # Chargeable spells unleash upon pose release (or kinetic flick / Critical Mass)
                if cast_res is None and spec.is_chargeable:
                    self.assertFalse(app.mage_rig.charge_star_pivot.isHidden(), "3D Charge Star should appear while holding")
                    cast_res = app.step(0.05, active_gesture=GestureType.NONE, target_norm_aim=(0.5, 0.65))

                self.assertEqual(cast_res, spec, f"Panda3D failed to cast {gesture}")
                for _ in range(10):
                    app.step(0.06, active_gesture=GestureType.NONE, target_norm_aim=(0.5, 0.65))
                app.base.graphicsEngine.renderFrame()

            # 2b. Verify live 3D fractal electricity (Black Flash / Veil Pylon) + Exploding Curse chain blast
            app.reset_game()
            pylons = [p for p in app.world.props if p.kind == "tesla_pylon"]
            self.assertGreaterEqual(len(pylons), 2, "World should include roadside Cursed Veil Pylons")
            py = pylons[0]
            knight = Monster3DActor(app.monsters_root, "dark_knight", "Hanami", py.x + 2.0, py.y, 120.0, 0.0, 12.0, 150)
            bomber = Monster3DActor(app.monsters_root, "goblin_bomber", "Transfigured", py.x - 2.0, py.y, 20.0, 0.0, 15.0, 120)
            app.monsters = [knight, bomber]
            app._apply_3d_environmental_effect(GestureType.PEACE, py.x, py.y, radius=10.0)
            self.assertGreater(py.electrified_timer, 0.0, "Cursed electricity should energize Veil Pylon")
            app._damage_monster_3d(bomber, 40.0, (255, 160, 40), element_tag="fire")
            self.assertLess(knight.hp, 120.0, "Exploding Transfigured Human should blast nearby Curse")
            for _ in range(6):
                app.step(0.06, GestureType.FIST, (0.5, 0.65))
            app.step(0.05, GestureType.NONE, (0.5, 0.65))  # Unleash Black Flash!
            app.step(0.05, GestureType.NONE, (0.5, 0.65))
            self.assertGreater(app.vfx.electricity._geom_node.getNumGeoms(), 0, "Black Flash fractal 3D electricity Geom should be active")

            # 3. Verify Gojo Limitless: Lapse Blue (pull), Reversal Red (repel), Red+Blue -> 200% Hollow Purple & Unlimited Void!
            app.reset_game()
            curse_blue = Monster3DActor(app.monsters_root, "imp", "Grade-3 Curse", 9.0, 48.0, 350.0, 0.0, 10.0, 100)
            app.monsters = [curse_blue]
            for _ in range(6):
                app.step(0.06, GestureType.L_SIGN, (0.5, 0.65))
            app.step(0.05, GestureType.NONE, (0.5, 0.65))  # Cast Lapse: Blue near (0, ~48)
            for _ in range(8):
                app.step(0.06, GestureType.NONE, (0.5, 0.65))
            self.assertLess(abs(curse_blue.x), 7.5, "Lapse: Blue should gravitationally drag Cursed Spirits inward")

            app.reset_game()
            curse_red = Monster3DActor(app.monsters_root, "golem", "Dagon", 0.0, 46.0, 350.0, 0.0, 10.0, 100)
            app.monsters = [curse_red]
            for _ in range(6):
                app.step(0.06, GestureType.POINT, (0.5, 0.65))
            app.step(0.05, GestureType.NONE, (0.5, 0.65))  # Cast Reversal: Red
            for _ in range(14):
                app.step(0.06, GestureType.NONE, (0.5, 0.65))
            self.assertGreater(curse_red.y, 55.0, "Reversal: Red should violently blast Cursed Spirits backward")

            # Verify Tier III Overcharged Hollow Purple (Red + Blue orbiting convergence -> Avenue Trench Erasure!)
            app.reset_game()
            boss = Monster3DActor(app.monsters_root, "golem", "Mahoraga", 0.0, 38.0, 420.0, 0.0, 15.0, 300)
            app.monsters.append(boss)
            pre_ave_h = app.world.terrain.get_height_at(0.0, 34.0)
            sn_cast = None
            saw_red_blue_orbs = False
            for _ in range(42):
                r = app.step(0.05, GestureType.STAR_PINCH, (0.5, 0.65), (0.1, 0.0), 0.1)
                if not app.mage_rig.conv_blue_orb.isHidden() and not app.mage_rig.conv_red_orb.isHidden():
                    saw_red_blue_orbs = True
                if r is not None:
                    sn_cast = r
                    break
            self.assertTrue(saw_red_blue_orbs, "Charging Hollow Purple should display orbiting Blue & Red spheres before merging")
            self.assertEqual(sn_cast, SPELLS_BY_GESTURE[GestureType.STAR_PINCH])
            self.assertIn("TIER 3 OVERCHARGE", app.banner_text)
            for _ in range(15):
                app.step(0.06, GestureType.NONE, (0.5, 0.65))
            self.assertLess(boss.hp, 180.0, "200% Overcharged Hollow Purple should deal massive Imaginary Mass damage")
            self.assertLess(app.world.terrain.get_height_at(0.0, 34.0), pre_ave_h - 0.3, "Hollow Purple should carve an erasure trench")

            # Verify Domain Expansion: Unlimited Void activates cosmic sky & paralyzes curses
            app.reset_game()
            jogo = Monster3DActor(app.monsters_root, "beholder", "Jogo", 0.0, 42.0, 300.0, 1.5, 12.0, 200)
            app.monsters = [jogo]
            for _ in range(8):
                if app.step(0.05, GestureType.DUAL_PEACE, (0.5, 0.65)) is not None:
                    break
            self.assertGreater(app.domain_void_timer, 2.0)
            self.assertGreater(jogo.rooted_timer, 3.0)

            # 4. Verify Spell Manual OpenGL overlay renders cleanly across all 4 tabs
            app.manual.toggle()
            for t_i in range(4):
                app.manual.tab_index = t_i
                app.step(0.03, GestureType.STAR_PINCH, (0.5, 0.5), preview_rgb=fake_pip, camera_active=True)
            app.base.graphicsEngine.renderFrame()

            # 5. Regression: Hollow Purple erase() after detached chunks are removed via pull / distant body erase / rubble cap
            from panda3d.core import Vec3

            app.reset_game()
            bld = app.city.buildings[0]
            chunks = list(bld.chunks.values())
            # (a) Chunk detached and consumed by Lapse: Blue singularity
            app.city._detach_chunk(bld, chunks[0], Vec3(0, 0, 0))
            chunks[0].np.setPos(0.0, 10.0, 2.0)
            app.city.pull(Vec3(0.0, 10.0, 2.0), radius=12.0, strength=2.0, dt=0.1)
            self.assertTrue(chunks[0].erased)
            # (b) Chunk detached far outside building radius and erased via self.bodies loop
            app.city._detach_chunk(bld, chunks[1], Vec3(0, 0, 0))
            chunks[1].np.setPos(0.0, 95.0, 2.0)
            app.city.erase(0.0, 95.0, 6.0)
            self.assertTrue(chunks[1].erased)
            # (c) Subsequent erase() directly over the parent building must not assert on empty NodePaths
            app.city.erase(bld.x, bld.y, 12.0)

            # 6. Verify game_web Valley Environment, Exact 3D Slicing, 72m Cleave Trench, Zenith Levitation & Planet Warps!
            app.reset_game()
            # (a) 72m Earth-Rending Arcane Cleave carves a canyon trench & slices real 3D meshes with glowing caps
            mid_y = 26.0
            pre_trench_h = app.world.terrain.get_height_at(0.0, mid_y)
            initial_slicables = len(app.city.slicables)
            app._cast_spell_3d(SPELLS_BY_GESTURE[GestureType.THREE_FINGERS], power_scale=1.2)
            post_trench_h = app.world.terrain.get_height_at(0.0, mid_y)
            self.assertLess(post_trench_h, pre_trench_h - 0.6, "Arcane Cleave should carve a deep 72m canyon trench")
            if initial_slicables > 0:
                sliced_n = app.city.slice_plane_3d(
                    (app.city.slicables[0].x, app.city.slicables[0].y, app.city.slicables[0].z + 1.5),
                    (0.15, 0.0, 1.0),
                    Vec3(4.0, 2.0, 2.0),
                )
                self.assertGreaterEqual(sliced_n, 1, "Exact 3D plane slicer should slice Quaternius/kit props into two halves")
                self.assertGreaterEqual(len(app.city.cooling_caps), 1, "Sliced cross-section should spawn cooling molten caps")

            # (b) Charging Zenith levitates the player above ground & displays overhead miniature Sun + ground sigil
            app.reset_game()
            ground_z0 = app.player_pos.z
            for _ in range(8):
                app.step(0.05, GestureType.ARCANE_ZENITH, (0.5, 0.55))
            self.assertGreater(app.player_pos.z, ground_z0 + 0.5, "Charging Zenith should levitate the player skyward")
            self.assertFalse(app.vfx.zenith_preview_sun.isHidden(), "Zenith preview Sun should appear overhead")
            self.assertFalse(app.vfx.zenith_preview_sigil.isHidden(), "Zenith golden hexagram sigil should appear on ground")
            app.step(0.05, GestureType.NONE, (0.5, 0.55))  # Release to hurl Zenith Sun!

            # (c) Relativistic Black Hole + Force Push synergy warps across Verdant Meadow -> Crimson Ares -> Aetheria Prime
            app.reset_game()
            self.assertEqual(app.world.planet, "meadow")
            app._cast_spell_3d(SPELLS_BY_GESTURE[GestureType.VENOM_MIASMA], power_scale=1.0)
            self.assertIsNotNone(app.active_black_hole_pos)
            app._cast_spell_3d(SPELLS_BY_GESTURE[GestureType.FORCE_PUSH], power_scale=1.0)
            self.assertEqual(app.world.planet, "mars", "Force Push into Black Hole should warp to Crimson Ares")
            self.assertAlmostEqual(app.gravity_scale, 0.68, places=2)
            app.warp_cooldown = 0.0
            # Stepping into the Ancient Ruins Dimensional Stargate warps to Aetheria Prime!
            sg = app.world.monuments.portal_pos
            app.player_pos = Vec3(sg.x, sg.y, sg.z - 2.0)
            app.step(0.05, GestureType.NONE, (0.5, 0.5))
            self.assertEqual(app.world.planet, "aether", "Walking into Ancient Ruins Stargate should warp to Aetheria Prime")

            # (d) Bouncy Fairy Toadstools launch player skyward & Volatile Arcane Crystals trigger Nova
            app.world.set_planet("meadow")
            app.reset_game()
            ts = app.valley_toys.toadstools[0]
            app.player_pos = Vec3(ts.x, ts.y, app.world.terrain.get_height_at(ts.x, ts.y))
            app.step(0.05, GestureType.NONE, (0.5, 0.5))
            self.assertGreater(app.player_vel.z, 10.0, "Fairy Toadstool should launch wizard skyward")

            cr = app.valley_toys.crystals[0]
            app._trigger_valley_reactions(cr.x, cr.y, 4.0, 50.0)
            self.assertFalse(cr.alive, "Volatile Arcane Crystal should detonate in an Arcane Nova")
            app.base.graphicsEngine.renderFrame()

            self._check_hud_upload_and_repeated_slashes(app)
        finally:
            app.destroy()

    def _check_hud_upload_and_repeated_slashes(self, app) -> None:
        import random

        import pygame
        from panda3d.core import TextureStage

        from spellcaster.destruction import SlicableProp3D

        # The fast HUD upload must render exactly the same pixels as the original RGBA upload.
        app.reset_game()
        width, height = app.width, app.height
        rng = random.Random(3)
        app.hud_surface.fill((0, 0, 0, 0))
        for _ in range(200):
            color = tuple(rng.randrange(256) for _ in range(4))
            rect = (rng.randrange(width), rng.randrange(height), rng.randrange(1, 120), rng.randrange(1, 90))
            pygame.draw.rect(app.hud_surface, color, rect)

        def screenshot() -> bytes:
            app.base.graphicsEngine.renderFrame()
            app.base.graphicsEngine.renderFrame()
            return bytes(app.base.win.getScreenshot().getRamImage())

        app._upload_hud_texture()
        optimized = screenshot()
        stage = TextureStage.getDefault()
        scale, offset = app.hud_card.getTexScale(stage), app.hud_card.getTexOffset(stage)
        app.hud_card.clearTexTransform(stage)
        app.hud_tex.setRamImageAs(pygame.image.tobytes(app.hud_surface, "RGBA", True), "RGBA")
        original = screenshot()
        app.hud_card.setTexScale(stage, scale)
        app.hud_card.setTexOffset(stage, offset)
        self.assertEqual(optimized, original)

        # Later slashes must cut stumps after earlier falling halves have been cleaned up.
        shrine = SPELLS_BY_GESTURE[GestureType.DUAL_PALM]
        for _ in range(3):
            app._cast_spell_3d(shrine, override_title=shrine.spell_name)
            for body in [b for b in app.city.bodies if isinstance(b.owner, SlicableProp3D)]:
                app.city._destroy_body(body)
        self.assertGreater(sum(sp.gen > 1 for sp in app.city.slicables), 0)


if __name__ == "__main__":
    unittest.main()
