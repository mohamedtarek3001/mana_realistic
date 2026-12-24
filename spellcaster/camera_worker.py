"""Background webcam capture and MediaPipe hand-gesture worker thread."""

from contextlib import ExitStack
from dataclasses import dataclass, field
import logging
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from spellcaster.gesture_detector import HandDetection, HandGestureDetector
from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, resolve_dual_hand_gesture, technique_for_pose


logger = logging.getLogger(__name__)
_FRAME_TIMEOUT_SECONDS = 0.5


@dataclass
class CameraFrameState:
    """Thread-safe snapshot of latest 1-or-2-hand CV detections, velocity, and RGB preview."""

    detection: Optional[HandDetection]
    hands: List[HandDetection] = field(default_factory=list)
    resolved_gesture: GestureType = GestureType.NONE
    norm_aim: Tuple[float, float] = (0.5, 0.5)
    norm_palm: Tuple[float, float] = (0.5, 0.6)
    hand_velocity: Tuple[float, float] = (0.0, 0.0)
    hand_speed: float = 0.0
    palm_growth: float = 0.0
    preview_rgb: Optional[np.ndarray] = None
    fps: float = 0.0
    camera_active: bool = False


class CameraGestureWorker:
    """
    Captures webcam frames and runs MediaPipe hand gesture classification on a
    background thread so the Pygame 60 FPS render loop never blocks on camera I/O.
    """

    def __init__(
        self,
        camera_index: int = 0,
        capture_width: int = 640,
        capture_height: int = 480,
        preview_size: Tuple[int, int] = (260, 165),
        enabled: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.preview_size = preview_size
        self.enabled = enabled

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._charge_ratio: float = 0.0
        self._phase_rad: float = 0.0

        self._state = CameraFrameState(detection=None)
        self._last_frame_at = 0.0

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="CameraGestureWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def set_visual_feedback(self, charge_ratio: float, phase_rad: float) -> None:
        with self._lock:
            self._charge_ratio = charge_ratio
            self._phase_rad = phase_rad

    def get_state(self) -> CameraFrameState:
        with self._lock:
            if self._state.camera_active and time.perf_counter() - self._last_frame_at >= _FRAME_TIMEOUT_SECONDS:
                self._invalidate_frame_locked()
            return self._state

    def _invalidate_frame_locked(self) -> None:
        if self._state.camera_active:
            logger.warning("Camera %d stopped delivering frames; clearing hand input", self.camera_index)
            self._state = CameraFrameState(detection=None)

    def _run_loop(self) -> None:
        with ExitStack() as resources:
            cap = cv2.VideoCapture(self.camera_index)
            if cap is not None:
                resources.callback(cap.release)
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._invalidate_frame_locked()
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)

            detector = HandGestureDetector(num_hands=2)
            resources.callback(detector.close)
            prev_t: Optional[float] = None
            fps_smooth = 30.0
            prev_track_pt: Optional[Tuple[float, float]] = None
            vel_smooth = [0.0, 0.0]

            while not self._stop_event.is_set():
                ok, raw = cap.read()
                if not ok or raw is None:
                    with self._lock:
                        self._invalidate_frame_locked()
                    prev_t = None
                    time.sleep(0.01)
                    continue

                now = time.perf_counter()
                if prev_t is None or now - prev_t >= _FRAME_TIMEOUT_SECONDS:
                    detector.reset_tracking()
                    prev_track_pt = None
                    vel_smooth[:] = (0.0, 0.0)
                    fps_smooth = 30.0
                    dt = 1.0 / fps_smooth
                else:
                    dt = max(1e-3, now - prev_t)
                prev_t = now
                fps_smooth = fps_smooth * 0.85 + (1.0 / dt) * 0.15

                frame_bgr = cv2.flip(raw, 1)
                fh, fw = frame_bgr.shape[:2]
                hands = detector.detect_hands(frame_bgr, timestamp_ms=int(now * 1000))

                with self._lock:
                    charge_ratio = self._charge_ratio
                    phase_rad = self._phase_rad

                resolved_gesture = GestureType.NONE
                primary: Optional[HandDetection] = None

                if hands:
                    for h_det in hands:
                        HandGestureDetector.draw_hand_magic_overlay(
                            frame_bgr,
                            h_det,
                            charge_ratio=charge_ratio,
                            phase_rad=phase_rad,
                        )

                    if len(hands) >= 2:
                        fusion = resolve_dual_hand_gesture(
                            hands[0].gesture,
                            hands[1].gesture,
                            hands[0].landmarks_px,
                            hands[1].landmarks_px,
                        )
                        if fusion is not None:
                            resolved_gesture = fusion
                            primary = hands[0]
                            fusion_col = SPELLS_BY_GESTURE[fusion].color_bgr
                            p0 = hands[0].palm_center
                            p1 = hands[1].palm_center
                            # Draw glowing dual-hand arcane tether beam on webcam preview
                            cv2.line(frame_bgr, p0, p1, fusion_col, 5, cv2.LINE_AA)
                            cv2.line(frame_bgr, p0, p1, (255, 255, 255), 2, cv2.LINE_AA)
                            mid_pt = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
                            cv2.circle(frame_bgr, mid_pt, 14, fusion_col, -1, cv2.LINE_AA)
                            cv2.circle(frame_bgr, mid_pt, 7, (255, 255, 255), -1, cv2.LINE_AA)
                            aim_px = mid_pt
                            palm_px = mid_pt
                        else:
                            # Dual-hand independent control: pick active spell hand, steer smoothly with right/aim hand
                            spell_hands = [h for h in hands if h.spell is not None]
                            primary = spell_hands[-1] if spell_hands else hands[-1]
                            resolved_gesture = technique_for_pose(primary.gesture)
                            steer_hand = hands[-1]  # rightmost hand (user's right hand in mirror) steers pointer
                            aim_px = steer_hand.aim_point
                            palm_px = steer_hand.palm_center
                    else:
                        primary = hands[0]
                        resolved_gesture = technique_for_pose(primary.gesture)
                        aim_px = primary.aim_point
                        palm_px = primary.palm_center

                    norm_aim = (
                        max(0.0, min(1.0, aim_px[0] / max(1, fw))),
                        max(0.0, min(1.0, aim_px[1] / max(1, fh))),
                    )
                    norm_palm = (
                        max(0.0, min(1.0, palm_px[0] / max(1, fw))),
                        max(0.0, min(1.0, palm_px[1] / max(1, fh))),
                    )
                    track_pt = (
                        0.65 * norm_palm[0] + 0.35 * norm_aim[0],
                        0.65 * norm_palm[1] + 0.35 * norm_aim[1],
                    )
                    if prev_track_pt is not None:
                        inst_vx = (track_pt[0] - prev_track_pt[0]) / dt
                        inst_vy = (track_pt[1] - prev_track_pt[1]) / dt
                        vel_smooth[0] = vel_smooth[0] * 0.55 + inst_vx * 0.45
                        vel_smooth[1] = vel_smooth[1] * 0.55 + inst_vy * 0.45
                    prev_track_pt = track_pt

                    # Kinetic palm growth rate (pushing open palm toward camera -> Force Push skill!)
                    pts_p = primary.landmarks_px
                    cur_ps = max(12.0, ((pts_p[0][0] - pts_p[9][0]) ** 2 + (pts_p[0][1] - pts_p[9][1]) ** 2) ** 0.5)
                    prev_ps = getattr(self, "_prev_palm_px", None)
                    inst_growth = ((cur_ps / prev_ps) - 1.0) / dt if prev_ps is not None else 0.0
                    self._prev_palm_px = cur_ps
                    palm_growth = getattr(self, "_smooth_growth", 0.0) * 0.65 + inst_growth * 0.35
                    self._smooth_growth = palm_growth

                    hand_speed = float((vel_smooth[0] ** 2 + vel_smooth[1] ** 2) ** 0.5)
                    if hand_speed > 0.08:
                        end_x = int(round(palm_px[0] + vel_smooth[0] * 65.0))
                        end_y = int(round(palm_px[1] + vel_smooth[1] * 65.0))
                        cv2.arrowedLine(
                            frame_bgr,
                            palm_px,
                            (end_x, end_y),
                            (60, 235, 255),
                            3,
                            cv2.LINE_AA,
                            tipLength=0.28,
                        )
                else:
                    norm_aim = (0.5, 0.5)
                    norm_palm = (0.5, 0.6)
                    prev_track_pt = None
                    self._prev_palm_px = None
                    self._smooth_growth = 0.0
                    palm_growth = 0.0
                    vel_smooth[0] *= 0.6
                    vel_smooth[1] *= 0.6
                    hand_speed = float((vel_smooth[0] ** 2 + vel_smooth[1] ** 2) ** 0.5)

                preview_bgr = cv2.resize(frame_bgr, self.preview_size, interpolation=cv2.INTER_AREA)
                preview_rgb = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)

                with self._lock:
                    self._last_frame_at = now
                    self._state = CameraFrameState(
                        detection=primary,
                        hands=hands,
                        resolved_gesture=resolved_gesture,
                        norm_aim=norm_aim,
                        norm_palm=norm_palm,
                        hand_velocity=(vel_smooth[0], vel_smooth[1]),
                        hand_speed=hand_speed,
                        palm_growth=palm_growth,
                        preview_rgb=preview_rgb,
                        fps=fps_smooth,
                        camera_active=True,
                    )
