"""Computer vision hand landmark detection and spell gesture categorization."""

from collections import Counter, deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from spellcaster.spells import GestureType, SPELLS_BY_GESTURE, SpellCategory, SpellSpec, technique_for_pose

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = tuple(
    (conn.start, conn.end)
    for conn in mp_vision.HandLandmarksConnections.HAND_CONNECTIONS
)


@dataclass
class HandDetection:
    """Processed hand landmarks, categorized gesture, spell metadata, and aim coordinates."""

    landmarks_px: List[Tuple[int, int]]
    raw_gesture: GestureType
    gesture: GestureType
    confidence: float
    handedness: str
    finger_states: Dict[str, bool]
    palm_center: Tuple[int, int]
    aim_point: Tuple[int, int]
    spell: Optional[SpellSpec]

    @property
    def category(self) -> Optional[SpellCategory]:
        return self.spell.category if self.spell else None


def ensure_hand_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe HandLandmarker .task bundle exists locally."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    return model_path


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_deg(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
) -> float:
    """Compute interior angle ABC in degrees."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    norm_ba = math.hypot(bax, bay)
    norm_bc = math.hypot(bcx, bcy)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_val = max(-1.0, min(1.0, (bax * bcx + bay * bcy) / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cos_val))


def extract_finger_states(points: Sequence[Tuple[float, float]]) -> Dict[str, bool]:
    """
    Determine which of the 5 fingers are extended using rotation-invariant
    joint angles and palm-normalized distances.

    `points` must contain 21 2D points in MediaPipe landmark order.
    """
    wrist = points[0]
    palm_size = max(_dist(points[0], points[9]), _dist(points[5], points[17]), 1.0)

    def is_finger_extended(mcp: int, pip: int, dip: int, tip: int) -> bool:
        pip_angle = _angle_deg(points[mcp], points[pip], points[dip])
        dip_angle = _angle_deg(points[pip], points[dip], points[tip])
        tip_to_wrist = _dist(points[tip], wrist)
        pip_to_wrist = _dist(points[pip], wrist)
        tip_to_mcp = _dist(points[tip], points[mcp])
        pip_to_mcp = max(_dist(points[pip], points[mcp]), 1e-4)

        straight_joints = pip_angle > 135.0 and dip_angle > 120.0
        farther_than_pip = tip_to_wrist > pip_to_wrist * 1.06
        extended_reach = (tip_to_mcp / pip_to_mcp) > 1.25
        return straight_joints and farther_than_pip and extended_reach

    # Thumb extension uses joint straightness + separation from the index/middle knuckles
    thumb_mcp_angle = _angle_deg(points[1], points[2], points[4])
    thumb_ip_angle = _angle_deg(points[2], points[3], points[4])
    thumb_to_index_mcp = _dist(points[4], points[5]) / palm_size
    thumb_to_index_pip = _dist(points[4], points[6]) / palm_size
    thumb_to_middle_mcp = _dist(points[4], points[9]) / palm_size
    thumb_to_pinky_mcp = _dist(points[4], points[17]) / palm_size
    mcp_to_pinky_mcp = _dist(points[2], points[17]) / palm_size

    thumb_straight = thumb_mcp_angle > 142.0 and thumb_ip_angle > 138.0
    thumb_abducted = (
        thumb_to_index_mcp > 0.56
        and thumb_to_index_pip > 0.46
        and thumb_to_middle_mcp > 0.65
        and thumb_to_pinky_mcp > mcp_to_pinky_mcp * 0.95
    )
    thumb_extended = thumb_straight and thumb_abducted

    return {
        "thumb": thumb_extended,
        "index": is_finger_extended(5, 6, 7, 8),
        "middle": is_finger_extended(9, 10, 11, 12),
        "ring": is_finger_extended(13, 14, 15, 16),
        "pinky": is_finger_extended(17, 18, 19, 20),
    }


def _middle_crosses_index(points: Sequence[Tuple[float, float]], palm_size: float) -> bool:
    """True when the middle fingertip has swung over to (or past) the index fingertip's side of the hand."""
    ax, ay = points[9][0] - points[5][0], points[9][1] - points[5][1]
    alen = math.hypot(ax, ay)
    if alen < 1e-4:
        return False
    ax, ay = ax / alen, ay / alen
    mx, my = (points[5][0] + points[9][0]) * 0.5, (points[5][1] + points[9][1]) * 0.5
    idx_proj = (points[8][0] - mx) * ax + (points[8][1] - my) * ay
    mid_proj = (points[12][0] - mx) * ax + (points[12][1] - my) * ay
    return (mid_proj - idx_proj) / palm_size < 0.06


def classify_hand_landmarks(
    points: Sequence[Tuple[float, float]],
) -> Tuple[GestureType, float, Dict[str, bool]]:
    """
    Classify 21 2D hand landmarks into a `GestureType` with confidence [0..1]
    and per-finger boolean states.
    """
    if len(points) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(points)}")

    states = extract_finger_states(points)
    thumb = states["thumb"]
    index = states["index"]
    middle = states["middle"]
    ring = states["ring"]
    pinky = states["pinky"]
    palm_size = max(_dist(points[0], points[9]), _dist(points[5], points[17]), 1.0)

    # 0. Star-Pinch / OK Sign (Thumb + Index pinched/curled while Middle + Ring + Pinky fan upward!)
    pinch_dist = _dist(points[4], points[8]) / palm_size
    if middle and ring and pinky and (not index or pinch_dist < 0.42):
        if pinch_dist < 0.55 or not index:
            return GestureType.STAR_PINCH, 0.95, states

    # 1. All 4 fingers up -> Vulcan Split-V (🖖: Index+Middle paired, Ring+Pinky paired, wide Mid-Ring V-split) vs Open Palm
    if index and middle and ring and pinky:
        mid_ring_gap = _dist(points[12], points[16]) / palm_size
        idx_mid_gap = _dist(points[8], points[12]) / palm_size
        ring_pinky_gap = _dist(points[16], points[20]) / palm_size
        if mid_ring_gap > max(0.42, max(idx_mid_gap, ring_pinky_gap) * 1.45):
            return GestureType.VULCAN_BLADE, 0.94, states
        return GestureType.OPEN_PALM, (0.98 if thumb else 0.88), states

    # 2. All 4 non-thumb fingers curled -> Thumbs Up vs Closed Fist
    if not index and not middle and not ring and not pinky:
        if thumb:
            return GestureType.THUMBS_UP, 0.95, states
        return GestureType.FIST, 0.95, states

    # 3. Shaka (Thumb + Pinky) vs Pinky Spark (Only Pinky extended!)
    if not index and not middle and not ring and pinky:
        if thumb:
            return GestureType.SHAKA, 0.94, states
        return GestureType.PINKY_SPARK, 0.93, states

    # 3b. Twin Fang / Crimson Bramble (Middle + Ring extended, Index + Pinky curled)
    if not index and middle and ring and not pinky:
        return GestureType.CLAW_THORN, 0.92, states

    # 4. Index + Pinky up, Middle + Ring curled -> Spider/Arcane Sign (thumb out) vs Horns (thumb in)
    if index and not middle and not ring and pinky:
        if thumb:
            return GestureType.SPIDER, 0.95, states
        return GestureType.HORNS, 0.94, states

    # 5. Trident Three Fingers (Index + Middle + Ring up, Pinky curled)
    if index and middle and ring and not pinky:
        return GestureType.THREE_FINGERS, 0.94, states

    # 6a. Crossed fingers: Gojo's Unlimited Void sign (middle finger crossed over the index finger)
    if index and not ring and not pinky and _middle_crosses_index(points, palm_size):
        middle_reach = _dist(points[12], points[0]) / max(_dist(points[8], points[0]), 1e-4)
        if middle or middle_reach > 0.82:
            return GestureType.CROSSED_FINGERS, 0.92, states

    # 6. Peace / Victory (Index + Middle up, Ring + Pinky curled)
    if index and middle and not ring and not pinky:
        return GestureType.PEACE, 0.94, states

    # 7. Solar L-Sign (Thumb + Index abducted in L-shape) vs Index Point
    if index and not middle and not ring and not pinky:
        if thumb and (_dist(points[4], points[5]) / palm_size) > 0.64:
            return GestureType.L_SIGN, 0.94, states
        return GestureType.POINT, 0.94, states

    return GestureType.UNKNOWN, 0.40, states


class GestureSmoother:
    """Temporal majority-vote smoother for stable real-time gesture recognition and aim tracking."""

    def __init__(self, window_size: int = 5, aim_alpha: float = 0.45) -> None:
        self.window_size = max(1, window_size)
        self.aim_alpha = aim_alpha
        self._history: Deque[GestureType] = deque(maxlen=self.window_size)
        self._smoothed_aim: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._history.clear()
        self._smoothed_aim = None

    def update(
        self,
        raw_gesture: GestureType,
        raw_aim: Tuple[int, int],
    ) -> Tuple[GestureType, float, Tuple[int, int]]:
        self._history.append(raw_gesture)
        counts = Counter(self._history)
        best_gesture, votes = counts.most_common(1)[0]
        stability = votes / len(self._history)

        # Require majority consensus before switching into a castable gesture
        if best_gesture != GestureType.UNKNOWN and votes < math.ceil(len(self._history) * 0.5):
            stable_gesture = GestureType.UNKNOWN
        else:
            stable_gesture = best_gesture

        if self._smoothed_aim is None:
            self._smoothed_aim = (float(raw_aim[0]), float(raw_aim[1]))
        else:
            sx, sy = self._smoothed_aim
            self._smoothed_aim = (
                sx + self.aim_alpha * (raw_aim[0] - sx),
                sy + self.aim_alpha * (raw_aim[1] - sy),
            )

        aim_px = (int(round(self._smoothed_aim[0])), int(round(self._smoothed_aim[1])))
        return stable_gesture, stability, aim_px


class HandGestureDetector:
    """MediaPipe Tasks HandLandmarker wrapper with spell categorization and visual rune overlay."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        num_hands: int = 2,
        min_detection_confidence: float = 0.58,
        min_tracking_confidence: float = 0.52,
        smoothing_window: int = 5,
    ) -> None:
        resolved_model = ensure_hand_model(model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._smoothers: Dict[str, GestureSmoother] = {
            side: GestureSmoother(window_size=smoothing_window) for side in ("Left", "Right")
        }
        self._last_timestamp_ms: int = 0

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandGestureDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset_tracking(self) -> None:
        for smoother in self._smoothers.values():
            smoother.reset()

    def detect_hands(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> List[HandDetection]:
        """Return up to two hands in screen order, smoothing unambiguous hand identities."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if timestamp_ms is None:
            timestamp_ms = self._last_timestamp_ms + 33
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            self.reset_tracking()
            return []

        raw_entries = []
        for idx, landmarks in enumerate(result.hand_landmarks):
            handedness = "Unknown"
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                handedness = result.handedness[idx][0].category_name or "Unknown"
            pts_float = [(lm.x * w, lm.y * h) for lm in landmarks]
            palm_indices = (0, 5, 9, 13, 17)
            palm_x = int(round(sum(pts_float[i][0] for i in palm_indices) / len(palm_indices)))
            palm_y = int(round(sum(pts_float[i][1] for i in palm_indices) / len(palm_indices)))
            raw_entries.append((palm_x, palm_y, handedness, pts_float))

        # A missing or duplicate identity cannot safely reuse a previous hand's history.
        side_counts = Counter(entry[2] for entry in raw_entries)
        for side, smoother in self._smoothers.items():
            if side_counts[side] != 1:
                smoother.reset()
        raw_entries.sort(key=lambda item: item[0])

        detections: List[HandDetection] = []
        for palm_x, palm_y, handedness, pts_float in raw_entries[:2]:
            pts_px = [(int(round(px)), int(round(py))) for px, py in pts_float]
            raw_gesture, raw_conf, finger_states = classify_hand_landmarks(pts_float)
            palm_center = (palm_x, palm_y)

            if raw_gesture in (GestureType.POINT, GestureType.L_SIGN):
                raw_aim = pts_px[8]
            elif raw_gesture in (GestureType.PEACE, GestureType.THREE_FINGERS):
                raw_aim = (
                    (pts_px[8][0] + pts_px[12][0]) // 2,
                    (pts_px[8][1] + pts_px[12][1]) // 2,
                )
            else:
                raw_aim = palm_center

            smoother = self._smoothers.get(handedness)
            if smoother is not None and side_counts[handedness] == 1:
                gesture, stability, smooth_aim = smoother.update(raw_gesture, raw_aim)
            else:
                gesture, stability, smooth_aim = raw_gesture, 1.0, raw_aim
            spell = SPELLS_BY_GESTURE.get(technique_for_pose(gesture))
            confidence = round(raw_conf * stability, 2)

            detections.append(
                HandDetection(
                    landmarks_px=pts_px,
                    raw_gesture=raw_gesture,
                    gesture=gesture,
                    confidence=confidence,
                    handedness=handedness,
                    finger_states=finger_states,
                    palm_center=palm_center,
                    aim_point=smooth_aim,
                    spell=spell,
                )
            )

        return detections

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None) -> Optional[HandDetection]:
        """Detect primary hand (backward-compatible single-hand entry point)."""
        hands = self.detect_hands(frame_bgr, timestamp_ms=timestamp_ms)
        return hands[0] if hands else None

    @staticmethod
    def draw_hand_magic_overlay(
        frame: np.ndarray,
        detection: HandDetection,
        charge_ratio: float = 0.0,
        phase_rad: float = 0.0,
    ) -> None:
        """Render glowing hand skeleton, arcane palm sigil, and spell charge ring."""
        color = detection.spell.color_bgr if detection.spell else (180, 180, 180)
        pts = detection.landmarks_px

        # Draw skeletal connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, pts[start_idx], pts[end_idx], (40, 40, 40), 4, cv2.LINE_AA)
            cv2.line(frame, pts[start_idx], pts[end_idx], color, 2, cv2.LINE_AA)

        # Draw joint nodes
        fingertip_ids = {4, 8, 12, 16, 20}
        for idx, pt in enumerate(pts):
            radius = 6 if idx in fingertip_ids else 4
            cv2.circle(frame, pt, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, radius, (255, 255, 255) if idx in fingertip_ids else color, -1, cv2.LINE_AA)

        # Rotating arcane rune around palm when a valid spell pose is held
        px, py = detection.palm_center
        if detection.spell is not None:
            sigil_radius = 38
            cv2.circle(frame, (px, py), sigil_radius, color, 1, cv2.LINE_AA)
            # Inner rotating hexagram / triangle pair
            for offset in (0.0, math.pi / 3.0):
                tri = []
                for k in range(3):
                    ang = phase_rad + offset + k * (2.0 * math.pi / 3.0)
                    tri.append(
                        (
                            int(round(px + math.cos(ang) * (sigil_radius - 6))),
                            int(round(py + math.sin(ang) * (sigil_radius - 6))),
                        )
                    )
                cv2.polylines(frame, [np.array(tri, dtype=np.int32)], True, color, 1, cv2.LINE_AA)

            # Charge arc around aim point
            ax, ay = detection.aim_point
            cv2.circle(frame, (ax, ay), 22, (70, 70, 70), 2, cv2.LINE_AA)
            if charge_ratio > 0.02:
                end_deg = int(round(360.0 * min(1.0, charge_ratio)))
                cv2.ellipse(
                    frame,
                    (ax, ay),
                    (26, 26),
                    -90,
                    0,
                    end_deg,
                    color,
                    4,
                    cv2.LINE_AA,
                )
            cv2.circle(frame, (ax, ay), 5, (255, 255, 255), -1, cv2.LINE_AA)
