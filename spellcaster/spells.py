"""Jujutsu Kaisen cursed techniques of Satoru Gojo, Ryomen Sukuna and Yuji Itadori."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple


class GestureType(str, Enum):
    """Detected hand POSES (and technique slots). Some poses have no technique of their own."""

    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    L_SIGN = "L_SIGN"               # [1] Gojo - Lapse: Blue
    POINT = "POINT"                 # [2] Gojo - Reversal: Red
    OPEN_PALM = "OPEN_PALM"         # [3] Gojo - Neutral Limitless: Infinity
    FIST = "FIST"                   # [4] Yuji - Divergent Fist / Black Flash
    PEACE = "PEACE"                 # [5] Gojo - Six Eyes Overload
    THUMBS_UP = "THUMBS_UP"         # [6] Reverse Cursed Technique
    SPIDER = "SPIDER"               # Pose: thumb + index + pinky (also casts Hollow Purple)
    HORNS = "HORNS"                 # Pose: index + pinky (canon Hollow Purple sign / Enmaten half)
    THREE_FINGERS = "THREE_FINGERS" # Pose only
    SHAKA = "SHAKA"                 # Pose only
    STAR_PINCH = "STAR_PINCH"       # [E] Gojo - Hollow Technique: Purple
    PINKY_SPARK = "PINKY_SPARK"     # Pose only
    VULCAN_BLADE = "VULCAN_BLADE"   # [T] Sukuna - Dismantle
    CLAW_THORN = "CLAW_THORN"       # [Y] Sukuna - Cleave
    CROSSED_FINGERS = "CROSSED_FINGERS"  # Pose: middle crossed over index (Gojo's Unlimited Void sign)
    FIRESTORM_FUSION = "FIRESTORM_FUSION"  # [B] Gojo - 200% Hollow Purple (Red + Blue)
    DUAL_PEACE = "DUAL_PEACE"              # [V] Gojo - Domain Expansion: Unlimited Void
    DUAL_PALM = "DUAL_PALM"                # [Z] Sukuna - Domain Expansion: Malevolent Shrine
    DUAL_FIST = "DUAL_FIST"                # [X] Yuji - Black Flash Barrage
    DUAL_HORNS = "DUAL_HORNS"              # [N] Yuji - Piercing Blood
    DUAL_SPIDER = "DUAL_SPIDER"            # [G] Gojo - Unlimited Hollow Nuke
    SOLAR_SPIRIT = "SOLAR_SPIRIT"          # [F] Sukuna - Divine Flame: Open (Fuga)
    VENOM_MIASMA = "VENOM_MIASMA"          # Unused slot


class SpellCategory(str, Enum):
    OFFENSE = "LIMITLESS / OFFENSE"
    BEAM = "LAPSE ATTRACTION"
    AOE_OFFENSE = "BLACK FLASH"
    DEFENSE = "INFINITY BARRIER"
    CROWD_CONTROL = "CURSED STASIS"
    SUPPORT = "REVERSE CURSED"
    ULTIMATE = "MAXIMUM TECHNIQUE"
    FUSION = "DOMAIN EXPANSION"
    CHARGEABLE = "HOLLOW PURPLE"


FingerTuple = Tuple[bool, bool, bool, bool, bool]  # (thumb, index, middle, ring, pinky)


@dataclass(frozen=True)
class SpellSpec:
    gesture: GestureType
    gesture_label: str
    finger_hint: str
    spell_name: str
    category: SpellCategory
    element: str
    color_bgr: Tuple[int, int, int]
    mana_cost: float
    cooldown: float
    damage: float
    radius: float
    charge_time: float
    description: str
    is_two_handed: bool = False
    hand_diagrams: Tuple[FingerTuple, ...] = ((False, True, False, False, False),)
    key_hint: str = ""
    is_chargeable: bool = False
    max_charge_time: float = 1.65
    tier_names: Tuple[str, str, str] = ("", "", "")
    lore: str = ""
    sorcerer: str = "GOJO"


SPELLS_BY_GESTURE: Dict[GestureType, SpellSpec] = {
    # --- GOJO LIMITLESS CORE & SINGLE-HAND SORCERER TECHNIQUES (14) ---
    GestureType.L_SIGN: SpellSpec(
        gesture=GestureType.L_SIGN,
        gesture_label="Azure Open-L Sign",
        finger_hint="Thumb + Index ('L' - Hold to Charge!)",
        spell_name="Lapse: Blue",
        category=SpellCategory.BEAM,
        element="Limitless (Attraction)",
        color_bgr=(255, 165, 20),
        mana_cost=0.0,
        cooldown=0.42,
        damage=58.0,
        radius=260.0,
        charge_time=0.22,
        description="Gojo's Cursed Technique Lapse: Blue (Ao)! Violently drags Cursed Spirits & debris inward into a crushing azure negative-space sphere!",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, False),),
        key_hint="1",
        is_chargeable=True,
        max_charge_time=1.60,
        tier_names=("Lapse: Blue", "Maximum Output: Blue", "AZURE SINGULARITY"),
    ),
    GestureType.POINT: SpellSpec(
        gesture=GestureType.POINT,
        gesture_label="Gojo Index Point",
        finger_hint="Single Index Finger Up (Hold to Charge!)",
        spell_name="Reversal: Red",
        category=SpellCategory.OFFENSE,
        element="Limitless (Repulsion)",
        color_bgr=(50, 32, 255),
        mana_cost=0.0,
        cooldown=0.34,
        damage=66.0,
        radius=210.0,
        charge_time=0.22,
        description="Gojo's Cursed Technique Reversal: Red (Aka)! Condenses a crimson star on your index fingertip & blasts curses violently backward!",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, False),),
        key_hint="2",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("Reversal: Red", "Maximum Output: Red", "CRIMSON REVERSAL STAR"),
    ),
    GestureType.STAR_PINCH: SpellSpec(
        gesture=GestureType.STAR_PINCH,
        gesture_label="Hollow Purple Seal",
        finger_hint="Index + Pinky out, others folded (Hold!)",
        spell_name="Hollow Purple",
        category=SpellCategory.CHARGEABLE,
        element="Imaginary Mass",
        color_bgr=(255, 65, 195),
        mana_cost=0.0,
        cooldown=1.15,
        damage=128.0,
        radius=340.0,
        charge_time=0.26,
        description="Kyoshiki: Murasaki! Collides spinning Blue & Red spheres in front of your hand into Imaginary Mass Purple, erasing everything down the avenue!",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, True),),
        key_hint="E",
        is_chargeable=True,
        max_charge_time=1.80,
        tier_names=("Hollow Purple", "Imaginary Mass: Purple", "200% HOLLOW PURPLE"),
        lore="CANON SIGN: index + pinky extended, rest folded (JJK wiki: Hollow Technique: Purple).",
    ),
    GestureType.OPEN_PALM: SpellSpec(
        gesture=GestureType.OPEN_PALM,
        gesture_label="Infinity Open Palm",
        finger_hint="All 5 fingers open ('Stop')",
        spell_name="Limitless: Infinity",
        category=SpellCategory.DEFENSE,
        element="Neutral Limitless",
        color_bgr=(255, 228, 120),
        mana_cost=0.0,
        cooldown=0.80,
        damage=22.0,
        radius=185.0,
        charge_time=0.22,
        description="Neutral Limitless (Mugen): Divides space infinitely so Cursed Spirit strikes halt mid-air at zero velocity!",
        is_two_handed=False,
        hand_diagrams=((True, True, True, True, True),),
        key_hint="3",
    ),
    GestureType.FIST: SpellSpec(
        gesture=GestureType.FIST,
        gesture_label="Yuji: Divergent Fist",
        finger_hint="Closed Fist (Hold for Black Flash!)",
        spell_name="Black Flash",
        category=SpellCategory.AOE_OFFENSE,
        element="Spatial Distortion",
        color_bgr=(45, 18, 245),
        mana_cost=0.0,
        cooldown=0.60,
        damage=82.0,
        radius=215.0,
        charge_time=0.26,
        description="Yuji Itadori's Kokusen! Cursed energy hits within 0.000001s of the punch, distorting space in a pitch-black & crimson flash at 2.5x force!",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, False),),
        key_hint="4",
        is_chargeable=True,
        max_charge_time=1.60,
        tier_names=("Divergent Fist", "Black Flash", "ZONE BLACK FLASH"),
        lore="Yuji Itadori: Divergent Fist's delayed cursed-energy impact; perfect timing triggers Black Flash.",
        sorcerer="YUJI",
    ),
    GestureType.PEACE: SpellSpec(
        gesture=GestureType.PEACE,
        gesture_label="Six Eyes Focus (Peace)",
        finger_hint="Index + Middle Raised, apart (Hold to Charge!)",
        spell_name="Six Eyes: Overload",
        category=SpellCategory.CROWD_CONTROL,
        element="Six Eyes Void",
        color_bgr=(255, 235, 185),
        mana_cost=0.0,
        cooldown=0.55,
        damage=54.0,
        radius=280.0,
        charge_time=0.24,
        description="A flash of infinite information from the Six Eyes paralyzes & shocks up to 7 Cursed Spirits. (Cross the fingers instead for the full Domain!)",
        is_two_handed=False,
        hand_diagrams=((False, True, True, False, False),),
        key_hint="5",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("0.2s Void Flash", "Sensory Overload", "UNLIMITED VOID RIFT"),
        lore="Game-original pose. Canon Unlimited Void uses CROSSED fingers (see Domain: Unlimited Void).",
    ),
    GestureType.THUMBS_UP: SpellSpec(
        gesture=GestureType.THUMBS_UP,
        gesture_label="Positive Core Sign",
        finger_hint="Only Thumb extended",
        spell_name="Reverse Cursed Tech",
        category=SpellCategory.SUPPORT,
        element="Positive Energy",
        color_bgr=(155, 255, 175),
        mana_cost=0.0,
        cooldown=1.05,
        damage=0.0,
        radius=160.0,
        charge_time=0.26,
        description="Multiplies negative Cursed Energy against itself to heal +32 Vitality and restore shattered ward ground!",
        is_two_handed=False,
        hand_diagrams=((True, False, False, False, False),),
        key_hint="6",
    ),
    GestureType.VULCAN_BLADE: SpellSpec(
        gesture=GestureType.VULCAN_BLADE,
        gesture_label="Shrine Split-V",
        finger_hint="4 Fingers Up + Split Mid/Ring Gap",
        spell_name="Sukuna: Dismantle",
        category=SpellCategory.OFFENSE,
        element="Shrine Slash",
        color_bgr=(215, 235, 255),
        mana_cost=0.0,
        cooldown=0.45,
        damage=58.0,
        radius=215.0,
        charge_time=0.20,
        description="Ryomen Sukuna's Kai! Launches 3 razor spatial slash crescents that shred armored Disaster Curses!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, True, True),),
        key_hint="T",
        lore="Sukuna: Dismantle, the default ranged slash of his Shrine technique.",
        sorcerer="SUKUNA",
    ),
    GestureType.CLAW_THORN: SpellSpec(
        gesture=GestureType.CLAW_THORN,
        gesture_label="Shrine Hook (Mid+Ring)",
        finger_hint="Middle + Ring fingers up",
        spell_name="Sukuna: Cleave",
        category=SpellCategory.OFFENSE,
        element="Shrine Slash",
        color_bgr=(70, 30, 240),
        mana_cost=0.0,
        cooldown=0.55,
        damage=74.0,
        radius=200.0,
        charge_time=0.22,
        description="Hachi! A touch-range slash that adjusts itself to the target's toughness and cursed energy, carving it apart in one stroke.",
        is_two_handed=False,
        hand_diagrams=((False, False, True, True, False),),
        key_hint="Y",
        lore="Sukuna: Cleave adapts to the target's toughness & cursed energy. Pose is game-original.",
        sorcerer="SUKUNA",
    ),
    # --- 8 TWO-HANDED DOMAIN EXPANSIONS & CONVERGENCE FUSIONS ---
    GestureType.FIRESTORM_FUSION: SpellSpec(
        gesture=GestureType.FIRESTORM_FUSION,
        gesture_label="Red (Point) + Blue (L/Palm)",
        finger_hint="Hand 1: Point [Red] | Hand 2: L-Sign/Palm [Blue]",
        spell_name="200% Hollow Purple",
        category=SpellCategory.CHARGEABLE,
        element="Limitless Convergence",
        color_bgr=(255, 55, 210),
        mana_cost=0.0,
        cooldown=1.35,
        damage=165.0,
        radius=390.0,
        charge_time=0.28,
        description="2-Hand Gojo Ritual! Left hand forms Blue, Right hand forms Red — hold to fuse both orbs into 200% Output Hollow Purple!",
        is_two_handed=True,
        hand_diagrams=((False, True, False, False, False), (True, True, False, False, False)),
        key_hint="B",
        is_chargeable=True,
        max_charge_time=1.85,
        tier_names=("Convergence: Purple", "Chanted Hollow Purple", "200% HOLLOW PURPLE"),
    ),
    GestureType.DUAL_PEACE: SpellSpec(
        gesture=GestureType.DUAL_PEACE,
        gesture_label="Crossed Fingers (Void Sign)",
        finger_hint="One hand: Index + Middle up and CROSSED, others folded",
        spell_name="Domain: Unlimited Void",
        category=SpellCategory.FUSION,
        element="Gojo Domain Expansion",
        color_bgr=(255, 230, 145),
        mana_cost=0.0,
        cooldown=1.45,
        damage=105.0,
        radius=360.0,
        charge_time=0.30,
        description="Ryoiki Tenkai: Muryokusho! Unveils Gojo's cosmic event horizon across Shibuya, stunning ALL curses in infinite void!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, False, False),),
        key_hint="V",
        lore="CANON SIGN: Gojo crosses his middle finger over his index finger to expand Unlimited Void.",
    ),
    GestureType.DUAL_PALM: SpellSpec(
        gesture=GestureType.DUAL_PALM,
        gesture_label="Enmaten Seal (2 Hands)",
        finger_hint="Both Hands: Index + Pinky up, middle/ring folded, hands joined",
        spell_name="Malevolent Shrine",
        category=SpellCategory.FUSION,
        element="Sukuna Domain Expansion",
        color_bgr=(55, 45, 245),
        mana_cost=0.0,
        cooldown=1.40,
        damage=92.0,
        radius=340.0,
        charge_time=0.30,
        description="Ryoiki Tenkai: Fukuma Mizushi! Sweeps a relentless tempest of Cleave & Dismantle slashes across the entire ward!",
        is_two_handed=True,
        hand_diagrams=((False, True, False, False, True), (False, True, False, False, True)),
        key_hint="Z",
        lore="CANON SIGN: two-handed Enma Palm Sign (Enmaten no Shoin), mudra of the Buddhist god of death.",
        sorcerer="SUKUNA",
    ),
    GestureType.SOLAR_SPIRIT: SpellSpec(
        gesture=GestureType.SOLAR_SPIRIT,
        gesture_label="Divine Fire Arrow",
        finger_hint="Both Hands: Thumbs Up (Hold to Draw!)",
        spell_name="Divine Flame: Fuga",
        category=SpellCategory.CHARGEABLE,
        element="Kamino / Open",
        color_bgr=(75, 215, 255),
        mana_cost=0.0,
        cooldown=1.55,
        damage=148.0,
        radius=400.0,
        charge_time=0.32,
        description="Sukuna's 'Open' (Fuga)! Hold both hands to draw a thermobaric golden cursed-fire arrow and incinerate the ward!",
        is_two_handed=True,
        hand_diagrams=((True, False, False, False, False), (True, False, False, False, False)),
        key_hint="F",
        is_chargeable=True,
        max_charge_time=1.90,
        tier_names=("Flame Arrow", "Kamino Pillar", "DIVINE FLAME: FUGA"),
        sorcerer="SUKUNA",
    ),
    GestureType.DUAL_SPIDER: SpellSpec(
        gesture=GestureType.DUAL_SPIDER,
        gesture_label="Dual Limitless Seals",
        finger_hint="Both Hands: Thumb+Idx+Pinky or Pinch",
        spell_name="Unlimited Hollow Nuke",
        category=SpellCategory.CHARGEABLE,
        element="Shinjuku Showdown",
        color_bgr=(255, 95, 245),
        mana_cost=0.0,
        cooldown=1.60,
        damage=155.0,
        radius=410.0,
        charge_time=0.34,
        description="Gojo's Shinjuku Showdown Climax! Collides remote Blue & Red overhead into an omnidirectional Hollow Purple nuke!",
        is_two_handed=True,
        hand_diagrams=((True, True, False, False, True), (True, True, False, False, True)),
        key_hint="G",
        is_chargeable=True,
        max_charge_time=1.85,
        tier_names=("Remote Convergence", "Ad-Lib Hollow Sphere", "UNLIMITED HOLLOW NUKE"),
    ),
    GestureType.DUAL_FIST: SpellSpec(
        gesture=GestureType.DUAL_FIST,
        gesture_label="Yuji: Twin Fists",
        finger_hint="Both Hands: Closed fists",
        spell_name="Black Flash Barrage",
        category=SpellCategory.FUSION,
        element="Spatial Distortion",
        color_bgr=(40, 10, 235),
        mana_cost=0.0,
        cooldown=1.35,
        damage=70.0,
        radius=350.0,
        charge_time=0.30,
        description="In the zone, Yuji chains Black Flash after Black Flash — four consecutive spatial distortions tear through the nearest curses.",
        is_two_handed=True,
        hand_diagrams=((False, False, False, False, False), (False, False, False, False, False)),
        key_hint="X",
        lore="Yuji Itadori: consecutive Black Flashes once he enters 'the zone' (vs. Mahito, vs. Sukuna).",
        sorcerer="YUJI",
    ),
    GestureType.DUAL_HORNS: SpellSpec(
        gesture=GestureType.DUAL_HORNS,
        gesture_label="Yuji: Pressed Palms",
        finger_hint="Both Hands: Open palms pressed together",
        spell_name="Piercing Blood",
        category=SpellCategory.BEAM,
        element="Blood Manipulation",
        color_bgr=(40, 20, 220),
        mana_cost=0.0,
        cooldown=1.10,
        damage=96.0,
        radius=300.0,
        charge_time=0.28,
        description="Yuji compresses his blood between pressed palms and releases it as a supersonic crimson line that pierces everything in its path.",
        is_two_handed=True,
        hand_diagrams=((True, True, True, True, True), (True, True, True, True, True)),
        key_hint="N",
        lore="CANON SIGN: palms pressed together to compress blood before firing Piercing Blood.",
        sorcerer="YUJI",
    ),
}

SINGLE_HAND_SPELLS: Dict[GestureType, SpellSpec] = {
    g: sp for g, sp in SPELLS_BY_GESTURE.items() if not sp.is_two_handed
}

TWO_HAND_SPELLS: Dict[GestureType, SpellSpec] = {
    g: sp for g, sp in SPELLS_BY_GESTURE.items() if sp.is_two_handed
}


# Physical single-hand pose -> technique slot. Poses not listed map to the slot of the same name.
POSE_TO_TECHNIQUE: Dict[GestureType, GestureType] = {
    GestureType.HORNS: GestureType.STAR_PINCH,            # Index + pinky = Hollow Purple (canon sign)
    GestureType.SPIDER: GestureType.STAR_PINCH,           # Same sign with the thumb relaxed outward
    GestureType.CROSSED_FINGERS: GestureType.DUAL_PEACE,  # Crossed fingers = Unlimited Void (canon sign)
}


def technique_for_pose(pose: GestureType) -> GestureType:
    """Translate a detected single-hand pose into the technique it casts."""
    if pose in (GestureType.NONE, GestureType.UNKNOWN):
        return pose
    tech = POSE_TO_TECHNIQUE.get(pose, pose)
    return tech if tech in SPELLS_BY_GESTURE else GestureType.UNKNOWN


def _palms_pressed(
    pts_a: Optional[List[Tuple[float, float]]],
    pts_b: Optional[List[Tuple[float, float]]],
) -> bool:
    """Piercing Blood: both palms pressed together (palm centres close relative to hand size)."""
    if not pts_a or not pts_b or len(pts_a) < 21 or len(pts_b) < 21:
        return True  # No geometry (keyboard / tests): accept the pose pair as-is
    palm = max(math.hypot(pts_a[0][0] - pts_a[9][0], pts_a[0][1] - pts_a[9][1]), 1.0)
    ca = ((pts_a[0][0] + pts_a[9][0]) * 0.5, (pts_a[0][1] + pts_a[9][1]) * 0.5)
    cb = ((pts_b[0][0] + pts_b[9][0]) * 0.5, (pts_b[0][1] + pts_b[9][1]) * 0.5)
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / palm < 1.1


def resolve_dual_hand_gesture(
    g1: GestureType,
    g2: GestureType,
    pts1: Optional[List[Tuple[float, float]]] = None,
    pts2: Optional[List[Tuple[float, float]]] = None,
) -> Optional[GestureType]:
    """Map a pair of simultaneous single-hand POSES into a two-handed technique."""
    pair = {g1, g2}
    # Gojo Red (Point) + Blue (L-Sign / Open Palm / Three Fingers) -> 200% Hollow Purple
    if pair in (
        {GestureType.POINT, GestureType.L_SIGN},
        {GestureType.POINT, GestureType.OPEN_PALM},
        {GestureType.POINT, GestureType.THREE_FINGERS},
        {GestureType.L_SIGN, GestureType.OPEN_PALM},
    ):
        return GestureType.FIRESTORM_FUSION
    # Sukuna's Enmaten seal: both hands index + pinky up -> Malevolent Shrine
    if pair <= {GestureType.HORNS, GestureType.SPIDER} and GestureType.HORNS in pair:
        return GestureType.DUAL_PALM
    # Yuji's Piercing Blood: open palms pressed together
    if g1 == GestureType.OPEN_PALM and g2 == GestureType.OPEN_PALM and _palms_pressed(pts1, pts2):
        return GestureType.DUAL_HORNS
    # Yuji's Black Flash Barrage: both fists
    if g1 == GestureType.FIST and g2 == GestureType.FIST:
        return GestureType.DUAL_FIST
    # Unlimited Void sign held with one or both hands
    if GestureType.CROSSED_FINGERS in pair or (g1 == GestureType.PEACE and g2 == GestureType.PEACE):
        return GestureType.DUAL_PEACE
    if (g1 == GestureType.THUMBS_UP and g2 == GestureType.THUMBS_UP) or (
        g1 == GestureType.L_SIGN and g2 == GestureType.L_SIGN
    ):
        return GestureType.SOLAR_SPIRIT
    if (g1 == GestureType.SPIDER and g2 == GestureType.SPIDER) or (
        g1 == GestureType.STAR_PINCH and g2 == GestureType.STAR_PINCH
    ):
        return GestureType.DUAL_SPIDER
    return None

