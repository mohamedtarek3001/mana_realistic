"""Vast unlimited spell library, categories, finger diagrams, and 1-hand / 2-hand fusion mappings."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple


class GestureType(str, Enum):
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    # 10 Single-Hand Poses
    POINT = "POINT"
    L_SIGN = "L_SIGN"
    PEACE = "PEACE"
    THREE_FINGERS = "THREE_FINGERS"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    HORNS = "HORNS"
    THUMBS_UP = "THUMBS_UP"
    SHAKA = "SHAKA"
    SPIDER = "SPIDER"
    # 6 Two-Handed Archmage Fusion Spells
    DUAL_PALM = "DUAL_PALM"
    DUAL_FIST = "DUAL_FIST"
    DUAL_PEACE = "DUAL_PEACE"
    FIRESTORM_FUSION = "FIRESTORM_FUSION"
    DUAL_HORNS = "DUAL_HORNS"
    DUAL_SPIDER = "DUAL_SPIDER"


class SpellCategory(str, Enum):
    OFFENSE = "OFFENSE"
    BEAM = "SOLAR BEAM"
    AOE_OFFENSE = "AOE OFFENSE"
    DEFENSE = "DEFENSE"
    CROWD_CONTROL = "CROWD CONTROL"
    SUPPORT = "SUPPORT"
    ULTIMATE = "ULTIMATE"
    FUSION = "2-HAND FUSION"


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


SPELLS_BY_GESTURE: Dict[GestureType, SpellSpec] = {
    # --- 10 SINGLE-HAND SPELLS (Unlimited Casting) ---
    GestureType.POINT: SpellSpec(
        gesture=GestureType.POINT,
        gesture_label="Index Point",
        finger_hint="Index finger up",
        spell_name="Fireball",
        category=SpellCategory.OFFENSE,
        element="Pyromancy",
        color_bgr=(30, 115, 255),
        mana_cost=0.0,
        cooldown=0.32,
        damage=46.0,
        radius=85.0,
        charge_time=0.22,
        description="Hurls a blazing comet that detonates in fiery shockwaves and ignites timber.",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, False),),
        key_hint="1",
    ),
    GestureType.PEACE: SpellSpec(
        gesture=GestureType.PEACE,
        gesture_label="Peace Sign",
        finger_hint="Index + Middle up",
        spell_name="Chain Lightning",
        category=SpellCategory.OFFENSE,
        element="Storm",
        color_bgr=(255, 235, 70),
        mana_cost=0.0,
        cooldown=0.48,
        damage=40.0,
        radius=255.0,
        charge_time=0.25,
        description="Forks high-voltage plasma arcs chaining across up to 4 nearby monsters.",
        is_two_handed=False,
        hand_diagrams=((False, True, True, False, False),),
        key_hint="2",
    ),
    GestureType.OPEN_PALM: SpellSpec(
        gesture=GestureType.OPEN_PALM,
        gesture_label="Open Palm",
        finger_hint="All 5 fingers open",
        spell_name="Arcane Shield",
        category=SpellCategory.DEFENSE,
        element="Abjuration",
        color_bgr=(255, 195, 55),
        mana_cost=0.0,
        cooldown=0.85,
        damage=18.0,
        radius=170.0,
        charge_time=0.24,
        description="Projects a shimmering hexagonal ward blocking all damage and repelling foes.",
        is_two_handed=False,
        hand_diagrams=((True, True, True, True, True),),
        key_hint="3",
    ),
    GestureType.FIST: SpellSpec(
        gesture=GestureType.FIST,
        gesture_label="Closed Fist",
        finger_hint="All fingers curled",
        spell_name="Meteor Slam",
        category=SpellCategory.AOE_OFFENSE,
        element="Geomancy",
        color_bgr=(40, 175, 250),
        mana_cost=0.0,
        cooldown=0.70,
        damage=64.0,
        radius=195.0,
        charge_time=0.30,
        description="Tears open a sky rift and crashes a molten boulder into the valley road.",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, False),),
        key_hint="4",
    ),
    GestureType.HORNS: SpellSpec(
        gesture=GestureType.HORNS,
        gesture_label="Rock / Horns",
        finger_hint="Index + Pinky up",
        spell_name="Frost Nova",
        category=SpellCategory.CROWD_CONTROL,
        element="Cryomancy",
        color_bgr=(255, 245, 155),
        mana_cost=0.0,
        cooldown=0.75,
        damage=32.0,
        radius=215.0,
        charge_time=0.26,
        description="Erupts jagged 3D ice spires from the ground, encasing monsters in crystal.",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, True),),
        key_hint="5",
    ),
    GestureType.THUMBS_UP: SpellSpec(
        gesture=GestureType.THUMBS_UP,
        gesture_label="Thumbs Up",
        finger_hint="Only Thumb extended",
        spell_name="Nature's Blessing",
        category=SpellCategory.SUPPORT,
        element="Druidcraft",
        color_bgr=(90, 240, 95),
        mana_cost=0.0,
        cooldown=1.10,
        damage=0.0,
        radius=150.0,
        charge_time=0.28,
        description="Swirls emerald life-helices restoring +30 HP, regrowing trees & wildflowers.",
        is_two_handed=False,
        hand_diagrams=((True, False, False, False, False),),
        key_hint="6",
    ),
    GestureType.SPIDER: SpellSpec(
        gesture=GestureType.SPIDER,
        gesture_label="Arcane Sign (ILY)",
        finger_hint="Thumb + Index + Pinky",
        spell_name="Void Singularity",
        category=SpellCategory.ULTIMATE,
        element="Chrono-Void",
        color_bgr=(235, 75, 200),
        mana_cost=0.0,
        cooldown=1.35,
        damage=92.0,
        radius=245.0,
        charge_time=0.35,
        description="Summons a spinning black hole that drags monsters inward before imploding.",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, True),),
        key_hint="7",
    ),
    GestureType.L_SIGN: SpellSpec(
        gesture=GestureType.L_SIGN,
        gesture_label="Solar L-Sign",
        finger_hint="Thumb + Index ('L')",
        spell_name="Solar Lance",
        category=SpellCategory.BEAM,
        element="Celestial",
        color_bgr=(85, 235, 255),
        mana_cost=0.0,
        cooldown=0.52,
        damage=56.0,
        radius=160.0,
        charge_time=0.24,
        description="Fires a blinding golden sunbeam piercing straight down the valley lane.",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, False),),
        key_hint="8",
    ),
    GestureType.THREE_FINGERS: SpellSpec(
        gesture=GestureType.THREE_FINGERS,
        gesture_label="Trident Three",
        finger_hint="Index + Middle + Ring",
        spell_name="Cyclone Tempest",
        category=SpellCategory.CROWD_CONTROL,
        element="Aeromancy",
        color_bgr=(210, 245, 130),
        mana_cost=0.0,
        cooldown=0.72,
        damage=38.0,
        radius=230.0,
        charge_time=0.26,
        description="Conjures a towering 3D whirlwind funnel that hurls monsters far backward.",
        is_two_handed=False,
        hand_diagrams=((False, True, True, True, False),),
        key_hint="9",
    ),
    GestureType.SHAKA: SpellSpec(
        gesture=GestureType.SHAKA,
        gesture_label="Astral Shaka",
        finger_hint="Thumb + Pinky out",
        spell_name="Arcane Missiles",
        category=SpellCategory.OFFENSE,
        element="Astral",
        color_bgr=(255, 130, 225),
        mana_cost=0.0,
        cooldown=0.55,
        damage=26.0,
        radius=260.0,
        charge_time=0.24,
        description="Unleashes a volley of 5 spiraling star-bolts that home in on separate foes.",
        is_two_handed=False,
        hand_diagrams=((True, False, False, False, True),),
        key_hint="0",
    ),
    # --- 6 TWO-HANDED ARCHMAGE FUSION SPELLS ---
    GestureType.DUAL_PALM: SpellSpec(
        gesture=GestureType.DUAL_PALM,
        gesture_label="Dual Open Palms",
        finger_hint="Both Hands: Open Palm",
        spell_name="Tidal Tsunami",
        category=SpellCategory.FUSION,
        element="Hydromancy",
        color_bgr=(255, 175, 40),
        mana_cost=0.0,
        cooldown=1.35,
        damage=74.0,
        radius=320.0,
        charge_time=0.32,
        description="2-Hand Fusion: Sweeps a colossal foaming tidal wave across the entire valley!",
        is_two_handed=True,
        hand_diagrams=((True, True, True, True, True), (True, True, True, True, True)),
        key_hint="Z",
    ),
    GestureType.DUAL_FIST: SpellSpec(
        gesture=GestureType.DUAL_FIST,
        gesture_label="Dual Closed Fists",
        finger_hint="Both Hands: Closed Fist",
        spell_name="Cataclysm Starfall",
        category=SpellCategory.FUSION,
        element="Cataclysm",
        color_bgr=(35, 125, 255),
        mana_cost=0.0,
        cooldown=1.55,
        damage=96.0,
        radius=340.0,
        charge_time=0.35,
        description="2-Hand Fusion: Rains 6 blazing meteors across the hills & King's Road!",
        is_two_handed=True,
        hand_diagrams=((False, False, False, False, False), (False, False, False, False, False)),
        key_hint="X",
    ),
    GestureType.DUAL_PEACE: SpellSpec(
        gesture=GestureType.DUAL_PEACE,
        gesture_label="Dual Peace Signs",
        finger_hint="Both Hands: Peace Sign",
        spell_name="Heaven's Judgment",
        category=SpellCategory.FUSION,
        element="Stormlord",
        color_bgr=(255, 240, 110),
        mana_cost=0.0,
        cooldown=1.40,
        damage=88.0,
        radius=330.0,
        charge_time=0.32,
        description="2-Hand Fusion: Calls down sky-splitting pillars of divine thunder on all foes!",
        is_two_handed=True,
        hand_diagrams=((False, True, True, False, False), (False, True, True, False, False)),
        key_hint="V",
    ),
    GestureType.FIRESTORM_FUSION: SpellSpec(
        gesture=GestureType.FIRESTORM_FUSION,
        gesture_label="Point + Open/Wind",
        finger_hint="Hand 1: Point | Hand 2: Palm",
        spell_name="Dragon Firestorm",
        category=SpellCategory.FUSION,
        element="Flame-Wind",
        color_bgr=(45, 95, 255),
        mana_cost=0.0,
        cooldown=1.40,
        damage=90.0,
        radius=300.0,
        charge_time=0.32,
        description="2-Hand Fusion: Combines Fire + Wind into a roaring dragon-fire tornado!",
        is_two_handed=True,
        hand_diagrams=((False, True, False, False, False), (True, True, True, True, True)),
        key_hint="B",
    ),
    GestureType.DUAL_HORNS: SpellSpec(
        gesture=GestureType.DUAL_HORNS,
        gesture_label="Dual Horns",
        finger_hint="Both Hands: Rock / Horns",
        spell_name="Absolute Zero",
        category=SpellCategory.FUSION,
        element="Glacier",
        color_bgr=(255, 250, 190),
        mana_cost=0.0,
        cooldown=1.50,
        damage=78.0,
        radius=340.0,
        charge_time=0.34,
        description="2-Hand Fusion: Unleashes a diamond-dust blizzard freezing every foe solid!",
        is_two_handed=True,
        hand_diagrams=((False, True, False, False, True), (False, True, False, False, True)),
        key_hint="N",
    ),
    GestureType.DUAL_SPIDER: SpellSpec(
        gesture=GestureType.DUAL_SPIDER,
        gesture_label="Dual Arcane Signs",
        finger_hint="Both Hands:Thumb+Idx+Pinky",
        spell_name="Astral Supernova",
        category=SpellCategory.FUSION,
        element="Cosmos",
        color_bgr=(245, 110, 255),
        mana_cost=0.0,
        cooldown=1.80,
        damage=135.0,
        radius=380.0,
        charge_time=0.38,
        description="2-Hand Fusion: Converges twin hand beams into a mythic cosmic supernova!",
        is_two_handed=True,
        hand_diagrams=((True, True, False, False, True), (True, True, False, False, True)),
        key_hint="G",
    ),
}

SINGLE_HAND_SPELLS: Dict[GestureType, SpellSpec] = {
    g: sp for g, sp in SPELLS_BY_GESTURE.items() if not sp.is_two_handed
}

TWO_HAND_SPELLS: Dict[GestureType, SpellSpec] = {
    g: sp for g, sp in SPELLS_BY_GESTURE.items() if sp.is_two_handed
}


def resolve_dual_hand_gesture(g1: GestureType, g2: GestureType) -> Optional[GestureType]:
    """Map a pair of simultaneous single-hand gestures into a Two-Handed Fusion Spell if matched."""
    pair = {g1, g2}
    if g1 == GestureType.OPEN_PALM and g2 == GestureType.OPEN_PALM:
        return GestureType.DUAL_PALM
    if g1 == GestureType.FIST and g2 == GestureType.FIST:
        return GestureType.DUAL_FIST
    if g1 == GestureType.PEACE and g2 == GestureType.PEACE:
        return GestureType.DUAL_PEACE
    if g1 == GestureType.HORNS and g2 == GestureType.HORNS:
        return GestureType.DUAL_HORNS
    if (g1 == GestureType.SPIDER and g2 == GestureType.SPIDER) or (
        g1 == GestureType.L_SIGN and g2 == GestureType.L_SIGN
    ):
        return GestureType.DUAL_SPIDER
    if pair in (
        {GestureType.POINT, GestureType.OPEN_PALM},
        {GestureType.POINT, GestureType.THREE_FINGERS},
        {GestureType.L_SIGN, GestureType.OPEN_PALM},
    ):
        return GestureType.FIRESTORM_FUSION
    return None

