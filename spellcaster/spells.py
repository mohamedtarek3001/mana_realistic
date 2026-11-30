"""Vast unlimited spell library, categories, finger diagrams, and 1-hand / 2-hand fusion mappings."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple


class GestureType(str, Enum):
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    # 14 Single-Hand Poses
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
    STAR_PINCH = "STAR_PINCH"
    PINKY_SPARK = "PINKY_SPARK"
    VULCAN_BLADE = "VULCAN_BLADE"
    CLAW_THORN = "CLAW_THORN"
    # 8 Two-Handed Archmage Fusion & Chargeable Spells
    DUAL_PALM = "DUAL_PALM"
    DUAL_FIST = "DUAL_FIST"
    DUAL_PEACE = "DUAL_PEACE"
    FIRESTORM_FUSION = "FIRESTORM_FUSION"
    DUAL_HORNS = "DUAL_HORNS"
    DUAL_SPIDER = "DUAL_SPIDER"
    SOLAR_SPIRIT = "SOLAR_SPIRIT"
    VENOM_MIASMA = "VENOM_MIASMA"


class SpellCategory(str, Enum):
    OFFENSE = "OFFENSE"
    BEAM = "SOLAR BEAM"
    AOE_OFFENSE = "AOE OFFENSE"
    DEFENSE = "DEFENSE"
    CROWD_CONTROL = "CROWD CONTROL"
    SUPPORT = "SUPPORT"
    ULTIMATE = "ULTIMATE"
    FUSION = "2-HAND FUSION"
    CHARGEABLE = "CHARGEABLE STAR"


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


SPELLS_BY_GESTURE: Dict[GestureType, SpellSpec] = {
    # --- 11 SINGLE-HAND SPELLS (Unlimited Casting + Chargeable Stars) ---
    GestureType.POINT: SpellSpec(
        gesture=GestureType.POINT,
        gesture_label="Index Point",
        finger_hint="Index finger up (Hold to Charge!)",
        spell_name="Fireball",
        category=SpellCategory.OFFENSE,
        element="Pyromancy",
        color_bgr=(30, 115, 255),
        mana_cost=0.0,
        cooldown=0.30,
        damage=46.0,
        radius=85.0,
        charge_time=0.22,
        description="Tap for Fireball, or HOLD to swell a boiling Greater Pyroblast / Hellfire Sun!",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, False),),
        key_hint="1",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("Fireball", "Greater Pyroblast", "Hellfire Sun"),
    ),
    GestureType.PEACE: SpellSpec(
        gesture=GestureType.PEACE,
        gesture_label="Peace Sign",
        finger_hint="Index + Middle up (Hold to Charge!)",
        spell_name="Chain Lightning",
        category=SpellCategory.OFFENSE,
        element="Storm",
        color_bgr=(255, 235, 70),
        mana_cost=0.0,
        cooldown=0.42,
        damage=44.0,
        radius=265.0,
        charge_time=0.22,
        description="Tap for jagged Chain Lightning, or HOLD to overcharge a 7-target Giga-Volt Tempest!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, False, False),),
        key_hint="2",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("Chain Lightning", "Arc Overdrive", "GIGA-VOLT TEMPEST"),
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
        finger_hint="All fingers curled (Hold to Charge!)",
        spell_name="Meteor Slam",
        category=SpellCategory.AOE_OFFENSE,
        element="Geomancy",
        color_bgr=(40, 175, 250),
        mana_cost=0.0,
        cooldown=0.65,
        damage=64.0,
        radius=195.0,
        charge_time=0.28,
        description="Hold to compress magma from a Meteor into an Extinction Asteroid!",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, False),),
        key_hint="4",
        is_chargeable=True,
        max_charge_time=1.65,
        tier_names=("Meteor Slam", "Twin Bolide", "Extinction Asteroid"),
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
        finger_hint="Thumb + Index + Pinky (Chargeable!)",
        spell_name="Void Singularity",
        category=SpellCategory.ULTIMATE,
        element="Chrono-Void",
        color_bgr=(235, 75, 200),
        mana_cost=0.0,
        cooldown=1.25,
        damage=92.0,
        radius=245.0,
        charge_time=0.32,
        description="Hold to condense a gravity singularity up to a Quasar Collapse!",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, True),),
        key_hint="7",
        is_chargeable=True,
        max_charge_time=1.75,
        tier_names=("Void Singularity", "Event Horizon", "Quasar Collapse"),
    ),
    GestureType.L_SIGN: SpellSpec(
        gesture=GestureType.L_SIGN,
        gesture_label="Solar L-Sign",
        finger_hint="Thumb + Index ('L' - Chargeable!)",
        spell_name="Solar Lance",
        category=SpellCategory.BEAM,
        element="Celestial",
        color_bgr=(85, 235, 255),
        mana_cost=0.0,
        cooldown=0.50,
        damage=56.0,
        radius=160.0,
        charge_time=0.24,
        description="Hold to focus golden photons from a Solar Lance into a Hyperion Obliterator!",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, False),),
        key_hint="8",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("Solar Lance", "Sunburst Beam", "Hyperion Obliterator"),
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
    GestureType.STAR_PINCH: SpellSpec(
        gesture=GestureType.STAR_PINCH,
        gesture_label="Star-Pinch (OK Sign)",
        finger_hint="Pinch Thumb+Index; Mid+Ring+Pinky Up",
        spell_name="Supernova Star",
        category=SpellCategory.CHARGEABLE,
        element="Stellar Plasma",
        color_bgr=(75, 215, 255),
        mana_cost=0.0,
        cooldown=1.30,
        damage=88.0,
        radius=295.0,
        charge_time=0.28,
        description="Pinch & HOLD to grow a live boiling star (White Dwarf -> Red Giant -> SUPERNOVA STAR), then release/throw!",
        is_two_handed=False,
        hand_diagrams=((False, False, True, True, True),),
        key_hint="E",
        is_chargeable=True,
        max_charge_time=1.85,
        tier_names=("White Dwarf", "Solar Red Giant", "SUPERNOVA STAR"),
    ),
    GestureType.PINKY_SPARK: SpellSpec(
        gesture=GestureType.PINKY_SPARK,
        gesture_label="Pinky Conduit",
        finger_hint="Only Pinky finger up (Chargeable!)",
        spell_name="Tesla Ball Lightning",
        category=SpellCategory.CHARGEABLE,
        element="Electromagnetism",
        color_bgr=(255, 210, 65),
        mana_cost=0.0,
        cooldown=0.85,
        damage=52.0,
        radius=250.0,
        charge_time=0.24,
        description="Launches a slow-drifting plasma globe that continuously zaps nearby foes & electrified pools with live 3D arcs!",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, True),),
        key_hint="K",
        is_chargeable=True,
        max_charge_time=1.65,
        tier_names=("Spark Orb", "Tesla Sphere", "THUNDERHEAD CORE"),
    ),
    GestureType.VULCAN_BLADE: SpellSpec(
        gesture=GestureType.VULCAN_BLADE,
        gesture_label="Vulcan Split-V",
        finger_hint="4 Fingers Up + Split Mid/Ring Gap",
        spell_name="Phantom Glaives",
        category=SpellCategory.OFFENSE,
        element="Aether-Steel",
        color_bgr=(230, 255, 140),
        mana_cost=0.0,
        cooldown=0.48,
        damage=54.0,
        radius=210.0,
        charge_time=0.22,
        description="Flings 3 spinning crescent spectral War-Glaives that boomerang & cleave armored knights!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, True, True),),
        key_hint="T",
    ),
    GestureType.CLAW_THORN: SpellSpec(
        gesture=GestureType.CLAW_THORN,
        gesture_label="Twin Fang (Mid+Ring)",
        finger_hint="Middle + Ring fingers up",
        spell_name="Crimson Bramble",
        category=SpellCategory.CROWD_CONTROL,
        element="Blood-Briar",
        color_bgr=(95, 55, 225),
        mana_cost=0.0,
        cooldown=0.78,
        damage=42.0,
        radius=220.0,
        charge_time=0.25,
        description="Erupts thorny blood-briar vines that root monsters in place and siphon +12 Vitality!",
        is_two_handed=False,
        hand_diagrams=((False, False, True, True, False),),
        key_hint="Y",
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
        finger_hint="Both Hands:Thumb+Idx+Pinky (Hold!)",
        spell_name="Astral Hypernova",
        category=SpellCategory.CHARGEABLE,
        element="Cosmos",
        color_bgr=(245, 110, 255),
        mana_cost=0.0,
        cooldown=1.60,
        damage=135.0,
        radius=380.0,
        charge_time=0.34,
        description="2-Hand Chargeable: Hold both hands to fuse a cosmic Quasar Star and detonate!",
        is_two_handed=True,
        hand_diagrams=((True, True, False, False, True), (True, True, False, False, True)),
        key_hint="G",
        is_chargeable=True,
        max_charge_time=1.85,
        tier_names=("Protostar Pulse", "Quasar Surge", "ASTRAL HYPERNOVA"),
    ),
    GestureType.SOLAR_SPIRIT: SpellSpec(
        gesture=GestureType.SOLAR_SPIRIT,
        gesture_label="Dual Thumbs / Sun-Frame",
        finger_hint="Both Hands: Thumbs Up or L-Sign",
        spell_name="Solar Spirit Sun",
        category=SpellCategory.CHARGEABLE,
        element="Celestial Sun",
        color_bgr=(110, 240, 255),
        mana_cost=0.0,
        cooldown=1.65,
        damage=145.0,
        radius=400.0,
        charge_time=0.34,
        description="2-Hand Chargeable: Gather valley mana overhead into a colossal Spirit Sun!",
        is_two_handed=True,
        hand_diagrams=((True, False, False, False, False), (True, False, False, False, False)),
        key_hint="F",
        is_chargeable=True,
        max_charge_time=1.95,
        tier_names=("Dawn Orb", "Corona Sphere", "SOLAR SPIRIT SUN"),
    ),
    GestureType.VENOM_MIASMA: SpellSpec(
        gesture=GestureType.VENOM_MIASMA,
        gesture_label="Dual Shaka / Claw",
        finger_hint="Both Hands: Shaka or Pinky",
        spell_name="Emerald Plague Storm",
        category=SpellCategory.FUSION,
        element="Alchemical Venom",
        color_bgr=(70, 245, 155),
        mana_cost=0.0,
        cooldown=1.40,
        damage=76.0,
        radius=350.0,
        charge_time=0.30,
        description="2-Hand Fusion: Blankets the valley road in corrosive alchemical acid clouds that melt armor & poison foes!",
        is_two_handed=True,
        hand_diagrams=((True, False, False, False, True), (True, False, False, False, True)),
        key_hint="U",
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
    if (g1 == GestureType.THUMBS_UP and g2 == GestureType.THUMBS_UP) or (
        g1 == GestureType.L_SIGN and g2 == GestureType.L_SIGN
    ):
        return GestureType.SOLAR_SPIRIT
    if (g1 == GestureType.SPIDER and g2 == GestureType.SPIDER) or (
        g1 == GestureType.STAR_PINCH and g2 == GestureType.STAR_PINCH
    ):
        return GestureType.DUAL_SPIDER
    if pair <= {GestureType.SHAKA, GestureType.PINKY_SPARK, GestureType.CLAW_THORN}:
        return GestureType.VENOM_MIASMA
    if pair in (
        {GestureType.POINT, GestureType.OPEN_PALM},
        {GestureType.POINT, GestureType.THREE_FINGERS},
        {GestureType.L_SIGN, GestureType.OPEN_PALM},
    ):
        return GestureType.FIRESTORM_FUSION
    return None

