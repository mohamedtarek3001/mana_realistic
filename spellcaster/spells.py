"""Jujutsu Kaisen Unlimited Cursed Technique Library: Satoru Gojo Limitless (Blue/Red/Purple/Infinity/Void) & Iconic Sorcerers."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple


class GestureType(str, Enum):
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"
    # 14 Single-Hand Sorcerer Mudras & Signs
    L_SIGN = "L_SIGN"               # [1] Gojo - Lapse: Blue (Ao)
    POINT = "POINT"                 # [2] Gojo - Reversal: Red (Aka)
    OPEN_PALM = "OPEN_PALM"         # [3] Gojo - Neutral Limitless: Infinity
    FIST = "FIST"                   # [4] Black Flash (Kokusen)
    PEACE = "PEACE"                 # [5] Gojo - Taishakuten Sign: Unlimited Void
    THUMBS_UP = "THUMBS_UP"         # [6] Reverse Cursed Technique (RCT)
    SPIDER = "SPIDER"               # [7] Geto/Kenjaku - Maximum: Uzumaki
    HORNS = "HORNS"                 # [8] Uraume - Frost Calm
    THREE_FINGERS = "THREE_FINGERS" # [9] Inumaki - Cursed Speech: Blast Away!
    SHAKA = "SHAKA"                 # [0] Megumi - Ten Shadows: Nue
    STAR_PINCH = "STAR_PINCH"       # [E] Gojo Pinch-Flick - Hollow Technique: Purple!
    PINKY_SPARK = "PINKY_SPARK"     # [K] Kashimo - Mythical Beast Amber Lightning
    VULCAN_BLADE = "VULCAN_BLADE"   # [T] Sukuna - Dismantle (Kai)
    CLAW_THORN = "CLAW_THORN"       # [Y] Choso - Piercing Blood & Crimson Bind
    # 8 Two-Handed Domain Expansions & Convergence Fusions
    FIRESTORM_FUSION = "FIRESTORM_FUSION"  # [B] Gojo 2-Hand Red + Blue -> 200% Hollow Purple!
    DUAL_PEACE = "DUAL_PEACE"              # [V] Domain Expansion: Unlimited Void
    DUAL_PALM = "DUAL_PALM"                # [Z] Domain Expansion: Malevolent Shrine
    DUAL_FIST = "DUAL_FIST"                # [X] Jogo - Maximum: Meteor
    DUAL_HORNS = "DUAL_HORNS"              # [N] Maximum: Dead Calm Glacier
    DUAL_SPIDER = "DUAL_SPIDER"            # [G] Gojo - Shinjuku Unlimited Hollow Nuke
    SOLAR_SPIRIT = "SOLAR_SPIRIT"          # [F] Sukuna - Divine Flame: Open (Fuga)
    VENOM_MIASMA = "VENOM_MIASMA"          # [U] Death Painting: Rot Technique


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
        gesture_label="Gojo Pinch-Flick (OK)",
        finger_hint="Pinch Thumb+Index; 3 Fingers Up (Hold!)",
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
        hand_diagrams=((False, False, True, True, True),),
        key_hint="E",
        is_chargeable=True,
        max_charge_time=1.80,
        tier_names=("Hollow Purple", "Imaginary Mass: Purple", "200% HOLLOW PURPLE"),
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
        gesture_label="Cursed Fist",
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
        description="Kokusen! Strikes within 0.000001s to unleash pitch-black & crimson fractal spatial lightning at 2.5^x critical force!",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, False),),
        key_hint="4",
        is_chargeable=True,
        max_charge_time=1.60,
        tier_names=("Divergent Fist", "Black Flash", "ZONE BLACK FLASH"),
    ),
    GestureType.PEACE: SpellSpec(
        gesture=GestureType.PEACE,
        gesture_label="Taishakuten Mudra",
        finger_hint="Index + Middle Raised (Hold to Charge!)",
        spell_name="Unlimited Void Sign",
        category=SpellCategory.CROWD_CONTROL,
        element="Six Eyes Void",
        color_bgr=(255, 235, 185),
        mana_cost=0.0,
        cooldown=0.55,
        damage=54.0,
        radius=280.0,
        charge_time=0.24,
        description="Gojo's 1-Hand Domain Sign (Muryokusho)! Floods Cursed Spirits with infinite information, paralyzing & shocking up to 7 targets!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, False, False),),
        key_hint="5",
        is_chargeable=True,
        max_charge_time=1.55,
        tier_names=("0.2s Void Flash", "Sensory Overload", "UNLIMITED VOID RIFT"),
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
    GestureType.SPIDER: SpellSpec(
        gesture=GestureType.SPIDER,
        gesture_label="Curse Seal (ILY)",
        finger_hint="Thumb + Index + Pinky (Chargeable!)",
        spell_name="Maximum: Uzumaki",
        category=SpellCategory.ULTIMATE,
        element="Cursed Spirit Manipulation",
        color_bgr=(215, 55, 165),
        mana_cost=0.0,
        cooldown=1.20,
        damage=94.0,
        radius=250.0,
        charge_time=0.30,
        description="Geto / Kenjaku's Maximum Technique: condenses thousands of curses into a spiraling abyssal gravity vortex!",
        is_two_handed=False,
        hand_diagrams=((True, True, False, False, True),),
        key_hint="7",
        is_chargeable=True,
        max_charge_time=1.70,
        tier_names=("Cursed Swirl", "Spiral Uzumaki", "MAXIMUM: UZUMAKI"),
    ),
    GestureType.HORNS: SpellSpec(
        gesture=GestureType.HORNS,
        gesture_label="Ice Seal (Horns)",
        finger_hint="Index + Pinky up",
        spell_name="Frost Calm",
        category=SpellCategory.CROWD_CONTROL,
        element="Ice Formation",
        color_bgr=(255, 245, 165),
        mana_cost=0.0,
        cooldown=0.72,
        damage=40.0,
        radius=220.0,
        charge_time=0.25,
        description="Uraume's supercooled Cursed Energy cloud that flash-freezes Cursed Spirits inside jagged glacier spires!",
        is_two_handed=False,
        hand_diagrams=((False, True, False, False, True),),
        key_hint="8",
    ),
    GestureType.THREE_FINGERS: SpellSpec(
        gesture=GestureType.THREE_FINGERS,
        gesture_label="Snake & Fangs (3)",
        finger_hint="Index + Middle + Ring",
        spell_name="Speech: Blast Away!",
        category=SpellCategory.CROWD_CONTROL,
        element="Cursed Speech",
        color_bgr=(220, 245, 130),
        mana_cost=0.0,
        cooldown=0.70,
        damage=42.0,
        radius=235.0,
        charge_time=0.25,
        description="Inumaki's Cursed Speech ('Buttobe!'): unleashes a sonic sigil shockwave hurling curses far down Shibuya Avenue!",
        is_two_handed=False,
        hand_diagrams=((False, True, True, True, False),),
        key_hint="9",
    ),
    GestureType.SHAKA: SpellSpec(
        gesture=GestureType.SHAKA,
        gesture_label="Wing Shadow (Shaka)",
        finger_hint="Thumb + Pinky out",
        spell_name="Ten Shadows: Nue",
        category=SpellCategory.OFFENSE,
        element="Ten Shadows",
        color_bgr=(255, 115, 235),
        mana_cost=0.0,
        cooldown=0.55,
        damage=30.0,
        radius=265.0,
        charge_time=0.24,
        description="Megumi Fushiguro's winged shikigami swoops in with 5 homing purple cursed-lightning strikes!",
        is_two_handed=False,
        hand_diagrams=((True, False, False, False, True),),
        key_hint="0",
    ),
    GestureType.PINKY_SPARK: SpellSpec(
        gesture=GestureType.PINKY_SPARK,
        gesture_label="Nyoi Conduit (Pinky)",
        finger_hint="Only Pinky finger up (Chargeable!)",
        spell_name="Kashimo Lightning",
        category=SpellCategory.CHARGEABLE,
        element="Mythical Beast Amber",
        color_bgr=(255, 215, 65),
        mana_cost=0.0,
        cooldown=0.82,
        damage=56.0,
        radius=255.0,
        charge_time=0.24,
        description="Hajime Kashimo's Cursed Electricity orb: drifts down the street firing sure-hit fractal lightning into curses & Veil pylons!",
        is_two_handed=False,
        hand_diagrams=((False, False, False, False, True),),
        key_hint="K",
        is_chargeable=True,
        max_charge_time=1.65,
        tier_names=("Charge Bolt", "Nyoi Discharge", "MYTHICAL BEAST AMBER"),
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
    ),
    GestureType.CLAW_THORN: SpellSpec(
        gesture=GestureType.CLAW_THORN,
        gesture_label="Crimson Claw (Mid+Ring)",
        finger_hint="Middle + Ring fingers up",
        spell_name="Piercing Blood Bind",
        category=SpellCategory.CROWD_CONTROL,
        element="Blood Manipulation",
        color_bgr=(65, 35, 235),
        mana_cost=0.0,
        cooldown=0.75,
        damage=46.0,
        radius=220.0,
        charge_time=0.24,
        description="Choso's Blood Manipulation: erupts hardened crimson blood spikes that snare curses in place & siphon Vitality!",
        is_two_handed=False,
        hand_diagrams=((False, False, True, True, False),),
        key_hint="Y",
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
        gesture_label="Dual Void Mudra",
        finger_hint="Both Hands: Index + Middle Up",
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
        is_two_handed=True,
        hand_diagrams=((False, True, True, False, False), (False, True, True, False, False)),
        key_hint="V",
    ),
    GestureType.DUAL_PALM: SpellSpec(
        gesture=GestureType.DUAL_PALM,
        gesture_label="Shrine Dual Palms",
        finger_hint="Both Hands: Open Palm",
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
        hand_diagrams=((True, True, True, True, True), (True, True, True, True, True)),
        key_hint="Z",
    ),
    GestureType.DUAL_FIST: SpellSpec(
        gesture=GestureType.DUAL_FIST,
        gesture_label="Dual Volcanic Fists",
        finger_hint="Both Hands: Closed Fist",
        spell_name="Maximum: Meteor",
        category=SpellCategory.FUSION,
        element="Disaster Flames",
        color_bgr=(35, 115, 255),
        mana_cost=0.0,
        cooldown=1.50,
        damage=108.0,
        radius=350.0,
        charge_time=0.34,
        description="Jogo's Extreme Technique! Pulls down blazing molten Shibuya meteorites that crater the entire avenue!",
        is_two_handed=True,
        hand_diagrams=((False, False, False, False, False), (False, False, False, False, False)),
        key_hint="X",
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
    GestureType.DUAL_HORNS: SpellSpec(
        gesture=GestureType.DUAL_HORNS,
        gesture_label="Dual Frost Seals",
        finger_hint="Both Hands: Horns",
        spell_name="Maximum: Dead Calm",
        category=SpellCategory.FUSION,
        element="Glacier Domain",
        color_bgr=(255, 250, 190),
        mana_cost=0.0,
        cooldown=1.45,
        damage=84.0,
        radius=345.0,
        charge_time=0.32,
        description="2-Hand Ice Formation: Flash-freezes every Cursed Spirit along Shibuya Avenue inside towering cursed glaciers!",
        is_two_handed=True,
        hand_diagrams=((False, True, False, False, True), (False, True, False, False, True)),
        key_hint="N",
    ),
    GestureType.VENOM_MIASMA: SpellSpec(
        gesture=GestureType.VENOM_MIASMA,
        gesture_label="Dual Blood Seals",
        finger_hint="Both Hands: Shaka or Claw",
        spell_name="Death Painting: Rot",
        category=SpellCategory.FUSION,
        element="Corrosive Cursed Blood",
        color_bgr=(85, 235, 135),
        mana_cost=0.0,
        cooldown=1.40,
        damage=78.0,
        radius=350.0,
        charge_time=0.30,
        description="Eso & Kechizu's Decay Technique: blankets the avenue in corrosive cursed-blood mist that melts armor & poisons curses!",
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
    """Map a pair of simultaneous single-hand gestures into a Two-Handed JJK Domain / Hollow Purple Convergence."""
    pair = {g1, g2}
    # Gojo Red (Point) + Blue (L-Sign / Open Palm / Three Fingers) -> 200% Hollow Purple Convergence!
    if pair in (
        {GestureType.POINT, GestureType.L_SIGN},
        {GestureType.POINT, GestureType.OPEN_PALM},
        {GestureType.POINT, GestureType.THREE_FINGERS},
        {GestureType.L_SIGN, GestureType.OPEN_PALM},
    ):
        return GestureType.FIRESTORM_FUSION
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
    return None

