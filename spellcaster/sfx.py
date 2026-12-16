"""Procedural synthesized fantasy spell sound effects via numpy + pygame.mixer."""

from typing import Dict

import numpy as np
import pygame

from spellcaster.spells import GestureType


class SpellSoundBank:
    """Synthesizes retro-fantasy spell SFX in memory without requiring external audio files."""

    def __init__(self, enabled: bool = True) -> None:
        self.available = False
        self._sounds: Dict[str, pygame.mixer.Sound] = {}
        if not enabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=512)
            self._build_sounds()
            self.available = True
        except Exception:
            self.available = False

    def _make_sound(self, wave_mono: np.ndarray, volume: float = 0.35) -> pygame.mixer.Sound:
        clipped = np.clip(wave_mono * volume, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        stereo = np.column_stack((pcm16, pcm16))
        return pygame.sndarray.make_sound(np.ascontiguousarray(stereo))

    def _build_sounds(self) -> None:
        sr = 22050
        rng = np.random.default_rng(1337)

        # Lapse: Blue (L_SIGN): deep spatial suction bass sweep + resonant gravity hum
        t_bl = np.linspace(0, 0.52, int(sr * 0.52), endpoint=False)
        env_bl = np.sin(np.pi * (t_bl / 0.52)) ** 0.75
        suction = np.sin(2 * np.pi * np.cumsum(np.linspace(68.0, 235.0, t_bl.size)) / sr)
        sub_hum = 0.55 * np.sin(2 * np.pi * 82.0 * t_bl)
        self._sounds[GestureType.L_SIGN.value] = self._make_sound((suction + sub_hum) * env_bl, 0.36)

        # Reversal: Red (POINT): condensed high-pitch charge ping -> explosive Mach shockwave boom!
        t = np.linspace(0, 0.44, int(sr * 0.44), endpoint=False)
        ping = np.sin(2 * np.pi * 1680.0 * t) * np.exp(-t * 28.0) * 0.7
        boom = (
            0.75 * np.sin(2 * np.pi * np.cumsum(np.linspace(320.0, 48.0, t.size)) / sr)
            + 0.55 * rng.uniform(-1.0, 1.0, t.size)
        ) * np.exp(-np.maximum(0.0, t - 0.04) * 6.2)
        self._sounds[GestureType.POINT.value] = self._make_sound(ping + boom, 0.38)

        # Black Flash (FIST): sub-bass distortion crack + crimson spatial lightning snap!
        t_bf = np.linspace(0, 0.58, int(sr * 0.58), endpoint=False)
        crack = rng.uniform(-1.0, 1.0, t_bf.size) * np.exp(-t_bf * 38.0) * 1.3
        dist_bass = np.tanh(3.2 * np.sin(2 * np.pi * np.cumsum(np.linspace(195.0, 34.0, t_bf.size)) / sr)) * np.exp(-t_bf * 4.8)
        self._sounds[GestureType.FIST.value] = self._make_sound(crack + dist_bass * 0.85, 0.42)

        # Hollow Purple / 200% Hollow Purple: dual-tone convergence -> deep anime bass-drop erasure!
        t_hp = np.linspace(0, 0.88, int(sr * 0.88), endpoint=False)
        conv = (np.sin(2 * np.pi * 520.0 * t_hp) + np.sin(2 * np.pi * 780.0 * t_hp)) * np.exp(-t_hp * 9.0) * 0.45
        bass_drop = np.tanh(
            2.6 * np.sin(2 * np.pi * np.cumsum(np.linspace(240.0, 32.0, t_hp.size)) / sr)
        ) * np.where(t_hp < 0.14, t_hp / 0.14, np.exp(-(t_hp - 0.14) * 3.1))
        arc_hiss = rng.uniform(-1.0, 1.0, t_hp.size) * np.exp(-np.abs(t_hp - 0.22) * 8.0) * 0.45
        purple_sfx = self._make_sound(conv + bass_drop * 0.85 + arc_hiss, 0.42)
        self._sounds[GestureType.STAR_PINCH.value] = purple_sfx
        self._sounds[GestureType.FIRESTORM_FUSION.value] = purple_sfx
        self._sounds[GestureType.DUAL_SPIDER.value] = purple_sfx

        # Chain Lightning: realistic high-voltage Tesla arc snap + sizzling ozone crackle
        t = np.linspace(0, 0.44, int(sr * 0.44), endpoint=False)
        snap = np.exp(-t * 36.0) * rng.uniform(-1.0, 1.0, t.size) * 1.15
        buzz = np.sign(np.sin(2 * np.pi * 120 * t + 6 * np.sin(2 * np.pi * 1900 * t))) * np.exp(-t * 6.5) * 0.38
        sizzle = rng.uniform(-1.0, 1.0, t.size) * (0.5 + 0.5 * np.sin(2 * np.pi * 42 * t)) * np.exp(-t * 5.5) * 0.45
        self._sounds[GestureType.PEACE.value] = self._make_sound(snap + buzz + sizzle, 0.34)

        # Arcane Shield: warm resonant harmonic chord
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        env = np.sin(np.pi * (t / 0.45)) ** 0.7
        chord = (
            np.sin(2 * np.pi * 330 * t)
            + 0.7 * np.sin(2 * np.pi * 495 * t)
            + 0.5 * np.sin(2 * np.pi * 660 * t)
        ) / 2.2
        # Arcane Shield / Neutral Infinity: resonant spatial hum
        t = np.linspace(0, 0.45, int(sr * 0.45), endpoint=False)
        env = np.sin(np.pi * (t / 0.45)) ** 0.7
        chord = (
            np.sin(2 * np.pi * 330 * t)
            + 0.7 * np.sin(2 * np.pi * 495 * t)
            + 0.5 * np.sin(2 * np.pi * 660 * t)
        ) / 2.2
        self._sounds[GestureType.OPEN_PALM.value] = self._make_sound(chord * env, 0.30)

        # Frost Calm: crystalline cursed ice shimmer
        t = np.linspace(0, 0.42, int(sr * 0.42), endpoint=False)
        env = np.exp(-t * 6.0)
        ice = (
            np.sin(2 * np.pi * 1046.5 * t)
            + 0.7 * np.sin(2 * np.pi * 1318.5 * t)
            + 0.5 * np.sin(2 * np.pi * 2093.0 * t)
        ) / 2.2
        self._sounds[GestureType.HORNS.value] = self._make_sound(ice * env, 0.26)

        # Reverse Cursed Technique: rising positive-energy chime
        t = np.linspace(0, 0.48, int(sr * 0.48), endpoint=False)
        notes = np.where(t < 0.16, 523.25, np.where(t < 0.32, 659.25, 783.99))
        env = np.exp(-(t % 0.16) * 10.0)
        chime = np.sin(2 * np.pi * notes * t) * env
        self._sounds[GestureType.THUMBS_UP.value] = self._make_sound(chime, 0.30)

        # Maximum Uzumaki: dark spiraling cursed vortex hum
        t = np.linspace(0, 0.65, int(sr * 0.65), endpoint=False)
        env = np.sin(np.pi * (t / 0.65))
        warp = np.sin(2 * np.pi * (95.0 + 25.0 * np.sin(2 * np.pi * 11.0 * t)) * t)
        overtone = 0.4 * np.sin(2 * np.pi * 190.0 * t)
        self._sounds[GestureType.SPIDER.value] = self._make_sound((warp + overtone) * env, 0.34)

        # Cursed Speech "Blast Away!": booming sonic voice shockwave
        t = np.linspace(0, 0.52, int(sr * 0.52), endpoint=False)
        env = np.sin(np.pi * (t / 0.52))
        wind = rng.uniform(-1.0, 1.0, t.size) * (0.5 + 0.5 * np.sin(2 * np.pi * 7.0 * t)) * env
        self._sounds[GestureType.THREE_FINGERS.value] = self._make_sound(wind, 0.32)

        # Ten Shadows Nue: rapid cursed-lightning wing strikes
        t = np.linspace(0, 0.36, int(sr * 0.36), endpoint=False)
        pip_freq = 740.0 + 360.0 * ((t * 14.0) % 1.0)
        env = np.exp(-((t * 14.0) % 1.0) * 3.0)
        self._sounds[GestureType.SHAKA.value] = self._make_sound(np.sin(2 * np.pi * pip_freq * t) * env, 0.28)

        # Domain Expansions (Malevolent Shrine, Maximum Meteor, Unlimited Void, Divine Flame Fuga)
        t = np.linspace(0, 0.72, int(sr * 0.72), endpoint=False)
        env = np.sin(np.pi * (t / 0.72)) ** 0.6
        shrine_slashes = (
            rng.uniform(-0.8, 0.8, t.size) * (np.sin(2 * np.pi * 32 * t) > 0.2)
            + 0.65 * np.sin(2 * np.pi * 78 * t)
        ) * env
        self._sounds[GestureType.DUAL_PALM.value] = self._make_sound(shrine_slashes, 0.36)
        self._sounds[GestureType.DUAL_FIST.value] = self._sounds[GestureType.FIST.value]
        self._sounds[GestureType.DUAL_PEACE.value] = self._sounds[GestureType.PEACE.value]
        self._sounds[GestureType.DUAL_HORNS.value] = self._sounds[GestureType.HORNS.value]

        t_sn = np.linspace(0, 0.82, int(sr * 0.82), endpoint=False)
        env_sn = np.where(t_sn < 0.22, t_sn / 0.22, np.exp(-(t_sn - 0.22) * 3.8))
        fuga_sfx = (
            0.55 * np.sin(2 * np.pi * np.cumsum(np.linspace(440.0, 58.0, t_sn.size)) / sr)
            + 0.35 * np.sin(2 * np.pi * 587.33 * t_sn) * np.exp(-t_sn * 5.0)
            + 0.35 * rng.uniform(-1.0, 1.0, t_sn.size) * np.exp(-np.abs(t_sn - 0.24) * 14.0)
        ) * env_sn
        self._sounds[GestureType.SOLAR_SPIRIT.value] = self._make_sound(fuga_sfx, 0.40)

        # Tesla Ball Lightning: humming 60Hz/240Hz transformer buzz + high-voltage zaps
        t_tb = np.linspace(0, 0.52, int(sr * 0.52), endpoint=False)
        hum = (0.5 * np.sin(2 * np.pi * 120 * t_tb) + 0.35 * np.sign(np.sin(2 * np.pi * 480 * t_tb))) * np.sin(np.pi * t_tb / 0.52)
        zaps = rng.uniform(-1.0, 1.0, t_tb.size) * (np.sin(2 * np.pi * 24 * t_tb) > 0.72) * 0.65
        self._sounds[GestureType.PINKY_SPARK.value] = self._make_sound(hum + zaps, 0.32)

        # Phantom Glaives: metallic singing blade whoosh
        t_gl = np.linspace(0, 0.38, int(sr * 0.38), endpoint=False)
        ring_steel = (np.sin(2 * np.pi * 1480 * t_gl) + 0.6 * np.sin(2 * np.pi * 2210 * t_gl)) * np.exp(-t_gl * 8.5) * 0.4
        whoosh = rng.uniform(-1.0, 1.0, t_gl.size) * np.sin(np.pi * t_gl / 0.38) * 0.5
        self._sounds[GestureType.VULCAN_BLADE.value] = self._make_sound(ring_steel + whoosh, 0.30)

        # Crimson Bramble & Emerald Plague Storm
        t_br = np.linspace(0, 0.46, int(sr * 0.46), endpoint=False)
        briar = (rng.uniform(-0.8, 0.8, t_br.size) + np.sin(2 * np.pi * np.linspace(180, 95, t_br.size) * t_br)) * np.exp(-t_br * 5.0)
        self._sounds[GestureType.CLAW_THORN.value] = self._make_sound(briar, 0.30)
        self._sounds[GestureType.VENOM_MIASMA.value] = self._sounds[GestureType.SPIDER.value]
        self._sounds[GestureType.ARCANE_ZENITH.value] = self._sounds[GestureType.SOLAR_SPIRIT.value]
        self._sounds[GestureType.FORCE_PUSH.value] = self._sounds[GestureType.THREE_FINGERS.value]
        self._sounds[GestureType.ARCANE_METEOR.value] = self._sounds[GestureType.FIST.value]

        # Load rich game_web audio clips when available (gracefully keeping synthesized fallbacks)
        from pathlib import Path
        audio_dir = Path(__file__).resolve().parent.parent / "game_web" / "public" / "assets" / "audio"
        if audio_dir.exists():
            clip_map = {
                GestureType.THREE_FINGERS.value: "cleave_1.mp3",
                GestureType.SHAKA.value: "fireball_cast.mp3",
                GestureType.FORCE_PUSH.value: "force_push.mp3",
                GestureType.ARCANE_METEOR.value: "meteor_impact.mp3",
                "warp": "chime.mp3",
                "explode": "fireball_explode_1.mp3",
            }
            for k_snd, fname in clip_map.items():
                p_mp3 = audio_dir / fname
                if p_mp3.exists():
                    try:
                        s_obj = pygame.mixer.Sound(str(p_mp3))
                        s_obj.set_volume(0.42)
                        self._sounds[k_snd] = s_obj
                    except Exception:
                        pass

        # Player damaged thud
        t = np.linspace(0, 0.22, int(sr * 0.22), endpoint=False)
        env = np.exp(-t * 14.0)
        thud = np.sin(2 * np.pi * 90.0 * t) * env
        self._sounds["hurt"] = self._make_sound(thud, 0.35)

    def play_spell(self, gesture: GestureType) -> None:
        if not self.available:
            return
        snd = self._sounds.get(gesture.value)
        if snd is not None:
            snd.play()

    def play_hurt(self) -> None:
        if not self.available:
            return
        snd = self._sounds.get("hurt")
        if snd is not None:
            snd.play()
