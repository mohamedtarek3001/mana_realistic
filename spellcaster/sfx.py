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

        # Fireball: sweeping low roar + filtered noise burst
        t = np.linspace(0, 0.38, int(sr * 0.38), endpoint=False)
        env = np.exp(-t * 6.5)
        freq = np.linspace(260.0, 75.0, t.size)
        sweep = np.sin(2 * np.pi * np.cumsum(freq) / sr)
        noise = rng.uniform(-1.0, 1.0, t.size)
        self._sounds[GestureType.POINT.value] = self._make_sound((0.6 * sweep + 0.5 * noise) * env, 0.32)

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
        self._sounds[GestureType.OPEN_PALM.value] = self._make_sound(chord * env, 0.30)

        # Meteor Slam: deep seismic boom
        t = np.linspace(0, 0.55, int(sr * 0.55), endpoint=False)
        env = np.exp(-t * 4.5)
        sub = np.sin(2 * np.pi * np.cumsum(np.linspace(150.0, 38.0, t.size)) / sr)
        rumble = rng.uniform(-1.0, 1.0, t.size) * 0.45
        self._sounds[GestureType.FIST.value] = self._make_sound((0.8 * sub + rumble) * env, 0.38)

        # Frost Nova: crystalline high shimmer
        t = np.linspace(0, 0.42, int(sr * 0.42), endpoint=False)
        env = np.exp(-t * 6.0)
        ice = (
            np.sin(2 * np.pi * 1046.5 * t)
            + 0.7 * np.sin(2 * np.pi * 1318.5 * t)
            + 0.5 * np.sin(2 * np.pi * 2093.0 * t)
        ) / 2.2
        self._sounds[GestureType.HORNS.value] = self._make_sound(ice * env, 0.26)

        # Nature's Blessing: rising chime arpeggio
        t = np.linspace(0, 0.48, int(sr * 0.48), endpoint=False)
        notes = np.where(t < 0.16, 523.25, np.where(t < 0.32, 659.25, 783.99))
        env = np.exp(-(t % 0.16) * 10.0)
        chime = np.sin(2 * np.pi * notes * t) * env
        self._sounds[GestureType.THUMBS_UP.value] = self._make_sound(chime, 0.30)

        # Void Singularity: pulsing sci-fi/arcane warp hum
        t = np.linspace(0, 0.65, int(sr * 0.65), endpoint=False)
        env = np.sin(np.pi * (t / 0.65))
        warp = np.sin(2 * np.pi * (95.0 + 25.0 * np.sin(2 * np.pi * 11.0 * t)) * t)
        overtone = 0.4 * np.sin(2 * np.pi * 190.0 * t)
        self._sounds[GestureType.SPIDER.value] = self._make_sound((warp + overtone) * env, 0.34)

        # Solar Lance: radiant high-energy harmonic laser hum
        t = np.linspace(0, 0.40, int(sr * 0.40), endpoint=False)
        env = np.exp(-t * 5.2)
        laser = (np.sin(2 * np.pi * 660 * t) + 0.6 * np.sin(2 * np.pi * 1320 * t)) * env
        self._sounds[GestureType.L_SIGN.value] = self._make_sound(laser, 0.28)

        # Cyclone Tempest: swirling wind rush
        t = np.linspace(0, 0.52, int(sr * 0.52), endpoint=False)
        env = np.sin(np.pi * (t / 0.52))
        wind = rng.uniform(-1.0, 1.0, t.size) * (0.5 + 0.5 * np.sin(2 * np.pi * 7.0 * t)) * env
        self._sounds[GestureType.THREE_FINGERS.value] = self._make_sound(wind, 0.28)

        # Arcane Missiles: rapid shimmering star-volley pips
        t = np.linspace(0, 0.36, int(sr * 0.36), endpoint=False)
        pip_freq = 740.0 + 360.0 * ((t * 14.0) % 1.0)
        env = np.exp(-((t * 14.0) % 1.0) * 3.0)
        self._sounds[GestureType.SHAKA.value] = self._make_sound(np.sin(2 * np.pi * pip_freq * t) * env, 0.26)

        # Grand Two-Hand Fusion SFX
        t = np.linspace(0, 0.72, int(sr * 0.72), endpoint=False)
        env = np.sin(np.pi * (t / 0.72)) ** 0.6
        wave_sfx = (rng.uniform(-0.7, 0.7, t.size) + 0.7 * np.sin(2 * np.pi * 110 * t)) * env
        self._sounds[GestureType.DUAL_PALM.value] = self._make_sound(wave_sfx, 0.34)
        self._sounds[GestureType.DUAL_FIST.value] = self._sounds[GestureType.FIST.value]
        self._sounds[GestureType.DUAL_PEACE.value] = self._sounds[GestureType.PEACE.value]
        self._sounds[GestureType.FIRESTORM_FUSION.value] = self._sounds[GestureType.POINT.value]
        self._sounds[GestureType.DUAL_HORNS.value] = self._sounds[GestureType.HORNS.value]
        self._sounds[GestureType.DUAL_SPIDER.value] = self._make_sound(
            (np.sin(2 * np.pi * np.cumsum(np.linspace(120, 620, t.size)) / sr) + 0.5 * np.sin(2 * np.pi * 90 * t)) * env,
            0.36,
        )

        # Supernova Star & Solar Spirit Sun: deep stellar implosion -> radiant harmonic detonation
        t_sn = np.linspace(0, 0.82, int(sr * 0.82), endpoint=False)
        env_sn = np.where(t_sn < 0.22, t_sn / 0.22, np.exp(-(t_sn - 0.22) * 3.8))
        stellar = (
            0.55 * np.sin(2 * np.pi * np.cumsum(np.linspace(440.0, 58.0, t_sn.size)) / sr)
            + 0.35 * np.sin(2 * np.pi * 587.33 * t_sn) * np.exp(-t_sn * 5.0)
            + 0.35 * rng.uniform(-1.0, 1.0, t_sn.size) * np.exp(-np.abs(t_sn - 0.24) * 14.0)
        ) * env_sn
        self._sounds[GestureType.STAR_PINCH.value] = self._make_sound(stellar, 0.38)
        self._sounds[GestureType.SOLAR_SPIRIT.value] = self._make_sound(stellar, 0.40)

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
        self._sounds[GestureType.VENOM_MIASMA.value] = self._make_sound(briar * 0.9, 0.32)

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
