"""HD Procedural Textures, PBR-style Materials, and GLSL 150 Shaders for Natural Spells & Sky."""

import math
from typing import Dict, Tuple

import numpy as np
from panda3d.core import (
    ColorBlendAttrib,
    Material,
    NodePath,
    SamplerState,
    Shader,
    Texture,
    TransparencyAttrib,
    Vec4,
)


# ---------------------------------------------------------------------------
# 1. GLSL 150 SHADERS FOR NATURAL ORGANIC SPELLS, CORONAS & ATMOSPHERIC SKY
# ---------------------------------------------------------------------------

SKY_DOME_VERT = """#version 150
in vec4 p3d_Vertex;
uniform mat4 p3d_ModelViewProjectionMatrix;
out vec3 v_dir;
void main() {
    v_dir = p3d_Vertex.xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

SKY_DOME_FRAG = """#version 150
in vec3 v_dir;
uniform float u_time;
uniform float u_domain_void;
out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 5; i++) {
        v += amp * vnoise2(p);
        p *= 2.04;
        amp *= 0.5;
    }
    return v;
}

void main() {
    vec3 d = normalize(v_dir);
    float elev = clamp(d.z, -0.15, 1.0);

    // JJK "Emerge from darkness, blacker than darkness" Curtain (Tobari) Twilight Sky
    vec3 zenith = vec3(0.03, 0.04, 0.14);
    vec3 mid_sky = vec3(0.11, 0.14, 0.34);
    vec3 horizon = vec3(0.32, 0.18, 0.46);

    vec3 sky = mix(horizon, mid_sky, smoothstep(-0.04, 0.30, elev));
    sky = mix(sky, zenith, smoothstep(0.24, 0.88, elev));

    // Luminous Cursed Moon & Six-Eyes azure-violet corona
    vec3 moon_dir = normalize(vec3(0.12, 0.92, 0.36));
    float moon_dot = max(0.0, dot(d, moon_dir));
    sky += vec3(0.35, 0.52, 0.98) * pow(moon_dot, 8.0) * 0.48;
    sky += vec3(0.75, 0.88, 1.0) * pow(moon_dot, 160.0) * 1.45;
    sky += vec3(0.98, 0.99, 1.0) * smoothstep(0.9982, 0.9994, moon_dot) * 1.9;

    // Subtle Curtain Barrier (Tobari) geometric veil lines high overhead
    if (elev > 0.08) {
        vec2 veil_uv = d.xy / (elev + 0.35) * 9.0;
        float grid = abs( fract(veil_uv.x) - 0.5 ) < 0.018 || abs( fract(veil_uv.y) - 0.5 ) < 0.018 ? 1.0 : 0.0;
        sky += vec3(0.18, 0.42, 0.85) * grid * 0.08 * smoothstep(0.08, 0.55, elev);
    }

    // Drifting cursed-energy nebula clouds
    if (elev > 0.02) {
        vec2 uv = d.xy / (elev + 0.22) * 2.4;
        uv.x += u_time * 0.018;
        uv.y -= u_time * 0.008;
        float n = fbm(uv);
        float cloud = smoothstep(0.48, 0.82, n) * smoothstep(0.02, 0.18, elev);
        vec3 cloud_lit = mix(vec3(0.18, 0.20, 0.38), vec3(0.55, 0.68, 0.98), pow(moon_dot, 3.0) * 0.8 + 0.2);
        sky = mix(sky, cloud_lit, cloud * 0.62);
    }

    // Domain Expansion: UNLIMITED VOID cosmic event horizon override!
    if (u_domain_void > 0.01) {
        vec3 void_bg = vec3(0.01, 0.01, 0.03);
        float ring_dist = abs(moon_dot - 0.94);
        float bh_ring = exp(-ring_dist * 48.0);
        float streak = fbm(d.xy * 18.0 + vec2(u_time * 0.4, 0.0));
        vec3 void_col = void_bg + vec3(0.95, 0.98, 1.0) * bh_ring * 1.6 + vec3(0.28, 0.55, 1.0) * pow(streak, 3.0) * 0.85;
        sky = mix(sky, void_col, clamp(u_domain_void, 0.0, 1.0));
    }

    fragColor = vec4(sky, 1.0);
}
"""

PLASMA_ORB_VERT = """#version 150
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;
uniform float u_time;
uniform float u_turbulence;
out vec3 v_norm_view;
out vec3 v_view_dir;
out vec3 v_obj_pos;

float snoise(vec3 p) {
    return sin(p.x * 3.7 + u_time * 5.2) * cos(p.y * 3.9 - u_time * 4.6) * sin(p.z * 4.1 + u_time * 6.1);
}

void main() {
    vec3 displaced = p3d_Vertex.xyz;
    float disp = snoise(displaced * 1.8) * 0.08 * u_turbulence;
    displaced += p3d_Normal * disp;

    vec4 view_pos = p3d_ModelViewMatrix * vec4(displaced, 1.0);
    v_view_dir = normalize(-view_pos.xyz);
    v_norm_view = normalize(p3d_NormalMatrix * p3d_Normal);
    v_obj_pos = p3d_Vertex.xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(displaced, 1.0);
}
"""

PLASMA_ORB_FRAG = """#version 150
in vec3 v_norm_view;
in vec3 v_view_dir;
in vec3 v_obj_pos;
uniform float u_time;
uniform float u_intensity;
uniform vec4 u_core_color;
uniform vec4 u_edge_color;
out vec4 fragColor;

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), f.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
        f.z
    );
}

float fbm3(vec3 p) {
    float v = 0.0;
    float a = 0.52;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise3(p);
        p = p * 2.07 + vec3(0.0, 0.0, u_time * 0.85);
        a *= 0.5;
    }
    return v;
}

void main() {
    float ndv = clamp(abs(dot(normalize(v_norm_view), normalize(v_view_dir))), 0.0, 1.0);
    vec3 npos = normalize(v_obj_pos) * 3.8;
    float gran = fbm3(npos + vec3(u_time * 1.35, -u_time * 1.1, u_time * 0.9));
    float detail = fbm3(npos * 2.4 - vec3(u_time * 1.9, u_time * 1.5, 0.0));
    float cells = clamp(gran * 0.68 + detail * 0.42, 0.0, 1.0);

    // Rich solar granulation: dark convective sunspot lanes -> fiery plasma ridges -> bright limb corona!
    float sunspot = smoothstep(0.18, 0.55, cells);
    float hot_ridge = smoothstep(0.62, 0.92, cells);
    float rim_corona = pow(1.0 - ndv, 2.4);

    vec3 deep_col = u_edge_color.rgb * 0.48;
    vec3 col = mix(deep_col, u_edge_color.rgb, sunspot);
    col = mix(col, u_core_color.rgb, hot_ridge * 0.85);
    col += vec3(1.0, 0.96, 0.85) * pow(hot_ridge, 3.0) * 0.45;
    col += u_core_color.rgb * rim_corona * 0.95;
    col *= u_intensity;

    // Soft tone-map ceiling so solar granulation detail never clips to flat white!
    col = col / (1.0 + col * 0.32);

    float alpha = clamp((0.68 + 0.32 * cells) * u_core_color.a, 0.0, 1.0);
    fragColor = vec4(col, alpha);
}
"""

ENERGY_FLOW_VERT = """#version 150
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;
out vec3 v_pos;
out vec3 v_norm_view;
out vec3 v_view_dir;
void main() {
    v_pos = p3d_Vertex.xyz;
    vec4 vp = p3d_ModelViewMatrix * p3d_Vertex;
    v_view_dir = normalize(-vp.xyz);
    v_norm_view = normalize(p3d_NormalMatrix * p3d_Normal);
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

ENERGY_FLOW_FRAG = """#version 150
in vec3 v_pos;
in vec3 v_norm_view;
in vec3 v_view_dir;
uniform float u_time;
uniform float u_alpha;
uniform vec4 u_color_a;
uniform vec4 u_color_b;
out vec4 fragColor;

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float vnoise3_flow(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i + vec3(0,0,0)), hash31(i + vec3(1,0,0)), f.x),
            mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x),
            mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y),
        f.z
    );
}

void main() {
    vec3 q = v_pos * vec3(1.8, 1.8, 0.85) - vec3(0.0, 0.0, u_time * 4.8);
    float n1 = vnoise3_flow(q);
    float n2 = vnoise3_flow(q * 2.3 + vec3(u_time * 2.1, -u_time * 1.9, 0.0));
    float wisp = smoothstep(0.22, 0.85, n1 * 0.62 + n2 * 0.38);

    float ndv = abs(dot(normalize(v_norm_view), normalize(v_view_dir)));
    float soft_edge = smoothstep(0.02, 0.55, ndv);

    vec3 col = mix(u_color_b.rgb, u_color_a.rgb, wisp);
    col += vec3(1.0, 0.98, 0.95) * pow(wisp, 3.0) * 0.65;
    float a = clamp(wisp * soft_edge * u_alpha, 0.0, 1.0);
    fragColor = vec4(col * 1.35, a);
}
"""


class HDAssetLibrary:
    """Cached GPU GLSL shaders, procedural HD mipmapped textures, and specular Materials."""

    _instance = None

    def __init__(self) -> None:
        self.sky_shader = Shader.make(Shader.SL_GLSL, vertex=SKY_DOME_VERT, fragment=SKY_DOME_FRAG)
        self.plasma_shader = Shader.make(Shader.SL_GLSL, vertex=PLASMA_ORB_VERT, fragment=PLASMA_ORB_FRAG)
        self.energy_shader = Shader.make(Shader.SL_GLSL, vertex=ENERGY_FLOW_VERT, fragment=ENERGY_FLOW_FRAG)

        self.textures: Dict[str, Texture] = {}
        self.materials: Dict[str, Material] = {}
        self._build_procedural_textures()
        self._build_materials()

    @classmethod
    def get(cls) -> "HDAssetLibrary":
        if cls._instance is None:
            cls._instance = HDAssetLibrary()
        return cls._instance

    @staticmethod
    def _upload_rgb_texture(name: str, rgb_uint8: np.ndarray, wrap: bool = True) -> Texture:
        h, w = rgb_uint8.shape[:2]
        tex = Texture(name)
        tex.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgb)
        # Convert RGB -> BGR for Panda3D F_rgb memory layout
        bgr = np.ascontiguousarray(rgb_uint8[:, :, ::-1])
        tex.setRamImage(bgr.tobytes())
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setAnisotropicDegree(8)
        mode = SamplerState.WM_repeat if wrap else SamplerState.WM_clamp
        tex.setWrapU(mode)
        tex.setWrapV(mode)
        return tex

    @staticmethod
    def _upload_rgba_texture(name: str, rgba_uint8: np.ndarray) -> Texture:
        h, w = rgba_uint8.shape[:2]
        tex = Texture(name)
        tex.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgba)
        bgra = np.empty_like(rgba_uint8)
        bgra[:, :, 0] = rgba_uint8[:, :, 2]
        bgra[:, :, 1] = rgba_uint8[:, :, 1]
        bgra[:, :, 2] = rgba_uint8[:, :, 0]
        bgra[:, :, 3] = rgba_uint8[:, :, 3]
        tex.setRamImage(np.ascontiguousarray(bgra).tobytes())
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setWrapU(SamplerState.WM_clamp)
        tex.setWrapV(SamplerState.WM_clamp)
        return tex

    def _build_procedural_textures(self) -> None:
        rng = np.random.default_rng(2026)
        size = 256
        y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size

        # 1. Neutral Micro-Detail Grain Texture (modulates terrain vertex colors for crisp HD grass & cobbles!)
        cellular = (
            0.5
            + 0.16 * np.sin(x * 2 * np.pi * 14.0) * np.cos(y * 2 * np.pi * 14.0)
            + 0.10 * np.sin((x + y) * 2 * np.pi * 29.0)
            + 0.12 * rng.uniform(-1.0, 1.0, (size, size))
        )
        detail_val = np.clip(192.0 + (cellular - 0.5) * 145.0, 130.0, 255.0).astype(np.uint8)
        detail_rgb = np.stack([detail_val, detail_val, np.clip(detail_val * 0.97, 0, 255).astype(np.uint8)], axis=-1)
        self.textures["terrain_detail"] = self._upload_rgb_texture("terrain_detail", detail_rgb)

        # 2. Medieval Cut-Stone Masonry Texture (castle, gatehouse, stone ruins, golem)
        row_h = 32
        brick_row = (np.arange(size)[:, None] // row_h)
        stagger = (brick_row % 2) * 32
        mortar_y = (np.arange(size)[:, None] % row_h) < 3
        mortar_x = ((np.arange(size)[None, :] + stagger) % 64) < 3
        mortar = mortar_x | mortar_y
        stone_noise = rng.normal(210.0, 14.0, (size, size))
        brick_tint = ((brick_row * 17 + ((np.arange(size)[None, :] + stagger) // 64) * 31) % 24) - 12
        stone_lum = np.where(mortar, 118.0, np.clip(stone_noise + brick_tint, 150.0, 248.0)).astype(np.uint8)
        stone_rgb = np.stack([stone_lum, stone_lum, np.clip(stone_lum * 1.02, 0, 255).astype(np.uint8)], axis=-1)
        self.textures["stone_masonry"] = self._upload_rgb_texture("stone_masonry", stone_rgb)

        # 3. Organic Tree Bark & Medieval Timber Texture
        streaks = (
            195.0
            + 32.0 * np.sin(x * 2 * np.pi * 18.0 + 1.8 * np.sin(y * 2 * np.pi * 3.0))
            + rng.normal(0.0, 11.0, (size, size))
        )
        bark_l = np.clip(streaks, 125.0, 250.0).astype(np.uint8)
        bark_rgb = np.stack([bark_l, np.clip(bark_l * 0.92, 0, 255).astype(np.uint8), np.clip(bark_l * 0.82, 0, 255).astype(np.uint8)], axis=-1)
        self.textures["wood_bark"] = self._upload_rgb_texture("wood_bark", bark_rgb)

        # 4. Lush Leafy Canopy Texture
        dappled = (
            202.0
            + 34.0 * np.sin(x * 2 * np.pi * 11.0) * np.sin(y * 2 * np.pi * 11.0)
            + 22.0 * np.cos((x - y) * 2 * np.pi * 23.0)
            + rng.normal(0.0, 14.0, (size, size))
        )
        leaf_l = np.clip(dappled, 135.0, 255.0).astype(np.uint8)
        leaf_rgb = np.stack([np.clip(leaf_l * 0.92, 0, 255).astype(np.uint8), leaf_l, np.clip(leaf_l * 0.88, 0, 255).astype(np.uint8)], axis=-1)
        self.textures["foliage"] = self._upload_rgb_texture("foliage", leaf_rgb)

        # 5. Soft Radial Volumetric Glow Particle Sprite (128x128 RGBA)
        ps = 128
        py_g, px_g = np.mgrid[0:ps, 0:ps].astype(np.float32)
        dist = np.hypot(px_g - (ps - 1) * 0.5, py_g - (ps - 1) * 0.5) / (ps * 0.5)
        falloff = np.clip(1.0 - dist, 0.0, 1.0)
        core = np.power(falloff, 2.2)
        rgba = np.zeros((ps, ps, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip(255.0 * np.power(falloff, 0.7), 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(255.0 * np.power(falloff, 0.7), 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(255.0 * np.power(falloff, 0.7), 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(255.0 * core, 0, 255).astype(np.uint8)
        self.textures["soft_particle"] = self._upload_rgba_texture("soft_particle", rgba)

    def _build_materials(self) -> None:
        # Matte natural terrain material with subtle dew sheen
        mat_terrain = Material("terrain_mat")
        mat_terrain.setSpecular(Vec4(0.08, 0.10, 0.07, 1.0))
        mat_terrain.setShininess(14.0)
        self.materials["terrain"] = mat_terrain

        # Burnished medieval gold & bronze
        mat_gold = Material("gold_mat")
        mat_gold.setSpecular(Vec4(0.95, 0.82, 0.42, 1.0))
        mat_gold.setShininess(64.0)
        self.materials["gold"] = mat_gold

        # Oiled archmage leather & armor
        mat_leather = Material("leather_mat")
        mat_leather.setSpecular(Vec4(0.32, 0.26, 0.20, 1.0))
        mat_leather.setShininess(28.0)
        self.materials["leather"] = mat_leather

        # Stone & Golem obsidian armor
        mat_stone = Material("stone_mat")
        mat_stone.setSpecular(Vec4(0.24, 0.26, 0.30, 1.0))
        mat_stone.setShininess(32.0)
        self.materials["stone"] = mat_stone

        # Warm sorcerer skin & dark-indigo Jujutsu High uniform rim illumination under the Shibuya Veil
        mat_skin = Material("skin_mat")
        mat_skin.setEmission(Vec4(0.32, 0.23, 0.20, 1.0))
        mat_skin.setSpecular(Vec4(0.18, 0.15, 0.14, 1.0))
        mat_skin.setShininess(18.0)
        self.materials["skin"] = mat_skin

        mat_uniform = Material("uniform_mat")
        mat_uniform.setEmission(Vec4(0.05, 0.06, 0.13, 1.0))
        mat_uniform.setSpecular(Vec4(0.20, 0.22, 0.34, 1.0))
        mat_uniform.setShininess(24.0)
        self.materials["uniform"] = mat_uniform

        mat_sakura = Material("sakura_mat")
        mat_sakura.setEmission(Vec4(0.24, 0.11, 0.17, 1.0))
        mat_sakura.setSpecular(Vec4(0.12, 0.08, 0.10, 1.0))
        mat_sakura.setShininess(12.0)
        self.materials["sakura"] = mat_sakura


def apply_plasma_orb_shader(
    node: NodePath,
    core_rgba: Tuple[float, float, float, float],
    edge_rgba: Tuple[float, float, float, float],
    intensity: float = 1.6,
    turbulence: float = 1.0,
    additive: bool = False,
) -> None:
    """Attach the custom GLSL boiling stellar plasma/fire shader to a 3D sphere/mesh."""
    lib = HDAssetLibrary.get()
    node.setShader(lib.plasma_shader)
    node.setShaderInput("u_time", 0.0)
    node.setShaderInput("u_intensity", float(intensity))
    node.setShaderInput("u_turbulence", float(turbulence))
    node.setShaderInput("u_core_color", Vec4(*core_rgba))
    node.setShaderInput("u_edge_color", Vec4(*edge_rgba))
    node.setLightOff(1)
    node.setFogOff(1)
    node.setTransparency(TransparencyAttrib.MAlpha)
    if additive:
        node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
        node.setDepthWrite(False)


def apply_energy_flow_shader(
    node: NodePath,
    color_a: Tuple[float, float, float, float],
    color_b: Tuple[float, float, float, float],
    alpha: float = 0.88,
    additive: bool = True,
) -> None:
    """Attach the custom GLSL scrolling fluid plasma/flame/water/frost shader to a 3D mesh."""
    lib = HDAssetLibrary.get()
    node.setShader(lib.energy_shader)
    node.setShaderInput("u_time", 0.0)
    node.setShaderInput("u_alpha", float(alpha))
    node.setShaderInput("u_color_a", Vec4(*color_a))
    node.setShaderInput("u_color_b", Vec4(*color_b))
    node.setTwoSided(True)
    node.setLightOff(1)
    node.setFogOff(1)
    node.setTransparency(TransparencyAttrib.MAlpha)
    if additive:
        node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
        node.setDepthWrite(False)
