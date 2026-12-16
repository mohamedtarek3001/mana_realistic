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
uniform vec3 u_zenith;
uniform vec3 u_mid;
uniform vec3 u_haze;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_tint;
uniform float u_stars;
uniform float u_cloud_bright;
out vec4 fragColor;

float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
        mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
        f.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 5; i++) {
        v += amp * vnoise2(p);
        p = p * 2.03 + vec2(1.7, 9.2);
        amp *= 0.5;
    }
    return v;
}

void main() {
    vec3 d = normalize(v_dir);
    float elev = d.z;
    vec3 sdir = normalize(u_sun_dir);

    vec3 col = mix(u_haze, u_mid, smoothstep(0.0, 0.28, elev));
    col = mix(col, u_zenith, smoothstep(0.22, 0.95, elev));

    float sd = max(dot(d, sdir), 0.0);
    col += u_sun_tint * (pow(sd, 6.0) * 0.26 + pow(sd, 64.0) * 0.48);
    col += (u_sun_tint * 1.45) * smoothstep(0.9988, 0.9996, sd);

    // Twinkling stars in Enchanted Twilight & alien dimensions!
    if (u_stars > 0.01 && elev > 0.05) {
        vec2 suv = d.xy / (elev + 0.35) * 82.0;
        vec2 cell = floor(suv);
        float rnd = hash21(cell);
        if (rnd > 0.962) {
            vec2 f = fract(suv) - 0.5;
            float dist = length(f);
            float twinkle = 0.55 + 0.45 * sin(u_time * (2.5 + rnd * 4.0) + rnd * 60.0);
            float star = smoothstep(0.22, 0.03, dist) * twinkle * smoothstep(0.05, 0.35, elev) * u_stars;
            col += vec3(0.95, 0.96, 1.25) * star * 1.35;
        }
    }

    // Sunlit volumetric cumulus clouds drifting across the valley
    if (elev > 0.0) {
        vec2 uv = d.xy / (elev + 0.14) * 1.15 + vec2(u_time * 0.006, u_time * 0.0025);
        float base = fbm(uv * 1.1);
        float detail = fbm(uv * 4.2 + 3.1);
        float n = base * 0.78 + detail * 0.32;
        float cover = smoothstep(0.54, 0.78, n);
        vec2 to_sun = normalize(sdir.xy + vec2(1e-4)) * 0.05;
        float lit = clamp((n - (fbm((uv + to_sun) * 1.1) * 0.78 + detail * 0.32)) * 6.0 + 0.6, 0.0, 1.0);
        vec3 cloud_shadow = mix(vec3(0.22, 0.20, 0.36), vec3(0.74, 0.80, 0.92), u_cloud_bright);
        vec3 cloud_lit = mix(vec3(0.48, 0.42, 0.70), min(vec3(1.0), u_sun_tint * 1.15), u_cloud_bright);
        vec3 cloud = mix(cloud_shadow, cloud_lit, lit);
        float fade = smoothstep(0.02, 0.22, elev);
        col = mix(col, cloud, cover * fade * 0.90);
        col = mix(col, u_haze, (1.0 - smoothstep(0.0, 0.12, elev)) * 0.52);
    } else {
        col = u_haze;
    }

    // Domain Expansion: UNLIMITED VOID cosmic event horizon override!
    if (u_domain_void > 0.01) {
        vec3 void_bg = vec3(0.01, 0.01, 0.03);
        float ring_dist = abs(sd - 0.94);
        float bh_ring = exp(-ring_dist * 48.0);
        float streak = fbm(d.xy * 18.0 + vec2(u_time * 0.4, 0.0));
        vec3 void_col = void_bg + vec3(0.95, 0.98, 1.0) * bh_ring * 1.5 + vec3(0.28, 0.55, 1.0) * pow(streak, 3.0) * 0.85;
        col = mix(col, void_col, clamp(u_domain_void, 0.0, 1.0));
    }

    col = col / (1.0 + col * 0.18);
    fragColor = vec4(col, 1.0);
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

UV_QUAD_VERT = """#version 150
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
uniform mat4 p3d_ModelViewProjectionMatrix;
out vec2 v_uv;
void main() {
    v_uv = p3d_MultiTexCoord0;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

SIGIL_FRAG = """#version 150
in vec2 v_uv;
uniform vec4 u_color;
uniform float u_alpha;
uniform float u_time;
out vec4 fragColor;

float sdSegment(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
    return length(pa - ba * h);
}

void main() {
    vec2 p = (v_uv - 0.5) * 2.0;
    float r = length(p);
    if (r > 1.0) discard;
    float a = atan(p.y, p.x);

    float outerRing = smoothstep(0.034, 0.008, abs(r - 0.94));
    float midRing = smoothstep(0.026, 0.006, abs(r - 0.78));
    float innerRing = smoothstep(0.026, 0.006, abs(r - 0.46));
    float coreRing = smoothstep(0.022, 0.005, abs(r - 0.22));

    float runeBand = smoothstep(0.79, 0.81, r) * smoothstep(0.93, 0.91, r);
    float ticks = smoothstep(0.3, 0.7, sin(a * 24.0 + u_time * 2.2) * cos(a * 12.0 - r * 28.0));
    float runes = runeBand * ticks * 0.9;

    float rot1 = a + u_time * 0.65;
    float rot2 = a - u_time * 0.55;
    vec2 p1 = vec2(cos(rot1), sin(rot1)) * r;
    vec2 p2 = vec2(cos(rot2), sin(rot2)) * r;
    float star = 0.0;
    for (int i = 0; i < 3; i++) {
        float th = float(i) * 2.0943951;
        float th2 = th + 2.0943951;
        vec2 v0 = vec2(cos(th), sin(th)) * 0.76;
        vec2 v1 = vec2(cos(th2), sin(th2)) * 0.76;
        star = max(star, smoothstep(0.025, 0.006, sdSegment(p1, v0, v1)));
        vec2 u0 = vec2(cos(th + 1.0471975), sin(th + 1.0471975)) * 0.76;
        vec2 u1 = vec2(cos(th2 + 1.0471975), sin(th2 + 1.0471975)) * 0.76;
        star = max(star, smoothstep(0.025, 0.006, sdSegment(p2, u0, u1)));
    }
    float petal = smoothstep(0.022, 0.006, abs(r - (0.34 + 0.09 * cos(a * 8.0 - u_time * 1.4))));
    float fill = (1.0 - smoothstep(0.0, 0.95, r)) * 0.14;
    float glow = outerRing * 1.3 + midRing * 1.1 + innerRing + coreRing + runes + star * 1.15 + petal * 0.85 + fill;
    vec3 col = mix(u_color.rgb, vec3(1.0, 0.97, 0.86), clamp(outerRing + star * 0.45, 0.0, 1.0));
    fragColor = vec4(col, clamp(glow * u_alpha, 0.0, 1.0));
}
"""

ACCRETION_FRAG = """#version 150
in vec2 v_uv;
uniform float u_time;
uniform float u_alpha;
out vec4 fragColor;

void main() {
    vec2 p = (v_uv - 0.5) * 2.0;
    float r = length(p);
    if (r < 0.34 || r > 1.0) discard;
    float ang = atan(p.y, p.x);
    float swirl1 = sin(ang * 4.0 - r * 14.0 + u_time * 5.2) * 0.5 + 0.5;
    float swirl2 = sin(ang * 9.0 + r * 22.0 - u_time * 7.8) * 0.5 + 0.5;
    float ring = smoothstep(0.34, 0.44, r) * smoothstep(1.0, 0.55, r);
    float photonRing = smoothstep(0.058, 0.0, abs(r - 0.41));
    vec3 outerCol = mix(vec3(0.45, 0.16, 1.0), vec3(0.20, 0.85, 1.0), swirl1);
    vec3 innerCol = vec3(1.0, 0.72, 1.0);
    vec3 col = mix(outerCol, innerCol, photonRing * 0.85 + swirl2 * 0.35);
    col += vec3(1.0, 0.88, 1.0) * photonRing * 0.75;
    float a = clamp((ring * (0.45 + 0.55 * swirl1) + photonRing) * u_alpha, 0.0, 1.0);
    fragColor = vec4(col, a);
}
"""

SLASH_ARC_FRAG = """#version 150
in vec2 v_uv;
uniform vec4 u_color;
uniform float u_alpha;
out vec4 fragColor;

void main() {
    float edge = smoothstep(0.0, 0.25, v_uv.y) * smoothstep(1.0, 0.55, v_uv.y);
    float core = smoothstep(0.55, 0.95, v_uv.y) * smoothstep(1.0, 0.88, v_uv.y);
    float along = smoothstep(0.0, 0.45, v_uv.x) * smoothstep(1.0, 0.84, v_uv.x);
    vec3 c = u_color.rgb * edge + vec3(1.0, 0.98, 1.0) * core * 1.15;
    fragColor = vec4(c, clamp((edge * 0.75 + core) * along * u_alpha, 0.0, 1.0));
}
"""

CLEFT_FRAG = """#version 150
in vec2 v_uv;
uniform vec4 u_color;
uniform float u_alpha;
out vec4 fragColor;

void main() {
    float across = 1.0 - abs(v_uv.y - 0.5) * 2.0;
    float along = sin(v_uv.x * 3.14159265);
    float core = pow(max(0.0, across), 3.0) * along;
    vec3 c = mix(u_color.rgb, vec3(1.0, 0.98, 1.0), core);
    fragColor = vec4(c, clamp(pow(max(0.0, across), 1.35) * along * u_alpha, 0.0, 1.0));
}
"""

WATERFALL_FRAG = """#version 150
in vec2 v_uv;
uniform float u_time;
uniform vec3 u_col_a;
uniform vec3 u_col_b;
out vec4 fragColor;

float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float n2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2(1.0, 0.0)), f.x), mix(h21(i + vec2(0.0, 1.0)), h21(i + vec2(1.0, 1.0)), f.x), f.y);
}
void main() {
    float edge = smoothstep(0.0, 0.24, v_uv.x) * smoothstep(1.0, 0.76, v_uv.x);
    float fadeBot = smoothstep(0.0, 0.34, v_uv.y);
    float fadeTop = smoothstep(1.0, 0.90, v_uv.y);
    float s1 = n2(vec2(v_uv.x * 8.0, v_uv.y * 14.0 + u_time * 2.8));
    float s2 = n2(vec2(v_uv.x * 16.0 + 3.1, v_uv.y * 26.0 + u_time * 4.8));
    float foam = smoothstep(0.46, 0.86, s1 * 0.6 + s2 * 0.55);
    vec3 col = mix(u_col_a, u_col_b, foam);
    col += u_col_b * (1.0 - smoothstep(0.0, 0.42, v_uv.y)) * 0.18;
    float alpha = edge * fadeBot * fadeTop * (0.48 + foam * 0.38);
    fragColor = vec4(col, alpha);
}
"""

PORTAL_VORTEX_FRAG = """#version 150
in vec2 v_uv;
uniform float u_time;
uniform float u_prox;
uniform vec3 u_col_a;
uniform vec3 u_col_b;
out vec4 fragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec2 p = (v_uv - 0.5) * 2.0;
    float r = length(p);
    if (r > 1.0) discard;
    float ang = atan(p.y, p.x);

    float spin = u_time * (1.6 + u_prox * 2.8);
    float twist = ang + 4.8 * (1.0 - r) - spin;
    float arm1 = 0.5 + 0.5 * sin(twist * 3.0 + sin(r * 9.0 - u_time * 2.4));
    float arm2 = 0.5 + 0.5 * cos(twist * 5.0 - r * 12.0 + u_time * 3.2);
    float nebula = smoothstep(0.18, 0.92, arm1 * 0.62 + arm2 * 0.48);

    vec3 abyss = vec3(0.03, 0.02, 0.09);
    vec3 swirl = mix(u_col_a, u_col_b, arm2) * (0.38 + nebula * 0.72);
    float centerDepth = smoothstep(0.0, 0.52, r);
    vec3 col = mix(abyss, swirl, 0.32 + centerDepth * 0.68);

    vec2 starUv = vec2(ang * 3.8 + r * 2.5 - u_time * 0.35, r * 11.0 - u_time * 0.9);
    vec2 cell = floor(starUv);
    vec2 f = fract(starUv) - 0.5;
    float h = hash21(cell);
    if (h > 0.76) {
        float twinkle = 0.5 + 0.5 * sin(u_time * 5.0 + h * 40.0);
        float s = smoothstep(0.24, 0.02, length(f)) * twinkle;
        col += mix(u_col_b, vec3(1.0, 0.96, 0.88), 0.55) * s * 0.95;
    }

    float rim = smoothstep(0.74, 0.94, r) * (1.0 - smoothstep(0.94, 1.0, r));
    col += mix(u_col_a, u_col_b, 0.5 + 0.5 * sin(ang * 6.0 + u_time * 4.0)) * rim * (0.95 + u_prox * 0.55);
    float pulse = pow(0.5 + 0.5 * sin(r * 16.0 - u_time * (4.0 + u_prox * 5.0)), 4.0) * u_prox;
    col += u_col_b * pulse * 0.35 * (1.0 - r * 0.5);
    float alpha = smoothstep(1.0, 0.88, r) * (0.86 + rim * 0.14);
    fragColor = vec4(min(col, vec3(1.0)), alpha);
}
"""

WATER_STREAM_VERT = """#version 150
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
in vec4 p3d_Color;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
out vec2 v_uv;
out vec2 v_flow;
out vec3 v_world;
void main() {
    v_uv = p3d_MultiTexCoord0;
    v_flow = p3d_Color.rg * 2.0 - 1.0;
    vec4 wp = p3d_ModelMatrix * p3d_Vertex;
    v_world = wp.xyz;
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
}
"""

WATER_STREAM_FRAG = """#version 150
in vec2 v_uv;
in vec2 v_flow;
in vec3 v_world;
uniform float u_time;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_deep;
uniform vec3 u_shallow;
uniform vec3 u_sky;
uniform vec3 u_foam;
uniform vec3 u_fog_col;
uniform float u_fog_density;
out vec4 fragColor;

float wh(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float wn(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(wh(i), wh(i + vec2(1.0, 0.0)), f.x), mix(wh(i + vec2(0.0, 1.0)), wh(i + vec2(1.0, 1.0)), f.x), f.y);
}
float ripples(vec2 p) {
    return wn(p) * 0.55 + wn(p * 2.3 + 7.1) * 0.3 + wn(p * 5.1 - 3.7) * 0.15;
}
void main() {
    float across = abs(v_uv.x);
    vec2 fp = vec2(v_uv.x * 2.2, v_uv.y * 0.55 - u_time * 0.9);
    vec2 fp2 = vec2(v_uv.x * 3.1 + 4.0, v_uv.y * 0.9 - u_time * 1.4);
    float h = ripples(fp) * 0.6 + ripples(fp2) * 0.4;
    float e = 0.08;
    float hx = ripples(fp + vec2(e, 0.0)) * 0.6 + ripples(fp2 + vec2(e, 0.0)) * 0.4;
    float hy = ripples(fp + vec2(0.0, e)) * 0.6 + ripples(fp2 + vec2(0.0, e)) * 0.4;
    vec2 flowDir = normalize(v_flow + vec2(1e-4));
    vec2 lateral = vec2(-flowDir.y, flowDir.x);
    vec2 slope = lateral * (h - hx) * 2.4 + flowDir * (h - hy) * 1.8;
    float crest = sin(v_uv.y * 12.0 - u_time * 2.6 + 5.0 * h);
    slope += flowDir * crest * 0.05;
    vec3 n = normalize(vec3(slope.x, slope.y, 1.0));

    vec3 viewDir = normalize(u_cam_pos - v_world);
    float shallow = smoothstep(0.24, 0.82, across);
    vec3 col = mix(u_deep, u_shallow, shallow);
    col *= 0.85 + 0.30 * h;

    float fres = pow(1.0 - max(dot(n, viewDir), 0.0), 3.4);
    col = mix(col, u_sky, clamp(fres * 0.74 + 0.09, 0.0, 1.0));

    vec3 sdir = normalize(u_sun_dir);
    vec3 r = reflect(-sdir, n);
    float glintSharp = pow(max(dot(r, viewDir), 0.0), 180.0) * 1.4;
    float glintSoft = pow(max(dot(r, viewDir), 0.0), 32.0) * 0.28;
    col += vec3(1.0, 0.95, 0.82) * (glintSharp + glintSoft);

    float streak = smoothstep(0.68, 0.90, wn(vec2(v_uv.x * 6.5, v_uv.y * 0.28 - u_time * 1.15)));
    col += vec3(0.38, 0.68, 0.82) * streak * smoothstep(0.15, 0.95, crest) * 0.24;

    float foam = smoothstep(0.66, 0.95, across + (h - 0.5) * 0.38);
    col = mix(col, u_foam, foam * smoothstep(0.38, 0.72, h) * 0.76);

    float dist = length(u_cam_pos - v_world);
    float fog_f = 1.0 - exp(-pow(dist * u_fog_density, 2.0));
    col = mix(col, u_fog_col, clamp(fog_f, 0.0, 1.0));

    float alpha = mix(0.92, 0.56, shallow) * (1.0 - smoothstep(0.90, 1.0, across));
    fragColor = vec4(min(col, vec3(1.0)), alpha);
}
"""

GRASS_WIND_VERT = """#version 150
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;
in vec2 p3d_MultiTexCoord0;
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform float u_time;
uniform vec3 u_player;
uniform vec4 u_blast0;
uniform vec4 u_blast1;
uniform vec4 u_blast2;
uniform vec4 u_blast3;
out vec4 v_col;
out vec2 v_uv;
out vec3 v_norm;
out vec3 v_world;

void applyBlast(vec4 b, vec2 base_xy, inout vec2 push) {
    if (b.w <= 0.001) return;
    vec2 d = base_xy - b.xy;
    float l = length(d);
    if (l < b.z) {
        push += normalize(d + vec2(1e-4)) * (1.0 - smoothstep(b.z * 0.45, b.z, l)) * b.w * 1.35;
    }
}

void main() {
    float h = clamp(p3d_MultiTexCoord0.y, 0.0, 1.0);
    vec3 wp = p3d_Vertex.xyz;
    vec2 base_xy = wp.xy;

    // Wind front & local flutter across the valley meadow (game_web/src/world/grass.ts)
    float front = dot(base_xy, vec2(0.34, 0.22)) - u_time * 2.1;
    float gust = smoothstep(-0.52, 0.94, sin(front));
    float flutter = sin(dot(base_xy, vec2(1.9, -1.3)) - u_time * 4.4);
    vec2 push = vec2(0.55, 0.28) * (0.10 + 0.36 * gust + 0.08 * flutter);

    // Flatten blades gently around the player & spell shockwaves!
    vec2 to_p = base_xy - u_player.xy;
    float pd = length(to_p);
    if (pd < 2.2) {
        push += normalize(to_p + vec2(1e-4)) * (1.0 - smoothstep(0.35, 2.2, pd)) * 0.85;
    }
    applyBlast(u_blast0, base_xy, push);
    applyBlast(u_blast1, base_xy, push);
    applyBlast(u_blast2, base_xy, push);
    applyBlast(u_blast3, base_xy, push);

    float bend = min(length(push), 1.25) * h * h;
    vec2 dir = normalize(push + vec2(1e-5));
    wp.xy += dir * bend * 0.85;
    wp.z -= bend * 0.26;

    v_world = wp;
    v_col = p3d_Color;
    v_uv = p3d_MultiTexCoord0;
    v_norm = normalize(mix(p3d_Normal, vec3(0.0, 0.0, 1.0), 0.58));
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(wp, 1.0);
}
"""

GRASS_WIND_FRAG = """#version 150
in vec4 v_col;
in vec2 v_uv;
in vec3 v_norm;
in vec3 v_world;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_tint;
uniform vec3 u_fog_col;
uniform float u_fog_density;
out vec4 fragColor;

void main() {
    float h = clamp(v_uv.y, 0.0, 1.0);
    vec3 sdir = normalize(u_sun_dir);
    vec3 viewDir = normalize(u_cam_pos - v_world);
    vec3 n = normalize(v_norm);

    float wrap = 0.55;
    float ndl = clamp((dot(n, sdir) + wrap) / (1.0 + wrap), 0.0, 1.0);
    float ao = mix(0.46, 1.08, h);
    vec3 albedo = v_col.rgb * u_tint * ao;

    // Subsurface sunlit translucency + morning dew specular glint
    float back = clamp((dot(viewDir, -sdir) + 0.45) / 1.45, 0.0, 1.0);
    vec3 col = albedo * (0.44 + 0.72 * ndl);
    col += albedo * vec3(1.0, 0.92, 0.68) * back * back * 0.34 * h;
    vec3 hv = normalize(sdir + viewDir);
    float dew = pow(max(dot(n, hv), 0.0), 48.0) * 0.18 * smoothstep(0.45, 1.0, h);
    col += vec3(1.0, 0.96, 0.85) * dew;

    float dist = length(u_cam_pos - v_world);
    float fog_f = 1.0 - exp(-pow(dist * u_fog_density, 2.0));
    col = mix(col, u_fog_col, clamp(fog_f, 0.0, 1.0));
    fragColor = vec4(min(col, vec3(1.0)), 1.0);
}
"""


class HDAssetLibrary:
    """Cached GPU GLSL shaders, procedural HD mipmapped textures, and specular Materials."""

    _instance = None

    def __init__(self) -> None:
        self.sky_shader = Shader.make(Shader.SL_GLSL, vertex=SKY_DOME_VERT, fragment=SKY_DOME_FRAG)
        self.plasma_shader = Shader.make(Shader.SL_GLSL, vertex=PLASMA_ORB_VERT, fragment=PLASMA_ORB_FRAG)
        self.energy_shader = Shader.make(Shader.SL_GLSL, vertex=ENERGY_FLOW_VERT, fragment=ENERGY_FLOW_FRAG)
        self.sigil_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=SIGIL_FRAG)
        self.accretion_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=ACCRETION_FRAG)
        self.slash_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=SLASH_ARC_FRAG)
        self.cleft_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=CLEFT_FRAG)
        self.waterfall_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=WATERFALL_FRAG)
        self.portal_shader = Shader.make(Shader.SL_GLSL, vertex=UV_QUAD_VERT, fragment=PORTAL_VORTEX_FRAG)
        self.water_shader = Shader.make(Shader.SL_GLSL, vertex=WATER_STREAM_VERT, fragment=WATER_STREAM_FRAG)
        self.grass_shader = Shader.make(Shader.SL_GLSL, vertex=GRASS_WIND_VERT, fragment=GRASS_WIND_FRAG)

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


def apply_sigil_shader(
    node: NodePath,
    color_rgba: Tuple[float, float, float, float] = (1.0, 0.78, 0.25, 1.0),
    alpha: float = 0.9,
) -> None:
    """Attach game_web's rotating dual-hexagram arcane rune circle shader to a horizontal UV quad."""
    lib = HDAssetLibrary.get()
    node.setShader(lib.sigil_shader)
    node.setShaderInput("u_color", Vec4(*color_rgba))
    node.setShaderInput("u_alpha", float(alpha))
    node.setShaderInput("u_time", 0.0)
    node.setTwoSided(True)
    node.setLightOff(1)
    node.setFogOff(1)
    node.setTransparency(TransparencyAttrib.MAlpha)
    node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
    node.setDepthWrite(False)


def apply_accretion_shader(node: NodePath, alpha: float = 1.0) -> None:
    """Attach game_web's relativistic Black Hole accretion disk & photon-ring shader."""
    lib = HDAssetLibrary.get()
    node.setShader(lib.accretion_shader)
    node.setShaderInput("u_time", 0.0)
    node.setShaderInput("u_alpha", float(alpha))
    node.setTwoSided(True)
    node.setLightOff(1)
    node.setFogOff(1)
    node.setTransparency(TransparencyAttrib.MAlpha)
    node.setAttrib(ColorBlendAttrib.make(ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
    node.setDepthWrite(False)

