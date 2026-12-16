"""Exact 3D mesh plane slicing & cooling cut-cap generator (vectorized NumPy port of game_web/src/slice.ts)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np
from panda3d.core import NodePath

from spellcaster.gltf_loader import TriangleSoup, merge_soups, soup_to_nodepath


EPS = 1e-4


@dataclass
class CoolingCutCap:
    """Tracks a glowing molten cross-section cap NodePath as it cools down over ~2 seconds."""

    np: NodePath
    hot_rgb: Tuple[float, float, float]
    age: float = 0.0


def _clip_single_soup(
    soup: TriangleSoup,
    plane_pt: np.ndarray,
    plane_norm: np.ndarray,
) -> Tuple[Optional[TriangleSoup], Optional[TriangleSoup], np.ndarray]:
    """
    Clip a single TriangleSoup against plane `(x - plane_pt) . plane_norm = 0`.
    Returns `(soup_pos_side, soup_neg_side, crossing_points_Mx3)`.
    """
    n_verts = (soup.vertex_count // 3) * 3
    if n_verts < 3:
        return None, None, np.empty((0, 3), dtype=np.float32)

    pos = soup.pos[:n_verts].reshape((-1, 3, 3))
    norm = soup.norm[:n_verts].reshape((-1, 3, 3))
    col = soup.col[:n_verts].reshape((-1, 3, 4))
    uv = soup.uv[:n_verts].reshape((-1, 3, 2))

    # Signed distances of all triangle vertices in one vectorized dot product
    dists = np.einsum("tvj,j->tv", pos - plane_pt[None, None, :], plane_norm)
    has_pos = np.any(dists > EPS, axis=1)
    has_neg = np.any(dists < -EPS, axis=1)

    only_pos = has_pos & (~has_neg)
    only_neg = has_neg & (~has_pos)
    straddle = has_pos & has_neg

    if not np.any(has_neg) and not np.any(straddle):
        return soup, None, np.empty((0, 3), dtype=np.float32)
    if not np.any(has_pos) and not np.any(straddle):
        return None, soup, np.empty((0, 3), dtype=np.float32)

    pos_a_list = [pos[only_pos].reshape((-1, 3))]
    norm_a_list = [norm[only_pos].reshape((-1, 3))]
    col_a_list = [col[only_pos].reshape((-1, 4))]
    uv_a_list = [uv[only_pos].reshape((-1, 2))]

    pos_b_list = [pos[only_neg].reshape((-1, 3))]
    norm_b_list = [norm[only_neg].reshape((-1, 3))]
    col_b_list = [col[only_neg].reshape((-1, 4))]
    uv_b_list = [uv[only_neg].reshape((-1, 2))]

    cut_pts: List[np.ndarray] = []

    # Clip only the straddling triangles (typically <5% of total mesh triangles)
    s_indices = np.flatnonzero(straddle)
    for ti in s_indices:
        tp = pos[ti]
        tn = norm[ti]
        tc = col[ti]
        tu = uv[ti]
        td = dists[ti]

        poly_a_p, poly_a_n, poly_a_c, poly_a_u = [], [], [], []
        poly_b_p, poly_b_n, poly_b_c, poly_b_u = [], [], [], []

        for e in range(3):
            e2 = (e + 1) % 3
            di, dj = float(td[e]), float(td[e2])
            pi, pj = tp[e], tp[e2]
            ni, nj = tn[e], tn[e2]
            ci, cj = tc[e], tc[e2]
            ui, uj = tu[e], tu[e2]

            if di >= -EPS:
                poly_a_p.append(pi)
                poly_a_n.append(ni)
                poly_a_c.append(ci)
                poly_a_u.append(ui)
            if di <= EPS:
                poly_b_p.append(pi)
                poly_b_n.append(ni)
                poly_b_c.append(ci)
                poly_b_u.append(ui)

            if (di > EPS and dj < -EPS) or (di < -EPS and dj > EPS):
                t = di / (di - dj)
                ip = pi + (pj - pi) * t
                inrm = ni + (nj - ni) * t
                ic = ci + (cj - ci) * t
                iu = ui + (uj - ui) * t
                poly_a_p.append(ip)
                poly_a_n.append(inrm)
                poly_a_c.append(ic)
                poly_a_u.append(iu)
                poly_b_p.append(ip)
                poly_b_n.append(inrm)
                poly_b_c.append(ic)
                poly_b_u.append(iu)
                if not soup.alpha_cutout:
                    cut_pts.append(ip)

        for k in range(1, len(poly_a_p) - 1):
            pos_a_list.append(np.stack([poly_a_p[0], poly_a_p[k], poly_a_p[k + 1]], axis=0))
            norm_a_list.append(np.stack([poly_a_n[0], poly_a_n[k], poly_a_n[k + 1]], axis=0))
            col_a_list.append(np.stack([poly_a_c[0], poly_a_c[k], poly_a_c[k + 1]], axis=0))
            uv_a_list.append(np.stack([poly_a_u[0], poly_a_u[k], poly_a_u[k + 1]], axis=0))

        for k in range(1, len(poly_b_p) - 1):
            pos_b_list.append(np.stack([poly_b_p[0], poly_b_p[k], poly_b_p[k + 1]], axis=0))
            norm_b_list.append(np.stack([poly_b_n[0], poly_b_n[k], poly_b_n[k + 1]], axis=0))
            col_b_list.append(np.stack([poly_b_c[0], poly_b_c[k], poly_b_c[k + 1]], axis=0))
            uv_b_list.append(np.stack([poly_b_u[0], poly_b_u[k], poly_b_u[k + 1]], axis=0))

    pa = np.concatenate(pos_a_list, axis=0)
    pb = np.concatenate(pos_b_list, axis=0)
    soup_a = (
        TriangleSoup(
            pos=pa.astype(np.float32),
            norm=np.concatenate(norm_a_list, axis=0).astype(np.float32),
            col=np.concatenate(col_a_list, axis=0).astype(np.float32),
            uv=np.concatenate(uv_a_list, axis=0).astype(np.float32),
            texture=soup.texture,
            alpha_cutout=soup.alpha_cutout,
            two_sided=True,
        )
        if len(pa) >= 3
        else None
    )
    soup_b = (
        TriangleSoup(
            pos=pb.astype(np.float32),
            norm=np.concatenate(norm_b_list, axis=0).astype(np.float32),
            col=np.concatenate(col_b_list, axis=0).astype(np.float32),
            uv=np.concatenate(uv_b_list, axis=0).astype(np.float32),
            texture=soup.texture,
            alpha_cutout=soup.alpha_cutout,
            two_sided=True,
        )
        if len(pb) >= 3
        else None
    )
    cross_arr = np.stack(cut_pts, axis=0).astype(np.float32) if cut_pts else np.empty((0, 3), dtype=np.float32)
    return soup_a, soup_b, cross_arr


def _build_planar_cap_soup(
    cross_pts: np.ndarray,
    plane_norm: np.ndarray,
    flip_normal: bool,
) -> Optional[TriangleSoup]:
    """Build a triangulated cross-section cap polygon on the cut plane from intersection vertices."""
    if len(cross_pts) < 3:
        return None
    center = cross_pts.mean(axis=0)
    # Build orthonormal basis (u, v) on the cut plane
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(plane_norm[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u_ax = np.cross(ref, plane_norm)
    u_ax = u_ax / max(float(np.linalg.norm(u_ax)), 1e-6)
    v_ax = np.cross(plane_norm, u_ax)

    rel = cross_pts - center[None, :]
    px = rel @ u_ax
    py = rel @ v_ax
    angs = np.arctan2(py, px)
    order = np.argsort(angs)
    # Subsample angularly if dense so caps stay lean and convex-clean
    if len(order) > 36:
        step = max(1, len(order) // 32)
        order = order[::step]
    ring = cross_pts[order]
    m = len(ring)
    if m < 3:
        return None

    tris_p = np.empty((m * 3, 3), dtype=np.float32)
    for k in range(m):
        k2 = (k + 1) % m
        tris_p[k * 3] = center
        if flip_normal:
            tris_p[k * 3 + 1] = ring[k2]
            tris_p[k * 3 + 2] = ring[k]
        else:
            tris_p[k * 3 + 1] = ring[k]
            tris_p[k * 3 + 2] = ring[k2]

    n_dir = (-plane_norm if flip_normal else plane_norm).astype(np.float32)
    norms = np.tile(n_dir[None, :], (m * 3, 1))
    cols = np.ones((m * 3, 4), dtype=np.float32)
    uvs = np.zeros((m * 3, 2), dtype=np.float32)
    return TriangleSoup(pos=tris_p, norm=norms, col=cols, uv=uvs, texture=None, alpha_cutout=False, two_sided=True)


def split_soups_by_plane(
    soups: List[TriangleSoup],
    plane_pt: Tuple[float, float, float],
    plane_norm: Tuple[float, float, float],
) -> Optional[Tuple[List[TriangleSoup], Optional[TriangleSoup], List[TriangleSoup], Optional[TriangleSoup]]]:
    """
    Slice `soups` along `(plane_pt, plane_norm)`.
    Returns `(parts_pos, cap_pos, parts_neg, cap_neg)` or `None` if the plane missed the geometry.
    """
    pt = np.array(plane_pt, dtype=np.float32)
    nrm = np.array(plane_norm, dtype=np.float32)
    n_len = float(np.linalg.norm(nrm))
    if n_len < 1e-6:
        return None
    nrm /= n_len

    parts_a: List[TriangleSoup] = []
    parts_b: List[TriangleSoup] = []
    crossings: List[np.ndarray] = []

    for s in soups:
        sa, sb, cr = _clip_single_soup(s, pt, nrm)
        if sa is not None:
            parts_a.append(sa)
        if sb is not None:
            parts_b.append(sb)
        if len(cr):
            crossings.append(cr)

    if not parts_a or not parts_b:
        return None

    all_cross = np.concatenate(crossings, axis=0) if crossings else np.empty((0, 3), dtype=np.float32)
    cap_a = _build_planar_cap_soup(all_cross, nrm, flip_normal=True)
    cap_b = _build_planar_cap_soup(all_cross, nrm, flip_normal=False)
    return merge_soups(parts_a), cap_a, merge_soups(parts_b), cap_b


def recenter_piece(
    parts: List[TriangleSoup],
    cap: Optional[TriangleSoup] = None,
) -> Tuple[List[TriangleSoup], Optional[TriangleSoup], np.ndarray]:
    """Translate a cut piece's vertices so its bounding-box center sits at `(0, 0, 0)`."""
    mins = [p.bounds_min for p in parts if p.vertex_count > 0]
    maxs = [p.bounds_max for p in parts if p.vertex_count > 0]
    if not mins:
        return parts, cap, np.zeros(3, dtype=np.float32)
    bmin = np.min(np.stack(mins, axis=0), axis=0)
    bmax = np.max(np.stack(maxs, axis=0), axis=0)
    center = 0.5 * (bmin + bmax)

    out_parts = [
        TriangleSoup(
            pos=p.pos - center[None, :],
            norm=p.norm,
            col=p.col,
            uv=p.uv,
            texture=p.texture,
            alpha_cutout=p.alpha_cutout,
            two_sided=True,
        )
        for p in parts
    ]
    out_cap = (
        TriangleSoup(
            pos=cap.pos - center[None, :],
            norm=cap.norm,
            col=cap.col,
            uv=cap.uv,
            texture=None,
            alpha_cutout=False,
            two_sided=True,
        )
        if cap is not None
        else None
    )
    return out_parts, out_cap, center


def build_piece_node_with_glow_cap(
    name: str,
    parts: List[TriangleSoup],
    cap: Optional[TriangleSoup],
    hot_rgb: Tuple[float, float, float] = (0.55, 1.45, 2.2),
    cooling_list: Optional[List[CoolingCutCap]] = None,
) -> NodePath:
    """Build a Panda3D NodePath for a sliced piece plus an unlit molten cross-section cap that cools down."""
    np_piece = soup_to_nodepath(name, parts)
    if cap is not None and cap.vertex_count >= 3:
        cap_np = soup_to_nodepath(f"{name}_cap", [cap])
        cap_np.reparentTo(np_piece)
        cap_np.setLightOff(1)
        cap_np.setColorScale(hot_rgb[0], hot_rgb[1], hot_rgb[2], 1.0)
        if cooling_list is not None:
            cooling_list.append(CoolingCutCap(np=cap_np, hot_rgb=hot_rgb))
    return np_piece


def shatter_soups(soups: List[TriangleSoup], target_pieces: int = 5, seed: int = 13) -> List[List[TriangleSoup]]:
    """Recursively split a TriangleSoup list into `target_pieces` convex-ish 3D shards (like shatterParts in slice.ts)."""
    rng = np.random.default_rng(seed)
    pieces: List[List[TriangleSoup]] = [soups]
    guards = 0
    while len(pieces) < target_pieces and guards < target_pieces * 4:
        guards += 1
        # Split largest piece
        pieces.sort(key=lambda pl: max((s.extent for s in pl), default=0.0), reverse=True)
        biggest = pieces[0]
        mins = [s.bounds_min for s in biggest if s.vertex_count > 0]
        maxs = [s.bounds_max for s in biggest if s.vertex_count > 0]
        if not mins:
            break
        center = 0.5 * (np.min(mins, axis=0) + np.max(maxs, axis=0))
        nrm = rng.normal(size=3).astype(np.float32)
        nrm /= max(float(np.linalg.norm(nrm)), 1e-5)
        res = split_soups_by_plane(biggest, tuple(center.tolist()), tuple(nrm.tolist()))
        if res is None:
            continue
        pa, ca, pb, cb = res
        if ca is not None:
            ca.col[:] = np.array([0.42, 0.36, 0.32, 1.0], dtype=np.float32)
            pa.append(ca)
        if cb is not None:
            cb.col[:] = np.array([0.42, 0.36, 0.32, 1.0], dtype=np.float32)
            pb.append(cb)
        pieces.pop(0)
        pieces.append(pa)
        pieces.append(pb)
    return pieces


def update_cooling_caps(cooling_list: List[CoolingCutCap], dt: float) -> None:
    """Cool glowing cut faces smoothly from incandescent glow down to charred resting timber/stone."""
    rest = (0.36, 0.29, 0.25)
    for c in list(cooling_list):
        if c.np.isEmpty():
            cooling_list.remove(c)
            continue
        c.age += dt
        k = math.exp(-c.age * 2.1)
        if k < 0.02:
            c.np.clearLight()
            c.np.setColorScale(rest[0], rest[1], rest[2], 1.0)
            cooling_list.remove(c)
        else:
            r = rest[0] * (1.0 - k) + c.hot_rgb[0] * k
            g = rest[1] * (1.0 - k) + c.hot_rgb[1] * k
            b = rest[2] * (1.0 - k) + c.hot_rgb[2] * k
            c.np.setColorScale(r, g, b, 1.0)
