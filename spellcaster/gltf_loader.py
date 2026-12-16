"""Fast vectorized glTF 2.0 (.gltf + .bin) & binary GLB (.glb) loader for Panda3D with TriangleSoup export."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
from panda3d.core import (
    AlphaTestAttrib,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexArrayFormat,
    GeomVertexData,
    GeomVertexFormat,
    InternalName,
    NodePath,
    RenderAttrib,
    SamplerState,
    Texture,
    TransparencyAttrib,
)
from PIL import Image


ASSETS_ROOT = Path(__file__).resolve().parent.parent / "game_web" / "public" / "assets"

# Pre-registered packed V3n3c4t2 float32 vertex format (12 floats = 48 bytes/vertex) for zero-loop buffer upload
_PACKED_FMT: Optional[GeomVertexFormat] = None


def get_packed_v3n3c4t2_format() -> GeomVertexFormat:
    global _PACKED_FMT
    if _PACKED_FMT is None:
        arr = GeomVertexArrayFormat()
        arr.addColumn(InternalName.getVertex(), 3, Geom.NTFloat32, Geom.CPoint)
        arr.addColumn(InternalName.getNormal(), 3, Geom.NTFloat32, Geom.CVector)
        arr.addColumn(InternalName.getColor(), 4, Geom.NTFloat32, Geom.CColor)
        arr.addColumn(InternalName.getTexcoord(), 2, Geom.NTFloat32, Geom.CTexcoord)
        fmt = GeomVertexFormat()
        fmt.addArray(arr)
        _PACKED_FMT = GeomVertexFormat.registerFormat(fmt)
    return _PACKED_FMT


@dataclass
class TriangleSoup:
    """Non-indexed triangle soup (3*T vertices) in Panda3D Z-up coordinates, ready for instant plane slicing."""

    pos: np.ndarray   # (N, 3) float32
    norm: np.ndarray  # (N, 3) float32
    col: np.ndarray   # (N, 4) float32
    uv: np.ndarray    # (N, 2) float32
    texture: Optional[Texture] = None
    alpha_cutout: bool = False
    two_sided: bool = False

    @property
    def vertex_count(self) -> int:
        return int(self.pos.shape[0])

    @property
    def bounds_min(self) -> np.ndarray:
        return self.pos.min(axis=0) if len(self.pos) else np.zeros(3, dtype=np.float32)

    @property
    def bounds_max(self) -> np.ndarray:
        return self.pos.max(axis=0) if len(self.pos) else np.zeros(3, dtype=np.float32)

    @property
    def center(self) -> np.ndarray:
        if len(self.pos) == 0:
            return np.zeros(3, dtype=np.float32)
        return 0.5 * (self.pos.min(axis=0) + self.pos.max(axis=0))

    @property
    def extent(self) -> float:
        if len(self.pos) == 0:
            return 0.0
        return float(np.linalg.norm(self.pos.max(axis=0) - self.pos.min(axis=0)))

    def transformed(
        self,
        scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        yaw_deg: float = 0.0,
        translate: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        tint_rgb: Optional[Tuple[float, float, float]] = None,
    ) -> "TriangleSoup":
        if len(self.pos) == 0:
            return self
        p = self.pos * np.array(scale, dtype=np.float32)
        n = self.norm.copy()
        if abs(yaw_deg) > 1e-4:
            rad = math.radians(yaw_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            rot = np.array([[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            p = p @ rot.T
            n = n @ rot.T
        p = p + np.array(translate, dtype=np.float32)
        c = self.col.copy()
        if tint_rgb is not None:
            c[:, 0] = np.clip(c[:, 0] * tint_rgb[0], 0.0, 1.5)
            c[:, 1] = np.clip(c[:, 1] * tint_rgb[1], 0.0, 1.5)
            c[:, 2] = np.clip(c[:, 2] * tint_rgb[2], 0.0, 1.5)
        return TriangleSoup(
            pos=p,
            norm=n,
            col=c,
            uv=self.uv.copy(),
            texture=self.texture,
            alpha_cutout=self.alpha_cutout,
            two_sided=self.two_sided,
        )


def merge_soups(soups: List[TriangleSoup]) -> List[TriangleSoup]:
    """Group and concatenate TriangleSoups sharing the same texture & alpha state."""
    groups: Dict[Tuple[int, bool, bool], List[TriangleSoup]] = {}
    tex_map: Dict[int, Optional[Texture]] = {}
    for s in soups:
        if s.vertex_count == 0:
            continue
        tid = id(s.texture) if s.texture is not None else 0
        tex_map[tid] = s.texture
        key = (tid, s.alpha_cutout, s.two_sided)
        groups.setdefault(key, []).append(s)

    merged: List[TriangleSoup] = []
    for (tid, cutout, two_s), items in groups.items():
        if len(items) == 1:
            merged.append(items[0])
        else:
            merged.append(
                TriangleSoup(
                    pos=np.concatenate([x.pos for x in items], axis=0),
                    norm=np.concatenate([x.norm for x in items], axis=0),
                    col=np.concatenate([x.col for x in items], axis=0),
                    uv=np.concatenate([x.uv for x in items], axis=0),
                    texture=tex_map[tid],
                    alpha_cutout=cutout,
                    two_sided=two_s,
                )
            )
    return merged


def soup_to_nodepath(name: str, soups: List[TriangleSoup]) -> NodePath:
    """Upload one or more TriangleSoups directly into a Panda3D NodePath using vectorized memory buffers."""
    root = NodePath(name)
    fmt = get_packed_v3n3c4t2_format()

    for idx, s in enumerate(soups):
        n_verts = s.vertex_count
        if n_verts < 3:
            continue
        n_verts = (n_verts // 3) * 3
        packed = np.empty((n_verts, 12), dtype=np.float32)
        packed[:, 0:3] = s.pos[:n_verts]
        packed[:, 3:6] = s.norm[:n_verts]
        packed[:, 6:10] = s.col[:n_verts]
        packed[:, 10:12] = s.uv[:n_verts]

        vdata = GeomVertexData(f"{name}_{idx}", fmt, Geom.UHStatic)
        vdata.uncleanSetNumRows(n_verts)
        vdata.modifyArray(0).modifyHandle().setData(packed.tobytes())

        tris = GeomTriangles(Geom.UHStatic)
        idx_arr = np.arange(n_verts, dtype=np.int32)
        tris.setIndexType(Geom.NTUint32)
        tris.modifyVertices().uncleanSetNumRows(n_verts)
        tris.modifyVertices().modifyHandle().setData(idx_arr.astype(np.uint32).tobytes())

        geom = Geom(vdata)
        geom.addPrimitive(tris)
        gnode = GeomNode(f"{name}_g{idx}")
        gnode.addGeom(geom)
        np_part = root.attachNewNode(gnode)
        if s.texture is not None:
            np_part.setTexture(s.texture, 1)
        if s.alpha_cutout:
            np_part.setAttrib(AlphaTestAttrib.make(RenderAttrib.MGreaterEqual, 0.38))
            np_part.setTransparency(TransparencyAttrib.MBinary, 1)
        if s.two_sided or s.alpha_cutout:
            np_part.setTwoSided(True)

    return root


# ---------------------------------------------------------------------------
# Internal glTF 2.0 / GLB Binary Helpers
# ---------------------------------------------------------------------------

_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


def _quat_to_mat3(q: List[float]) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float32,
    )


def _node_local_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float32).reshape((4, 4)).T
    m = np.eye(4, dtype=np.float32)
    if "scale" in node:
        sx, sy, sz = node["scale"]
        m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    if "rotation" in node:
        r = np.eye(4, dtype=np.float32)
        r[:3, :3] = _quat_to_mat3(node["rotation"])
        m = r @ m
    if "translation" in node:
        tx, ty, tz = node["translation"]
        m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def _read_accessor(gltf: dict, buffers: List[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    blob = buffers[bv.get("buffer", 0)]
    dtype = np.dtype(_COMP_DTYPE[acc["componentType"]])
    n_comp = _TYPE_COUNT[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    item_bytes = dtype.itemsize * n_comp

    if stride and stride != item_bytes:
        raw = np.frombuffer(blob, dtype=np.uint8, count=stride * (count - 1) + item_bytes, offset=offset)
        strided = np.lib.stride_tricks.as_strided(raw, shape=(count, item_bytes), strides=(stride, 1))
        arr = np.ascontiguousarray(strided).view(dtype).reshape((count, n_comp))
    else:
        arr = np.frombuffer(blob, dtype=dtype, count=count * n_comp, offset=offset).reshape((count, n_comp))

    if acc.get("normalized"):
        if dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        elif dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
    return arr


def _round_foliage_normals(pos: np.ndarray, norm: np.ndarray, amount: float = 0.78) -> np.ndarray:
    """Port of game_web/src/world/nature.ts roundNormals(): blends leaf card normals outward for lush canopies."""
    if len(pos) == 0:
        return norm
    bmin = pos.min(axis=0)
    bmax = pos.max(axis=0)
    center = 0.5 * (bmin + bmax)
    size = np.maximum(bmax - bmin, 1e-3)
    center[2] -= size[2] * 0.15  # shift slightly low in Z-up so crown tops catch sunlight
    radial = (pos - center) / size
    r_len = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-5)
    radial = radial / r_len
    blended = norm * (1.0 - amount) + radial * amount
    b_len = np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-5)
    return (blended / b_len).astype(np.float32)


class ValleyAssetKit:
    """Singleton repository caching Quaternius nature glTFs, Movement Lab GLB kits, and disk textures."""

    _instance: Optional["ValleyAssetKit"] = None

    @classmethod
    def get(cls) -> "ValleyAssetKit":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self.available: bool = ASSETS_ROOT.exists()
        self._textures: Dict[str, Texture] = {}
        self._nature_soups: Dict[str, List[TriangleSoup]] = {}
        self._nature_protos: Dict[str, NodePath] = {}
        self._kit_soups: Dict[str, List[TriangleSoup]] = {}
        self._kit_protos: Dict[str, NodePath] = {}
        self._kits_loaded: bool = False
        self._painted_grain_tex: Texture = self._build_painted_grain_texture()

    def _build_painted_grain_texture(self) -> Texture:
        """Subtle limestone/timber surface micro-grain for vertex-colored Movement Lab kit pieces."""
        rng = np.random.default_rng(2026)
        sz = 128
        yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
        course = np.where((yy % 16 < 1.3) | (((xx + (yy // 16) * 16) % 32) < 1.2), 0.88, 1.0)
        grain = 0.94 + 0.06 * np.sin(xx * 0.35) * np.cos(yy * 0.45) + rng.uniform(-0.04, 0.04, (sz, sz))
        val = np.clip((course * grain) * 255.0, 180.0, 255.0).astype(np.uint8)
        rgba = np.stack([val, val, val, np.full_like(val, 255)], axis=-1)
        tex = Texture("kit_painted_grain")
        tex.setup2dTexture(sz, sz, Texture.T_unsigned_byte, Texture.F_rgba)
        tex.setRamImageAs(rgba.tobytes(), "RGBA")
        tex.setWrapU(SamplerState.WM_repeat)
        tex.setWrapV(SamplerState.WM_repeat)
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.generateRamMipmapImages()
        return tex

    def load_image_texture(self, rel_or_abs: Path, repeat: bool = True, flip_y: bool = True) -> Optional[Texture]:
        key = f"{rel_or_abs}|{repeat}|{flip_y}"
        if key in self._textures:
            return self._textures[key]
        path = rel_or_abs if rel_or_abs.is_absolute() else (ASSETS_ROOT / rel_or_abs)
        if not path.exists():
            return None
        img = Image.open(path).convert("RGBA")
        if flip_y:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        w, h = img.size
        arr = np.asarray(img, dtype=np.uint8)
        # Convert RGB -> BGR? Panda3D setRamImageAs(..., "RGBA") expects R, G, B, A bytes directly!
        tex = Texture(path.stem)
        tex.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgba)
        tex.setRamImageAs(arr.tobytes(), "RGBA")
        mode = SamplerState.WM_repeat if repeat else SamplerState.WM_clamp
        tex.setWrapU(mode)
        tex.setWrapV(mode)
        tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setAnisotropicDegree(4)
        tex.generateRamMipmapImages()
        self._textures[key] = tex
        return tex

    def _extract_primitive_soup(
        self,
        gltf: dict,
        buffers: List[bytes],
        prim: dict,
        world_mat_gltf: np.ndarray,
        base_dir: Path,
        is_nature: bool,
    ) -> Optional[TriangleSoup]:
        attrs = prim.get("attributes", {})
        if "POSITION" not in attrs:
            return None
        pos_raw = _read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float32)
        n_v = len(pos_raw)
        if "NORMAL" in attrs:
            norm_raw = _read_accessor(gltf, buffers, attrs["NORMAL"]).astype(np.float32)
        else:
            norm_raw = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (n_v, 1))

        if "TEXCOORD_0" in attrs:
            uv_raw = _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
        else:
            uv_raw = np.zeros((n_v, 2), dtype=np.float32)

        if "COLOR_0" in attrs:
            col_raw = _read_accessor(gltf, buffers, attrs["COLOR_0"]).astype(np.float32)
            if col_raw.shape[1] == 3:
                col_raw = np.hstack([col_raw, np.ones((n_v, 1), dtype=np.float32)])
            # Convert glTF linear vertex colors to crisp sRGB for sunlit rendering
            col_raw[:, :3] = np.power(np.clip(col_raw[:, :3], 0.0, 1.0), 1.0 / 2.2)
        else:
            col_raw = np.ones((n_v, 4), dtype=np.float32)

        if "indices" in prim:
            idx = _read_accessor(gltf, buffers, prim["indices"]).reshape(-1)
            pos_raw = pos_raw[idx]
            norm_raw = norm_raw[idx]
            uv_raw = uv_raw[idx]
            col_raw = col_raw[idx]

        # Apply glTF node hierarchy matrix in glTF space
        ones = np.ones((len(pos_raw), 1), dtype=np.float32)
        pos_g = (np.hstack([pos_raw, ones]) @ world_mat_gltf.T)[:, :3]
        rot_part = world_mat_gltf[:3, :3]
        norm_g = norm_raw @ rot_part.T
        n_len = np.maximum(np.linalg.norm(norm_g, axis=1, keepdims=True), 1e-5)
        norm_g = norm_g / n_len

        # Material inspection
        mat_def = gltf.get("materials", [{}])[prim["material"]] if "material" in prim and gltf.get("materials") else {}
        mat_name = mat_def.get("name", "")
        pbr = mat_def.get("pbrMetallicRoughness", {})
        base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        bf_srgb = [base_factor[0] ** (1.0 / 2.2), base_factor[1] ** (1.0 / 2.2), base_factor[2] ** (1.0 / 2.2), base_factor[3]]

        is_foliage = any(k in mat_name for k in ("Leaves", "Leaf", "Grass", "Flowers", "Bush"))
        if is_nature and mat_name == "Leaves_NormalTree":
            # Match game_web/src/world/nature.ts crown broadening (1.18x XZ)
            pos_g[:, 0] *= 1.18
            pos_g[:, 2] *= 1.18

        # Convert glTF Y-up (x, y, z) -> Panda3D Z-up (x, -z, y) (det = +1, preserves winding!)
        pos_p3d = np.stack([pos_g[:, 0], -pos_g[:, 2], pos_g[:, 1]], axis=-1).astype(np.float32)
        norm_p3d = np.stack([norm_g[:, 0], -norm_g[:, 2], norm_g[:, 1]], axis=-1).astype(np.float32)

        if is_nature and is_foliage and "Flower" not in mat_name and "Clover" not in mat_name:
            round_amt = 0.50 if "Pine" in mat_name else 0.78
            norm_p3d = _round_foliage_normals(pos_p3d, norm_p3d, amount=round_amt)

        # Texture & UV handling
        tex: Optional[Texture] = None
        uv_p3d = uv_raw.copy()
        uv_p3d[:, 1] = 1.0 - uv_p3d[:, 1]  # glTF top-left -> OpenGL bottom-left with flipped image

        tex_info = pbr.get("baseColorTexture")
        if tex_info is not None and "textures" in gltf and "images" in gltf:
            img_idx = gltf["textures"][tex_info["index"]].get("source", 0)
            uri = gltf["images"][img_idx].get("uri")
            if uri:
                tex = self.load_image_texture(base_dir / uri, repeat=True, flip_y=True)
                # Nature textures carry full color; ignore dark dummy COLOR_0 if present on leaf cards
                if is_nature and is_foliage:
                    col_raw[:, :3] = 1.0

        if tex is None and mat_name == "HS_painted":
            tex = self._painted_grain_tex
            # Generate clean world-space triplanar-like UVs so every painted wall/prop gets crisp grain
            abs_n = np.abs(norm_p3d)
            use_x = (abs_n[:, 0] >= abs_n[:, 1]) & (abs_n[:, 0] >= abs_n[:, 2])
            use_y = (~use_x) & (abs_n[:, 1] >= abs_n[:, 2])
            u_tri = np.where(use_x, pos_p3d[:, 1], pos_p3d[:, 0]) * 0.55
            v_tri = np.where(use_x | use_y, pos_p3d[:, 2], pos_p3d[:, 1]) * 0.55
            uv_p3d = np.stack([u_tri, v_tri], axis=-1).astype(np.float32)

        col_out = col_raw.copy()
        for c_i in range(4):
            col_out[:, c_i] *= bf_srgb[c_i]
        if mat_name.startswith("HS_glow"):
            col_out[:, 0:3] = np.array([1.0, 0.82, 0.44], dtype=np.float32)

        alpha_cut = mat_def.get("alphaMode") == "MASK" or is_foliage
        two_s = bool(mat_def.get("doubleSided", False)) or alpha_cut
        return TriangleSoup(
            pos=pos_p3d,
            norm=norm_p3d,
            col=col_out.astype(np.float32),
            uv=uv_p3d.astype(np.float32),
            texture=tex,
            alpha_cutout=alpha_cut,
            two_sided=two_s,
        )

    def get_nature_soups(self, name: str) -> List[TriangleSoup]:
        if name in self._nature_soups:
            return self._nature_soups[name]
        gltf_path = ASSETS_ROOT / "nature" / f"{name}.gltf"
        if not gltf_path.exists():
            self._nature_soups[name] = []
            return []
        gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
        buffers: List[bytes] = []
        for buf in gltf.get("buffers", []):
            buffers.append((gltf_path.parent / buf["uri"]).read_bytes())

        soups: List[TriangleSoup] = []

        def visit(node_idx: int, parent_mat: np.ndarray) -> None:
            nd = gltf["nodes"][node_idx]
            mat = parent_mat @ _node_local_matrix(nd)
            if "mesh" in nd:
                for prim in gltf["meshes"][nd["mesh"]].get("primitives", []):
                    s = self._extract_primitive_soup(gltf, buffers, prim, mat, gltf_path.parent, is_nature=True)
                    if s is not None:
                        soups.append(s)
            for ch in nd.get("children", []):
                visit(ch, mat)

        scene_nodes = gltf["scenes"][gltf.get("scene", 0)]["nodes"]
        ident = np.eye(4, dtype=np.float32)
        for rn in scene_nodes:
            visit(rn, ident)

        merged = merge_soups(soups)
        self._nature_soups[name] = merged
        return merged

    def get_nature_node(self, name: str) -> Optional[NodePath]:
        if name not in self._nature_protos:
            soups = self.get_nature_soups(name)
            if not soups:
                return None
            self._nature_protos[name] = soup_to_nodepath(f"nature_{name}", soups)
        return self._nature_protos[name]

    def _ensure_glb_kits_loaded(self) -> None:
        if self._kits_loaded:
            return
        self._kits_loaded = True
        props_dir = ASSETS_ROOT / "props"
        if not props_dir.exists():
            return
        glb_files = [
            "gothic_buildings.glb",
            "gothic_street.glb",
            "town_props.glb",
            "rocks.glb",
            "watchtower.glb",
            "monument.glb",
            "gothic_chapel.glb",
            "gothic.glb",
            "gothic_wilds.glb",
        ]
        for fname in glb_files:
            fpath = props_dir / fname
            if not fpath.exists():
                continue
            with open(fpath, "rb") as f:
                magic, _ver, total_len = struct.unpack("<III", f.read(12))
                if magic != 0x46546C67:
                    continue
                j_len, _j_type = struct.unpack("<II", f.read(8))
                gltf = json.loads(f.read(j_len).decode("utf-8"))
                buffers: List[bytes] = []
                if f.tell() + 8 <= total_len:
                    b_len, _b_type = struct.unpack("<II", f.read(8))
                    buffers.append(f.read(b_len))

            scene_roots = gltf["scenes"][gltf.get("scene", 0)]["nodes"]
            for root_idx in scene_roots:
                root_node = gltf["nodes"][root_idx]
                piece_name = root_node.get("name", f"piece_{root_idx}")
                if piece_name in self._kit_soups:
                    continue
                soups: List[TriangleSoup] = []

                def visit_piece(n_idx: int, p_mat: np.ndarray, is_root: bool = False) -> None:
                    nd = gltf["nodes"][n_idx]
                    # Root kit piece sits at local origin (matching game_web/src/world/kit.ts)
                    mat = p_mat if is_root else (p_mat @ _node_local_matrix(nd))
                    if "mesh" in nd:
                        for prim in gltf["meshes"][nd["mesh"]].get("primitives", []):
                            s = self._extract_primitive_soup(gltf, buffers, prim, mat, props_dir, is_nature=False)
                            if s is not None:
                                soups.append(s)
                    for ch in nd.get("children", []):
                        visit_piece(ch, mat, False)

                visit_piece(root_idx, np.eye(4, dtype=np.float32), is_root=True)
                if soups:
                    self._kit_soups[piece_name] = merge_soups(soups)

    def get_kit_soups(self, piece_name: str) -> List[TriangleSoup]:
        self._ensure_glb_kits_loaded()
        return self._kit_soups.get(piece_name, [])

    def get_kit_node(self, piece_name: str) -> Optional[NodePath]:
        if piece_name not in self._kit_protos:
            soups = self.get_kit_soups(piece_name)
            if not soups:
                return None
            self._kit_protos[piece_name] = soup_to_nodepath(f"kit_{piece_name}", soups)
        return self._kit_protos[piece_name]
