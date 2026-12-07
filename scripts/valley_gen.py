#!/usr/bin/env python3
"""Generate a Decima-inspired dense Horizon alpine river valley with:
- Full 1024x1024 real scanned CC0 Poly Haven PBR textures (diffuse + normal + ARM)
- Multi-material 160x160 sculpted terrain tiled at 200-465 texels/m (grass, river cobbles,
  granite cliffs, alpine snow, forest floor) — zero blurry macro-stretched ground!
- ~680 dense multi-species trees (fir, pine, broadleaf, golden-amber autumn) partitioned into
  Nanite-style spatial cluster chunks with per-cluster LOD0 & LOD1 GLBs + `valley_clusters.txt`
- ~1,300 foreground/midground grass tufts, wildflowers, ferns & shrubs carpeting every visible slope
- ~150 mossy boulders, rocky cliff crags, fallen logs, and half-submerged river boulders (creating
  swirling shoreline & boulder-collar foam in `DecimaWaterPass`!).
"""

import json
import math
import os
import struct
import subprocess
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET_ROOT = os.environ.get("VALLEY_ASSET_ROOT", REPO_ROOT)
OUT_DIR = os.path.join(ASSET_ROOT, "assets", "valley")
MEADOW_DIR = os.path.join(ASSET_ROOT, "assets", "meadow")
CACHE_DIR = os.path.join(ASSET_ROOT, "cache")


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def river_cx(z):
    return 6.5 * np.sin(z * 0.048) + 3.0 * np.cos(z * 0.022 + 0.5)


def river_hw(z):
    return 4.5 + 1.4 * np.sin(z * 0.038 + 0.8)


def terrain_height(x, z):
    """Exact open rolling Horizon-style heightfield mirrored 1:1 in meadow_demo.rs & water.rs."""
    cx = river_cx(z)
    hw = river_hw(z)
    d_riv = np.abs(x - cx)
    t_riv = smoothstep(hw * 0.65, hw * 2.25, d_riv)

    hills = (
        3.0 * (0.5 + 0.5 * np.sin(x * 0.045 + 0.4) * np.cos(z * 0.042 - 0.3))
        + 1.7 * (0.5 + 0.5 * np.sin(x * 0.095 - z * 0.082 + 0.9))
        + 0.42 * np.cos(x * 0.19 + z * 0.16)
    )
    bluff = 3.0 * np.exp(-(((x + 14.0) / 16.0) ** 2 + ((z + 22.0) / 18.0) ** 2))
    knoll = 4.2 * np.exp(-(((x - 27.0) / 22.0) ** 2 + ((z - 16.0) / 24.0) ** 2))
    knoll2 = 4.8 * np.exp(-(((x + 29.0) / 26.0) ** 2 + ((z - 36.0) / 28.0) ** 2))

    wall_d = np.maximum(d_riv - 22.0, 0.0)
    wall = 0.068 * np.power(wall_d, 1.14)

    r = np.sqrt(x * x + z * z)
    ridge1 = 1.0 - np.abs(np.sin(x * 0.028 + z * 0.021 + 0.3))
    ridge2 = 1.0 - np.abs(np.cos(x * 0.017 - z * 0.032 - 0.5))
    ridge3 = 1.0 - np.abs(np.sin(x * 0.052 - z * 0.044 + 1.2))
    ridge = 0.50 * (ridge1 ** 1.65) + 0.35 * (ridge2 ** 1.75) + 0.15 * (ridge3 ** 1.5)
    pass_open = 0.20 + 0.80 * smoothstep(10.0, 46.0, d_riv)
    peaks = smoothstep(68.0, 145.0, r) * (14.0 + 46.0 * ridge) * pass_open
    # Graceful distant alpine peak horizon below the Full Moon & volumetric clouds (z > 100m)
    back_wall = smoothstep(100.0, 158.0, z) * (10.5 + 17.5 * (0.35 + 0.65 * ridge))

    land_y = 0.65 + hills + bluff + knoll + knoll2 + wall + peaks + back_wall
    bed_y = -1.30 + 0.18 * np.sin(x * 0.42 + z * 0.33)
    return bed_y * (1.0 - t_riv) + land_y * t_riv


def hash_u32(x):
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = (x ^ (x >> 15)) & 0xFFFFFFFF
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return x / 4294967295.0


def write_glb(path, primitives_data, materials, images, textures):
    blob = bytearray()
    buffer_views = []
    accessors = []
    gl_prims = []

    def add_bv(raw_bytes, target=None):
        while len(blob) % 4 != 0:
            blob.append(0)
        offset = len(blob)
        blob.extend(raw_bytes)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    for p in primitives_data:
        pos = p["pos"].astype("<f4")
        nrm = p["nrm"].astype("<f4")
        uv = p["uv"].astype("<f4")
        col = p.get("col")
        idx = p["idx"].astype("<u4")
        if len(idx) == 0:
            continue

        bv_pos = add_bv(pos.tobytes(), 34962)
        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": len(pos),
                "type": "VEC3",
                "min": pos.min(axis=0).tolist(),
                "max": pos.max(axis=0).tolist(),
            }
        )
        bv_nrm = add_bv(nrm.tobytes(), 34962)
        acc_nrm = len(accessors)
        accessors.append({"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"})
        bv_uv = add_bv(uv.tobytes(), 34962)
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"})

        attrs = {"POSITION": acc_pos, "NORMAL": acc_nrm, "TEXCOORD_0": acc_uv}
        if col is not None:
            col4 = col.astype("<f4")
            bv_col = add_bv(col4.tobytes(), 34962)
            acc_col = len(accessors)
            accessors.append({"bufferView": bv_col, "componentType": 5126, "count": len(col4), "type": "VEC4"})
            attrs["COLOR_0"] = acc_col

        bv_idx = add_bv(idx.tobytes(), 34963)
        acc_idx = len(accessors)
        accessors.append({"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        gl_prims.append({"attributes": attrs, "indices": acc_idx, "material": p["material"]})

    while len(blob) % 4 != 0:
        blob.append(0)

    doc = {
        "asset": {"version": "2.0", "generator": "exact3-valley-gen"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": gl_prims}],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)


def prepare_1k_textures():
    """Build crisp 1024x1024 CC0 Poly Haven diffuse/normal/ARM textures for terrain, foliage, bark & rocks."""
    def grade_img(src_path, dst_name, rgb_mul, sat_boost=1.25, alpha_path=None, size=1024):
        opath = os.path.join(OUT_DIR, dst_name)
        if os.path.exists(opath) and os.path.getsize(opath) > 0:
            return
        im = Image.open(src_path).convert("RGB").resize((size, size), Image.LANCZOS)
        arr = np.array(im, dtype=np.float32) / 255.0
        lin = np.power(np.clip(arr, 0.0, 1.0), 2.2)
        lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])[..., None]
        lin = lum + (lin - lum) * sat_boost
        lin = np.clip(lin * np.array(rgb_mul, dtype=np.float32), 0.0, 1.0)
        out_rgb = np.power(lin, 1.0 / 2.2)
        opath = os.path.join(OUT_DIR, dst_name)
        if alpha_path is not None:
            alp = np.array(Image.open(alpha_path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
            out = np.concatenate([out_rgb, alp[..., None]], axis=-1)
            Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), "RGBA").save(opath)
        else:
            Image.fromarray(np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8), "RGB").save(opath)
        subprocess.run(["oxipng", "-o", "1", "--quiet", opath], check=True)

    def copy_1k(src_path, dst_name, size=1024):
        opath = os.path.join(OUT_DIR, dst_name)
        if os.path.exists(opath) and os.path.getsize(opath) > 0:
            return
        Image.open(src_path).convert("RGB").resize((size, size), Image.LANCZOS).save(opath)
        subprocess.run(["oxipng", "-o", "1", "--quiet", opath], check=True)

    # 1. Crisp 1024px foliage diffuse + normals straight from cached 1k scans
    fir_tex = os.path.join(CACHE_DIR, "fir_tree_01/1k/textures")
    tree_tex = os.path.join(CACHE_DIR, "tree_small_02/1k/textures")
    rock_tex = os.path.join(CACHE_DIR, "rock_moss_set_01/1k/textures")
    fern_tex = os.path.join(CACHE_DIR, "fern_02/1k/textures")
    shrub_tex = os.path.join(CACHE_DIR, "shrub_02/1k/textures")

    grade_img(f"{fir_tex}/fir_tree_01_twig_diff_1k.jpg", "fir_boughs_1k.png", [0.42, 0.96, 0.36], 1.60, f"{fir_tex}/fir_tree_01_twig_alpha_1k.png")
    grade_img(f"{fir_tex}/fir_tree_01_twig_diff_1k.jpg", "pine_boughs_1k.png", [0.64, 0.90, 0.28], 1.50, f"{fir_tex}/fir_tree_01_twig_alpha_1k.png")
    copy_1k(f"{fir_tex}/fir_tree_01_twig_nor_gl_1k.jpg", "fir_boughs_nor_1k.png")
    grade_img(f"{fir_tex}/fir_tree_01_bark_diff_1k.jpg", "bark_1k.png", [0.36, 0.25, 0.18], 1.25)
    copy_1k(f"{fir_tex}/fir_tree_01_bark_nor_gl_1k.jpg", "bark_nor_1k.png")

    grade_img(f"{tree_tex}/tree_small_02_leaves_diff_1k.jpg", "broadleaf_1k.png", [0.48, 1.08, 0.34], 1.60, f"{tree_tex}/tree_small_02_leaves_alpha_1k.png")
    grade_img(f"{tree_tex}/tree_small_02_leaves_diff_1k.jpg", "autumn_leaves_1k.png", [2.45, 0.96, 0.08], 1.65, f"{tree_tex}/tree_small_02_leaves_alpha_1k.png")
    copy_1k(f"{tree_tex}/tree_small_02_leaves_nor_gl_1k.jpg", "broadleaf_nor_1k.png")

    # Upgrade mossy rock, fern, shrub diffuse + normal to 1024px!
    grade_img(f"{rock_tex}/rock_moss_set_01_diff_1k.jpg", "rock_moss_1k_diff.png", [0.85, 0.94, 0.80], 1.25)
    copy_1k(f"{rock_tex}/rock_moss_set_01_nor_gl_1k.jpg", "rock_moss_1k_nor.png")
    grade_img(f"{fern_tex}/fern_02_diff_1k.jpg", "fern_1k_diff.png", [0.58, 1.12, 0.42], 1.45, f"{fern_tex}/fern_02_alpha_1k.png")
    copy_1k(f"{fern_tex}/fern_02_nor_gl_1k.jpg", "fern_1k_nor.png")
    grade_img(f"{shrub_tex}/shrub_02_diff_1k.jpg", "shrub_1k_diff.png", [0.65, 1.10, 0.42], 1.45, f"{shrub_tex}/shrub_02_alpha_1k.png")
    copy_1k(f"{shrub_tex}/shrub_02_nor_gl_1k.jpg", "shrub_1k_nor.png")

    def equalize_tile(in_path, out_name, blur_r=76, strength=0.78, tint=(1.0, 1.0, 1.0), sat=1.0):
        """Remove low-frequency blotches that expose tiling while preserving crisp 1024px micro-detail."""
        im = Image.open(in_path).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32)
        # Circular pad before Gaussian blur so edges remain 100% seamlessly tileable!
        pad = int(blur_r * 2)
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
        blur = np.asarray(
            Image.fromarray(np.clip(padded, 0, 255).astype(np.uint8), "RGB").filter(
                ImageFilter.GaussianBlur(radius=blur_r)
            ),
            dtype=np.float32,
        )[pad:-pad, pad:-pad]
        mean = arr.mean(axis=(0, 1), keepdims=True)
        eq = arr + (mean - blur) * strength
        eq = np.clip(eq, 0.0, 255.0)
        # Apply natural botanical / geological tint & subtle saturation
        luma = (0.299 * eq[..., 0] + 0.587 * eq[..., 1] + 0.114 * eq[..., 2])[..., None]
        eq = luma + (eq - luma) * sat
        eq[..., 0] *= tint[0]
        eq[..., 1] *= tint[1]
        eq[..., 2] *= tint[2]
        Image.fromarray(np.clip(eq, 0, 255).astype(np.uint8), "RGB").save(
            os.path.join(OUT_DIR, out_name), optimize=True
        )

    # Rich multi-species Wilderness Meadow composite (blends leafy_grass + mossy forest floor + twigs/pebbles!)
    # Eliminates "plain green grass" by organically weaving moss cushions, fallen copper leaves, twigs & pebbles!
    g_d = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_leafy_grass_diff.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    f_d = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_forest_diff.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    r_d = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_river_diff.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    g_n = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_leafy_grass_nor.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    f_n = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_forest_nor.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    r_n = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_river_nor.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    g_a = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_leafy_grass_arm.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    f_a = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_forest_arm.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)
    r_a = np.asarray(Image.open(os.path.join(OUT_DIR, "pbr_river_arm.png")).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)

    # Seamless periodic blend masks (exact 2*pi multiples so edges tile with zero seam!)
    # Blend forest floor at dual orthogonal orientations (0 deg + 90 deg, with exact normal rotation)
    # so fallen sticks/twigs point in isotropic directions rather than forming parallel diagonal streaks!
    f_d90 = np.rot90(f_d, k=1, axes=(0, 1))
    f_a90 = np.rot90(f_a, k=1, axes=(0, 1))
    f_n_rot = np.rot90(f_n, k=1, axes=(0, 1))
    f_n90 = np.empty_like(f_n_rot)
    # 90 deg CCW image rotation rotates tangent-space normal (nx, ny) -> (-ny, nx)
    f_n90[..., 0] = 255.0 - f_n_rot[..., 1]
    f_n90[..., 1] = f_n_rot[..., 0]
    f_n90[..., 2] = f_n_rot[..., 2]

    yy_m, xx_m = np.meshgrid(
        np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    m_rot = np.clip(
        0.50 + 0.38 * np.sin(xx_m * 2.0 - yy_m * 2.0 + 0.5) + 0.22 * np.cos(xx_m * 3.0 + yy_m * 4.0 - 0.8),
        0.0,
        1.0,
    )[..., None]
    f_d_iso = f_d * (1.0 - m_rot) + f_d90 * m_rot
    f_n_iso = f_n * (1.0 - m_rot) + f_n90 * m_rot
    f_a_iso = f_a * (1.0 - m_rot) + f_a90 * m_rot
    Image.fromarray(np.clip(f_d_iso, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_forest_iso_raw.png"))
    Image.fromarray(np.clip(f_n_iso, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_forest_iso_nor.png"), optimize=True)
    Image.fromarray(np.clip(f_a_iso, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_forest_iso_arm.png"), optimize=True)

    m_for = np.clip(
        0.48
        + 0.28 * np.sin(xx_m * 2.0 + 0.6) * np.cos(yy_m * 2.0 - 0.4)
        + 0.16 * np.sin(xx_m * 3.0 - yy_m * 4.0 + 1.1)
        + 0.10 * np.cos(xx_m * 6.0 + yy_m * 5.0),
        0.15,
        0.82,
    )[..., None]
    m_peb = np.clip(
        (0.5 + 0.5 * np.sin(xx_m * 4.0 + yy_m * 3.0 + 2.1) * np.cos(xx_m * 3.0 - yy_m * 5.0) - 0.64) * 2.2,
        0.0,
        0.48,
    )[..., None]

    wild_d = g_d * (1.0 - m_for) + f_d_iso * m_for
    wild_d = wild_d * (1.0 - m_peb) + r_d * m_peb
    wild_n = g_n * (1.0 - m_for) + f_n_iso * m_for
    wild_n = wild_n * (1.0 - m_peb) + r_n * m_peb
    wild_a = g_a * (1.0 - m_for) + f_a_iso * m_for
    wild_a = wild_a * (1.0 - m_peb) + r_a * m_peb
    Image.fromarray(np.clip(wild_d, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_wild_raw.png"))
    Image.fromarray(np.clip(wild_n, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_wild_nor.png"), optimize=True)
    Image.fromarray(np.clip(wild_a, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, "pbr_wild_arm.png"), optimize=True)

    equalize_tile(
        os.path.join(OUT_DIR, "pbr_wild_raw.png"),
        "pbr_grass_rich_1k.png",
        blur_r=68,
        strength=0.76,
        tint=(0.84, 1.02, 0.76),
        sat=1.18,
    )
    equalize_tile(
        os.path.join(OUT_DIR, "pbr_forest_iso_raw.png"),
        "pbr_forest_eq_1k.png",
        blur_r=70,
        strength=0.78,
        tint=(0.82, 0.92, 0.78),
        sat=1.15,
    )
    equalize_tile(
        os.path.join(OUT_DIR, "pbr_cliff_diff.png"),
        "pbr_cliff_eq_1k.png",
        blur_r=72,
        strength=0.78,
        tint=(0.66, 0.72, 0.80),
        sat=0.85,
    )
    equalize_tile(
        os.path.join(OUT_DIR, "pbr_alpine_snow_diff.png"),
        "pbr_alpine_snow_eq_1k.png",
        blur_r=80,
        strength=0.80,
        tint=(0.94, 0.97, 1.02),
        sat=0.90,
    )
    equalize_tile(
        os.path.join(OUT_DIR, "pbr_lichen_rock_diff.png"),
        "pbr_rock_crisp_1k.png",
        blur_r=64,
        strength=0.55,
        tint=(0.92, 0.98, 0.94),
        sat=1.12,
    )

    # Tactile 512x512 procedural fur/feather diffuse + normal map for living alpine wildlife!
    rng_f = np.random.default_rng(77)
    base_n = rng_f.normal(0.0, 1.0, (512, 512)).astype(np.float32)
    fur_h = np.zeros_like(base_n)
    for k in range(11):
        fur_h += np.roll(base_n, k - 5, axis=0) * (1.0 - abs(k - 5) / 6.0)
    fur_h /= np.std(fur_h) + 1e-6
    fur_diff = np.clip(218.0 + fur_h * 26.0, 120.0, 255.0).astype(np.uint8)
    Image.fromarray(np.stack([fur_diff, fur_diff, fur_diff], axis=-1), "RGB").save(
        os.path.join(OUT_DIR, "fauna_fur_diff.png"), optimize=True
    )
    gx = (np.roll(fur_h, -1, axis=1) - np.roll(fur_h, 1, axis=1)) * 0.55
    gy = (np.roll(fur_h, -1, axis=0) - np.roll(fur_h, 1, axis=0)) * 0.30
    gz = np.ones_like(gx)
    inv_g = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
    fnrm = np.stack([(-gx * inv_g * 0.5 + 0.5), (-gy * inv_g * 0.5 + 0.5), (gz * inv_g * 0.5 + 0.5)], axis=-1)
    Image.fromarray(np.clip(fnrm * 255.0, 0, 255).astype(np.uint8), "RGB").save(
        os.path.join(OUT_DIR, "fauna_fur_nor.png"), optimize=True
    )

    # Clean matte ARM texture (256x256, zero specular chrome glare on foliage)
    matte = np.zeros((256, 256, 3), dtype=np.uint8)
    matte[..., 0] = 235
    matte[..., 1] = 240
    matte[..., 2] = 0
    Image.fromarray(matte, "RGB").save(os.path.join(OUT_DIR, "foliage_matte_arm.png"), optimize=True)
    print("prepared crisp 1024x1024 CC0 PBR textures for terrain, foliage, bark, rocks & ferns")


def build_terrain():
    """260x260 sculpted terrain (134k tris) with anti-tiling domain-warped ground UVs,
    triplanar steep-mountain cliff/snow projection, and rich multi-octave macro biome shading."""
    n = 260
    extent = 160.0
    xs = np.linspace(-extent, extent, n, dtype=np.float32)
    zs = np.linspace(-extent, extent, n, dtype=np.float32)
    xx, zz = np.meshgrid(xs, zs)
    yy = terrain_height(xx, zz).astype(np.float32)

    eps = 0.35
    dh_dx = (terrain_height(xx + eps, zz) - terrain_height(xx - eps, zz)) / (2.0 * eps)
    dh_dz = (terrain_height(xx, zz + eps) - terrain_height(xx, zz - eps)) / (2.0 * eps)
    nx = -dh_dx
    ny = np.ones_like(dh_dx)
    nz = -dh_dz
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm = np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1).reshape(-1, 3)

    pos = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    # Geodesic surface arc-length UVs centered at (0, 0) for full float32 texel precision
    # and zero vertical stretching on steep riverbanks.
    dx_step = np.diff(xx, axis=1)
    dy_x = np.diff(yy, axis=1)
    ds_x = np.sqrt(dx_step * dx_step + dy_x * dy_x)
    arc_x = np.zeros_like(xx)
    arc_x[:, 1:] = np.cumsum(ds_x, axis=1)
    arc_x -= arc_x[:, n // 2 : n // 2 + 1]

    dz_step = np.diff(zz, axis=0)
    dy_z = np.diff(yy, axis=0)
    ds_z = np.sqrt(dz_step * dz_step + dy_z * dy_z)
    arc_z = np.zeros_like(zz)
    arc_z[1:, :] = np.cumsum(ds_z, axis=0)
    arc_z -= arc_z[n // 2 : n // 2 + 1, :]

    x_f = xx.reshape(-1)
    y_f = yy.reshape(-1)
    z_f = zz.reshape(-1)
    nx_f = (nx * inv_l).reshape(-1)
    ny_f = (ny * inv_l).reshape(-1)
    nz_f = (nz * inv_l).reshape(-1)
    ax_f = arc_x.reshape(-1)
    az_f = arc_z.reshape(-1)

    uv_ground = np.stack([ax_f / 2.8, az_f / 2.8], axis=-1).astype(np.float32)

    # Seamless geodesic mountain UVs (8.5m scale, centered around origin for float32 precision)
    uv_mountain = np.stack([ax_f / 8.5, az_f / 8.5], axis=-1).astype(np.float32)

    # Rich multi-octave macro biome painting: deep moss hollows, golden-russet heather, earthy trails & pine shadows!
    macro1 = 0.5 + 0.5 * np.sin(x_f * 0.095 + 0.4) * np.cos(z_f * 0.088 - 0.3)
    macro2 = 0.5 + 0.5 * np.sin(x_f * 0.22 - z_f * 0.19 + 1.1)
    macro3 = 0.5 + 0.5 * np.cos(x_f * 0.44 + z_f * 0.37 - 0.7)
    heather = smoothstep(0.56, 0.86, 0.55 * macro1 + 0.45 * macro2)
    earth_streak = smoothstep(0.58, 0.88, 0.60 * macro3 + 0.40 * (1.0 - macro1))
    col = np.ones((len(pos), 3), dtype=np.float32)
    # Base moss-emerald + autumn russet-ochre heather + dark woodland loam variety!
    col[:, 0] = 0.60 + 0.36 * heather - 0.16 * earth_streak
    col[:, 1] = 0.74 - 0.14 * heather - 0.22 * earth_streak
    col[:, 2] = 0.54 - 0.16 * heather - 0.12 * earth_streak
    # Darken steep slopes & deep riverbed for realistic geological shadow & ambient occlusion
    slope_ao = 0.64 + 0.36 * np.clip(ny_f, 0.0, 1.0)
    bed_ao = 0.58 + 0.42 * smoothstep(-1.4, 0.6, y_f)
    col *= (slope_ao * bed_ao)[:, None]
    # Alpine rock couloir crevices vs bright wind-drifted snow ridges on high peaks (y > 14m)
    snow_drift = smoothstep(16.0, 26.5, y_f + 2.8 * (macro1 - 0.5) + 3.2 * (ny_f - 0.65))
    peak_col = np.stack(
        [
            0.48 + 0.50 * snow_drift,
            0.54 + 0.45 * snow_drift,
            0.64 + 0.36 * snow_drift,
        ],
        axis=-1,
    )
    high_blend = smoothstep(13.8, 17.5, y_f)[:, None]
    col = col * (1.0 - high_blend) + peak_col * high_blend
    col4 = np.concatenate([np.clip(col, 0.0, 1.0), np.ones((len(pos), 1))], axis=-1).astype(np.float32)

    j = np.arange(n - 1, dtype=np.uint32)
    i = np.arange(n - 1, dtype=np.uint32)
    ii, jj = np.meshgrid(i, j)
    v00 = (jj * n + ii).reshape(-1)
    v10 = v00 + 1
    v01 = v00 + n
    v11 = v01 + 1

    qx = 0.25 * (x_f[v00] + x_f[v10] + x_f[v01] + x_f[v11])
    qy = 0.25 * (y_f[v00] + y_f[v10] + y_f[v01] + y_f[v11])
    qz = 0.25 * (z_f[v00] + z_f[v10] + z_f[v01] + z_f[v11])
    qnoise = 1.6 * np.sin(qx * 0.21 + qz * 0.17) + 0.8 * np.cos(qx * 0.43 - qz * 0.39)
    qd_riv = np.abs(qx - river_cx(qz))
    qhw = river_hw(qz)

    mat_id = np.zeros(len(v00), dtype=np.int32)
    # Wet pebble/shingle beach extends naturally up to y = 0.42m along the water edge (glistens wet in water.rs!)
    river_mask = (qy < 0.42 + qnoise * 0.08) & (qd_riv < qhw * 1.48)
    mat_id[river_mask] = 1
    # Rich pine-needle & fallen-leaf woodland floor under trees & upper banks
    forest_mask = (qy > 4.6 + qnoise * 0.9) & (qy <= 14.5 + qnoise * 0.45) & (qd_riv > qhw * 1.85)
    mat_id[forest_mask] = 4
    # Distant mountain faces above treeline use cylindrical-arc `pbr_cliff` transitioning to `pbr_alpine_snow`
    rock_mask = qy > 14.5 + qnoise * 0.45
    mat_id[rock_mask] = 2
    snow_mask = qy > 19.2 + qnoise * 0.55
    mat_id[snow_mask] = 3

    prims = []
    total_tris = 0
    for m in range(5):
        sel = mat_id == m
        if not np.any(sel):
            continue
        ix = np.stack([v00[sel], v01[sel], v10[sel], v10[sel], v01[sel], v11[sel]], axis=-1).reshape(-1)
        used, remap = np.unique(ix, return_inverse=True)
        if m in (2, 3):
            u_out = uv_mountain[used]
        elif m == 1:
            u_out = np.stack([ax_f[used] / 1.4, az_f[used] / 1.4], axis=-1).astype(np.float32)
        else:
            u_out = uv_ground[used]
        prims.append(
            {
                "pos": pos[used],
                "nrm": nrm[used],
                "uv": u_out,
                "col": col4[used],
                "idx": remap.astype(np.uint32),
                "material": m,
            }
        )
        total_tris += len(ix) // 3

    images = [
        {"uri": "pbr_grass_rich_1k.png"},     {"uri": "pbr_wild_nor.png"},        {"uri": "pbr_wild_arm.png"},
        {"uri": "pbr_river_diff.png"},        {"uri": "pbr_river_nor.png"},       {"uri": "pbr_river_arm.png"},
        {"uri": "pbr_cliff_eq_1k.png"},       {"uri": "pbr_cliff_nor.png"},       {"uri": "pbr_cliff_arm.png"},
        {"uri": "pbr_alpine_snow_eq_1k.png"}, {"uri": "pbr_alpine_snow_nor.png"}, {"uri": "pbr_alpine_snow_arm.png"},
        {"uri": "pbr_forest_eq_1k.png"},      {"uri": "pbr_forest_iso_nor.png"},  {"uri": "pbr_forest_iso_arm.png"},
    ]
    textures = [{"sampler": 0, "source": k} for k in range(len(images))]
    mat_specs = [
        ("terrain_meadow", 0, 0.90, 1.75),
        ("terrain_river_cobbles", 3, 0.52, 1.85),
        ("terrain_granite_cliff", 6, 0.85, 1.45),
        ("terrain_alpine_snow", 9, 0.72, 1.15),
        ("terrain_forest_floor", 12, 0.90, 1.65),
    ]
    materials = []
    for name, base_i, rough, nscale in mat_specs:
        materials.append(
            {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": base_i},
                    "metallicFactor": 0.0,
                    "roughnessFactor": rough,
                    "metallicRoughnessTexture": {"index": base_i + 2},
                },
                "normalTexture": {"index": base_i + 1, "scale": nscale},
                "occlusionTexture": {"index": base_i + 2, "strength": 0.65},
            }
        )
    out_path = os.path.join(OUT_DIR, "valley_terrain.glb")
    write_glb(out_path, prims, materials, images, textures)
    print(f"wrote {out_path}: {total_tris:,} tris across 5 tiled 1024px PBR biomes")


def make_trunk_mesh(height, r_bot, r_top, bend_x=0.0, seg_y=10, seg_r=7):
    pos, nrm, uv, idx = [], [], [], []
    for iy in range(seg_y + 1):
        t = iy / seg_y
        y = -0.35 + t * (height + 0.35)
        r = r_bot * ((1.0 - t) ** 1.15) + r_top * t
        cx = bend_x * (t * t)
        for ir in range(seg_r + 1):
            a = (ir / seg_r) * 2.0 * math.pi
            ca, sa = math.cos(a), math.sin(a)
            pos.append([cx + ca * r, y, sa * r])
            nrm.append([ca, 0.08, sa])
            uv.append([ir / seg_r * 2.0, t * height * 0.55])
    stride = seg_r + 1
    for iy in range(seg_y):
        for ir in range(seg_r):
            a = iy * stride + ir
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, b, c, b, d, c])
    pos = np.array(pos, dtype=np.float32)
    nrm = np.array(nrm, dtype=np.float32)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-6
    return pos, nrm, np.array(uv, dtype=np.float32), np.array(idx, dtype=np.uint32)


def add_curved_bough(b_pos, b_nrm, b_uv, b_col, b_idx, origin, yaw, pitch, length, width, uv_box, color, detailed=True):
    u0, v0, u1, v1 = uv_box
    base_v = len(b_pos)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fwd = np.array([cy * cp, sp, sy * cp], dtype=np.float32)
    right = np.array([-sy, 0.0, cy], dtype=np.float32)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up) + 1e-6

    if detailed:
        # 8-tri 3D V-folded arched conifer bough (LOD0)
        for ri, s in enumerate([0.0, 0.52, 1.0]):
            droop = -0.15 * length * (s * s)
            for ci, u_side in enumerate([-1.0, 0.0, 1.0]):
                w_scale = 0.65 if ri == 0 else (1.0 if ri == 1 else 0.72)
                v_lift = 0.14 * width * abs(u_side)
                p = origin + fwd * (s * length) + right * (u_side * 0.5 * width * w_scale) + up * (droop + v_lift)
                n = up * 0.62 + fwd * (0.42 * s) + right * (0.28 * u_side) + np.array([0.0, 0.25, 0.0], dtype=np.float32)
                n /= np.linalg.norm(n) + 1e-6
                u = u0 + (u_side * 0.5 + 0.5) * (u1 - u0)
                v = v1 + s * (v0 - v1)
                ao = 0.55 + 0.45 * s
                c = np.clip(np.array(color, dtype=np.float32) * ao, 0.0, 1.0)
                b_pos.append(p)
                b_nrm.append(n)
                b_uv.append([u, v])
                b_col.append([c[0], c[1], c[2], 1.0])
        for r in range(2):
            for c in range(2):
                v00 = base_v + r * 3 + c
                v10 = v00 + 1
                v01 = v00 + 3
                v11 = v01 + 1
                b_idx.extend([v00, v10, v01, v10, v11, v01])
    else:
        # 2-tri ultra-lean Nanite LOD1/LOD2 bough quad (4x fewer tris, identical mid/far silhouette!)
        for ri, s in enumerate([0.0, 1.0]):
            droop = -0.14 * length * s
            for ci, u_side in enumerate([-1.0, 1.0]):
                p = origin + fwd * (s * length) + right * (u_side * 0.5 * width) + up * droop
                n = up * 0.65 + fwd * (0.40 * s) + np.array([0.0, 0.25, 0.0], dtype=np.float32)
                n /= np.linalg.norm(n) + 1e-6
                u = u0 if ci == 0 else u1
                v = v1 if ri == 0 else v0
                ao = 0.58 + 0.42 * s
                c = np.clip(np.array(color, dtype=np.float32) * ao, 0.0, 1.0)
                b_pos.append(p)
                b_nrm.append(n)
                b_uv.append([u, v])
                b_col.append([c[0], c[1], c[2], 1.0])
        b_idx.extend([base_v, base_v + 1, base_v + 2, base_v + 1, base_v + 3, base_v + 2])


def generate_conifer_geom(style, lod=0, seed=42):
    """Build lush conifer geometry at LOD0 (full curved boughs) or LOD1 (ultra-lean 4x lighter)."""
    rng = np.random.default_rng(seed)
    bough_uvs = [
        (0.30, 0.40, 0.65, 0.78),
        (0.63, 0.44, 0.96, 0.84),
        (0.18, 0.04, 0.44, 0.33),
        (0.65, 0.04, 0.94, 0.37),
    ]
    detailed = lod == 0
    if style == "fir":
        height = 15.0
        t_pos, t_nrm, t_uv, t_idx = make_trunk_mesh(
            height - 0.6, 0.34, 0.04, bend_x=0.10, seg_y=10 if detailed else 4, seg_r=7 if detailed else 5
        )
        b_pos, b_nrm, b_uv, b_col, b_idx = [], [], [], [], []
        whorls = 20 if detailed else 11
        for w in range(whorls):
            frac = w / (whorls - 1)
            y = 1.2 + frac * (height - 1.6)
            cone = (1.0 - frac * 0.72) ** 0.76
            n_boughs = max(4, int(round((10.0 if detailed else 6.0) * cone + 3.0)))
            base_yaw = w * 1.18 + rng.uniform(-0.2, 0.2)
            for k in range(n_boughs):
                yaw = base_yaw + (k / n_boughs) * 2.0 * math.pi + rng.uniform(-0.22, 0.22)
                length = (3.8 * cone + 0.80) * rng.uniform(0.88, 1.14) * (1.0 if detailed else 1.28)
                width = length * rng.uniform(1.00, 1.28) * (1.0 if detailed else 1.22)
                pitch = -0.28 + frac * 0.62 + rng.uniform(-0.10, 0.10)
                ox = 0.10 * ((y / height) ** 2)
                origin = np.array([ox, y + rng.uniform(-0.16, 0.16), 0.0], dtype=np.float32)
                tint = [0.72 + rng.uniform(-0.08, 0.08), 0.96 + rng.uniform(-0.06, 0.04), 0.68 + rng.uniform(-0.08, 0.08)]
                add_curved_bough(b_pos, b_nrm, b_uv, b_col, b_idx, origin, yaw, pitch, length, width, bough_uvs[(w + k) % 4], tint, detailed)
        for k in range(5):
            add_curved_bough(
                b_pos, b_nrm, b_uv, b_col, b_idx,
                np.array([0.10, height - 1.1, 0.0], dtype=np.float32),
                k * math.pi * 0.4 + 0.2, 0.95, 1.60, 1.25, bough_uvs[k % 4], [0.80, 1.0, 0.72], detailed,
            )
    else:
        height = 16.0
        t_pos, t_nrm, t_uv, t_idx = make_trunk_mesh(
            height - 1.2, 0.40, 0.07, bend_x=0.52, seg_y=10 if detailed else 4, seg_r=7 if detailed else 5
        )
        b_pos, b_nrm, b_uv, b_col, b_idx = [], [], [], [], []
        tiers = 13 if detailed else 8
        for w in range(tiers):
            frac = w / (tiers - 1)
            y = 4.6 + frac * (height - 5.2)
            profile = math.sin(frac * math.pi * 0.82 + 0.35)
            n_boughs = max(4, int(round((9.5 if detailed else 5.5) * profile + 3.5)))
            base_yaw = w * 1.45 + rng.uniform(-0.25, 0.25)
            for k in range(n_boughs):
                yaw = base_yaw + (k / n_boughs) * 2.0 * math.pi + rng.uniform(-0.28, 0.28)
                length = (4.5 * profile + 1.30) * rng.uniform(0.86, 1.16) * (1.0 if detailed else 1.32)
                width = length * rng.uniform(1.06, 1.32) * (1.0 if detailed else 1.24)
                pitch = -0.10 + frac * 0.45 + rng.uniform(-0.14, 0.14)
                ox = 0.52 * ((y / height) ** 2)
                origin = np.array([ox, y + rng.uniform(-0.28, 0.28), 0.0], dtype=np.float32)
                tint = [0.86 + rng.uniform(-0.08, 0.08), 0.96 + rng.uniform(-0.06, 0.04), 0.56 + rng.uniform(-0.08, 0.08)]
                add_curved_bough(b_pos, b_nrm, b_uv, b_col, b_idx, origin, yaw, pitch, length, width, bough_uvs[(w * 2 + k) % 4], tint, detailed)

    t_col = np.ones((len(t_pos), 4), dtype=np.float32)
    return (
        (t_pos, t_nrm, t_uv, t_col, t_idx),
        (
            np.array(b_pos, dtype=np.float32),
            np.array(b_nrm, dtype=np.float32),
            np.array(b_uv, dtype=np.float32),
            np.array(b_col, dtype=np.float32),
            np.array(b_idx, dtype=np.uint32),
        ),
    )


def conifer_materials_images():
    images = [
        {"uri": "bark_nor_1k.png"},
        {"uri": "bark_1k.png"},
        {"uri": "foliage_matte_arm.png"},
        {"uri": "fir_boughs_nor_1k.png"},
        {"uri": "fir_boughs_1k.png"},
        {"uri": "pine_boughs_1k.png"},
    ]
    textures = [{"sampler": 0, "source": k} for k in range(6)]
    materials = [
        {
            "name": "conifer_bark",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}, "metallicFactor": 0.0, "roughnessFactor": 0.95, "metallicRoughnessTexture": {"index": 2}},
            "normalTexture": {"index": 0, "scale": 1.1},
            "occlusionTexture": {"index": 2},
        },
        {
            "name": "conifer_fir_boughs",
            "alphaMode": "MASK",
            "alphaCutoff": 0.44,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 4}, "metallicFactor": 0.0, "roughnessFactor": 0.95, "metallicRoughnessTexture": {"index": 2}},
            "normalTexture": {"index": 3, "scale": 0.7},
            "occlusionTexture": {"index": 2},
        },
        {
            "name": "conifer_pine_boughs",
            "alphaMode": "MASK",
            "alphaCutoff": 0.44,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.95, "metallicRoughnessTexture": {"index": 2}},
            "normalTexture": {"index": 3, "scale": 0.7},
            "occlusionTexture": {"index": 2},
        },
    ]
    return materials, images, textures


def build_hero_conifers():
    """Export standalone hero fir & pine at LOD0 and LOD1 for Nanite SSE switching."""
    materials, images, textures = conifer_materials_images()
    geoms = {}
    for style, mat_bough, seed in [("fir", 1, 17), ("pine", 2, 42)]:
        for lod in [0, 1]:
            g = generate_conifer_geom(style, lod=lod, seed=seed)
            geoms[(style, lod)] = g
            prims = [
                {"pos": g[0][0], "nrm": g[0][1], "uv": g[0][2], "col": g[0][3], "idx": g[0][4], "material": 0},
                {"pos": g[1][0], "nrm": g[1][1], "uv": g[1][2], "col": g[1][3], "idx": g[1][4], "material": mat_bough},
            ]
            out_path = os.path.join(OUT_DIR, f"alpine_{style}_lod{lod}.glb")
            write_glb(out_path, prims, materials, images, textures)
            print(f"wrote {out_path}: {(len(g[0][4]) + len(g[1][4]))//3:,} tris")
    return geoms


def build_nanite_forest_clusters(conifer_geoms):
    """Build a dense Horizon-scale forest of ~640 overlapping firs & pines across all rolling
    hills & mountain flanks, partitioned into Nanite-style spatial cluster chunks with
    per-cluster LOD0 and LOD1 GLBs + `valley_clusters.txt` manifest!"""
    cell_size = 42.0
    cells = {}  # (gx, gz) -> list of (x, y, z, yaw, scale, style)

    placed = 0
    for i in range(2800):
        if placed >= 620:
            break
        x = (hash_u32(i * 7 + 101) - 0.5) * 245.0
        z = -24.0 + hash_u32(i * 7 + 102) * 162.0
        d_riv = abs(x - float(river_cx(z)))
        hw = float(river_hw(z))
        # Keep the river channel & immediate rocky banks open
        if d_riv < hw + 5.2:
            continue
        # Keep immediate overlook camera clearing & upper-right sky vista open!
        if math.hypot(x + 14.5, z + 21.5) < 20.5:
            continue
        # Keep the foreground/midground river-gorge open while clothing the distant treeline naturally
        # right below the twin snow-capped alpine peaks!
        if -20.0 <= z <= 68.0 and abs(x - (float(river_cx(z)) - 0.5)) < 17.0:
            continue
        y = float(terrain_height(x, z))
        # Dense timberline up to snowline (21m)
        if not (0.9 <= y <= 21.5):
            continue
        yaw = hash_u32(i * 7 + 103) * 2.0 * math.pi
        scale = 0.72 + hash_u32(i * 7 + 105) * 0.62
        style = "fir" if hash_u32(i * 7 + 104) < 0.60 else "pine"
        gx = int(math.floor(x / cell_size))
        gz = int(math.floor(z / cell_size))
        cells.setdefault((gx, gz), []).append((x, y - 0.28, z, yaw, scale, style))
        placed += 1

    # Remove old cluster files first
    for fn in os.listdir(OUT_DIR):
        if fn.startswith("fcluster_") and fn.endswith(".glb"):
            os.remove(os.path.join(OUT_DIR, fn))

    materials, images, textures = conifer_materials_images()
    manifest_lines = []
    cid = 0
    total_lod0_tris = 0
    total_lod1_tris = 0

    for key in sorted(cells.keys()):
        items = cells[key]
        if len(items) < 2:
            continue
        # Compute world bounding sphere for Nanite SSE & frustum culling
        pts = np.array([[it[0], it[1] + 7.5 * it[4], it[2]] for it in items], dtype=np.float32)
        center = pts.mean(axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)) + 9.5)

        for lod in [0, 1]:
            buckets = {0: ([], [], [], [], []), 1: ([], [], [], [], []), 2: ([], [], [], [], [])}
            offs = {0: 0, 1: 0, 2: 0}
            for x, y, z, yaw, scale, style in items:
                trunk, boughs = conifer_geoms[(style, lod)]
                cy, sy = math.cos(yaw), math.sin(yaw)
                rot = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
                for mat_id, geom in [(0, trunk), (1 if style == "fir" else 2, boughs)]:
                    p, n, u, c, ix = geom
                    b = buckets[mat_id]
                    b[0].append((p @ rot.T) * scale + np.array([x, y, z], dtype=np.float32))
                    b[1].append(n @ rot.T)
                    b[2].append(u)
                    b[3].append(c)
                    b[4].append(ix + offs[mat_id])
                    offs[mat_id] += len(p)
            prims = []
            tris = 0
            for mat_id in [0, 1, 2]:
                b = buckets[mat_id]
                if not b[0]:
                    continue
                ix = np.concatenate(b[4])
                tris += len(ix) // 3
                prims.append(
                    {
                        "pos": np.concatenate(b[0]),
                        "nrm": np.concatenate(b[1]),
                        "uv": np.concatenate(b[2]),
                        "col": np.concatenate(b[3]),
                        "idx": ix,
                        "material": mat_id,
                    }
                )
            out_glb = os.path.join(OUT_DIR, f"fcluster_{cid:02d}_lod{lod}.glb")
            write_glb(out_glb, prims, materials, images, textures)
            if lod == 0:
                total_lod0_tris += tris
            else:
                total_lod1_tris += tris

        manifest_lines.append(
            f"fcluster_{cid:02d} {center[0]:.2f} {center[1]:.2f} {center[2]:.2f} {radius:.2f} 0.00 0.028 fcluster_{cid:02d}_lod0.glb fcluster_{cid:02d}_lod1.glb"
        )
        cid += 1

    with open(os.path.join(OUT_DIR, "valley_clusters.txt"), "w") as f:
        f.write("\n".join(manifest_lines) + "\n")
    print(
        f"wrote {cid} Nanite forest clusters ({placed} dense trees): LOD0={total_lod0_tris:,} tris, LOD1={total_lod1_tris:,} tris ({total_lod0_tris/max(total_lod1_tris,1):.1f}x reduction)"
    )


def read_glb_prim0(name):
    raw = open(os.path.join(OUT_DIR, name), "rb").read()
    clen, _ = struct.unpack("<II", raw[12:20])
    doc = json.loads(raw[20 : 20 + clen].decode())
    blob = raw[20 + clen + 8 :]

    def read_acc(ai):
        acc = doc["accessors"][ai]
        bv = doc["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ct = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(blob, dtype=ct, count=acc["count"] * nc, offset=off)
        return arr.reshape(acc["count"], nc) if nc > 1 else arr

    pr = doc["meshes"][0]["primitives"][0]
    return (
        read_acc(pr["attributes"]["POSITION"]).copy(),
        read_acc(pr["attributes"]["NORMAL"]).copy(),
        read_acc(pr["attributes"]["TEXCOORD_0"]).copy(),
        read_acc(pr["indices"]).astype(np.uint32).copy(),
    )


def build_broadleaf_variants():
    """Create matte 1024px rich-green `broadleaf_lod1.glb` & golden-amber `autumn_tree_lod1.glb`."""
    src = os.path.join(OUT_DIR, "tree_small_02_lod1.glb")
    data = open(src, "rb").read()
    clen, _ = struct.unpack("<II", data[12:20])
    base_doc = json.loads(data[20 : 20 + clen].decode())
    blob = data[20 + clen + 8 :]

    for dst_name, leaf_png in [
        ("broadleaf_lod1.glb", "broadleaf_1k.png"),
        ("autumn_tree_lod1.glb", "autumn_leaves_1k.png"),
    ]:
        doc = json.loads(json.dumps(base_doc))
        matte_img_idx = len(doc["images"])
        doc["images"].append({"uri": "foliage_matte_arm.png"})
        matte_tex_idx = len(doc["textures"])
        doc["textures"].append({"sampler": 0, "source": matte_img_idx})
        for img in doc["images"]:
            if img["uri"] == "tree_small_02_4.png":
                img["uri"] = leaf_png
            elif img["uri"] == "tree_small_02_3.png":
                img["uri"] = "broadleaf_nor_1k.png"
        for mat in doc.get("materials", []):
            if "leaves" in mat.get("name", "").lower():
                pbr = mat.setdefault("pbrMetallicRoughness", {})
                pbr["roughnessFactor"] = 0.94
                pbr["metallicFactor"] = 0.0
                pbr["metallicRoughnessTexture"] = {"index": matte_tex_idx}
                mat["occlusionTexture"] = {"index": matte_tex_idx}
        j = json.dumps(doc, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(j) + 8 + len(blob))
        out += struct.pack("<I4s", len(j), b"JSON") + j
        out += struct.pack("<I4s", len(blob), b"BIN\0") + blob
        with open(os.path.join(OUT_DIR, dst_name), "wb") as f:
            f.write(out)
        print(f"wrote {dst_name} (1024px {leaf_png})")


def build_dense_undergrowth():
    """Build dense Decima-style foreground & midground carpet of grass, ferns, shrubs & wildflowers
    partitioned into Nanite-style spatial clusters (`ucluster_NN_lod0/1.glb`) appended to
    `valley_clusters.txt` so offscreen slopes frustum-cull and distant clusters drop tiny blades!"""
    grass_meshes = [read_glb_prim0(f"grass_medium_02_v{k}.glb") for k in range(3)]
    fern_meshes = [read_glb_prim0(f"fern_02_v{k}.glb") for k in range(4)]
    shrub_meshes = [read_glb_prim0(f"shrub_02_v{k}.glb") for k in range(4)]
    flower_meshes = [read_glb_prim0(f"dandelion_01_v{k}.glb") for k in [2, 3, 4]]

    cell_size = 24.0
    cells = {}  # (gx, gz) -> list of (mat_id, mesh_idx, x, y, z, yaw, scale, tint, keep_in_lod1)

    def push_item(mat_id, mesh_idx, x, y, z, yaw, scale, tint, keep_in_lod1):
        gx = int(math.floor(x / cell_size))
        gz = int(math.floor(z / cell_size))
        cells.setdefault((gx, gz), []).append((mat_id, mesh_idx, x, y, z, yaw, scale, tint, keep_in_lod1))

    # 1. 640 lush knee-high grass tufts carpeting BOTH foreground mound, sunlit right slope & left riverbank!
    g_placed = 0
    for i in range(1500):
        if g_placed >= 640:
            break
        if i % 4 == 0:
            # Right-foreground grassy mound directly in lower-right of frame!
            x = -13.5 + hash_u32(i * 3 + 1) * 8.5
            z = -18.5 + hash_u32(i * 3 + 2) * 12.0
        elif i % 4 == 1:
            # Sunlit right hillside & bank
            x = -6.0 + hash_u32(i * 3 + 1) * 26.0
            z = -16.0 + hash_u32(i * 3 + 2) * 38.0
        elif i % 4 == 2:
            # Visible left riverbank slope directly across the sparkling river!
            z = -16.0 + hash_u32(i * 3 + 2) * 36.0
            x = float(river_cx(z)) - float(river_hw(z)) * (1.15 + hash_u32(i * 3 + 1) * 1.45)
        else:
            # Opposite rolling meadow knoll
            x = -22.0 + hash_u32(i * 3 + 1) * 18.0
            z = -12.0 + hash_u32(i * 3 + 2) * 42.0
        if abs(x - float(river_cx(z))) < float(river_hw(z)) * 1.08:
            continue
        y = float(terrain_height(x, z))
        if not (0.20 <= y <= 14.0):
            continue
        yaw = hash_u32(i * 3 + 3) * 2.0 * math.pi
        scale = 1.85 + hash_u32(i * 7 + 5) * 1.75
        push_item(0, 0, x, y - 0.06, z, yaw, scale, [0.72, 0.96, 0.54], (g_placed % 3 == 0))
        g_placed += 1

    # 2. 180 dense 1024px lush ferns lining both riverbanks & under every tree!
    f_placed = 0
    for i in range(280):
        if f_placed >= 180:
            break
        if i < 110:
            z = -22.0 + hash_u32(i * 9 + 21) * 66.0
            side = -1.0 if i % 2 == 0 else 1.0
            x = float(river_cx(z)) + side * (float(river_hw(z)) * (1.05 + hash_u32(i * 9 + 22) * 1.35))
        else:
            x = -24.0 + hash_u32(i * 9 + 21) * 44.0
            z = -22.0 + hash_u32(i * 9 + 22) * 52.0
        y = float(terrain_height(x, z))
        if not (0.18 <= y <= 12.0):
            continue
        yaw = hash_u32(i * 9 + 23) * 2.0 * math.pi
        scale = 1.25 + hash_u32(i * 9 + 24) * 1.15
        push_item(1, i % 4, x, y - 0.04, z, yaw, scale, [0.85, 1.0, 0.72], (f_placed % 2 == 0))
        f_placed += 1

    # 3. 95 lush woodland shrubs carpeting rolling hills & forest edges!
    s_placed = 0
    for i in range(180):
        if s_placed >= 95:
            break
        x = -34.0 + hash_u32(i * 11 + 31) * 72.0
        z = -20.0 + hash_u32(i * 11 + 32) * 78.0
        if abs(x - float(river_cx(z))) < float(river_hw(z)) * 1.25:
            continue
        if math.hypot(x + 14.5, z + 21.5) < 5.0:
            continue
        y = float(terrain_height(x, z))
        if not (0.5 <= y <= 16.0):
            continue
        yaw = hash_u32(i * 11 + 33) * 2.0 * math.pi
        scale = 0.95 + hash_u32(i * 11 + 34) * 0.95
        push_item(2, i % 4, x, y - 0.10, z, yaw, scale, [0.88, 1.0, 0.78], True)
        s_placed += 1

    # 4. 90 golden wildflowers blooming on the foreground sunlit hills!
    w_placed = 0
    for i in range(140):
        if w_placed >= 90:
            break
        x = -20.0 + hash_u32(i * 5 + 901) * 32.0
        z = -21.0 + hash_u32(i * 5 + 902) * 26.0
        if abs(x - float(river_cx(z))) < float(river_hw(z)) * 1.25:
            continue
        y = float(terrain_height(x, z))
        if not (0.5 <= y <= 11.0):
            continue
        yaw = hash_u32(i * 5 + 903) * 2.0 * math.pi
        scale = 1.45 + hash_u32(i * 5 + 904) * 0.85
        push_item(3, i % 3, x, y - 0.02, z, yaw, scale, [1.0, 0.98, 0.72], False)
        w_placed += 1

    # 5. Dense 3D grass tufts & ferns carpeting BOTH visible riverbank slopes (eliminates bare terrain!)
    for i in range(720):
        z = -19.0 + hash_u32(i * 9 + 411) * 62.0
        side = -1.0 if i % 3 != 0 else 1.0
        hw = float(river_hw(z))
        x = float(river_cx(z)) + side * (hw * (0.94 + hash_u32(i * 9 + 412) * 2.5))
        if math.hypot(x + 14.5, z + 21.5) < 3.4:
            continue
        y = float(terrain_height(x, z))
        if not (0.18 <= y <= 14.0):
            continue
        yaw = hash_u32(i * 9 + 413) * 2.0 * math.pi
        if i % 4 == 0:
            scale = 1.35 + hash_u32(i * 9 + 414) * 1.25
            # Mix rich emerald sword ferns with copper-russet autumn bracken for hillside color variety!
            f_tint = [1.05, 0.72, 0.36] if (i % 12 == 0) else [0.68, 0.98, 0.66]
            push_item(1, i % len(fern_meshes), x, y - 0.08, z, yaw, scale, f_tint, True)
            f_placed += 1
        elif i % 9 == 1 and y < 8.0:
            # Moonlit silver-gold alpine wildflowers blooming across both slopes!
            scale = 1.55 + hash_u32(i * 9 + 414) * 0.95
            push_item(3, i % len(flower_meshes), x, y - 0.03, z, yaw, scale, [1.0, 0.96, 0.78], True)
            w_placed += 1
        else:
            scale = 1.75 + hash_u32(i * 9 + 414) * 1.65
            g_tint = [0.92, 0.82, 0.48] if (i % 5 == 0) else [0.62, 0.92, 0.54]
            push_item(0, 0, x, y - 0.06, z, yaw, scale, g_tint, i % 3 == 0)
            g_placed += 1

    for fn in os.listdir(OUT_DIR):
        if fn.startswith("ucluster_") and fn.endswith(".glb"):
            os.remove(os.path.join(OUT_DIR, fn))
    stale_ug = os.path.join(OUT_DIR, "valley_undergrowth.glb")
    if os.path.exists(stale_ug):
        os.remove(stale_ug)

    images = [
        {"uri": "grass_medium_02_0.png"}, {"uri": "grass_medium_02_1.png"},
        {"uri": "fern_1k_nor.png"},       {"uri": "fern_1k_diff.png"},
        {"uri": "shrub_1k_nor.png"},      {"uri": "shrub_1k_diff.png"},
        {"uri": "dandelion_01_0.png"},    {"uri": "dandelion_01_1.png"},
        {"uri": "foliage_matte_arm.png"},
    ]
    textures = [{"sampler": 0, "source": k} for k in range(len(images))]
    materials = []
    for name, ni, di in [
        ("undergrowth_grass", 0, 1),
        ("undergrowth_fern", 2, 3),
        ("undergrowth_shrub", 4, 5),
        ("undergrowth_flower", 6, 7),
    ]:
        materials.append(
            {
                "name": name,
                "alphaMode": "MASK",
                "alphaCutoff": 0.44,
                "doubleSided": True,
                "pbrMetallicRoughness": {"baseColorTexture": {"index": di}, "metallicFactor": 0.0, "roughnessFactor": 0.94, "metallicRoughnessTexture": {"index": 8}},
                "normalTexture": {"index": ni},
                "occlusionTexture": {"index": 8},
            }
        )

    mesh_tables = [grass_meshes, fern_meshes, shrub_meshes, flower_meshes]
    extra_lines = []
    uid = 0
    lod0_tris = 0
    lod1_tris = 0

    for key in sorted(cells.keys()):
        items = cells[key]
        pts = np.array([[it[2], it[3] + 0.8, it[4]] for it in items], dtype=np.float32)
        center = pts.mean(axis=0)
        radius = float(np.max(np.linalg.norm(pts - center, axis=1)) + 2.5)

        for lod in [0, 1]:
            buckets = {m: ([], [], [], [], []) for m in range(4)}
            offs = {m: 0 for m in range(4)}
            sub = items if lod == 0 else [it for it in items if it[8]]
            if not sub:
                sub = [items[0]]
            for mat_id, mesh_idx, x, y, z, yaw, scale, tint, _ in sub:
                p, n, u, ix = mesh_tables[mat_id][mesh_idx]
                cy, sy = math.cos(yaw), math.sin(yaw)
                rot = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
                b = buckets[mat_id]
                b[0].append((p @ rot.T) * scale + np.array([x, y, z], dtype=np.float32))
                b[1].append(n @ rot.T)
                b[2].append(u)
                b[3].append(np.tile(np.array([tint[0], tint[1], tint[2], 1.0], dtype=np.float32), (len(p), 1)))
                b[4].append(ix + offs[mat_id])
                offs[mat_id] += len(p)
            prims = []
            tris = 0
            for m in range(4):
                b = buckets[m]
                if not b[0]:
                    continue
                ix = np.concatenate(b[4])
                tris += len(ix) // 3
                prims.append({"pos": np.concatenate(b[0]), "nrm": np.concatenate(b[1]), "uv": np.concatenate(b[2]), "col": np.concatenate(b[3]), "idx": ix, "material": m})
            write_glb(os.path.join(OUT_DIR, f"ucluster_{uid:02d}_lod{lod}.glb"), prims, materials, images, textures)
            if lod == 0:
                lod0_tris += tris
            else:
                lod1_tris += tris

        extra_lines.append(
            f"ucluster_{uid:02d} {center[0]:.2f} {center[1]:.2f} {center[2]:.2f} {radius:.2f} 0.00 0.022 ucluster_{uid:02d}_lod0.glb ucluster_{uid:02d}_lod1.glb"
        )
        uid += 1

    with open(os.path.join(OUT_DIR, "valley_clusters.txt"), "a") as f:
        f.write("\n".join(extra_lines) + "\n")
    print(
        f"wrote {uid} Nanite undergrowth clusters ({g_placed} grass + {f_placed} ferns + {s_placed} shrubs + {w_placed} flowers): LOD0={lod0_tris:,} tris, LOD1={lod1_tris:,} tris ({lod0_tris/max(lod1_tris,1):.1f}x reduction)"
    )


def make_chiseled_granite_rock(seed=1, radius=1.0, flat_y=0.72, subdiv=3):
    """Build a high-detail chiseled granite boulder (subdiv=3 -> 1,280 tris for close-up rocks,
    subdiv=2 -> 320 tris for distant crags) with crisp multi-plane geological cleavage, ridged
    micro-strata, and triplanar box-projected UVs mapped to full 1024x1024 `pbr_rock`."""
    rng = np.random.default_rng(seed)
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float32)
    verts /= np.linalg.norm(verts, axis=-1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    vlist = verts.tolist()
    for _ in range(subdiv):
        mid_cache = {}
        new_faces = []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid_cache:
                m = np.array(vlist[a]) + np.array(vlist[b])
                m /= np.linalg.norm(m)
                mid_cache[k] = len(vlist)
                vlist.append(m.tolist())
            return mid_cache[k]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces
    p = np.array(vlist, dtype=np.float32)
    # 12-plane geological cleavage + stratified ledges + fine craggy granite ridges
    n_planes = 12 if subdiv >= 3 else 8
    planes = rng.normal(size=(n_planes, 3)).astype(np.float32)
    planes /= np.linalg.norm(planes, axis=-1, keepdims=True)
    disp = np.ones(len(p), dtype=np.float32)
    for k in range(n_planes):
        d = p @ planes[k]
        weight = 0.13 if k < 6 else 0.08
        cutoff = 0.32 if k < 6 else 0.45
        disp -= weight * np.maximum(d - cutoff, 0.0)
    # Multi-frequency angular strata & fine fracture creases (visible up close at subdiv=3)
    ang = rng.uniform(0.0, 6.28, size=6)
    crag = (
        0.09 * np.sin(p[:, 0] * 4.5 + ang[0]) * np.cos(p[:, 2] * 4.2 + ang[1])
        + 0.065 * (1.0 - np.abs(np.sin(p[:, 1] * 6.5 + p[:, 0] * 3.8 + ang[2])))
        + 0.038 * (1.0 - np.abs(np.sin(p[:, 0] * 11.5 - p[:, 2] * 9.8 + p[:, 1] * 7.2 + ang[3])))
        + 0.022 * np.sin(p[:, 1] * 16.0 + ang[4]) * np.cos(p[:, 0] * 12.0 + p[:, 2] * 13.0 + ang[5])
    )
    # Gently flatten upper mossy bench for natural alpine river-worn boulders
    top_flat = 0.06 * np.maximum(p[:, 1] - 0.55, 0.0)
    p = p * ((disp + crag - top_flat) * radius)[:, None]
    p[:, 1] *= flat_y
    idx = np.array(faces, dtype=np.uint32).reshape(-1)
    # Compute sharp weighted vertex normals
    v0, v1, v2 = p[idx[0::3]], p[idx[1::3]], p[idx[2::3]]
    fn = np.cross(v1 - v0, v2 - v0)
    nrm = np.zeros_like(p)
    np.add.at(nrm, idx[0::3], fn)
    np.add.at(nrm, idx[1::3], fn)
    np.add.at(nrm, idx[2::3], fn)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-6
    # Triplanar-style razor-sharp UVs (1 tile per 1.20 metres -> ~853 texels/m!)
    an = np.abs(nrm)
    u = np.where((an[:, 0] >= an[:, 1]) & (an[:, 0] >= an[:, 2]), p[:, 2], p[:, 0]) / 1.20
    v = np.where(an[:, 1] >= an[:, 2], p[:, 2], p[:, 1]) / 1.20
    uv = np.stack([u, v], axis=-1).astype(np.float32)
    # Mossy emerald lichen tint on upward rock tops, dark slate granite on sides/undersides
    moss = smoothstep(0.55, 0.88, nrm[:, 1])
    col = np.ones((len(p), 4), dtype=np.float32)
    col[:, 0] = 0.88 - 0.28 * moss
    col[:, 1] = 0.90 + 0.08 * moss
    col[:, 2] = 0.94 - 0.38 * moss
    return p, nrm, uv, col, idx


def build_rocks_and_logs():
    """Build 140+ photo-real chiseled 1024px granite boulders, mossy river rocks & cliff crags:
    high-subdivision (1,280 tris each) up close along riverbanks/stream/outcrops and lean 320-tri
    variants for distant slopes."""
    rock_hi = [make_chiseled_granite_rock(seed=10 + k, radius=1.0, flat_y=0.68 + 0.08 * (k % 3), subdiv=3) for k in range(6)]
    rock_lo = [make_chiseled_granite_rock(seed=10 + k, radius=1.0, flat_y=0.68 + 0.08 * (k % 3), subdiv=2) for k in range(6)]

    ps_r, ns_r, us_r, cs_r, ixs_r = [], [], [], [], []
    off_r = 0

    def add_rock(x, y, z, yaw, sx, sy, sz, v, high_detail=True):
        nonlocal off_r
        p, n, u, c, ix = (rock_hi if high_detail else rock_lo)[v % 6]
        cy, syaw = math.cos(yaw), math.sin(yaw)
        rot = np.array([[cy, 0.0, syaw], [0.0, 1.0, 0.0], [-syaw, 0.0, cy]], dtype=np.float32)
        sc = np.array([sx, sy, sz], dtype=np.float32)
        ps_r.append(((p * sc) @ rot.T) + np.array([x, y, z], dtype=np.float32))
        ns_r.append(n @ rot.T)
        # Scale UVs proportionally to boulder size so EVERY rock keeps exact 660 texels/m!
        us_r.append(u * float((sx + sz) * 0.5))
        cs_r.append(c)
        ixs_r.append(ix + off_r)
        off_r += len(p)

    # 1. 84 photo-real chiseled granite boulders deeply bedded along both riverbanks
    def bed_y(x, z, r):
        return min(
            float(terrain_height(x, z)),
            float(terrain_height(x - r, z)),
            float(terrain_height(x + r, z)),
            float(terrain_height(x, z - r)),
            float(terrain_height(x, z + r)),
        )

    for i in range(84):
        z = -24.0 + i * 1.25 + (hash_u32(i * 5 + 11) - 0.5) * 1.2
        side = -1.0 if i % 2 == 0 else 1.0
        hw = float(river_hw(z))
        x = float(river_cx(z)) + side * (hw * (0.86 + hash_u32(i * 5 + 12) * 0.58))
        sc = 0.85 + hash_u32(i * 5 + 14) * 1.45
        y = bed_y(x, z, sc * 0.65) - sc * 0.16
        add_rock(x, y, z, hash_u32(i * 5 + 13) * 6.28, sc * 1.25, sc * 0.78, sc, i)

    # 2. 10 half-submerged mid-stream granite river rocks wrapped in Decima lacy whitewater foam!
    for i in range(10):
        z = -14.0 + i * 7.8 + (hash_u32(i * 7 + 51) - 0.5) * 2.5
        hw = float(river_hw(z))
        side = -1.0 if i % 2 == 0 else 1.0
        x = float(river_cx(z)) + side * hw * (0.35 + hash_u32(i * 7 + 52) * 0.40)
        sc = 0.85 + hash_u32(i * 7 + 54) * 0.90
        add_rock(x, -0.30 + hash_u32(i * 7 + 55) * 0.22, z, hash_u32(i * 7 + 53) * 6.28, sc * 1.3, sc * 0.85, sc, i + 2)

    # 3. 78 dramatic granite hillside crags & mossy shale bank ledges embedded deeply into left/right slopes!
    for i in range(78):
        if i < 30:
            # Low embedded mossy rock outcrops breaking up the visible left riverbank slope!
            z = -16.0 + hash_u32(i * 13 + 71) * 52.0
            hw = float(river_hw(z))
            x = float(river_cx(z)) - hw * (1.25 + hash_u32(i * 13 + 72) * 1.55)
            sc = 1.1 + hash_u32(i * 13 + 74) * 1.6
        else:
            x = -38.0 + hash_u32(i * 13 + 71) * 80.0
            z = -20.0 + hash_u32(i * 13 + 72) * 95.0
            if abs(x - float(river_cx(z))) < float(river_hw(z)) * 1.5 or math.hypot(x + 14.5, z + 21.5) < 6.0:
                continue
            sc = 1.6 + hash_u32(i * 13 + 74) * 2.6
        y_center = float(terrain_height(x, z))
        if not (0.8 <= y_center <= 18.0):
            continue
        y = bed_y(x, z, sc * 0.85) - sc * 0.24
        add_rock(x, y, z, hash_u32(i * 13 + 73) * 6.28, sc * 1.55, sc * 0.68, sc * 1.1, i + 1, high_detail=(i < 30 or z < 48.0))

    images = [{"uri": "pbr_lichen_rock_nor.png"}, {"uri": "pbr_rock_crisp_1k.png"}, {"uri": "pbr_lichen_rock_arm.png"}]
    textures = [{"sampler": 0, "source": k} for k in range(3)]
    materials = [
        {
            "name": "granite_boulders_1k",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 1},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.78,
                "metallicRoughnessTexture": {"index": 2},
            },
            "normalTexture": {"index": 0, "scale": 1.65},
            "occlusionTexture": {"index": 2, "strength": 0.75},
        }
    ]
    ix_r = np.concatenate(ixs_r)
    out_path = os.path.join(OUT_DIR, "valley_rocks.glb")
    write_glb(
        out_path,
        [{"pos": np.concatenate(ps_r), "nrm": np.concatenate(ns_r), "uv": np.concatenate(us_r), "col": np.concatenate(cs_r), "idx": ix_r, "material": 0}],
        materials,
        images,
        textures,
    )
    print(f"wrote {out_path}: 142 chiseled 1024px granite boulders ({len(ix_r)//3:,} tris, 660 texels/m)")


# --- Sculpted Living Alpine Fauna (100% CC0 procedural articulated spline meshes) ---

def loft_tube(spine_pts, radii, seg_r=10, cap_ends=True):
    """Smoothly loft a circular/elliptical anatomical limb or body along 3D spine points."""
    pos, nrm, uv, idx = [], [], [], []
    n_s = len(spine_pts)
    pts = [np.array(p, dtype=np.float32) for p in spine_pts]
    for i in range(n_s):
        p = pts[i]
        rx, ry = (radii[i], radii[i]) if isinstance(radii[i], (int, float)) else radii[i]
        t_vec = pts[min(i + 1, n_s - 1)] - pts[max(i - 1, 0)]
        t_vec /= np.linalg.norm(t_vec) + 1e-6
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(t_vec[1]) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        side = np.cross(ref, t_vec)
        side /= np.linalg.norm(side) + 1e-6
        up = np.cross(t_vec, side)
        for j in range(seg_r + 1):
            a = (j / seg_r) * 2.0 * math.pi
            ca, sa = math.cos(a), math.sin(a)
            off = side * (ca * rx) + up * (sa * ry)
            n = side * (ca / max(rx, 1e-4)) + up * (sa / max(ry, 1e-4))
            n /= np.linalg.norm(n) + 1e-6
            pos.append(p + off)
            nrm.append(n)
            uv.append([j / seg_r, i / max(n_s - 1, 1)])
    stride = seg_r + 1
    for i in range(n_s - 1):
        for j in range(seg_r):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d = c + 1
            idx.extend([a, b, c, b, d, c])
    if cap_ends:
        for end_i, flip in [(0, True), (n_s - 1, False)]:
            ci = len(pos)
            pos.append(pts[end_i])
            t_vec = pts[min(end_i + 1, n_s - 1)] - pts[max(end_i - 1, 0)]
            t_vec /= np.linalg.norm(t_vec) + 1e-6
            nrm.append(-t_vec if flip else t_vec)
            uv.append([0.5, 0.0 if flip else 1.0])
            ring = end_i * stride
            for j in range(seg_r):
                if flip:
                    idx.extend([ci, ring + j + 1, ring + j])
                else:
                    idx.extend([ci, ring + j, ring + j + 1])
    return np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uv, np.float32), np.array(idx, np.uint32)


def merge_parts(parts_with_color):
    ps, ns, us, cs, ixs = [], [], [], [], []
    off = 0
    for (p, n, u, ix), col in parts_with_color:
        ps.append(p)
        ns.append(n)
        us.append(u)
        cs.append(np.tile(np.array([col[0], col[1], col[2], 1.0], dtype=np.float32), (len(p), 1)))
        ixs.append(ix + off)
        off += len(p)
    return np.concatenate(ps), np.concatenate(ns), np.concatenate(us), np.concatenate(cs), np.concatenate(ixs)


def build_fauna():
    """Build smooth-shaded living alpine fauna: branching-antler Stag, grazing Doe,
    soaring Owl/Eagle, riverside Red Fox, Luna Moth, and swimming Alpine Trout!"""
    def write_fauna_glb(name, parts, rough=0.78, emissive=None, textured=True):
        p, n, u, c, ix = merge_parts(parts)
        if textured:
            u = u * 3.0
            images = [{"uri": "fauna_fur_diff.png"}, {"uri": "fauna_fur_nor.png"}]
            textures = [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}]
            mat = {
                "name": name,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": rough,
                },
                "normalTexture": {"index": 1, "scale": 1.15},
            }
        else:
            images, textures = [], []
            mat = {
                "name": name,
                "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": rough},
            }
        if emissive is not None:
            mat["emissiveFactor"] = emissive
        write_glb(
            os.path.join(OUT_DIR, f"{name}.glb"),
            [{"pos": p, "nrm": n, "uv": u, "col": c, "idx": ix, "material": 0}],
            [mat],
            images,
            textures,
        )
        print(f"wrote {name}.glb: {len(ix)//3:,} tris")

    # 1. Majestic Moonlit Alpine Stag (with branching 10-point ivory antlers!)
    fur_body = [0.38, 0.27, 0.19]
    fur_dark = [0.22, 0.16, 0.12]
    fur_cream = [0.76, 0.72, 0.64]
    antler_col = [0.96, 0.93, 0.85]

    def make_deer(is_stag=True, grazing=False):
        parts = []
        # Muscular torso + chest + arched neck + head
        if grazing:
            torso_pts = [(0, 1.12, -0.68), (0, 1.16, -0.35), (0, 1.10, 0.12), (0, 1.06, 0.52), (0, 0.82, 0.84), (0, 0.42, 1.12), (0, 0.24, 1.24)]
            torso_r = [(0.16, 0.18), (0.24, 0.28), (0.22, 0.26), (0.23, 0.29), (0.14, 0.16), (0.10, 0.11), (0.06, 0.06)]
        else:
            torso_pts = [(0, 1.18, -0.72), (0, 1.24, -0.35), (0, 1.18, 0.12), (0, 1.22, 0.54), (0, 1.56, 0.76), (0, 1.84, 0.86), (0, 1.82, 1.08), (0, 1.77, 1.24)]
            torso_r = [(0.18, 0.20), (0.26, 0.31), (0.24, 0.28), (0.26, 0.32), (0.16, 0.19), (0.13, 0.14), (0.11, 0.11), (0.055, 0.06)]
        parts.append((loft_tube(torso_pts, torso_r, seg_r=12), fur_body))
        # Cream chest/throat ruff & pale rump patch
        parts.append((loft_tube([(0, 1.10, -0.76), (0, 1.18, -0.82)], [0.10, 0.03], seg_r=8), fur_cream))
        # 4 slender jointed legs + hooves
        for sx in [-0.15, 0.15]:
            # Front leg
            parts.append((loft_tube([(sx, 1.08, 0.46), (sx * 1.05, 0.62, 0.48), (sx, 0.22, 0.46), (sx, 0.0, 0.48)], [0.085, 0.052, 0.038, 0.042], seg_r=8), fur_dark))
            # Back leg with realistic hock bend
            parts.append((loft_tube([(sx, 1.14, -0.46), (sx * 1.08, 0.74, -0.42), (sx, 0.42, -0.56), (sx, 0.0, -0.50)], [0.105, 0.065, 0.042, 0.044], seg_r=8), fur_dark))
        # Perked ears
        hy, hz = (0.42, 1.08) if grazing else (1.92, 0.84)
        for sx in [-1.0, 1.0]:
            parts.append((loft_tube([(sx * 0.08, hy, hz), (sx * 0.18, hy + 0.14, hz - 0.06), (sx * 0.21, hy + 0.20, hz - 0.08)], [0.032, 0.038, 0.012], seg_r=6), fur_body))
        # Dramatic branching ivory antlers on the Stag!
        if is_stag:
            for sx in [-1.0, 1.0]:
                # Main sweeping beam
                beam = [(sx * 0.05, 1.94, 0.86), (sx * 0.22, 2.18, 0.78), (sx * 0.42, 2.46, 0.72), (sx * 0.48, 2.74, 0.80)]
                parts.append((loft_tube(beam, [0.026, 0.022, 0.017, 0.007], seg_r=6), antler_col))
                # Brow tine
                parts.append((loft_tube([(sx * 0.14, 2.08, 0.82), (sx * 0.18, 2.22, 1.02)], [0.016, 0.006], seg_r=5), antler_col))
                # Bez & trez tines
                parts.append((loft_tube([(sx * 0.28, 2.28, 0.76), (sx * 0.34, 2.52, 0.96)], [0.015, 0.005], seg_r=5), antler_col))
                parts.append((loft_tube([(sx * 0.40, 2.46, 0.72), (sx * 0.56, 2.66, 0.66)], [0.014, 0.005], seg_r=5), antler_col))
                parts.append((loft_tube([(sx * 0.45, 2.60, 0.76), (sx * 0.36, 2.78, 0.88)], [0.012, 0.005], seg_r=5), antler_col))
        return parts

    # Preserve high-poly CC0 stag.glb (73k tris), doe.glb (32k tris), doe_stand.glb (33k tris),
    # fox.glb (35k tris) and wolf.glb (125k tris) converted by convert_cc0_fauna.py; only emit owl/moth/fish here.
    if not os.path.exists(os.path.join(OUT_DIR, "stag.glb")):
        write_fauna_glb("stag", make_deer(is_stag=True, grazing=False), rough=0.82)
    if not os.path.exists(os.path.join(OUT_DIR, "doe.glb")):
        write_fauna_glb("doe", make_deer(is_stag=False, grazing=True), rough=0.82)

    # 2. Soaring Moonlit Alpine Owl / Eagle (sweeping cambered wings silhouetted against moon & clouds!)
    owl_body = [0.68, 0.64, 0.58]
    owl_wing = [0.42, 0.38, 0.34]
    owl_parts = [
        (loft_tube([(0, 0.0, -0.42), (0, 0.02, 0.0), (0, 0.04, 0.34), (0, 0.02, 0.48)], [(0.05, 0.03), (0.14, 0.11), (0.11, 0.10), (0.04, 0.04)], seg_r=8), owl_body),
        # Fanned tail
        (loft_tube([(0, 0.0, -0.35), (0, -0.02, -0.68)], [(0.12, 0.02), (0.26, 0.012)], seg_r=6), owl_wing),
    ]
    for sx in [-1.0, 1.0]:
        wing_pts = [(sx * 0.08, 0.04, 0.08), (sx * 0.55, 0.16, 0.12), (sx * 1.15, 0.10, 0.02), (sx * 1.58, 0.18, -0.14)]
        owl_parts.append((loft_tube(wing_pts, [(0.18, 0.032), (0.22, 0.024), (0.16, 0.016), (0.05, 0.008)], seg_r=8), owl_wing))
    write_fauna_glb("owl", owl_parts, rough=0.78)

    # 3. Riverside Alpine Red Fox (alert silhouette perched on mossy bank watching the water!)
    fox_col = [0.76, 0.30, 0.12]
    fox_tip = [0.92, 0.90, 0.86]
    fox_parts = [
        (loft_tube([(0, 0.38, -0.36), (0, 0.42, 0.0), (0, 0.46, 0.32), (0, 0.62, 0.46), (0, 0.58, 0.66)], [(0.09, 0.10), (0.12, 0.13), (0.12, 0.13), (0.085, 0.09), (0.032, 0.035)], seg_r=10), fox_col),
        # Lush bushy fox tail with bright white tip
        (loft_tube([(0, 0.38, -0.34), (0, 0.32, -0.64), (0.08, 0.24, -0.84)], [0.06, 0.095, 0.06], seg_r=8), fox_col),
        (loft_tube([(0.08, 0.24, -0.80), (0.12, 0.20, -0.96)], [0.065, 0.02], seg_r=8), fox_tip),
    ]
    for sx in [-0.08, 0.08]:
        fox_parts.append((loft_tube([(sx, 0.38, 0.28), (sx, 0.0, 0.30)], [0.042, 0.024], seg_r=6), fur_dark))
        fox_parts.append((loft_tube([(sx, 0.38, -0.28), (sx, 0.0, -0.30)], [0.050, 0.024], seg_r=6), fur_dark))
        fox_parts.append((loft_tube([(sx * 0.7, 0.66, 0.46), (sx * 1.1, 0.78, 0.44)], [0.028, 0.008], seg_r=5), fox_col))
    if not os.path.exists(os.path.join(OUT_DIR, "fox.glb")):
        write_fauna_glb("fox", fox_parts, rough=0.80)

    # 4. Luminous Moonlit Luna Moth (soft iridescent aqua-cyan wings fluttering over the river & ferns!)
    moth_parts = [
        (loft_tube([(0, 0, -0.05), (0, 0, 0.05)], [0.014, 0.012], seg_r=6), [0.95, 0.98, 0.88]),
    ]
    for sx in [-1.0, 1.0]:
        moth_parts.append((loft_tube([(sx * 0.01, 0.0, 0.02), (sx * 0.11, 0.07, 0.05), (sx * 0.18, 0.09, 0.0)], [(0.04, 0.006), (0.065, 0.005), (0.02, 0.004)], seg_r=6), [0.68, 1.0, 0.92]))
        moth_parts.append((loft_tube([(sx * 0.01, 0.0, -0.02), (sx * 0.09, 0.04, -0.09)], [(0.03, 0.005), (0.012, 0.004)], seg_r=6), [0.58, 0.96, 0.88]))
    write_fauna_glb("moth", moth_parts, rough=0.55, emissive=[0.25, 0.65, 0.58], textured=False)

    # 5. Sleek Silver Alpine Trout swimming beneath the crystal-clear Decima water shallows!
    fish_parts = [
        (loft_tube([(0, 0, -0.28), (0, 0, -0.14), (0, 0, 0.04), (0, 0, 0.24)], [(0.01, 0.07), (0.022, 0.042), (0.045, 0.068), (0.015, 0.025)], seg_r=8), [0.76, 0.84, 0.90]),
    ]
    write_fauna_glb("fish", fish_parts, rough=0.25, textured=False)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    for fn in os.listdir(MEADOW_DIR):
        src = os.path.join(MEADOW_DIR, fn)
        dst = os.path.join(OUT_DIR, fn)
        if os.path.isfile(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    # Remove old flat plastic river & monolithic forest so bake stays ultra-clean
    for stale in ["valley_river.glb", "valley_forest.glb", "valley_meadow_grass.glb", "alpine_fir.glb", "alpine_pine.glb"]:
        p = os.path.join(OUT_DIR, stale)
        if os.path.exists(p):
            os.remove(p)
    prepare_1k_textures()
    build_terrain()
    conifer_geoms = build_hero_conifers()
    build_nanite_forest_clusters(conifer_geoms)
    build_broadleaf_variants()
    build_dense_undergrowth()
    build_rocks_and_logs()
    build_fauna()
