#!/usr/bin/env python3
"""Anatomical high-resolution SDF clay sculptor (marching cubes + analytical SDF normals +
baked cavity ambient occlusion + multi-zone realistic pelage shading + 1024px directional fur
normal map) generating lifelike Red Deer Stag, Alert Hind/Doe, and Grazing Doe GLBs."""

import json
import math
import os
import struct
import numpy as np
from PIL import Image
from skimage.measure import marching_cubes

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "valley")


def smin(a, b, k):
    """Smooth polynomial union (ZBrush clay blend) between two signed distance fields."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a, b, k):
    """Smooth subtraction/intersection for carving eye sockets, ear hollows, and flank tuck."""
    return -smin(-a, -b, k)


def sd_capsule(px, py, pz, a, b, ra, rb):
    """Tapered anatomical limb/muscle capsule from point `a` (radius ra) to `b` (radius rb)."""
    pax, pay, paz = px - a[0], py - a[1], pz - a[2]
    bax, bay, baz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    ba_dot = bax * bax + bay * bay + baz * baz + 1e-12
    h = np.clip((pax * bax + pay * bay + paz * baz) / ba_dot, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    dz = paz - baz * h
    r = ra + (rb - ra) * h
    return np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12) - r


def sd_ellipsoid(px, py, pz, c, r):
    """Anatomical muscle mass ellipsoid centered at `c` with radii `r = (rx, ry, rz)`."""
    qx = (px - c[0]) / r[0]
    qy = (py - c[1]) / r[1]
    qz = (pz - c[2]) / r[2]
    k0 = np.sqrt(qx * qx + qy * qy + qz * qz + 1e-12)
    qx2 = qx / r[0]
    qy2 = qy / r[1]
    qz2 = qz / r[2]
    k1 = np.sqrt(qx2 * qx2 + qy2 * qy2 + qz2 * qz2 + 1e-12)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def evaluate_deer_sdf(px, py, pz, mode="stag"):
    """Evaluate exact anatomical Red Deer SDF (forward = +Z, up = +Y, hooves at y = 0).
    Returns (sdf_body, sdf_antlers, sdf_eyes_hooves)."""
    is_stag = mode == "stag"
    grazing = mode == "grazing"
    # Scale factor: mature Royal Red Deer stag is bulkier with prominent winter mane; hinds are sleeker
    b_w = 1.0 if is_stag else 0.84
    b_h = 1.0 if is_stag else 0.90

    # --- 1. Sculpted Torso: refined Red Deer proportions (sleek deep chest, subtle withers, tucked flank) ---
    d = sd_ellipsoid(px, py, pz, (0.0, 1.07 * b_h, 0.30), (0.19 * b_w, 0.23 * b_h, 0.32))
    wither_h = 1.27 if is_stag else 1.19
    wither_r = 0.11 if is_stag else 0.075
    d = smin(d, sd_ellipsoid(px, py, pz, (0.0, wither_h * b_h, 0.34), (0.13 * b_w, wither_r * b_h, 0.22)), 0.14)
    d = smin(d, sd_ellipsoid(px, py, pz, (0.0, 0.94 * b_h, 0.36), (0.13 * b_w, 0.11 * b_h, 0.18)), 0.13)
    d = smin(d, sd_ellipsoid(px, py, pz, (0.0, 1.10 * b_h, -0.02), (0.20 * b_w, 0.22 * b_h, 0.36)), 0.16)
    d = smin(d, sd_ellipsoid(px, py, pz, (0.0, 1.15 * b_h, -0.34), (0.16 * b_w, 0.17 * b_h, 0.28)), 0.14)
    d = smin(d, sd_ellipsoid(px, py, pz, (0.0, 1.15 * b_h, -0.58), (0.19 * b_w, 0.20 * b_h, 0.26)), 0.14)
    flank_cut = sd_ellipsoid(px, py, pz, (0.0, 0.77 * b_h, -0.34), (0.36, 0.20, 0.25))
    d = smax(d, -flank_cut, 0.08)
    d = smin(d, sd_capsule(px, py, pz, (0.0, 1.14 * b_h, -0.78), (0.0, 0.99 * b_h, -0.85), 0.042, 0.016), 0.04)

    # --- 2. Neck, Winter Mane & Sculpted Cervine Head ---
    head_turn = 0.24 if mode == "standing" else (0.14 if is_stag else -0.10)
    ht_s, ht_c = math.sin(head_turn), math.cos(head_turn)

    def hpt(x, y, z, pivot):
        rx = x * ht_c + z * ht_s
        rz = -x * ht_s + z * ht_c
        return (pivot[0] + rx, pivot[1] + y, pivot[2] + rz)

    if grazing:
        # Graceful sweeping lowered neck reaching down to browse ferns/grass
        n0 = (0.0, 1.10 * b_h, 0.48)
        n1 = (0.02, 0.86 * b_h, 0.78)
        n2 = (0.03, 0.56 * b_h, 1.02)
        n3 = (0.04, 0.36 * b_h, 1.14)
        d = smin(d, sd_capsule(px, py, pz, n0, n1, 0.16 * b_w, 0.125 * b_w), 0.12)
        d = smin(d, sd_capsule(px, py, pz, n1, n2, 0.125 * b_w, 0.095 * b_w), 0.08)
        d = smin(d, sd_capsule(px, py, pz, n2, n3, 0.095 * b_w, 0.075 * b_w), 0.06)
        head_pivot = n3
        # Head angled downward toward the ground
        cranium = hpt(0.0, 0.02, 0.06, head_pivot)
        brow = hpt(0.0, -0.05, 0.14, head_pivot)
        muzzle = hpt(0.0, -0.18, 0.24, head_pivot)
        jaw = hpt(0.0, -0.14, 0.14, head_pivot)
        ear_l0, ear_l1 = hpt(0.055, 0.07, 0.02, head_pivot), hpt(0.14, 0.22, -0.04, head_pivot)
        ear_r0, ear_r1 = hpt(-0.055, 0.07, 0.02, head_pivot), hpt(-0.14, 0.22, -0.04, head_pivot)
        eye_l = hpt(0.056, -0.01, 0.11, head_pivot)
        eye_r = hpt(-0.056, -0.01, 0.11, head_pivot)
    else:
        # Noble arched Red Deer neck (muscular with winter mane on stag, sleek & arched on alert hind)
        n0 = (0.0, 1.15 * b_h, 0.40)
        n1 = (0.0, 1.42 * b_h, 0.56)
        n2 = (ht_s * 0.04, 1.66 * b_h, 0.68)
        d = smin(d, sd_capsule(px, py, pz, n0, n1, 0.155 * b_w, 0.125 * b_w), 0.14)
        d = smin(d, sd_capsule(px, py, pz, n1, n2, 0.125 * b_w, 0.088 * b_w), 0.10)
        if is_stag:
            d = smin(d, sd_capsule(px, py, pz, (0.0, 1.00, 0.44), (0.0, 1.44, 0.64), 0.145, 0.105), 0.11)
        head_pivot = n2
        cranium = hpt(0.0, 0.05, 0.03, head_pivot)
        brow = hpt(0.0, 0.04, 0.12, head_pivot)
        muzzle = hpt(0.0, -0.045, 0.30, head_pivot)
        jaw = hpt(0.0, -0.025, 0.14, head_pivot)
        ear_l0, ear_l1 = hpt(0.055, 0.09, -0.02, head_pivot), hpt(0.18, 0.23, -0.08, head_pivot)
        ear_r0, ear_r1 = hpt(-0.055, 0.09, -0.02, head_pivot), hpt(-0.18, 0.23, -0.08, head_pivot)
        eye_l = hpt(0.058, 0.04, 0.11, head_pivot)
        eye_r = hpt(-0.058, 0.04, 0.11, head_pivot)

    # Sculpted cervine cranium, refined tapered muzzle, defined cheek & lower jaw
    d = smin(d, sd_ellipsoid(px, py, pz, cranium, (0.072, 0.070, 0.092)), 0.048)
    d = smin(d, sd_capsule(px, py, pz, brow, muzzle, 0.052, 0.028), 0.038)
    d = smin(d, sd_capsule(px, py, pz, cranium, jaw, 0.048, 0.032), 0.042)
    for e0, e1 in [(ear_l0, ear_l1), (ear_r0, ear_r1)]:
        em = (0.5 * (e0[0] + e1[0]), 0.5 * (e0[1] + e1[1]), 0.5 * (e0[2] + e1[2]))
        ear = sd_capsule(px, py, pz, e0, e1, 0.036, 0.010)
        d = smin(d, ear, 0.018)
        d = smax(d, -sd_ellipsoid(px, py, pz, (em[0], em[1], em[2] + 0.028), (0.026, 0.056, 0.024)), 0.012)

    # Subtle eye sockets + glossy dark eyes
    d_eyes = np.minimum(
        sd_ellipsoid(px, py, pz, eye_l, (0.018, 0.016, 0.018)),
        sd_ellipsoid(px, py, pz, eye_r, (0.018, 0.016, 0.018)),
    )

    # --- 3. Sculpted Jointed Limbs (natural staggered walking/standing stance, NOT stiff parallel posts!) ---
    d_hooves = np.full_like(px, 10.0)
    # Front legs: scapula -> elbow -> forearm -> knee (carpus) -> slender cannon -> fetlock -> cloven hoof
    front_specs = [
        (0.145 * b_w, 0.06),   # left front slightly forward
        (-0.145 * b_w, -0.05), # right front slightly back
    ]
    for sx, z_off in front_specs:
        sh = (sx * 0.90, 1.16 * b_h, 0.38 + z_off * 0.2)
        el = (sx * 1.00, 0.84 * b_h, 0.34 + z_off * 0.4)
        kn = (sx * 0.96, 0.46 * b_h, 0.39 + z_off * 0.8)
        ft = (sx * 0.94, 0.14 * b_h, 0.37 + z_off)
        hf = (sx * 0.94, 0.02, 0.41 + z_off)
        # Muscular shoulder blade blending seamlessly into ribcage
        d = smin(d, sd_capsule(px, py, pz, sh, el, 0.105 * b_w, 0.068 * b_w), 0.08)
        d = smin(d, sd_capsule(px, py, pz, el, kn, 0.064 * b_w, 0.036 * b_w), 0.03)
        d = smin(d, sd_capsule(px, py, pz, kn, ft, 0.034 * b_w, 0.024 * b_w), 0.02)
        d = smin(d, sd_capsule(px, py, pz, ft, hf, 0.026 * b_w, 0.028 * b_w), 0.015)
        # Cloven hoof pad resting flat on y = 0
        h_sd = sd_ellipsoid(px, py, pz, (hf[0], 0.03, hf[2] + 0.01), (0.030, 0.032, 0.044))
        d_hooves = np.minimum(d_hooves, h_sd)

    # Hind legs: hip -> stifle (muscular thigh) -> prominent angular hock -> slender metatarsus -> fetlock -> hoof
    hind_specs = [
        (0.150 * b_w, -0.06),
        (-0.150 * b_w, 0.07),
    ]
    for sx, z_off in hind_specs:
        hp = (sx * 0.90, 1.16 * b_h, -0.56 + z_off * 0.2)
        st = (sx * 1.04, 0.86 * b_h, -0.44 + z_off * 0.4)
        hk = (sx * 0.98, 0.50 * b_h, -0.68 + z_off * 0.8)
        ft = (sx * 0.95, 0.14 * b_h, -0.62 + z_off)
        hf = (sx * 0.95, 0.02, -0.58 + z_off)
        d = smin(d, sd_capsule(px, py, pz, hp, st, 0.135 * b_w, 0.082 * b_w), 0.09)
        d = smin(d, sd_capsule(px, py, pz, st, hk, 0.078 * b_w, 0.042 * b_w), 0.035)
        d = smin(d, sd_capsule(px, py, pz, hk, ft, 0.036 * b_w, 0.025 * b_w), 0.022)
        d = smin(d, sd_capsule(px, py, pz, ft, hf, 0.026 * b_w, 0.028 * b_w), 0.015)
        h_sd = sd_ellipsoid(px, py, pz, (hf[0], 0.03, hf[2] + 0.01), (0.030, 0.032, 0.044))
        d_hooves = np.minimum(d_hooves, h_sd)

    # Flatten sole cleanly at y = 0
    d = np.maximum(d, -py)
    d_hooves = np.maximum(d_hooves, -py)

    # --- 4. Organic 12-Point Royal Red Deer Antlers (Stag only!) ---
    d_antlers = np.full_like(px, 10.0)
    if is_stag:
        for side in (-1.0, 1.0):
            # Subtle natural asymmetry so antlers look genuinely organic!
            asym = 1.0 if side > 0 else 0.96
            p0 = hpt(side * 0.048, 0.10, 0.06, head_pivot)
            p1 = hpt(side * 0.13, 0.24 * asym, 0.01, head_pivot)
            p2 = hpt(side * 0.26, 0.42 * asym, -0.06, head_pivot)
            p3 = hpt(side * 0.37, 0.62 * asym, -0.08, head_pivot)
            p4 = hpt(side * 0.40, 0.80 * asym, 0.02, head_pivot)
            # Coronet burr at antler base
            d_antlers = smin(d_antlers, sd_ellipsoid(px, py, pz, p0, (0.032, 0.024, 0.032)), 0.01)
            # Main sweeping antler beam
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p0, p1, 0.025, 0.021), 0.015)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p1, p2, 0.021, 0.018), 0.015)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p2, p3, 0.018, 0.014), 0.014)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p3, p4, 0.014, 0.005), 0.012)
            # Brow tine (curves forward & up over brow)
            bt_mid = hpt(side * 0.11, 0.20, 0.16, head_pivot)
            bt_tip = hpt(side * 0.12, 0.31, 0.24, head_pivot)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p0, bt_mid, 0.016, 0.012), 0.012)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, bt_mid, bt_tip, 0.012, 0.004), 0.010)
            # Bez tine (second forward curving tine)
            bz_tip = hpt(side * 0.24, 0.44 * asym, 0.20, head_pivot)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p1, bz_tip, 0.015, 0.004), 0.012)
            # Trez tine (mid-beam forward/upward tine)
            tz_tip = hpt(side * 0.33, 0.64 * asym, 0.16, head_pivot)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p2, tz_tip, 0.014, 0.004), 0.012)
            # Royal crown cup (3 radiating top points!)
            c1 = hpt(side * 0.50, 0.78 * asym, -0.14, head_pivot)
            c2 = hpt(side * 0.30, 0.84 * asym, -0.06, head_pivot)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p3, c1, 0.012, 0.004), 0.012)
            d_antlers = smin(d_antlers, sd_capsule(px, py, pz, p3, c2, 0.012, 0.004), 0.012)

    return d, d_antlers, np.minimum(d_eyes, d_hooves)


def sculpt_deer_glb(mode="stag", out_name="stag.glb", res=150):
    """Run marching cubes on the anatomical Red Deer SDF, compute exact analytical SDF normals,
    bake true SDF cavity ambient occlusion, paint realistic winter pelage colors, and write GLB."""
    is_stag = mode == "stag"
    grazing = mode == "grazing"
    if is_stag:
        bounds = ((-0.62, 0.62), (-0.03, 2.66), (-1.00, 1.22))
    elif grazing:
        bounds = ((-0.42, 0.42), (-0.03, 1.56), (-1.00, 1.52))
    else:
        bounds = ((-0.44, 0.44), (-0.03, 1.98), (-1.00, 1.24))

    (x0, x1), (y0, y1), (z0, z1) = bounds
    dx = (x1 - x0) / res
    nx = int(round((x1 - x0) / dx)) + 1
    ny = int(round((y1 - y0) / dx)) + 1
    nz = int(round((z1 - z0) / dx)) + 1
    xs = np.linspace(x0, x1, nx, dtype=np.float32)
    ys = np.linspace(y0, y1, ny, dtype=np.float32)
    zs = np.linspace(z0, z1, nz, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    d_body, d_ant, d_dark = evaluate_deer_sdf(gx, gy, gz, mode=mode)
    d_all = np.minimum(np.minimum(d_body, d_ant), d_dark)

    verts, faces, _, _ = marching_cubes(d_all, level=0.0, spacing=(xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]))
    verts = verts.astype(np.float32)
    verts[:, 0] += x0
    verts[:, 1] += y0
    verts[:, 2] += z0
    # Marching cubes uses (i, j, k) = (x, y, z) -> flip winding so normals face outward cleanly
    faces = faces[:, [0, 2, 1]].astype(np.uint32)

    # Exact analytical normals from SDF central differences (silky smooth organic muscles!)
    eps = 0.008
    vx, vy, vz = verts[:, 0], verts[:, 1], verts[:, 2]

    def eval_min(x, y, z):
        b, a, dk = evaluate_deer_sdf(x, y, z, mode=mode)
        return np.minimum(np.minimum(b, a), dk)

    nx_v = eval_min(vx + eps, vy, vz) - eval_min(vx - eps, vy, vz)
    ny_v = eval_min(vx, vy + eps, vz) - eval_min(vx, vy - eps, vz)
    nz_v = eval_min(vx, vy, vz + eps) - eval_min(vx, vy, vz - eps)
    nrm = np.nan_to_num(np.stack([nx_v, ny_v, nz_v], axis=-1), nan=0.0, posinf=0.0, neginf=0.0)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))

    # True baked SDF cavity ambient occlusion (samples SDF along normal at 3 distances -> museum clay depth!)
    ao = np.ones(len(verts), dtype=np.float32)
    for dist_s, wt in [(0.035, 0.35), (0.085, 0.40), (0.16, 0.25)]:
        sd_s = eval_min(vx + nrm[:, 0] * dist_s, vy + nrm[:, 1] * dist_s, vz + nrm[:, 2] * dist_s)
        ao -= wt * np.clip(1.0 - sd_s / dist_s, 0.0, 1.0)
    ao = np.clip(0.32 + 0.68 * ao, 0.30, 1.0)

    # Multi-zone realistic alpine Red Deer winter pelage coloration!
    vb, va, vdk = evaluate_deer_sdf(vx, vy, vz, mode=mode)
    is_antler = va <= np.minimum(vb, vdk) + 0.004
    is_dark_part = vdk <= np.minimum(vb, va) + 0.004

    # High-frequency organic fur mottling (dapple + winter hair sheen)
    mottle = (
        0.5
        + 0.28 * np.sin(vx * 38.0 + vy * 24.0 + vz * 31.0)
        + 0.22 * np.cos(vx * 72.0 - vz * 65.0 + vy * 48.0)
    )
    # Base coat: rich grizzled winter russet-umber (cooler silver-brown on mature stag, warm fawn-russet on hind)
    col = np.zeros((len(verts), 3), dtype=np.float32)
    if is_stag:
        col[:, 0] = 0.44 + 0.08 * mottle
        col[:, 1] = 0.31 + 0.06 * mottle
        col[:, 2] = 0.21 + 0.04 * mottle
    else:
        col[:, 0] = 0.54 + 0.08 * mottle
        col[:, 1] = 0.38 + 0.06 * mottle
        col[:, 2] = 0.25 + 0.04 * mottle

    # Dark dorsal spine stripe along back
    dorsal = np.clip((nrm[:, 1] - 0.55) / 0.40, 0.0, 1.0) * np.clip((vy - 0.90) / 0.40, 0.0, 1.0)
    col *= (1.0 - 0.35 * dorsal)[:, None]

    # Shaggy dark chocolate-charcoal winter mane on stag neck & chest
    if is_stag:
        mane = np.clip((vz - 0.32) / 0.25, 0.0, 1.0) * np.clip((1.62 - vy) / 0.35, 0.0, 1.0) * np.clip((vy - 0.78) / 0.25, 0.0, 1.0)
        col = col * (1.0 - 0.55 * mane)[:, None] + np.array([0.20, 0.14, 0.10])[None, :] * (0.55 * mane)[:, None]

    # Pale creamy buff belly & chest undercoat (facing downward!)
    belly = np.clip((-nrm[:, 1] - 0.20) / 0.55, 0.0, 1.0) * np.clip((vy - 0.65) / 0.35, 0.0, 1.0)
    col = col * (1.0 - 0.75 * belly)[:, None] + np.array([0.78, 0.72, 0.62])[None, :] * (0.75 * belly)[:, None]

    # Iconic pale cream-buff heart-shaped Red Deer rump patch!
    rump = np.clip((-vz - 0.68) / 0.16, 0.0, 1.0) * np.clip((vy - 0.85) / 0.25, 0.0, 1.0) * np.clip((0.18 - np.abs(vx)) / 0.12, 0.0, 1.0)
    col = col * (1.0 - 0.85 * rump)[:, None] + np.array([0.84, 0.78, 0.66])[None, :] * (0.85 * rump)[:, None]

    # Darker lower legs & fetlocks
    low_leg = np.clip((0.55 - vy) / 0.35, 0.0, 1.0)
    col = col * (1.0 - 0.45 * low_leg)[:, None] + np.array([0.22, 0.17, 0.14])[None, :] * (0.45 * low_leg)[:, None]

    # Dark moist muzzle tip
    if grazing:
        nose_d = np.sqrt((vx - 0.04) ** 2 + (vy - 0.18) ** 2 + (vz - 1.38) ** 2)
    else:
        nose_d = np.sqrt(vx ** 2 + (vy - (1.63 if is_stag else 1.47)) ** 2 + (vz - 1.04) ** 2)
    nose_m = np.clip((0.09 - nose_d) / 0.06, 0.0, 1.0)
    col = col * (1.0 - 0.8 * nose_m)[:, None] + np.array([0.10, 0.09, 0.09])[None, :] * (0.8 * nose_m)[:, None]

    # Pearled weathered bone antlers fading to bright ivory tips!
    if is_stag:
        tip_fade = np.clip((vy - 1.95) / 0.55, 0.0, 1.0)
        ant_c = (
            np.array([0.58, 0.49, 0.38])[None, :] * (1.0 - tip_fade)[:, None]
            + np.array([0.96, 0.93, 0.86])[None, :] * tip_fade[:, None]
        )
        col[is_antler] = ant_c[is_antler]

    # Glossy charcoal hooves & deep dark eyes
    col[is_dark_part] = np.array([0.08, 0.07, 0.07], dtype=np.float32)

    # Apply baked SDF cavity ambient occlusion!
    col = np.clip(np.nan_to_num(col * ao[:, None], nan=0.4), 0.0, 1.0).astype(np.float32)
    col4 = np.concatenate([col, np.ones((len(verts), 1), dtype=np.float32)], axis=-1).astype(np.float32)

    # Generate crisp 1024x1024 side-elevation anatomical pelage texture + directional hair normal map!
    # Exact3 reads baseColorTexture + normalTexture + metallicRoughness; splitting into 3 real PBR
    # materials (coat, antlers, eyes/hooves/nose) gives rich dark chestnut fur, glossy eyes & weathered bone!
    tex_name = f"deer_{mode}_coat_1k.png"
    tex_nor = f"deer_{mode}_nor_1k.png"
    u_min, u_max = -0.95, 1.45
    v_min, v_max = 0.0, 2.15
    ts = 1024
    # Grid in anatomical (z, y) coordinates
    tz = np.linspace(u_min, u_max, ts, dtype=np.float32)[None, :]
    ty = np.linspace(v_max, v_min, ts, dtype=np.float32)[:, None]

    rng_h = np.random.default_rng(101 if is_stag else (202 if grazing else 303))
    noise = rng_h.normal(0.0, 1.0, (ts, ts)).astype(np.float32)
    # Directional hair-coat grain (flows down & slightly back like real Red Deer winter fur!)
    hair = np.zeros_like(noise)
    for k in range(13):
        sh = k - 6
        hair += np.roll(np.roll(noise, sh, axis=0), -sh // 2, axis=1) * (1.0 - abs(sh) / 7.0)
    hair /= np.std(hair) + 1e-6
    # Coarse coat tuft mottling
    tuft = (
        0.5
        + 0.28 * np.sin(tz * 9.5 + ty * 7.2) * np.cos(tz * 6.3 - ty * 11.4)
        + 0.22 * np.sin(tz * 21.0 - ty * 18.0)
    )

    coat = np.zeros((ts, ts, 3), dtype=np.float32)
    if is_stag:
        # True physical PBR linear reflectance for deep woodland chestnut-umber winter Red Deer Stag fur
        coat[..., 0] = 0.088 + 0.026 * tuft + 0.018 * hair
        coat[..., 1] = 0.052 + 0.016 * tuft + 0.011 * hair
        coat[..., 2] = 0.030 + 0.010 * tuft + 0.007 * hair
    else:
        # True physical PBR linear reflectance for rich warm alpine chestnut-russet hind/doe fur
        coat[..., 0] = 0.142 + 0.036 * tuft + 0.022 * hair
        coat[..., 1] = 0.080 + 0.022 * tuft + 0.014 * hair
        coat[..., 2] = 0.042 + 0.012 * tuft + 0.008 * hair

    # Dark chocolate dorsal ridge along spine
    spine_h = 1.24 if is_stag else 1.10
    dorsal_t = np.clip((ty - (spine_h - 0.12)) / 0.18, 0.0, 1.0) * np.clip((0.55 - tz) / 0.35, 0.0, 1.0)
    coat *= (1.0 - 0.48 * dorsal_t)[..., None]

    # Stag shaggy dark espresso-charcoal winter throat & shoulder mane
    if is_stag:
        mane_t = np.clip((tz - 0.28) / 0.24, 0.0, 1.0) * np.clip((1.62 - ty) / 0.30, 0.0, 1.0) * np.clip((ty - 0.72) / 0.24, 0.0, 1.0)
        coat = coat * (1.0 - 0.68 * mane_t)[..., None] + np.array([0.026, 0.018, 0.013], dtype=np.float32)[None, None, :] * (0.68 * mane_t)[..., None]

    # Soft cream-buff underbelly & pale Red Deer rump patch (physical linear albedo ~0.22..0.28)
    belly_t = np.clip((0.92 - ty) / 0.22, 0.0, 1.0) * np.clip((ty - 0.68) / 0.18, 0.0, 1.0) * np.clip((0.35 - np.abs(tz + 0.10)) / 0.25, 0.0, 1.0)
    coat = coat * (1.0 - 0.65 * belly_t)[..., None] + np.array([0.24, 0.20, 0.14], dtype=np.float32)[None, None, :] * (0.65 * belly_t)[..., None]
    rump_t = np.clip((-0.66 - tz) / 0.16, 0.0, 1.0) * np.clip((ty - 0.82) / 0.22, 0.0, 1.0) * np.clip((1.22 - ty) / 0.18, 0.0, 1.0)
    coat = coat * (1.0 - 0.80 * rump_t)[..., None] + np.array([0.30, 0.25, 0.18], dtype=np.float32)[None, None, :] * (0.80 * rump_t)[..., None]

    # Darker brown-charcoal lower legs & fetlocks
    leg_t = np.clip((0.52 - ty) / 0.36, 0.0, 1.0)
    coat = coat * (1.0 - 0.58 * leg_t)[..., None] + np.array([0.032, 0.022, 0.016], dtype=np.float32)[None, None, :] * (0.58 * leg_t)[..., None]

    # Dark moist muzzle tip
    if grazing:
        mn_d = np.sqrt((tz - 1.38) ** 2 + (ty - 0.18) ** 2)
    else:
        mn_d = np.sqrt((tz - 1.02) ** 2 + (ty - (1.62 if is_stag else 1.46)) ** 2)
    mn_t = np.clip((0.09 - mn_d) / 0.06, 0.0, 1.0)
    coat = coat * (1.0 - 0.85 * mn_t)[..., None] + np.array([0.014, 0.012, 0.012], dtype=np.float32)[None, None, :] * (0.85 * mn_t)[..., None]

    # Encode linear coat albedo to sRGB PNG (glTF baseColorTexture is sRGB!)
    srgb = np.where(coat <= 0.0031308, coat * 12.92, 1.055 * np.power(np.clip(coat, 0.0, 1.0), 1.0 / 2.4) - 0.055)
    Image.fromarray(np.clip(srgb * 255.0, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, tex_name), optimize=True)

    # Matching 1024x1024 directional fur normal map
    gx = (np.roll(hair, -1, axis=1) - np.roll(hair, 1, axis=1)) * 0.55
    gy = (np.roll(hair, -1, axis=0) - np.roll(hair, 1, axis=0)) * 0.40
    gz = np.ones_like(gx)
    inv_g = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
    fnrm = np.stack([(-gx * inv_g * 0.5 + 0.5), (-gy * inv_g * 0.5 + 0.5), (gz * inv_g * 0.5 + 0.5)], axis=-1)
    Image.fromarray(np.clip(fnrm * 255.0, 0, 255).astype(np.uint8), "RGB").save(os.path.join(OUT_DIR, tex_nor), optimize=True)

    # Clean side-elevation UV projection matching the pelage texture exactly!
    u = np.clip((vz - u_min) / (u_max - u_min), 0.002, 0.998)
    v = np.clip((v_max - vy) / (v_max - v_min), 0.002, 0.998)
    uv = np.nan_to_num(np.stack([u, v], axis=-1), nan=0.5).astype(np.float32)

    # Partition triangles into 3 real PBR materials: 0 = pelage coat, 1 = weathered bone antlers, 2 = dark eyes/hooves
    f_ant = is_antler[faces].sum(axis=1) >= 2
    f_dark = (~f_ant) & (is_dark_part[faces].sum(axis=1) >= 2)
    f_coat = (~f_ant) & (~f_dark)

    buf = bytearray()
    bvs, accs = [], []

    def push(arr, target, ctype, atype, minmax=False):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        raw = np.ascontiguousarray(arr).tobytes()
        buf.extend(raw)
        bv = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        acc = {"bufferView": bv, "componentType": ctype, "count": len(arr), "type": atype}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc)
        return len(accs) - 1

    mesh_prims = []
    for mat_id, mask in [(0, f_coat), (1, f_ant), (2, f_dark)]:
        if not np.any(mask):
            continue
        sub_f = faces[mask].reshape(-1)
        used, remap = np.unique(sub_f, return_inverse=True)
        mesh_prims.append(
            {
                "attributes": {
                    "POSITION": push(verts[used].astype(np.float32), 34962, 5126, "VEC3", True),
                    "NORMAL": push(nrm[used].astype(np.float32), 34962, 5126, "VEC3"),
                    "TEXCOORD_0": push(uv[used].astype(np.float32), 34962, 5126, "VEC2"),
                },
                "indices": push(remap.astype(np.uint32), 34963, 5125, "SCALAR"),
                "material": mat_id,
            }
        )

    while len(buf) % 4:
        buf.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "exact3-sdf-sculpt"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": mesh_prims}],
        "materials": [
            {
                "name": f"red_deer_{mode}_coat",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.84,
                },
                "normalTexture": {"index": 1, "scale": 1.35},
            },
            {
                "name": "antler_bone",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.34, 0.29, 0.22, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.62,
                },
                "normalTexture": {"index": 1, "scale": 0.75},
            },
            {
                "name": "eyes_hooves_keratin",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.015, 0.012, 0.012, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.22,
                },
            },
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}],
        "images": [{"uri": tex_name}, {"uri": tex_nor}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(buf)
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(jb), b"JSON") + jb)
        f.write(struct.pack("<I4s", len(buf), b"BIN\x00") + bytes(buf))
    print(f"sculpted {out_name}: {len(faces):,} tris, {len(verts):,} verts, height={verts[:,1].max():.2f}m")
    return verts, nrm, col


def render_preview(verts, nrm, col, out_png, yaw_deg=62.0):
    a = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=np.float32)
    P = verts @ R.T
    N = nrm @ R.T
    W, H = 720, 560
    mn, mx = P.min(axis=0), P.max(axis=0)
    sc = min((W - 60) / max(mx[0] - mn[0], 1e-4), (H - 60) / max(mx[1] - mn[1], 1e-4))
    u = ((P[:, 0] - 0.5 * (mn[0] + mx[0])) * sc + W / 2).astype(np.int32)
    v = (H / 2 - (P[:, 1] - 0.5 * (mn[1] + mx[1])) * sc).astype(np.int32)
    z = P[:, 2]
    L = np.array([0.42, 0.72, 0.55], dtype=np.float32)
    L /= np.linalg.norm(L)
    rim = np.power(np.clip(1.0 - np.abs(N[:, 2]), 0.0, 1.0), 2.5) * 0.28
    lit = np.clip(0.24 + 0.85 * np.maximum(N @ L, 0.0) + rim, 0.0, 1.35)
    rgb = np.clip(col * lit[:, None] * 255.0, 0, 255).astype(np.uint8)
    img = np.full((H, W, 3), (18, 24, 38), dtype=np.uint8)
    order = np.argsort(z)
    u, v, rgb = u[order], v[order], rgb[order]
    m = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            img[v[m] + dy, u[m] + dx] = rgb[m]
    Image.fromarray(img, "RGB").save(out_png)


if __name__ == "__main__":
    v, n, c = sculpt_deer_glb("stag", "stag.glb", res=92)
    render_preview(v, n, c, "/tmp/sculpt_stag.png", yaw_deg=66.0)
    v, n, c = sculpt_deer_glb("grazing", "doe.glb", res=76)
    render_preview(v, n, c, "/tmp/sculpt_doe_grazing.png", yaw_deg=66.0)
    v, n, c = sculpt_deer_glb("standing", "doe_stand.glb", res=76)
    render_preview(v, n, c, "/tmp/sculpt_doe_stand.png", yaw_deg=66.0)
