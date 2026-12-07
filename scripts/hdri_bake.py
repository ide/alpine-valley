"""Download a Poly Haven Radiance .hdr panorama and bake an exact3 EIBL
(.ibl) file: L2 spherical harmonics diffuse irradiance + 5-level GGX-prefiltered
square-root RGBM equirectangular atlas."""

import argparse
import json
import math
import os
import struct
import urllib.request

import numpy as np

USER_AGENT = "exact3-meadow-demo/0.1"


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)


def read_hdr(path):
    """Decode a Radiance RGBE (.hdr) file into float32 (H, W, 3) linear RGB."""
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    while True:
        nl = data.index(b"\n", pos)
        line = data[pos:nl].decode("ascii", errors="ignore").strip()
        pos = nl + 1
        if line == "":
            break
    nl = data.index(b"\n", pos)
    res_line = data[pos:nl].decode("ascii").strip().split()
    pos = nl + 1
    assert res_line[0] == "-Y" and res_line[2] == "+X", f"unsupported HDR orientation: {res_line}"
    h = int(res_line[1])
    w = int(res_line[3])
    rgbe = np.empty((h, w, 4), dtype=np.uint8)
    raw = memoryview(data)
    for y in range(h):
        if raw[pos] == 2 and raw[pos + 1] == 2 and ((raw[pos + 2] << 8) | raw[pos + 3]) == w:
            pos += 4
            for c in range(4):
                x = 0
                row = rgbe[y, :, c]
                while x < w:
                    code = raw[pos]
                    pos += 1
                    if code > 128:
                        run = code - 128
                        val = raw[pos]
                        pos += 1
                        row[x : x + run] = val
                        x += run
                    else:
                        row[x : x + code] = raw[pos : pos + code]
                        pos += code
                        x += code
        else:
            chunk = np.frombuffer(raw[pos : pos + w * 4], dtype=np.uint8).reshape((w, 4))
            rgbe[y] = chunk
            pos += w * 4

    exp = rgbe[..., 3].astype(np.int32)
    mask = exp > 0
    scale = np.zeros((h, w, 1), dtype=np.float32)
    scale[mask, 0] = np.ldexp(1.0, exp[mask] - 128 - 8).astype(np.float32)
    rgb = (rgbe[..., :3].astype(np.float32) + 0.5) * scale
    rgb[~mask] = 0.0
    return rgb


def equirect_dirs(w, h):
    """Match ibl.wgsl mapping:
    u = fract(atan2(z, x) / (2*pi) + 0.5) -> phi = (u - 0.5) * 2*pi
    v = acos(y) / pi -> theta = v * pi"""
    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    phi = (u - 0.5) * (2.0 * math.pi)
    theta = v * math.pi
    sin_t = np.sin(theta)[:, None]
    cos_t = np.cos(theta)[:, None]
    cos_p = np.cos(phi)[None, :]
    sin_p = np.sin(phi)[None, :]
    dx = sin_t * cos_p
    dy = np.broadcast_to(cos_t, (h, w))
    dz = sin_t * sin_p
    return dx, dy, dz, sin_t


def compute_sh_irradiance(rgb):
    """Project equirectangular radiance onto L2 spherical harmonics with
    Lambertian cosine convolution divided by pi (average incoming radiance)."""
    h, w, _ = rgb.shape
    dx, dy, dz, sin_t = equirect_dirs(w, h)
    d_omega = (2.0 * math.pi / w) * (math.pi / h) * sin_t  # (h, 1)
    # Basis functions matching ibl.wgsl.
    basis = [
        np.full((h, w), 0.282095, dtype=np.float64),
        0.488603 * dy,
        0.488603 * dz,
        0.488603 * dx,
        1.092548 * dx * dy,
        1.092548 * dy * dz,
        0.315392 * (3.0 * dz * dz - 1.0),
        1.092548 * dx * dz,
        0.546274 * (dx * dx - dy * dy),
    ]
    # Lambertian cosine kernel A_l / pi: band 0 = 1.0, band 1 = 2/3, band 2 = 1/4.
    band_weight = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25]
    rgb64 = rgb.astype(np.float64)
    sh = []
    for y_lm, bw in zip(basis, band_weight):
        w_map = y_lm * d_omega
        coeff = np.tensordot(w_map, rgb64, axes=([0, 1], [0, 1])) * bw
        sh.append(coeff.astype(np.float32))
    return np.stack(sh, axis=0)


def downsample_box(img, out_w, out_h):
    h, w, _ = img.shape
    fh = h // out_h
    fw = w // out_w
    return img[: out_h * fh, : out_w * fw].reshape(out_h, fh, out_w, fw, 3).mean(axis=(1, 3))


def prefilter_level(src_small, out_w, out_h, roughness):
    """Cosine-power spherical lobe convolution matching GGX roughness on equirectangular grid."""
    sh, sw, _ = src_small.shape
    sx, sy, sz, s_sint = equirect_dirs(sw, sh)
    s_vec = np.stack([sx, sy, sz], axis=-1).reshape(-1, 3).astype(np.float32)  # (N, 3)
    s_w = (s_sint * np.ones((1, sw))).reshape(-1).astype(np.float32)
    s_rgb = src_small.reshape(-1, 3).astype(np.float32)

    dx, dy, dz, _ = equirect_dirs(out_w, out_h)
    d_vec = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3).astype(np.float32)  # (M, 3)

    # Map perceptual roughness -> Phong/GGX equivalent exponent: alpha = r^2, exp = 2/alpha^2 - 2.
    alpha = max(roughness * roughness, 0.04)
    power = max(1.0, min(512.0, 2.0 / (alpha * alpha) - 2.0))

    out = np.empty((out_h * out_w, 3), dtype=np.float32)
    batch = 512
    for start in range(0, len(d_vec), batch):
        dots = np.maximum(d_vec[start : start + batch] @ s_vec.T, 0.0)
        weights = np.power(dots, power) * s_w[None, :]
        denom = np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
        out[start : start + batch] = (weights @ s_rgb) / denom
    return out.reshape(out_h, out_w, 3)


def encode_sqrt_rgbm(rgb, max_range):
    """Square-root RGBM: radiance = rgb * (m * m * max_range)."""
    scaled = np.clip(rgb / max_range, 0.0, 1.0)
    peak = np.maximum(scaled.max(axis=-1), 1e-8)
    m = np.ceil(np.sqrt(peak) * 255.0) / 255.0
    m = np.clip(m, 1.0 / 255.0, 1.0)
    m2 = m * m
    c = np.clip(scaled / m2[..., None], 0.0, 1.0)
    out = np.empty(rgb.shape[:2] + (4,), dtype=np.uint8)
    out[..., :3] = np.round(c * 255.0).astype(np.uint8)
    out[..., 3] = np.round(m * 255.0).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", required=True, help="Poly Haven HDRI asset ID")
    parser.add_argument("--cache", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "hdris"))
    parser.add_argument("--out", required=True, help="Output .ibl path")
    parser.add_argument("--res", default="1k", help="Poly Haven HDRI resolution (1k/2k)")
    parser.add_argument("--width", type=int, default=1024, help="Atlas width (multiple of 16)")
    parser.add_argument("--sky-nits", type=float, default=9000.0, help="Target mean upper-hemisphere sky cd/m^2")
    parser.add_argument("--max-range", type=float, default=65536.0, help="RGBM peak radiance cd/m^2")
    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw rotation in radians")
    args = parser.parse_args()

    meta = fetch_json(f"https://api.polyhaven.com/files/{args.download}")
    hdr_url = meta["hdri"][args.res]["hdr"]["url"]
    hdr_path = os.path.join(args.cache, f"{args.download}_{args.res}.hdr")
    download_file(hdr_url, hdr_path)

    rgb = read_hdr(hdr_path)
    h, w, _ = rgb.shape
    # Find dominant sun direction before clamping.
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    upper = lum[: h // 2]
    mean_sky = float(np.percentile(upper, 75))
    scale = args.sky_nits / max(mean_sky, 1e-4)
    rgb = rgb * scale

    # Locate brightest sun pixel in upper hemisphere.
    sy, sx = np.unravel_index(np.argmax(upper), upper.shape)
    dx, dy, dz, _ = equirect_dirs(w, h)
    sun_to = np.array([dx[sy, sx], dy[sy, sx], dz[sy, sx]], dtype=np.float64)
    # exact3 Sun direction points FROM sun toward world (-sun_to).
    sun_from = -sun_to
    print(
        f"{args.download}: {w}x{h}, scale={scale:.1f}x, sun_dir_into_world=[{sun_from[0]:.3f}, {sun_from[1]:.3f}, {sun_from[2]:.3f}]"
    )

    # Soft-clamp extreme sun-core values for IBL (direct sun handles crisp shadow + specular).
    rgb_ibl = np.minimum(rgb, args.max_range)
    sh = compute_sh_irradiance(rgb_ibl)
    print(f"  SH band 0 avg radiance (cd/m^2): {sh[0] * 0.282095}")

    w0 = args.width
    h0 = w0 // 2
    atlas_h = h0 + h0 // 2
    atlas = np.zeros((atlas_h, w0, 4), dtype=np.uint8)

    # Level 0: sharp sky dome (downsample if input larger than w0).
    lvl0 = downsample_box(rgb_ibl, w0, h0) if w != w0 or h != h0 else rgb_ibl
    atlas[0:h0, 0:w0] = encode_sqrt_rgbm(lvl0, args.max_range)

    # Prefilter source at 64x32 for fast, clean GGX convolution.
    src_small = downsample_box(rgb_ibl, 64, 32)
    rects = [
        (0, h0, w0 // 2, h0 // 2, 0.25),
        (w0 // 2, h0, w0 // 4, h0 // 4, 0.50),
        (w0 // 2 + w0 // 4, h0, w0 // 8, h0 // 8, 0.75),
        (w0 // 2 + w0 // 4 + w0 // 8, h0, w0 // 16, h0 // 16, 1.00),
    ]
    for x, y, lw, lh, rough in rects:
        pref = prefilter_level(src_small, lw, lh, rough)
        atlas[y : y + lh, x : x + lw] = encode_sqrt_rgbm(pref, args.max_range)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as out:
        out.write(b"EIBL")
        out.write(struct.pack("<IIff", w0, atlas_h, args.max_range, args.yaw))
        out.write(sh.astype("<f4").tobytes())
        out.write(atlas.tobytes())
    print(f"  wrote {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
