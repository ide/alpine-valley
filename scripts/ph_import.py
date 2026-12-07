"""Download and convert Poly Haven glTF models and textures into exact3's baked
asset format: embedded-BIN .glb with relative PNG textures optimized via
`oxipng -o max`, alpha merged into base colour, ARM occlusion wired up,
optional node splitting, and meshoptimizer LOD generation."""

import argparse
import json
import os
import struct
import subprocess
import urllib.request

import meshoptimizer as meshopt
import numpy as np
from PIL import Image

USER_AGENT = "exact3-meadow-demo/0.1"

COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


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


def download_polyhaven(asset_id, cache_dir, res="1k"):
    asset_dir = os.path.join(cache_dir, asset_id, res)
    os.makedirs(asset_dir, exist_ok=True)
    meta = fetch_json(f"https://api.polyhaven.com/files/{asset_id}")
    gltf_entry = meta["gltf"][res]["gltf"]
    gltf_name = os.path.basename(gltf_entry["url"])
    gltf_path = os.path.join(asset_dir, gltf_name)
    download_file(gltf_entry["url"], gltf_path)
    for rel_path, info in gltf_entry.get("include", {}).items():
        download_file(info["url"], os.path.join(asset_dir, rel_path))

    alpha_maps = {}
    for key, val in meta.items():
        if "alpha" in key.lower() and isinstance(val, dict) and res in val:
            fmt = "png" if "png" in val[res] else next(iter(val[res]))
            url = val[res][fmt]["url"]
            dest = os.path.join(asset_dir, "textures", os.path.basename(url))
            download_file(url, dest)
            prefix = key.lower().replace("_alpha", "").replace("alpha", "").strip("_")
            alpha_maps[prefix] = dest
    return gltf_path, alpha_maps


def read_accessor(doc, blob, accessor_index):
    acc = doc["accessors"][accessor_index]
    bv = doc["bufferViews"][acc["bufferView"]]
    dtype = COMPONENT_DTYPE[acc["componentType"]]
    ncomp = TYPE_COUNTS[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride")
    item_bytes = np.dtype(dtype).itemsize * ncomp
    if stride is None or stride == item_bytes:
        arr = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=offset)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.copy()
    else:
        raw = np.frombuffer(blob, dtype=np.uint8, count=count * stride, offset=offset)
        raw = raw.reshape((count, stride))[:, :item_bytes]
        arr = np.frombuffer(raw.tobytes(), dtype=dtype).reshape((count, ncomp))
    return arr.copy()


def collapse_foliage_cards(pos, nrm, uv, idx, keep_ratio):
    """Replace subdivided leaf cards (e.g. 24-tri curved leaf meshes) with
    UV-fitted 2-triangle alpha-masked quads (12x fewer triangles while keeping
    full canopy density), then optionally thin cards for lower LODs."""
    n_verts = len(pos)
    tris = idx.reshape(-1, 3)
    # Fast vectorized/sequential union-find over triangle edges to find leaf islands.
    parent = np.arange(n_verts, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        if ra != rb:
            parent[rb] = ra
        if ra != rc:
            parent[rc] = ra
    roots = np.array([find(i) for i in range(n_verts)], dtype=np.int32)
    unique_roots, inv = np.unique(roots, return_inverse=True)
    n_islands = len(unique_roots)
    if n_islands <= 16:
        return None

    # Compute per-island UV bounds and least-squares plane P(u,v) = P_bar + du*Tu + dv*Tv.
    counts = np.bincount(inv, minlength=n_islands).astype(np.float64)
    p_sum = np.zeros((n_islands, 3), dtype=np.float64)
    n_sum = np.zeros((n_islands, 3), dtype=np.float64)
    u_sum = np.zeros((n_islands, 2), dtype=np.float64)
    np.add.at(p_sum, inv, pos)
    np.add.at(n_sum, inv, nrm)
    np.add.at(u_sum, inv, uv)
    c_safe = np.maximum(counts[:, None], 1.0)
    p_bar = p_sum / c_safe
    u_bar = u_sum / c_safe
    n_bar = n_sum / np.maximum(np.linalg.norm(n_sum, axis=1, keepdims=True), 1e-8)

    u_min = np.full((n_islands, 2), np.inf, dtype=np.float64)
    u_max = np.full((n_islands, 2), -np.inf, dtype=np.float64)
    np.minimum.at(u_min, inv, uv)
    np.maximum.at(u_max, inv, uv)

    du = uv.astype(np.float64) - u_bar[inv]
    dp = pos.astype(np.float64) - p_bar[inv]
    s_uu = np.zeros(n_islands, dtype=np.float64)
    s_uv = np.zeros(n_islands, dtype=np.float64)
    s_vv = np.zeros(n_islands, dtype=np.float64)
    s_up = np.zeros((n_islands, 3), dtype=np.float64)
    s_vp = np.zeros((n_islands, 3), dtype=np.float64)
    np.add.at(s_uu, inv, du[:, 0] * du[:, 0])
    np.add.at(s_uv, inv, du[:, 0] * du[:, 1])
    np.add.at(s_vv, inv, du[:, 1] * du[:, 1])
    np.add.at(s_up, inv, du[:, 0:1] * dp)
    np.add.at(s_vp, inv, du[:, 1:2] * dp)

    det = s_uu * s_vv - s_uv * s_uv
    valid = det > 1e-14
    det_safe = np.where(valid, det, 1.0)
    tu = ((s_vv[:, None] * s_up) - (s_uv[:, None] * s_vp)) / det_safe[:, None]
    tv = ((s_uu[:, None] * s_vp) - (s_uv[:, None] * s_up)) / det_safe[:, None]

    # Deterministic spatial thinning for lower LODs.
    valid_ids = np.nonzero(valid)[0]
    if keep_ratio < 0.999:
        order = np.argsort(((valid_ids.astype(np.uint64) * 2654435761) & 0xFFFFFFFF))
        keep_n = max(1, int(round(len(valid_ids) * keep_ratio)))
        valid_ids = valid_ids[order[:keep_n]]
        scale = min(2.2, (1.0 / max(keep_ratio, 0.03)) ** 0.38)
    else:
        scale = 1.0

    k = len(valid_ids)
    pb = p_bar[valid_ids]
    nb = n_bar[valid_ids]
    ub = u_bar[valid_ids]
    umin = u_min[valid_ids]
    umax = u_max[valid_ids]
    tu_k = tu[valid_ids] * scale
    tv_k = tv[valid_ids] * scale

    # Four corners per quad: (umin, vmin), (umax, vmin), (umax, vmax), (umin, vmax).
    corners_uv = np.stack(
        [
            np.stack([umin[:, 0], umin[:, 1]], axis=1),
            np.stack([umax[:, 0], umin[:, 1]], axis=1),
            np.stack([umax[:, 0], umax[:, 1]], axis=1),
            np.stack([umin[:, 0], umax[:, 1]], axis=1),
        ],
        axis=1,
    )  # (k, 4, 2)
    d_uv = corners_uv - ub[:, None, :]
    corners_pos = pb[:, None, :] + d_uv[:, :, 0:1] * tu_k[:, None, :] + d_uv[:, :, 1:2] * tv_k[:, None, :]
    corners_nrm = np.broadcast_to(nb[:, None, :], (k, 4, 3)).copy()

    out_pos = np.ascontiguousarray(corners_pos.reshape(-1, 3), dtype=np.float32)
    out_nrm = np.ascontiguousarray(corners_nrm.reshape(-1, 3), dtype=np.float32)
    out_uv = np.ascontiguousarray(corners_uv.reshape(-1, 2), dtype=np.float32)
    base = (np.arange(k, dtype=np.uint32) * 4)[:, None]
    quad_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)[None, :]
    out_idx = np.ascontiguousarray((base + quad_idx).ravel(), dtype=np.uint32)
    return out_pos, out_nrm, out_uv, out_idx


def simplify_primitive(pos, nrm, uv, idx, ratio, is_foliage=False):
    pos = np.ascontiguousarray(pos, dtype=np.float32)
    nrm = np.ascontiguousarray(nrm, dtype=np.float32)
    uv = np.ascontiguousarray(uv, dtype=np.float32)
    idx = np.ascontiguousarray(idx, dtype=np.uint32)

    if is_foliage and len(idx) > 60000:
        collapsed = collapse_foliage_cards(pos, nrm, uv, idx, keep_ratio=ratio)
        if collapsed is not None:
            return collapsed

    if ratio >= 0.999 or len(idx) < 30:
        return pos, nrm, uv, idx

    target_indices = max(12, int(len(idx) * ratio) // 3 * 3)
    dest = np.empty(len(idx), dtype=np.uint32)
    # Only enable SIMPLIFY_PRUNE for very aggressive low LODs so thin twigs stay intact at LOD0.
    opts = meshopt.SIMPLIFY_PRUNE if ratio < 0.05 else 0
    new_count = meshopt.simplify(
        dest,
        idx,
        pos,
        target_index_count=target_indices,
        target_error=0.06,
        options=opts,
    )
    if new_count == 0 or new_count > target_indices * 2:
        new_count = meshopt.simplify_sloppy(
            dest, idx, pos, target_index_count=target_indices, target_error=0.25
        )
    out_idx = dest[:new_count]
    used, remapped = np.unique(out_idx, return_inverse=True)
    return (
        np.ascontiguousarray(pos[used], dtype=np.float32),
        np.ascontiguousarray(nrm[used], dtype=np.float32),
        np.ascontiguousarray(uv[used], dtype=np.float32),
        np.ascontiguousarray(remapped, dtype=np.uint32),
    )


def write_glb(path, doc, blob):
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    blob = blob + b"\0" * (-len(blob) % 4)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)))
        out.write(struct.pack("<I4s", len(text), b"JSON") + text)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def build_glb_from_primitives(base_doc, primitives_data, out_path):
    """Build a minimal valid glTF 2.0 .glb with clean accessors/bufferViews."""
    buf = bytearray()
    buffer_views = []
    accessors = []
    gltf_prims = []

    def append_chunk(arr, target=None):
        pad = (-len(buf)) % 4
        if pad:
            buf.extend(b"\0" * pad)
        offset = len(buf)
        raw = arr.tobytes()
        buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    for pos, nrm, uv, idx, mat_idx in primitives_data:
        if len(idx) == 0:
            continue
        bv_pos = append_chunk(pos, 34962)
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
        bv_nrm = append_chunk(nrm, 34962)
        acc_nrm = len(accessors)
        accessors.append(
            {
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": len(nrm),
                "type": "VEC3",
            }
        )
        bv_uv = append_chunk(uv, 34962)
        acc_uv = len(accessors)
        accessors.append(
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": len(uv),
                "type": "VEC2",
            }
        )
        bv_idx = append_chunk(idx.astype(np.uint32), 34963)
        acc_idx = len(accessors)
        accessors.append(
            {
                "bufferView": bv_idx,
                "componentType": 5125,
                "count": len(idx),
                "type": "SCALAR",
            }
        )
        prim = {
            "attributes": {
                "POSITION": acc_pos,
                "NORMAL": acc_nrm,
                "TEXCOORD_0": acc_uv,
            },
            "indices": acc_idx,
        }
        if mat_idx is not None:
            prim["material"] = mat_idx
        gltf_prims.append(prim)

    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": os.path.splitext(os.path.basename(out_path))[0]}],
        "meshes": [{"name": "mesh", "primitives": gltf_prims}],
        "materials": base_doc["materials"],
        "textures": base_doc["textures"],
        "samplers": base_doc.get(
            "samplers", [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        ),
        "images": base_doc["images"],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    write_glb(out_path, doc, bytes(buf))


def process_textures_and_materials(doc, src_base, alpha_maps, out_dir, name, size):
    os.makedirs(out_dir, exist_ok=True)
    # Map image index -> alpha file if applicable.
    img_alpha = {}
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        if "metallicRoughnessTexture" in pbr and "occlusionTexture" not in mat:
            # Poly Haven ARM textures store AO in the R channel.
            mat["occlusionTexture"] = {"index": pbr["metallicRoughnessTexture"]["index"]}
        if "baseColorTexture" not in pbr:
            continue
        tex_idx = pbr["baseColorTexture"]["index"]
        img_idx = doc["textures"][tex_idx]["source"]
        img_uri = doc["images"][img_idx]["uri"].lower()
        matched_alpha = None
        for prefix, apath in alpha_maps.items():
            if prefix == "":
                matched_alpha = apath
            elif prefix in img_uri or prefix in mat.get("name", "").lower():
                matched_alpha = apath
                break
        if matched_alpha:
            img_alpha[img_idx] = matched_alpha
            # Foliage cards must use alpha cutout so they cast shadows and write depth.
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
            mat["doubleSided"] = True
        elif mat.get("alphaMode") == "BLEND":
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
            mat["doubleSided"] = True

    # Ensure samplers satisfy exact3 bake (LINEAR / LINEAR_MIPMAP_LINEAR).
    for s in doc.get("samplers", []):
        s["magFilter"] = 9729
        s["minFilter"] = 9987

    orig_total = 0
    opt_total = 0
    for i, image in enumerate(doc.get("images", [])):
        src_img = os.path.join(src_base, image["uri"])
        pic = Image.open(src_img).convert("RGB").resize((size, size), Image.LANCZOS)
        if i in img_alpha:
            alpha = Image.open(img_alpha[i]).convert("L").resize((size, size), Image.LANCZOS)
            pic.putalpha(alpha)
        uri = f"{name}_{i}.png"
        dest = os.path.join(out_dir, uri)
        pic.save(dest)
        orig_total += os.path.getsize(dest)
        subprocess.run(["oxipng", "-o", "max", "--quiet", dest], check=True)
        opt_total += os.path.getsize(dest)
        doc["images"][i] = {"uri": uri}
    return orig_total, opt_total


def make_ground_glb(asset_id, cache_dir, out_dir, size, half_extent=16.0, uv_tiles=12.0):
    gltf_path, _ = download_polyhaven(asset_id, cache_dir, res="1k")
    src_base = os.path.dirname(gltf_path)
    doc = json.load(open(gltf_path))
    orig, opt = process_textures_and_materials(doc, src_base, {}, out_dir, asset_id, size)
    pos = np.array(
        [
            [-half_extent, 0.0, -half_extent],
            [-half_extent, 0.0, half_extent],
            [half_extent, 0.0, half_extent],
            [half_extent, 0.0, -half_extent],
        ],
        dtype=np.float32,
    )
    nrm = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
    uv = np.array(
        [[0.0, 0.0], [0.0, uv_tiles], [uv_tiles, uv_tiles], [uv_tiles, 0.0]],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    out_glb = os.path.join(out_dir, f"{asset_id}.glb")
    build_glb_from_primitives(doc, [(pos, nrm, uv, idx, 0)], out_glb)
    print(f"ground {asset_id}: textures {orig} -> {opt} bytes (oxipng -o max), wrote {out_glb}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", help="Poly Haven asset ID to download and convert")
    parser.add_argument("--ground", help="Poly Haven ground texture asset ID to turn into a tiled ground .glb")
    parser.add_argument("--cache", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache"))
    parser.add_argument("--out", required=True, help="Output models directory")
    parser.add_argument("--size", type=int, default=1024, help="Texture size (256/512/1024)")
    parser.add_argument("--res", default="1k", help="Poly Haven source resolution")
    parser.add_argument("--lods", default="1.0", help="Comma-separated LOD ratios, e.g. 0.05,0.015,0.004")
    parser.add_argument("--foliage-lods", default="", help="Optional separate LOD ratios for MASK foliage primitives")
    parser.add_argument("--split-nodes", action="store_true", help="Export each node centered at origin")
    parser.add_argument("legacy", nargs="*", help="Legacy positional args: <src.gltf> <alpha.png or ''> <out_dir> <size>")
    args = parser.parse_args()

    if args.ground:
        make_ground_glb(args.ground, args.cache, args.out, args.size)
        return

    if args.download:
        gltf_path, alpha_maps = download_polyhaven(args.download, args.cache, res=args.res)
        name = args.download
    else:
        raise SystemExit("Pass --download <asset_id> or --ground <texture_id>")

    src_base = os.path.dirname(gltf_path)
    doc = json.load(open(gltf_path))
    assert len(doc["buffers"]) == 1
    blob = open(os.path.join(src_base, doc["buffers"][0]["uri"]), "rb").read()
    orig, opt = process_textures_and_materials(doc, src_base, alpha_maps, args.out, name, args.size)
    pct = 100.0 * (1.0 - opt / max(orig, 1))
    print(f"{name}: textures {orig:,} -> {opt:,} bytes (-{pct:.1f}% oxipng -o max)")

    lods = [float(x) for x in args.lods.split(",")]
    foliage_lods = [float(x) for x in args.foliage_lods.split(",")] if args.foliage_lods else lods

    def extract_mesh_prims(mesh_idx):
        out = []
        for p in doc["meshes"][mesh_idx]["primitives"]:
            pos = read_accessor(doc, blob, p["attributes"]["POSITION"]).astype(np.float32)
            nrm = read_accessor(doc, blob, p["attributes"]["NORMAL"]).astype(np.float32)
            if "TEXCOORD_0" in p["attributes"]:
                uv = read_accessor(doc, blob, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
            else:
                uv = np.zeros((len(pos), 2), dtype=np.float32)
            idx = read_accessor(doc, blob, p["indices"]).astype(np.uint32)
            mat_idx = p.get("material")
            out.append((pos, nrm, uv, idx, mat_idx))
        return out

    if args.split_nodes:
        for ni, node in enumerate(doc.get("nodes", [])):
            if "mesh" not in node:
                continue
            prims = extract_mesh_prims(node["mesh"])
            # Center X and Z around 0, keep Y resting on ground.
            all_pos = np.vstack([p[0] for p in prims])
            cx = 0.5 * (all_pos[:, 0].min() + all_pos[:, 0].max())
            cz = 0.5 * (all_pos[:, 2].min() + all_pos[:, 2].max())
            shift = np.array([cx, 0.0, cz], dtype=np.float32)
            centered = [(p - shift, n, u, ix, m) for (p, n, u, ix, m) in prims]
            for li, ratio in enumerate(lods):
                f_ratio = foliage_lods[li]
                simp = []
                total_tris = 0
                for p, n, u, ix, m in centered:
                    is_fol = m is not None and doc["materials"][m].get("alphaMode") == "MASK"
                    sp, sn, su, si = simplify_primitive(p, n, u, ix, f_ratio if is_fol else ratio, is_foliage=is_fol)
                    total_tris += len(si) // 3
                    simp.append((sp, sn, su, si, m))
                suffix = f"_v{ni}_lod{li}" if len(lods) > 1 else f"_v{ni}"
                out_glb = os.path.join(args.out, f"{name}{suffix}.glb")
                build_glb_from_primitives(doc, simp, out_glb)
                print(f"  wrote {os.path.basename(out_glb)}: {total_tris:,} tris")
    else:
        # Combine all scene nodes' meshes (applying node translations).
        combined = []
        for node in doc.get("nodes", []):
            if "mesh" not in node:
                continue
            trans = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32)
            for p, n, u, ix, m in extract_mesh_prims(node["mesh"]):
                combined.append((p + trans, n, u, ix, m))
        for li, ratio in enumerate(lods):
            f_ratio = foliage_lods[li]
            simp = []
            total_tris = 0
            for p, n, u, ix, m in combined:
                is_fol = m is not None and doc["materials"][m].get("alphaMode") == "MASK"
                sp, sn, su, si = simplify_primitive(p, n, u, ix, f_ratio if is_fol else ratio, is_foliage=is_fol)
                total_tris += len(si) // 3
                simp.append((sp, sn, su, si, m))
            suffix = f"_lod{li}" if len(lods) > 1 else ""
            out_glb = os.path.join(args.out, f"{name}{suffix}.glb")
            build_glb_from_primitives(doc, simp, out_glb)
            print(f"  wrote {os.path.basename(out_glb)}: {total_tris:,} tris")


if __name__ == "__main__":
    main()
