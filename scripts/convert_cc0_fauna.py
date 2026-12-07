#!/usr/bin/env python3
"""Convert Innerscene CC0 high-poly wildlife GLBs into Exact3-compatible GLBs:
- Bakes node hierarchy transforms into vertices and rotates +X -> +Z forward, grounded at y=0
- Strips TEXCOORD_1 / unsupported extensions / non-mipmap samplers
- Resizes embedded textures > 1024x1024 down to 1024x1024 external PNGs in assets/valley/
- Applies fur normal micro-detail to untextured coat materials so wildlife holds up at 4K UHD.
"""

import io
import json
import math
import os
import struct
import numpy as np
from PIL import Image

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "valley")

COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_CNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_accessor(j, bin_data, acc_idx):
    acc = j["accessors"][acc_idx]
    bv = j["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(COMP_DTYPE[acc["componentType"]])
    ncomp = TYPE_CNT[acc["type"]]
    count = acc["count"]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", dtype.itemsize * ncomp)
    if stride == dtype.itemsize * ncomp:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * ncomp, offset=off).copy()
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr
    else:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=stride * count, offset=off).reshape(count, stride)
        arr = np.ascontiguousarray(raw[:, : dtype.itemsize * ncomp]).view(dtype)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape(count)
    if acc.get("normalized", False):
        if dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
    return arr


def node_world_mats(j):
    nodes = j.get("nodes", [])
    parents = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parents[c] = i
    cache = {}

    def mat_of(i):
        if i in cache:
            return cache[i]
        n = nodes[i]
        if "matrix" in n:
            m = np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        else:
            t = np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
            s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
            x, y, z, w = n.get("rotation", [0, 0, 0, 1])
            R = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                    [0, 0, 0, 1],
                ],
                dtype=np.float64,
            )
            T = np.eye(4)
            T[:3, 3] = t
            S = np.diag([s[0], s[1], s[2], 1.0])
            m = T @ R @ S
        res = mat_of(parents[i]) @ m if i in parents else m
        cache[i] = res
        return res

    return [mat_of(i) for i in range(len(nodes))]


def write_exact_glb(path, prims, materials, images, textures):
    buf = bytearray()
    bvs = []
    accs = []

    def push(arr, target, ctype, atype, minmax=False):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        raw = arr.tobytes()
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
    for pr in prims:
        p = np.ascontiguousarray(pr["pos"], dtype=np.float32)
        n = np.ascontiguousarray(pr["nrm"], dtype=np.float32)
        u = np.ascontiguousarray(pr["uv"], dtype=np.float32)
        ix = np.ascontiguousarray(pr["idx"], dtype=np.uint32)
        attrs = {
            "POSITION": push(p, 34962, 5126, "VEC3", True),
            "NORMAL": push(n, 34962, 5126, "VEC3"),
            "TEXCOORD_0": push(u, 34962, 5126, "VEC2"),
        }
        mesh_prims.append(
            {
                "attributes": attrs,
                "indices": push(ix, 34963, 5125, "SCALAR"),
                "material": pr["material"],
            }
        )

    while len(buf) % 4:
        buf.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "exact3-cc0-fauna-converter"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": mesh_prims}],
        "materials": materials,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "textures": textures,
        "images": images,
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4:
        jb += b" "
    total = 12 + 8 + len(jb) + 8 + len(buf)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(jb), b"JSON") + jb)
        f.write(struct.pack("<I4s", len(buf), b"BIN\x00") + bytes(buf))


def convert_model(src_glb, dst_name, rotate_x_to_z=True, target_height=None, coat_bright=1.18):
    raw = open(src_glb, "rb").read()
    _, _, _, jlen, _ = struct.unpack_from("<4sIIII", raw, 0)
    j = json.loads(raw[20 : 20 + jlen])
    bin_data = raw[20 + jlen + 8 :]

    # Extract & resize embedded images to <= 1024x1024 PNGs in OUT_DIR
    out_images = []
    out_textures = []
    tex_src_map = {}
    for ti, tex in enumerate(j.get("textures", [])):
        si = tex["source"]
        if si not in tex_src_map:
            im = j["images"][si]
            bv = j["bufferViews"][im["bufferView"]]
            img_bytes = bin_data[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            pil = Image.open(io.BytesIO(img_bytes))
            if pil.mode not in ("RGB", "RGBA"):
                pil = pil.convert("RGB")
            w, h = pil.size
            im_name = im.get("name", "").lower()
            # Keep hero coat & normal maps at full 1024px; keep tiny eye/hoof/ear detail maps compact at 256px
            max_side = 1024 if ("deer_stag" in im_name or "coat" in im_name) else 256
            if max(w, h) > max_side:
                pil = pil.resize((min(w, max_side), min(h, max_side)), Image.Resampling.LANCZOS)
            fn = f"{dst_name}_tex_{si:02d}.png"
            pil.save(os.path.join(OUT_DIR, fn), optimize=True)
            idx = len(out_images)
            out_images.append({"uri": fn})
            out_textures.append({"sampler": 0, "source": idx})
            tex_src_map[si] = idx
        # Map original texture index -> new texture index
    orig_tex_to_new = {ti: tex_src_map[tex["source"]] for ti, tex in enumerate(j.get("textures", []))}

    # Add shared fur normal map for models whose coats lack a normal map
    fur_nor_idx = len(out_images)
    out_images.append({"uri": "fauna_fur_nor.png"})
    out_textures.append({"sampler": 0, "source": fur_nor_idx})

    # Sanitize materials (strip texCoord != 0, bump subtle brightness for moonlight readability)
    out_mats = []
    for m in j.get("materials", []):
        pbr_in = m.get("pbrMetallicRoughness", {})
        bcf = list(pbr_in.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]))
        mname = m.get("name", "").lower()
        if "coat" in mname or "antler" in mname:
            bcf = [min(1.0, bcf[0] * coat_bright), min(1.0, bcf[1] * coat_bright), min(1.0, bcf[2] * coat_bright), bcf[3]]
        pbr = {
            "baseColorFactor": bcf,
            "metallicFactor": min(float(pbr_in.get("metallicFactor", 0.0)), 0.1),
            "roughnessFactor": max(float(pbr_in.get("roughnessFactor", 0.78)), 0.45),
        }
        if "baseColorTexture" in pbr_in:
            t_idx = pbr_in["baseColorTexture"]["index"]
            pbr["baseColorTexture"] = {"index": orig_tex_to_new[t_idx]}
        if "metallicRoughnessTexture" in pbr_in:
            t_idx = pbr_in["metallicRoughnessTexture"]["index"]
            pbr["metallicRoughnessTexture"] = {"index": orig_tex_to_new[t_idx]}
        mat_out = {"name": m.get("name", "mat"), "pbrMetallicRoughness": pbr}
        if "normalTexture" in m:
            t_idx = m["normalTexture"]["index"]
            mat_out["normalTexture"] = {"index": orig_tex_to_new[t_idx], "scale": float(m["normalTexture"].get("scale", 1.0))}
        elif "coat" in mname or "muzzle" in mname or "ear" in mname:
            mat_out["normalTexture"] = {"index": fur_nor_idx, "scale": 0.9}
        out_mats.append(mat_out)

    # Rotate +X -> +Z so the animal faces +Z forward (matching meadow_demo yaw convention)
    rot_m = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64) if rotate_x_to_z else np.eye(4)
    world_mats = node_world_mats(j)

    # Group baked primitives by material index
    buckets = {}
    all_min = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    all_max = np.array([-1e9, -1e9, -1e9], dtype=np.float64)

    for ni, node in enumerate(j.get("nodes", [])):
        if "mesh" not in node:
            continue
        M = rot_m @ world_mats[ni]
        Nmat = np.linalg.inv(M[:3, :3]).T
        det_flip = np.linalg.det(M[:3, :3]) < 0.0
        for p in j["meshes"][node["mesh"]]["primitives"]:
            pos = read_accessor(j, bin_data, p["attributes"]["POSITION"]).astype(np.float64)
            pos_w = (pos @ M[:3, :3].T) + M[:3, 3]
            all_min = np.minimum(all_min, pos_w.min(axis=0))
            all_max = np.maximum(all_max, pos_w.max(axis=0))
            if "NORMAL" in p["attributes"]:
                nrm = read_accessor(j, bin_data, p["attributes"]["NORMAL"]).astype(np.float64)
                nrm_w = nrm @ Nmat.T
                nrm_w /= np.linalg.norm(nrm_w, axis=-1, keepdims=True) + 1e-8
            else:
                nrm_w = np.tile([0.0, 1.0, 0.0], (len(pos_w), 1))
            if "TEXCOORD_0" in p["attributes"]:
                uv = read_accessor(j, bin_data, p["attributes"]["TEXCOORD_0"]).astype(np.float32)
            else:
                uv = np.zeros((len(pos_w), 2), dtype=np.float32)
            if "indices" in p:
                ix = read_accessor(j, bin_data, p["indices"]).astype(np.uint32).reshape(-1)
            else:
                ix = np.arange(len(pos_w), dtype=np.uint32)
            if det_flip:
                ix = ix.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
            mi = p.get("material", 0)
            buckets.setdefault(mi, ([], [], [], [], 0))
            ps, ns, us, ixs, off = buckets[mi]
            ps.append(pos_w)
            ns.append(nrm_w)
            us.append(uv)
            ixs.append(ix + off)
            buckets[mi] = (ps, ns, us, ixs, off + len(pos_w))

    # Center X/Z and ground lowest vertex at exact y = 0.0 (+ optional height normalization)
    cx = 0.5 * (all_min[0] + all_max[0])
    cz = 0.5 * (all_min[2] + all_max[2])
    miny = all_min[1]
    h_cur = max(all_max[1] - all_min[1], 1e-4)
    sc = (target_height / h_cur) if target_height is not None else 1.0
    shift = np.array([cx, miny, cz], dtype=np.float64)

    prims_out = []
    total_tris = 0
    for mi, (ps, ns, us, ixs, _) in sorted(buckets.items()):
        P = ((np.concatenate(ps) - shift) * sc).astype(np.float32)
        N = np.concatenate(ns).astype(np.float32)
        U = np.concatenate(us).astype(np.float32)
        IX = np.concatenate(ixs).astype(np.uint32)
        total_tris += len(IX) // 3
        prims_out.append({"pos": P, "nrm": N, "uv": U, "idx": IX, "material": mi})

    out_glb = os.path.join(OUT_DIR, f"{dst_name}.glb")
    write_exact_glb(out_glb, prims_out, out_mats, out_images, out_textures)
    print(f"converted {dst_name}.glb: {total_tris:,} tris, {len(out_mats)} mats, {len(out_images)} imgs, height={h_cur*sc:.2f}m")


if __name__ == "__main__":
    convert_model("/tmp/stag_cc0.glb", "stag", rotate_x_to_z=True, target_height=2.25)
    convert_model("/tmp/doe_cc0.glb", "doe", rotate_x_to_z=True, target_height=1.18)
    convert_model("/tmp/deer_stand.glb", "doe_stand", rotate_x_to_z=True, target_height=1.68)
    convert_model("/tmp/fox_cc0.glb", "fox", rotate_x_to_z=True, target_height=0.58)
    convert_model("/tmp/wolf_cc0.glb", "wolf", rotate_x_to_z=True, target_height=0.95)
