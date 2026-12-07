#!/usr/bin/env python3
"""Rig artist-sculpted PBR deer (`stag.glb`, `doe.glb`) and alpine birds (`owl.glb`,
new `songbird_anim.glb`) with smooth glTF 2.0 skins and multi-clip skeletal animations
for Exact3's GPU skinning (`Solids::animated_models` + `Animate`).

Deer clips:
  - "graze" (4.8s): natural head-down meadow grazing with nibbling & breathing
  - "idle"  (4.0s): alert breathing + slow curious valley scan
  - "walk"  (1.4s): four-beat quadrupedal stroll with leg swing & neck counterbalance

Bird clips:
  - "flap"  (0.65s owl / 0.34s songbird): smooth wingbeat downstroke/upstroke + body lift
  - "glide" (2.4s): outstretched soaring wings with subtle thermal banking
"""

import json
import math
import os
import struct
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "valley")


def quat_from_euler(rx, ry, rz):
    """XYZ intrinsic / ZYX extrinsic small-angle friendly quaternion [x, y, z, w]."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    n = math.sqrt(x * x + y * y + z * z + w * w)
    return [x / n, y / n, z / n, w / n]


def read_glb_single(path):
    data = open(path, "rb").read()
    jlen = struct.unpack_from("<I", data, 12)[0]
    j = json.loads(data[20 : 20 + jlen])
    blob = data[20 + jlen + 8 :]

    def read_acc(idx):
        acc = j["accessors"][idx]
        bv = j["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        n = acc["count"]
        arr = np.frombuffer(blob[off : off + n * nc * np.dtype(comp).itemsize], dtype=comp).copy()
        return arr.reshape(n, nc) if nc > 1 else arr

    prim = j["meshes"][0]["primitives"][0]
    pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
    nrm = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
    uv = read_acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in prim["attributes"] else None
    col = read_acc(prim["attributes"]["COLOR_0"]).astype(np.float32) if "COLOR_0" in prim["attributes"] else None
    idx = read_acc(prim["indices"]).astype(np.uint32)
    return j, pos, nrm, uv, col, idx


def write_skinned_glb(
    out_path,
    pos,
    nrm,
    uv,
    col,
    idx,
    joints_u8,
    weights_f32,
    materials,
    images,
    textures,
    bones,
    clips,
):
    """Write a clean glTF 2.0 binary with 1 root node, 1 skinned mesh, N joints, and K animations.

    `bones`: list of dicts {name, parent (int or None), world_pos [x,y,z]}.
    Bone 0 is the skeleton root; mesh node is attached as a child of bone 0 so
    exact-game-asset-bake finds a single common_root.
    """
    blob = bytearray()
    buffer_views = []
    accessors = []

    def add_bv(raw_bytes, target=None):
        while len(blob) % 4 != 0:
            blob.append(0)
        offset = len(blob)
        blob.extend(raw_bytes)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw_bytes)}
        if target is not None:
            bv["target"] = target
        i = len(buffer_views)
        buffer_views.append(bv)
        return i

    def add_acc(arr, comp_type, acc_type, target=None, with_minmax=False):
        bv = add_bv(arr.tobytes(), target)
        a = {
            "bufferView": bv,
            "componentType": comp_type,
            "count": len(arr),
            "type": acc_type,
        }
        if with_minmax:
            if acc_type == "SCALAR":
                a["min"] = [float(arr.min())]
                a["max"] = [float(arr.max())]
            else:
                a["min"] = [float(x) for x in arr.min(axis=0)]
                a["max"] = [float(x) for x in arr.max(axis=0)]
        i = len(accessors)
        accessors.append(a)
        return i

    pos_acc = add_acc(pos.astype(np.float32), 5126, "VEC3", 34962, with_minmax=True)
    nrm_acc = add_acc(nrm.astype(np.float32), 5126, "VEC3", 34962)
    attrs = {"POSITION": pos_acc, "NORMAL": nrm_acc}
    if uv is not None:
        attrs["TEXCOORD_0"] = add_acc(uv.astype(np.float32), 5126, "VEC2", 34962)
    if col is not None:
        attrs["COLOR_0"] = add_acc(col.astype(np.float32), 5126, "VEC4", 34962)
    attrs["JOINTS_0"] = add_acc(joints_u8.astype(np.uint8), 5121, "VEC4", 34962)
    attrs["WEIGHTS_0"] = add_acc(weights_f32.astype(np.float32), 5126, "VEC4", 34962)
    idx_acc = add_acc(idx.astype(np.uint32), 5125, "SCALAR", 34963)

    # Nodes: 0..len(bones)-1 are joints, len(bones) is the mesh node (child of bone 0)
    n_bones = len(bones)
    mesh_node_idx = n_bones
    children_map = {i: [] for i in range(n_bones)}
    for i, b in enumerate(bones):
        if b["parent"] is not None:
            children_map[b["parent"]].append(i)
    children_map[0].append(mesh_node_idx)

    nodes = []
    inv_binds = []
    for i, b in enumerate(bones):
        wp = b["world_pos"]
        if b["parent"] is None:
            local_t = wp
        else:
            pp = bones[b["parent"]]["world_pos"]
            local_t = [wp[0] - pp[0], wp[1] - pp[1], wp[2] - pp[2]]
        nd = {
            "name": b["name"],
            "translation": [float(local_t[0]), float(local_t[1]), float(local_t[2])],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_map[i]:
            nd["children"] = children_map[i]
        nodes.append(nd)
        # Column-major inverse bind matrix translating -world_pos
        m = np.eye(4, dtype=np.float32)
        m[3, 0] = -wp[0]
        m[3, 1] = -wp[1]
        m[3, 2] = -wp[2]
        inv_binds.append(m.reshape(-1))

    # Mesh node sits at -bone0.world_pos so skinned mesh local origin matches world 0
    b0 = bones[0]["world_pos"]
    nodes.append(
        {
            "name": "skinned_mesh",
            "mesh": 0,
            "skin": 0,
            "translation": [float(-b0[0]), float(-b0[1]), float(-b0[2])],
        }
    )

    ibm_arr = np.stack(inv_binds, axis=0).astype(np.float32)
    ibm_acc = add_acc(ibm_arr, 5126, "MAT4")

    # Animations
    gl_anims = []
    for clip_name, times, tracks in clips:
        t_arr = np.array(times, dtype=np.float32)
        t_acc = add_acc(t_arr, 5126, "SCALAR", with_minmax=True)
        samplers = []
        channels = []
        for bone_idx, path_prop, values in tracks:
            if path_prop == "rotation":
                v_arr = np.array(values, dtype=np.float32)
                v_acc = add_acc(v_arr, 5126, "VEC4")
            else:
                v_arr = np.array(values, dtype=np.float32)
                v_acc = add_acc(v_arr, 5126, "VEC3")
            s_idx = len(samplers)
            samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
            channels.append({"sampler": s_idx, "target": {"node": bone_idx, "path": path_prop}})
        gl_anims.append({"name": clip_name, "samplers": samplers, "channels": channels})

    while len(blob) % 4 != 0:
        blob.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "exact3-rig-fauna"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes,
        "skins": [{"joints": list(range(n_bones)), "inverseBindMatrices": ibm_acc}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc, "material": 0}]}],
        "materials": materials,
        "animations": gl_anims,
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]

    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "

    total_len = 12 + 8 + len(jbytes) + 8 + len(blob)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(jbytes), 0x4E4F534A))
        f.write(jbytes)
        f.write(struct.pack("<II", len(blob), 0x004E4942))
        f.write(blob)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rig_deer(src_name, dst_name, scale_ref):
    src_path = os.path.join(OUT_DIR, src_name)
    dst_path = os.path.join(OUT_DIR, dst_name)
    j, pos, nrm, uv, col, idx = read_glb_single(src_path)

    # Proportional anatomical joints for a deer facing +Z standing on y=0
    # scale_ref = 1.0 for 2.25m stag, ~0.85 for 1.92m buck/doe
    s = scale_ref
    bones = [
        {"name": "root", "parent": None, "world_pos": [0.0, 0.92 * s, -0.10 * s]},   # 0: pelvis/root
        {"name": "chest", "parent": 0, "world_pos": [0.0, 1.02 * s, 0.24 * s]},       # 1: chest/shoulders
        {"name": "neck", "parent": 1, "world_pos": [0.0, 1.08 * s, 0.34 * s]},        # 2: neck base
        {"name": "head", "parent": 2, "world_pos": [0.0, 1.48 * s, 0.56 * s]},        # 3: head + antlers
        {"name": "leg_fl", "parent": 1, "world_pos": [-0.12 * s, 0.86 * s, 0.22 * s]},  # 4: front-left
        {"name": "leg_fr", "parent": 1, "world_pos": [0.12 * s, 0.86 * s, 0.22 * s]},   # 5: front-right
        {"name": "leg_bl", "parent": 0, "world_pos": [-0.12 * s, 0.84 * s, -0.58 * s]}, # 6: back-left
        {"name": "leg_br", "parent": 0, "world_pos": [0.12 * s, 0.84 * s, -0.58 * s]},  # 7: back-right
    ]

    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    n_v = len(pos)
    raw_w = np.zeros((n_v, 8), dtype=np.float32)

    # Smooth anatomical masks (zero hard seams or pinching!)
    # Neck & head region (forward & upper)
    neck_mask = smoothstep(0.18 * s, 0.44 * s, z) * smoothstep(0.90 * s, 1.16 * s, y)
    head_mask = smoothstep(1.36 * s, 1.56 * s, y) * smoothstep(0.28 * s, 0.52 * s, z)
    neck_only = np.clip(neck_mask - head_mask, 0.0, 1.0)

    # Legs (below hip/shoulder line y < 0.86*s)
    leg_v = 1.0 - smoothstep(0.68 * s, 0.90 * s, y)
    front_split = smoothstep(-0.18 * s, 0.06 * s, z)
    left_split = 1.0 - smoothstep(-0.04 * s, 0.04 * s, x)
    w_fl = leg_v * front_split * left_split
    w_fr = leg_v * front_split * (1.0 - left_split)
    w_bl = leg_v * (1.0 - front_split) * left_split
    w_br = leg_v * (1.0 - front_split) * (1.0 - left_split)

    # Torso: chest vs pelvis
    used = np.clip(head_mask + neck_only + w_fl + w_fr + w_bl + w_br, 0.0, 1.0)
    torso = 1.0 - used
    chest_split = smoothstep(-0.18 * s, 0.22 * s, z)

    raw_w[:, 0] = torso * (1.0 - chest_split)
    raw_w[:, 1] = torso * chest_split
    raw_w[:, 2] = neck_only
    raw_w[:, 3] = head_mask
    raw_w[:, 4] = w_fl
    raw_w[:, 5] = w_fr
    raw_w[:, 6] = w_bl
    raw_w[:, 7] = w_br

    # Top-4 normalized skin weights per vertex
    order = np.argsort(-raw_w, axis=1)[:, :4]
    top_w = np.take_along_axis(raw_w, order, axis=1)
    wsum = top_w.sum(axis=1, keepdims=True)
    # Fallback safety for any vertex with tiny weight sum
    zero_mask = wsum[:, 0] < 1e-5
    top_w[zero_mask] = [1.0, 0.0, 0.0, 0.0]
    order[zero_mask] = [0, 1, 2, 3]
    wsum = top_w.sum(axis=1, keepdims=True)
    top_w /= wsum

    # --- Clip 1: "graze" (4.8s) — lowers neck down to grass, gentle nibbling & breathing ---
    n_k = 25
    t_graze = [i * (4.8 / (n_k - 1)) for i in range(n_k)]
    r_chest, r_neck, r_head = [], [], []
    for t in t_graze:
        ph = 2.0 * math.pi * (t / 4.8)
        breath = 0.015 * math.sin(ph * 2.0)
        nibble = 0.11 * math.sin(ph * 3.0) + 0.05 * math.sin(ph * 5.0 + 0.7)
        sway_y = 0.14 * math.sin(ph)
        # Positive X rotation pitches +Z forward head DOWN toward y=0 grass!
        r_chest.append(quat_from_euler(0.10 + breath, sway_y * 0.18, 0.0))
        r_neck.append(quat_from_euler(0.84 + nibble * 0.65, sway_y * 0.45, 0.03 * math.cos(ph)))
        r_head.append(quat_from_euler(0.24 + nibble * 1.1, sway_y * 0.55, 0.05 * math.sin(ph * 2.0)))
    graze_tracks = [
        (1, "rotation", r_chest),
        (2, "rotation", r_neck),
        (3, "rotation", r_head),
    ]

    # --- Clip 2: "idle" (4.0s) — alert upright stance, gentle breathing & curious head look ---
    t_idle = [i * (4.0 / (n_k - 1)) for i in range(n_k)]
    ic, in_, ih = [], [], []
    for t in t_idle:
        ph = 2.0 * math.pi * (t / 4.0)
        breath = 0.016 * math.sin(ph * 2.0)
        look_y = 0.28 * math.sin(ph) + 0.08 * math.sin(ph * 2.0 + 0.5)
        tilt_x = 0.05 * math.sin(ph * 2.0 - 0.4)
        ic.append(quat_from_euler(breath, look_y * 0.12, 0.0))
        in_.append(quat_from_euler(-0.04 + tilt_x * 0.6, look_y * 0.55, 0.04 * math.sin(ph)))
        ih.append(quat_from_euler(tilt_x, look_y * 0.45, 0.06 * math.cos(ph)))
    idle_tracks = [
        (1, "rotation", ic),
        (2, "rotation", in_),
        (3, "rotation", ih),
    ]

    # --- Clip 3: "walk" (1.4s) — graceful four-beat quadrupedal stride ---
    t_walk = [i * (1.4 / (n_k - 1)) for i in range(n_k)]
    wt_root, wr_chest, wr_neck, wr_head = [], [], [], []
    wr_fl, wr_fr, wr_bl, wr_br = [], [], [], []
    b0 = bones[0]["world_pos"]
    for t in t_walk:
        ph = 2.0 * math.pi * (t / 1.4)
        bob = 0.025 * s * math.sin(ph * 2.0)
        wt_root.append([b0[0], b0[1] + bob, b0[2]])
        wr_chest.append(quat_from_euler(0.03 * math.sin(ph * 2.0), 0.04 * math.sin(ph), 0.02 * math.cos(ph)))
        wr_neck.append(quat_from_euler(0.06 * math.cos(ph * 2.0), -0.05 * math.sin(ph), 0.0))
        wr_head.append(quat_from_euler(-0.05 * math.cos(ph * 2.0), 0.04 * math.sin(ph), 0.0))
        wr_fl.append(quat_from_euler(0.32 * math.sin(ph), 0.0, 0.0))
        wr_fr.append(quat_from_euler(0.32 * math.sin(ph + math.pi), 0.0, 0.0))
        wr_bl.append(quat_from_euler(0.30 * math.sin(ph + math.pi * 0.82), 0.0, 0.0))
        wr_br.append(quat_from_euler(0.30 * math.sin(ph - math.pi * 0.18), 0.0, 0.0))
    walk_tracks = [
        (0, "translation", wt_root),
        (1, "rotation", wr_chest),
        (2, "rotation", wr_neck),
        (3, "rotation", wr_head),
        (4, "rotation", wr_fl),
        (5, "rotation", wr_fr),
        (6, "rotation", wr_bl),
        (7, "rotation", wr_br),
    ]

    write_skinned_glb(
        dst_path,
        pos,
        nrm,
        uv,
        col,
        idx,
        order.astype(np.uint8),
        top_w.astype(np.float32),
        j["materials"],
        j.get("images", []),
        j.get("textures", []),
        bones,
        [("graze", t_graze, graze_tracks), ("idle", t_idle, idle_tracks), ("walk", t_walk, walk_tracks)],
    )
    print(f"wrote {dst_path}: {len(pos):,} verts, {len(idx)//3:,} tris, 8 bones, 3 clips (graze/idle/walk)")


def rig_bird_mesh(dst_path, pos, nrm, col, idx, wing_root_x, flap_period, clip_names=("flap", "glide")):
    bones = [
        {"name": "body", "parent": None, "world_pos": [0.0, 0.0, 0.0]},
        {"name": "wing_l", "parent": 0, "world_pos": [-wing_root_x, 0.02, 0.04]},
        {"name": "wing_r", "parent": 0, "world_pos": [wing_root_x, 0.02, 0.04]},
    ]
    x = pos[:, 0]
    wl = smoothstep(-wing_root_x * 0.55, -wing_root_x * 1.45, x)
    wr = smoothstep(wing_root_x * 0.55, wing_root_x * 1.45, x)
    wb = np.clip(1.0 - wl - wr, 0.0, 1.0)
    n_v = len(pos)
    joints = np.tile(np.array([0, 1, 2, 0], dtype=np.uint8), (n_v, 1))
    weights = np.stack([wb, wl, wr, np.zeros(n_v, dtype=np.float32)], axis=-1).astype(np.float32)
    weights /= weights.sum(axis=1, keepdims=True)

    n_k = 17
    t_flap = [i * (flap_period / (n_k - 1)) for i in range(n_k)]
    bt, bl, br = [], [], []
    for t in t_flap:
        ph = 2.0 * math.pi * (t / flap_period)
        # Asymmetric bird stroke: crisp downstroke, relaxed folded upstroke
        angle = 0.58 * math.sin(ph) + 0.14 * math.sin(2.0 * ph - 0.5)
        lift = -0.055 * math.sin(ph - 0.35)
        bt.append([0.0, lift, 0.0])
        bl.append(quat_from_euler(0.08 * math.cos(ph), 0.0, -angle))
        br.append(quat_from_euler(0.08 * math.cos(ph), 0.0, angle))

    t_glide = [i * (2.4 / (n_k - 1)) for i in range(n_k)]
    gl, gr = [], []
    for t in t_glide:
        ph = 2.0 * math.pi * (t / 2.4)
        sway = 0.06 * math.sin(ph)
        gl.append(quat_from_euler(0.0, 0.0, -0.08 - sway))
        gr.append(quat_from_euler(0.0, 0.0, 0.08 + sway))

    materials = [
        {
            "name": "bird_feathers",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.78,
            },
            "doubleSided": True,
        }
    ]
    write_skinned_glb(
        dst_path,
        pos,
        nrm,
        None,
        col,
        idx,
        joints,
        weights,
        materials,
        [],
        [],
        bones,
        [
            (clip_names[0], t_flap, [(0, "translation", bt), (1, "rotation", bl), (2, "rotation", br)]),
            (clip_names[1], t_glide, [(1, "rotation", gl), (2, "rotation", gr)]),
        ],
    )
    print(f"wrote {dst_path}: {len(pos):,} verts, {len(idx)//3:,} tris, 3 bones, 2 clips ({clip_names[0]}/{clip_names[1]})")


def build_songbird_geom():
    """Sculpt a colorful alpine bluebird / swallow (cobalt wings, warm apricot breast)."""
    pos, nrm, col, idx = [], [], [], []

    def add_quad(p0, p1, p2, p3, c0, c1, c2, c3):
        base = len(pos)
        e1 = np.array(p1) - np.array(p0)
        e2 = np.array(p2) - np.array(p0)
        n = np.cross(e1, e2)
        nl = np.linalg.norm(n) + 1e-6
        n = (n / nl).tolist()
        for p, c in [(p0, c0), (p1, c1), (p2, c2), (p3, c3)]:
            pos.append(p)
            nrm.append(n)
            col.append(c)
        idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    # Sleek tapered avian body (along Z, facing +Z)
    rings = [
        (-0.34, 0.02, 0.015, 0.012, [0.16, 0.34, 0.78, 1.0]),  # tail tip
        (-0.18, 0.01, 0.055, 0.045, [0.18, 0.40, 0.85, 1.0]),
        (0.00, 0.00, 0.075, 0.068, [0.92, 0.56, 0.28, 1.0]),   # warm robin/bluebird breast
        (0.14, 0.02, 0.060, 0.055, [0.22, 0.52, 0.94, 1.0]),
        (0.24, 0.04, 0.042, 0.038, [0.18, 0.46, 0.90, 1.0]),   # head
        (0.32, 0.035, 0.008, 0.008, [0.95, 0.78, 0.25, 1.0]),  # golden beak
    ]
    seg = 8
    ring_starts = []
    for zc, yc, rx, ry, cc in rings:
        ring_starts.append(len(pos))
        for k in range(seg):
            a = (k / seg) * 2.0 * math.pi
            ca, sa = math.cos(a), math.sin(a)
            pos.append([ca * rx, yc + sa * ry, zc])
            nrm.append([ca, sa, 0.0])
            # Vibrant cobalt crown/back, warm peach belly
            c = [0.16, 0.44, 0.92, 1.0] if sa > 0.05 else cc
            col.append(c)
    for r in range(len(rings) - 1):
        a0, b0 = ring_starts[r], ring_starts[r + 1]
        for k in range(seg):
            kn = (k + 1) % seg
            idx.extend([a0 + k, b0 + k, b0 + kn, a0 + k, b0 + kn, a0 + kn])

    # Swept forked tail + sculpted arched wings (wingspan ~0.90m, scaled in scene)
    cobalt = [0.14, 0.42, 0.90, 1.0]
    sky_tip = [0.32, 0.68, 1.0, 1.0]
    for side in (-1.0, 1.0):
        # Inner wing panel
        add_quad(
            [side * 0.05, 0.02, 0.08],
            [side * 0.26, 0.05, 0.04],
            [side * 0.26, 0.04, -0.10],
            [side * 0.05, 0.01, -0.08],
            cobalt, cobalt, cobalt, cobalt,
        )
        # Outer tapered primary feathers
        add_quad(
            [side * 0.26, 0.05, 0.04],
            [side * 0.48, 0.03, -0.06],
            [side * 0.44, 0.02, -0.16],
            [side * 0.26, 0.04, -0.10],
            cobalt, sky_tip, sky_tip, cobalt,
        )
        # Tail fan
        add_quad(
            [0.0, 0.02, -0.18],
            [side * 0.11, 0.03, -0.36],
            [side * 0.03, 0.025, -0.32],
            [0.0, 0.015, -0.22],
            cobalt, sky_tip, cobalt, cobalt,
        )

    return (
        np.array(pos, dtype=np.float32),
        np.array(nrm, dtype=np.float32),
        np.array(col, dtype=np.float32),
        np.array(idx, dtype=np.uint32),
    )


if __name__ == "__main__":
    rig_deer("stag.glb", "stag_anim.glb", scale_ref=1.0)
    rig_deer("doe.glb", "doe_anim.glb", scale_ref=0.855)
    _, opos, onrm, _, ocol, oidx = read_glb_single(os.path.join(OUT_DIR, "owl.glb"))
    if ocol is None:
        ocol = np.ones((len(opos), 4), dtype=np.float32) * np.array([0.85, 0.80, 0.72, 1.0], dtype=np.float32)
    rig_bird_mesh(os.path.join(OUT_DIR, "owl_anim.glb"), opos, onrm, ocol, oidx, wing_root_x=0.22, flap_period=0.68)
    spos, snrm, scol, sidx = build_songbird_geom()
    rig_bird_mesh(os.path.join(OUT_DIR, "songbird_anim.glb"), spos, snrm, scol, sidx, wing_root_x=0.06, flap_period=0.34, clip_names=("flutter", "soar"))
