//! Build-time Exact3 asset baker for the iOS Alpine Valley app.
//!
//! Runs ONLY on macOS at build time — the iPhone app never links `exact-game-asset-bake`,
//! keeping the mobile binary lean and launch under ~0.3 seconds.
//!
//! Writes a compact binary `valley.vpak`:
//!   magic:    [u8; 8] = b"VALPAK01"
//!   cat_len:  u32 LE + catalogue bytes
//!   rec_cnt:  u32 LE + repeated { digest: [u8; 32], len: u32 LE, bytes }
//!   clip_cnt: u32 LE + repeated { name_len: u16 LE, name_utf8, length_ticks: u32 LE }
//!   cl_cnt:   u32 LE + repeated cluster entry (center, radius, lod1_err, mat, trans, lod0_name, lod1_name)

use ctt_astcenc::bindings::{astcenc_image, astcenc_type_ASTCENC_TYPE_U8};
use ctt_astcenc::{Context as AstcContext, Flags as AstcFlags, Preset as AstcPreset, Profile as AstcProfile, Swizzle as AstcSwizzle};
use exact_game_asset::catalogue::{self, Catalogue, Entry};
use exact_game_asset::model_picture::{self, Encoding as PicEncoding, Mips};
use exact_game_asset::Kind;
use exact_game_asset_bake::{bake, Inputs, Memo, Named, Seeds};
use exact_game_core::data::Hasher;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct ClusterInfo {
    lod0: String,
    lod1: String,
    center: [f32; 3],
    radius: f32,
    lod1_err: f32,
    material: i32,
    translucency: f32,
}

fn load_clusters(dir: &Path, mobile: bool) -> Vec<ClusterInfo> {
    let text = fs::read_to_string(dir.join("valley_clusters.txt")).expect("read valley_clusters.txt");
    let mut out = Vec::new();
    for line in text.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() < 9 {
            continue;
        }
        let is_under = p[0].starts_with("ucluster_");
        let mut lod0 = p[7].to_string();
        let lod1 = p[8].to_string();
        let cx: f32 = p[1].parse().unwrap();
        let cz: f32 = p[3].parse().unwrap();
        // On mobile: skip peripheral undergrowth clusters far behind dense forest (cuts ~280K tris
        // & ~18 MB from vpak). Keep TRUE high-detail LOD0 + LOD1 SSE switching for walkable
        // valley forest clusters (so close-up tree trunks render full 640-tri photogrammetry
        // geometry), while far mountain-slope clusters stay lean LOD1.
        if mobile && is_under && (cx.abs() > 21.0 || cz > 34.0) {
            continue;
        }
        let near_walkable_forest = !is_under && cx.abs() <= 26.0 && (-24.0..=28.0).contains(&cz);
        if mobile && !near_walkable_forest {
            lod0 = lod1.clone();
        }
        out.push(ClusterInfo {
            lod0,
            lod1,
            center: [
                cx,
                p[2].parse().unwrap(),
                cz,
            ],
            radius: p[4].parse().unwrap(),
            lod1_err: p[6].parse().unwrap(),
            material: if is_under { -1 } else { 1 },
            translucency: if is_under { 0.68 } else { 0.78 },
        });
    }
    out
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u16(out, s.len() as u16);
    out.extend_from_slice(s.as_bytes());
}

fn transcode_picture_astc(
    rgba_record: &[u8],
    encoding: PicEncoding,
    ctx_srgb: &mut AstcContext,
    ctx_linear: &mut AstcContext,
) -> Vec<u8> {
    let mips = Mips::read(rgba_record).expect("read baked RGBA8 model picture");
    let ctx = if mips.srgb { ctx_srgb } else { ctx_linear };
    let block = encoding.block_size();
    let mut out = Vec::with_capacity(encoding.chain_bytes(mips.size));
    for level in 0..mips.levels() {
        let (side, rgba) = mips.level(level).expect("mip level");
        // Pad tail mips smaller than the ASTC block size by clamping edge texels.
        let (dim, mut buf): (u32, Vec<u8>) = if side >= block {
            (side, rgba.to_vec())
        } else {
            let mut padded = vec![0u8; (block * block * 4) as usize];
            for y in 0..block {
                let sy = y.min(side - 1);
                for x in 0..block {
                    let sx = x.min(side - 1);
                    let src = ((sy * side + sx) * 4) as usize;
                    let dst = ((y * block + x) * 4) as usize;
                    padded[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
                }
            }
            (block, padded)
        };
        let mut slice_ptr = buf.as_mut_ptr() as *mut c_void;
        let mut img = astcenc_image {
            dim_x: dim,
            dim_y: dim,
            dim_z: 1,
            data_type: astcenc_type_ASTCENC_TYPE_U8,
            data: &mut slice_ptr as *mut *mut c_void,
        };
        let blocks = dim.div_ceil(block);
        let mut encoded = vec![0u8; (blocks * blocks * 16) as usize];
        ctx.compress(&mut img, AstcSwizzle::IDENTITY, &mut encoded)
            .expect("astcenc compress");
        ctx.compress_reset().expect("astcenc reset");
        out.extend_from_slice(&encoded);
    }
    model_picture::write_encoded(mips.size, mips.srgb, encoding, &out)
        .expect("write ASTC model picture")
}

fn record_digest(bytes: &[u8]) -> u64 {
    let mut h = Hasher::new();
    h.bytes(bytes);
    h.finish()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src_dir = PathBuf::from(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("assets/valley"),
    );
    let out_file = PathBuf::from(
        args.get(2)
            .map(String::as_str)
            .unwrap_or("ValleyApp/Resources/valley.vpak"),
    );
    let mobile = !args.iter().any(|a| a == "--desktop");

    let clusters = load_clusters(&src_dir, mobile);
    let hero_models: [&str; 13] = [
        "valley_terrain.glb",
        "valley_rocks.glb",
        "alpine_fir_lod0.glb",
        "alpine_fir_lod1.glb",
        "alpine_pine_lod0.glb",
        "alpine_pine_lod1.glb",
        "broadleaf_lod1.glb",
        "autumn_tree_lod1.glb",
        "stag_anim.glb",
        "doe_anim.glb",
        "owl_anim.glb",
        "songbird_anim.glb",
        "fox.glb",
    ];
    let mut model_names: Vec<String> = hero_models.iter().map(|s| (*s).to_string()).collect();

    // Progressive streaming groups:
    // - "start": terrain, rocks, hero foreground trees, and animated fauna (rendered on frame 0)
    // - "forest": background/midground forest LOD clusters
    // - "undergrowth": grass, fern, and wildflower clusters
    let mut group_for_model: BTreeMap<String, &'static str> = BTreeMap::new();
    for c in &clusters {
        let grp = if c.material < 0 || c.lod0.starts_with("ucluster_") {
            "undergrowth"
        } else {
            "forest"
        };
        for name in [&c.lod0, &c.lod1] {
            if !model_names.contains(name) {
                model_names.push(name.clone());
            }
            if !hero_models.contains(&name.as_str()) {
                group_for_model.entry(name.clone()).or_insert(grp);
            }
        }
    }

    println!(
        "Baking {} models ({} clusters, mobile={}) from {}...",
        model_names.len(),
        clusters.len(),
        mobile,
        src_dir.display()
    );

    let mut entries: Vec<PathBuf> = fs::read_dir(&src_dir)
        .expect("read src_dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    let mut files = Vec::new();
    for path in entries {
        if path.is_file() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("utf-8 filename")
                .to_string();
            if name.ends_with(".glb") || name.ends_with(".png") {
                files.push((name, fs::read(&path).expect("read file")));
            }
        }
    }
    let single_group = args.iter().any(|a| a == "--single-group");
    if !single_group {
        for (model_name, grp) in &group_for_model {
            files.push((
                format!("{model_name}.import"),
                format!("group \"{grp}\"\n").into_bytes(),
            ));
        }
    }

    let named: Vec<Named> = model_names
        .iter()
        .enumerate()
        .map(|(i, name)| Named {
            path: name.clone(),
            kind: Kind::Model,
            file: "valley_bake".into(),
            line: (i + 1) as u32,
        })
        .collect();

    let inputs = Inputs {
        root: "models".into(),
        files,
        declared: Vec::new(),
        named,
        hz: 60,
    };

    let baked = bake(&inputs, &Memo::default(), Seeds::default())
        .unwrap_or_else(|e| panic!("exact-game-asset-bake failed: {e:?}"));

    println!(
        "Baked OK! catalogue={} KB, records={}, clips={}",
        baked.catalogue.len() / 1024,
        baked.records.len(),
        baked.clips.len()
    );
    for c in &baked.clips {
        println!(
            "  clip {:?}: length={} ticks ({:.2}s)",
            c.name(),
            c.length(),
            c.length() as f32 / 60.0
        );
    }

    let use_astc = !args.iter().any(|a| a == "--rgba8");
    let compact_srgb = args.iter().any(|a| a == "--compact-srgb");
    let (final_catalogue, final_records) = if use_astc {
        let t_astc = Instant::now();
        let cfg_srgb_4x4 = ctt_astcenc::config_init(
            AstcProfile::LdrSrgb,
            4,
            4,
            1,
            AstcPreset::Medium,
            AstcFlags::empty(),
        )
        .expect("astcenc srgb 4x4 config");
        let cfg_linear_4x4 = ctt_astcenc::config_init(
            AstcProfile::Ldr,
            4,
            4,
            1,
            AstcPreset::Medium,
            AstcFlags::USE_DECODE_UNORM8,
        )
        .expect("astcenc linear 4x4 config");
        let cfg_srgb_8x8 = ctt_astcenc::config_init(
            AstcProfile::LdrSrgb,
            8,
            8,
            1,
            AstcPreset::Medium,
            AstcFlags::empty(),
        )
        .expect("astcenc srgb 8x8 config");
        let mut ctx_srgb_4x4 =
            AstcContext::new_parallel(&cfg_srgb_4x4).expect("astcenc srgb 4x4 ctx");
        let mut ctx_linear_4x4 =
            AstcContext::new_parallel(&cfg_linear_4x4).expect("astcenc linear 4x4 ctx");
        let mut ctx_srgb_8x8 =
            AstcContext::new_parallel(&cfg_srgb_8x8).expect("astcenc srgb 8x8 ctx");

        let cat = Catalogue::read(&baked.catalogue).expect("read baked catalogue");
        let mut entries: Vec<Entry> = (0..cat.len()).map(|i| cat.entry(i).unwrap()).collect();

        // Map old picture digest -> (new digest, encoding, ASTC bytes).
        // Linear normal/ARM pools always stay ASTC 4x4 for crisp surface shading;
        // sRGB pools default to ASTC 4x4 (pass --compact-srgb to use ASTC 8x8 on 1024px sRGB).
        let mut pic_map: HashMap<u64, (u64, PicEncoding, Vec<u8>)> = HashMap::new();
        let mut rgba_pic_bytes = 0usize;
        let mut astc_pic_bytes = 0usize;
        let mut mesh_bytes = 0usize;
        for (digest, bytes) in &baked.records {
            if bytes.len() >= 16 && &bytes[..4] == b"EXAR" && bytes[4] == 6 {
                rgba_pic_bytes += bytes.len();
                let mips = Mips::read(bytes).expect("read baked RGBA8 model picture");
                let (enc, astc) = if compact_srgb && mips.srgb && mips.size >= 1024 {
                    (
                        PicEncoding::Astc8x8,
                        transcode_picture_astc(
                            bytes,
                            PicEncoding::Astc8x8,
                            &mut ctx_srgb_8x8,
                            &mut ctx_linear_4x4,
                        ),
                    )
                } else {
                    (
                        PicEncoding::Astc4x4,
                        transcode_picture_astc(
                            bytes,
                            PicEncoding::Astc4x4,
                            &mut ctx_srgb_4x4,
                            &mut ctx_linear_4x4,
                        ),
                    )
                };
                astc_pic_bytes += astc.len();
                let new_digest = record_digest(&astc);
                pic_map.insert(*digest, (new_digest, enc, astc));
            } else {
                mesh_bytes += bytes.len();
            }
        }
        for e in &mut entries {
            if e.kind == Kind::ModelPicture {
                let (new_digest, enc, astc) = pic_map
                    .get(&e.digest)
                    .expect("model picture record present");
                e.digest = *new_digest;
                e.bytes = astc.len() as u32;
                e.keepers = *enc as u32;
            }
        }
        let new_catalogue = catalogue::write(cat.layer, cat.pools, &entries, &[]);
        let mut new_records = Vec::with_capacity(baked.records.len());
        for (digest, bytes) in baked.records {
            if let Some((new_digest, _, astc)) = pic_map.remove(&digest) {
                new_records.push((new_digest, astc));
            } else {
                new_records.push((digest, bytes.to_vec()));
            }
        }
        println!(
            "ASTC compressed {} pictures (compact_srgb={}) in {:.2}s: textures {:.2} MB -> {:.2} MB (meshes {:.2} MB)",
            entries.iter().filter(|e| e.kind == Kind::ModelPicture).count(),
            compact_srgb,
            t_astc.elapsed().as_secs_f64(),
            rgba_pic_bytes as f64 / (1024.0 * 1024.0),
            astc_pic_bytes as f64 / (1024.0 * 1024.0),
            mesh_bytes as f64 / (1024.0 * 1024.0),
        );
        (new_catalogue, new_records)
    } else {
        (
            baked.catalogue,
            baked
                .records
                .into_iter()
                .map(|(d, b)| (d, b.to_vec()))
                .collect(),
        )
    };

    // Deduplicate clips by name (taking max length if multiple deer share clip names like "graze")
    let mut clip_map: BTreeMap<String, u32> = BTreeMap::new();
    for c in &baked.clips {
        clip_map
            .entry(c.name().to_string())
            .and_modify(|l| *l = (*l).max(c.length()))
            .or_insert(c.length());
    }

    let mut pak = Vec::with_capacity(64 * 1024 * 1024);
    pak.extend_from_slice(b"VALPAK02");
    push_u32(&mut pak, final_catalogue.len() as u32);
    pak.extend_from_slice(&final_catalogue);

    let mut raw_bytes_total: usize = 0;
    let mut comp_bytes_total: usize = 0;
    push_u32(&mut pak, final_records.len() as u32);
    for (digest, bytes) in &final_records {
        let compressed = lz4_flex::compress_prepend_size(bytes);
        raw_bytes_total += bytes.len();
        comp_bytes_total += compressed.len();
        pak.extend_from_slice(&digest.to_le_bytes());
        push_u32(&mut pak, compressed.len() as u32);
        pak.extend_from_slice(&compressed);
    }

    push_u32(&mut pak, clip_map.len() as u32);
    for (name, len) in &clip_map {
        push_str(&mut pak, name);
        push_u32(&mut pak, *len);
    }

    push_u32(&mut pak, clusters.len() as u32);
    for c in &clusters {
        for v in c.center {
            push_f32(&mut pak, v);
        }
        push_f32(&mut pak, c.radius);
        push_f32(&mut pak, c.lod1_err);
        push_i32(&mut pak, c.material);
        push_f32(&mut pak, c.translucency);
        push_str(&mut pak, &c.lod0);
        push_str(&mut pak, &c.lod1);
    }

    if let Some(parent) = out_file.parent() {
        fs::create_dir_all(parent).expect("create output dir");
    }
    fs::write(&out_file, &pak).expect("write valley.vpak");
    println!(
        "Wrote {} ({:.2} MB LZ4-compressed from {:.2} MB raw, {:.1}% savings)",
        out_file.display(),
        pak.len() as f64 / (1024.0 * 1024.0),
        raw_bytes_total as f64 / (1024.0 * 1024.0),
        (1.0 - comp_bytes_total as f64 / raw_bytes_total.max(1) as f64) * 100.0
    );
}
