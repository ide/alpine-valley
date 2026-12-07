//! Fast binary loader for pre-baked Exact3 `valley.vpak` bundles.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ClusterSpec {
    pub center: [f32; 3],
    pub radius: f32,
    pub lod1_err: f32,
    pub material: i32,
    pub translucency: f32,
    pub lod0: String,
    pub lod1: String,
}

pub struct ValleyPack {
    pub catalogue: Vec<u8>,
    pub records: BTreeMap<u64, Vec<u8>>,
    pub clips: Vec<(String, u32)>,
    pub clusters: Vec<ClusterSpec>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("vpak overflow")?;
        if end > self.bytes.len() {
            return Err(format!("vpak truncated at {} (need {})", self.pos, n));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u16()? as usize;
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|e| format!("vpak utf8: {e}"))
    }
}

impl ValleyPack {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut r = Reader { bytes: &raw, pos: 0 };
        let magic = r.take(8)?;
        let compressed = if magic == b"VALPAK02" {
            true
        } else if magic == b"VALPAK01" {
            false
        } else {
            return Err("invalid valley.vpak magic".into());
        };
        let cat_len = r.u32()? as usize;
        let catalogue = r.take(cat_len)?.to_vec();

        let rec_cnt = r.u32()? as usize;
        let mut records = BTreeMap::new();
        for _ in 0..rec_cnt {
            let digest = r.u64()?;
            let len = r.u32()? as usize;
            let slice = r.take(len)?;
            let data = if compressed {
                lz4_flex::decompress_size_prepended(slice)
                    .map_err(|e| format!("vpak lz4 record {digest}: {e}"))?
            } else {
                slice.to_vec()
            };
            records.insert(digest, data);
        }

        let clip_cnt = r.u32()? as usize;
        let mut clips = Vec::with_capacity(clip_cnt);
        for _ in 0..clip_cnt {
            let name = r.string()?;
            let len_ticks = r.u32()?;
            clips.push((name, len_ticks));
        }

        let cl_cnt = r.u32()? as usize;
        let mut clusters = Vec::with_capacity(cl_cnt);
        for _ in 0..cl_cnt {
            let center = [r.f32()?, r.f32()?, r.f32()?];
            let radius = r.f32()?;
            let lod1_err = r.f32()?;
            let material = r.i32()?;
            let translucency = r.f32()?;
            let lod0 = r.string()?;
            let lod1 = r.string()?;
            clusters.push(ClusterSpec {
                center,
                radius,
                lod1_err,
                material,
                translucency,
                lod0,
                lod1,
            });
        }

        Ok(Self {
            catalogue,
            records,
            clips,
            clusters,
        })
    }
}
