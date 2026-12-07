//! Exact3 Alpine Valley iOS runtime (`staticlib` + `rlib`).
//!
//! Zero asset baking code is linked on iOS — `valley.vpak` is pre-baked on macOS
//! and uploaded directly to Metal via `exact-gpu-wgpu`.

pub mod cluster_lod;
pub mod day_cycle;
pub mod sky;
pub mod vpak;
pub mod water;
pub mod world;

use crate::day_cycle::DayCycle;
use crate::sky::NightSkyCloudsPass;
use crate::water::{DecimaWaterParams, DecimaWaterPass};
use exact_game_3d::{EnvironmentMap, Material, ModelAssets, Shadows, Shape, Solids};
use exact_game_asset::Shelf;
use exact_game_core::{Identity, Settings, Sim, Size, View, ViewId};
use exact_game_post::Post;
use exact_game_render_core::{PassTarget, Renderer, ScheduledPass};
use exact_game_upscale::{
    invert_mat4, BilinearPass, CameraMotionPass, ComputePassHandles, EdrToneMapPass,
    FilmicToneMapPass, Fsr3FrameBindings, Fsr3Params, Fsr3Pass, Fsr3PipelineHandles,
    HistoryTracker, JitterFrame, QualityPreset, ToneMapGrading, UpscaleConfig,
};
use exact_gpu_device::{
    BindGroup, Capabilities, Command, Device, Format, Frame, Handle, Kind, PresentTarget,
    ReplyBody, SampleCount, Size as GpuSize, SubmissionId, SurfaceId, Texture, TextureDesc,
    TextureUsage, TextureView,
};
use exact_gpu_wgpu::{WgpuDevice, WindowColor, Windows};
use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::ptr::NonNull;
use std::time::Instant;
use vpak::ValleyPack;
use world::{compute_audio_telemetry, populate_living_valley, LivingValley, ValleyState, WATER_Y};

const T_MV: usize = 0;
const T_HIST_A: usize = 1;
const T_HIST_B: usize = 2;
const T_DILATED_MV: usize = 3;
const T_DILATED_DEPTH_A: usize = 4;
const T_DILATED_DEPTH_B: usize = 5;
const T_UPSCALED_HDR: usize = 6;
const T_FINAL_OUT: usize = 7;
const T_WATER_COL: usize = 8;
const T_REACT: usize = 9;
const T_SKY_COL: usize = 10;
const T_DUMMY: usize = 11;
const TARGET_COUNT: usize = 12;

struct DynamicTargets {
    render_size: [u32; 2],
    display_size: [u32; 2],
    tex: [Handle<Texture>; TARGET_COUNT],
    view: [Handle<TextureView>; TARGET_COUNT],
    generation: u32,
}

impl DynamicTargets {
    fn create(
        render_size: [u32; 2],
        display_size: [u32; 2],
        edr_output: bool,
        generation: u32,
        commands: &mut Vec<Command>,
    ) -> Self {
        let mut tex = [Handle::new(0, 0); TARGET_COUNT];
        let mut view = [Handle::new(0, 0); TARGET_COUNT];
        let r = GpuSize {
            width: render_size[0],
            height: render_size[1],
        };
        let d = GpuSize {
            width: display_size[0],
            height: display_size[1],
        };
        let rw = TextureUsage::TEXTURE_BINDING | TextureUsage::STORAGE_BINDING;
        let rw_copy = rw | TextureUsage::COPY_SRC;
        let out_format = if edr_output {
            Format::Rgba16Float
        } else {
            Format::Rgba8Unorm
        };
        let specs: [(usize, GpuSize, Format, TextureUsage); TARGET_COUNT] = [
            (T_MV, r, Format::Rgba16Float, rw),
            (T_HIST_A, d, Format::Rgba16Float, rw_copy),
            (T_HIST_B, d, Format::Rgba16Float, rw_copy),
            (T_DILATED_MV, r, Format::Rgba16Float, rw),
            (T_DILATED_DEPTH_A, r, Format::R32Float, rw),
            (T_DILATED_DEPTH_B, r, Format::R32Float, rw),
            (T_UPSCALED_HDR, d, Format::Rgba16Float, rw_copy),
            (
                T_FINAL_OUT,
                d,
                out_format,
                rw_copy | TextureUsage::RENDER_ATTACHMENT,
            ),
            (T_WATER_COL, r, Format::Rgba16Float, rw_copy),
            (T_REACT, r, Format::Rgba8Unorm, rw),
            (T_SKY_COL, r, Format::Rgba16Float, rw),
            (
                T_DUMMY,
                GpuSize { width: 4, height: 4 },
                Format::Rgba8Unorm,
                TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            ),
        ];
        let base = 0x9000 + (generation.saturating_sub(1)) * 16;
        for (slot, size, format, usage) in specs {
            let th = Handle::new(base + slot as u32, 1);
            let vh = Handle::new(base + slot as u32, 1);
            commands.push(Command::CreateTexture(
                th,
                TextureDesc {
                    size,
                    format,
                    usage,
                    samples: SampleCount::One,
                    layers: 0,
                },
            ));
            commands.push(Command::CreateTextureView(vh, th));
            tex[slot] = th;
            view[slot] = vh;
        }
        Self {
            render_size,
            display_size,
            tex,
            view,
            generation,
        }
    }

    fn destroy(&self, commands: &mut Vec<Command>) {
        for slot in 0..TARGET_COUNT {
            commands.push(Command::Destroy(
                exact_gpu_device::Kind::TextureView,
                Handle::new(self.view[slot].index, self.view[slot].generation),
            ));
            commands.push(Command::Destroy(
                exact_gpu_device::Kind::Texture,
                Handle::new(self.tex[slot].index, self.tex[slot].generation),
            ));
        }
    }
}

fn compute_handles(base: u32) -> ComputePassHandles {
    ComputePassHandles {
        shader: Handle::new(base, 1),
        bgl: Handle::new(base, 1),
        pl: Handle::new(base, 1),
        pipeline: Handle::new(base, 1),
        params_buffer: Handle::new(base, 1),
    }
}

fn fsr3_handles(base: u32) -> Fsr3PipelineHandles {
    Fsr3PipelineHandles {
        prepare_shader: Handle::new(base, 1),
        prepare_bgl: Handle::new(base, 1),
        prepare_pl: Handle::new(base, 1),
        prepare_pipeline: Handle::new(base, 1),
        accumulate_shader: Handle::new(base + 1, 1),
        accumulate_bgl: Handle::new(base + 1, 1),
        accumulate_pl: Handle::new(base + 1, 1),
        accumulate_pipeline: Handle::new(base + 1, 1),
        rcas_shader: Handle::new(base + 2, 1),
        rcas_bgl: Handle::new(base + 2, 1),
        rcas_pl: Handle::new(base + 2, 1),
        rcas_pipeline: Handle::new(base + 2, 1),
        params_buffer: Handle::new(base, 1),
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ValleyFrameTelemetry {
    pub hour: f32,
    pub river_dist_m: f32,
    pub river_pan: f32,
    pub wind_gust: f32,
    pub altitude_m: f32,
    pub day_factor: f32,
    pub night_factor: f32,
    pub frame_ms: f32,
    pub cam_pos: [f32; 3],
    pub cam_forward: [f32; 3],
    pub cam_up: [f32; 3],
    pub move_speed: f32,
    pub river_pos: [f32; 3],
    pub bird_pos: [f32; 3],
    pub bird_vel: [f32; 3],
    pub deer_pos: [f32; 3],
    pub wind_dir: [f32; 2],
    pub river_occlusion: f32,
    pub flying: bool,
    pub bird_is_songbird: bool,
    pub bird_flapping: bool,
    pub deer_walking: bool,
    pub deer_state: u8,
    pub ready: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpscaleMode {
    Fsr3,
    Bilinear,
    Native,
}

/// Output display transfer mode: 8-bit sRGB SDR (`FilmicToneMapPass`) or linear extended-dynamic-range
/// float16 (`EdrToneMapPass` with peak display headroom multiplier >= 1.0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OutputMode {
    Sdr,
    Edr { headroom: f32 },
}

const STARTUP_UPLOAD_CHUNK_BYTES: u32 = 16 * 1024 * 1024;
const STREAM_FRAME_UPLOAD_BUDGET_BYTES: u32 = 8 * 1024 * 1024;

/// Persistent compute bind groups reused across frames until render/display targets change.
/// Eliminates per-frame `CreateBindGroup`/`Destroy` churn and `ResourceTable::retired` growth.
struct CachedPassBindGroups {
    color_view: Handle<TextureView>,
    depth_view: Handle<TextureView>,
    targets_gen: u32,
    sky_bg: Handle<BindGroup>,
    water_bg: Handle<BindGroup>,
    cam_mv_bg: Option<Handle<BindGroup>>,
    bilinear_bg: Option<Handle<BindGroup>>,
    /// Two ping-pong FSR3 bind-group triples: `[0]` for `hist_flip == false`, `[1]` for `true`.
    fsr3_bgs: Option<[[Handle<BindGroup>; 3]; 2]>,
    tonemap_bg: Handle<BindGroup>,
}

impl CachedPassBindGroups {
    fn destroy(&self, commands: &mut Vec<Command>) {
        let mut drop_bg = |h: Handle<BindGroup>| {
            commands.push(Command::Destroy(
                Kind::BindGroup,
                Handle::new(h.index, h.generation),
            ));
        };
        drop_bg(self.sky_bg);
        drop_bg(self.water_bg);
        if let Some(h) = self.cam_mv_bg {
            drop_bg(h);
        }
        if let Some(h) = self.bilinear_bg {
            drop_bg(h);
        }
        if let Some(sets) = self.fsr3_bgs {
            for set in sets {
                for h in set {
                    drop_bg(h);
                }
            }
        }
        drop_bg(self.tonemap_bg);
    }
}

pub struct ValleyEngine {
    gpu: WgpuDevice,
    sim: Sim,
    view: View,
    renderer: Renderer,
    anim_assets: exact_game_3d::ModelAssets<exact_game_3d::Animated>,
    pack: Option<ValleyPack>,
    pending_groups: VecDeque<&'static str>,
    arrival: Option<exact_game_3d::ModelArrival<exact_game_3d::Animated>>,
    sky_pass: NightSkyCloudsPass,
    water_pass: DecimaWaterPass,
    cam_mv: CameraMotionPass,
    bilinear: BilinearPass,
    fsr3: Fsr3Pass,
    tonemap: Option<FilmicToneMapPass>,
    edr_tonemap: Option<EdrToneMapPass>,
    output_mode: OutputMode,
    upscale_mode: UpscaleMode,
    targets: DynamicTargets,
    cached_bgs: Option<CachedPassBindGroups>,
    next_bg_index: u32,
    history: HistoryTracker,
    prev_vp: [f32; 16],
    hist_flip: bool,
    frame_index: u32,
    submission_id: u64,
    windowed: bool,
    smooth_ms: f32,
    accum_sec: f32,
    pending_reset: bool,
    last_pass_times: Vec<(u32, Option<u64>)>,
    pub state: ValleyState,
}

fn begin_asset_group(
    assets: &exact_game_3d::ModelAssets<exact_game_3d::Animated>,
    pack: &ValleyPack,
    group_name: &str,
    budget: u32,
) -> Result<Option<exact_game_3d::ModelArrival<exact_game_3d::Animated>>, String> {
    let mut arrival = match assets.group(group_name, budget) {
        Ok(a) => a,
        // Backward compatibility: legacy single-group vpaks only define "start".
        Err(_) if group_name != "start" => return Ok(None),
        Err(e) => return Err(format!("assets.group({group_name}): {e:?}")),
    };
    loop {
        let waiting: Vec<u64> = arrival.wanted().collect();
        if waiting.is_empty() {
            break;
        }
        for digest in waiting {
            let bytes = pack
                .record_bytes(digest)?
                .ok_or_else(|| format!("missing record digest {digest} for group {group_name}"))?;
            arrival
                .record(digest, bytes)
                .map_err(|e| format!("arrival.record({group_name}): {e:?}"))?;
        }
    }
    Ok(Some(arrival))
}

impl ValleyEngine {
    pub fn new(
        vpak_path: &Path,
        ibl_path: &Path,
        display_size: [u32; 2],
        gpu: WgpuDevice,
        windowed: bool,
    ) -> Result<Self, String> {
        Self::new_with_options(
            vpak_path,
            ibl_path,
            display_size,
            gpu,
            windowed,
            UpscaleMode::Fsr3,
            OutputMode::Sdr,
        )
    }

    pub fn new_with_mode(
        vpak_path: &Path,
        ibl_path: &Path,
        display_size: [u32; 2],
        gpu: WgpuDevice,
        windowed: bool,
        upscale_mode: UpscaleMode,
    ) -> Result<Self, String> {
        Self::new_with_options(
            vpak_path,
            ibl_path,
            display_size,
            gpu,
            windowed,
            upscale_mode,
            OutputMode::Sdr,
        )
    }

    pub fn new_with_options(
        vpak_path: &Path,
        ibl_path: &Path,
        display_size: [u32; 2],
        gpu: WgpuDevice,
        windowed: bool,
        upscale_mode: UpscaleMode,
        output_mode: OutputMode,
    ) -> Result<Self, String> {
        let t_load = Instant::now();
        let pack = ValleyPack::load(vpak_path)?;
        eprintln!(
            "VALLEY: indexed vpak ({} records) in {:.0}ms",
            pack.record_count(),
            t_load.elapsed().as_secs_f64() * 1000.0
        );
        let ibl_bytes = std::fs::read(ibl_path).map_err(|e| format!("read ibl: {e}"))?;
        let env_map = EnvironmentMap::from_bytes(&ibl_bytes).map_err(|e| format!("ibl: {e:?}"))?;

        let assets = ModelAssets::new(Shelf::default(), &pack.catalogue)
            .map_err(|e| format!("ModelAssets::new: {e:?}"))?;
        let mut solids = Solids::new();
        solids.cull();
        solids.effects();
        solids.translucency();
        solids.dither_discard(false);
        solids.ibl(env_map);
        solids.mip_lod_bias(-0.45);
        solids.anisotropy(4);
        solids.shape(Shape::sphere(1.0, 8));
        solids.material(Material::new([1.0, 0.72, 0.16]).emissive([135_000.0, 52_000.0, 4_200.0]));
        solids.shadows(Shadows::new().cascades(1).size(768).distance(28.0));

        // Opt-in GPU skeletal animation (6 deer + 10 birds)
        let (solids, anim_state) = solids
            .animated_models(assets, 64, 512)
            .map_err(|e| format!("animated_models: {e}"))?;

        let mut renderer = Renderer::new(Capabilities::TEXTURE_COMPRESSION_ASTC, 1, 1);
        renderer.layer_bound(u32::MAX);
        renderer.add(solids);
        renderer.add(Post::builtins().lit());

        let initial_state = ValleyState {
            display_size,
            ..ValleyState::default()
        };
        let mut sim = Sim::new::<LivingValley>(initial_state, 1, Identity::default())
            .map_err(|e| format!("Sim::new: {e:?}"))?;
        populate_living_valley(&mut sim, &pack.clusters, &pack.clips);

        let anim_assets = anim_state.assets().clone();
        let mut gpu = gpu;
        let mut submission_id: u64 = 0;

        // Upload all baked asset groups ("start", "forest", "undergrowth") in bounded 16 MB
        // chunks before presenting frame 0 so no placeholder cuboids are ever visible on launch.
        for group_name in ["start", "forest", "undergrowth"] {
            if let Some(mut arr) = begin_asset_group(
                &anim_assets,
                &pack,
                group_name,
                STARTUP_UPLOAD_CHUNK_BYTES,
            )? {
                loop {
                    let done = arr
                        .step(&mut renderer)
                        .map_err(|e| format!("arrival.step({group_name}): {e:?}"))?;
                    let upload = renderer.upload();
                    if !upload.commands.is_empty() {
                        submission_id += 1;
                        gpu.submit(SubmissionId(submission_id), &upload);
                        wait_committed(&mut gpu, false, None);
                    }
                    if done {
                        break;
                    }
                }
            }
        }
        // Compressed vpak is no longer needed once all GPU asset groups are resident.
        drop(pack);
        let pending_arrival = None;
        let pending_groups = VecDeque::new();
        let pack_holder = None;

        let mut view = View::new(
            ViewId(0),
            Size {
                width: display_size[0] as f32,
                height: display_size[1] as f32,
            },
            1.0,
        )
        .lit();

        let preset = match upscale_mode {
            UpscaleMode::Native => QualityPreset::Native,
            UpscaleMode::Fsr3 | UpscaleMode::Bilinear => QualityPreset::Quality,
        };
        let cfg = UpscaleConfig::new(display_size, preset);
        let rsize = cfg
            .resolve()
            .map_err(|e| format!("resolve: {e:?}"))?
            .render_size;

        let is_edr = matches!(output_mode, OutputMode::Edr { .. });
        let mut setup = Frame {
            commands: Vec::new(),
            bytes: Vec::new(),
        };
        let sky_h = compute_handles(8980);
        NightSkyCloudsPass::emit_setup(sky_h, &mut setup.commands, &mut setup.bytes);
        let water_h = compute_handles(8990);
        DecimaWaterPass::emit_setup(water_h, &mut setup.commands, &mut setup.bytes);
        let mv_h = compute_handles(9000);
        CameraMotionPass::emit_setup(mv_h, &mut setup.commands, &mut setup.bytes);
        let bi_h = compute_handles(9100);
        BilinearPass::emit_setup(bi_h, &mut setup.commands, &mut setup.bytes);
        let (tonemap, edr_tonemap) = if is_edr {
            let edr_h = compute_handles(9200);
            EdrToneMapPass::emit_setup(edr_h, &mut setup.commands, &mut setup.bytes);
            (None, Some(EdrToneMapPass::new(edr_h)))
        } else {
            let tm_h = compute_handles(9200);
            FilmicToneMapPass::emit_setup(tm_h, &mut setup.commands, &mut setup.bytes);
            (Some(FilmicToneMapPass::new(tm_h)), None)
        };
        let fsr_h = fsr3_handles(9400);
        Fsr3Pass::emit_setup(fsr_h, &mut setup.commands, &mut setup.bytes);

        let targets = DynamicTargets::create(rsize, display_size, is_edr, 1, &mut setup.commands);
        let fsr3 = Fsr3Pass::new(
            fsr_h,
            Handle::new(0x8210, 1),
            Handle::new(0x8211, 1),
            Handle::new(0x8212, 1),
            targets.view[T_DILATED_DEPTH_A],
            targets.view[T_DILATED_MV],
            targets.view[T_DILATED_DEPTH_B],
            targets.view[T_HIST_B],
        );

        submission_id += 1;
        gpu.submit(SubmissionId(submission_id), &setup);
        wait_committed(&mut gpu, false, None);
        eprintln!(
            "VALLEY: engine ready in {:.0}ms (display={}x{}, render={}x{})",
            t_load.elapsed().as_secs_f64() * 1000.0,
            display_size[0],
            display_size[1],
            rsize[0],
            rsize[1]
        );

        renderer.advance(&mut sim, &mut [&mut view], 1, &Settings::default());
        let prev_vp = renderer.view_matrix(&sim, &view, 1.0);

        Ok(Self {
            gpu,
            sim,
            view,
            renderer,
            anim_assets,
            pack: pack_holder,
            pending_groups,
            arrival: pending_arrival,
            sky_pass: NightSkyCloudsPass::new(sky_h),
            water_pass: DecimaWaterPass::new(water_h),
            cam_mv: CameraMotionPass::new(mv_h),
            bilinear: BilinearPass::new(bi_h),
            fsr3,
            tonemap,
            edr_tonemap,
            output_mode,
            upscale_mode,
            targets,
            cached_bgs: None,
            next_bg_index: 0x4000_0000,
            history: HistoryTracker::default(),
            prev_vp,
            hist_flip: false,
            frame_index: 0,
            submission_id,
            windowed,
            smooth_ms: 16.6,
            accum_sec: 0.0,
            pending_reset: true,
            last_pass_times: Vec::new(),
            state: initial_state,
        })
    }

    /// Returns the most recent hardware GPU pass timings (`(pass_id, Option<nanos>)`) collected
    /// when `Capabilities::TIMESTAMP_QUERIES` is enabled on the `WgpuDevice`.
    pub fn last_pass_times(&self) -> &[(u32, Option<u64>)] {
        &self.last_pass_times
    }

    /// Polls the GPU briefly to drain any asynchronous `PassTime` replies from the latest frame.
    pub fn drain_pass_times(&mut self) -> &[(u32, Option<u64>)] {
        let deadline = Instant::now() + std::time::Duration::from_millis(500);
        while self.last_pass_times.is_empty() && Instant::now() < deadline {
            for reply in self.gpu.poll() {
                if let ReplyBody::PassTime { pass, nanos } = reply.body {
                    self.last_pass_times.push((pass, nanos));
                }
            }
            if self.last_pass_times.is_empty() {
                std::thread::yield_now();
            }
        }
        &self.last_pass_times
    }

    /// Returns `true` once all progressive asset groups (`start`, `forest`, `undergrowth`) are
    /// uploaded to the GPU and the compressed `valley.vpak` backing buffer has been freed.
    pub fn streaming_complete(&self) -> bool {
        self.arrival.is_none() && self.pending_groups.is_empty()
    }

    /// Updates the display EDR peak headroom multiplier (clamped to `1.0..=16.0`) when running in
    /// [`OutputMode::Edr`].
    pub fn set_edr_headroom(&mut self, headroom: f32) {
        if let OutputMode::Edr { headroom: h } = &mut self.output_mode
            && headroom.is_finite()
        {
            *h = headroom.clamp(1.0, 16.0);
        }
    }

    pub fn teleport_eye(&mut self, eye: [f32; 3], yaw: f32, pitch: f32, flying: bool) {
        self.state.eye = eye;
        self.state.vel = [0.0; 3];
        self.state.yaw = yaw;
        self.state.pitch = pitch;
        self.state.flying = flying;
        self.pending_reset = true;
        self.sim.edit(|world| {
            let mut s = world.resource_mut::<ValleyState>();
            s.eye = eye;
            s.vel = [0.0; 3];
            s.yaw = yaw;
            s.pitch = pitch;
            s.flying = flying;
        });
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.clamp(64, 4096);
        let h = height.clamp(64, 4096);
        if [w, h] == self.targets.display_size {
            return;
        }
        let preset = match self.upscale_mode {
            UpscaleMode::Native => QualityPreset::Native,
            UpscaleMode::Fsr3 | UpscaleMode::Bilinear => QualityPreset::Quality,
        };
        let cfg = UpscaleConfig::new([w, h], preset);
        let rsize = cfg.resolve().unwrap().render_size;
        let is_edr = matches!(self.output_mode, OutputMode::Edr { .. });
        let mut frame = Frame {
            commands: Vec::new(),
            bytes: Vec::new(),
        };
        if let Some(bg) = self.cached_bgs.take() {
            bg.destroy(&mut frame.commands);
        }
        self.targets.destroy(&mut frame.commands);
        let next_gen = self.targets.generation + 1;
        self.targets = DynamicTargets::create(rsize, [w, h], is_edr, next_gen, &mut frame.commands);
        self.submission_id += 1;
        self.gpu.submit(SubmissionId(self.submission_id), &frame);
        let _ = wait_committed(&mut self.gpu, false, None);
        if self.windowed {
            let _ = self.gpu.resize(
                SurfaceId(0),
                GpuSize {
                    width: w,
                    height: h,
                },
            );
        }
        // Keep Fsr3Pass bound to all freshly created DynamicTargets after resize
        self.fsr3 = Fsr3Pass::new(
            fsr3_handles(9400),
            Handle::new(0x8210, 1),
            Handle::new(0x8211, 1),
            Handle::new(0x8212, 1),
            self.targets.view[T_DILATED_DEPTH_A],
            self.targets.view[T_DILATED_MV],
            self.targets.view[T_DILATED_DEPTH_B],
            self.targets.view[T_HIST_B],
        );
        self.view.resize(
            Size {
                width: w as f32,
                height: h as f32,
            },
            1.0,
        );
        self.state.display_size = [w, h];
        self.pending_reset = true;
    }

    pub fn render_step(
        &mut self,
        dt_sec: f32,
        readback_ldr: bool,
    ) -> (ValleyFrameTelemetry, Option<Vec<u8>>) {
        let t0 = Instant::now();
        // Stream next bounded chunk (8 MB/frame) of baked GPU assets across progressive groups
        // ("start" -> "forest" -> "undergrowth") and free compressed vpak RAM once resident.
        if let Some(arr) = &mut self.arrival
            && arr.step(&mut self.renderer).unwrap_or(true)
        {
            self.arrival = None;
        }
        if self.arrival.is_none() && !self.pending_groups.is_empty() {
            while let Some(next_group) = self.pending_groups.pop_front() {
                if let Some(pack_ref) = &self.pack {
                    match begin_asset_group(
                        &self.anim_assets,
                        pack_ref,
                        next_group,
                        STREAM_FRAME_UPLOAD_BUDGET_BYTES,
                    ) {
                        Ok(Some(arr)) => {
                            self.arrival = Some(arr);
                            break;
                        }
                        Ok(None) => continue,
                        Err(e) => {
                            diag_log(&format!("VALLEY_STREAM_GROUP_ERR ({next_group}): {e}"));
                        }
                    }
                }
            }
            if self.arrival.is_none() && self.pending_groups.is_empty() && self.pack.is_some() {
                self.pack = None;
                eprintln!(
                    "VALLEY: all progressive GPU asset groups resident at frame {}",
                    self.frame_index
                );
            }
        } else if self.arrival.is_none() && self.pack.is_some() {
            self.pack = None;
            eprintln!(
                "VALLEY: all progressive GPU asset groups resident at frame {}",
                self.frame_index
            );
        }
        let clamped_dt = dt_sec.clamp(0.0, 0.1);
        self.accum_sec += clamped_dt;

        let incoming = self.state;
        self.sim.edit(|world| {
            let mut s = world.resource_mut::<ValleyState>();
            s.yaw = incoming.yaw;
            s.pitch = incoming.pitch;
            s.gyro_yaw = incoming.gyro_yaw;
            s.gyro_pitch = incoming.gyro_pitch;
            s.move_fwd = incoming.move_fwd;
            s.move_right = incoming.move_right;
            s.move_up = incoming.move_up;
            s.flying = incoming.flying;
            s.hour = incoming.hour;
            s.time_paused = incoming.time_paused;
            s.display_size = incoming.display_size;
        });

        let mut steps = 0u32;
        while self.accum_sec >= 1.0 / 60.0 && steps < 4 {
            self.renderer
                .advance(&mut self.sim, &mut [&mut self.view], 1, &Settings::default());
            self.accum_sec -= 1.0 / 60.0;
            steps += 1;
        }
        if steps == 0 {
            self.renderer
                .advance(&mut self.sim, &mut [&mut self.view], 0, &Settings::default());
        }

        self.sim.edit(|world| {
            self.state = *world.resource::<ValleyState>();
        });

        let rsize = self.targets.render_size;
        let dsize = self.targets.display_size;
        let light = DayCycle::evaluate(self.state.hour);
        let pre_exposure = exact_game_core::math::powf(2.0, light.exposure_stops);
        let preset = match self.upscale_mode {
            UpscaleMode::Native => QualityPreset::Native,
            UpscaleMode::Fsr3 | UpscaleMode::Bilinear => QualityPreset::Quality,
        };
        let mut cfg = UpscaleConfig::new(dsize, preset);
        cfg.pre_exposure = pre_exposure;
        let scale = cfg.resolve().expect("valid UpscaleConfig");

        let curr_vp = self.renderer.view_matrix(&self.sim, &self.view, 1.0);
        let curr_inv_vp = invert_mat4(&curr_vp).expect("invertible view_proj");
        let (_hist_idx, decision) = self
            .history
            .next_frame(rsize, dsize, false, self.pending_reset);
        self.pending_reset = false;
        let reset = decision.should_reset();
        let jitter = match self.upscale_mode {
            UpscaleMode::Fsr3 => JitterFrame::for_frame(self.frame_index, &scale),
            UpscaleMode::Bilinear | UpscaleMode::Native => JitterFrame {
                jitter_px: [0.0, 0.0],
                jitter_ndc: [0.0, 0.0],
                frame_index: 0,
                phase_count: 1,
            },
        };
        let scene_vp = jitter.apply_to_vp(&curr_vp);

        let passes = [
            ScheduledPass::depth_only()
                .named("upscale.depth")
                .target(PassTarget::Depth("upscale.depth", rsize))
                .camera(scene_vp),
            ScheduledPass::color()
                .named("upscale.color")
                .target(PassTarget::Linear("upscale.color", rsize))
                .depth_from(PassTarget::Depth("upscale.depth", rsize))
                .camera(scene_vp),
        ];

        if self.frame_index < 2 {
            eprintln!("VALLEY: begin frame {} ({}x{})", self.frame_index, dsize[0], dsize[1]);
        }
        let mut frame = self.renderer.frame_lit_scheduled(
            &self.sim,
            &self.view,
            1.0,
            PresentTarget::SharedTexture(self.targets.tex[T_DUMMY]),
            &passes,
        );
        if matches!(frame.commands.last(), Some(Command::Present { .. })) {
            frame.commands.pop();
        }
        let color_view = self
            .renderer
            .pass_target_view(ViewId(0), "upscale.color")
            .expect("upscale.color view");
        let depth_view = self
            .renderer
            .pass_target_view(ViewId(0), "upscale.depth")
            .expect("upscale.depth view");

        let need_rebuild_bgs = match &self.cached_bgs {
            Some(c) => {
                c.color_view != color_view
                    || c.depth_view != depth_view
                    || c.targets_gen != self.targets.generation
            }
            None => true,
        };
        if need_rebuild_bgs {
            if let Some(old) = self.cached_bgs.take() {
                old.destroy(&mut frame.commands);
            }
            let mut alloc_bg = || {
                let h = Handle::new(self.next_bg_index, 1);
                self.next_bg_index = self.next_bg_index.wrapping_add(1);
                h
            };
            let sky_bg = alloc_bg();
            self.sky_pass.emit_create_bind_group(
                sky_bg,
                color_view,
                depth_view,
                self.targets.view[T_SKY_COL],
                &mut frame.commands,
            );
            let water_bg = alloc_bg();
            self.water_pass.emit_create_bind_group(
                water_bg,
                self.targets.view[T_SKY_COL],
                depth_view,
                self.targets.view[T_WATER_COL],
                self.targets.view[T_REACT],
                &mut frame.commands,
            );
            let (cam_mv_bg, bilinear_bg, fsr3_bgs, tonemap_src_view) = match self.upscale_mode {
                UpscaleMode::Native => (None, None, None, self.targets.view[T_WATER_COL]),
                UpscaleMode::Bilinear => {
                    let bi = alloc_bg();
                    self.bilinear.emit_create_bind_group(
                        bi,
                        self.targets.view[T_WATER_COL],
                        self.targets.view[T_UPSCALED_HDR],
                        &mut frame.commands,
                    );
                    (None, Some(bi), None, self.targets.view[T_UPSCALED_HDR])
                }
                UpscaleMode::Fsr3 => {
                    let mv = alloc_bg();
                    self.cam_mv.emit_create_bind_group(
                        mv,
                        depth_view,
                        self.targets.view[T_MV],
                        &mut frame.commands,
                    );
                    let set0 = [alloc_bg(), alloc_bg(), alloc_bg()];
                    let set1 = [alloc_bg(), alloc_bg(), alloc_bg()];
                    for (flip, set) in [(false, set0), (true, set1)] {
                        let (hist_in, hist_out, prev_depth, curr_dilated_depth) = if flip {
                            (
                                self.targets.view[T_HIST_B],
                                self.targets.view[T_HIST_A],
                                self.targets.view[T_DILATED_DEPTH_B],
                                self.targets.view[T_DILATED_DEPTH_A],
                            )
                        } else {
                            (
                                self.targets.view[T_HIST_A],
                                self.targets.view[T_HIST_B],
                                self.targets.view[T_DILATED_DEPTH_A],
                                self.targets.view[T_DILATED_DEPTH_B],
                            )
                        };
                        self.fsr3.emit_create_bind_groups(
                            &Fsr3FrameBindings {
                                prepare_bg: set[0],
                                accumulate_bg: set[1],
                                rcas_bg: set[2],
                                color: self.targets.view[T_WATER_COL],
                                depth: depth_view,
                                motion: self.targets.view[T_MV],
                                reactive: self.targets.view[T_REACT],
                                prev_depth,
                                dilated_mv: self.targets.view[T_DILATED_MV],
                                dilated_depth: curr_dilated_depth,
                                history_in: hist_in,
                                history_out: hist_out,
                                sharpened_out: self.targets.view[T_UPSCALED_HDR],
                            },
                            &mut frame.commands,
                        );
                    }
                    (
                        Some(mv),
                        None,
                        Some([set0, set1]),
                        self.targets.view[T_UPSCALED_HDR],
                    )
                }
            };
            let tonemap_bg = alloc_bg();
            match self.output_mode {
                OutputMode::Sdr => {
                    self.tonemap
                        .as_ref()
                        .expect("SDR FilmicToneMapPass")
                        .emit_create_bind_group(
                            tonemap_bg,
                            tonemap_src_view,
                            self.targets.view[T_FINAL_OUT],
                            &mut frame.commands,
                        );
                }
                OutputMode::Edr { .. } => {
                    self.edr_tonemap
                        .as_ref()
                        .expect("EDR EdrToneMapPass")
                        .emit_create_bind_group(
                            tonemap_bg,
                            tonemap_src_view,
                            self.targets.view[T_FINAL_OUT],
                            &mut frame.commands,
                        );
                }
            }
            self.cached_bgs = Some(CachedPassBindGroups {
                color_view,
                depth_view,
                targets_gen: self.targets.generation,
                sky_bg,
                water_bg,
                cam_mv_bg,
                bilinear_bg,
                fsr3_bgs,
                tonemap_bg,
            });
        }
        let bgs = self.cached_bgs.as_ref().expect("cached pass bind groups");

        // 1. 24-hour painterly volumetric sky + 3-plane aerial perspective
        let sky_params = DayCycle::to_sky_params(
            &light,
            curr_inv_vp,
            self.state.eye,
            self.state.time_sec,
            self.state.wind_offset,
            rsize,
            jitter.jitter_ndc,
        );
        self.sky_pass
            .emit_dispatch_atmosphere_bound(
                &sky_params,
                bgs.sky_bg,
                color_view,
                depth_view,
                self.targets.view[T_SKY_COL],
                898,
                &mut frame.commands,
                &mut frame.bytes,
            )
            .unwrap();

        // 2. Depth-aware optical alpine river + glistening wet stones + reactive mask
        let toward_light = if light.sun_vis > 0.25 {
            light.sun_dir
        } else {
            light.moon_dir
        };
        let night_amt = (1.0 - light.sun_vis).clamp(0.0, 1.0);
        let water_params = DecimaWaterParams {
            curr_inv_vp,
            curr_vp,
            eye_pos: self.state.eye,
            water_level: WATER_Y,
            sun_dir_toward_sun: toward_light,
            time_sec: self.state.time_sec,
            sun_color: [
                light.key_color[0] * light.key_lux * 0.78,
                light.key_color[1] * light.key_lux * 0.78,
                light.key_color[2] * light.key_lux * 0.78,
            ],
            dusk: night_amt * 0.85,
            sky_zenith: [
                light.sky_zenith[0] * 0.9,
                light.sky_zenith[1] * 0.9,
                light.sky_zenith[2] * 0.9,
            ],
            pre_exposure,
            sky_horizon: [
                light.sky_horizon[0] * 0.55,
                light.sky_horizon[1] * 0.55,
                light.sky_horizon[2] * 0.55,
            ],
            fog_density: 0.0018,
            render_size: rsize,
            jitter_ndc: jitter.jitter_ndc,
        };
        self.water_pass
            .emit_dispatch_bound(
                &water_params,
                bgs.water_bg,
                self.targets.view[T_SKY_COL],
                depth_view,
                self.targets.view[T_WATER_COL],
                self.targets.view[T_REACT],
                899,
                &mut frame.commands,
                &mut frame.bytes,
            )
            .unwrap();

        // 3. Upscaling pass (FSR 3.1 + RCAS, Bilinear baseline, or direct Native 1:1)
        let tonemap_src = match self.upscale_mode {
            UpscaleMode::Native => self.targets.view[T_WATER_COL],
            UpscaleMode::Bilinear => {
                self.bilinear
                    .emit_dispatch_bound(
                        rsize,
                        dsize,
                        bgs.bilinear_bg.expect("bilinear_bg"),
                        self.targets.view[T_WATER_COL],
                        self.targets.view[T_UPSCALED_HDR],
                        901,
                        &mut frame.commands,
                        &mut frame.bytes,
                    )
                    .unwrap();
                self.targets.view[T_UPSCALED_HDR]
            }
            UpscaleMode::Fsr3 => {
                self.cam_mv
                    .emit_dispatch_bound(
                        rsize,
                        jitter.jitter_ndc,
                        &curr_inv_vp,
                        &self.prev_vp,
                        reset,
                        bgs.cam_mv_bg.expect("cam_mv_bg"),
                        depth_view,
                        self.targets.view[T_MV],
                        900,
                        &mut frame.commands,
                        &mut frame.bytes,
                    )
                    .unwrap();

                let (hist_in, hist_out, prev_depth, curr_dilated_depth) = if self.hist_flip {
                    (
                        self.targets.view[T_HIST_B],
                        self.targets.view[T_HIST_A],
                        self.targets.view[T_DILATED_DEPTH_B],
                        self.targets.view[T_DILATED_DEPTH_A],
                    )
                } else {
                    (
                        self.targets.view[T_HIST_A],
                        self.targets.view[T_HIST_B],
                        self.targets.view[T_DILATED_DEPTH_A],
                        self.targets.view[T_DILATED_DEPTH_B],
                    )
                };
                let fsr_set = bgs.fsr3_bgs.expect("fsr3_bgs")[usize::from(self.hist_flip)];
                let fsr_params = Fsr3Params::new(
                    rsize,
                    dsize,
                    jitter.jitter_px,
                    pre_exposure,
                    0.26,
                    reset,
                );
                self.fsr3
                    .emit_dispatch_bound(
                        &fsr_params,
                        &Fsr3FrameBindings {
                            prepare_bg: fsr_set[0],
                            accumulate_bg: fsr_set[1],
                            rcas_bg: fsr_set[2],
                            color: self.targets.view[T_WATER_COL],
                            depth: depth_view,
                            motion: self.targets.view[T_MV],
                            reactive: self.targets.view[T_REACT],
                            prev_depth,
                            dilated_mv: self.targets.view[T_DILATED_MV],
                            dilated_depth: curr_dilated_depth,
                            history_in: hist_in,
                            history_out: hist_out,
                            sharpened_out: self.targets.view[T_UPSCALED_HDR],
                        },
                        901,
                        &mut frame.commands,
                        &mut frame.bytes,
                    )
                    .unwrap();
                self.targets.view[T_UPSCALED_HDR]
            }
        };

        // 4. Painterly Filmic tone mapping (SDR sRGB8) or Extended Dynamic Range (EDR float16)
        let grading = ToneMapGrading::painterly();
        match self.output_mode {
            OutputMode::Sdr => {
                self.tonemap
                    .as_ref()
                    .expect("SDR FilmicToneMapPass")
                    .emit_dispatch_graded_bound(
                        dsize,
                        light.exposure_stops,
                        &grading,
                        bgs.tonemap_bg,
                        tonemap_src,
                        self.targets.view[T_FINAL_OUT],
                        910,
                        &mut frame.commands,
                        &mut frame.bytes,
                    )
                    .unwrap();
            }
            OutputMode::Edr { headroom } => {
                self.edr_tonemap
                    .as_ref()
                    .expect("EDR EdrToneMapPass")
                    .emit_dispatch_graded_bound(
                        dsize,
                        light.exposure_stops,
                        headroom.clamp(1.0, 16.0),
                        &grading,
                        bgs.tonemap_bg,
                        tonemap_src,
                        self.targets.view[T_FINAL_OUT],
                        910,
                        &mut frame.commands,
                        &mut frame.bytes,
                    )
                    .unwrap();
            }
        }

        if self.windowed {
            frame.commands.push(Command::Present {
                target: PresentTarget::Surface {
                    surface: SurfaceId(0),
                    texture: self.targets.tex[T_FINAL_OUT],
                },
            });
        }
        if readback_ldr {
            frame.commands.push(Command::ReadTexture {
                texture: self.targets.tex[T_FINAL_OUT],
                into: 1,
            });
        }

        self.submission_id += 1;
        if self.frame_index < 2 {
            eprintln!("VALLEY: submitting frame {} ({} cmds, {} bytes)", self.frame_index, frame.commands.len(), frame.bytes.len());
        }
        self.gpu.submit(SubmissionId(self.submission_id), &frame);
        if self.frame_index < 2 {
            eprintln!("VALLEY: submitted frame {} in {:.1}ms", self.frame_index, t0.elapsed().as_secs_f32() * 1000.0);
        }

        self.last_pass_times.clear();
        let ldr_bytes = if readback_ldr {
            wait_committed(&mut self.gpu, true, Some(&mut self.last_pass_times))
        } else {
            for reply in self.gpu.poll() {
                match reply.body {
                    ReplyBody::PassTime { pass, nanos } => {
                        self.last_pass_times.push((pass, nanos));
                    }
                    ReplyBody::Refused(r) => diag_log(&format!("VALLEY_GPU_REFUSED: {r:?}")),
                    ReplyBody::Fault {
                        command_index,
                        reason,
                    } => diag_log(&format!("VALLEY_GPU_FAULT cmd={command_index:?}: {reason}")),
                    _ => {}
                }
            }
            None
        };

        self.prev_vp = curr_vp;
        self.hist_flip = !self.hist_flip;
        self.frame_index = self.frame_index.wrapping_add(1);

        let dt_ms = t0.elapsed().as_secs_f32() * 1000.0;
        if self.frame_index < 3 {
            eprintln!(
                "VALLEY: frame {} rendered in {:.1}ms (size {}x{}, render {}x{})",
                self.frame_index, dt_ms, dsize[0], dsize[1], rsize[0], rsize[1]
            );
        }
        self.smooth_ms = self.smooth_ms * 0.90 + dt_ms * 0.10;

        let spatial = compute_audio_telemetry(&self.state);
        let telem = ValleyFrameTelemetry {
            hour: self.state.hour,
            river_dist_m: spatial.river_dist,
            river_pan: spatial.river_pan,
            wind_gust: self.state.wind_gust,
            altitude_m: spatial.altitude,
            day_factor: spatial.day_factor,
            night_factor: spatial.night_factor,
            frame_ms: self.smooth_ms,
            cam_pos: spatial.cam_pos,
            cam_forward: spatial.cam_forward,
            cam_up: spatial.cam_up,
            move_speed: spatial.move_speed,
            river_pos: spatial.river_pos,
            bird_pos: self.state.nearest_bird_pos,
            bird_vel: self.state.nearest_bird_vel,
            deer_pos: self.state.nearest_deer_pos,
            wind_dir: self.state.wind_dir,
            river_occlusion: spatial.river_occlusion,
            flying: self.state.flying,
            bird_is_songbird: self.state.nearest_bird_songbird,
            bird_flapping: self.state.nearest_bird_flapping,
            deer_walking: self.state.nearest_deer_walking,
            deer_state: self.state.nearest_deer_state,
            ready: self.streaming_complete() && self.frame_index >= 2,
        };
        (telem, ldr_bytes)
    }
}

fn diag_log(msg: &str) {
    eprintln!("{msg}");
}

fn wait_committed(
    gpu: &mut WgpuDevice,
    expect_readback: bool,
    mut pass_times: Option<&mut Vec<(u32, Option<u64>)>>,
) -> Option<Vec<u8>> {
    let deadline = Instant::now() + std::time::Duration::from_secs(20);
    let mut committed = false;
    let mut readback = None;
    loop {
        for reply in gpu.poll() {
            match reply.body {
                ReplyBody::Committed => committed = true,
                ReplyBody::Readback { id: 1, bytes, .. } => readback = Some(bytes),
                ReplyBody::Refused(refusal) => {
                    diag_log(&format!("VALLEY_GPU_REFUSED: {refusal:?}"));
                    committed = true;
                }
                ReplyBody::Fault {
                    command_index,
                    reason,
                } => {
                    diag_log(&format!("VALLEY_GPU_FAULT cmd={command_index:?}: {reason}"));
                    committed = true;
                }
                ReplyBody::PassTime { pass, nanos } => {
                    if let Some(out) = pass_times.as_deref_mut() {
                        out.push((pass, nanos));
                    }
                }
                ReplyBody::PipelineReady(..) => {}
                other => {
                    diag_log(&format!("VALLEY_GPU_OTHER: {other:?}"));
                }
            }
        }
        if committed && (!expect_readback || readback.is_some()) {
            return readback;
        }
        if Instant::now() >= deadline {
            diag_log("VALLEY_GPU_TIMEOUT waiting for commit");
            return readback;
        }
        std::thread::yield_now();
    }
}

// --- Safe UIKit raw-window-handle wrapper for iOS CAMetalLayer / UIView ---
struct UiKitTarget(NonNull<c_void>);

unsafe impl Send for UiKitTarget {}
unsafe impl Sync for UiKitTarget {}

impl raw_window_handle::HasWindowHandle for UiKitTarget {
    fn window_handle(
        &self,
    ) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
        let handle = raw_window_handle::UiKitWindowHandle::new(self.0);
        Ok(unsafe { raw_window_handle::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl raw_window_handle::HasDisplayHandle for UiKitTarget {
    fn display_handle(
        &self,
    ) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
        let handle = raw_window_handle::UiKitDisplayHandle::new();
        Ok(unsafe { raw_window_handle::DisplayHandle::borrow_raw(handle.into()) })
    }
}

pub struct ValleyGpu {
    gpu: WgpuDevice,
}

pub struct ValleyHandle {
    engine: ValleyEngine,
}

/// # Safety
/// `ui_view` must be a valid UIKit `UIView` pointer (`__bridge void *`) on the main UI thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_create_gpu_uikit(
    ui_view: *mut c_void,
    width: u32,
    height: u32,
) -> *mut ValleyGpu {
    let Some(view_nn) = NonNull::new(ui_view) else {
        return std::ptr::null_mut();
    };
    let w = width.clamp(64, 4096);
    let h = height.clamp(64, 4096);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let windows = Windows::new();
        let surface = match windows.surface(UiKitTarget(view_nn)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("valley_create_gpu_uikit: surface error: {e}");
                return std::ptr::null_mut();
            }
        };
        let size = GpuSize {
            width: w,
            height: h,
        };
        let gpu_res = match pollster::block_on(WgpuDevice::for_window_color(
            surface,
            SurfaceId(0),
            size,
            Capabilities::TEXTURE_COMPRESSION_ASTC,
            WindowColor::Hdr,
        )) {
            Ok(gpu) => Ok(gpu),
            Err((hdr_err, surface)) => {
                eprintln!(
                    "valley_create_gpu_uikit: HDR surface unavailable ({hdr_err}), falling back to SDR"
                );
                pollster::block_on(WgpuDevice::for_window_color(
                    *surface,
                    SurfaceId(0),
                    size,
                    Capabilities::TEXTURE_COMPRESSION_ASTC,
                    WindowColor::Sdr,
                ))
            }
        };
        match gpu_res {
            Ok(mut gpu) => {
                // Enable triple buffering (latency 2 -> maximumDrawableCount = 3 on Metal)
                // so CPU frame encoding overlaps GPU execution on 120 Hz ProMotion displays.
                if let Err(e) = gpu.set_window_frame_latency(SurfaceId(0), 2) {
                    eprintln!("valley_create_gpu_uikit: triple buffering unavailable ({e})");
                }
                Box::into_raw(Box::new(ValleyGpu { gpu }))
            }
            Err((e, _)) => {
                eprintln!("valley_create_gpu_uikit: WgpuDevice::for_window_color error: {e}");
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        eprintln!("valley_create_gpu_uikit: caught panic during GPU initialization");
        std::ptr::null_mut()
    })
}

/// # Safety
/// `gpu` must be null or a pointer previously returned by [`valley_create_gpu_uikit`] not yet consumed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_destroy_gpu(gpu: *mut ValleyGpu) {
    if !gpu.is_null() {
        let mut g = unsafe { Box::from_raw(gpu) };
        let _ = g.gpu.take_window(SurfaceId(0));
    }
}

/// # Safety
/// `gpu` must be a pointer returned by [`valley_create_gpu_uikit`]; `vpak_path` and `ibl_path`
/// must be valid null-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_create_from_gpu(
    gpu: *mut ValleyGpu,
    vpak_path: *const c_char,
    ibl_path: *const c_char,
    width: u32,
    height: u32,
) -> *mut ValleyHandle {
    if gpu.is_null() || vpak_path.is_null() || ibl_path.is_null() {
        if !gpu.is_null() {
            unsafe { valley_destroy_gpu(gpu) };
        }
        return std::ptr::null_mut();
    }
    let gpu_box = unsafe { Box::from_raw(gpu) };
    let vpak = match unsafe { CStr::from_ptr(vpak_path) }.to_str() {
        Ok(s) => s.to_owned(),
        Err(_) => return std::ptr::null_mut(),
    };
    let ibl = match unsafe { CStr::from_ptr(ibl_path) }.to_str() {
        Ok(s) => s.to_owned(),
        Err(_) => return std::ptr::null_mut(),
    };
    let w = width.clamp(64, 4096);
    let h = height.clamp(64, 4096);
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let output_mode = if gpu_box.gpu.window_is_hdr(SurfaceId(0)) {
            eprintln!("VALLEY: live OLED EDR surface active (Rgba16Float)");
            OutputMode::Edr { headroom: 1.0 }
        } else {
            eprintln!("VALLEY: SDR surface active (Rgba8Unorm)");
            OutputMode::Sdr
        };
        match ValleyEngine::new_with_options(
            Path::new(&vpak),
            Path::new(&ibl),
            [w, h],
            gpu_box.gpu,
            true,
            UpscaleMode::Fsr3,
            output_mode,
        ) {
            Ok(engine) => Box::into_raw(Box::new(ValleyHandle { engine })),
            Err(e) => {
                eprintln!("valley_create_from_gpu: ValleyEngine::new_with_options error: {e}");
                std::ptr::null_mut()
            }
        }
    }));
    res.unwrap_or_else(|_| {
        eprintln!("valley_create_from_gpu: caught panic during ValleyEngine::new");
        std::ptr::null_mut()
    })
}

/// # Safety
/// `ui_view` must be a valid UIKit `UIView` pointer on the main thread; `vpak_path` and `ibl_path`
/// must be valid null-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_create_uikit(
    ui_view: *mut c_void,
    vpak_path: *const c_char,
    ibl_path: *const c_char,
    width: u32,
    height: u32,
) -> *mut ValleyHandle {
    let gpu = unsafe { valley_create_gpu_uikit(ui_view, width, height) };
    if gpu.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { valley_create_from_gpu(gpu, vpak_path, ibl_path, width, height) }
}

/// # Safety
/// `handle` must be null or a valid handle returned by [`valley_create_from_gpu`] / [`valley_create_uikit`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_resize(handle: *mut ValleyHandle, width: u32, height: u32) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.resize(width, height);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`; `out_telemetry` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_frame(
    handle: *mut ValleyHandle,
    dt_sec: f32,
    out_telemetry: *mut ValleyFrameTelemetry,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        let (telem, _) = h.engine.render_step(dt_sec, false);
        if let Some(out) = unsafe { out_telemetry.as_mut() } {
            *out = telem;
        }
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_look_delta(handle: *mut ValleyHandle, dyaw: f32, dpitch: f32) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.state.yaw -= dyaw;
        h.engine.state.pitch = (h.engine.state.pitch - dpitch).clamp(-1.32, 1.32);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_move(
    handle: *mut ValleyHandle,
    forward: f32,
    right: f32,
    up: f32,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.state.move_fwd = forward.clamp(-1.0, 1.0);
        h.engine.state.move_right = right.clamp(-1.0, 1.0);
        h.engine.state.move_up = up.clamp(-1.0, 1.0);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_fly(handle: *mut ValleyHandle, flying: bool) {
    if let Some(h) = unsafe { handle.as_mut() } {
        let was = h.engine.state.flying;
        h.engine.state.flying = flying;
        if flying && !was {
            h.engine.state.vel[1] = 5.5;
        }
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_hour(handle: *mut ValleyHandle, hour: f32) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.state.hour = hour.rem_euclid(24.0);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_time_paused(handle: *mut ValleyHandle, paused: bool) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.state.time_paused = paused;
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_gyro(
    handle: *mut ValleyHandle,
    yaw_offset: f32,
    pitch_offset: f32,
) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.state.gyro_yaw = yaw_offset.clamp(-0.65, 0.65);
        h.engine.state.gyro_pitch = pitch_offset.clamp(-0.45, 0.45);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_set_edr_headroom(handle: *mut ValleyHandle, headroom: f32) {
    if let Some(h) = unsafe { handle.as_mut() } {
        h.engine.set_edr_headroom(headroom);
    }
}

/// # Safety
/// `handle` must be null or a valid `ValleyHandle` not yet destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn valley_destroy(handle: *mut ValleyHandle) {
    if !handle.is_null() {
        let mut h = unsafe { Box::from_raw(handle) };
        let _ = h.engine.gpu.take_window(SurfaceId(0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_cycle_is_finite_across_all_24_hours_including_solar_noon() {
        for step in 0..=480 {
            let hour = (step as f32) * 0.05;
            let l = DayCycle::evaluate(hour);
            for v in l
                .key_dir
                .into_iter()
                .chain(l.sun_dir)
                .chain(l.moon_dir)
                .chain(l.sky_zenith)
                .chain(l.sky_horizon)
                .chain([l.key_lux, l.exposure_stops, l.sun_vis, l.moon_vis])
            {
                assert!(v.is_finite(), "non-finite DayLighting at hour={hour}: {v}");
            }
        }
    }
}
