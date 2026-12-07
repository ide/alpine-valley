//! 24-hour volumetric sky, sun/moon/stars, clouds, and layered aerial-perspective pass.
//!
//! Runs at `render_size` in linear HDR immediately before [`crate::DecimaWaterPass`] so
//! screen-space river reflections automatically mirror the sun, cratered moon, stars,
//! and sculpted volumetric clouds across all 24 hours.

use exact_game_upscale::{ComputePassHandles, UpscaleError, MAX_DIMENSION, SUPPORT_WORKGROUP_SIZE};
use exact_gpu_device::{
    BindGroup, Binding, BindingKind, BindingLayout, BindingResource, BufferDesc, BufferUsage,
    Capabilities, Command, ComputePassDesc, ComputePipelineDesc, Handle, Kind, Stages, TextureView,
};

pub const NIGHT_SKY_ENTRY: &str = "night_sky_main";

/// 24-hour painterly sky + sun/moon/stars + 3D raymarched volumetric clouds +
/// 3-plane layered aerial perspective compute shader (`render_size`).
pub const NIGHT_SKY_SHADER: &str = r#"
struct SkyAtmosphereUniforms {
    curr_inv_vp: mat4x4<f32>,
    eye_pos: vec4<f32>,        // xyz = camera world pos, w = time_sec
    moon_dir: vec4<f32>,       // xyz = normalized dir TOWARD moon, w = moon_vis (0..1)
    sun_dir: vec4<f32>,        // xyz = normalized dir TOWARD sun, w = sun_vis (0..1)
    sun_color: vec4<f32>,      // xyz = sun tint, w = cloud_coverage (0..1)
    sky_zenith: vec4<f32>,     // xyz = zenith cd/m2, w = star_vis (0..1)
    sky_mid: vec4<f32>,        // xyz = mid-sky cd/m2, w = wind_offset_x
    sky_horizon: vec4<f32>,    // xyz = horizon cd/m2, w = wind_offset_z
    cloud_lit: vec4<f32>,      // xyz = direct cloud radiance, w = blend_amount (0=passthrough, 1=full)
    cloud_amb_top: vec4<f32>,  // xyz = upper cloud ambient, w = unused
    cloud_amb_bot: vec4<f32>,  // xyz = underside cloud ambient, w = unused
    valley_mist: vec4<f32>,    // xyz = valley mist cd/m2, w = strength
    mountain_haze: vec4<f32>,  // xyz = distant peak haze cd/m2, w = strength
    scene_tint: vec4<f32>,     // xyz = subtle shadow/midtone enrichment, w = unused
    render_size: vec2<u32>,
    jitter_ndc: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: SkyAtmosphereUniforms;
@group(0) @binding(1) var color_in: texture_2d<f32>;
@group(0) @binding(2) var depth_in: texture_depth_2d;
@group(0) @binding(3) var color_out: texture_storage_2d<rgba16float, write>;

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + vec3<f32>(33.33));
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn fbm_cloud(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var a = 0.54;
    var q = p;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        v += a * noise3(q);
        q = q * 2.07 + vec3<f32>(17.1, 9.3, 13.7);
        a *= 0.48;
    }
    return v;
}

fn fbm_cloud_detail(p: vec3<f32>) -> f32 {
    let n0 = noise3(p);
    let n1 = noise3(p * 2.09 + vec3<f32>(11.3, 5.7, 19.1));
    return n0 * 0.67 + n1 * 0.33;
}

fn cloud_density(pos: vec3<f32>, t: f32, coverage: f32) -> f32 {
    let h_norm = clamp((pos.y - 1350.0) / 1650.0, 0.0, 1.0);
    let height_grad = smoothstep(0.0, 0.22, h_norm) * smoothstep(1.0, 0.42, h_norm);
    if (height_grad <= 0.001) {
        return 0.0;
    }
    let wind = vec3<f32>(t * 14.0 + params.sky_mid.w, 0.0, t * 7.0 + params.sky_horizon.w);
    let p_base = (pos + wind) * 0.00038;
    let base = fbm_cloud(p_base);
    let thresh = mix(0.66, 0.40, coverage);
    if (base < thresh - 0.16) {
        return 0.0;
    }
    let detail = fbm_cloud_detail(p_base * 2.85 + vec3<f32>(4.2, -1.7, 8.9));
    let shape = base * 0.78 + detail * 0.22;
    return smoothstep(thresh, thresh + 0.24, shape) * height_grad;
}

fn cloud_density_cheap(pos: vec3<f32>, t: f32, coverage: f32) -> f32 {
    let h_norm = clamp((pos.y - 1350.0) / 1650.0, 0.0, 1.0);
    let height_grad = smoothstep(0.0, 0.22, h_norm) * smoothstep(1.0, 0.42, h_norm);
    if (height_grad <= 0.001) {
        return 0.0;
    }
    let wind = vec3<f32>(t * 14.0 + params.sky_mid.w, 0.0, t * 7.0 + params.sky_horizon.w);
    let base = fbm_cloud((pos + wind) * 0.00038);
    let thresh = mix(0.66, 0.40, coverage);
    return smoothstep(thresh, thresh + 0.24, base) * height_grad;
}

fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_t, 1e-4);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

fn star_layer(dir: vec3<f32>, scale: f32, density: f32, t: f32) -> vec3<f32> {
    let p = dir * scale;
    let cell = floor(p);
    let f = fract(p) - vec3<f32>(0.5);
    let h = hash33(cell);
    if (h.x < density) {
        return vec3<f32>(0.0);
    }
    let offset = (h - vec3<f32>(0.5)) * 0.56;
    let d = length(f - offset);
    let radius = mix(0.095, 0.165, fract(h.y * 19.3));
    let core = exp(-(d * d) / max(radius * radius * 0.34, 1e-5));
    let mag = pow(fract(h.z * 31.7), 2.2);
    let twinkle = 0.80 + 0.20 * sin(t * (1.8 + h.y * 3.2) + h.z * 62.8);
    let temp = fract(h.x * 73.1);
    var tint = vec3<f32>(0.76, 0.88, 1.0);
    if (temp > 0.72) {
        tint = vec3<f32>(1.0, 0.86, 0.64);
    } else if (temp > 0.38) {
        tint = vec3<f32>(0.96, 0.98, 1.0);
    }
    return tint * (core * (0.45 + 3.4 * mag) * twinkle);
}

fn milky_way(dir: vec3<f32>) -> vec3<f32> {
    let gal_axis = normalize(vec3<f32>(0.68, -0.52, -0.52));
    let band = exp(-pow(dot(dir, gal_axis) * 3.8, 2.0));
    let n1 = fbm_cloud(dir * 5.8 + vec3<f32>(2.1, 4.7, 1.3));
    let n2 = fbm_cloud(dir * 13.5 + vec3<f32>(8.3, 1.2, 5.4));
    let dust_rift = smoothstep(0.24, 0.68, n1) * (1.0 - 0.64 * smoothstep(0.38, 0.64, n2));
    let glow = band * dust_rift * smoothstep(0.02, 0.20, dir.y);
    let col = mix(vec3<f32>(0.32, 0.58, 1.0), vec3<f32>(0.80, 0.60, 0.98), n2);
    return col * (glow * 3600.0);
}

fn render_sun(dir: vec3<f32>, sun_dir: vec3<f32>, sun_tint: vec3<f32>, sun_vis: f32) -> vec3<f32> {
    if (sun_vis <= 0.001) {
        return vec3<f32>(0.0);
    }
    let cos_t = dot(dir, sun_dir);
    let ang = acos(clamp(cos_t, -1.0, 1.0));
    let disc = 1.0 - smoothstep(0.018, 0.028, ang);
    let inner_glow = exp(-ang * 14.0) * 34000.0;
    let wide_glow = exp(-ang * 3.2) * 8500.0;
    return sun_tint * ((disc * 140000.0 + inner_glow + wide_glow) * sun_vis);
}

fn render_moon(dir: vec3<f32>, moon_dir: vec3<f32>, moon_vis: f32) -> vec3<f32> {
    if (moon_vis <= 0.001) {
        return vec3<f32>(0.0);
    }
    let cos_t = dot(dir, moon_dir);
    let ang = acos(clamp(cos_t, -1.0, 1.0));
    let moon_rad = 0.038;

    let corona = exp(-ang * 24.0) * 9500.0 + exp(-ang * 7.5) * 1550.0;
    let halo_col = vec3<f32>(0.54, 0.78, 1.0) * (corona * moon_vis);

    if (ang >= moon_rad * 1.15) {
        return halo_col;
    }

    let up_ref = vec3<f32>(0.0, 1.0, 0.0);
    let right = normalize(cross(up_ref, moon_dir));
    let up = normalize(cross(moon_dir, right));
    let local = vec2<f32>(dot(dir - moon_dir, right), dot(dir - moon_dir, up)) / moon_rad;
    let r2 = dot(local, local);
    let disc = 1.0 - smoothstep(0.93, 1.01, sqrt(r2));

    if (disc <= 0.001) {
        return halo_col;
    }
    let z = sqrt(max(1.0 - r2, 0.0));
    let sphere_n = vec3<f32>(local.x, local.y, z);
    let maria = fbm_cloud(sphere_n * 2.8 + vec3<f32>(1.4, -0.8, 2.2));
    let craters = fbm_cloud(sphere_n * 9.5 + vec3<f32>(4.7, 3.1, -1.9));
    let albedo = mix(0.38, 1.0, smoothstep(0.35, 0.65, maria)) * (0.82 + 0.28 * craters);
    let limb = pow(clamp(z, 0.0, 1.0), 0.42);
    let phase = smoothstep(-0.35, 0.45, dot(sphere_n, normalize(vec3<f32>(0.25, 0.18, 0.95))));
    let moon_surface = vec3<f32>(0.94, 0.97, 1.05) * (albedo * limb * (0.42 + 0.58 * phase) * 56000.0 * moon_vis);
    return halo_col + moon_surface * disc;
}

fn march_volumetric_clouds(dir: vec3<f32>, light_dir: vec3<f32>, t: f32, coverage: f32) -> vec4<f32> {
    if (dir.y < 0.025) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let y_bot = 1350.0;
    let y_top = 3000.0;
    let t0 = (y_bot - params.eye_pos.y) / dir.y;
    let t1 = (y_top - params.eye_pos.y) / dir.y;
    let max_t = min(t1, 26000.0);
    if (t0 >= max_t || t0 <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let steps = 7;
    let dt = (max_t - t0) / f32(steps);
    let dither = fract(sin(dot(dir.xz * 800.0, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    var cur_t = t0 + dt * dither;

    let cos_l = dot(dir, light_dir);
    let phase = mix(hg_phase(cos_l, 0.76), hg_phase(cos_l, -0.25), 0.26);

    var trans = 1.0;
    var light_accum = vec3<f32>(0.0);

    let lit_col = params.cloud_lit.rgb;
    let ambient_top = params.cloud_amb_top.rgb;
    let ambient_bot = params.cloud_amb_bot.rgb;

    for (var i: i32 = 0; i < steps; i = i + 1) {
        if (trans < 0.03) {
            break;
        }
        let pos = params.eye_pos.xyz + dir * cur_t;
        let d = cloud_density(pos, t, coverage);
        if (d > 0.004) {
            let d_s1 = cloud_density_cheap(pos + light_dir * 380.0, t, coverage);
            let shadow_od = d_s1 * 620.0 * 0.0022;
            let beer = exp(-shadow_od);
            let powder = 1.0 - exp(-d * 6.5);
            let direct = lit_col * (beer * (0.45 + 1.80 * phase * powder) + 0.16 * exp(-shadow_od * 0.25));

            let h_norm = clamp((pos.y - y_bot) / (y_top - y_bot), 0.0, 1.0);
            let amb = mix(ambient_bot, ambient_top, h_norm);

            let step_od = d * dt * 0.00145;
            let step_trans = exp(-step_od);
            let scatter = (direct + amb) * (1.0 - step_trans);
            light_accum += trans * scatter;
            trans *= step_trans;
        }
        cur_t += dt;
    }

    let horiz_fade = smoothstep(0.025, 0.14, dir.y);
    let alpha = (1.0 - trans) * horiz_fade;
    return vec4<f32>(light_accum * horiz_fade, alpha);
}

@compute @workgroup_size(8, 8, 1)
fn night_sky_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.render_size.x || gid.y >= params.render_size.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(params.render_size);
    let orig = clamp(textureLoad(color_in, p, 0).rgb, vec3<f32>(0.0), vec3<f32>(60000.0));
    let depth = textureLoad(depth_in, p, 0);
    let blend = clamp(params.cloud_lit.w, 0.0, 1.0);

    if (blend <= 0.001) {
        textureStore(color_out, p, vec4<f32>(orig, 1.0));
        return;
    }

    let ndc_jit = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ndc = ndc_jit - params.jitter_ndc;
    let moon_dir = normalize(params.moon_dir.xyz);
    let moon_vis = clamp(params.moon_dir.w, 0.0, 1.0);
    let sun_dir = normalize(params.sun_dir.xyz);
    let sun_vis = clamp(params.sun_dir.w, 0.0, 1.0);
    let star_vis = clamp(params.sky_zenith.w, 0.0, 1.0);
    let t = params.eye_pos.w;

    // Active dominant celestial direction for volumetric cloud scattering and horizon glow
    let active_dir = normalize(mix(moon_dir, sun_dir, smoothstep(0.15, 0.65, sun_vis)));

    // 1. Sky pixel: vibrant 24-hour gradient + stars/Milky Way + Moon + Sun + volumetric clouds
    if (depth <= 1e-6) {
        let far_h = params.curr_inv_vp * vec4<f32>(ndc.x, ndc.y, 0.0005, 1.0);
        let far_w = far_h.xyz / max(abs(far_h.w), 1e-6);
        let dir = normalize(far_w - params.eye_pos.xyz);

        let up = clamp(dir.y, 0.0, 1.0);
        var sky = mix(params.sky_horizon.rgb, params.sky_mid.rgb, smoothstep(0.0, 0.24, up));
        sky = mix(sky, params.sky_zenith.rgb, smoothstep(0.16, 0.64, up));

        // Azimuthal horizon glow concentrated toward the active sun or moon
        let az = max(
            dot(
                normalize(vec3<f32>(dir.x, 0.0, dir.z) + vec3<f32>(1e-5, 0.0, 0.0)),
                normalize(vec3<f32>(active_dir.x, 0.0, active_dir.z) + vec3<f32>(1e-5, 0.0, 0.0)),
            ),
            0.0,
        );
        sky += params.sky_horizon.rgb * (0.45 * pow(az, 4.0) * exp(-up * 7.5));

        if (star_vis > 0.005) {
            let stars_vis = smoothstep(0.01, 0.12, up) * star_vis;
            let stars = (
                star_layer(dir, 108.0, 0.915, t) * 1.8
                + star_layer(dir, 185.0, 0.925, t) * 1.2
                + star_layer(dir, 285.0, 0.940, t) * 0.75
            ) * 26000.0 * stars_vis;
            sky += (milky_way(dir) * star_vis) + stars;
        }

        sky += render_moon(dir, moon_dir, moon_vis);
        sky += render_sun(dir, sun_dir, params.sun_color.rgb, sun_vis);

        let clouds = march_volumetric_clouds(dir, active_dir, t, params.sun_color.w);
        sky = sky * (1.0 - clouds.a) + clouds.rgb;

        let out_col = clamp(mix(orig, sky, blend), vec3<f32>(0.0), vec3<f32>(60000.0));
        textureStore(color_out, p, vec4<f32>(out_col, 1.0));
        return;
    }

    // 2. Scene pixel: 3-plane painterly aerial perspective!
    //    - Foreground (0..20m): crystal clear, saturated, rich shadows
    //    - Valley floor mist (22..88m, low y): luminous atmospheric ribbon carving trees off mountains
    //    - Distant peaks (62..170m): airy lifted atmospheric color so dark conifer crowns pop cleanly
    let world_h = params.curr_inv_vp * vec4<f32>(ndc.x, ndc.y, depth, 1.0);
    let world_p = world_h.xyz / max(abs(world_h.w), 1e-6);
    let ray = world_p - params.eye_pos.xyz;
    let dist = length(ray);
    let dir = ray / max(dist, 1e-5);

    let forward_scatter = pow(max(dot(dir, active_dir), 0.0), 5.0);

    // Valley mist pools softly in the river basin behind midground pines (dist > 28m, y < 13m)
    let valley_d = max(dist - 28.0, 0.0);
    let basin_h = exp(-max(world_p.y + 0.5, 0.0) * 0.11);
    let mist_w = (1.0 - exp(-valley_d * 0.011)) * basin_h * params.valley_mist.w;
    let mist_col = params.valley_mist.rgb * (1.0 + 0.35 * forward_scatter);

    // Distant mountain atmospheric lift (begins gently past 64m so foreground/midground trees stay bold & crisp!)
    let peak_d = max(dist - 64.0, 0.0);
    let peak_h = 0.55 + 0.45 * smoothstep(8.0, 32.0, world_p.y);
    let peak_w = (1.0 - exp(-peak_d * 0.014)) * peak_h * params.mountain_haze.w;
    let peak_col = params.mountain_haze.rgb * (1.0 + 0.25 * forward_scatter);

    // Preserve hot emissive highlights (fireflies, direct sun specular) untouched by color tint
    let is_emissive = max(orig.r, max(orig.g, orig.b)) > 28000.0;
    let graded = select(orig * params.scene_tint.rgb, orig, is_emissive);

    // Apply luminous valley mist, then distant peak atmospheric separation
    var layered = mix(graded, mist_col, clamp(mist_w, 0.0, 0.46));
    layered = mix(layered, peak_col, clamp(peak_w, 0.0, 0.58));

    let out_col = clamp(mix(orig, layered, blend), vec3<f32>(0.0), vec3<f32>(60000.0));
    textureStore(color_out, p, vec4<f32>(out_col, 1.0));
}
"#;

/// Full 24-hour atmospheric sky, cloud, and layered aerial-perspective uniforms.
#[derive(Clone, Copy, Debug)]
pub struct SkyAtmosphereParams {
    pub curr_inv_vp: [f32; 16],
    pub eye_pos: [f32; 3],
    pub time_sec: f32,
    pub moon_dir: [f32; 3],
    pub moon_vis: f32,
    pub sun_dir: [f32; 3],
    pub sun_vis: f32,
    pub sun_color: [f32; 3],
    pub cloud_coverage: f32,
    pub sky_zenith: [f32; 3],
    pub star_vis: f32,
    pub sky_mid: [f32; 3],
    pub wind_offset_x: f32,
    pub sky_horizon: [f32; 3],
    pub wind_offset_z: f32,
    pub cloud_lit: [f32; 3],
    pub cloud_amb_top: [f32; 3],
    pub cloud_amb_bot: [f32; 3],
    pub valley_mist: [f32; 4],
    pub mountain_haze: [f32; 4],
    pub scene_tint: [f32; 3],
    pub render_size: [u32; 2],
    pub jitter_ndc: [f32; 2],
}

impl SkyAtmosphereParams {
    pub const BYTES: usize = 288;

    pub fn to_bytes(&self, blend_amount: f32) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        let mut o = 0usize;
        for f in self.curr_inv_vp {
            out[o..o + 4].copy_from_slice(&f.to_le_bytes());
            o += 4;
        }
        let vec4s = [
            [
                self.eye_pos[0],
                self.eye_pos[1],
                self.eye_pos[2],
                self.time_sec,
            ],
            [
                self.moon_dir[0],
                self.moon_dir[1],
                self.moon_dir[2],
                self.moon_vis,
            ],
            [
                self.sun_dir[0],
                self.sun_dir[1],
                self.sun_dir[2],
                self.sun_vis,
            ],
            [
                self.sun_color[0],
                self.sun_color[1],
                self.sun_color[2],
                self.cloud_coverage,
            ],
            [
                self.sky_zenith[0],
                self.sky_zenith[1],
                self.sky_zenith[2],
                self.star_vis,
            ],
            [
                self.sky_mid[0],
                self.sky_mid[1],
                self.sky_mid[2],
                self.wind_offset_x,
            ],
            [
                self.sky_horizon[0],
                self.sky_horizon[1],
                self.sky_horizon[2],
                self.wind_offset_z,
            ],
            [
                self.cloud_lit[0],
                self.cloud_lit[1],
                self.cloud_lit[2],
                blend_amount,
            ],
            [
                self.cloud_amb_top[0],
                self.cloud_amb_top[1],
                self.cloud_amb_top[2],
                0.0,
            ],
            [
                self.cloud_amb_bot[0],
                self.cloud_amb_bot[1],
                self.cloud_amb_bot[2],
                0.0,
            ],
            self.valley_mist,
            self.mountain_haze,
            [
                self.scene_tint[0],
                self.scene_tint[1],
                self.scene_tint[2],
                0.0,
            ],
        ];
        for v in vec4s {
            for f in v {
                out[o..o + 4].copy_from_slice(&f.to_le_bytes());
                o += 4;
            }
        }
        out[o..o + 4].copy_from_slice(&self.render_size[0].to_le_bytes());
        out[o + 4..o + 8].copy_from_slice(&self.render_size[1].to_le_bytes());
        out[o + 8..o + 12].copy_from_slice(&self.jitter_ndc[0].to_le_bytes());
        out[o + 12..o + 16].copy_from_slice(&self.jitter_ndc[1].to_le_bytes());
        out
    }

    pub fn from_night_params(p: &NightSkyParams) -> (Self, f32) {
        (
            Self {
                curr_inv_vp: p.curr_inv_vp,
                eye_pos: p.eye_pos,
                time_sec: p.time_sec,
                moon_dir: p.moon_dir,
                moon_vis: 1.0,
                sun_dir: [0.0, -1.0, 0.0],
                sun_vis: 0.0,
                sun_color: [0.0, 0.0, 0.0],
                cloud_coverage: p.cloud_coverage,
                sky_zenith: [26.0, 74.0, 290.0],
                star_vis: 1.0,
                sky_mid: [145.0, 395.0, 1_160.0],
                wind_offset_x: 0.0,
                sky_horizon: [920.0, 2_050.0, 4_100.0],
                wind_offset_z: 0.0,
                cloud_lit: [11_800.0, 14_200.0, 17_800.0],
                cloud_amb_top: [320.0, 680.0, 1_550.0],
                cloud_amb_bot: [34.0, 82.0, 240.0],
                valley_mist: [1_080.0, 2_380.0, 4_450.0, 0.56],
                mountain_haze: [1_220.0, 2_320.0, 4_850.0, 0.66],
                scene_tint: [0.92, 1.02, 1.12],
                render_size: p.render_size,
                jitter_ndc: p.jitter_ndc,
            },
            p.night_mix,
        )
    }
}

/// Legacy uniform parameters for [`NightSkyCloudsPass::emit_dispatch`].
#[derive(Clone, Copy, Debug)]
pub struct NightSkyParams {
    pub curr_inv_vp: [f32; 16],
    pub eye_pos: [f32; 3],
    pub time_sec: f32,
    pub moon_dir: [f32; 3],
    pub night_mix: f32,
    pub moon_color: [f32; 3],
    pub cloud_coverage: f32,
    pub render_size: [u32; 2],
    pub jitter_ndc: [f32; 2],
}

impl NightSkyParams {
    pub const BYTES: usize = SkyAtmosphereParams::BYTES;
}

/// Raymarched 24-hour volumetric clouds + atmospheric sky compute pass (`render_size`).
#[derive(Clone, Copy, Debug)]
pub struct NightSkyCloudsPass {
    handles: ComputePassHandles,
}

impl NightSkyCloudsPass {
    pub const fn new(handles: ComputePassHandles) -> Self {
        Self { handles }
    }

    pub fn emit_setup(
        handles: ComputePassHandles,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) {
        let src = push_bytes(bytes, NIGHT_SKY_SHADER.as_bytes());
        let entry = push_bytes(bytes, NIGHT_SKY_ENTRY.as_bytes());
        commands.push(Command::CreateShaderModule(
            handles.shader,
            src,
            Capabilities::default(),
        ));
        commands.push(Command::CreateBindGroupLayout(
            handles.bgl,
            vec![
                BindingLayout {
                    binding: 0,
                    visibility: Stages::Compute,
                    kind: BindingKind::Uniform,
                },
                BindingLayout {
                    binding: 1,
                    visibility: Stages::Compute,
                    kind: BindingKind::TextureUnfilterable,
                },
                BindingLayout {
                    binding: 2,
                    visibility: Stages::Compute,
                    kind: BindingKind::DepthTexture,
                },
                BindingLayout {
                    binding: 3,
                    visibility: Stages::Compute,
                    kind: BindingKind::StorageTextureWriteRgba16Float,
                },
            ],
        ));
        commands.push(Command::CreatePipelineLayout(handles.pl, vec![handles.bgl]));
        commands.push(Command::CreateComputePipeline(
            handles.pipeline,
            ComputePipelineDesc {
                layout: handles.pl,
                shader: handles.shader,
                entry,
            },
        ));
        commands.push(Command::CreateBuffer(
            handles.params_buffer,
            BufferDesc {
                size: SkyAtmosphereParams::BYTES as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            },
        ));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_dispatch(
        &self,
        params: &NightSkyParams,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        let (atmo, blend) = SkyAtmosphereParams::from_night_params(params);
        self.emit_dispatch_raw(
            &atmo, blend, bind_group, color_in, depth_in, color_out, pass_id, commands, bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_dispatch_atmosphere(
        &self,
        params: &SkyAtmosphereParams,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        self.emit_dispatch_raw(
            params, 1.0, bind_group, color_in, depth_in, color_out, pass_id, commands, bytes,
        )
    }

    /// Creates a persistent bind group for [`Self::emit_dispatch_atmosphere_bound`].
    pub fn emit_create_bind_group(
        &self,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        commands: &mut Vec<Command>,
    ) {
        commands.push(Command::CreateBindGroup(
            bind_group,
            self.handles.bgl,
            vec![
                Binding {
                    binding: 0,
                    resource: BindingResource::Buffer(
                        self.handles.params_buffer,
                        0,
                        SkyAtmosphereParams::BYTES as u64,
                    ),
                },
                Binding {
                    binding: 1,
                    resource: BindingResource::Texture(color_in),
                },
                Binding {
                    binding: 2,
                    resource: BindingResource::Texture(depth_in),
                },
                Binding {
                    binding: 3,
                    resource: BindingResource::Texture(color_out),
                },
            ],
        ));
    }

    /// Uploads sky atmosphere parameters and dispatches using a persistent `bind_group`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_dispatch_atmosphere_bound(
        &self,
        params: &SkyAtmosphereParams,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        let [w, h] = params.render_size;
        if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(UpscaleError::ZeroDimension([w, h]));
        }
        let range = push_bytes(bytes, &params.to_bytes(1.0));
        commands.push(Command::WriteBuffer {
            buffer: self.handles.params_buffer,
            offset: 0,
            bytes: range,
        });
        let [gx, gy] = [
            w.div_ceil(SUPPORT_WORKGROUP_SIZE[0]),
            h.div_ceil(SUPPORT_WORKGROUP_SIZE[1]),
        ];
        commands.push(Command::BeginComputePass(ComputePassDesc {
            reads: vec![color_in, depth_in],
            writes: vec![color_out],
            pass: pass_id,
        }));
        commands.push(Command::SetComputePipeline(self.handles.pipeline));
        commands.push(Command::SetComputeBindGroup(0, bind_group));
        commands.push(Command::DispatchWorkgroups(gx, gy, 1));
        commands.push(Command::EndComputePass);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_dispatch_raw(
        &self,
        params: &SkyAtmosphereParams,
        blend: f32,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        let [w, h] = params.render_size;
        if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(UpscaleError::ZeroDimension([w, h]));
        }
        let range = push_bytes(bytes, &params.to_bytes(blend));
        commands.push(Command::WriteBuffer {
            buffer: self.handles.params_buffer,
            offset: 0,
            bytes: range,
        });
        self.emit_create_bind_group(bind_group, color_in, depth_in, color_out, commands);
        let [gx, gy] = [
            w.div_ceil(SUPPORT_WORKGROUP_SIZE[0]),
            h.div_ceil(SUPPORT_WORKGROUP_SIZE[1]),
        ];
        commands.push(Command::BeginComputePass(ComputePassDesc {
            reads: vec![color_in, depth_in],
            writes: vec![color_out],
            pass: pass_id,
        }));
        commands.push(Command::SetComputePipeline(self.handles.pipeline));
        commands.push(Command::SetComputeBindGroup(0, bind_group));
        commands.push(Command::DispatchWorkgroups(gx, gy, 1));
        commands.push(Command::EndComputePass);
        commands.push(Command::Destroy(
            Kind::BindGroup,
            Handle::new(bind_group.index, bind_group.generation),
        ));
        Ok(())
    }
}

fn push_bytes(arena: &mut Vec<u8>, data: &[u8]) -> exact_gpu_device::ByteRange {
    let offset = arena.len() as u32;
    arena.extend_from_slice(data);
    exact_gpu_device::ByteRange {
        offset,
        length: data.len() as u32,
    }
}
