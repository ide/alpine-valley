//! Decima-inspired depth-aware optical alpine river water compute pass.
//!
//! Runs in linear HDR at `render_size` immediately before upscaling, reading the
//! opaque scene color (`Rgba16Float`) and reverse-Z depth (`Depth32Float`) to render:
//! - Wet darkened capillary rock/bank bands just above the waterline.
//! - Multi-octave downstream-aligned capillary & wind wave normals.
//! - Beer-Lambert depth-based optical absorption & refracted riverbed pebbles.
//! - Animated underwater solar caustics on submerged rocks and shallows.
//! - Screen-space raymarched reflections (SSR) of mountains, conifers, and clouds
//!   with smooth physical sky fallback and Schlick Fresnel (`F0 = 0.02`).
//! - Dual-lobe GGX sun specular sparkle glints.
//! - Depth-driven organic shoreline & boulder-collar whitewater foam.
//! - Per-pixel FSR 3.1 reactive mask output so animated ripples & sparkles never ghost.

use exact_game_upscale::{ComputePassHandles, UpscaleError, MAX_DIMENSION, SUPPORT_WORKGROUP_SIZE};
use exact_gpu_device::{
    BindGroup, Binding, BindingKind, BindingLayout, BindingResource, BufferDesc, BufferUsage,
    Capabilities, Command, ComputePassDesc, ComputePipelineDesc, Handle, Kind, Stages, TextureView,
};

pub const DECIMA_WATER_ENTRY: &str = "decima_water_main";

/// Depth-aware optical water compute shader (`render_size`).
pub const DECIMA_WATER_SHADER: &str = r#"
struct DecimaWaterParams {
    curr_inv_vp: mat4x4<f32>,
    curr_vp: mat4x4<f32>,
    eye_pos: vec4<f32>,      // xyz = camera world pos, w = water_level
    sun_dir: vec4<f32>,      // xyz = normalized dir TOWARD sun, w = time_sec
    sun_color: vec4<f32>,    // xyz = physical sun radiance, w = dusk (0..1)
    sky_zenith: vec4<f32>,   // xyz = zenith radiance, w = pre_exposure
    sky_horizon: vec4<f32>,  // xyz = horizon radiance, w = fog_density
    render_size: vec2<u32>,
    jitter_ndc: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: DecimaWaterParams;
@group(0) @binding(1) var color_in: texture_2d<f32>;
@group(0) @binding(2) var depth_in: texture_depth_2d;
@group(0) @binding(3) var color_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var react_out: texture_storage_2d<rgba8unorm, write>;

fn river_cx(z: f32) -> f32 {
    return 6.5 * sin(z * 0.048) + 3.0 * cos(z * 0.022 + 0.5);
}

fn river_cx_slope(z: f32) -> f32 {
    return 6.5 * 0.048 * cos(z * 0.048) - 3.0 * 0.022 * sin(z * 0.022 + 0.5);
}

fn river_hw(z: f32) -> f32 {
    return 4.5 + 1.4 * sin(z * 0.038 + 0.8);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + vec3<f32>(33.33));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm_foam(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.55;
    var q = p;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        v += a * value_noise(q);
        q = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * q + vec2<f32>(7.3, 4.1);
        a *= 0.48;
    }
    return v;
}

// Multi-octave domain-warped organic river & capillary ripple heightfield (zero regular sine stripes!).
fn wave_height(xz: vec2<f32>, t: f32) -> f32 {
    let slope = river_cx_slope(xz.y);
    let flow_dir = normalize(vec2<f32>(slope, 1.0));
    let perp = vec2<f32>(-flow_dir.y, flow_dir.x);
    let flow_uv = vec2<f32>(dot(xz, perp), dot(xz, flow_dir));

    // Domain warp breaks up any directional periodicity into realistic liquid turbulence
    let w1 = value_noise(flow_uv * 0.85 - vec2<f32>(0.0, t * 0.55));
    let w2 = value_noise(flow_uv * 1.45 + vec2<f32>(3.7, -t * 0.85));
    let warped = flow_uv + vec2<f32>(w1 - 0.5, w2 - 0.5) * 0.72;

    var h = 0.0;
    let r1 = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    let r2 = mat2x2<f32>(0.36, -0.93, 0.93, 0.36);
    h += 0.042 * (value_noise(warped * 1.35 - vec2<f32>(0.0, t * 0.95)) - 0.5);
    h += 0.026 * (value_noise((r1 * warped) * 2.75 - vec2<f32>(t * 0.45, t * 1.35)) - 0.5);
    h += 0.015 * (value_noise((r2 * warped) * 5.40 + vec2<f32>(t * 0.65, -t * 1.95)) - 0.5);
    h += 0.008 * (value_noise(warped * 10.8 + vec2<f32>(-t * 0.9, -t * 2.8)) - 0.5);
    h += 0.004 * (value_noise((r1 * warped) * 21.0 + vec2<f32>(t * 1.4, -t * 3.6)) - 0.5);
    return h;
}

fn wave_normal(xz: vec2<f32>, t: f32, dist: f32) -> vec3<f32> {
    let eps = 0.032;
    let hc = wave_height(xz, t);
    let hx = wave_height(xz + vec2<f32>(eps, 0.0), t);
    let hz = wave_height(xz + vec2<f32>(0.0, eps), t);
    // Crisp organic liquid ripples (smooth enough for clear SSR moon, cloud & mountain reflections!)
    let strength = mix(0.66, 0.24, clamp(dist / 95.0, 0.0, 1.0));
    let nx = -(hx - hc) / eps * strength;
    let nz = -(hz - hc) / eps * strength;
    return normalize(vec3<f32>(nx, 1.0, nz));
}

// Animated dual-layer underwater solar caustic pattern.
fn caustic_pattern(xz: vec2<f32>, t: f32) -> f32 {
    let p1 = xz * 1.65 + vec2<f32>(t * 0.42, -t * 0.68);
    let p2 = xz * 2.35 + vec2<f32>(-t * 0.55, -t * 0.48);
    let n1 = abs(value_noise(p1) * 2.0 - 1.0);
    let n2 = abs(value_noise(p2) * 2.0 - 1.0);
    let ridge = 1.0 - min(n1, n2);
    return pow(clamp(ridge, 0.0, 1.0), 4.5);
}

fn unproject_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc_jit = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let ndc = ndc_jit - params.jitter_ndc;
    let h = params.curr_inv_vp * vec4<f32>(ndc.x, ndc.y, depth, 1.0);
    return h.xyz / max(abs(h.w), 1e-6);
}

fn project_uv_depth(world: vec3<f32>) -> vec3<f32> {
    let clip = params.curr_vp * vec4<f32>(world, 1.0);
    if (clip.w <= 1e-4) {
        return vec3<f32>(-1.0, -1.0, -1.0);
    }
    let ndc = clip.xy / clip.w + params.jitter_ndc;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(uv.x, uv.y, clip.z / clip.w);
}

fn load_color_bilinear(uv: vec2<f32>, rsize: vec2<i32>) -> vec3<f32> {
    let pos = uv * vec2<f32>(rsize) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(pos));
    let f = fract(pos);
    let p00 = clamp(base, vec2<i32>(0), rsize - vec2<i32>(1));
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), rsize - vec2<i32>(1));
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), rsize - vec2<i32>(1));
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), rsize - vec2<i32>(1));
    let c00 = textureLoad(color_in, p00, 0).rgb;
    let c10 = textureLoad(color_in, p10, 0).rgb;
    let c01 = textureLoad(color_in, p01, 0).rgb;
    let c11 = textureLoad(color_in, p11, 0).rgb;
    return clamp(mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y), vec3<f32>(0.0), vec3<f32>(60000.0));
}

// Screen-space reflection raymarch against reverse-Z depth buffer (14 steps + 2 binary refinements).
// Reflects real snow-capped mountains, conifers, autumn trees, and 2K clouds!
fn trace_ssr(w_pos: vec3<f32>, refl_dir: vec3<f32>, rsize: vec2<i32>) -> vec4<f32> {
    let dir = normalize(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.012), refl_dir.z));
    var prev_t = 0.0;
    var step_len = 0.85;
    var t = 0.70;

    for (var i: i32 = 0; i < 14; i = i + 1) {
        let sample_w = w_pos + dir * t;
        let proj = project_uv_depth(sample_w);
        if (proj.x <= 0.005 || proj.x >= 0.995 || proj.y <= 0.005 || proj.y >= 0.995 || proj.z <= 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        let sc = clamp(vec2<i32>(proj.xy * vec2<f32>(rsize)), vec2<i32>(0), rsize - vec2<i32>(1));
        let scene_z = textureLoad(depth_in, sc, 0);
        // Reverse-Z: larger depth value = closer to camera.
        // A hit occurs when scene_z >= ray_z within a reasonable thickness tolerance.
        let thickness = max(0.0008, proj.z * 0.22);
        if (scene_z > 0.0 && scene_z >= proj.z && (scene_z - proj.z) < thickness) {
            // Binary refinement between prev_t and t for crisp silhouette alignment
            var lo = prev_t;
            var hi = t;
            var hit_uv = proj.xy;
            for (var r: i32 = 0; r < 2; r = r + 1) {
                let mid = 0.5 * (lo + hi);
                let mp = project_uv_depth(w_pos + dir * mid);
                let msc = clamp(vec2<i32>(mp.xy * vec2<f32>(rsize)), vec2<i32>(0), rsize - vec2<i32>(1));
                let mz = textureLoad(depth_in, msc, 0);
                if (mz >= mp.z && (mz - mp.z) < thickness) {
                    hi = mid;
                    hit_uv = mp.xy;
                } else {
                    lo = mid;
                }
            }
            let edge_fade = smoothstep(0.0, 0.08, hit_uv.x)
                * smoothstep(0.0, 0.08, 1.0 - hit_uv.x)
                * smoothstep(0.0, 0.10, hit_uv.y)
                * smoothstep(0.0, 0.08, 1.0 - hit_uv.y);
            let hit_col = load_color_bilinear(hit_uv, rsize);
            return vec4<f32>(hit_col, edge_fade * 0.94);
        }
        prev_t = t;
        t += step_len;
        step_len *= 1.24;
    }

    // Also check if the reflection ray reaches the open 2K cloud sky directly on screen!
    let far_proj = project_uv_depth(w_pos + dir * 220.0);
    if (far_proj.x > 0.01 && far_proj.x < 0.99 && far_proj.y > 0.01 && far_proj.y < 0.99) {
        let fsc = clamp(vec2<i32>(far_proj.xy * vec2<f32>(rsize)), vec2<i32>(0), rsize - vec2<i32>(1));
        if (textureLoad(depth_in, fsc, 0) <= 0.0001) {
            let edge_fade = smoothstep(0.0, 0.08, far_proj.x)
                * smoothstep(0.0, 0.08, 1.0 - far_proj.x)
                * smoothstep(0.0, 0.08, far_proj.y);
            return vec4<f32>(load_color_bilinear(far_proj.xy, rsize), edge_fade * 0.92);
        }
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

fn fallback_sky(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, 0.0, 1.0);
    let base = mix(params.sky_horizon.rgb, params.sky_zenith.rgb, pow(up, 0.55));
    let sun_dot = max(dot(dir, params.sun_dir.xyz), 0.0);
    let glow = pow(sun_dot, 10.0) * 0.22 * params.sun_color.rgb;
    return base + glow;
}

fn ggx_specular(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, rough: f32) -> f32 {
    let H = normalize(V + L);
    let NdotH = max(dot(N, H), 0.0);
    let NdotL = max(dot(N, L), 0.0);
    let NdotV = max(dot(N, V), 0.001);
    let a = rough * rough;
    let a2 = a * a;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / max(3.14159265 * denom * denom, 1e-6);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    return (D * G) / max(4.0 * NdotV * NdotL, 1e-4) * NdotL;
}

fn reconstruct_surface_normal(p: vec2<i32>, rsize: vec2<i32>, hit_pos: vec3<f32>, depth: f32) -> vec3<f32> {
    let inv_sz = 1.0 / vec2<f32>(rsize);
    let px_r = min(p.x + 1, rsize.x - 1);
    let px_l = max(p.x - 1, 0);
    let py_d = min(p.y + 1, rsize.y - 1);
    let py_u = max(p.y - 1, 0);
    let dr = textureLoad(depth_in, vec2<i32>(px_r, p.y), 0);
    let dl = textureLoad(depth_in, vec2<i32>(px_l, p.y), 0);
    let dd = textureLoad(depth_in, vec2<i32>(p.x, py_d), 0);
    let du = textureLoad(depth_in, vec2<i32>(p.x, py_u), 0);
    // Pick the closer-depth neighbor on each axis so boulder silhouettes never bleed background depth
    let dx_v = select(
        hit_pos - unproject_world((vec2<f32>(f32(px_l), f32(p.y)) + vec2<f32>(0.5)) * inv_sz, dl),
        unproject_world((vec2<f32>(f32(px_r), f32(p.y)) + vec2<f32>(0.5)) * inv_sz, dr) - hit_pos,
        abs(dr - depth) <= abs(dl - depth),
    );
    let dy_v = select(
        hit_pos - unproject_world((vec2<f32>(f32(p.x), f32(py_u)) + vec2<f32>(0.5)) * inv_sz, du),
        unproject_world((vec2<f32>(f32(p.x), f32(py_d)) + vec2<f32>(0.5)) * inv_sz, dd) - hit_pos,
        abs(dd - depth) <= abs(du - depth),
    );
    let n = cross(dy_v, dx_v);
    let nl = length(n);
    if (nl < 1e-6) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return n / nl;
}

@compute @workgroup_size(8, 8, 1)
fn decima_water_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.render_size.x || gid.y >= params.render_size.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let rsize = vec2<i32>(params.render_size);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(params.render_size);
    let opaque_col = clamp(textureLoad(color_in, p, 0).rgb, vec3<f32>(0.0), vec3<f32>(60000.0));
    let depth = textureLoad(depth_in, p, 0);
    let water_y = params.eye_pos.w;

    // Sky pixel: pass through directly
    if (depth <= 1e-6) {
        textureStore(color_out, p, vec4<f32>(opaque_col, 1.0));
        textureStore(react_out, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let hit_pos = unproject_world(uv, depth);
    let ray_vec = hit_pos - params.eye_pos.xyz;
    let ray_len = length(ray_vec);
    let ray_dir = ray_vec / max(ray_len, 1e-5);

    // 1. Physically-based glistening wet film on mid-stream river boulders & wet shoreline rocks!
    if (hit_pos.y >= water_y) {
        var out_col = opaque_col;
        let hw = river_hw(hit_pos.z);
        let d_riv = abs(hit_pos.x - river_cx(hit_pos.z));
        let h_above = hit_pos.y - water_y;
        let in_stream = 1.0 - smoothstep(hw * 0.88, hw * 1.15, d_riv);
        let max_wet_h = mix(0.68, 1.35, in_stream);
        if (h_above < max_wet_h && d_riv < hw * 1.52) {
            let splash_n = fbm_foam(hit_pos.xz * 2.4 + vec2<f32>(hit_pos.y * 1.8, 0.7));
            // Mid-stream rocks stay thoroughly soaked by splashes; shoreline drops off smoothly by capillary height
            let shore_wet = 1.0 - smoothstep(0.0, 0.62, h_above - (splash_n - 0.5) * 0.22);
            let rock_wet = (1.0 - smoothstep(0.15, 1.32, h_above - (splash_n - 0.5) * 0.35)) * (0.72 + 0.28 * splash_n);
            let wet = clamp(mix(shore_wet, max(shore_wet, rock_wet), in_stream), 0.0, 1.0);
            if (wet > 0.01) {
                var N_s = reconstruct_surface_normal(p, rsize, hit_pos, depth);
                let V = -ray_dir;
                if (dot(N_s, V) < 0.0) {
                    N_s = -N_s;
                }
                // Subtle organic wet-stone grain ripple on the water clearcoat film
                let grain_x = (value_noise(hit_pos.xz * 14.0 + vec2<f32>(hit_pos.y * 9.0, 0.0)) - 0.5) * 0.14;
                let grain_z = (value_noise(hit_pos.xz * 14.0 + vec2<f32>(4.3, hit_pos.y * 9.0)) - 0.5) * 0.14;
                let N_wet = normalize(N_s + vec3<f32>(grain_x, 0.0, grain_z));
                let L = normalize(params.sun_dir.xyz);
                let NdotV = max(dot(N_wet, V), 0.02);

                // Water fills rock pores -> darkened saturated wet stone albedo + glossy clearcoat film!
                let wet_albedo = out_col * mix(1.0, 0.36, wet);
                let f_wet = clamp(0.04 + 0.96 * pow(1.0 - NdotV, 4.2), 0.04, 0.88) * wet;
                let R_wet = reflect(ray_dir, N_wet);
                let env_refl = fallback_sky(normalize(vec3<f32>(R_wet.x, max(R_wet.y, 0.02), R_wet.z)));
                // Crisp glistening wet-stone moonlight/sunlight specular highlights!
                let spec_wet = (ggx_specular(N_wet, V, L, 0.095) * 0.38 + ggx_specular(N_wet, V, L, 0.26) * 0.10) * wet;
                let wet_glint = params.sun_color.rgb * min(spec_wet, 1.35);
                out_col = mix(wet_albedo, env_refl, f_wet * 0.72) + wet_glint;
            }
        }
        textureStore(color_out, p, vec4<f32>(out_col, 1.0));
        textureStore(react_out, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // 2. Underwater pixel: intersect camera ray with the meandering river plane y = water_y
    if (params.eye_pos.y <= water_y || ray_dir.y >= -1e-4) {
        textureStore(color_out, p, vec4<f32>(opaque_col, 1.0));
        textureStore(react_out, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let t_w = (water_y - params.eye_pos.y) / ray_dir.y;
    if (t_w <= 0.05 || t_w >= ray_len) {
        textureStore(color_out, p, vec4<f32>(opaque_col, 1.0));
        textureStore(react_out, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let w_pos = params.eye_pos.xyz + ray_dir * t_w;
    let d_riv = abs(w_pos.x - river_cx(w_pos.z));
    if (d_riv > river_hw(w_pos.z) * 1.48) {
        textureStore(color_out, p, vec4<f32>(opaque_col, 1.0));
        textureStore(react_out, p, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let t = params.sun_dir.w;
    let water_depth = max(0.0, water_y - hit_pos.y);
    let optical_dist = max(0.0, ray_len - t_w);
    let N = wave_normal(w_pos.xz, t, t_w);
    let V = -ray_dir;
    let L = normalize(params.sun_dir.xyz);

    // 3. Refracted riverbed pebbles & submerged boulders (clamped to underwater pixels!)
    let refr_offset = N.xz * clamp(water_depth * 0.018, 0.002, 0.018);
    let refr_uv = clamp(uv + refr_offset, vec2<f32>(0.002), vec2<f32>(0.998));
    let refr_sc = clamp(vec2<i32>(refr_uv * vec2<f32>(rsize)), vec2<i32>(0), rsize - vec2<i32>(1));
    let refr_d = textureLoad(depth_in, refr_sc, 0);
    var bed_col = opaque_col;
    if (refr_d > 1e-6) {
        let refr_w = unproject_world(refr_uv, refr_d);
        if (refr_w.y <= water_y + 0.05) {
            bed_col = load_color_bilinear(refr_uv, rsize);
        }
    }

    // 4. Underwater animated solar caustics dancing on submerged pebbles & rocks
    let caustic = caustic_pattern(hit_pos.xz + N.xz * 0.35, t);
    let caustic_atten = exp(-water_depth * 0.85) * smoothstep(0.02, 0.16, water_depth);
    let lit_bed = bed_col + params.sun_color.rgb * (caustic * caustic_atten * 0.14);

    // 5. Beer-Lambert optical absorption (crystal-clear amber-emerald shallows -> deep glacial teal)
    let absorb = exp(-optical_dist * vec3<f32>(0.95, 0.36, 0.28));
    let sky_luma = max(dot(params.sky_horizon.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 500.0);
    let deep_scatter = vec3<f32>(0.012, 0.068, 0.088) * sky_luma * (1.0 - params.sun_color.w * 0.45);
    let sub_scatter = vec3<f32>(0.03, 0.18, 0.17) * params.sun_color.rgb * (0.035 * pow(max(dot(V, -L), 0.0), 3.0) * (1.0 - absorb.r));
    let refracted = mix(deep_scatter, lit_bed, absorb) + sub_scatter;

    // 6. Real Screen-Space Reflections (SSR) of snow peaks, pines, autumn trees & 2K clouds!
    let R = reflect(ray_dir, N);
    let ssr = trace_ssr(w_pos + vec3<f32>(0.0, 0.03, 0.0), R, rsize);
    let sky_refl = fallback_sky(normalize(vec3<f32>(R.x, max(R.y, 0.01), R.z)));
    let refl_col = mix(sky_refl, ssr.rgb, ssr.a);

    // 7. Physically accurate Schlick Fresnel + Dual-lobe GGX sun sparkle glints
    let NdotV = max(dot(N, V), 0.001);
    let fresnel = clamp(0.04 + 0.96 * pow(1.0 - NdotV, 4.2), 0.04, 0.94);
    let spec_sharp = ggx_specular(N, V, L, 0.032) * 0.36;
    let spec_broad = ggx_specular(N, V, L, 0.14) * 0.06;
    let sun_glint = params.sun_color.rgb * min(spec_sharp + spec_broad, 1.5);

    // Smooth shoreline edge feather (avoids hard aliasing right at water_depth == 0)
    let edge_alpha = smoothstep(0.0, 0.06, water_depth);
    var water_col = mix(refracted, refl_col, fresnel) + sun_glint * edge_alpha;

    // 8. Delicate frothy organic shoreline & river-boulder lacy foam (no thick solid rings!)
    let foam_hi = fbm_foam(w_pos.xz * 6.5 + vec2<f32>(0.0, -t * 1.1));
    let foam_lo = fbm_foam(w_pos.xz * 2.4 + vec2<f32>(0.4, -t * 0.6));
    let foam_lace = smoothstep(0.36, 0.74, foam_hi * 0.65 + foam_lo * 0.45);
    let depth_band = (1.0 - smoothstep(0.01, 0.24, water_depth));
    let shore_mask = depth_band * foam_lace * (0.45 + 0.55 * (1.0 - smoothstep(0.0, 0.10, water_depth)));
    let crest_foam = smoothstep(0.78, 0.94, foam_hi * foam_lo * 1.45) * smoothstep(0.25, 1.2, water_depth) * 0.14;
    let foam = clamp(shore_mask * 0.62 + crest_foam, 0.0, 0.68);
    let foam_col = params.sky_horizon.rgb * 0.78 + params.sun_color.rgb * 0.10;
    water_col = mix(water_col, foam_col, foam);

    // 9. Atmospheric distance fog matching the alpine valley aerial perspective
    let fog_t = 1.0 - exp(-t_w * params.sky_horizon.w);
    water_col = mix(water_col, params.sky_horizon.rgb * 0.85, clamp(fog_t * 0.65, 0.0, 0.75));

    let final_col = clamp(mix(opaque_col, water_col, edge_alpha), vec3<f32>(0.0), vec3<f32>(60000.0));
    let glint_strength = clamp((spec_sharp + spec_broad) * 0.8, 0.0, 1.0);
    let reactive = clamp(0.18 + foam * 0.55 + glint_strength * 0.60, 0.0, 0.85) * edge_alpha;

    textureStore(color_out, p, vec4<f32>(final_col, 1.0));
    textureStore(react_out, p, vec4<f32>(reactive, 0.0, 0.0, 1.0));
}
"#;

/// Uniform parameters for [`DecimaWaterPass`].
#[derive(Clone, Copy, Debug)]
pub struct DecimaWaterParams {
    pub curr_inv_vp: [f32; 16],
    pub curr_vp: [f32; 16],
    pub eye_pos: [f32; 3],
    pub water_level: f32,
    pub sun_dir_toward_sun: [f32; 3],
    pub time_sec: f32,
    pub sun_color: [f32; 3],
    pub dusk: f32,
    pub sky_zenith: [f32; 3],
    pub pre_exposure: f32,
    pub sky_horizon: [f32; 3],
    pub fog_density: f32,
    pub render_size: [u32; 2],
    pub jitter_ndc: [f32; 2],
}

impl DecimaWaterParams {
    pub const BYTES: usize = 224;

    pub fn to_bytes(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        let mut o = 0usize;
        for f in self.curr_inv_vp {
            out[o..o + 4].copy_from_slice(&f.to_le_bytes());
            o += 4;
        }
        for f in self.curr_vp {
            out[o..o + 4].copy_from_slice(&f.to_le_bytes());
            o += 4;
        }
        let vec4s = [
            [
                self.eye_pos[0],
                self.eye_pos[1],
                self.eye_pos[2],
                self.water_level,
            ],
            [
                self.sun_dir_toward_sun[0],
                self.sun_dir_toward_sun[1],
                self.sun_dir_toward_sun[2],
                self.time_sec,
            ],
            [
                self.sun_color[0],
                self.sun_color[1],
                self.sun_color[2],
                self.dusk,
            ],
            [
                self.sky_zenith[0],
                self.sky_zenith[1],
                self.sky_zenith[2],
                self.pre_exposure,
            ],
            [
                self.sky_horizon[0],
                self.sky_horizon[1],
                self.sky_horizon[2],
                self.fog_density,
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
}

/// Depth-aware Decima-style optical alpine water compute pass (`render_size`).
#[derive(Clone, Copy, Debug)]
pub struct DecimaWaterPass {
    handles: ComputePassHandles,
}

impl DecimaWaterPass {
    pub const fn new(handles: ComputePassHandles) -> Self {
        Self { handles }
    }

    pub fn emit_setup(
        handles: ComputePassHandles,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) {
        let src = push_bytes(bytes, DECIMA_WATER_SHADER.as_bytes());
        let entry = push_bytes(bytes, DECIMA_WATER_ENTRY.as_bytes());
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
                BindingLayout {
                    binding: 4,
                    visibility: Stages::Compute,
                    kind: BindingKind::StorageTextureWriteRgba8Unorm,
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
                size: DecimaWaterParams::BYTES as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            },
        ));
    }

    /// Creates a persistent bind group for [`Self::emit_dispatch_bound`].
    pub fn emit_create_bind_group(
        &self,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        react_out: Handle<TextureView>,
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
                        DecimaWaterParams::BYTES as u64,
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
                Binding {
                    binding: 4,
                    resource: BindingResource::Texture(react_out),
                },
            ],
        ));
    }

    /// Uploads water parameters and dispatches using a persistent `bind_group`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_dispatch_bound(
        &self,
        params: &DecimaWaterParams,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        react_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        let [w, h] = params.render_size;
        if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(UpscaleError::ZeroDimension([w, h]));
        }
        let range = push_bytes(bytes, &params.to_bytes());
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
            writes: vec![color_out, react_out],
            pass: pass_id,
        }));
        commands.push(Command::SetComputePipeline(self.handles.pipeline));
        commands.push(Command::SetComputeBindGroup(0, bind_group));
        commands.push(Command::DispatchWorkgroups(gx, gy, 1));
        commands.push(Command::EndComputePass);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_dispatch(
        &self,
        params: &DecimaWaterParams,
        bind_group: Handle<BindGroup>,
        color_in: Handle<TextureView>,
        depth_in: Handle<TextureView>,
        color_out: Handle<TextureView>,
        react_out: Handle<TextureView>,
        pass_id: u32,
        commands: &mut Vec<Command>,
        bytes: &mut Vec<u8>,
    ) -> Result<(), UpscaleError> {
        let [w, h] = params.render_size;
        if w == 0 || h == 0 || w > MAX_DIMENSION || h > MAX_DIMENSION {
            return Err(UpscaleError::ZeroDimension([w, h]));
        }
        self.emit_create_bind_group(bind_group, color_in, depth_in, color_out, react_out, commands);
        self.emit_dispatch_bound(
            params,
            bind_group,
            color_in,
            depth_in,
            color_out,
            react_out,
            pass_id,
            commands,
            bytes,
        )?;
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
