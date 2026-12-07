//! Continuous 24-hour outdoor lighting, sky, cloud, and aerial-perspective palettes.
//!
//! Designed for clear depth separation between rich, dark foreground/midground
//! foliage silhouettes and luminous, airy distant mountain peaks across dawn,
//! alpine day, golden hour, twilight, and moonlit night.

use crate::sky::SkyAtmosphereParams;
use exact_game_core::math::{cos, sin, sqrt};

/// Art-directed lighting and atmosphere values for a point on the 24-hour clock.
#[derive(Clone, Copy, Debug)]
pub struct DayLighting {
    pub hour: f32,
    pub key_dir: [f32; 3],
    pub key_lux: f32,
    pub key_color: [f32; 3],
    pub sun_dir: [f32; 3],
    pub sun_vis: f32,
    pub sun_color: [f32; 3],
    pub moon_dir: [f32; 3],
    pub moon_vis: f32,
    pub star_vis: f32,
    pub sky_zenith: [f32; 3],
    pub sky_mid: [f32; 3],
    pub sky_horizon: [f32; 3],
    pub cloud_lit: [f32; 3],
    pub cloud_amb_top: [f32; 3],
    pub cloud_amb_bot: [f32; 3],
    pub valley_mist: [f32; 4],
    pub mountain_haze: [f32; 4],
    pub scene_tint: [f32; 3],
    pub fill_sky: [f32; 3],
    pub fill_ground: [f32; 3],
    pub fill_strength: f32,
    pub ibl_gain: f32,
    pub rim_color: [f32; 3],
    pub rim_strength: f32,
    pub firefly_strength: f32,
    pub exposure_stops: f32,
    pub cloud_coverage: f32,
}

#[derive(Clone, Copy)]
struct Keyframe {
    hour: f32,
    key_lux: f32,
    key_color: [f32; 3],
    sun_vis: f32,
    sun_color: [f32; 3],
    moon_vis: f32,
    star_vis: f32,
    sky_zenith: [f32; 3],
    sky_mid: [f32; 3],
    sky_horizon: [f32; 3],
    cloud_lit: [f32; 3],
    cloud_amb_top: [f32; 3],
    cloud_amb_bot: [f32; 3],
    valley_mist: [f32; 4],
    mountain_haze: [f32; 4],
    scene_tint: [f32; 3],
    fill_sky: [f32; 3],
    fill_ground: [f32; 3],
    fill_strength: f32,
    ibl_gain: f32,
    rim_color: [f32; 3],
    rim_strength: f32,
    firefly_strength: f32,
    exposure_stops: f32,
    cloud_coverage: f32,
}

// Calibrated to exact-game-3d physical luminance scale (exposure -14.75..-15.65 stops).
// Key art-direction rule: foreground/midground foliage stays deep, crisp, and richly
// saturated while luminous valley mist & lifted distant peaks create unmistakable depth planes.
const KEYFRAMES: [Keyframe; 6] = [
    // 0: Midnight — deep jewel sapphire sky, glowing silver-teal mist behind dark pine silhouettes
    Keyframe {
        hour: 0.0,
        key_lux: 74_000.0,
        key_color: [0.64, 0.84, 1.12],
        sun_vis: 0.0,
        sun_color: [0.0, 0.0, 0.0],
        moon_vis: 1.0,
        star_vis: 1.0,
        sky_zenith: [34.0, 92.0, 340.0],
        sky_mid: [210.0, 560.0, 1_580.0],
        sky_horizon: [1_450.0, 3_350.0, 6_400.0],
        cloud_lit: [15_500.0, 18_500.0, 23_000.0],
        cloud_amb_top: [420.0, 880.0, 1_950.0],
        cloud_amb_bot: [42.0, 105.0, 290.0],
        valley_mist: [1_550.0, 3_650.0, 6_850.0, 0.42],
        mountain_haze: [2_050.0, 4_100.0, 8_400.0, 0.56],
        scene_tint: [0.90, 1.03, 1.12],
        fill_sky: [0.22, 0.46, 0.96],
        fill_ground: [0.16, 0.24, 0.28],
        fill_strength: 2_800.0,
        ibl_gain: 0.44,
        rim_color: [3_400.0, 6_200.0, 10_500.0],
        rim_strength: 0.11,
        firefly_strength: 1.0,
        exposure_stops: -14.75,
        cloud_coverage: 0.46,
    },
    // 1: Dawn (5:45) — rose-apricot sunrise, soft violet-blue sky, warm misty valley & deep emerald pines
    Keyframe {
        hour: 5.75,
        key_lux: 96_000.0,
        key_color: [1.14, 0.72, 0.46],
        sun_vis: 0.85,
        sun_color: [1.20, 0.66, 0.34],
        moon_vis: 0.10,
        star_vis: 0.08,
        sky_zenith: [1_200.0, 2_800.0, 9_800.0],
        sky_mid: [11_500.0, 7_600.0, 12_800.0],
        sky_horizon: [36_000.0, 17_800.0, 9_400.0],
        cloud_lit: [52_000.0, 26_500.0, 15_500.0],
        cloud_amb_top: [6_400.0, 6_200.0, 12_500.0],
        cloud_amb_bot: [2_800.0, 2_100.0, 4_800.0],
        valley_mist: [22_000.0, 14_200.0, 12_600.0, 0.36],
        mountain_haze: [16_500.0, 13_200.0, 21_500.0, 0.52],
        scene_tint: [1.05, 0.98, 0.96],
        fill_sky: [0.58, 0.52, 0.96],
        fill_ground: [0.24, 0.28, 0.18],
        fill_strength: 6_200.0,
        ibl_gain: 0.68,
        rim_color: [14_000.0, 7_400.0, 3_600.0],
        rim_strength: 0.12,
        firefly_strength: 0.25,
        exposure_stops: -15.20,
        cloud_coverage: 0.50,
    },
    // 2: Crisp Alpine Morning (9:00) — vivid Nintendo/Horizon azure sky, rich lush greens, cerulean peaks!
    Keyframe {
        hour: 9.0,
        key_lux: 142_000.0,
        key_color: [1.08, 0.96, 0.78],
        sun_vis: 1.0,
        sun_color: [1.10, 0.96, 0.78],
        moon_vis: 0.0,
        star_vis: 0.0,
        sky_zenith: [2_100.0, 9_800.0, 36_500.0],
        sky_mid: [7_200.0, 21_500.0, 48_500.0],
        sky_horizon: [24_000.0, 39_500.0, 56_000.0],
        cloud_lit: [58_000.0, 55_000.0, 47_000.0],
        cloud_amb_top: [11_000.0, 22_000.0, 38_000.0],
        cloud_amb_bot: [4_400.0, 10_800.0, 22_500.0],
        valley_mist: [18_500.0, 33_500.0, 47_500.0, 0.28],
        mountain_haze: [14_200.0, 28_500.0, 50_000.0, 0.52],
        scene_tint: [0.98, 1.06, 0.96],
        fill_sky: [0.28, 0.68, 1.15],
        fill_ground: [0.22, 0.42, 0.18],
        fill_strength: 8_800.0,
        ibl_gain: 0.85,
        rim_color: [14_500.0, 13_200.0, 8_200.0],
        rim_strength: 0.08,
        firefly_strength: 0.0,
        exposure_stops: -15.65,
        cloud_coverage: 0.42,
    },
    // 3: High Alpine Midday (13:30) — bold cobalt sky, sparkling turquoise river, sunlit emerald forest
    Keyframe {
        hour: 13.5,
        key_lux: 158_000.0,
        key_color: [1.05, 0.99, 0.88],
        sun_vis: 1.0,
        sun_color: [1.08, 1.02, 0.90],
        moon_vis: 0.0,
        star_vis: 0.0,
        sky_zenith: [1_800.0, 9_200.0, 39_500.0],
        sky_mid: [7_000.0, 22_800.0, 51_500.0],
        sky_horizon: [24_500.0, 41_000.0, 58_000.0],
        cloud_lit: [60_000.0, 58_000.0, 52_000.0],
        cloud_amb_top: [11_800.0, 23_500.0, 41_000.0],
        cloud_amb_bot: [4_800.0, 12_000.0, 25_000.0],
        valley_mist: [17_500.0, 33_000.0, 48_500.0, 0.24],
        mountain_haze: [13_500.0, 28_500.0, 52_000.0, 0.50],
        scene_tint: [0.96, 1.06, 0.98],
        fill_sky: [0.26, 0.70, 1.18],
        fill_ground: [0.24, 0.44, 0.18],
        fill_strength: 9_600.0,
        ibl_gain: 0.90,
        rim_color: [12_000.0, 15_000.0, 18_000.0],
        rim_strength: 0.07,
        firefly_strength: 0.0,
        exposure_stops: -15.75,
        cloud_coverage: 0.40,
    },
    // 4: Golden Hour / Sunset (18:15) — fiery tangerine horizon, deep indigo shadows, sunlit gold rims!
    Keyframe {
        hour: 18.25,
        key_lux: 112_000.0,
        key_color: [1.24, 0.62, 0.24],
        sun_vis: 1.0,
        sun_color: [1.30, 0.52, 0.16],
        moon_vis: 0.04,
        star_vis: 0.0,
        sky_zenith: [1_400.0, 2_800.0, 12_800.0],
        sky_mid: [18_500.0, 6_800.0, 9_600.0],
        sky_horizon: [52_000.0, 18_500.0, 4_800.0],
        cloud_lit: [58_000.0, 23_500.0, 7_400.0],
        cloud_amb_top: [7_200.0, 4_600.0, 11_800.0],
        cloud_amb_bot: [2_600.0, 1_400.0, 4_600.0],
        valley_mist: [28_500.0, 13_200.0, 7_600.0, 0.34],
        mountain_haze: [17_500.0, 10_200.0, 17_800.0, 0.54],
        scene_tint: [1.06, 0.96, 0.94],
        fill_sky: [0.46, 0.38, 0.92],
        fill_ground: [0.28, 0.18, 0.14],
        fill_strength: 5_800.0,
        ibl_gain: 0.66,
        rim_color: [22_000.0, 9_200.0, 2_800.0],
        rim_strength: 0.16,
        firefly_strength: 0.38,
        exposure_stops: -15.35,
        cloud_coverage: 0.48,
    },
    // 5: Blue Hour / Twilight (20:15) — deep royal indigo sky, violet dusk glow, rising moon & fireflies
    Keyframe {
        hour: 20.25,
        key_lux: 64_000.0,
        key_color: [0.72, 0.80, 1.12],
        sun_vis: 0.06,
        sun_color: [1.10, 0.42, 0.22],
        moon_vis: 0.88,
        star_vis: 0.78,
        sky_zenith: [140.0, 320.0, 1_450.0],
        sky_mid: [1_750.0, 1_450.0, 4_400.0],
        sky_horizon: [6_400.0, 4_200.0, 7_600.0],
        cloud_lit: [18_500.0, 15_200.0, 22_000.0],
        cloud_amb_top: [980.0, 1_250.0, 3_400.0],
        cloud_amb_bot: [180.0, 220.0, 680.0],
        valley_mist: [3_400.0, 3_950.0, 7_800.0, 0.42],
        mountain_haze: [3_200.0, 3_950.0, 8_600.0, 0.56],
        scene_tint: [0.94, 1.00, 1.12],
        fill_sky: [0.28, 0.42, 0.96],
        fill_ground: [0.18, 0.22, 0.28],
        fill_strength: 3_400.0,
        ibl_gain: 0.50,
        rim_color: [4_800.0, 6_200.0, 11_000.0],
        rim_strength: 0.13,
        firefly_strength: 0.90,
        exposure_stops: -14.88,
        cloud_coverage: 0.46,
    },
];

/// Evaluates the continuous 24-hour alpine valley lighting and sky atmosphere.
pub struct DayCycle;

impl DayCycle {
    pub fn evaluate(hour_raw: f32) -> DayLighting {
        let hour = hour_raw.rem_euclid(24.0);
        let n = KEYFRAMES.len();
        let mut idx0 = n - 1;
        for (i, kf) in KEYFRAMES.iter().enumerate() {
            if hour >= kf.hour {
                idx0 = i;
            }
        }
        let idx1 = (idx0 + 1) % n;
        let k0 = KEYFRAMES[idx0];
        let k1 = KEYFRAMES[idx1];
        let span = if idx1 == 0 {
            24.0 - k0.hour + k1.hour
        } else {
            k1.hour - k0.hour
        };
        let elapsed = if hour >= k0.hour {
            hour - k0.hour
        } else {
            24.0 - k0.hour + hour
        };
        let u = (elapsed / span.max(1e-4)).clamp(0.0, 1.0);
        let t = u * u * (3.0 - 2.0 * u);

        let pi = core::f32::consts::PI;
        let sun_phase = ((hour - 6.0) / 12.0) * pi;
        let sun_elev = sin(sun_phase) * 0.68 + 0.04;
        let sun_az = cos(sun_phase) * 0.82;
        let sun_dir = normalize3([sun_az, sun_elev.max(-0.25), 0.54]);

        let night_phase = ((hour + 6.0).rem_euclid(24.0) / 12.0) * pi;
        let moon_x = 0.415 - 0.16 * cos(night_phase);
        let moon_y = 0.255 + 0.07 * sin(night_phase).max(-0.2);
        let moon_dir = normalize3([moon_x, moon_y, 0.873]);

        // Cross-raking key light carves bold sunlit highlights vs deep cool shadows across trees & hills
        let day_key = normalize3([-sun_dir[0], -sun_dir[1].max(0.24), -sun_dir[2]]);
        let moon_key = normalize3([-0.72, -0.35, -0.60]);
        let sun_vis = lerp(k0.sun_vis, k1.sun_vis, t);
        let key_dir = normalize3(lerp3(moon_key, day_key, smoothstep(0.15, 0.65, sun_vis)));

        DayLighting {
            hour,
            key_dir,
            key_lux: lerp(k0.key_lux, k1.key_lux, t),
            key_color: lerp3(k0.key_color, k1.key_color, t),
            sun_dir,
            sun_vis,
            sun_color: lerp3(k0.sun_color, k1.sun_color, t),
            moon_dir,
            moon_vis: lerp(k0.moon_vis, k1.moon_vis, t),
            star_vis: lerp(k0.star_vis, k1.star_vis, t),
            sky_zenith: lerp3(k0.sky_zenith, k1.sky_zenith, t),
            sky_mid: lerp3(k0.sky_mid, k1.sky_mid, t),
            sky_horizon: lerp3(k0.sky_horizon, k1.sky_horizon, t),
            cloud_lit: lerp3(k0.cloud_lit, k1.cloud_lit, t),
            cloud_amb_top: lerp3(k0.cloud_amb_top, k1.cloud_amb_top, t),
            cloud_amb_bot: lerp3(k0.cloud_amb_bot, k1.cloud_amb_bot, t),
            valley_mist: lerp4(k0.valley_mist, k1.valley_mist, t),
            mountain_haze: lerp4(k0.mountain_haze, k1.mountain_haze, t),
            scene_tint: lerp3(k0.scene_tint, k1.scene_tint, t),
            fill_sky: lerp3(k0.fill_sky, k1.fill_sky, t),
            fill_ground: lerp3(k0.fill_ground, k1.fill_ground, t),
            fill_strength: lerp(k0.fill_strength, k1.fill_strength, t),
            ibl_gain: lerp(k0.ibl_gain, k1.ibl_gain, t),
            rim_color: lerp3(k0.rim_color, k1.rim_color, t),
            rim_strength: lerp(k0.rim_strength, k1.rim_strength, t),
            firefly_strength: lerp(k0.firefly_strength, k1.firefly_strength, t),
            exposure_stops: lerp(k0.exposure_stops, k1.exposure_stops, t),
            cloud_coverage: lerp(k0.cloud_coverage, k1.cloud_coverage, t),
        }
    }

    pub fn to_sky_params(
        light: &DayLighting,
        curr_inv_vp: [f32; 16],
        eye_pos: [f32; 3],
        time_sec: f32,
        wind_offset: [f32; 2],
        render_size: [u32; 2],
        jitter_ndc: [f32; 2],
    ) -> SkyAtmosphereParams {
        SkyAtmosphereParams {
            curr_inv_vp,
            eye_pos,
            time_sec,
            moon_dir: light.moon_dir,
            moon_vis: light.moon_vis,
            sun_dir: light.sun_dir,
            sun_vis: light.sun_vis,
            sun_color: light.sun_color,
            cloud_coverage: light.cloud_coverage,
            sky_zenith: light.sky_zenith,
            star_vis: light.star_vis,
            sky_mid: light.sky_mid,
            wind_offset_x: wind_offset[0],
            sky_horizon: light.sky_horizon,
            wind_offset_z: wind_offset[1],
            cloud_lit: light.cloud_lit,
            cloud_amb_top: light.cloud_amb_top,
            cloud_amb_bot: light.cloud_amb_bot,
            valley_mist: light.valley_mist,
            mountain_haze: light.mountain_haze,
            scene_tint: light.scene_tint,
            render_size,
            jitter_ndc,
        }
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ]
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if l < 1e-6 {
        [0.0, 1.0, 0.0]
    } else {
        [v[0] / l, v[1] / l, v[2] / l]
    }
}
