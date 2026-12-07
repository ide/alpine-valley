//! Living Alpine Valley simulation: grazing & wandering skinned deer, flapping &
//! soaring birds, gusting GPU wind, continuous 24-hour painterly DayCycle, natural
//! Walk & Fly camera physics, and spatial audio telemetry.

use crate::vpak::ClusterSpec;
use exact_game_3d::{Animate, Atmosphere, Environment, Fog, MaterialId, ModelLook, ShapeId, Solid, Sun};
use exact_game_asset::Model;
use exact_game_clips::{Clip, ClipId, FrameClips, Library, Mode, Playback, Playing};
use exact_game_core::math::{cos, powf, sin, sqrt, Pose, Quat, Vec3};
use exact_game_core::*;
use crate::cluster_lod::{ClusterBounds, ClusterLodView};
use crate::day_cycle::{DayCycle, DayLighting};

pub const WATER_Y: f32 = -0.04;

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn river_cx(z: f32) -> f32 {
    6.5 * sin(z * 0.048) + 3.0 * cos(z * 0.022 + 0.5)
}

pub fn river_hw(z: f32) -> f32 {
    4.5 + 1.4 * sin(z * 0.038 + 0.8)
}

pub fn terrain_height(x: f32, z: f32) -> f32 {
    let cx = river_cx(z);
    let hw = river_hw(z);
    let d_riv = (x - cx).abs();
    let t_riv = smoothstep(hw * 0.65, hw * 2.25, d_riv);

    let hills = 3.0 * (0.5 + 0.5 * sin(x * 0.045 + 0.4) * cos(z * 0.042 - 0.3))
        + 1.7 * (0.5 + 0.5 * sin(x * 0.095 - z * 0.082 + 0.9))
        + 0.42 * cos(x * 0.19 + z * 0.16);
    let bluff =
        3.0 * (-(((x + 14.0) / 16.0).powi(2) + ((z + 22.0) / 18.0).powi(2))).exp();
    let knoll =
        4.2 * (-(((x - 27.0) / 22.0).powi(2) + ((z - 16.0) / 24.0).powi(2))).exp();
    let knoll2 =
        4.8 * (-(((x + 29.0) / 26.0).powi(2) + ((z - 36.0) / 28.0).powi(2))).exp();

    let wall_d = (d_riv - 22.0).max(0.0);
    let wall = 0.068 * powf(wall_d, 1.14);

    let r = sqrt(x * x + z * z);
    let ridge1 = 1.0 - sin(x * 0.028 + z * 0.021 + 0.3).abs();
    let ridge2 = 1.0 - cos(x * 0.017 - z * 0.032 - 0.5).abs();
    let ridge3 = 1.0 - sin(x * 0.052 - z * 0.044 + 1.2).abs();
    let ridge =
        0.50 * powf(ridge1, 1.65) + 0.35 * powf(ridge2, 1.75) + 0.15 * powf(ridge3, 1.5);
    let pass_open = 0.20 + 0.80 * smoothstep(10.0, 46.0, d_riv);
    let peaks = smoothstep(68.0, 145.0, r) * (14.0 + 46.0 * ridge) * pass_open;
    let back_wall = smoothstep(100.0, 158.0, z) * (10.5 + 17.5 * (0.35 + 0.65 * ridge));

    let land_y = 0.65 + hills + bluff + knoll + knoll2 + wall + peaks + back_wall;
    let bed_y = -1.30 + 0.18 * sin(x * 0.42 + z * 0.33);
    bed_y * (1.0 - t_riv) + land_y * t_riv
}

pub fn hash_u32(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

#[derive(Clone, Copy, Data, Default)]
pub struct Prop {
    pub handle: u64,
    pub translucency: f32,
    pub material: i32,
    pub wind_sway: f32,
}

#[derive(Clone, Copy, Data, Default)]
pub struct LodCluster {
    pub lod0_handle: u64,
    pub lod1_handle: u64,
    pub center: [f32; 3],
    pub radius: f32,
    pub lod1_err: f32,
    pub translucency: f32,
    pub material: i32,
    pub wind_sway: f32,
    pub active_lod: i8,
}

/// Autonomous deer grazing, scanning, and strolling along the riverbanks.
#[derive(Clone, Copy, Data, Default)]
pub struct Deer {
    pub handle: u64,
    pub home_x: f32,
    pub home_z: f32,
    pub target_x: f32,
    pub target_z: f32,
    pub yaw: f32,
    pub scale: f32,
    /// 0 = Graze, 1 = Idle, 2 = Walk
    pub state: u8,
    pub timer: f32,
    pub seed: u32,
}

/// Flapping & gliding alpine birds (owls/hawks high in canyon, bluebirds skimming river).
#[derive(Clone, Copy, Data, Default)]
pub struct Bird {
    pub handle: u64,
    pub cx: f32,
    pub cz: f32,
    pub radius_x: f32,
    pub radius_z: f32,
    pub base_y: f32,
    pub speed: f32,
    pub phase: f32,
    pub scale: f32,
    pub is_songbird: bool,
    pub flapping: bool,
    pub flap_timer: f32,
}

#[derive(Clone, Copy, Data, Default)]
pub struct Firefly {
    pub base: [f32; 3],
    pub phase: f32,
    pub radius: f32,
}

#[derive(Clone, Copy, Data)]
pub struct ValleyState {
    pub eye: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub gyro_yaw: f32,
    pub gyro_pitch: f32,
    pub move_fwd: f32,
    pub move_right: f32,
    pub move_up: f32,
    pub flying: bool,
    pub stride_phase: f32,
    /// 24-hour clock in `[0.0, 24.0)`
    pub hour: f32,
    pub time_paused: bool,
    pub time_sec: f32,
    pub wind_dir: [f32; 2],
    pub wind_gust: f32,
    pub wind_offset: [f32; 2],
    pub display_size: [u32; 2],
    pub nearest_bird_pos: [f32; 3],
    pub nearest_bird_vel: [f32; 3],
    pub nearest_bird_songbird: bool,
    pub nearest_bird_flapping: bool,
    pub nearest_deer_pos: [f32; 3],
    pub nearest_deer_walking: bool,
    /// 0 = grazing, 1 = idle/scanning, 2 = walking
    pub nearest_deer_state: u8,
}

impl Default for ValleyState {
    fn default() -> Self {
        let eye_x = -11.2_f32;
        let eye_z = -17.8_f32;
        let eye_y = terrain_height(eye_x, eye_z) + 1.95;
        let look_at = Vec3::new(6.2, 9.2, 28.0);
        let dir = (look_at - Vec3::new(eye_x, eye_y, eye_z)).normalize_or_zero();
        Self {
            eye: [eye_x, eye_y, eye_z],
            vel: [0.0; 3],
            yaw: dir.x.atan2(dir.z),
            pitch: dir.y.asin(),
            gyro_yaw: 0.0,
            gyro_pitch: 0.0,
            move_fwd: 0.0,
            move_right: 0.0,
            move_up: 0.0,
            flying: false,
            stride_phase: 0.0,
            hour: 9.2, // Radiant alpine morning with crystal depth separation
            time_paused: false,
            time_sec: 0.0,
            wind_dir: [0.85, 0.52],
            wind_gust: 0.42,
            wind_offset: [0.0, 0.0],
            display_size: [1179, 2556],
            nearest_bird_pos: [0.0, 14.0, 10.0],
            nearest_bird_vel: [0.0, 0.0, 0.0],
            nearest_bird_songbird: true,
            nearest_bird_flapping: true,
            nearest_deer_pos: [-12.0, 1.5, 4.0],
            nearest_deer_walking: false,
            nearest_deer_state: 0,
        }
    }
}

components! {
    saved: [Prop, LodCluster, Deer, Bird, Firefly],
    resources: [ValleyState],
}

pub struct LivingValley;

impl LivingValley {
    pub fn camera_pose(state: &ValleyState) -> Pose {
        let eff_yaw = state.yaw + state.gyro_yaw;
        let eff_pitch = (state.pitch + state.gyro_pitch).clamp(-1.35, 1.35);
        let bob = if state.flying {
            0.0
        } else {
            let spd = sqrt(state.vel[0] * state.vel[0] + state.vel[2] * state.vel[2]);
            sin(state.stride_phase) * 0.045 * (spd / 4.2).clamp(0.0, 1.0)
        };
        let eye = Vec3::new(state.eye[0], state.eye[1] + bob, state.eye[2]);
        let fwd = Vec3::new(
            eff_yaw.sin() * eff_pitch.cos(),
            eff_pitch.sin(),
            eff_yaw.cos() * eff_pitch.cos(),
        )
        .normalize_or_zero();
        let back = (-fwd).normalize_or_zero();
        let right = Vec3::Y.cross(back).normalize_or_zero();
        let rot = Quat::from_columns(right, back.cross(right), back);
        Pose {
            translation: eye,
            rotation: rot,
            scale: Vec3::ONE,
        }
    }
}

impl Game for LivingValley {
    type Args = ValleyState;

    fn registration() -> Registration {
        Registration::new()
            .list(list())
            .list(exact_game_clips::list())
            .list(exact_game_3d::list())
            .list(exact_game_3d::effects_list())
            .list(exact_game_3d::animation_list())
    }

    fn setup(world: &mut World, args: &Self::Args) {
        world.insert_resource(*args);
    }

    fn tick(world: &mut World, _input: &Input, _args: &Self::Args) {
        let dt = 1.0_f32 / 60.0;

        // 1. Update 24-hour clock, natural wind gusts, and Walk/Fly camera physics
        let (eye, time_sec, hour, firefly_strength, display_size, pose_cam) = {
            let mut s = world.resource_mut::<ValleyState>();
            s.time_sec += dt;
            if !s.time_paused {
                // Full 24-hour day every 6 minutes (gentle, noticeable passage of time)
                s.hour = (s.hour + dt * (24.0 / 360.0)).rem_euclid(24.0);
            }

            // Natural undulating alpine breeze & gusts
            let t = s.time_sec;
            let gust = (0.36
                + 0.28 * sin(t * 0.23)
                + 0.20 * sin(t * 0.61 + 1.4)
                + 0.16 * cos(t * 1.17 - 0.7))
            .clamp(0.12, 1.0);
            let wind_ang = 0.55 + 0.35 * sin(t * 0.08);
            s.wind_dir = [cos(wind_ang), sin(wind_ang)];
            s.wind_gust = gust;
            s.wind_offset[0] += s.wind_dir[0] * (4.0 + 18.0 * gust) * dt;
            s.wind_offset[1] += s.wind_dir[1] * (4.0 + 18.0 * gust) * dt;

            // Camera locomotion (smooth inertia Walk or bird-like Fly)
            let eff_yaw = s.yaw + s.gyro_yaw;
            let eff_pitch = (s.pitch + s.gyro_pitch).clamp(-1.32, 1.32);
            let fwd_flat = Vec3::new(eff_yaw.sin(), 0.0, eff_yaw.cos());
            let right_flat = Vec3::new(eff_yaw.cos(), 0.0, -eff_yaw.sin());

            if s.flying {
                let fwd_3d = Vec3::new(
                    eff_yaw.sin() * eff_pitch.cos(),
                    eff_pitch.sin(),
                    eff_yaw.cos() * eff_pitch.cos(),
                );
                let fly_speed = 11.5;
                let desired = (fwd_3d * s.move_fwd + right_flat * s.move_right + Vec3::Y * s.move_up)
                    * fly_speed;
                let k = (dt * 4.5).min(1.0);
                s.vel[0] += (desired.x - s.vel[0]) * k;
                s.vel[1] += (desired.y - s.vel[1]) * k;
                s.vel[2] += (desired.z - s.vel[2]) * k;
                s.eye[0] = (s.eye[0] + s.vel[0] * dt).clamp(-68.0, 68.0);
                s.eye[2] = (s.eye[2] + s.vel[2] * dt).clamp(-68.0, 68.0);
                let floor_y = terrain_height(s.eye[0], s.eye[2]).max(WATER_Y) + 1.55;
                s.eye[1] = (s.eye[1] + s.vel[1] * dt).clamp(floor_y, 78.0);
            } else {
                let walk_speed = 4.6;
                let desired = (fwd_flat * s.move_fwd + right_flat * s.move_right) * walk_speed;
                let k = (dt * 7.5).min(1.0);
                s.vel[0] += (desired.x - s.vel[0]) * k;
                s.vel[2] += (desired.z - s.vel[2]) * k;
                s.vel[1] = 0.0;
                s.eye[0] = (s.eye[0] + s.vel[0] * dt).clamp(-62.0, 62.0);
                s.eye[2] = (s.eye[2] + s.vel[2] * dt).clamp(-62.0, 62.0);
                let ground_y = terrain_height(s.eye[0], s.eye[2]).max(WATER_Y - 0.18);
                let target_y = ground_y + 1.75;
                s.eye[1] += (target_y - s.eye[1]) * (dt * 9.0).min(1.0);
                let spd = sqrt(s.vel[0] * s.vel[0] + s.vel[2] * s.vel[2]);
                s.stride_phase += spd * dt * 2.25;
            }

            let light = DayCycle::evaluate(s.hour);
            (
                Vec3::new(s.eye[0], s.eye[1], s.eye[2]),
                s.time_sec,
                s.hour,
                light.firefly_strength,
                s.display_size,
                Self::camera_pose(&s),
            )
        };

        // 2. Living Deer AI: graze, scan the valley, stroll between clearings, yield gently to player
        let mut best_deer_d2 = f32::MAX;
        let mut best_deer_pos = [eye.x - 12.0, eye.y, eye.z + 10.0];
        let mut best_deer_walk = false;
        let mut best_deer_state = 0u8;
        world
            .query::<(&mut Transform, &mut Deer, &mut Playing)>()
            .for_each(|(mut tf, mut deer, mut playing)| {
                deer.timer -= dt;
                let pos = tf.0.translation;
                let to_player_x = pos.x - eye.x;
                let to_player_z = pos.z - eye.z;
                let player_dist = sqrt(to_player_x * to_player_x + to_player_z * to_player_z);

                // If player strolls very close, calmly wander a few metres further along the meadow
                if player_dist < 4.2 && deer.state != 2 {
                    let inv = 1.0 / player_dist.max(0.1);
                    let nx = (pos.x + to_player_x * inv * 6.5).clamp(-35.0, 35.0);
                    let nz = (pos.z + to_player_z * inv * 6.5).clamp(-26.0, 42.0);
                    if (nx - river_cx(nz)).abs() > river_hw(nz) * 0.92 {
                        deer.target_x = nx;
                        deer.target_z = nz;
                        deer.state = 2;
                        deer.timer = 5.0;
                        *playing = Playing::new(ClipId::of("walk"), Mode::Loop);
                    }
                }

                if deer.timer <= 0.0 {
                    deer.seed = deer.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let r = hash_u32(deer.seed);
                    if deer.state == 0 {
                        // Finished grazing -> lift head & look around or stroll
                        if r < 0.55 {
                            deer.state = 1;
                            deer.timer = 4.0 + hash_u32(deer.seed ^ 7) * 5.0;
                            *playing = Playing::new(ClipId::of("idle"), Mode::Loop);
                        } else {
                            let ang = hash_u32(deer.seed ^ 13) * core::f32::consts::TAU;
                            let rad = 2.5 + hash_u32(deer.seed ^ 29) * 5.5;
                            let cx = deer.home_x + cos(ang) * rad;
                            let cz = deer.home_z + sin(ang) * rad;
                            // Stay on dry meadow bank outside river channel
                            if (cx - river_cx(cz)).abs() > river_hw(cz) * 1.05 {
                                deer.target_x = cx;
                                deer.target_z = cz;
                                deer.state = 2;
                                deer.timer = 6.0;
                                *playing = Playing::new(ClipId::of("walk"), Mode::Loop);
                            } else {
                                deer.state = 1;
                                deer.timer = 4.5;
                                *playing = Playing::new(ClipId::of("idle"), Mode::Loop);
                            }
                        }
                    } else if deer.state == 1 {
                        // Finished scanning -> graze in the meadow!
                        deer.state = 0;
                        deer.timer = 9.0 + hash_u32(deer.seed ^ 19) * 9.0;
                        *playing = Playing::new(ClipId::of("graze"), Mode::Loop);
                    } else {
                        // Finished walking -> stop to graze
                        deer.state = 0;
                        deer.timer = 8.0 + hash_u32(deer.seed ^ 23) * 10.0;
                        *playing = Playing::new(ClipId::of("graze"), Mode::Loop);
                    }
                }

                if deer.state == 2 {
                    let dx = deer.target_x - pos.x;
                    let dz = deer.target_z - pos.z;
                    let dist = sqrt(dx * dx + dz * dz);
                    if dist < 0.45 {
                        deer.state = 0;
                        deer.timer = 9.0 + hash_u32(deer.seed ^ 31) * 8.0;
                        *playing = Playing::new(ClipId::of("graze"), Mode::Loop);
                    } else {
                        let desired_yaw = dx.atan2(dz);
                        let mut diff = desired_yaw - deer.yaw;
                        while diff > core::f32::consts::PI {
                            diff -= core::f32::consts::TAU;
                        }
                        while diff < -core::f32::consts::PI {
                            diff += core::f32::consts::TAU;
                        }
                        deer.yaw += diff * (dt * 2.8).min(1.0);
                        let step = 1.15 * dt;
                        let nx = pos.x + deer.yaw.sin() * step;
                        let nz = pos.z + deer.yaw.cos() * step;
                        let ny = terrain_height(nx, nz).max(WATER_Y + 0.05) - 0.03;
                        tf.0.translation = Vec3::new(nx, ny, nz);
                    }
                } else {
                    let ny = terrain_height(pos.x, pos.z).max(WATER_Y + 0.05) - 0.03;
                    tf.0.translation.y = ny;
                }
                tf.0.rotation = Quat::from_axis_angle(Vec3::Y, deer.yaw);
                tf.0.scale = Vec3::splat(deer.scale);
                let p = tf.0.translation;
                let d2 = (p.x - eye.x) * (p.x - eye.x)
                    + (p.y - eye.y) * (p.y - eye.y)
                    + (p.z - eye.z) * (p.z - eye.z);
                if d2 < best_deer_d2 {
                    best_deer_d2 = d2;
                    best_deer_pos = [p.x, p.y + 0.6, p.z];
                    best_deer_walk = deer.state == 2;
                    best_deer_state = deer.state;
                }
            });

        // 3. Flapping & gliding birds (owls/hawks soaring over canyon, alpine bluebirds skimming river)
        let day_vis = smoothstep(5.0, 7.5, hour) * (1.0 - smoothstep(18.5, 20.5, hour));
        let mut best_bird_d2 = f32::MAX;
        let mut best_bird_pos = [eye.x + 6.0, eye.y + 12.0, eye.z + 12.0];
        let mut best_bird_vel = [0.0_f32; 3];
        let mut best_bird_song = true;
        let mut best_bird_flap = false;
        world
            .query::<(&mut Transform, &mut Bird, &mut Playing)>()
            .for_each(|(mut tf, mut b, mut playing)| {
                b.flap_timer -= dt;
                if b.flap_timer <= 0.0 {
                    b.flapping = !b.flapping;
                    if b.is_songbird {
                        b.flap_timer = if b.flapping { 2.4 } else { 1.4 };
                        let clip = if b.flapping { "flutter" } else { "soar" };
                        *playing = Playing::new(ClipId::of(clip), Mode::Loop);
                    } else {
                        b.flap_timer = if b.flapping { 2.8 } else { 6.5 };
                        let clip = if b.flapping { "flap" } else { "glide" };
                        *playing = Playing::new(ClipId::of(clip), Mode::Loop);
                    }
                }
                let a = time_sec * b.speed + b.phase;
                let x = b.cx + cos(a) * b.radius_x;
                let z = b.cz + sin(a) * b.radius_z;
                let altitude_lift = if b.is_songbird {
                    // Songbirds swoop joyfully near the river by day, rise quietly toward canopy at night
                    (1.0 - day_vis) * 9.0 + sin(a * 3.0) * 1.15
                } else {
                    sin(a * 2.0) * 2.4
                };
                let y = terrain_height(x, z).max(WATER_Y + 1.8) + b.base_y + altitude_lift;
                let vx = -sin(a) * b.radius_x * b.speed;
                let vz = cos(a) * b.radius_z * b.speed;
                let yaw = vx.atan2(vz);
                let bank = if b.is_songbird { 0.34 } else { 0.22 };
                tf.0.translation = Vec3::new(x, y, z);
                tf.0.rotation =
                    Quat::from_axis_angle(Vec3::Y, yaw) * Quat::from_axis_angle(Vec3::Z, bank);
                tf.0.scale = Vec3::splat(b.scale);
                let d2 = (x - eye.x) * (x - eye.x)
                    + (y - eye.y) * (y - eye.y)
                    + (z - eye.z) * (z - eye.z);
                if d2 < best_bird_d2 {
                    best_bird_d2 = d2;
                    best_bird_pos = [x, y, z];
                    best_bird_vel = [vx, 0.0, vz];
                    best_bird_song = b.is_songbird;
                    best_bird_flap = b.flapping;
                }
            });

        {
            let mut s = world.resource_mut::<ValleyState>();
            s.nearest_deer_pos = best_deer_pos;
            s.nearest_deer_walking = best_deer_walk;
            s.nearest_deer_state = best_deer_state;
            s.nearest_bird_pos = best_bird_pos;
            s.nearest_bird_vel = best_bird_vel;
            s.nearest_bird_songbird = best_bird_song;
            s.nearest_bird_flapping = best_bird_flap;
        }

        // 4. Advance GPU skeletal animation clips cleanly via exact-game-clips
        exact_game_clips::advance_into(world, &mut Vec::new());

        // 5. Golden twilight/night fireflies dancing softly over the river
        world
            .query::<(&mut Transform, &Firefly)>()
            .for_each(|(mut tf, ff)| {
                let t = time_sec;
                let dx = sin(t * 0.72 + ff.phase) * ff.radius;
                let dy = sin(t * 1.15 + ff.phase * 1.7) * 0.55;
                let dz = cos(t * 0.64 + ff.phase * 1.3) * ff.radius;
                let pulse = (0.45 + 0.55 * sin(t * 2.2 + ff.phase * 3.1)) * firefly_strength;
                tf.0.translation = Vec3::new(ff.base[0] + dx, ff.base[1] + dy, ff.base[2] + dz);
                tf.0.scale = Vec3::splat(if pulse > 0.02 { 0.036 * pulse } else { 0.0 });
            });

        // 6. Screen-space-error cluster LOD & frustum culling
        let fwd = pose_cam.rotation.rotate(-Vec3::Z);
        let vfov = vertical_fov(display_size);
        let lod_view = ClusterLodView::from_perspective(
            [pose_cam.translation.x, pose_cam.translation.y, pose_cam.translation.z],
            [fwd.x, fwd.y, fwd.z],
            vfov,
            display_size,
            3.0,
        );
        world.query::<&mut LodCluster>().for_each(|mut c| {
            // Distance-cull small undergrowth clusters beyond 24m so distant grass never burns GPU time
            if c.material < 0 {
                let dx = c.center[0] - eye.x;
                let dz = c.center[2] - eye.z;
                if dx * dx + dz * dz > (24.0 + c.radius) * (24.0 + c.radius) {
                    c.active_lod = -1;
                    return;
                }
            }
            let bounds = ClusterBounds::new(c.center, c.radius, [0.0, c.lod1_err, 0.0, 0.0], 2);
            let prev = (c.active_lod >= 0).then_some(c.active_lod as u8);
            c.active_lod = match lod_view.select_lod(&bounds, prev) {
                Some(l) => l as i8,
                None => -1,
            };
        });
    }

    fn present(read: &Read, out: &mut Present, _: &Settings) {
        let s = *read.resource::<ValleyState>();
        let light: DayLighting = DayCycle::evaluate(s.hour);
        let lib = read.resource::<Library>();

        out.global(|out| {
            out.instance("sun").look(
                Sun::new(
                    Vec3::new(light.key_dir[0], light.key_dir[1], light.key_dir[2]),
                    light.key_lux,
                )
                .colour(light.key_color)
                .shadows(true),
            );

            // Painterly hemisphere fill: rich sky zenith + horizon + lush ground bounce so
            // shadowed pines, rocks, and hills keep vibrant Nintendo/Horizon hue separation!
            let env = Environment {
                zenith: [
                    light.fill_sky[0] * light.fill_strength * 1.15,
                    light.fill_sky[1] * light.fill_strength * 1.15,
                    light.fill_sky[2] * light.fill_strength * 1.15,
                ],
                horizon: [
                    light.sky_horizon[0] * 0.42,
                    light.sky_horizon[1] * 0.42,
                    light.sky_horizon[2] * 0.42,
                ],
                ground: [
                    light.fill_ground[0] * light.fill_strength * 0.95,
                    light.fill_ground[1] * light.fill_strength * 0.95,
                    light.fill_ground[2] * light.fill_strength * 0.95,
                ],
                sun_disc: 0.0,
                ambient: light.ibl_gain,
                fog: Fog {
                    density: 0.0004,
                    falloff: 0.025,
                    base: 0.0,
                },
            };
            out.instance("sky").look(env);

            // Live gusting wind + sunlit/moonlit Fresnel rim separation on every silhouette!
            let atmo = Atmosphere {
                wind: [
                    s.wind_dir[0],
                    s.wind_dir[1],
                    0.025 + 0.068 * s.wind_gust,
                    1.35 + 1.25 * s.wind_gust,
                ],
                dusk_colour: [
                    light.sky_horizon[0] * 0.65,
                    light.sky_horizon[1] * 0.65,
                    light.sky_horizon[2] * 0.65,
                ],
                dusk_strength: 0.12,
                rim_colour: light.rim_color,
                rim_strength: light.rim_strength,
                ..Atmosphere::default()
            };
            out.instance("atmo").look(atmo);
        });

        let terrain_handle = Model::named("valley_terrain.glb").0;
        let rocks_handle = Model::named("valley_rocks.glb").0;
        out.each::<Prop>(read, |_, prop, out| {
            let mut look = ModelLook::of(Model(prop.handle));
            if prop.handle == terrain_handle || prop.handle == rocks_handle {
                look = look.cast_shadows(false);
            }
            if prop.translucency > 0.0 {
                look = if prop.material >= 0 {
                    look.material(prop.material as u32)
                } else {
                    look.all_materials()
                }
                .translucency(prop.translucency);
            }
            if prop.wind_sway > 0.0 {
                look = look.sway(prop.wind_sway);
            }
            out.look(look);
        });

        out.each::<LodCluster>(read, |_, c, out| {
            if c.active_lod < 0 {
                return;
            }
            let handle = if c.active_lod == 0 {
                c.lod0_handle
            } else {
                c.lod1_handle
            };
            let mut look = ModelLook::of(Model(handle));
            // Undergrowth (material < 0) and forest clusters beyond shadow range from camera skip shadows
            let dx = c.center[0] - s.eye[0];
            let dz = c.center[2] - s.eye[2];
            let shadow_lim = 28.0 + c.radius;
            if c.material < 0 || dx * dx + dz * dz > shadow_lim * shadow_lim {
                look = look.cast_shadows(false);
            }
            if c.translucency > 0.0 {
                look = if c.material >= 0 {
                    look.material(c.material as u32)
                } else {
                    look.all_materials()
                }
                .translucency(c.translucency);
            }
            if c.wind_sway > 0.0 {
                look = look.sway(c.wind_sway);
            }
            out.look(look);
        });

        // Skinned animated deer (grazing, alert scanning, strolling)
        out.each::<Deer>(read, |entity, deer, out| {
            out.look(ModelLook::of(Model(deer.handle)).rim(0.35));
            if let Some(playing) = read.get::<Playing>(entity) {
                out.look(Animate(FrameClips::read(&lib, Playback::Playing(&playing))));
            }
        });

        // Skinned animated flapping & gliding birds
        out.each::<Bird>(read, |entity, bird, out| {
            out.look(ModelLook::of(Model(bird.handle)).cast_shadows(false).rim(0.40));
            if let Some(playing) = read.get::<Playing>(entity) {
                out.look(Animate(FrameClips::read(&lib, Playback::Playing(&playing))));
            }
        });

        out.each::<Firefly>(read, |_, _, out| {
            out.look(Solid::new(ShapeId(0), MaterialId(0)));
        });
    }

    fn view(read: &Read, v: &mut ViewTick) {
        let s = *read.resource::<ValleyState>();
        v.camera(Camera::new(
            Self::camera_pose(&s),
            Lens::perspective(vertical_fov(s.display_size), 0.08),
        ));
    }
}

/// Natural vertical FOV that preserves wide framing on portrait phones instead of zooming in.
pub fn vertical_fov(display_size: [u32; 2]) -> f32 {
    let aspect = (display_size[0].max(1) as f32) / (display_size[1].max(1) as f32);
    if aspect < 1.0 {
        (0.72 / exact_game_core::math::powf(aspect, 0.55)).clamp(0.72, 1.16)
    } else {
        0.72
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_prop(
    world: &mut World,
    pos: Vec3,
    yaw: f32,
    scale: f32,
    model: &str,
    translucency: f32,
    material: i32,
    wind_sway: f32,
) {
    world.spawn((
        Transform(Pose {
            translation: pos,
            rotation: Quat::from_axis_angle(Vec3::Y, yaw),
            scale: Vec3::splat(scale),
        }),
        Prop {
            handle: Model::named(model).0,
            translucency,
            material,
            wind_sway,
        },
    ));
}

pub fn populate_living_valley(
    sim: &mut Sim,
    clusters: &[ClusterSpec],
    clip_specs: &[(String, u32)],
) {
    let clips: Vec<Clip> = clip_specs
        .iter()
        .map(|(name, len)| Clip::build(name, *len).finish().expect("valid clip"))
        .collect();
    let library = Library::new(clips, vec![]).expect("valid clip library");

    sim.edit(|world| {
        world.insert_resource(library);

        // 1. Anti-tiled 5-biome terrain + embedded mossy boulders
        spawn_prop(world, Vec3::ZERO, 0.0, 1.0, "valley_terrain.glb", 0.0, -1, 0.0);
        spawn_prop(world, Vec3::ZERO, 0.0, 1.0, "valley_rocks.glb", 0.0, -1, 0.0);

        // 2. Screen-space-error forest & undergrowth clusters with wind sway + backlit translucency!
        for c in clusters {
            let is_under = c.lod0.starts_with("ucluster_");
            world.spawn((
                Transform(Pose::IDENTITY),
                LodCluster {
                    lod0_handle: Model::named(&c.lod0).0,
                    lod1_handle: Model::named(&c.lod1).0,
                    center: c.center,
                    radius: c.radius,
                    lod1_err: c.lod1_err,
                    translucency: c.translucency,
                    material: c.material,
                    wind_sway: if is_under { 0.055 } else { 0.024 },
                    active_lod: 0,
                },
            ));
        }

        // 3. Hero foreground conifers & golden-amber autumn broadleaves swaying gently in the wind
        type HeroTreeSpec = (&'static str, f32, f32, f32, f32, f32, i32, f32);
        let hero_trees: [HeroTreeSpec; 14] = [
            ("alpine_fir_lod0.glb", -24.5, -9.0, 0.4, 1.12, 0.78, 1, 0.024),
            ("alpine_fir_lod0.glb", -19.5, 7.0, 1.8, 1.18, 0.78, 1, 0.024),
            ("alpine_pine_lod0.glb", 17.5, -7.5, 2.3, 1.10, 0.76, 1, 0.022),
            ("alpine_pine_lod0.glb", 21.5, 10.5, 0.9, 1.20, 0.76, 1, 0.022),
            ("broadleaf_lod1.glb", -16.8, -1.5, 1.1, 1.35, 0.85, -1, 0.036),
            ("autumn_tree_lod1.glb", -17.2, -10.5, 2.4, 1.22, 0.88, -1, 0.038),
            ("autumn_tree_lod1.glb", 15.2, -3.5, 0.5, 1.30, 0.88, -1, 0.038),
            ("broadleaf_lod1.glb", 17.8, 18.5, 3.1, 1.38, 0.85, -1, 0.036),
            ("broadleaf_lod1.glb", 13.4, -10.5, 1.7, 1.18, 0.85, -1, 0.036),
            ("alpine_fir_lod0.glb", -22.0, 24.0, 4.0, 1.24, 0.78, 1, 0.024),
            ("alpine_pine_lod0.glb", 24.0, 26.0, 5.2, 1.26, 0.76, 1, 0.022),
            ("autumn_tree_lod1.glb", -18.5, 15.5, 0.8, 1.38, 0.88, -1, 0.038),
            ("broadleaf_lod1.glb", 19.5, 32.0, 2.1, 1.42, 0.85, -1, 0.036),
            ("alpine_fir_lod0.glb", -25.0, -23.0, 1.4, 1.08, 0.78, 1, 0.024),
        ];
        for (model, x, z, yaw, sc, trans, mat, sway) in hero_trees {
            let y = terrain_height(x, z) - 0.18;
            spawn_prop(world, Vec3::new(x, y, z), yaw, sc, model, trans, mat, sway);
        }

        // 4. 6 Living Skinned Deer (grazing, alert scanning, strolling across sunlit riverbanks!)
        let deer_herd: [(&str, f32, f32, f32, f32, u8, f32); 6] = [
            ("stag_anim.glb", 11.2, 2.8, -2.15, 1.14, 1, 11.0),   // Hero alert stag on sunlit left bench
            ("doe_anim.glb", 9.6, 5.4, -1.75, 1.06, 0, 9.5),      // Grazing doe beside stag in sunlight
            ("doe_anim.glb", 13.8, 11.5, -2.45, 1.04, 0, 14.0),   // Grazing doe on upper sunlit meadow
            ("stag_anim.glb", 15.5, 22.0, -2.10, 1.10, 2, 6.0),   // Strolling stag downriver in clearing
            ("doe_anim.glb", -7.2, -5.5, 0.95, 1.02, 0, 10.5),    // Grazing doe on near-bank glade
            ("stag_anim.glb", -10.5, 14.0, 0.55, 1.06, 0, 12.5),  // Stag grazing near far bend
        ];
        for (i, (model, x, z, yaw, sc, init_state, timer)) in deer_herd.iter().enumerate() {
            let y = terrain_height(*x, *z).max(WATER_Y + 0.05) - 0.03;
            let clip_name = match *init_state {
                0 => "graze",
                1 => "idle",
                _ => "walk",
            };
            let mut playing = Playing::new(ClipId::of(clip_name), Mode::Loop);
            playing.seek((i as u32 * 47) % 120);
            world.spawn((
                Transform(Pose {
                    translation: Vec3::new(*x, y, *z),
                    rotation: Quat::from_axis_angle(Vec3::Y, *yaw),
                    scale: Vec3::splat(*sc),
                }),
                Deer {
                    handle: Model::named(model).0,
                    home_x: *x,
                    home_z: *z,
                    target_x: *x + 3.5,
                    target_z: *z + 2.5,
                    yaw: *yaw,
                    scale: *sc,
                    state: *init_state,
                    timer: *timer,
                    seed: (i as u32 + 1).wrapping_mul(9176),
                },
                playing,
            ));
        }

        // 5. 4 Soaring Owls/Hawks high over the canyon + 6 Alpine Bluebirds skimming the river!
        type BirdOrbitSpec = (f32, f32, f32, f32, f32, f32, f32, f32);
        let owls: [BirdOrbitSpec; 4] = [
            (2.0, 26.0, 22.0, 16.0, 19.0, 0.24, 0.4, 1.05),
            (-8.0, 42.0, 28.0, 20.0, 23.0, -0.20, 2.2, 1.15),
            (12.0, 18.0, 18.0, 14.0, 15.5, 0.28, 4.1, 0.92),
            (0.0, 56.0, 32.0, 24.0, 28.0, 0.16, 5.4, 1.25),
        ];
        for (i, (cx, cz, rx, rz, by, spd, ph, sc)) in owls.iter().enumerate() {
            let flapping = i % 2 == 0;
            let mut playing = Playing::new(
                ClipId::of(if flapping { "flap" } else { "glide" }),
                Mode::Loop,
            );
            playing.seek((i as u32 * 13) % 40);
            world.spawn((
                Transform(Pose::IDENTITY),
                Bird {
                    handle: Model::named("owl_anim.glb").0,
                    cx: *cx,
                    cz: *cz,
                    radius_x: *rx,
                    radius_z: *rz,
                    base_y: *by,
                    speed: *spd,
                    phase: *ph,
                    scale: *sc,
                    is_songbird: false,
                    flapping,
                    flap_timer: 2.0 + (i as f32) * 1.1,
                },
                playing,
            ));
        }

        let songbirds: [BirdOrbitSpec; 6] = [
            (1.5, -6.0, 8.5, 11.0, 3.8, 0.62, 0.2, 1.0),
            (-3.0, 4.0, 10.5, 9.0, 4.6, -0.58, 1.5, 0.95),
            (5.0, 14.0, 9.0, 12.0, 4.2, 0.54, 2.9, 1.05),
            (-6.0, -14.0, 7.5, 8.5, 5.2, 0.68, 4.2, 0.92),
            (3.0, 22.0, 11.0, 14.0, 5.8, -0.50, 5.1, 1.0),
            (0.0, 2.0, 6.8, 13.0, 3.2, 0.72, 3.6, 0.88),
        ];
        for (i, (cx, cz, rx, rz, by, spd, ph, sc)) in songbirds.iter().enumerate() {
            let mut playing = Playing::new(ClipId::of("flutter"), Mode::Loop);
            playing.seek((i as u32 * 5) % 20);
            world.spawn((
                Transform(Pose::IDENTITY),
                Bird {
                    handle: Model::named("songbird_anim.glb").0,
                    cx: *cx,
                    cz: *cz,
                    radius_x: *rx,
                    radius_z: *rz,
                    base_y: *by,
                    speed: *spd,
                    phase: *ph,
                    scale: *sc,
                    is_songbird: true,
                    flapping: true,
                    flap_timer: 1.5 + (i as f32) * 0.4,
                },
                playing,
            ));
        }

        // 6. 84 warm golden-amber fireflies emerging after sunset
        for i in 0..84u32 {
            let z = -19.0 + hash_u32(i * 17 + 3) * 52.0;
            let hw = river_hw(z);
            let x = river_cx(z) + (hash_u32(i * 17 + 7) - 0.5) * hw * 3.0;
            let y = terrain_height(x, z).max(WATER_Y) + 0.55 + hash_u32(i * 17 + 11) * 2.6;
            world.spawn((
                Transform(Pose {
                    translation: Vec3::new(x, y, z),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ZERO,
                }),
                Firefly {
                    base: [x, y, z],
                    phase: hash_u32(i * 17 + 19) * core::f32::consts::TAU,
                    radius: 0.45 + hash_u32(i * 17 + 23) * 1.15,
                },
            ));
        }
    });
}

/// Computes live 3D spatial audio telemetry for Swift `AVAudioEnvironmentNode`.
pub struct SpatialTelemetry {
    pub river_dist: f32,
    pub river_pan: f32,
    /// Analytical terrain hill/ridge occlusion along line of sight to the river in `[0.0, 1.0]`.
    pub river_occlusion: f32,
    pub altitude: f32,
    pub day_factor: f32,
    pub night_factor: f32,
    pub cam_pos: [f32; 3],
    pub cam_forward: [f32; 3],
    pub cam_up: [f32; 3],
    pub move_speed: f32,
    pub river_pos: [f32; 3],
}

/// Estimates acoustic hill/ridge occlusion in `[0.0, 1.0]` along the 3D segment from `from` to `to`
/// by marching intermediate points against the analytical `terrain_height` surface.
pub fn compute_terrain_occlusion(from: [f32; 3], to: [f32; 3]) -> f32 {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let dz = to[2] - from[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    if dist_sq < 4.0 {
        return 0.0;
    }
    const SAMPLES: usize = 8;
    let mut max_block = 0.0_f32;
    let mut blocked_samples = 0.0_f32;
    for i in 1..SAMPLES {
        let t = (i as f32) / (SAMPLES as f32);
        let sx = from[0] + dx * t;
        let sy = from[1] + dy * t;
        let sz = from[2] + dz * t;
        let terrain_y = terrain_height(sx, sz);
        let excess = terrain_y - sy;
        if excess > 0.15 {
            max_block = max_block.max(excess);
            blocked_samples += 1.0;
        }
    }
    if max_block <= 0.15 {
        return 0.0;
    }
    let height_factor = smoothstep(0.15, 3.8, max_block);
    let thickness_factor = (blocked_samples / 3.0).clamp(0.35, 1.0);
    (height_factor * thickness_factor).clamp(0.0, 1.0)
}

pub fn compute_audio_telemetry(s: &ValleyState) -> SpatialTelemetry {
    // Refine closest point along the meandering river channel (sample 9 points around camera z)
    let base_z = s.eye[2].clamp(-60.0, 60.0);
    let mut best_d2 = f32::MAX;
    let mut best_river = [river_cx(base_z), WATER_Y, base_z];
    for step in -4..=4 {
        let z = (base_z + (step as f32) * 2.5).clamp(-60.0, 60.0);
        let rx = river_cx(z);
        let dx = rx - s.eye[0];
        let dy = WATER_Y - s.eye[1];
        let dz = z - s.eye[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < best_d2 {
            best_d2 = d2;
            best_river = [rx, WATER_Y, z];
        }
    }
    let river_dist = sqrt(best_d2);

    let pose = LivingValley::camera_pose(s);
    let fwd = pose.rotation.rotate(-Vec3::Z).normalize_or_zero();
    let up = pose.rotation.rotate(Vec3::Y).normalize_or_zero();
    let right = fwd.cross(up).normalize_or_zero();

    let to_river = Vec3::new(
        best_river[0] - pose.translation.x,
        best_river[1] - pose.translation.y,
        best_river[2] - pose.translation.z,
    )
    .normalize_or_zero();
    let river_pan = to_river.dot(right).clamp(-1.0, 1.0);
    let cam_pos = [pose.translation.x, pose.translation.y, pose.translation.z];
    let river_occlusion = compute_terrain_occlusion(
        cam_pos,
        [best_river[0], best_river[1] + 0.35, best_river[2]],
    );

    let ground_y = terrain_height(s.eye[0], s.eye[2]).max(WATER_Y);
    let altitude = (s.eye[1] - ground_y).max(0.0);
    let day_factor = smoothstep(5.0, 8.0, s.hour) * (1.0 - smoothstep(18.0, 20.5, s.hour));
    let night_factor = 1.0 - day_factor;
    let move_speed = sqrt(s.vel[0] * s.vel[0] + s.vel[1] * s.vel[1] + s.vel[2] * s.vel[2]);

    SpatialTelemetry {
        river_dist,
        river_pan,
        river_occlusion,
        altitude,
        day_factor,
        night_factor,
        cam_pos,
        cam_forward: [fwd.x, fwd.y, fwd.z],
        cam_up: [up.x, up.y, up.z],
        move_speed,
        river_pos: best_river,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn river_occlusion_is_zero_with_open_line_of_sight_and_positive_behind_bluff() {
        // Standing right above the river bank looking down at the river surface -> unoccluded
        let river_z = 0.0_f32;
        let rx = river_cx(river_z);
        let bank_x = rx + river_hw(river_z) + 1.5;
        let bank_y = terrain_height(bank_x, river_z) + 1.75;
        let clear = compute_terrain_occlusion([bank_x, bank_y, river_z], [rx, WATER_Y + 0.35, river_z]);
        assert!(
            clear < 0.05,
            "open riverbank line of sight should be unoccluded, got {clear}"
        );

        // Standing low behind the x=-14, z=-22 bluff away from the river -> hill blocks LoS
        let behind_x = -26.0_f32;
        let behind_z = -24.0_f32;
        let behind_y = terrain_height(behind_x, behind_z) + 1.2;
        let target_rx = river_cx(behind_z);
        let blocked = compute_terrain_occlusion(
            [behind_x, behind_y, behind_z],
            [target_rx, WATER_Y + 0.35, behind_z],
        );
        assert!(
            blocked > 0.25,
            "hill crest between listener and river should produce occlusion, got {blocked}"
        );
    }

    #[test]
    fn audio_telemetry_reports_bounded_fields() {
        let state = ValleyState::default();
        let telem = compute_audio_telemetry(&state);
        assert!(telem.river_dist.is_finite() && telem.river_dist >= 0.0);
        assert!((-1.0..=1.0).contains(&telem.river_pan));
        assert!((0.0..=1.0).contains(&telem.river_occlusion));
        assert!((0.0..=1.0).contains(&telem.day_factor));
        assert!((0.0..=1.0).contains(&telem.night_factor));
    }
}
