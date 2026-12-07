#ifndef VALLEY_CORE_H
#define VALLEY_CORE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ValleyHandle ValleyHandle;
typedef struct ValleyGpu ValleyGpu;

/// Live 3D spatial audio & HUD state returned after each rendered frame.
typedef struct ValleyFrameTelemetry {
    /// Current 24-hour clock in [0.0, 24.0).
    float hour;
    /// Distance in metres from camera to nearest point along the alpine river.
    float river_dist_m;
    /// Stereo pan in [-1.0, +1.0] toward the river relative to camera heading.
    float river_pan;
    /// Current wind gust intensity in [0.0, 1.0].
    float wind_gust;
    /// Height in metres above terrain surface.
    float altitude_m;
    /// Daylight factor in [0.0, 1.0] (drives daytime birdsong).
    float day_factor;
    /// Nighttime factor in [0.0, 1.0] (drives crickets & distant owls).
    float night_factor;
    /// Smoothed frame time in milliseconds.
    float frame_ms;
    /// Listener 3D world position (right-handed Y-up metres).
    float cam_pos[3];
    /// Listener 3D world forward unit vector.
    float cam_forward[3];
    /// Listener 3D world up unit vector.
    float cam_up[3];
    /// Horizontal/3D movement speed in metres per second.
    float move_speed;
    /// Nearest 3D world point on the flowing alpine river surface.
    float river_pos[3];
    /// Nearest active bird's 3D world position.
    float bird_pos[3];
    /// Nearest active bird's 3D world velocity (m/s, for Doppler shift).
    float bird_vel[3];
    /// Nearest grazing/strolling deer's 3D world position.
    float deer_pos[3];
    /// Normalized 2D horizontal wind direction (x, z).
    float wind_dir[2];
    /// Analytical terrain hill/ridge occlusion between listener and river in [0.0, 1.0].
    float river_occlusion;
    /// True while in Fly mode, false while walking.
    bool flying;
    /// True if nearest bird is a riverside songbird, false if soaring canyon raptor/owl.
    bool bird_is_songbird;
    /// True if nearest bird is actively flapping (false when soaring/gliding).
    bool bird_flapping;
    /// True if nearest deer is actively walking through grass.
    bool deer_walking;
    /// Nearest deer behavior state: 0 = grazing, 1 = idle/scanning, 2 = walking.
    uint8_t deer_state;
    /// True once all GPU assets are resident and initial frames have settled (safe to reveal view).
    bool ready;
} ValleyFrameTelemetry;

/// Creates the Metal surface & WgpuDevice for a UIKit UIView (`__bridge void *`).
/// Must be called on the main UI thread (fast: ~5 ms). Pass the returned handle
/// to `valley_create_from_gpu` on a background queue for heavy asset/pipeline loading.
ValleyGpu *valley_create_gpu_uikit(void *ui_view, uint32_t width, uint32_t height);

/// Destroys an unused `ValleyGpu` if engine loading was cancelled before `valley_create_from_gpu`.
void valley_destroy_gpu(ValleyGpu *gpu);

/// Consumes `gpu`, loads `valley.vpak` + `valley.ibl`, and builds the engine (safe off main thread).
ValleyHandle *valley_create_from_gpu(
    ValleyGpu *gpu,
    const char *vpak_path,
    const char *ibl_path,
    uint32_t width,
    uint32_t height
);

/// Creates the Exact3 valley engine attached to a UIKit UIView pointer (`__bridge void *`).
/// Must be called on the main UI thread.
ValleyHandle *valley_create_uikit(
    void *ui_view,
    const char *vpak_path,
    const char *ibl_path,
    uint32_t width,
    uint32_t height
);

/// Updates drawable dimensions (physical pixels) after rotation or layout change.
void valley_resize(ValleyHandle *handle, uint32_t width, uint32_t height);

/// Steps simulation by `dt_sec`, renders one upscaled frame, and writes spatial telemetry.
void valley_frame(ValleyHandle *handle, float dt_sec, ValleyFrameTelemetry *out_telemetry);

/// Adds smooth touch-drag look deltas (radians).
void valley_look_delta(ValleyHandle *handle, float dyaw, float dpitch);

/// Sets normalized movement input: forward (-1..1), right (-1..1), up (-1..1 in fly mode).
void valley_set_move(ValleyHandle *handle, float forward, float right, float up);

/// Toggles between natural terrain-following Walk mode and bird-like Fly mode.
void valley_set_fly(ValleyHandle *handle, bool flying);

/// Jumps immediately to a specific hour of day in [0.0, 24.0).
void valley_set_hour(ValleyHandle *handle, float hour);

/// Pauses or resumes natural passage of time (default: running, 1 day = 6 minutes).
void valley_set_time_paused(ValleyHandle *handle, bool paused);

/// Sets gentle CoreMotion gyro look offset (radians).
void valley_set_gyro(ValleyHandle *handle, float yaw_offset, float pitch_offset);

/// Updates live display EDR headroom multiplier (>= 1.0) on HDR/EDR-capable screens.
void valley_set_edr_headroom(ValleyHandle *handle, float headroom);

/// Destroys the engine and releases Metal resources cleanly.
void valley_destroy(ValleyHandle *handle);

#ifdef __cplusplus
}
#endif

#endif // VALLEY_CORE_H
