//! Nanite-inspired screen-space-error (SSE) clustered LOD selection & frustum culling.
//!
//! Partitions large world geometry (forests, rocky crags, grass meadows, hero props)
//! into spatial cluster bounds with multi-tier geometric errors (`LOD0` -> `LOD1` -> `LOD2` -> `LOD3`).
//! Every frame, each cluster's projected screen-space pixel error is evaluated against
//! the active camera frustum and focal length (with anti-popping hysteresis) so the GPU
//! renders sub-pixel detail up close while keeping distant hillsides and mountain forests
//! dense and fast at constant triangle budgets.

/// Axis-aligned / spherical spatial cluster descriptor with per-LOD geometric error in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterBounds {
    /// World-space bounding sphere center.
    pub center: [f32; 3],
    /// World-space bounding sphere radius (metres).
    pub radius: f32,
    /// Geometric simplification error (metres) for `[LOD0, LOD1, LOD2, LOD3]`.
    /// `lod_errors[0]` is `0.0` (exact hero mesh); coarser LODs carry increasing error.
    pub lod_errors: [f32; 4],
    /// Maximum number of available LOD levels (`1..=4`).
    pub lod_count: u8,
}

impl ClusterBounds {
    /// Creates a new cluster with monotonic non-negative LOD errors.
    pub fn new(center: [f32; 3], radius: f32, lod_errors: [f32; 4], lod_count: u8) -> Self {
        Self {
            center,
            radius: radius.max(0.01),
            lod_errors,
            lod_count: lod_count.clamp(1, 4),
        }
    }
}

/// Camera projection & quality knobs for Nanite-style SSE LOD selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterLodView {
    /// Camera eye position in world space.
    pub eye: [f32; 3],
    /// Normalized camera forward direction in world space.
    pub forward: [f32; 3],
    /// Vertical focal length in display pixels: `0.5 * height / tan(fov_y * 0.5)`.
    pub focal_px: f32,
    /// Cosine of the half-cone frustum culling angle (including horizontal aspect margin).
    pub frustum_cos: f32,
    /// Target maximum projected geometric error in display pixels (e.g. `1.5` px).
    pub max_error_px: f32,
    /// Hysteresis band ratio (`0.15` = 15% deadband) preventing frame-to-frame LOD flicker.
    pub hysteresis: f32,
    /// Hard far-cull distance in metres (`0.0` disables distance cull).
    pub max_distance: f32,
}

impl ClusterLodView {
    /// Constructs a view from vertical FOV (radians), display height, and aspect ratio.
    pub fn from_perspective(
        eye: [f32; 3],
        forward: [f32; 3],
        fov_y_rad: f32,
        display_size: [u32; 2],
        max_error_px: f32,
    ) -> Self {
        let half_v = (fov_y_rad * 0.5).clamp(0.05, 1.5);
        let tan_v = half_v.tan();
        let aspect = (display_size[0].max(1) as f32) / (display_size[1].max(1) as f32);
        // Diagonal half-angle for conservative sphere-cone culling (never false-culls corners).
        let tan_diag = (tan_v * tan_v * (1.0 + aspect * aspect)).sqrt();
        let diag_angle = tan_diag.atan() + 0.08;
        let focal_px = (0.5 * (display_size[1].max(1) as f32)) / tan_v.max(1e-4);
        Self {
            eye,
            forward,
            focal_px,
            frustum_cos: diag_angle.cos(),
            max_error_px: max_error_px.max(0.25),
            hysteresis: 0.15,
            max_distance: 220.0,
        }
    }

    /// Projected screen-space error in display pixels for a geometric error `geo_error_m`
    /// at sphere surface distance `surface_dist`.
    pub fn projected_error_px(&self, geo_error_m: f32, surface_dist: f32) -> f32 {
        (geo_error_m * self.focal_px) / surface_dist.max(0.25)
    }

    /// Conservative sphere-cone frustum visibility test.
    pub fn is_visible(&self, cluster: &ClusterBounds) -> bool {
        let dx = cluster.center[0] - self.eye[0];
        let dy = cluster.center[1] - self.eye[1];
        let dz = cluster.center[2] - self.eye[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let dist = dist_sq.sqrt();
        if dist <= cluster.radius {
            return true;
        }
        if self.max_distance > 0.0 && (dist - cluster.radius) > self.max_distance {
            return false;
        }
        let fwd_dot = dx * self.forward[0] + dy * self.forward[1] + dz * self.forward[2];
        if fwd_dot + cluster.radius < 0.0 {
            return false;
        }
        let sin_cone = (1.0 - self.frustum_cos * self.frustum_cos).max(0.0).sqrt();
        let cone_rhs = dist * self.frustum_cos - cluster.radius * (1.0 + sin_cone);
        fwd_dot >= cone_rhs
    }

    /// Selects the coarsest LOD (`0..cluster.lod_count`) whose projected screen-space error
    /// stays within `max_error_px`, or `None` if the cluster is frustum/distance culled.
    /// Applies symmetric hysteresis around `prev_lod` to avoid frame-to-frame LOD popping.
    pub fn select_lod(&self, cluster: &ClusterBounds, prev_lod: Option<u8>) -> Option<u8> {
        if !self.is_visible(cluster) {
            return None;
        }
        let dx = cluster.center[0] - self.eye[0];
        let dy = cluster.center[1] - self.eye[1];
        let dz = cluster.center[2] - self.eye[2];
        let surface_dist = ((dx * dx + dy * dy + dz * dz).sqrt() - cluster.radius).max(0.25);

        let max_lod = cluster.lod_count.saturating_sub(1);
        let mut chosen = 0u8;
        for lod in (1..=max_lod).rev() {
            let err_px = self.projected_error_px(cluster.lod_errors[lod as usize], surface_dist);
            let thresh = match prev_lod {
                Some(p) if lod <= p => self.max_error_px * (1.0 + self.hysteresis),
                Some(_) => self.max_error_px * (1.0 - self.hysteresis),
                None => self.max_error_px,
            };
            if err_px <= thresh {
                chosen = lod;
                break;
            }
        }
        Some(chosen)
    }
}

/// Per-frame telemetry summary reported by the Nanite-style clustered LOD scheduler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClusterLodStats {
    pub total_clusters: u32,
    pub visible_clusters: u32,
    pub culled_clusters: u32,
    pub per_lod: [u32; 4],
}

impl ClusterLodStats {
    pub fn record(&mut self, selection: Option<u8>) {
        self.total_clusters += 1;
        if let Some(lod) = selection {
            self.visible_clusters += 1;
            self.per_lod[(lod as usize).min(3)] += 1;
        } else {
            self.culled_clusters += 1;
        }
    }
}
