//! CPU-side mouse → 3D picking.
//!
//! Mirrors the `unproject()` function already used by every WGSL trace shader
//! (`renderer/volume/render/trace.wgsl`, `renderer/line/render/trace.wgsl`).
//! No GPU readback required; always returns a valid point.

use glam::{Mat4, Vec2, Vec3, Vec4};

/// A world-space ray originating at the camera.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

/// Build a world-space ray from a mouse pixel position.
///
/// # Arguments
/// * `mouse_px`   – pixel coords as reported by winit (top-left origin, Y-down).
/// * `viewport`   – the 3D canvas rect in those same pixel coords
///                  (from `controller.viewport()`; NOT the full window).
/// * `proj`       – `camera.projection()` — view→clip.
/// * `cam_to_world` – `camera.transform()` — view→world (already has L/R flip).
///
/// Returns `None` only when the viewport has zero size.
pub fn mouse_ray(
    mouse_px: Vec2,
    viewport_min: Vec2,
    viewport_size: Vec2,
    proj: Mat4,
    cam_to_world: Mat4,
) -> Option<Ray> {
    if !mouse_px.is_finite()
        || !viewport_min.is_finite()
        || !viewport_size.is_finite()
        || viewport_size.x < 1.0
        || viewport_size.y < 1.0
    {
        return None;
    }

    // ── 1. Pixel → NDC ───────────────────────────────────────────────────────
    // Screen Y is top-down; NDC Y is bottom-up → negate.
    let ndc_x =  2.0 * (mouse_px.x - viewport_min.x) / viewport_size.x - 1.0;
    let ndc_y = -(2.0 * (mouse_px.y - viewport_min.y) / viewport_size.y - 1.0);

    // ── 2. NDC → view space (inverse projection, homogeneous divide) ──────────
    // Matches the WGSL `unproject()`: `projection_inverse * vec4(ndc, 1.0)`.
    // `perspective_lh` / `orthographic_lh`: z=0 → near plane, z=1 → far plane.
    let proj_inv = proj.inverse();

    let h_near = proj_inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let view_near = h_near.truncate() / h_near.w;

    let h_far = proj_inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let view_far = h_far.truncate() / h_far.w;

    // ── 3. View → world (camera transform) ───────────────────────────────────
    // Matches the WGSL: `camera.transform * vec4(near, 1.0)`.
    let origin = (cam_to_world * Vec4::from((view_near, 1.0))).truncate();
    let view_dir = (view_far - view_near).normalize();
    let direction = (cam_to_world * Vec4::from((view_dir, 0.0)))
        .truncate()
        .normalize();

    Some(Ray { origin, direction })
}

/// Intersect `ray` with the pivot plane.
///
/// The pivot is the world-space point the orbit camera rotates around.
/// We intersect the ray with the plane that passes through `pivot` and faces
/// the camera. This always produces a valid point as long as the ray is not
/// parallel to the plane (i.e. the camera is not looking edge-on).
///
/// Returns the 3D world point, or `None` when the ray is parallel to the plane.
pub fn ray_pivot_point(ray: &Ray, pivot: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denom = plane_normal.dot(ray.direction);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = plane_normal.dot(pivot - ray.origin) / denom;
    if t < 0.0 {
        return None; // hit is behind the camera
    }
    Some(ray.origin + ray.direction * t)
}

/*
/// Intersect `ray` with an axis-aligned bounding box defined by `[aabb_min, aabb_max]`.
///
/// CPU mirror of `intersectAABB` in `renderer/wgsl/intersect.wgsl`.
/// Returns `(t_enter, t_exit)` in ray-parameter space, or `None` when no hit.
pub fn ray_aabb(ray: &Ray, aabb_min: Vec3, aabb_max: Vec3) -> Option<(f32, f32)> {
    let inv_dir = Vec3::ONE / ray.direction;
    let t0 = (aabb_min - ray.origin) * inv_dir;
    let t1 = (aabb_max - ray.origin) * inv_dir;
    let t_min = t0.min(t1);
    let t_max = t0.max(t1);

    let enter = t_min.x.max(t_min.y).max(t_min.z);
    let exit  = t_max.x.min(t_max.y).min(t_max.z);

    if enter <= exit && exit >= 0.0 {
        Some((enter, exit))
    } else {
        None
    }
}
*/