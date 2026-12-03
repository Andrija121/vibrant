use glam::{Mat4, Vec2, Vec3, Vec4, Vec4Swizzles};

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
}

pub fn mouse_ray(
    mouse: Vec2,
    viewport_min: Vec2,
    viewport_size: Vec2,
    projection: Mat4,
    camera_transform: Mat4,
) -> Option<Ray> {
    if !mouse.is_finite()
        || !viewport_min.is_finite()
        || !viewport_size.is_finite()
        || viewport_size.min_element() <= 0.0
    {
        return None;
    }

    let relative = (mouse - viewport_min) / viewport_size;
    let ndc = Vec2::new(relative.x * 2.0 - 1.0, 1.0 - relative.y * 2.0);
    let inverse_projection = projection.inverse();

    let unproject = |depth| {
        let point = inverse_projection * Vec4::new(ndc.x, ndc.y, depth, 1.0);
        (point / point.w).xyz()
    };

    let near = camera_transform.transform_point3(unproject(0.0));
    let far = camera_transform.transform_point3(unproject(1.0));
    let direction = far - near;
    if !near.is_finite() || !direction.is_finite() || direction.length_squared() <= 1e-12 {
        return None;
    }

    Some(Ray {
        origin: near,
        direction: direction.normalize(),
    })
}

pub fn ray_pivot_point(ray: &Ray, pivot: Vec3, plane_normal: Vec3) -> Option<Vec3> {
    let denominator = ray.direction.dot(plane_normal);
    if !denominator.is_finite() || denominator.abs() <= 1e-6 {
        return None;
    }

    let distance = (pivot - ray.origin).dot(plane_normal) / denominator;
    if !distance.is_finite() || distance < 0.0 {
        return None;
    }

    let point = ray.origin + ray.direction * distance;
    point.is_finite().then_some(point)
}
