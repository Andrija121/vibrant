use std::any::type_name;


use bytemuck::{bytes_of, checked::cast_slice, Pod, Zeroable};
use glam::{Mat4, UVec3, Vec3};
use half::f16;
use wgpu::{
    util::{BufferInitDescriptor, DeviceExt},
    wgt::TextureDataOrder,
    *,
};


use crate::{file::VolumeFile, gpu::Gpu};

fn resection_mask_data(size: Extent3d) -> Vec<f16> {
    let total_voxels =
        (size.width * size.height * size.depth_or_array_layers) as usize;
    let mut data = vec![f16::from_f32(1.0); total_voxels];

    // Preserve the initial resection: the lower half along the third voxel axis
    // is excluded, while the upper half remains available.
    let cut_depth = size.depth_or_array_layers / 2;
    for z in 0..cut_depth {
        for y in 0..size.height {
            for x in 0..size.width {
                let index =
                    x as usize
                        + y as usize * size.width as usize
                        + z as usize * size.width as usize * size.height as usize;
                data[index] = f16::from_f32(0.0);
            }
        }
    }

    data
}

#[derive(Debug, Clone)]
pub struct VolumeMaskSettings {
    pub name: String,
    pub visible: bool,
    pub sdf: bool,
    pub inverted: bool,
    pub offset: f32,
    pub width: f32,
}

impl VolumeMaskSettings {
    fn to_buffer(&self) -> VolumeMaskSettingsBuffer {
        VolumeMaskSettingsBuffer {
            visible: self.visible as u32,
            invert: self.inverted as u32,
            sdf: self.sdf as u32,
            offset: self.offset,
            width: self.width,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct VolumeMaskSettingsBuffer {
    visible: u32,
    invert: u32,
    sdf: u32,
    offset: f32,
    width: f32,
}

pub struct VolumeMaskBuffer {
    texture: Texture,
    view: TextureView,
    // TODO(MASK-CPU-001): This CPU-side voxel copy is the prototype erase
    // storage. Replace it with a writable GPU 3D resection mask; retain only
    // GPU resources and immutable loaded-mask metadata in the final version.
    voxel_size: UVec3,
    transform: Mat4,
    data: Vec<f16>,
    // TODO(MASK-UNDO-001): Stroke snapshots will become GPU-resource
    // snapshots or small command records in the final undo/redo implementation.
    undo: Vec<Vec<f16>>,
    undo_requested: bool,
    settings: VolumeMaskSettings,
    settings_buffer: Buffer,

    binding: BindGroup,
}

impl VolumeMaskBuffer {
    pub fn new(gpu: &Gpu, file: &VolumeFile) -> Self {
        let label = Some(type_name::<Self>());

        let size = Extent3d {
            width: file.size().x,
            height: file.size().y,
            depth_or_array_layers: file.size().z,
        };
        let data = file.data().to_vec();

        let texture = gpu.device().create_texture_with_data(
            gpu.queue(),
            &TextureDescriptor {
                label,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            cast_slice(&data),
        );

        let settings = VolumeMaskSettings {
            name: file.name().to_string(),
            visible: true,
            offset: 0.0,
            width: 0.02,
            inverted: false,
            sdf: file.is_signed(),
        };

        Self::from_texture_settings(
            texture,
            settings,
            file.size(),
            file.transform(),
            data,
        )
    }
   

    // New function
    // creating empty mask
    pub fn empty(gpu: &Gpu, size: Extent3d, name: String) -> Self {
        let label = Some(type_name::<Self>());

        // Each voxel in an R16Float texture occupies 2 bytes.
        // Initialize every voxel to 1.0 (preserve the entire volume).
        let voxel_count = size.width as usize
            * size.height as usize
            * size.depth_or_array_layers as usize;

        // 1.0 in IEEE 754 half-precision (R16Float) format.
        let one = 0x3C00u16.to_le_bytes();
        let data = one.repeat(voxel_count);

        // Create a 3D GPU texture containing the empty mask.
        let texture = gpu.device().create_texture_with_data(
            gpu.queue(),
            &TextureDescriptor {
                label,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R16Float,
                usage: TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &data,
        );

        // Set the default mask settings.
        let settings = VolumeMaskSettings {
            name,
            visible: true,
            offset: 0.0,
            width: 0.02,
            inverted: false,
            sdf: false,
        };

        // Reuse the existing function to create the settings
        // buffer and GPU bind group.
        Self::from_texture_settings(gpu, texture, settings)
    }

  
    pub fn size(&self) -> Extent3d {
        self.texture.size()
    }

    pub fn binding(&self) -> &BindGroup {
        &self.binding
    }

    pub fn settings_mut(&mut self) -> &mut VolumeMaskSettings {
        &mut self.settings
    }

    pub fn update_settings(&self, gpu: &Gpu) {
        gpu.queue().write_buffer(
            &self.settings_buffer,
            0,
            bytes_of(&self.settings.to_buffer()),
        );
    }

    pub fn layout(gpu: &Gpu) -> BindGroupLayout {
        let visibility = ShaderStages::FRAGMENT | ShaderStages::COMPUTE;

        gpu.device()
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(type_name::<Self>()),
                entries: &[
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility,
                        ty: BindingType::Texture {
                            sample_type: TextureSampleType::Float { filterable: true },
                            view_dimension: TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            })
    }

    pub fn settings(&self) -> &VolumeMaskSettings {
        &self.settings
    }

    pub fn voxel_size(&self) -> UVec3 {
        self.voxel_size
    }

    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    pub fn request_undo(&mut self) {
        self.undo_requested = true;
    }

    pub fn undo(&mut self, gpu: &Gpu) {
        if !self.undo_requested {
            return;
        }
        self.undo_requested = false;

        if let Some(previous) = self.undo.pop() {
            self.data = previous;
            self.upload(gpu);
        }
    }
    pub fn new_resection_mask(
        gpu: &Gpu,
        size: Extent3d,
        transform: Mat4,
        name: String,
    ) -> Self {
        let label = Some(name.as_str());

        let data = resection_mask_data(size);

        let texture = gpu.device().create_texture_with_data(
            gpu.queue(),
            &TextureDescriptor {
                label,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R16Float,
                usage: TextureUsages::TEXTURE_BINDING
                    | TextureUsages::COPY_DST
                    | TextureUsages::COPY_SRC,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            cast_slice(&data),
        );

        let settings = VolumeMaskSettings {
            name,
            visible: true,
            offset: 0.0,
            width: 0.0,
            inverted: false,
            sdf: false,
        };

        let voxel_size = UVec3::new(size.width, size.height, size.depth_or_array_layers);
        Self::from_texture_settings(texture, settings, voxel_size, transform, data)
    }

    /// Finds the first mask voxel intersected by a world-space ray.
    // TODO(MASK-PICK-001): This CPU AABB/ray traversal is only for the
    // prototype. A GPU compute shader can edit a sphere directly once the
    // brush center and radius are uploaded to GPU.
    pub fn ray_hit(&self, origin: Vec3, direction: Vec3) -> Option<Vec3> {
        let direction = direction.normalize();
        let inverse = self.transform.inverse();
        let corners = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
        ];
        let world_corners = corners.map(|corner| inverse.transform_point3(corner));
        let box_min = world_corners
            .iter()
            .copied()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min);
        let box_max = world_corners
            .iter()
            .copied()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
        let inv_direction = Vec3::select(
            direction.abs().cmplt(Vec3::splat(1e-6)),
            Vec3::splat(1e20),
            Vec3::ONE / direction,
        );
        let t1 = (box_min - origin) * inv_direction;
        let t2 = (box_max - origin) * inv_direction;
        let t_min = t1.min(t2).max_element();
        let t_max = t1.max(t2).min_element();
        if t_min > t_max || t_max < 0.0 {
            return None;
        }

        let start = t_min.max(0.0);
        let end = t_max;
        let steps = 4096u32;
        for step in 0..=steps {
            let distance = start + (end - start) * step as f32 / steps as f32;
            let world = origin + direction * distance;
            let uv = self.transform.transform_point3(world);
            if uv.x < 0.0
                || uv.y < 0.0
                || uv.z < 0.0
                || uv.x > 1.0
                || uv.y > 1.0
                || uv.z > 1.0
            {
                continue;
            }

            let voxel = (uv * self.voxel_size.as_vec3()).as_uvec3();
            let voxel = UVec3::new(
                voxel.x.min(self.voxel_size.x.saturating_sub(1)),
                voxel.y.min(self.voxel_size.y.saturating_sub(1)),
                voxel.z.min(self.voxel_size.z.saturating_sub(1)),
            );
            let index = voxel.x as usize
                + voxel.y as usize * self.voxel_size.x as usize
                + voxel.z as usize * self.voxel_size.x as usize * self.voxel_size.y as usize;
            if let Some(value) = self.data.get(index) {
                if value.to_f32() > 0.5 {
                    let uv_voxel = (voxel.as_vec3() + Vec3::splat(0.5))
                        / self.voxel_size.as_vec3();
                    return Some(inverse.transform_point3(uv_voxel));
                }
            }
        }
        None
    }

    /// Erases a spherical region from the in-memory mask and uploads it to GPU.
    // TODO(MASK-CPU-002): The nested CPU voxel loop and write_texture upload
    // are temporary. Replace with a WGSL compute shader that writes 0 for
    // voxels inside the brush sphere in the dedicated resection texture.
    pub fn erase_sphere(&mut self, gpu: &Gpu, center: Vec3, radius: f32, stroke_start: bool) {
        if stroke_start {
            self.undo.push(self.data.clone());
        }

        let inverse = self.transform.inverse();
        let radius_squared = radius * radius;
        let mut changed = false;

        for z in 0..self.voxel_size.z {
            for y in 0..self.voxel_size.y {
                for x in 0..self.voxel_size.x {
                    let uv = (UVec3::new(x, y, z).as_vec3() + Vec3::splat(0.5))
                        / self.voxel_size.as_vec3();
                    let world = inverse.transform_point3(uv);
                    if world.distance_squared(center) <= radius_squared {
                        let index = x as usize
                            + y as usize * self.voxel_size.x as usize
                            + z as usize * self.voxel_size.x as usize * self.voxel_size.y as usize;
                        if self.data[index].to_f32() != 0.0 {
                            self.data[index] = f16::from_f32(0.0);
                            changed = true;
                        }
                    }
                }
            }
        }

        if changed {
            self.upload(gpu);
        } else if stroke_start {
            self.undo.pop();
        }
    }

    fn upload(&self, gpu: &Gpu) {
        let row_bytes = self.voxel_size.x as usize * std::mem::size_of::<f16>();
        let bytes_per_row = (row_bytes + 255) & !255;
        let mut padded = vec![0u8; bytes_per_row * self.voxel_size.y as usize * self.voxel_size.z as usize];

        for z in 0..self.voxel_size.z as usize {
            for y in 0..self.voxel_size.y as usize {
                let source_start = (z * self.voxel_size.y as usize + y)
                    * self.voxel_size.x as usize;
                let dest_start = (z * self.voxel_size.y as usize + y) * bytes_per_row;
                let source_bytes = cast_slice::<f16, u8>(&self.data[source_start..source_start + self.voxel_size.x as usize]);
                padded[dest_start..dest_start + source_bytes.len()].copy_from_slice(source_bytes);
            }
        }

        gpu.queue().write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &padded,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row as u32),
                rows_per_image: Some(self.voxel_size.y),
            },
            Extent3d {
                width: self.voxel_size.x,
                height: self.voxel_size.y,
                depth_or_array_layers: self.voxel_size.z,
            },
        );
    }

    pub fn none(gpu: &Gpu) -> VolumeMaskBuffer {
        let label = Some(type_name::<Self>());

        let texture = gpu.device().create_texture_with_data(
            gpu.queue(),
            &TextureDescriptor {
                label,
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R16Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            bytes_of(&1.0),
        );

        let settings = VolumeMaskSettings {
            name: "None".to_string(),
            visible: false,
            offset: 0.0,
            width: 0.00,
            inverted: false,
            sdf: false,
        };

        let size = UVec3::new(1, 1, 1);
        let data = vec![f16::from_f32(1.0)];
        Self::from_texture_settings(gpu, texture, settings, size, Mat4::IDENTITY, data)
    }

    fn from_texture_settings(
        gpu: &Gpu,
        texture: Texture,
        settings: VolumeMaskSettings,
        size: UVec3,
        transform: Mat4,
        data: Vec<f16>,
    ) -> Self {
        let label = Some(type_name::<Self>());

        let settings_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytes_of(&settings.to_buffer()),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });

        let view = texture.create_view(&TextureViewDescriptor::default());

        let binding = gpu.device().create_bind_group(&BindGroupDescriptor {
            label,
            layout: &Self::layout(gpu),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: settings_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            texture,
            view,
            voxel_size: size,
            transform,
            data,
            undo: Vec::new(),
            undo_requested: false,
            settings,
            settings_buffer,
            binding,
        }
    }
}

impl Drop for VolumeMaskBuffer {
    fn drop(&mut self) {
        self.texture.destroy();
    }
}
// Not sure if this is the best place for this test, but it is a good place to start.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resection_mask_cuts_the_lower_half_of_the_third_axis() {
        let size = Extent3d {
            width: 4,
            height: 2,
            depth_or_array_layers: 4,
        };
        let data = resection_mask_data(size);

        for z in 0..4 {
            for y in 0..2 {
                for x in 0..4 {
                    let index =
                        x as usize
                            + y as usize * size.width as usize
                            + z as usize * size.width as usize * size.height as usize;
                    let expected = if z < 2 { 0.0 } else { 1.0 };
                    assert_eq!(data[index].to_f32(), expected);
                }
            }
        }
    }
}
