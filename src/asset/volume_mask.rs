use std::{
    any::type_name,
    sync::atomic::{AtomicU64, Ordering},
};

use bytemuck::{bytes_of, checked::cast_slice, Pod, Zeroable};
use glam::{Mat4, UVec3, Vec3};
use half::f16;
use wgpu::{
    util::{BufferInitDescriptor, DeviceExt},
    wgt::TextureDataOrder,
    *,
};

use crate::{file::VolumeFile, gpu::Gpu};

const HISTORY_LIMIT: usize = 10;
static NEXT_MASK_ID: AtomicU64 = AtomicU64::new(0);
const MASK_COLORS: [[f32; 3]; 8] = [
    [0.95, 0.25, 0.20],
    [0.20, 0.65, 0.95],
    [0.25, 0.80, 0.40],
    [0.95, 0.65, 0.15],
    [0.70, 0.35, 0.90],
    [0.15, 0.75, 0.75],
    [0.95, 0.35, 0.60],
    [0.65, 0.75, 0.20],
];

fn next_mask_id() -> u64 {
    NEXT_MASK_ID.fetch_add(1, Ordering::Relaxed)
}

fn default_mask_color(name: &str) -> [f32; 3] {
    let hash = name.bytes().fold(0usize, |hash, byte| {
        hash.wrapping_mul(31).wrapping_add(byte as usize)
    });
    MASK_COLORS[hash % MASK_COLORS.len()]
}

fn find_mask_ray_hit(
    data: &[f16],
    voxel_size: UVec3,
    transform: Mat4,
    origin: Vec3,
    direction: Vec3,
) -> Option<Vec3> {
    if voxel_size.min_element() == 0
        || !origin.is_finite()
        || !direction.is_finite()
        || direction.length_squared() <= 1e-12
    {
        return None;
    }

    let direction = direction.normalize();
    let inverse = transform.inverse();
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
        let uv = transform.transform_point3(world);
        if uv.x < 0.0 || uv.y < 0.0 || uv.z < 0.0 || uv.x > 1.0 || uv.y > 1.0 || uv.z > 1.0 {
            continue;
        }

        let voxel = (uv * voxel_size.as_vec3()).as_uvec3();
        let voxel = UVec3::new(
            voxel.x.min(voxel_size.x.saturating_sub(1)),
            voxel.y.min(voxel_size.y.saturating_sub(1)),
            voxel.z.min(voxel_size.z.saturating_sub(1)),
        );
        let index = voxel.x as usize
            + voxel.y as usize * voxel_size.x as usize
            + voxel.z as usize * voxel_size.x as usize * voxel_size.y as usize;
        if data.get(index).is_some_and(|value| value.to_f32() > 0.5) {
            return Some(world);
        }
    }
    None
}

fn erase_sphere_data(
    data: &mut [f16],
    stroke_snapshot: &[f16],
    voxel_size: UVec3,
    voxel_to_world: Mat4,
    center: Vec3,
    radius: f32,
    sensitivity: f32,
    erase_target: f32,
) -> bool {
    let strength = sensitivity.clamp(0.0, 100.0) / 100.0;
    if strength == 0.0 {
        return false;
    }

    let radius_squared = radius * radius;
    let mut changed = false;
    for z in 0..voxel_size.z {
        for y in 0..voxel_size.y {
            for x in 0..voxel_size.x {
                let uv = (UVec3::new(x, y, z).as_vec3() + Vec3::splat(0.5)) / voxel_size.as_vec3();
                let world = voxel_to_world.transform_point3(uv);
                if world.distance_squared(center) > radius_squared {
                    continue;
                }

                let index = x as usize
                    + y as usize * voxel_size.x as usize
                    + z as usize * voxel_size.x as usize * voxel_size.y as usize;
                let Some(original) = stroke_snapshot.get(index).copied() else {
                    continue;
                };
                if data[index] != original {
                    continue;
                }

                let reduced = f16::from_f32(
                    original.to_f32() + (erase_target - original.to_f32()) * strength,
                );
                if reduced != data[index] {
                    data[index] = reduced;
                    changed = true;
                }
            }
        }
    }
    changed
}

#[derive(Debug, Clone)]
pub struct VolumeMaskSettings {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub sdf: bool,
    pub sdf_inside_positive: bool,
    pub inverted: bool,
    pub offset: f32,
    pub width: f32,
    pub color: [f32; 3],
    pub calculation_role: MaskCalculationRole,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum MaskCalculationRole {
    #[default]
    Reference,
    Tumor,
    Brain,
    CriticalStructure,
}

impl MaskCalculationRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Reference => "Reference only",
            Self::Tumor => "Tumor",
            Self::Brain => "Brain (for healthy tissue)",
            Self::CriticalStructure => "Critical structure",
        }
    }
}

impl VolumeMaskSettings {
    fn to_buffer(&self) -> VolumeMaskSettingsBuffer {
        let [r, g, b] = self.color;
        let strength = r.max(g).max(b).clamp(0.0, 1.0);
        let linear = egui::Rgba::from_srgba_unmultiplied(
            (r.clamp(0.0, 1.0) * 255.0) as u8,
            (g.clamp(0.0, 1.0) * 255.0) as u8,
            (b.clamp(0.0, 1.0) * 255.0) as u8,
            255,
        );

        VolumeMaskSettingsBuffer {
            visible: self.visible as u32,
            invert: self.inverted as u32,
            sdf: self.sdf as u32,
            offset: self.offset,
            width: self.width,
            _pad: [0.0; 3],
            color: [linear.r(), linear.g(), linear.b(), strength],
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
    _pad: [f32; 3],
    color: [f32; 4],
}

pub struct VolumeMaskBuffer {
    texture: Texture,
    initial_texture: Option<Texture>,
    //view: TextureView,
    // TODO(MASK-CPU-001): This CPU-side voxel copy is the prototype erase
    // storage. Replace it with a writable GPU 3D mask texture and retain only
    // GPU resources and immutable initial-mask metadata in the final version.
    voxel_size: UVec3,
    transform: Mat4,
    data: Vec<f16>,
    original_data: Vec<f16>,
    undo: Vec<Vec<f16>>,
    redo: Vec<Vec<f16>>,
    stroke_snapshot: Option<Vec<f16>>,
    stroke_active: bool,
    revision: u64,
    settings: VolumeMaskSettings,
    transform_buffer: Buffer,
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

        let name = file.name().to_string();
        let settings = VolumeMaskSettings {
            id: next_mask_id(),
            color: default_mask_color(&name),
            name,
            visible: true,
            offset: 0.0,
            width: 0.02,
            inverted: false,
            sdf: file.is_signed(),
            sdf_inside_positive: false,
            calculation_role: MaskCalculationRole::Reference,
        };

        Self::from_texture_settings(
            gpu,
            texture,
            settings,
            file.size(),
            file.transform(),
            data,
            true,
        )
    }

    pub fn empty(gpu: &Gpu, size: Extent3d, transform: Mat4, name: String) -> Self {
        Self::filled(gpu, size, transform, name, 0.0, true)
    }

    pub fn resection(gpu: &Gpu, size: Extent3d, transform: Mat4, name: String) -> Self {
        Self::filled(gpu, size, transform, name, 1.0, true)
    }

    fn filled(
        gpu: &Gpu,
        size: Extent3d,
        transform: Mat4,
        name: String,
        value: f32,
        retain_initial: bool,
    ) -> Self {
        let label = Some(type_name::<Self>());

        let voxel_count =
            size.width as usize * size.height as usize * size.depth_or_array_layers as usize;
        let data = vec![f16::from_f32(value); voxel_count];
        let voxel_size = UVec3::new(size.width, size.height, size.depth_or_array_layers);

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

        let color = default_mask_color(&name);
        let settings = VolumeMaskSettings {
            id: next_mask_id(),
            name,
            visible: true,
            offset: 0.0,
            width: 0.02,
            inverted: false,
            sdf: false,
            color,
            sdf_inside_positive: false,
            calculation_role: MaskCalculationRole::Reference,
        };
        Self::from_texture_settings(
            gpu,
            texture,
            settings,
            voxel_size,
            transform,
            data,
            retain_initial,
        )
    }

    pub fn size(&self) -> Extent3d {
        self.texture.size()
    }

    pub fn texture(&self) -> &Texture {
        &self.texture
    }

    pub(crate) fn initial_texture(&self) -> Option<&Texture> {
        self.initial_texture.as_ref()
    }

    pub fn revision(&self) -> u64 {
        self.revision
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
                    BindGroupLayoutEntry {
                        binding: 2,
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

    pub fn data(&self) -> &[f16] {
        &self.data
    }

    pub fn original_data(&self) -> &[f16] {
        &self.original_data
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn undo(&mut self, gpu: &Gpu) -> bool {
        self.finish_stroke();
        if let Some(previous) = self.undo.pop() {
            self.redo.push(std::mem::replace(&mut self.data, previous));
            self.upload(gpu);
            true
        } else {
            false
        }
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    pub fn redo(&mut self, gpu: &Gpu) -> bool {
        self.finish_stroke();
        if let Some(next) = self.redo.pop() {
            let current = std::mem::replace(&mut self.data, next);
            self.push_undo(current);
            self.upload(gpu);
            true
        } else {
            false
        }
    }

    pub fn can_reset(&self) -> bool {
        self.data != self.original_data
    }

    pub fn reset(&mut self, gpu: &Gpu) -> bool {
        self.finish_stroke();
        if !self.can_reset() {
            return false;
        }

        self.push_undo(self.data.clone());
        self.redo.clear();
        self.data.clone_from(&self.original_data);
        self.upload(gpu);
        true
    }

    fn push_undo(&mut self, snapshot: Vec<f16>) {
        if self.undo.len() == HISTORY_LIMIT {
            self.undo.remove(0);
        }
        self.undo.push(snapshot);
    }

    pub fn finish_stroke(&mut self) {
        self.stroke_active = false;
        if let Some(snapshot) = self.stroke_snapshot.take() {
            if snapshot != self.data {
                self.push_undo(snapshot);
                self.redo.clear();
            }
        }
    }

    /// Finds the first mask voxel intersected by a world-space ray.
    // TODO(MASK-PICK-001): This CPU AABB/ray traversal is only for the
    // prototype. A GPU compute shader can edit a sphere directly once the
    // brush center and radius are uploaded to GPU.
    pub fn ray_hit(&self, origin: Vec3, direction: Vec3) -> Option<Vec3> {
        find_mask_ray_hit(
            &self.data,
            self.voxel_size,
            self.transform,
            origin,
            direction,
        )
    }

    /// Applies one sensitivity-scaled erase to voxels in a spherical region.
    // TODO(MASK-CPU-002): Replace the nested CPU voxel loop and write_texture
    // upload with a WGSL compute shader operating on the mask texture.
    pub fn erase_sphere(
        &mut self,
        gpu: &Gpu,
        center: Vec3,
        radius: f32,
        sensitivity: f32,
        stroke_start: bool,
    ) -> bool {
        if stroke_start && self.stroke_active {
            self.finish_stroke();
        }
        if stroke_start || !self.stroke_active {
            self.stroke_active = true;
            self.stroke_snapshot = Some(self.data.clone());
        }

        let changed = {
            let snapshot = self
                .stroke_snapshot
                .as_ref()
                .expect("an active stroke always has a snapshot");
            erase_sphere_data(
                &mut self.data,
                snapshot,
                self.voxel_size,
                self.transform.inverse(),
                center,
                radius,
                sensitivity,
                if self.settings.sdf {
                    if self.settings.sdf_inside_positive {
                        -1.0
                    } else {
                        1.0
                    }
                } else {
                    0.0
                },
            )
        };
        if changed {
            self.upload(gpu);
        }
        changed
    }

    fn upload(&mut self, gpu: &Gpu) {
        let row_bytes = self.voxel_size.x as usize * size_of::<f16>();
        let bytes_per_row = (row_bytes + 255) & !255;
        let mut padded =
            vec![0u8; bytes_per_row * self.voxel_size.y as usize * self.voxel_size.z as usize];

        for z in 0..self.voxel_size.z as usize {
            for y in 0..self.voxel_size.y as usize {
                let source_start =
                    (z * self.voxel_size.y as usize + y) * self.voxel_size.x as usize;
                let dest_start = (z * self.voxel_size.y as usize + y) * bytes_per_row;
                let source_bytes = cast_slice::<f16, u8>(
                    &self.data[source_start..source_start + self.voxel_size.x as usize],
                );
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
        self.revision = self.revision.wrapping_add(1);
    }

    pub fn none(gpu: &Gpu) -> VolumeMaskBuffer {
        let label = Some(type_name::<Self>());
        let size = UVec3::new(1, 1, 1);
        let data = vec![f16::from_f32(1.0)];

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
            cast_slice(&data),
        );

        let settings = VolumeMaskSettings {
            id: next_mask_id(),
            name: "None".to_string(),
            visible: false,
            offset: 0.0,
            width: 0.00,
            inverted: false,
            sdf: false,
            color: [0.0, 0.0, 0.0],
            sdf_inside_positive: false,
            calculation_role: MaskCalculationRole::Reference,
        };

        Self::from_texture_settings(gpu, texture, settings, size, Mat4::IDENTITY, data, false)
    }

    fn from_texture_settings(
        gpu: &Gpu,
        texture: Texture,
        settings: VolumeMaskSettings,
        size: UVec3,
        transform: Mat4,
        data: Vec<f16>,
        retain_initial: bool,
    ) -> Self {
        let label = Some(type_name::<Self>());

        let initial_texture = if retain_initial {
            Some(gpu.device().create_texture_with_data(
                gpu.queue(),
                &TextureDescriptor {
                    label: Some("resection.mask.initial"),
                    size: Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: size.z,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D3,
                    format: TextureFormat::R16Float,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                TextureDataOrder::LayerMajor,
                cast_slice(&data),
            ))
        } else {
            None
        };

        let settings_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label,
            contents: bytes_of(&settings.to_buffer()),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        });
        let transform_buffer = gpu.device().create_buffer_init(&BufferInitDescriptor {
            label: Some("volume.mask.transform"),
            contents: bytes_of(&transform),
            usage: BufferUsages::UNIFORM,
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
                BindGroupEntry {
                    binding: 2,
                    resource: transform_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            texture,
            initial_texture,
            //view,
            voxel_size: size,
            transform,
            original_data: data.clone(),
            data,
            undo: Vec::new(),
            redo: Vec::new(),
            stroke_snapshot: None,
            stroke_active: false,
            revision: 0,
            settings,
            transform_buffer,
            settings_buffer,
            binding,
        }
    }
}

impl Drop for VolumeMaskBuffer {
    fn drop(&mut self) {
        self.texture.destroy();
        if let Some(texture) = &self.initial_texture {
            texture.destroy();
        }
        self.transform_buffer.destroy();
    }
}
// Not sure if this is the best place for this test, but it is a good place to start.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_hit_stays_on_the_mouse_ray_instead_of_snapping_to_voxel_center() {
        let voxel_size = UVec3::splat(4);
        let data = vec![f16::from_f32(1.0); voxel_size.element_product() as usize];
        let origin = Vec3::new(-1.0, 0.3, 0.3);
        let direction = Vec3::X;

        let hit = find_mask_ray_hit(&data, voxel_size, Mat4::IDENTITY, origin, direction)
            .expect("ray should intersect the mask");

        assert!((hit.y - origin.y).abs() < 1e-5);
        assert!((hit.z - origin.z).abs() < 1e-5);
        assert!(hit.x.abs() < 1e-5);
    }

    #[test]
    fn sensitivity_reduces_each_voxel_once_per_stroke() {
        let voxel_size = UVec3::splat(4);
        let mut data = vec![f16::from_f32(1.0); voxel_size.element_product() as usize];
        let center = Vec3::splat(0.5);
        let snapshot = data.clone();

        assert!(erase_sphere_data(
            &mut data,
            &snapshot,
            voxel_size,
            Mat4::IDENTITY,
            center,
            0.75,
            25.0,
            0.0,
        ));
        let index =
            2 + 2 * voxel_size.x as usize + 2 * voxel_size.x as usize * voxel_size.y as usize;
        assert!((data[index].to_f32() - 0.75).abs() < 1e-3);

        assert!(!erase_sphere_data(
            &mut data,
            &snapshot,
            voxel_size,
            Mat4::IDENTITY,
            center,
            0.75,
            25.0,
            0.0,
        ));
        assert!((data[index].to_f32() - 0.75).abs() < 1e-3);

        let next_stroke = data.clone();
        assert!(erase_sphere_data(
            &mut data,
            &next_stroke,
            voxel_size,
            Mat4::IDENTITY,
            center,
            0.75,
            25.0,
            0.0,
        ));
        assert!((data[index].to_f32() - 0.5625).abs() < 1e-3);
    }

    #[test]
    fn signed_distance_brush_moves_voxels_to_the_outside_value() {
        let voxel_size = UVec3::splat(2);
        let mut data = vec![f16::from_f32(-1.0); voxel_size.element_product() as usize];
        let snapshot = data.clone();

        assert!(erase_sphere_data(
            &mut data,
            &snapshot,
            voxel_size,
            Mat4::IDENTITY,
            Vec3::splat(0.5),
            1.0,
            100.0,
            1.0,
        ));
        assert!(data.iter().all(|value| value.to_f32() == 1.0));
    }
}
