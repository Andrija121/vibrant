use std::{any::type_name, collections::HashMap, mem::size_of};

use bytemuck::{bytes_of, cast_slice, Pod, Zeroable};
use glam::{UVec3, Vec3};
use wgpu::{
    util::DeviceExt, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages, ComputePipeline,
    ComputePipelineDescriptor, Extent3d, PipelineLayoutDescriptor, ShaderStages, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureViewDimension,
};

use crate::{
    asset::volume_mask::{MaskCalculationRole, VolumeMaskBuffer},
    gpu::{readback::Readback, Gpu},
};

const WORKGROUP_EDGE: u32 = 8;
const MAX_DISTANCE: f32 = 1.0e30;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReductionParams {
    size: [u32; 3],
    partial_count: u32,
    has_tumor: u32,
    has_brain: u32,
    has_critical: u32,
    tumor_sdf: u32,
    tumor_inside_positive: u32,
    brain_sdf: u32,
    brain_inside_positive: u32,
    padding: u32,
}

pub struct ResectionMetrics {
    layout: BindGroupLayout,
    mask_pipeline: ComputePipeline,
    total_pipeline: ComputePipeline,
    masks: HashMap<u64, MaskMetrics>,
}

struct MaskMetrics {
    params: Buffer,
    partial_values: Option<Buffer>,
    partial_critical: Option<Buffer>,
    partial_count: u32,
    total: Buffer,
    last_key: Option<MetricKey>,
    generation: u64,
    result: Readback<MetricReadback>,
    critical_key: Option<RoleKey>,
    critical_distance: Option<Texture>,
    critical_error: Option<String>,
    calculation_error: Option<String>,
}

#[derive(Clone, PartialEq, Eq)]
struct MetricKey {
    target_id: u64,
    revision: u64,
    size: UVec3,
    references: Vec<RoleKey>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RoleKey {
    role: MaskCalculationRole,
    index: usize,
    revision: u64,
    sdf: bool,
    inside_positive: bool,
}

#[derive(Clone, Copy)]
struct MetricReadback {
    generation: u64,
    values: [f32; 5],
}

#[derive(Clone, Default)]
struct RoleStatuses {
    tumor: Option<String>,
    brain: Option<String>,
    critical: Option<String>,
}

#[derive(Clone, Default)]
pub struct MaskMetricValues {
    pub removed_volume_cm3: Option<f32>,
    pub removed_status: Option<String>,
    pub eor_percent: Option<f32>,
    pub healthy_tissue_cm3: Option<f32>,
    pub critical_distance_mm: Option<f32>,
    pub critical_warning: bool,
    pub tumor_status: Option<String>,
    pub healthy_status: Option<String>,
    pub critical_status: Option<String>,
}

#[derive(Clone, Copy)]
struct RoleSelection<'a> {
    mask: &'a VolumeMaskBuffer,
    key: RoleKey,
}

struct RoleResolution<'a> {
    tumor: Option<RoleSelection<'a>>,
    brain: Option<RoleSelection<'a>>,
    critical: Option<RoleSelection<'a>>,
    signature: Vec<RoleKey>,
    statuses: RoleStatuses,
}

impl ResectionMetrics {
    pub fn new(gpu: &Gpu) -> Self {
        let layout = gpu
            .device()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(type_name::<Self>()),
                entries: &[
                    texture_layout_entry(0),
                    texture_layout_entry(1),
                    texture_layout_entry(2),
                    texture_layout_entry(3),
                    texture_layout_entry(4),
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_layout_entry(6),
                    storage_layout_entry(7),
                    BindGroupLayoutEntry {
                        binding: 8,
                        visibility: ShaderStages::COMPUTE,
                        ty: BindingType::Buffer {
                            ty: BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = gpu
            .device()
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some(type_name::<Self>()),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let module = gpu.shader("asset/resection_metrics.wgsl");
        let make_pipeline = |label, entry_point| {
            gpu.device()
                .create_compute_pipeline(&ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };

        Self {
            layout,
            mask_pipeline: make_pipeline("resection.metrics.mask", "reduce_mask"),
            total_pipeline: make_pipeline("resection.metrics.total", "reduce_partials"),
            masks: HashMap::new(),
        }
    }

    pub fn update(
        &mut self,
        gpu: &Gpu,
        target_id: u64,
        mask: &VolumeMaskBuffer,
        all_masks: &[VolumeMaskBuffer],
    ) -> bool {
        let references = resolve_references(mask, all_masks);
        let key = MetricKey {
            target_id,
            revision: mask.revision(),
            size: mask.voxel_size(),
            references: references.signature.clone(),
        };

        let Self {
            layout,
            mask_pipeline,
            total_pipeline,
            masks,
        } = self;
        masks
            .entry(target_id)
            .or_insert_with(|| MaskMetrics::new(gpu))
            .update(
                gpu,
                layout,
                mask_pipeline,
                total_pipeline,
                mask,
                references,
                key,
            )
    }

    pub fn values(
        &self,
        target_id: u64,
        mask: &VolumeMaskBuffer,
        all_masks: &[VolumeMaskBuffer],
    ) -> MaskMetricValues {
        let references = resolve_references(mask, all_masks);
        let Some(metrics) = self.masks.get(&target_id) else {
            return values_with_statuses(MaskMetricValues::default(), references.statuses);
        };
        let key = MetricKey {
            target_id,
            revision: mask.revision(),
            size: mask.voxel_size(),
            references: references.signature,
        };
        let ready = metrics.last_key.as_ref() == Some(&key);
        let result = metrics
            .result
            .get()
            .filter(|result| ready && result.generation == metrics.generation);
        let mut values = MaskMetricValues::default();
        values.removed_status = metrics.calculation_error.clone();
        let voxel_volume = voxel_volume_cm3(mask.transform(), mask.voxel_size());

        if let Some(result) = result {
            values.removed_volume_cm3 = Some(result.values[0] * voxel_volume);
            if references.tumor.is_some() {
                values.eor_percent = eor_percent(result.values[1], result.values[2]);
                if values.eor_percent.is_none() {
                    values.tumor_status = Some("The tumor label contains no voxels.".to_owned());
                }
            }
            if references.brain.is_some() {
                values.healthy_tissue_cm3 = Some(result.values[3] * voxel_volume);
            }
            if references.critical.is_some() && result.values[4] < MAX_DISTANCE {
                values.critical_distance_mm = Some(result.values[4]);
                values.critical_warning = result.values[4] <= 5.0;
            } else if references.critical.is_some() {
                values.critical_status =
                    Some("Erase some tissue to measure distance to the structure.".to_owned());
            }
        }

        if let Some(error) = &metrics.critical_error {
            if references
                .critical
                .is_some_and(|critical| metrics.critical_key == Some(critical.key))
            {
                values.critical_status = Some(error.clone());
            }
        }
        if let Some(error) = &metrics.calculation_error {
            if references.tumor.is_some() && values.eor_percent.is_none() {
                values.tumor_status = Some(error.clone());
            }
            if references.brain.is_some() && values.healthy_tissue_cm3.is_none() {
                values.healthy_status = Some(error.clone());
            }
            if references.critical.is_some() && values.critical_distance_mm.is_none() {
                values.critical_status = Some(error.clone());
            }
        }
        values_with_statuses(values, references.statuses)
    }

    pub fn clear(&mut self) {
        self.masks.clear();
    }

    pub fn retain_targets(&mut self, target_ids: &[u64]) {
        self.masks
            .retain(|target_id, _| target_ids.contains(target_id));
    }
}

impl MaskMetrics {
    fn new(gpu: &Gpu) -> Self {
        let params = gpu.device().create_buffer(&BufferDescriptor {
            label: Some("resection.metrics.params"),
            size: size_of::<ReductionParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let total = gpu.device().create_buffer(&BufferDescriptor {
            label: Some("resection.metrics.total"),
            size: (5 * size_of::<f32>()) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            params,
            partial_values: None,
            partial_critical: None,
            partial_count: 0,
            total,
            last_key: None,
            generation: 0,
            result: Readback::new(),
            critical_key: None,
            critical_distance: None,
            critical_error: None,
            calculation_error: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        gpu: &Gpu,
        layout: &BindGroupLayout,
        mask_pipeline: &ComputePipeline,
        total_pipeline: &ComputePipeline,
        mask: &VolumeMaskBuffer,
        references: RoleResolution<'_>,
        key: MetricKey,
    ) -> bool {
        if self.last_key.as_ref() == Some(&key) {
            return false;
        }
        if self.result.is_pending() {
            return false;
        }
        self.last_key = Some(key);
        self.generation = self.generation.wrapping_add(1);
        self.calculation_error = None;

        let critical_ready = match references.critical {
            Some(critical) => match self.update_critical_distance(gpu, critical) {
                Ok(()) => true,
                Err(error) => {
                    self.critical_error = Some(error);
                    false
                }
            },
            None => {
                self.critical_key = None;
                self.critical_distance = None;
                self.critical_error = None;
                false
            }
        };

        let size = mask.voxel_size();
        let groups = UVec3::new(
            size.x.div_ceil(WORKGROUP_EDGE),
            size.y.div_ceil(WORKGROUP_EDGE),
            size.z.div_ceil(WORKGROUP_EDGE),
        );
        let partial_count = u64::from(groups.x) * u64::from(groups.y) * u64::from(groups.z);
        if partial_count > u64::from(u32::MAX) {
            self.calculation_error =
                Some("This volume is too large for GPU metric reduction.".to_owned());
            log::warn!("This volume is too large for GPU metric reduction.");
            return true;
        }
        let partial_count = partial_count as u32;
        let values_bytes = u64::from(partial_count) * 4 * size_of::<f32>() as u64;
        let critical_bytes = u64::from(partial_count) * size_of::<f32>() as u64;
        if values_bytes > gpu.max_buffer_size() || critical_bytes > gpu.max_buffer_size() {
            self.calculation_error =
                Some("This volume is too large for GPU metric reduction.".to_owned());
            log::warn!("This volume is too large for GPU metric reduction.");
            return true;
        }

        if self.partial_count != partial_count {
            self.partial_values = Some(gpu.device().create_buffer(&BufferDescriptor {
                label: Some("resection.metrics.partial_values"),
                size: values_bytes.max(16),
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.partial_critical = Some(gpu.device().create_buffer(&BufferDescriptor {
                label: Some("resection.metrics.partial_critical"),
                size: critical_bytes.max(4),
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.partial_count = partial_count;
        }

        let tumor = references.tumor;
        let brain = references.brain;
        let params = ReductionParams {
            size: size.to_array(),
            partial_count,
            has_tumor: u32::from(tumor.is_some()),
            has_brain: u32::from(brain.is_some()),
            has_critical: u32::from(critical_ready),
            tumor_sdf: u32::from(tumor.is_some_and(|reference| reference.mask.settings().sdf)),
            tumor_inside_positive: u32::from(
                tumor.is_some_and(|reference| reference.mask.settings().sdf_inside_positive),
            ),
            brain_sdf: u32::from(brain.is_some_and(|reference| reference.mask.settings().sdf)),
            brain_inside_positive: u32::from(
                brain.is_some_and(|reference| reference.mask.settings().sdf_inside_positive),
            ),
            padding: 0,
        };
        gpu.queue().write_buffer(&self.params, 0, bytes_of(&params));

        let partial_values = self
            .partial_values
            .as_ref()
            .expect("partial buffers allocated above");
        let partial_critical = self
            .partial_critical
            .as_ref()
            .expect("partial buffers allocated above");
        let view = |texture: &Texture| texture.create_view(&wgpu::TextureViewDescriptor::default());
        let current_view = view(mask.texture());
        let initial_view = view(
            mask.initial_texture()
                .expect("resection layers retain their initial texture"),
        );
        let tumor_texture = tumor.map_or(mask.texture(), |reference| {
            reference
                .mask
                .initial_texture()
                .unwrap_or_else(|| reference.mask.texture())
        });
        let brain_texture = brain.map_or(mask.texture(), |reference| {
            reference
                .mask
                .initial_texture()
                .unwrap_or_else(|| reference.mask.texture())
        });
        let tumor_view = view(tumor_texture);
        let brain_view = view(brain_texture);
        let critical_view = self
            .critical_distance
            .as_ref()
            .map(view)
            .unwrap_or_else(|| view(mask.texture()));
        let bind_group = gpu.device().create_bind_group(&BindGroupDescriptor {
            label: Some("resection.metrics.bind_group"),
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&current_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&initial_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&tumor_view),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&brain_view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&critical_view),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: self.params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: partial_values.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: partial_critical.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: self.total.as_entire_binding(),
                },
            ],
        });

        let mut command = gpu.cmd();
        {
            let mut pass = command.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resection.metrics.mask_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(mask_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups.x, groups.y, groups.z);
        }
        {
            let mut pass = command.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resection.metrics.total_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(total_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        gpu.submit(command);

        let generation = self.generation;
        let gpu = gpu.clone();
        let total = self.total.clone();
        self.result.refresh(async move {
            let values = gpu.read_buffer::<f32>(&total).await?;
            (values.len() >= 5).then(|| MetricReadback {
                generation,
                values: [values[0], values[1], values[2], values[3], values[4]],
            })
        });
        true
    }

    fn update_critical_distance(
        &mut self,
        gpu: &Gpu,
        critical: RoleSelection<'_>,
    ) -> Result<(), String> {
        if self.critical_key == Some(critical.key) {
            if self.critical_distance.is_some() {
                return Ok(());
            }
            if let Some(error) = self.critical_error.as_ref() {
                return Err(error.clone());
            }
        }

        self.critical_key = Some(critical.key);
        self.critical_distance = None;
        self.critical_error = None;
        let distance = critical_distance_field(critical.mask)?;
        let size = critical.mask.voxel_size();
        self.critical_distance = Some(gpu.device().create_texture_with_data(
            gpu.queue(),
            &TextureDescriptor {
                label: Some("resection.metrics.critical_distance"),
                size: Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: size.z,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format: TextureFormat::R32Float,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::wgt::TextureDataOrder::LayerMajor,
            cast_slice(&distance),
        ));
        Ok(())
    }
}

fn texture_layout_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: false },
            view_dimension: TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_layout_entry(binding: u32) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn resolve_references<'a>(
    target: &VolumeMaskBuffer,
    masks: &'a [VolumeMaskBuffer],
) -> RoleResolution<'a> {
    let tumor = resolve_role(
        MaskCalculationRole::Tumor,
        target,
        masks,
        "tumor segmentation",
    );
    let brain = resolve_role(MaskCalculationRole::Brain, target, masks, "brain mask");
    let critical = resolve_role(
        MaskCalculationRole::CriticalStructure,
        target,
        masks,
        "critical-structure mask",
    );
    let mut signature = tumor.signature;
    signature.extend(brain.signature);
    signature.extend(critical.signature);
    RoleResolution {
        tumor: tumor.selection,
        brain: brain.selection,
        critical: critical.selection,
        signature,
        statuses: RoleStatuses {
            tumor: tumor.status,
            brain: brain.status,
            critical: critical.status,
        },
    }
}

struct ResolvedRole<'a> {
    selection: Option<RoleSelection<'a>>,
    signature: Vec<RoleKey>,
    status: Option<String>,
}

fn resolve_role<'a>(
    role: MaskCalculationRole,
    target: &VolumeMaskBuffer,
    masks: &'a [VolumeMaskBuffer],
    label: &str,
) -> ResolvedRole<'a> {
    let candidates = masks
        .iter()
        .enumerate()
        .filter(|(_, mask)| mask.settings().calculation_role == role)
        .collect::<Vec<_>>();
    let signature = candidates
        .iter()
        .map(|(index, mask)| RoleKey {
            role,
            index: *index,
            revision: mask.revision(),
            sdf: mask.settings().sdf,
            inside_positive: mask.settings().sdf_inside_positive,
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return ResolvedRole {
            selection: None,
            signature,
            status: Some(format!("Assign a {label} role in the Masks tab.")),
        };
    }
    let aligned = candidates
        .iter()
        .filter(|(_, mask)| same_grid(target, mask))
        .collect::<Vec<_>>();
    if aligned.len() > 1 {
        return ResolvedRole {
            selection: None,
            signature,
            status: Some(format!(
                "Only one aligned {label} can be assigned to this volume."
            )),
        };
    }
    if aligned.is_empty() {
        return ResolvedRole {
            selection: None,
            signature,
            status: Some(format!(
                "The {label} must have the same voxel grid and affine as this volume."
            )),
        };
    }

    let (index, mask) = aligned[0];
    let key = signature
        .iter()
        .find(|key| key.index == *index)
        .copied()
        .expect("the selected role mask has a signature");
    ResolvedRole {
        selection: Some(RoleSelection { mask, key }),
        signature,
        status: None,
    }
}

fn same_grid(a: &VolumeMaskBuffer, b: &VolumeMaskBuffer) -> bool {
    a.voxel_size() == b.voxel_size()
        && a.transform()
            .to_cols_array()
            .iter()
            .zip(b.transform().to_cols_array())
            .all(|(a, b)| (a - b).abs() <= 1.0e-5)
}

/*
fn values_with_statuses(mut values: MaskMetricValues, statuses: RoleStatuses) -> MaskMetricValues {
    let tumor_missing = statuses.tumor.is_some();
    let brain_missing = statuses.brain.is_some();
    values.tumor_status = values.tumor_status.or(statuses.tumor);
    values.healthy_status = values.healthy_status.or_else(|| {
        if tumor_missing || brain_missing {
            Some("Healthy tissue requires aligned Brain and Tumor masks.".to_owned())
        } else {
            None
        }
    });
    values.critical_status = values.critical_status.or(statuses.critical);
    values
}
*/

// Removes the error status that previously complained when a Brain mask was assigned without a Tumor mask.
fn values_with_statuses(mut values: MaskMetricValues, statuses: RoleStatuses) -> MaskMetricValues {
    values.tumor_status = values.tumor_status.or(statuses.tumor);
    values.healthy_status = values.healthy_status.or(statuses.brain);
    values.critical_status = values.critical_status.or(statuses.critical);
    values
}

fn voxel_volume_cm3(world_to_texture: glam::Mat4, size: UVec3) -> f32 {
    world_to_texture.inverse().determinant().abs() / size.element_product() as f32 / 1000.0
}

fn eor_percent(removed_tumor_voxels: f32, total_tumor_voxels: f32) -> Option<f32> {
    (total_tumor_voxels > 0.0).then(|| removed_tumor_voxels / total_tumor_voxels * 100.0)
}

fn critical_distance_field(mask: &VolumeMaskBuffer) -> Result<Vec<f32>, String> {
    let size = mask.voxel_size();
    let sdf = mask.settings().sdf;
    let inside_positive = mask.settings().sdf_inside_positive;
    let seeds = mask
        .original_data()
        .iter()
        .map(|value| label_inside(value.to_f32(), sdf, inside_positive))
        .collect::<Vec<_>>();
    if !seeds.iter().any(|seed| *seed) {
        return Err("The critical-structure mask contains no inside voxels.".to_owned());
    }

    let world_from_texture = mask.transform().inverse();
    let scale = Vec3::ONE / size.as_vec3();
    let axes = [
        world_from_texture.transform_vector3(Vec3::X * scale.x),
        world_from_texture.transform_vector3(Vec3::Y * scale.y),
        world_from_texture.transform_vector3(Vec3::Z * scale.z),
    ];
    let spacing = axes.map(Vec3::length);
    if spacing
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err("Critical-distance voxel spacing is invalid.".to_owned());
    }
    for (index, a) in axes.iter().enumerate() {
        for b in axes.iter().skip(index + 1) {
            if a.dot(*b).abs() > a.length() * b.length() * 1.0e-4 {
                return Err(
                    "Critical distance requires an orthogonal voxel grid; resample the mask."
                        .to_owned(),
                );
            }
        }
    }

    Ok(euclidean_distance_transform(&seeds, size, spacing))
}

fn label_inside(value: f32, sdf: bool, inside_positive: bool) -> bool {
    if sdf {
        if inside_positive {
            value > 0.0
        } else {
            value < 0.0
        }
    } else {
        value > 0.0
    }
}

fn euclidean_distance_transform(seeds: &[bool], size: UVec3, spacing: [f32; 3]) -> Vec<f32> {
    let width = size.x as usize;
    let height = size.y as usize;
    let depth = size.z as usize;
    let count = width * height * depth;
    let mut current = seeds
        .iter()
        .map(|seed| if *seed { 0.0 } else { f32::INFINITY })
        .collect::<Vec<_>>();
    let mut next = vec![f32::INFINITY; count];
    let mut line_in = Vec::new();
    let mut line_out = Vec::new();
    let max_axis = width.max(height).max(depth);
    let mut vertices = vec![0usize; max_axis];
    let mut boundaries = vec![0.0f64; max_axis + 1];

    for axis in 0..3 {
        let length = [width, height, depth][axis];
        line_in.resize(length, f32::INFINITY);
        line_out.resize(length, f32::INFINITY);
        match axis {
            0 => {
                for z in 0..depth {
                    for y in 0..height {
                        let start = y * width + z * width * height;
                        transform_line(
                            &current[start..start + width],
                            &mut next[start..start + width],
                            spacing[axis],
                            &mut vertices,
                            &mut boundaries,
                        );
                    }
                }
            }
            1 => {
                for z in 0..depth {
                    for x in 0..width {
                        for y in 0..height {
                            line_in[y] = current[x + y * width + z * width * height];
                        }
                        transform_line(
                            &line_in,
                            &mut line_out,
                            spacing[axis],
                            &mut vertices,
                            &mut boundaries,
                        );
                        for y in 0..height {
                            next[x + y * width + z * width * height] = line_out[y];
                        }
                    }
                }
            }
            _ => {
                for y in 0..height {
                    for x in 0..width {
                        for z in 0..depth {
                            line_in[z] = current[x + y * width + z * width * height];
                        }
                        transform_line(
                            &line_in,
                            &mut line_out,
                            spacing[axis],
                            &mut vertices,
                            &mut boundaries,
                        );
                        for z in 0..depth {
                            next[x + y * width + z * width * height] = line_out[z];
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut current, &mut next);
    }

    current.into_iter().map(f32::sqrt).collect()
}

fn transform_line(
    input: &[f32],
    output: &mut [f32],
    spacing: f32,
    vertices: &mut [usize],
    boundaries: &mut [f64],
) {
    let Some(first_finite) = input.iter().position(|value| value.is_finite()) else {
        output.fill(f32::INFINITY);
        return;
    };
    let weight = f64::from(spacing) * f64::from(spacing);
    let mut k = 0usize;
    vertices[0] = first_finite;
    boundaries[0] = f64::NEG_INFINITY;
    boundaries[1] = f64::INFINITY;

    for q in first_finite + 1..input.len() {
        if !input[q].is_finite() {
            continue;
        }
        let mut intersection = parabola_intersection(input, q, vertices[k], weight);
        while intersection <= boundaries[k] && k > 0 {
            k -= 1;
            intersection = parabola_intersection(input, q, vertices[k], weight);
        }
        k += 1;
        vertices[k] = q;
        boundaries[k] = intersection;
        boundaries[k + 1] = f64::INFINITY;
    }

    k = 0;
    for q in 0..input.len() {
        while boundaries[k + 1] < q as f64 {
            k += 1;
        }
        let delta = q as f64 - vertices[k] as f64;
        output[q] = (f64::from(input[vertices[k]]) + weight * delta * delta) as f32;
    }
}

fn parabola_intersection(input: &[f32], q: usize, vertex: usize, weight: f64) -> f64 {
    let q = q as f64;
    let vertex = vertex as f64;
    (f64::from(input[q as usize]) + weight * q * q
        - f64::from(input[vertex as usize])
        - weight * vertex * vertex)
        / (2.0 * weight * (q - vertex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_volume_uses_world_space_scale_and_cm3() {
        let world_to_texture = glam::Mat4::from_scale(Vec3::new(0.1, 0.2, 0.05));
        let size = UVec3::new(10, 5, 20);
        assert!((voxel_volume_cm3(world_to_texture, size) - 0.001).abs() < 1e-6);
    }

    #[test]
    fn distance_transform_respects_anisotropic_voxel_spacing() {
        let size = UVec3::splat(3);
        let mut seeds = vec![false; 27];
        seeds[1 + 1 * 3 + 1 * 9] = true;
        let distances = euclidean_distance_transform(&seeds, size, [1.0, 2.0, 3.0]);

        assert_eq!(distances[1 + 1 * 3 + 1 * 9], 0.0);
        assert!((distances[2 + 1 * 3 + 1 * 9] - 1.0).abs() < 1e-5);
        assert!((distances[1 + 2 * 3 + 1 * 9] - 2.0).abs() < 1e-5);
        assert!((distances[1 + 1 * 3 + 2 * 9] - 3.0).abs() < 1e-5);
        assert!((distances[2 + 2 * 3 + 2 * 9] - 14.0f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn sdf_polarity_selects_inside_sign() {
        assert!(label_inside(0.5, true, true));
        assert!(!label_inside(-0.5, true, true));
        assert!(label_inside(-0.5, true, false));
        assert!(!label_inside(0.5, true, false));
        assert!(label_inside(0.25, false, false));
    }

    #[test]
    fn eor_is_removed_tumor_over_original_tumor() {
        assert_eq!(eor_percent(25.0, 100.0), Some(25.0));
        assert_eq!(eor_percent(0.0, 100.0), Some(0.0));
        assert_eq!(eor_percent(0.0, 0.0), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn reduction_shader_passes_wgsl_validation() {
        assert_eq!(size_of::<ReductionParams>(), 48);
        let module = naga::front::wgsl::parse_str(include_str!("resection_metrics.wgsl"))
            .expect("resection metrics WGSL should parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("resection metrics WGSL should validate");
    }
}
