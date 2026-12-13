struct Params {
    size: vec3<u32>,
    partial_count: u32,
    has_tumor: u32,
    has_brain: u32,
    has_critical: u32,
    tumor_sdf: u32,
    tumor_inside_positive: u32,
    brain_sdf: u32,
    brain_inside_positive: u32,
    _padding: u32,
}

@group(0) @binding(0) var mask_texture: texture_3d<f32>;
@group(0) @binding(1) var initial_mask_texture: texture_3d<f32>;
@group(0) @binding(2) var tumor_texture: texture_3d<f32>;
@group(0) @binding(3) var brain_texture: texture_3d<f32>;
@group(0) @binding(4) var critical_distance_texture: texture_3d<f32>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> partial_values: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> partial_critical: array<f32>;
@group(0) @binding(8) var<storage, read_write> total: array<f32>;

var<workgroup> value_sums: array<vec4<f32>, 512>;
var<workgroup> critical_minima: array<f32, 512>;

fn label_value(value: f32, sdf: u32, inside_positive: u32) -> f32 {
    if sdf != 0u {
        if inside_positive != 0u && value > 0.0 {
            return 1.0;
        }
        if inside_positive == 0u && value < 0.0 {
            return 1.0;
        }
        return 0.0;
    }
    return select(0.0, 1.0, value > 0.0);
}

@compute @workgroup_size(8, 8, 8)
fn reduce_mask(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    var values = vec4<f32>(0.0);
    var critical_distance = 1.0e30;
    if all(global_id < params.size) {
        let voxel = vec3<i32>(global_id);
        let current = textureLoad(mask_texture, voxel, 0).r;
        let initial = textureLoad(initial_mask_texture, voxel, 0).r;
        let removed = clamp(initial - current, 0.0, 1.0);

        var tumor = 0.0;
        if params.has_tumor != 0u {
            tumor = label_value(
                textureLoad(tumor_texture, voxel, 0).r,
                params.tumor_sdf,
                params.tumor_inside_positive,
            );
            values.y = removed * tumor;
            values.z = tumor;
        }

        var brain = 0.0;
        if params.has_brain != 0u {
            brain = label_value(
                textureLoad(brain_texture, voxel, 0).r,
                params.brain_sdf,
                params.brain_inside_positive,
            );
            values.w = removed * brain * (1.0 - tumor);
        }

        // Only count removed voxels that belong to brain or tumor tissue (ignore air)
        let tissue = max(tumor, brain);
        let has_tissue_masks = (params.has_tumor != 0u) || (params.has_brain != 0u);
        let tissue_removed = select(removed, removed * tissue, has_tissue_masks);
        values.x = tissue_removed;

        if params.has_critical != 0u && tissue_removed > 0.0 {
            critical_distance = textureLoad(critical_distance_texture, voxel, 0).r;
        }
    }
    value_sums[local_index] = values;
    critical_minima[local_index] = critical_distance;
    workgroupBarrier();

    var stride = 256u;
    loop {
        if local_index < stride {
            value_sums[local_index] += value_sums[local_index + stride];
            critical_minima[local_index] =
                min(critical_minima[local_index], critical_minima[local_index + stride]);
        }
        workgroupBarrier();
        if stride == 1u {
            break;
        }
        stride /= 2u;
    }

    if local_index == 0u {
        let group_count_x = (params.size.x + 7u) / 8u;
        let group_count_y = (params.size.y + 7u) / 8u;
        let index = workgroup_id.x
            + workgroup_id.y * group_count_x
            + workgroup_id.z * group_count_x * group_count_y;
        partial_values[index] = value_sums[0];
        partial_critical[index] = critical_minima[0];
    }
}

@compute @workgroup_size(256)
fn reduce_partials(
    @builtin(local_invocation_index) local_index: u32,
) {
    var values = vec4<f32>(0.0);
    var critical_distance = 1.0e30;
    var index = local_index;
    loop {
        if index >= params.partial_count {
            break;
        }
        values += partial_values[index];
        critical_distance = min(critical_distance, partial_critical[index]);
        index += 256u;
    }
    value_sums[local_index] = values;
    critical_minima[local_index] = critical_distance;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if local_index < stride {
            value_sums[local_index] += value_sums[local_index + stride];
            critical_minima[local_index] =
                min(critical_minima[local_index], critical_minima[local_index + stride]);
        }
        workgroupBarrier();
        if stride == 1u {
            break;
        }
        stride /= 2u;
    }

    if local_index == 0u {
        total[0] = value_sums[0].x;
        total[1] = value_sums[0].y;
        total[2] = value_sums[0].z;
        total[3] = value_sums[0].w;
        total[4] = critical_minima[0];
    }
}
