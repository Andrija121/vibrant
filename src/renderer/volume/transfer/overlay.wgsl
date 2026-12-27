use color;

struct MaskSettings {
    visible: u32,
    invert: u32,
    sdf: u32,
    offset: f32,
    width: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    color: vec4<f32>,
}

@group(0) @binding(0) var ABSORPTION: texture_storage_3d<r32uint, read_write>;
@group(0) @binding(1) var SCATTERING: texture_storage_3d<r32uint, read_write>;
@group(0) @binding(2) var PROPERTIES: texture_storage_3d<r32uint, read_write>;
@group(0) @binding(3) var<uniform> OUTPUT_TO_WORLD: mat4x4<f32>;

@group(1) @binding(0) var MASK: texture_3d<f32>;
@group(1) @binding(1) var<uniform> MASK_SETTINGS: MaskSettings;
@group(1) @binding(2) var<uniform> WORLD_TO_MASK: mat4x4<f32>;

@compute
@workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) voxel: vec3<u32>) {
    let dimensions = textureDimensions(ABSORPTION);
    if any(voxel >= dimensions) || MASK_SETTINGS.visible == 0u || MASK_SETTINGS.color.a <= 0.0 {
        return;
    }

    let output_uv = (vec3<f32>(voxel) + 0.5) / vec3<f32>(dimensions);
    let world = OUTPUT_TO_WORLD * vec4<f32>(output_uv, 1.0);
    let uv = (WORLD_TO_MASK * vec4<f32>(world.xyz, 1.0)).xyz;
    if any(uv < vec3<f32>(0.0)) || any(uv >= vec3<f32>(1.0)) {
        return;
    }

    let mask_dimensions = textureDimensions(MASK);
    let mask_voxel = min(
        vec3<u32>(uv * vec3<f32>(mask_dimensions)),
        mask_dimensions - vec3<u32>(1u),
    );
    var coverage = textureLoad(MASK, vec3<i32>(mask_voxel), 0).r;

    if MASK_SETTINGS.sdf != 0u {
        let offset = 0.1 * MASK_SETTINGS.offset;
        let width = 0.01 * MASK_SETTINGS.width;
        coverage = 1.0 - smoothstep(offset - width, offset + width, coverage);
    }
    coverage = clamp(coverage, 0.0, 1.0);
    if MASK_SETTINGS.invert != 0u {
        coverage = 1.0 - coverage;
    }

    let density = coverage * MASK_SETTINGS.color.a * 0.25;
    if density <= 0.0 {
        return;
    }

    let overlay_absorption = (vec3<f32>(1.0) - MASK_SETTINGS.color.rgb) * density;
    let overlay_scattering = MASK_SETTINGS.color.rgb * density;
    let old_absorption = unpack_rgb(unpack4x8unorm(textureLoad(ABSORPTION, vec3<i32>(voxel)).x));
    let old_scattering = unpack_rgb(unpack4x8unorm(textureLoad(SCATTERING, vec3<i32>(voxel)).x));
    let old_properties = unpack_rgb(unpack4x8unorm(textureLoad(PROPERTIES, vec3<i32>(voxel)).x));

    textureStore(
        ABSORPTION,
        vec3<i32>(voxel),
        vec4<u32>(pack4x8unorm(pack_rgb(old_absorption + overlay_absorption))),
    );
    textureStore(
        SCATTERING,
        vec3<i32>(voxel),
        vec4<u32>(pack4x8unorm(pack_rgb(old_scattering + overlay_scattering))),
    );
    textureStore(
        PROPERTIES,
        vec3<i32>(voxel),
        vec4<u32>(pack4x8unorm(pack_rgb(old_properties + vec3<f32>(1.0, 1.0, 0.0) * density))),
    );
}
