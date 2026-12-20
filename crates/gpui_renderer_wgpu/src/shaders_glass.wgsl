// Glass (Vesper L0-10/L0-14 spike), the WGSL port of the Metal pass. The
// renderer blurs everything drawn before a glass batch into a half-resolution
// dual-Kawase pyramid, then draws each glass shape by sampling the blur through
// a lens that bends its edge band. The instance transport defines `load_glass`.

struct Glass {
    index_in_batch: u32,
    pad: u32,
    bounds: Bounds,
    content_mask: Bounds,
    corner_radius: f32,
    bezel: f32,
    refraction: f32,
    rim: f32,
    tint: Hsla,
    dispersion: f32,
    frost: f32,
    padding: vec2<u32>,
    optics: GlassOptics,
}

// Patch 0014: gpui::GlassOptics. A term draws only when its bit is set in `terms`.
struct GlassOptics {
    saturation: f32,
    range_low: f32,
    range_high: f32,
    blur_radius: f32,
    rim_blur: f32,
    rim_width: f32,
    rim_base: f32,
    rim_key: f32,
    rim_fill: f32,
    rim_glow: f32,
    rim_dark: f32,
    light_x: f32,
    light_y: f32,
    corner_smoothing: f32,
    lens_profile: f32,
    terms: u32,
}

const GLASS_TERM_TONE: u32 = 1u;
const GLASS_TERM_BLUR: u32 = 2u;
const GLASS_TERM_RIM: u32 = 4u;
const GLASS_TERM_CORNERS: u32 = 8u;
const GLASS_TERM_LENS: u32 = 16u;

@group(0) @binding(0) var t_glass_source: texture_2d<f32>;
@group(0) @binding(1) var s_glass_source: sampler;
@group(2) @binding(2) var t_glass_light: texture_2d<f32>;

struct GlassBlurVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// One triangle that covers the whole target.
@vertex
fn vs_glass_blur(@builtin(vertex_index) vertex_id: u32) -> GlassBlurVarying {
    let uv = vec2<f32>(f32((vertex_id << 1u) & 2u), f32(vertex_id & 2u));
    var out = GlassBlurVarying();
    out.position = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    out.uv = uv;
    return out;
}

// Use half a target texel, including when odd dimensions break the 2:1 ratio.
@fragment
fn fs_glass_downsample(input: GlassBlurVarying) -> @location(0) vec4<f32> {
    let o = 0.5 * vec2<f32>(dpdx(input.uv.x), dpdy(input.uv.y));
    var sum = textureSampleLevel(t_glass_source, s_glass_source, input.uv, 0.0) * 4.0;
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv - o, 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + o, 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(o.x, -o.y), 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv - vec2<f32>(o.x, -o.y), 0.0);
    return sum / 8.0;
}

// The outer taps reach one target texel on each axis.
@fragment
fn fs_glass_upsample(input: GlassBlurVarying) -> @location(0) vec4<f32> {
    let o = 0.5 * vec2<f32>(dpdx(input.uv.x), dpdy(input.uv.y));
    var sum = textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(-o.x * 2.0, 0.0), 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(-o.x, o.y), 0.0) * 2.0;
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(0.0, o.y * 2.0), 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(o.x, o.y), 0.0) * 2.0;
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(o.x * 2.0, 0.0), 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(o.x, -o.y), 0.0) * 2.0;
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(0.0, -o.y * 2.0), 0.0);
    sum += textureSampleLevel(t_glass_source, s_glass_source, input.uv + vec2<f32>(-o.x, -o.y), 0.0) * 2.0;
    return sum / 12.0;
}

fn glass_group(g: Glass) -> u32 {
    return g.pad & 0xffu;
}

fn glass_fuse(g: Glass) -> f32 {
    return f32(g.pad >> 8u) / 16.0;
}

// Patch 0014: continuous corners, as `glass_squircle` in shaders.metal.
fn glass_squircle(p: vec2<f32>, g: Glass) -> vec4<f32> {
    let half_size = g.bounds.size * 0.5;
    let s = saturate(g.optics.corner_smoothing);
    let short_half = min(half_size.x, half_size.y);
    let radius = min(g.corner_radius, short_half);
    let want = radius * (1.0 + 0.35 * s);
    let k = saturate((short_half - radius) / max(want - radius, 0.01));
    let extent = max(mix(radius, want, k), 0.01);
    let exponent = mix(2.0, 2.0 + 0.83 * s, k);
    let rel = p - (g.bounds.origin + half_size);
    let sign_rel = select(vec2<f32>(-1.0), vec2<f32>(1.0), rel >= vec2<f32>(0.0));
    let q = abs(rel) - (half_size - extent);
    if (q.x > 0.0 && q.y > 0.0) {
        let u = q / extent;
        let l = pow(pow(u.x, exponent) + pow(u.y, exponent), 1.0 / exponent);
        let grad = vec2<f32>(pow(u.x, exponent - 1.0), pow(u.y, exponent - 1.0)) * pow(l, 1.0 - exponent) / extent;
        let gl = max(length(grad), 1e-5);
        return vec4<f32>((l - 1.0) / gl, sign_rel * grad / gl, 0.0);
    }
    let normal = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), q.x > q.y);
    return vec4<f32>(max(q.x, q.y) - extent, normal * sign_rel, 0.0);
}

fn glass_bend(edge: f32, p: f32) -> f32 {
    return 1.0 - pow(saturate(1.0 - pow(edge, p)), 1.0 / p);
}

fn glass_tone(c: vec3<f32>, o: GlassOptics) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    let saturated = max(mix(vec3<f32>(l), c, o.saturation), vec3<f32>(0.0));
    return o.range_low + saturated * (o.range_high - o.range_low);
}

fn glass_edge(p: vec2<f32>, g: Glass) -> vec4<f32> {
    if ((g.optics.terms & GLASS_TERM_CORNERS) != 0u) {
        return glass_squircle(p, g);
    }
    let half_size = g.bounds.size * 0.5;
    let rel = p - (g.bounds.origin + half_size);
    let radius = min(g.corner_radius, min(half_size.x, half_size.y));
    let q = abs(rel) - (half_size - radius);
    let d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    var normal = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), q.x > q.y);
    if (q.x > 0.0 && q.y > 0.0) {
        normal = normalize(q);
    }
    normal *= select(vec2<f32>(-1.0), vec2<f32>(1.0), rel >= vec2<f32>(0.0));
    return vec4<f32>(d, normal, 0.0);
}

fn glass_smooth_union(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(a, b);
    }
    let u = max(vec2<f32>(k - a, k - b), vec2<f32>(0.0));
    return max(k, min(a, b)) - length(u);
}

fn glass_field(p: vec2<f32>, hub_id: u32, hub: Glass) -> f32 {
    let hub_distance = glass_edge(p, hub).x;
    var d = hub_distance;
    for (var i = hub_id + 1u; i < hub_id + hub.padding.y; i++) {
        let member = load_glass(i);
        if (glass_group(member) == glass_group(hub)) {
            // Each member pairs independently with the hub.
            d = min(d, glass_smooth_union(hub_distance, glass_edge(p, member).x, glass_fuse(member)));
        }
    }
    return d;
}

struct GlassVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) glass_id: u32,
    @location(1) clip_distances: vec4<f32>,
}

@vertex
fn vs_glass(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> GlassVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let g = load_glass(instance_id);
    var out = GlassVarying();
    out.glass_id = instance_id;
    var bounds = g.bounds;
    let group = glass_group(g);
    if (group != 0u) {
        // Only the first shape of each group emits geometry.
        for (var i = instance_id - g.index_in_batch; i < instance_id; i++) {
            if (glass_group(load_glass(i)) == group) {
                out.position = vec4<f32>(2.0, 2.0, 0.0, 1.0);
                out.clip_distances = vec4<f32>(-1.0);
                return out;
            }
        }
        var lo = bounds.origin;
        var hi = lo + bounds.size;
        var max_fuse = 0.0;
        for (var i = instance_id + 1u; i < instance_id + g.padding.y; i++) {
            let member = load_glass(i);
            if (glass_group(member) == group) {
                max_fuse = max(max_fuse, glass_fuse(member));
                lo = min(lo, member.bounds.origin);
                hi = max(hi, member.bounds.origin + member.bounds.size);
            }
        }
        // A circular union bulges by at most (1 - 1/sqrt(2)) times its distance.
        let grow = vec2<f32>(max_fuse * 0.3 + 2.0);
        bounds = Bounds(lo - grow, hi - lo + 2.0 * grow);
    }
    out.position = to_device_position(unit_vertex, bounds);
    // The viewport maps z=1 to the current quad cursor's depth.
    out.position.z = out.position.w;
    out.clip_distances = distance_from_clip_rect_impl(unit_vertex * bounds.size + bounds.origin, g.content_mask);
    return out;
}

@fragment
fn fs_glass(input: GlassVarying) -> @location(0) vec4<f32> {
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }
    let g = load_glass(input.glass_id);

    let p = input.position.xy;
    var d: f32;
    var n: vec2<f32>;
    if (glass_group(g) == 0u) {
        let edge = glass_edge(p, g);
        d = edge.x;
        n = edge.yz;
    } else {
        let id = input.glass_id;
        d = glass_field(p, id, g);
        let e = vec2<f32>(1.0, 0.0);
        let gradient = vec2<f32>(
            glass_field(p + e.xy, id, g) - glass_field(p - e.xy, id, g),
            glass_field(p + e.yx, id, g) - glass_field(p - e.yx, id, g),
        );
        n = vec2<f32>(0.0, -1.0);
        if (length(gradient) > 1e-5) {
            n = normalize(gradient);
        }
    }
    // Match Glass::is_opaque and recover the tint and rim before element opacity.
    let opacity = saturate(1.0 - bitcast<f32>(g.padding.x));
    let coverage = saturate(0.5 - d) * opacity;
    if (coverage <= 0.0) {
        discard;
    }
    let tint = hsla_to_rgba(g.tint);
    let opaque = tint.a >= opacity * 0.998;
    let rim = g.rim / opacity;

    // 1 on the rim, 0 once past the bezel; a circular profile, like a lens edge.
    let edge = saturate(1.0 + d / max(g.bezel, 1.0));
    var bend = 1.0 - sqrt(saturate(1.0 - edge * edge));
    if ((g.optics.terms & GLASS_TERM_LENS) != 0u) {
        bend = glass_bend(edge, g.optics.lens_profile);
    }

    var color = tint.rgb;
    if (!opaque) {
        let viewport = globals.viewport_size;
        let offset = -n * bend * g.refraction;
        let uv = (p + offset) / viewport;
        // A little dispersion along the edge.
        let dispersion = -n * bend * g.dispersion * g.refraction / viewport;
        let frosted = vec3<f32>(
            textureSampleLevel(t_sprite, s_sprite, uv + dispersion, 0.0).r,
            textureSampleLevel(t_sprite, s_sprite, uv, 0.0).g,
            textureSampleLevel(t_sprite, s_sprite, uv - dispersion, 0.0).b,
        );

        let clear = vec3<f32>(
            textureSampleLevel(t_glass_light, s_sprite, uv + dispersion, 0.0).r,
            textureSampleLevel(t_glass_light, s_sprite, uv, 0.0).g,
            textureSampleLevel(t_glass_light, s_sprite, uv - dispersion, 0.0).b,
        );
        var frost = saturate(g.frost);
        if ((g.optics.terms & GLASS_TERM_BLUR) != 0u) {
            if (g.optics.blur_radius >= 0.0) {
                // wgpu binds only the first and the full level (patch 0005), so a
                // radius blends those two by its level position: 0 at one pixel, 1 at
                // the full blur's nominal 16. Metal samples the levels between.
                let radius = g.optics.blur_radius * mix(1.0, g.optics.rim_blur, edge);
                frost = clamp(log2(max(radius, 1.0)), 0.0, 4.0) * 0.25;
            } else {
                frost *= mix(1.0, g.optics.rim_blur, edge);
            }
        }
        var seen = mix(clear, frosted, frost);
        if ((g.optics.terms & GLASS_TERM_TONE) != 0u) {
            seen = glass_tone(seen, g.optics);
        }
        color = mix(seen, tint.rgb, saturate(tint.a / opacity));
    }

    if ((g.optics.terms & GLASS_TERM_RIM) == 0u) {
        // Rim light from the top left: a hairline plus a soft glow inside the bezel.
        let facing = dot(n, normalize(vec2<f32>(-0.45, -1.0)));
        let hairline = saturate(1.0 + d / 1.5);
        let glow = edge * edge * edge;
        color += rim * (hairline * (0.25 + 0.5 * abs(facing)) + glow * 0.18 * max(facing, 0.0));
    } else {
        // Patch 0014: the rim's width, shares, two lights and dark line, as Metal.
        let o = g.optics;
        let facing = dot(n, normalize(vec2<f32>(o.light_x, o.light_y)));
        let hairline = saturate(1.0 + d / o.rim_width);
        let glow = edge * edge * edge;
        let lit = o.rim_base + o.rim_key * max(facing, 0.0) + o.rim_fill * max(-facing, 0.0);
        let dark = saturate(1.0 - abs(-d - 1.25 * o.rim_width) / (0.75 * o.rim_width));
        color *= 1.0 - o.rim_dark * dark * saturate(rim);
        color += rim * (hairline * lit + glow * o.rim_glow * max(facing, 0.0));
    }

    return blend_color(vec4<f32>(saturate(color), 1.0), coverage);
}

// Present the completed scene without a second alpha blend or resampling.
@fragment
fn fs_glass_present(input: GlassBlurVarying) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(input.uv * vec2<f32>(textureDimensions(t_glass_source)));
    return textureLoad(t_glass_source, pixel, 0);
}
