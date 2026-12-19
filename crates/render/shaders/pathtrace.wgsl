// Path tracing (see PLAN.md, "Path tracing"). Compiled after uber.wgsl with PATHTRACE defined, so
// that a surface a ray hits is shaded by the uber shader's own GX code: the draw's vertices go
// through `transform` and its texture stages through `tev_combine`, with its blocks in `pc`.
//
// The scene is what the game drew this frame of its 3D world: the solid surfaces in the main
// camera's view, in that camera's eye space (x right, y up, looking down -z, the camera at the
// origin). `cs_scene` puts each draw's triangles there for the acceleration structure, which is
// built anew each frame; `cs_sky` makes a picture of the sky all round the camera; `cs_direct`
// finds what each pixel shows and how much of the game's lights reaches it (every pixel, every
// picture: shadows are where things are now); `cs_bounce` traces the light from around, for one
// pixel in four of them each picture where the game's own denoiser fills in the rest. The raster
// pass multiplies the surface's own colour by the light both find (`traced_light` in uber.wgsl).
//
// The driver puts all of a function's code at each place it is called (kept as calls, functions
// lost the graphics device on an RTX 5090 at the first level, slow up to then): the functions
// that meet surfaces and shade them are each called from one place, in loops, so that the game's
// material code (the vertex work and the texture stages) is in the shader as few times as it can
// be. Called from everywhere, it came to 3.8 MB, and took a minute to compile.
// (No exact rounding is needed here, as the raster pass's pipelines need it: see tools/shaders.)
//#fuse

// A draw of the scene.
struct Record {
    blocks: Blocks,
    // Where its vertices and indices are: 0-15 a buffer of kept geometry, 16 the frame's own.
    vertex_buffer: u32,
    index_buffer: u32,
    // What is added to each of its indices, and its first index.
    first_vertex: u32,
    first_index: u32,
    // Its first corner in `corners` (three a triangle), and how many it has.
    first_corner: u32,
    corners: u32,
    // Where its corners' vertex work is in `made`, and how many words a corner's takes.
    first_made: u32,
    made_words: u32,
    // Each texture unit's texture (low half) and sampler (high half) in `textures` and `samplers`.
    units: array<u32, 8>,
    // Bit 0: alpha tested; bit 1: its faces are the other way round (it culls front faces); bit 2:
    // where it was in the picture before is known (`prev_matrices` and `prev_xf` in its blocks);
    // bit 3: the game's lights light it; bits 4 and 5: it is seen through, a glow by its alpha
    // (see trace.rs); bit 7: its own rays pass it (see `not_by`).
    flags: u32,
}

struct Trace {
    // The main camera's viewport in render-target pixels (its height may be negative), and its
    // projection (transform registers 0x20-0x23).
    view_x: f32,
    view_y: f32,
    view_w: f32,
    view_h: f32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    // This picture's shift of a part of a pixel, as `jitter_shift` has it.
    jitter_x: f32,
    jitter_y: f32,
    width: u32,
    height: u32,
    // Counts up a frame at a time: each frame's rays go other ways.
    frame: u32,
    bounces: u32,
    // Bits 0-3: what to show instead (a development aid: `SB4_PT_DEBUG`); bit 4: the ray tracer
    // takes the other side of a triangle for its front from the console (see `cs_scene`); bit 5:
    // the guides DLSS Ray Reconstruction denoises by are wanted (`out_albedo` and the others).
    flags: u32,
    records: u32,
    corners: u32,
    // What the game's light colours and the sky are multiplied by.
    light_gain: f32,
    sky_gain: f32,
    // How wide a pixel is, in radians at the centre of the picture.
    pixel_angle: f32,
    // The record whose lights light the surfaces the game does not light (their light is in
    // their colours: see `cs_bounce`), or NO_RECORD.
    light_record: u32,
    // The shift of the picture before, as `jitter_x` and `jitter_y`.
    jitter_before_x: f32,
    jitter_before_y: f32,
    // How many paths a pixel's light from around is the average of (1 to 4).
    paths: u32,
    // The first of the game's glows in `records` (they are the last), or `records` if none.
    glow_record: u32,
    // The light from around is traced for one pixel of each `rate` by `rate` of them, 1 or 2: the
    // `phase`th (across, then down), another each picture.
    rate: u32,
    phase: u32,
}

const NO_RECORD: u32 = 0xFFFFFFFFu;

var<immediate> trace: Trace;

struct Words {
    w: array<u32>,
}

@group(0) @binding(1) var<storage, read> records: array<Record>;
@group(0) @binding(2) var scene: acceleration_structure;
@group(0) @binding(3) var<storage, read> vertex_words: binding_array<Words, 17>;
@group(0) @binding(4) var<storage, read> index_words: binding_array<Words, 17>;
@group(0) @binding(5) var textures: binding_array<texture_2d<f32>, 4096>;
@group(0) @binding(6) var samplers: binding_array<sampler, 512>;
// The scene's corners, three floats each, in eye space.
@group(0) @binding(7) var<storage, read_write> corners: array<f32>;
// Each corner's vertex work, as the game's vertex stage does it (`transform`), in its draw's
// order (not the scene's: see `cs_scene`): its two colours, its normal in eye space (not of unit
// length), then each texture coordinate it makes (three floats each). Made by `cs_scene` for
// `surface` and `stages_color`.
@group(0) @binding(19) var<storage, read_write> made: array<f32>;
// The light each pixel's surface takes in: that of the game's lights, which its colour multiplies
// (with the light from around: `out_around`), and specular, added; and the surface's normal (xyz,
// in eye space) and distance in front of the camera (w, 0 where no surface is), for the denoiser.
@group(0) @binding(8) var out_direct: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var out_specular: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var out_guide: texture_storage_2d<rgba16float, write>;
// The sky all round the camera, in linear light (octahedral: see `octahedron`).
@group(0) @binding(11) var sky_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var sky_map: texture_2d<f32>;
@group(0) @binding(13) var sky_sampler: sampler;
// Where each pixel's surface was in the picture before: how far it moved, from there to here, in
// render-target pixels (xy), its distance in front of the camera then (z), and whether that is
// known (w: 1, else 0).
@group(0) @binding(14) var out_motion: texture_storage_2d<rgba16float, write>;
// What DLSS Ray Reconstruction denoises the picture by, where it does: the colours of what each
// pixel shows, diffuse and specular, and its normal (in eye space) and roughness.
@group(0) @binding(15) var out_albedo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var out_specular_albedo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var out_normal_roughness: texture_storage_2d<rgba16float, write>;
// The light of the nearest surface seen through along each pixel's ray (see `see_through_light`):
// as a part of its light in the open (rgb), and its distance in front of the camera (a, 0 where
// there is none). Twice as wide as the picture: what the nearest surface seen through reflects is
// in the right half, with its own distance (that may be water or ice, shown as it is).
// (Read as one picture with the light by the raster pass, which has no binding to spare.)
@group(0) @binding(18) var out_see_through: texture_storage_2d<rgba16float, write>;
// The light from around, as a part of the light in the open, of the pixels `cs_bounce` traces (a:
// 1 where one is); as `out_specular`, a picture of those pixels alone.
@group(0) @binding(20) var out_around: texture_storage_2d<rgba16float, write>;
// What each pixel shows, from `cs_direct` for `cs_bounce`: the record (or NO_RECORD) and triangle
// met, the place in it (`pack2x16unorm`), and the ambient light's part of the light in the open
// (`Shares::around`, ten bits a colour).
struct Met {
    record: u32,
    prim: u32,
    bary: u32,
    around: u32,
}
@group(0) @binding(21) var<storage, read_write> met: array<Met>;
// How much of what is seen the game's lights reach (see `LEAST_AROUND`): `lit` and `seen` add up
// over this picture's pixels, one in 64 of them, and `open` is what came of the pictures before.
// And how far it is under a roof, 0-1 (see `ROOF`): `sky` of `rays` rays, sent from as many of the
// pixels to all sides of the main light, met nothing.
struct Openness {
    lit: atomic<u32>,
    seen: atomic<u32>,
    open: f32,
    known: u32,
    sky: atomic<u32>,
    rays: atomic<u32>,
    roofed: f32,
    unused: u32,
}
@group(0) @binding(22) var<storage, read_write> openness: Openness;

// The texture units of the draw being shaded: their textures and samplers.
// The pixels `cs_direct` left to `cs_direct_stages` (`across | down << 16`), and the dispatch that
// takes them, 64 a group.
struct Left {
    groups: atomic<u32>,
    groups_y: u32,
    groups_z: u32,
    count: atomic<u32>,
    pixels: array<u32>,
}
@group(0) @binding(23) var<storage, read_write> left: Left;

// Without the texture stages (PLAIN): set where they were asked for, whose result stands for nothing.
var<private> stages_wanted: bool = false;

var<private> unit_tex: array<u32, 8>;
var<private> unit_smp: array<u32, 8>;

// Instance masks: solid surfaces, alpha tested ones, the sky, and what is seen through.
const MASK_SOLID: u32 = 1u;
const MASK_CUT: u32 = 2u;
const MASK_SKY: u32 = 4u;
const MASK_SEE_THROUGH: u32 = 8u;
// What rays meet: all but the sky and the game's glows (see `glow_light`).
const MASK_SCENE: u32 = MASK_SOLID | MASK_CUT | MASK_SEE_THROUGH;
const MASK_SOLIDS: u32 = MASK_SOLID | MASK_CUT;
const MASK_GLOWS: u32 = 16u;
// Solid surfaces the game cuts to what stands in some volumes once drawn: seen, and not met else.
const MASK_CUT_OFF: u32 = 32u;
const FRAME_BUFFER: u32 = 16u;

// How far a bounced ray looks for surfaces (game units: Mario is some 150 tall): past it, it is
// in the open, and the light from around is as the game's ambient light gives it.
const OPEN_DISTANCE: f32 = 600.0;
// What stands closer than this to a surface (in the direction a bounce goes) takes up to 40%
// (`NEAR_KEEP`) of the light from around: in corners, nooks and under what stands on it. (Taking
// up to half from 200 units, narrow passages came out darker than the game draws them.)
const NEAR_DISTANCE: f32 = 120.0;
const NEAR_KEEP: f32 = 0.6;

// In a reflection, the light a lit surface gets from around, as a share of the game's ambient
// light (see `light_along`).
const END_AMBIENT: f32 = 0.5;
// The most light one bounce may bring, against the fireflies of rare bright paths.
const MOST_LIGHT: f32 = 8.0;
// How far a ray leaves its surface before it looks for others, against hitting the surface itself,
// and the layers the game lays a hair over it.
fn ray_offset(p: vec3<f32>) -> f32 {
    return 0.03 + length(p) * 4e-4;
}

// ---------------------------------------------------------------------------------------------
// Random numbers.
// ---------------------------------------------------------------------------------------------

var<private> seed: u32;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand() -> f32 {
    seed = pcg(seed);
    return f32(seed >> 8u) / 16777216.0;
}

// Where a pixel comes along a Hilbert curve through its block of 64 by 64: pixels close by come
// close together.
fn along_curve(p: vec2<u32>) -> u32 {
    var x = p.x & 63u;
    var y = p.y & 63u;
    var index = 0u;
    for (var side = 32u; side > 0u; side >>= 1u) {
        let right = select(0u, 1u, (x & side) != 0u);
        let down = select(0u, 1u, (y & side) != 0u);
        index += side * side * ((3u * right) ^ down);
        if (down == 0u) {
            if (right == 1u) {
                x = 63u - x;
                y = 63u - y;
            }
            let t = x;
            x = y;
            y = t;
        }
    }
    return index;
}

// Two numbers (0-1) for pixel `p` this frame that fill the square evenly, over the pixels around
// it and over the frames: the additive sequence of the plastic number (R2, M. Roberts), walked
// along a Hilbert curve and on a stride each frame, as Intel's XeGTAO does. Rays sent by them are
// spread evenly where random ones bunch, so their average settles in far fewer, and what is left
// is fine grain, which the denoiser takes out, not blotches. `which` picks another such pair.
fn even_pair(p: vec2<u32>, which: u32) -> vec2<f32> {
    let n = along_curve(p) + 288u * (trace.frame & 63u);
    return fract(vec2<f32>(0.5) + f32(n) * vec2<f32>(0.7548776662, 0.5698402909) + f32(which) * vec2<f32>(0.3819660113, 0.7236067977));
}

// Two directions at right angles to unit vector `n` (Duff and others, "Building an Orthonormal
// Basis, Revisited").
fn tangent(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

fn bitangent(n: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return vec3<f32>(b, s + n.y * n.y * a, -n.y);
}

// A direction about `n`, more of them the nearer they are to it (as diffuse light falls), picked
// by two numbers.
fn cosine_dir(n: vec3<f32>, by: vec2<f32>) -> vec3<f32> {
    let r = sqrt(by.x);
    let phi = 6.2831853 * by.y;
    return normalize(tangent(n) * (r * cos(phi)) + bitangent(n) * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - by.x)));
}

// A direction within `angle` radians of `d` (a light's width, which softens its shadows), picked
// by two numbers.
fn cone_dir(d: vec3<f32>, angle: f32, by: vec2<f32>) -> vec3<f32> {
    let r = angle * sqrt(by.x);
    let phi = 6.2831853 * by.y;
    return normalize(d + (tangent(d) * cos(phi) + bitangent(d) * sin(phi)) * r);
}

// Unit direction `d` as a place in the octahedral picture of all directions, 0-1 across and down.
fn octahedron(d: vec3<f32>) -> vec2<f32> {
    let n = d / (abs(d.x) + abs(d.y) + abs(d.z));
    var p = n.xy;
    if (n.z < 0.0) {
        p = (1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0));
    }
    return p * 0.5 + 0.5;
}

fn from_octahedron(uv: vec2<f32>) -> vec3<f32> {
    let p = uv * 2.0 - 1.0;
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        n = vec3<f32>((1.0 - abs(n.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), n.xy >= vec2<f32>(0.0)), n.z);
    }
    return normalize(n);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn at_most(c: vec3<f32>, most: f32) -> vec3<f32> {
    let l = luminance(c);
    return select(c, c * (most / l), l > most);
}

// ---------------------------------------------------------------------------------------------
// The scene's draws.
// ---------------------------------------------------------------------------------------------

// The draw being shaded.
var<private> rec: Record;

fn use_record(r: u32) {
    rec = records[r];
    pc = rec.blocks;
    // Albedo mode (see `transform`), and nothing of the raster pass's own.
    pc.native_lod |= 0x80000u;
    pc.motion = 0u;
    pc.out_scale = 0u;
    pc.hdr_units = 0u;
    for (var i = 0u; i < 8u; i++) {
        unit_tex[i] = rec.units[i] & 0xFFFFu;
        unit_smp[i] = rec.units[i] >> 16u;
    }
}

fn vword(buffer: u32, i: u32) -> u32 {
    return vertex_words[buffer].w[i];
}

fn vfloat(buffer: u32, i: u32) -> f32 {
    return bitcast<f32>(vertex_words[buffer].w[i]);
}

fn bytes(w: u32) -> vec4<u32> {
    return vec4<u32>(w & 255u, (w >> 8u) & 255u, (w >> 16u) & 255u, w >> 24u);
}

// Vertex `v` of buffer `buffer`, as the vertex shader takes it in (see `sb4_gx::vertex::Vertex`:
// 33 words).
fn vertex_at(buffer: u32, v: u32) -> VertexIn {
    let b = v * 33u;
    var out: VertexIn;
    out.position = vec3<f32>(vfloat(buffer, b), vfloat(buffer, b + 1u), vfloat(buffer, b + 2u));
    out.normal = vec3<f32>(vfloat(buffer, b + 3u), vfloat(buffer, b + 4u), vfloat(buffer, b + 5u));
    out.binormal = vec3<f32>(vfloat(buffer, b + 6u), vfloat(buffer, b + 7u), vfloat(buffer, b + 8u));
    out.tangent = vec3<f32>(vfloat(buffer, b + 9u), vfloat(buffer, b + 10u), vfloat(buffer, b + 11u));
    out.color0 = unpack4x8unorm(vword(buffer, b + 12u));
    out.color1 = unpack4x8unorm(vword(buffer, b + 13u));
    out.tc01 = vec4<f32>(vfloat(buffer, b + 14u), vfloat(buffer, b + 15u), vfloat(buffer, b + 16u), vfloat(buffer, b + 17u));
    out.tc23 = vec4<f32>(vfloat(buffer, b + 18u), vfloat(buffer, b + 19u), vfloat(buffer, b + 20u), vfloat(buffer, b + 21u));
    out.tc45 = vec4<f32>(vfloat(buffer, b + 22u), vfloat(buffer, b + 23u), vfloat(buffer, b + 24u), vfloat(buffer, b + 25u));
    out.tc67 = vec4<f32>(vfloat(buffer, b + 26u), vfloat(buffer, b + 27u), vfloat(buffer, b + 28u), vfloat(buffer, b + 29u));
    out.mtx0 = bytes(vword(buffer, b + 30u));
    out.mtx1 = bytes(vword(buffer, b + 31u));
    out.mtx2 = bytes(vword(buffer, b + 32u));
    return out;
}

// The vertex at corner `k` of the draw being shaded (as the game gave it, not as `cs_scene` may
// have turned it round).
fn corner_vertex(k: u32) -> VertexIn {
    let v = index_words[rec.index_buffer].w[rec.first_index + k] + rec.first_vertex;
    return vertex_at(rec.vertex_buffer, v);
}

// Whether the draw being shaded has its triangles' corners the other way round in the scene.
fn turned() -> bool {
    return ((rec.flags >> 1u) & 1u) != ((trace.flags >> 4u) & 1u);
}

// The scene: each draw's triangles in eye space, one corner a thread. A triangle the console
// takes for facing the camera looks clockwise from it; the ray tracer's front is clockwise too
// unless `trace.flags` bit 4 says not (Vulkan's is not: see `trace::Options::flip`). Corners 1
// and 2 are swapped where the two differ, and
// where the draw culls front faces, so that the ray tracer's back faces are always those the
// console culls.
@compute @workgroup_size(64)
fn cs_scene(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let corner = id.x + id.y * groups.x * 64u;
    if (corner >= trace.corners) {
        return;
    }
    // The last draw that starts at or before this corner.
    var lo = 0u;
    var hi = trace.records;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (records[mid].first_corner <= corner) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    use_record(lo);
    var k = corner - rec.first_corner;
    let j = k % 3u;
    if (turned() && j != 0u) {
        k = k - j + 3u - j;
    }
    let v = corner_vertex(k);
    let p = eye_position(v.position, v.mtx0.x);
    corners[corner * 3u] = p.x;
    corners[corner * 3u + 1u] = p.y;
    corners[corner * 3u + 2u] = p.z;
    // The game's vertex work for the corner, done here once for all the rays that meet its
    // triangle: done for its three corners each time one did, it took a third of the trace's time.
    let o = transform(v);
    let at = rec.first_made + k * rec.made_words;
    for (var i = 0u; i < 4u; i++) {
        made[at + i] = o.color0[i];
        made[at + 4u + i] = o.color1[i];
    }
    let pm = v.mtx0.x;
    made[at + 8u] = dot(nrow(pm, 0u), v.normal);
    made[at + 9u] = dot(nrow(pm, 1u), v.normal);
    made[at + 10u] = dot(nrow(pm, 2u), v.normal);
    let count = min(sp_tgcount(), (rec.made_words - 11u) / 3u);
    for (var i = 0u; i < count; i++) {
        made[at + 11u + i * 3u] = gen[i].x;
        made[at + 12u + i * 3u] = gen[i].y;
        made[at + 13u + i * 3u] = gen[i].z;
    }
}

// ---------------------------------------------------------------------------------------------
// Surfaces.
// ---------------------------------------------------------------------------------------------

struct Surface {
    position: vec3<f32>,
    // Where the rays that leave it start (see `surface`): the place the game's normals make it
    // out to be, on a rounded model a little above its flat triangle.
    lifted: vec3<f32>,
    // How far from there the backs of its own model's triangles are passed (0 where it is not
    // lifted): see `shoot_off`. And the triangle's longest side.
    near: f32,
    size: f32,
    // The normal the game gives (unit length, on the side the ray came from), and the triangle's.
    normal: vec3<f32>,
    face: vec3<f32>,
    // The texture stages' result, 0-1 (when asked for: see `surface`), as the display signal.
    color: vec4<f32>,
    // The game's ambient light for it, in linear light.
    ambient: vec3<f32>,
    // Whether it is lit (else its colour is its own: it glows), and whether it is shiny (see
    // `cs_trace`), and how much: the colour of its specular channels' material, in linear light.
    lit: bool,
    shiny: bool,
    shine: vec3<f32>,
    // Whether it is glass (see `surface`): shiny, but it reflects what is around it, not the sky,
    // whose light the game gave it already.
    glass: bool,
    // Whether its corners, as the game gave them, look clockwise from where the ray came.
    clockwise: bool,
    // Whether it is seen through (thin: light from behind it comes through it).
    thin: bool,
    // Where it was in the picture before, in clip space (x, y and w), when known (`known`).
    before: vec3<f32>,
    known: bool,
}

// The weights of a triangle's corners, as the game gave them, at barycentric place `bary` of the
// ray tracer's triangle (see `cs_scene`), of the draw being shaded.
fn corner_weights(bary: vec2<f32>) -> vec3<f32> {
    let w = vec3<f32>(1.0 - bary.x - bary.y, bary.x, bary.y);
    return select(w, w.xzy, turned());
}

// The colour of the draw being shaded (`use_record`) at corner weights `w` of its triangle
// `prim`, seen by a ray going `dir` whose cone is `width` wide there (for the textures' level of
// detail): its texture stages' result, 0-1, as the display's signal. (Only where the colour is
// wanted: a path's surfaces past its first are met for their light alone, and a ray's candidates
// for their alpha test.)
fn stages_color(prim: u32, w: vec3<f32>, dir: vec3<f32>, width: f32) -> vec4<f32> {
//#if PLAIN
    stages_wanted = true;
    return vec4<f32>(1.0);
//#else
    // The triangle's corners (in the scene's order, which its area does not mind), and their
    // vertex work, which `cs_scene` did (in the draw's order, as `w` weighs them).
    var pos: array<vec3<f32>, 3>;
    var col0 = vec4<f32>(0.0);
    var col1 = vec4<f32>(0.0);
    let stride = rec.made_words;
    let at = rec.first_made + prim * 3u * stride;
    for (var j = 0u; j < 3u; j++) {
        let c = (rec.first_corner + prim * 3u + j) * 3u;
        pos[j] = vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]);
        let b = at + j * stride;
        col0 += vec4<f32>(made[b], made[b + 1u], made[b + 2u], made[b + 3u]) * w[j];
        col1 += vec4<f32>(made[b + 4u], made[b + 5u], made[b + 6u], made[b + 7u]) * w[j];
    }
    // Texture coordinates there, and how much of each texture the ray's cone takes in: the
    // triangle's texels per unit of its area, over the cone's width. (Those not made are 0, 0, 1
    // at each corner, as the game's vertex stage leaves them: 0, 0 here, with no texels.)
    let cross_e = cross(pos[1] - pos[0], pos[2] - pos[0]);
    let area = length(cross_e);
    let slant = select(max(abs(dir.z), 0.25), max(abs(dot(cross_e, dir)) / area, 0.25), area > 0.0);
    let count = min(sp_tgcount(), (stride - 11u) / 3u);
    for (var i = 0u; i < 8u; i++) {
        if (i >= count) {
            st[i] = vec2<f32>(0.0);
            ddx[i] = vec2<f32>(0.0);
            ddy[i] = vec2<f32>(0.0);
            continue;
        }
        let b = at + 11u + i * 3u;
        let m0 = vec3<f32>(made[b], made[b + 1u], made[b + 2u]);
        let m1 = vec3<f32>(made[b + stride], made[b + stride + 1u], made[b + stride + 2u]);
        let m2 = vec3<f32>(made[b + 2u * stride], made[b + 2u * stride + 1u], made[b + 2u * stride + 2u]);
        let g = m0 * w.x + m1 * w.y + m2 * w.z;
        st[i] = project(g);
        let s0 = project(m0);
        let d1 = project(m1) - s0;
        let d2 = project(m2) - s0;
        let texels = abs(d1.x * d2.y - d1.y * d2.x);
        let f = width * sqrt(texels / max(area, 1e-20)) / slant;
        ddx[i] = vec2<f32>(f, 0.0);
        ddy[i] = vec2<f32>(0.0, f);
    }
    let c = tev_combine(col0, col1);
    return vec4<f32>(c) / 255.0;
//#endif
}

// The surface of triangle `prim` of draw `r` at barycentric place `bary`, hit by a ray going
// `dir` whose cone is `width` wide there (for the textures' level of detail). Its colour only
// with `with_color`, which runs the texture stages. Leaves `pc` and the units with the draw's.
fn surface(r: u32, prim: u32, bary: vec2<f32>, dir: vec3<f32>, width: f32, with_color: bool) -> Surface {
    use_record(r);
    let w = corner_weights(bary);
    // Its lighting channels: whether it is lit, and whether the ambient light or a specular
    // channel's material is the vertices' colour (see below).
    let ctrl0 = sp_chan(0u);
    let ctrl1 = sp_chan(1u);
    let lit = chan_has_lights(ctrl0) || chan_has_lights(ctrl1);
    let k = select(1u, 0u, chan_has_lights(ctrl0) || !lit);
    let shines_by_vertex = ((ctrl0 & 3u) == 3u && ((ctrl0 >> 9u) & 3u) == 1u) || ((ctrl1 & 3u) == 3u && ((ctrl1 >> 9u) & 3u) == 1u);
    let raw = (sp_chan(k) & 64u) != 0u || shines_by_vertex;
    // The corners: where they are and their normals as `cs_scene` made them (in the draw's order,
    // as `w` weighs them; the scene's has two swapped where `turned`), and the vertices themselves
    // only where their colours are wanted, or where the surface was in the picture before.
    var pos: array<vec3<f32>, 3>;
    var nrm: array<vec3<f32>, 3>;
    var raw0: array<vec4<f32>, 3>;
    var raw1: array<vec4<f32>, 3>;
    var before: array<vec3<f32>, 3>;
    let known = (rec.flags & 4u) != 0u && wants_before;
    let stride = rec.made_words;
    for (var j = 0u; j < 3u; j++) {
        let c = (rec.first_corner + prim * 3u + select(j, 3u - j, turned() && j != 0u)) * 3u;
        pos[j] = vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]);
        let b = rec.first_made + (prim * 3u + j) * stride + 8u;
        nrm[j] = vec3<f32>(made[b], made[b + 1u], made[b + 2u]);
        if (raw || known) {
            let v = corner_vertex(prim * 3u + j);
            raw0[j] = v.color0;
            raw1[j] = v.color1;
            if (known) {
                before[j] = clip_position_before(v.position, v.mtx0.x).xyw;
            }
        }
    }
    var s: Surface;
    s.thin = (rec.flags & 16u) != 0u;
    s.position = pos[0] * w.x + pos[1] * w.y + pos[2] * w.z;
    s.known = known;
    s.before = before[0] * w.x + before[1] * w.y + before[2] * w.z;
    let e1 = pos[1] - pos[0];
    let e2 = pos[2] - pos[0];
    let cross_e = cross(e1, e2);
    let area = length(cross_e);
    s.face = select(vec3<f32>(0.0, 0.0, 1.0), cross_e / area, area > 0.0);
    s.clockwise = dot(s.face, dir) > 0.0;
    if (s.clockwise) {
        s.face = -s.face;
    }
    let n = nrm[0] * w.x + nrm[1] * w.y + nrm[2] * w.z;
    s.normal = select(s.face, normalize(n), dot(n, n) > 1e-12);
    if (dot(s.normal, s.face) < 0.0) {
        s.normal = -s.normal;
    }
    // Rays leave from where the normals at the triangle's corners make the surface out to be (J.
    // Hanika, "Hacking the Shadow Terminator", Ray Tracing Gems II): the place is moved up onto
    // the plane each corner's normal stands on, where it is below it, by each corner's share. A
    // rounded model of few triangles is drawn smooth by those normals, but the rays from its flat
    // triangles met the triangles next to them where it turns from the light: its triangles came
    // out in dark blocks there (Mario's face on the title screen). It moves no more than a third
    // of the triangle's longest side, and not by a corner whose normal faces away from it.
    s.lifted = s.position;
    s.size = sqrt(max(dot(e1, e1), max(dot(e2, e2), dot(e2 - e1, e2 - e1))));
    s.near = 0.0;
    if (dot(n, n) > 1e-12) {
        let side = select(1.0, -1.0, dot(n, s.face) < 0.0);
        for (var j = 0u; j < 3u; j++) {
            let len = length(nrm[j]);
            if (len > 0.0) {
                let nj = nrm[j] * (side / len);
                if (dot(nj, s.face) > 0.0) {
                    s.lifted -= w[j] * min(dot(s.position - pos[j], nj), 0.0) * nj;
                }
            }
        }
        let most = s.size / 3.0;
        let lift = s.lifted - s.position;
        let far = length(lift);
        if (far > most) {
            s.lifted = s.position + lift * (most / far);
        }
        if (far > 0.0) {
            s.near = 2.0 * s.size;
        }
    }

    s.lit = lit;
    // (The ambient light of the channel the lights light: see `direct_light`.)
    var amb = rgba(xr(0x0Au + k));
    if ((sp_chan(k) & 64u) != 0u) {
        amb = raw0[0] * w.x + raw0[1] * w.y + raw0[2] * w.z;
        if (k == 1u) {
            amb = raw1[0] * w.x + raw1[1] * w.y + raw1[2] * w.z;
        }
    }
    s.ambient = to_linear(amb.rgb);
    // Shiny: lit with a specular channel, as much as the game's highlights are (their colour is
    // the channel's material colour, of the register or the vertex, times its lights': the
    // brightest's here). (Not what
    // is textured by the direction it faces: that is the game's own reflection, drawn from a
    // picture, or a lighting ramp. Reflecting the scene as well, the levels' grass came out a
    // quarter brighter than the game draws it, and grey stone bluer. Nor fully what the game
    // gives a faint highlight: Sky Station's grass, seen from low down, came out a fifth
    // brighter and paler, mostly the sky.)
    for (var c = 0u; c < 2u; c++) {
        let ctrl = select(ctrl0, ctrl1, c == 1u);
        if ((ctrl & 2u) != 0u && ((ctrl >> 9u) & 3u) == 1u) {
            var m = rgba(xr(0x0Cu + c));
            if ((ctrl & 1u) != 0u) {
                m = select(raw0[0] * w.x + raw0[1] * w.y + raw0[2] * w.z, raw1[0] * w.x + raw1[1] * w.y + raw1[2] * w.z, c == 1u);
            }
            var brightest = vec3<f32>(0.0);
            let mask = ((ctrl >> 2u) & 15u) | (((ctrl >> 11u) & 15u) << 4u);
            for (var i = 0u; i < 8u; i++) {
                if ((mask & (1u << i)) != 0u) {
                    brightest = max(brightest, to_linear(rgba(word(pc.lights + i * 16u + 3u)).rgb));
                }
            }
            s.shine += to_linear(m.rgb) * brightest;
        }
    }
    s.shine = min(s.shine, vec3<f32>(1.0));
    s.shiny = any(s.shine > vec3<f32>(0.5 / 255.0));

    if (with_color) {
        s.color = stages_color(prim, w, dir, width);
        // Glass: solid, but blended by its alpha (bit 9), less than whole there. It reflects
        // as much as a smooth surface does (see `fresnel`).
        if ((rec.flags & 512u) != 0u && s.color.a < 0.95) {
            s.shine = vec3<f32>(1.0);
            s.shiny = true;
            s.glass = true;
        }
    }
    return s;
}

// The colour of `h`, which a ray going `dir` from where its cone is `width` wide met, for its
// alpha test: see `stages_color`. Leaves `pc`, `rec` and the units with its draw's.
fn candidate_color(h: Hit, dir: vec3<f32>, width: f32) -> vec4<f32> {
    use_record(h.record);
    return stages_color(h.prim, corner_weights(h.bary), dir, width + h.t * trace.pixel_angle);
}

// Whether the draw's alpha test passes alpha `a` (0-1).
fn alpha_passes(a: f32) -> bool {
    let ai = i32(round(a * 255.0));
    let at = alpha_test_word();
    let pass0 = alpha_compare((at >> 16u) & 7u, ai, i32(at & 255u));
    let pass1 = alpha_compare((at >> 19u) & 7u, ai, i32((at >> 8u) & 255u));
    switch (at >> 22u) & 3u {
        case 1u: { return pass0 || pass1; }
        case 2u: { return pass0 != pass1; }
        case 3u: { return pass0 == pass1; }
        default: { return pass0 && pass1; }
    }
}

// ---------------------------------------------------------------------------------------------
// Rays.
// ---------------------------------------------------------------------------------------------

struct Hit {
    found: bool,
    t: f32,
    record: u32,
    prim: u32,
    bary: vec2<f32>,
    front: bool,
}

// How much a surface seen through hides what is behind it where its alpha is this or more.
var<private> see_through_alpha: f32 = 0.5;
// Whether a ray meets the surfaces that show a copy of the screen alone (else all but those).
var<private> copies_only: bool = false;
// What the nearest surface seen through reflects (see `see_through_light`), and its distance in
// front of the camera (a; 0 where there is none).
var<private> see_through_shine: vec4<f32>;
// What shades a light: what is seen through too for what the camera sees, only what is solid
// for the surfaces paths meet (each of their shadow rays met grass cards and particles, which
// doubled the time the light took).
var<private> shadow_mask: u32 = MASK_SCENE;
// And how far a shadow ray looks (timing aid for now).
var<private> shadow_reach: f32 = 1e30;

// The nearest surface along a ray (or, with `RAY_FLAG_TERMINATE_ON_FIRST_HIT`, any): alpha tested
// ones are tested where the ray meets them, and those seen through hide what is behind them
// where their alpha is `see_through_alpha` or more.
fn shoot(origin: vec3<f32>, dir: vec3<f32>, t_max: f32, flags: u32, mask: u32, width: f32) -> Hit {
    return shoot_between(origin, dir, 0.0, t_max, flags, mask, width);
}

// A ray that leaves a surface lifted off its flat triangle (`Surface::near` above 0) passes the
// backs of the triangles within `near` of it: lifted onto the rounded surface the game's normals
// make, it stands behind the triangles next to its own, and the rays that left it at a slant met
// their backs, as if inside the model (Mario's face on the title screen, in dark specks and
// blocks). Further on, a ray meets whatever it meets. (A one-sided solid seen from outside shows
// a ray its front first; a two-sided surface is met from either side.) It is shot once, and again
// only where it met a back that near: shot in two parts each time, the light took a third longer.
// (Shot again in a loop, from one place: each call of a function that meets surfaces is a copy of
// the game's texture stages in the compiled shader, which came to 3.8 MB with all of them.)
fn shoot_off(origin: vec3<f32>, dir: vec3<f32>, t_max: f32, flags: u32, mask: u32, width: f32, near: f32) -> Hit {
    var t_min = 0.0;
    var to = t_max;
    var ray_flags = flags;
    var part = 0u;
    var h: Hit;
    loop {
        h = shoot_between(origin, dir, t_min, to, ray_flags, mask, width);
        if (part == 0u) {
            if (!(near > 0.0) || !h.found || h.front || h.t >= near) {
                break;
            }
            // The triangles' fronts within `near`.
            to = min(near, t_max);
            ray_flags = flags | RAY_FLAG_CULL_BACK_FACING;
        } else if (part == 1u) {
            if (h.found || near >= t_max) {
                break;
            }
            // And all past it.
            t_min = near;
            to = t_max;
            ray_flags = flags;
        } else {
            break;
        }
        part += 1u;
    }
    return h;
}

// How many of the surfaces a ray meets that are not opaque (cut out, seen through, glows) a
// query holds, nearest first, for their alpha test to be run after it (see `gather`).
const HELD: u32 = 4u;
// How many times a ray is looked along again, past those held, before what is further on is
// taken to let it through. (Rarely more than once: a dense field of grass cards seen from low
// down. Each time costs only where it is reached.)
const GATHERS: u32 = 16u;

// What a ray met (see `gather`): the nearest opaque surface (or, with
// `RAY_FLAG_TERMINATE_ON_FIRST_HIT`, any), and the nearest `count` of the others before it, in
// order (see `before`); whether there were more.
struct Gathered {
    solid: Hit,
    count: u32,
    more: bool,
    held: array<Hit, HELD>,
}

// Whether what a ray met at `t`, of record `r`, triangle `p`, comes before `h`: nearer, or as near
// and of an earlier record or triangle (so that two as near are taken one after the other).
fn before(t: f32, r: u32, p: u32, h: Hit) -> bool {
    return t < h.t || (t == h.t && (r < h.record || (r == h.record && p < h.prim)));
}

// The record whose surfaces do not count (NO_RECORD: none): what a ray leaves, where that is a rope
// or a ribbon the game draws as it goes (bit 7 of its flags). Those come with no normals, and the
// vine of Honeybloom Galaxy inside out, so that what is seen of it is the far wall of its tube,
// from within: the rays that left it met the wall before it, and it was black.
var<private> not_by: u32 = NO_RECORD;

// The surfaces a ray meets between `t_min` and `t_max`: past `since` (where `since.found`), what
// was met before. The query confirms none of those that are not opaque, and no material code is
// run while it is open: the caller runs their alpha tests after it, nearest first, each caller in
// one place (see the head of this file). (Kept as a call, the texture stages in the middle of a
// query lost the graphics device on an RTX 5090.)
fn gather(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, flags: u32, mask: u32, since: Hit) -> Gathered {
    var g: Gathered;
    g.count = 0u;
    g.more = false;
    var q: ray_query;
    rayQueryInitialize(&q, scene, RayDesc(flags, mask, t_min, t_max, origin, dir));
    while (rayQueryProceed(&q)) {
        let c = rayQueryGetCandidateIntersection(&q);
        if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
            continue;
        }
        let r = c.instance_custom_data + c.geometry_index;
        let p = c.primitive_index;
        if (r == not_by) {
            continue;
        }
        if (since.found && !(before(since.t, since.record, since.prim, Hit(true, c.t, r, p, c.barycentrics, c.front_face)))) {
            continue;
        }
        // Held in order, the nearest: past the last one held when all are taken, it is one more.
        if (g.count == HELD) {
            g.more = true;
            if (!before(c.t, r, p, g.held[HELD - 1u])) {
                continue;
            }
        } else {
            g.count += 1u;
        }
        var i = g.count - 1u;
        while (i > 0u && before(c.t, r, p, g.held[i - 1u])) {
            g.held[i] = g.held[i - 1u];
            i -= 1u;
        }
        g.held[i] = Hit(true, c.t, r, p, c.barycentrics, c.front_face);
    }
    let c = rayQueryGetCommittedIntersection(&q);
    g.solid = Hit(c.kind != RAY_QUERY_INTERSECTION_NONE, c.t, c.instance_custom_data + c.geometry_index, c.primitive_index, c.barycentrics, c.front_face);
    // (What was held past an opaque surface met later does not count; nor do those not held,
    // which were further still.)
    if (g.solid.found) {
        while (g.count > 0u && g.held[g.count - 1u].t > g.solid.t) {
            g.count -= 1u;
            g.more = false;
        }
    }
    return g;
}

fn shoot_between(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, flags: u32, mask: u32, width: f32) -> Hit {
    var solid: Hit;
    solid.found = false;
    var since: Hit;
    since.found = false;
    var start = t_min;
    var to = t_max;
    for (var n = 0u; n < GATHERS; n++) {
        let g = gather(origin, dir, start, to, flags, mask, since);
        if (g.solid.found) {
            solid = g.solid;
            to = g.solid.t;
        }
        // The nearest that its alpha test keeps (and, if it is seen through, that hides what
        // is behind it) is what the ray meets.
        for (var i = 0u; i < g.count; i++) {
            let h = g.held[i];
            // (A surface that shows a copy of the screen, water or ice, is met only by the
            // pixels' rays that look for one, for what it reflects: every other ray goes through
            // it. See `see_through_light`.)
            if (((records[h.record].flags & 256u) != 0u) != copies_only) {
                since = h;
                continue;
            }
            if (copies_only) {
                return h;
            }
            let color = candidate_color(h, dir, width);
            if (stages_wanted) {
                return h;
            }
            if (alpha_passes(color.a) && ((rec.flags & 16u) == 0u || color.a >= see_through_alpha)) {
                return h;
            }
            since = h;
        }
        if (!g.more) {
            break;
        }
        start = since.t;
    }
    return solid;
}

// How many points on the game's glows each surface the camera sees weighs, to pick the one it
// is lit by (see `glow_light`).
const GLOW_TRIES: u32 = 8u;
const PI: f32 = 3.14159265;

// The light of the game's glows (see `GLOWS` in trace.rs) on surface `s`, which the camera sees,
// as a part of its light in the open, for its colour to multiply: what a diffuse surface gets
// from them, each glow taken for a surface that gives the light the console adds to the picture
// where it is drawn (its colour, by its alpha where it is added by it), as far as nothing is in
// the way. One point on one glow a pixel, with a shadow ray to it from `origin`: picked from
// `GLOW_TRIES` (each a glowing draw at random, one of its triangles, a point on it) by the light
// each would give with nothing in the way, and weighed so that the light comes out right on
// average (resampled importance sampling: J. Talbot and others, 2005). Glows further than
// `OPEN_DISTANCE` give none. (Before, the paths' first bounce found glows by chance, as it went
// through them: their light came out in specks, which the denoisers took for noise, and only what
// the bounce met first shaded it.)
fn glow_light(s: Surface, origin: vec3<f32>, width: f32) -> vec3<f32> {
    let first = trace.glow_record;
    if (first >= trace.records) {
        return vec3<f32>(0.0);
    }
    let draws = trace.records - first;
    var total = 0.0;
    var picked = 0u;
    var picked_prim = 0u;
    var picked_bary = vec2<f32>(0.0);
    var picked_to = vec3<f32>(0.0);
    for (var i = 0u; i < GLOW_TRIES; i++) {
        let r = first + min(u32(rand() * f32(draws)), draws - 1u);
        let tris = records[r].corners / 3u;
        let t = min(u32(rand() * f32(tris)), max(tris, 1u) - 1u);
        let u = sqrt(rand());
        let v = rand();
        if (tris == 0u) {
            continue;
        }
        // (A point on the triangle, all as likely, as weights of its corners 1 and 2 in the
        // scene's order, as a ray's hit has them.)
        let c = (records[r].first_corner + t * 3u) * 3u;
        let p0 = vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]);
        let p1 = vec3<f32>(corners[c + 3u], corners[c + 4u], corners[c + 5u]);
        let p2 = vec3<f32>(corners[c + 6u], corners[c + 7u], corners[c + 8u]);
        let bary = vec2<f32>(u * (1.0 - v), u * v);
        let to = p0 + (p1 - p0) * bary.x + (p2 - p0) * bary.y - s.position;
        let d2 = dot(to, to);
        let n = cross(p1 - p0, p2 - p0);
        if (!(d2 > 1e-6) || d2 > OPEN_DISTANCE * OPEN_DISTANCE || !(dot(n, n) > 0.0)) {
            continue;
        }
        let dir = to * inverseSqrt(d2);
        let facing = dot(s.normal, dir);
        let cosine = select(max(facing, 0.0), abs(facing), s.thin);
        // The light the point stands for, but for the glow's own (with nothing in the way: the
        // cosines at both ends over the distance squared), over how likely it was picked (one
        // over the draws, the draw's triangles and the triangle's area, half of `n`'s length).
        let w = cosine * abs(dot(n, dir)) * 0.5 / d2 * f32(draws) * f32(tris);
        total += w;
        if (w > 0.0 && rand() * total < w) {
            picked = r;
            picked_prim = t;
            picked_bary = bary;
            picked_to = to;
        }
    }
    if (!(total > 0.0)) {
        return vec3<f32>(0.0);
    }
    let dist = length(picked_to);
    let dir = picked_to / dist;
    let color = candidate_color(Hit(true, dist, picked, picked_prim, picked_bary, true), dir, width);
    if (!alpha_passes(color.a)) {
        return vec3<f32>(0.0);
    }
    let light = to_linear(color.rgb) * select(1.0, color.a, (rec.flags & 32u) != 0u);
    // (Through what is seen through, as a bounce goes; a thin surface from the side the glow is.)
    var from_here = origin;
    if (dot(dir, s.face) <= 0.0) {
        if (!s.thin) {
            return vec3<f32>(0.0);
        }
        from_here = s.position - s.face * ray_offset(s.position);
    }
    let through = light_through(from_here, dir, 0.0, dist, MASK_SOLIDS, s.near);
    return at_most(light * through * (total / f32(GLOW_TRIES)) / PI, MOST_LIGHT);
}

// How much of a light gets through to `origin + dir * t_max`: none past what is solid; through
// what is seen through, as much as what is behind it shows through it, as the console blends it:
// what its alpha leaves, and its colour in the rest (a dark grass card casts a shadow, a pale
// bubble of water lets most of the light through: taken for a whole shadow where its alpha was
// half or more, the bubble put a sea level's fish in its shadow). From `t_min` on.
// (From a lifted surface, past the backs of its model's triangles near it: see `shoot_off`, also
// for why it is looked along again in a loop.)
fn light_through(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, mask: u32, near: f32) -> vec3<f32> {
    var through = vec3<f32>(1.0);
    var to = t_max;
    var start = t_min;
    var ray_flags = RAY_FLAG_NONE;
    var part = 0u;
    loop {
        let t = light_between(origin, dir, start, to, mask, ray_flags);
        if (part == 0u) {
            if (!(near > 0.0) || !blocked || blocked_front || blocked_t >= near) {
                through = t;
                break;
            }
            to = min(near, t_max);
            ray_flags = RAY_FLAG_CULL_BACK_FACING;
        } else if (part == 1u) {
            through = t;
            if (near >= t_max || all(t <= vec3<f32>(0.0))) {
                break;
            }
            start = near;
            to = t_max;
            ray_flags = RAY_FLAG_NONE;
        } else {
            through *= t;
            break;
        }
        part += 1u;
    }
    return through;
}

// How much what is seen through shades, as a part of what its alpha says: light comes through it and
// round it from all sides, the more the further off it is (none is left at `OPEN_DISTANCE`). (In full, the thin water over a dungeon's floor shaded the floor black,
// and a glass dome all that is in it.)
const SHADE_OF_THIN: f32 = 0.35;

// Whether `surface` is to find where the surface was in the picture before: for what the
// camera sees, whose motion the upscalers are given, alone.
var<private> wants_before: bool = false;

// What the last shadow ray met, if anything (any of what is in the way; the nearest where
// `nearest`).
var<private> nearest: bool = false;
var<private> blocked: bool;
var<private> blocked_front: bool;
var<private> blocked_t: f32;
// The shadow rays' own flags, on top: past a path's first surface, what is cut out (alpha tested)
// is passed, its shading not paid for.
var<private> shadow_flags: u32 = RAY_FLAG_NONE;

// The face of the surface a shadow ray leaves (none: 0), and how close over it what lies flat on it
// is passed, where it is drawn from below alone: the undersides of things that are seen through
// from above, as they are culled there, lay dark streaks on the tables of Sweet Mystery Galaxy. (What
// has another side blocks the light with that.)
var<private> leaving: vec3<f32> = vec3<f32>(0.0);
const LID: f32 = 16.0;

fn is_lid(h: Hit) -> bool {
    if (h.t > LID || !h.front) {
        return false;
    }
    let c = (records[h.record].first_corner + h.prim * 3u) * 3u;
    let a = vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]);
    let n = cross(vec3<f32>(corners[c + 3u], corners[c + 4u], corners[c + 5u]) - a, vec3<f32>(corners[c + 6u], corners[c + 7u], corners[c + 8u]) - a);
    return abs(dot(n, leaving)) > 0.95 * length(n);
}

fn light_between(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, mask: u32, flags: u32) -> vec3<f32> {
    var through = vec3<f32>(1.0);
    blocked = false;
    var since: Hit;
    since.found = false;
    var start = t_min;
    for (var n = 0u; n < GATHERS; n++) {
        let g = gather(origin, dir, start, t_max, select(RAY_FLAG_TERMINATE_ON_FIRST_HIT, RAY_FLAG_NONE, nearest) | flags | shadow_flags, mask, since);
        if (g.solid.found && is_lid(g.solid)) {
            since.found = false;
            start = g.solid.t + 0.02;
            continue;
        }
        if (g.solid.found) {
            blocked = true;
            blocked_front = g.solid.front;
            blocked_t = g.solid.t;
            return vec3<f32>(0.0);
        }
        for (var i = 0u; i < g.count; i++) {
            let h = g.held[i];
            let color = candidate_color(h, dir, 1.0);
            if (stages_wanted) {
                return vec3<f32>(0.0);
            }
            if (alpha_passes(color.a) && (rec.flags & 256u) == 0u) {
                let thin = (rec.flags & 16u) != 0u;
                if (thin) {
                    let a = clamp(color.a, 0.0, 1.0) * SHADE_OF_THIN * max(1.0 - h.t / OPEN_DISTANCE, 0.0);
                    through *= (1.0 - a) + a * min(to_linear(color.rgb), vec3<f32>(1.0));
                }
                if (!thin || all(through < vec3<f32>(0.01))) {
                    blocked = true;
                    blocked_front = h.front;
                    blocked_t = h.t;
                    return vec3<f32>(0.0);
                }
            }
            since = h;
        }
        if (!g.more) {
            break;
        }
        start = since.t;
    }
    return through;
}

fn fresnel(cosine: f32) -> f32 {
    return reflectance(cosine, 0.04);
}

// How much a smooth surface that reflects `head_on` of the light coming straight at it reflects
// of that coming at `cosine` (Schlick).
fn reflectance(cosine: f32, head_on: f32) -> f32 {
    return head_on + (1.0 - head_on) * pow(1.0 - clamp(cosine, 0.0, 1.0), 5.0);
}

// What the game's water and ice reflect head on (see `see_through_light`): as polished ice in the
// open, where it drew models again turned over under them (`mirrored` in renderer.rs), and what
// else is seen through, smoke and spray, a little.
const ICE_HEAD_ON: f32 = 0.25;
const SEEN_THROUGH_HEAD_ON: f32 = 0.08;

// The game puts a light where what gives it is, in it: a Luma's glow, a lamp's flame. What is
// within this distance of a light (in the game's units: Mario is some 150 tall) does not shade
// it, or no ray would ever reach it. (On Sky Station a Luma's yellow light, one of the main
// lights, was cut off by the Luma itself: the light in the open counted it, the light traced
// never did, and the level came out blue.)
const LIGHT_RADIUS: f32 = 80.0;

// A shiny surface's roughness, squared, and how far its reflections spread (radians).
const ROUGHNESS2: f32 = 0.09;
const GLOSS_ANGLE: f32 = 0.25;

// The light the game's lights give surface `s` (by its first colour channel they light, see
// `chan_has_lights`), each one only where it reaches it, in `.diffuse`. (A shiny surface's
// highlights are the console's own, from its specular channel.) `pc` is the surface's draw's.
struct Direct {
    diffuse: vec3<f32>,
    // The diffuse light there would be with nothing in the way.
    open: vec3<f32>,
}

// What picks the point of each light its shadow ray goes to (`cone_dir`).
var<private> light_point: vec2<f32>;

// Whether `direct_light` takes only the lights that light from afar (no fall-off with distance
// or angle): see `scene_light`.
var<private> far_lights_only: bool = false;

// Whether light `b` (its words in the constants) lights from afar: with no fall-off with distance
// or angle (attenuation function 3 with coefficients other than 1, 0, 0 has).
fn light_from_afar(b: u32, attn_fn: u32) -> bool {
    return !(attn_fn == 3u && any(vec4<f32>(float(b + 5u), float(b + 6u), float(b + 8u), float(b + 9u)) != vec4<f32>(0.0)));
}

fn direct_light(s: Surface, view: vec3<f32>) -> Direct {
    var out: Direct;
    out.diffuse = vec3<f32>(0.0);
    out.open = vec3<f32>(0.0);
    var ctrl = sp_chan(0u);
    if (!chan_has_lights(ctrl)) {
        ctrl = sp_chan(1u);
    }
    if (!chan_has_lights(ctrl)) {
        return out;
    }
    let mask = ((ctrl >> 2u) & 15u) | (((ctrl >> 11u) & 15u) << 4u);
    let diffuse = (ctrl >> 7u) & 3u;
    let attn_fn = (ctrl >> 9u) & 3u;
    let origin = s.lifted + s.face * ray_offset(s.position);
    // Of the lights from afar, only the brightest casts shadows: the others are the game's fill
    // lights (one from below, another from the side), which stand for light from around. (Shadowed
    // by the ground they stand on, walls came out darker than the game draws them.) Lights
    // nearby all do.
    var key = 8u;
    var key_light = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let b = pc.lights + i * 16u;
        let y = dot(to_linear(rgba(word(b + 3u)).rgb), vec3<f32>(0.2126, 0.7152, 0.0722));
        if ((mask & (1u << i)) != 0u && light_from_afar(b, attn_fn) && y > key_light) {
            key = i;
            key_light = y;
        }
    }
    // Casting a shadow ray shades what it meets (the alpha test): the draw's blocks are put back.
    let own = pc;
    for (var i = 0u; i < 8u; i++) {
        pc = own;
        if ((mask & (1u << i)) == 0u) {
            continue;
        }
        let b = pc.lights + i * 16u;
        let afar = light_from_afar(b, attn_fn);
        if (far_lights_only && !afar) {
            continue;
        }
        let to_light = vec3<f32>(float(b + 10u), float(b + 11u), float(b + 12u)) - s.position;
        // (A thin surface is lit on the side the light is: see below.)
        let behind = s.thin && dot(to_light, s.face) < 0.0;
        let f = light_factor(i, diffuse, attn_fn, s.position, select(s.normal, -s.normal, behind));
        if (!(f > 0.0)) {
            continue;
        }
        let dist = length(to_light);
        if (!(dist > 0.0) || dist > 1e30) {
            continue;
        }
        let color = to_linear(rgba(word(b + 3u)).rgb) * trace.light_gain;
        out.open += color * f;
        let dir = cone_dir(to_light / dist, 0.02, fract(light_point + f32(i) * vec2<f32>(0.3819660113, 0.7236067977)));
        // (What is near the light does not shade it: see `LIGHT_RADIUS`. A thin surface, seen
        // through, lets the light behind it through, and is not shaded by others: a column of
        // smoke shaded itself grey, where the game draws it white.)
        let reach = dist - LIGHT_RADIUS;
        // A light behind the triangle that the game's normal faces (where a rounded model turns
        // from the light) is lit as the game's normal says, but for what else is in the way past
        // the model's own triangles near it, which the ray goes into. (Taken for in shadow, or
        // shaded by the model itself, every triangle turned from the light came out in a dark
        // block where the game draws it lit: on Mario's face, on the title screen.)
        var from_here = origin;
        var start = 0.0;
        if (dot(dir, s.face) <= 0.0) {
            if (s.thin) {
                from_here = s.position - s.face * ray_offset(s.position);
            } else if (dot(dir, s.normal) > 0.0) {
                start = max(s.near, 2.0 * s.size);
            } else {
                continue;
            }
        }
        var through = vec3<f32>(1.0);
        var end = min(reach, shadow_reach);
        // The game's lights from afar go with the camera: they stand above and behind it, where
        // they are set in eye space (100000 units up, and as far behind), so that what is seen is
        // lit from where it is seen. What is behind the camera, never in the picture, does not
        // shade them. (On the world maps, the clouds all round the camera cast their shadows on
        // all that was seen: the map came out grey where the game draws it white.)
        if (afar && ((trace.flags >> 8u) & 16384u) == 0u && dir.z > 0.0 && from_here.z < 0.0) {
            end = min(end, -from_here.z / dir.z);
        }
        let mask = select(shadow_mask, MASK_SOLIDS, s.thin);
        if (i == key) {
            main_light = dir;
        }
        if ((!afar || i == key) && end > start) {
            nearest = i == key;
            through = light_through(from_here, dir, start, end, mask, select(s.near, 0.0, start > 0.0));
            if (nearest && blocked && all(through <= vec3<f32>(0.0))) {
                let round = ROUND_FAR * smoothstep(ROUND_FROM, ROUND_TO, blocked_t);
                through = vec3<f32>(max(openness.roofed * smoothstep(0.35 * ROOF, ROOF, blocked_t), round));
            }
            nearest = false;
        }
        pc = own;
        out.diffuse += color * f * through;
    }
    pc = own;
    return out;
}

// Under a roof (a cave, a room with nothing open to the sky: `Openness::roofed`) what shades from
// the main light shades the less the further off it is, and not at all from here on. (The game
// lights its closed places as if they had no roof, from above: shaded by it, the floor of a cave
// was as dark as the shade all over, with no shadow of anything in it to be seen.)
const ROOF: f32 = 1400.0;
// And out of doors, what is far off shades somewhat less than what is near: up to this much of the
// light comes round it, from the one distance to the other. (A wall all of which lay in the shadow
// of something out of sight was as dark as the shade under a ledge.)
const ROUND_FAR: f32 = 0.5;
const ROUND_FROM: f32 = 1000.0;
const ROUND_TO: f32 = 4000.0;

// Towards the main light from the last surface lit, if it is turned to it (else 0).
var<private> main_light: vec3<f32>;

// The light of the scene's main lights (`trace.light_record`'s) on surface `s` of record `r`,
// which the game does not light, and their ambient light (in `.open`'s place, see `cs_bounce`).
// Only those that light from afar: a light that falls off is an object's own (a Luma's glow,
// Mario's lamp in a dark level), which the game's levels were never lit by; it would cast its
// object's shadow on them, as Mario's of a Luma's yellow light, a blue streak on Sky Station.
// (In `shares`: the light of the game's lights is found in one place, see `shoot_off`.)

// The most a surface is lit, as a part of its light in the open.
const MOST_RATIO: f32 = 1.2;

// The least of a surface's light in the open that comes from around (see `shares`): in the open,
// and where the game's lights reach next to nothing of what is seen, in a cave or a room, whose
// roof is in their way. (The game lights its caves as if they had none: all that was not a wall
// turned to the camera came out in shadow.)
const LEAST_AROUND: f32 = 0.4;
const LEAST_AROUND_INSIDE: f32 = 0.75;

fn least_around() -> vec3<f32> {
    return vec3<f32>(mix(LEAST_AROUND_INSIDE, LEAST_AROUND, smoothstep(0.2, 0.75, openness.open)));
}

// How a surface is lit, as parts of its light in the open (the game's lights with nothing in the
// way, and its ambient light): `.direct`, the part of the lights that reaches it; `.around`, the
// ambient light's part, which stands for the light from around (see `cs_bounce`). `.open` is that
// light in the open, `.ambient` the ambient light. A surface the game does not light is lit by
// the scene's main lights (see `scene_light`); one that is lit by nothing, not even an ambient
// light, has all of its look from around.
struct Shares {
    direct: vec3<f32>,
    around: vec3<f32>,
    open: vec3<f32>,
    ambient: vec3<f32>,
}

fn shares(s: Surface, view: vec3<f32>, r: u32) -> Shares {
    var direct: Direct;
    direct.diffuse = vec3<f32>(0.0);
    direct.open = vec3<f32>(0.0);
    var out: Shares;
    out.ambient = s.ambient;
    // (What the game does not light is lit by the scene's main lights, as said above.)
    let scene = !s.lit;
    if (scene) {
        out.ambient = vec3<f32>(0.0);
    }
    if (!scene || trace.light_record != NO_RECORD) {
        if (scene) {
            use_record(trace.light_record);
            // (The ambient light of the channel its lights light: see `direct_light`.)
            out.ambient = to_linear(rgba(xr(select(0x0Bu, 0x0Au, chan_has_lights(sp_chan(0u))))).rgb);
        }
        far_lights_only = scene;
        direct = direct_light(s, view);
        far_lights_only = false;
        if (scene) {
            use_record(r);
        }
    }
    out.open = direct.open + out.ambient;
    if (max(out.open.r, max(out.open.g, out.open.b)) < 1e-3) {
        out.direct = vec3<f32>(0.0);
        out.around = vec3<f32>(1.0);
        return out;
    }
    let o = max(out.open, vec3<f32>(1e-3));
    let around = out.ambient / o;
    // (The light from around is at least `LEAST_AROUND` of it all, and half of what it is
    // coloured by: the game's ambient light is often next to none, or of one colour, as its lights
    // fill a scene from every side with no shadow, and the shade came out black, or blue on wood.)
    out.around = max(mix(vec3<f32>(luminance(around)), around, 0.5), least_around());
    out.direct = direct.diffuse / o * min((1.0 - out.around) / max(1.0 - around, vec3<f32>(1e-3)), vec3<f32>(2.0));
    return out;
}

// How a path's light from around, and how far from the open light its first surface is lit, set
// the chance it goes on past that surface (see `cs_bounce`): one that carries half of it, from a
// surface lit a quarter less (or more) than in the open, always does; one has a quarter of that
// chance at least.
const ROULETTE: f32 = 8.0;
const ROULETTE_LEAST: f32 = 0.25;

// Of a surface the game does not light, the colour past which it glows (see `cs_bounce`), if its
// light in the open is less: three quarters of white.
const GLOW_FROM: f32 = 0.75;

// What a surface a bounce meets passes on of its colour: its hue, a share of it, not how light it
// is (that the game's ambient light says).
const BLEED: f32 = 0.35;

fn tint(c: vec3<f32>) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (l < 1e-4) {
        return vec3<f32>(1.0);
    }
    return min(mix(vec3<f32>(1.0), c / l, BLEED), vec3<f32>(2.0));
}

// The sky's picture in direction `dir` (what a reflection shows of it).
fn sky(dir: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(sky_map, sky_sampler, octahedron(dir), 0.0).rgb;
}

// The light coming back along a ray that hit `h` (shading it with its own draw's lights and
// colour), or the light of the sky and `ambient` where it hit nothing. A lit surface hit is
// taken to get a share of `ambient` from further on.
fn light_along(h: Hit, dir: vec3<f32>, width: f32, ambient: vec3<f32>) -> vec3<f32> {
    if (!h.found) {
        return sky(dir) + ambient * END_AMBIENT;
    }
    let s = surface(h.record, h.prim, h.bary, dir, width, true);
    let c = to_linear(s.color.rgb);
    if (!s.lit) {
        return c;
    }
    return c * (direct_light(s, -dir).diffuse + ambient * END_AMBIENT);
}

// The light of the nearest surface seen through along the pixel's ray `dir` (from the camera)
// before `t_max`, faint ones too, as a part of its light in the open, and its distance in front
// of the camera (w; 0 where there is none): the raster pass lights each surface seen through
// there by it, if it is as far (see `traced_light` in uber.wgsl). As `cs_trace` gives a solid
// surface's, but with the light from around as in the open (no rays look for what hides it, as
// a surface seen through is in the open more than not): no noise, so not denoised.
fn see_through_light(dir: vec3<f32>, t_max: f32) -> vec4<f32> {
    see_through_shine = vec4<f32>(0.0);
    see_through_alpha = 0.125;
    let h = shoot(vec3<f32>(0.0), dir, t_max, RAY_FLAG_NONE, MASK_SEE_THROUGH, 0.0);
    // And the nearest surface before it that shows a copy of the screen (water, ice: drawn as it
    // is, for what it reflects alone).
    // (Not looked for where there is none in the scene: bit 25 of the flags.)
    var c: Hit;
    c.found = false;
    if ((trace.flags & 0x2000000u) != 0u) {
        copies_only = true;
        c = shoot(vec3<f32>(0.0), dir, select(t_max, h.t, h.found), RAY_FLAG_NONE, MASK_SEE_THROUGH, 0.0);
        copies_only = false;
    }
    see_through_alpha = 0.5;
    if (c.found) {
        reflection(c, dir, ICE_HEAD_ON);
    } else if (h.found) {
        reflection(h, dir, SEEN_THROUGH_HEAD_ON);
    }
    if (!h.found) {
        return vec4<f32>(0.0);
    }
    let s = surface(h.record, h.prim, h.bary, dir, h.t * trace.pixel_angle, false);
    let here = shares(s, -dir, h.record);
    // (Half of what a solid there would be: smoke is lit through and through.)
    return vec4<f32>(mix(vec3<f32>(1.0), min(here.direct + here.around, vec3<f32>(MOST_RATIO)), 0.5), min(-s.position.z, TRACED_FARTHEST));
}

// What the surface seen through that the pixel's ray `dir` met at `h` reflects (into
// `see_through_shine`), as much as a smooth surface does from where it is seen, as one that
// reflects `head_on` of the light coming straight at it: water, ice, glass, with the models over
// them (the game's own reflections there are of a picture, or of the models drawn again turned
// over, which are left out: see `mirrored` in renderer.rs). In the one direction, lit by the
// middle of each light: no noise, as the rest of it. Of what is around it, not the sky: the game
// gave water its colour by the sky already, and the sky added again washed it out, milky. Not on
// what the game's lights light, a character's dress drawn seen through: water and ice show a
// copy of the screen, or are not lit.
fn reflection(h: Hit, dir: vec3<f32>, head_on: f32) {
    let s = surface(h.record, h.prim, h.bary, dir, h.t * trace.pixel_angle, false);
    let r = reflect(dir, s.normal);
    if (dot(r, s.face) <= 0.0 || ((rec.flags & 256u) == 0u && (rec.flags & 8u) != 0u)) {
        return;
    }
    let width = h.t * trace.pixel_angle;
    let point = light_point;
    light_point = vec2<f32>(0.5);
    let back = shoot_off(s.lifted + s.face * ray_offset(s.position), r, 1e30, RAY_FLAG_NONE, MASK_SOLIDS, width, s.near);
    if (back.found) {
        // (Seen from the side its normal turns from, the light is reflected as if head on: a
        // cosine of 0 would make it a mirror.)
        let light = at_most(light_along(back, r, width + back.t * trace.pixel_angle, s.ambient), MOST_LIGHT);
        see_through_shine = vec4<f32>(reflectance(abs(dot(s.normal, -dir)), head_on) * light, min(-s.position.z, TRACED_FARTHEST));
    }
    light_point = point;
}

// ---------------------------------------------------------------------------------------------
// The sky.
// ---------------------------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn cs_sky(@builtin(global_invocation_id) id: vec3<u32>) {
    // (Once a picture, before its light is traced: how open it is seen to be, from the picture
    // before, a little at a time, as eyes get used to a room; at once for the first of a scene.)
    if (id.x == 0u && id.y == 0u) {
        let seen = atomicExchange(&openness.seen, 0u);
        let lit = atomicExchange(&openness.lit, 0u);
        let sky = atomicExchange(&openness.sky, 0u);
        let rays = atomicExchange(&openness.rays, 0u);
        if ((trace.flags & 0x1000000u) != 0u) {
            openness.known = 0u;
        }
        if (rays > 32u) {
            let now = 1.0 - smoothstep(0.02, 0.15, f32(sky) / f32(rays));
            openness.roofed = mix(openness.roofed, now, select(1.0, 0.04, openness.known > 2u));
        } else if (openness.known == 0u) {
            openness.roofed = 0.0;
        }
        if (seen > 64u) {
            let now = f32(lit) / 255.0 / f32(seen);
            openness.open = mix(openness.open, now, select(1.0, 0.04, openness.known > 2u));
            openness.known = min(openness.known + 1u, 8u);
        } else if (openness.known == 0u) {
            openness.open = 1.0;
        }
    }
    let size = textureDimensions(sky_out);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let dir = from_octahedron((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size));
    let h = shoot(vec3<f32>(0.0), dir, 1e30, RAY_FLAG_NONE, MASK_SKY, 0.0);
    var color = vec3<f32>(0.0);
    if (h.found) {
        let s = surface(h.record, h.prim, h.bary, dir, h.t * 0.05, true);
        color = to_linear(s.color.rgb);
    }
    textureStore(sky_out, id.xy, vec4<f32>(color, 1.0));
}

// ---------------------------------------------------------------------------------------------
// Each pixel's light.
// ---------------------------------------------------------------------------------------------

// The way through the centre of pixel `p`, as the raster pass sees it: through the viewport and the
// projection back from Vulkan's framebuffer (y down) to the game's eye space, less this picture's
// shift.
fn camera_ray(p: vec2<u32>) -> vec3<f32> {
    let ndc = (vec2<f32>(p) + 0.5 - vec2<f32>(trace.view_x, trace.view_y)) / vec2<f32>(trace.view_w, trace.view_h) * 2.0 - 1.0
        - vec2<f32>(trace.jitter_x, trace.jitter_y);
    return normalize(vec3<f32>((ndc.x + trace.p1) / trace.p0, (-ndc.y + trace.p3) / trace.p2, -1.0));
}

// What each pixel shows, and how much of the game's lights reaches it, as a part of its light in
// the open (see `Shares`). The picture is the surface's colour as the console lights it times that
// part and the light from around's (`cs_bounce`; see `traced_light` in uber.wgsl): in the open its
// look is the game's, and shadows, what stands close and the surfaces around change it. (Lit as
// the light traced, the game's objects came out darker or brighter than the game draws them: its
// lights and ambient colours are made for the console's way of lighting.)
//
// This is done for every pixel of every picture, and apart from the light from around: all but
// the soft edges of shadows is free of noise, so the denoiser need not gather it over the frames
// before, and a shadow is where the thing that casts it is, now. (Gathered with the light from
// around, over 32 frames, shadows came in late and trailed behind what moved.)
//
// Made twice. `cs_direct`, for every pixel, is compiled without the texture stages (PLAIN: see
// tools/shaders), and leaves the pixels whose rays meet what an alpha test cuts out, or what is
// seen through, to `cs_direct_stages`, which starts each of them over. The stages take many
// registers, all held by every pixel whether it runs them or not, and the fewer pixels the card
// has in flight at once, the longer each waits for its rays: on an integrated GPU the pass took
// about two fifths less time without them in it.
//#if PLAIN
@compute @workgroup_size(8, 8)
fn cs_direct(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= trace.width || id.y >= trace.height) {
        return;
    }
    direct_at(id);
    if (stages_wanted) {
        let n = atomicAdd(&left.count, 1u);
        left.pixels[n] = id.x | (id.y << 16u);
        if (n % 64u == 0u) {
            atomicAdd(&left.groups, 1u);
        }
    }
}
//#else
@compute @workgroup_size(64)
fn cs_direct_stages(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= atomicLoad(&left.count)) {
        return;
    }
    let p = left.pixels[id.x];
    direct_at(vec3<u32>(p & 0xFFFFu, p >> 16u, 0u));
}
//#endif

fn direct_at(id: vec3<u32>) {
    let dir = camera_ray(id.xy);
    let debug = trace.flags & 15u;
    // (What to leave out, to time it: the layer seen through, the glows, what is seen through
    // in shadow rays. See `trace::Options::debug`.)
    let skip = trace.flags >> 8u;
    shadow_mask = select(MASK_SCENE, MASK_SOLIDS, (skip & 4u) != 0u);
    light_point = even_pair(id.xy, 1u);

    let hit = shoot(vec3<f32>(0.0), dir, 1e30, select(RAY_FLAG_CULL_BACK_FACING, RAY_FLAG_NONE, debug == 2u) | select(0u, 1u, (skip & 8192u) != 0u), MASK_SOLID | MASK_CUT | MASK_CUT_OFF, 0.0);
    if (stages_wanted) {
        return;
    }
    let guides = (trace.flags & 32u) != 0u;
    let at = id.y * trace.width + id.x;
    if (!hit.found) {
        met[at].record = NO_RECORD;
        textureStore(out_direct, id.xy, vec4<f32>(0.0));
        textureStore(out_guide, id.xy, vec4<f32>(0.0));
        textureStore(out_motion, id.xy, vec4<f32>(0.0));
        if (guides) {
            // (The sky, drawn as it is: all of its colour is its light.)
            textureStore(out_albedo, id.xy, vec4<f32>(1.0));
            textureStore(out_specular_albedo, id.xy, vec4<f32>(0.0));
            textureStore(out_normal_roughness, id.xy, vec4<f32>(0.0, 0.0, 1.0, 1.0));
        }
        return;
    }
    let colored = (debug == 6u || guides) && (skip & 1024u) == 0u;
    wants_before = true;
    let s = surface(hit.record, hit.prim, hit.bary, dir, hit.t * trace.pixel_angle, colored);
    wants_before = false;
    // (No further than the pictures can say: see `TRACED_FARTHEST`.)
    textureStore(out_guide, id.xy, vec4<f32>(s.normal, min(-s.position.z, TRACED_FARTHEST)));
    if (guides) {
        let reflects = select(vec3<f32>(0.0), fresnel(dot(s.normal, -dir)) * s.shine, s.shiny);
        textureStore(out_albedo, id.xy, vec4<f32>(select(vec3<f32>(1.0), to_linear(s.color.rgb), colored), 1.0));
        textureStore(out_specular_albedo, id.xy, vec4<f32>(reflects, 1.0));
        textureStore(out_normal_roughness, id.xy, vec4<f32>(s.normal, select(1.0, sqrt(ROUGHNESS2), s.shiny)));
    }
    // (Before anything else is shaded, which changes `rec`.)
    let given = s.clockwise != turned();
    // Where the surface was: through the viewport from the picture before's clip space, plus
    // that picture's shift (its pixel there saw it shifted so), from this pixel.
    var motion = vec4<f32>(0.0);
    if (s.known && s.before.z > 0.0) {
        let view = vec2<f32>(trace.view_w, trace.view_h);
        let was = vec2<f32>(trace.view_x, trace.view_y) + (s.before.xy / s.before.z * 0.5 + 0.5) * view
            + vec2<f32>(trace.jitter_before_x, trace.jitter_before_y) * 0.5 * view;
        motion = vec4<f32>(was - (vec2<f32>(id.xy) + 0.5), min(s.before.z, TRACED_FARTHEST), 1.0);
    }
    textureStore(out_motion, id.xy, motion);

    if ((skip & 2048u) != 0u) {
        shadow_reach = 0.0;
    }
    not_by = select(NO_RECORD, hit.record, (rec.flags & 128u) != 0u);
    leaving = s.face;
    main_light = vec3<f32>(0.0);
    let here = shares(s, -dir, hit.record);
    leaving = vec3<f32>(0.0);
    if (stages_wanted) {
        return;
    }
    let around = vec3<u32>(round(clamp(here.around, vec3<f32>(0.0), vec3<f32>(1.0)) * 1023.0));
    met[at] = Met(hit.record, hit.prim, pack2x16unorm(hit.bary), around.x | (around.y << 10u) | (around.z << 20u));

    // (One pixel in 64: how much of its light in the open reaches it, of what may.)
    if ((id.x & 7u) == 3u && (id.y & 7u) == 3u) {
        let may = luminance(vec3<f32>(1.0) - here.around);
        // (Not what is turned from them all.)
        if (may > 0.05) {
            atomicAdd(&openness.lit, u32(round(clamp(luminance(here.direct) / may, 0.0, 1.0) * 255.0)));
            atomicAdd(&openness.seen, 1u);
        }
        // (And whether it is under the sky: see `ROOF`.)
        if (dot(main_light, s.face) > 0.0) {
            seed = pcg(id.x + pcg(id.y + pcg(trace.frame)));
            let up = cone_dir(main_light, 1.0, vec2<f32>(rand(), rand()));
            if (dot(up, s.face) > 0.0) {
                // (Not past the camera's plane, where the main light's shadow rays end too: see
                // `direct_light`. On the world maps the clouds all round the camera, behind it,
                // took the map for under a roof, and its shadows were lifted as a cave's.)
                let leaves = s.lifted + s.face * ray_offset(s.position);
                var reach = 1e30;
                if (((trace.flags >> 8u) & 16384u) == 0u && up.z > 0.0 && leaves.z < 0.0) {
                    reach = -leaves.z / up.z;
                }
                var sees: ray_query;
                rayQueryInitialize(&sees, scene, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_CULL_NO_OPAQUE, MASK_SOLID, 0.0, reach, leaves, up));
                rayQueryProceed(&sees);
                atomicAdd(&openness.sky, select(0u, 1u, rayQueryGetCommittedIntersection(&sees).kind == RAY_QUERY_INTERSECTION_NONE));
                atomicAdd(&openness.rays, 1u);
            }
        }
    }

    var direct = here.direct;
    switch debug {
        case 1u: {
            direct = s.normal * 0.5 + 0.5;
        }
        case 2u: {
            // Whether the ray tracer takes the triangles that look clockwise, as `cs_scene` gave
            // them, for front faces: green where it does, red where not.
            direct = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), hit.front == given);
        }
        case 3u: {
            let k = pcg(hit.record);
            direct = vec3<f32>(f32(k & 255u), f32((k >> 8u) & 255u), f32((k >> 16u) & 255u)) / 255.0;
        }
        case 5u, 9u: {
            direct = vec3<f32>(0.0);
        }
        case 6u: {
            direct = to_linear(s.color.rgb);
        }
        case 8u: {
            // Red where a surface counts as shiny.
            direct = select(vec3<f32>(0.0), vec3<f32>(0.25, 0.0, 0.0), s.shiny);
        }
        default: {}
    }
    textureStore(out_direct, id.xy, vec4<f32>(direct, 1.0));
}

// The light of the nearest surface seen through (smoke, spray, water: see `see_through_light`),
// for one pixel of each `SEE_THROUGH_RATE` by as many: it has no detail of its own, and took close
// to half the time `cs_direct` took for every pixel on an integrated GPU. In a
// pipeline of its own, too, `cs_direct` is a smaller one.
@compute @workgroup_size(8, 8)
fn cs_see_through(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.xy * SEE_THROUGH_RATE;
    if (p.x >= trace.width || p.y >= trace.height) {
        return;
    }
    see_through_shine = vec4<f32>(0.0);
    var layer = vec4<f32>(0.0);
    let skip = trace.flags >> 8u;
    if ((skip & 1u) == 0u && (trace.flags & 64u) != 0u) {
        shadow_mask = select(MASK_SCENE, MASK_SOLIDS, (skip & 4u) != 0u);
        light_point = even_pair(p, 1u);
        // Up to the solid surface `cs_direct` found there (in front of the sky too).
        let hit = met[p.y * trace.width + p.x];
        var to = 1e30;
        if (hit.record != NO_RECORD) {
            let bary = unpack2x16unorm(hit.bary);
            let c = (records[hit.record].first_corner + hit.prim * 3u) * 3u;
            let w = vec3<f32>(1.0 - bary.x - bary.y, bary.x, bary.y);
            to = length(vec3<f32>(corners[c], corners[c + 1u], corners[c + 2u]) * w.x
                + vec3<f32>(corners[c + 3u], corners[c + 4u], corners[c + 5u]) * w.y
                + vec3<f32>(corners[c + 6u], corners[c + 7u], corners[c + 8u]) * w.z);
        }
        layer = see_through_light(camera_ray(p), to);
    }
    textureStore(out_see_through, id.xy, layer);
    let across = (trace.width + SEE_THROUGH_RATE - 1u) / SEE_THROUGH_RATE;
    textureStore(out_see_through, vec2<u32>(id.x + across, id.y), see_through_shine);
}

// The light from around, the game's glows and what shiny surfaces reflect, for one pixel of each
// `trace.rate` by `trace.rate`, at what `cs_direct` found it shows.
//
// The light from around: a path bouncing off diffuse surfaces. Where it leaves into the open,
// the light is the game's ambient light (all of it: the light from around, in a closed room
// too); a surface it meets gives that light as much as it is lit itself (as a part of its
// own light in the open: a wall in shadow gives less) and a little of its colour, and what
// stands close takes some of it. (Taken as light, what a surface meets came out much darker
// than the game draws it in closed rooms and narrow places, the walls giving less than the
// game's ambient light, which counts them already.)
@compute @workgroup_size(8, 8)
fn cs_bounce(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.xy * trace.rate + vec2<u32>(trace.phase % trace.rate, trace.phase / trace.rate);
    if (p.x >= trace.width || p.y >= trace.height) {
        // (Past the picture's edge, where its size is odd: none.)
        textureStore(out_around, id.xy, vec4<f32>(0.0));
        textureStore(out_specular, id.xy, vec4<f32>(0.0));
        return;
    }
    let hit = met[p.y * trace.width + p.x];
    if (hit.record == NO_RECORD) {
        textureStore(out_around, id.xy, vec4<f32>(0.0));
        textureStore(out_specular, id.xy, vec4<f32>(0.0));
        return;
    }
    seed = pcg(p.x + pcg(p.y + pcg(trace.frame)));
    let dir = camera_ray(p);
    let debug = trace.flags & 15u;
    let skip = trace.flags >> 8u;
    let bary = unpack2x16unorm(hit.bary);
    let s = surface(hit.record, hit.prim, bary, dir, 0.0, false);
    let ambient = s.ambient;
    let width = length(s.position) * trace.pixel_angle;
    let around = vec3<f32>(vec3<u32>(hit.around, hit.around >> 10u, hit.around >> 20u) & vec3<u32>(1023u)) / 1023.0;
    shadow_mask = select(MASK_SOLIDS, MASK_SOLID, (skip & 16u) != 0u);
    shadow_reach = select(select(1e30, OPEN_DISTANCE, (skip & 64u) != 0u), 0.0, (skip & 128u) != 0u);
    let origin = s.lifted + s.face * ray_offset(s.position);
    not_by = select(NO_RECORD, hit.record, (rec.flags & 128u) != 0u);

    // The light of the game's glows near it (see `glow_light`) and of the surfaces that glow (see
    // below): a light of its own, on top of the game's, which its colour multiplies.
    var glow = vec3<f32>(0.0);
    if ((skip & 2u) == 0u && (trace.flags & 128u) != 0u) {
        glow = glow_light(s, origin, width);
    }
    var glows_met = vec3<f32>(0.0);
    // (Past the first surface's own shadow rays, what is cut out does not shade the light.)
    shadow_flags = RAY_FLAG_CULL_NO_OPAQUE;
    // The average of `trace.paths` paths (one, unless `SB4_PT_PATHS` says more: a development
    // aid), each its own way from the surface.
    var diffuse = vec3<f32>(0.0);
    let paths = clamp(trace.paths, 1u, 4u);
    for (var path = 0u; path < paths; path++) {
        var glowing = vec3<f32>(0.0);
        // (The light of the surface's own lights is `cs_direct`'s.)
        var light = vec3<f32>(0.0);
        var weight = around;
        var from_here = origin;
        var near = s.near;
        var n = s.normal;
        var face = s.face;
        var spread = width;
        // (The ends the path could have taken where it went on by chance, and how much more what it
        // finds past them counts for, those chances: see below.)
        var settled = vec3<f32>(0.0);
        var keep = 1.0;
        // (And how the last surface met is lit, as a part of the open light.)
        var lit_there = vec3<f32>(1.0);
        for (var bounce = 0u; bounce < trace.bounces; bounce++) {
            // Past its first surface, a path goes on only by chance (`ROULETTE`) where that surface
            // is lit much as in the open, or the light from around counts for little, and ends as
            // in the open otherwise. What one that goes on finds past that end is counted the more
            // for it: an end as in the open is near what the path finds there (unlike one that
            // gives nothing, the others carrying all of it), so there is little noise and little
            // for `MOST_RATIO` to cut. In a closed room, where it matters, a path always goes on.
            // (The second bounce took a sixth of the frame.) (Past each surface after the first, as
            // the light it carries grows less: a path of four bounces went on through all of them.)
            // `settled` and `keep` add up the ends taken and the chances: an end here gives
            // `settled + keep * (light + weight)`.
            if (bounce >= 1u && (skip & 256u) == 0u) {
                let chance = clamp(luminance(weight * abs(vec3<f32>(1.0) - lit_there)) * ROULETTE, ROULETTE_LEAST, 1.0);
                if (chance < 1.0) {
                    if (rand() >= chance) {
                        break;
                    }
                    settled += keep * (light + weight) * (1.0 - 1.0 / chance);
                    keep /= chance;
                }
            }
            // (The first bounce's way is the one that counts for most of the noise: evenly spread.)
            var by = vec2<f32>(0.0);
            if (bounce == 0u) {
                by = even_pair(id.xy, 2u + path);
            } else {
                by = vec2<f32>(rand(), rand());
            }
            var d = cosine_dir(n, by);
            if (dot(d, face) <= 0.0) {
                d = d - 2.0 * dot(d, face) * face;
            }
            // (Through what is seen through: grass cards and smoke hide no light from around.)
            let h = shoot_off(from_here, d, OPEN_DISTANCE, select(RAY_FLAG_NONE, RAY_FLAG_CULL_NO_OPAQUE, bounce > 0u), select(MASK_SOLIDS, MASK_SOLID, (skip & 32u) != 0u), spread, near);
            if (!h.found) {
                break;
            }
            weight *= mix(NEAR_KEEP, 1.0, smoothstep(0.0, NEAR_DISTANCE, h.t));
            // A diffuse bounce spreads the cone wide: the textures there are seen blurred.
            spread = spread + h.t * 0.5;
            // Its colour tints the light a little, at every surface the path meets: a red wall
            // makes the floor by it redder, and the wall a little the floor's colour again. (Only
            // for the first surface once, when the game's vertex work was done for each colour:
            // past it, the colours took a fifth of the frame.)
            let t = surface(h.record, h.prim, h.bary, d, spread, (skip & 512u) == 0u);
            let c = to_linear(t.color.rgb);
            weight *= tint(c);
            light_point = vec2<f32>(rand(), rand());
            let there = shares(t, -d, h.record);
            // A surface the game does not light that is brighter than all the light that reaches it
            // (lava, a lit window) glows: what it shows past that light is its own, and lights what
            // is near it as the game's glows do. (Its colour is the light it gives: no surface
            // gives back more than it is given. But a level's light is baked into its colours, and
            // the game's lights do not show all of it: only what is past `GLOW_FROM` counts.)
            if (bounce == 0u && !t.lit) {
                glowing += at_most(max(max(c - max(there.open, vec3<f32>(GLOW_FROM)), vec3<f32>(0.0)), c * (0.5 * glows_by_color(c))), MOST_LIGHT);
            }
            light += weight * there.direct;
            weight *= there.around;
            lit_there = there.direct + there.around;
            not_by = NO_RECORD;
            from_here = t.lifted + t.face * ray_offset(t.position);
            near = t.near;
            n = t.normal;
            face = t.face;
        }
        // (Past the path's last surface, the light from around is as in the open.)
        light += weight;
        light = settled + keep * light;
        diffuse += min(max(light, vec3<f32>(0.0)), vec3<f32>(MOST_RATIO));
        glows_met += glowing;
    }
    diffuse /= f32(paths);
    glow += glows_met / f32(paths);
    shadow_flags = RAY_FLAG_NONE;
    // (Light that is added, as reflections are: a surface the game draws dark is lit by it too.)
    if (any(glow > vec3<f32>(0.0))) {
        glow *= to_linear(candidate_color(Hit(true, length(s.position), hit.record, hit.prim, bary, true), dir, 0.0).rgb);
    }

    // A shiny surface also reflects what is around it. (Highlights of the game's lights are the
    // console's own, from its specular channels: only reflections are traced.)
    var specular = vec3<f32>(0.0);
    if (s.shiny && (skip & 4096u) == 0u) {
        let r = reflect(dir, s.normal);
        let d = cone_dir(r, GLOSS_ANGLE, even_pair(id.xy, 7u));
        if (dot(d, s.face) > 0.0) {
            let h = shoot_off(origin, d, 1e30, RAY_FLAG_NONE, MASK_SCENE, width, s.near);
            light_point = vec2<f32>(rand(), rand());
            if (h.found || !s.glass) {
                specular += fresnel(dot(s.normal, -dir)) * s.shine * at_most(light_along(h, d, width + h.t * trace.pixel_angle, ambient), MOST_LIGHT);
            }
        }
    }

    switch debug {
        case 1u, 2u, 3u, 4u, 6u: {
            // (`cs_direct` shows these.)
            diffuse = vec3<f32>(0.0);
            specular = vec3<f32>(0.0);
        }
        case 5u, 7u: {
            // The part of the light from around alone; no reflections.
            specular = vec3<f32>(0.0);
        }
        case 8u: {
            // The reflections alone.
            diffuse = vec3<f32>(0.0);
        }
        case 9u: {
            // The light of the game's glows alone.
            diffuse = vec3<f32>(0.0);
            specular = glow;
        }
        default: {
            specular += glow;
        }
    }
    textureStore(out_around, id.xy, vec4<f32>(diffuse, 1.0));
    textureStore(out_specular, id.xy, vec4<f32>(specular, 1.0));
}
