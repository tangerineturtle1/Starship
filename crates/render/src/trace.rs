//! Path tracing, on the graphics card (see PLAN.md, "Path tracing", and the shaders
//! pathtrace.wgsl and denoise.wgsl).
//!
//! Each frame the renderer hands over the scene: the game's solid draws of its 3D world in the
//! main camera's view, as [`Record`]s, with the textures and samplers they use. Here their
//! triangles are put in the camera's eye space on the GPU (`cs_scene`), into acceleration
//! structures built anew each frame (the scene changes all the time, and a frame between game
//! frames moves all of it); the sky is drawn all round the camera into a small picture
//! (`cs_sky`); what each pixel shows is found, and how much of the game's lights reaches it
//! (`cs_direct`); then the light from around (`cs_bounce`), for one pixel in four where the
//! game's own denoiser makes it whole again over time and space. The raster pass then draws
//! those surfaces lit by it (`traced_light` in uber.wgsl), the rest as ever.

use crate::gpu::{Allocator, Gpu, HostBuffer, Image, Result, TRACED_SAMPLERS, TRACED_TEXTURES};
use crate::renderer::FRAMES_IN_FLIGHT;
use ash::vk;
use sb4_gx::frame::Blocks;

static SHADER: &[u8] = include_bytes!("../shaders/pathtrace.spv");
static PLAIN: &[u8] = include_bytes!("../shaders/pathtrace_plain.spv");
static DENOISE: &[u8] = include_bytes!("../shaders/denoise.spv");

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |e| format!("path tracing: {what}: {e}")
}

/// Compiles the tracer's pipelines: the scene's, the sky's and the tracer's four (with `layout`),
/// and the denoiser's three (with `denoise_layout`), through `cache`, which the threads share.
fn compile(d: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, denoise_layout: vk::PipelineLayout) -> Result<Vec<vk::Pipeline>> {
    let started = std::time::Instant::now();
    let module = |bytes: &[u8]| -> Result<vk::ShaderModule> {
        let code = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).map_err(|e| format!("path tracing: read shader: {e}"))?;
        unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(vk_err("create shader module"))
    };
    // (Development aids: `SB4_PT_SHADER=<file>` traces with another build of pathtrace.spv, and
    // `SB4_PT_SHADER_B=<file>` makes a second set of tracing pipelines of one (but `cs_direct`), to time beside the first:
    // see `Timer`.)
    let read = |var: &str| {
        std::env::var_os(var).and_then(|path| match std::fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                eprintln!("[render] path tracing: {}: {e}", path.to_string_lossy());
                None
            }
        })
    };
    let other = read("SB4_PT_SHADER");
    let second = read("SB4_PT_SHADER_B");
    let shader = module(other.as_deref().unwrap_or(SHADER))?;
    let mut modules = vec![shader];
    let made = module(DENOISE).and_then(|denoise| {
        modules.push(denoise);
        modules.push(module(PLAIN)?);
        second.as_deref().map(module).transpose().map(|b| (denoise, b))
    });
    let plain = modules.get(2).copied().unwrap_or_default();
    let (denoise, shader_b) = match made {
        Ok(m) => m,
        Err(e) => {
            for m in modules {
                unsafe { d.destroy_shader_module(m, None) };
            }
            return Err(e);
        }
    };
    let mut entries = vec![
        (shader, c"cs_scene", layout),
        (shader, c"cs_sky", layout),
        (plain, c"cs_direct", layout),
        (shader, c"cs_direct_stages", layout),
        (shader, c"cs_see_through", layout),
        (shader, c"cs_bounce", layout),
        (denoise, c"cs_temporal", denoise_layout),
        (denoise, c"cs_filter", denoise_layout),
        (denoise, c"cs_finish", denoise_layout),
    ];
    if let Some(b) = shader_b {
        entries.extend([(b, c"cs_direct_stages", layout), (b, c"cs_see_through", layout), (b, c"cs_bounce", layout)]);
    }
    // Each pipeline is made in a thread of its own: the driver compiles those of one call one
    // after another (on a cold cache, the first start after an update, all six took 8.4 s: the
    // tracer most of it).
    let made: Vec<(std::result::Result<vk::Pipeline, vk::Result>, f32)> = std::thread::scope(|scope| {
        let threads: Vec<_> = entries
            .iter()
            .map(|&(module, name, layout)| {
                scope.spawn(move || {
                    let started = std::time::Instant::now();
                    let info = vk::ComputePipelineCreateInfo::default()
                        .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(name))
                        .layout(layout);
                    let made = unsafe { d.create_compute_pipelines(cache, std::slice::from_ref(&info), None) };
                    if started.elapsed() > std::time::Duration::from_millis(100) {
                        crate::specialize::give_back();
                    }
                    (made.map(|p| p[0]).map_err(|(_, e)| e), started.elapsed().as_secs_f32())
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap_or((Err(vk::Result::ERROR_UNKNOWN), 0.0))).collect()
    });
    unsafe {
        d.destroy_shader_module(shader, None);
        d.destroy_shader_module(denoise, None);
        d.destroy_shader_module(plain, None);
        if let Some(b) = shader_b {
            d.destroy_shader_module(b, None);
        }
    }
    if let Some(&e) = made.iter().find_map(|(p, _)| p.as_ref().err()) {
        for p in made.iter().filter_map(|(p, _)| p.ok()) {
            unsafe { d.destroy_pipeline(p, None) };
        }
        return Err(vk_err("create compute pipelines")(e));
    }
    let each: Vec<String> = entries.iter().zip(&made).map(|((_, name, _), (_, s))| format!("{} {s:.2}", name.to_string_lossy())).collect();
    eprintln!("[render] path tracing: pipelines compiled in {:.2} s ({} s)", started.elapsed().as_secs_f32(), each.join(", "));
    let pipelines: Vec<vk::Pipeline> = made.into_iter().filter_map(|(p, _)| p.ok()).collect();
    Ok(pipelines)
}

/// Buffers of kept geometry the tracer reads at once (a draw in another is drawn as ever), and
/// the slot of the frame's own vertices and indices.
pub const GEOMETRY_BUFFERS: usize = 16;
pub const FRAME_BUFFER: u32 = GEOMETRY_BUFFERS as u32;

/// How the scene's draws are told apart: solid surfaces culled on one side, solid surfaces
/// drawn on both, the sky, what is seen through (blended by its alpha over what is behind, not
/// written to depth: grass cards, leaves, smoke, particles), which hides what is behind it where
/// its alpha is half or more, and the game's glows (added to what is behind, not written to
/// depth: a lamp's halo, sparkles), which hide nothing and light what is near them. Last, solid
/// surfaces the game cuts to what stands in some volumes after it has drawn them (see
/// `renderer::cuts_by_alpha`): lit as the others where they are seen, but met by no other ray, as
/// what is cut off them is not there.
pub const ONE_SIDED: usize = 0;
pub const TWO_SIDED: usize = 1;
pub const SKY: usize = 2;
pub const SEE_THROUGH: usize = 3;
pub const GLOWS: usize = 4;
pub const CUT_OFF: usize = 5;
pub const PARTS: usize = 6;

/// [`Record::flags`]: the draw's alpha test cuts its shape out; its faces are the other way round;
/// where it was in the picture before is in its blocks.
pub const ALPHA_TESTED: u32 = 1;
pub const TURNED: u32 = 2;
pub const KNOWN_BEFORE: u32 = 4;
/// The game's lights light it (its colour is not all its light).
pub const LIT: u32 = 8;
/// It is seen through (see [`SEE_THROUGH`]).
pub const SEEN_THROUGH: u32 = 16;
/// A glow (see [`GLOWS`]) added by its alpha (else as it is).
pub const GLOW_BY_ALPHA: u32 = 32;
/// A rope or a ribbon the game draws as it goes: it does not shade itself (pathtrace.wgsl's
/// `not_by`).
pub const NOT_BY_ITSELF: u32 = 128;
/// Seen through and showing a copy of the screen (water, ice): in the scene for what it reflects
/// alone, which the raster pass adds to it, as it is (pathtrace.wgsl's `see_through_light`). No
/// other ray meets it.
pub const REFLECTS_ONLY: u32 = 256;
/// Solid (not cut out by an alpha test) and not lit by the game's lights, but mixed with what is
/// behind by its alpha: glass, where that is less than whole, which reflects what is around it
/// (pathtrace.wgsl's `surface`).
pub const MIXED: u32 = 512;

/// The light of what is seen through is traced for one pixel of each this many by this many
/// (uber.wgsl's).
const SEE_THROUGH_RATE: u32 = 2;

/// No record (see [`Scene::light_record`]).
pub const NO_RECORD: u32 = u32::MAX;

/// The corners (three a triangle) up to which a chip with the processor's memory has its
/// structures made to be fast to trace.
const FAST_TO_TRACE: u32 = 250_000;

/// The sky's picture all round the camera, a side.
const SKY_SIZE: u32 = 64;

/// A draw of the scene, as pathtrace.wgsl reads it.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct Record {
    pub blocks: Blocks,
    pub vertex_buffer: u32,
    pub index_buffer: u32,
    pub first_vertex: u32,
    pub first_index: u32,
    pub first_corner: u32,
    pub corners: u32,
    /// Where its corners' vertex work is in the scene's (see pathtrace.wgsl's `made`), in words,
    /// and how many words a corner's takes: 11, and 3 for each texture coordinate it makes.
    pub first_made: u32,
    pub made_words: u32,
    pub units: [u32; 8],
    pub flags: u32,
}

/// What `cs_scene`, `cs_sky`, `cs_direct` and `cs_bounce` are told (pathtrace.wgsl's `Trace`).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Constants {
    view: [f32; 4],
    projection: [f32; 4],
    jitter: [f32; 2],
    width: u32,
    height: u32,
    frame: u32,
    bounces: u32,
    flags: u32,
    records: u32,
    corners: u32,
    light_gain: f32,
    sky_gain: f32,
    pixel_angle: f32,
    light_record: u32,
    jitter_before: [f32; 2],
    paths: u32,
    glow_record: u32,
    rate: u32,
    phase: u32,
}

/// What the denoiser's passes are told (denoise.wgsl's `Denoise`).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct DenoiseConstants {
    width: u32,
    height: u32,
    step: u32,
    flags: u32,
    rate: u32,
    phase: u32,
    spare: [u32; 2],
    ray: [f32; 4],
}

/// The order the pixels of each two by two have the light from around traced in, a picture each
/// (across, then down): no two in a row are side by side.
const PHASES: [u32; 4] = [0, 3, 1, 2];

/// From a pixel to its place in eye space a unit in front of the camera, for the denoiser
/// (denoise.wgsl's `Denoise::ray`): the way back of `camera_ray` in pathtrace.wgsl.
fn pixel_ray(view: [f32; 4], projection: [f32; 4], jitter: [f32; 2]) -> [f32; 4] {
    let [x, y, w, h] = view.map(f64::from);
    let [p0, p1, p2, p3] = projection.map(f64::from);
    let [jx, jy] = jitter.map(f64::from);
    let across = 2.0 / (w * p0);
    let left = ((0.5 - x) * 2.0 / w - 1.0 - jx + p1) / p0;
    let down = -2.0 / (h * p2);
    let top = (-((0.5 - y) * 2.0 / h - 1.0 - jy) + p3) / p2;
    [across as f32, left as f32, down as f32, top as f32]
}

/// The light traced, as the raster pass reads it (see [`Tracer::light_views`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightViews {
    pub diffuse: vk::ImageView,
    pub specular: vk::ImageView,
    pub see_through: vk::ImageView,
}

/// The frame's scene, as the renderer found it.
pub struct Scene {
    /// Its draws: those of [`ONE_SIDED`], then [`TWO_SIDED`], then [`SKY`], then
    /// [`SEE_THROUGH`], then [`GLOWS`], then [`CUT_OFF`], each list's corners following on from the
    /// one before's.
    pub records: Vec<Record>,
    /// How many of each.
    pub parts: [u32; PARTS],
    /// The textures and samplers the records' units name.
    pub views: Vec<vk::ImageView>,
    pub samplers: Vec<vk::Sampler>,
    /// The main camera's viewport in render-target pixels, and its projection (registers
    /// 0x20-0x23).
    pub view: [f32; 4],
    pub projection: [f32; 4],
    /// This picture's shift, in normalised device coordinates (see `jitter_shift`).
    pub jitter: [f32; 2],
    /// The picture before was of the same scene: the light traced for it may be kept.
    pub continued: bool,
    /// The record whose lights light the scene's surfaces the game does not light (pathtrace.wgsl's
    /// `scene_light`), or [`NO_RECORD`].
    pub light_record: u32,
    /// The buffers the records name.
    pub consts: vk::Buffer,
    pub geometry: [(vk::Buffer, vk::Buffer); GEOMETRY_BUFFERS],
    pub frame_geometry: (vk::Buffer, vk::Buffer),
}

/// How the tracer is set (see `sb4_render::Settings`).
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub bounces: u32,
    /// How many paths a pixel's light from around is the average of, 1 to 4 (a development aid,
    /// `SB4_PT_PATHS`: one, unless set).
    pub paths: u32,
    /// The light from around is traced for one pixel of each `rate` by `rate` (1 or 2).
    pub rate: u32,
    /// What to show instead of the light, a development aid (`SB4_PT_DEBUG`, see `cs_direct`),
    /// plus what to leave out, to time it: 16 the layer seen through, 32 the glows, 64 what is
    /// seen through in shadow rays (and 128, in the renderer, the draws seen through and the
    /// glows from the scene), 256 what is cut out (alpha tested) in the shadow rays of the
    /// surfaces paths meet, 512 what is cut out in the paths' rays, 1024 shadow rays past 600
    /// units from the surfaces paths meet, 2048 all their shadow rays, 4096 the chance that ends
    /// paths past their first surface, 8192 the colour of the first surface a path meets, 16384
    /// that of what the pixel shows (for Ray Reconstruction's guides), 32768 the shadow rays of
    /// what the pixel shows, 65536 reflections, 131072 what is cut out in the camera's rays.
    pub debug: u32,
    /// The ray tracer's front faces look counterclockwise from where a ray comes from, in the
    /// eye space the scene is in (x right, y up, looking down -z), where the console's look
    /// clockwise from the camera. Vulkan has it so, which the debug view `SB4_PT_DEBUG=2` showed
    /// (all red without it); `SB4_PT_FLIP=0` takes it back, to check another driver with.
    pub flip: bool,
    pub light_gain: f32,
    pub sky_gain: f32,
    /// Denoise (else the light is shown as traced, a sample a pixel).
    pub denoise: bool,
    /// Write what DLSS Ray Reconstruction denoises by ([`Tracer::guides`]).
    pub guides: bool,
    /// Where the light is not denoised (for DLSS Ray Reconstruction, which is given it as
    /// traced), denoise it besides for the pictures drawn by it that are not traced (see
    /// [`Tracer::between_views`]). (The upscaler's pictures between two of Ray
    /// Reconstruction's, the last it made moved on, are as drawn where that had nothing, at the
    /// edges of what moved and what came into sight: as traced, the light there was speckled.)
    pub between: bool,
}

/// How many of the render target's `height` rows the viewport `view` (x, y, width, height, which
/// may be negative) reaches down to: those below it are not traced. (The console's frame buffer
/// has 528 lines, of which the game shows 456: one ray in seven was for what nobody sees.)
fn rows_seen(view: [f32; 4], height: u32) -> u32 {
    let down_to = view[1].max(view[1] + view[3]).ceil();
    if down_to >= 1.0 { (down_to as u32).next_multiple_of(8).min(height) } else { height }
}

/// A buffer in the graphics card's memory, with its address.
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    address: vk::DeviceAddress,
}

impl Buffer {
    fn new(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer> {
        let d = &gpu.device;
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE), None) }
            .map_err(vk_err("create buffer"))?;
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let Some(type_index) = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) else {
            unsafe { d.destroy_buffer(buffer, None) };
            return Err("path tracing: no device-local memory".into());
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(type_index).push_next(&mut flags);
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(vk_err("allocate memory")(e));
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            return Err(vk_err("bind memory")(e));
        }
        let address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Ok(Buffer { buffer, memory, size, address })
    }

    fn destroy(&self, gpu: &Gpu) {
        unsafe {
            gpu.device.destroy_buffer(self.buffer, None);
            gpu.device.free_memory(self.memory, None);
        }
    }
}

/// An acceleration structure and the buffer it lives in.
struct Accel {
    handle: vk::AccelerationStructureKHR,
    buffer: Buffer,
    address: vk::DeviceAddress,
}

impl Accel {
    fn new(gpu: &Gpu, size: u64, kind: vk::AccelerationStructureTypeKHR) -> Result<Accel> {
        let rt = gpu.ray_tracing.as_ref().ok_or("path tracing: no ray tracing")?;
        let buffer = Buffer::new(gpu, size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR)?;
        let info = vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.buffer).size(size).ty(kind);
        let handle = match unsafe { rt.accel.create_acceleration_structure(&info, None) } {
            Ok(h) => h,
            Err(e) => {
                buffer.destroy(gpu);
                return Err(vk_err("create acceleration structure")(e));
            }
        };
        let address = unsafe {
            rt.accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle))
        };
        Ok(Accel { handle, buffer, address })
    }

    fn destroy(&self, gpu: &Gpu) {
        if let Some(rt) = &gpu.ray_tracing {
            unsafe { rt.accel.destroy_acceleration_structure(self.handle, None) };
        }
        self.buffer.destroy(gpu);
    }
}

/// What is let go of once the frames that may still use it are done.
enum Garbage {
    Buffer(Buffer),
    Accel(Accel),
    Image(Image),
}

/// The pictures the tracer writes, at the render target's size.
struct Targets {
    /// The render target's size they were made for.
    asked: vk::Extent2D,
    /// And theirs: as many of its rows as the scene's viewport has reached down to (see
    /// [`rows_seen`]).
    extent: vk::Extent2D,
    /// Whether `guides` and `between` are of that size, for DLSS Ray Reconstruction. Without it
    /// nothing reads or writes them, and they are a pixel each, to be bound (at 1920x1080 they
    /// were 83 MB).
    reconstructs: bool,
    /// The light traced this frame: the game's lights' part, then the light from around and the
    /// specular light of the pixels they were traced for (see pathtrace.wgsl's `out_around`), and
    /// that of the nearest surface seen through (`out_see_through`: what it reflects in the right
    /// half; one pixel of each [`SEE_THROUGH_RATE`] by as many). `around` and `specular` have a
    /// pixel for each traced (`rate`).
    rate: u32,
    direct: Image,
    around: Image,
    specular: Image,
    see_through: Image,
    /// What each pixel shows (pathtrace.wgsl's `met`).
    met: Buffer,
    /// The pixels left to the pass with the texture stages (its `left`).
    left: Buffer,
    /// Normal and depth (see pathtrace.wgsl's `out_guide`), this frame's and the last, and where
    /// each pixel's surface was in the picture before (`out_motion`).
    guide: [Image; 2],
    motion: Image,
    /// The light gathered over the frames, this frame's and the last: from around and specular,
    /// the game's lights' part, and its moments, for how much it varies.
    light: [[Image; 2]; 2],
    lights: [Image; 2],
    moments: [Image; 2],
    /// Where the spatial filter's steps go back and forth, with the last frame's `light`, which
    /// nothing reads any more by then.
    filter: [Image; 2],
    /// The light the raster pass reads: what a surface's colour multiplies, and what is added.
    /// `None`: in `direct` and `motion`, which nothing reads any more by the time it is written
    /// (DLSS Ray Reconstruction alone has the light shown as traced while those are in use).
    shown: Option<[Image; 2]>,
    /// What DLSS Ray Reconstruction denoises by: albedo, specular albedo, normal and roughness.
    guides: [Image; 3],
    /// The light as `shown`, denoised, for the pictures that are not traced where `shown` is as
    /// traced (see [`Options::between`]).
    between: [Image; 2],
}

impl Targets {
    fn shown(&self) -> [&Image; 2] {
        self.shown.as_ref().map_or([&self.direct, &self.motion], |shown| shown.each_ref())
    }

    fn images(&self) -> impl Iterator<Item = &Image> {
        [&self.direct, &self.around, &self.specular, &self.see_through, &self.motion]
            .into_iter()
            .chain(&self.guides)
            .chain(&self.guide)
            .chain(self.light.iter().flatten())
            .chain(&self.lights)
            .chain(&self.moments)
            .chain(&self.filter)
            .chain(self.shown.iter().flatten())
            .chain(&self.between)
    }
}

pub struct Tracer {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT],
    scene_pipeline: vk::Pipeline,
    sky_pipeline: vk::Pipeline,
    /// `cs_direct`'s, `cs_direct_stages`'s, `cs_see_through`'s and `cs_bounce`'s.
    trace_pipelines: [vk::Pipeline; 4],
    /// (Development aid: the second two, `SB4_PT_SHADER_B`'s, or null.)
    trace_pipelines_b: [vk::Pipeline; 3],
    denoise_set_layout: vk::DescriptorSetLayout,
    denoise_layout: vk::PipelineLayout,
    denoise_pool: vk::DescriptorPool,
    /// A set for each frame in flight and each pass that reads other pictures than the last.
    denoise_sets: [[vk::DescriptorSet; DENOISE_SETS]; FRAMES_IN_FLIGHT],
    temporal_pipeline: vk::Pipeline,
    filter_pipeline: vk::Pipeline,
    finish_pipeline: vk::Pipeline,
    /// The pipelines above (null till then), being compiled on a thread of their own: the path
    /// tracer's is large, and takes seconds the first time (the driver keeps it after).
    compiling: Option<std::thread::JoinHandle<Result<Vec<vk::Pipeline>>>>,
    sampler: vk::Sampler,
    records: [Option<HostBuffer>; FRAMES_IN_FLIGHT],
    /// The instances of the parts' structures, written by the command buffer (the structure's
    /// build reads them by address, which host memory here does not have).
    instances: [Option<Buffer>; FRAMES_IN_FLIGHT],
    corners: Option<Buffer>,
    /// Each corner's vertex work (see pathtrace.wgsl's `made`).
    made: Option<Buffer>,
    scratch: Option<Buffer>,
    blas: [Option<Accel>; PARTS],
    tlas: Option<Accel>,
    sky: Option<Image>,
    targets: Option<Targets>,
    /// Images not yet moved out of their first layout.
    fresh: Vec<vk::Image>,
    garbage: Vec<(u64, Garbage)>,
    /// Frames traced, and which of the two denoised pictures is this frame's.
    frame: u64,
    /// The last frame was traced (its pictures hold light).
    last: bool,
    /// The last frame was traced, whoever denoised it.
    went_on: bool,
    /// The pictures of the light shown (`Targets::shown`) hold a frame's.
    shown: bool,
    /// And those for the pictures between (`Targets::between`) hold the same frame's, denoised.
    between: bool,
    /// The last frame's shift (see [`Scene::jitter`]).
    jitter_before: [f32; 2],
    /// A small buffer in the place of geometry buffers there are none of.
    stand_in: Buffer,
    /// How much of what is seen the game's lights reach (pathtrace.wgsl's `openness`).
    openness: Buffer,
    /// Development aid (`SB4_TRACE_TIMER`): the card's time for each of the passes.
    timer: Option<Timer>,
}

/// The card's time for the tracer's passes, said in the log every few seconds (medians): with
/// `SB4_TRACE_TIMER` set.
struct Timer {
    pool: vk::QueryPool,
    period: f64,
    /// Each frame slot's timestamps were written.
    written: [bool; FRAMES_IN_FLIGHT],
    /// The times taken, in microseconds, for each pass, and the way traced (see `cycle`).
    taken: Vec<(usize, [f64; TIMER_MARKS - 1])>,
    /// `SB4_PT_CYCLE`, a list such as `0,b0,16384,0x2`: each frame in turn is traced one of these
    /// ways, with the tracing pipelines (`b`: `SB4_PT_SHADER_B`'s), the structures made the other of
    /// quickly and to be fast to trace (`t`), `SB4_PT_DEBUG` value and (after an `x`) paths a pixel
    /// given, and each way's times are said apart. Timed in one run, side by side, ways that differ by a
    /// tenth of a millisecond can be told apart: from one run to the next, the same way's time
    /// changed by a millisecond on an RTX 5090.
    cycle: Vec<(bool, bool, u32, Option<u32>)>,
    /// The way each frame slot's timestamps are of, and the way of the frame being recorded.
    way: [usize; FRAMES_IN_FLIGHT],
    next: usize,
    /// The times were just said: what the tracer holds is said after them.
    said: bool,
}

/// Where the timestamps are taken: the start, after the corners, the parts' structures, the
/// scene's, the sky, the trace's three passes and the denoiser.
const TIMER_MARKS: usize = 9;
const TIMER_NAMES: [&str; TIMER_MARKS - 1] = ["corners", "parts", "scene", "sky", "direct", "through", "bounce", "denoise"];

impl Timer {
    fn new(gpu: &Gpu) -> Option<Timer> {
        std::env::var_os("SB4_TRACE_TIMER")?;
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count((TIMER_MARKS * FRAMES_IN_FLIGHT) as u32);
        let pool = unsafe { gpu.device.create_query_pool(&info, None) }.ok()?;
        let cycle = std::env::var("SB4_PT_CYCLE")
            .ok()
            .map(|list| {
                list.split(',')
                    .filter_map(|way| {
                        let way = way.trim();
                        let (b, way) = way.strip_prefix('b').map_or((false, way), |rest| (true, rest));
                        let (slow, way) = way.strip_prefix('t').map_or((false, way), |rest| (true, rest));
                        let (debug, paths) = way.split_once('x').map_or((way, None), |(d, p)| (d, Some(p)));
                        let paths = match paths.map(str::parse) {
                            Some(Ok(p)) => Some(Some(p)),
                            Some(Err(_)) => None,
                            None => Some(None),
                        }?;
                        debug.parse().ok().map(|debug| (b, slow, debug, paths))
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Timer {
            pool,
            period: f64::from(gpu.limits.timestamp_period),
            written: [false; FRAMES_IN_FLIGHT],
            taken: Vec::new(),
            cycle,
            way: [0; FRAMES_IN_FLIGHT],
            next: 0,
            said: false,
        })
    }

    /// How frame `frame` is traced, with `SB4_PT_CYCLE`: with the second pipelines, with structures
    /// made to be fast to trace, its debug value, and its paths a pixel where given.
    fn choose(&mut self, frame: u64) -> Option<(bool, bool, u32, Option<u32>)> {
        if self.cycle.is_empty() {
            return None;
        }
        self.next = (frame % self.cycle.len() as u64) as usize;
        Some(self.cycle[self.next])
    }

    /// Reads frame slot `f`'s times from when it was last used (done by now), and readies it.
    fn begin(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, f: usize) {
        let first = (f * TIMER_MARKS) as u32;
        if std::mem::take(&mut self.written[f]) {
            let mut data = [0u64; TIMER_MARKS];
            if unsafe { d.get_query_pool_results(self.pool, first, &mut data, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                self.taken.push((self.way[f], std::array::from_fn(|i| data[i + 1].wrapping_sub(data[i]) as f64 * self.period / 1e3)));
            }
            if self.taken.len() >= (80 * self.cycle.len()).max(240) {
                for way in 0..self.cycle.len().max(1) {
                    let mut said = String::new();
                    for (i, name) in TIMER_NAMES.iter().enumerate() {
                        let mut v: Vec<f64> = self.taken.iter().filter(|t| t.0 == way).map(|t| t.1[i]).collect();
                        if v.is_empty() {
                            continue;
                        }
                        v.sort_by(f64::total_cmp);
                        said += &format!(" {name} {:.2}", v[v.len() / 2] / 1e3);
                    }
                    let named = self.cycle.get(way).map_or(String::new(), |&(b, slow, debug, paths)| {
                        format!(" [{}{}{debug}{}]", if b { "b" } else { "" }, if slow { "t" } else { "" }, paths.map_or(String::new(), |p| format!("x{p}")))
                    });
                    eprintln!("[trace] card's time (ms, medians){named}:{said}");
                }
                self.taken.clear();
                self.said = true;
            }
        }
        self.way[f] = self.next;
        unsafe { d.cmd_reset_query_pool(cmd, self.pool, first, TIMER_MARKS as u32) };
    }

    fn mark(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, f: usize, n: usize) {
        unsafe { d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, (f * TIMER_MARKS + n) as u32) };
        if n == TIMER_MARKS - 1 {
            self.written[f] = true;
        }
    }
}

/// Passes of the denoiser that read their own descriptor set: the temporal one, one for each of
/// the spatial filter's steps, and the one that puts the light together, twice (as traced and
/// denoised, see [`Options::between`]).
const FILTER_STEPS: usize = 4;
const DENOISE_SETS: usize = 3 + FILTER_STEPS;

/// The pictures a pass of the denoiser reads, and those it reads and writes (denoise.wgsl's
/// bindings).
const DENOISE_READ: usize = 10;
const DENOISE_IMAGES: usize = 14;

impl Tracer {
    /// `cache`: a pipeline cache for the tracer's alone, which outlives it.
    pub fn new(gpu: &Gpu, cache: vk::PipelineCache) -> Result<Tracer> {
        let d = &gpu.device;
        let all = vk::ShaderStageFlags::COMPUTE;
        let binding = |n: u32, ty: vk::DescriptorType, count: u32| {
            vk::DescriptorSetLayoutBinding::default().binding(n).descriptor_type(ty).descriptor_count(count).stage_flags(all)
        };
        use vk::DescriptorType as T;
        let geometry = GEOMETRY_BUFFERS as u32 + 1;
        let bindings = [
            binding(0, T::STORAGE_BUFFER, 1),
            binding(1, T::STORAGE_BUFFER, 1),
            binding(2, T::ACCELERATION_STRUCTURE_KHR, 1),
            binding(3, T::STORAGE_BUFFER, geometry),
            binding(4, T::STORAGE_BUFFER, geometry),
            binding(5, T::SAMPLED_IMAGE, TRACED_TEXTURES),
            binding(6, T::SAMPLER, TRACED_SAMPLERS),
            binding(7, T::STORAGE_BUFFER, 1),
            binding(8, T::STORAGE_IMAGE, 1),
            binding(9, T::STORAGE_IMAGE, 1),
            binding(10, T::STORAGE_IMAGE, 1),
            binding(11, T::STORAGE_IMAGE, 1),
            binding(12, T::SAMPLED_IMAGE, 1),
            binding(13, T::SAMPLER, 1),
            binding(14, T::STORAGE_IMAGE, 1),
            binding(15, T::STORAGE_IMAGE, 1),
            binding(16, T::STORAGE_IMAGE, 1),
            binding(17, T::STORAGE_IMAGE, 1),
            binding(18, T::STORAGE_IMAGE, 1),
            binding(19, T::STORAGE_BUFFER, 1),
            binding(20, T::STORAGE_IMAGE, 1),
            binding(21, T::STORAGE_BUFFER, 1),
            binding(22, T::STORAGE_BUFFER, 1),
            binding(23, T::STORAGE_BUFFER, 1),
        ];
        let partly = vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        let flags = bindings.map(|b| if b.binding == 5 || b.binding == 6 { partly } else { vk::DescriptorBindingFlags::empty() });
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut flags_info);
        let set_layout = unsafe { d.create_descriptor_set_layout(&set_info, None) }
            .map_err(vk_err("create descriptor set layout"))?;
        let ranges = [vk::PushConstantRange::default().stage_flags(all).size(std::mem::size_of::<Constants>() as u32)];
        let set_layouts = [set_layout];
        let layout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None) }
            .map_err(vk_err("create pipeline layout"))?;
        let f = FRAMES_IN_FLIGHT as u32;
        let sizes = [
            vk::DescriptorPoolSize { ty: T::STORAGE_BUFFER, descriptor_count: f * (8 + 2 * geometry) },
            vk::DescriptorPoolSize { ty: T::ACCELERATION_STRUCTURE_KHR, descriptor_count: f },
            vk::DescriptorPoolSize { ty: T::SAMPLED_IMAGE, descriptor_count: f * (TRACED_TEXTURES + 1) },
            vk::DescriptorPoolSize { ty: T::SAMPLER, descriptor_count: f * (TRACED_SAMPLERS + 1) },
            vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: f * 10 },
        ];
        let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(f).pool_sizes(&sizes), None) }
            .map_err(vk_err("create descriptor pool"))?;
        let layouts = [set_layout; FRAMES_IN_FLIGHT];
        let made = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }
            .map_err(vk_err("allocate descriptor sets"))?;
        let sets: [vk::DescriptorSet; FRAMES_IN_FLIGHT] = std::array::from_fn(|i| made[i]);

        // The denoiser: pictures in and out, and the guides.
        let denoise_bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..DENOISE_IMAGES)
            .map(|n| binding(n as u32, if n < DENOISE_READ { T::SAMPLED_IMAGE } else { T::STORAGE_IMAGE }, 1))
            .collect();
        let denoise_set_layout = unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&denoise_bindings), None) }
            .map_err(vk_err("create descriptor set layout"))?;
        let denoise_ranges = [vk::PushConstantRange::default().stage_flags(all).size(std::mem::size_of::<DenoiseConstants>() as u32)];
        let denoise_set_layouts = [denoise_set_layout];
        let denoise_layout = unsafe {
            d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&denoise_set_layouts).push_constant_ranges(&denoise_ranges), None)
        }
        .map_err(vk_err("create pipeline layout"))?;
        let n = (FRAMES_IN_FLIGHT * DENOISE_SETS) as u32;
        let denoise_sizes = [
            vk::DescriptorPoolSize { ty: T::SAMPLED_IMAGE, descriptor_count: n * DENOISE_READ as u32 },
            vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: n * (DENOISE_IMAGES - DENOISE_READ) as u32 },
        ];
        let denoise_pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(n).pool_sizes(&denoise_sizes), None) }
            .map_err(vk_err("create descriptor pool"))?;
        let denoise_layouts = vec![denoise_set_layout; n as usize];
        let made = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(denoise_pool).set_layouts(&denoise_layouts)) }
            .map_err(vk_err("allocate descriptor sets"))?;
        let denoise_sets = std::array::from_fn(|f| std::array::from_fn(|p| made[f * DENOISE_SETS + p]));

        let sampler = unsafe {
            d.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(0.0),
                None,
            )
        }
        .map_err(vk_err("create sampler"))?;
        let stand_in = Buffer::new(gpu, 256, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let openness = Buffer::new(gpu, 32, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        // (Last: nothing after it can fail and leave the thread with the device.)
        let device = d.clone();
        let compiling = std::thread::Builder::new()
            .name("path tracing pipelines".into())
            .spawn(move || compile(&device, cache, layout, denoise_layout))
            .map_err(|e| format!("path tracing: start compiling: {e}"))?;
        Ok(Tracer {
            set_layout,
            layout,
            pool,
            sets,
            scene_pipeline: vk::Pipeline::null(),
            sky_pipeline: vk::Pipeline::null(),
            trace_pipelines: [vk::Pipeline::null(); 4],
            trace_pipelines_b: [vk::Pipeline::null(); 3],
            denoise_set_layout,
            denoise_layout,
            denoise_pool,
            denoise_sets,
            temporal_pipeline: vk::Pipeline::null(),
            filter_pipeline: vk::Pipeline::null(),
            finish_pipeline: vk::Pipeline::null(),
            compiling: Some(compiling),
            sampler,
            records: Default::default(),
            instances: Default::default(),
            corners: None,
            made: None,
            scratch: None,
            blas: Default::default(),
            tlas: None,
            sky: None,
            targets: None,
            fresh: Vec::new(),
            garbage: Vec::new(),
            frame: 0,
            last: false,
            went_on: false,
            shown: false,
            between: false,
            jitter_before: [0.0; 2],
            stand_in,
            openness,
            timer: Timer::new(gpu),
        })
    }

    /// Whether the pipelines are compiled (and the tracer can [`record`](Self::record)), taking
    /// them from their thread when they are.
    pub fn ready(&mut self) -> Result<bool> {
        if self.compiling.as_ref().is_some_and(|c| c.is_finished()) {
            self.finish_compiling()?;
        }
        Ok(self.compiling.is_none())
    }

    fn finish_compiling(&mut self) -> Result<()> {
        let Some(compiling) = self.compiling.take() else { return Ok(()) };
        let made = compiling.join().map_err(|_| "path tracing: compiling stopped".to_string())??;
        [self.scene_pipeline, self.sky_pipeline, self.temporal_pipeline, self.filter_pipeline, self.finish_pipeline] =
            [made[0], made[1], made[6], made[7], made[8]];
        self.trace_pipelines = [made[2], made[3], made[4], made[5]];
        if let [.., direct, see_through, bounce] = made[..] && made.len() > 9 {
            self.trace_pipelines_b = [direct, see_through, bounce];
        }
        Ok(())
    }

    /// The pictures of the light, diffuse and specular, and of the light of what is seen through,
    /// the raster pass reads (in the general layout), once a frame has been traced.
    pub fn light_views(&self) -> Option<LightViews> {
        let targets = self.targets.as_ref().filter(|_| self.shown)?;
        let [diffuse, specular] = targets.shown().map(|i| i.view);
        Some(LightViews { diffuse, specular, see_through: targets.see_through.view })
    }

    /// The pictures of the light for one drawn by the last light traced and not traced itself:
    /// those of [`Tracer::light_views`], denoised where they are not (see [`Options::between`]).
    pub fn between_views(&self) -> Option<LightViews> {
        let views = self.light_views()?;
        let targets = self.targets.as_ref().filter(|_| self.between)?;
        let [diffuse, specular] = targets.between.each_ref().map(|i| i.view);
        Some(LightViews { diffuse, specular, ..views })
    }

    /// The size of the pictures of the light, if any have been made.
    pub fn extent(&self) -> Option<vk::Extent2D> {
        self.targets.as_ref().map(|t| t.asked)
    }

    /// What DLSS Ray Reconstruction denoises the frame's light by (written where
    /// [`Options::guides`]), in `GENERAL`, ready to be read by compute shaders: albedo,
    /// specular albedo, normal and roughness.
    pub fn guides(&self) -> Option<[crate::upscale::Guide; 3]> {
        let t = self.targets.as_ref()?;
        Some(t.guides.each_ref().map(crate::upscale::Guide::of))
    }

    /// Which of the two denoised pictures is this frame's.
    /// What the tracer holds in the graphics card's memory, in the log (with [`Timer`]).
    fn say_held(&self) {
        let mb = |size: u64| size as f64 / f64::from(1 << 20);
        let of = |b: &Option<Buffer>| mb(b.as_ref().map_or(0, |b| b.size));
        let pictures = self.targets.as_ref().map_or(0, |t| t.images().map(|i| i.memory.size()).sum());
        let structures = self.blas.iter().chain([&self.tlas]).flatten().map(|a| a.buffer.size).sum();
        eprintln!(
            "[trace] held (MB): pictures {:.1}, what pixels show {:.1}, corners {:.1}, their vertex work {:.1}, structures {:.1}, scratch {:.1}",
            mb(pictures),
            mb(self.targets.as_ref().map_or(0, |t| t.met.size + t.left.size)),
            of(&self.corners),
            of(&self.made),
            mb(structures),
            of(&self.scratch),
        );
    }

    fn this(&self) -> usize {
        (self.frame & 1) as usize
    }

    /// Forgets the light of frames before (a cut: a new scene, the camera somewhere else).
    pub fn forget(&mut self) {
        (self.last, self.went_on) = (false, false);
    }

    /// For a frame not traced (no 3D scene, or the pipelines still compiling) while DLSS Ray
    /// Reconstruction denoises: records into `cmd` guides that change nothing (albedo white, no
    /// specular, a normal facing the camera) for a render target of `extent`, so that it goes on
    /// rather than DLSS being readied again for each such frame.
    pub fn neutral_guides(&mut self, gpu: &Gpu, alloc: &mut Allocator, cmd: vk::CommandBuffer, extent: vk::Extent2D) -> Result<()> {
        // (Not denoised here then: a path for every pixel.)
        self.make_targets(gpu, alloc, extent, extent.height, true, 1)?;
        let d = &gpu.device;
        let color = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        // As in `record`: what the frames before did with them done first, new ones to `GENERAL`.
        let before = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE);
        let fresh: Vec<vk::ImageMemoryBarrier2> = self
            .fresh
            .drain(..)
            .map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                    .subresource_range(color)
            })
            .collect();
        let Some(targets) = &self.targets else { return Ok(()) };
        let values = [[1.0, 1.0, 1.0, 1.0], [0.0; 4], [0.0, 0.0, 1.0, 1.0]];
        let after = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[before]).image_memory_barriers(&fresh));
            for (image, value) in targets.guides.iter().zip(values) {
                let clear = vk::ClearColorValue { float32: value };
                d.cmd_clear_color_image(cmd, image.image, vk::ImageLayout::GENERAL, &clear, &[color]);
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[after]));
        }
        Ok(())
    }

    fn throw(&mut self, g: Garbage) {
        self.garbage.push((self.frame, g));
    }

    fn collect(&mut self, gpu: &Gpu, alloc: &mut Allocator, all: bool) {
        let frame = self.frame;
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.garbage).into_iter().partition(|(at, _)| all || at + FRAMES_IN_FLIGHT as u64 + 1 <= frame);
        self.garbage = kept;
        for (_, g) in gone {
            match g {
                Garbage::Buffer(b) => b.destroy(gpu),
                Garbage::Accel(a) => a.destroy(gpu),
                Garbage::Image(i) => gpu.destroy_image(alloc, &i),
            }
        }
    }

    fn image(&mut self, gpu: &Gpu, alloc: &mut Allocator, extent: vk::Extent2D) -> Result<Image> {
        let image = gpu.create_image(
            alloc,
            vk::Format::R16G16B16A16_SFLOAT,
            extent,
            1,
            // (Cleared too: see `neutral_guides`.)
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
        )?;
        self.fresh.push(image.image);
        Ok(image)
    }

    /// The pictures for a render target of `asked`, its first `rows` rows at least, those of DLSS Ray Reconstruction too where
    /// it `reconstructs`.
    fn make_targets(&mut self, gpu: &Gpu, alloc: &mut Allocator, asked: vk::Extent2D, rows: u32, reconstructs: bool, rate: u32) -> Result<()> {
        let extent = vk::Extent2D { height: rows.clamp(1, asked.height.max(1)), ..asked };
        if self.targets.as_ref().is_some_and(|t| t.asked == asked && t.extent.height >= extent.height && t.reconstructs == reconstructs && t.rate == rate) {
            return Ok(());
        }
        if let Some(old) = self.targets.take() {
            let Targets { direct, around, specular, see_through, met, left, guide, motion, light, lights, moments, filter, shown, guides, between, .. } = old;
            let all = [direct, around, specular, see_through, motion].into_iter().chain(guide).chain(light.into_iter().flatten()).chain(lights);
            for image in all.chain(moments).chain(filter).chain(shown.into_iter().flatten()).chain(guides).chain(between) {
                self.throw(Garbage::Image(image));
            }
            self.throw(Garbage::Buffer(met));
            self.throw(Garbage::Buffer(left));
        }
        (self.last, self.shown, self.between) = (false, false, false);
        let met = Buffer::new(gpu, u64::from(extent.width.max(1)) * u64::from(extent.height.max(1)) * 16, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let pixels = u64::from(extent.width.max(1)) * u64::from(extent.height.max(1));
        let left = Buffer::new(
            gpu,
            16 + pixels * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let part = |rate: u32| vk::Extent2D { width: extent.width.div_ceil(rate).max(1), height: extent.height.div_ceil(rate).max(1) };
        let see_through = self.image(gpu, alloc, vk::Extent2D { width: part(SEE_THROUGH_RATE).width * 2, ..part(SEE_THROUGH_RATE) })?;
        let small = if reconstructs { extent } else { vk::Extent2D { width: 1, height: 1 } };
        let guides = [self.image(gpu, alloc, small)?, self.image(gpu, alloc, small)?, self.image(gpu, alloc, small)?];
        let between = [self.image(gpu, alloc, small)?, self.image(gpu, alloc, small)?];
        let (around, specular) = (self.image(gpu, alloc, part(rate))?, self.image(gpu, alloc, part(rate))?);
        let mut make = |t: &mut Self| t.image(gpu, alloc, extent);
        let targets = Targets {
            asked,
            extent,
            reconstructs,
            direct: make(self)?,
            around,
            specular,
            rate,
            see_through,
            met,
            left,
            guide: [make(self)?, make(self)?],
            motion: make(self)?,
            light: [[make(self)?, make(self)?], [make(self)?, make(self)?]],
            lights: [make(self)?, make(self)?],
            moments: [make(self)?, make(self)?],
            filter: [make(self)?, make(self)?],
            shown: if reconstructs { Some([make(self)?, make(self)?]) } else { None },
            guides,
            between,
        };
        self.targets = Some(targets);
        Ok(())
    }

    /// `buffer` with room for `size` bytes (a new one, a quarter larger than asked, where it has not).
    fn room(&mut self, gpu: &Gpu, which: fn(&mut Self) -> &mut Option<Buffer>, size: u64, usage: vk::BufferUsageFlags) -> Result<()> {
        if which(self).as_ref().is_some_and(|b| b.size >= size) {
            return Ok(());
        }
        let made = Buffer::new(gpu, (size * 5 / 4).next_multiple_of(1 << 20), usage)?;
        if let Some(old) = which(self).replace(made) {
            self.throw(Garbage::Buffer(old));
        }
        Ok(())
    }

    /// Records the frame's tracing into `cmd` (frame in flight `f`), before its raster pass: the
    /// light in the pictures [`Tracer::light_views`] gives, for a render target of `extent`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        gpu: &Gpu,
        alloc: &mut Allocator,
        cmd: vk::CommandBuffer,
        f: usize,
        scene: &Scene,
        extent: vk::Extent2D,
        options: Options,
    ) -> Result<()> {
        let Some(rt) = gpu.ray_tracing.as_ref() else {
            return Err("path tracing: no ray tracing".into());
        };
        self.frame += 1;
        self.collect(gpu, alloc, false);
        let d = &gpu.device;
        // (DLSS is given pictures of the render target's own size.)
        let rows = if options.guides { extent.height } else { rows_seen(scene.view, extent.height) };
        self.make_targets(gpu, alloc, extent, rows, options.guides, options.rate.max(1))?;
        let extent = self.targets.as_ref().map_or(extent, |t| t.extent);
        if self.sky.is_none() {
            let sky = self.image(gpu, alloc, vk::Extent2D { width: SKY_SIZE, height: SKY_SIZE })?;
            self.sky = Some(sky);
        }

        // The records, and the instances of the three parts' structures.
        let records: &[u8] = unsafe { std::slice::from_raw_parts(scene.records.as_ptr().cast(), std::mem::size_of_val(&scene.records[..])) };
        let records_size = (records.len() as u64).max(256);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        match &mut self.records[f] {
            Some(b) => {
                gpu.ensure_host_buffer(b, records_size, usage)?;
            }
            slot => *slot = Some(gpu.create_host_buffer(records_size.next_power_of_two().max(1 << 16), usage)?),
        }
        self.records[f].as_mut().ok_or("no records buffer")?.write(0, records);
        if self.instances[f].is_none() {
            let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            self.instances[f] = Some(Buffer::new(gpu, (PARTS * std::mem::size_of::<vk::AccelerationStructureInstanceKHR>()) as u64, usage)?);
        }
        let corners: u32 = scene.records.iter().map(|r| r.corners).sum();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        self.room(gpu, |t| &mut t.corners, u64::from(corners.max(3)) * 12, usage)?;
        let corners_address = self.corners.as_ref().map_or(0, |b| b.address);
        let made: u64 = scene.records.iter().map(|r| u64::from(r.corners) * u64::from(r.made_words)).sum();
        self.room(gpu, |t| &mut t.made, made.max(1) * 4, vk::BufferUsageFlags::STORAGE_BUFFER)?;

        // The parts' geometries: one a draw, its own triangles.
        let mut geometries: [Vec<vk::AccelerationStructureGeometryKHR>; PARTS] = Default::default();
        let mut ranges: [Vec<vk::AccelerationStructureBuildRangeInfoKHR>; PARTS] = Default::default();
        let mut counts: [Vec<u32>; PARTS] = Default::default();
        let mut first = 0usize;
        for part in 0..PARTS {
            let n = scene.parts[part] as usize;
            for r in &scene.records[first..first + n] {
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: corners_address + u64::from(r.first_corner) * 12 })
                    .vertex_stride(12)
                    .max_vertex(r.corners.max(1) - 1)
                    .index_type(vk::IndexType::NONE_KHR);
                let flags = if r.flags & (ALPHA_TESTED | SEEN_THROUGH) != 0 || part == GLOWS {
                    vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
                } else {
                    vk::GeometryFlagsKHR::OPAQUE
                };
                geometries[part].push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                        .flags(flags),
                );
                ranges[part].push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(r.corners / 3));
                counts[part].push(r.corners / 3);
            }
            first += n;
        }
        // (Development aid, `SB4_PT_CYCLE`: each frame in turn traced another way, see `Timer`.)
        let mut options = options;
        let mut pipelines = self.trace_pipelines;
        // (Made quickly: on a discrete GPU, structures made to be fast to trace took longer to make
        // than they saved in tracing. On a chip with the processor's memory, tracing is the slower
        // part, and for a scene of some tens of thousands of triangles they saved about twice what
        // they cost. Not with many more triangles, which take as much longer to make, and no pixel
        // more to trace.)
        let mut build_flags = if gpu.integrated && corners < FAST_TO_TRACE {
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        } else {
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
        };
        if let Some((b, slow, debug, paths)) = self.timer.as_mut().and_then(|t| t.choose(self.frame)) {
            options.debug = debug;
            options.paths = paths.unwrap_or(options.paths);
            if b && self.trace_pipelines_b[0] != vk::Pipeline::null() {
                pipelines[1..].copy_from_slice(&self.trace_pipelines_b);
            }
            if slow {
                build_flags = if build_flags == vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                } else {
                    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                };
            }
        }
        let mut scratch_at = [0u64; PARTS + 1];
        let mut scratch_size = 0u64;
        let align = rt.scratch_align;
        for part in 0..PARTS {
            if geometries[part].is_empty() {
                continue;
            }
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(build_flags)
                .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                .geometries(&geometries[part]);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe { rt.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts[part], &mut sizes) };
            if self.blas[part].as_ref().is_none_or(|a| a.buffer.size < sizes.acceleration_structure_size) {
                let made = Accel::new(gpu, (sizes.acceleration_structure_size * 5 / 4).next_multiple_of(256), vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)?;
                if let Some(old) = self.blas[part].replace(made) {
                    self.throw(Garbage::Accel(old));
                }
            }
            scratch_at[part] = scratch_size;
            scratch_size = (scratch_size + sizes.build_scratch_size).next_multiple_of(align);
        }
        // The instances: each part's structure once, where it is (eye space).
        let identity = vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] };
        let mut instances = Vec::new();
        let mut first_record = 0u32;
        for part in 0..PARTS {
            if !geometries[part].is_empty() {
                let (mask, flags) = match part {
                    ONE_SIDED => (1, vk::GeometryInstanceFlagsKHR::empty()),
                    TWO_SIDED => (1, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE),
                    SKY => (4, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE),
                    SEE_THROUGH => (8, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE),
                    CUT_OFF => (32, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE),
                    _ => (16, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE),
                };
                instances.push(vk::AccelerationStructureInstanceKHR {
                    transform: identity,
                    instance_custom_index_and_mask: vk::Packed24_8::new(first_record, mask),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, flags.as_raw() as u8),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                        device_handle: self.blas[part].as_ref().map_or(0, |a| a.address),
                    },
                });
            }
            first_record += scene.parts[part];
        }
        let instance_bytes: &[u8] = unsafe { std::slice::from_raw_parts(instances.as_ptr().cast(), std::mem::size_of_val(&instances[..])) };
        let instance_buffer = self.instances[f].as_ref().ok_or("no instance buffer")?;
        let instance_address = instance_buffer.address;
        if !instance_bytes.is_empty() {
            // (Before the barrier below, which has the builds wait for it.)
            unsafe { d.cmd_update_buffer(cmd, instance_buffer.buffer, 0, instance_bytes) };
        }
        let tlas_geometry = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: instance_address }),
            })];
        let tlas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geometry);
        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { rt.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &tlas_info, &[PARTS as u32], &mut tlas_sizes) };
        if self.tlas.as_ref().is_none_or(|a| a.buffer.size < tlas_sizes.acceleration_structure_size) {
            let made = Accel::new(gpu, tlas_sizes.acceleration_structure_size.next_multiple_of(256), vk::AccelerationStructureTypeKHR::TOP_LEVEL)?;
            if let Some(old) = self.tlas.replace(made) {
                self.throw(Garbage::Accel(old));
            }
        }
        scratch_at[PARTS] = scratch_size;
        scratch_size += tlas_sizes.build_scratch_size;
        self.room(gpu, |t| &mut t.scratch, scratch_size + align, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let scratch_address = self.scratch.as_ref().map_or(0, |b| b.address.next_multiple_of(align));

        // The descriptors.
        let targets = self.targets.as_ref().ok_or("no targets")?;
        let sky = self.sky.as_ref().ok_or("no sky")?;
        let set = self.sets[f];
        let buffer = |b: vk::Buffer| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: vk::WHOLE_SIZE }];
        let consts_info = buffer(scene.consts);
        let records_info = buffer(self.records[f].as_ref().map_or(vk::Buffer::null(), |b| b.buffer));
        let corners_info = buffer(self.corners.as_ref().map_or(vk::Buffer::null(), |b| b.buffer));
        let made_info = buffer(self.made.as_ref().map_or(vk::Buffer::null(), |b| b.buffer));
        // (A buffer there is none of, the frame's own among them before a frame has any, is
        // never read: a stand-in fills its place.)
        let stand_in = self.stand_in.buffer;
        let geometry_info = |index: bool| -> Vec<vk::DescriptorBufferInfo> {
            scene
                .geometry
                .iter()
                .map(|&(v, i)| if index { i } else { v })
                .chain([if index { scene.frame_geometry.1 } else { scene.frame_geometry.0 }])
                .map(|b| {
                    let b = if b == vk::Buffer::null() { stand_in } else { b };
                    vk::DescriptorBufferInfo { buffer: b, offset: 0, range: vk::WHOLE_SIZE }
                })
                .collect()
        };
        let vertex_info = geometry_info(false);
        let index_info = geometry_info(true);
        let textures: Vec<vk::DescriptorImageInfo> = scene
            .views
            .iter()
            .take(TRACED_TEXTURES as usize)
            .map(|&v| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL })
            .collect();
        let samplers: Vec<vk::DescriptorImageInfo> = scene
            .samplers
            .iter()
            .take(TRACED_SAMPLERS as usize)
            .map(|&s| vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED })
            .collect();
        let storage = |i: &Image| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: i.view, image_layout: vk::ImageLayout::GENERAL }];
        let direct_info = storage(&targets.direct);
        let around_info = storage(&targets.around);
        let met_info = buffer(targets.met.buffer);
        let openness_info = buffer(self.openness.buffer);
        let left_info = buffer(targets.left.buffer);
        let specular_info = storage(&targets.specular);
        let see_through_info = storage(&targets.see_through);
        let guide_info = storage(&targets.guide[self.this()]);
        let motion_info = storage(&targets.motion);
        let [albedo_info, specular_albedo_info, normal_roughness_info] = targets.guides.each_ref().map(storage);
        let sky_info = storage(sky);
        let sky_sampler = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let tlas_handles = [self.tlas.as_ref().map_or(vk::AccelerationStructureKHR::null(), |a| a.handle)];
        let mut tlas_write = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlas_handles);
        use vk::DescriptorType as T;
        let write = |n: u32, ty: T| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(n).descriptor_type(ty);
        let mut writes = vec![
            write(0, T::STORAGE_BUFFER).buffer_info(&consts_info),
            write(1, T::STORAGE_BUFFER).buffer_info(&records_info),
            write(3, T::STORAGE_BUFFER).buffer_info(&vertex_info),
            write(4, T::STORAGE_BUFFER).buffer_info(&index_info),
            write(7, T::STORAGE_BUFFER).buffer_info(&corners_info),
            write(8, T::STORAGE_IMAGE).image_info(&direct_info),
            write(9, T::STORAGE_IMAGE).image_info(&specular_info),
            write(10, T::STORAGE_IMAGE).image_info(&guide_info),
            write(11, T::STORAGE_IMAGE).image_info(&sky_info),
            write(12, T::SAMPLED_IMAGE).image_info(&sky_info),
            write(13, T::SAMPLER).image_info(&sky_sampler),
            write(14, T::STORAGE_IMAGE).image_info(&motion_info),
            write(15, T::STORAGE_IMAGE).image_info(&albedo_info),
            write(16, T::STORAGE_IMAGE).image_info(&specular_albedo_info),
            write(17, T::STORAGE_IMAGE).image_info(&normal_roughness_info),
            write(18, T::STORAGE_IMAGE).image_info(&see_through_info),
            write(19, T::STORAGE_BUFFER).buffer_info(&made_info),
            write(20, T::STORAGE_IMAGE).image_info(&around_info),
            write(21, T::STORAGE_BUFFER).buffer_info(&met_info),
            write(22, T::STORAGE_BUFFER).buffer_info(&openness_info),
            write(23, T::STORAGE_BUFFER).buffer_info(&left_info),
        ];
        let mut tlas_desc = write(2, T::ACCELERATION_STRUCTURE_KHR).push_next(&mut tlas_write);
        tlas_desc.descriptor_count = 1;
        writes.push(tlas_desc);
        if !textures.is_empty() {
            writes.push(write(5, T::SAMPLED_IMAGE).image_info(&textures));
        }
        if !samplers.is_empty() {
            writes.push(write(6, T::SAMPLER).image_info(&samplers));
        }
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        // What the frames before did with the buffers and pictures is done before they are
        // written again; new pictures go to the general layout, where they stay.
        let everything = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        let fresh: Vec<vk::ImageMemoryBarrier2> = self
            .fresh
            .drain(..)
            .map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))
            })
            .collect();
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[everything]).image_memory_barriers(&fresh));
        }

        let pixel_angle = 2.0 / (scene.view[3].abs().max(1.0) * scene.projection[2].abs().max(1e-6));
        let mut flags = options.debug & 15 | (options.debug >> 4 & 0xFFFF) << 8;
        if options.flip {
            flags |= 16;
        }
        if options.guides {
            flags |= 32;
        }
        // (What is not in the scene is not looked for: a ray for each costs, even into nothing.)
        if scene.parts[SEE_THROUGH] > 0 {
            flags |= 64;
        }
        if scene.parts[GLOWS] > 0 {
            flags |= 128;
        }
        let first = scene.parts[..SEE_THROUGH].iter().sum::<u32>() as usize;
        if scene.records.iter().skip(first).take(scene.parts[SEE_THROUGH] as usize).any(|r| r.flags & REFLECTS_ONLY != 0) {
            flags |= 1 << 25;
        }
        // (Another scene, or the first: how open the one before was says nothing of it.)
        if !self.went_on || !scene.continued {
            flags |= 1 << 24;
        }
        self.went_on = true;
        let constants = Constants {
            view: scene.view,
            projection: scene.projection,
            jitter: scene.jitter,
            width: extent.width,
            height: extent.height,
            frame: self.frame as u32,
            bounces: options.bounces,
            paths: options.paths.clamp(1, 4),
            flags,
            records: scene.records.len() as u32,
            corners,
            light_gain: options.light_gain,
            sky_gain: options.sky_gain,
            pixel_angle,
            light_record: scene.light_record,
            jitter_before: self.jitter_before,
            glow_record: scene.parts[..GLOWS].iter().sum(),
            rate: options.rate,
            phase: if options.rate > 1 { PHASES[(self.frame % 4) as usize] } else { 0 },
        };
        self.jitter_before = scene.jitter;
        let push = |layout: vk::PipelineLayout, bytes: &[u8]| unsafe { d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes) };
        let constant_bytes: &[u8] = unsafe { std::slice::from_raw_parts((&constants as *const Constants).cast(), std::mem::size_of::<Constants>()) };
        // (The corners' vertex work too, which the sky and the trace read.)
        let compute_to_build = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
        let build_to_build = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
        let build_to_compute = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ);
        let compute_to_compute = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        let memory_barrier = |b: vk::MemoryBarrier2| unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[b])) };

        let mut timer = self.timer.take();
        let mut mark = |n: usize| {
            if let Some(t) = timer.as_mut() {
                if n == 0 {
                    t.begin(d, cmd, f);
                }
                t.mark(d, cmd, f, n);
            }
        };
        mark(0);
        unsafe {
            // The scene's corners.
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            push(self.layout, constant_bytes);
            if corners > 0 {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.scene_pipeline);
                let groups = corners.div_ceil(64);
                let across = groups.min(32768);
                d.cmd_dispatch(cmd, across, groups.div_ceil(across), 1);
            }
            memory_barrier(compute_to_build);
            mark(1);

            // The structures: the parts', then the scene's of them.
            let mut infos = Vec::new();
            let mut part_ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = Vec::new();
            for part in 0..PARTS {
                if geometries[part].is_empty() {
                    continue;
                }
                let Some(blas) = self.blas[part].as_ref() else { continue };
                infos.push(
                    vk::AccelerationStructureBuildGeometryInfoKHR::default()
                        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                        .flags(build_flags)
                        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                        .dst_acceleration_structure(blas.handle)
                        .geometries(&geometries[part])
                        .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address + scratch_at[part] }),
                );
                part_ranges.push(&ranges[part]);
            }
            if !infos.is_empty() {
                rt.accel.cmd_build_acceleration_structures(cmd, &infos, &part_ranges);
            }
            memory_barrier(build_to_build);
            mark(2);
            let tlas = self.tlas.as_ref().ok_or("no top-level structure")?;
            let tlas_info = tlas_info
                .dst_acceleration_structure(tlas.handle)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_address + scratch_at[PARTS] });
            let tlas_range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instances.len() as u32)];
            rt.accel.cmd_build_acceleration_structures(cmd, &[tlas_info], &[&tlas_range]);
            memory_barrier(build_to_compute);
            mark(3);

            // The sky, then each pixel's light.
            // (And what `cs_direct` leaves to the pass with the texture stages, read for the frame
            // before by now: no groups, one down, one deep, and no pixels, till it says.)
            let left = self.targets.as_ref().map_or(vk::Buffer::null(), |t| t.left.buffer);
            memory_barrier(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE),
            );
            let none: [u8; 16] = [0u32, 1, 1, 0].map(u32::to_ne_bytes).concat().try_into().unwrap_or_default();
            d.cmd_update_buffer(cmd, left, 0, &none);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.sky_pipeline);
            d.cmd_dispatch(cmd, SKY_SIZE / 8, SKY_SIZE / 8, 1);
            memory_barrier(
                compute_to_compute
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE),
            );
            mark(4);
            let [direct, stages, see_through, bounce] = pipelines;
            let pass = |pipeline: vk::Pipeline, rate: u32| {
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_dispatch(cmd, extent.width.div_ceil(8 * rate), extent.height.div_ceil(8 * rate), 1);
            };
            pass(direct, 1);
            memory_barrier(compute_to_compute.dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::DRAW_INDIRECT).dst_access_mask(
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ,
            ));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, stages);
            d.cmd_dispatch_indirect(cmd, left, 0);
            memory_barrier(compute_to_compute);
            mark(5);
            pass(see_through, SEE_THROUGH_RATE);
            memory_barrier(compute_to_compute);
            mark(6);
            pass(bounce, options.rate);
            memory_barrier(compute_to_compute);
            mark(7);
        }

        // Denoised over time and space (or shown as traced).
        let denoised = self.denoise(gpu, cmd, f, scene, &constants, options);
        if let Some(t) = timer.as_mut() {
            t.mark(d, cmd, f, TIMER_MARKS - 1);
            if std::mem::take(&mut t.said) {
                self.say_held();
            }
        }
        self.timer = timer;
        denoised?;
        self.shown = true;
        // (Read by the raster pass, and by DLSS Ray Reconstruction's compute shaders after it.)
        let done = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ);
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[done])) };
        // (As traced, for DLSS Ray Reconstruction, no history is kept, unless it is denoised for
        // the pictures between too.)
        self.between = options.between && !options.denoise;
        self.last = options.denoise || self.between;
        Ok(())
    }

    /// The denoiser (denoise.wgsl): this frame's light joined with the last frames' where the
    /// surface was seen then too, an edge-aware filter of growing steps over that, and the light
    /// put together for the raster pass. (As traced, where it is not to be denoised, only the
    /// last: and denoised besides for the pictures between, see [`Options::between`].)
    fn denoise(&mut self, gpu: &Gpu, cmd: vk::CommandBuffer, f: usize, scene: &Scene, trace: &Constants, options: Options) -> Result<()> {
        let d = &gpu.device;
        let this = self.this();
        let last = 1 - this;
        let t = self.targets.as_ref().ok_or("no targets")?;
        let guide = &t.guide[this];
        // What each pass reads and writes (see denoise.wgsl), a set each: the temporal pass, the
        // filter's steps, back and forth between the filter's pictures, and the last.
        let mut passes: Vec<(Vec<&Image>, Vec<&Image>)> = vec![(
            vec![&t.direct, &t.around, &t.specular, guide, &t.guide[last], &t.light[last][0], &t.light[last][1], &t.lights[last], &t.motion, &t.moments[last]],
            vec![&t.filter[0], &t.filter[1], &t.lights[this], &t.moments[this]],
        )];
        let filter = [&t.filter, &t.light[last]];
        for step in 0..FILTER_STEPS {
            let (from, to) = (filter[step % 2], filter[1 - step % 2]);
            passes.push((vec![&from[0], &from[1], guide, &t.moments[this]], vec![&to[0], &to[1], &t.light[this][0], &t.light[this][1]]));
        }
        let smoothed = filter[FILTER_STEPS % 2];
        let denoised = [&t.lights[this], &smoothed[0], &smoothed[1]];
        let [lights, around, specular] = if options.denoise { denoised } else { [&t.direct, &t.around, &t.specular] };
        passes.push((vec![lights, around, specular, guide], t.shown().to_vec()));
        // (And denoised, for the pictures between, where it is shown as traced: see
        // `Options::between`.)
        let between = options.between && !options.denoise;
        passes.push((vec![denoised[0], denoised[1], denoised[2], guide], vec![&t.between[0], &t.between[1]]));
        // (Every binding holds a picture: one a pass has no use for, any that it reads already, or
        // that no pass writes to.)
        let infos: Vec<Vec<vk::DescriptorImageInfo>> = passes
            .iter()
            .map(|(read, written)| {
                let info = |i: &Image| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: i.view, image_layout: vk::ImageLayout::GENERAL };
                let filled = |images: &[&Image], n: usize, rest: &Image| (0..n).map(|i| info(images.get(i).copied().unwrap_or(rest))).collect::<Vec<_>>();
                let mut all = filled(read, DENOISE_READ, guide);
                all.extend(filled(written, DENOISE_IMAGES - DENOISE_READ, &t.light[this][0]));
                all
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .zip(&self.denoise_sets[f])
            .flat_map(|(infos, &set)| {
                [(0, DENOISE_READ, vk::DescriptorType::SAMPLED_IMAGE), (DENOISE_READ, DENOISE_IMAGES, vk::DescriptorType::STORAGE_IMAGE)].map(|(from, to, ty)| {
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(from as u32).descriptor_type(ty).image_info(&infos[from..to])
                })
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let mut flags = 0;
        if !self.last || !scene.continued {
            // Nothing of the frames before.
            flags |= 1;
        }
        if !options.denoise {
            flags |= 2;
        }
        let base = DenoiseConstants {
            width: trace.width,
            height: trace.height,
            step: 0,
            flags,
            rate: trace.rate,
            phase: trace.phase,
            spare: [0; 2],
            ray: pixel_ray(scene.view, scene.projection, scene.jitter),
        };
        let groups = (trace.width.div_ceil(8), trace.height.div_ceil(8));
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        let run = |pipeline: vk::Pipeline, set: usize, constants: DenoiseConstants| unsafe {
            let bytes: &[u8] = std::slice::from_raw_parts((&constants as *const DenoiseConstants).cast(), std::mem::size_of::<DenoiseConstants>());
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.denoise_layout, 0, &[self.denoise_sets[f][set]], &[]);
            d.cmd_push_constants(cmd, self.denoise_layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(cmd, groups.0, groups.1, 1);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[barrier]));
        };
        if options.denoise || between {
            run(self.temporal_pipeline, 0, base);
            for step in 0..FILTER_STEPS {
                run(self.filter_pipeline, 1 + step, DenoiseConstants { step: step as u32, ..base });
            }
        }
        run(self.finish_pipeline, 1 + FILTER_STEPS, base);
        if between {
            run(self.finish_pipeline, 2 + FILTER_STEPS, DenoiseConstants { flags: flags & !2, ..base });
        }
        Ok(())
    }

    pub fn destroy(&mut self, gpu: &Gpu, alloc: &mut Allocator) {
        let d = &gpu.device;
        // (Pipelines still being compiled are waited for, then thrown away with the others.)
        if let Err(e) = self.finish_compiling() {
            eprintln!("[render] {e}");
        }
        unsafe {
            for p in [self.scene_pipeline, self.sky_pipeline, self.temporal_pipeline, self.filter_pipeline, self.finish_pipeline].into_iter().chain(self.trace_pipelines).chain(self.trace_pipelines_b) {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_pipeline_layout(self.denoise_layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_pool(self.denoise_pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_descriptor_set_layout(self.denoise_set_layout, None);
            d.destroy_sampler(self.sampler, None);
            if let Some(t) = self.timer.take() {
                d.destroy_query_pool(t.pool, None);
            }
        }
        for mut b in self.records.iter_mut().filter_map(Option::take) {
            gpu.destroy_host_buffer(&mut b);
        }
        for b in self.instances.iter_mut().filter_map(Option::take).chain(self.corners.take()).chain(self.made.take()).chain(self.scratch.take()) {
            b.destroy(gpu);
        }
        self.stand_in.destroy(gpu);
        self.openness.destroy(gpu);
        for a in self.blas.iter_mut().filter_map(Option::take).chain(self.tlas.take()) {
            a.destroy(gpu);
        }
        if let Some(sky) = self.sky.take() {
            gpu.destroy_image(alloc, &sky);
        }
        if let Some(t) = self.targets.take() {
            for image in t.images() {
                gpu.destroy_image(alloc, image);
            }
            t.met.destroy(gpu);
            t.left.destroy(gpu);
        }
        self.collect(gpu, alloc, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The denoiser puts a pixel where the tracer's ray through it goes (`camera_ray` in
    /// pathtrace.wgsl, worked out here the same way), for a viewport taken down as Vulkan's and
    /// one moved and shifted.
    #[test]
    fn the_denoiser_finds_a_pixels_place_where_the_ray_through_it_goes() {
        let projection = [1.1, 0.02, 2.4, -0.01];
        for (view, jitter) in [([0.0, 898.0, 2283.0, -898.0], [0.0, 0.0]), ([12.0, 40.0, 1280.0, 720.0], [0.0004, -0.0007])] {
            let ray = pixel_ray(view, projection, jitter);
            for (x, y) in [(0u32, 0u32), (640, 360), (1279, 700)] {
                let ndc = [(x as f32 + 0.5 - view[0]) / view[2] * 2.0 - 1.0 - jitter[0], (y as f32 + 0.5 - view[1]) / view[3] * 2.0 - 1.0 - jitter[1]];
                let there = [(ndc[0] + projection[1]) / projection[0], (-ndc[1] + projection[3]) / projection[2]];
                let found = [x as f32 * ray[0] + ray[1], y as f32 * ray[2] + ray[3]];
                assert!((there[0] - found[0]).abs() < 1e-4 && (there[1] - found[1]).abs() < 1e-4, "{there:?} {found:?}");
            }
        }
    }

    #[test]
    fn only_the_rows_the_viewport_shows_are_traced() {
        // The game's 456 lines of the 528 there are, at 1920x1254, drawn either way up.
        assert_eq!(rows_seen([0.0, 1083.0, 1920.0, -1083.0], 1254), 1088);
        assert_eq!(rows_seen([0.0, 0.0, 1920.0, 1083.0], 1254), 1088);
        assert_eq!(rows_seen([0.0, 0.0, 1920.0, 2000.0], 1254), 1254);
        assert_eq!(rows_seen([0.0; 4], 1254), 1254);
    }

    #[test]
    fn every_pixel_has_its_turn_at_the_light_from_around() {
        let mut turns = PHASES;
        turns.sort_unstable();
        assert_eq!(turns, [0, 1, 2, 3]);
        // No two pictures in a row trace pixels side by side: the one across from each other.
        for (a, b) in PHASES.iter().zip(PHASES.iter().skip(1)).step_by(2) {
            assert_eq!(a ^ b, 3);
        }
    }
}
