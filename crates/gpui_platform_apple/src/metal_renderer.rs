use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
use gpui::{
    AtlasTextureId, Bounds, ContentMask, DevicePixels, Glass, PaintSurface, PaintedPath,
    PaintedUpper, PrimitiveBatch, ScaledPixels, Scene, Size, quad_depth, quad_depth_scale, size,
};
#[cfg(target_os = "macos")]
use gpui::{OpeningFrame, PaintOpening};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use image::RgbaImage;
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSRange, NSString};
#[cfg(any(test, feature = "bench-support"))]
use objc2_metal::MTLCommandBufferStatus;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLCommandBuffer,
    MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction, MTLCreateSystemDefaultDevice,
    MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice, MTLDrawable, MTLGPUFamily,
    MTLLibrary, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLResourceOptions, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor,
    MTLTextureUsage, MTLViewport,
};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
#[cfg(target_os = "macos")]
use objc2_metal::{MTLCopyAllDevices, MTLScissorRect};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::{Condvar, Mutex};

#[cfg(feature = "bench-support")]
use std::collections::VecDeque;
use std::{
    cell::Cell,
    mem::{self, MaybeUninit},
    ops::Range,
    ptr::{self, NonNull},
    slice,
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

/// The longest the renderer waits for GPU completion before proceeding.
const GPU_WAIT: Duration = Duration::from_millis(50);

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer)
        }
    }
}

struct GlassPipelines {
    /// For a frame whose glass sets no term of patch 0014; built for the first such frame.
    draw: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    /// For a frame in which some glass sets one (`glass_optics_fragment`), built likewise,
    /// so a frame compiles only the pipeline it draws with.
    draw_optics: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    downsample: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    upsample: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

/// Frames presented on their own, outside a Core Animation transaction. Each reaches the
/// layer from its command buffer's scheduled handler, on a Metal thread, and the screen once
/// the GPU finishes it, so one committed before a transactional present could land after it,
/// at the window's old size. A switch to transactional presents waits for them first
/// (`FramesFinished`); one that still comes due while the layer is transactional, or after a
/// transactional present (each starts an epoch), is dropped, under the lock.
#[derive(Default)]
struct AsyncPresents {
    state: Mutex<AsyncPresentState>,
    completion: Mutex<FrameCompletion>,
    finished: Condvar,
}

#[derive(Default)]
struct FrameCompletion {
    finished: u64,
    timeouts: u64,
}

#[derive(Default)]
struct AsyncPresentState {
    epoch: u64,
    transactional: bool,
    /// The epoch of a frame dropped while the layer was transactional, before a transactional
    /// present superseded it: it may have been the newest picture.
    dropped_newest: Option<u64>,
}

impl AsyncPresentState {
    /// A frame presented on its own in `epoch` comes due: whether to present it now.
    fn due(&mut self, epoch: u64) -> bool {
        if !self.transactional && self.epoch == epoch {
            return true;
        }
        if self.epoch == epoch {
            self.dropped_newest = Some(epoch);
        }
        log::debug!("dropped a frame presented too late");
        false
    }

    /// The layer stops presenting with the transaction: whether a frame dropped meanwhile
    /// was the newest picture, so the last scene must be presented again.
    fn end_transactional(&mut self) -> bool {
        self.transactional = false;
        self.dropped_newest.take() == Some(self.epoch)
    }
}

#[cfg(test)]
mod async_present_tests {
    use super::AsyncPresentState;

    #[test]
    fn a_dropped_frame_presents_again_unless_a_transactional_present_superseded_it() {
        let mut state = AsyncPresentState::default();
        assert!(state.due(0));
        state.transactional = true;
        assert!(!state.due(0), "due while transactional: dropped");
        assert!(
            state.end_transactional(),
            "nothing newer presented: present again"
        );
        state.transactional = true;
        assert!(!state.due(0));
        state.epoch += 1; // a transactional present
        assert!(!state.end_transactional(), "superseded");
        assert!(!state.due(0), "an older epoch: dropped");
        assert!(!state.end_transactional());
        assert!(state.due(1));
    }
}

/// Waits until the frames counted so far have finished on the GPU.
pub struct FramesFinished {
    presents: Arc<AsyncPresents>,
    counted: u64,
}

impl FramesFinished {
    /// Blocks for at most `GPU_WAIT`; call it without the window's lock.
    pub fn wait(self) -> bool {
        let deadline = Instant::now() + GPU_WAIT;
        let mut state = self.presents.completion.lock();
        while state.finished < self.counted {
            if self
                .presents
                .finished
                .wait_until(&mut state, deadline)
                .timed_out()
                && state.finished < self.counted
            {
                state.timeouts += 1;
                log::warn!(
                    "frames unfinished after {GPU_WAIT:?} ({} times)",
                    state.timeouts
                );
                return false;
            }
        }
        true
    }
}

/// The layer of a window's content above a system view, and what is cached for its size.
///
/// For one window with two layers of glass, only: see gpui's `window/upper_layer.rs`.
#[derive(Default)]
struct UpperTarget {
    layer: Option<Retained<CAMetalLayer>>,
    /// Swapped with the renderer's own while this target is drawn, so that two targets of
    /// two sizes don't remake them twice a frame.
    depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    memoryless_depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

pub struct MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    async_presents: Arc<AsyncPresents>,
    counted: u64,
    completes_before_present: bool,
    present_again: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    opaque_quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    memoryless_depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    glass_library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    glass_pipelines: Option<GlassPipelines>,
    glass_textures: Vec<Retained<ProtocolObject<dyn MTLTexture>>>,
    glass_textures_size: Size<DevicePixels>,
    glass_placeholder: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    default_framebuffer_only: bool,
    glass_drawable_readable: bool,
    upper: UpperTarget,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        // Allow texture reading for visual tests and UI automation screenshots
        // (captures without ScreenCaptureKit). Only debug builds pay the
        // presentation cost, even when `test-support` is compiled in.
        #[cfg(all(feature = "test-support", debug_assertions))]
        layer.setFramebufferOnly(false);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(SHADERS_SOURCE_FILE),
                Some(&objc2_metal::MTLCompileOptions::new()),
            )
            .context("building Metal library")?;
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let opaque_quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            MTLPixelFormat::BGRA8Unorm,
            false,
        )?;

        let default_framebuffer_only = layer.as_ref().is_some_and(|layer| layer.framebufferOnly());

        let depth_write_state = build_depth_stencil_state(&device, true)?;
        let depth_test_state = build_depth_stencil_state(&device, false)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        #[expect(
            clippy::arc_with_non_send_sync,
            reason = "PlatformWindow::sprite_atlas requires Arc, not Send or Sync"
        )]
        let sprite_atlas = Arc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        Ok(Self {
            device,
            layer,
            presents_with_transaction: false,
            async_presents: Arc::default(),
            counted: 0,
            completes_before_present: false,
            present_again: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            path_tiles_pipeline_state,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            depth_write_state,
            depth_test_state,
            depth_texture: None,
            memoryless_depth_texture: None,
            glass_library: cfg!(target_os = "macos").then_some(library),
            glass_pipelines: None,
            glass_textures: Vec::new(),
            glass_textures_size: Size::default(),
            glass_placeholder: None,
            default_framebuffer_only,
            glass_drawable_readable: false,
            upper: UpperTarget::default(),
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, enabled: bool) {
        if enabled == self.presents_with_transaction {
            return;
        }
        if enabled {
            self.async_presents.state.lock().transactional = true;
        }
        self.presents_with_transaction = enabled;
        for layer in self.layer.iter().chain(&self.upper.layer) {
            layer.setPresentsWithTransaction(enabled);
        }
        if !enabled {
            self.present_again |= self.async_presents.state.lock().end_transactional();
        }
    }

    /// The next frame presents, whether or not something changed.
    pub fn ask_present_again(&mut self) {
        self.present_again = true;
    }

    /// A new, empty upper layer for the window to show, in place of the last one, whose
    /// drawables go with it. It has none of its own before a frame is drawn in it. `None`
    /// for a headless renderer.
    ///
    /// For one window with two layers of glass, only: see gpui's `window/upper_layer.rs`.
    pub fn renew_upper_layer(&mut self) -> Option<Retained<CAMetalLayer>> {
        let below = self.layer.as_ref()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &self.device, true, false);
        layer.setColorspace(below.colorspace().as_deref());
        // The window places it, with a frame drawn for the place.
        layer.setNeedsDisplayOnBoundsChange(false);
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(objc2_quartz_core::CAAutoresizingMask::LayerNotSizable);
        layer.setPresentsWithTransaction(self.presents_with_transaction);
        // They stay while it is hidden, so no more than two. A frame that finds neither
        // free within a second is skipped, not waited for.
        layer.setMaximumDrawableCount(2);
        layer.setAllowsNextDrawableTimeout(true);
        self.upper = UpperTarget {
            layer: Some(layer.clone()),
            ..UpperTarget::default()
        };
        Some(layer)
    }

    pub fn remove_upper_layer(&mut self) {
        self.upper = UpperTarget::default();
    }

    /// Draw with the upper target's own depth textures, over nothing.
    fn in_upper_target<R>(&mut self, draw: impl FnOnce(&mut Self) -> R) -> R {
        fn swap(renderer: &mut MetalRenderer) {
            let upper = &mut renderer.upper;
            mem::swap(&mut renderer.depth_texture, &mut upper.depth_texture);
            mem::swap(
                &mut renderer.memoryless_depth_texture,
                &mut upper.memoryless_depth_texture,
            );
        }
        swap(self);
        let opaque = mem::replace(&mut self.opaque, false);
        let result = draw(self);
        self.opaque = opaque;
        swap(self);
        result
    }

    /// The upper layer's next drawable, at the size of what `upper` draws.
    fn next_upper_drawable(
        upper: &PaintedUpper,
        layer: &CAMetalLayer,
    ) -> Option<Retained<ProtocolObject<dyn CAMetalDrawable>>> {
        let size = CGSize::new(
            upper.bounds.size.width.0.into(),
            upper.bounds.size.height.0.into(),
        );
        if layer.drawableSize() != size {
            layer.setDrawableSize(size);
        }
        layer.nextDrawable()
    }

    pub fn needs_present_again(&self) -> bool {
        self.present_again
    }

    pub fn take_present_again(&mut self) -> bool {
        std::mem::take(&mut self.present_again)
    }

    pub fn frames_finished(&self) -> FramesFinished {
        FramesFinished {
            presents: self.async_presents.clone(),
            counted: self.counted,
        }
    }

    fn count(&mut self, command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) {
        let presents = self.async_presents.clone();
        let finished = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            presents.completion.lock().finished += 1;
            presents.finished.notify_all();
        });
        // SAFETY: Metal copies the block. Its captured state is thread-safe, and the
        // block does not access the command buffer supplied by Metal.
        unsafe { command_buffer.addCompletedHandler(RcBlock::as_ptr(&finished)) };
        self.counted += 1;
    }

    pub fn set_completes_before_present(&mut self, completes: bool) {
        self.completes_before_present = completes;
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.draw_with_resize_extent(scene, None);
    }

    fn present(
        drawable: &ProtocolObject<dyn CAMetalDrawable>,
        upper: Option<&ProtocolObject<dyn CAMetalDrawable>>,
    ) {
        drawable.present();
        if let Some(upper) = upper {
            upper.present();
        }
    }

    pub fn draw_with_resize_extent(
        &mut self,
        scene: &Scene,
        resize_extent: Option<Size<DevicePixels>>,
    ) -> bool {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return false;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        self.configure_glass_drawable(scene, &layer);
        let Some(drawable) = layer.nextDrawable() else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return false;
        };
        // Both or neither: a missing one leaves what is on the screen as it is.
        let upper = match (scene.painted_upper(), self.upper.layer.clone()) {
            (Some(upper), Some(layer)) => {
                let Some(drawable) = Self::next_upper_drawable(upper, &layer) else {
                    log::error!("failed to retrieve the upper layer's next drawable");
                    return false;
                };
                Some((upper, drawable))
            }
            _ => None,
        };
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        if let Some(expected) = resize_extent {
            let layer_size = layer.drawableSize();
            if viewport_size != expected
                || layer_size.width != f64::from(expected.width.0)
                || layer_size.height != f64::from(expected.height.0)
            {
                log::debug!(
                    "resize extent mismatch: viewport {expected:?}, layer {layer_size:?}, drawable {viewport_size:?}"
                );
            }
        }

        let upper_target = upper
            .as_ref()
            .map(|(upper, drawable)| (*upper, drawable.texture()));
        let command_buffer = match self.render_frame_and_upper(
            scene,
            &texture,
            viewport_size,
            upper_target
                .as_ref()
                .map(|(upper, texture)| (*upper, &**texture)),
        ) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return false;
            }
        };
        let upper = upper.map(|(_, drawable)| drawable);

        self.present_again = false;
        if self.presents_with_transaction {
            if self.completes_before_present {
                self.count(&command_buffer);
            }
            command_buffer.commit();
            // Completion already implies scheduling. After a completion timeout, or
            // on an explicit native draw, preserve the original scheduling wait.
            if !self.completes_before_present || !self.frames_finished().wait() {
                command_buffer.waitUntilScheduled();
            }
            Self::present(&drawable, upper.as_deref());
            self.async_presents.state.lock().epoch += 1;
        } else {
            let presents = self.async_presents.clone();
            let epoch = presents.state.lock().epoch;
            let present = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let mut state = presents.state.lock();
                if state.due(epoch) {
                    Self::present(&drawable, upper.as_deref());
                }
            });
            // SAFETY: Metal copies the block. The retained drawable is used only for
            // Metal's scheduled presentation, serialized with presentation mode changes.
            unsafe { command_buffer.addScheduledHandler(RcBlock::as_ptr(&present)) };
            self.count(&command_buffer);
            command_buffer.commit();
        }
        true
    }

    fn configure_glass_drawable(&mut self, scene: &Scene, layer: &CAMetalLayer) {
        let readable =
            cfg!(target_os = "macos") && self.default_framebuffer_only && reads_picture(scene);
        if self.glass_drawable_readable != readable {
            layer.setFramebufferOnly(!readable);
            self.glass_drawable_readable = readable;
        }
    }

    fn prepare_glass_pipelines(&mut self, optics: bool) -> Result<()> {
        let Some(library) = &self.glass_library else {
            return Ok(());
        };
        if self.glass_pipelines.is_none() {
            self.glass_pipelines = Some(GlassPipelines {
                draw: None,
                draw_optics: None,
                downsample: build_glass_blur_pipeline_state(
                    &self.device,
                    library,
                    "glass_downsample_fragment",
                )?,
                upsample: build_glass_blur_pipeline_state(
                    &self.device,
                    library,
                    "glass_upsample_fragment",
                )?,
            });
        }
        let Some(pipelines) = self.glass_pipelines.as_mut() else {
            return Ok(());
        };
        let (draw, fragment) = if optics {
            (&mut pipelines.draw_optics, "glass_optics_fragment")
        } else {
            (&mut pipelines.draw, "glass_fragment")
        };
        if draw.is_none() {
            *draw = Some(build_pipeline_state(
                &self.device,
                library,
                "glass",
                "glass_vertex",
                fragment,
                MTLPixelFormat::BGRA8Unorm,
                true,
            )?);
        }
        if pipelines.draw.is_some() && pipelines.draw_optics.is_some() {
            self.glass_library = None;
        }
        Ok(())
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.render_frame_and_upper(scene, texture, viewport_size, None)
    }

    /// One command buffer for the window's target and, if there is one, its upper layer's.
    fn render_frame_and_upper(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        upper: Option<(&PaintedUpper, &ProtocolObject<dyn MTLTexture>)>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let command_buffer = self
            .command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        )?;
        let instance_bindings = write_instances(scene, &mut writer).with_context(|| {
            format!(
                "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                scene.paths.len(),
                scene.shadows.len(),
                scene.quads.len(),
                scene.underlines.len(),
                scene.monochrome_sprites.len(),
                scene.polychrome_sprites.len(),
                scene.surfaces.len(),
            )
        })?;
        let mut surface_textures = Vec::new();
        self.draw_primitives_to_texture(
            scene,
            &instance_bindings,
            texture,
            viewport_size,
            &mut surface_textures,
            &command_buffer,
        )?;
        if let Some((upper, texture)) = upper {
            let instance_bindings =
                write_instances(&upper.scene, &mut writer).context("writing the upper layer")?;
            self.in_upper_target(|this| {
                this.draw_primitives_to_texture(
                    &upper.scene,
                    &instance_bindings,
                    texture,
                    upper.bounds.size,
                    &mut surface_textures,
                    &command_buffer,
                )
            })?;
        }

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((writer.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<RgbaImage> {
        let mut image = self.render_target_offscreen(scene, size)?;
        if let Some(upper) = scene.painted_upper() {
            let above = self.in_upper_target(|this| {
                this.render_target_offscreen(&upper.scene, upper.bounds.size)
            })?;
            draw_over(&mut image, &above, upper.bounds.origin);
        }
        Ok(image)
    }

    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    fn render_target_offscreen(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_offscreen: {:?}", size);
        }

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                texture_descriptor.setStorageMode(MTLStorageMode::Private);
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        instance_bindings: &InstanceBindings,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        let glass_optics = scene.glass.iter().any(Glass::uses_optics);
        if instance_bindings.glass.is_some() {
            self.prepare_glass_pipelines(glass_optics)?;
        }
        let alpha = if self.opaque { 1. } else { 0. };
        let preserve_depth = cfg!(target_os = "macos") && reads_picture(scene);
        let depth_texture = self.depth_texture_matching(texture, preserve_depth)?;
        let depth_scale = quad_depth_scale(instance_bindings.quad_count);
        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            texture,
            &depth_texture,
            viewport_size,
            depth_scale,
            Some(MTLClearColor {
                red: 0.,
                green: 0.,
                blue: 0.,
                alpha,
            }),
            preserve_depth,
        )?;
        // Glass and openings read the color attachment. Each opaque pre-pass stops at
        // the next of them so future quads cannot leak into that read.
        let (mut next_glass, mut next_opening) = (0, 0);
        let mut opaque_end = if preserve_depth {
            quad_limit_before_read(scene, 0, 0, 0)
        } else {
            instance_bindings.quad_count
        };
        let mut pyramid_dirty = true;
        self.draw_opaque_quads(0..opaque_end, instance_bindings, &command_encoder);
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));

        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        let glass_viewport = cfg!(target_os = "macos").then_some(viewport_size);
        for batch in scene.batches_with_glass_viewport(glass_viewport) {
            // Quad shaders assign each quad its own depth.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            let (znear, zfar) = if matches!(&batch, PrimitiveBatch::Quads(_))
                || (cfg!(target_os = "ios") && matches!(&batch, PrimitiveBatch::Glass { .. }))
            {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            let batch_viewport = MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: i32::from(viewport_size.width) as f64,
                height: i32::from(viewport_size.height) as f64,
                znear,
                zfar,
            };
            command_encoder.setViewport(batch_viewport);

            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    let start = quad_cursor as usize;
                    quad_cursor += range.len() as u32;
                    self.draw_quads(
                        start..quad_cursor as usize,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    path_tile_cursor += scene.paths[range]
                        .iter()
                        .map(PaintedPath::tile_count)
                        .sum::<usize>();
                    self.draw_path_tiles(
                        tiles_start..path_tile_cursor,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        &command_encoder,
                        surface_textures,
                    ) {
                        if preserve_depth {
                            command_encoder.setDepthStoreAction(MTLStoreAction::DontCare);
                        }
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => {
                    self.draw_native_views(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
                PrimitiveBatch::Glass { range, .. } if cfg!(target_os = "ios") => {
                    let start = quad_cursor as usize;
                    quad_cursor += range.len() as u32;
                    self.draw_quads(
                        start..quad_cursor as usize,
                        instance_bindings,
                        &command_encoder,
                    );
                }
                PrimitiveBatch::Glass { range, blur } => {
                    pyramid_dirty |= blur;
                    let samples_pyramid = glass_uses_pyramid(&scene.glass[range.clone()]);
                    if samples_pyramid && pyramid_dirty {
                        command_encoder.setDepthStoreAction(MTLStoreAction::Store);
                        command_encoder.endEncoding();
                        self.blur_for_glass(texture, viewport_size, command_buffer)?;
                        pyramid_dirty = false;
                        command_encoder = new_command_encoder_for_texture(
                            command_buffer,
                            texture,
                            &depth_texture,
                            viewport_size,
                            depth_scale,
                            None,
                            preserve_depth,
                        )?;
                        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                    }
                    let Some(levels) = self.glass_sample_textures() else {
                        if preserve_depth {
                            command_encoder.setDepthStoreAction(MTLStoreAction::DontCare);
                        }
                        command_encoder.endEncoding();
                        anyhow::bail!("allocating glass placeholder texture");
                    };
                    command_encoder.setViewport(batch_viewport);
                    self.draw_glass(
                        range.clone(),
                        viewport_size,
                        instance_bindings,
                        &command_encoder,
                        &levels,
                        glass_optics,
                    );
                    next_glass = range.end;
                }
                #[cfg(target_os = "macos")]
                PrimitiveBatch::Opening(index) => {
                    next_opening = index + 1;
                    let opening = &scene.openings[index];
                    if let Some(frame) = opening_frame(opening, texture, command_buffer) {
                        command_encoder.setDepthStoreAction(MTLStoreAction::Store);
                        command_encoder.endEncoding();
                        let prepared = opening.painter.prepare(&frame);
                        command_encoder = new_command_encoder_for_texture(
                            command_buffer,
                            texture,
                            &depth_texture,
                            viewport_size,
                            depth_scale,
                            None,
                            preserve_depth,
                        )?;
                        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                        match prepared {
                            Ok(()) => {
                                command_encoder.setViewport(batch_viewport);
                                command_encoder.setScissorRect(scissor(frame.clip));
                                opening.painter.draw(&frame, &command_encoder);
                                // What the next batches expect of the pass.
                                command_encoder.setScissorRect(scissor(Bounds {
                                    origin: Default::default(),
                                    size: viewport_size,
                                }));
                                command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                                set_pass_globals(&command_encoder, viewport_size, depth_scale);
                            }
                            Err(error) => log::error!("an opening was left out: {error:#}"),
                        }
                    }
                }
                #[cfg(not(target_os = "macos"))]
                PrimitiveBatch::Opening(_) => {}
            }
            // After a read, the opaque quads up to the next one.
            if opaque_end < scene.quads.len() {
                let next_opaque_end =
                    quad_limit_before_read(scene, next_glass, next_opening, opaque_end);
                if next_opaque_end > opaque_end {
                    command_encoder.setViewport(full_viewport(viewport_size));
                    self.draw_opaque_quads(
                        opaque_end..next_opaque_end,
                        instance_bindings,
                        &command_encoder,
                    );
                    command_encoder.setDepthStencilState(Some(&self.depth_test_state));
                    opaque_end = next_opaque_end;
                }
            }
        }

        if preserve_depth {
            command_encoder.setDepthStoreAction(MTLStoreAction::DontCare);
        }
        command_encoder.endEncoding();

        Ok(())
    }

    fn update_glass_textures(&mut self, size: Size<DevicePixels>) -> Result<()> {
        if self.glass_textures_size == size && !self.glass_textures.is_empty() {
            return Ok(());
        }
        let descriptor = MTLTextureDescriptor::new();
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setStorageMode(MTLStorageMode::Private);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        self.glass_textures = gpui::GLASS_BLUR_PASSES
            .into_iter()
            .map(|pass| {
                let target = pass.target_size(size);
                // SAFETY: The 2D textures have positive dimensions bounded by the render target.
                unsafe {
                    descriptor.setWidth(target.width.0 as usize);
                    descriptor.setHeight(target.height.0 as usize);
                }
                self.device
                    .newTextureWithDescriptor(&descriptor)
                    .context("allocating glass pyramid level")
            })
            .collect::<Result<_>>()?;
        self.glass_textures_size = size;
        Ok(())
    }

    fn blur_for_glass(
        &mut self,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<()> {
        self.update_glass_textures(viewport_size)?;
        let mut source = texture;
        let pipelines = self
            .glass_pipelines
            .as_ref()
            .context("glass pipelines were not prepared")?;
        for (pass, target) in gpui::GLASS_BLUR_PASSES
            .into_iter()
            .zip(&self.glass_textures)
        {
            let pipeline = match pass {
                gpui::GlassBlurPass::Downsample(_) => &pipelines.downsample,
                gpui::GlassBlurPass::Upsample(_) => &pipelines.upsample,
            };
            let descriptor = MTLRenderPassDescriptor::new();
            // SAFETY: Index zero is within the render pass's color attachment array.
            let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
            attachment.setTexture(Some(target));
            attachment.setLoadAction(MTLLoadAction::DontCare);
            attachment.setStoreAction(MTLStoreAction::Store);
            let encoder = command_buffer
                .renderCommandEncoderWithDescriptor(&descriptor)
                .context("creating glass blur encoder")?;
            encoder.setRenderPipelineState(pipeline);
            let texel = [1. / target.width() as f32, 1. / target.height() as f32];
            // SAFETY: The sampled texture differs from the render target, Metal copies
            // the two floats, and the vertex shader synthesizes a full-screen triangle.
            unsafe {
                encoder.setFragmentTexture_atIndex(Some(source), 0);
                encoder.setFragmentBytes_length_atIndex(
                    ptr::NonNull::from(&texel).cast(),
                    mem::size_of_val(&texel),
                    0,
                );
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            encoder.endEncoding();
            source = target;
        }
        Ok(())
    }

    /// The full blur, then the first, second and third downsample (patch 0014 samples
    /// the middle two by a shape's blur radius).
    fn glass_sample_textures(&mut self) -> Option<[Retained<ProtocolObject<dyn MTLTexture>>; 4]> {
        if let (Some(blurred), [light, quarter, eighth, ..]) =
            (self.glass_textures.last(), self.glass_textures.as_slice())
        {
            return Some([blurred, light, quarter, eighth].map(|level| level.clone()));
        }
        if self.glass_placeholder.is_none() {
            let descriptor = MTLTextureDescriptor::new();
            descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
            descriptor.setStorageMode(MTLStorageMode::Private);
            descriptor.setUsage(MTLTextureUsage::ShaderRead);
            // SAFETY: A 1×1 private two-dimensional texture is valid. Opaque
            // glass binds it to satisfy the shader signature but never samples it.
            unsafe {
                descriptor.setWidth(1);
                descriptor.setHeight(1);
            }
            self.glass_placeholder = self.device.newTextureWithDescriptor(&descriptor);
        }
        let placeholder = self.glass_placeholder.as_ref()?;
        Some([(); 4].map(|()| placeholder.clone()))
    }

    fn draw_glass(
        &self,
        range: Range<usize>,
        viewport_size: Size<DevicePixels>,
        instance_bindings: &InstanceBindings,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        levels: &[Retained<ProtocolObject<dyn MTLTexture>>; 4],
        optics: bool,
    ) {
        let [blurred, light, quarter, eighth] = levels;
        let pipelines = self
            .glass_pipelines
            .as_ref()
            .expect("glass pipelines prepared");
        let draw = if optics {
            &pipelines.draw_optics
        } else {
            &pipelines.draw
        };
        encoder.setRenderPipelineState(draw.as_ref().expect("glass pipeline prepared"));
        let glass = instance_bindings
            .glass
            .as_ref()
            .expect("glass instances uploaded");
        let batch_range = [range.start as u32, range.end as u32];
        // SAFETY: The range indexes the uploaded glass instances. Metal retains
        // the buffer and texture and copies the viewport dimensions.
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(
                Some(&glass.buffer),
                glass.offset,
                GlassInputIndex::Glass as usize,
            );
            encoder.setFragmentBuffer_offset_atIndex(
                Some(&glass.buffer),
                glass.offset,
                GlassInputIndex::Glass as usize,
            );
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&viewport_size).cast(),
                mem::size_of_val(&viewport_size),
                GlassInputIndex::ViewportSize as usize,
            );
            encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&batch_range).cast(),
                mem::size_of_val(&batch_range),
                GlassInputIndex::Range as usize,
            );
            encoder.setFragmentBytes_length_atIndex(
                ptr::NonNull::from(&batch_range).cast(),
                mem::size_of_val(&batch_range),
                GlassInputIndex::Range as usize,
            );
            encoder.setFragmentTexture_atIndex(Some(blurred), GlassInputIndex::Blurred as usize);
            encoder.setFragmentTexture_atIndex(Some(light), GlassInputIndex::Light as usize);
            encoder.setFragmentTexture_atIndex(Some(quarter), GlassInputIndex::Quarter as usize);
            encoder.setFragmentTexture_atIndex(Some(eighth), GlassInputIndex::Eighth as usize);
            encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                range.len(),
                range.start,
            );
        }
    }

    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
        preserve_depth: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        let storage_mode = if self.is_apple_gpu && !preserve_depth {
            MTLStorageMode::Memoryless
        } else {
            MTLStorageMode::Private
        };
        let cached = if storage_mode == MTLStorageMode::Memoryless {
            &mut self.memoryless_depth_texture
        } else {
            &mut self.depth_texture
        };
        if let Some(depth_texture) = cached.as_ref()
            && depth_texture.width() == target.width()
            && depth_texture.height() == target.height()
        {
            return Ok(depth_texture.clone());
        }
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: The size is the size of an existing render target, which the device supports.
        unsafe {
            descriptor.setWidth(target.width());
            descriptor.setHeight(target.height());
        }
        descriptor.setPixelFormat(MTLPixelFormat::Depth32Float);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(storage_mode);
        let depth_texture = self
            .device
            .newTextureWithDescriptor(&descriptor)
            .context("allocating depth texture")?;
        *cached = Some(depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }
        let quad_count_value = quads.end as u32;

        command_encoder.setRenderPipelineState(&self.opaque_quads_pipeline_state);
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&quad_count_value).cast(),
                mem::size_of_val(&quad_count_value),
                QuadInputIndex::QuadCount as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                0,
            );
        }
    }

    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if native_views.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.native_views.buffer),
                instance_bindings.native_views.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                native_views.len(),
                native_views.start,
            );
        }
    }

    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.path_tiles_pipeline_state);
        // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                tiles.len(),
                tiles.start,
            );
        }
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        // SAFETY: The scene's shadow range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                shadows.len(),
                shadows.start,
            );
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
        // SAFETY: The scene's quad range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                quads.start,
            );
        }
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        // SAFETY: The scene's underline range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                underlines.len(),
                underlines.start,
            );
        }
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.surfaces.buffer),
                instance_bindings.surfaces.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
        }

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size is copied from a live value, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

fn glass_uses_pyramid(glass: &[Glass]) -> bool {
    glass.iter().any(|shape| !shape.is_opaque())
}

/// Whether the frame stops somewhere to read what it has drawn so far.
fn reads_picture(scene: &Scene) -> bool {
    glass_uses_pyramid(&scene.glass) || !scene.openings.is_empty()
}

fn quad_limit_before_read(
    scene: &Scene,
    glass_start: usize,
    opening_start: usize,
    quad_start: usize,
) -> usize {
    let glass = scene.glass.get(glass_start).map(|glass| glass.order);
    let opening = scene
        .openings
        .get(opening_start)
        .map(|opening| opening.order);
    match glass.into_iter().chain(opening).min() {
        // Quads sort before glass and openings at the same scene order.
        Some(order) => {
            quad_start + scene.quads[quad_start..].partition_point(|quad| quad.order <= order)
        }
        None => scene.quads.len(),
    }
}

/// What an opening's painter is handed, or `None` when its clip is outside the target.
#[cfg(target_os = "macos")]
fn opening_frame<'a>(
    opening: &PaintOpening,
    picture: &'a ProtocolObject<dyn MTLTexture>,
    command_buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
) -> Option<OpeningFrame<'a>> {
    let pixels = |bounds: Bounds<ScaledPixels>| bounds.map(|v| DevicePixels(v.0.round() as i32));
    let target = Bounds {
        origin: Default::default(),
        size: size(
            DevicePixels(picture.width() as i32),
            DevicePixels(picture.height() as i32),
        ),
    };
    let bounds = pixels(opening.bounds);
    let clip = bounds
        .intersect(&pixels(opening.content_mask.bounds))
        .intersect(&target);
    (clip.size.width.0 > 0 && clip.size.height.0 > 0).then_some(OpeningFrame {
        command_buffer,
        picture,
        depth_format: MTLPixelFormat::Depth32Float,
        bounds,
        clip,
        opacity: opening.opacity,
    })
}

#[cfg(target_os = "macos")]
fn scissor(bounds: Bounds<DevicePixels>) -> MTLScissorRect {
    MTLScissorRect {
        x: bounds.origin.x.0 as usize,
        y: bounds.origin.y.0 as usize,
        width: bounds.size.width.0 as usize,
        height: bounds.size.height.0 as usize,
    }
}

fn full_viewport(viewport_size: Size<DevicePixels>) -> MTLViewport {
    MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    }
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    depth_scale: f32,
    clear_color: Option<MTLClearColor>,
    preserve_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    let load_action = if clear_color.is_some() {
        MTLLoadAction::Clear
    } else {
        MTLLoadAction::Load
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    color_attachment.setLoadAction(load_action);
    if let Some(clear_color) = clear_color {
        color_attachment.setClearColor(clear_color);
    }

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setLoadAction(load_action);
    depth_attachment.setClearDepth(0.0);
    depth_attachment.setStoreAction(if preserve_depth {
        // Resolve the store action when we know whether the next pass loads depth.
        MTLStoreAction::Unknown
    } else {
        MTLStoreAction::DontCare
    });

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(full_viewport(viewport_size));
    set_pass_globals(&command_encoder, viewport_size, depth_scale);
    Ok(command_encoder)
}

fn set_pass_globals(
    command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    viewport_size: Size<DevicePixels>,
    depth_scale: f32,
) {
    // SAFETY: Metal copies the viewport and depth scale into their shader slots.
    unsafe {
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&viewport_size).cast(),
            mem::size_of_val(&viewport_size),
            GlobalInputIndex::ViewportSize as usize,
        );
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&depth_scale).cast(),
            mem::size_of_val(&depth_scale),
            GlobalInputIndex::DepthScale as usize,
        );
    }
}

/// Puts the upper layer's image over the window's, without the app's view between them.
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn draw_over(image: &mut RgbaImage, above: &RgbaImage, at: gpui::Point<DevicePixels>) {
    for (x, y, over) in above.enumerate_pixels() {
        let (Some(x), Some(y)) = (x.checked_add_signed(at.x.0), y.checked_add_signed(at.y.0))
        else {
            continue;
        };
        if let Some(under) = image.get_pixel_mut_checked(x, y) {
            // What a target holds is premultiplied.
            let rest = 255 - u32::from(over[3]);
            for (under, over) in under.0.iter_mut().zip(over.0) {
                *under = (u32::from(over) + (u32::from(*under) * rest + 127) / 255).min(255) as u8;
            }
        }
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn read_texture_to_image(texture: &ProtocolObject<dyn MTLTexture>) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("creating RGBA image from pixel data")
}

fn build_glass_blur_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    fragment_name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex = library
        .newFunctionWithName(&NSString::from_str("glass_blur_vertex"))
        .context("locating glass blur vertex function")?;
    let fragment = library
        .newFunctionWithName(&NSString::from_str(fragment_name))
        .with_context(|| format!("locating {fragment_name}"))?;
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(&vertex));
    descriptor.setFragmentFunction(Some(&fragment));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {fragment_name} pipeline"))
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: MTLPixelFormat,
    blending: bool,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let fragment_fn = library
        .newFunctionWithName(&NSString::from_str(fragment_fn_name))
        .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;

    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(pixel_format);
    color_attachment.setBlendingEnabled(blending);
    color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    color_attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    color_attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(MTLCompareFunction::Greater);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    glass: Option<InstanceBinding>,
    quads: InstanceBinding,
    quad_count: usize,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    let quads = if cfg!(target_os = "ios") {
        scene.quads_with_glass_tint()
    } else {
        std::borrow::Cow::Borrowed(scene.quads.as_slice())
    };
    Ok(InstanceBindings {
        glass: if cfg!(target_os = "macos") && !scene.glass.is_empty() {
            Some(writer.write(&scene.glass)?)
        } else {
            None
        },
        quads: writer.write(&quads)?,
        quad_count: quads.len(),
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum GlassInputIndex {
    Glass = 2,
    ViewportSize = 0,
    Blurred = 3,
    Range = 4,
    Light = 5,
    Quarter = 6,
    Eighth = 7,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(std::time::Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
    };

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_alternating_sampling_frames_reuse_depth_attachments() -> Result<()> {
        let viewport = size(DevicePixels(64), DevicePixels(64));
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(64.), ScaledPixels(64.)),
        };
        let mut sampling = Scene::default();
        sampling.insert_primitive(Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::transparent_black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: gpui::GlassOptics::default(),
        });
        sampling.finish();
        let opaque = Scene::default();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.render_scene_to_image(&opaque, viewport)?;
        let ordinary_depth = renderer
            .memoryless_depth_texture
            .as_ref()
            .or(renderer.depth_texture.as_ref())
            .unwrap()
            .clone();

        renderer.render_scene_to_image(&sampling, viewport)?;
        let sampling_depth = renderer.depth_texture.as_ref().unwrap().clone();
        renderer.render_scene_to_image(&opaque, viewport)?;
        assert!(std::ptr::eq(
            &*ordinary_depth,
            renderer
                .memoryless_depth_texture
                .as_deref()
                .or(renderer.depth_texture.as_deref())
                .unwrap()
        ));

        renderer.render_scene_to_image(&sampling, viewport)?;
        assert!(std::ptr::eq(
            &*sampling_depth,
            renderer.depth_texture.as_deref().unwrap()
        ));
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_opaque_hub_supplies_tint_at_the_translucent_member() -> Result<()> {
        let viewport = size(DevicePixels(64), DevicePixels(32));
        let rect = |x, width| Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(width), ScaledPixels(32.)),
        };
        let hub = Glass {
            order: 0,
            pad: 1,
            bounds: rect(0., 32.),
            content_mask: ContentMask {
                bounds: rect(0., 64.),
            },
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: gpui::GlassOptics::default(),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(hub);
        scene.insert_primitive(Glass {
            bounds: rect(30., 32.),
            tint: gpui::red().opacity(0.5),
            ..hub
        });
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(image.get_pixel(45, 16).0, [0, 0, 0, 255]);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_glass_pipelines_wait_for_first_glass_draw() -> Result<()> {
        let viewport = size(DevicePixels(32), DevicePixels(32));
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.render_scene_to_image(&Scene::default(), viewport)?;
        assert!(renderer.glass_pipelines.is_none());

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.), ScaledPixels(32.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: gpui::GlassOptics::default(),
        });
        scene.finish();
        renderer.render_scene_to_image(&scene, viewport)?;
        assert!(renderer.glass_pipelines.is_some());
        assert!(renderer.glass_textures.is_empty());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_excludes_opaque_quads_painted_later() -> Result<()> {
        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(64.), ScaledPixels(64.)),
        };
        let mask = ContentMask { bounds };
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: mask,
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.insert_primitive(Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: mask,
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::transparent_black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: gpui::GlassOptics::default(),
        });
        scene.insert_primitive(gpui::Quad {
            bounds: Bounds {
                size: size(ScaledPixels(32.), ScaledPixels(64.)),
                ..bounds
            },
            content_mask: mask,
            background: gpui::blue().into(),
            ..Default::default()
        });
        scene.pop_layer();
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
        assert_eq!(image.get_pixel(16, 32).0, [0, 0, 255, 255]);
        assert_eq!(image.get_pixel(33, 32).0, [255, 0, 0, 255]);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_rebuilds_for_bright_bar_just_outside_the_shape() -> Result<()> {
        let renderer_size = size(DevicePixels(257), DevicePixels(65));
        let rect = |x, width| Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(width), ScaledPixels(65.)),
        };
        let mask = ContentMask {
            bounds: rect(0., 257.),
        };
        let glass = |bounds| Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: mask,
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::transparent_black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: gpui::GlassOptics::default(),
        };
        let bar = gpui::Quad {
            bounds: rect(170., 1.),
            content_mask: mask,
            background: gpui::white().into(),
            ..Default::default()
        };
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let captures = [false, true].map(|bar_before_first_glass| {
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds: mask.bounds,
                content_mask: mask,
                background: gpui::black().into(),
                ..Default::default()
            });
            if bar_before_first_glass {
                scene.insert_primitive(bar);
            }
            scene.insert_primitive(glass(rect(0., 20.)));
            if !bar_before_first_glass {
                scene.insert_primitive(bar);
            }
            scene.insert_primitive(glass(rect(172., 40.)));
            scene.finish();
            renderer.render_scene_to_image(&scene, renderer_size)
        });
        let [updated, reference] = captures;
        let updated = updated?;
        let reference = reference?;
        assert!(reference.get_pixel(173, 32)[0] > 0);
        assert_eq!(updated.get_pixel(173, 32), reference.get_pixel(173, 32));
        Ok(())
    }

    /// Patch 0014's rendered checks: a 64 by 64 frame, a backdrop quad over it and
    /// one glass shape with no bend, rim or tint unless the test sets them.
    #[cfg(target_os = "macos")]
    fn render_glass_over(backdrop: &[gpui::Quad], glass: Glass) -> Result<RgbaImage> {
        let mut scene = Scene::default();
        for quad in backdrop {
            scene.insert_primitive(*quad);
        }
        scene.insert_primitive(glass);
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        renderer.render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))
    }

    #[cfg(target_os = "macos")]
    fn optics_test_rect(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        }
    }

    #[cfg(target_os = "macos")]
    fn optics_test_quad(bounds: Bounds<ScaledPixels>, color: gpui::Hsla) -> gpui::Quad {
        gpui::Quad {
            bounds,
            content_mask: ContentMask {
                bounds: optics_test_rect(0., 0., 64., 64.),
            },
            background: color.into(),
            ..Default::default()
        }
    }

    #[cfg(target_os = "macos")]
    fn optics_test_glass(bounds: Bounds<ScaledPixels>, optics: gpui::GlassOptics) -> Glass {
        Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: ContentMask {
                bounds: optics_test_rect(0., 0., 64., 64.),
            },
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: gpui::transparent_black(),
            dispersion: 0.,
            frost: 1.,
            pad2: [0; 2],
            optics: optics.with_terms(),
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_frame_builds_only_the_glass_pipeline_it_draws_with() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let black = [optics_test_quad(all, gpui::black())];
        let frame = |optics: gpui::GlassOptics| {
            let mut scene = Scene::default();
            scene.insert_primitive(black[0]);
            scene.insert_primitive(optics_test_glass(all, optics));
            scene.finish();
            scene
        };
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(64), DevicePixels(64));
        let tone = gpui::GlassOptics {
            saturation: 1.5,
            ..Default::default()
        };
        // Glass that sets a term compiles only the optics pipeline, so a show's first
        // frame still builds one glass draw pipeline.
        renderer.render_scene_to_image(&frame(tone), viewport)?;
        let pipelines = renderer.glass_pipelines.as_ref().expect("built");
        assert!(pipelines.draw_optics.is_some() && pipelines.draw.is_none());
        renderer.render_scene_to_image(&frame(Default::default()), viewport)?;
        let pipelines = renderer.glass_pipelines.as_ref().expect("built");
        assert!(pipelines.draw_optics.is_some() && pipelines.draw.is_some());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_tone_maps_the_backdrop_into_its_range_and_lifts_saturation() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let black = [optics_test_quad(all, gpui::black())];
        let plain = render_glass_over(&black, optics_test_glass(all, Default::default()))?;
        assert_eq!(plain.get_pixel(32, 32).0, [0, 0, 0, 255]);
        let ranged = gpui::GlassOptics {
            range_low: 0.5,
            range_high: 1.,
            ..Default::default()
        };
        let lifted = render_glass_over(&black, optics_test_glass(all, ranged))?;
        let [r, g, b, _] = lifted.get_pixel(32, 32).0;
        assert!(
            [r, g, b].iter().all(|v| (126..=129).contains(v)),
            "{r} {g} {b}"
        );

        let rose = [optics_test_quad(all, gpui::rgb(0x996666).into())];
        let as_is = render_glass_over(&rose, optics_test_glass(all, Default::default()))?;
        let vivid = gpui::GlassOptics {
            saturation: 2.,
            ..Default::default()
        };
        let saturated = render_glass_over(&rose, optics_test_glass(all, vivid))?;
        let spread = |p: [u8; 4]| p[0] as i32 - p[1] as i32;
        assert!(
            spread(saturated.get_pixel(32, 32).0) > spread(as_is.get_pixel(32, 32).0) + 20,
            "{:?} {:?}",
            saturated.get_pixel(32, 32),
            as_is.get_pixel(32, 32)
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_blur_radius_samples_sharper_levels_for_smaller_radii() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let bar = [
            optics_test_quad(all, gpui::black()),
            optics_test_quad(optics_test_rect(31., 0., 2., 64.), gpui::white()),
        ];
        let peak = |radius: f32| -> Result<u8> {
            let optics = gpui::GlassOptics {
                blur_radius: radius,
                ..Default::default()
            };
            Ok(render_glass_over(&bar, optics_test_glass(all, optics))?.get_pixel(32, 32)[0])
        };
        let [sharp, quarter, eighth, full] = [0., 2., 4., 16.].map(peak);
        let (sharp, quarter, eighth, full) = (sharp?, quarter?, eighth?, full?);
        assert!(
            sharp > quarter && quarter > eighth && eighth > full,
            "{sharp} {quarter} {eighth} {full}"
        );
        // Frost 1 (the default path) samples the full blur, as a radius of 16 does.
        let frosted = render_glass_over(&bar, optics_test_glass(all, Default::default()))?
            .get_pixel(32, 32)[0];
        assert_eq!(frosted, full);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_continuous_corners_cut_a_little_more_of_each_corner_and_keep_the_sides() -> Result<()>
    {
        let all = optics_test_rect(0., 0., 64., 64.);
        let black = [optics_test_quad(all, gpui::black())];
        let shape = |smoothing: f32| -> Result<RgbaImage> {
            let optics = gpui::GlassOptics {
                corner_smoothing: smoothing,
                ..Default::default()
            };
            let mut glass = optics_test_glass(optics_test_rect(8., 8., 48., 48.), optics);
            glass.corner_radius = ScaledPixels(16.);
            // An opaque white tint shows the shape's coverage alone.
            glass.tint = gpui::white();
            render_glass_over(&black, glass)
        };
        let round = shape(0.)?;
        let continuous = shape(1.)?;
        let corner_sum = |image: &RgbaImage| -> u32 {
            (8..32)
                .flat_map(|y| (8..32).map(move |x| (x, y)))
                .map(|(x, y)| image.get_pixel(x, y)[0] as u32)
                .sum()
        };
        // A quarter superellipse of extent 1.35 r and exponent 2.83 leaves 0.236 r^2
        // of its corner square out, a circle 0.215 r^2: about 5.5 more pixels at r = 16.
        let cut = (corner_sum(&round) as f32 - corner_sum(&continuous) as f32) / 255.;
        assert!((2.5..=9.).contains(&cut), "{cut}");
        for (x, y) in [(32, 8), (8, 32), (32, 32), (55, 32)] {
            assert_eq!(
                round.get_pixel(x, y),
                continuous.get_pixel(x, y),
                "({x}, {y})"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn glass_rim_has_its_width_and_a_dark_line_inside_it() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let black = [optics_test_quad(all, gpui::black())];
        let rimmed = |optics: gpui::GlassOptics, tint: gpui::Hsla| -> Result<RgbaImage> {
            let mut glass = optics_test_glass(optics_test_rect(8., 8., 48., 48.), optics);
            glass.rim = 1.;
            glass.tint = tint;
            render_glass_over(&black, glass)
        };
        let even = gpui::GlassOptics {
            rim_width: 3.,
            rim_base: 1.,
            rim_key: 0.,
            rim_fill: 0.,
            rim_glow: 0.,
            ..Default::default()
        };
        let wide = rimmed(even, gpui::black())?;
        // Depth 0.5: 1 - 0.5 / 3 of full; depth 2.5: 1 - 2.5 / 3; past the width, none.
        let at = |y| wide.get_pixel(32, y)[0] as i32;
        assert!((at(8) - 212).abs() <= 2, "{}", at(8));
        assert!((at(10) - 42).abs() <= 2, "{}", at(10));
        assert_eq!(at(12), 0);
        // Patch 0001's hairline is gone by depth 1.5.
        let hairline = rimmed(Default::default(), gpui::black())?;
        assert_eq!(hairline.get_pixel(32, 10)[0], 0);

        let dark = gpui::GlassOptics {
            rim_width: 2.,
            rim_base: 0.,
            rim_key: 0.,
            rim_fill: 0.,
            rim_glow: 0.,
            rim_dark: 0.5,
            ..Default::default()
        };
        let lined = rimmed(dark, gpui::white())?;
        // The line peaks 1.25 widths in (depth 2.5, the pixel at y = 10) at half strength.
        assert!((lined.get_pixel(32, 10)[0] as i32 - 128).abs() <= 2);
        assert_eq!(lined.get_pixel(32, 8)[0], 255);
        assert_eq!(lined.get_pixel(32, 32)[0], 255);
        Ok(())
    }

    /// Renders `scene` headlessly at `width` by `height` with a fresh renderer, and
    /// says which glass draw pipelines the frame built: (default, optics).
    #[cfg(target_os = "macos")]
    fn render_glass_scene(
        scene: &Scene,
        width: i32,
        height: i32,
    ) -> Result<(RgbaImage, (bool, bool))> {
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image = renderer
            .render_scene_to_image(scene, size(DevicePixels(width), DevicePixels(height)))?;
        let built = renderer
            .glass_pipelines
            .as_ref()
            .map_or((false, false), |p| {
                (p.draw.is_some(), p.draw_optics.is_some())
            });
        Ok((image, built))
    }

    /// A frame of default glass over coloured stripes and white lines, 256 by 160: frost
    /// 0, 0.5 and 1, a lens with dispersion, a rim, a fused group of three and a shape
    /// faded to 0.6. `extra` is added last, in the same batch.
    #[cfg(target_os = "macos")]
    fn default_glass_scene(extra: Option<Glass>) -> Scene {
        let frame = optics_test_rect(0., 0., 256., 160.);
        let mask = ContentMask { bounds: frame };
        let mut scene = Scene::default();
        let stripes = [
            0xff3b30, 0x34c759, 0x007aff, 0xffcc00, 0xaf52de, 0x1c1c1e, 0xf2f2f7, 0x5ac8fa,
        ];
        for (i, color) in stripes.into_iter().enumerate() {
            scene.insert_primitive(gpui::Quad {
                bounds: optics_test_rect(i as f32 * 32., 0., 32., 160.),
                content_mask: mask,
                background: gpui::rgb(color).into(),
                ..Default::default()
            });
        }
        for y in (4..160).step_by(9) {
            scene.insert_primitive(gpui::Quad {
                bounds: optics_test_rect(0., y as f32, 256., 1.),
                content_mask: mask,
                background: gpui::white().into(),
                ..Default::default()
            });
        }
        let glass = |bounds, pad: u32, radius: f32, tint: gpui::Hsla, frost, opacity: f32| Glass {
            order: 0,
            pad,
            bounds,
            content_mask: mask,
            corner_radius: ScaledPixels(radius),
            bezel: ScaledPixels(18.),
            refraction: ScaledPixels(14.),
            rim: 0.6 * opacity,
            tint: tint.opacity(opacity),
            dispersion: 0.12,
            frost,
            pad2: [(1. - opacity).to_bits(), 0],
            optics: gpui::GlassOptics::default(),
        };
        let fused = 3 | ((16. * gpui::GLASS_FUSION_SCALE) as u32) << 8;
        let white = gpui::white();
        for shape in [
            glass(
                optics_test_rect(12., 10., 110., 60.),
                0,
                14.,
                white.opacity(0.3),
                0.5,
                1.,
            ),
            glass(
                optics_test_rect(140., 12., 96., 40.),
                0,
                20.,
                gpui::black().opacity(0.25),
                0.,
                1.,
            ),
            glass(
                optics_test_rect(20., 90., 80., 50.),
                fused,
                25.,
                white.opacity(0.45),
                1.,
                1.,
            ),
            glass(
                optics_test_rect(96., 100., 50., 36.),
                fused,
                18.,
                white.opacity(0.45),
                1.,
                1.,
            ),
            glass(
                optics_test_rect(40., 128., 40., 24.),
                fused,
                12.,
                white.opacity(0.45),
                1.,
                1.,
            ),
            glass(
                optics_test_rect(170., 76., 56., 56.),
                0,
                28.,
                gpui::blue().opacity(0.4),
                0.7,
                0.6,
            ),
        ] {
            scene.insert_primitive(shape);
        }
        if let Some(extra) = extra {
            scene.insert_primitive(extra);
        }
        scene.finish();
        scene
    }

    /// The review's should-fix for #2795: default glass draws byte for byte the same
    /// through `glass_fragment` and through `glass_optics_fragment`, so the second
    /// template instance (forced by one shape elsewhere that sets a term) can never
    /// drift from the first, under fast math or a new Metal compiler.
    #[cfg(target_os = "macos")]
    #[test]
    fn default_glass_draws_the_same_bytes_through_both_metal_pipelines() -> Result<()> {
        let (plain, built) = render_glass_scene(&default_glass_scene(None), 256, 160)?;
        assert_eq!(
            built,
            (true, false),
            "default glass builds the default pipeline"
        );
        // A tiny shape in the bottom right corner that sets the tone term, so the whole
        // frame draws with the optics pipeline.
        let corner = optics_test_rect(246., 150., 8., 8.);
        let mut toned = optics_test_glass(
            corner,
            gpui::GlassOptics {
                saturation: 1.5,
                ..Default::default()
            },
        );
        toned.content_mask = ContentMask {
            bounds: optics_test_rect(0., 0., 256., 160.),
        };
        let (optics, built) = render_glass_scene(&default_glass_scene(Some(toned)), 256, 160)?;
        assert_eq!(
            built,
            (false, true),
            "the frame draws with the optics pipeline"
        );
        let mut differing = Vec::new();
        for (x, y, pixel) in plain.enumerate_pixels() {
            let in_corner = (245..256).contains(&x) && (149..160).contains(&y);
            if !in_corner && optics.get_pixel(x, y) != pixel {
                differing.push((x, y));
            }
        }
        assert!(
            differing.is_empty(),
            "{} pixels differ, first {:?}",
            differing.len(),
            &differing[..differing.len().min(8)]
        );
        // The glass drew: the green stripe under the frosted shape is not bare.
        assert_ne!(plain.get_pixel(60, 38).0, [0x34, 0xc7, 0x59, 255]);
        Ok(())
    }

    /// A horizontal ramp, 4 levels of red a pixel, under one glass shape whose left side
    /// is at x = 8 with a 16 px bezel and a 16 px lens and no rim, tint or blur term; it
    /// returns the red channel along y = 32.
    #[cfg(target_os = "macos")]
    fn lens_shift_row(optics: gpui::GlassOptics, refraction: f32) -> Result<Vec<f32>> {
        let ramp: Vec<_> = (0..64)
            .map(|x| {
                optics_test_quad(
                    optics_test_rect(x as f32, 0., 1., 64.),
                    gpui::rgb(((x * 4) as u32) << 16).into(),
                )
            })
            .collect();
        let mut glass = optics_test_glass(optics_test_rect(8., -32., 112., 128.), optics);
        glass.bezel = ScaledPixels(16.);
        glass.refraction = ScaledPixels(refraction);
        glass.frost = 0.;
        let image = render_glass_over(&ramp, glass)?;
        Ok((0..64).map(|x| image.get_pixel(x, 32)[0] as f32).collect())
    }

    /// Section 9: the lens profile in the shader moves a pixel by
    /// `refraction * (1 - (1 - edge^p)^(1/p))`, inwards, and never past `refraction`.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_lens_profile_moves_each_pixel_by_its_bend() -> Result<()> {
        let flat = lens_shift_row(Default::default(), 0.)?;
        // The ramp seen through glass with no lens: 4 levels a pixel, give or take the
        // first pyramid level's blur.
        let slope = (flat[30] - flat[20]) / 10.;
        assert!((3.5..=4.5).contains(&slope), "{slope}");
        let shift_at = |row: &[f32], x: usize| (row[x] - flat[x]) / slope;
        for p in [0.5f32, 1., 2., 4., 8.] {
            let optics = gpui::GlassOptics {
                lens_profile: p,
                ..Default::default()
            };
            assert_eq!(optics.with_terms().terms != 0, p != 2., "p = {p}");
            let row = lens_shift_row(optics, 16.)?;
            for x in [10usize, 14, 18, 22] {
                // Pixel centre x + 0.5, 0.5 + (x - 8) inside the outline.
                let edge = (1. - (x as f32 + 0.5 - 8.) / 16.).clamp(0., 1.);
                let bend = 1. - (1. - edge.powf(p)).max(0.).powf(1. / p);
                let want = 16. * bend;
                let got = shift_at(&row, x);
                assert!(
                    (got - want).abs() <= 0.75,
                    "p = {p}, x = {x}: shifted {got:.2} px, want {want:.2}"
                );
                assert!(
                    got <= 16.5,
                    "p = {p}, x = {x}: {got:.2} is past the refraction"
                );
            }
            // Past the bezel nothing moves.
            assert!(shift_at(&row, 30).abs() <= 0.25, "p = {p}");
        }
        Ok(())
    }

    /// Black glass over black, rim 1, a 2 px band lit only as `optics` says: returns the
    /// rim's red at the middle of the top, bottom, left and right sides of a 48 px square.
    #[cfg(target_os = "macos")]
    fn rim_sides(optics: gpui::GlassOptics, corners: f32) -> Result<[u8; 4]> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let mut glass = optics_test_glass(optics_test_rect(8., 8., 48., 48.), optics);
        glass.rim = 1.;
        glass.tint = gpui::black();
        glass.corner_radius = ScaledPixels(corners);
        let image = render_glass_over(&[optics_test_quad(all, gpui::black())], glass)?;
        Ok([(32, 8), (32, 55), (8, 32), (55, 32)].map(|(x, y)| image.get_pixel(x, y)[0]))
    }

    /// Section 9: the rim's key lights the side facing `light`, its fill the side
    /// opposite, and `light` is read, not the fixed top-left of patch 0001.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_rim_key_faces_the_light_and_fill_the_side_opposite() -> Result<()> {
        let lit = |key: f32, fill: f32, light: (f32, f32)| gpui::GlassOptics {
            rim_width: 2.,
            rim_base: 0.,
            rim_key: key,
            rim_fill: fill,
            rim_glow: 0.,
            light_x: light.0,
            light_y: light.1,
            ..Default::default()
        };
        // Depth 0.5 of a 2 px band: three quarters of full.
        let full = 191;
        let near = |v: u8, want: u8| (v as i32 - want as i32).abs() <= 2;
        // Light from the top: the key on the top side, nothing at the bottom.
        let [top, bottom, left, right] = rim_sides(lit(1., 0., (0., -1.)), 0.)?;
        assert!(near(top, full) && bottom == 0, "{top} {bottom}");
        assert!(left == 0 && right == 0, "{left} {right}");
        // The fill alone lights the bottom: key and fill are not the same share.
        let [top, bottom, ..] = rim_sides(lit(0., 1., (0., -1.)), 0.)?;
        assert!(top == 0 && near(bottom, full), "{top} {bottom}");
        // Key and fill at different strengths land on their own sides.
        let [top, bottom, ..] = rim_sides(lit(1., 0.4, (0., -1.)), 0.)?;
        assert!(near(top, full) && near(bottom, 76), "{top} {bottom}");
        // Light from the right, and its length doesn't matter.
        let [top, bottom, left, right] = rim_sides(lit(1., 0., (5., 0.)), 0.)?;
        assert!(near(right, full) && left == 0, "{left} {right}");
        assert!(top == 0 && bottom == 0, "{top} {bottom}");
        // The base share is lit all round.
        let even = gpui::GlassOptics {
            rim_base: 0.5,
            ..lit(0., 0., (0., -1.))
        };
        for side in rim_sides(even, 0.)? {
            assert!(near(side, 96), "{side}");
        }
        Ok(())
    }

    /// Section 9: continuous corners draw the true distance to the superellipse (the rim's
    /// band is its width along the diagonal, against a brute-force distance computed here)
    /// and outward normals (the key light lands on the corner facing it).
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_continuous_corners_have_true_distances_and_outward_normals() -> Result<()> {
        // r = 16 in a 48 px square: extent 1.35 r, exponent 2.83 (corner_smoothing 1).
        let (left, extent, exponent) = (8f32, 1.35 * 16., 2.83f32);
        let corner = left + extent; // The superellipse's centre in the top-left corner.
        // Brute force: the least distance from (x, y) to the top-left quarter curve.
        let distance = |x: f32, y: f32| -> f32 {
            (0..=20_000)
                .map(|i| {
                    let t = i as f32 / 20_000. * std::f32::consts::FRAC_PI_2;
                    let (c, s) = (t.cos(), t.sin());
                    let cx = corner - extent * c.powf(2. / exponent);
                    let cy = corner - extent * s.powf(2. / exponent);
                    ((x - cx).powi(2) + (y - cy).powi(2)).sqrt()
                })
                .fold(f32::MAX, f32::min)
        };
        let width = 3.;
        let even = gpui::GlassOptics {
            rim_width: width,
            rim_base: 1.,
            rim_key: 0.,
            rim_fill: 0.,
            rim_glow: 0.,
            corner_smoothing: 1.,
            ..Default::default()
        };
        let all = optics_test_rect(0., 0., 64., 64.);
        let mut glass = optics_test_glass(optics_test_rect(8., 8., 48., 48.), even);
        glass.rim = 1.;
        glass.tint = gpui::black();
        glass.corner_radius = ScaledPixels(16.);
        let image = render_glass_over(&[optics_test_quad(all, gpui::black())], glass)?;
        // Inside the curve along the diagonal, within the band: brightness 1 - depth / width.
        let mut checked = 0;
        for i in 0..20 {
            let (x, y) = (i, i);
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let inside = {
                let u = ((corner - px) / extent, (corner - py) / extent);
                u.0.powf(exponent) + u.1.powf(exponent) < 1.
            };
            let depth = distance(px, py);
            if !inside || depth < 0.6 || depth > width - 0.2 {
                continue;
            }
            let want = (1. - depth / width) * 255.;
            let got = image.get_pixel(x, y)[0] as f32;
            assert!(
                (got - want).abs() <= 5.,
                "({x}, {y}) {depth:.2} px in: {got}, want {want:.0}"
            );
            checked += 1;
        }
        assert!(checked >= 2, "{checked} diagonal pixels in the band");

        // The key light from the top left lands on the top-left corner, and the fill on
        // the bottom-right one; a normal that lost its sign would swap them.
        let lit = |key: f32, fill: f32| gpui::GlassOptics {
            rim_width: 2.,
            rim_base: 0.,
            rim_key: key,
            rim_fill: fill,
            rim_glow: 0.,
            light_x: -1.,
            light_y: -1.,
            corner_smoothing: 1.,
            ..Default::default()
        };
        let corners = |optics| -> Result<(u8, u8)> {
            let mut glass = optics_test_glass(optics_test_rect(8., 8., 48., 48.), optics);
            glass.rim = 1.;
            glass.tint = gpui::black();
            glass.corner_radius = ScaledPixels(16.);
            let image = render_glass_over(&[optics_test_quad(all, gpui::black())], glass)?;
            // The brightest rim pixel on each half of the diagonal.
            let brightest = |from: u32| (from..from + 32).map(|i| image.get_pixel(i, i)[0]).max();
            Ok((brightest(0).unwrap_or(0), brightest(32).unwrap_or(0)))
        };
        let (top_left, bottom_right) = corners(lit(1., 0.))?;
        assert!(
            top_left > 80 && bottom_right == 0,
            "{top_left} {bottom_right}"
        );
        let (top_left, bottom_right) = corners(lit(0., 1.))?;
        assert!(
            top_left == 0 && bottom_right > 80,
            "{top_left} {bottom_right}"
        );
        Ok(())
    }

    /// Section 9: `rim_blur` gives the outline a smaller blur than the body, falling to
    /// the body's across the bezel, for a blur radius and for frost alike.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_rim_blur_sharpens_the_outline_and_not_the_body() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let bar = [
            optics_test_quad(all, gpui::black()),
            optics_test_quad(optics_test_rect(31., 0., 2., 64.), gpui::white()),
        ];
        // The top of the shape is at y = 8, its sides and bottom outside the frame.
        let peaks = |optics: gpui::GlassOptics| -> Result<(u8, u8)> {
            let mut glass = optics_test_glass(optics_test_rect(-16., 8., 96., 96.), optics);
            glass.bezel = ScaledPixels(16.);
            let image = render_glass_over(&bar, glass)?;
            Ok((image.get_pixel(32, 8)[0], image.get_pixel(32, 40)[0]))
        };
        for blur_radius in [16., -1.] {
            let at = |rim_blur| gpui::GlassOptics {
                blur_radius,
                rim_blur,
                ..Default::default()
            };
            let (outline, body) = peaks(at(1.))?;
            assert!(
                outline.abs_diff(body) <= 3,
                "{blur_radius}: {outline} {body}"
            );
            let (sharp, sharp_body) = peaks(at(0.0625))?;
            assert!(sharp > body + 40, "{blur_radius}: {sharp} {body}");
            assert!(
                sharp_body.abs_diff(body) <= 3,
                "{blur_radius}: {sharp_body} {body}"
            );
        }
        Ok(())
    }

    /// Section 9: the tone clamps negative channels before the range, so a colour pushed
    /// past saturation keeps its floor at `range_low` rather than going below it.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_tone_clamps_oversaturated_channels_at_the_range_floor() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let red = [optics_test_quad(all, gpui::rgb(0xff0000).into())];
        let optics = gpui::GlassOptics {
            saturation: 2.,
            range_low: 0.2,
            range_high: 1.,
            ..Default::default()
        };
        // Red at saturation 2 is (1.70, -0.30, -0.30); clamped, (1.70, 0, 0); mapped
        // into 0.2 to 1, green and blue are 0.2.
        let [r, g, b, _] = render_glass_over(&red, optics_test_glass(all, optics))?
            .get_pixel(32, 32)
            .0;
        assert_eq!(r, 255);
        assert!(g.abs_diff(51) <= 2 && b.abs_diff(51) <= 2, "{g} {b}");
        Ok(())
    }

    /// Section 9: between the pyramid's levels a radius blends the two around it by
    /// its log2 position, in every interval, not only the top one; and at a level's own
    /// radius, with the lens' colour fringe, it draws what frost draws from that level.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_blur_radius_blends_each_pair_of_levels_and_matches_frost_at_the_ends() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let bar = [
            optics_test_quad(all, gpui::black()),
            optics_test_quad(optics_test_rect(31., 0., 2., 64.), gpui::white()),
        ];
        let peak = |radius: f32| -> Result<f32> {
            let optics = gpui::GlassOptics {
                blur_radius: radius,
                ..Default::default()
            };
            Ok(
                render_glass_over(&bar, optics_test_glass(all, optics))?.get_pixel(32, 32)[0]
                    as f32,
            )
        };
        let levels = [peak(1.)?, peak(2.)?, peak(4.)?, peak(16.)?];
        for (radius, low, high, share) in [
            (1.5f32, 0, 1, 1.5f32.log2()),
            (3., 1, 2, 3f32.log2() - 1.),
            (8., 2, 3, (8f32.log2() - 2.) * 0.5),
        ] {
            let want = levels[low] + (levels[high] - levels[low]) * share;
            let got = peak(radius)?;
            assert!(
                (got - want).abs() <= 1.5,
                "radius {radius}: {got}, want {want:.1} between {} and {}",
                levels[low],
                levels[high]
            );
            assert!(levels[low] - levels[high] > 10., "levels {levels:?}");
        }

        // A lens with a colour fringe over stripes: radius 1 draws frost 0's level and
        // radius 16 frost 1's, through glass_taps, with the fringe the same way round.
        let stripes: Vec<_> = (0..8)
            .map(|i| {
                let color = if i % 2 == 0 {
                    gpui::white()
                } else {
                    gpui::black()
                };
                optics_test_quad(optics_test_rect(i as f32 * 8., 0., 8., 64.), color)
            })
            .collect();
        let lens = |frost: f32, optics: gpui::GlassOptics| -> Result<RgbaImage> {
            let mut glass = optics_test_glass(optics_test_rect(6., 6., 52., 52.), optics);
            glass.corner_radius = ScaledPixels(14.);
            glass.bezel = ScaledPixels(14.);
            glass.refraction = ScaledPixels(10.);
            glass.dispersion = 0.4;
            glass.frost = frost;
            render_glass_over(&stripes, glass)
        };
        for (frost, radius) in [(0., 1.), (1., 16.)] {
            let by_frost = lens(frost, Default::default())?;
            let by_radius = lens(
                frost,
                gpui::GlassOptics {
                    blur_radius: radius,
                    ..Default::default()
                },
            )?;
            let worst = by_frost
                .pixels()
                .zip(by_radius.pixels())
                .flat_map(|(a, b)| (0..3).map(move |c| a[c].abs_diff(b[c])))
                .max()
                .unwrap_or(0);
            assert!(
                worst <= 1,
                "frost {frost} against radius {radius}: off by {worst}"
            );
        }
        // The fringe is there to compare: over black and white, red and blue part only
        // where the fringe moves them.
        let fringed = lens(0., Default::default())?;
        assert!(
            (6..20).any(|x| fringed.get_pixel(x, 32)[0].abs_diff(fringed.get_pixel(x, 32)[2]) > 30),
            "no fringe"
        );
        Ok(())
    }

    /// Section 9: a fused member's own corner bit gives it continuous corners in the
    /// group's field, as the same shape alone gets them.
    #[cfg(target_os = "macos")]
    #[test]
    fn glass_a_fused_member_takes_its_own_continuous_corners() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let black = optics_test_quad(all, gpui::black());
        // Group 1, fusing within 1 px: a small hub at the bottom left, 6 px below the
        // member, so no neck reaches the member's top-right corner. The member, 48 by 46,
        // has room for the whole superellipse (extent 1.35 r = 21.6 px).
        let pad = 1 | (gpui::GLASS_FUSION_SCALE as u32) << 8;
        let member_sum = |smoothing: f32| -> Result<u32> {
            let mut hub = optics_test_glass(optics_test_rect(2., 54., 8., 8.), Default::default());
            hub.pad = pad;
            // The hub's opaque white tint shows coverage; the hub sets no term itself.
            hub.tint = gpui::white();
            let mut member = optics_test_glass(
                optics_test_rect(12., 2., 48., 46.),
                gpui::GlassOptics {
                    corner_smoothing: smoothing,
                    ..Default::default()
                },
            );
            member.pad = pad;
            member.tint = gpui::white();
            member.corner_radius = ScaledPixels(16.);
            // A term elsewhere in the frame, so both cases draw with the optics pipeline.
            let mut toned = optics_test_glass(
                optics_test_rect(62., 62., 2., 2.),
                gpui::GlassOptics {
                    saturation: 1.5,
                    ..Default::default()
                },
            );
            toned.tint = gpui::transparent_black();
            let mut scene = Scene::default();
            scene.insert_primitive(black);
            scene.insert_primitive(hub);
            scene.insert_primitive(member);
            scene.insert_primitive(toned);
            scene.finish();
            let (image, built) = render_glass_scene(&scene, 64, 64)?;
            assert_eq!(built, (false, true));
            // The member's top-right corner square.
            Ok((2..26)
                .flat_map(|y| (36..60).map(move |x| (x, y)))
                .map(|(x, y)| image.get_pixel(x, y)[0] as u32)
                .sum())
        };
        let round = member_sum(0.)?;
        let continuous = member_sum(1.)?;
        // As for a lone shape: about 5.5 more pixels cut at r = 16.
        let cut = (round as f32 - continuous as f32) / 255.;
        assert!((2.5..=9.).contains(&cut), "{cut}");
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        let surface_properties_key = unsafe { kCVPixelBufferIOSurfacePropertiesKey };
        let attributes = CFDictionary::from_slices(
            &[surface_properties_key],
            &[&*CFDictionary::<CFType, CFType>::empty()],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for image::Rgba([red, green, blue, alpha]) in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(command_buffer.status(), MTLCommandBufferStatus::Completed);
        assert_eq!(read_texture_to_image(&target_texture).unwrap(), image);
    }

    const UPPER_WINDOW: Size<DevicePixels> = Size {
        width: DevicePixels(160),
        height: DevicePixels(120),
    };

    /// Shapes whose shaders work from a pixel's position: rounded and gradient quads, a
    /// shadow, a dashed border and a wavy underline, all over `content`.
    fn insert_upper_content(scene: &mut Scene, content: Bounds<ScaledPixels>) {
        let mask = ContentMask { bounds: content };
        let inside = |x: f32, y: f32, width: f32, height: f32| Bounds {
            origin: content.origin + gpui::point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(width), ScaledPixels(height)),
        };
        scene.insert_primitive(gpui::Quad {
            bounds: content,
            content_mask: mask,
            background: gpui::linear_gradient(
                30.,
                gpui::linear_color_stop(gpui::red(), 0.),
                gpui::linear_color_stop(gpui::blue(), 1.),
            ),
            ..Default::default()
        });
        scene.insert_primitive(gpui::Shadow {
            order: 0,
            blur_radius: ScaledPixels(4.),
            bounds: inside(6., 6., 20., 14.),
            corner_radii: gpui::Corners::all(ScaledPixels(5.)),
            content_mask: mask,
            color: gpui::black(),
            shape_bounds: inside(6., 6., 20., 14.),
            shape_corner_radii: gpui::Corners::all(ScaledPixels(5.)),
            inset: false.into(),
            pad: 0,
        });
        scene.insert_primitive(gpui::Quad {
            bounds: inside(30., 5., 24., 18.),
            content_mask: mask,
            background: gpui::green().into(),
            border_color: gpui::white(),
            border_style: gpui::BorderStyle::Dashed,
            border_widths: gpui::Edges::all(ScaledPixels(2.)),
            corner_radii: gpui::Corners::all(ScaledPixels(6.)),
            ..Default::default()
        });
        scene.insert_primitive(gpui::Underline {
            order: 0,
            pad: 0,
            bounds: inside(4., 28., 50., 6.),
            content_mask: mask,
            color: gpui::yellow(),
            thickness: ScaledPixels(1.),
            wavy: true.into(),
        });
    }

    /// The window's ground, with the content over it directly or in the upper layer.
    fn upper_scene(content: Bounds<ScaledPixels>, upper: bool) -> Scene {
        let window = Bounds {
            origin: Point::default(),
            size: UPPER_WINDOW.map(|value| ScaledPixels(value.0 as f32)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds: window,
            content_mask: ContentMask { bounds: window },
            background: gpui::hsla(0.6, 0.4, 0.5, 1.).into(),
            ..Default::default()
        });
        if upper {
            let layer = gpui::UpperLayer {
                owner: gpui::EntityId::from(1),
                bounds: content.map(|value| gpui::px(value.0)),
                corner_radius: gpui::px(0.),
                style: 0,
                commit: std::rc::Rc::new(|| {}),
            };
            scene.start_upper(layer, 1.);
        }
        insert_upper_content(&mut scene, content);
        if upper {
            scene.end_upper();
        }
        scene.finish();
        scene
    }

    #[test]
    fn content_in_the_upper_layer_has_the_pixels_it_would_have_in_the_window() -> Result<()> {
        let mut renderer = MetalRenderer::new_headless(Default::default())?;
        for (x, y) in [(0., 0.), (41., 37.), (40.5, 36.25)] {
            let content = Bounds {
                origin: gpui::point(ScaledPixels(x), ScaledPixels(y)),
                size: size(ScaledPixels(60.), ScaledPixels(62.)),
            };
            let direct =
                renderer.render_scene_to_image(&upper_scene(content, false), UPPER_WINDOW)?;
            let upper =
                renderer.render_scene_to_image(&upper_scene(content, true), UPPER_WINDOW)?;
            for (x, y, pixel) in upper.enumerate_pixels() {
                let expected = direct.get_pixel(x, y);
                let far = pixel
                    .0
                    .iter()
                    .zip(expected.0)
                    .any(|(a, b)| a.abs_diff(b) > 2);
                assert!(!far, "{content:?} at {x}, {y}: {pixel:?}, not {expected:?}");
            }
        }
        Ok(())
    }

    /// A window with an upper layer that shows nothing draws, takes and keeps what one
    /// without any does. (Vesper: no popup, no extra GPU work.)
    #[test]
    fn a_frame_without_upper_content_takes_nothing_for_the_upper_layer() -> Result<()> {
        let content = Bounds {
            origin: gpui::point(ScaledPixels(20.), ScaledPixels(20.)),
            size: size(ScaledPixels(60.), ScaledPixels(62.)),
        };
        let mut renderer = MetalRenderer::new(Default::default(), true, false)?;
        renderer.update_drawable_size(UPPER_WINDOW);
        let layer = renderer.renew_upper_layer().unwrap();
        let untouched = layer.drawableSize();
        let takes = |renderer: &MetalRenderer| {
            let upper = &renderer.upper;
            upper.depth_texture.is_some() || upper.memoryless_depth_texture.is_some()
        };
        assert!(renderer.draw_with_resize_extent(&upper_scene(content, false), None));
        assert_eq!(layer.drawableSize(), untouched);
        assert!(!takes(&renderer));
        assert!(renderer.draw_with_resize_extent(&upper_scene(content, true), None));
        assert_eq!(layer.drawableSize(), CGSize::new(60., 62.));
        assert!(takes(&renderer));
        assert!(!layer.isOpaque());
        assert_eq!(layer.maximumDrawableCount(), 2);
        assert!(layer.allowsNextDrawableTimeout());
        // Two targets of two sizes, drawn in turn, remake no depth texture.
        let depth = |renderer: &MetalRenderer| {
            let own = (renderer.memoryless_depth_texture.as_ref())
                .or(renderer.depth_texture.as_ref())
                .map(Retained::as_ptr);
            let upper = (renderer.upper.memoryless_depth_texture.as_ref())
                .or(renderer.upper.depth_texture.as_ref())
                .map(Retained::as_ptr);
            (own, upper)
        };
        let first = depth(&renderer);
        assert!(renderer.draw_with_resize_extent(&upper_scene(content, true), None));
        assert_eq!(depth(&renderer), first);
        // Released, it is an empty layer again.
        let fresh = renderer.renew_upper_layer().unwrap();
        assert!(!std::ptr::eq(&*fresh, &*layer) && !takes(&renderer));
        Ok(())
    }

    /// Both layers present inside a transaction, or neither: a size no drawable can have
    /// leaves the window's own frame unpresented too.
    #[test]
    fn a_frame_presents_both_layers_or_neither() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), true, false)?;
        renderer.update_drawable_size(UPPER_WINDOW);
        let layer = renderer.renew_upper_layer().unwrap();
        renderer.set_presents_with_transaction(true);
        assert!(layer.presentsWithTransaction());
        let epoch = |renderer: &MetalRenderer| renderer.async_presents.state.lock().epoch;
        let at = |width: f32| Bounds {
            origin: gpui::point(ScaledPixels(20.), ScaledPixels(20.)),
            size: size(ScaledPixels(width), ScaledPixels(62.)),
        };
        assert!(!renderer.draw_with_resize_extent(&upper_scene(at(1e6), true), None));
        assert_eq!(epoch(&renderer), 0, "nothing was presented");
        assert!(renderer.draw_with_resize_extent(&upper_scene(at(60.), true), None));
        assert_eq!(epoch(&renderer), 1);
        renderer.set_presents_with_transaction(false);
        assert!(!layer.presentsWithTransaction());
        Ok(())
    }

    /// Keeps the picture it is handed and fills what it may draw to with one colour. It
    /// writes over the pass's global values, as a painter with buffers of its own would.
    #[cfg(target_os = "macos")]
    struct TestPainter {
        color: [f32; 4],
        fails: bool,
        pictures: std::cell::RefCell<
            Vec<(
                Retained<ProtocolObject<dyn MTLBuffer>>,
                usize,
                Bounds<DevicePixels>,
            )>,
        >,
        draws: Cell<usize>,
    }

    #[cfg(target_os = "macos")]
    impl TestPainter {
        fn new(color: [f32; 4], fails: bool) -> std::rc::Rc<Self> {
            std::rc::Rc::new(Self {
                color,
                fails,
                pictures: Default::default(),
                draws: Cell::new(0),
            })
        }

        /// A pixel of the picture handed over in the `index`th call, as RGBA.
        fn seen(&self, index: usize, x: usize, y: usize) -> [u8; 4] {
            let (buffer, width, _) = &self.pictures.borrow()[index];
            // SAFETY: The frame has completed, and the pixel lies within the copied picture.
            let pixel = unsafe {
                let start = buffer.contents().as_ptr().cast::<u8>();
                ptr::read_unaligned(start.add((y * width + x) * 4).cast::<[u8; 4]>())
            };
            [pixel[2], pixel[1], pixel[0], pixel[3]]
        }
    }

    #[cfg(target_os = "macos")]
    impl gpui::OpeningPainter for TestPainter {
        fn prepare(&self, frame: &OpeningFrame) -> Result<()> {
            let (width, height) = (frame.picture.width(), frame.picture.height());
            let buffer = frame
                .command_buffer
                .device()
                .newBufferWithLength_options(
                    width * height * 4,
                    MTLResourceOptions::StorageModeShared,
                )
                .context("allocating the test's copy")?;
            let blit = frame
                .command_buffer
                .blitCommandEncoder()
                .context("creating the test's blit encoder")?;
            // SAFETY: The buffer holds the whole picture at four bytes a pixel.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    frame.picture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize { width, height, depth: 1 },
                    &buffer,
                    0,
                    width * 4,
                    width * height * 4,
                );
            }
            blit.endEncoding();
            self.pictures.borrow_mut().push((buffer, width, frame.clip));
            anyhow::ensure!(!self.fails, "the test's painter fails");
            Ok(())
        }

        fn draw(&self, frame: &OpeningFrame, pass: &ProtocolObject<dyn MTLRenderCommandEncoder>) {
            self.draws.set(self.draws.get() + 1);
            let device = pass.device();
            let library = device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(
                        "using namespace metal;
                         vertex float4 fill_vertex(uint i [[vertex_id]]) {
                           return float4(float2((i << 1) & 2, i & 2) * 2. - 1., 0., 1.);
                         }
                         fragment float4 fill_fragment(constant float4 *color [[buffer(0)]]) {
                           return *color;
                         }",
                    ),
                    None,
                )
                .unwrap();
            let pipeline = build_pipeline_state(
                &device,
                &library,
                "fill",
                "fill_vertex",
                "fill_fragment",
                frame.picture.pixelFormat(),
                true,
            )
            .unwrap();
            pass.setRenderPipelineState(&pipeline);
            let noise = [7f32; 4];
            // SAFETY: Metal copies the values, and the triangle needs no buffers.
            unsafe {
                for slot in [
                    GlobalInputIndex::ViewportSize as usize,
                    GlobalInputIndex::DepthScale as usize,
                ] {
                    pass.setVertexBytes_length_atIndex(
                        NonNull::from(&noise).cast(),
                        mem::size_of_val(&noise),
                        slot,
                    );
                }
                pass.setFragmentBytes_length_atIndex(
                    NonNull::from(&self.color).cast(),
                    mem::size_of_val(&self.color),
                    0,
                );
                pass.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn test_opening(
        bounds: Bounds<ScaledPixels>,
        mask: Bounds<ScaledPixels>,
        painter: &std::rc::Rc<TestPainter>,
    ) -> PaintOpening {
        PaintOpening {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds: mask },
            opacity: 1.,
            painter: painter.clone(),
        }
    }

    #[cfg(target_os = "macos")]
    const RED: [u8; 4] = [255, 0, 0, 255];
    #[cfg(target_os = "macos")]
    const GREEN: [u8; 4] = [0, 255, 0, 255];
    #[cfg(target_os = "macos")]
    const BLUE: [u8; 4] = [0, 0, 255, 255];

    /// The picture has what was painted before the opening and no opaque quad painted after
    /// it, and that quad still covers what the painter drew.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_opening_sees_what_is_below_it_and_nothing_painted_later() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let painter = TestPainter::new([0., 1., 0., 1.], false);
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(optics_test_quad(all, gpui::red()));
        scene.insert_primitive(test_opening(all, all, &painter));
        let left = optics_test_rect(0., 0., 32., 64.);
        scene.insert_primitive(optics_test_quad(left, gpui::blue()));
        scene.pop_layer();
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let viewport = size(DevicePixels(64), DevicePixels(64));
        let image = renderer.render_scene_to_image(&scene, viewport)?;
        assert_eq!(painter.seen(0, 16, 32), RED);
        assert_eq!(painter.seen(0, 48, 32), RED);
        assert_eq!(image.get_pixel(16, 32).0, BLUE);
        assert_eq!(image.get_pixel(48, 32).0, GREEN);

        // The next frame has another size, and so has its picture.
        renderer.render_scene_to_image(&scene, size(DevicePixels(48), DevicePixels(40)))?;
        let pictures = painter.pictures.borrow();
        let widths = pictures.iter().map(|(_, width, _)| *width);
        assert_eq!(widths.collect::<Vec<_>>(), [64, 48]);
        assert_eq!(pictures[1].2.size, size(DevicePixels(48), DevicePixels(40)));
        Ok(())
    }

    /// A painter that draws everywhere reaches its content mask and no further, and what is
    /// painted after it lands in its own place. An opening outside the window isn't called.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_opening_draws_only_inside_its_clip_and_leaves_the_pass_as_it_was() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let (painter, outside) = (
            TestPainter::new([0., 1., 0., 1.], false),
            TestPainter::new([0., 1., 0., 1.], false),
        );
        let mut scene = Scene::default();
        scene.insert_primitive(optics_test_quad(all, gpui::red()));
        scene.insert_primitive(test_opening(
            optics_test_rect(8., 8., 100., 24.),
            optics_test_rect(0., 0., 32., 64.),
            &painter,
        ));
        let beyond = optics_test_rect(70., 0., 20., 20.);
        scene.insert_primitive(test_opening(beyond, beyond, &outside));
        scene.insert_primitive(gpui::Quad {
            corner_radii: gpui::Corners::all(ScaledPixels(2.)),
            ..optics_test_quad(optics_test_rect(40., 40., 16., 16.), gpui::blue())
        });
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
        for (x, y, pixel) in image.enumerate_pixels() {
            if (8..32).contains(&x) && (8..32).contains(&y) {
                assert_eq!(pixel.0, GREEN, "inside, at {x}, {y}");
            } else if !(40..56).contains(&x) || !(40..56).contains(&y) {
                assert_eq!(pixel.0, RED, "outside, at {x}, {y}");
            }
        }
        assert_eq!(image.get_pixel(48, 48).0, BLUE);
        assert!(outside.pictures.borrow().is_empty() && outside.draws.get() == 0);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_second_of_two_openings_in_a_row_sees_what_the_first_drew() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let first = TestPainter::new([0., 1., 0., 1.], false);
        let second = TestPainter::new([0., 0., 1., 1.], false);
        let mut scene = Scene::default();
        scene.insert_primitive(optics_test_quad(all, gpui::red()));
        scene.insert_primitive(test_opening(all, all, &first));
        let right = optics_test_rect(32., 0., 32., 64.);
        scene.insert_primitive(test_opening(right, right, &second));
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
        assert_eq!(first.seen(0, 48, 32), RED);
        assert_eq!(second.seen(0, 48, 32), GREEN);
        assert_eq!(image.get_pixel(16, 32).0, GREEN);
        assert_eq!(image.get_pixel(48, 32).0, BLUE);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_failing_painter_is_left_out_and_the_rest_of_the_frame_is_drawn() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let painter = TestPainter::new([0., 1., 0., 1.], true);
        let mut scene = Scene::default();
        scene.insert_primitive(optics_test_quad(all, gpui::red()));
        scene.insert_primitive(test_opening(all, all, &painter));
        let left = optics_test_rect(0., 0., 32., 64.);
        scene.insert_primitive(optics_test_quad(left, gpui::blue()));
        scene.finish();
        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))?;
        let image =
            renderer.render_scene_to_image(&scene, size(DevicePixels(64), DevicePixels(64)))?;
        assert_eq!(painter.pictures.borrow().len(), 1);
        assert_eq!(painter.draws.get(), 0);
        assert_eq!(image.get_pixel(16, 32).0, BLUE);
        assert_eq!(image.get_pixel(48, 32).0, RED);
        Ok(())
    }

    /// Only a frame with an opening keeps its depth and has a readable drawable.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_frame_without_an_opening_takes_nothing_for_one() -> Result<()> {
        let all = optics_test_rect(0., 0., 64., 64.);
        let mut plain = Scene::default();
        plain.insert_primitive(optics_test_quad(all, gpui::red()));
        plain.finish();
        let mut opened = Scene::default();
        let painter = TestPainter::new([0., 1., 0., 1.], false);
        opened.insert_primitive(test_opening(all, all, &painter));
        opened.finish();
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        let layer = renderer.layer.clone().context("the renderer's layer")?;
        for (scene, readable) in [(&plain, false), (&opened, true), (&plain, false)] {
            renderer.configure_glass_drawable(scene, &layer);
            assert_eq!(layer.framebufferOnly(), !readable);
        }
        let viewport = size(DevicePixels(64), DevicePixels(64));
        renderer.render_scene_to_image(&plain, viewport)?;
        let kept = |renderer: &MetalRenderer| renderer.depth_texture.is_some();
        assert_eq!(kept(&renderer), !renderer.is_apple_gpu);
        renderer.render_scene_to_image(&opened, viewport)?;
        assert!(kept(&renderer));
        Ok(())
    }
}
