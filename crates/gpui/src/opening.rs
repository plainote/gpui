use crate::{
    Bounds, ContentMask, DevicePixels, DrawOrder, Pixels, Primitive, ScaledPixels, Window,
};
use std::{fmt, rc::Rc};

/// An app's own GPU drawing at one place in a window's drawing order.
///
/// At an opening the renderer ends its pass, calls [`Self::prepare`], begins the next pass
/// and calls [`Self::draw`] inside it. Two steps, because a pass of the app's own on the
/// window's texture would load and store the whole window once more.
///
/// A painter owns its GPU objects. It makes them in `prepare`, and again when the command
/// buffer's device or the size it needs is another one. Only macOS calls painters today.
#[cfg_attr(not(target_os = "macos"), allow(unused))]
pub trait OpeningPainter {
    /// Encodes copies, and passes into the painter's own textures, while no pass is open.
    /// Everything that can fail belongs here: after an error the renderer logs it, leaves
    /// out `draw`, and draws the rest of the frame.
    ///
    /// Must end each encoder it makes, and must not commit, present or wait for the command
    /// buffer, write to the picture, or read the picture's pixels back to the CPU.
    #[cfg(target_os = "macos")]
    fn prepare(&self, frame: &OpeningFrame) -> anyhow::Result<()>;

    /// Draws in the window's pass, cut to [`OpeningFrame::clip`]. The pipeline needs the
    /// picture's pixel format and [`OpeningFrame::depth_format`].
    ///
    /// The viewport is the whole window at the opening's own depth. Leave it, the scissor and
    /// the depth state alone, and put back any other state that isn't a pipeline, a buffer,
    /// bytes or a texture.
    #[cfg(target_os = "macos")]
    fn draw(
        &self,
        frame: &OpeningFrame,
        pass: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
    );
}

/// What a painter is handed, for the length of the call.
#[cfg(target_os = "macos")]
pub struct OpeningFrame<'a> {
    /// The frame's command buffer.
    pub command_buffer: &'a objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    /// The window's own texture, holding all that was painted before the opening and nothing
    /// painted after it. In `draw` it is the pass's target, so it can't be read there.
    pub picture: &'a objc2::runtime::ProtocolObject<dyn objc2_metal::MTLTexture>,
    /// The format of the window's depth attachment.
    pub depth_format: objc2_metal::MTLPixelFormat,
    /// The opening's place in the picture.
    pub bounds: Bounds<DevicePixels>,
    /// The part of `bounds` that may be drawn to. It lies within the picture.
    pub clip: Bounds<DevicePixels>,
    /// The opacity of the element that painted the opening. The painter applies it.
    pub opacity: f32,
}

/// An opening in a scene.
#[derive(Clone)]
#[expect(missing_docs)]
pub struct PaintOpening {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub opacity: f32,
    pub painter: Rc<dyn OpeningPainter>,
}

impl fmt::Debug for PaintOpening {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PaintOpening")
            .field("order", &self.order)
            .field("bounds", &self.bounds)
            .finish_non_exhaustive()
    }
}

impl From<PaintOpening> for Primitive {
    fn from(opening: PaintOpening) -> Self {
        Primitive::Opening(opening)
    }
}

impl Window {
    /// Calls `painter` at this place in the window's drawing order, with everything painted
    /// so far drawn and nothing painted later. It asks for no frame of its own.
    ///
    /// This method should only be called as part of the paint phase of element drawing.
    pub fn paint_opening(&mut self, bounds: Bounds<Pixels>, painter: Rc<dyn OpeningPainter>) {
        self.invalidator.debug_assert_paint();
        let opening = PaintOpening {
            order: 0,
            bounds: self.snap_bounds(bounds),
            content_mask: self.snapped_content_mask(),
            opacity: self.element_opacity(),
            painter,
        };
        self.next_frame.scene.insert_primitive(opening);
    }
}
