// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, DevicePixels, Edges,
    EntityId, HitboxId, Hsla, NativeViewId, Path, PathTiles, Pixels, Point, Radians, ScaledPixels,
    Size, TimedTransformation, UpperLayer, bounds_tree::BoundsTree,
};
use smallvec::SmallVec;
use std::{
    collections::VecDeque, fmt::Debug, iter::Peekable, ops::Range, rc::Rc, slice, time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether the layer must preserve paint order around a native view or glass.
    has_compositing_boundary: bool,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree,
    draw_order_offset: DrawOrder,
    glass_order: Option<DrawOrder>,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    animations: Vec<SpriteAnimation>,
    pub glass: Vec<Glass>,
    upper: Option<UpperContent>,
    /// Subtracted from every primitive, for the scene of an upper layer's own target.
    origin: Point<ScaledPixels>,
}

/// What a frame puts in the window's upper layer. For one window with two layers of glass,
/// only: see `window/upper_layer.rs`.
#[doc(hidden)]
pub enum UpperContent {
    Painted(Box<PaintedUpper>),
    /// The layer keeps what it shows of this owner's.
    Held(EntityId),
}

#[doc(hidden)]
pub struct PaintedUpper {
    pub layer: UpperLayer,
    /// The layer's own target, in the window.
    pub bounds: Bounds<DevicePixels>,
    /// What is drawn there, in the target's own coordinates: shaders place shapes by a
    /// pixel's position in its target.
    pub scene: Scene,
    open: bool,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.paint_operations.clear();
        self.primitive_bounds.clear();
        self.draw_order_offset = 0;
        self.glass_order = None;
        self.layer_stack.clear();
        self.layers.clear();
        self.paths.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.native_views.clear();
        self.animations.clear();
        self.glass.clear();
        self.upper = None;
    }

    #[doc(hidden)]
    pub fn upper(&self) -> Option<&UpperContent> {
        self.upper.as_ref()
    }

    #[doc(hidden)]
    pub fn painted_upper(&self) -> Option<&PaintedUpper> {
        match &self.upper {
            Some(UpperContent::Painted(painted)) if !painted.bounds.is_empty() => Some(painted),
            _ => None,
        }
    }

    fn open_upper(&mut self) -> Option<&mut Scene> {
        match &mut self.upper {
            Some(UpperContent::Painted(painted)) if painted.open => Some(&mut painted.scene),
            _ => None,
        }
    }

    /// Until [`Self::end_upper`], what is inserted goes to the upper layer's scene. The mark
    /// is a paint operation, so a view that is reused replays it.
    #[doc(hidden)]
    pub fn start_upper(&mut self, layer: UpperLayer, scale_factor: f32) {
        debug_assert!(self.upper.is_none(), "one upper layer a frame");
        let bounds = crate::window::device_bounds(layer.bounds, scale_factor);
        self.paint_operations
            .push(PaintOperation::StartUpper(layer.clone(), scale_factor));
        self.upper = Some(UpperContent::Painted(Box::new(PaintedUpper {
            layer,
            bounds,
            scene: Scene {
                origin: bounds.origin.map(|at| ScaledPixels(at.0 as f32)),
                ..Scene::default()
            },
            open: true,
        })));
    }

    #[doc(hidden)]
    pub fn end_upper(&mut self) {
        if let Some(UpperContent::Painted(painted)) = &mut self.upper {
            painted.open = false;
        }
        self.paint_operations.push(PaintOperation::EndUpper);
    }

    pub(crate) fn hold_upper(&mut self, owner: EntityId) {
        debug_assert!(self.upper.is_none(), "one upper layer a frame");
        self.upper = Some(UpperContent::Held(owner));
        self.paint_operations.push(PaintOperation::HoldUpper(owner));
    }

    /// Inserts a sprite that [`Self::advance_animations`] keeps moving. The
    /// sprite's color is taken as its color before the animation's alpha.
    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        animation.upper = self.open_upper().is_some();
        if self.try_insert_primitive(sprite.into()) {
            self.animations.push(animation);
        }
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let (sprites, origin) = match &mut self.upper {
                Some(UpperContent::Painted(painted)) if animation.upper => {
                    let scene = &mut painted.scene;
                    (&mut scene.monochrome_sprites, scene.origin)
                }
                _ => (&mut self.monochrome_sprites, self.origin),
            };
            let Some(sprite) = sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose
                .into_matrix(animation.center, animation.scale_factor)
                .within(origin);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self) {
        if let Some(upper) = self.open_upper() {
            upper.push_layer();
            self.paint_operations.push(PaintOperation::StartLayer);
            return;
        }
        self.layer_stack.push(self.layers.len());
        self.layers.push_back(Layer {
            primitives: SmallVec::new(),
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            has_compositing_boundary: false,
        });
        self.paint_operations.push(PaintOperation::StartLayer);
    }

    pub fn pop_layer(&mut self) {
        if let Some(upper) = self.open_upper() {
            upper.pop_layer();
            self.paint_operations.push(PaintOperation::EndLayer);
            return;
        }
        self.layer_stack.pop();
        if self.layer_stack.is_empty() {
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer);
            }
        }
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    fn insert_layer(&mut self, layer: Layer) {
        if layer.primitives.is_empty() {
            return;
        }
        if layer.has_compositing_boundary {
            self.insert_layer_around_compositing_boundaries(layer);
            return;
        }
        let order = self.assign_order(layer.bounds, layer.max_kind, layer.max_shared_kind);
        for index in layer.primitives.into_iter().flatten() {
            if let PaintOperation::Primitive(primitive) = &self.paint_operations[index] {
                let primitive = primitive.clone();
                self.push_primitive(primitive, order);
            }
        }
    }

    /// Inserts a layer containing native views or glass.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what was drawn before it, and glass samples those pixels.
    /// Split the layer around each of these primitives to preserve that ordering.
    fn insert_layer_around_compositing_boundaries(&mut self, layer: Layer) {
        let mut part = SmallVec::<[usize; 8]>::new();
        for index in layer.primitives.into_iter().flatten() {
            let PaintOperation::Primitive(primitive) = &self.paint_operations[index] else {
                continue;
            };
            let kind = primitive.kind();
            if matches!(kind, PrimitiveKind::NativeView | PrimitiveKind::Glass) {
                let primitive = primitive.clone();
                self.insert_layer_part(&part);
                part.clear();
                let order =
                    self.assign_order(primitive.clipped_bounds(), kind, kind.max_shared_kind());
                self.push_primitive(primitive, order);
            } else {
                part.push(index);
            }
        }
        self.insert_layer_part(&part);
    }

    fn insert_layer_part(&mut self, indices: &[usize]) {
        let mut bounds: Option<Bounds<ScaledPixels>> = None;
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for &index in indices {
            if let PaintOperation::Primitive(primitive) = &self.paint_operations[index] {
                let kind = primitive.kind();
                let clipped = primitive.clipped_bounds();
                bounds = Some(bounds.map_or(clipped, |bounds| bounds.join(&clipped)));
                max_kind = max_kind.max(kind);
                max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
            }
        }
        if let Some(bounds) = bounds {
            let order = self.assign_order(bounds, max_kind, max_shared_kind);
            for &index in indices {
                if let PaintOperation::Primitive(primitive) = &self.paint_operations[index] {
                    self.push_primitive(primitive.clone(), order);
                }
            }
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(primitive.into());
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    fn try_insert_primitive(&mut self, primitive: Primitive) -> bool {
        let clipped_bounds = primitive.clipped_bounds();
        if clipped_bounds.is_empty() {
            return false;
        }
        if let Some(upper) = self.open_upper() {
            upper.try_insert_primitive(primitive.clone());
            self.paint_operations
                .push(PaintOperation::Primitive(primitive));
            return true;
        }
        debug_assert!(
            !self.painted_upper().is_some_and(|upper| {
                let above = upper.bounds.map(|value| ScaledPixels(value.0 as f32));
                above.intersects(&clipped_bounds)
            }),
            "painted over the upper layer's bounds after it, so under it: {clipped_bounds:?}"
        );

        let kind = primitive.kind();
        if let Some(&layer) = self.layer_stack.last()
            && let Some(layer) = self.layers.get_mut(layer)
        {
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_compositing_boundary |=
                matches!(kind, PrimitiveKind::NativeView | PrimitiveKind::Glass);
            let index = self.paint_operations.len();
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self.assign_order(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(primitive.clone(), order);
        }
        self.paint_operations
            .push(PaintOperation::Primitive(primitive));
        true
    }

    fn assign_order(
        &mut self,
        bounds: Bounds<ScaledPixels>,
        kind: PrimitiveKind,
        max_shared_kind: PrimitiveKind,
    ) -> DrawOrder {
        // A backdrop reads beyond the glass's bounds. Keep earlier and later
        // draws on their own sides of it, even when their bounds don't overlap.
        // Consecutive glass shapes share one order and one backdrop.
        if kind == PrimitiveKind::Glass {
            let order = self.draw_order_offset + self.primitive_bounds.max_order();
            self.glass_order = Some(order);
            return order;
        }
        if let Some(glass_order) = self.glass_order.take() {
            self.draw_order_offset = glass_order;
            self.primitive_bounds.clear();
        }
        self.draw_order_offset + self.primitive_bounds.insert(bounds, kind, max_shared_kind)
    }

    fn push_primitive(&mut self, mut primitive: Primitive, order: DrawOrder) {
        if self.origin != Point::default() {
            primitive.move_within(self.origin);
        }
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..quad }),
            Primitive::Path(mut path) => {
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => {
                self.underlines.push(Underline { order, ..underline })
            }
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..sprite }),
            Primitive::Surface(mut surface) => {
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..native_view
            }),
            Primitive::Glass(glass) => self.glass.push(Glass { order, ..glass }),
        }
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        for operation in &prev_scene.paint_operations[range] {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    // Animation ids index the scene they were inserted into.
                    if let Primitive::MonochromeSprite(sprite) = primitive
                        && let Some(animation) =
                            prev_scene.animations.get(sprite.animation.0 as usize)
                    {
                        self.insert_animated_sprite(*sprite, *animation);
                    } else {
                        self.insert_primitive(primitive.clone());
                    }
                }
                PaintOperation::StartLayer => self.push_layer(),
                PaintOperation::EndLayer => self.pop_layer(),
                PaintOperation::StartUpper(layer, scale_factor) => {
                    self.start_upper(layer.clone(), *scale_factor)
                }
                PaintOperation::EndUpper => self.end_upper(),
                PaintOperation::HoldUpper(owner) => self.hold_upper(*owner),
            }
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        let keys = &mut Vec::new();
        sort_in_place(&mut self.shadows, keys, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.quads, keys, |quad| (quad.order, 0));
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, keys, |underline| (underline.order, 0));
        sort_in_place(&mut self.monochrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.glass.sort_by_key(|glass| glass.order);
        self.keep_first_painted_native_views();
        if let Some(UpperContent::Painted(painted)) = &mut self.upper {
            debug_assert!(!painted.open, "unbalanced upper layer");
            debug_assert!(
                painted.scene.native_views.is_empty(),
                "a native view is under the window's content, never in its upper layer"
            );
            painted.scene.finish();
            for (index, sprite) in painted.scene.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }

        // Sorting moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let mut first_painted: Vec<(NativeViewId, HitboxId)> = Vec::new();
        for operation in &self.paint_operations {
            if let PaintOperation::Primitive(Primitive::NativeView(native_view)) = operation
                && !first_painted.iter().any(|(id, _)| *id == native_view.id)
            {
                first_painted.push((native_view.id, native_view.hitbox_id));
            }
        }
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    /// Quad instances in batch order for renderers that draw glass as a tint.
    #[doc(hidden)]
    pub fn quads_with_glass_tint(&self) -> std::borrow::Cow<'_, [Quad]> {
        if self.glass.is_empty() {
            return std::borrow::Cow::Borrowed(&self.quads);
        }
        let mut quads = Vec::with_capacity(self.quads.len() + self.glass.len());
        let mut remaining = self.quads.as_slice();
        for glass in &self.glass {
            let before = remaining.partition_point(|quad| quad.order <= glass.order);
            quads.extend_from_slice(&remaining[..before]);
            remaining = &remaining[before..];
            quads.push(Quad {
                order: glass.order,
                border_style: BorderStyle::default(),
                bounds: glass.bounds,
                content_mask: glass.content_mask,
                background: glass.tint.into(),
                border_color: Hsla::default(),
                corner_radii: Corners::default(),
                border_widths: Edges::default(),
            });
        }
        quads.extend_from_slice(remaining);
        std::borrow::Cow::Owned(quads)
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        self.batches_impl(None, true)
    }

    /// Batches for the shared blur pyramid and hub unions. Pass no viewport to draw
    /// flat tints in the same order without tracking backdrop reuse.
    pub fn batches_with_glass_viewport(
        &self,
        viewport: Option<Size<DevicePixels>>,
    ) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        self.batches_impl(viewport, viewport.is_some())
    }

    /// Batches for callers that only need draw order, such as flat-tint renderers.
    pub fn batches_without_glass_reuse(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        self.batches_impl(None, false)
    }

    fn batches_impl(
        &self,
        glass_viewport: Option<Size<DevicePixels>>,
        track_glass_reuse: bool,
    ) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            native_views_start: 0,
            native_views_iter: self.native_views.iter().peekable(),
            glass_start: 0,
            glass_iter: self.glass.iter().peekable(),
            scene: self,
            glass_viewport,
            track_glass_reuse,
            glass_blur_radius: None,
            blurred: false,
            drawn: Vec::new(),
        }
    }
}

/// Sorts small `(key, index)` pairs instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does, because the index is part of what is sorted.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    keys: &mut Vec<(u64, u32)>,
    key: impl Fn(&T) -> (u32, u32),
) {
    if primitives.is_sorted_by_key(&key) {
        return;
    }
    keys.clear();
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        ((major as u64) << 32 | minor as u64, index as u32)
    }));
    keys.sort_unstable();

    // `keys[target].1` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if keys[start].1 as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = keys[target].1 as usize;
            keys[target].1 = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    NativeView,
    Glass,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind => kind,
        }
    }
}

pub(crate) enum PaintOperation {
    Primitive(Primitive),
    StartLayer,
    EndLayer,
    StartUpper(UpperLayer, f32),
    EndUpper,
    HoldUpper(EntityId),
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
    Glass(Glass),
}

#[expect(missing_docs)]
impl Primitive {
    pub(crate) fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
            Primitive::Glass(_) => PrimitiveKind::Glass,
        }
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
            Primitive::Glass(glass) => &glass.bounds,
        }
    }

    /// Its place in a target that starts at `origin`.
    fn move_within(&mut self, origin: Point<ScaledPixels>) {
        let (bounds, mask) = match self {
            Primitive::Shadow(shadow) => {
                shadow.shape_bounds.origin -= origin;
                (&mut shadow.bounds, &mut shadow.content_mask)
            }
            Primitive::Quad(quad) => (&mut quad.bounds, &mut quad.content_mask),
            Primitive::Path(path) => {
                path.origin = origin;
                (&mut path.bounds, &mut path.paint.content_mask)
            }
            Primitive::Underline(underline) => (&mut underline.bounds, &mut underline.content_mask),
            Primitive::MonochromeSprite(sprite) => {
                sprite.transformation = sprite.transformation.within(origin);
                (&mut sprite.bounds, &mut sprite.content_mask)
            }
            Primitive::SubpixelSprite(sprite) => {
                sprite.transformation = sprite.transformation.within(origin);
                (&mut sprite.bounds, &mut sprite.content_mask)
            }
            Primitive::PolychromeSprite(sprite) => (&mut sprite.bounds, &mut sprite.content_mask),
            Primitive::Surface(surface) => (&mut surface.bounds, &mut surface.content_mask),
            Primitive::NativeView(view) => (&mut view.bounds, &mut view.content_mask),
            Primitive::Glass(glass) => (&mut glass.bounds, &mut glass.content_mask),
        };
        bounds.origin -= origin;
        mask.bounds.origin -= origin;
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            _ => TransformationMatrix::unit(),
        }
    }

    fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.transformation()
            .transform_bounds(*self.bounds())
            .intersect(&self.content_mask().bounds)
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
            Primitive::Glass(glass) => &glass.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    native_views_start: usize,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
    glass_start: usize,
    glass_iter: Peekable<slice::Iter<'a, Glass>>,
    scene: &'a Scene,
    glass_viewport: Option<Size<DevicePixels>>,
    glass_blur_radius: Option<ScaledPixels>,
    track_glass_reuse: bool,
    /// Whether an earlier batch established a blur checkpoint.
    blurred: bool,
    /// What has been drawn since that checkpoint, while glass is still to come.
    drawn: Vec<Bounds<ScaledPixels>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    /// Reuse the pyramid if no intervening draw intersects the sampling footprint.
    fn next(&mut self) -> Option<Self::Item> {
        let batch = self.next_batch()?;
        if !self.track_glass_reuse {
            return Some(batch);
        }
        let scene = self.scene;
        let visible = |bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
            bounds.intersect(&mask.bounds)
        };
        let transformed =
            |bounds, transformation: TransformationMatrix, mask: &ContentMask<ScaledPixels>| {
                visible(&transformation.transform_bounds(bounds), mask)
            };
        match batch {
            PrimitiveBatch::Glass { range, .. } => {
                let glass = &scene.glass[range.clone()];
                let blur_radius = *self
                    .glass_blur_radius
                    .get_or_insert_with(|| glass_blur_radius(self.glass_viewport));
                let standalone_members = if self.glass_viewport.is_none() {
                    glass
                } else {
                    &[]
                };
                let writes = || {
                    Glass::visible_shapes(glass).chain(
                        // Other backends can draw the members independently.
                        standalone_members.iter().filter_map(|shape| {
                            if shape.group() == 0 {
                                return None;
                            }
                            let bounds = visible(&shape.bounds, &shape.content_mask);
                            (!bounds.is_empty()).then_some((shape, bounds))
                        }),
                    )
                };
                let blur = !self.blurred
                    || writes().any(|(shape, bounds)| {
                        let footprint = bounds.dilate(blur_radius + shape.refraction_radius());
                        self.drawn.iter().any(|drawn| drawn.intersects(&footprint))
                    });
                if blur {
                    self.blurred = true;
                    self.drawn.clear();
                }
                if self.glass_iter.peek().is_some() {
                    self.drawn.extend(writes().map(|(_, bounds)| bounds));
                }
                Some(PrimitiveBatch::Glass { range, blur })
            }
            batch => {
                if self.blurred && self.glass_iter.peek().is_some() {
                    let drawn = &mut self.drawn;
                    match &batch {
                        PrimitiveBatch::Shadows(range) => {
                            drawn.extend(scene.shadows[range.clone()].iter().map(|s| {
                                visible(&s.bounds.dilate(s.blur_radius * 3.), &s.content_mask)
                            }))
                        }
                        PrimitiveBatch::Quads(range) => drawn.extend(
                            scene.quads[range.clone()]
                                .iter()
                                .map(|q| visible(&q.bounds, &q.content_mask)),
                        ),
                        PrimitiveBatch::Paths(range) => drawn.extend(
                            scene.paths[range.clone()]
                                .iter()
                                .map(|p| visible(&p.bounds, &p.paint.content_mask)),
                        ),
                        PrimitiveBatch::Underlines(range) => drawn.extend(
                            scene.underlines[range.clone()]
                                .iter()
                                .map(|u| visible(&u.bounds, &u.content_mask)),
                        ),
                        PrimitiveBatch::MonochromeSprites { range, .. } => drawn.extend(
                            scene.monochrome_sprites[range.clone()]
                                .iter()
                                .map(|s| transformed(s.bounds, s.transformation, &s.content_mask)),
                        ),
                        PrimitiveBatch::SubpixelSprites { range, .. } => drawn.extend(
                            scene.subpixel_sprites[range.clone()]
                                .iter()
                                .map(|s| transformed(s.bounds, s.transformation, &s.content_mask)),
                        ),
                        PrimitiveBatch::PolychromeSprites { range, .. } => drawn.extend(
                            scene.polychrome_sprites[range.clone()]
                                .iter()
                                .map(|s| visible(&s.bounds, &s.content_mask)),
                        ),
                        PrimitiveBatch::Surfaces(range) => drawn.extend(
                            scene.surfaces[range.clone()]
                                .iter()
                                .map(|s| visible(&s.bounds, &s.content_mask)),
                        ),
                        PrimitiveBatch::NativeViews(range) => drawn.extend(
                            scene.native_views[range.clone()]
                                .iter()
                                .map(|v| visible(&v.bounds, &v.content_mask)),
                        ),
                        PrimitiveBatch::Glass { .. } => {}
                    }
                }
                Some(batch)
            }
        }
    }
}

impl BatchIterator<'_> {
    fn next_batch(&mut self) -> Option<PrimitiveBatch> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (
                self.paths_iter.peek().map(|path| path.order),
                PrimitiveKind::Path,
            ),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.native_views_iter
                    .peek()
                    .map(|native_view| native_view.order),
                PrimitiveKind::NativeView,
            ),
        ];
        let sort_key =
            |(order, kind): &(Option<DrawOrder>, PrimitiveKind)| (order.unwrap_or(u32::MAX), *kind);
        orders_and_kinds.sort_by_key(sort_key);

        let mut first = orders_and_kinds[0];
        let mut second = orders_and_kinds[1];
        if let Some(glass) = self.glass_iter.peek() {
            let candidate = (Some(glass.order), PrimitiveKind::Glass);
            if first.0.is_none() || sort_key(&candidate) < sort_key(&first) {
                second = first;
                first = candidate;
            } else if sort_key(&candidate) < sort_key(&second) {
                second = candidate;
            }
        }
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::NativeView => {
                let native_views_start = self.native_views_start;
                let mut native_views_end = native_views_start + 1;
                self.native_views_iter.next();
                while self
                    .native_views_iter
                    .next_if(|native_view| (native_view.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    native_views_end += 1;
                }
                self.native_views_start = native_views_end;
                Some(PrimitiveBatch::NativeViews(
                    native_views_start..native_views_end,
                ))
            }
            PrimitiveKind::Glass => {
                // One batch per run of glass: the renderer blurs what is below
                // it once and draws every shape in the batch from that blur.
                let glass_start = self.glass_start;
                let mut glass_end = glass_start + 1;
                self.glass_iter.next();
                while self
                    .glass_iter
                    .next_if(|glass| (glass.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    glass_end += 1;
                }
                self.glass_start = glass_end;
                Some(PrimitiveBatch::Glass {
                    range: glass_start..glass_end,
                    blur: true,
                })
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
    /// Glass shapes and whether pixels drawn since the last blur require a fresh pyramid.
    Glass {
        range: Range<usize>,
        blur: bool,
    },
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
            Self::Glass { range, blur } => format!("glass ({}, blur: {blur})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// The same transformation of positions counted from `origin`.
    pub(crate) fn within(self, origin: Point<ScaledPixels>) -> Self {
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [x, y] = self.translation;
        let (at_x, at_y) = (origin.x.0, origin.y.0);
        Self {
            rotation_scale: self.rotation_scale,
            // Written so that a transformation that only moves stays exact.
            translation: [
                x + (xx - 1.) * at_x + xy * at_y,
                y + yx * at_x + (yy - 1.) * at_y,
            ],
        }
    }

    /// The smallest bounds that contain `bounds` once it is transformed.
    pub(crate) fn transform_bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        if *self == Self::unit() {
            return bounds;
        }
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [translate_x, translate_y] = self.translation;
        let corners = [
            bounds.origin,
            bounds.top_right(),
            bounds.bottom_left(),
            bounds.bottom_right(),
        ]
        .map(|corner| {
            Point::new(
                ScaledPixels(xx * corner.x.0 + xy * corner.y.0 + translate_x),
                ScaledPixels(yx * corner.x.0 + yy * corner.y.0 + translate_y),
            )
        });
        let [first, rest @ ..] = corners;
        let top_left = rest.iter().fold(first, |min, corner| min.min(corner));
        let bottom_right = rest.iter().fold(first, |max, corner| max.max(corner));
        Bounds::from_corners(top_left, bottom_right)
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
    /// The sprite is in the upper layer's scene.
    upper: bool,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
            upper: false,
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

/// A rounded shape that refracts and frosts whatever the scene drew beneath it.
///
/// Renderers without a glass pass draw it as a flat tint.
#[derive(Debug, Copy, Clone)]
#[repr(C)]
pub struct Glass {
    /// Set by the scene.
    pub order: DrawOrder,
    /// Packs the fusion group in the low byte and its distance in sixteenths of a pixel above it.
    pub pad: u32,
    /// Shape bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// Clip rectangle, in device pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// One radius for all corners; half the height makes a capsule.
    pub corner_radius: ScaledPixels,
    /// Width of the bent band along the edge, in device pixels.
    pub bezel: ScaledPixels,
    /// How far the edge band shifts what it samples, in device pixels.
    pub refraction: ScaledPixels,
    /// Rim highlight strength, 0 to 1.
    pub rim: f32,
    /// Tint mixed over the blurred content; alpha is the mix amount.
    pub tint: Hsla,
    /// Colour fringe along the edge, as a fraction of `refraction` (0 to 1).
    pub dispersion: f32,
    /// How frosted the glass is: 0 samples a lightly blurred frame, 1 the full blur.
    pub frost: f32,
    /// The first word stores the element's transparency as f32 bits.
    /// The remaining word is reserved for GPU instance data.
    pub pad2: [u32; 2],
    /// The tone, blur, rim, corner and lens terms (patch 0014). The default draws
    /// as before it.
    pub optics: GlassOptics,
}

/// A glass shape's tone, blur radius, rim, corners and lens profile, in device pixels.
///
/// A renderer draws a term only when its bit in `terms` is set, and draws the
/// expression it drew before otherwise, so `GlassOptics::default()` changes no pixel.
/// [`GlassOptics::with_terms`] sets each bit whose parameters differ from the default.
#[derive(Debug, Copy, Clone, PartialEq)]
#[repr(C)]
pub struct GlassOptics {
    /// Saturation of the backdrop seen through the glass; 1 leaves it.
    pub saturation: f32,
    /// The backdrop's brightness is mapped into `range_low..range_high`.
    pub range_low: f32,
    /// See `range_low`.
    pub range_high: f32,
    /// Blur radius in device pixels; below zero, `Glass::frost` chooses the blur.
    pub blur_radius: f32,
    /// The share of the body's blur at the outline, falling to it across the bezel.
    pub rim_blur: f32,
    /// Width of the rim's bright band inside the outline, in device pixels.
    pub rim_width: f32,
    /// The share of the rim lit all round.
    pub rim_base: f32,
    /// The rim's strength on the side facing the light.
    pub rim_key: f32,
    /// The rim's strength on the side away from the light.
    pub rim_fill: f32,
    /// A soft glow inside the bezel on the side facing the light.
    pub rim_glow: f32,
    /// A dark line just inside the rim, 0 to 1, scaled by the rim's strength.
    pub rim_dark: f32,
    /// Direction towards the light, in device space (y down); need not be unit length.
    pub light_x: f32,
    /// See `light_x`.
    pub light_y: f32,
    /// 0 draws circular corners; 1 draws continuous corners, a superellipse of extent
    /// 1.35 times the radius and exponent 2.83, where the shape has room.
    pub corner_smoothing: f32,
    /// The edge lens' profile: bend = 1 - (1 - edge^p)^(1/p). 2 is a quarter circle.
    pub lens_profile: f32,
    /// `GLASS_TERM_*` bits: the terms a renderer draws.
    pub terms: u32,
}

/// `GlassOptics::terms`: map brightness into a range and change saturation.
pub const GLASS_TERM_TONE: u32 = 1;
/// `GlassOptics::terms`: blur by `blur_radius`, or less at the rim.
pub const GLASS_TERM_BLUR: u32 = 2;
/// `GlassOptics::terms`: the rim from its width, shares, lights and dark line.
pub const GLASS_TERM_RIM: u32 = 4;
/// `GlassOptics::terms`: continuous corners.
pub const GLASS_TERM_CORNERS: u32 = 8;
/// `GlassOptics::terms`: a lens profile other than the quarter circle.
pub const GLASS_TERM_LENS: u32 = 16;
/// The rim's width before patch 0014, in device pixels at any scale.
pub const GLASS_RIM_WIDTH: f32 = 1.5;
/// The nominal blur radius, in device pixels, of the four pyramid levels a glass
/// shape can sample by radius: the first downsample (half size), the second and
/// third, and the full blur. To be measured against a system glass view.
pub const GLASS_LEVEL_RADII: [f32; 4] = [1., 2., 4., 16.];

impl Default for GlassOptics {
    fn default() -> Self {
        Self {
            saturation: 1.,
            range_low: 0.,
            range_high: 1.,
            blur_radius: -1.,
            rim_blur: 1.,
            rim_width: GLASS_RIM_WIDTH,
            rim_base: 0.25,
            rim_key: 0.5,
            rim_fill: 0.5,
            rim_glow: 0.18,
            rim_dark: 0.,
            light_x: -0.45,
            light_y: -1.,
            corner_smoothing: 0.,
            lens_profile: 2.,
            terms: 0,
        }
    }
}

impl GlassOptics {
    /// These parameters with each term's bit set when they differ from the default.
    pub fn with_terms(self) -> Self {
        let d = Self::default();
        let mut terms = 0;
        if (self.saturation, self.range_low, self.range_high)
            != (d.saturation, d.range_low, d.range_high)
        {
            terms |= GLASS_TERM_TONE;
        }
        if self.blur_radius >= 0. || self.rim_blur != d.rim_blur {
            terms |= GLASS_TERM_BLUR;
        }
        let rim = |o: &Self| {
            [
                o.rim_width,
                o.rim_base,
                o.rim_key,
                o.rim_fill,
                o.rim_glow,
                o.rim_dark,
                o.light_x,
                o.light_y,
            ]
        };
        if rim(&self) != rim(&d) {
            terms |= GLASS_TERM_RIM;
        }
        if self.corner_smoothing > 0. {
            terms |= GLASS_TERM_CORNERS;
        }
        if self.lens_profile != d.lens_profile {
            terms |= GLASS_TERM_LENS;
        }
        Self { terms, ..self }
    }

    /// The lower and upper pyramid levels (indices into [`GLASS_LEVEL_RADII`]) a
    /// blur `radius` in device pixels samples, and the upper level's share. The
    /// shaders compute the same.
    pub fn blur_levels(radius: f32) -> (usize, usize, f32) {
        let level = radius.max(1.).log2().clamp(0., 4.);
        if level < 1. {
            (0, 1, level)
        } else if level < 2. {
            (1, 2, level - 1.)
        } else {
            (2, 3, (level - 2.) / 2.)
        }
    }
}

/// Downsampling reaches half a destination texel on each axis.
pub const GLASS_DOWN_TAP_RADIUS: f32 = 0.5;
/// Upsampling reaches one destination texel on each axis.
pub const GLASS_UP_TAP_RADIUS: f32 = 1.0;
/// Conservative maximum bulge of the circular smooth union per unit of fusion distance.
pub const GLASS_FUSION_GROWTH: f32 = 0.3;
/// Additional room for the coverage ramp of a fused shape.
pub const GLASS_FUSION_PADDING: f32 = 2.0;
/// Fixed-point scale of the packed fusion distance.
pub const GLASS_FUSION_SCALE: f32 = 16.0;

/// One pass of the Metal pyramid, with its target size divisor.
#[derive(Clone, Copy)]
pub enum GlassBlurPass {
    /// Read the preceding larger texture.
    Downsample(i32),
    /// Read the preceding smaller texture.
    Upsample(i32),
}

/// The Metal pyramid in execution order.
pub const GLASS_BLUR_PASSES: [GlassBlurPass; 7] = [
    GlassBlurPass::Downsample(2),
    GlassBlurPass::Downsample(4),
    GlassBlurPass::Downsample(8),
    GlassBlurPass::Downsample(16),
    GlassBlurPass::Upsample(8),
    GlassBlurPass::Upsample(4),
    GlassBlurPass::Upsample(2),
];

impl GlassBlurPass {
    fn divisor(self) -> i32 {
        match self {
            Self::Downsample(divisor) | Self::Upsample(divisor) => divisor,
        }
    }

    /// The pass's texture size for this drawable.
    pub fn target_size(self, viewport: Size<DevicePixels>) -> Size<DevicePixels> {
        let divisor = self.divisor();
        Size {
            width: DevicePixels((viewport.width.0 / divisor).max(1)),
            height: DevicePixels((viewport.height.0 / divisor).max(1)),
        }
    }

    fn tap_radius(self) -> f32 {
        match self {
            Self::Downsample(_) => GLASS_DOWN_TAP_RADIUS,
            Self::Upsample(_) => GLASS_UP_TAP_RADIUS,
        }
    }

    fn texel_radius(self, viewport: Option<Size<DevicePixels>>) -> f32 {
        viewport.map_or_else(
            // Bound the ratio for callers without a drawable size, including odd sizes.
            || (2 * self.divisor() - 1) as f32,
            |viewport| {
                let target = self.target_size(viewport);
                (viewport.width.0 as f32 / target.width.0 as f32)
                    .max(viewport.height.0 as f32 / target.height.0 as f32)
            },
        )
    }
}

fn glass_blur_radius(viewport: Option<Size<DevicePixels>>) -> ScaledPixels {
    let mut source = 1.;
    let mut radius = 0.;
    for pass in GLASS_BLUR_PASSES {
        let target = pass.texel_radius(viewport);
        // Linear filtering can reach a full source texel from the tap position.
        radius += pass.tap_radius() * target + source;
        source = target;
    }
    // The final glass sample itself is bilinear. The first pyramid level has
    // the same texel size as the last, and a shorter chain of dependencies.
    ScaledPixels(radius + source)
}

impl Glass {
    fn group(&self) -> u8 {
        self.pad as u8
    }

    fn refraction_radius(&self) -> ScaledPixels {
        // The shader's normal has unit length, its bend is in [0, 1], and
        // dispersion adds or subtracts a fraction of the same offset.
        ScaledPixels(self.refraction.0.abs() * (1. + self.dispersion.abs()))
    }

    /// The hubs and their conservative write bounds, matching Metal's vertex
    /// bounds and clipping. Ungrouped shapes are their own hubs.
    fn visible_shapes(batch: &[Self]) -> impl Iterator<Item = (&Self, Bounds<ScaledPixels>)> + '_ {
        let mut seen = [false; 256];
        batch.iter().enumerate().filter_map(move |(index, hub)| {
            let group = hub.group() as usize;
            let mut bounds = hub.bounds;
            if group != 0 {
                if std::mem::replace(&mut seen[group], true) {
                    return None;
                }
                let mut max_fuse = 0;
                for member in &batch[index + 1..] {
                    if member.group() as usize == group {
                        bounds = bounds.join(&member.bounds);
                        max_fuse = max_fuse.max(member.pad >> 8);
                    }
                }
                bounds = bounds.dilate(ScaledPixels(
                    max_fuse as f32 / GLASS_FUSION_SCALE * GLASS_FUSION_GROWTH
                        + GLASS_FUSION_PADDING,
                ));
            }
            bounds = bounds.intersect(&hub.content_mask.bounds);
            (!bounds.is_empty()).then_some((hub, bounds))
        })
    }

    /// A tint alpha at or above this, before the element's opacity, mixes the
    /// blurred frame away entirely (`shaders.metal` uses the same bound).
    pub const OPAQUE_TINT: f32 = 0.998;

    /// Whether the shape sets any term of patch 0014. A renderer may draw glass
    /// without one with a pipeline that has none of those terms compiled in.
    pub fn uses_optics(&self) -> bool {
        self.optics.terms != 0
    }

    /// The opacity of the element that painted this shape. `tint` and `rim`
    /// already include it.
    pub fn opacity(&self) -> f32 {
        (1. - f32::from_bits(self.pad2[0])).clamp(0., 1.)
    }

    /// Whether the shape needs nothing from the blur pyramid: its tint, before
    /// the element's opacity, is opaque, or the element is fully transparent.
    pub fn is_opaque(&self) -> bool {
        let opacity = self.opacity();
        opacity <= 0. || self.tint.a >= opacity * Self::OPAQUE_TINT
    }
}

/// Everything `Window::paint_glass_styled` needs. The defaults match `paint_glass`.
#[derive(Debug, Copy, Clone)]
pub struct GlassStyle {
    /// One radius for all corners; half the height makes a capsule.
    pub corner_radius: Pixels,
    /// Width of the edge band that bends.
    pub bezel: Pixels,
    /// How far the edge band shifts what it samples.
    pub refraction: Pixels,
    /// Rim highlight strength, 0 to 1.
    pub rim: f32,
    /// Mixed over the blurred content; alpha is the mix amount.
    pub tint: Hsla,
    /// Shapes with the same nonzero group fuse within `fuse` (Metal only).
    pub group: u8,
    /// Maximum distance over which the circular union blends edges.
    pub fuse: Pixels,
    /// Colour fringe along the edge, as a fraction of `refraction`.
    pub dispersion: f32,
    /// 0 is clear (a light blur), 1 fully frosted (Metal only).
    pub frost: f32,
    /// Saturation of the backdrop seen through the glass; 1 leaves it.
    pub saturation: f32,
    /// The backdrop's brightness is mapped into this range, before the tint.
    pub brightness_range: [f32; 2],
    /// Blur radius; `None` lets `frost` choose, as before.
    pub blur_radius: Option<Pixels>,
    /// The share of the body's blur at the outline, falling to it across the bezel.
    pub rim_blur: f32,
    /// Width of the rim's bright band; `None` is a hairline of 1.5 device pixels.
    pub rim_width: Option<Pixels>,
    /// The share of the rim lit all round.
    pub rim_base: f32,
    /// The rim's strength on the side facing the light.
    pub rim_key: f32,
    /// The rim's strength on the side away from the light.
    pub rim_fill: f32,
    /// A soft glow inside the bezel on the side facing the light.
    pub rim_glow: f32,
    /// A dark line just inside the rim, 0 to 1, scaled by the rim's strength.
    pub rim_dark: f32,
    /// Direction towards the light (y down); need not be unit length.
    pub light: [f32; 2],
    /// 0 is circular corners, 1 continuous corners (a superellipse).
    pub corner_smoothing: f32,
    /// The edge lens' profile exponent: 2 is a quarter circle.
    pub lens_profile: f32,
}

impl GlassStyle {
    /// The shape's optics in device pixels at `scale_factor`, with their term bits.
    pub fn optics(&self, scale_factor: f32) -> GlassOptics {
        let d = GlassOptics::default();
        GlassOptics {
            saturation: self.saturation.max(0.),
            range_low: self.brightness_range[0],
            range_high: self.brightness_range[1],
            blur_radius: self
                .blur_radius
                .map_or(d.blur_radius, |r| f32::from(r).max(0.) * scale_factor),
            rim_blur: self.rim_blur.clamp(0., 1.),
            rim_width: self
                .rim_width
                .map_or(d.rim_width, |w| (f32::from(w) * scale_factor).max(0.5)),
            rim_base: self.rim_base,
            rim_key: self.rim_key,
            rim_fill: self.rim_fill,
            rim_glow: self.rim_glow,
            rim_dark: self.rim_dark.clamp(0., 1.),
            light_x: self.light[0],
            light_y: self.light[1],
            corner_smoothing: self.corner_smoothing.clamp(0., 1.),
            // The profile's exponent stays in a range where pow is well behaved.
            lens_profile: self.lens_profile.clamp(0.5, 8.),
            terms: 0,
        }
        .with_terms()
    }
}

impl Default for GlassStyle {
    fn default() -> Self {
        Self {
            corner_radius: Pixels::ZERO,
            bezel: crate::px(18.),
            refraction: crate::px(14.),
            rim: 0.6,
            tint: crate::transparent_black(),
            group: 0,
            fuse: Pixels::ZERO,
            dispersion: 0.12,
            frost: 1.,
            saturation: 1.,
            brightness_range: [0., 1.],
            blur_radius: None,
            rim_blur: 1.,
            rim_width: None,
            rim_base: 0.25,
            rim_key: 0.5,
            rim_fill: 0.5,
            rim_glow: 0.18,
            rim_dark: 0.,
            light: [-0.45, -1.],
            corner_smoothing: 0.,
            lens_profile: 2.,
        }
    }
}

impl From<Glass> for Primitive {
    fn from(glass: Glass) -> Self {
        Primitive::Glass(glass)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathCurve {
    pub p0: Point<f32>,
    pub p1: Point<f32>,
    pub a: Point<f32>,
    pub b: Point<f32>,
    pub sign: f32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathTile {
    pub paint: u32,
    pub curve_start: u32,
    pub curve_count: u32,
    pub backdrop: i32,
    pub top_left: Point<f32>,
    pub bottom_right: Point<f32>,
    pub reference: Point<f32>,
    pub curves_top_left: Point<f32>,
    pub curves_bottom_right: Point<f32>,
}

#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    paint: PathPaint,
    /// Where the path's target starts: its shared tiles are in the window's coordinates.
    origin: Point<ScaledPixels>,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        let mut tiles = path.bin(scale_factor);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: path.even_odd().into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles: Rc::new(tiles),
            paint,
            origin: Point::default(),
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        let first_tile = tiles.len();
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
        if self.origin != Point::default() {
            // The mask was moved with the primitive.
            if let Some(paint) = paints.last_mut() {
                paint.bounds.origin -= self.origin;
            }
            let origin = self.origin.map(|value| value.0);
            for curve in &mut curves[curve_start as usize..] {
                curve.p0 -= origin;
                curve.p1 -= origin;
            }
            for tile in &mut tiles[first_tile..] {
                tile.top_left -= origin;
                tile.bottom_right -= origin;
                tile.reference -= origin;
                tile.curves_top_left -= origin;
                tile.curves_bottom_right -= origin;
            }
        }
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }
}

#[cfg(test)]
mod glass_tests {
    use super::*;
    use crate::point;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: Size {
                width: ScaledPixels(w),
                height: ScaledPixels(h),
            },
        }
    }

    fn mask() -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: rect(0., 0., 1000., 1000.),
        }
    }

    fn quad(bounds: Bounds<ScaledPixels>) -> Quad {
        Quad {
            bounds,
            content_mask: mask(),
            ..Default::default()
        }
    }

    fn glass(bounds: Bounds<ScaledPixels>) -> Glass {
        Glass {
            order: 0,
            pad: 0,
            bounds,
            content_mask: mask(),
            corner_radius: ScaledPixels(0.),
            bezel: ScaledPixels(0.),
            refraction: ScaledPixels(0.),
            rim: 0.,
            tint: Hsla::default(),
            dispersion: 0.,
            frost: 0.,
            pad2: [0; 2],
            optics: GlassOptics::default(),
        }
    }

    fn blurs(scene: &Scene) -> Vec<bool> {
        scene
            .batches_with_glass_viewport(Some(Size {
                width: DevicePixels(1000),
                height: DevicePixels(1000),
            }))
            .filter_map(|batch| match batch {
                PrimitiveBatch::Glass { blur, .. } => Some(blur),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn glass_reuses_the_pyramid_unless_something_new_is_under_it() {
        // Two buttons over different content land in two batches. The first's label
        // isn't under the second, so the second reuses the pyramid.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 1000., 1000.)));
        scene.insert_primitive(quad(rect(0., 0., 100., 100.)));
        scene.insert_primitive(glass(rect(0., 0., 100., 100.)));
        scene.insert_primitive(quad(rect(10., 10., 50., 10.)));
        scene.insert_primitive(glass(rect(200., 0., 100., 100.)));
        scene.insert_primitive(quad(rect(210., 10., 50., 10.)));
        scene.finish();
        assert_eq!(blurs(&scene), [true, false]);

        // Glass on glass needs the lower glass in the pyramid.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 1000., 1000.)));
        scene.insert_primitive(glass(rect(0., 0., 400., 400.)));
        scene.insert_primitive(quad(rect(10., 10., 50., 10.)));
        scene.insert_primitive(glass(rect(100., 100., 100., 100.)));
        scene.finish();
        assert_eq!(blurs(&scene), [true, true]);

        // So does glass over something drawn after the last pyramid.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(rect(0., 0., 1000., 1000.)));
        scene.insert_primitive(glass(rect(0., 0., 100., 100.)));
        scene.insert_primitive(quad(rect(10., 10., 50., 10.)));
        scene.insert_primitive(quad(rect(300., 0., 200., 200.)));
        scene.insert_primitive(quad(rect(310., 10., 100., 100.)));
        scene.insert_primitive(glass(rect(320., 20., 50., 50.)));
        scene.finish();
        assert_eq!(blurs(&scene), [true, true]);
    }

    #[test]
    fn nested_layer_composites_above_both_outer_glass_shapes() {
        let mut original = Scene::default();
        let bounds = rect(0., 0., 100., 100.);
        original.push_layer();
        original.insert_primitive(glass(bounds));
        original.push_layer();
        original.insert_primitive(Quad {
            background: crate::white().into(),
            ..quad(bounds)
        });
        original.pop_layer();
        original.insert_primitive(glass(bounds));
        original.pop_layer();
        let mut replayed = Scene::default();
        replayed.replay(0..original.len(), &original);
        for mut scene in [original, replayed] {
            scene.finish();
            let mut batches = scene.batches();
            assert!(matches!(
                batches.next(),
                Some(PrimitiveBatch::Glass { range, .. }) if range == (0..2)
            ));
            assert!(
                matches!(batches.next(), Some(PrimitiveBatch::Quads(range)) if range == (0..1))
            );
            assert!(batches.next().is_none());
        }
    }

    #[test]
    fn glass_refreshes_for_bright_bar_one_pixel_outside() {
        let mut scene = Scene::default();
        scene.insert_primitive(glass(rect(0., 0., 40., 40.)));
        scene.insert_primitive(Quad {
            background: crate::white().into(),
            ..quad(rect(198., 0., 1., 40.))
        });
        scene.insert_primitive(Glass {
            frost: 1.,
            ..glass(rect(200., 0., 40., 40.))
        });
        scene.finish();
        assert_eq!(blurs(&scene), [true, true]);
    }

    #[test]
    fn glass_tint_batches_keep_draw_order_without_tracking_reuse() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(glass(rect(0., 0., 40., 40.)));
        scene.insert_primitive(quad(rect(600., 0., 10., 10.)));
        scene.insert_primitive(glass(rect(400., 0., 40., 40.)));
        scene.pop_layer();
        scene.finish();

        assert_eq!(blurs(&scene), [true, false]);
        let mut batches = scene.batches_without_glass_reuse();
        assert!(matches!(
            batches.next(),
            Some(PrimitiveBatch::Glass { range, blur: true }) if range == (0..1)
        ));
        assert!(matches!(batches.next(), Some(PrimitiveBatch::Quads(range)) if range == (0..1)));
        assert!(matches!(
            batches.next(),
            Some(PrimitiveBatch::Glass { range, blur: true }) if range == (1..2)
        ));
        assert!(batches.next().is_none());
    }

    #[test]
    fn a_disjoint_draw_between_group_members_splits_the_glass_batch() {
        let mut scene = Scene::default();
        scene.insert_primitive(Glass {
            pad: 1,
            ..glass(rect(0., 0., 50., 50.))
        });
        scene.insert_primitive(quad(rect(400., 400., 50., 50.)));
        scene.insert_primitive(Glass {
            pad: 1,
            ..glass(rect(50., 0., 50., 50.))
        });
        scene.finish();
        let mut batches = scene.batches();
        assert!(
            matches!(batches.next(), Some(PrimitiveBatch::Glass { range, .. }) if range == (0..1))
        );
        assert!(matches!(batches.next(), Some(PrimitiveBatch::Quads(range)) if range == (0..1)));
        assert!(
            matches!(batches.next(), Some(PrimitiveBatch::Glass { range, .. }) if range == (1..2))
        );
        assert!(batches.next().is_none());
    }

    #[test]
    fn glass_tracks_both_reads_and_writes_of_a_fused_neck() {
        let grouped = |x| Glass {
            pad: 1 | (12800 << 8),
            ..glass(rect(x, 100., 30., 40.))
        };
        let neck = rect(394., 110., 2., 20.);
        let mut scene = Scene::default();
        scene.insert_primitive(glass(rect(950., 900., 10., 10.)));
        scene.insert_primitive(quad(neck));
        scene.insert_primitive(grouped(200.));
        scene.insert_primitive(grouped(560.));
        // This draw splits the batches without affecting the neck.
        scene.insert_primitive(quad(rect(600., 600., 10., 10.)));
        scene.insert_primitive(glass(neck));
        scene.finish();
        assert_eq!(blurs(&scene), [true, true, true]);
    }

    #[test]
    fn glass_refreshes_over_transformed_sprites_and_native_views() {
        let under_glass = rect(90., 10., 150., 30.);
        let sprite = MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: rect(-60., 10., 150., 30.),
            content_mask: mask(),
            color: crate::white(),
            transformation: TransformationMatrix::unit()
                .translate(point(ScaledPixels(150.), ScaledPixels(0.))),
        };
        let view = PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: under_glass,
            content_mask: mask(),
            background: crate::white(),
        };
        for primitive in [Primitive::from(sprite), Primitive::from(view)] {
            let mut scene = Scene::default();
            scene.insert_primitive(quad(rect(0., 0., 1000., 1000.)));
            scene.insert_primitive(glass(rect(0., 0., 100., 100.)));
            scene.insert_primitive(quad(rect(10., 10., 50., 10.)));
            scene.insert_primitive(primitive);
            scene.insert_primitive(glass(rect(200., 0., 100., 100.)));
            scene.finish();
            assert_eq!(blurs(&scene), [true, true]);
        }
    }

    #[test]
    fn glass_is_opaque_when_its_tint_is_before_the_element_opacity() {
        let with = |a: f32, opacity: f32| Glass {
            tint: Hsla {
                a: a * opacity,
                ..Hsla::default()
            },
            pad2: [(1. - opacity).to_bits(), 0],
            ..glass(rect(0., 0., 10., 10.))
        };
        // A zeroed word is an element at full opacity.
        assert_eq!(glass(rect(0., 0., 10., 10.)).opacity(), 1.);
        assert!(with(1., 1.).is_opaque());
        // Fading an opaque shape keeps it opaque: its coverage fades, not its tint.
        assert!(with(1., 0.25).is_opaque());
        assert!(with(1., 0.).is_opaque());
        assert!(!with(0.75, 1.).is_opaque());
        assert!(!with(0.75, 0.5).is_opaque());
    }
}

#[cfg(test)]
mod glass_optics_tests {
    //! Patch 0014's shader math, mirrored line for line from `glass_squircle`,
    //! `glass_bend` and `glass_tone` in shaders.metal (the WGSL and HLSL copies
    //! are the same expressions), checked against values worked by hand.
    use super::*;

    fn saturate(x: f32) -> f32 {
        x.clamp(0., 1.)
    }

    fn mix(a: f32, b: f32, t: f32) -> f32 {
        a + (b - a) * t
    }

    /// `glass_squircle`: the signed distance and outward normal at `p`, relative to
    /// the centre of a shape of `half` size.
    fn squircle(p: [f32; 2], half: [f32; 2], corner: f32, smoothing: f32) -> (f32, [f32; 2]) {
        let s = saturate(smoothing);
        let short_half = half[0].min(half[1]);
        let radius = corner.min(short_half);
        let want = radius * (1. + 0.35 * s);
        let k = saturate((short_half - radius) / (want - radius).max(0.01));
        let extent = mix(radius, want, k).max(0.01);
        let exponent = mix(2., 2. + 0.83 * s, k);
        let sign = p.map(|v| if v >= 0. { 1. } else { -1. });
        let q = [
            p[0].abs() - (half[0] - extent),
            p[1].abs() - (half[1] - extent),
        ];
        if q[0] > 0. && q[1] > 0. {
            let u = q.map(|v| v / extent);
            let l = (u[0].powf(exponent) + u[1].powf(exponent)).powf(1. / exponent);
            let g = u.map(|v| v.powf(exponent - 1.) * l.powf(1. - exponent) / extent);
            let gl = (g[0] * g[0] + g[1] * g[1]).sqrt().max(1e-5);
            return ((l - 1.) / gl, [sign[0] * g[0] / gl, sign[1] * g[1] / gl]);
        }
        let n = if q[0] > q[1] { [1., 0.] } else { [0., 1.] };
        (q[0].max(q[1]) - extent, [n[0] * sign[0], n[1] * sign[1]])
    }

    /// Patch 0001's circular rounded rectangle.
    fn circle(p: [f32; 2], half: [f32; 2], corner: f32) -> f32 {
        let radius = corner.min(half[0].min(half[1]));
        let q = [
            p[0].abs() - (half[0] - radius),
            p[1].abs() - (half[1] - radius),
        ];
        (q[0].max(0.).powi(2) + q[1].max(0.).powi(2)).sqrt() + q[0].max(q[1]).min(0.) - radius
    }

    fn bend(edge: f32, p: f32) -> f32 {
        1. - saturate(1. - edge.powf(p)).powf(1. / p)
    }

    fn tone(c: [f32; 3], o: &GlassOptics) -> [f32; 3] {
        let l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        c.map(|v| o.range_low + mix(l, v, o.saturation).max(0.) * (o.range_high - o.range_low))
    }

    fn close(a: f32, b: f32, within: f32) -> bool {
        (a - b).abs() <= within
    }

    #[test]
    fn the_default_style_sets_no_term_and_todays_values_at_every_scale() {
        for scale in [1., 2., 3.] {
            assert_eq!(GlassStyle::default().optics(scale), GlassOptics::default());
        }
        assert_eq!(GlassOptics::default().with_terms().terms, 0);
        // The rim's default width stays 1.5 device pixels at 2x, as patch 0001 drew it.
        assert_eq!(GlassStyle::default().optics(2.).rim_width, GLASS_RIM_WIDTH);
    }

    #[test]
    fn each_parameter_sets_only_its_own_term() {
        let d = GlassStyle::default();
        let cases = [
            (
                GlassStyle {
                    saturation: 1.4,
                    ..d
                },
                GLASS_TERM_TONE,
            ),
            (
                GlassStyle {
                    brightness_range: [0.6, 1.],
                    ..d
                },
                GLASS_TERM_TONE,
            ),
            (
                GlassStyle {
                    blur_radius: Some(Pixels(4.)),
                    ..d
                },
                GLASS_TERM_BLUR,
            ),
            (
                GlassStyle {
                    rim_blur: 0.45,
                    ..d
                },
                GLASS_TERM_BLUR,
            ),
            (
                GlassStyle {
                    rim_width: Some(Pixels(1.)),
                    ..d
                },
                GLASS_TERM_RIM,
            ),
            (GlassStyle { rim_dark: 0.2, ..d }, GLASS_TERM_RIM),
            (
                GlassStyle {
                    light: [0., -1.],
                    ..d
                },
                GLASS_TERM_RIM,
            ),
            (
                GlassStyle {
                    corner_smoothing: 1.,
                    ..d
                },
                GLASS_TERM_CORNERS,
            ),
            (
                GlassStyle {
                    lens_profile: 3.,
                    ..d
                },
                GLASS_TERM_LENS,
            ),
        ];
        for (style, term) in cases {
            assert_eq!(style.optics(2.).terms, term, "{style:?}");
        }
        // A zero radius is a radius (the sharpest level), not "unset".
        let sharp = GlassStyle {
            blur_radius: Some(Pixels(0.)),
            ..d
        }
        .optics(1.);
        assert_eq!((sharp.terms, sharp.blur_radius), (GLASS_TERM_BLUR, 0.));
    }

    #[test]
    fn lengths_scale_to_device_pixels() {
        let style = GlassStyle {
            blur_radius: Some(Pixels(4.)),
            rim_width: Some(Pixels(1.)),
            ..Default::default()
        };
        let optics = style.optics(2.);
        assert_eq!((optics.blur_radius, optics.rim_width), (8., 2.));
    }

    #[test]
    fn a_blur_radius_picks_two_levels_and_their_blend() {
        assert_eq!(GlassOptics::blur_levels(0.), (0, 1, 0.));
        assert_eq!(GlassOptics::blur_levels(1.), (0, 1, 0.));
        let (lo, hi, t) = GlassOptics::blur_levels(2f32.sqrt());
        assert_eq!((lo, hi), (0, 1));
        assert!(close(t, 0.5, 1e-6));
        assert_eq!(GlassOptics::blur_levels(2.), (1, 2, 0.));
        assert_eq!(GlassOptics::blur_levels(4.), (2, 3, 0.));
        assert_eq!(GlassOptics::blur_levels(8.), (2, 3, 0.5));
        assert_eq!(GlassOptics::blur_levels(16.), (2, 3, 1.));
        assert_eq!(GlassOptics::blur_levels(100.), (2, 3, 1.));
        // At each level's nominal radius the blend lands on that level alone.
        for (index, radius) in GLASS_LEVEL_RADII.into_iter().enumerate() {
            let (lo, hi, t) = GlassOptics::blur_levels(radius);
            let at = if t == 0. { lo } else { hi };
            assert!(t == 0. || t == 1., "{radius}");
            assert_eq!(at, index, "{radius}");
        }
    }

    #[test]
    fn the_quarter_circle_profile_is_patch_0001s_and_a_larger_exponent_flattens_it() {
        for edge in [0., 0.25, 0.5, 0.75, 1.] {
            let old = 1. - saturate(1. - edge * edge).sqrt();
            assert!(close(bend(edge, 2.), old, 1e-6), "{edge}");
        }
        assert!(close(bend(0.5, 2.), 1. - 0.75f32.sqrt(), 1e-6));
        assert!(close(bend(0.5, 2.), 0.133_975, 1e-5));
        // (1 - 0.5^4)^(1/4) = 0.9375^0.25
        assert!(close(bend(0.5, 4.), 1. - 0.9375f32.powf(0.25), 1e-6));
        assert!(close(bend(0.5, 4.), 0.016_000, 1e-4));
        for p in [1., 2., 4., 8.] {
            assert_eq!(bend(0., p), 0.);
            assert!(close(bend(1., p), 1., 1e-6));
        }
        assert!(
            bend(0.5, 4.) < bend(0.5, 2.),
            "a flatter shoulder bends less mid-band"
        );
    }

    #[test]
    fn continuous_corners_are_exact_on_the_sides_and_touch_the_circle_on_the_diagonal() {
        let half = [100., 50.];
        let r = 20.;
        // On a straight side both shapes are the plain distance to the edge.
        for p in [[0., 45.], [0., 55.], [70., 0.], [-110., 0.]] {
            let (d, _) = squircle(p, half, r, 1.);
            assert!(close(d, circle(p, half, r), 1e-4), "{p:?}");
        }
        assert_eq!(squircle([0., 45.], half, r, 1.).1, [0., 1.]);
        assert_eq!(squircle([-110., 0.], half, r, 1.).1, [-1., 0.]);
        // Extent 1.35 r and exponent 2.83 meet the circle of radius r on the diagonal.
        let corner = r * (1. - std::f32::consts::FRAC_1_SQRT_2);
        let p = [half[0] - corner, half[1] - corner];
        assert!(close(circle(p, half, r), 0., 1e-4));
        assert!(
            close(squircle(p, half, r, 1.).0, 0., 0.05),
            "{}",
            squircle(p, half, r, 1.).0
        );
        let (_, n) = squircle(p, half, r, 1.);
        assert!(close(n[0], n[1], 1e-5) && close(n[0], std::f32::consts::FRAC_1_SQRT_2, 1e-5));
        // Where the circle's arc begins, the continuous corner has already turned in.
        let start = [half[0] - r, half[1] - 0.5];
        assert!(squircle(start, half, r, 1.).0 > circle(start, half, r));
    }

    #[test]
    fn no_smoothing_or_no_room_is_the_circle() {
        let half = [100., 50.];
        for p in [[95., 45.], [90., 48.], [99., 30.], [-97., -47.]] {
            assert!(close(
                squircle(p, half, 20., 0.).0,
                circle(p, half, 20.),
                1e-4
            ));
            // A capsule (radius = half the height) has no room to grow.
            assert!(close(
                squircle(p, half, 50., 1.).0,
                circle(p, half, 50.),
                1e-4
            ));
        }
    }

    #[test]
    fn tone_maps_black_and_white_to_the_range_and_keeps_greys_grey() {
        let o = GlassOptics {
            saturation: 1.45,
            range_low: 0.62,
            range_high: 1.,
            ..Default::default()
        };
        assert!(tone([0.; 3], &o).iter().all(|&v| close(v, 0.62, 1e-6)));
        assert!(tone([1.; 3], &o).iter().all(|&v| close(v, 1., 1e-6)));
        let grey = tone([0.5; 3], &o);
        assert!(close(grey[0], grey[1], 1e-6) && close(grey[1], grey[2], 1e-6));
        assert!(close(grey[0], 0.62 + 0.5 * 0.38, 1e-6));
        // Saturation widens a colour's spread around its brightness.
        let c = [0.6, 0.4, 0.4];
        let s = tone(
            c,
            &GlassOptics {
                saturation: 2.,
                ..Default::default()
            },
        );
        assert!(s[0] - s[1] > c[0] - c[1]);
        assert_eq!(tone(c, &GlassOptics::default()), c);
    }

    /// A rotated sprite covers the same pixels when positions are counted from the target.
    #[test]
    fn a_transformation_within_a_target_moves_with_its_origin() {
        let place = |x: f32, y: f32| crate::point(ScaledPixels(x), ScaledPixels(y));
        let origin = place(30., 12.);
        let spin = TransformationMatrix::unit()
            .translate(place(41., 25.))
            .rotate(crate::radians(0.7))
            .translate(place(-41., -25.));
        for at in [place(41., 25.), place(50., 20.)] {
            let there = spin.apply(at.map(|value| crate::px(value.0)));
            let here = spin
                .within(origin)
                .apply((at - origin).map(|value| crate::px(value.0)));
            let moved = here + origin.map(|value| crate::px(value.0));
            assert!((there.x - moved.x).abs() < crate::px(1e-3));
            assert!((there.y - moved.y).abs() < crate::px(1e-3));
        }
        assert_eq!(
            TransformationMatrix::unit().within(origin),
            TransformationMatrix::unit()
        );
    }

    #[test]
    fn an_animated_sprite_keeps_moving_in_the_upper_layer_and_when_it_is_replayed() {
        let square = |x: f32| Bounds {
            origin: crate::point(ScaledPixels(x), ScaledPixels(0.)),
            size: crate::size(ScaledPixels(10.), ScaledPixels(10.)),
        };
        let sprite = |x: f32| MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: crate::AtlasTextureKind::Monochrome,
                },
                tile_id: crate::TileId(0),
                padding: 0,
                bounds: Bounds::default(),
            },
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: crate::red(),
            transformation: TransformationMatrix::unit(),
        };
        let animation = || {
            let spin = TimedTransformation::rotation(Duration::from_secs(1), Default::default());
            SpriteAnimation::new(spin, Point::default(), 1.)
        };
        let mut first = Scene::default();
        first.insert_animated_sprite(sprite(0.), animation());
        first.start_upper(
            UpperLayer {
                owner: EntityId::from(1),
                bounds: Bounds::new(crate::point(crate::px(40.), crate::px(0.)), {
                    crate::size(crate::px(20.), crate::px(20.))
                }),
                corner_radius: crate::px(0.),
                style: 0,
                commit: Rc::new(|| {}),
            },
            1.,
        );
        first.insert_animated_sprite(sprite(40.), animation());
        first.end_upper();
        first.finish();
        let mut second = Scene::default();
        second.replay(0..first.len(), &first);
        second.finish();
        for scene in [&mut first, &mut second] {
            scene.advance_animations(Duration::from_millis(250));
            let upper = scene.painted_upper().unwrap();
            assert_eq!(scene.monochrome_sprites.len(), 1);
            assert_eq!(upper.scene.monochrome_sprites.len(), 1);
            let (below, above) = (
                scene.monochrome_sprites[0],
                upper.scene.monochrome_sprites[0],
            );
            assert_ne!(below.transformation, TransformationMatrix::unit());
            assert_eq!(above.bounds, square(0.));
            assert_eq!(
                above.transformation,
                below
                    .transformation
                    .within(crate::point(ScaledPixels(40.), ScaledPixels(0.)))
            );
        }
    }
}
