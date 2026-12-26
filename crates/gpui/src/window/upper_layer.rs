//! A second layer of a window's content, above a system view.
//!
//! **This patch exists only so that one window can hold two layers of glass, with content
//! between and above them. It is one answer, chosen for Hyaline's popup, and not a general
//! direction: only for a theme that puts its popup inside the panel's window
//! (`glass.popup.window = "panel"`), and it may be reconsidered.** (Vesper #3297, ADR-0177.)
//!
//! - What uses it: that popup, by one caller in Vesper's kit (`lumenkit-gpui`'s
//!   `popup_layer.rs`). Build nothing else on it without asking the owner.
//! - What would make it unnecessary: the popup always in a window of its own, or GPUI placing
//!   a system view above its own content.
//! - What to delete with it: this file, `gpui_platform_macos`'s `window/upper_layer.rs`, and
//!   everything named `upper` in the scene, the Metal renderer and the macOS and test windows.
//!
//! From the back, a window that has one shows: what the scene draws, the app's own view, and
//! the upper layer. Both views are only as big as the bounds the content was painted at. The
//! app says where they are by painting; the platform window alone moves, shows and hides them,
//! in one commit with the frame that was drawn for it.
use crate::{
    Bounds, DevicePixels, EntityId, Pixels, Point, Scene, Size, UpperContent, Window, point, px,
};
use std::{ffi::c_void, ptr::NonNull, rc::Rc};

/// For one window with two layers of glass, only: see the file this is in.
///
/// Where a window's upper layer stands, and what tells one placement from another.
#[derive(Clone)]
pub struct UpperLayer {
    /// Whose content it is, for [`Window::hold_upper_layer`].
    pub owner: EntityId,
    /// The app's view and the content's clip, in the window.
    pub bounds: Bounds<Pixels>,
    /// The content's rounded corners, which are continuous as the system's are.
    pub corner_radius: Pixels,
    /// Names the look `commit` gives the app's view. Another number is a new placement.
    pub style: u64,
    /// Called inside the commit that places the layers, to give the app's view its look. It
    /// must not call back into the window or the app; spawning a task is allowed.
    pub commit: Rc<dyn Fn()>,
}

/// For one window with two layers of glass, only: see the file this is in.
///
/// Keeps the two views in the window; dropping it takes them out.
pub struct UpperLayerHandle(Box<dyn PlatformUpperLayer>);

impl UpperLayerHandle {
    /// Whether the layers are on the screen, as the last commit left them.
    pub fn is_shown(&self) -> bool {
        self.0.is_shown()
    }

    /// Give back the memory the layer draws with, if it is hidden or its window is off the
    /// screen, which hides it. The next frame that shows it makes it again. It does nothing to
    /// a layer on the screen.
    pub fn release(&self) {
        self.0.release();
    }
}

/// What a platform gives for [`UpperLayerHandle`].
#[doc(hidden)]
pub trait PlatformUpperLayer {
    fn is_shown(&self) -> bool;
    fn release(&self);
}

/// All that a placement depends on: a frame whose place is the one that is up moves nothing.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpperPlace {
    pub owner: EntityId,
    /// The app's view, from the window's bottom left, as a window that grows keeps it.
    pub view: Bounds<Pixels>,
    /// The content's target, from the bottom left: whole device pixels, around `view`.
    pub target: Bounds<DevicePixels>,
    pub corner_radius: Pixels,
    pub style: u64,
    pub scale_factor: f32,
}

/// What a drawn scene asks of the layers.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UpperStep {
    /// They stay as they are.
    Stay,
    /// A placement, or `None` to hide them: they change in one commit with this frame.
    Place(Option<UpperPlace>),
}

/// What the layers' last commit left on the screen. Each platform window with an upper layer
/// keeps one, so that all of them decide the same way.
#[doc(hidden)]
#[derive(Default)]
pub struct UpperLayerState {
    up: Option<UpperPlace>,
}

impl UpperLayerState {
    pub fn up(&self) -> Option<UpperPlace> {
        self.up
    }

    pub fn step(&self, scene: &Scene, height: Pixels, scale_factor: f32) -> UpperStep {
        let next = match scene.upper() {
            Some(UpperContent::Held(owner)) if self.up.is_some_and(|up| up.owner == *owner) => {
                return UpperStep::Stay;
            }
            Some(UpperContent::Painted(painted)) if !painted.bounds.is_empty() => {
                let layer = &painted.layer;
                let window_height = DevicePixels((height.as_f32() * scale_factor).round() as i32);
                Some(UpperPlace {
                    owner: layer.owner,
                    view: Bounds {
                        origin: point(layer.bounds.left(), height - layer.bounds.bottom()),
                        size: layer.bounds.size,
                    },
                    target: Bounds {
                        origin: point(
                            painted.bounds.left(),
                            window_height - painted.bounds.bottom(),
                        ),
                        size: painted.bounds.size,
                    },
                    corner_radius: layer.corner_radius,
                    style: layer.style,
                    scale_factor,
                })
            }
            _ => None,
        };
        if next == self.up {
            UpperStep::Stay
        } else {
            UpperStep::Place(next)
        }
    }

    /// Whether a frame's commit makes the step: a placement needs the frame `drawn` for it,
    /// and what is to be hidden goes even if there was no drawable, since what is under it
    /// is whole.
    pub fn makes(next: &Option<UpperPlace>, drawn: bool) -> bool {
        drawn || next.is_none()
    }

    /// The step's commit is made.
    pub fn placed(&mut self, up: Option<UpperPlace>) {
        self.up = up;
    }
}

/// The whole device pixels that `bounds` touches.
pub(crate) fn device_bounds(bounds: Bounds<Pixels>, scale_factor: f32) -> Bounds<DevicePixels> {
    let low = |value: Pixels| DevicePixels((value.as_f32() * scale_factor).floor() as i32);
    let high = |value: Pixels| DevicePixels((value.as_f32() * scale_factor).ceil() as i32);
    let origin = point(low(bounds.left()), low(bounds.top()));
    Bounds {
        origin,
        size: Size {
            width: high(bounds.right()) - origin.x,
            height: high(bounds.bottom()) - origin.y,
        },
    }
}

impl Window {
    /// This patch exists only so that one window can hold two layers of glass, with content
    /// between and above them. It is one answer, chosen for Hyaline's popup, and not a general
    /// direction: only for a theme that puts its popup inside the panel's window
    /// (`glass.popup.window = "panel"`), and it may be reconsidered. That popup alone uses it.
    /// A popup always in its own window, or GPUI placing a system view above its own content,
    /// would make it unnecessary, and this goes then with all that the file it is in names.
    ///
    /// Put `view` above this window's content, hidden, with an empty layer above it for
    /// [`Self::paint_upper_layer`] to draw in. `None` where the platform has none, or the
    /// window has one already. Neither view takes a click, the keyboard or an assistive
    /// technology's focus: those stay with the window's content.
    ///
    /// # Safety
    ///
    /// `view` must point to a live view of the kind the platform embeds (an `NSView` on macOS)
    /// that is in no other view hierarchy and refuses clicks and focus itself. Until the
    /// handle is dropped the window alone sets its frame, its order and whether it is hidden.
    pub unsafe fn attach_upper_layer(&self, view: NonNull<c_void>) -> Option<UpperLayerHandle> {
        // SAFETY: the caller's.
        unsafe { self.platform_window.attach_upper_layer(view) }.map(UpperLayerHandle)
    }

    /// This patch exists only so that one window can hold two layers of glass, with content
    /// between and above them. It is one answer, chosen for Hyaline's popup, and not a general
    /// direction: only for a theme that puts its popup inside the panel's window
    /// (`glass.popup.window = "panel"`), and it may be reconsidered. That popup alone uses it.
    /// A popup always in its own window, or GPUI placing a system view above its own content,
    /// would make it unnecessary, and this goes then with all that the file it is in names.
    ///
    /// Draw what `paint` paints in the upper layer, clipped to `layer.bounds`, above the view
    /// given to [`Self::attach_upper_layer`]. That view and the layer take the place, and the
    /// layer its content, in one commit with this frame. A frame that paints none hides both,
    /// unless it calls [`Self::hold_upper_layer`]. Once a frame; paint nothing over its bounds
    /// afterwards, since that would be under the view.
    pub fn paint_upper_layer<R>(
        &mut self,
        _attached: &UpperLayerHandle,
        layer: UpperLayer,
        paint: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint();
        let scale_factor = self.scale_factor();
        self.next_frame.scene.start_upper(layer, scale_factor);
        let result = paint(self);
        self.next_frame.scene.end_upper();
        result
    }

    /// This patch exists only so that one window can hold two layers of glass, with content
    /// between and above them. It is one answer, chosen for Hyaline's popup, and not a general
    /// direction: only for a theme that puts its popup inside the panel's window
    /// (`glass.popup.window = "panel"`), and it may be reconsidered. That popup alone uses it.
    /// A popup always in its own window, or GPUI placing a system view above its own content,
    /// would make it unnecessary, and this goes then with all that the file it is in names.
    ///
    /// Leave the upper layer as it is for this frame, if it shows `owner`'s content; anything
    /// else in it is hidden. For content that is being laid out again.
    pub fn hold_upper_layer(&mut self, owner: EntityId) {
        self.invalidator.debug_assert_paint();
        self.next_frame.scene.hold_upper(owner);
    }

    /// The last drawn frame's upper layer: where it is, and its quads and underlines in the
    /// window's coordinates.
    #[cfg(any(test, feature = "test-support"))]
    pub fn painted_upper_layer(
        &self,
    ) -> Option<(UpperLayer, Vec<crate::Quad>, Vec<crate::Underline>)> {
        let Some(UpperContent::Painted(painted)) = self.rendered_frame.scene.upper() else {
            return None;
        };
        let origin = painted
            .bounds
            .origin
            .map(|at| crate::ScaledPixels(at.0 as f32));
        let quads = painted.scene.quads.iter().map(|quad| {
            let mut quad = *quad;
            quad.bounds.origin = quad.bounds.origin + origin;
            quad.content_mask.bounds.origin = quad.content_mask.bounds.origin + origin;
            quad
        });
        let underlines = painted.scene.underlines.iter().map(|underline| {
            let mut underline = *underline;
            underline.bounds.origin = underline.bounds.origin + origin;
            underline.content_mask.bounds.origin = underline.content_mask.bounds.origin + origin;
            underline
        });
        Some((painted.layer.clone(), quads.collect(), underlines.collect()))
    }

    /// Whether the last drawn frame holds the upper layer.
    #[cfg(any(test, feature = "test-support"))]
    pub fn holds_upper_layer(&self) -> bool {
        matches!(
            self.rendered_frame.scene.upper(),
            Some(UpperContent::Held(_))
        )
    }
}

impl UpperPlace {
    /// Where the content's target starts within `view`, both from the bottom left, in points.
    #[doc(hidden)]
    pub fn target_in_view(&self) -> Bounds<Pixels> {
        let points = |value: DevicePixels| px(value.0 as f32 / self.scale_factor);
        Bounds {
            origin: Point {
                x: points(self.target.origin.x) - self.view.origin.x,
                y: points(self.target.origin.y) - self.view.origin.y,
            },
            size: self.target.size.map(points),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyView, Context, Entity, IntoElement, Render, StyleRefinement, TestAppContext,
        VisualTestContext, canvas, div, prelude::*, red, size,
    };
    use std::cell::Cell;

    #[derive(Clone, Copy, PartialEq)]
    enum Shows {
        Popup,
        Held,
        Nothing,
    }

    struct Popup {
        handle: Rc<UpperLayerHandle>,
        layer: UpperLayer,
        shows: Shows,
        paints: Rc<Cell<usize>>,
    }

    impl Render for Popup {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let (handle, layer, shows) = (self.handle.clone(), self.layer.clone(), self.shows);
            let paints = self.paints.clone();
            canvas(
                |_, _, _| (),
                move |_, (), window, _| {
                    paints.set(paints.get() + 1);
                    let bounds = layer.bounds;
                    match shows {
                        Shows::Popup => window.paint_upper_layer(&handle, layer, |window| {
                            window.paint_layer(|window| {
                                window.paint_quad(crate::fill(bounds, red()));
                            });
                        }),
                        Shows::Held => window.hold_upper_layer(layer.owner),
                        Shows::Nothing => {}
                    }
                },
            )
            .size_full()
        }
    }

    /// The panel under it: a quad of its own, and the popup in a cached view.
    struct Panel(Entity<Popup>);

    impl Render for Panel {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().bg(crate::blue()).child(
                AnyView::from(self.0.clone())
                    .cached(StyleRefinement::default().absolute().size_full()),
            )
        }
    }

    struct Up<'a> {
        popup: Entity<Popup>,
        panel: Entity<Panel>,
        styled: Rc<Cell<usize>>,
        cx: &'a mut VisualTestContext,
    }

    fn up(cx: &mut TestAppContext) -> Up<'_> {
        let styled = Rc::new(Cell::new(0));
        let commits = styled.clone();
        let (panel, cx) = cx.add_window_view(|window, cx| {
            // SAFETY: a test window never reads the view.
            let handle = unsafe { window.attach_upper_layer(NonNull::dangling()) }.unwrap();
            // SAFETY: as above.
            let second = unsafe { window.attach_upper_layer(NonNull::dangling()) };
            assert!(second.is_none(), "a window has one");
            Panel(cx.new(|cx| Popup {
                handle: Rc::new(handle),
                layer: UpperLayer {
                    owner: cx.entity_id(),
                    bounds: Bounds::new(point(px(10.25), px(20.)), size(px(30.), px(40.))),
                    corner_radius: px(8.),
                    style: 1,
                    commit: Rc::new(move || commits.set(commits.get() + 1)),
                },
                shows: Shows::Nothing,
                paints: Rc::default(),
            }))
        });
        cx.simulate_resize(size(px(200.), px(100.)));
        let popup = panel.read_with(cx, |panel, _| panel.0.clone());
        Up {
            popup,
            panel,
            styled,
            cx,
        }
    }

    impl Up<'_> {
        fn change(&mut self, change: impl FnOnce(&mut Popup)) {
            self.popup.update(self.cx, |popup, cx| {
                change(popup);
                cx.notify();
            });
        }

        fn present(&mut self) {
            let window = self.cx.window_handle();
            self.cx.simulate_present(window);
        }

        fn commits(&self) -> Vec<Option<UpperPlace>> {
            let window = self.cx.window_handle();
            self.cx.upper_layer_commits(window).unwrap()
        }

        fn shown(&self) -> bool {
            self.popup
                .read_with(self.cx, |popup, _| popup.handle.is_shown())
        }
    }

    fn attach_nothing() -> UpperLayerHandle {
        struct Nothing;
        impl PlatformUpperLayer for Nothing {
            fn is_shown(&self) -> bool {
                false
            }
            fn release(&self) {}
        }
        UpperLayerHandle(Box::new(Nothing))
    }

    #[gpui::test]
    fn only_a_frame_that_changes_the_place_or_the_look_commits_one(cx: &mut TestAppContext) {
        let mut up = up(cx);
        up.present();
        assert_eq!(up.commits(), [], "no popup, nothing to place");
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        let place = up.commits()[0].unwrap();
        // From the bottom left, and whole pixels around it at the test window's 2x.
        assert_eq!(place.view.origin, point(px(10.25), px(40.)));
        assert_eq!(
            place.target.origin,
            point(DevicePixels(20), DevicePixels(80))
        );
        assert_eq!(place.target.size, size(DevicePixels(61), DevicePixels(80)));
        assert_eq!(place.target_in_view().origin, point(px(-0.25), px(0.)));
        assert!(up.shown());
        up.change(|_| {});
        up.present();
        up.present();
        assert_eq!((up.commits().len(), up.styled.get()), (1, 1), "unchanged");
        let changes: [fn(&mut Popup); 5] = [
            |popup| popup.layer.bounds.origin.x += px(5.),
            |popup| popup.layer.bounds.size.height += px(5.),
            |popup| popup.layer.corner_radius = px(9.),
            |popup| popup.layer.style = 2,
            |popup| popup.shows = Shows::Nothing,
        ];
        for (index, change) in changes.into_iter().enumerate() {
            up.change(change);
            up.present();
            assert_eq!(up.commits().len(), index + 2);
        }
        assert_eq!(up.commits().last(), Some(&None), "hidden in a commit");
        assert_eq!(up.styled.get(), 5, "a commit that hides gives no look");
        assert!(!up.shown());
    }

    /// Every order of four frames that show, hold or show nothing: what is up follows from
    /// the last frame that was not a hold.
    #[gpui::test]
    fn a_hold_keeps_what_is_up_in_every_order(cx: &mut TestAppContext) {
        let mut up = up(cx);
        let kinds = [Shows::Popup, Shows::Held, Shows::Nothing];
        let mut shown = false;
        for order in 0..81usize {
            for turn in 0..4 {
                let shows = kinds[order / 3usize.pow(turn) % 3];
                up.change(|popup| popup.shows = shows);
                up.present();
                match shows {
                    Shows::Popup => shown = true,
                    Shows::Held => {}
                    Shows::Nothing => shown = false,
                }
                assert_eq!(up.shown(), shown, "{order} at {turn}");
            }
        }
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        assert!(up.shown());
        // Another owner's hold keeps nothing of it.
        up.change(|popup| {
            popup.layer.owner = EntityId::from(77);
            popup.shows = Shows::Held;
        });
        up.present();
        assert!(!up.shown());
    }

    #[gpui::test]
    fn a_frame_without_a_drawable_places_nothing_but_still_hides(cx: &mut TestAppContext) {
        let mut up = up(cx);
        let window = up.cx.window_handle();
        up.cx.starve_upper_layer(window, true);
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        assert!(!up.shown() && up.commits().is_empty() && up.styled.get() == 0);
        up.cx.starve_upper_layer(window, false);
        up.present();
        assert!(up.shown() && up.styled.get() == 1);
        // One that is to go does not wait for a drawable.
        up.cx.starve_upper_layer(window, true);
        up.change(|popup| popup.shows = Shows::Nothing);
        up.present();
        assert!(!up.shown());
    }

    #[gpui::test]
    fn a_reused_view_keeps_its_content_in_the_upper_layer(cx: &mut TestAppContext) {
        let mut up = up(cx);
        up.change(|popup| {
            popup.shows = Shows::Popup;
            // GPUI paints a quad on whole pixels.
            popup.layer.bounds.origin.x = px(10.5);
        });
        up.present();
        let paints = up.popup.read_with(up.cx, |popup, _| popup.paints.clone());
        let before = paints.get();
        up.panel.update(up.cx, |_, cx| cx.notify());
        up.present();
        assert_eq!(paints.get(), before, "the popup's view was reused");
        let (layer, quads, _) = up
            .cx
            .update(|window, _| window.painted_upper_layer())
            .unwrap();
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0].bounds, layer.bounds.scale(2.));
        let below = up.cx.update(|window, _| window.painted_quads());
        assert!(below.iter().all(|quad| quad.background != red().into()));
        assert_eq!(up.commits().len(), 1);
    }

    /// A window that grows from its top edge moves the layer up from the bottom only if the
    /// app painted it there.
    #[gpui::test]
    fn a_window_that_grows_places_the_layer_where_it_was_painted(cx: &mut TestAppContext) {
        let mut up = up(cx);
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        up.cx.simulate_resize(size(px(200.), px(150.)));
        up.present();
        let commits = up.commits();
        assert_eq!(commits.len(), 2);
        assert_eq!(commits[1].unwrap().view.origin.y, px(90.));
        up.change(|popup| popup.layer.bounds.origin.y += px(50.));
        up.present();
        up.cx.simulate_resize(size(px(200.), px(200.)));
        up.change(|popup| popup.layer.bounds.origin.y += px(50.));
        up.present();
        assert_eq!(up.commits().len(), 3, "it kept its place from the bottom");
    }

    #[gpui::test]
    fn only_a_layer_off_the_screen_is_released_and_a_dropped_handle_removes_it(
        cx: &mut TestAppContext,
    ) {
        let mut up = up(cx);
        let window = up.cx.window_handle();
        let release = |up: &mut Up<'_>| {
            up.popup.read_with(up.cx, |popup, _| popup.handle.release());
            up.cx.upper_layer_releases(window)
        };
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        assert_eq!(release(&mut up), 0);
        up.change(|popup| popup.shows = Shows::Nothing);
        up.present();
        assert_eq!(release(&mut up), 1);
        // A window that left the screen with the popup up: it is not shown any more, and the
        // same popup at the same place is placed anew.
        up.change(|popup| popup.shows = Shows::Popup);
        up.present();
        let commits = up.commits().len();
        up.cx
            .simulate_visibility_change(crate::WindowVisibility::Hidden);
        assert_eq!(release(&mut up), 2);
        assert!(!up.shown());
        up.cx
            .simulate_visibility_change(crate::WindowVisibility::Visible);
        up.present();
        assert!(up.shown() && up.commits().len() == commits + 1);
        let popup = up.popup.clone();
        up.cx.update(|window, cx| {
            // SAFETY: a test window never reads the view.
            let attach = || unsafe { window.attach_upper_layer(NonNull::dangling()) };
            assert!(attach().is_none());
            popup.update(cx, |popup, _| {
                let other = attach_nothing();
                drop(std::mem::replace(&mut popup.handle, Rc::new(other)));
            });
            assert!(attach().is_some(), "it is gone with its handle");
        });
    }
}
