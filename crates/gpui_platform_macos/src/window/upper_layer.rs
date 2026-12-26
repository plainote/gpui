//! A second Metal layer above a system view that is above GPUI's own.
//!
//! **This patch exists only so that one window can hold two layers of glass, with content
//! between and above them. It is one answer, chosen for Hyaline's popup, and not a general
//! direction: only for `glass.popup.window = "panel"`, and it may be reconsidered.** What uses
//! it, what would make it unnecessary and what to delete with it are in gpui's
//! `window/upper_layer.rs`.
//!
//! A frame that places, restyles or hides the layers draws both targets in one command
//! buffer, waits for the GPU (bounded, as a resize does), and presents them in the Core
//! Animation transaction that moves the views. With a resize in the same frame that is the
//! resize's own transaction. Every other frame presents both together and moves nothing.

use super::{MacWindowState, present_with_transaction};
use gpui::{Bounds, PlatformUpperLayer, Scene, UpperLayerState, UpperPlace, UpperStep};
use objc2::{
    class, msg_send,
    rc::Retained,
    runtime::{AnyClass, AnyObject, Bool, ClassBuilder, Sel},
    sel,
};
use objc2_app_kit::{NSAutoresizingMaskOptions, NSView, NSWindowOrderingMode};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use objc2_quartz_core::{CALayer, CAMetalLayer, kCACornerCurveContinuous};
use parking_lot::Mutex;
use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    rc::{Rc, Weak},
    sync::OnceLock,
};

pub(super) struct UpperLayer {
    /// The app's view.
    under: Retained<NSView>,
    /// Holds and clips `layer`.
    view: Retained<NSView>,
    layer: Retained<CAMetalLayer>,
    state: UpperLayerState,
}

struct Handle(Weak<Mutex<MacWindowState>>);

/// # Safety
///
/// `under` must point to a live `NSView` that is in no other view hierarchy, on the main
/// thread.
pub(super) unsafe fn attach(
    window_state: &Rc<Mutex<MacWindowState>>,
    under: NonNull<c_void>,
) -> Option<Box<dyn PlatformUpperLayer>> {
    // SAFETY: The caller guarantees `under` is a live `NSView`.
    let under = unsafe { Retained::retain(under.as_ptr().cast::<NSView>()) }?;
    let (gpui_view, layer) = {
        let mut lock = window_state.lock();
        if lock.upper_layer.is_some() {
            return None;
        }
        (
            lock.native_view.as_ptr(),
            lock.renderer.renew_upper_layer()?,
        )
    };
    // SAFETY: The GPUI view is live and in the window's content view, and this runs on the
    // main thread. The window state is unlocked because AppKit calls back into the window as
    // its view hierarchy changes.
    let view = unsafe {
        let view: Retained<NSView> = msg_send![view_class(), new];
        view.setWantsLayer(true);
        let content_view: *mut AnyObject = msg_send![gpui_view, superview];
        // Each goes right above GPUI's view, so the app's ends up under the layer's.
        for upper in [&view, &under] {
            upper.setHidden(true);
            // Both keep their place from the window's bottom left until a frame moves them.
            upper.setAutoresizingMask(NSAutoresizingMaskOptions::ViewNotSizable);
            let _: () = msg_send![
                content_view,
                addSubview: &**upper,
                positioned: NSWindowOrderingMode::Above,
                relativeTo: gpui_view
            ];
        }
        view
    };
    if let Some(root) = view.layer() {
        // SAFETY: The constant is extern, from Quartz Core.
        root.setCornerCurve(unsafe { kCACornerCurveContinuous });
        root.setMasksToBounds(true);
        root.addSublayer(&layer);
    }
    window_state.lock().upper_layer = Some(UpperLayer {
        under,
        view,
        layer,
        state: UpperLayerState::default(),
    });
    Some(Box::new(Handle(Rc::downgrade(window_state))))
}

impl PlatformUpperLayer for Handle {
    fn is_shown(&self) -> bool {
        self.0.upgrade().is_some_and(|state| {
            let state = state.lock();
            let upper = state.upper_layer.as_ref();
            upper.is_some_and(|upper| upper.state.up().is_some())
        })
    }

    /// A layer frees its drawables when it goes, so one that is off the screen is swapped for
    /// an empty one.
    fn release(&self) {
        let Some(state) = self.0.upgrade() else {
            return;
        };
        let mut lock = state.lock();
        let ordered_in = lock.native_window().isVisible();
        if (lock.upper_layer.as_ref()).is_none_or(|upper| ordered_in && upper.state.up().is_some())
        {
            return;
        }
        let Some(fresh) = lock.renderer.renew_upper_layer() else {
            return;
        };
        let Some(upper) = lock.upper_layer.as_mut() else {
            return;
        };
        upper.state.placed(None);
        let old = std::mem::replace(&mut upper.layer, fresh.clone());
        let (under, view) = (upper.under.clone(), upper.view.clone());
        drop(lock);
        // Hidden already, unless the window left the screen with them shown.
        under.setHidden(true);
        view.setHidden(true);
        let root = view.layer();
        old.removeFromSuperlayer();
        if let Some(root) = root {
            root.addSublayer(&fresh);
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        let Some(state) = self.0.upgrade() else {
            return;
        };
        let upper = {
            let mut lock = state.lock();
            lock.renderer.remove_upper_layer();
            lock.upper_layer.take()
        };
        if let Some(upper) = upper {
            upper.view.removeFromSuperview();
            upper.under.removeFromSuperview();
        }
    }
}

/// A frame that changes the layers' place, between the opening of its transaction and
/// [`Placing::commit`].
pub(super) struct Placing {
    next: Option<UpperPlace>,
    /// The frame resizes the window: the transaction joins that one, which is sent later.
    resizes: bool,
    /// The frame's other presents were in a transaction already.
    transactional: bool,
}

/// `None` for a frame that leaves the layers where they are, and in a window without any.
pub(super) fn begin(state: &Rc<Mutex<MacWindowState>>, scene: &Scene) -> Option<Placing> {
    let lock = state.lock();
    let upper = lock.upper_layer.as_ref()?;
    // SAFETY: The state owns a live GPUI NSView.
    let height = unsafe { lock.native_view.cast::<NSView>().as_ref() }
        .frame()
        .size
        .height;
    let step = upper
        .state
        .step(scene, gpui::px(height as f32), lock.scale_factor());
    let UpperStep::Place(next) = step else {
        return None;
    };
    let placing = Placing {
        next,
        resizes: lock.restore_resize_redraw.is_some(),
        transactional: lock.renderer.presents_with_transaction(),
    };
    drop(lock);
    // Frames still on the GPU finish first, or one could land after this one's commit.
    present_with_transaction(state);
    state.lock().renderer.set_completes_before_present(true);
    // SAFETY: CATransaction's thread-local transaction starts here on the main thread, and
    // `Placing::commit` ends it.
    unsafe {
        let _: () = msg_send![class!(CATransaction), begin];
        let _: () = msg_send![class!(CATransaction), setDisableActions: true];
    }
    Some(placing)
}

impl Placing {
    /// Both targets are presented in the open transaction, or `drawn` is false and neither
    /// is: change the views with them if [`UpperLayerState::makes`] says so.
    pub(super) fn commit(self, state: &Rc<Mutex<MacWindowState>>, scene: &Scene, drawn: bool) {
        if UpperLayerState::makes(&self.next, drawn) {
            self.place(state, scene);
        }
        // SAFETY: `begin` opened this transaction on the same thread.
        unsafe {
            let _: () = msg_send![class!(CATransaction), commit];
            if !self.resizes {
                // Send the enclosing implicit transaction before the run loop's next flush.
                let _: () = msg_send![class!(CATransaction), flush];
            }
        }
        let mut lock = state.lock();
        if !self.resizes {
            lock.renderer.set_completes_before_present(false);
        }
        if !self.transactional {
            lock.renderer.set_presents_with_transaction(false);
        }
    }

    fn place(&self, state: &Rc<Mutex<MacWindowState>>, scene: &Scene) {
        let mut lock = state.lock();
        // SAFETY: The state owns a live GPUI NSView.
        let origin = unsafe { lock.native_view.cast::<NSView>().as_ref() }
            .frame()
            .origin;
        let Some(upper) = lock.upper_layer.as_mut() else {
            return;
        };
        upper.state.placed(self.next);
        let (under, view, layer) = (upper.under.clone(), upper.view.clone(), upper.layer.clone());
        // AppKit calls back into the window as its views change.
        drop(lock);
        if let Some(place) = &self.next {
            let mut frame = rect(place.view);
            frame.origin.x += origin.x;
            frame.origin.y += origin.y;
            under.setFrame(frame);
            view.setFrame(frame);
            if let Some(root) = view.layer() {
                root.setCornerRadius(place.corner_radius.into());
            }
            layer.setContentsScale(place.scale_factor.into());
            CALayer::setFrame(&layer, rect(place.target_in_view()));
            if let Some(painted) = scene.painted_upper() {
                (painted.layer.commit)();
            }
        }
        under.setHidden(self.next.is_none());
        view.setHidden(self.next.is_none());
    }
}

fn rect(bounds: Bounds<gpui::Pixels>) -> NSRect {
    NSRect::new(
        NSPoint::new(bounds.origin.x.into(), bounds.origin.y.into()),
        NSSize::new(bounds.size.width.into(), bounds.size.height.into()),
    )
}

/// A view that takes nothing: clicks, the keyboard and assistive technologies reach GPUI's.
fn view_class() -> &'static AnyClass {
    static CLASS: OnceLock<&'static AnyClass> = OnceLock::new();
    CLASS.get_or_init(|| {
        let name = c"GPUIUpperLayerView";
        let Some(mut decl) = ClassBuilder::new(name, class!(NSView)) else {
            // Another copy of GPUI in this process has registered the class.
            return AnyClass::get(name).unwrap_or(class!(NSView));
        };
        // SAFETY: Each function's signature matches its selector's Objective-C signature.
        unsafe {
            decl.add_method(
                sel!(hitTest:),
                no_view as extern "C" fn(_, Sel, NSPoint) -> *mut AnyObject,
            );
            decl.add_method(
                sel!(acceptsFirstResponder),
                no as extern "C" fn(_, Sel) -> Bool,
            );
            decl.add_method(
                sel!(isAccessibilityElement),
                no as extern "C" fn(_, Sel) -> Bool,
            );
            decl.add_method(
                sel!(accessibilityChildren),
                no_children as extern "C" fn(_, Sel) -> *mut AnyObject,
            );
        }
        decl.register()
    })
}

extern "C" fn no_view(_: &AnyObject, _: Sel, _: NSPoint) -> *mut AnyObject {
    ptr::null_mut()
}

extern "C" fn no_children(_: &AnyObject, _: Sel) -> *mut AnyObject {
    ptr::null_mut()
}

extern "C" fn no(_: &AnyObject, _: Sel) -> Bool {
    Bool::NO
}
