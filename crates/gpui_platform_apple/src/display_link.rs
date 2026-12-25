use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Sel},
    sel,
};
use objc2_foundation::{NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes};
use objc2_quartz_core::CACurrentMediaTime;
pub use objc2_quartz_core::CADisplayLink;
use std::cell::{Cell, RefCell};
use std::time::Duration;

use gpui::{InputDraw, InputDrawTiming};

struct DisplayLinkTargetIvars {
    callback: Box<dyn Fn()>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DisplayLinkTargetIvars]
    struct DisplayLinkTarget;

    unsafe impl NSObjectProtocol for DisplayLinkTarget {}

    impl DisplayLinkTarget {
        #[unsafe(method(displayLinkFired:))]
        fn display_link_fired(&self, _link: &CADisplayLink) {
            // The callback may drop its `DisplayLink`, which calls `invalidate`
            // and releases the link's strong reference to `self`.
            let target = self.retain();
            (target.ivars().callback)();
        }
    }
);

impl DisplayLinkTarget {
    fn new(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Retained<Self> {
        let this = Self::alloc(main_thread).set_ivars(DisplayLinkTargetIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// A main-run-loop `CADisplayLink` shared across Apple platforms (macOS 14+ and
/// iOS/iPadOS).
///
/// Unlike `CAMetalDisplayLink`, `CADisplayLink` only paces frames: the renderer
/// acquires drawables from `CAMetalLayer` and presents them immediately instead
/// of queuing them for a `targetPresentationTimestamp` several refreshes ahead.
pub struct DisplayLink {
    link: Retained<CADisplayLink>,
    target: Retained<DisplayLinkTarget>,
    invalidated: Cell<bool>,
    _main_thread: MainThreadMarker,
}

impl DisplayLink {
    /// Starts delivering vsync ticks on the main run loop in common modes using
    /// the `CADisplayLink` returned by `create(target, selector)`.
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, false, create, callback)
    }

    /// Creates a `CADisplayLink` registered on the main run loop in common
    /// modes, initially paused until [`Self::set_paused`] resumes it.
    pub fn new_paused(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, true, create, callback)
    }

    fn build(
        main_thread: MainThreadMarker,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        let target = DisplayLinkTarget::new(main_thread, callback);
        let link = Self::attach(&target, paused, create);
        Self {
            link,
            target,
            invalidated: Cell::new(false),
            _main_thread: main_thread,
        }
    }

    fn attach(
        target: &DisplayLinkTarget,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
    ) -> Retained<CADisplayLink> {
        let link = create(target, sel!(displayLinkFired:));
        link.setPaused(paused);
        // SAFETY: `DisplayLinkTarget` is main-thread-only, so this runs on the
        // main thread, and the main run loop outlives the link.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        link
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// callback and paused state. Does nothing once invalidated.
    pub fn recreate(&mut self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        if self.is_invalidated() {
            return;
        }
        let paused = self.is_paused();
        self.link.invalidate();
        self.link = Self::attach(&self.target, paused, create);
    }

    /// Starts delivering vsync ticks for the main display on iOS/iPadOS.
    #[cfg(target_os = "ios")]
    pub fn for_main_display(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Self {
        Self::new(
            main_thread,
            |target, selector| {
                // SAFETY: `DisplayLink::new` supplies a target implementing `selector`.
                unsafe { CADisplayLink::displayLinkWithTarget_selector(target, selector) }
            },
            callback,
        )
    }

    pub fn set_paused(&self, paused: bool) {
        self.link.setPaused(paused);
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }

    pub fn invalidate(&self) {
        if !self.invalidated.replace(true) {
            self.link.invalidate();
        }
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated.get()
    }

    /// The refresh the tick being delivered is for. Read it during a tick: what the link's
    /// times mean while it is paused isn't documented.
    fn vsync(&self) -> Option<Vsync> {
        let next = self.link.targetTimestamp();
        let period = next - self.link.timestamp();
        (period.is_finite() && period > 0.).then_some(Vsync { next, period })
    }
}

/// The next vsync a display-link tick predicted and the refresh period then, in seconds of
/// `CACurrentMediaTime`.
#[derive(Clone, Copy, Debug)]
struct Vsync {
    next: f64,
    period: f64,
}

/// How long after its last tick a paused link's vsyncs are still extended, in seconds. An
/// error in the period grows with the pause: 59.94 Hz taken for 60 is off by 1 ms after this
/// long, as much as the times being compared.
const EXTEND_FOR: f64 = 1.;

impl Vsync {
    /// The first vsync after `now`. Once the predicted one has passed (the link is paused, or
    /// its tick is late), later ones follow at whole periods on a `fixed`-rate display; a
    /// variable-rate one may refresh at any time, so there it can't be told.
    fn after(self, now: f64, fixed: bool) -> Option<f64> {
        let past = now - self.next;
        if past < 0. {
            Some(self.next)
        } else if fixed && past <= EXTEND_FOR {
            Some(self.next + ((past / self.period).floor() + 1.) * self.period)
        } else {
            None
        }
    }
}

/// How long the frames drawn on input took since the link was last stopped, in seconds.
#[derive(Clone, Copy, Debug)]
struct Work {
    shortest: f64,
    last: f64,
}

/// Whether a frame for input may start `now`, or should wait for the next tick, and how long
/// before the next vsync it would be committed.
///
/// It waits only if its commit would land less than `margin` before that vsync, taken as too
/// late for the compositor: the tick's frame then reaches the screen at the same refresh. A
/// margin past the compositor's own deadline also holds back some that would have made it.
/// The estimate is the shortest frame seen, so an error in it starts a frame rather than
/// delaying one. If the tick's frame wouldn't make the next refresh either, it starts now.
fn input_draw(
    vsync: Option<Vsync>,
    fixed: bool,
    work: Option<Work>,
    margin: f64,
    now: f64,
) -> InputDrawTiming {
    let start = |before_vsync| InputDrawTiming {
        draw: InputDraw::Now,
        before_vsync,
    };
    let Some((vsync, next)) = vsync.and_then(|vsync| Some((vsync, vsync.after(now, fixed)?)))
    else {
        return start(None);
    };
    let work = work.unwrap_or(Work {
        shortest: 0.,
        last: 0.,
    });
    let left = next - (now + work.shortest);
    if left < 0. {
        // The commit falls in the refresh after.
        return start(None);
    }
    let before_vsync = Some(Duration::from_secs_f64(left));
    if left < margin && work.last + margin < vsync.period {
        InputDrawTiming {
            draw: InputDraw::AtTick,
            before_vsync,
        }
    } else {
        start(before_vsync)
    }
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        self.invalidate();
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DisplayLinkDebugState {
    pub attached: bool,
    pub active: bool,
    pub paused: bool,
    pub woken: bool,
}

#[derive(Default)]
struct FrameDemand {
    /// Whether the owner currently permits display-link ticks (e.g. visible and
    /// not inside a synchronous transaction draw).
    active: Cell<bool>,
    /// Whether GPUI asked for a frame since the current tick began.
    woken: Cell<bool>,
    /// Whether GPUI has presented since the previous tick began.
    presented: Cell<bool>,
}

impl FrameDemand {
    fn stop(&self) {
        self.active.set(false);
        self.presented.set(false);
    }

    fn wake(&self) -> bool {
        self.woken.set(true);
        self.active.get()
    }

    fn can_draw_early(&self) -> bool {
        self.active.get() && !self.presented.get()
    }

    fn begin_frame(&self) {
        self.woken.set(false);
        self.presented.set(false);
    }

    fn should_pause_after_frame(&self) -> bool {
        !self.presented.get() && !self.woken.get()
    }
}

/// Demand-driven `CADisplayLink` frame state shared with GPUI's frame waker so
/// that waking a paused link does not need to acquire a platform window lock.
///
/// The link pauses after any tick in which GPUI neither presented nor asked for
/// another frame, so an idle window receives no callbacks.
pub struct DisplayLinkFrames {
    link: RefCell<DisplayLink>,
    demand: FrameDemand,
    /// The last tick's; none until the link ticks for the display it is on.
    vsync: Cell<Option<Vsync>>,
    input_work: Cell<Option<Work>>,
    /// Seconds; 0 draws for input at once whatever the time.
    input_margin: Cell<f64>,
    last_input_draw: Cell<Option<InputDrawTiming>>,
}

impl DisplayLinkFrames {
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self {
            link: RefCell::new(DisplayLink::new_paused(main_thread, create, callback)),
            demand: FrameDemand::default(),
            vsync: Cell::new(None),
            input_work: Cell::new(None),
            input_margin: Cell::new(0.),
            last_input_draw: Cell::new(None),
        }
    }

    /// The window is on another display: the last tick says nothing of its refreshes.
    pub fn forget_vsync(&self) {
        self.vsync.set(None);
    }

    pub fn set_input_margin(&self, margin: Duration) {
        self.input_margin.set(margin.as_secs_f64());
    }

    pub fn last_input_draw(&self) -> Option<InputDrawTiming> {
        self.last_input_draw.get()
    }

    /// Runs `draw` for input now, or leaves it to the tick its wake already asked for. Call
    /// it with a wake pending. `fixed_rate` says whether the window's display refreshes at one
    /// fixed rate.
    pub fn draw_for_input(&self, fixed_rate: bool, draw: impl FnOnce()) {
        if !self.can_draw_early() {
            self.last_input_draw.set(Some(InputDrawTiming {
                draw: InputDraw::AlreadyPresented,
                before_vsync: None,
            }));
            return;
        }
        let started = CACurrentMediaTime();
        let work = self.input_work.get();
        let timing = input_draw(
            self.vsync.get(),
            fixed_rate,
            work,
            self.input_margin.get(),
            started,
        );
        self.last_input_draw.set(Some(timing));
        if timing.draw == InputDraw::AtTick {
            return;
        }
        self.clear_pending_wake();
        draw();
        if self.demand.presented.get() {
            let last = CACurrentMediaTime() - started;
            let shortest = work.map_or(last, |work| work.shortest.min(last));
            self.input_work.set(Some(Work { shortest, last }));
        }
    }

    pub fn resume(&self) {
        self.demand.active.set(true);
        self.link.borrow().set_paused(false);
    }

    pub fn stop(&self) {
        self.demand.stop();
        self.vsync.set(None);
        self.input_work.set(None);
        self.link.borrow().set_paused(true);
    }

    pub fn invalidate(&self) {
        self.demand.stop();
        self.link.borrow().invalidate();
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// frame demand and paused state.
    pub fn rebuild(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        self.vsync.set(None);
        self.link.borrow_mut().recreate(create);
    }

    pub fn wake(&self) {
        if self.demand.wake() {
            self.link.borrow().set_paused(false);
        }
    }

    pub fn has_pending_wake(&self) -> bool {
        self.demand.woken.get()
    }

    fn clear_pending_wake(&self) {
        self.demand.woken.set(false);
    }

    pub fn did_present(&self) {
        self.demand.presented.set(true);
    }

    /// Whether an input-triggered draw can present immediately without
    /// presenting more than once in the current refresh interval.
    fn can_draw_early(&self) -> bool {
        self.demand.can_draw_early()
    }

    pub fn begin_frame(&self) {
        self.demand.begin_frame();
        self.vsync.set(self.link.borrow().vsync());
    }

    /// Ends a tick, pausing the link if GPUI neither presented nor asked for
    /// another frame while it ran. Returns whether it paused.
    pub fn end_frame(&self) -> bool {
        let pause = self.demand.should_pause_after_frame();
        if pause {
            self.link.borrow().set_paused(true);
        }
        pause
    }

    pub fn debug_state(&self) -> DisplayLinkDebugState {
        DisplayLinkDebugState {
            attached: !self.link.borrow().is_invalidated(),
            active: self.demand.active.get(),
            paused: self.link.borrow().is_paused(),
            woken: self.demand.woken.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_pause_only_when_gpui_neither_presents_nor_asks_again() {
        let demand = FrameDemand::default();

        demand.begin_frame();
        demand.presented.set(true);
        assert!(
            !demand.should_pause_after_frame(),
            "a frame that presented keeps the link running"
        );

        demand.begin_frame();
        demand.wake();
        assert!(
            !demand.should_pause_after_frame(),
            "a wake during the tick, like a throttled frame's retry, keeps it running"
        );

        demand.wake();
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a wake before the tick was served by it"
        );

        demand.presented.set(true);
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a present before the tick, like an input-driven frame, was not this tick's"
        );

        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "an idle tick pauses the link"
        );
    }

    #[test]
    fn early_draws_cap_at_one_present_until_next_tick() {
        let demand = FrameDemand::default();
        assert!(
            !demand.can_draw_early(),
            "an inactive link does not draw early"
        );

        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "idle active window draws the first keypress immediately"
        );

        demand.presented.set(true);
        assert!(
            !demand.can_draw_early(),
            "a second keypress before vsync waits for the display-link tick"
        );

        demand.begin_frame();
        assert!(
            demand.can_draw_early(),
            "the next vsync tick re-allows an early draw once idle"
        );

        demand.presented.set(true);
        demand.stop();
        assert!(!demand.can_draw_early());
        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "stopping resets the presented flag"
        );
    }

    const MS: f64 = 1e-3;
    const MARGIN: f64 = MS;
    const WORK: Option<Work> = Some(Work {
        shortest: 0.5 * MS,
        last: 0.8 * MS,
    });

    fn draw(hz: f64, fixed: bool, work: Option<Work>, margin: f64, now: f64) -> InputDraw {
        let vsync = Vsync {
            next: 100.,
            period: 1. / hz,
        };
        input_draw(Some(vsync), fixed, work, margin, now).draw
    }

    /// Only a start whose commit lands inside the margin waits, at any rate, whether the
    /// link is running (the tick's own vsync) or paused (one some periods later).
    #[test]
    fn input_waits_only_when_its_commit_would_land_inside_the_margin() {
        for hz in [59.94, 60., 120., 144., 240.] {
            for periods in [0., 1., 7., 30.] {
                let vsync = 100. + periods / hz;
                for (before, expected) in [
                    (4.0, InputDraw::Now),
                    (1.6, InputDraw::Now),
                    (1.4, InputDraw::AtTick),
                    (0.6, InputDraw::AtTick),
                    // Committed after the vsync: it makes the one after.
                    (0.4, InputDraw::Now),
                    (0.1, InputDraw::Now),
                ] {
                    assert_eq!(
                        draw(hz, true, WORK, MARGIN, vsync - before * MS),
                        expected,
                        "{hz} Hz, {periods} periods on, {before} ms before the vsync"
                    );
                }
            }
        }
    }

    /// On every start of a refresh, a frame whose real commit is ahead of the margin is never
    /// held back, though the estimate is of a shorter one. The compositor's own deadline can
    /// be less than the margin, and a frame between the two is held.
    #[test]
    fn input_committed_ahead_of_the_margin_never_waits() {
        let work = 0.9 * MS;
        for hz in [60., 120.] {
            let mut waited = 0;
            for step in 0..1000 {
                let now = 100. - f64::from(step) / 1000. / hz;
                if draw(hz, true, WORK, MARGIN, now) == InputDraw::AtTick {
                    waited += 1;
                    assert!(100. - (now + work) < MARGIN, "{hz} Hz, step {step}");
                }
            }
            assert!(waited > 0);
        }
    }

    #[test]
    fn a_variable_rate_display_is_predicted_only_up_to_its_ticks_own_vsync() {
        assert_eq!(
            draw(120., false, WORK, MARGIN, 100. - MS),
            InputDraw::AtTick
        );
        assert_eq!(
            draw(120., false, WORK, MARGIN, 100. + 1. / 120. - MS),
            InputDraw::Now
        );
    }

    #[test]
    fn input_draws_at_once_when_nothing_can_be_told_or_gained() {
        let late = 100. - MS;
        let unknown = input_draw(None, true, WORK, MARGIN, late);
        assert_eq!((unknown.draw, unknown.before_vsync), (InputDraw::Now, None));
        assert_eq!(draw(60., true, WORK, 0., late), InputDraw::Now, "off");
        assert_eq!(
            draw(60., true, WORK, MARGIN, late + EXTEND_FOR + 1. / 60.),
            InputDraw::Now,
            "a grid too old to extend"
        );
        let slow = Some(Work {
            shortest: 0.5 * MS,
            last: 7.5 * MS,
        });
        assert_eq!(
            draw(120., true, slow, MARGIN, late),
            InputDraw::Now,
            "the tick's frame would miss too"
        );
        assert_eq!(draw(60., true, slow, MARGIN, late), InputDraw::AtTick);
        assert_eq!(
            draw(60., true, None, MARGIN, late + 0.5 * MS),
            InputDraw::AtTick
        );
    }
}
