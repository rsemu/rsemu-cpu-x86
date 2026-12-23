//! A time-stamp counter the embedder supplies, and can share between the
//! cores of a machine.
//!
//! # What it is for
//!
//! By default a core counts for itself: `RDTSC`, `RDTSCP` and `RDMSR` of
//! `IA32_TIME_STAMP_COUNTER` read the clocks this core has been charged
//! ([`X86::tsc`](crate::X86::tsc)), and under rsemu's scheduler the cores on
//! one crystal are held to one counter by the scheduler itself
//! (`core::sched::TickCursor::shared_counter`). That default is deterministic
//! and nothing here changes it.
//!
//! An embedder that runs cores *without* that scheduler — one host thread a
//! core, as a user-mode personality does — has neither: each core's count is
//! its own work, the counts disagree, and none follows the embedder's clock.
//! Such an embedder usually also publishes a **paravirtual clock page** — the
//! Linux vDSO's `pvclock` page, XNU's commpage time data — from which the
//! guest computes the time *without entering the kernel*, as
//!
//! ```text
//! time = base_time + ((RDTSC − base_tsc) × multiplier >> shift)
//! ```
//!
//! which is only right when every core reads one counter and that counter
//! advances at the rate the page states against the clock `base_time` is on.
//!
//! [`X86::attach_tsc`](crate::X86::attach_tsc) hands a core such a counter:
//! a [`TscSource`]. Attach one source to every core of the machine and they
//! read one counter.
//!
//! # The two shapes
//!
//! * **A callback.** Implement [`TscSource`] on anything; `ticks` is called
//!   when an instruction reads the counter and at no other time. An
//!   [`AtomicU64`] is one already — a cell the embedder stores its own count
//!   into, which is the shape the RISC-V hart's `attach_time` takes.
//! * **A base and a rate over a clock**: [`ClockTsc`], which is
//!   `offset + nanoseconds × hz ÷ 10⁹` of a [`HostClock`] the embedder hands
//!   it. One `Arc<ClockTsc>` cloned into every core is "one base and rate
//!   shared by the cores of a machine", and [`ClockTsc::ticks_at`] is the
//!   same arithmetic for the embedder, so the pair it publishes in a clock
//!   page is exact rather than two readings taken a moment apart.
//!
//! # Determinism
//!
//! This crate never reads a host clock, and still does not: the clock is the
//! embedder's, behind [`HostClock`], and attaching a source is the opt-in.
//! A source driven by a clock the embedder steps itself is as deterministic
//! as that clock. One driven by the host's monotonic clock is a
//! non-deterministic input to the guest by construction, and it is the
//! embedder who decides that: a run that has to replay wraps the source (or
//! the clock) in one that records and replays its readings, which is what
//! the trait being the seam is for.
//!
//! # Writes, resets and snapshots
//!
//! A logical processor's counter is its own, and software may write it
//! (*Intel SDM* volume 3 §17.17.3, "Time-Stamp Counter Adjustment": a
//! `WRMSR` to `IA32_TIME_STAMP_COUNTER` moves that logical processor's
//! counter and no other's). So with a source attached each core
//! keeps a private **offset**, zero until written, and reads
//! `source + offset`:
//!
//! * `WRMSR IA32_TIME_STAMP_COUNTER` and
//!   [`X86::set_cycles`](crate::X86::set_cycles) set the offset so that the
//!   value written is what this core reads next, and counting goes on from
//!   there at the source's rate. The source and the other cores do not move
//!   — which also means a guest that writes the counter on one processor has
//!   desynchronised it from the rest, exactly as it would have on hardware.
//!   To move the counter for the whole machine, move the source
//!   ([`ClockTsc::set_at`]).
//! * `IA32_TSC_ADJUST` (`3Bh`) is not implemented, with or without a source:
//!   `CPUID.(EAX=07H,ECX=0):EBX[1]` is clear and the register is `#GP(0)`.
//!   The offset is the quantity it would expose.
//! * `IA32_TSC_AUX` is untouched: it is a register, not a counter.
//! * A power-on reset and a restored snapshot leave the offset at zero: the
//!   core reads the source exactly, as a processor leaves reset synchronised
//!   with its siblings. A warm reset and `INIT` leave it alone, as they leave
//!   the counter alone.
//! * **A snapshot does not carry the source's counter.** The source is the
//!   machine's clock and belongs to whoever attached it — wiring, as an
//!   address space is — so a snapshot's bytes are the same with and without
//!   one: the chunk holds the core's own count, which goes on being charged
//!   underneath and is what the counter continues from if the snapshot is
//!   restored into a core with no source. An embedder that snapshots a
//!   machine on a [`ClockTsc`] saves one reading of it beside the snapshot
//!   and gives it back with [`ClockTsc::set_at`] after the restore.
//!
//! # Engines
//!
//! No engine translates a read of the counter: `RDTSC`, `RDTSCP`, `RDMSR`
//! and `WRMSR` end a translated block and are executed by the interpreter
//! under `Jit` and `JitHost` as under `Interp`, so a source is read by the
//! same code under all three.

use ::core::fmt;
use alloc::sync::Arc;

use rsemu_core::sched::HostClock;
#[cfg(target_has_atomic = "64")]
use rsemu_core::sync::{AtomicU64, Ordering};

/// A time-stamp counter supplied from outside the core
/// ([`X86::attach_tsc`](crate::X86::attach_tsc); the [module](self) has the
/// whole contract).
///
/// `Send + Sync` because the cores that share one run on different threads,
/// and each calls it while holding its own session and nothing else.
pub trait TscSource: Send + Sync + fmt::Debug {
    /// The counter now.
    ///
    /// Called when an instruction reads the counter — `RDTSC`, `RDTSCP`,
    /// `RDMSR` — and when one writes it, to take the offset. It must not go
    /// backwards from one call to the next, on one thread or across several:
    /// a guest that sees the counter step back stops trusting it. It must not
    /// call back into the core that is reading it.
    fn ticks(&self) -> u64;
}

/// A cell the embedder stores its own count into.
#[cfg(target_has_atomic = "64")]
impl TscSource for AtomicU64 {
    #[inline]
    fn ticks(&self) -> u64 {
        self.load(Ordering::Relaxed)
    }
}

/// Nanoseconds in a second, the unit [`HostClock`] counts in.
const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// A counter that is a clock at a rate: `offset + nanoseconds × hz ÷ 10⁹`,
/// in exact integer arithmetic, of a [`HostClock`] the embedder supplies.
///
/// Share one between the cores of a machine by cloning the `Arc` it is held
/// in. The rate is fixed for the counter's life — it is what the part
/// reports as an invariant counter's, and what a clock page's multiplier was
/// computed from — and the base is [`set_at`](ClockTsc::set_at). A machine
/// whose rate has to change attaches a new counter to each core.
///
/// The clock decides what this is. Handed a clock the embedder advances
/// itself, it is deterministic; handed the host's monotonic clock
/// (`rsemu_core::host::clock::MonotonicClock`), it follows real time, which
/// is the embedder's explicit choice and not something this crate does on
/// its own.
#[cfg(target_has_atomic = "64")]
pub struct ClockTsc {
    clock: Arc<dyn HostClock>,
    hz: u64,
    /// What is added to the scaled clock reading. One word, so a reader
    /// racing [`ClockTsc::set_at`] sees the old base or the new one and
    /// never a mixture.
    offset: AtomicU64,
}

#[cfg(target_has_atomic = "64")]
impl ClockTsc {
    /// A counter advancing at `hz` ticks per second of `clock`, reading
    /// `clock`'s own nanoseconds scaled — an offset of zero — until
    /// [`set_at`](ClockTsc::set_at) says otherwise.
    #[must_use]
    pub fn new(clock: Arc<dyn HostClock>, hz: u64) -> ClockTsc {
        ClockTsc {
            clock,
            hz,
            offset: AtomicU64::new(0),
        }
    }

    /// The rate, in ticks per second of the clock.
    #[must_use]
    pub const fn hz(&self) -> u64 {
        self.hz
    }

    /// The clock this counter scales.
    #[must_use]
    pub fn clock(&self) -> &Arc<dyn HostClock> {
        &self.clock
    }

    /// `nanos` of the clock as ticks, before the offset: the floor of
    /// `nanos × hz ÷ 10⁹`, wrapping at sixty-four bits. Never a float, and
    /// never decreasing in `nanos` short of that wrap.
    #[inline]
    fn scaled(&self, nanos: u64) -> u64 {
        (u128::from(nanos) * u128::from(self.hz) / NANOS_PER_SECOND) as u64
    }

    /// What the counter reads when the clock reads `nanos`.
    ///
    /// The arithmetic [`ticks`](TscSource::ticks) does, for a reading the
    /// embedder already took: the `(clock, counter)` pair a paravirtual clock
    /// page publishes as its base is then one instant rather than two.
    #[inline]
    #[must_use]
    pub fn ticks_at(&self, nanos: u64) -> u64 {
        self.scaled(nanos)
            .wrapping_add(self.offset.load(Ordering::Relaxed))
    }

    /// Move the counter so that it reads `ticks` when the clock reads
    /// `nanos`, for every core that holds it.
    ///
    /// The base of "a base and a rate". Moving it backwards while a guest
    /// runs is the embedder's to avoid; it is meant for start-up and for
    /// giving a restored machine its counter back.
    pub fn set_at(&self, nanos: u64, ticks: u64) {
        self.offset
            .store(ticks.wrapping_sub(self.scaled(nanos)), Ordering::Relaxed);
    }
}

#[cfg(target_has_atomic = "64")]
impl TscSource for ClockTsc {
    #[inline]
    fn ticks(&self) -> u64 {
        self.ticks_at(self.clock.monotonic_nanos())
    }
}

#[cfg(target_has_atomic = "64")]
impl fmt::Debug for ClockTsc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // `HostClock` is not `Debug`; the rate and the base are what there
        // is to say.
        f.debug_struct("ClockTsc")
            .field("hz", &self.hz)
            .field("offset", &self.offset.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}
