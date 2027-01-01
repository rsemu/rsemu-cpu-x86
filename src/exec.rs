//! The interpreter: decode, execute, and the flag rules.
//!
//! # The bus is the clock
//!
//! Every guest access goes through [`AddressSpace`] one transfer at a time and
//! charges the part's bus-cycle cost — four clocks on an 8088 with no wait
//! states, two on a 386. There is no table of instruction lengths:
//! `add [bp+di-64h], cl` reads its operand, writes it back, and pays for both
//! because the accesses happened, and a device watching the bus sees them in
//! the order hardware would.
//!
//! What this does *not* model is the overlap between the bus interface unit
//! and the execution unit. A real 8088 prefetches while the previous
//! instruction is still executing, so its instruction time is roughly the
//! larger of the two rather than their sum. Here the prefetch queue is filled
//! at instruction boundaries and refilled on demand, and every fetch is
//! charged, so a cycle count taken over a long run is an upper bound. That is
//! a deliberate trade: getting the T-state-exact overlap right means modelling
//! the microcode, and the accuracy that actually matters for correctness —
//! *which* accesses happen, in what order, with what values — is checked
//! against hardware in [`conformance`](super).
//!
//! # One interpreter, four parts
//!
//! [`Variant`] selects the behaviour rather than a second module, because the
//! generations really are close to a superset chain. The places where they are
//! not are each marked in the code and listed here, because they are exactly
//! the places a "just widen it to 32 bits" rewrite silently breaks:
//!
//! | Behaviour | 8086/8088 | 80386/80486 |
//! | --- | --- | --- |
//! | Address arithmetic | `segment << 4 + offset`, 20 bits, wraps at 1 MiB | cached base `+` offset, 32 bits, limit-checked, then paged |
//! | An offset past the end of a segment | wraps within the segment | `#GP(0)`, or `#SS(0)` through `SS` |
//! | `PUSH SP` | pushes the **decremented** value | pushes the value before the decrement |
//! | Shift and rotate count | the whole of `CL` | `CL & 31` |
//! | A shift by zero | still writes the operand back | does nothing at all |
//! | `#DE`'s return address | the **next** instruction | the faulting instruction |
//! | `MOV Sreg,r/m` with `reg` 4-7 | aliases down onto `ES`-`DS` | `FS`, `GS`, then `#UD` |
//! | `0F` | `POP CS` | the two-byte opcode escape |
//! | `60`-`6F` | aliases of `JO`-`JG` | `PUSHA` through `OUTSW` |
//! | An unassigned encoding | does something | `#UD` |
//!
//! # The undefined flags
//!
//! Intel documents a dozen instructions as leaving some flags undefined. The
//! silicon is not undefined, merely unspecified, and software has been found
//! to depend on it. Each of the following was measured against
//! `SingleStepTests/8088` — hardware output, not anyone's emulator — rather
//! than guessed, and each is implemented where it is described:
//!
//! | Instruction | Officially undefined | What the 8088 actually does | Vectors |
//! | --- | --- | --- | --- |
//! | `AND`, `OR`, `XOR`, `TEST` | `AF` | cleared, always ([`Exec::logic_flags`]) | exact |
//! | `SHL`/`SAL` | `AF` | bit 4 of the result — the microcode is an `ADD dst,dst` ([`Exec::shift_value`]) | exact |
//! | `SHR`, `SAR` | `AF` | cleared | exact |
//! | `MUL` | `SF`, `ZF`, `AF`, `PF` | set from the **high half** of the product: `ZF` if it is zero, `SF` from its top bit, `PF` from its low byte, `AF` cleared ([`Exec::mul_flags`]) | exact |
//! | `DAA`, `DAS` | `OF` | from the *single* correcting add or subtract of `0x00`/`0x06`/`0x60`/`0x66`; and the high correction's threshold moves with `AF` ([`Exec::decimal_adjust`]) | exact |
//! | `AAA`, `AAS` | `OF`, `SF`, `ZF`, `PF` | from an 8-bit `AL ± 6` that happens even when no adjustment is needed, with an operand of zero ([`Exec::ascii_adjust`]) | exact |
//! | `AAM 0` | all | the flags of a zero result, then a divide error ([`Exec::aam`]) | exact |
//! | `AAD` | `OF`, `AF`, `CF` | the adjustment really is an addition and sets them ([`Exec::aad`]) | exact |
//! | `SETMO` (`D0`-`D3` `/6`) | all | the operand becomes all ones and the flags follow it as a logical result | exact |
//! | `IMUL` | `SF`, `ZF`, `AF`, `PF` | the sign-corrected magnitude loop's residue; modelled as `MUL`'s rule | ~66% |
//! | `DIV`, `IDIV` | all | `CF` is the complement of the quotient's top bit (exact); the rest are the last trial subtraction's ([`Exec::cord`]) | ~35% |
//!
//! The last two rows are the whole of `conformance::KNOWN_FAILURES`, and the
//! percentages there are measured rather than estimated.
//!
//! One result that is not a flag belongs in the same list, because it is the
//! same kind of surprise: a shift or rotate **by zero** still writes its
//! operand back *on an 8086*. Nothing changes and no flag moves, but the write
//! happens on the bus, where a memory-mapped device would see it.
//!
//! # Faults restart the instruction
//!
//! Every memory access returns a [`Result`], and a fault propagates out of the
//! instruction with `?`. [`Exec::instruction`] snapshots the register file
//! before decoding and restores it on the way out, so `CS:EIP` points at the
//! *first byte of the faulting instruction*, prefixes included, which is what
//! a restartable fault means and what demand paging needs. Writes that already
//! reached the bus are not undone — no interpreter can undo them, and the
//! architecture does not require it for the instructions that can fault
//! part-way.
//!
//! # Sources
//!
//! Intel's *iAPX 86/88 User's Manual* for the 8086 instruction semantics, the
//! flag definitions and the timing tables; the *80386 Programmer's Reference
//! Manual* for everything from chapter 2 onward — the 32-bit forms, the
//! protection model, paging, and the exception vectors and error codes; and
//! `docs/cpu/x86.md` for the rest. The undefined-flag column above is
//! measurement, and the measurement is reproducible by anyone with the corpus.
//! No copyleft emulator was consulted.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::error::BusError;
use rsemu_core::exec::{Access as ExitAccess, Exit, ExitReason};
use rsemu_core::rand::Stream;
use rsemu_core::sched::{Stops, TickCursor};
use rsemu_core::space::{
    AccessCache, AccessPurpose, AddressSpace, DirectSpan, MemAttrs, MemResult, Perms, ReadCache,
};
use rsemu_core::value::{Endian, Width};

use super::fpu::{Sse, X87};
use super::hostexit::{FaultDetail, HostExits};
use super::isa::{self, Arg, Bits, Fields, Op, Rep, seg};
use super::paging::{self, Tlb};
use super::prot::{self, Sys, cr0, dr6, dr7};
use super::tsc::TscSource;
use super::{Config, Lines, Regs, Variant, flags, linear};

pub(crate) mod observe;

use observe::Observing;

/// Clocks the reset sequence spends before the first fetch.
const RESET_CLOCKS: u32 = 7;

/// How many iterations of a repeated string instruction one step executes
/// before it hands the core back, with the instruction pointer on the prefix
/// and the count and indexes saying how far it got.
///
/// A repeat is interruptible between iterations and restarts from its
/// registers, so stopping here is the path an interrupt already takes
/// ([`Exec::string`]) and is invisible to the guest except as time. What it
/// bounds is the *host*: nothing can arrive on an interrupt pin while a step
/// is executing, because the scheduler that would advance a timer is waiting
/// for that step to return — so without a bound `rep lodsb` with `ECX` of
/// `0xffffffff` was four thousand million iterations in one step, and with
/// `RCX` of all ones it never returned at all, to the scheduler, to a
/// stop-the-world safe point, or to a host trying to shut the machine down.
///
/// Sixty-five thousand five hundred and thirty-six, which is one more than a
/// 16-bit count can ask for: a repeat on an 8086, or under a 16-bit address
/// size anywhere, runs exactly as it did, hardware-corpus cycle counts
/// included.
const REP_SLICE: u32 = 0x1_0000;

/// Type 0: divide error.
pub(super) const VEC_DIVIDE: u8 = 0;
/// Type 1: debug — single step, and the 386's `ICEBP`.
pub(super) const VEC_DEBUG: u8 = 1;
/// Type 2: NMI.
pub(super) const VEC_NMI: u8 = 2;
/// Type 3: the one-byte breakpoint.
pub(super) const VEC_BREAKPOINT: u8 = 3;
/// Type 4: `INTO`.
pub(super) const VEC_OVERFLOW: u8 = 4;
/// Type 5: `BOUND` found the index outside its limits.
pub(super) const VEC_BOUND: u8 = 5;
/// Type 6: invalid opcode.
pub(super) const VEC_UD: u8 = 6;
/// Type 7: no coprocessor — `CR0.EM` or `CR0.TS` and an escape instruction.
pub(super) const VEC_NM: u8 = 7;
/// Type 8: double fault.
pub(super) const VEC_DF: u8 = 8;
/// Type 10: an invalid task state segment.
pub(super) const VEC_TS: u8 = 10;
/// Type 11: a segment the descriptor says is not present.
pub(super) const VEC_NP: u8 = 11;
/// Type 12: a stack-segment fault.
pub(super) const VEC_SS: u8 = 12;
/// Type 13: general protection.
pub(super) const VEC_GP: u8 = 13;
/// Type 14: page fault.
pub(super) const VEC_PF: u8 = 14;
/// Type 16: the x87 floating-point error.
///
/// Deferred, unlike every other entry in this list: the instruction that
/// raised the exception completes, and this vector is taken by the *next*
/// floating-point instruction or `FWAIT` (*Intel SDM* volume 1 §8.7).
pub(super) const VEC_MF: u8 = 16;
/// Type 19: the SIMD floating-point exception, which is not deferred.
pub(super) const VEC_XM: u8 = 19;

// ---------------------------------------------------------------------------
// Faults
// ---------------------------------------------------------------------------

/// One exception on its way out of an instruction.
///
/// The error code is an [`Option`] rather than a zero because whether one is
/// pushed at all is part of the vector's definition: a handler for `#GP` pops
/// one, a handler for `#UD` does not, and pushing a spurious zero desynchronises
/// the stack in a way that is very hard to see afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Fault {
    /// The interrupt vector to take.
    pub vector: u8,
    /// The error code, where the vector has one.
    pub error: Option<u32>,
}

impl Fault {
    /// A fault with no error code.
    pub(super) const fn bare(vector: u8) -> Fault {
        Fault {
            vector,
            error: None,
        }
    }

    /// A fault with an error code.
    pub(super) const fn coded(vector: u8, error: u32) -> Fault {
        Fault {
            vector,
            error: Some(error),
        }
    }

    /// `#GP` with a selector, or with zero where the fault is not about one.
    pub(super) const fn gp(error: u32) -> Fault {
        Fault::coded(VEC_GP, error)
    }

    /// Whether this vector is "contributory" for the purposes of the
    /// double-fault rule: an exception that arises from executing an
    /// instruction, as opposed to one the program asked for.
    ///
    /// 80386 Programmer's Reference Manual §9.8.4.2, "Double Fault".
    pub(super) const fn is_contributory(self) -> bool {
        matches!(self.vector, VEC_DIVIDE | VEC_TS | VEC_NP | VEC_SS | VEC_GP)
    }
}

/// The result of anything that can fault.
pub(super) type Ex<T> = Result<T, Fault>;

/// Where an event being delivered came from — which the vector number alone
/// does not say on x86, because one vector can be all three.
///
/// A real-mode PC's timer interrupt arrives on vector 8, the double fault's
/// number; its BIOS is called with `INT 10h`, the x87 error's. The handler
/// cannot tell them apart either, which is exactly why the `exc` trace
/// channel must: "the guest took 18 double faults a second" is a very
/// different finding from "the timer ran". Nothing but [`Lines::count_event`]
/// reads this — delivery itself is identical for all four, bar `INT n`'s gate
/// privilege check, which [`Exec::software_interrupt`] makes before it.
///
/// [`Lines::count_event`]: super::Lines::count_event
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The processor raised it: a fault, a trap, `INT3`, `INTO`, `ICEBP`, a
    /// single step, a double fault.
    Exception,
    /// `INT n` — the two-byte `CD ib`, whatever `n` is.
    Software,
    /// Acknowledged off `INTR`, with the vector the controller supplied.
    External,
    /// The `NMI` pin.
    Nmi,
}

// ---------------------------------------------------------------------------
// The prefetch queue
// ---------------------------------------------------------------------------

/// The bus interface unit's instruction queue.
///
/// Four bytes on an 8088, six on an 8086, sixteen on a 386. It is not an
/// implementation detail on the 8086: the queue status lines are pins, an
/// interrupted string instruction restarts from it, and self-modifying code
/// that writes within a few bytes of `IP` behaves differently because of it —
/// which is why `docs/cpu/x86.md` calls self-modifying code mandatory rather
/// than optional.
///
/// The queue holds the bytes at `CS:IP` through `CS:IP+len-1`, so the offset
/// the bus interface unit fetches next is always `IP + len`. Keeping that
/// invariant rather than a separate fetch pointer means a snapshot of `IP` and
/// the queue contents is a complete description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Queue {
    bytes: [u8; 16],
    len: u8,
    depth: u8,
}

impl Queue {
    /// An empty queue of the depth this part has.
    pub(super) const fn new(variant: Variant) -> Queue {
        Queue {
            bytes: [0; 16],
            len: 0,
            depth: variant.queue_bytes(),
        }
    }

    /// Discard everything, as a control transfer does.
    pub(super) const fn flush(&mut self) {
        self.len = 0;
    }

    /// How many bytes are queued.
    pub(super) const fn len(&self) -> u8 {
        self.len
    }

    /// How many bytes the queue holds when full.
    pub(super) const fn depth(&self) -> u8 {
        self.depth
    }

    fn push(&mut self, byte: u8) {
        if self.len < self.depth {
            self.bytes[self.len as usize] = byte;
            self.len += 1;
        }
    }

    fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        let byte = self.bytes[0];
        // Shifting a few bytes down beats the modular arithmetic a ring buffer
        // would need on every single instruction byte.
        let mut i = 1usize;
        while i < self.len as usize {
            self.bytes[i - 1] = self.bytes[i];
            i += 1;
        }
        self.len -= 1;
        Some(byte)
    }

    /// The queued bytes, oldest first.
    pub(super) fn contents(&self) -> Vec<u8> {
        self.bytes[..self.len as usize].to_vec()
    }

    /// Replace the contents, as if the bus interface unit had fetched them.
    ///
    /// # Errors
    ///
    /// If more bytes are given than the queue holds.
    pub(super) fn install(&mut self, bytes: &[u8]) -> Result<(), ()> {
        if bytes.len() > self.depth as usize {
            return Err(());
        }
        self.len = bytes.len() as u8;
        self.bytes[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Execution state
// ---------------------------------------------------------------------------

/// The architectural state one core owns.
///
/// Split from [`super::X86`] because the interrupt *lines* live outside the
/// lock: a device asserting `INTR` from inside a CPU-initiated MMIO write
/// would otherwise re-enter the CPU's own critical section and deadlock (the
/// re-entrancy contract, `ROADMAP.md` §4.7).
#[derive(Debug, Clone)]
pub(super) struct State {
    /// The general register file.
    pub regs: Regs,
    /// The system registers: segment caches, descriptor tables, `CR0`-`CR3`.
    pub sys: Sys,
    /// The x87 register stack, its control, status and tag words, and the
    /// instruction and data pointers `FNSTENV` writes.
    pub x87: X87,
    /// The sixteen `XMM` registers and `MXCSR`.
    pub sse: Sse,
    /// The translation-lookaside buffer. Derived state: never serialized.
    pub tlb: Tlb,
    /// Clock cycles elapsed since power-on — the charge side of the
    /// time-stamp counter.
    ///
    /// Elapsed rather than executed — a halted processor's counter counts the
    /// halt (`X86::run_budget`, *Intel SDM* vol. 3B §17.17.1).
    ///
    /// **Not what `RDTSC` reads.** This counter is charged whole instructions,
    /// so it runs ahead of the processor's position in its clock domain by
    /// whatever the instruction in flight overran the scheduler's grant by,
    /// and that overrun is [`State::debt`]. [`State::tsc`] takes it back off
    /// again; this field is the raw count every other consumer — the cycle
    /// tables, the differential harness, `X86::cycles` — measures against.
    pub cycles: u64,
    /// Set by `HLT`; cleared by any interrupt or reset.
    pub halted: bool,
    /// Set by a triple fault. Only a reset clears it, which is what the
    /// `SHUTDOWN` bus cycle means: the chipset is expected to notice and pull
    /// `RESET`.
    pub shutdown: bool,
    /// A reset was requested and its sequence has not run yet.
    pub reset_pending: bool,
    /// The processor is stopped awaiting a Start-Up.
    ///
    /// Where an INIT leaves an application processor, and the one halt nothing
    /// but a Start-Up ends: an `INTR` or an `NMI` arriving here stays pending
    /// rather than being taken (SDM Vol 3A §8.4.2, *MultiProcessor
    /// Specification* v1.4 §B.4). Distinct from [`halted`](State::halted),
    /// which any interrupt leaves.
    pub wait_for_sipi: bool,
    /// Interrupts are inhibited for the next instruction.
    ///
    /// Set by `MOV SS,x`, `POP SS`, `LSS` and `STI` so that the `SS:ESP` pair
    /// can be reloaded atomically.
    pub int_shadow: bool,
    /// The bus interface unit's queue.
    pub queue: Queue,
    /// Where the instruction stream was last fetched from. Derived state:
    /// never serialized.
    pub fetch: FetchWindow,
    /// Instructions this core has decoded lately, keyed on their own bytes.
    /// Derived state: never serialized, and a clone of it is empty.
    pub decoded: DecodeMemo,
    /// The pages of plain memory this core has read lately, resolved to their
    /// stores: every operand load and every page-table entry of a walk comes
    /// through [`Exec::bus_read`], and most of them land in a handful of
    /// pages. Derived state: never serialized, and a clone of it is empty.
    pub reads: ReadCache,
    /// This core's own way to the plain RAM it stores into: every operand
    /// store, every pushed frame and every accessed-bit write-back goes
    /// through [`Exec::phys_write`], and nearly all of them land in RAM.
    /// Derived state: never serialized, and a clone of it is empty.
    pub stores: AccessCache,
    /// The last value driven on the data bus.
    ///
    /// An 8086 has no bus-error input: an access nothing answers leaves the
    /// previous value on the bus, and that is what the CPU reads.
    pub open_bus: u8,
    /// How many accesses an address space refused.
    pub faults: u64,
    /// Physical address of the most recent refused access.
    pub last_fault: u64,
    /// Clocks owed to the next scheduler budget.
    ///
    /// An x86 cannot be stopped mid-instruction, so a budget that runs out
    /// part-way through one is overshot. The scheduler refuses a `Consumed`
    /// larger than the budget it handed out — rightly, since that would put
    /// the domain ahead of the timeline — so the overshoot is carried here and
    /// charged against the next budget instead. Architectural, because a
    /// restored machine that forgot its debt runs one instruction free.
    pub debt: u64,
    /// The linear address of the host breakpoint this core last stopped at,
    /// which the next instruction to start executes through rather than
    /// stopping on again. See `Exec::host_breakpoint`.
    ///
    /// Not architectural and not in the snapshot: it belongs to the host's
    /// breakpoints, which are configuration rather than state.
    pub break_resume: Option<u64>,
    /// The time-stamp counter the embedder supplied (`crate::tsc`,
    /// `X86::attach_tsc`), or `None`: a core that counts for itself, off
    /// [`State::cycles`].
    ///
    /// Wiring, not state — never serialized, and carried across a power-on
    /// reset and a restore by the two places that replace a `State` whole
    /// ([`State::rewire`]). It is here rather than beside the state because
    /// only the instruction that reads the counter wants it: in the session
    /// it would be a field every interpreter borrow is built with, which is
    /// a cost on every `step` for something a guest asks for now and then.
    pub tsc_source: Option<Arc<dyn TscSource>>,
    /// What this core adds to [`State::tsc_source`] to make the counter its
    /// guest reads: zero until the guest or the host writes the counter, and
    /// unused without a source.
    ///
    /// Not in the snapshot, like the source it is measured against: a
    /// power-on reset and a restore leave a core reading its source exactly.
    pub tsc_offset: u64,
    /// Debug-exception conditions held over to the next instruction boundary
    /// — `DR6` bits, `BS` and `B0`-`B3` — because the instruction that raised
    /// them also set the interrupt shadow.
    ///
    /// A `MOV SS` or `POP SS` holds a debug exception pending until after the
    /// instruction that follows it, so that the `SS:RSP` pair is reloaded
    /// before any handler can run (*Intel SDM* volume 3 §6.8.3). Architectural
    /// — a snapshot taken between the two instructions has a trap owed — and
    /// in the snapshot.
    pub pending_db: u32,
    /// The generator `RDRAND` and `RDSEED` draw from: a seeded SplitMix64
    /// (`core::rand::Stream`).
    ///
    /// Its *seed* is configuration — the `seed` property mixed with the
    /// instance path, or `X86::set_random_seed` — and is not in the snapshot;
    /// how far the guest has drawn is, as [`rng_draws`](State::rng_draws), so
    /// a restored machine hands out the numbers that come next rather than the
    /// ones it already handed out.
    pub rng: Stream,
    /// How many 64-bit draws [`rng`](State::rng) has made since its seed. The
    /// snapshot carries this rather than the generator's raw position so that
    /// a chunk from before the generator existed — zero draws — restores to
    /// the start of whatever stream the restoring core is seeded with.
    pub rng_draws: u64,
}

/// The physical page the instruction stream was last fetched from, resolved
/// to the store behind it.
///
/// # What it replaces
///
/// Every instruction byte used to be its own [`AddressSpace::read`]: the
/// topology read guard, the dispatch table, the flat entry, the permission and
/// constraint checks, and then one byte out of a store. A real x86-64 Linux
/// boot makes 3.9 fetches per instruction and that path was 193 host
/// instructions each — a quarter of the interpreter. The bytes of one
/// instruction are nearly always in one page and so are the next
/// instruction's, so the *resolution* is kept and only the byte is read again.
///
/// # What it does not replace
///
/// Anything architectural. The segment-limit or canonical check, the
/// translation, the clock charge and the open-bus latch are all still made per
/// byte by [`Exec::fetch_at`], in the order they always were; this caches only
/// the part of the bus read that is a property of the *machine's memory map*
/// and is the same for every byte of a page.
///
/// # Why it cannot go stale
///
/// * It holds no bytes. The store is read live, with the same relaxed loads
///   the address space makes, so self-modifying code is seen exactly as it was
///   before — there is no copy to invalidate.
/// * It is keyed on the **physical** page after the A20 gate, so a `CR3`
///   reload, an `INVLPG`, a mode switch and a toggled gate all simply produce
///   a different key.
/// * A retopology moves [`AddressSpace::generation`], which is compared on
///   every use. A bank switch does not — and [`DirectSpan`] refuses a rebasable
///   mapping for exactly that reason, so such a page is remembered as *slow*
///   and every byte of it takes the call.
///
/// Derived state (`CLAUDE.md`, *Devices*): never serialized, and a restored
/// machine refills it on its first fetch.
#[derive(Debug, Clone)]
pub(super) struct FetchWindow {
    /// The physical address of the page, or `u64::MAX` when nothing is cached
    /// — which no page address equals, since its low twelve bits are set.
    page: u64,
    /// The topology generation the resolution was taken under.
    generation: u64,
    /// The permission the reads were resolved for.
    need: Perms,
    /// The store behind the page, or `None` for a page that has to keep
    /// taking the address space: a device, a hole, a banked window.
    span: Option<DirectSpan>,
}

impl FetchWindow {
    /// The granule: a 4 KiB page, the smallest any paging mode maps, so one
    /// translation always covers the whole window.
    const PAGE: u64 = 0x1000;

    const fn new() -> FetchWindow {
        FetchWindow {
            page: u64::MAX,
            generation: 0,
            need: Perms::NONE,
            span: None,
        }
    }

    /// Whether the page last fetched from was resolved to a store, for the
    /// tests that have to know which of the two paths they exercised.
    #[cfg(test)]
    pub(super) fn is_direct(&self) -> bool {
        self.span.is_some()
    }

    /// The byte at physical `addr`, if this window resolves it directly.
    ///
    /// Refilled first when it describes another page, another topology or
    /// another permission, so a miss costs one probe per *page* rather than
    /// one per byte — a page of MMIO included.
    #[inline]
    fn read(&mut self, mem: &AddressSpace, addr: u64, need: Perms) -> Option<u8> {
        self.span_at(mem, addr, need)?
            .read_u8(addr & (Self::PAGE - 1))
    }

    /// The store behind the page holding physical `addr`, if it has one the
    /// window may read directly. The span starts at the page, not at `addr`.
    ///
    /// `inline(always)`, where `CLAUDE.md` asks for no more than `#[inline]`,
    /// for the reason `ReadCache::span_at` gives for the same attribute: this
    /// is three compares and it has two callers, so LLVM kept it as a call —
    /// thirty host instructions per guest instruction of prologue, epilogue
    /// and an `Option` passed back through memory, measured on
    /// `benches/x86_dispatch --interp`. The probe it makes on a miss is
    /// [`FetchWindow::fill`], which stays out of line.
    #[inline(always)]
    fn span_at(&mut self, mem: &AddressSpace, addr: u64, need: Perms) -> Option<&DirectSpan> {
        let page = addr & !(Self::PAGE - 1);
        let generation = mem.generation();
        if self.page != page || self.generation != generation || self.need != need {
            self.fill(mem, page, generation, need);
        }
        self.span.as_ref()
    }

    #[inline(never)]
    fn fill(&mut self, mem: &AddressSpace, page: u64, generation: u64, need: Perms) {
        self.span = mem.direct_span(page, Self::PAGE, need);
        self.page = page;
        self.need = need;
        // The span's own generation where there is one: it was read under the
        // guard that walked the map. Otherwise the one read before the probe,
        // which is the older of the two a racing retopology could leave and so
        // the one that makes the next use probe again.
        self.generation = self
            .span
            .as_ref()
            .map_or(generation, DirectSpan::generation);
    }
}

/// Where an instruction's memory operand address comes from, if it has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EaKind {
    /// No memory operand.
    None,
    /// A register plus the signed displacement. Resolve the register
    /// number (including REX.B) and segment once, and read it each time.
    Base { segment: u8, register: u8 },
    /// The other ModRM addressing forms.
    ModRm,
    /// The direct-offset moves, whose address is their immediate.
    Direct,
}

/// What can be resolved about an operand from its encoding. The
/// register number includes the extension bits, but the value, effective
/// address and all architectural checks are still taken at execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operand {
    Register(u8),
    Memory,
    Immediate,
    Other(Arg),
}

impl Operand {
    fn of(f: &Fields, arg: Arg) -> Self {
        match arg {
            Arg::Eb | Arg::Ev | Arg::Ew | Arg::Ed | Arg::Ey => {
                if f.modrm.is_some_and(|m| m.is_register()) {
                    Self::Register(f.rm_num())
                } else {
                    Self::Memory
                }
            }
            Arg::Gb | Arg::Gv | Arg::Gw | Arg::Gy => Self::Register(f.reg_num()),
            Arg::By => Self::Register(f.vvvv()),
            Arg::Rb | Arg::Rv => Self::Register(f.opcode_reg()),
            Arg::Ax => Self::Register(0),
            Arg::Ob | Arg::Ov => Self::Memory,
            Arg::Ib | Arg::Iw | Arg::Iv | Arg::Iz | Arg::Ibs => Self::Immediate,
            _ => Self::Other(arg),
        }
    }
}

/// What an instruction's decode settles before anything executes: the facts
/// [`Exec::instruction`] derives from [`Fields`] **and from nothing else**,
/// worked out once beside the decode rather than once per execution.
///
/// Each is a pure function of the fields, which is what lets the memo carry
/// it: no register, no mode bit and no part-specific question is in here.
/// (The 8086's effective-address clock charge depends on the part and is not
/// — [`Exec::prepare_ea`] still makes it.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    /// The operand width this encoding fixes, in bytes ([`Exec::width`]).
    size: u8,
    /// The operation's base clock charge ([`Op::clocks`]).
    clocks: u32,
    /// Whether, and how, a memory operand address is computed
    /// ([`Exec::prepare_ea`]).
    ea: EaKind,
    /// Whether the instruction asserts `LOCK#` ([`Exec::locks_the_bus`]).
    locks: bool,
    /// Whether [`Exec::execute`] can go straight to its integer dispatch:
    /// the encoding is not an x87 escape opcode, not VEX, and not an x87, MMX
    /// or SSE operation — the five families it routes elsewhere first.
    integer: bool,
    /// A fault can only find RIP, RSP and EFLAGS changed. Only these
    /// need saving on entry, the rest can be copied on fault.
    late_entry: bool,
    /// Resolved once for ordinary integer arithmetic, tests and moves.
    dst: Operand,
    src: Operand,
}

impl Plan {
    fn of(f: &Fields) -> Plan {
        let insn = f.insn;
        // Asked of the operand kind rather than listed here, because the list
        // was already wrong once: `Arg::Ed` — `MOVSXD`'s source — was missing,
        // so a `movsxd rax, [rbx]` computed no address and read from `ds:0`.
        //
        // The x87 escapes are the exception, and they are one on purpose: the
        // processor computes the address before it knows what the operation
        // is, so it does so even for the `reg` values that decode to nothing.
        // A part with no floating-point unit then performs the read anyway
        // for a coprocessor that never answers, and the hardware corpus
        // records that bus cycle — without this clause it would come from
        // `ds:0`.
        let escape = !f.two_byte && matches!(f.opcode, 0xd8..=0xdf);
        let wants_memory = escape
            || [insn.dst, insn.src, insn.aux]
                .iter()
                .any(|a| a.uses_modrm_memory());
        let ea = if let Some(m) = f.modrm
            && !m.is_register()
            && wants_memory
        {
            // Neither a SIB nor the displacement-only or IP-relative form.
            if matches!(f.addrsize, 4 | 8) && m.rm != 4 && !(m.rm == 5 && m.md == 0) {
                EaKind::Base {
                    segment: f.mem_segment(),
                    register: f.rm_num(),
                }
            } else {
                EaKind::ModRm
            }
        } else if [insn.dst, insn.src]
            .iter()
            .any(|a| matches!(a, Arg::Ob | Arg::Ov))
        {
            // The direct-offset moves carry their address in the immediate
            // field and have no ModRM byte at all.
            EaKind::Direct
        } else {
            EaKind::None
        };
        let dst = Operand::of(f, insn.dst);
        let src = Operand::of(f, insn.src);
        let locks = Exec::locks_the_bus(f);
        let integer =
            !(escape || f.is_vex() || insn.op.is_x87() || insn.is_mmx() || insn.op.is_simd());
        // The simple integer operations only write a general register
        // after the last check that can fault. A memory ALU destination
        // can still fault after changing flags. A stack access can move
        // RSP before a fault, as when POP reads the stack successfully
        // and faults on the destination. Save both values alongside the
        // starting IP. A segment PUSH or POP has an Other operand and
        // keeps the full image, as do system moves and locked retries.
        let late_entry = integer
            && !locks
            && match insn.op {
                Op::MOV => !matches!(dst, Operand::Other(_)) && !matches!(src, Operand::Other(_)),
                Op::PUSH | Op::POP => !matches!(dst, Operand::Other(_)),
                Op::LEA
                | Op::MOVZX
                | Op::MOVSX
                | Op::MOVSXD
                | Op::ADD
                | Op::ADC
                | Op::SUB
                | Op::SBB
                | Op::AND
                | Op::OR
                | Op::XOR
                | Op::INC
                | Op::DEC
                | Op::NOT
                | Op::NEG
                | Op::CMP
                | Op::TEST
                | Op::JMP
                | Op::JCXZ
                | Op::NOP
                | Op::CALL
                | Op::RET => true,
                op => op.is_conditional_jump() || op.is_setcc() || op.is_cmov(),
            };
        Plan {
            size: Exec::width(f),
            dst,
            src,
            late_entry,
            clocks: insn.op.clocks(),
            ea,
            locks,
            integer,
        }
    }
}

/// One decoded instruction and what follows from it: what
/// [`Exec::instruction`] works from, and one slot of a [`DecodeMemo`].
#[derive(Debug, Clone, Copy)]
struct Decoded {
    /// The instruction's first eight bytes, the first in the low byte, and
    /// zero past its end.
    lo: u64,
    /// Its ninth to fifteenth, likewise.
    hi: u64,
    /// Its last byte, which is what a fetch leaves on the open bus.
    last: u8,
    /// The decode of exactly those bytes, at [`Fields::bits`].
    fields: Fields,
    /// What the fields settle.
    plan: Plan,
}

impl Decoded {
    /// A decode that came from somewhere other than the memo, so has no
    /// bytes to be found by.
    fn unkeyed(fields: Fields) -> Decoded {
        Decoded {
            lo: 0,
            hi: 0,
            last: 0,
            plan: Plan::of(&fields),
            fields,
        }
    }

    /// Bytes `at .. at + n` of a page-sized `span`, the first in the low
    /// byte, for `n` up to eight and a range that stays inside the page.
    /// Whatever lies above the `n`th byte of the answer is not specified; the
    /// caller masks.
    ///
    /// Read as the **aligned** eight-byte words that hold them, one or two,
    /// because that is what a store serves in a single host load
    /// (`RamStore::read_value`, with `ram-wide`) where an unaligned read of
    /// any width is a loop over byte cells — and an instruction starts at
    /// whatever address it starts at. A page is a whole number of words, so
    /// an aligned word never leaves it. The words are read little-endian,
    /// which is the order the bytes are stored in; a big-endian region, which
    /// no x86 memory is, is read a byte at a time instead.
    #[inline]
    fn window(span: &DirectSpan, at: u64, n: u64) -> Option<u64> {
        if !matches!(span.endian(), Endian::Little) {
            let mut value = 0u64;
            let mut i = 0;
            while i < n.min(8) {
                value |= u64::from(span.read_u8(at + i)?) << (8 * i);
                i += 1;
            }
            return Some(value);
        }
        let word = at & !7;
        let skip = at & 7;
        let first = span.read_value(word, Width::U64)? >> (8 * skip);
        if skip + n <= 8 {
            return Some(first);
        }
        // The rest is in the next word, and `skip` is not zero here.
        let second = span.read_value(word + 8, Width::U64)?;
        Some(first | (second << (8 * (8 - skip))))
    }

    /// The mask of the low `n` bytes, for `n` up to eight.
    #[inline]
    const fn low_bytes(n: u64) -> u64 {
        if n >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * n)) - 1
        }
    }
}

/// A memo of [`isa::decode_stream_with`], for the in-page fetch.
///
/// # Why it needs no invalidation
///
/// Decoding is a pure function of three things: the opcode map, the code
/// segment's width, and the instruction's bytes. It reads the stream one byte
/// at a time and what it has read so far decides whether it reads another, so
/// if the first `n` bytes at `rIP` are the `n` bytes of an instruction it
/// decoded before — under the same map and width — it reads those `n` and
/// stops, and returns what it returned then. The memo is **keyed on all
/// three** and holds nothing else: no address, no page, no generation. A slot
/// is *found* by the instruction's linear address, which is only a hash; what
/// makes a slot the answer is that its bytes are the bytes in memory now,
/// compared — every one of them — against the store the fetch would have
/// read.
///
/// So nothing can make an entry stale. Self-modifying code changes the bytes
/// and the comparison fails; a `CR3` reload, a mode switch or a retopology
/// puts other bytes at the address and the comparison fails; a far jump into
/// a segment of another width changes the width, which is compared. The map
/// is a property of the part and the in-page fetch is only reached on the 386
/// map, so it is constant for a core's life — and [`Fields::map`] is compared
/// anyway.
///
/// # What it does not skip
///
/// Anything [`Exec::decode_in_page`] does around the decode: the limit check,
/// the fetch translation, the window, and — from the entry's length and last
/// byte — the clocks, the instruction pointer and the open-bus latch. A hit
/// reads every byte of the instruction from guest memory, as a miss does; it
/// only does not *decode* them.
///
/// # What else a slot carries
///
/// A [`Plan`]: the handful of facts [`Exec::instruction`] derives from the
/// fields alone before it executes anything. They are functions of the
/// decode, so they are keyed exactly as it is.
///
/// In a build with debug assertions every hit is checked against a fresh
/// decode, so every test that executes an instruction is a test of this.
///
/// Derived state (`CLAUDE.md`, *Devices*): never serialized, and [`Clone`]
/// yields an empty memo, as [`ReadCache`]'s does and for its reason.
#[derive(Debug, Default)]
pub(super) struct DecodeMemo {
    /// Empty until the first decode, so constructing a core allocates
    /// nothing — and an 8086, which never reaches the in-page fetch, never
    /// allocates at all.
    slots: Vec<Decoded>,
}

impl Clone for DecodeMemo {
    fn clone(&self) -> DecodeMemo {
        DecodeMemo::new()
    }
}

impl DecodeMemo {
    /// The longest instruction remembered: the architectural limit, past
    /// which the 386 raises `#GP` rather than executing.
    const MAX_LEN: usize = 15;

    /// How many instructions are remembered. A power of two, because the
    /// index is a mask.
    const SLOTS: usize = 4096;

    const fn new() -> DecodeMemo {
        DecodeMemo { slots: Vec::new() }
    }

    /// Whether nothing is remembered, for the tests.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Where an instruction at linear `lin` is looked for. A hash and nothing
    /// more: the page number is folded onto the offset so that two pages of
    /// code do not contend for the same slots byte for byte.
    #[inline]
    pub(super) const fn index(lin: u64) -> usize {
        (lin ^ (lin >> 12)) as usize & (Self::SLOTS - 1)
    }

    /// The slot holding the decode of the instruction at linear `lin`, if
    /// the memo has it: decoded at `bits`, no longer than the `run` bytes
    /// left in the page, and equal in every byte to what `span` holds at
    /// `base` now.
    #[inline]
    fn lookup(
        &self,
        lin: u64,
        bits: Bits,
        run: u64,
        span: &DirectSpan,
        base: u64,
    ) -> Option<usize> {
        let index = Self::index(lin);
        let slot = self.slots.get(index)?;
        let len = u64::from(slot.fields.len);
        // An empty slot has a length of zero, which no instruction has.
        if slot.fields.bits != bits || len.wrapping_sub(1) >= run {
            return None;
        }
        // Most encodings fit within the first naturally aligned word.
        // Compare those directly so a hit does not set up a second
        // read or enter the byte-wise path for big-endian mappings.
        let skip = base & 7;
        if skip + len <= 8 && span.endian() == Endian::Little {
            let word = span.read_value(base - skip, Width::U64)?;
            let different = (word >> (8 * skip)) ^ slot.lo;
            return (different & Decoded::low_bytes(len) == 0).then_some(index);
        }
        let lo = Decoded::window(span, base, len.min(8))?;
        if (lo ^ slot.lo) & Decoded::low_bytes(len) != 0 {
            return None;
        }
        if len > 8 {
            let hi = Decoded::window(span, base + 8, len - 8)?;
            if (hi ^ slot.hi) & Decoded::low_bytes(len - 8) != 0 {
                return None;
            }
        }
        Some(index)
    }

    /// Capture the key as the decoder pulls each byte. A second read of
    /// RAM after decoding could remember the old instruction under new
    /// bytes written by a sibling core. Only complete encodings up to the
    /// architectural limit enter the memo.
    #[inline(never)]
    fn decode(
        &mut self,
        lin: u64,
        map: isa::Gen,
        bits: Bits,
        mut read: impl FnMut(u64) -> Option<u8>,
    ) -> Option<usize> {
        let mut key = [0u8; 16];
        let mut taken = 0usize;
        let fields = isa::decode_stream_with(map, bits, &mut || {
            if taken == Self::MAX_LEN {
                return None;
            }
            let byte = read(taken as u64)?;
            key[taken] = byte;
            taken += 1;
            Some(byte)
        });
        if fields.truncated || taken == 0 || taken != usize::from(fields.len) {
            return None;
        }
        let last = key[taken - 1];
        let packed = u128::from_le_bytes(key);
        let lo = packed as u64;
        let hi = (packed >> 64) as u64;
        if self.slots.is_empty() {
            // An entry of length zero matches nothing.
            let mut empty = Decoded::unkeyed(fields);
            empty.fields.len = 0;
            self.slots.resize(Self::SLOTS, empty);
        }
        let index = Self::index(lin);
        *self.slots.get_mut(index)? = Decoded {
            lo,
            hi,
            last,
            fields,
            plan: Plan::of(&fields),
        };
        Some(index)
    }
}

impl State {
    /// Drop everything resolved against the memory space, because the core is
    /// being attached to another one.
    ///
    /// A resolution is valid for a topology generation, and that is a counter
    /// each space keeps for itself: the new space may well stand at the number
    /// the old one did, and would then be read through the old one's stores.
    pub(super) fn forget_memory(&mut self) {
        self.fetch = FetchWindow::new();
        self.reads.clear();
        self.stores.clear();
    }

    /// The time-stamp counter as the guest reads it (`RDTSC`, `RDMSR`
    /// `IA32_TIME_STAMP_COUNTER`): **where this processor stands in its clock
    /// domain**, which is what the *Intel SDM* volume 3B §17.17.1 calls an
    /// invariant TSC — a counter driven by the crystal at a constant rate, the
    /// same one for every processor on it, whatever any of them is executing.
    ///
    /// [`State::cycles`] is not that number on its own, and `bias` is the
    /// difference ([`Position::counter_bias`], zero on a core no scheduler is
    /// driving). Two things pull the two apart, and both are the scheduler's
    /// business rather than the guest's:
    ///
    /// * **The overrun.** An instruction cannot be stopped part-way, so the
    ///   last one of a round charges past the end of the grant. The scheduler
    ///   is told the grant was spent and the rest is carried as
    ///   [`State::debt`], so the counter is read without it at both ends: the
    ///   debt comes off here, and what was charged past the grant comes off
    ///   through the bias. A counter that showed either would stand ahead of
    ///   this processor's own clock domain, and so ahead of every other
    ///   processor on the crystal.
    /// * **The turn.** Two processors on one crystal each execute a whole
    ///   round from its start, one after the other, so the one that goes
    ///   second spends its turn at positions the first has already read the
    ///   counter at — while its guest code runs *after* the first's and can
    ///   order the two reads through memory. A crystal has one counter
    ///   (`TickCursor::shared_counter`), and the bias carries how far behind it
    ///   this reader stands.
    #[inline]
    #[must_use]
    pub(super) fn tsc(&self, bias: u64) -> u64 {
        self.cycles.wrapping_sub(self.debt).wrapping_add(bias)
    }

    /// Move the counter to `value`, as `WRMSR IA32_TIME_STAMP_COUNTER` and an
    /// engine hand-over do (*Intel SDM* volume 3 §17.17.3).
    ///
    /// Through the same bias a read applies, so that the very next `RDTSC`
    /// reads `value` back wherever in the round this processor stands — and so
    /// that counting goes on from there at the crystal's rate, because what a
    /// write moves is the counter and not the processor.
    pub(super) fn set_tsc(&mut self, value: u64, bias: u64) {
        self.cycles = value.wrapping_add(self.debt).wrapping_sub(bias);
    }

    /// Take over the wiring of the state this one replaces — a power-on
    /// reset's, a restored snapshot's — which is the counter source
    /// ([`State::tsc_source`]). The offset is not taken: the new state reads
    /// the source exactly.
    pub(super) fn rewire(&mut self, old: &mut State) {
        self.tsc_source = old.tsc_source.take();
    }

    /// Power-on state, before the reset sequence has run.
    pub(super) fn new(variant: Variant) -> State {
        let (regs, sys) = if variant.is_32bit() {
            let mut regs = Regs::new();
            regs.cs = 0xf000;
            regs.rip = 0xfff0;
            regs.eflags = flags::ALWAYS_SET;
            regs.rdx = u64::from(variant.reset_signature());
            (regs, Sys::reset())
        } else {
            (Regs::new(), Sys::reset_8086())
        };
        State {
            regs,
            sys,
            x87: X87::new(),
            sse: Sse::new(),
            tlb: Tlb::new(variant.buffers()),
            cycles: 0,
            halted: false,
            shutdown: false,
            reset_pending: true,
            wait_for_sipi: false,
            int_shadow: false,
            queue: Queue::new(variant),
            fetch: FetchWindow::new(),
            decoded: DecodeMemo::new(),
            reads: ReadCache::new(),
            stores: AccessCache::new(),
            open_bus: 0,
            faults: 0,
            last_fault: 0,
            debt: 0,
            break_resume: None,
            tsc_source: None,
            tsc_offset: 0,
            pending_db: 0,
            rng: Stream::new(0),
            rng_draws: 0,
        }
    }

    /// The next sixty-four bits of the `RDRAND`/`RDSEED` stream.
    pub(super) fn random(&mut self) -> u64 {
        self.rng_draws = self.rng_draws.wrapping_add(1);
        self.rng.next_u64()
    }

    /// Put the `RDRAND`/`RDSEED` stream `draws` draws past `seed`.
    pub(super) fn seed_random(&mut self, seed: u64, draws: u64) {
        self.rng = Stream::new(seed);
        self.rng.skip(draws);
        self.rng_draws = draws;
    }
}

/// What a locked instruction's write of its operand checks against: the
/// last read it made, and whether a write found the location changed.
///
/// The bus lock excludes the other locked instructions on the space and not
/// a sibling's plain store, which could land between a locked instruction's
/// read and its write and be overwritten. Linux's x86 spinlocks are taken by
/// a `LOCK CMPXCHG` and released by a plain `MOV`, so that is a release
/// lost and a lock held for ever. So a locked instruction's write of the
/// location it last read stores only if the location still holds that
/// value, as one host compare-exchange where it is plain RAM
/// (`SpaceView::compare_exchange_ram`) — and where the store cannot make
/// that of the operand's width, its bytes checked as a unit and then stored
/// ([`Exec::locked_write_bytes`]); when it does not, the write is not
/// made, `lost` is set, and the instruction is executed again with the
/// register file it was executed with. Under the bus lock
/// nothing else changes the location, so on one host thread the first
/// attempt is the only one.
#[derive(Debug, Clone, Copy, Default)]
struct LockWatch {
    /// The last read: post-A20 physical address, size, value.
    last: Option<(u64, u8, u64)>,
    /// The last read that lay on two pages and was made a byte at a time
    /// ([`Exec::linear_read_split`]): where each byte is, how many, and the
    /// value. `last` is then only its final byte.
    split: Option<([u64; 8], u8, u64)>,
    /// A write found the location changed since it was read.
    lost: bool,
}

/// One step's worth of execution, borrowing everything it needs.
///
/// Created per step rather than stored: it holds the per-instruction
/// bookkeeping — the effective address, the restart point — that is
/// meaningless between instructions, and dropping it makes that explicit.
pub(super) struct Exec<'a> {
    pub(super) state: &'a mut State,
    pub(super) mem: &'a AddressSpace,
    pub(super) io: Option<&'a AddressSpace>,
    pub(super) cfg: &'a Config,
    pub(super) lines: &'a Lines,
    pub(super) attrs: MemAttrs,
    /// The memory operand's `(segment register, offset)`, computed once.
    pub(super) ea: Option<(u8, u64)>,
    /// The register file as it was before this instruction began, so a fault
    /// can restart it.
    pub(super) entry: Regs,
    /// Where the current instruction started, prefixes included, so a string
    /// operation interrupted between iterations can be restarted.
    pub(super) start_ip: u64,
    /// Clocks this step has charged.
    pub(super) used: u64,
    /// How deep the exception delivery is: 0 while executing, 1 while
    /// delivering a fault, 2 while delivering a double fault.
    pub(super) nesting: u8,
    /// The guest-**physical** pages this borrow has written, de-duplicated.
    ///
    /// The self-modifying-code hook `jit::dispatch` asks a host for: *the
    /// pages this master wrote*, so that a translation lifted from one of them
    /// is thrown away before the next block runs. x86 makes a coherent
    /// instruction cache architectural, so it is not optional there — and it
    /// is collected in [`Exec::phys_write`] rather than at the two call sites
    /// above it, because that is the one funnel every guest write goes
    /// through: a block's store, an interpreted instruction's store, a task
    /// switch's, and the accessed/dirty write-back of a page-table walk.
    ///
    /// Physical and post-A20, because that is what the block cache matches
    /// against — `cpu::x86::lift::Lifted::page` is physical at the other end.
    /// Costs the interpreter one eight-way compare per bus write whether or
    /// not this build has a translation runtime, which is noise beside the
    /// address-space write it accompanies, and is not worth a second
    /// `cfg`-gated field to avoid.
    pub(super) wrote: [u64; WROTE_PAGES],
    /// How many of [`Exec::wrote`] are live.
    pub(super) wrote_n: u8,
    /// Set when a write landed on a ninth distinct page, so the list is no
    /// longer the whole truth and a translation cache must throw everything
    /// away rather than trust it.
    pub(super) wrote_over: bool,
    /// Where the scheduler learns how far into its round this core has got,
    /// or `None` on a core nothing scheduled. See [`Position`].
    ///
    /// Published from [`Exec::publish_position`], which the four bus entry
    /// points call and nothing else does — see that method for why that is the
    /// only place it may be published from if the three engines are to stay
    /// indistinguishable.
    ///
    /// `Option<&_>` rather than an owned clone, and one borrow for the cursor
    /// and the number published from: an [`Exec`] is built **per guest
    /// instruction** under the interpreter, so every field it carries is copied
    /// on every one of them, and a niche-optimised reference is one word.
    pub(super) position: Option<&'a Position>,
    /// What an access asks whether it moved the end of the budget in
    /// ([`Exec::settle`]): [`Position::stops`], borrowed out once so the
    /// question is one load and a branch when no scheduled call is under way.
    stops: Option<&'a Stops>,
    /// The run's allowance in this borrow's clocks — compared against
    /// [`Exec::used`] — which an access may lower ([`Exec::settle`]).
    /// `u64::MAX` until a caller gives it one.
    pub(super) room: u64,
    /// What the host asked to see, or `None` when it asked nothing — which is
    /// the common case and the reason this is an `Option`: every check below
    /// is one predictable branch on it. See [`Exec::with_host`].
    pub(super) host: Option<&'a HostExits>,
    /// The exit this borrow produced, for the run loop to collect.
    pub(super) exit: Option<Exit>,
    /// The decoded length of the instruction in flight, prefixes included, or
    /// zero while it is still being fetched — which is how a fault exit tells
    /// a fetch fault from a data one.
    pub(super) insn_len: u8,
    /// `CR2` as it stood when this borrow began, put back by a `#PF` that
    /// leaves the core: latching it is part of *delivering* a page fault, and
    /// a fault the host takes is not delivered.
    pub(super) cr2_entry: u64,
    /// The address space's refusal of an access this instruction made, when
    /// the host takes faults ([`ExitReason::FAULT`] in its mask): the first
    /// one since the instruction began, until the linear-address layer turns
    /// it into a fault ([`Exec::bus_check`]).
    ///
    /// Recorded only for a host that takes faults. A PC has no bus-error
    /// input and keeps its open-bus model; a level-3 host's address space
    /// *is* the process's memory map, and its refusal is what a page fault
    /// is there — a store to a read-only mapping, a fetch from one without
    /// `PROT_EXEC`, a load from nothing — so it has to stop the instruction
    /// rather than read `0xff` or drop the store and carry on.
    refused: Option<BusError>,
    /// Inside a `LOCK`-prefixed instruction (or an implicitly locked
    /// `XCHG`), the last bus read it made, so that the write of the same
    /// location stores only if the location still holds what was read
    /// ([`LockWatch`]). `None` outside one.
    lock_watch: Option<LockWatch>,
    /// The data breakpoints (`DR0`-`DR3` armed by `DR7`) this instruction's
    /// accesses have hit, as `DR6`'s `B0`-`B3` bits. A data breakpoint is a
    /// *trap*: reported once the instruction has completed, and forgotten if
    /// it faults, because the restarted instruction makes the access again.
    db_hits: u32,
    /// This step ended a repeated string instruction part-way, with `RIP`
    /// back on its prefix to resume it ([`Exec::string`]).
    rep_suspended: bool,
    /// The access watch a consumer attached (`core::exec::observe`), or
    /// `None` when there is none — which is the common case and the whole of
    /// its cost: [`Exec::read_mem`] and [`Exec::write_mem`] test this once
    /// and go on. See [`observe`].
    observe: Option<&'a mut Observing>,
}

/// Where this core publishes its position (`core::sched::TickCursor`), and
/// the number it publishes from.
///
/// # Why not `State::cycles`
///
/// `State::cycles` is what the time-stamp counter is read off, and three
/// things move it that the scheduler's accounting never sees: a guest's
/// `WRMSR` to `IA32_TSC` (*Intel SDM* volume 3 §17.17.3),
/// [`X86::set_cycles`](super::X86::set_cycles) handing a count over from
/// another engine, and a `HLT` that consumes a whole budget while charging
/// nothing. The scheduler measures a published position against where the
/// forest stands in this core's domain ([`TickCursor::anchor`]), and a live
/// position is not capped at the round, so publishing that count would let one
/// guest `WRMSR` carry every lazily advanced device on the board arbitrarily
/// far into the future, and one `HLT` would leave the core publishing behind
/// its own domain for the rest of the run.
///
/// So the number published is the scheduler's own: `origin`, set at the top of
/// every `run` call to the anchor plus the cycle debt this core carries into it
/// ([`X86::run_budget`](super::X86::run_budget)), advanced by what each step
/// reports, plus what the step in progress has charged ([`Exec::used`]).
/// Nothing a guest executes can reach it.
///
/// It is also what the counter a guest reads is measured *against*
/// ([`Position::counter_bias`], [`State::tsc`]): the position without the
/// debt, and capped at [`Position::ceiling`], is where this processor stands
/// in its clock domain, which is the quantity two processors on one crystal
/// have to agree on.
#[derive(Debug)]
pub(super) struct Position {
    /// The cursor the machine layer handed this core.
    pub(super) cursor: TickCursor,
    /// What is published when the step now executing has charged nothing:
    /// the forest's count for this core's domain when the `run` call began,
    /// plus the debt carried into it, plus every step's clocks since.
    pub(super) origin: u64,
    /// The position this round's grant ends at — the forest's count when the
    /// `run` call began, plus the ticks it was handed — or `u64::MAX` before
    /// the first grant.
    ///
    /// Where the *time-stamp counter* stops (`State::tsc`), not where
    /// execution does: an instruction that overruns the budget is executed in
    /// full and charged in full, and the scheduler carries the overrun into
    /// the next round rather than letting this core's domain run past the
    /// timeline. A counter read past here would say the opposite to every
    /// other processor on the crystal.
    pub(super) ceiling: u64,
    /// What this `run` call's accesses ask whether they moved the end of
    /// the budget in (`core::sched::TickCursor::stops`, [`Exec::settle`]):
    /// taken where the call re-anchors [`Position::origin`] and dropped as it
    /// returns, because it answers for that one round. `None` outside a
    /// scheduled call.
    pub(super) stops: Option<Stops>,
}

impl Position {
    /// What this core's clock domain adds to its own charge count to make the
    /// counter a guest reads: `lag − overrun`, as a wrapping delta
    /// ([`State::tsc`]).
    ///
    /// `used` is what the step in progress has charged and `debt` the overrun
    /// carried into this round, so `origin + used − debt` is where this core
    /// stands in the domain — the published position without the part the
    /// scheduler has not handed out. Capped at the grant, raised to the
    /// crystal's own counter, and the difference from the uncapped position is
    /// what the counter is read through.
    ///
    /// **This is the one place a `TickCursor`'s shared counter is moved**, so
    /// nothing but a guest reading the time-stamp counter moves it.
    #[inline]
    #[must_use]
    pub(super) fn counter_bias(&self, used: u64, debt: u64) -> u64 {
        let own = self.origin.wrapping_add(used).wrapping_sub(debt);
        self.cursor
            .shared_counter(own.min(self.ceiling))
            .wrapping_sub(own)
    }
}

/// How many distinct written pages one borrow remembers before it gives up and
/// says *everything*.
///
/// Twenty-four. The widest thing one x86 instruction can do is two
/// page-crossing eight-byte accesses — four data pages — under a four-level
/// walk that sets an accessed bit at each level of each, which is at most
/// twenty and in practice never more than three; an exception delivered on top
/// of it pushes a frame into pages the walk has already named. The overflow
/// flag is what makes the bound safe rather than merely generous, and the
/// consumer's answer to it is to throw every translation away.
pub(super) const WROTE_PAGES: usize = 24;

impl<'a> Exec<'a> {
    /// Borrow a core for one step.
    pub(super) fn new(
        state: &'a mut State,
        mem: &'a AddressSpace,
        io: Option<&'a AddressSpace>,
        cfg: &'a Config,
        lines: &'a Lines,
    ) -> Exec<'a> {
        let attrs = MemAttrs::DEFAULT.with_requester(cfg.requester);
        let entry = state.regs;
        let cr2_entry = state.sys.cr2;
        Exec {
            state,
            mem,
            io,
            cfg,
            lines,
            attrs,
            ea: None,
            entry,
            start_ip: 0,
            used: 0,
            nesting: 0,
            wrote: [0; WROTE_PAGES],
            wrote_n: 0,
            wrote_over: false,
            position: None,
            stops: None,
            room: u64::MAX,
            host: None,
            exit: None,
            insn_len: 0,
            cr2_entry,
            refused: None,
            lock_watch: None,
            db_hits: 0,
            rep_suspended: false,
            observe: None,
        }
    }

    /// Put the per-step bookkeeping back to what [`Exec::new`] leaves it at,
    /// between two steps of one borrow.
    ///
    /// Everything `new` initialises is either here or is deliberately kept:
    ///
    /// * [`Exec::used`] accumulates — it is the charge of the whole borrow,
    ///   which is what the published position and the time-stamp counter are
    ///   measured with.
    /// * [`Exec::entry`] and [`Exec::start_ip`] are written by every path
    ///   that goes on to read them, before it does: [`Exec::instruction`]
    ///   before a fault is returned, and the interrupt paths before they
    ///   deliver. Copying the register file here as well would be the second
    ///   copy per instruction `new` used to make.
    /// * [`Exec::wrote`]'s entries past [`Exec::wrote_n`] are never read.
    #[inline]
    pub(super) fn rearm(&mut self) {
        self.ea = None;
        self.nesting = 0;
        self.wrote_n = 0;
        self.wrote_over = false;
        self.exit = None;
        self.insn_len = 0;
        self.cr2_entry = self.state.sys.cr2;
        // A refusal no linear access claimed — a page-walk read, a descriptor
        // fetch — belongs to the instruction that made it, not the next one.
        self.refused = None;
        self.db_hits = 0;
        self.rep_suspended = false;
    }

    /// Lend this borrow what the host has armed (`core::exec`, issue #35).
    ///
    /// Attached only when something *is* armed, so that a core nobody asked
    /// anything of runs exactly the code it ran before this existed, plus one
    /// test of a `None` per instruction.
    pub(super) fn with_host(mut self, host: &'a HostExits) -> Exec<'a> {
        if host.active() {
            self.host = Some(host);
        }
        self
    }

    /// Whether `reason` leaves the core rather than being taken by the guest.
    #[inline]
    pub(super) fn exits(&self, reason: ExitReason) -> bool {
        self.host.is_some_and(|host| host.exits(reason))
    }

    /// The linear address the next instruction will be fetched from.
    ///
    /// The address [`Exec::fetch_at`] reaches for its first byte, computed
    /// without fetching, checking a limit or translating anything — so asking
    /// it has no effect a guest could see.
    pub(super) fn fetch_linear(&self) -> u64 {
        let rip = self.state.regs.rip;
        if self.legacy() {
            return linear(self.state.regs.cs, rip as u16);
        }
        if self.sixty_four() {
            return rip;
        }
        prot::linear32(self.state.sys.seg(seg::CS).base, rip)
    }

    /// Stop at a host-armed breakpoint, if the next instruction starts on one
    /// (issue #36).
    ///
    /// Checked where `Exec::step` is about to begin an instruction — after the
    /// interrupt check, so an interrupt pending at a breakpoint is taken first
    /// and the breakpoint fires when the handler returns to it, which is the
    /// ordering the hardware's own instruction breakpoints have: reported
    /// before the instruction executes (*Intel SDM* volume 3 §17.3.1.1).
    ///
    /// # Resuming
    ///
    /// The core stops *at* the instruction, with nothing fetched and nothing
    /// charged. Resuming executes it: the stop records its address in
    /// `State::break_resume`, and the next instruction to **start** consumes
    /// that record — executing through the breakpoint if it is at the recorded
    /// address, checking normally if it is anywhere else. It is gdb's
    /// step-over-breakpoint, without the disarm and re-arm. So a consumer that
    /// resumes runs the instruction once and stops on the next visit; one that
    /// moved the program counter first is not exempted anywhere; and an
    /// interrupt taken before the instruction does not use the exemption up,
    /// because delivering one starts no instruction.
    fn host_breakpoint(&mut self) -> bool {
        let Some(host) = self.host else {
            return false;
        };
        if !host.has_breaks() {
            return false;
        }
        let at = self.fetch_linear();
        if self.state.break_resume.take() == Some(at) || !host.breaks_at(at) {
            return false;
        }
        self.state.break_resume = Some(at);
        self.exit = Some(
            Exit::new(ExitReason::BREAKPOINT, self.state.regs.rip, 0)
                .with_access(at, ExitAccess::Execute),
        );
        true
    }

    /// Leave the core *past* the instruction just decoded, with none of its
    /// architectural effect: `SYSCALL`, `SYSENTER`, and `INT n` for a vector
    /// the host selected.
    ///
    /// The fetch has already moved `RIP` past it, which is the resume point
    /// `core::exec` asks for. The prefetch queue is flushed because the host
    /// is about to read and write the state it stopped in, memory included,
    /// and an 8086's queue would otherwise hold bytes fetched before it did.
    ///
    /// A host that asked for them (`X86::set_syscall_exit_writes`) gets
    /// `SYSCALL`'s two register writes made anyway — `RCX` the return
    /// address, `R11` the flags — which are the part of the instruction a
    /// kernel's own entry code reads back, and which no host then has to
    /// recompute. Nothing else of the architectural instruction happens.
    pub(super) fn syscall_exit(&mut self, f: &Fields) {
        if f.insn.op == Op::SYSCALL && self.host.is_some_and(HostExits::syscall_writes) {
            self.state.regs.rcx = self.state.regs.rip;
            self.state.regs.r[3] = u64::from(self.state.regs.eflags);
        }
        self.state.queue.flush();
        self.exit = Some(Exit::new(ExitReason::SYSCALL, self.start_ip, f.len));
    }

    /// Leave the core *at* `INT3` or `ICEBP`, as `core::exec` has a
    /// breakpoint instruction do.
    ///
    /// The resume point is the instruction itself, so resuming without
    /// stepping over it — `set_pc(exit.pc + exit.len)` — stops again. That is
    /// the contract the other cores' `BRK` and `ebreak` keep, and the opposite
    /// of what the architecture pushes for a delivered `INT3`, which is the
    /// address *after* it.
    pub(super) fn breakpoint_exit(&mut self, f: &Fields) {
        self.state.regs.rip = self.start_ip;
        self.state.queue.flush();
        self.exit = Some(Exit::new(ExitReason::BREAKPOINT, self.start_ip, f.len));
    }

    /// Hand `fault` to the host instead of the guest's interrupt table.
    ///
    /// The state is the one a delivered fault would have *pushed*: the
    /// register file as the instruction found it, so `RIP` names the
    /// instruction and resuming re-executes it. A `REP` string instruction
    /// keeps the iterations it completed (`Exec::string`), exactly as the
    /// architecture restarts one. **On every part**, the 8086 included: its
    /// divide error pushes the address after the divide, but an exit reports
    /// where the instruction is, which is what a consumer needs to decode or
    /// skip it.
    ///
    /// Nothing about delivery happens — no frame, no `CR2`. The faulting
    /// address of a `#PF` goes to [`Exit::address`] instead, and the access to
    /// [`Exit::access`]: `Execute` when the instruction had not finished
    /// decoding, otherwise the error code's write bit decides. `len` is the
    /// instruction's length where it is known and zero where the fault came
    /// before decoding finished.
    pub(super) fn fault_exit(&mut self, fault: Fault, len: u8) {
        self.state.regs = self.entry;
        self.state.queue.flush();
        let detail = FaultDetail {
            vector: fault.vector,
            error: fault.error,
        };
        let mut exit =
            Exit::new(ExitReason::FAULT, self.state.regs.rip, len).with_detail(detail.to_detail());
        if fault.vector == VEC_PF {
            let address = self.state.sys.cr2;
            self.state.sys.cr2 = self.cr2_entry;
            let access = if len == 0 {
                ExitAccess::Execute
            } else if fault.error.unwrap_or(0) & paging::pf::WRITE != 0 {
                ExitAccess::Write
            } else {
                ExitAccess::Read
            };
            exit = exit.with_access(address, access);
        }
        self.exit = Some(exit);
    }

    /// Lend this borrow the cursor the scheduler wired into this core, so that
    /// a lazily advanced device reached from an access sees the cycle the
    /// access happens on rather than the cycle the round began at
    /// (`ROADMAP.md` §4.2, `core::sched::TickCursor`).
    ///
    /// A builder rather than a sixth constructor argument: it is wiring the
    /// session owns and the interpreter merely borrows, and the helpers that
    /// build an `Exec` to ask it one question — a disassembly, a debugger's
    /// translation — have none.
    pub(super) fn with_position(mut self, position: Option<&'a Position>) -> Exec<'a> {
        self.position = position;
        self.stops = position.and_then(|p| p.stops.as_ref());
        self
    }

    /// Ask the scheduler whether the access just made moved where this run
    /// has to end (`core::sched::TickCursor::settle`), and lower
    /// [`Exec::room`] to it if so.
    ///
    /// A write that starts a timer — an 8254 count, an HPET comparator, a
    /// local APIC initial count — gives that device an event the round was
    /// not bounded by, and a device is delivered its own events where a round
    /// ends. The answer makes that event the round's end: the run loop stops
    /// at the first instruction boundary at or past it, under every engine,
    /// because every engine compares its clocks against this one number.
    ///
    /// Asked after each of the four bus entry points, where the position is
    /// published, and not after an instruction fetch, which reaches no
    /// lazily-advanced device ([`Exec::fetch_read`]). One load and a branch
    /// on a core nothing is scheduling, and one relaxed atomic load more on
    /// one that is when the access reached no such device.
    #[inline]
    fn settle(&mut self) {
        if let Some(stops) = self.stops
            && stops.touched()
        {
            self.settle_touched(stops);
        }
    }

    /// The rare half of [`Exec::settle`]: the access reached a
    /// lazily-advanced device.
    #[cold]
    #[inline(never)]
    fn settle_touched(&mut self, stops: &Stops) {
        let Some(position) = self.position else {
            return;
        };
        let here = position.origin.wrapping_add(self.used);
        if let Some(at) = stops.settle_touched(here) {
            self.room = self
                .room
                .min(self.used.saturating_add(at.saturating_sub(here)));
        }
    }

    /// Tell the cursor where this core has got to, immediately before an
    /// access leaves for the address space or the I/O space.
    ///
    /// # Why here, and not in `Exec::charge`
    ///
    /// The three engines must be indistinguishable to the guest, cycle counts
    /// included (`ROADMAP.md` §0), so a *published position a device can read*
    /// has to be published at points every engine reaches. The interpreter
    /// steps an instruction at a time and a translated block runs a chain of
    /// them, so publishing per step or per block would hand a mid-block `IN`
    /// from the 8254 a different answer under `interp` than under `jit` — a
    /// divergence in guest-visible state, not a resolution nit.
    ///
    /// This point is engine-independent by construction: every access that
    /// reaches a *device* goes through [`Exec::phys_read`],
    /// [`Exec::phys_write`], [`Exec::io_read`] or [`Exec::io_write`] under
    /// every engine, because the compiled fast path covers plain RAM and
    /// nothing else (`engine::FastMem`, whose `note_fast_load` says why it
    /// needs no interrupt-pin check either).
    ///
    /// The value published is [`Position::origin`] plus [`Exec::used`]: the
    /// clocks charged since the `run` call began, on the scheduler's origin.
    /// Both engines charge the same clocks at the same accesses —
    /// `cpu::x86::differential` asserts `State::cycles` identical at every
    /// instruction boundary — and an interpreted step and a translated chain
    /// both return exactly what they charged, so the value a device reads at
    /// a given access is identical under every engine too.
    ///
    /// The inlined RAM accesses that skip this publish nothing, which costs
    /// nothing: no lazily advanced device sits behind them. Nor does an
    /// instruction fetch, for the same reason and one more
    /// ([`Exec::fetch_read`]).
    ///
    /// What *does* differ between engines is where the cursor's own deadline
    /// is noticed — [`TickCursor::set`] catches every watched device up when
    /// the published position crosses the next event any of them has, and the
    /// interpreter publishes at RAM accesses a translated block serves inline.
    /// That cannot move an interrupt: the scheduler ends a round no later than
    /// that event (`Scheduler::natural_target`), so the deadline lies at or past
    /// the end of this core's budget and only the instruction that overruns it
    /// can cross it, after which the core returns either way and takes the
    /// interrupt at the same boundary. `tests/x86_engines.rs` holds the
    /// engines' state hashes to each other on the shipped boards.
    #[inline]
    pub(super) fn publish_position(&self) {
        if let Some(position) = self.position {
            position.cursor.set(position.origin.wrapping_add(self.used));
        }
    }

    /// The time-stamp counter this core's guest reads, here and now.
    ///
    /// [`State::tsc`] through [`Position::counter_bias`] — and on a core no
    /// scheduler is driving, which has neither a cursor nor a grant, the plain
    /// charge count less the debt.
    ///
    /// With a counter source attached it is the source's count plus this
    /// core's offset instead, and neither the charge count nor the
    /// scheduler's position has a part in it (`crate::tsc`).
    #[inline]
    pub(super) fn tsc(&self) -> u64 {
        if let Some(source) = &self.state.tsc_source {
            return source.ticks().wrapping_add(self.state.tsc_offset);
        }
        let bias = self
            .position
            .map_or(0, |at| at.counter_bias(self.used, self.state.debt));
        self.state.tsc(bias)
    }

    /// Move the counter, as `WRMSR IA32_TIME_STAMP_COUNTER` does, through the
    /// same bias [`Exec::tsc`] reads it through.
    ///
    /// With a counter source attached the write moves this core's offset
    /// and nothing else: the source is every core's.
    pub(super) fn set_tsc(&mut self, value: u64) {
        if let Some(source) = &self.state.tsc_source {
            self.state.tsc_offset = value.wrapping_sub(source.ticks());
            return;
        }
        let bias = self
            .position
            .map_or(0, |at| at.counter_bias(self.used, self.state.debt));
        self.state.set_tsc(value, bias);
    }

    /// Remember the guest-physical page a write landed on.
    ///
    /// De-duplicated, because a page-crossing store makes up to eight writes
    /// into two pages and a walk's write-back makes up to four into one.
    #[inline]
    pub(super) fn note_write(&mut self, phys: u64) {
        let page = phys & !0xfff;
        if self.wrote[..self.wrote_n as usize].contains(&page) {
            return;
        }
        if (self.wrote_n as usize) < WROTE_PAGES {
            self.wrote[self.wrote_n as usize] = page;
            self.wrote_n += 1;
        } else {
            self.wrote_over = true;
        }
    }

    /// Which part this is.
    #[inline]
    pub(super) fn variant(&self) -> Variant {
        self.cfg.variant
    }

    /// Whether this part predates protected mode, and therefore uses the
    /// 8086's address arithmetic and its exception behaviour.
    #[inline]
    pub(super) fn legacy(&self) -> bool {
        !self.cfg.variant.is_32bit()
    }

    /// Whether the processor is in protected mode.
    #[inline]
    pub(super) fn protected(&self) -> bool {
        !self.legacy() && self.state.sys.protected()
    }

    /// The current privilege level.
    ///
    /// Out of the code segment's **cached descriptor**, not out of the
    /// selector. The two agree everywhere the selector was written by a
    /// protected-mode `CS` load, because [`Prot::commit_cs`](super::prot) puts
    /// the level into the selector's low two bits on the way past — that is
    /// what makes `PUSH CS` and an exception frame carry it, which is the
    /// property *Intel SDM* Vol 3A §5.5 describes.
    ///
    /// They disagree in exactly one window, and it is a window real software
    /// runs code in: between the `MOV CR0` that sets `PE` and the far jump
    /// that must follow it (§9.9.1), `CS` still holds the real-address-mode
    /// segment it held before, whose low two bits are part of an *address* and
    /// mean nothing. Real-address mode is privilege 0 (§20.1, and
    /// [`ar::REAL_CODE`](super::prot::ar::REAL_CODE) is built that way), and so
    /// is that window — which is what lets a memory manager run `LLDT`, `LTR`
    /// or a `MOV` to `CR3` between the two, as JemmEx does.
    ///
    /// Zero in real mode, which is not a special case so much as the only
    /// level real mode has, and three in a virtual-8086 task, where the
    /// segment registers hold 8086 segment values and say nothing at all
    /// (§20.2.4).
    #[inline]
    pub(super) fn cpl(&self) -> u8 {
        if !self.protected() {
            return 0;
        }
        if self.state.regs.eflags & flags::VM != 0 {
            return 3;
        }
        self.state.sys.seg(seg::CS).dpl()
    }

    /// Whether the processor is in virtual-8086 mode.
    ///
    /// Protected mode with `EFLAGS.VM` set: an 8086's segmentation —
    /// `selector << 4` with a 64 KiB limit and no descriptor anywhere — run
    /// underneath protected mode's paging and protection at privilege 3, which
    /// is how an operating system runs a real-mode program as an ordinary task
    /// (*Intel SDM* Vol 3A §20.2).
    #[inline]
    pub(super) fn v86(&self) -> bool {
        self.protected() && self.state.regs.eflags & flags::VM != 0
    }

    /// Whether this part can enter long mode at all.
    #[inline]
    pub(super) fn has_long(&self) -> bool {
        self.cfg.features.long
    }

    /// Whether the processor is in 64-bit mode right now.
    ///
    /// Long mode active **and** the current code segment's `L` bit set —
    /// compatibility mode answers false, and that is the distinction every
    /// decode and address decision below turns on.
    #[inline]
    pub(super) fn sixty_four(&self) -> bool {
        self.has_long() && self.state.sys.sixty_four()
    }

    /// The width the current code segment is decoded at.
    #[inline]
    pub(super) fn code_bits(&self) -> Bits {
        if self.legacy() {
            return Bits::B16;
        }
        if self.sixty_four() {
            return Bits::B64;
        }
        if self.state.sys.seg(seg::CS).big() {
            Bits::B32
        } else {
            Bits::B16
        }
    }

    /// Run one reset sequence, interrupt sequence, or instruction.
    ///
    /// Returns the clocks charged — zero only when the CPU is halted with
    /// nothing pending, which the caller must notice rather than spin on.
    pub(super) fn step(&mut self, memo: &mut DecodeMemo) -> u64 {
        let used = self.step_unobserved(memo);
        // An observer that asked the core to stop gets its exit here, where
        // the instruction is complete whichever way it left.
        if self.observe.is_some() {
            self.observe_finish();
        }
        used
    }

    /// [`Exec::step`], short of raising the exit an access observer asked
    /// for.
    #[inline(always)]
    fn step_unobserved(&mut self, memo: &mut DecodeMemo) -> u64 {
        if self.state.reset_pending {
            self.reset_sequence();
            return self.used;
        }
        // INIT outranks everything below it and is outranked by `RESET`, which
        // is the ordering of Table 9-1's three columns: the greater restart
        // subsumes the lesser. Both latches live outside the execution lock, so
        // this is where they become state — the same shape as the `reset` pin.
        if self.lines.take_init_request() {
            self.init_sequence();
            return self.used;
        }
        // The processor is held in reset for as long as the line is asserted
        // (SDM Vol 3A §10.6.1's level-triggered pair). Charging nothing is what
        // tells the scheduler to stop rather than spin.
        if self.lines.init_held() {
            return 0;
        }
        // A Start-Up ends the wait, and is ignored by a processor that is not
        // in it — which is why the specification's algorithm sends two of them
        // and does not care that the second is redundant (MP spec §B.4).
        if let Some(page) = self.lines.take_startup()
            && self.state.wait_for_sipi
        {
            self.startup_sequence(page);
            return self.used;
        }
        if self.state.wait_for_sipi {
            // Nothing but a Start-Up leaves this state: an `INTR` or an `NMI`
            // that arrives stays pending on the pin, which is why this is
            // checked above them rather than beside `halted` below.
            return 0;
        }
        if self.state.shutdown {
            // A triple fault stops the processor until `RESET`. Charging
            // nothing is what tells the scheduler to stop rather than spin.
            return 0;
        }

        // The shadow suppresses the interrupt check for exactly one
        // instruction. It is read here and cleared below, so an instruction
        // that sets it again extends it by one more.
        let shadow = self.state.int_shadow;
        if !shadow {
            if self.lines.take_nmi_pending() {
                self.state.halted = false;
                self.charge(Op::INT.clocks());
                self.entry = self.state.regs;
                self.observe_interrupted();
                self.deliver_from(Fault::bare(VEC_NMI), Origin::Nmi);
                return self.used;
            }
            if self.flag(flags::IF) && self.lines.intr_pending() {
                self.state.halted = false;
                // Two INTA bus cycles; a PC's 8259A drives the vector onto the
                // data bus during the second.
                self.charge(2 * self.variant().bus_clocks() + Op::INT.clocks());
                // The acknowledge cycle proper: whatever drives `INTR` answers
                // it with a vector, and moves the request from pending to in
                // service on its own side. A net with no `IntAck` on it falls
                // back to the latched byte, which is what a test that drives
                // the pin by hand sets.
                let vector = self.lines.acknowledge();
                self.entry = self.state.regs;
                self.observe_interrupted();
                self.deliver_from(Fault::bare(vector), Origin::External);
                return self.used;
            }
        }

        if self.state.halted {
            return 0;
        }

        if self.host.is_some() && self.host_breakpoint() {
            return self.used;
        }

        // The architectural instruction breakpoints, after the host's: a
        // fault, so reported before anything is fetched. `RF` set suppresses
        // them for this one instruction, and is cleared once the check has
        // been made (*Intel SDM* volume 3 §17.3.1.1).
        if self.state.regs.eflags & flags::RF != 0 {
            self.state.regs.eflags &= !flags::RF;
        } else if self.state.sys.dr[7] & dr7::ENABLES != 0 && !self.legacy() {
            let at = self.fetch_linear();
            let hits = self.code_breakpoints(at);
            if hits != 0 {
                self.instruction_breakpoint(at, hits);
                return self.used;
            }
        }

        // `TF` is sampled before the instruction runs, which is why a `POPF`
        // that sets it does not trap on itself.
        let trap = self.flag(flags::TF) && !shadow;
        self.state.int_shadow = false;
        if let Err(fault) = self.instruction(memo) {
            // A stop an observer asked for is dropped with the instruction
            // that did not complete (`core::exec::observe::Verdict::Stop`).
            if self.observe.is_some() {
                self.observe_abandon();
            }
            if self.exits(ExitReason::FAULT) {
                self.fault_exit(fault, self.insn_len);
                return self.used;
            }
            // The register file is rolled back first: `CS:EIP` must name the
            // faulting instruction, not the point inside it where the fault
            // was noticed. That is what makes a page fault restartable.
            //
            // **Except on an 8086**, which has no restartable faults at all:
            // its only exception is the divide error, and what that pushes is
            // the address of the *next* instruction. `IP` has already been
            // advanced past the divide by the time we get here, so leaving it
            // alone is exactly right — and it is a difference generic x86
            // emulators habitually get wrong.
            if !self.legacy() {
                self.state.regs = self.entry;
            } else {
                self.entry = self.state.regs;
            }
            self.state.queue.flush();
            self.deliver_fault(fault);
            return self.used;
        }
        // A repeat stopped part-way resumes at its prefix, and the
        // instruction breakpoint there must not fire again for the same
        // instruction: hardware gets that from an `RF` of 1 in the frame an
        // interrupt between iterations pushes, and this is the same boundary
        // (*Intel SDM* volume 3 §17.3.1.1). Set only while a breakpoint is
        // armed, where it is the only thing it changes.
        if self.rep_suspended && self.state.sys.dr[7] & dr7::ENABLES != 0 && !self.legacy() {
            self.state.regs.eflags |= flags::RF;
        }
        // The debug traps: single step and the data breakpoints, both
        // reported *after* the instruction, so the state a handler sees is the
        // state the instruction produced.
        let mut debug = ::core::mem::take(&mut self.db_hits);
        if trap {
            debug |= dr6::BS;
        }
        if self.state.int_shadow {
            // Held over the shadow, to the next boundary.
            self.state.pending_db |= debug;
            debug = 0;
        } else {
            debug |= ::core::mem::take(&mut self.state.pending_db);
        }
        // An instruction that left the core is the host's to finish, single
        // step included.
        if debug != 0 && self.exit.is_none() {
            // The trap is how this instruction ends, so a stop an observer
            // asked for during it is dropped, as it is for a fault.
            if self.observe.is_some() {
                self.observe_abandon();
            }
            self.debug_trap(debug);
        }
        self.used
    }

    /// Which enabled execution breakpoints an instruction starting at linear
    /// address `at` hits, as `DR6`'s `B0`-`B3`.
    ///
    /// `R/Wn = 00` is an execution breakpoint, and its length field must be
    /// `00` — the SDM leaves any other length undefined, and it is read as one
    /// byte here. The address is compared in the width of a linear address:
    /// thirty-two bits outside 64-bit mode.
    fn code_breakpoints(&self, at: u64) -> u32 {
        let dr = &self.state.sys.dr;
        let mask = if self.sixty_four() {
            u64::MAX
        } else {
            0xffff_ffff
        };
        let mut hits = 0;
        for n in 0..4 {
            if dr7::enabled(dr[7], n)
                && dr7::rw(dr[7], n) == dr7::EXECUTE
                && dr[n] & mask == at & mask
            {
                hits |= 1 << n;
            }
        }
        hits
    }

    /// Note which enabled data breakpoints an access of `size` bytes at
    /// linear address `lin` hits.
    ///
    /// `R/Wn = 01` fires on a write, `11` on a read or a write; `10` is an
    /// I/O breakpoint, which a memory access never hits ([`Exec::io_access`]
    /// is where it does). A breakpoint
    /// covers `LENn` bytes — 1, 2, 8 or 4 for `00`, `01`, `10` and `11` —
    /// from its address with the low bits that length implies cleared, and an
    /// access hits it if any byte of the two overlaps (*Intel SDM* volume 3
    /// §17.2.4, §17.2.5).
    #[cold]
    #[inline(never)]
    fn watch(&mut self, lin: u64, size: u8, write: bool) {
        let dr = self.state.sys.dr;
        let mask = if self.sixty_four() {
            u64::MAX
        } else {
            0xffff_ffff
        };
        for n in 0..4 {
            if !dr7::enabled(dr[7], n) {
                continue;
            }
            match dr7::rw(dr[7], n) {
                dr7::WRITE if write => {}
                dr7::ACCESS => {}
                _ => continue,
            }
            let len = dr7::len(dr[7], n);
            let base = dr[n] & !(len - 1) & mask;
            let first = lin & mask;
            let overlaps = first.wrapping_sub(base) & mask < len
                || base.wrapping_sub(first) & mask < u64::from(size);
            if overlaps {
                self.db_hits |= 1 << n;
            }
        }
    }

    /// Report an instruction breakpoint: a fault, with the instruction not
    /// started and `RIP` on it.
    ///
    /// `DR6` names the breakpoints that hit. Through the guest's table it is
    /// an ordinary `#DB` delivery, which pushes this `RIP` and an `RF` of 0 —
    /// the handler sets `RF` in the frame to step over the breakpoint. As an
    /// exit (`ExitReason::FAULT` in the mask) it is a fault exit with the
    /// vector 1, the address the instruction starts at and an `Execute`
    /// access; the host, standing in for that handler, sets `RF` before it
    /// resumes or the breakpoint fires again.
    fn instruction_breakpoint(&mut self, at: u64, hits: u32) {
        let dr6 = &mut self.state.sys.dr[6];
        *dr6 = (*dr6 & !u64::from(dr6::B_ALL)) | u64::from(hits);
        self.entry = self.state.regs;
        if self.exits(ExitReason::FAULT) {
            self.state.queue.flush();
            let detail = FaultDetail {
                vector: VEC_DEBUG,
                error: None,
            };
            self.exit = Some(
                Exit::new(ExitReason::FAULT, self.state.regs.rip, 0)
                    .with_detail(detail.to_detail())
                    .with_access(at, ExitAccess::Execute),
            );
            return;
        }
        self.charge(Op::INT.clocks());
        self.state.queue.flush();
        self.deliver(Fault::bare(VEC_DEBUG));
    }

    /// Report the debug traps an instruction raised — `bits` being `DR6`'s
    /// `BS` and `B0`-`B3` — once it has completed.
    ///
    /// `DR6` gets them, the breakpoint bits replacing the ones a previous
    /// exception left and `BS` added (the SDM lets the processor clear
    /// `B0`-`B3`, and no other bit). Through the guest's table it is a `#DB`
    /// pushing the state the instruction produced. As an exit it is
    /// `ExitReason::FAULT` with the vector 1 — but a **trap**: the core is
    /// left *past* the instruction, its effects committed, and `Exit::pc` and
    /// `Exit::len` name the instruction that trapped. The host resumes at the
    /// core's `RIP`.
    fn debug_trap(&mut self, bits: u32) {
        let dr6 = &mut self.state.sys.dr[6];
        let breakpoints = bits & dr6::B_ALL;
        if breakpoints != 0 {
            *dr6 &= !u64::from(dr6::B_ALL);
        }
        *dr6 |= u64::from(bits);
        if self.exits(ExitReason::FAULT) {
            self.state.queue.flush();
            let detail = FaultDetail {
                vector: VEC_DEBUG,
                error: None,
            };
            self.exit = Some(
                Exit::new(ExitReason::FAULT, self.start_ip, self.insn_len)
                    .with_detail(detail.to_detail()),
            );
            return;
        }
        self.charge(Op::INT.clocks());
        // A trap fires *after* the instruction, so the state it saves is the
        // state the instruction produced.
        self.entry = self.state.regs;
        self.deliver(Fault::bare(VEC_DEBUG));
    }

    /// Deliver an event, escalating to a double fault and then to shutdown as
    /// the architecture says.
    ///
    /// 80386 Programmer's Reference Manual §9.8.4.2 and its table: a second
    /// exception raised *while delivering* the first becomes `#DF` only for
    /// certain pairs; every other pair is handled one after the other. And
    /// anything that faults while `#DF` itself is being delivered shuts the
    /// processor down — real silicon drives a `SHUTDOWN` bus cycle and waits
    /// for `RESET`, which the chipset is expected to notice.
    pub(super) fn deliver(&mut self, first: Fault) {
        self.deliver_from(first, Origin::Exception);
    }

    /// [`Exec::deliver`] for a **fault** an instruction raised, with the
    /// register file already rolled back to the instruction's start: the
    /// frame it pushes carries `RF = 1`.
    ///
    /// "For any fault-class exception except a debug exception generated in
    /// response to an instruction breakpoint, the value pushed for RF is 1"
    /// (*Intel SDM* volume 3B §20.3.1.1). That is what lets the handler's
    /// `IRET` restart the faulting instruction without its own instruction
    /// breakpoint firing a second time. The instruction breakpoint is the one
    /// fault that does not come through here (`Exec::instruction_breakpoint`
    /// delivers its own), and a general-detect `#DB` does, as the rule says.
    ///
    /// The bit goes on again before each rung of the ladder, so an
    /// exception raised while delivering this one — a `#PF` on the handler's
    /// stack, say, which is a fault too — pushes it as well; the double
    /// fault does not, being an abort, and pushes the `RF` the rolled-back
    /// state holds. Every delivery path clears `RF` once the flags are on the
    /// stack, so the handler itself runs with it clear. The 8086 has no `RF`.
    pub(super) fn deliver_fault(&mut self, fault: Fault) {
        let resume = !self.legacy();
        self.deliver_ladder(fault, Origin::Exception, resume);
    }

    /// [`Exec::deliver`] for an event that did not come from the instruction
    /// stream: `origin` describes `first` alone, because anything raised while
    /// delivering it — the `#GP` of a vector past the `IDT` limit, the `#DF`
    /// that follows — is the processor's own exception.
    ///
    /// The `exc` trace channel counts inside [`Exec::take_interrupt`], once it
    /// has succeeded, so this ladder counts **only the rung the guest actually
    /// entered**: a `#PF` that escalates to `#DF` is one `double-fault` and no
    /// `page-fault`, an interrupt whose gate is not present is one
    /// `segment-not-present` and no interrupt, and a triple fault counts
    /// nothing at all, because shutdown enters no handler.
    pub(super) fn deliver_from(&mut self, first: Fault, origin: Origin) {
        self.deliver_ladder(first, origin, false);
    }

    /// The ladder [`Exec::deliver_from`] and [`Exec::deliver_fault`] share:
    /// `resume` sets `RF` in the flags each fault-class rung pushes.
    fn deliver_ladder(&mut self, first: Fault, origin: Origin, resume: bool) {
        let mut current = first;
        let mut origin = origin;
        // Three attempts is the whole ladder: the event, the double fault, and
        // the shutdown that follows a fault during the double fault.
        for _ in 0..3 {
            if resume && current.vector != VEC_DF {
                self.state.regs.eflags |= flags::RF;
            }
            self.nesting = self.nesting.saturating_add(1);
            match self.take_interrupt(current.vector, current.error, origin) {
                Ok(()) => {
                    self.nesting = 0;
                    return;
                }
                Err(second) => {
                    if current.vector == VEC_DF {
                        self.state.shutdown = true;
                        self.state.halted = true;
                        self.nesting = 0;
                        return;
                    }
                    self.state.regs = self.entry;
                    self.state.queue.flush();
                    origin = Origin::Exception;
                    current = if Self::escalates(current, second) {
                        Fault::coded(VEC_DF, 0)
                    } else {
                        second
                    };
                }
            }
        }
        self.state.shutdown = true;
        self.state.halted = true;
        self.nesting = 0;
    }

    /// Whether a second exception raised while delivering the first becomes a
    /// double fault rather than being taken in its place.
    ///
    /// The manual's table in two lines. A benign second exception is always
    /// taken on its own; a contributory one doubles against a contributory or
    /// a page fault; a page fault doubles only against another page fault.
    const fn escalates(first: Fault, second: Fault) -> bool {
        if second.vector == VEC_PF {
            return first.vector == VEC_PF;
        }
        if second.is_contributory() {
            return first.is_contributory() || first.vector == VEC_PF;
        }
        false
    }

    // -----------------------------------------------------------------
    // The clock and the bus
    // -----------------------------------------------------------------

    pub(super) fn charge(&mut self, clocks: u32) {
        let clocks = u64::from(clocks);
        self.used += clocks;
        self.state.cycles = self.state.cycles.wrapping_add(clocks);
    }

    /// One physical bus read of one, two or four bytes.
    ///
    /// The whole access is one bus transaction. Splitting a wide access into
    /// bytes is the *caller's* job where the part or the page boundary
    /// requires it, so that the 8088's two-cycle word read stays visible in
    /// the trace exactly as the corpus records it.
    pub(super) fn phys_read(&mut self, addr: u64, size: u8) -> u64 {
        self.phys_read_inline(addr, size)
    }

    /// [`Exec::phys_read`], for [`Exec::read_mem`]. See
    /// [`Exec::linear_read_inline`].
    #[inline(always)]
    fn phys_read_inline(&mut self, addr: u64, size: u8) -> u64 {
        self.charge(self.variant().bus_clocks());
        self.publish_position();
        let value = self.bus_read_inline(addr, size);
        if self.lock_watch.is_some() {
            let at = self.masked(addr);
            if let Some(watch) = &mut self.lock_watch {
                watch.last = Some((at, size, value));
            }
        }
        self.settle();
        value
    }

    /// One byte of the instruction stream off the bus: charged exactly as
    /// [`Exec::phys_read`] charges, and **not** published.
    ///
    /// No lazily advanced device answers a fetch — nothing executes out of a
    /// timer's register page — so a position published here is one no device
    /// ever reads. And a translated block does not fetch through here at all,
    /// so publishing on a fetch would publish on the interpreter alone: pure
    /// cost, and a difference between the engines besides. Measured on
    /// `publishing_cost_workload` in `tests/x86_counter_resolution.rs`,
    /// publishing on every fetch cost 6.4% of the interpreter's execution.
    #[inline]
    fn fetch_read(&mut self, addr: u64, size: u8) -> u64 {
        self.charge(self.variant().bus_clocks());
        self.bus_read(addr, size)
    }

    /// The transfer both kinds of read share, already charged for.
    fn bus_read(&mut self, addr: u64, size: u8) -> u64 {
        self.bus_read_inline(addr, size)
    }

    /// [`Exec::bus_read`], for [`Exec::read_mem`]. See
    /// [`Exec::linear_read_inline`].
    #[inline(always)]
    fn bus_read_inline(&mut self, addr: u64, size: u8) -> u64 {
        let width = Self::width_of(size);
        let addr = self.masked(addr);
        match self.state.reads.read(self.mem, addr, width, self.attrs) {
            Ok(value) => {
                self.state.open_bus = (value >> ((size as u32 - 1) * 8)) as u8;
                value
            }
            Err(error) => self.open_bus_read(addr, size, error),
        }
    }

    /// What a read nothing answered returns. No bus-error input exists on
    /// these parts, so the honest model is open bus — and the fault counter
    /// is how anyone finds out. A host that takes faults finds out from the
    /// fault instead ([`Exec::refused`]).
    #[cold]
    #[inline(never)]
    fn open_bus_read(&mut self, addr: u64, size: u8, error: BusError) -> u64 {
        self.state.faults = self.state.faults.wrapping_add(1);
        self.state.last_fault = addr;
        self.refuse(error);
        let byte = u64::from(self.state.open_bus);
        // The same byte on every lane, for as many lanes as the transfer had.
        byte.wrapping_mul(0x0101_0101_0101_0101) & Self::mask(size)
    }

    /// One physical bus write of one, two, four or eight bytes.
    pub(super) fn phys_write(&mut self, addr: u64, size: u8, value: u64) {
        self.phys_write_inline(addr, size, value);
    }

    /// [`Exec::phys_write`], for [`Exec::write_mem`]. See
    /// [`Exec::linear_read_inline`].
    #[inline(always)]
    fn phys_write_inline(&mut self, addr: u64, size: u8, value: u64) {
        self.charge(self.variant().bus_clocks());
        self.publish_position();
        self.state.open_bus = (value >> ((size as u32 - 1) * 8)) as u8;
        let width = Self::width_of(size);
        let addr = self.masked(addr);
        self.note_write(addr);
        if self.lock_watch.is_some() && self.locked_write(addr, size, width, value) {
            self.settle();
            return;
        }
        // `AddressSpace::write`, made straight into the store where the
        // address is plain RAM: the same bytes, the same dirty page, the same
        // word to the exclusive monitor, and the same error — and for a
        // device, a hole or a ROM, the same call (`AccessCache::write`). What
        // a hit skips is the topology guard, a locked exchange to take and a
        // locked add to drop on every store.
        if let Err(error) = self
            .state
            .stores
            .write(self.mem, addr, width, value, self.attrs)
        {
            self.refuse_cold(addr, error);
        }
        self.settle();
    }

    /// A write the address space refused: counted, and recorded for a host
    /// that takes faults.
    #[cold]
    #[inline(never)]
    fn refuse_cold(&mut self, addr: u64, error: BusError) {
        self.state.faults = self.state.faults.wrapping_add(1);
        self.state.last_fault = addr;
        self.refuse(error);
    }

    /// Record `error` as this instruction's refusal, if the host takes faults
    /// and nothing was refused before it.
    #[cold]
    fn refuse(&mut self, error: BusError) {
        if self.refused.is_none() && self.exits(ExitReason::FAULT) {
            self.refused = Some(error);
        }
    }

    /// Turn a refusal of the access just made at linear address `lin` into
    /// the page fault a host taking faults is told about.
    ///
    /// `#PF` because that is what the architecture reports for a linear
    /// address the processor may not use — and the exit it makes carries the
    /// address and the kind of access the way every other `#PF` exit does
    /// ([`Exec::fault_exit`]). The error code says *present* for a refusal on
    /// permissions ([`BusError::Protected`]) and *not present* for an address
    /// nothing answers, so a host can tell `SIGSEGV`'s `SEGV_ACCERR` from
    /// `SEGV_MAPERR` the way a kernel does. The architectural `CR2` is not
    /// touched: `fault_exit` restores it, as for any `#PF` a host takes.
    #[inline(always)]
    fn bus_check(&mut self, lin: u64, access: paging::Access) -> Ex<()> {
        match self.refused {
            None => Ok(()),
            Some(error) => Err(self.bus_fault(lin, access, error)),
        }
    }

    /// [`Exec::bus_check`] for an unpaged load, which is one bus read however
    /// many pages it lies on: the fault names the first byte that was
    /// refused rather than the load's first byte.
    #[inline(always)]
    fn bus_check_load(&mut self, lin: u64, size: u8, access: paging::Access) -> Ex<()> {
        match self.refused {
            None => Ok(()),
            Some(error) => Err(self.load_fault(lin, size, access, error)),
        }
    }

    /// [`Exec::bus_check_load`]'s fault, out of line.
    ///
    /// The address space refuses an access whole and does not say where. A
    /// load on two pages is therefore asked for again a byte at its start:
    /// if that is answered, it was the second page that refused — the
    /// address a demand-paging host has to map, where naming the first
    /// would have it map a page that is already there, and fault again.
    #[cold]
    #[inline(never)]
    fn load_fault(&mut self, lin: u64, size: u8, access: paging::Access, error: BusError) -> Fault {
        let mut at = lin;
        if Self::crosses_page(lin, size) {
            let mem = self.mem;
            let first = self.masked(lin);
            if mem.read(first, Width::U8, self.attrs).is_ok() {
                at = self.linear_byte(lin, 0x1000 - (lin & 0xfff));
            }
        }
        self.bus_fault(at, access, error)
    }

    /// [`Exec::bus_check`]'s fault, out of line.
    #[cold]
    #[inline(never)]
    fn bus_fault(&mut self, lin: u64, access: paging::Access, error: BusError) -> Fault {
        self.refused = None;
        let nx = self.cfg.features.nx && self.state.sys.efer & prot::efer::NXE != 0;
        self.page_fault(lin, access, error == BusError::Protected, nx)
    }

    /// The read a locked instruction's store will be checked against, for a
    /// page-table walk to put back ([`Exec::lock_rewatch`]) when it is done
    /// making reads of its own. `None` outside a locked instruction and
    /// before its first read.
    #[inline]
    pub(super) fn lock_watched(&self) -> Option<(u64, u8, u64)> {
        self.lock_watch.as_ref().and_then(|watch| watch.last)
    }

    /// Put back what [`Exec::lock_watched`] returned: the walk in between
    /// read and wrote page-table entries, and they are not the operand.
    #[inline]
    pub(super) fn lock_rewatch(&mut self, operand: Option<(u64, u8, u64)>) {
        if let Some(watch) = self.lock_watch.as_mut() {
            watch.last = operand;
        }
    }

    /// A locked instruction's write of `addr`, if it is of the location the
    /// instruction last read ([`LockWatch`]): stored only if it still holds
    /// what was read, and `true` — the write is accounted for — whether or
    /// not it did. `false` for any other write, which is made as every write
    /// is.
    #[cold]
    #[inline(never)]
    fn locked_write(&mut self, addr: u64, size: u8, width: Width, value: u64) -> bool {
        let Some(watch) = self.lock_watch.as_mut() else {
            return false;
        };
        let Some((at, read, expected)) = watch.last.take() else {
            return false;
        };
        if at != addr || read != size {
            return false;
        }
        let mem = self.mem;
        let value = value & Self::mask(size);
        let exchanged = mem
            .try_view()
            .and_then(|view| view.compare_exchange_ram(addr, width, expected, value));
        // Not one host operation: the bytes, checked as a unit.
        let exchanged = match exchanged {
            None if size > 1 => Self::locked_write_bytes(mem, addr, size, expected, value),
            other => other,
        };
        match exchanged {
            None => false,
            Some(Ok(true)) => true,
            Some(Ok(false)) => {
                watch.lost = true;
                true
            }
            Some(Err(_)) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = addr;
                true
            }
        }
    }

    /// [`Exec::locked_write`] for an operand wider than a byte that the
    /// store cannot compare and exchange as one host operation: one that is
    /// not naturally aligned, and any at all in a build without `ram-wide`
    /// (`RamStore::update_value`).
    ///
    /// Left to the plain write, such a store was not checked against its
    /// load at all, and a sibling's plain store that landed in between was
    /// overwritten — the lost spinlock release [`LockWatch`] exists to
    /// prevent, for every lock word in a build without `ram-wide`.
    ///
    /// So it is checked a byte at a time, and **as a unit**: every byte is
    /// first compared with what was read, by an exchange of the byte with
    /// itself, and only when all of them still hold it is any of them
    /// stored. A change found by that pass leaves memory exactly as the
    /// sibling made it, and the instruction is made again. On one host
    /// thread nothing can come between the two passes, so that is the whole
    /// of it. With siblings on other host threads a plain store can still
    /// land between them; the second pass stores each byte only over the
    /// value that was read, and if it meets a byte that changed it puts the
    /// bytes it had stored back — each only if it still holds what was just
    /// stored there — and the instruction is made again. What that cannot
    /// give is what no byte-at-a-time store can: another processor may load
    /// the operand while the second pass is half-way, which is the tearing
    /// `ram-wide` is there to remove (`rsemu_core::space::buslock`, "Tearing
    /// on the byte fallback").
    ///
    /// `None`, with nothing changed, when some byte is not plain writable
    /// RAM: the write is made the old way.
    #[cold]
    #[inline(never)]
    fn locked_write_bytes(
        mem: &AddressSpace,
        addr: u64,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Option<MemResult<bool>> {
        let view = mem.try_view()?;
        let byte = |of: u64, i: u8| (of >> (8 * u32::from(i))) & 0xff;
        let at = |i: u8| addr.wrapping_add(u64::from(i));
        for i in 0..size {
            let held = byte(expected, i);
            match view.compare_exchange_ram(at(i), Width::U8, held, held)? {
                Ok(true) => {}
                other => return Some(other),
            }
        }
        for i in 0..size {
            let stored =
                view.compare_exchange_ram(at(i), Width::U8, byte(expected, i), byte(value, i));
            if let Some(Ok(true)) = stored {
                continue;
            }
            for j in 0..i {
                let _ =
                    view.compare_exchange_ram(at(j), Width::U8, byte(value, j), byte(expected, j));
            }
            return Some(stored.unwrap_or(Ok(false)));
        }
        Some(Ok(true))
    }

    /// The access width for a byte count.
    #[inline]
    const fn width_of(size: u8) -> Width {
        match size {
            1 => Width::U8,
            2 => Width::U16,
            4 => Width::U32,
            _ => Width::U64,
        }
    }

    /// A physical address as it reaches the bus, with the A20 gate applied.
    ///
    /// The gate masks bit 20 of a *20-or-21-bit* address; it has nothing to
    /// say about the bits above 32, so the mask is applied to the low half and
    /// the rest passes through. A 64-bit guest with the gate shut would
    /// otherwise lose every address above 4 GiB.
    #[inline]
    fn masked(&self, addr: u64) -> u64 {
        (addr & !0xffff_ffffu64) | (addr & u64::from(self.lines.a20_mask()))
    }

    /// Whether a word at this physical address and segment offset is one bus
    /// cycle on this part.
    ///
    /// Only on an 8086, and only when the transfer is aligned and does not
    /// straddle the end of the segment — an 8088 has eight data pins and
    /// always takes two.
    fn word_is_one_cycle(&self, base: u64, offset: u16) -> bool {
        self.cfg.variant.bus_bytes() == 2 && base.is_multiple_of(2) && offset != 0xffff
    }

    // -- The 8086's memory path ----------------------------------------
    //
    // Kept whole and separate rather than folded into the 32-bit path,
    // because its address arithmetic, its wraparound and its bus splitting
    // are all checked against three million hardware vectors and none of the
    // three survives being generalised.

    /// Read a word at an explicit segment value, the 8086's way.
    ///
    /// The *offset* wraps, not the physical address: a word at offset `0xffff`
    /// takes its high byte from offset `0x0000` of the same segment. Both
    /// halves then go through the same 20-bit adder, so a segment near the top
    /// of memory wraps at 1 MiB exactly as a byte access would.
    fn legacy_read16_seg(&mut self, segment: u16, offset: u16) -> u16 {
        let base = linear(segment, offset);
        if self.word_is_one_cycle(base, offset) {
            return self.phys_read(base, 2) as u16;
        }
        let lo = self.phys_read(base, 1) as u8;
        let hi = self.phys_read(linear(segment, offset.wrapping_add(1)), 1) as u8;
        u16::from(lo) | (u16::from(hi) << 8)
    }

    /// Write a word at an explicit segment value, low byte first.
    fn legacy_write16_seg(&mut self, segment: u16, offset: u16, value: u16) {
        let base = linear(segment, offset);
        if self.word_is_one_cycle(base, offset) {
            self.phys_write(base, 2, u64::from(value));
            return;
        }
        self.phys_write(base, 1, u64::from(value & 0xff));
        self.phys_write(
            linear(segment, offset.wrapping_add(1)),
            1,
            u64::from(value >> 8),
        );
    }

    // -- The common memory interface -----------------------------------

    /// Read `size` bytes from `sr:offset`.
    ///
    /// # One body for the common access
    ///
    /// An operand load used to be five calls deep — this, the segment check,
    /// the linear read, the translation, the bus read — each with its own
    /// frame and its own `Result` handed back through memory, for what is a
    /// limit check, two table probes and a load when nothing unusual happens.
    /// The 8086's segment arithmetic, a page-crossing access and a buffer
    /// miss are each moved out of line ([`Exec::read_mem_legacy`],
    /// [`Exec::linear_read_split`], `Exec::translate_access`) and what is
    /// left is inlined here, once, where every operand comes through. The
    /// steps and their order are the ones those five functions made.
    pub(super) fn read_mem(&mut self, sr: u8, offset: u64, size: u8) -> Ex<u64> {
        if self.observe.is_some() {
            return self.read_mem_observed(sr, offset, size);
        }
        if self.legacy() {
            return Ok(self.read_mem_legacy(sr, offset, size));
        }
        let lin = self.seg_linear(sr, offset, u64::from(size), false)?;
        let value = self.linear_read_inline(lin, size)?;
        if self.state.sys.dr[7] & dr7::ENABLES != 0 {
            self.watch(lin, size, false);
        }
        Ok(value)
    }

    /// [`Exec::read_mem`] on a part with no protected mode.
    #[inline(never)]
    fn read_mem_legacy(&mut self, sr: u8, offset: u64, size: u8) -> u64 {
        let segment = self.state.regs.segment(sr);
        match size {
            1 => u64::from(self.phys_read(linear(segment, offset as u16), 1) as u8),
            _ => u64::from(self.legacy_read16_seg(segment, offset as u16)),
        }
    }

    /// Write `size` bytes to `sr:offset`. See [`Exec::read_mem`] for why the
    /// common store is one body.
    pub(super) fn write_mem(&mut self, sr: u8, offset: u64, size: u8, value: u64) -> Ex<()> {
        if self.observe.is_some() {
            return self.write_mem_observed(sr, offset, size, value);
        }
        if self.legacy() {
            self.write_mem_legacy(sr, offset, size, value);
            return Ok(());
        }
        let lin = self.seg_linear(sr, offset, u64::from(size), true)?;
        self.linear_write_inline(lin, size, value)?;
        if self.state.sys.dr[7] & dr7::ENABLES != 0 {
            self.watch(lin, size, true);
        }
        Ok(())
    }

    /// [`Exec::write_mem`] on a part with no protected mode.
    #[inline(never)]
    fn write_mem_legacy(&mut self, sr: u8, offset: u64, size: u8, value: u64) {
        let segment = self.state.regs.segment(sr);
        match size {
            1 => self.phys_write(linear(segment, offset as u16), 1, value & 0xff),
            _ => self.legacy_write16_seg(segment, offset as u16, value as u16),
        }
    }

    /// Check that `size` bytes at `sr:offset` could be written, and write
    /// nothing: the segment checks a store makes, and under paging the
    /// translation of the first and the last byte for a write.
    ///
    /// For an instruction that stores to one operand in more than one access
    /// and must not be left half-done by a fault on a later one. It is the
    /// processor's own order — a write that will happen is checked before the
    /// instruction commits to anything — and it has a store's side effects on
    /// the page tables: the accessed and dirty bits are set, as they are
    /// about to be anyway.
    pub(super) fn require_writable(&mut self, sr: u8, offset: u64, size: u64) -> Ex<()> {
        if self.legacy() || size == 0 {
            return Ok(());
        }
        let lin = self.seg_linear(sr, offset, size, true)?;
        let paging = self.state.sys.paging();
        // A host that takes faults has an address space that refuses pages,
        // and each page is asked whether it would take a store
        // ([`Exec::store_probe`]).
        let probe = self.exits(ExitReason::FAULT);
        if !paging && !probe {
            return Ok(());
        }
        let user = self.cpl() == 3;
        let last = self.linear_byte(lin, size - 1);
        // The first byte, then the first byte of each page after it — which
        // is the address a store faulting there would have reported.
        let mut at = lin;
        loop {
            let phys = if paging {
                self.translate(at, true, user)?
            } else {
                at
            };
            if probe {
                self.store_probe(at, phys, user)?;
            }
            if (at ^ last) & !0xfff == 0 {
                return Ok(());
            }
            at = self.linear_byte(at & !0xfff, 0x1000);
        }
    }

    /// [`Exec::require_writable`] at the price a vector store can pay: the
    /// segment's checks on the whole operand, and the pages only when it
    /// lies on two of them.
    ///
    /// For an operand the interpreter stores in several transfers, each of
    /// which makes its own checks — so that without this, sixteen bytes of
    /// which the last eight are past the segment limit, or on a page that is
    /// not mapped, would have the first eight stored before the fault. The
    /// limit is checked against the whole operand before any of it is
    /// accessed (*Intel SDM* volume 3 §5.3), and a store that page-faults
    /// has not been made.
    #[inline]
    pub(super) fn require_store(&mut self, sr: u8, offset: u64, size: u64) -> Ex<()> {
        if self.legacy() || size == 0 {
            return Ok(());
        }
        let lin = self.seg_linear(sr, offset, size, true)?;
        if (lin ^ lin.wrapping_add(size - 1)) & !0xfff != 0 {
            return self.require_writable(sr, offset, size);
        }
        Ok(())
    }

    /// [`Exec::require_store`] for an image that is written as several
    /// separate runs of bytes with gaps between them that are left alone —
    /// an `XSAVE` area, whose legacy region, header and extended components
    /// are each written or not as the instruction was asked.
    ///
    /// `runs` are `(start, length)` pairs relative to `offset`, in ascending
    /// order and not touching one another. Every page a run lies on is
    /// checked, and no page that only a gap lies on: a page nothing would be
    /// written to is not one the instruction may fault on. One run is
    /// [`Exec::require_store`]'s case and is left to it.
    pub(super) fn require_stores(&mut self, sr: u8, offset: u64, runs: &[(u64, u64)]) -> Ex<()> {
        if let [(start, len)] = *runs {
            return self.require_store(sr, offset.wrapping_add(start), len);
        }
        for &(start, len) in runs {
            self.require_writable(sr, offset.wrapping_add(start), len)?;
        }
        Ok(())
    }

    /// Read `size` bytes from a linear address, splitting the access if it
    /// straddles a page boundary.
    // The translated engines call this, and the observed operand path
    // ([`observe`]); the interpreter's unobserved one uses the inlined body
    // directly.
    pub(super) fn linear_read(&mut self, lin: u64, size: u8) -> Ex<u64> {
        self.linear_read_inline(lin, size)
    }

    /// [`Exec::linear_read`], for the one caller that is every operand load.
    ///
    /// `inline(always)` on this and the three like it below, where
    /// `CLAUDE.md` asks for no more than `#[inline]`, for the reason
    /// `ReadCache::read` gives for the same attribute: each has a dozen
    /// callers, so a plain `#[inline]` inlines it into none of them, and the
    /// point is that [`Exec::read_mem`] and [`Exec::write_mem`] are one body
    /// each. Everything else calls the named wrapper and shares one copy.
    #[inline(always)]
    fn linear_read_inline(&mut self, lin: u64, size: u8) -> Ex<u64> {
        let user = self.cpl() == 3;
        if !self.state.sys.paging() {
            let value = self.phys_read_inline(lin, size);
            self.bus_check_load(lin, size, paging::Access::data(false, user))?;
            return Ok(value);
        }
        if Self::crosses_page(lin, size) {
            return self.linear_read_split(lin, size, user);
        }
        let phys = self.translate(lin, false, user)?;
        let value = self.phys_read_inline(phys, size);
        self.bus_check(lin, paging::Access::data(false, user))?;
        Ok(value)
    }

    /// A read that straddles a page boundary: a byte at a time, each
    /// translated on its own.
    #[inline(never)]
    fn linear_read_split(&mut self, lin: u64, size: u8, user: bool) -> Ex<u64> {
        let mut value = 0u64;
        for i in 0..u64::from(size) {
            let addr = self.linear_byte(lin, i);
            let phys = self.translate(addr, false, user)?;
            value |= self.phys_read(phys, 1) << (8 * i);
            self.bus_check(addr, paging::Access::data(false, user))?;
            if let Some(watch) = self.lock_watch.as_mut() {
                let (at, _, _) = watch.split.get_or_insert(([0; 8], size, 0));
                at[i as usize] = phys;
            }
        }
        if let Some((_, _, read)) = self.lock_watch.as_mut().and_then(|w| w.split.as_mut()) {
            *read = value;
        }
        Ok(value)
    }

    /// The linear address of byte `i` of a page-crossing access at `lin`.
    ///
    /// Outside 64-bit mode a linear address is thirty-two bits, and an
    /// access that starts in the last page of that space continues in the
    /// first: the sum is truncated exactly as [`prot::linear32`] truncates a
    /// base plus an offset. Formed in sixty-four bits instead, the second
    /// half was a linear address above 4 GiB — which a legacy or PAE walk
    /// happens to index like its low thirty-two bits, but which the
    /// translation cache keys on whole, so the entry was one no `INVLPG` of
    /// the real page ever reached, and `CR2` named an address that does not
    /// exist.
    ///
    /// [`prot::linear32`]: super::prot::linear32
    #[inline]
    fn linear_byte(&self, lin: u64, i: u64) -> u64 {
        if self.sixty_four() {
            lin.wrapping_add(i)
        } else {
            prot::linear32(lin, i)
        }
    }

    /// Write `size` bytes to a linear address.
    ///
    /// A write that straddles a page boundary translates **both** pages before
    /// writing either byte, so a fault on the second page does not leave the
    /// first half written. That is what the architecture guarantees and what a
    /// naive byte loop gets wrong.
    // The translated engines call this, and the observed operand path
    // ([`observe`]); the interpreter's unobserved one uses the inlined body
    // directly.
    pub(super) fn linear_write(&mut self, lin: u64, size: u8, value: u64) -> Ex<()> {
        self.linear_write_inline(lin, size, value)
    }

    /// [`Exec::linear_write`], for the one caller that is every operand
    /// store. See [`Exec::linear_read_inline`].
    #[inline(always)]
    fn linear_write_inline(&mut self, lin: u64, size: u8, value: u64) -> Ex<()> {
        let user = self.cpl() == 3;
        if !self.state.sys.paging() {
            if Self::crosses_page(lin, size) && self.exits(ExitReason::FAULT) {
                return self.linear_write_probed(lin, size, value, user);
            }
            self.phys_write_inline(lin, size, value);
            return self.bus_check(lin, paging::Access::data(true, user));
        }
        if Self::crosses_page(lin, size) {
            return self.linear_write_split(lin, size, value, user);
        }
        let phys = self.translate(lin, true, user)?;
        self.phys_write_inline(phys, size, value);
        self.bus_check(lin, paging::Access::data(true, user))
    }

    /// A write that straddles a page boundary: every byte translated before
    /// any is written.
    #[inline(never)]
    fn linear_write_split(&mut self, lin: u64, size: u8, value: u64, user: bool) -> Ex<()> {
        let mut phys = [0u64; 8];
        for i in 0..u64::from(size) {
            let addr = self.linear_byte(lin, i);
            phys[i as usize] = self.translate(addr, true, user)?;
        }
        // And, for a host whose address space refuses pages, both asked
        // whether they would take a store before either is given one
        // ([`Exec::store_probe`]).
        if self.exits(ExitReason::FAULT) {
            let near = 0x1000 - (lin & 0xfff);
            self.store_probe(lin, phys[0], user)?;
            self.store_probe(self.linear_byte(lin, near), phys[near as usize], user)?;
        }
        // A locked instruction's store of the operand it loaded: not made
        // at all if a sibling has changed any byte of it since.
        if self.lock_watch.is_some() && self.locked_split_lost(&phys, size) {
            return Ok(());
        }
        for i in 0..u64::from(size) {
            self.phys_write(phys[i as usize], 1, (value >> (8 * i)) & 0xff);
            self.bus_check(self.linear_byte(lin, i), paging::Access::data(true, user))?;
        }
        Ok(())
    }

    /// Whether a locked instruction's store to the `size` bytes at `phys`,
    /// which lie on two pages, has lost to a sibling's: it is of the operand
    /// the instruction last loaded ([`LockWatch::split`]) and some byte no
    /// longer holds what was loaded. Nothing is stored either way; a store
    /// that has lost is not made, and the instruction is made again.
    ///
    /// The bytes are compared as a unit before any is stored, as
    /// [`Exec::locked_write_bytes`] compares them, and then stored by the
    /// plain writes of the caller — which, unlike that function's second
    /// pass, a sibling on another host thread can still slip a store in
    /// front of. A locked operand on two pages is the split lock every
    /// operating system tells its programs not to make, and on one host
    /// thread the comparison is exact.
    #[cold]
    #[inline(never)]
    fn locked_split_lost(&mut self, phys: &[u64; 8], size: u8) -> bool {
        let Some(watch) = self.lock_watch.as_mut() else {
            return false;
        };
        let Some((at, read, expected)) = watch.split.take() else {
            return false;
        };
        let bytes = usize::from(size.min(8));
        if read != size || at[..bytes] != phys[..bytes] {
            return false;
        }
        let Some(view) = self.mem.try_view() else {
            return false;
        };
        for (i, &phys) in phys[..bytes].iter().enumerate() {
            let held = (expected >> (8 * i)) & 0xff;
            let addr = (phys & !0xffff_ffffu64) | (phys & u64::from(self.lines.a20_mask()));
            match view.compare_exchange_ram(addr, Width::U8, held, held) {
                Some(Ok(true)) => {}
                Some(Ok(false)) => {
                    watch.lost = true;
                    return true;
                }
                // Not plain RAM, or past its end: the plain writes' to make
                // and to have refused.
                _ => return false,
            }
        }
        false
    }

    /// An unpaged store that lies on two pages, for a host that takes faults:
    /// both pages are asked whether they would take it before anything is
    /// written, so one the address space refuses — a level-3 host's
    /// unmapped or read-only page — leaves memory as it was and names the
    /// first byte that was refused, which is what a handler has to map.
    ///
    /// Made as one bus write otherwise, the space wrote the bytes on the
    /// first page before it refused the second, and the fault could only
    /// name the store's first byte.
    #[cold]
    #[inline(never)]
    fn linear_write_probed(&mut self, lin: u64, size: u8, value: u64, user: bool) -> Ex<()> {
        let far = self.linear_byte(lin, 0x1000 - (lin & 0xfff));
        self.store_probe(lin, lin, user)?;
        self.store_probe(far, far, user)?;
        self.phys_write(lin, size, value);
        self.bus_check(lin, paging::Access::data(true, user))
    }

    /// Fault if the address space would refuse a store to physical address
    /// `phys`, which is where linear address `lin` is — without storing
    /// anything, charging anything or publishing a position.
    ///
    /// Only for a host that takes faults ([`ExitReason::FAULT`] in its
    /// mask): nothing else is told about a refusal. The space has no way to
    /// be asked, so the question is put as a store that changes nothing. On
    /// plain writable RAM that is one host compare-exchange of the byte with
    /// itself, atomic against a sibling's store. Anywhere else — a page that
    /// is not mapped, one that is read-only, a device — the byte is read the
    /// way a debugger reads it and written back the way the processor
    /// writes, and the answer to that write is the answer; a device at the
    /// far end of a store that straddles into it sees its own byte once
    /// more.
    #[cold]
    #[inline(never)]
    pub(super) fn store_probe(&mut self, lin: u64, phys: u64, user: bool) -> Ex<()> {
        let addr = self.masked(phys);
        let mem = self.mem;
        let exchanged = mem
            .try_view()
            .and_then(|view| view.compare_exchange_ram(addr, Width::U8, 0, 0));
        let refusal = match exchanged {
            Some(done) => done.err(),
            None => match mem.read(addr, Width::U8, MemAttrs::DEBUG) {
                Ok(byte) => mem.write(addr, Width::U8, byte, self.attrs).err(),
                Err(error) => Some(error),
            },
        };
        match refusal {
            None => Ok(()),
            Some(error) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = addr;
                Err(self.bus_fault(lin, paging::Access::data(true, user), error))
            }
        }
    }

    /// Whether an access of `size` bytes at `lin` spans two pages.
    #[inline]
    fn crosses_page(lin: u64, size: u8) -> bool {
        (lin & 0xfff) + u64::from(size) > 0x1000
    }

    /// Read from a linear address as the processor itself does, ignoring
    /// segmentation and privilege: descriptor tables, page tables and task
    /// state segments are all read this way.
    ///
    /// Privilege does not apply because there is no instruction operand here —
    /// the processor is walking its own structures — and the 386 walks them
    /// with paging *on*, which is why this goes through translation rather
    /// than straight to the bus.
    pub(super) fn sys_read(&mut self, lin: u64, size: u8) -> Ex<u64> {
        if !self.state.sys.paging() {
            return Ok(self.phys_read(lin, size));
        }
        if Self::crosses_page(lin, size) {
            let mut value = 0u64;
            for i in 0..u64::from(size) {
                let phys = self.translate(lin.wrapping_add(i), false, false)?;
                value |= self.phys_read(phys, 1) << (8 * i);
            }
            return Ok(value);
        }
        let phys = self.translate(lin, false, false)?;
        Ok(self.phys_read(phys, size))
    }

    /// Write to a linear address as the processor itself does.
    pub(super) fn sys_write(&mut self, lin: u64, size: u8, value: u64) -> Ex<()> {
        if !self.state.sys.paging() {
            self.phys_write(lin, size, value);
            return Ok(());
        }
        if Self::crosses_page(lin, size) {
            let mut phys = [0u64; 8];
            for i in 0..u64::from(size) {
                phys[i as usize] = self.translate(lin.wrapping_add(i), true, false)?;
            }
            for i in 0..u64::from(size) {
                self.phys_write(phys[i as usize], 1, (value >> (8 * i)) & 0xff);
            }
            return Ok(());
        }
        let phys = self.translate(lin, true, false)?;
        self.phys_write(phys, size, value);
        Ok(())
    }

    /// Read thirty-two bits the same way.
    pub(super) fn sys_read32(&mut self, lin: u64) -> Ex<u32> {
        Ok(self.sys_read(lin, 4)? as u32)
    }

    /// Write thirty-two bits the same way.
    pub(super) fn sys_write32(&mut self, lin: u64, value: u32) -> Ex<()> {
        self.sys_write(lin, 4, u64::from(value))
    }

    /// Read sixteen bits the same way.
    pub(super) fn sys_read16(&mut self, lin: u64) -> Ex<u32> {
        Ok(self.sys_read(lin, 2)? as u32)
    }

    // -- I/O -----------------------------------------------------------

    /// How wide an I/O transfer may be.
    ///
    /// The I/O space is thirty-two bits wide and stayed that way: `REX.W` on
    /// an `IN`, `OUT`, `INS` or `OUTS` is **ignored** rather than widening the
    /// transfer, because there is no 64-bit port cycle for it to mean (*Intel
    /// SDM* volume 2, `IN`/`OUT`). Clamping here rather than at each of the
    /// four call sites keeps the rule in one place.
    #[inline]
    const fn io_width(opsize: u8) -> u8 {
        if opsize > 4 { 4 } else { opsize }
    }

    /// One I/O read. A core with no I/O space sees an unterminated bus, which
    /// reads as ones — the same answer the corpus expects from a bare 8088.
    pub(super) fn io_read(&mut self, port: u16, size: u8) -> u32 {
        self.charge(self.variant().bus_clocks());
        self.publish_position();
        let Some(io) = self.io else {
            return match size {
                1 => 0xff,
                2 => 0xffff,
                _ => 0xffff_ffff,
            };
        };
        let width = match size {
            1 => Width::U8,
            2 => Width::U16,
            _ => Width::U32,
        };
        let read = io.read(u64::from(port), width, self.attrs);
        self.settle();
        match read {
            Ok(value) => value as u32,
            Err(_) => {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = u64::from(port);
                match size {
                    1 => 0xff,
                    2 => 0xffff,
                    _ => 0xffff_ffff,
                }
            }
        }
    }

    pub(super) fn io_write(&mut self, port: u16, size: u8, value: u32) {
        self.charge(self.variant().bus_clocks());
        self.publish_position();
        let Some(io) = self.io else {
            return;
        };
        let width = match size {
            1 => Width::U8,
            2 => Width::U16,
            _ => Width::U32,
        };
        if io
            .write(u64::from(port), width, u64::from(value), self.attrs)
            .is_err()
        {
            self.state.faults = self.state.faults.wrapping_add(1);
            self.state.last_fault = u64::from(port);
        }
        self.settle();
    }

    /// An 8-bit I/O read, split into byte transactions where the part's data
    /// bus is narrower than the operand.
    fn io_read_sized(&mut self, port: u16, size: u8) -> u32 {
        if self.legacy() && size == 2 {
            // An 8088 drives two byte cycles; the corpus records both.
            let lo = self.io_read(port, 1);
            let hi = self.io_read(port.wrapping_add(1), 1);
            return lo | (hi << 8);
        }
        self.io_read(port, size)
    }

    fn io_write_sized(&mut self, port: u16, size: u8, value: u32) {
        if self.legacy() && size == 2 {
            self.io_write(port, 1, value & 0xff);
            self.io_write(port.wrapping_add(1), 1, (value >> 8) & 0xff);
            return;
        }
        self.io_write(port, size, value);
    }

    /// [`Exec::io_permitted`], then note the I/O breakpoints the access hits.
    ///
    /// With `CR4.DE` set, a breakpoint whose `R/Wn` is `10` fires on an `IN`,
    /// `OUT`, `INS` or `OUTS` that touches any port in the `LENn` bytes from
    /// its address (low bits masked as for a data breakpoint, the port
    /// zero-extended to the register's width), as a **trap** after the
    /// instruction — reported through the same `DR6.Bn` bits and the same
    /// `#DB` as a data breakpoint (*Intel SDM* volume 3B §20.2.4, §20.2.5,
    /// §20.3.1.2). Only an access the permission check let through can hit
    /// one; one that faulted never happened. Without `CR4.DE` the encoding is
    /// undefined and fires nothing, as on a 386 and a 486.
    fn io_access(&mut self, port: u16, size: u8) -> Ex<()> {
        self.io_permitted(port, size)?;
        let dr = self.state.sys.dr;
        if dr[7] & dr7::ENABLES != 0 && self.state.sys.cr4 & prot::cr4::DE != 0 && !self.legacy() {
            let first = u64::from(port);
            for n in 0..4 {
                if !dr7::enabled(dr[7], n) || dr7::rw(dr[7], n) != dr7::IO {
                    continue;
                }
                let len = dr7::len(dr[7], n);
                let base = dr[n] & !(len - 1);
                if first < base + len && base < first + u64::from(size) {
                    self.db_hits |= 1 << n;
                }
            }
        }
        Ok(())
    }

    /// Check whether this privilege level may touch a port at all.
    ///
    /// Below `IOPL` it always may. At or above it, the task state segment's
    /// I/O permission bitmap decides one port at a time — the mechanism that
    /// lets a user-mode driver own a device without owning the machine.
    /// A bitmap that does not fit inside the segment limit denies access,
    /// which is what makes "no bitmap" mean "no ports".
    fn io_permitted(&mut self, port: u16, size: u8) -> Ex<()> {
        if !self.protected() {
            return Ok(());
        }
        // Inside a virtual-8086 task `IOPL` does not grant port access at all:
        // the permission bitmap is consulted for every port, whatever `IOPL`
        // says (*Intel SDM* Vol 3A §20.2.8). That separation is the point —
        // the task needs `IOPL` 3 so that `CLI`, `STI` and `INT n` run without
        // a trap, and the monitor still wants the ports it virtualises to come
        // to it.
        if !self.v86() && self.cpl() <= self.state.regs.iopl() {
            return Ok(());
        }
        let tss = self.state.sys.task;
        if !tss.present() {
            return Err(Fault::gp(0));
        }
        let map_base = self.sys_read16(tss.base.wrapping_add(0x66))? & 0xffff;
        for i in 0..u32::from(size) {
            let bit = u32::from(port) + i;
            let offset = map_base + (bit >> 3);
            if offset > tss.limit {
                return Err(Fault::gp(0));
            }
            let byte = {
                let lin = tss.base.wrapping_add(u64::from(offset));
                if self.state.sys.paging() {
                    let phys = self.translate(lin, false, false)?;
                    self.phys_read(phys, 1)
                } else {
                    self.phys_read(lin, 1)
                }
            };
            if byte & (1 << (bit & 7)) != 0 {
                return Err(Fault::gp(0));
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Instruction fetch
    // -----------------------------------------------------------------

    /// Fetch one byte of the instruction stream at `CS:offset`.
    fn fetch_at(&mut self, offset: u64) -> Ex<u8> {
        if self.legacy() {
            let segment = self.state.regs.cs;
            return Ok(self.fetch_read(linear(segment, offset as u16), 1) as u8);
        }
        let cs = self.state.sys.seg(seg::CS);
        let lin = if self.sixty_four() {
            // `CS` has no base and no limit in 64-bit mode; `RIP` *is* the
            // linear address, and it has to be canonical.
            if !prot::canonical(offset) {
                return Err(Fault::gp(0));
            }
            offset
        } else {
            if !cs.in_bounds(offset, 1) {
                return Err(Fault::gp(0));
            }
            prot::linear32(cs.base, offset)
        };
        let user = self.cpl() == 3;
        if !self.state.sys.paging() {
            let byte = self.fetch_code(lin);
            self.bus_check(lin, paging::Access::fetch(user))?;
            return Ok(byte);
        }
        // An instruction fetch is where the no-execute bit is consulted, and
        // the only place it is: a data read of the same page is fine.
        let phys = match self.fetch_translation(lin, user) {
            Some(phys) => phys,
            None => self.translate_access(lin, paging::Access::fetch(user))?,
        };
        let byte = self.fetch_code(phys);
        self.bus_check(lin, paging::Access::fetch(user))?;
        Ok(byte)
    }

    /// The physical address of a fetch the instruction buffer already holds a
    /// translation for and permits — [`Exec::translate_access`]'s hit, and
    /// nothing else of it.
    ///
    /// Every byte of an instruction is translated, because every byte can be
    /// the one that crosses into a page that is not there; and for all but the
    /// first in a page the answer is this one. `translate_access` reaches it
    /// only after assembling the walk's inputs out of the control registers
    /// (`Sys::tables`), which a hit barely reads — 106 host instructions a
    /// byte on an x86-64 Linux boot.
    ///
    /// `None` is "ask `translate_access`", which then finds the same entry and
    /// raises the fault, or finds none and walks: this decides nothing, it
    /// only declines. The buffer is synchronised to the topology first exactly
    /// as that function does, so the two cannot disagree about what is cached;
    /// and a fetch never refreshes the compiled path's shadow, so there is no
    /// third thing a hit there does.
    #[inline]
    fn fetch_translation(&mut self, lin: u64, user: bool) -> Option<u64> {
        let generation = self.mem.generation();
        // The buffer's own probe first, which is the rest of this function
        // with the synchronisation — a call, and a shadow to bring up to date
        // behind it — left out where there is nothing to synchronise.
        if let Some(frame) = self.state.tlb.fetch_hit(lin, generation, user) {
            return Some(frame | (lin & 0xfff));
        }
        self.state.tlb.sync(generation);
        let entry = self.state.tlb.get(lin, true)?;
        ((!user || entry.user) && !entry.no_execute).then_some(entry.frame | (lin & 0xfff))
    }

    /// One byte of the instruction stream at a physical address, on a part
    /// whose fetches are not individually visible on the bus.
    ///
    /// [`Exec::fetch_read`] with the address-space lookup served from
    /// [`FetchWindow`] where the page allows it: the same charge, the same A20
    /// gate, the same open-bus latch, and the same byte, because the window
    /// reads the store the space would have reached.
    ///
    /// Made as a **fetch** ([`AccessPurpose::FETCH`]), so a region that
    /// permits reading and not execution refuses it — `PROT_READ` without
    /// `PROT_EXEC`, which is what the address space enforces for the other
    /// cores' fetches too.
    #[inline]
    fn fetch_code(&mut self, addr: u64) -> u8 {
        self.charge(self.variant().bus_clocks());
        let masked = self.masked(addr);
        let attrs = self.attrs.with_purpose(AccessPurpose::FETCH);
        if let Some(byte) = self.state.fetch.read(self.mem, masked, attrs.read_perm()) {
            self.state.open_bus = byte;
            return byte;
        }
        match self.state.reads.read(self.mem, masked, Width::U8, attrs) {
            Ok(value) => {
                self.state.open_bus = value as u8;
                value as u8
            }
            Err(error) => self.open_bus_read(masked, 1, error) as u8,
        }
    }

    /// Top the prefetch queue up, as the bus interface unit does whenever the
    /// execution unit leaves the bus free.
    ///
    /// Only on the parts where the queue is architecturally visible. A 386
    /// prefetches too, but nothing can observe its queue contents, and filling
    /// one here would charge for fetches past a segment limit that hardware
    /// simply would not make.
    fn fill_queue(&mut self) -> Ex<()> {
        if !self.legacy() {
            return Ok(());
        }
        while self.state.queue.len() < self.state.queue.depth() {
            let offset = self
                .state
                .regs
                .rip
                .wrapping_add(u64::from(self.state.queue.len()))
                & 0xffff;
            let byte = self.fetch_at(offset)?;
            self.state.queue.push(byte);
        }
        Ok(())
    }

    /// Take the next instruction byte, refilling the queue if it is empty.
    fn fetch_byte(&mut self) -> Ex<u8> {
        let byte = if self.state.queue.len() == 0 {
            let offset = self.state.regs.rip;
            let byte = self.fetch_at(offset)?;
            if self.legacy() {
                self.state.queue.push(byte);
                self.state.queue.pop().unwrap_or(byte)
            } else {
                byte
            }
        } else {
            self.state.queue.pop().unwrap_or(self.state.open_bus)
        };
        // Guest arithmetic wraps in the guest's own width: `IP` is sixteen
        // bits and `ffff` is followed by `0000` in the same code segment,
        // while `EIP` is thirty-two and `RIP` sixty-four.
        self.state.regs.rip = if self.legacy() {
            (self.state.regs.rip & !0xffff) | u64::from(self.state.regs.rip.wrapping_add(1) as u16)
        } else if self.sixty_four() {
            self.state.regs.rip.wrapping_add(1)
        } else {
            (self.state.regs.rip & !0xffff_ffff)
                | u64::from(self.state.regs.rip.wrapping_add(1) as u32)
        };
        Ok(byte)
    }

    // -----------------------------------------------------------------
    // Flags
    // -----------------------------------------------------------------

    pub(super) fn flag(&self, mask: u32) -> bool {
        self.state.regs.eflags & mask != 0
    }

    pub(super) fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.state.regs.eflags |= mask;
        } else {
            self.state.regs.eflags &= !mask;
        }
    }

    /// Write the whole flags register, forcing the hard-wired bits into shape.
    pub(super) fn set_flags(&mut self, value: u32) {
        self.state.regs.eflags = Regs::normalise_flags(*self.cfg, value);
    }

    /// Even parity of the low eight bits — the only parity x86 computes.
    const fn parity(value: u8) -> bool {
        (value.count_ones() & 1) == 0
    }

    /// The most significant bit of an operand of `size` bytes.
    #[inline]
    pub(super) const fn msb(size: u8) -> u64 {
        1u64 << (size as u32 * 8 - 1)
    }

    /// The mask of an operand of `size` bytes.
    #[inline]
    pub(super) const fn mask(size: u8) -> u64 {
        match size {
            1 => 0xff,
            2 => 0xffff,
            4 => 0xffff_ffff,
            _ => u64::MAX,
        }
    }

    fn set_szp(&mut self, value: u64, size: u8) {
        let value = value & Self::mask(size);
        self.set_flag(flags::ZF, value == 0);
        self.set_flag(flags::SF, value & Self::msb(size) != 0);
        self.set_flag(flags::PF, Self::parity(value as u8));
    }

    // -----------------------------------------------------------------
    // The ALU
    // -----------------------------------------------------------------

    /// Add, at any operand size.
    ///
    /// One implementation rather than three: the flag rules are identical
    /// modulo where the sign bit and the carry out sit, and three copies is
    /// three places for them to drift apart.
    #[inline(always)]
    pub(super) fn add(&mut self, a: u64, b: u64, carry: bool, size: u8) -> u64 {
        let mask = Self::mask(size);
        let a = a & mask;
        let b = b & mask;
        // A 64-bit add can carry out of the host word too, so the carry is
        // taken from the wide sum's own overflow rather than from a comparison
        // against the mask — which would always be false at eight bytes.
        let (partial, c1) = a.overflowing_add(b);
        let (sum, c2) = partial.overflowing_add(u64::from(carry));
        let r = sum & mask;
        let carry_out = if size == 8 { c1 || c2 } else { sum > mask };
        self.set_flag(flags::CF, carry_out);
        self.set_flag(flags::AF, (a ^ b ^ r) & 0x10 != 0);
        let msb = Self::msb(size);
        self.set_flag(flags::OF, (!(a ^ b)) & (a ^ r) & msb != 0);
        self.set_szp(r, size);
        r
    }

    /// Subtract, at any operand size.
    #[inline(always)]
    pub(super) fn sub(&mut self, a: u64, b: u64, borrow: bool, size: u8) -> u64 {
        let mask = Self::mask(size);
        let a = a & mask;
        let b = b & mask;
        let (rhs, overflowed) = b.overflowing_add(u64::from(borrow));
        let r = a.wrapping_sub(rhs) & mask;
        // `b == mask` with a borrow in wraps `rhs` to zero at eight bytes,
        // which is a borrow whatever `a` is.
        self.set_flag(flags::CF, overflowed || a < rhs);
        self.set_flag(flags::AF, (a ^ b ^ r) & 0x10 != 0);
        let msb = Self::msb(size);
        self.set_flag(flags::OF, (a ^ b) & (a ^ r) & msb != 0);
        self.set_szp(r, size);
        r
    }

    /// Flags after `AND`, `OR`, `XOR` and `TEST`.
    ///
    /// Carry and overflow are documented as cleared. `AF` is documented as
    /// undefined; on the 8088 it is cleared too, on every one of the tens of
    /// thousands of corpus vectors that exercise it, so it is modelled as
    /// cleared rather than left alone.
    pub(super) fn logic_flags(&mut self, r: u64, size: u8) {
        self.set_flag(flags::CF | flags::OF | flags::AF, false);
        self.set_szp(r, size);
    }

    // -----------------------------------------------------------------
    // Sequences
    // -----------------------------------------------------------------

    /// The RESET sequence.
    ///
    /// On an 8086, `CS:IP` becomes `ffff:0000` and the flags hold only their
    /// hard-wired bits. On a 386 it is `f000:fff0` with a `CS` *base* of
    /// `ffff0000` — see [`Sys::reset`] for why that distinction is the one
    /// that decides whether firmware runs at all.
    ///
    /// The general registers are not specified by Intel and are left alone,
    /// which is what hardware does — a cold
    /// [`Device::reset`](rsemu_core::device::Device::reset) zeroes them
    /// separately, because determinism is a first-class mode.
    fn reset_sequence(&mut self) {
        self.state.reset_pending = false;
        self.state.halted = false;
        self.state.shutdown = false;
        self.state.int_shadow = false;
        // A `RESET` outranks an INIT rather than being a stronger flavour of
        // it: this processor is going to the reset vector, not waiting to be
        // told where to go.
        self.state.wait_for_sipi = false;
        let variant = self.variant();
        if variant.is_32bit() {
            let keep = self.state.regs;
            self.state.sys = Sys::reset();
            self.state.tlb.flush();
            let regs = &mut self.state.regs;
            regs.cs = 0xf000;
            regs.rip = 0xfff0;
            regs.ds = 0;
            regs.es = 0;
            regs.ss = 0;
            regs.fs = 0;
            regs.gs = 0;
            regs.eflags = flags::ALWAYS_SET;
            regs.rdx = u64::from(variant.reset_signature());
            let _ = keep;
        } else {
            self.state.sys = Sys::reset_8086();
            let regs = &mut self.state.regs;
            regs.cs = 0xffff;
            regs.rip = 0;
            regs.ds = 0;
            regs.es = 0;
            regs.ss = 0;
            regs.eflags = flags::RESERVED_SET;
        }
        self.state.queue.flush();
        self.charge(RESET_CLOCKS);
    }

    /// The INIT sequence.
    ///
    /// The third column of *Intel SDM* Vol 3A Table 9-1, "IA-32 Processor
    /// States Following Power-up, Reset, or INIT". Architecturally it is a
    /// reset that keeps a short list of things — and every item on that list is
    /// one this core either does not model at all or models here:
    ///
    /// * **The x87 and SSE register files, `MXCSR` and the tag word are
    ///   unchanged.** A *power-up* zeroes them; an INIT does not, so a
    ///   processor restarted by its neighbour comes back with whatever was on
    ///   its stack.
    /// * **The time-stamp counter is unchanged**, which is [`State::cycles`]
    ///   here — an INIT that reset it would make a guest's calibration loop
    ///   disagree with the wall it was calibrated against.
    /// * Caches, write buffers, machine-check banks and the memory type range
    ///   registers are unchanged. None of them is modelled, so nothing to do.
    ///
    /// Which is why this is [`reset_sequence`](Exec::reset_sequence) plus one
    /// flag rather than a second sequence beside it: everything Table 9-1's
    /// INIT column preserves, the *sequence* preserves already. What zeroes the
    /// register files is a cold
    /// [`Device::reset`](rsemu_core::device::Device::reset) — the power-up
    /// column — and that is a different entry point. Two sequences that agreed
    /// field for field would be two places to keep in step, and the second one
    /// would drift.
    ///
    /// **Where it leaves the processor is the whole difference.** A reset
    /// restarts at the reset vector; an INIT stops the processor in the
    /// wait-for-SIPI state, from which nothing but a Start-Up moves it
    /// ([`startup_sequence`](Exec::startup_sequence), and the *MultiProcessor
    /// Specification* v1.4 §B.4 for why those are two separate messages).
    ///
    /// The translation-lookaside buffer is the one deliberate departure: the
    /// table says it survives an INIT, and `reset_sequence` flushes it. A TLB
    /// emptier than the hardware's is never architecturally visible — every
    /// entry it drops is one the walk regenerates — and keeping stale entries
    /// across a sequence that has just zeroed `CR3` would be.
    fn init_sequence(&mut self) {
        self.reset_sequence();
        self.state.wait_for_sipi = true;
    }

    /// The Start-Up sequence: begin executing at `CS:IP = page << 8 : 0`.
    ///
    /// *MultiProcessor Specification* v1.4 §B.4 and *Intel SDM* Vol 3A §8.4.3:
    /// the Start-Up message's vector names a page, the processor loads it into
    /// `CS` as a real-mode selector — so the *cached base* is `page << 12` and
    /// the first fetch is from physical `000PP000H` — and clears `EIP`.
    /// **Nothing else changes**: the descriptor's limit and access rights are
    /// the ones the INIT left, which is why an application processor starts in
    /// real mode however the bootstrap processor is running.
    ///
    /// The clock figure is the reset sequence's, because no manual gives one
    /// for a Start-Up and it happens once per processor per boot. What must not
    /// be zero is the *charge*: a step that charges nothing is how this core
    /// tells a scheduler it has stopped, and a processor that has just been
    /// started has not.
    fn startup_sequence(&mut self, page: u8) {
        self.state.wait_for_sipi = false;
        self.state.halted = false;
        self.state.shutdown = false;
        self.state.int_shadow = false;
        let selector = u16::from(page) << 8;
        self.state.regs.cs = selector;
        self.state.regs.rip = 0;
        let entry = self.state.sys.seg_mut(seg::CS);
        entry.selector = selector;
        entry.base = u64::from(page) << 12;
        self.state.queue.flush();
        self.charge(RESET_CLOCKS);
    }

    // -- The stack -----------------------------------------------------

    /// How wide the stack pointer is: two bytes unless `SS` says otherwise.
    ///
    /// The `B` bit of the stack segment's descriptor, not the operand size —
    /// a 16-bit `push` onto a 32-bit stack still moves `ESP` and still
    /// addresses with all thirty-two bits.
    pub(super) fn stack_addr_size(&self) -> u8 {
        if self.legacy() {
            2
        } else if self.sixty_four() {
            // In 64-bit mode `SS` has no `B` bit that matters: the stack
            // pointer is `RSP`, always, and a descriptor cannot say otherwise.
            8
        } else if self.state.sys.seg(seg::SS).big() {
            4
        } else {
            2
        }
    }

    /// The current stack pointer, at the stack's address size.
    pub(super) fn sp(&self) -> u64 {
        match self.stack_addr_size() {
            2 => self.state.regs.rsp & 0xffff,
            4 => self.state.regs.rsp & 0xffff_ffff,
            _ => self.state.regs.rsp,
        }
    }

    /// Move the stack pointer, preserving the bits the stack's width does not
    /// reach.
    pub(super) fn set_sp(&mut self, value: u64) {
        let rsp = self.state.regs.rsp;
        self.state.regs.rsp = match self.stack_addr_size() {
            2 => (rsp & !0xffff) | (value & 0xffff),
            // A 32-bit stack pointer is `ESP`, and writing `ESP` zeroes the
            // top half exactly as any other 32-bit write does.
            4 => value & 0xffff_ffff,
            _ => value,
        };
    }

    /// Push `size` bytes: the stack pointer moves first, then the write
    /// happens.
    ///
    /// That order is why `PUSH SP` stores `SP - 2` on an 8086. The 80286
    /// changed it, which is handled at the `PUSH` itself rather than here.
    pub(super) fn push(&mut self, value: u64, size: u8) -> Ex<()> {
        let sp = self.sp().wrapping_sub(u64::from(size)) & Self::mask(self.stack_addr_size());
        self.set_sp(sp);
        self.write_mem(seg::SS, sp, size, value)
    }

    /// Check that the `bytes` under the stack pointer could be written, and
    /// write nothing: what an instruction that pushes several items asks
    /// before it pushes the first, so that a fault on a later one — the
    /// stack running off a mapped page, or onto one the address space
    /// refuses — does not leave the earlier ones stored.
    ///
    /// The checks are [`Exec::require_writable`]'s, of the run the pushes
    /// will fill: the segment's, and the pages'. A stack pointer that wraps
    /// within the run — `SP = 4` under a `PUSHA` — makes it two runs, the
    /// bytes below the pointer and the top of the offsets. Nothing on an
    /// 8086, which has no fault to raise.
    pub(super) fn require_pushes(&mut self, bytes: u64) -> Ex<()> {
        if self.legacy() || bytes == 0 {
            return Ok(());
        }
        let width = self.stack_addr_size();
        let sp = self.sp();
        let low = sp.wrapping_sub(bytes) & Self::mask(width);
        if width == 8 || sp >= bytes {
            return self.require_writable(seg::SS, low, bytes);
        }
        self.require_writable(seg::SS, low, bytes - sp)?;
        self.require_writable(seg::SS, 0, sp)
    }

    /// Run an x87 or MMX instruction so that one that faults leaves the
    /// x87 unit as it found it.
    ///
    /// Both kinds change the unit before they reach memory — an x87
    /// instruction records its instruction and operand pointers and its
    /// opcode, an MMX one marks every register valid and zeroes `TOP` — and
    /// an instruction that faults has not been executed: the handler's
    /// `FNSTENV` must name the last instruction that *was*, and the
    /// restarted instruction must find the stack it first found. Only where
    /// the instruction can fault after its gates, which is where it has a
    /// `memory` operand.
    #[inline]
    fn x87_kept(&mut self, memory: bool, run: impl FnOnce(&mut Self) -> Ex<()>) -> Ex<()> {
        if !memory {
            return run(self);
        }
        let unit = self.state.x87;
        let done = run(self);
        if done.is_err() {
            self.state.x87 = unit;
        }
        done
    }

    pub(super) fn pop(&mut self, size: u8) -> Ex<u64> {
        let sp = self.sp();
        let value = self.read_mem(seg::SS, sp, size)?;
        let next = sp.wrapping_add(u64::from(size)) & Self::mask(self.stack_addr_size());
        self.set_sp(next);
        Ok(value)
    }

    // -----------------------------------------------------------------
    // Decode
    // -----------------------------------------------------------------

    // Two calls in instruction, one for each restart strategy. With
    // ordinary inline LLVM keeps the shared setup out of line. Inlining
    // just this part saves 4 to 14 host instructions per guest instruction
    // on the x86_dispatch interpreter workloads (Callgrind, x86-64).
    #[inline(always)]
    fn begin_decoded(&mut self, decoded: &Decoded) {
        self.insn_len = decoded.fields.len;
        let f = &decoded.fields;
        match decoded.plan.ea {
            EaKind::None => self.ea = None,
            EaKind::Base { segment, register } => {
                // Truncating the sum gives exactly the low 32 bits
                // of wrapping 32-bit addition under an address override.
                let address = self
                    .state
                    .regs
                    .qword(register)
                    .wrapping_add(f.disp as i64 as u64)
                    & Self::mask(f.addrsize);
                debug_assert_eq!(segment, f.mem_segment());
                debug_assert_eq!(address, self.ea_offset(f, f.modrm.expect("base form")));
                self.ea = Some((segment, address));
            }
            other => self.prepare_ea(f, other),
        }
    }

    fn instruction(&mut self, memo: &mut DecodeMemo) -> Ex<()> {
        self.start_ip = self.state.regs.rip;
        self.insn_len = 0;
        let map = self.variant().map();
        let bits = self.code_bits();
        // The memo is borrowed separately from the execution state.
        // The common path can use its fields in place through execution.
        let slow;
        let decoded = match self.decode_in_page(map, bits, memo) {
            Some(decoded) => {
                // The in-page fetch cannot fault. Of the registers it
                // advances only RIP, and the memo admits at most 15 bytes.
                if decoded.plan.late_entry {
                    let (rsp, eflags) = (self.state.regs.rsp, self.state.regs.eflags);
                    #[cfg(debug_assertions)]
                    let before = self.state.regs;
                    let plan = &decoded.plan;
                    self.begin_decoded(decoded);
                    let result = self.execute_integer(&decoded.fields, plan);
                    if result.is_err() {
                        self.entry = self.state.regs;
                        self.entry.rsp = rsp;
                        self.entry.eflags = eflags;
                        #[cfg(debug_assertions)]
                        debug_assert_eq!(self.entry, before);
                        self.entry.rip = self.start_ip;
                    }
                    return result;
                }
                self.entry = self.state.regs;
                self.entry.rip = self.start_ip;
                decoded
            }
            None => {
                self.entry = self.state.regs;
                // A byte fetch can fault before we know the opcode.
                self.fill_queue()?;
                slow = Decoded::unkeyed(self.decode_by_byte(map, bits)?);
                // The in-page decoder admits at most 15 bytes. Only
                // this path can fetch a longer instruction. A 386
                // raises #GP before charging its execution clocks.
                if !self.legacy() && usize::from(slow.fields.len) > DecodeMemo::MAX_LEN {
                    self.insn_len = slow.fields.len;
                    return Err(Fault::gp(0));
                }
                self.charge(slow.plan.clocks);
                &slow
            }
        };
        let fields = &decoded.fields;
        let plan = &decoded.plan;
        self.begin_decoded(decoded);
        // `LOCK#` asserted: hold the space's bus lock across the whole
        // instruction, so that its read and its write are one indivisible
        // transaction to every other master on the space. Here rather than
        // around either access, because *both* halves have to be inside it —
        // and before the instruction has issued anything, which is the
        // invariant `LockRank::BUS_LOCK` rests on. It is released on every way
        // out, a fault included, which is why the guard has no name: a locked
        // instruction that faults gives the bus back before the exception
        // frame is pushed, exactly as hardware does.
        //
        // Spanning the whole instruction is also what puts the barrier in the
        // right place. `BusLock` fences at both ends, because a locked
        // instruction is architecturally a full barrier and not merely an
        // exclusion (*Intel SDM* volume 3 §9.1.2) — so the guard has to open
        // before the first access and close after the last one, or the fences
        // land inside the instruction they are supposed to bracket. That
        // matters most for the locked instruction that touches nothing shared:
        // `smp_mb()` on x86-64 is `lock addl $0, -4(%rsp)`, whose operand is
        // the core's own stack, so the exclusion is vacuous and the barrier is
        // the entire point.
        //
        // `self.mem` is copied out first. It is a `&'a AddressSpace`, so the
        // copy borrows the *space* for `'a` rather than borrowing `self`, and
        // `execute` can still take `&mut self` underneath the guard.
        if plan.locks {
            let mem = self.mem;
            let _bus = mem.bus_lock().acquire();
            // And the write of the operand stores only if it still holds what
            // the instruction read ([`LockWatch`]); when a sibling's plain
            // store landed in between, the instruction is made again.
            //
            // Again with the register file as `execute` found it — the
            // instruction pointer already past the instruction — rather than
            // as the instruction found it.
            let (before, ea) = (self.state.regs, self.ea);
            loop {
                self.lock_watch = Some(LockWatch::default());
                let done = self.execute(fields, plan);
                let lost = self.lock_watch.take().is_some_and(|w| w.lost);
                // The accesses of a locked instruction are shown to an
                // observer once it is known to have happened, and those of
                // an attempt that is about to be made again never are.
                if self.observe.is_some() {
                    self.observe_locked(lost && done.is_ok());
                }
                if !lost || done.is_err() {
                    return done;
                }
                self.state.regs = before;
                self.ea = ea;
            }
        }
        self.execute(fields, plan)
    }

    /// Decode the instruction at `CS:rIP` one fetched byte at a time: the
    /// general path, and the only one that can raise a fetch fault.
    fn decode_by_byte(&mut self, map: isa::Gen, bits: Bits) -> Ex<Fields> {
        // The decoder pulls bytes through a closure so that one decoder serves
        // the interpreter and the disassembler; a fetch fault has to escape it,
        // and a closure cannot return `Err`, so it is latched here.
        let mut fetch_fault: Option<Fault> = None;
        let fields = {
            let this = &mut *self;
            isa::decode_stream_as(map, bits, &mut || {
                if fetch_fault.is_some() {
                    return None;
                }
                match this.fetch_byte() {
                    Ok(byte) => Some(byte),
                    Err(fault) => {
                        fetch_fault = Some(fault);
                        None
                    }
                }
            })
        };
        match fetch_fault {
            Some(fault) => Err(fault),
            None => Ok(fields),
        }
    }

    /// Decode the instruction at `CS:rIP` when every byte of it lies in the
    /// page `rIP` is in and that page is one [`FetchWindow`] reads directly;
    /// `None`, with **nothing changed**, when it does not or cannot be shown
    /// to, and [`Exec::decode_by_byte`] then does the whole thing.
    ///
    /// # What is hoisted
    ///
    /// [`Exec::fetch_at`] answers four questions per byte — is the offset
    /// inside the code segment, where is it linearly, where is that
    /// physically, and what store is behind it — and for the bytes of one
    /// instruction in one page all four have one answer. So they are asked
    /// once, for the whole remainder of the page:
    ///
    /// * **The limit.** `SegReg::in_bounds(offset, n)` holds exactly when it
    ///   holds for each of the `n` bytes singly — its bound is on the last
    ///   byte, and an expand-down segment's on the first — and it refuses a
    ///   span that passes 4 GiB, so `EIP` cannot wrap inside the run. In
    ///   64-bit mode the test is canonicality, which is a property of the
    ///   bits above the page offset. A run the segment does not wholly cover
    ///   is declined rather than shortened: it is the last page of a segment.
    /// * **The translation.** One instruction-TLB entry maps the whole 4 KiB
    ///   page, and nothing between two fetches of one instruction can evict
    ///   it. Only a *hit* is used ([`Exec::fetch_translation`]); a miss owes a
    ///   walk, with its bus cycles and its accessed bits, and is declined.
    /// * **The store.** The window's, keyed as it always is.
    ///
    /// The run is measured on the *linear* address, because a segment base
    /// need not be page-aligned and the linear page is the one a translation
    /// covers.
    ///
    /// # What is not
    ///
    /// A hit still compares every instruction byte with live memory.
    /// A miss reads the stream one byte at a time from the same store.
    /// The previous instruction may have changed any of those bytes.
    /// The per-byte effects are applied together after the fetch:
    /// the clocks (a sum, and nothing
    /// reads the counter between two fetches — a fetch is not published,
    /// see [`Exec::fetch_read`]), the instruction pointer, and the open-bus
    /// latch, which holds the last byte fetched.
    ///
    /// An instruction that runs out of page before it runs out of bytes
    /// reports the stream truncated, and is decoded again from the start by
    /// the general path — which fetches the first page's bytes exactly as it
    /// would have, since nothing here was committed.
    #[inline]
    fn decode_in_page<'d>(
        &mut self,
        map: isa::Gen,
        bits: Bits,
        memo: &'d mut DecodeMemo,
    ) -> Option<&'d Decoded> {
        if self.legacy() || self.state.queue.len() != 0 {
            // The 8086's fetches are bus cycles through a visible queue.
            return None;
        }
        let rip = self.state.regs.rip;
        let long = self.sixty_four();
        let lin = if long {
            if !prot::canonical(rip) {
                return None;
            }
            rip
        } else {
            prot::linear32(self.state.sys.seg(seg::CS).base, rip)
        };
        // At least one byte, at most a page.
        let run = FetchWindow::PAGE - (lin & (FetchWindow::PAGE - 1));
        if !long && !self.state.sys.seg(seg::CS).in_bounds(rip, run) {
            return None;
        }
        let phys = if self.state.sys.paging() {
            let user = self.cpl() == 3;
            self.fetch_translation(lin, user)?
        } else {
            lin
        };
        let masked = self.masked(phys);
        // A fetch, so the page has to permit execution; one that does not is
        // left to the general path, which refuses it ([`Exec::fetch_code`]).
        let need = self.attrs.with_purpose(AccessPurpose::FETCH).read_perm();
        let span = self.state.fetch.span_at(self.mem, masked, need)?;
        let base = masked & (FetchWindow::PAGE - 1);
        // The width the decoder will actually use, which is what the memo is
        // keyed on: an 8086 map has one whatever it is asked for.
        let bits = match map {
            isa::Gen::I8086 => Bits::B16,
            isa::Gen::I386 => bits,
        };
        // The memo first: the same bytes at the same width decode to the same
        // thing ([`DecodeMemo`]). Every byte of the instruction is still read
        // from the store, so what is compared is what would have been decoded.
        let slot = match memo.lookup(lin, bits, run, span, base) {
            Some(slot) => {
                // Check the matched bytes. The live page could already
                // hold a different instruction since the comparison.
                #[cfg(debug_assertions)]
                {
                    let d = memo.slots.get(slot)?;
                    let key = (u128::from(d.lo) | (u128::from(d.hi) << 64)).to_le_bytes();
                    let mut bytes = key[..usize::from(d.fields.len)].iter().copied();
                    let fresh = isa::decode_stream_with(map, bits, &mut || bytes.next());
                    debug_assert_eq!((d.fields, d.plan), (fresh, Plan::of(&fresh)));
                }
                slot
            }
            None => memo.decode(lin, map, bits, |at| {
                if at < run {
                    span.read_u8(base + at)
                } else {
                    None
                }
            })?,
        };
        let decoded = memo.slots.get(slot)?;
        let (taken, last) = (u64::from(decoded.fields.len), decoded.last);
        // At most 15 bytes and one instruction. There is no observer
        // or fault between the fetch and the base execution charge.
        // Extra effective-address cycles on the 8086 still go through
        // the byte-at-a-time decoder.
        self.charge(self.variant().bus_clocks() * taken as u32 + decoded.plan.clocks);
        self.state.open_bus = last;
        // In the guest's own width, as `fetch_byte` advances it; the limit
        // check above is what says the low half does not wrap.
        self.state.regs.rip = if long {
            rip.wrapping_add(taken)
        } else {
            (rip & !0xffff_ffff) | u64::from((rip as u32).wrapping_add(taken as u32))
        };
        Some(decoded)
    }

    /// Whether this instruction asserts `LOCK#`.
    ///
    /// The decoder has already rejected invalid LOCK prefixes on the
    /// 386 and later. Even a faulting encoding can have a memory ModRM.
    /// An exchange with memory takes the lock implicitly.
    fn locks_the_bus(f: &Fields) -> bool {
        f.modrm.is_some_and(|m| !m.is_register())
            && (f.insn.op == Op::XCHG || (f.lock && f.insn.op != Op::UD))
    }

    /// Compute the memory operand's address once, before execution.
    ///
    /// The 8086 computes it in microcode and the cost depends on how many
    /// terms are summed, which is why the charge happens here rather than at
    /// the access.
    fn prepare_ea(&mut self, f: &Fields, kind: EaKind) {
        self.ea = None;
        // The addressing form was settled with the decode
        // ([`Plan::of`]); what is left is the part that reads registers.
        match (kind, f.modrm) {
            (EaKind::ModRm, Some(m)) => {
                self.ea = Some((f.mem_segment(), self.ea_offset(f, m)));
                if self.legacy() {
                    self.charge(isa::ea_clocks(m.md, m.rm, f.seg_override.is_some()));
                }
            }
            (EaKind::Direct, _) => {
                let offset = f.imm & Self::mask(f.addrsize);
                self.ea = Some((f.segment(seg::DS), offset));
            }
            _ => {}
        }
    }

    /// The offset half of a memory operand's address, from the registers as
    /// they stand *now*.
    ///
    /// Separate from [`prepare_ea`](Exec::prepare_ea) because one instruction
    /// has to ask twice — see `POP` with a stack-relative destination, which
    /// computes its address after the increment rather than before it. The
    /// clock charge stays in `prepare_ea`: an 8086 computes the address once
    /// however many times this is called.
    fn ea_offset(&self, f: &Fields, m: isa::ModRm) -> u64 {
        match f.addrsize {
            2 => {
                let regs = &self.state.regs;
                let terms = match m.rm {
                    0 => regs.word(3).wrapping_add(regs.word(6)), // BX+SI
                    1 => regs.word(3).wrapping_add(regs.word(7)), // BX+DI
                    2 => regs.word(5).wrapping_add(regs.word(6)), // BP+SI
                    3 => regs.word(5).wrapping_add(regs.word(7)), // BP+DI
                    4 => regs.word(6),                            // SI
                    5 => regs.word(7),                            // DI
                    6 if m.md == 0 => 0,
                    6 => regs.word(5), // BP
                    _ => regs.word(3), // BX
                };
                let disp = f.disp as u16;
                let value = if m.md == 0 && m.rm == 6 {
                    disp
                } else {
                    terms.wrapping_add(disp)
                };
                u64::from(value)
            }
            4 => u64::from(self.ea32(f, m)),
            _ => self.ea64(f, m),
        }
    }

    /// The 32-bit effective address: base, plus a scaled index, plus a
    /// displacement, all in 32-bit wrapping arithmetic.
    ///
    /// Thirty-two bits *even in 64-bit mode with a `67` prefix*, which is what
    /// makes this a separate function rather than a masked call into
    /// [`Exec::ea64`]: the terms are summed at the address size and the result
    /// is widened, not summed wide and masked. Widening first would let a
    /// negative displacement carry into the top half instead of wrapping.
    fn ea32(&self, f: &Fields, m: isa::ModRm) -> u32 {
        let regs = &self.state.regs;
        // `mod == 00, r/m == 101` is relative to the instruction pointer in
        // 64-bit mode under either address size: with a `67` prefix it is
        // `EIP + disp32`, the sum truncated to 32 bits (*Intel SDM* volume
        // 2 §2.2.1.6, "the address-size prefix ... truncates and
        // zero-extends the computed effective address").
        if f.rip_relative {
            return (regs.rip as u32).wrapping_add(f.disp as u32);
        }
        let mut value = 0u32;
        if m.rm == 4 {
            let sib = f.sib.unwrap_or(isa::Sib::new(0));
            // Base 5 with mode 0 is "no base": the displacement stands alone.
            if !(sib.base == 5 && m.md == 0) {
                value = value.wrapping_add(regs.dword(f.base_num()));
            }
            if f.has_index() {
                value = value.wrapping_add(regs.dword(f.index_num()) << sib.scale);
            }
        } else if !(m.rm == 5 && m.md == 0) {
            value = value.wrapping_add(regs.dword(f.rm_num()));
        }
        value.wrapping_add(f.disp as u32)
    }

    /// The 64-bit effective address.
    ///
    /// Three differences from the 32-bit form, all of them in the encodings
    /// that used to mean "no register": `mod == 00` with `r/m == 101` is now
    /// `RIP` plus the displacement rather than an absolute address; the SIB
    /// index field's "none" encoding is overridden by `REX.X`; and every term
    /// is sixty-four bits, so a negative displacement wraps at 2^64 rather
    /// than at 2^32.
    fn ea64(&self, f: &Fields, m: isa::ModRm) -> u64 {
        // `RIP` here is the address of the *next* instruction, which is what
        // the register already holds: the decoder has consumed every byte,
        // immediates included, before an effective address is computed.
        if f.rip_relative {
            return self.state.regs.rip.wrapping_add(f.disp as i64 as u64);
        }
        let regs = &self.state.regs;
        let mut value = 0u64;
        if m.rm == 4 {
            let sib = f.sib.unwrap_or(isa::Sib::new(0));
            if !(sib.base == 5 && m.md == 0) {
                value = value.wrapping_add(regs.qword(f.base_num()));
            }
            if f.has_index() {
                value = value.wrapping_add(regs.qword(f.index_num()) << sib.scale);
            }
        } else {
            value = value.wrapping_add(regs.qword(f.rm_num()));
        }
        value.wrapping_add(f.disp as i64 as u64)
    }

    pub(super) fn ea(&self) -> (u8, u64) {
        self.ea.unwrap_or((seg::DS, 0))
    }

    // -----------------------------------------------------------------
    // Operands
    // -----------------------------------------------------------------

    /// The operand width this encoding fixes, in bytes.
    fn width(f: &Fields) -> u8 {
        f.insn.width_bytes(f.opsize).unwrap_or(f.opsize)
    }

    /// Read one operand at `size` bytes.
    pub(super) fn read_arg(&mut self, f: &Fields, arg: Arg, size: u8) -> Ex<u64> {
        self.read_operand(f, Operand::of(f, arg), size)
    }

    #[inline(always)]
    fn read_operand(&mut self, f: &Fields, operand: Operand, size: u8) -> Ex<u64> {
        match operand {
            Operand::Register(n) => {
                // AH..BH need the legacy byte decoder. Every other read
                // can share the same width mask as memory and immediates.
                if size == 1 && !f.has_rex() {
                    Ok(u64::from(self.state.regs.byte(n)))
                } else {
                    Ok(self.state.regs.qword(n) & Self::mask(size))
                }
            }
            Operand::Memory => {
                let (sr, off) = self.ea();
                Ok(self.read_mem(sr, off, size)? & Self::mask(size))
            }
            Operand::Immediate => Ok(f.imm & Self::mask(size)),
            Operand::Other(arg) => self.read_other(f, arg, size),
        }
    }

    #[inline(never)]
    fn read_other(&mut self, f: &Fields, arg: Arg, size: u8) -> Ex<u64> {
        let regs = &self.state.regs;
        let rex = f.has_rex();
        let value = match arg {
            Arg::Rd => regs.read(f.rm_num(), self.system_reg_size(), rex),
            Arg::Cd => self.read_control(f.reg_num())?,
            Arg::Dd => self.read_debug(f.reg_num())?,
            Arg::Td => self.read_test(f.reg_num())?,
            // On an 8086 only the low two bits of `reg` are decoded, which is
            // why `8C` accepts a `reg` of 4-7 and aliases down onto `ES`-`DS`.
            Arg::Sw => {
                let index = f.modrm.map_or(0, |m| m.reg);
                let index = if self.legacy() { index & 3 } else { index };
                u64::from(regs.segment(index))
            }
            Arg::Sr => u64::from(regs.segment((f.opcode >> 3) & 7)),
            Arg::Al => u64::from(regs.byte(0)),
            Arg::Cl => u64::from(regs.byte(1)),
            Arg::Dx => regs.read(2, 2, rex),
            Arg::One => 1,
            Arg::M | Arg::Mp | Arg::Ms => self.ea().1,
            // String operands are driven by string_step, which knows
            // which pointer moves. Nothing else should ask for one.
            _ => 0,
        };
        // The width the *result* is narrowed to is the operand's, and for the
        // system registers that is not the instruction's operand size.
        //
        // `MOV r64, CR2` in 64-bit mode transfers sixty-four bits with no
        // `REX.W`, so `Fields::opsize` says four and the answer is eight. This
        // mask said four, and the bug it produced is the reason the comment is
        // this long: a 64-bit Linux reads `CR2` in its early page-fault
        // handler, computes `cr2 - PAGE_OFFSET`, and decides the address is
        // out of range when the top half is missing. It then declines to map
        // the page, falls through to a handler that has no fixup, and halts —
        // in a loop, with no console yet, having printed nothing at all.
        let width = match arg {
            Arg::Rd | Arg::Cd | Arg::Dd | Arg::Td => self.system_reg_size(),
            _ => size,
        };
        Ok(value & Self::mask(width))
    }

    /// How wide a control- or debug-register move is.
    ///
    /// Always the full register: `MOV CR0, r` in 64-bit mode transfers
    /// sixty-four bits with no `REX.W` and *cannot* be narrowed by a `66`
    /// prefix. Below long mode it is thirty-two (*Intel SDM* volume 2,
    /// `MOV — Move to/from Control Registers`).
    #[inline]
    fn system_reg_size(&self) -> u8 {
        if self.sixty_four() { 8 } else { 4 }
    }

    /// Write one operand at `size` bytes.
    pub(super) fn write_arg(&mut self, f: &Fields, arg: Arg, size: u8, value: u64) -> Ex<()> {
        self.write_operand(f, Operand::of(f, arg), size, value)
    }

    #[inline]
    fn write_operand(&mut self, f: &Fields, operand: Operand, size: u8, value: u64) -> Ex<()> {
        match operand {
            Operand::Register(n) => {
                self.state.regs.write(n, size, f.has_rex(), value);
                Ok(())
            }
            Operand::Memory => {
                let (sr, off) = self.ea();
                self.write_mem(sr, off, size, value)
            }
            Operand::Immediate => Ok(()),
            Operand::Other(arg) => self.write_other(f, arg, value),
        }
    }

    #[inline(never)]
    fn write_other(&mut self, f: &Fields, arg: Arg, value: u64) -> Ex<()> {
        let rex = f.has_rex();
        match arg {
            Arg::Rd => {
                let width = self.system_reg_size();
                self.state.regs.write(f.rm_num(), width, rex, value);
            }
            Arg::Cd => self.write_control(f.reg_num(), value)?,
            Arg::Dd => self.write_debug(f.reg_num(), value)?,
            Arg::Td => self.write_test(f.reg_num(), value)?,
            Arg::Sw => {
                let index = f.modrm.map_or(0, |m| m.reg);
                let index = if self.legacy() { index & 3 } else { index };
                self.load_segment(index, value as u16)?;
            }
            Arg::Sr => {
                let index = (f.opcode >> 3) & 7;
                self.load_segment(index, value as u16)?;
            }
            Arg::Al => self.state.regs.set_byte(0, value as u8),
            Arg::Cl => self.state.regs.set_byte(1, value as u8),
            Arg::Dx => self.state.regs.write(2, 2, rex, value),
            _ => {}
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Execution
    // -----------------------------------------------------------------

    #[inline]
    fn execute(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        if !plan.integer {
            return self.execute_extension(f, plan);
        }
        self.execute_integer(f, plan)
    }

    /// The five families that are dispatched ahead of the integer match.
    ///
    /// Reached only for an encoding [`Plan::of`] says is one of them, which
    /// it decides from the same five tests made here — so an encoding that is
    /// none of them never pays for asking, and one that falls through all
    /// five here (an escape opcode on a part that *has* a floating-point
    /// unit, whose row is not an x87 operation) carries on into the integer
    /// match exactly as it did.
    #[inline(never)]
    fn execute_extension(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        let insn = f.insn;
        // A part with **no** floating-point unit answers every escape the way
        // this core did before there was one: `#NM` with `CR0.EM` or `CR0.TS`
        // set, and otherwise a bus cycle for a coprocessor that is not there
        // to answer it. That is what an 80386 with an empty 80387 socket does,
        // and it is what the hardware corpus measures — so the check is on the
        // *opcode* rather than on the resolved operation, which for an
        // unassigned extension is `Op::UD` and would otherwise raise `#UD` on
        // a part that never decoded the escape in the first place.
        if !self.cfg.features.fpu && !f.two_byte && matches!(f.opcode, 0xd8..=0xdf) {
            return self.escape(f);
        }
        // The two floating-point families are dispatched ahead of the match
        // rather than inside it: they are a hundred and sixty operations
        // between them, every one of which needs the same gating checks first,
        // and threading that through the integer match would put the check in
        // a hundred and sixty places.
        // Every VEX encoding goes to one dispatcher, ahead of the rest: its
        // gates are AVX's rather than SSE's, whatever the operation.
        //
        // BMI1 and BMI2 borrow the encoding and nothing else: theirs is the
        // general-register gate, in `bmi`.
        if f.is_vex() {
            if insn.op.is_bmi() {
                return self.bmi(f);
            }
            return self.vex_instruction(f);
        }
        if insn.op.is_x87() {
            let memory = f.modrm.is_some_and(|m| !m.is_register());
            return self.x87_kept(memory, |this| this.x87_instruction(f));
        }
        // Ahead of the SSE dispatcher because most MMX rows name an SSE2
        // operation (`PADDB` on `MM` registers is `PADDB`); the row's
        // operands are what route it here, with MMX's gates and its x87 side
        // effects.
        if insn.is_mmx() {
            // `MASKMOVQ`'s memory operand is implicit.
            let memory = insn.op == Op::MASKMOVQ || f.modrm.is_some_and(|m| !m.is_register());
            return self.x87_kept(memory, |this| this.mmx_instruction(f));
        }
        if insn.op.is_simd() {
            return self.sse_instruction(f);
        }
        self.execute_integer(f, plan)
    }

    /// Keep common arithmetic, moves, branches and stack accesses in a
    /// smaller dispatch. The other integer operations have larger stack
    /// frames and share fewer of the precomputed operands in `plan`.
    #[allow(clippy::too_many_lines)]
    fn execute_integer(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        let size = plan.size;
        let insn = f.insn;
        match insn.op {
            Op::UD => return Err(Fault::bare(VEC_UD)),
            Op::ADD | Op::ADC | Op::SUB | Op::SBB | Op::CMP | Op::AND | Op::OR | Op::XOR => {
                self.arith(f, plan)?;
            }
            Op::TEST => {
                let a = self.read_operand(f, plan.dst, size)?;
                let b = self.read_operand(f, plan.src, size)?;
                self.logic_flags(a & b, size);
            }
            Op::INC | Op::DEC => {
                let carry = self.flag(flags::CF);
                let a = self.read_operand(f, plan.dst, size)?;
                let r = if insn.op == Op::INC {
                    self.add(a, 1, false, size)
                } else {
                    self.sub(a, 1, false, size)
                };
                self.write_operand(f, plan.dst, size, r)?;
                self.set_flag(flags::CF, carry);
            }
            Op::NOT => {
                let a = self.read_operand(f, plan.dst, size)?;
                self.write_operand(f, plan.dst, size, !a)?;
            }
            Op::NEG => {
                let a = self.read_operand(f, plan.dst, size)?;
                let r = self.sub(0, a, false, size);
                self.write_operand(f, plan.dst, size, r)?;
            }
            Op::MOV => self.mov(f, plan)?,
            Op::MOVZX | Op::MOVSX => {
                let src_size = if insn.src == Arg::Eb { 1 } else { 2 };
                let raw = self.read_operand(f, plan.src, src_size)?;
                let value = if insn.op == Op::MOVZX {
                    raw
                } else {
                    Self::sign_extend(raw, src_size)
                };
                self.write_operand(f, plan.dst, f.opsize, value)?;
            }
            // `MOVSXD` reclaimed `ARPL`'s encoding, and its source is always
            // thirty-two bits: without `REX.W` it is an expensive `mov r32,
            // r/m32`, and with one it is the only sign-extending move from a
            // doubleword long mode has.
            Op::MOVSXD => {
                let raw = self.read_operand(f, plan.src, 4)?;
                let value = if f.opsize == 8 {
                    Self::sign_extend(raw, 4)
                } else {
                    raw
                };
                self.write_operand(f, plan.dst, f.opsize, value)?;
            }
            Op::CALL => self.call_near(f)?,
            Op::JMP => {
                let target = match insn.dst {
                    Arg::Jv | Arg::Jb => self.relative_target(f),
                    _ => self.read_arg(f, insn.dst, f.opsize)?,
                };
                self.jump_near(target, f.opsize)?;
            }
            Op::RET => {
                let ip = self.pop(f.opsize)?;
                let extra = if matches!(insn.dst, Arg::Iw | Arg::Iv | Arg::Iz) {
                    f.imm & 0xffff
                } else {
                    0
                };
                self.jump_near(ip, f.opsize)?;
                let sp = self.sp().wrapping_add(extra);
                self.set_sp(sp);
            }
            op if op.is_conditional_jump() => {
                let cc = op.condition_code().unwrap_or(0);
                if self.condition(cc) {
                    let target = self.relative_target(f);
                    self.jump_near(target, f.opsize)?;
                }
            }
            Op::LEA => {
                // A register is not an address: "#UD If source operand is
                // not a memory location" (*Intel SDM* volume 2, `LEA`), in
                // every mode. An 8086 has no invalid-opcode exception and
                // stores the address its last instruction computed, which is
                // what the corpus holds it to.
                if f.rm_is_register() && !self.legacy() {
                    return Err(Fault::bare(VEC_UD));
                }
                let offset = self.ea().1;
                // The address size decides how much of the address exists; the
                // operand size decides how much of it is stored.
                let offset = offset & Self::mask(f.addrsize);
                self.write_operand(f, plan.dst, f.opsize, offset)?;
            }
            Op::PUSH => self.push_op(f, plan.dst)?,
            Op::POP => {
                let value = self.pop(f.opsize)?;
                // *Intel SDM* volume 2, `POP`: "If the ESP register is used as
                // a base register for addressing a destination operand in
                // memory, the POP instruction computes the effective address
                // of the operand **after** it increments the ESP register."
                //
                // So the address is recomputed here rather than reused from
                // decode. It costs one recomputation on every `POP` to memory
                // and it is the only way to be right: `pop 0x10(%rsp)` — which
                // is how a compiler writes `local_irq_save` on x86-64 — stores
                // eight bytes lower than it should when the address is taken
                // before the pop, quietly overwriting whatever local lives
                // there. A Linux kernel does exactly that in `__text_poke`,
                // loses the argument in the clobbered slot, and dies with a
                // null-pointer dereference sixteen instructions later
                // (`tests/pc64_linux.rs`).
                //
                // Only 32- and 64-bit addressing can name the stack pointer as
                // a base at all, so a 16-bit `POP` recomputes the same answer
                // it already had.
                if let Some(m) = f.modrm
                    && !m.is_register()
                    && insn.dst.uses_modrm_memory()
                {
                    self.ea = Some((f.mem_segment(), self.ea_offset(f, m)));
                }
                self.write_operand(f, plan.dst, f.opsize, value)?;
            }
            op if op.is_cmov() => {
                if !self.cfg.features.cmov {
                    return Err(Fault::bare(VEC_UD));
                }
                let cc = op.condition_code().unwrap_or(0);
                let value = self.read_operand(f, plan.src, size)?;
                // The destination is written **either way**: a `CMOV` whose
                // condition is false still zero-extends a 32-bit destination
                // into its 64-bit register, because the write happens and only
                // the value is selected. Writing back what was read is how
                // that stays true without a second code path.
                let value = if self.condition(cc) {
                    value
                } else {
                    self.read_operand(f, plan.dst, size)?
                };
                self.write_operand(f, plan.dst, size, value)?;
            }
            op if op.is_setcc() => {
                let cc = op.condition_code().unwrap_or(0);
                let value = u64::from(self.condition(cc));
                self.write_operand(f, plan.dst, 1, value)?;
            }
            _ => return self.execute_other_integer(f, plan),
        }
        Ok(())
    }

    /// Remaining instructions after extension and common integer dispatch.
    /// Keep this out of line so a simple move need not set up this frame.
    #[inline(never)]
    #[allow(clippy::too_many_lines)]
    fn execute_other_integer(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        let size = plan.size;
        let insn = f.insn;
        match insn.op {
            Op::RDMSR => self.rdmsr()?,
            Op::RDTSC => self.rdtsc()?,
            Op::RDTSCP => self.rdtscp()?,
            Op::WRMSR => self.wrmsr()?,
            Op::CLFLUSH | Op::CLFLUSHOPT | Op::CLWB => self.cache_line(insn.op)?,
            Op::RDFSBASE | Op::RDGSBASE | Op::WRFSBASE | Op::WRGSBASE => {
                self.segment_base(f, insn.op)?;
            }
            Op::RDRAND | Op::RDSEED => self.random_number(f, insn.op)?,
            Op::RDPID => self.rdpid(f)?,
            // With the host taking system calls, `SYSCALL` is the host's
            // entry point rather than the kernel's: none of `LSTAR`, `STAR`,
            // `RCX`, `R11`, `RFLAGS`, `CS` or `SS` is touched — and nor is the
            // `EFER.SCE` check, which asks whether a *guest* kernel has set up
            // the entry point the host is replacing. The decode still decides:
            // outside 64-bit mode this encoding is `#UD` and never gets here.
            Op::SYSCALL if self.exits(ExitReason::SYSCALL) => self.syscall_exit(f),
            Op::SYSCALL => self.syscall()?,
            // `SYSENTER` exists only as an exit. The instruction itself — its
            // three model-specific registers and `CPUID`'s `SEP` bit — is not
            // modelled, so a guest that executes it architecturally gets the
            // `#UD` of a part without it (*Intel SDM* volume 2, `SYSENTER`).
            Op::SYSENTER if self.exits(ExitReason::SYSCALL) => self.syscall_exit(f),
            Op::SYSENTER => return Err(Fault::bare(VEC_UD)),
            Op::SYSRET => self.sysret(f.opsize)?,
            Op::SWAPGS => self.swapgs()?,
            // A non-temporal store of a general register: `MOV m, r` at four
            // or eight bytes by `REX.W`, with no cache here to bypass. It is
            // SSE2's and touches no SIMD state, so the feature is its only
            // gate — not `CR0.EM`, `CR0.TS` or `CR4.OSFXSR` — and it has no
            // register form (*Intel SDM* volume 2, `MOVNTI`).
            Op::MOVNTI => {
                if !self.cfg.features.sse2 || f.modrm.is_some_and(|m| m.is_register()) {
                    return Err(Fault::bare(VEC_UD));
                }
                let width = if f.rex_w() { 8 } else { 4 };
                let value = self.read_arg(f, Arg::Gy, width)?;
                self.write_arg(f, Arg::Ey, width, value)?;
            }
            // A `REX` prefix never reaches execution: the decoder consumes it
            // and it becomes a field. Reaching here would be a decoder bug,
            // and doing nothing is the least harmful way to say so.
            Op::REX => {}
            // The three read-modify-writes, and each is still a **read then a
            // write** with a window between them — but the window is now
            // closed against another master's locked access, because
            // `instruction` holds the space's `BusLock` across the whole of
            // one of these whenever `LOCK#` is asserted (and `XCHG` with a
            // memory operand asserts it with no prefix at all). A *plain*
            // store by a sibling can still land in the window; see
            // `core::space::BusLock`'s "What it does not make atomic" for why
            // that is where the line is drawn.
            Op::XCHG => {
                let a = self.read_arg(f, insn.dst, size)?;
                let b = self.read_arg(f, insn.src, size)?;
                self.write_arg(f, insn.dst, size, b)?;
                self.write_arg(f, insn.src, size, a)?;
            }
            Op::XADD => {
                let a = self.read_arg(f, insn.dst, size)?;
                let b = self.read_arg(f, insn.src, size)?;
                let sum = self.add(a, b, false, size);
                self.write_arg(f, insn.src, size, a)?;
                self.write_arg(f, insn.dst, size, sum)?;
            }
            Op::CMPXCHG => {
                let dst = self.read_arg(f, insn.dst, size)?;
                let acc = self.state.regs.read(0, size, false);
                // The comparison sets the flags whichever way it goes; the
                // accumulator is only reloaded on a mismatch.
                self.sub(acc, dst, false, size);
                if acc & Self::mask(size) == dst {
                    let src = self.read_arg(f, insn.src, size)?;
                    self.write_arg(f, insn.dst, size, src)?;
                } else {
                    self.state.regs.write(0, size, false, dst);
                    // A failed `CMPXCHG` still writes a destination in
                    // memory back, so a locked read-modify-write on the bus
                    // looks the same either way. An access observer is not
                    // shown it: a compare-and-exchange that does not match
                    // reports its load and no store (`core::exec::observe`).
                    //
                    // A destination *register* is not written: a 32-bit one
                    // keeps its upper half, where a write would have
                    // zero-extended it. Observed on an AMD Zen 5 part
                    // (`0F B1 C2` with `RDX` = fb43ebbe5eee45f8 leaves it
                    // whole); the manuals' pseudocode has "DEST := TEMP" on
                    // this path and does not say which.
                    if !f.rm_is_register() {
                        self.observe_mute(true);
                        let written = self.write_arg(f, insn.dst, size, dst);
                        self.observe_mute(false);
                        written?;
                    }
                }
            }
            Op::BSWAP => {
                let index = f.opcode_reg();
                if f.opsize == 8 {
                    let value = self.state.regs.qword(index);
                    self.state.regs.set_qword(index, value.swap_bytes());
                } else if f.opsize == 2 {
                    // "When the BSWAP instruction references a 16-bit
                    // register, the result is undefined" (*Intel SDM* volume
                    // 2, `BSWAP`). What a processor does is clear the word
                    // and leave every bit above it, the upper half of a
                    // 64-bit register included — a 16-bit write of zero —
                    // which is a 32-bit swap's low word when the upper word
                    // was zero-extended in. Observed on an AMD Zen 5 part,
                    // with and without `REX.B`.
                    self.state.regs.set_word(index, 0);
                } else {
                    let value = self.state.regs.dword(index);
                    self.state.regs.set_dword(index, value.swap_bytes());
                }
            }
            Op::LES | Op::LDS | Op::LSS | Op::LFS | Op::LGS => self.load_far_pointer(f)?,
            Op::PUSHA => self.pusha(f)?,
            Op::POPA => self.popa(f)?,
            Op::ENTER => self.enter(f)?,
            Op::LEAVE => {
                // `LEAVE` is `mov esp, ebp` then `pop ebp`, and the stack's
                // address size decides which halves move.
                let bp = match self.stack_addr_size() {
                    2 => u64::from(self.state.regs.word(5)),
                    4 => u64::from(self.state.regs.dword(5)),
                    _ => self.state.regs.rbp,
                };
                self.set_sp(bp);
                let value = self.pop(f.opsize)?;
                self.state.regs.write(5, f.opsize, false, value);
            }
            Op::PUSHF => {
                // `VM` and `RF` are never stored: the image on the stack has to
                // be one `POPF` could legally restore.
                //
                // `PUSHF` is `IOPL`-sensitive in a virtual-8086 task (*Intel
                // SDM* Vol 3A §20.2.7): below `IOPL` 3 the monitor is meant to
                // see it, because the task's idea of `IF` is not the
                // processor's.
                if self.v86() && self.state.regs.iopl() != 3 {
                    return Err(Fault::gp(0));
                }
                let value = self.state.regs.eflags & !(flags::VM | flags::RF);
                self.push(u64::from(value), f.opsize)?;
            }
            Op::POPF => self.popf(f)?,
            // `LAHF` and `SAHF` are valid in 64-bit mode only on a part that
            // says so in `CPUID.80000001H:ECX[0]`; the first long-mode
            // processors left them out (*Intel SDM* volume 2, `LAHF`, the
            // 64-bit mode column; *AMD64 APM* volume 3, `LAHF`).
            Op::SAHF | Op::LAHF if self.sixty_four() && !self.cfg.features.lahf_lm => {
                return Err(Fault::bare(VEC_UD));
            }
            Op::SAHF => {
                let ah = u32::from(self.state.regs.byte(4));
                let kept = self.state.regs.eflags & !flags::LOW_BYTE;
                self.set_flags(kept | (ah & flags::LOW_BYTE));
            }
            Op::LAHF => {
                let low = (self.state.regs.eflags & 0xff) as u8;
                self.state.regs.set_byte(4, low);
            }
            Op::CBW => match f.opsize {
                2 => {
                    let al = self.state.regs.byte(0);
                    self.state.regs.set_word(0, i16::from(al as i8) as u16);
                }
                4 => {
                    // `CWDE`: the same opcode with a 32-bit operand size.
                    let ax = self.state.regs.word(0);
                    self.state.regs.set_dword(0, i32::from(ax as i16) as u32);
                }
                _ => {
                    // `CDQE`, which needs `REX.W`.
                    let eax = self.state.regs.dword(0);
                    self.state.regs.set_qword(0, i64::from(eax as i32) as u64);
                }
            },
            Op::CWD => match f.opsize {
                2 => {
                    let fill = if self.state.regs.word(0) & 0x8000 != 0 {
                        0xffff
                    } else {
                        0
                    };
                    self.state.regs.set_word(2, fill);
                }
                4 => {
                    // `CDQ`.
                    let fill = if self.state.regs.dword(0) & 0x8000_0000 != 0 {
                        0xffff_ffff
                    } else {
                        0
                    };
                    self.state.regs.set_dword(2, fill);
                }
                _ => {
                    // `CQO`.
                    let fill = if self.state.regs.rax & (1 << 63) != 0 {
                        u64::MAX
                    } else {
                        0
                    };
                    self.state.regs.set_qword(2, fill);
                }
            },
            Op::ROL | Op::ROR | Op::RCL | Op::RCR | Op::SHL | Op::SHR | Op::SAR | Op::SETMO => {
                self.shift(f, size)?;
            }
            Op::SHLD | Op::SHRD => self.double_shift(f, size)?,
            Op::MUL | Op::IMUL => self.multiply(f, size)?,
            Op::DIV | Op::IDIV => self.divide(f, size)?,
            Op::AAM => self.aam(f)?,
            Op::AAD => self.aad(f)?,
            Op::DAA => self.decimal_adjust(false),
            Op::DAS => self.decimal_adjust(true),
            Op::AAA => self.ascii_adjust(false),
            Op::AAS => self.ascii_adjust(true),
            Op::CLC => self.set_flag(flags::CF, false),
            Op::STC => self.set_flag(flags::CF, true),
            Op::CMC => {
                let cf = self.flag(flags::CF);
                self.set_flag(flags::CF, !cf);
            }
            Op::CLD => self.set_flag(flags::DF, false),
            Op::STD => self.set_flag(flags::DF, true),
            Op::CLI => {
                if self.protected() && self.cpl() > self.state.regs.iopl() {
                    return Err(Fault::gp(0));
                }
                self.set_flag(flags::IF, false);
            }
            Op::STI => {
                if self.protected() && self.cpl() > self.state.regs.iopl() {
                    return Err(Fault::gp(0));
                }
                self.set_flag(flags::IF, true);
                // `STI` shares the one-instruction shadow with `MOV SS`: the
                // instruction after it runs before any interrupt can, which is
                // what makes `sti` / `hlt` race-free.
                self.state.int_shadow = true;
            }
            // The reserved-NOP space, `ENDBR64` among it: the operand was
            // decoded so the instruction has the right length, and is never
            // accessed. See the rows in `isa`.
            Op::NOPR => {}
            Op::NOP => {
                // `90` is `XCHG eAX, eAX`, which is why it is a no-op. With
                // `REX.B` the second operand becomes `R8`, and the exchange is
                // real again — `49 90` is `xchg r8, rax`, not a longer `nop`.
                if f.rex & 1 != 0 {
                    let index = f.opcode_reg();
                    let a = self.state.regs.read(0, size, true);
                    let b = self.state.regs.read(index, size, true);
                    self.state.regs.write(0, size, true, b);
                    self.state.regs.write(index, size, true, a);
                }
            }
            // `WAIT` is not a no-operation on a part with a floating-point
            // unit: it is the synchronisation point at which a deferred `#MF`
            // is delivered.
            Op::WAIT => {
                if self.cfg.features.fpu {
                    self.fwait()?;
                }
            }
            Op::LOCK | Op::REP | Op::REPNE | Op::SEG => {}
            Op::CMPXCHG8B => self.cmpxchg8b(f)?,
            Op::XSAVE | Op::XSAVEOPT | Op::XSAVEC | Op::XRSTOR => self.xsave_instruction(f)?,
            Op::XGETBV => self.xgetbv()?,
            Op::XSETBV => self.xsetbv()?,
            Op::CRC32 => self.crc32(f)?,
            Op::POPCNT => self.popcnt(f, size)?,
            Op::LZCNT => self.lzcnt(f, size)?,
            Op::TZCNT => self.tzcnt(f, size)?,
            Op::MOVBE => self.movbe(f, size)?,
            Op::HLT => {
                if self.protected() && self.cpl() != 0 {
                    return Err(Fault::gp(0));
                }
                // A halt the host takes is the host's to wait out: the core
                // stands past the `HLT` and is not left halted, so resuming
                // runs the next instruction. That is what a KVM vCPU does on
                // `KVM_EXIT_HLT`, and `accel::kvm` reports it the same way —
                // `pc` the resume point, `len` zero.
                if self.exits(ExitReason::HALT) {
                    self.state.queue.flush();
                    self.exit = Some(Exit::new(ExitReason::HALT, self.state.regs.rip, 0));
                    return Ok(());
                }
                self.state.halted = true;
            }
            Op::ESC => self.escape(f)?,
            Op::SALC => {
                let value = if self.flag(flags::CF) { 0xff } else { 0x00 };
                self.state.regs.set_byte(0, value);
            }
            Op::XLAT => {
                let sr = f.segment(seg::DS);
                let al = u64::from(self.state.regs.byte(0));
                let base = match f.addrsize {
                    2 => u64::from(self.state.regs.word(3).wrapping_add(al as u16)),
                    4 => u64::from(self.state.regs.dword(3).wrapping_add(al as u32)),
                    _ => self.state.regs.rbx.wrapping_add(al),
                };
                let value = self.read_mem(sr, base, 1)?;
                self.state.regs.set_byte(0, value as u8);
            }
            Op::IN => {
                let port = self.port(f, insn.src);
                let width = if insn.dst == Arg::Al {
                    1
                } else {
                    Self::io_width(f.opsize)
                };
                self.io_access(port, width)?;
                let value = self.io_read_sized(port, width);
                self.state.regs.write(0, width, false, u64::from(value));
            }
            Op::OUT => {
                let port = self.port(f, insn.dst);
                let width = if insn.src == Arg::Al {
                    1
                } else {
                    Self::io_width(f.opsize)
                };
                self.io_access(port, width)?;
                let value = self.state.regs.read(0, width, false) as u32;
                self.io_write_sized(port, width, value);
            }
            Op::CALLF => {
                let (offset, selector) = self.far_target(f)?;
                self.far_transfer(selector, offset, true, f.opsize)?;
            }
            Op::JMPF => {
                let (offset, selector) = self.far_target(f)?;
                self.far_transfer(selector, offset, false, f.opsize)?;
            }
            Op::RETF => {
                let extra = if matches!(insn.dst, Arg::Iw | Arg::Iv | Arg::Iz) {
                    f.imm & 0xffff
                } else {
                    0
                };
                self.return_far(f.opsize, extra)?;
            }
            Op::IRET => self.iret(f.opsize)?,
            Op::INT
                if self.exits(ExitReason::SYSCALL)
                    && self.host.is_some_and(|h| h.vectors.contains(f.imm as u8)) =>
            {
                // A vector the host selected bypasses the guest's table
                // entirely — the gate's privilege check and virtual-8086
                // mode's `IOPL` check below included, because both decide
                // whether the *guest's* handler may be reached.
                self.syscall_exit(f);
            }
            Op::INT => {
                // `INT n` is one of the six instructions virtual-8086 mode
                // makes `IOPL`-sensitive (*Intel SDM* Vol 3A §20.2.7). Below
                // `IOPL` 3 it is `#GP(0)`, which the monitor uses to see and
                // emulate the call; at 3 it goes through the protected-mode
                // interrupt table like any other, not through the task's own
                // vector table. `INT3` and `INTO` below are traps and are not
                // on that list.
                if self.v86() && self.state.regs.iopl() != 3 {
                    return Err(Fault::gp(0));
                }
                let vector = f.imm as u8;
                self.software_interrupt(vector, Origin::Software)?;
            }
            Op::INT3 | Op::ICEBP if self.exits(ExitReason::BREAKPOINT) => {
                self.breakpoint_exit(f);
            }
            Op::INT3 => self.software_interrupt(VEC_BREAKPOINT, Origin::Exception)?,
            Op::ICEBP => {
                // The undocumented one-byte `INT 1`. It is a *trap*, not a
                // software interrupt: the IDT descriptor privilege check that
                // `INT n` makes does not apply.
                self.take_interrupt(VEC_DEBUG, None, Origin::Exception)?;
            }
            Op::INTO => {
                // A taken `INTO` is `INT 4` as far as the host's vector set is
                // concerned; an untaken one does nothing either way.
                if self.flag(flags::OF)
                    && self.exits(ExitReason::SYSCALL)
                    && self.host.is_some_and(|h| h.vectors.contains(VEC_OVERFLOW))
                {
                    self.syscall_exit(f);
                } else if self.flag(flags::OF) {
                    self.software_interrupt(VEC_OVERFLOW, Origin::Exception)?;
                }
            }
            Op::BOUND => self.bound(f)?,
            Op::LOOP | Op::LOOPE | Op::LOOPNE => {
                let count = self.counter(f).wrapping_sub(1);
                self.set_counter(f, count);
                let zf = self.flag(flags::ZF);
                let take = count != 0
                    && match insn.op {
                        Op::LOOPE => zf,
                        Op::LOOPNE => !zf,
                        _ => true,
                    };
                if take {
                    let target = self.relative_target(f);
                    self.jump_near(target, f.opsize)?;
                }
            }
            Op::JCXZ => {
                if self.counter(f) == 0 {
                    let target = self.relative_target(f);
                    self.jump_near(target, f.opsize)?;
                }
            }
            Op::BT | Op::BTS | Op::BTR | Op::BTC => self.bit_test(f, size)?,
            Op::BSF | Op::BSR => self.bit_scan(f, size, insn.op == Op::BSR)?,
            Op::CPUID => self.cpuid()?,
            Op::CLTS => {
                if self.protected() && self.cpl() != 0 {
                    return Err(Fault::gp(0));
                }
                self.state.sys.cr0 &= !cr0::TS;
            }
            Op::INVD | Op::WBINVD => {
                if self.protected() && self.cpl() != 0 {
                    return Err(Fault::gp(0));
                }
                // Nothing here caches anything the guest can observe, so
                // invalidating is a no-op — but the privilege check is not.
            }
            Op::INVLPG => {
                // `0F 01 F8` — group 7 extension 7 with a *register* mode
                // field — is `SWAPGS`, not an `INVLPG` of a register. The two
                // share an encoding because long mode had one slot left, and
                // the mode field is the only thing that tells them apart.
                if f.rm_is_register() {
                    if self.sixty_four() && f.modrm.is_some_and(|m| m.rm == 0) {
                        self.swapgs()?;
                        return Ok(());
                    }
                    return Err(Fault::bare(VEC_UD));
                }
                if self.protected() && self.cpl() != 0 {
                    return Err(Fault::gp(0));
                }
                let (_, offset) = self.ea();
                let base = self.state.sys.seg(f.mem_segment()).base;
                // The page the operand's *linear* address is on, formed the
                // way an access through the same operand would form it.
                let linear = if self.sixty_four() {
                    base.wrapping_add(offset)
                } else {
                    prot::linear32(base, offset)
                };
                self.state.tlb.invalidate(linear);
            }
            Op::LGDT | Op::LIDT => self.load_table_register(f)?,
            Op::SGDT | Op::SIDT => self.store_table_register(f)?,
            Op::LLDT | Op::LTR => self.load_system_selector(f)?,
            Op::SLDT | Op::STR => {
                let selector = if insn.op == Op::SLDT {
                    self.state.sys.ldtr.selector
                } else {
                    self.state.sys.task.selector
                };
                self.require_protected()?;
                // Sixteen bits to memory whatever the operand size, and the
                // whole register — zero-extended — to a register: the same
                // split `MOV r/m, Sreg` has. *Intel SDM* volume 2, `STR`:
                // "When the destination operand is a 32-bit register, the
                // 16-bit segment selector is copied into the lower 16 bits of
                // the register and the upper 16 bits of the register are
                // cleared. When the destination operand is a memory location,
                // the segment selector is written to memory as a 16-bit
                // quantity, regardless of operand size." `SLDT` says the same
                // of every part from the P6 on and of compatibility mode, and
                // calls the upper half undefined on the 386 and the 486 —
                // where clearing it is as good an answer as any.
                if f.rm_is_register() {
                    self.write_arg(f, insn.dst, f.opsize, u64::from(selector))?;
                } else {
                    self.write_arg(f, insn.dst, 2, u64::from(selector))?;
                }
            }
            Op::SMSW => {
                // A register destination gets all thirty-two bits on a 386,
                // and memory gets sixteen — the 286 compatibility that makes
                // this instruction's width rule unlike everything else's.
                let value = u64::from(self.state.sys.cr0);
                if f.rm_is_register() {
                    self.write_arg(f, insn.dst, f.opsize, value)?;
                } else {
                    self.write_arg(f, insn.dst, 2, value & 0xffff)?;
                }
            }
            Op::LMSW => self.lmsw(f)?,
            Op::LAR | Op::LSL => self.lar_lsl(f)?,
            Op::VERR | Op::VERW => self.verify(f)?,
            Op::ARPL => self.arpl(f)?,
            op if op.is_string() => self.string(f, size)?,
            // Every operation the table can produce is handled above; this arm
            // exists because `Op` is `#[non_exhaustive]` to the compiler.
            _ => {}
        }
        Ok(())
    }

    /// `MOV`, which needs three special cases the generic path cannot express.
    fn mov(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        let size = plan.size;
        let insn = f.insn;
        // `MOV Sreg,r/m` on a 386 cannot name `CS`: the only way to change the
        // code segment is a control transfer. An 8086 allows it, and the
        // corpus exercises it. Segment numbers 6 and 7 name no register at
        // all, and a 386 rejects them rather than aliasing down as an 8086's
        // two-bit decode does — in **both** directions, so this comes before
        // the store below returns. The SDM only calls the encodings reserved
        // (volume 2, table B-8: "110 Reserved ... 111 Reserved ... Do not use
        // reserved encodings."); that the store is `#UD` like the load was
        // measured on an x86 host, `8C F0` and `8C F8` in register and memory
        // forms.
        if !self.legacy() && (insn.dst == Arg::Sw || insn.src == Arg::Sw) {
            let index = f.modrm.map_or(0, |m| m.reg);
            if index > seg::GS || (index == seg::CS && insn.dst == Arg::Sw) {
                return Err(Fault::bare(VEC_UD));
            }
        }
        // `MOV r/m,Sreg` stores sixteen bits to memory but zero-extends to a
        // whole register, which is why the operand size and the transfer size
        // disagree here and nowhere else.
        if insn.src == Arg::Sw {
            let value = self.read_arg(f, Arg::Sw, 2)?;
            if f.rm_is_register() {
                self.write_arg(f, insn.dst, f.opsize, value)?;
            } else {
                self.write_arg(f, insn.dst, 2, value)?;
            }
            return Ok(());
        }
        let value = self.read_operand(f, plan.src, size)?;
        self.write_operand(f, plan.dst, size, value)
    }

    /// The I/O port an `IN` or `OUT` names.
    fn port(&self, f: &Fields, arg: Arg) -> u16 {
        match arg {
            Arg::Dx => self.state.regs.word(2),
            _ => u16::from(f.imm as u8),
        }
    }

    /// The `offset:selector` pair a far transfer names.
    fn far_target(&mut self, f: &Fields) -> Ex<(u64, u16)> {
        if f.insn.dst == Arg::Ap {
            return Ok((f.imm_sized(), f.imm_seg()));
        }
        let (sr, off) = self.ea();
        let size = f.opsize;
        // One operand, an `m16:16`, `m16:32` or `m16:64`, in two transfers.
        self.grouped(|this| {
            let offset = this.read_mem(sr, off, size)?;
            let selector = this.read_mem(sr, off.wrapping_add(u64::from(size)), 2)?;
            Ok((offset, selector as u16))
        })
    }

    /// The target of a relative jump: the address of the *next* instruction
    /// plus the displacement, wrapped at the operand size.
    fn relative_target(&self, f: &Fields) -> u64 {
        let next = self.state.regs.rip;
        // The displacement has already been sign-extended to the operand
        // size by the decoder, so this is one addition however wide the
        // pointer is — and it wraps in the pointer's own width.
        let target = next.wrapping_add(f.imm);
        target & Self::mask(f.opsize)
    }

    /// The count register a `LOOP`, `JCXZ` or repeat prefix uses, at the
    /// address size.
    fn counter(&self, f: &Fields) -> u64 {
        match f.addrsize {
            2 => u64::from(self.state.regs.word(1)),
            4 => u64::from(self.state.regs.dword(1)),
            _ => self.state.regs.rcx,
        }
    }

    fn set_counter(&mut self, f: &Fields, value: u64) {
        match f.addrsize {
            2 => self.state.regs.set_word(1, value as u16),
            4 => self.state.regs.set_dword(1, value as u32),
            _ => self.state.regs.set_qword(1, value),
        }
    }

    /// Evaluate one of the sixteen condition codes.
    fn condition(&self, cc: u8) -> bool {
        let cf = self.flag(flags::CF);
        let zf = self.flag(flags::ZF);
        let sf = self.flag(flags::SF);
        let of = self.flag(flags::OF);
        let pf = self.flag(flags::PF);
        match cc & 15 {
            0 => of,
            1 => !of,
            2 => cf,
            3 => !cf,
            4 => zf,
            5 => !zf,
            6 => cf || zf,
            7 => !cf && !zf,
            8 => sf,
            9 => !sf,
            10 => pf,
            11 => !pf,
            12 => sf != of,
            13 => sf == of,
            14 => zf || (sf != of),
            _ => !zf && (sf == of),
        }
    }

    fn arith(&mut self, f: &Fields, plan: &Plan) -> Ex<()> {
        let size = plan.size;
        let insn = f.insn;
        let carry = self.flag(flags::CF);
        let a = self.read_operand(f, plan.dst, size)?;
        let b = self.read_operand(f, plan.src, size)?;
        let r = match insn.op {
            Op::ADD => self.add(a, b, false, size),
            Op::ADC => self.add(a, b, carry, size),
            Op::SUB | Op::CMP => self.sub(a, b, false, size),
            Op::SBB => self.sub(a, b, carry, size),
            Op::AND => {
                let r = a & b;
                self.logic_flags(r, size);
                r
            }
            Op::OR => {
                let r = a | b;
                self.logic_flags(r, size);
                r
            }
            _ => {
                let r = a ^ b;
                self.logic_flags(r, size);
                r
            }
        };
        if insn.op != Op::CMP {
            self.write_operand(f, plan.dst, size, r)?;
        }
        Ok(())
    }

    /// `PUSH`, whose operand is read *after* the pointer moves on an 8086.
    ///
    /// That order is the whole of the `PUSH SP` difference: an 8086 stores the
    /// decremented value, a 286 and later store the value before the
    /// decrement. Modelling it as an ordering rather than as a special case
    /// for one register keeps it honest — it is the microcode's order, and it
    /// would show up on any other register whose value the push itself
    /// changed.
    fn push_op(&mut self, f: &Fields, operand: Operand) -> Ex<()> {
        let size = f.opsize;
        if self.legacy() {
            let sp = self.sp().wrapping_sub(u64::from(size)) & 0xffff;
            self.set_sp(sp);
            let value = self.read_operand(f, operand, size)?;
            return self.write_mem(seg::SS, sp, size, value);
        }
        let value = self.read_operand(f, operand, size)?;
        self.push(value, size)
    }

    /// `PUSHA`/`PUSHAD`: the eight general registers, with the *original*
    /// stack pointer stored in the middle of them.
    fn pusha(&mut self, f: &Fields) -> Ex<()> {
        let size = f.opsize;
        let original_sp = self.sp();
        // All eight or none: a fault on a later register must not leave the
        // earlier ones on the stack.
        self.require_pushes(8 * u64::from(size))?;
        for index in 0..8u8 {
            let value = if index == 4 {
                original_sp
            } else {
                self.state.regs.read(index, size, false)
            };
            self.push(value, size)?;
        }
        Ok(())
    }

    /// `POPA`/`POPAD`: the same eight in reverse, with the saved stack pointer
    /// **discarded** rather than loaded — otherwise the pops that follow it
    /// would read from the wrong place.
    fn popa(&mut self, f: &Fields) -> Ex<()> {
        let size = f.opsize;
        for index in (0..8u8).rev() {
            let value = self.pop(size)?;
            if index != 4 {
                self.state.regs.write(index, size, false, value);
            }
        }
        Ok(())
    }

    /// A display load that can see bytes from preceding pushes cannot
    /// be performed early. Check its permissions before the next push,
    /// then read the actual value once those earlier pushes are visible.
    fn probe_frame_read(&mut self, offset: u64, size: u8) -> Ex<()> {
        let lin = self.seg_linear(seg::SS, offset, u64::from(size), false)?;
        let user = self.cpl() == 3;
        let mut at = lin;
        for page in 0..2 {
            let phys = if self.state.sys.paging() {
                self.translate(at, false, user)?
            } else {
                at
            };
            if self.exits(ExitReason::FAULT)
                && let Err(error) = self.mem.read(self.masked(phys), Width::U8, MemAttrs::DEBUG)
            {
                self.state.faults = self.state.faults.wrapping_add(1);
                self.state.last_fault = self.masked(phys);
                return Err(self.bus_fault(at, paging::Access::data(false, user), error));
            }
            if page != 0 || !Self::crosses_page(lin, size) {
                break;
            }
            at = self.linear_byte(lin & !0xfff, 0x1000);
        }
        Ok(())
    }

    /// `ENTER`: make a stack frame and copy the enclosing frames' pointers
    /// into it, which is what a language with nested procedures needs.
    fn enter(&mut self, f: &Fields) -> Ex<()> {
        let size = f.opsize;
        let frame = f.imm & 0xffff;
        let level = (f.imm2 & 0x1f) as u8;
        let bp = self.state.regs.read(5, size, false);
        // Everything the instruction can fault on is asked first, so that
        // one that faults has pushed nothing: the pushes — the frame
        // pointer, a pointer for each enclosing level, and the new frame's
        // own — the loads of the enclosing frames' pointers, and then the
        // stack pointer it ends with, of which the instruction page says
        // `#PF` "if a write using the final value of the stack pointer
        // (within the current stack segment) would cause a page fault" and
        // `#SS(0)` "if the new value of the SP or ESP register is outside
        // the stack segment limit" (*Intel SDM* volume 2, `ENTER`).
        //
        // That last write is real at every nesting level, zero included,
        // and is as wide as the operand: on an AMD Zen 5 part `enter
        // 0x8000, 0` faults with the page-fault error code of a write when
        // any of the eight bytes at the new `RSP` is unmapped or read-only,
        // and runs when the page below them is. (That part has made its
        // pushes by then, which this core does not copy: see
        // `docs/cpu/x86.md` on stores that tear.)
        //
        // They are asked in the order the instruction would reach them, so
        // that the fault is the one a processor reports: the frame pointer's
        // push, then for each enclosing level its load and its push, then
        // the new frame pointer's push, then the final stack pointer. A
        // display read through a non-canonical `RBP` is `#SS` there even
        // when the frame of locals would also have run off the stack.
        let pushes = u64::from(size) * (1 + u64::from(level));
        // The enclosing frames' pointers are loaded before the first push
        // for the same reason, where no push could have changed what they
        // load: the display they come from is above the stack pointer in
        // any program that has one. Where the two runs do overlap they are
        // loaded as the pseudocode orders them, each after the pushes
        // before it.
        let stack = self.stack_addr_size();
        let copies = u64::from(level.saturating_sub(1));
        let from = self.state.regs.read(5, stack, false);
        let span = copies * u64::from(size);
        let (sp, low) = (self.sp(), self.sp().wrapping_sub(pushes));
        // Neither run wrapping, and the display wholly above the pushes or
        // wholly below them.
        let apart =
            !self.legacy() && from >= span && sp >= pushes && (from - span >= sp || from <= low);
        let mut loaded = [0u64; 31];
        if !self.legacy() {
            let bytes = u64::from(size);
            let mask = Self::mask(stack);
            // Probe each push separately, top down. Testing a single
            // contiguous range low end first reports the wrong CR2 if
            // more than one push would fault.
            self.require_writable(seg::SS, sp.wrapping_sub(bytes) & mask, bytes)?;
            for i in 1..=u64::from(level) {
                if i <= copies {
                    let at = from.wrapping_sub(i * bytes) & mask;
                    if apart {
                        loaded[(i - 1) as usize] = self.read_mem(seg::SS, at, size)?;
                    } else {
                        self.probe_frame_read(at, size)?;
                    }
                }
                let at = sp.wrapping_sub((i + 1) * bytes) & mask;
                self.require_writable(seg::SS, at, bytes)?;
            }
        }
        if frame != 0 && !self.legacy() {
            let width = self.stack_addr_size();
            let end = self.sp().wrapping_sub(pushes).wrapping_sub(frame) & Self::mask(width);
            self.require_writable(seg::SS, end, u64::from(size))?;
        }
        self.push(bp, size)?;
        let frame_ptr = self.sp();
        // The walk down the enclosing frames steps by the *operand* size and
        // addresses through the frame pointer at the *stack's* width — `BP`
        // on a 16-bit stack, `EBP` on a 32-bit one — whichever operand size
        // the instruction has (*Intel SDM* volume 2, `ENTER`, "Operation":
        // "IF StackSize = 32 EBP := EBP - 4; Push([EBP]); ELSE (* StackSize =
        // 16 *) BP := BP - 4; Push([BP]);").
        for i in 1..level {
            // Each nesting level copies the pointer to the frame one level out,
            // building the display the callee walks.
            let bp = self.state.regs.read(5, stack, false);
            let bp = bp.wrapping_sub(u64::from(size)) & Self::mask(stack);
            self.state.regs.write(5, stack, false, bp);
            let value = if apart {
                loaded[usize::from(i - 1)]
            } else {
                self.read_mem(seg::SS, bp, size)?
            };
            self.push(value, size)?;
        }
        if level > 0 {
            self.push(frame_ptr, size)?;
        }
        self.state.regs.write(5, size, false, frame_ptr);
        // The locals go below the display, not below the frame pointer: the
        // same section ends "EBP := FrameTemp; ESP := ESP − AllocSize", and
        // `ESP` there has been moved by every push above. Subtracting from
        // the frame pointer instead laid the locals over the display a
        // nesting level above zero had just built.
        let sp = self.sp().wrapping_sub(frame);
        self.set_sp(sp);
        Ok(())
    }

    /// `POPF`, which cannot raise its own privilege.
    ///
    /// At a privilege level above `IOPL` the interrupt flag is *not* changed,
    /// and above zero the `IOPL` field is not changed either. Silently
    /// ignoring the write rather than faulting is what the architecture says,
    /// and it is what makes a `pushf`/`popf` pair harmless in user code.
    fn popf(&mut self, f: &Fields) -> Ex<()> {
        let value = self.pop(f.opsize)? as u32;
        let old = self.state.regs.eflags;
        if self.legacy() {
            self.set_flags(value);
            return Ok(());
        }
        let cpl = self.cpl();
        let iopl = self.state.regs.iopl();
        // `POPF` is `IOPL`-sensitive in a virtual-8086 task rather than
        // silently dropping `IF`, for the reason `PUSHF` is (*Intel SDM*
        // Vol 3A §20.2.7).
        if self.v86() && iopl != 3 {
            return Err(Fault::gp(0));
        }
        let mut keep = flags::POPF_FORBIDDEN;
        if self.protected() && cpl > iopl {
            keep |= flags::IF;
        }
        if self.protected() && cpl > 0 {
            keep |= flags::IOPL;
        }
        // A 16-bit `POPF` reaches only the low half; the top stays.
        if f.opsize == 2 {
            keep |= 0xffff_0000;
        }
        self.set_flags((value & !keep) | (old & keep));
        Ok(())
    }

    /// The coprocessor escapes, `D8`-`DF`.
    ///
    /// No floating-point unit is modelled. On an 8088 the escape is a bus
    /// operation for the coprocessor's benefit and nothing else, and the
    /// corpus checks that the operand read happens. On a 386 or 486 the right
    /// answer depends on `CR0`: with `EM` set — which is how an operating
    /// system asks for software emulation — or with `TS` set after a task
    /// switch, the instruction raises `#NM` so software can take over.
    fn escape(&mut self, f: &Fields) -> Ex<()> {
        if self.legacy() {
            if matches!(f.modrm, Some(m) if !m.is_register()) {
                let (sr, off) = self.ea();
                let _ = self.read_mem(sr, off, 2)?;
            }
            return Ok(());
        }
        let cr = self.state.sys.cr0;
        if cr & (cr0::EM | cr0::TS) != 0 {
            return Err(Fault::bare(VEC_NM));
        }
        // No 387 is present, so nothing answers. Reading the operand keeps the
        // bus trace honest about what an escape does.
        if matches!(f.modrm, Some(m) if !m.is_register()) {
            let (sr, off) = self.ea();
            let _ = self.read_mem(sr, off, 2)?;
        }
        Ok(())
    }

    /// `BOUND`: check a signed index against a pair of bounds in memory.
    fn bound(&mut self, f: &Fields) -> Ex<()> {
        let size = f.opsize;
        let (sr, off) = self.ea();
        let lower = self.read_mem(sr, off, size)?;
        let upper = self.read_mem(sr, off.wrapping_add(u64::from(size)), size)?;
        let index = self.read_arg(f, f.insn.dst, size)?;
        let lower = Self::sign_extend(lower, size) as i64;
        let upper = Self::sign_extend(upper, size) as i64;
        let index = Self::sign_extend(index, size) as i64;
        if index < lower || index > upper {
            return Err(Fault::bare(VEC_BOUND));
        }
        Ok(())
    }

    /// Sign-extend the low `size` bytes of a value to sixty-four bits.
    pub(super) const fn sign_extend(value: u64, size: u8) -> u64 {
        match size {
            1 => ((value as u8) as i8) as i64 as u64,
            2 => ((value as u16) as i16) as i64 as u64,
            4 => ((value as u32) as i32) as i64 as u64,
            _ => value,
        }
    }

    // -----------------------------------------------------------------
    // Bit instructions
    // -----------------------------------------------------------------

    /// `BT`, `BTS`, `BTR` and `BTC`.
    ///
    /// With a register bit number and a memory operand the bit index is
    /// **signed and unbounded**: `bt [eax], ebx` with `EBX` of 40 addresses a
    /// byte past the operand, and with `EBX` of -1 addresses the byte before
    /// it. That is the architecture, and it is why the address is recomputed
    /// here rather than reusing the effective address as-is.
    ///
    /// The byte offset is a term of the effective address like any other,
    /// so the sum wraps at the **address size** — *Intel SDM* volume 1
    /// §3.3.7: "Address calculations are first truncated to the effective
    /// address size of the current mode ..., as overridden by any
    /// address-size prefix.", and §3.6: "When the 16-bit address-size
    /// attribute is in force, segment offsets and displacements are 16
    /// bits." Bit -1 of `[bx]` with `BX` zero is in the word at offset
    /// `0xfffe`, not sixty-four bits below the segment.
    fn bit_test(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        let bits = u64::from(size) * 8;
        let raw = self.read_arg(f, insn.src, if insn.src == Arg::Ib { 1 } else { size })?;
        // An *immediate* bit number is always taken modulo the operand size,
        // and so is a register bit number applied to a register operand: in
        // neither case is there anywhere for a byte offset to point. Only a
        // register bit number with a memory operand gets the unbounded form.
        let bounded = f.rm_is_register() || insn.src == Arg::Ib;
        let (index, offset_bytes) = if bounded {
            (raw % bits, 0i64)
        } else {
            let signed = Self::sign_extend(raw, size) as i64;
            let word = signed.div_euclid(bits as i64);
            let bit = signed.rem_euclid(bits as i64) as u64;
            (bit, word * i64::from(size))
        };

        let value = if bounded {
            self.read_arg(f, insn.dst, size)?
        } else {
            let (sr, off) = self.ea();
            let off = off.wrapping_add(offset_bytes as u64) & Self::mask(f.addrsize);
            self.read_mem(sr, off, size)?
        };
        let bit = (value >> index) & 1;
        self.set_flag(flags::CF, bit != 0);
        let updated = match insn.op {
            Op::BTS => value | (1 << index),
            Op::BTR => value & !(1 << index),
            Op::BTC => value ^ (1 << index),
            _ => return Ok(()),
        };
        if bounded {
            self.write_arg(f, insn.dst, size, updated)?;
        } else {
            let (sr, off) = self.ea();
            let off = off.wrapping_add(offset_bytes as u64) & Self::mask(f.addrsize);
            self.write_mem(sr, off, size, updated)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------
    // Shifts and rotates
    // -----------------------------------------------------------------

    fn shift(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        let raw = match insn.src {
            Arg::One => 1,
            Arg::Cl => u64::from(self.state.regs.byte(1)),
            _ => f.imm & 0xff,
        };
        // The 8086 uses the whole of `CL`: masking the count to five bits is
        // 80186-and-later behaviour, and the corpus masks `CL` to six bits
        // precisely to catch a core that made that mistake. A 64-bit
        // operand masks to **six** bits instead, which is the one place the
        // mask is not a constant (*Intel SDM* volume 2, `SAL/SAR/SHL/SHR`).
        let count = if self.legacy() {
            raw as u8
        } else if size == 8 {
            (raw & 0x3f) as u8
        } else {
            (raw & 0x1f) as u8
        };
        // The write-back happens even when the count is zero and nothing
        // changed; the flags, by contrast, really are left alone ("If the
        // count is 0, the flags are not affected", *Intel SDM* volume 2,
        // `SAL/SAR/SHL/SHR`, which says nothing of the destination). An 8088
        // still drives the operand back onto the bus, which a memory-mapped
        // device would see. A later part writes it too: a destination on a
        // read-only page faults, and a 32-bit destination register has its
        // upper half cleared as by any other doubleword write — `40 C1 E2
        // 20`, `shl edx, 32`, takes `RDX` from ffffffff9aa7dab9 to
        // 9aa7dab9. Observed on an AMD Zen 5 part, for all seven operations
        // and for an immediate count and one in `CL`.
        let a = self.read_arg(f, insn.dst, size)?;
        let r = self.shift_value(insn.op, a, count, size);
        self.write_arg(f, insn.dst, size, r)
    }

    /// One shift or rotate, at any operand size.
    ///
    /// Iterated one bit at a time rather than computed in closed form. It is
    /// slower and it is right: the overflow flag of a multi-bit rotate is the
    /// *last* iteration's, `RCL`/`RCR` rotate through a carry that changes
    /// under them, and a closed form has to special-case every one of those.
    fn shift_value(&mut self, op: Op, value: u64, count: u8, size: u8) -> u64 {
        if count == 0 {
            return value;
        }
        let mask = Self::mask(size);
        let msb = Self::msb(size);
        if op == Op::SETMO {
            // Undocumented, and the corpus says every flag is affected: the
            // result is all ones and the flags follow it as a logical result
            // would, carry and overflow cleared.
            self.logic_flags(mask, size);
            return mask;
        }
        let mut v = value & mask;
        let mut cf = self.flag(flags::CF);
        let mut of = self.flag(flags::OF);
        for _ in 0..count {
            match op {
                Op::ROL => {
                    cf = v & msb != 0;
                    v = ((v << 1) | u64::from(cf)) & mask;
                    of = (v & msb != 0) != cf;
                }
                Op::ROR => {
                    cf = v & 1 != 0;
                    v = ((v >> 1) | (u64::from(cf) * msb)) & mask;
                    of = (v & msb != 0) != (v & (msb >> 1) != 0);
                }
                Op::RCL => {
                    let carry_in = cf;
                    cf = v & msb != 0;
                    v = ((v << 1) | u64::from(carry_in)) & mask;
                    of = (v & msb != 0) != cf;
                }
                Op::RCR => {
                    let carry_in = cf;
                    of = (v & msb != 0) != carry_in;
                    cf = v & 1 != 0;
                    v = ((v >> 1) | (u64::from(carry_in) * msb)) & mask;
                }
                Op::SHL => {
                    cf = v & msb != 0;
                    v = (v << 1) & mask;
                    of = (v & msb != 0) != cf;
                }
                Op::SHR => {
                    of = v & msb != 0;
                    cf = v & 1 != 0;
                    v >>= 1;
                }
                _ => {
                    of = false;
                    cf = v & 1 != 0;
                    // `SAR` shifts the sign in, so the value is widened to
                    // the host word with its own sign before the shift.
                    let filled = v | if v & msb != 0 { !mask } else { 0 };
                    v = ((filled as i64) >> 1) as u64 & mask;
                }
            }
        }
        self.set_flag(flags::CF, cf);
        self.set_flag(flags::OF, of);
        if matches!(op, Op::SHL | Op::SHR | Op::SAR) {
            self.set_szp(v, size);
            // `AF` is documented as undefined for the shifts. On the 8088 a
            // left shift leaves bit 4 of the result there — the microcode is
            // an `ADD dst,dst`, so the auxiliary carry is the real one — and
            // the right shifts clear it.
            self.set_flag(flags::AF, op == Op::SHL && v & 0x10 != 0);
        }
        v
    }

    /// `SHLD` and `SHRD`: shift one operand, filling from another.
    ///
    /// A count of zero does nothing, including to the flags.
    ///
    /// # A count the operand cannot hold
    ///
    /// The count is masked to five bits (six under `REX.W`), so only a
    /// 16-bit operand can be given one above its own width, and "if the
    /// count is greater than the operand size, the result is undefined"
    /// (*Intel SDM* volume 2, `SHLD`). What is here for seventeen to
    /// thirty-one is what an AMD Zen 5 part does, over four hundred operand
    /// pairs at each count and with the flags going in both set and clear:
    ///
    /// * the bits that run out of the source are **the source again** — the
    ///   result is sixteen bits of `dst:src:src` shifted left, or of
    ///   `src:src:dst` shifted right;
    /// * `CF` is cleared, `AF` is set, and `SF`, `ZF` and `PF` describe the
    ///   result;
    /// * `OF` is cleared by `SHLD`, and by `SHRD` is whether the result's top
    ///   two bits differ.
    ///
    /// A count of exactly sixteen is defined, and is that same pattern: the
    /// destination becomes the source and `CF` is the last bit out of it.
    fn double_shift(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        let raw = match insn.aux {
            Arg::Cl => u64::from(self.state.regs.byte(1)),
            _ => f.imm & 0xff,
        };
        let count = if size == 8 {
            (raw & 0x3f) as u8
        } else {
            (raw & 0x1f) as u8
        };
        let dst = self.read_arg(f, insn.dst, size)?;
        if count == 0 {
            // No flag changes, and the destination is written back as it
            // was — which faults on a read-only page and clears the upper
            // half of a 32-bit register (`0F AD CC` with a zero `CL` takes
            // `RSP` from 6000090b0 to 90b0). "If the count operand is 0,
            // flags are not affected" is all *Intel SDM* volume 2, `SHRD`,
            // says of it; the write is as observed on an AMD Zen 5 part.
            return self.write_arg(f, insn.dst, size, dst);
        }
        let bits = u32::from(size) * 8;
        let src = self.read_arg(f, insn.src, size)?;
        let mask = Self::mask(size);
        let n = u32::from(count);
        if n >= bits {
            // Sixteen bits and a count of sixteen to thirty-one: forty-eight
            // bits of pattern, so nothing here can shift out of a `u64`.
            let (result, carry) = if insn.op == Op::SHLD {
                let pattern = (dst << 32) | (src << 16) | src;
                ((pattern >> (32 - n)) & mask, dst & 1 != 0)
            } else {
                let pattern = dst | (src << 16) | (src << 32);
                ((pattern >> n) & mask, dst & Self::msb(size) != 0)
            };
            if n == bits {
                self.set_flag(flags::CF, carry);
            } else {
                let top_two = (result >> (bits - 1)) ^ (result >> (bits - 2));
                self.set_flag(flags::CF, false);
                self.set_flag(flags::OF, insn.op == Op::SHRD && top_two & 1 != 0);
                self.set_flag(flags::AF, true);
            }
            self.set_szp(result, size);
            return self.write_arg(f, insn.dst, size, result);
        }
        let (result, carry) = if insn.op == Op::SHLD {
            let r = ((dst << n) | (src >> (bits - n))) & mask;
            (r, (dst >> (bits - n)) & 1 != 0)
        } else {
            let r = ((dst >> n) | (src << (bits - n))) & mask;
            (r, (dst >> (n - 1)) & 1 != 0)
        };
        self.set_flag(flags::CF, carry);
        // Overflow is defined only for a count of one, and is set when the
        // sign changed.
        if count == 1 {
            let msb = Self::msb(size);
            self.set_flag(flags::OF, (dst ^ result) & msb != 0);
        }
        self.set_szp(result, size);
        self.write_arg(f, insn.dst, size, result)
    }

    // -----------------------------------------------------------------
    // Multiply and divide
    // -----------------------------------------------------------------

    /// The flags a multiply leaves.
    ///
    /// Intel documents `SF`, `ZF`, `AF` and `PF` as undefined here. The
    /// hardware sets them from the **high half** of the product, which is what
    /// the microcode's last step operates on: `ZF` if that half is zero, `SF`
    /// from its top bit, `PF` from its low byte, and `AF` cleared. `CF` and
    /// `OF` are the documented ones, and the caller supplies them because
    /// `MUL` and `IMUL` disagree about what "the result does not fit" means.
    fn mul_flags(&mut self, high: u64, size: u8, overflow: bool) {
        self.set_flag(flags::ZF, high == 0);
        self.set_flag(flags::SF, high & Self::msb(size) != 0);
        self.set_flag(flags::PF, Self::parity(high as u8));
        self.set_flag(flags::AF, false);
        self.set_flag(flags::CF | flags::OF, overflow);
    }

    fn multiply(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        // The 386's two- and three-operand `IMUL` forms write one register and
        // leave the accumulator alone. They are a different instruction that
        // happens to share a mnemonic.
        if insn.dst == Arg::Gv {
            return self.imul_short(f, size);
        }
        let signed = insn.op == Op::IMUL;
        let src = self.read_arg(f, insn.dst, size)?;
        let acc = self.state.regs.read(0, size, false);
        let mask = Self::mask(size);
        let bits = u32::from(size) * 8;
        // A 64-bit multiply produces 128 bits, so the intermediate is a
        // `u128` at every width rather than a `u64` that would silently
        // lose the high half of the widest one.
        let product: u128 = if signed {
            let a = Self::sign_extend(acc, size) as i64 as i128;
            let b = Self::sign_extend(src, size) as i64 as i128;
            (a.wrapping_mul(b)) as u128
        } else {
            u128::from(acc & mask) * u128::from(src & mask)
        };
        let low = (product as u64) & mask;
        let high = ((product >> bits) as u64) & mask;
        if size == 1 {
            // A byte multiply's whole result is `AX`, not `AH:AL` as two
            // registers.
            self.state.regs.set_word(0, (low | (high << 8)) as u16);
        } else {
            self.state.regs.write(0, size, false, low);
            self.state.regs.write(2, size, false, high);
        }
        let overflow = if signed {
            let sign_fill = if low & Self::msb(size) != 0 { mask } else { 0 };
            high != sign_fill
        } else {
            high != 0
        };
        // The high half of a byte multiply is `AH`, so the sign is read out of
        // bit 7 rather than bit 15.
        self.mul_flags(high, size, overflow);
        Ok(())
    }

    /// The 80186's two-operand and three-operand `IMUL`.
    ///
    /// Only `CF` and `OF` are defined, and they say whether the full product
    /// fits in the destination.
    fn imul_short(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        let a = self.read_arg(f, insn.src, size)?;
        let b = if insn.aux == Arg::None {
            self.read_arg(f, insn.dst, size)?
        } else {
            let raw = self.read_arg(f, insn.aux, if insn.aux == Arg::Ibs { 1 } else { size })?;
            if insn.aux == Arg::Ibs {
                Self::sign_extend(raw, 1)
            } else {
                raw
            }
        };
        let a = Self::sign_extend(a, size) as i64 as i128;
        let b = Self::sign_extend(b, size) as i64 as i128;
        let product = a.wrapping_mul(b);
        let truncated = (product as u64) & Self::mask(size);
        let fits = i128::from(Self::sign_extend(truncated, size) as i64) == product;
        self.set_flag(flags::CF | flags::OF, !fits);
        // The other four are undefined; the 8088 sets them from the high half,
        // and this core keeps that rule for the 386 too rather than inventing
        // a second one.
        let high = ((product as u128) >> (u32::from(size) * 8)) as u64 & Self::mask(size);
        self.set_flag(flags::ZF, high == 0);
        self.set_flag(flags::SF, high & Self::msb(size) != 0);
        self.set_flag(flags::PF, Self::parity(high as u8));
        self.set_flag(flags::AF, false);
        self.write_arg(f, insn.dst, size, truncated)
    }

    fn divide(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let insn = f.insn;
        let signed = insn.op == Op::IDIV;
        // A `REP` prefix in front of `IDIV` inverts the sign of the quotient
        // on an 8088. It is not a documented feature and not useful, but it is
        // deterministic, the corpus exercises it deliberately, and software
        // that stumbles on it deserves to be emulated correctly. Later parts
        // decode the prefix and ignore it.
        let negate = signed && f.rep.is_some() && self.legacy();
        let bits = u32::from(size) * 8;

        let source = self.read_arg(f, insn.dst, size)?;
        // The dividend is twice the operand width, so at eight bytes it is
        // 128 bits and the whole calculation has to be — a `u64` here would
        // silently drop `RDX`.
        let dividend: u128 = if size == 1 {
            u128::from(self.state.regs.word(0))
        } else {
            let high = u128::from(self.state.regs.read(2, size, false));
            let low = u128::from(self.state.regs.read(0, size, false));
            (high << bits) | low
        };

        // The hardware divides magnitudes and applies the signs afterwards;
        // for an unsigned divide the magnitudes are the operands.
        let (magnitude, divisor_magnitude) = if signed {
            (
                Self::sign_extend_wide(dividend, bits * 2).unsigned_abs(),
                (Self::sign_extend(source, size) as i64 as i128).unsigned_abs(),
            )
        } else {
            (dividend, u128::from(source))
        };

        // Run the loop even when the result will not fit: the flags it leaves
        // are visible either way, because a divide error pushes them.
        let (quotient_magnitude, remainder_magnitude) =
            self.cord(magnitude, divisor_magnitude, bits);

        // Whether the result is representable is decided separately: the loop
        // produces exactly `bits` bits of quotient whatever the true one would
        // have been, so it cannot report an overflow itself.
        let mask = u128::from(Self::mask(size));
        let (quotient, remainder, fault) = if divisor_magnitude == 0 {
            (0, 0, true)
        } else if signed {
            let n = Self::sign_extend_wide(dividend, bits * 2);
            let d = Self::sign_extend(source, size) as i64 as i128;
            // `IDIV` of the most negative dividend by -1 has a quotient that
            // is not representable at all. That is a divide error on hardware
            // and it is a *panic* on the host, so it has to be caught here
            // rather than divided and then range-checked.
            match (n.checked_div(d), n.checked_rem(d)) {
                (Some(mut q), Some(r)) => {
                    if negate {
                        q = q.wrapping_neg();
                    }
                    let limit = 1i128 << (bits - 1);
                    (
                        (q as u128) & mask,
                        (r as u128) & mask,
                        !(-limit..limit).contains(&q),
                    )
                }
                _ => (0, 0, true),
            }
        } else {
            let q = dividend / divisor_magnitude;
            // The loop and the host's divide have to agree whenever the result
            // fits; if they ever do not, the loop is the bug.
            debug_assert!(q > mask || q == quotient_magnitude);
            (
                quotient_magnitude & mask,
                remainder_magnitude & mask,
                q > mask,
            )
        };
        if fault {
            return Err(Fault::bare(VEC_DIVIDE));
        }

        // Measured, and exact on every corpus vector that completes: the carry
        // comes out as the complement of the quotient's top bit.
        self.set_flag(flags::CF, quotient & (1 << (bits - 1)) == 0);

        if size == 1 {
            self.state
                .regs
                .set_word(0, ((quotient & 0xff) | ((remainder & 0xff) << 8)) as u16);
        } else {
            self.state.regs.write(0, size, false, quotient as u64);
            self.state.regs.write(2, size, false, remainder as u64);
        }
        Ok(())
    }

    /// Sign-extend the low `bits` of a 128-bit value.
    const fn sign_extend_wide(value: u128, bits: u32) -> i128 {
        let shift = 128 - bits;
        ((value as i128) << shift) >> shift
    }

    /// The restoring-division loop the 8086 runs in microcode, and the flag
    /// residue it leaves.
    ///
    /// Intel describes `DIV` as a sequence of shifts and conditional
    /// subtractions, and that is what this is: the running remainder is
    /// shifted up one bit at a time, the divisor is subtracted on trial, and
    /// the quotient bit is the complement of the borrow. Running the loop
    /// rather than calling the host's divide is what brings the officially
    /// undefined flag results near the hardware's — what an 8088 leaves behind
    /// is the last trial subtraction's flags. "Near", not "equal":
    /// `conformance::KNOWN_FAILURES` records what is still missing.
    fn cord(&mut self, dividend: u128, divisor: u128, bits: u32) -> (u128, u128) {
        let mask = if bits >= 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        let top = 1u128 << (bits - 1);
        let mut remainder = (dividend >> bits) & mask;
        let mut quotient = dividend & mask;
        for _ in 0..bits {
            let carried = (quotient >> (bits - 1)) & 1;
            quotient = (quotient << 1) & mask;
            let overflowed = remainder & top != 0;
            let shifted = ((remainder << 1) | carried) & mask;
            let difference = shifted.wrapping_sub(divisor) & mask;
            let borrow = shifted < divisor;
            self.set_flag(flags::CF, borrow);
            self.set_flag(flags::AF, (shifted ^ divisor ^ difference) & 0x10 != 0);
            self.set_flag(
                flags::OF,
                (shifted ^ divisor) & (shifted ^ difference) & top != 0,
            );
            self.set_flag(flags::SF, difference & top != 0);
            self.set_flag(flags::ZF, difference == 0);
            self.set_flag(flags::PF, Self::parity(difference as u8));
            if overflowed || !borrow {
                remainder = difference;
                quotient |= 1;
            } else {
                remainder = shifted;
            }
        }
        (quotient, remainder)
    }

    // -----------------------------------------------------------------
    // The decimal adjustments
    // -----------------------------------------------------------------

    fn aam(&mut self, f: &Fields) -> Ex<()> {
        let base = f.imm as u8;
        if base == 0 {
            // The microcode enters the divide, produces nothing, and faults.
            // What it leaves behind is the flag set of a zero result, on all
            // 47 corpus vectors that reach it.
            self.set_flag(flags::CF | flags::OF | flags::AF, false);
            self.set_szp(0, 1);
            return Err(Fault::bare(VEC_DIVIDE));
        }
        let al = self.state.regs.byte(0);
        let quotient = al / base;
        let remainder = al % base;
        self.state
            .regs
            .set_word(0, u16::from(remainder) | (u16::from(quotient) << 8));
        self.set_szp(u64::from(remainder), 1);
        self.set_flag(flags::CF | flags::OF | flags::AF, false);
        Ok(())
    }

    fn aad(&mut self, f: &Fields) -> Ex<()> {
        let base = f.imm as u8;
        let al = self.state.regs.byte(0);
        let ah = self.state.regs.byte(4);
        let product = ah.wrapping_mul(base);
        // The adjustment really is an addition, so it sets carry and the
        // auxiliary carry even though Intel calls them undefined.
        let r = self.add(u64::from(product), u64::from(al), false, 1);
        self.state.regs.set_word(0, r as u16);
        Ok(())
    }

    /// `DAA` and `DAS`, which differ only in the sign of the correction.
    ///
    /// Two things here are not what Intel's later pseudocode says, and both
    /// are measured on all 20 000 corpus vectors:
    ///
    /// - The two corrections are **one** arithmetic operation, not two. The
    ///   value added or subtracted is `0x00`, `0x06`, `0x60` or `0x66`, and
    ///   the officially undefined overflow flag is that single operation's.
    /// - On an **8086 or 8088** the high correction's threshold **moves with
    ///   the auxiliary carry**: `AL > 0x9f` when `AF` is set, `AL > 0x99`
    ///   when it is not. So `daa` on `AL = 0x9a` with `AF` set corrects only
    ///   the low digit, where the published algorithm would correct both.
    ///   Sixty-odd vectors per opcode turn on it.
    ///
    /// The later parts follow the published algorithm instead — *Intel SDM*
    /// volume 2, `DAA` and `DAS`, "Operation": the high correction is
    /// `old AL > 99H or old CF`, whatever `AF` says. Measured on an x86-64
    /// part (AMD Zen 5, in a 32-bit process) over every `AL`, `AF` and `CF`:
    /// `daa` on `0x9a` with `AF` set gives `0x00` with `CF` set, and the 162
    /// inputs where the two rules differ all go the SDM's way.
    /// [`Variant::bcd_threshold_follows_af`] is where the part decides.
    fn decimal_adjust(&mut self, subtract: bool) {
        let al = self.state.regs.byte(0);
        let auxiliary = self.flag(flags::AF);
        let low = (al & 0x0f) > 9 || auxiliary;
        let early = self.variant().bcd_threshold_follows_af();
        let threshold = if auxiliary && early { 0x9f } else { 0x99 };
        let high = self.flag(flags::CF) || al > threshold;
        let correction = u64::from(if low { 0x06u8 } else { 0x00 })
            + u64::from(if high { 0x60u8 } else { 0x00 });
        let adjusted = if subtract {
            self.sub(u64::from(al), correction, false, 1)
        } else {
            self.add(u64::from(al), correction, false, 1)
        };
        self.state.regs.set_byte(0, adjusted as u8);
        // The carry and the auxiliary carry are the *conditions*, not the
        // arithmetic's — a correction that happens not to carry still sets
        // them. On the later parts `DAS` keeps one piece of arithmetic in its
        // carry: the borrow out of the low correction, `AL - 6` below zero,
        // which the SDM's "CF ← old_CF or (Borrow from AL ← AL − 6)" leaves
        // standing when the high correction is not made, and which the
        // measured `das` on `AL = 0x00` with `AF` set reports (`0xfa`, `CF`
        // set).
        let borrow = subtract && !early && low && al < 6;
        self.set_flag(flags::CF, high || borrow);
        self.set_flag(flags::AF, low);
    }

    /// `AAA` and `AAS`, which likewise differ only in sign.
    ///
    /// Intel calls the sign, zero, parity and overflow results undefined here.
    /// They are not: they are the flags of the 8-bit `AL ± 6`, and that
    /// operation happens **whether or not the adjustment is needed** — with an
    /// operand of zero when it is not, which is why an unadjusted `AAA` leaves
    /// the sign, zero and parity of the original `AL`. Measured on all 20 000
    /// corpus vectors.
    fn ascii_adjust(&mut self, subtract: bool) {
        let al = self.state.regs.byte(0);
        let adjust = (al & 0x0f) > 9 || self.flag(flags::AF);
        let operand = u64::from(if adjust { 6u8 } else { 0 });
        let adjusted = if subtract {
            self.sub(u64::from(al), operand, false, 1)
        } else {
            self.add(u64::from(al), operand, false, 1)
        };
        // The 8086 and 8088 adjust AL and AH independently. Later parts
        // adjust AX by 0x106 (Intel SDM vol. 2, AAA and AAS). Include the
        // carry or borrow from the byte operation before replacing CF below.
        let step = 1 + u8::from(self.variant().is_32bit() && self.flag(flags::CF));
        let ah = self.state.regs.byte(4);
        let ah = match (adjust, subtract) {
            (true, false) => ah.wrapping_add(step),
            (true, true) => ah.wrapping_sub(step),
            (false, _) => ah,
        };
        // Only the low digit survives; the carry and auxiliary carry report
        // whether a digit was carried out of it.
        self.state
            .regs
            .set_word(0, (u16::from(ah) << 8) | u16::from(adjusted as u8 & 0x0f));
        self.set_flag(flags::CF | flags::AF, adjust);
    }

    // -----------------------------------------------------------------
    // String operations
    // -----------------------------------------------------------------

    fn string(&mut self, f: &Fields, size: u8) -> Ex<()> {
        let op = f.insn.op;
        let delta = if self.flag(flags::DF) {
            u64::from(size).wrapping_neg()
        } else {
            u64::from(size)
        };
        // The source of a string move is overridable; its destination is
        // always `ES:DI`, and no prefix can change that.
        let src_seg = f.segment(seg::DS);
        let acc = self.state.regs.read(0, size, false);
        match op {
            Op::MOVSB | Op::MOVSW => self.repeat_string(f, |cpu| {
                let value = cpu.read_mem(src_seg, cpu.si(f), size)?;
                cpu.write_mem(seg::ES, cpu.di(f), size, value)?;
                cpu.advance(f, delta, true, true);
                Ok(())
            }),
            Op::CMPSB | Op::CMPSW => self.compare_string(f, size, |cpu| {
                let a = cpu.read_mem(src_seg, cpu.si(f), size)?;
                let b = cpu.read_mem(seg::ES, cpu.di(f), size)?;
                cpu.advance(f, delta, true, true);
                Ok((a, b))
            }),
            Op::STOSB | Op::STOSW => self.repeat_string(f, |cpu| {
                cpu.write_mem(seg::ES, cpu.di(f), size, acc)?;
                cpu.advance(f, delta, false, true);
                Ok(())
            }),
            Op::LODSB | Op::LODSW => self.repeat_string(f, |cpu| {
                let value = cpu.read_mem(src_seg, cpu.si(f), size)?;
                cpu.state.regs.write(0, size, false, value);
                cpu.advance(f, delta, true, false);
                Ok(())
            }),
            Op::SCASB | Op::SCASW => self.compare_string(f, size, |cpu| {
                let b = cpu.read_mem(seg::ES, cpu.di(f), size)?;
                cpu.advance(f, delta, false, true);
                Ok((acc, b))
            }),
            Op::INSB | Op::INSW => self.repeat_string(f, |cpu| {
                let port = cpu.state.regs.word(2);
                let width = Self::io_width(size);
                cpu.io_access(port, width)?;
                let value = u64::from(cpu.io_read_sized(port, width));
                cpu.write_mem(seg::ES, cpu.di(f), size, value)?;
                cpu.advance(f, delta, false, true);
                Ok(())
            }),
            _ => self.repeat_string(f, |cpu| {
                let port = cpu.state.regs.word(2);
                let width = Self::io_width(size);
                cpu.io_access(port, width)?;
                let value = cpu.read_mem(src_seg, cpu.si(f), size)?;
                cpu.io_write_sized(port, width, value as u32);
                cpu.advance(f, delta, true, false);
                Ok(())
            }),
        }
    }

    // Only equality decides whether CMPS and SCAS keep going. Compute
    // the other flags once when the instruction completes or suspends.
    // A fault rolls flags back to the entry state in repeat_string.
    #[inline(always)]
    fn compare_string(
        &mut self,
        f: &Fields,
        size: u8,
        mut step: impl FnMut(&mut Self) -> Ex<(u64, u64)>,
    ) -> Ex<()> {
        let mut last = None;
        self.repeat_string(f, |cpu| {
            let (a, b) = step(cpu)?;
            cpu.set_flag(flags::ZF, (a ^ b) & Self::mask(size) == 0);
            last = Some((a, b));
            Ok(())
        })?;
        if let Some((a, b)) = last {
            self.sub(a, b, false, size);
        }
        Ok(())
    }

    // Decode the operation once, including the source segment and any
    // constant accumulator operand. Each element still goes through the
    // ordinary memory, I/O, observer and interrupt paths.
    #[inline(always)]
    fn repeat_string(&mut self, f: &Fields, mut step: impl FnMut(&mut Self) -> Ex<()>) -> Ex<()> {
        let Some(rep) = f.rep else {
            return step(self);
        };
        let op = f.insn.op;
        let clocks = op.clocks();
        let compare = op.repeat_tests_zf();
        // `REP` with a zero count does nothing at all — not even one
        // iteration.
        let mut done = 0u32;
        let mut count = self.counter(f);
        while count != 0 {
            if let Err(fault) = step(self) {
                // A fault part-way through a repeat restarts the instruction
                // with the iterations already done *kept*: the count and both
                // indexes say how far it got, and `EIP` is back on the prefix
                // (*Intel SDM* volume 2, `REP/REPE/REPZ/REPNE/REPNZ`: the
                // registers are updated to reflect the iterations completed,
                // so the instruction can be restarted). The restart point is
                // therefore now, not where the instruction began — and an
                // iteration faults before it moves an index, which is what
                // makes the live register file the completed-iterations one.
                //
                // The same REP specification restores the pre-instruction
                // flags for a fault in REPE/REPNE CMPS or SCAS. Other
                // string operations leave flags alone. An interrupt between
                // iterations below still sees the last comparison's result.
                self.entry = Regs {
                    rip: self.start_ip,
                    eflags: self.entry.eflags,
                    ..self.state.regs
                };
                return Err(fault);
            }
            count = count.wrapping_sub(1);
            self.set_counter(f, count);
            if compare {
                let zf = self.flag(flags::ZF);
                let stop = match rep {
                    Rep::While => !zf,
                    Rep::WhileNot => zf,
                };
                if stop {
                    break;
                }
            }
            if count == 0 {
                break;
            }
            self.charge(clocks);
            // A repeat is interruptible between iterations: the processor
            // backs the instruction pointer up to the prefix and re-enters.
            // Modelled as a clean restart; the 8086 erratum where it forgets
            // all but the last prefix on resume is not.
            done += 1;
            if self.lines.nmi_pending()
                || (self.flag(flags::IF) && self.lines.intr_pending())
                || done >= REP_SLICE
                // An access observer asked the core to stop: this boundary
                // is where a repeat can, with the rest of it still to run.
                || self.observe_stopping()
            {
                self.state.regs.rip = self.start_ip;
                self.state.queue.flush();
                self.rep_suspended = true;
                return Ok(());
            }
        }
        Ok(())
    }

    /// The source index, at the address size.
    fn si(&self, f: &Fields) -> u64 {
        match f.addrsize {
            2 => u64::from(self.state.regs.word(6)),
            4 => u64::from(self.state.regs.dword(6)),
            _ => self.state.regs.rsi,
        }
    }

    /// The destination index, at the address size.
    fn di(&self, f: &Fields) -> u64 {
        match f.addrsize {
            2 => u64::from(self.state.regs.word(7)),
            4 => u64::from(self.state.regs.dword(7)),
            _ => self.state.regs.rdi,
        }
    }

    fn advance(&mut self, f: &Fields, delta: u64, si: bool, di: bool) {
        // The pointers step in the *address* size's arithmetic: `SI` wraps
        // at 65536 in a 16-bit segment however wide the register is.
        for (want, index) in [(si, 6u8), (di, 7)] {
            if !want {
                continue;
            }
            match f.addrsize {
                2 => {
                    let v = self.state.regs.word(index).wrapping_add(delta as u16);
                    self.state.regs.set_word(index, v);
                }
                4 => {
                    let v = self.state.regs.dword(index).wrapping_add(delta as u32);
                    self.state.regs.set_dword(index, v);
                }
                _ => {
                    let v = self.state.regs.qword(index).wrapping_add(delta);
                    self.state.regs.set_qword(index, v);
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // Control transfer
    // -----------------------------------------------------------------

    /// A near jump within the current code segment.
    fn jump_near(&mut self, target: u64, opsize: u8) -> Ex<()> {
        let target = target & Self::mask(opsize);
        if self.sixty_four() {
            // No limit to check; the target has to be canonical instead.
            if !prot::canonical(target) {
                return Err(Fault::gp(0));
            }
        } else if !self.legacy() {
            let cs = self.state.sys.seg(seg::CS);
            if !cs.in_bounds(target, 1) {
                return Err(Fault::gp(0));
            }
        }
        self.state.regs.rip = target;
        self.state.queue.flush();
        Ok(())
    }

    fn call_near(&mut self, f: &Fields) -> Ex<()> {
        let target = match f.insn.dst {
            Arg::Jv | Arg::Jb => self.relative_target(f),
            _ => self.read_arg(f, f.insn.dst, f.opsize)?,
        };
        let ret = self.state.regs.rip;
        // The return address is pushed before the transfer, so a jump that
        // faults on the segment limit leaves the stack already moved — which
        // is what hardware does too.
        self.push(ret, f.opsize)?;
        self.jump_near(target, f.opsize)
    }

    /// Load a far pointer into a segment register and a general register.
    fn load_far_pointer(&mut self, f: &Fields) -> Ex<()> {
        let size = f.opsize;
        let (sr, off) = self.ea();
        let (offset, selector) = self.grouped(|this| {
            let offset = this.read_mem(sr, off, size)?;
            let selector = this.read_mem(sr, off.wrapping_add(u64::from(size)), 2)? as u16;
            Ok((offset, selector))
        })?;
        let target = match f.insn.op {
            Op::LES => seg::ES,
            Op::LDS => seg::DS,
            Op::LSS => seg::SS,
            Op::LFS => seg::FS,
            _ => seg::GS,
        };
        // The segment is loaded *first* so that a bad selector faults before
        // the general register is touched — a partly-completed `LDS` with a
        // valid offset and a stale segment is worse than either.
        self.load_segment(target, selector)?;
        self.write_arg(f, f.insn.dst, size, offset)
    }

    /// `INT n`, which is not the same as an exception: in protected mode the
    /// gate's privilege level is checked against the caller's.
    ///
    /// `INT3` and `INTO` take the same check (*Intel SDM* Vol 3A §6.12.1.1)
    /// but are counted as the `#BP` and `#OF` exceptions they raise, so
    /// `origin` says which of the two this is.
    fn software_interrupt(&mut self, vector: u8, origin: Origin) -> Ex<()> {
        if self.protected() {
            self.check_software_gate(vector)?;
        }
        self.take_interrupt(vector, None, origin)
    }

    /// `BSF` (`reverse` clear) and `BSR`: the index of the lowest or highest
    /// set bit of the source, and `ZF` for a source of zero.
    ///
    /// Its own function because `LZCNT` on a part without it is this, and
    /// `TZCNT` on one without BMI1 will be too.
    pub(super) fn bit_scan(&mut self, f: &Fields, size: u8, reverse: bool) -> Ex<()> {
        let src = self.read_arg(f, f.insn.src, size)?;
        self.set_flag(flags::ZF, src == 0);
        if src != 0 {
            let bits = u32::from(size) * 8;
            let index = if reverse {
                // The source has already been masked to the operand size, so
                // the highest set bit is counted from the operand's own width
                // rather than from 64.
                bits - 1 - (src.leading_zeros() - (64 - bits))
            } else {
                src.trailing_zeros()
            };
            self.write_arg(f, f.insn.dst, size, u64::from(index))?;
        }
        // A source of zero leaves the destination untouched. That is the
        // architecture, not an omission: the manual says the result is
        // undefined and the silicon writes nothing.
        Ok(())
    }

    // -----------------------------------------------------------------
    // The cache-line instructions, and the random-number generator
    // -----------------------------------------------------------------

    /// `CLFLUSH`, `CLFLUSHOPT` and `CLWB`.
    ///
    /// This core has no cache, so there is no line to flush or write back,
    /// and every one of them is the same thing: the **fault check** the
    /// instruction makes on its operand and nothing else. The SDM has
    /// `CLFLUSH` take the faults a byte *load* of the operand would — a
    /// segment limit, a not-present or non-canonical page — and the other two
    /// share its exception list (*Intel SDM* volume 2, `CLFLUSH`,
    /// `CLFLUSHOPT`, `CLWB`). So the operand is checked and translated as for
    /// a read, and no read is made: a flush of a device register must not pop
    /// its FIFO. An access the address space itself would refuse is not
    /// probed, for the same reason.
    ///
    /// Their orderings differ — `CLFLUSHOPT` and `CLWB` are ordered only by
    /// fences — and are not observable on one interpreter thread.
    fn cache_line(&mut self, op: Op) -> Ex<()> {
        let features = self.cfg.features;
        let present = match op {
            Op::CLFLUSH => features.clflush,
            Op::CLFLUSHOPT => features.clflushopt,
            _ => features.clwb,
        };
        if !present || self.legacy() {
            return Err(Fault::bare(VEC_UD));
        }
        let (sr, offset) = self.ea();
        let lin = self.seg_linear(sr, offset, 1, false)?;
        if self.state.sys.paging() {
            let user = self.cpl() == 3;
            self.translate(lin, false, user)?;
        }
        Ok(())
    }

    /// `RDRAND` and `RDSEED`: the next number of this core's generator into
    /// a register at the operand size, with `CF` set to say it is valid and
    /// `OF`, `SF`, `ZF`, `AF` and `PF` cleared (*Intel SDM* volume 2,
    /// `RDRAND`, `RDSEED`).
    ///
    /// The generator is deterministic and its position is in the snapshot —
    /// see [`Features::rdrand`](super::Features::rdrand) for why — so it never
    /// runs dry and `CF` is always set. A 16- or 32-bit draw takes the low
    /// bits of a 64-bit one, so the stream advances one step per instruction
    /// whatever its width.
    fn random_number(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let present = if op == Op::RDRAND {
            self.cfg.features.rdrand
        } else {
            self.cfg.features.rdseed
        };
        if !present {
            return Err(Fault::bare(VEC_UD));
        }
        let value = self.state.random();
        self.write_arg(f, f.insn.dst, f.opsize, value & Self::mask(f.opsize))?;
        self.set_flag(
            flags::OF | flags::SF | flags::ZF | flags::AF | flags::PF,
            false,
        );
        self.set_flag(flags::CF, true);
        Ok(())
    }

    /// `RDPID`: `IA32_TSC_AUX` into a register at the width the decoder
    /// settled — the mode's (*Intel SDM* volume 2, `RDPID`). The register's
    /// upper half is reserved and always zero, so the sixty-four-bit form
    /// zero-extends. `#UD` without [`Features::rdpid`](super::Features::rdpid)
    /// and nowhere else: unlike `RDTSC` and `RDTSCP` it is not subject to
    /// `CR4.TSD`, whose subject is the counter.
    fn rdpid(&mut self, f: &Fields) -> Ex<()> {
        if !self.cfg.features.rdpid {
            return Err(Fault::bare(VEC_UD));
        }
        let aux = self.state.sys.tsc_aux & Self::mask(f.opsize);
        self.write_arg(f, f.insn.dst, f.opsize, aux)
    }

    // -----------------------------------------------------------------
    // CPUID
    // -----------------------------------------------------------------

    /// `CPUID`, on the parts that have it.
    ///
    /// **Every bit reported here is a bit this core implements**, and the
    /// converse matters more: reporting a feature that is not implemented is
    /// how an emulator gets a guest to execute an instruction that then raises
    /// `#UD` in the middle of a kernel, with no clue as to why. So the leaves
    /// are assembled from [`Features`](super::Features) rather than written
    /// out as a plausible-looking constant, and the two cannot drift.
    ///
    /// Conspicuously absent, and absent on purpose: **`TSC`'s companion
    /// `RDTSC`** is claimed because the counter exists, but no
    /// performance-monitoring leaf is; and every leaf above 1, which is why
    /// leaf 0 reports a maximum of one — except on a part with
    /// [`Features::xsave`](super::Features::xsave), whose leaf `0Dh` is the
    /// only place the XSAVE area's layout is described, so the maximum rises
    /// to `0Dh` and the leaves in between answer "nothing here".
    ///
    /// What is said about that counter beyond its existence is the
    /// **invariant-TSC bit** in leaf `8000_0007`, said for the same reason as
    /// everything else here: the counter runs at the board's rate whatever
    /// state the processor is in, `HLT` included. And, when the board
    /// declared that rate ([`Config::tsc_hz`]), the rate itself, in leaves
    /// `15h` and `16h` — the maximum basic leaf rising to `16h` for them —
    /// which is what lets a guest's clock read the counter without a system
    /// call rather than calibrate it against a timer it may not have.
    ///
    /// `FPU`, `MMX`, `FXSR`, `SSE`, `SSE2` and `CX8` **are** reported now, as
    /// are the leaf-1 `ECX` extensions from `SSE3` on, and each is reported
    /// because the instructions behind it execute. They follow
    /// [`Features`](super::Features) rather than the variant, so an instance
    /// configured as a 486SX answers `FPU` clear and one configured without
    /// `sse2` answers a 64-bit Linux honestly enough for it to refuse to boot
    /// rather than to fault later.
    ///
    /// *Intel SDM* volume 2, `CPUID`; the extended leaves and the `LM` bit are
    /// from the *AMD64 Architecture Programmer's Manual* volume 3, `CPUID`.
    fn cpuid(&mut self) -> Ex<()> {
        if !self.cfg.features.extras_486 {
            return Err(Fault::bare(VEC_UD));
        }
        let leaf = self.state.regs.rax as u32;
        let subleaf = self.state.regs.rcx as u32;
        let apic = self.lines.has_local_controller();
        let [a, b, c, d] = cpuid_leaf(self.cfg, self.state, apic, leaf, subleaf);
        // Each is a 32-bit write, so each zero-extends.
        let regs = &mut self.state.regs;
        regs.set_dword(0, a);
        regs.set_dword(3, b);
        regs.set_dword(1, c);
        regs.set_dword(2, d);
        Ok(())
    }
}

/// What `CPUID` answers for `leaf` and `subleaf` on a core configured as
/// `cfg` and standing in `state`, as `[EAX, EBX, ECX, EDX]` — the body of
/// [`Exec::cpuid`], and of `X86::cpuid` for a host that wants the same words
/// without executing the instruction. `apic` is whether a local interrupt
/// controller is wired to the core. See [`Exec::cpuid`] for what is and is
/// not reported, and why.
pub(super) fn cpuid_leaf(
    cfg: &Config,
    state: &State,
    apic: bool,
    leaf: u32,
    subleaf: u32,
) -> [u32; 4] {
    {
        let features = cfg.features;
        // Leaf 1's feature doubleword, one bit at a time from the lattice.
        let mut edx1: u32 = 0;
        if features.msr {
            edx1 |= 1 << 5; // MSR: RDMSR and WRMSR
            edx1 |= 1 << 4; // TSC — the counter exists as `State::cycles`
        }
        if features.pae {
            edx1 |= 1 << 6; // PAE
        }
        // APIC: an on-chip local interrupt controller. Not a `Features` bit,
        // because it is not a property of the *part* — it is whether the board
        // wired one to this core, which is what a local APIC is in this tree
        // (`core::wire`'s `LocalController`). A guest told it has one goes
        // looking for `IA32_APIC_BASE`, and on a machine with no controller
        // that register raises `#GP`; the two answers agree because they are
        // the same fact.
        if apic {
            edx1 |= 1 << 9;
        }
        if features.pse {
            edx1 |= 1 << 3; // PSE: 4 MiB pages
        }
        if features.pge {
            edx1 |= 1 << 13; // PGE
        }
        if features.cmov {
            edx1 |= 1 << 15; // CMOV
        }
        if features.cx8 {
            edx1 |= 1 << 8; // CX8: CMPXCHG8B; CMPXCHG16B is ECX's CX16
        }
        if features.fpu {
            edx1 |= 1 << 0; // FPU: an on-die x87 unit
        }
        if features.fxsr {
            edx1 |= 1 << 24; // FXSR: FXSAVE and FXRSTOR
        }
        if features.sse {
            edx1 |= 1 << 25; // SSE
        }
        if features.mmx {
            edx1 |= 1 << 23; // MMX: the `MM` registers, aliasing the x87 ones
        }
        if features.sse2 {
            edx1 |= 1 << 26; // SSE2
        }
        // Leaf 1's second feature doubleword, the post-SSE2 extensions.
        // `MONITOR`/`MWAIT` (bit 3) stays clear: they are not implemented and
        // raise `#UD`, and the bit is what tells a guest not to use them.
        let mut ecx1: u32 = 0;
        if features.sse3 {
            ecx1 |= 1 << 0; // SSE3
        }
        if features.ssse3 {
            ecx1 |= 1 << 9; // SSSE3
        }
        if features.sse41 {
            ecx1 |= 1 << 19; // SSE4.1
        }
        if features.sse42 {
            ecx1 |= 1 << 20; // SSE4.2
        }
        if features.cx16 {
            ecx1 |= 1 << 13; // CMPXCHG16B
        }
        if features.popcnt {
            ecx1 |= 1 << 23; // POPCNT
        }
        if features.movbe {
            ecx1 |= 1 << 22; // MOVBE
        }
        if features.avx {
            ecx1 |= 1 << 28; // AVX: the VEX encoding and the YMM registers
        }
        if features.fma {
            ecx1 |= 1 << 12; // FMA
        }
        if features.f16c {
            ecx1 |= 1 << 29; // F16C
        }
        if features.mtrr {
            edx1 |= 1 << 12; // MTRR: the memory-type range registers
        }
        let mut ebx1: u32 = 0;
        if features.clflush {
            edx1 |= 1 << 19; // CLFSH: CLFLUSH
            ebx1 |= 8 << 8; // the CLFLUSH line size: 8 quadwords, 64 bytes
        }
        if features.rdrand {
            ecx1 |= 1 << 30; // RDRAND
        }

        // `OSXSAVE` is not a property of the part but a live echo of
        // `CR4.OSXSAVE`, which is how software that cannot read `CR4` —
        // anything outside ring 0 — learns whether the operating system has
        // turned the XSAVE feature set on (*Intel SDM* volume 1 §13.2).
        if features.xsave {
            ecx1 |= 1 << 26; // XSAVE: XSAVE/XRSTOR, XSETBV/XGETBV and XCR0
            if state.sys.cr4 & super::prot::cr4::OSXSAVE != 0 {
                ecx1 |= 1 << 27; // OSXSAVE
            }
        }

        let xd_enabled = state.sys.misc_enable & super::prot::misc_enable::XD_DISABLE == 0;
        let signature = cfg.variant.reset_signature();
        // Leaf `0Dh` is where the XSAVE feature set describes itself, and a
        // leaf above the maximum is not one software may read — so a part with
        // XSAVE reports thirteen, and every leaf between 2 and `0Ch` answers
        // below with what it means when this core has nothing to say.
        //
        // Without XSAVE the maximum is the highest leaf that has something to
        // say: 7 when any structured extended feature is present, 1 otherwise.
        //
        // A declared time-stamp-counter rate raises it past all of those, to
        // `16h`: leaves `15h` and `16h` are where the rate is said, and
        // everything between `0Eh` and `14h` describes a feature this core
        // does not have and answers zero, which is what each of them says
        // when absent.
        let leaf7 = structured_extended(features);
        let max_basic: u32 = if cfg.tsc_hz != 0 {
            0x16
        } else if features.xsave {
            0xd
        } else if leaf7 != (0, 0, 0) {
            7
        } else {
            1
        };
        let xsave_leaf = super::xsave::cpuid_xsave(features, state.sys.xcr0, subleaf);
        let set = |a: u32, b: u32, c: u32, d: u32| [a, b, c, d];
        match leaf {
            0 => set(
                max_basic,
                // "GenuineIntel", in the order EBX:EDX:ECX that the
                // architecture specifies and that nothing else would predict.
                u32::from_le_bytes(*b"Genu"),
                u32::from_le_bytes(*b"ntel"),
                u32::from_le_bytes(*b"ineI"),
            ),
            // `EBX[15:8]` is the `CLFLUSH` line size in quadwords, valid when
            // `CLFSH` is reported: eight, a 64-byte line — the size every
            // x86-64 part reports, and what a guest strides its flushes by.
            1 => set(signature, ebx1, ecx1, edx1),
            // Leaf 2, the cache and TLB descriptors: `AL` is architecturally
            // 01h ("execute once") and every other byte is the null
            // descriptor, which is a well-formed answer meaning "nothing to
            // report" rather than a malformed one.
            2 if leaf <= max_basic => set(1, 0, 0, 0),
            // Leaf 7, the structured extended features. `ECX` selects the
            // sub-leaf; sub-leaf 0's `EAX` is the highest sub-leaf, and with
            // that zero every other sub-leaf is reserved and answers zero
            // (*Intel SDM* volume 2, `CPUID`, table 3-8, leaf 07H).
            7 if leaf <= max_basic => {
                if subleaf == 0 {
                    let (b, c, d) = leaf7;
                    set(0, b, c, d)
                } else {
                    set(0, 0, 0, 0)
                }
            }
            0xd if leaf <= max_basic => {
                let (a, b, c, d) = xsave_leaf;
                set(a, b, c, d)
            }
            // Leaf `15h`, the time-stamp counter against the core crystal:
            // `EAX` the denominator, `EBX` the numerator, `ECX` the crystal
            // in Hz, so that the counter's rate is `ECX × EBX ÷ EAX` (*Intel
            // SDM* volume 1 table 21-53 in the 093 edition; volume 3B
            // §22.7.3's equation). [`Config::tsc_ratio`] picks a pair whose
            // product is the declared rate exactly, and a rate it cannot
            // express reports `EBX = 0`, the leaf's own "not enumerated".
            //
            // The crystal is not a second clock: this core has one, the
            // domain its ticks are counted in, and the counter is that
            // domain's count. Reporting the rate as its own crystal at a
            // ratio of one is therefore the literal description, and the
            // ratio rises above one only where the rate does not fit the
            // thirty-two-bit `ECX`.
            0x15 if leaf <= max_basic => match cfg.tsc_ratio() {
                Some((numerator, crystal)) => set(1, numerator, crystal, 0),
                None => set(0, 0, 0, 0),
            },
            // Leaf `16h`, the processor's nominal frequencies in MHz, each
            // sixteen bits: base, maximum and bus (reference). Base and
            // maximum are both the counter's rate, because the invariant
            // counter runs at the base frequency and this core has no turbo
            // to run above it; the bus is the crystal leaf `15h` reports.
            // The SDM calls the leaf descriptive — "for the display of
            // processor information" — and a zero field "not supported",
            // which is what a sub-megahertz rate truncates to (table 21-54).
            0x16 if leaf <= max_basic => {
                let base = (cfg.tsc_hz / 1_000_000).min(0xffff) as u32;
                let bus = cfg
                    .tsc_ratio()
                    .map_or(0, |(_, crystal)| (crystal / 1_000_000).min(0xffff));
                set(base, base, bus, 0)
            }
            // The extended leaves. Their existence is announced by leaf
            // `8000_0000` returning a value above itself, which is how a guest
            // that predates them avoids reading garbage.
            0x8000_0000 => set(if features.long { 0x8000_0008 } else { 0 }, 0, 0, 0),
            0x8000_0001 if features.long => {
                let mut edx: u32 = 1 << 29; // LM: long mode
                // The no-execute bit answers to two things: whether the part
                // has it, and whether the execute-disable lock in
                // `IA32_MISC_ENABLE` is set. That second one is the whole
                // reason the register is modelled — an operating system clears
                // it and then asks this question (*Intel SDM* volume 4
                // Table 2-2, `IA32_MISC_ENABLE[34]`).
                if features.nx && xd_enabled {
                    edx |= 1 << 20; // NX
                }
                if features.syscall {
                    edx |= 1 << 11; // SYSCALL/SYSRET
                }
                if features.rdtscp {
                    edx |= 1 << 27; // RDTSCP and IA32_TSC_AUX
                }
                // `LAHF-SAHF`, ECX[0]: the two flag moves in 64-bit mode.
                let mut ecx = u32::from(features.lahf_lm);
                if features.lzcnt {
                    ecx |= 1 << 5; // ABM: LZCNT (Intel's name for it is LZCNT)
                }
                set(signature, 0, ecx, edx)
            }
            0x8000_0007 if features.long => {
                // `TscInvariant`, EDX[8], and nothing else in this leaf: the
                // rest of it is thermal and power management — `TS`, `FID`,
                // `VID`, `HwPstate` — none of which this core has.
                //
                // The bit says the counter "will run at a constant rate in all
                // ACPI P-, C-. and T-states" (*Intel SDM* volume 3B §17.17.1;
                // the *AMD64 APM* volume 3, `CPUID Fn8000_0007_EDX[8]`, words
                // it the same way). This core has no P- or T-states and one
                // C-state — `HLT` — and since `X86::run_budget` charges a
                // halted processor's whole budget to [`State::cycles`] the
                // counter runs at the board's declared rate through it, and
                // through the wait-for-SIPI an INIT leaves an application
                // processor in. So the claim is one this core keeps, which is
                // the rule the rest of this function follows.
                //
                // It is not free of consequence, which is why it is stated
                // here: a guest that reads it clear is entitled to stop
                // trusting the counter the moment it idles, and a Linux guest
                // that did exactly that — its clocksource watchdog measuring
                // an idle-heavy second against the HPET — is what the halted
                // counter used to cost (`docs/techniques/execution-budgets.md`).
                set(0, 0, 0, 1 << 8)
            }
            0x8000_0008 if features.long => {
                // Physical and linear address widths: 40 and 48. The linear
                // width is the one that matters, because it is what makes an
                // address canonical, and a guest that trusted a different
                // number would build page tables this core would reject.
                set(0x0000_3028, 0, 0, 0)
            }
            // An unimplemented leaf returns zero rather than the highest one,
            // which is what a guest probing for a feature has to be able to
            // tell apart from a real answer.
            //
            // That includes the basic leaves between 2 and `0Dh` a part with
            // XSAVE has to answer. All zero is what each of them says on a
            // part without the feature it describes: 4's cache type 0 is "no
            // more caches", 5 advertises no `MONITOR` line size, 6 no thermal
            // or power features, `0Ah` architectural
            // performance monitoring version 0 (none), and `0Bh` an `EBX` of
            // zero, which is the SDM's own test for "leaf `0Bh` not
            // supported" — so topology enumeration falls back to leaves 1 and
            // 4 rather than reading a level type. 3, 8, 9 and `0Ch` are
            // reserved or describe absent features.
            _ => set(0, 0, 0, 0),
        }
    }
}

/// `CPUID` leaf 7 sub-leaf 0's feature registers, `(EBX, ECX, EDX)`,
/// assembled from the lattice one bit at a time.
///
/// The leaf where the extensions after SSE4.2 announce themselves (*Intel
/// SDM* volume 2, `CPUID`, table 3-8, "Structured Extended Feature Flags
/// Enumeration Leaf"). It is a function of [`Features`](super::Features) alone
/// so that the maximum basic leaf can ask whether there is anything to say:
/// a leaf that would answer all zero is not worth raising the maximum for.
/// Each extension that lives here adds its line — `BMI1` is `EBX[3]`, `AVX2`
/// `EBX[5]`, `BMI2` `EBX[8]`. (`MOVBE` and `LZCNT` are older and live in
/// leaves 1 and `8000_0001`.)
pub(super) fn structured_extended(features: super::Features) -> (u32, u32, u32) {
    let mut ebx: u32 = 0;
    let mut ecx: u32 = 0;
    let edx: u32 = 0;
    if features.rdpid {
        ecx |= 1 << 22; // RDPID
    }
    if features.bmi1 {
        ebx |= 1 << 3; // BMI1
    }
    if features.bmi2 {
        ebx |= 1 << 8; // BMI2
    }
    if features.avx2 {
        ebx |= 1 << 5; // AVX2
    }
    if features.fsgsbase {
        ebx |= 1 << 0; // FSGSBASE: RDFSBASE and its three siblings
    }
    if features.rdseed {
        ebx |= 1 << 18; // RDSEED
    }
    if features.clflushopt {
        ebx |= 1 << 23; // CLFLUSHOPT
    }
    if features.clwb {
        ebx |= 1 << 24; // CLWB
    }
    (ebx, ecx, edx)
}

#[cfg(test)]
mod tests;
