//! Showing an observer the guest's own memory accesses (`core::exec::observe`,
//! rsemu issue #326).
//!
//! The contract is `rsemu_core::exec::observe`'s; this file is how the x86
//! interpreter keeps it, and `docs/cpu/x86.md` ("Observing memory accesses")
//! says what a consumer sees.
//!
//! # Where the report is made
//!
//! Every operand access — an instruction's explicit operand, a push or a pop,
//! a string element, the frame an exception pushes — comes through
//! [`Exec::read_mem`] or [`Exec::write_mem`], and nothing else does: an
//! instruction fetch has its own path, and the processor's accesses to its
//! own structures (page tables, descriptor tables, a task state segment) go
//! through `Exec::sys_read`, `Exec::sys_write` and the physical layer
//! directly. The contract has no kind for a fetch — `MemAccessKind` is a load
//! or a store, and "instruction fetches" head its list of what is not
//! reported — so there is nothing here that could watch execution: a set
//! armed over an instruction's own bytes is never asked about them, and a
//! fetch the *address space* refuses is an ordinary `#PF` exit naming the
//! refused byte with `Access::Execute` (`tests/fetch.rs`). So those two
//! functions are the seam, and each tests one field —
//! [`Exec::observe`], a `None` on a core nobody attached anything to — before
//! it does anything else. With a watch attached they hand the whole access to
//! [`Exec::read_mem_observed`] and [`Exec::write_mem_observed`], which make
//! the same access through the same layers and then report it.
//!
//! # One record for one operand
//!
//! The interpreter issues a wide operand as several transfers of at most
//! eight bytes — a `YMM` store is four — and the contract wants the
//! instruction's width, so the helpers that do that wrap themselves in
//! [`Exec::grouped`]: the transfers made inside it are kept until it ends,
//! and those that continue one another are then reported as one record, a new
//! one starting at another kind, at a gap, and past
//! [`MemAccess::MAX_WIDTH`]. That last case is how a 512-byte `FXSAVE` image
//! becomes consecutive records — and in ascending order whatever order the
//! interpreter filled the image in, because the transfers of a group that
//! arrived out of order are sorted first.
//!
//! # A locked instruction
//!
//! A `LOCK`-prefixed instruction whose store lost the race with another
//! processor's is made again from the top (`Exec::instruction`), so nothing
//! it did the first time happened as far as the guest can tell. Its records
//! are therefore held until the attempt is known to stand, and thrown away
//! with one that does not.
//!
//! # Stopping
//!
//! The first access of an instruction whose observer answers
//! [`Verdict::Stop`](rsemu_core::exec::observe::Verdict::Stop) is remembered,
//! and [`Exec::step`] raises [`ExitReason::WATCH`] for it once the
//! instruction is complete — unless the instruction faulted or trapped, or
//! left the core some other way, in which case the request is dropped. A
//! repeated string instruction stops at the end of the iteration that asked,
//! with `RIP` back on its prefix and the count saying how much is left, the
//! way an interrupt between iterations leaves it.

use alloc::boxed::Box;
use alloc::vec::Vec;

use rsemu_core::device::DebugTranslation;
use rsemu_core::exec::observe::{AccessWatch, MemAccess, MemAccessKind};
use rsemu_core::exec::{Exit, ExitReason};

use super::super::linear;
use super::super::paging;
use super::super::prot::dr7;
use super::{Ex, Exec};

/// The watch a consumer attached, and what the interpreter keeps beside it
/// while an instruction is under way.
///
/// Configuration, like the exit mask: it lives in the core's session, a reset
/// leaves it attached and a snapshot does not carry it. The scratch fields
/// are all back to their resting values between instructions.
#[derive(Debug)]
pub(crate) struct Observing {
    /// The observer and the addresses it is called for. Never an empty set:
    /// attaching one detaches.
    watch: AccessWatch,
    /// The first access of this instruction whose observer asked the core to
    /// stop: its linear address, kind and width.
    stop: Option<(u64, MemAccessKind, u8)>,
    /// Stores are not reported: the write-back of a compare-and-exchange
    /// that did not match ([`Exec::observe_mute`]).
    muted: bool,
    /// How many [`Exec::grouped`] calls are open.
    grouping: u8,
    /// The transfers made so far inside the open group.
    pieces: Vec<Piece>,
    /// The records of a locked instruction, until it is known to stand.
    held: Vec<MemAccess>,
}

impl Observing {
    /// `watch`, with nothing under way.
    pub(crate) fn new(watch: AccessWatch) -> Box<Observing> {
        Box::new(Observing {
            watch,
            stop: None,
            muted: false,
            grouping: 0,
            pieces: Vec::new(),
            held: Vec::new(),
        })
    }

    /// The attached watch.
    pub(crate) fn watch(&self) -> &AccessWatch {
        &self.watch
    }

    /// Show the observer one record the set covers, and remember the first
    /// one it wants the core to stop for.
    fn deliver(&mut self, access: &MemAccess) {
        if self.watch.report_wanted(access).is_stop() && self.stop.is_none() {
            self.stop = Some((access.address(), access.kind(), access.width()));
        }
    }
}

/// One transfer made inside a group: at most eight bytes.
#[derive(Debug, Clone, Copy)]
struct Piece {
    kind: MemAccessKind,
    /// The linear address of the first byte.
    address: u64,
    size: u8,
    /// The bytes, least significant at `address`.
    value: u64,
}

impl Piece {
    /// Where this transfer sorts among a group's: loads before stores, and
    /// each kind by address.
    fn order(&self) -> (bool, u64) {
        (self.kind.is_store(), self.address)
    }
}

/// Consecutive transfers of one kind, being gathered into one record.
#[derive(Debug, Clone, Copy)]
struct Group {
    kind: MemAccessKind,
    /// The linear address of the first byte.
    address: u64,
    /// How many of `bytes` are held.
    len: u8,
    bytes: [u8; MemAccess::MAX_WIDTH],
}

impl Group {
    /// A group holding `piece` alone.
    fn start(piece: &Piece) -> Group {
        let mut group = Group {
            kind: piece.kind,
            address: piece.address,
            len: 0,
            bytes: [0; MemAccess::MAX_WIDTH],
        };
        group.push(piece.size, piece.value);
        group
    }

    /// Whether `piece` is the next bytes of this record, where linear
    /// addresses wrap at `mask`, and fits in it.
    fn takes(&self, piece: &Piece, mask: u64) -> bool {
        self.kind == piece.kind
            && self.address.wrapping_add(u64::from(self.len)) & mask == piece.address
            && usize::from(self.len) + usize::from(piece.size) <= MemAccess::MAX_WIDTH
    }

    /// Append the low `size` bytes of `value`, lowest address first.
    fn push(&mut self, size: u8, value: u64) {
        let size = usize::from(size.min(8));
        let at = usize::from(self.len);
        self.bytes[at..at + size].copy_from_slice(&value.to_le_bytes()[..size]);
        self.len += size as u8;
    }

    /// The record this group makes for the instruction at `pc`.
    fn record(&self, pc: u64) -> MemAccess {
        MemAccess::new(
            self.kind,
            pc,
            self.address,
            &self.bytes[..usize::from(self.len)],
        )
    }
}

impl<'a> Exec<'a> {
    /// Lend this borrow the access watch a consumer attached, if there is
    /// one.
    pub(crate) fn with_watch(mut self, observe: Option<&'a mut Observing>) -> Exec<'a> {
        self.observe = observe;
        self
    }

    /// Whether an access watch is attached to this borrow.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    pub(crate) fn observed(&self) -> bool {
        self.observe.is_some()
    }
}

impl Exec<'_> {
    /// [`Exec::read_mem`] with a watch attached: the same access, reported
    /// once it has returned its bytes.
    #[cold]
    #[inline(never)]
    pub(super) fn read_mem_observed(&mut self, sr: u8, offset: u64, size: u8) -> Ex<u64> {
        if self.legacy() {
            let value = self.read_mem_legacy(sr, offset, size);
            self.observe_legacy(MemAccessKind::Load, sr, offset, size, value);
            return Ok(value);
        }
        let lin = self.seg_linear(sr, offset, u64::from(size), false)?;
        let value = self.linear_read(lin, size)?;
        if self.state.sys.dr[7] & dr7::ENABLES != 0 {
            self.watch(lin, size, false);
        }
        self.observe_transfer(MemAccessKind::Load, lin, size, value);
        Ok(value)
    }

    /// [`Exec::write_mem`] with a watch attached: the same access, reported
    /// once the bytes are in memory.
    ///
    /// A store that faults returns before the report. One the address space
    /// refused without a fault — a write to a ROM or to nothing at all, on a
    /// machine whose host does not take faults — stored nothing, counts in
    /// `State::faults`, and is not reported either.
    #[cold]
    #[inline(never)]
    pub(super) fn write_mem_observed(
        &mut self,
        sr: u8,
        offset: u64,
        size: u8,
        value: u64,
    ) -> Ex<()> {
        let refused = self.state.faults;
        if self.legacy() {
            self.write_mem_legacy(sr, offset, size, value);
            if self.state.faults == refused {
                self.observe_legacy(MemAccessKind::Store, sr, offset, size, value);
            }
            return Ok(());
        }
        let lin = self.seg_linear(sr, offset, u64::from(size), true)?;
        self.linear_write(lin, size, value)?;
        if self.state.sys.dr[7] & dr7::ENABLES != 0 {
            self.watch(lin, size, true);
        }
        if self.state.faults == refused {
            self.observe_transfer(MemAccessKind::Store, lin, size, value);
        }
        Ok(())
    }

    /// Report an access an 8086 or an 8088 made at `sr:offset`.
    ///
    /// A word at offset `0xffff` has its second byte at offset zero of the
    /// same segment, which is 64 KiB below the first: two records of one byte
    /// each, since one record is one run of addresses.
    fn observe_legacy(&mut self, kind: MemAccessKind, sr: u8, offset: u64, size: u8, value: u64) {
        let segment = self.state.regs.segment(sr);
        let offset = offset as u16;
        if size == 1 {
            self.observe_transfer(kind, linear(segment, offset), 1, value);
        } else if offset == 0xffff {
            self.observe_transfer(kind, linear(segment, offset), 1, value);
            self.observe_transfer(kind, linear(segment, 0), 1, value >> 8);
        } else {
            self.observe_transfer(kind, linear(segment, offset), 2, value);
        }
    }

    /// The width of a linear address in the mode the core is in, as a mask:
    /// where an access that runs off the top continues at zero.
    fn observe_mask(&self) -> u64 {
        if self.legacy() {
            0xf_ffff
        } else if self.sixty_four() {
            u64::MAX
        } else {
            0xffff_ffff
        }
    }

    /// One transfer of `size` bytes at linear address `lin` has happened:
    /// report it, or gather it into the open group.
    fn observe_transfer(&mut self, kind: MemAccessKind, lin: u64, size: u8, value: u64) {
        let pc = self.start_ip;
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        if observe.muted && kind.is_store() {
            return;
        }
        let size = size.min(8);
        if observe.grouping == 0 {
            let access = MemAccess::scalar(kind, pc, lin, size, value);
            self.observe_emit(access);
            return;
        }
        observe.pieces.push(Piece {
            kind,
            address: lin,
            size,
            value,
        });
    }

    /// Whether the watch covers `access`.
    ///
    /// [`WatchSet::hits`](rsemu_core::exec::observe::WatchSet::hits) wraps at
    /// 2^64 and a linear address outside 64-bit mode wraps sooner, so an
    /// access that runs off the top of the address space is asked about as
    /// its two pieces.
    fn observe_wants(&self, access: &MemAccess) -> bool {
        let Some(observe) = self.observe.as_deref() else {
            return false;
        };
        let (kind, first, len) = (access.kind(), access.address(), u64::from(access.width()));
        let mask = self.observe_mask();
        let room = (mask - (first & mask)).saturating_add(1);
        if len <= room {
            return observe.watch.wants(kind, first, len);
        }
        observe.watch.wants(kind, first, room) || observe.watch.wants(kind, 0, len - room)
    }

    /// Where translation put linear address `lin`, asked without changing
    /// anything a guest could see.
    ///
    /// The access has just been made, so the translation buffer nearly always
    /// answers. Where it cannot — the entry was evicted by the access's own
    /// second page, or a translating engine's shadow owns the probe — the
    /// tables are read the way a debugger reads them: no accessed bit, no
    /// buffer fill, no charge.
    fn observe_physical(&self, lin: u64, write: bool) -> Option<u64> {
        if self.legacy() || !self.state.sys.paging() {
            return Some(self.masked(lin));
        }
        let user = self.cpl() == 3;
        if let Some(frame) = self
            .state
            .tlb
            .data_hit(lin, self.mem.generation(), write, user)
        {
            return Some(frame | (lin & 0xfff));
        }
        match paging::debug_translate(&self.state.sys, self.cfg.features, self.mem, lin) {
            DebugTranslation::Mapped(phys) => Some(phys),
            DebugTranslation::Identity => Some(lin),
            DebugTranslation::Unmapped => None,
        }
    }

    /// Hand one finished record to the observer if the watch covers it — or,
    /// inside a locked instruction, keep it until the instruction stands.
    fn observe_emit(&mut self, access: MemAccess) {
        if !self.observe_wants(&access) {
            return;
        }
        let access = match self.observe_physical(access.address(), access.is_store()) {
            Some(physical) => access.with_physical(physical),
            None => access,
        };
        let locked = self.lock_watch.is_some();
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        if locked {
            observe.held.push(access);
        } else {
            observe.deliver(&access);
        }
    }

    /// Make the accesses `access` issues one operand: transfers that continue
    /// one another are reported as one record of the operand's width, up to
    /// [`MemAccess::MAX_WIDTH`] bytes a record.
    ///
    /// For an operand the interpreter moves in several transfers — a vector,
    /// an `m80fp`, a far pointer, a state image. Without a watch it is the
    /// closure and two tests of a `None`.
    ///
    /// When `access` faults part-way, the stores it had already made are
    /// reported, because memory holds them; the loads are not, because the
    /// operand was never loaded. The operands and images stored through
    /// here are checked whole first (`Exec::require_store`, and
    /// `Exec::require_stores` for an `XSAVE` area), so that is a store the
    /// address space took when asked and then refused.
    ///
    /// The records are made when the outermost group ends, in the order the
    /// transfers were made — unless that order was not ascending, as it is
    /// not for a state image filled a field at a time, in which case they
    /// are sorted first: every load of the group, then every store, each by
    /// address.
    #[inline]
    pub(crate) fn grouped<T>(&mut self, access: impl FnOnce(&mut Self) -> Ex<T>) -> Ex<T> {
        if self.observe.is_some() {
            self.observe_group_open();
        }
        let out = access(self);
        if self.observe.is_some() {
            self.observe_group_close(out.is_ok());
        }
        out
    }

    /// Open a group, or nest inside the one that is open.
    #[cold]
    #[inline(never)]
    fn observe_group_open(&mut self) {
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.grouping = observe.grouping.saturating_add(1);
        }
    }

    /// Close a group, and report what it gathered when it was the outermost.
    #[cold]
    #[inline(never)]
    fn observe_group_close(&mut self, completed: bool) {
        let pc = self.start_ip;
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        observe.grouping = observe.grouping.saturating_sub(1);
        if observe.grouping != 0 {
            return;
        }
        let mut pieces = ::core::mem::take(&mut observe.pieces);
        if !completed {
            pieces.retain(|piece| piece.kind.is_store());
        }
        let mask = self.observe_mask();
        // In order already when each transfer continues the one before it —
        // which is so for an operand that wraps off the top of the address
        // space, whose second half is at the lower address — or follows it.
        let ordered = pieces.windows(2).all(|pair| {
            Group::start(&pair[0]).takes(&pair[1], mask) || pair[0].order() <= pair[1].order()
        });
        if !ordered {
            pieces.sort_by_key(Piece::order);
        }
        let mut open: Option<Group> = None;
        for piece in &pieces {
            match open.as_mut() {
                Some(group) if group.takes(piece, mask) => group.push(piece.size, piece.value),
                _ => {
                    if let Some(full) = open.replace(Group::start(piece)) {
                        self.observe_emit(full.record(pc));
                    }
                }
            }
        }
        if let Some(last) = open {
            self.observe_emit(last.record(pc));
        }
        // Emptied and put back, so a core running vector code under a watch
        // allocates once.
        pieces.clear();
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.pieces = pieces;
        }
    }

    /// Stop, or start again, reporting stores: around the write-back of a
    /// compare-and-exchange that did not match, which the contract counts as
    /// no store at all.
    #[inline]
    pub(crate) fn observe_mute(&mut self, muted: bool) {
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.muted = muted;
        }
    }

    /// Whether an observer has asked the core to stop during this
    /// instruction: what a repeated string instruction asks between
    /// iterations.
    #[inline]
    pub(super) fn observe_stopping(&self) -> bool {
        self.observe
            .as_deref()
            .is_some_and(|observe| observe.stop.is_some())
    }

    /// An interrupt is about to be delivered between two instructions: the
    /// frame it pushes is reported against the instruction it interrupted,
    /// which is the one `RIP` names.
    #[inline]
    pub(super) fn observe_interrupted(&mut self) {
        if self.observe.is_some() {
            self.start_ip = self.state.regs.rip;
            self.insn_len = 0;
        }
    }

    /// A locked instruction's attempt is over: show the observer what it
    /// did, or — when the attempt `lost` its store to another processor and
    /// is about to be made again — forget it.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_locked(&mut self, lost: bool) {
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        let mut held = ::core::mem::take(&mut observe.held);
        if lost {
            observe.pieces.clear();
            observe.grouping = 0;
            observe.muted = false;
        } else {
            for access in &held {
                observe.deliver(access);
            }
        }
        // Emptied and put back, so a core running locked instructions under
        // a watch allocates once.
        held.clear();
        observe.held = held;
    }

    /// The instruction did not complete — it faulted, or it ends in a trap:
    /// what it reported stands, and a stop it was asked for is dropped.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_abandon(&mut self) {
        if let Some(observe) = self.observe.as_deref_mut() {
            observe.stop = None;
            observe.muted = false;
            observe.grouping = 0;
            observe.pieces.clear();
        }
    }

    /// The step is over: raise [`ExitReason::WATCH`] if an observer asked
    /// for it and nothing else is leaving the core.
    ///
    /// [`Exit::pc`] and [`Exit::len`] name the instruction, the access is the
    /// first one that asked, and the detail is its width. The core is left
    /// wherever the instruction left it. The prefetch queue is flushed for
    /// the reason every other exit flushes it: the host is about to read and
    /// write the memory it stopped in.
    #[cold]
    #[inline(never)]
    pub(super) fn observe_finish(&mut self) {
        let Some(observe) = self.observe.as_deref_mut() else {
            return;
        };
        debug_assert!(
            observe.pieces.is_empty() && observe.grouping == 0,
            "an access group outlived its instruction"
        );
        observe.muted = false;
        observe.grouping = 0;
        observe.pieces.clear();
        let Some((address, kind, width)) = observe.stop.take() else {
            return;
        };
        if self.exit.is_some() {
            return;
        }
        self.state.queue.flush();
        self.exit = Some(
            Exit::new(ExitReason::WATCH, self.start_ip, self.insn_len)
                .with_detail(u64::from(width))
                .with_access(address, kind.access()),
        );
    }
}

#[cfg(test)]
mod tests;
