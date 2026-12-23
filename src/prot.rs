//! Protected mode: descriptors, selectors, privilege, gates and tasks.
//!
//! This file holds the *data* half of protection — the shapes the 80386 puts
//! in memory and in its hidden registers, and the pure predicates over them.
//! The half that touches the bus (walking a table, loading a segment, taking a
//! gate, switching a task) belongs to the interpreter, because every one of
//! those operations can fault and faulting is the interpreter's business.
//!
//! # The hidden descriptor cache is architectural state
//!
//! A segment register on a 386 is not a number. It is a *selector* plus a
//! cached copy of the descriptor the selector named **at the moment it was
//! loaded** — base, limit and access rights — and the processor uses the cache
//! on every access without ever looking at the table again. Two consequences,
//! and both of them are load-bearing:
//!
//! - Rewriting a descriptor in the GDT changes nothing until something
//!   reloads the segment register. Emulators that translate `segment:offset`
//!   by reading the table each time appear to work and then fail on the first
//!   guest that edits a live descriptor.
//! - The cache survives a return to real mode. Load a 4 GiB limit in
//!   protected mode, clear `CR0.PE`, and `DS` still reaches 4 GiB with a
//!   16-bit offset — "unreal mode", which real 386 and 486 silicon does and
//!   which BIOSes use to copy above 1 MiB without leaving real mode.
//!
//! So [`SegReg`] is **saved and restored**, unlike the translation-lookaside
//! buffer beside it in [`paging`]. CLAUDE.md's rule that derived state
//! is never serialized is about state that can be re-derived; this cannot be,
//! and a snapshot that dropped it would silently break unreal mode across a
//! save/load. The TLB, which *is* re-derivable from the page tables, is not
//! serialized.
//!
//! # Sources
//!
//! Intel's *80386 Programmer's Reference Manual* — chapter 5 (memory
//! management), chapter 6 (protection), chapter 7 (multitasking) and chapter 9
//! (exceptions and interrupts) — and the *Intel 64 and IA-32 Architectures
//! Software Developer's Manual*, volume 3, for the same material restated.
//! Hardware documentation only: no copyleft emulator was consulted, and
//! `docs/cpu/x86.md` names the ones that are forbidden.

use super::isa::seg;
use super::paging;

// ---------------------------------------------------------------------------
// Selectors
// ---------------------------------------------------------------------------

/// A segment selector's parts.
///
/// Thirteen bits of index, one bit choosing the global or the local table, and
/// two bits of requested privilege level. The RPL is the reason `ARPL` exists:
/// a selector handed inward by a less privileged caller must not be trusted to
/// have a privilege level lower than the caller's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Selector(pub u16);

impl Selector {
    /// The null selector. Loading it into `DS`-`GS` is legal and makes the
    /// segment unusable; loading it into `SS` or `CS` is a fault.
    pub const NULL: Selector = Selector(0);

    /// The descriptor's index within its table.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        (self.0 >> 3) as u32
    }

    /// The byte offset of the descriptor within its table.
    #[inline]
    #[must_use]
    pub const fn offset(self) -> u32 {
        (self.0 & 0xfff8) as u32
    }

    /// Whether the selector names the local descriptor table.
    #[inline]
    #[must_use]
    pub const fn is_ldt(self) -> bool {
        self.0 & 4 != 0
    }

    /// The requested privilege level, 0 to 3.
    #[inline]
    #[must_use]
    pub const fn rpl(self) -> u8 {
        (self.0 & 3) as u8
    }

    /// Whether this is the null selector — index 0 of the global table, which
    /// the architecture reserves as "no segment".
    #[inline]
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 & 0xfffc == 0
    }

    /// The same selector with a different requested privilege level.
    #[inline]
    #[must_use]
    pub const fn with_rpl(self, rpl: u8) -> Selector {
        Selector((self.0 & 0xfffc) | (rpl as u16 & 3))
    }
}

// ---------------------------------------------------------------------------
// Descriptor types
// ---------------------------------------------------------------------------

/// The four-bit `TYPE` field of a **system** descriptor.
///
/// Application descriptors — code and data — use the same four bits for their
/// own flags, which is what the `S` bit distinguishes.
pub mod sys_type {
    /// An available 80286 task state segment.
    pub const TSS16_AVAIL: u8 = 1;
    /// A local descriptor table.
    pub const LDT: u8 = 2;
    /// A busy 80286 task state segment.
    pub const TSS16_BUSY: u8 = 3;
    /// An 80286 call gate.
    pub const CALL_GATE16: u8 = 4;
    /// A task gate. The same in both sizes: it names a TSS and nothing else.
    pub const TASK_GATE: u8 = 5;
    /// An 80286 interrupt gate.
    pub const INT_GATE16: u8 = 6;
    /// An 80286 trap gate.
    pub const TRAP_GATE16: u8 = 7;
    /// An available 80386 task state segment.
    pub const TSS32_AVAIL: u8 = 9;
    /// A busy 80386 task state segment.
    pub const TSS32_BUSY: u8 = 11;
    /// An 80386 call gate.
    pub const CALL_GATE32: u8 = 12;
    /// An 80386 interrupt gate.
    pub const INT_GATE32: u8 = 14;
    /// An 80386 trap gate.
    pub const TRAP_GATE32: u8 = 15;
}

/// The bits of the access-rights word this core keeps, at their hardware
/// positions within a descriptor's high doubleword.
///
/// Keeping the hardware layout rather than unpacking into fields is what makes
/// `LAR` a mask and `SGDT`-style round-trips exact.
pub mod ar {
    /// Everything a descriptor's high doubleword holds that is not base or
    /// limit — which is exactly what `LAR` returns.
    pub const MASK: u32 = 0x00f0_ff00;
    /// Accessed: set by hardware the first time a selector is loaded.
    pub const ACCESSED: u32 = 0x0000_0100;
    /// For a data segment, writable; for a code segment, readable.
    pub const RW: u32 = 0x0000_0200;
    /// For a data segment, expand-down; for a code segment, conforming.
    pub const DC: u32 = 0x0000_0400;
    /// Executable: this is a code segment.
    pub const CODE: u32 = 0x0000_0800;
    /// Not a system descriptor.
    pub const S: u32 = 0x0000_1000;
    /// Descriptor privilege level, bits 13-14.
    pub const DPL: u32 = 0x0000_6000;
    /// How far to shift [`DPL`] down.
    pub const DPL_SHIFT: u32 = 13;
    /// Present.
    pub const PRESENT: u32 = 0x0000_8000;
    /// Available to software; the architecture never looks at it.
    pub const AVL: u32 = 0x0010_0000;
    /// Long: a 64-bit code segment. Bit 53 of the descriptor, which is bit 21
    /// of the high doubleword — the bit beside `AVL` that a 386 left as zero.
    pub const L: u32 = 0x0020_0000;
    /// Default operand and address size, or "big" for a stack segment.
    pub const DB: u32 = 0x0040_0000;
    /// Granularity: the limit counts 4 KiB pages rather than bytes.
    pub const GRANULAR: u32 = 0x0080_0000;

    /// The access rights a real-mode data segment has.
    ///
    /// Present, an application descriptor, a writable accessed data segment at
    /// privilege 0 — which is what real mode is: privilege 0 with no checks.
    pub const REAL_DATA: u32 = PRESENT | S | RW | ACCESSED;
    /// The access rights a real-mode code segment has: readable and
    /// executable.
    pub const REAL_CODE: u32 = PRESENT | S | CODE | RW | ACCESSED;
}

/// One segment register: the selector, and the descriptor cached when it was
/// loaded.
///
/// See the module documentation for why the cache is architectural state
/// rather than something to be re-derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SegReg {
    /// The selector last written.
    pub selector: u16,
    /// The cached base address.
    ///
    /// Sixty-four bits, because `FS` and `GS` keep a full-width base in
    /// long mode — written through `IA32_FS_BASE`/`IA32_GS_BASE` rather
    /// than through a descriptor, which is why the register is wider than
    /// anything that could be loaded into it from a table.
    pub base: u64,
    /// The cached limit, already expanded by the granularity bit and
    /// **inclusive**: the last byte offset the segment covers.
    pub limit: u32,
    /// The cached access rights, at their hardware bit positions. See [`ar`].
    pub ar: u32,
}

impl SegReg {
    /// A real-mode data segment at a given selector.
    #[must_use]
    pub const fn real_data(selector: u16) -> SegReg {
        SegReg {
            selector,
            base: (selector as u64) << 4,
            limit: 0xffff,
            ar: ar::REAL_DATA,
        }
    }

    /// A real-mode code segment at a given selector.
    #[must_use]
    pub const fn real_code(selector: u16) -> SegReg {
        SegReg {
            selector,
            base: (selector as u64) << 4,
            limit: 0xffff,
            ar: ar::REAL_CODE,
        }
    }

    /// The unusable state a null selector leaves behind.
    #[must_use]
    pub const fn null() -> SegReg {
        SegReg {
            selector: 0,
            base: 0,
            limit: 0,
            ar: 0,
        }
    }

    /// The descriptor privilege level.
    #[inline]
    #[must_use]
    pub const fn dpl(self) -> u8 {
        ((self.ar & ar::DPL) >> ar::DPL_SHIFT) as u8
    }

    /// Whether the present bit is set.
    #[inline]
    #[must_use]
    pub const fn present(self) -> bool {
        self.ar & ar::PRESENT != 0
    }

    /// Whether this is a code or data descriptor rather than a system one.
    #[inline]
    #[must_use]
    pub const fn is_app(self) -> bool {
        self.ar & ar::S != 0
    }

    /// Whether this is an executable segment.
    #[inline]
    #[must_use]
    pub const fn is_code(self) -> bool {
        self.is_app() && self.ar & ar::CODE != 0
    }

    /// Whether this is a data segment.
    #[inline]
    #[must_use]
    pub const fn is_data(self) -> bool {
        self.is_app() && self.ar & ar::CODE == 0
    }

    /// Whether a data segment may be written, or a code segment read.
    #[inline]
    #[must_use]
    pub const fn rw(self) -> bool {
        self.ar & ar::RW != 0
    }

    /// Whether a code segment is conforming — reachable from a *less*
    /// privileged level without changing privilege.
    #[inline]
    #[must_use]
    pub const fn conforming(self) -> bool {
        self.is_code() && self.ar & ar::DC != 0
    }

    /// Whether a data segment expands downward, as a stack does.
    #[inline]
    #[must_use]
    pub const fn expand_down(self) -> bool {
        self.is_data() && self.ar & ar::DC != 0
    }

    /// The `D`/`B` bit: a code segment's default operand size, or a stack
    /// segment's pointer width.
    #[inline]
    #[must_use]
    pub const fn big(self) -> bool {
        self.ar & ar::DB != 0
    }

    /// The `L` bit: this code segment runs in 64-bit mode rather than
    /// compatibility mode.
    ///
    /// `L` and `D` together are how long mode's two submodes are selected, and
    /// `L = 1` with `D = 1` is architecturally invalid — there is no
    /// "64-bit mode with 32-bit defaults", because the defaults *are* the
    /// difference. Loading such a descriptor into `CS` is `#GP`.
    #[inline]
    #[must_use]
    pub const fn long(self) -> bool {
        self.ar & ar::L != 0
    }

    /// The system-descriptor type, meaningful only when [`SegReg::is_app`] is
    /// false.
    #[inline]
    #[must_use]
    pub const fn sys_type(self) -> u8 {
        ((self.ar >> 8) & 0xf) as u8
    }

    /// Whether a segment may be read at all.
    ///
    /// Every data segment may; a code segment only if its readable bit is set.
    #[inline]
    #[must_use]
    pub const fn readable(self) -> bool {
        if self.is_code() {
            self.rw()
        } else {
            self.is_data()
        }
    }

    /// Whether a segment may be written.
    ///
    /// Never through a code segment, whatever its readable bit says — which is
    /// the whole point of having one.
    #[inline]
    #[must_use]
    pub const fn writable(self) -> bool {
        self.is_data() && self.rw()
    }

    /// Whether an offset of `size` bytes starting at `offset` lies inside the
    /// segment.
    ///
    /// Three cases, and the third is the one people get wrong. An ordinary
    /// segment covers `0..=limit`. An expand-down segment covers
    /// `limit+1..=0xffff` (or `..=0xffffffff` when `B` is set), because a
    /// stack grows toward zero and its limit says how far down it may go.
    /// And a zero-size access — which nothing generates here, but a
    /// `size == 0` caller would — must not wrap the addition into success.
    #[must_use]
    pub const fn in_bounds(self, offset: u64, size: u64) -> bool {
        if size == 0 {
            return true;
        }
        let last = match offset.checked_add(size - 1) {
            Some(last) => last,
            None => return false,
        };
        // A limit is thirty-two bits wide however wide the offset is, so
        // an offset above 4 GiB is outside every segment. In 64-bit mode
        // limits are not checked at all and the caller does not get here.
        if last > 0xffff_ffff {
            return false;
        }
        let limit = self.limit as u64;
        if self.expand_down() {
            let top: u64 = if self.big() { 0xffff_ffff } else { 0xffff };
            offset > limit && last <= top
        } else {
            last <= limit
        }
    }
}

/// The linear address a segment base and an offset make **outside 64-bit
/// mode**: their sum, truncated to thirty-two bits.
///
/// A based segment with a 4 GiB limit reaches the bottom of the address space
/// from the top of it — which is not a corner: every 32-bit thread-local
/// access below the thread pointer is `gs:` with an offset of `0xfffffffc` or
/// so, on a base somewhere in the middle of the address space. The sum
/// carries out of bit 31 and the carry is discarded. *Intel SDM* volume 3A
/// §5.1.1: "legacy protected mode cannot produce linear addresses larger than
/// 32 bits", and of the other sub-mode this function serves, "Compatibility
/// mode. This sub-mode uses only 32-bit linear addresses. In this sub-mode,
/// 4-level paging and 5-level paging treat bits 63:32 of such an address as
/// all 0."
///
/// Keeping the carry was invisible with 32-bit paging, whose walk never looks
/// above bit 31, and wrong everywhere else: with paging off the access left
/// for a physical address above 4 GiB that nothing answers, and in
/// compatibility mode the four-level walk indexed its top two tables with the
/// carry and found another page or none.
#[inline]
#[must_use]
pub const fn linear32(base: u64, offset: u64) -> u64 {
    base.wrapping_add(offset) & 0xffff_ffff
}

/// A descriptor table register: `GDTR` and `IDTR`, which have a base and a
/// limit and no selector at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TableReg {
    /// The linear address of the table's first byte.
    pub base: u64,
    /// The table's limit, inclusive: one less than its size in bytes.
    pub limit: u32,
}

/// A raw descriptor, as eight bytes in a table.
///
/// Kept as the two doublewords rather than unpacked, because half the
/// instructions that touch one (`LAR`, `LSL`, `SGDT`) want the raw bits back
/// and the packing is the architecture's, not ours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawDesc {
    /// Bytes 0-3: the low half of the limit and the low half of the base.
    pub low: u32,
    /// Bytes 4-7: the rest of the base, the access rights, and the top nibble
    /// of the limit.
    pub high: u32,
    /// Bytes 8-11 of a **sixteen-byte** system descriptor: the top half of a
    /// base or of a gate's offset. Zero for the eight-byte form.
    ///
    /// Long mode did not widen code and data descriptors at all — they have no
    /// base and no limit there — but it doubled every *system* descriptor, so
    /// an `LDT`, a task state segment and every interrupt gate are sixteen
    /// bytes with the extra address in this doubleword. A table therefore
    /// holds two sizes of entry at once, which is why the reader has to know
    /// which kind it is looking for before it reads.
    pub upper: u32,
}

impl RawDesc {
    /// The base address, reassembled from its three pieces.
    ///
    /// Three pieces because the 80286 had a 24-bit base in one contiguous
    /// field and the 386 had to find sixteen more bits somewhere that a 286
    /// descriptor left zero.
    #[must_use]
    pub const fn base(self) -> u32 {
        (self.low >> 16) | ((self.high & 0xff) << 16) | (self.high & 0xff00_0000)
    }

    /// The limit, expanded by the granularity bit and inclusive.
    ///
    /// When `G` is set the limit counts 4 KiB pages, and the low twelve bits
    /// of the resulting byte limit are **ones**, not zeroes: a granular limit
    /// of 0 covers the first 4096 bytes, not one byte. That is why `G` with a
    /// limit of `0xfffff` reaches exactly 4 GiB.
    #[must_use]
    pub const fn limit(self) -> u32 {
        let raw = (self.low & 0xffff) | (self.high & 0x000f_0000);
        if self.high & ar::GRANULAR != 0 {
            (raw << 12) | 0xfff
        } else {
            raw
        }
    }

    /// The access-rights bits this core keeps.
    #[must_use]
    pub const fn ar(self) -> u32 {
        self.high & ar::MASK
    }

    /// The descriptor privilege level.
    #[must_use]
    pub const fn dpl(self) -> u8 {
        ((self.high & ar::DPL) >> ar::DPL_SHIFT) as u8
    }

    /// Whether the present bit is set.
    #[must_use]
    pub const fn present(self) -> bool {
        self.high & ar::PRESENT != 0
    }

    /// Whether this is a code or data descriptor.
    #[must_use]
    pub const fn is_app(self) -> bool {
        self.high & ar::S != 0
    }

    /// The four-bit type field.
    #[must_use]
    pub const fn kind(self) -> u8 {
        ((self.high >> 8) & 0xf) as u8
    }

    /// The base address including a sixteen-byte descriptor's upper half.
    #[must_use]
    pub const fn base64(self) -> u64 {
        (self.base() as u64) | ((self.upper as u64) << 32)
    }

    /// This descriptor as a loaded segment register.
    #[must_use]
    pub const fn to_seg(self, selector: u16) -> SegReg {
        SegReg {
            selector,
            base: self.base64(),
            limit: self.limit(),
            ar: self.ar(),
        }
    }

    // -- Gates --------------------------------------------------------------
    //
    // A gate reuses the same eight bytes for something else entirely: a
    // selector and a 32-bit offset, split around the access-rights byte.

    /// A gate's target selector.
    #[must_use]
    pub const fn gate_selector(self) -> u16 {
        (self.low >> 16) as u16
    }

    /// A gate's target offset, both halves.
    #[must_use]
    pub const fn gate_offset(self) -> u32 {
        (self.low & 0xffff) | (self.high & 0xffff_0000)
    }

    /// A gate's target offset including a sixteen-byte gate's upper half.
    #[must_use]
    pub const fn gate_offset64(self) -> u64 {
        (self.gate_offset() as u64) | ((self.upper as u64) << 32)
    }

    /// How many doublewords a call gate copies from the old stack to the new.
    ///
    /// Zero in long mode: a 64-bit call gate has no parameter count, because
    /// the field it lived in became the interrupt-stack-table index and
    /// arguments go in registers anyway.
    #[must_use]
    pub const fn gate_argc(self) -> u8 {
        (self.high & 0x1f) as u8
    }

    /// A 64-bit interrupt gate's interrupt-stack-table index, 0 to 7.
    ///
    /// Zero means "use the stack the privilege change selects", which is the
    /// 32-bit behaviour; one to seven name an unconditional stack in the task
    /// state segment, which is what makes a double-fault handler able to run
    /// after the kernel stack itself has gone bad (*Intel SDM* volume 3
    /// §6.14.5).
    #[must_use]
    pub const fn gate_ist(self) -> u8 {
        (self.high & 0x7) as u8
    }
}

// ---------------------------------------------------------------------------
// CR0
// ---------------------------------------------------------------------------

/// The bits of `CR0`.
pub mod cr0 {
    /// Protection enable. Setting it enters protected mode.
    pub const PE: u32 = 1 << 0;
    /// Math present: a coprocessor is installed.
    pub const MP: u32 = 1 << 1;
    /// Emulation: coprocessor instructions raise #NM instead of executing.
    pub const EM: u32 = 1 << 2;
    /// Task switched: the next coprocessor instruction raises #NM so the
    /// operating system can save the floating-point state lazily.
    pub const TS: u32 = 1 << 3;
    /// Extension type: on a 386, whether the coprocessor is a 387 or a 287.
    /// Hard-wired to one on a 486.
    pub const ET: u32 = 1 << 4;
    /// Numeric error (80486): report coprocessor errors as #MF rather than
    /// through the `FERR`/`IGNNE` pins.
    pub const NE: u32 = 1 << 5;
    /// Write protect (80486): supervisor writes obey the page tables'
    /// read-only bit, which is what copy-on-write in kernel space needs.
    pub const WP: u32 = 1 << 16;
    /// Alignment mask (80486).
    pub const AM: u32 = 1 << 18;
    /// Not write-through (80486 cache control).
    pub const NW: u32 = 1 << 29;
    /// Cache disable (80486).
    pub const CD: u32 = 1 << 30;
    /// Paging enable.
    pub const PG: u32 = 1 << 31;

    /// The bits `LMSW` may write: it reaches only the low four, and it can
    /// set `PE` but famously cannot clear it.
    pub const MSW: u32 = PE | MP | EM | TS;

    /// The bits an 80386 has storage for.
    pub const VALID_386: u32 = PE | MP | EM | TS | ET | PG;

    /// The bits an 80486 has storage for.
    pub const VALID_486: u32 = VALID_386 | NE | WP | AM | NW | CD;
}

/// The bits of `CR4` this core models.
///
/// `CR4` is where the post-486 extensions are switched on one at a time, which
/// makes it the register a lattice is actually visible in: a guest sets `PAE`
/// and the paging mode changes underneath it without anything else moving.
///
/// *Intel SDM* volume 3 §2.5.
pub mod cr4 {
    /// Virtual-8086 mode extensions. Storage only — no virtual-8086 mode is
    /// modelled.
    pub const VME: u64 = 1 << 0;
    /// Protected-mode virtual interrupts. Storage only.
    pub const PVI: u64 = 1 << 1;
    /// Time-stamp disable: `RDTSC` becomes privileged outside ring 0.
    pub const TSD: u64 = 1 << 2;
    /// Debugging extensions. Storage only.
    pub const DE: u64 = 1 << 3;
    /// Page size extension: 4 MiB pages in a two-level walk.
    pub const PSE: u64 = 1 << 4;
    /// Physical address extension: 64-bit entries and a third level.
    pub const PAE: u64 = 1 << 5;
    /// Machine check enable. Storage only.
    pub const MCE: u64 = 1 << 6;
    /// Page global enable: the global bit in a page-table entry.
    pub const PGE: u64 = 1 << 7;
    /// Performance-counter enable. Storage only.
    pub const PCE: u64 = 1 << 8;
    /// `FXSAVE`/`FXRSTOR` and the SSE state.
    ///
    /// **Storage only, deliberately.** The bit exists because an operating
    /// system writes it before it will use SSE and reads it back to check;
    /// modelling the bit and not the arithmetic is the honest half, and the
    /// `CPUID` feature bits that would invite a guest to use it are clear.
    pub const OSFXSR: u64 = 1 << 9;
    /// Unmasked SIMD floating-point exceptions. Storage only, same reason.
    pub const OSXMMEXCPT: u64 = 1 << 10;
    /// The operating system manages processor state with the XSAVE feature
    /// set: `XGETBV`, `XSETBV` and the `XSAVE` family are `#UD` without it,
    /// and `CPUID` leaf 1's `OSXSAVE` bit reads it back live.
    ///
    /// Settable only on a part with [`Features::xsave`](crate::Features::xsave)
    /// — a write that sets it on any other is `#GP(0)` (*Intel SDM* volume 3
    /// §2.5 and §2.6), because an operating system reads the bit back through
    /// `CPUID` and would otherwise be told it has enabled something that does
    /// not exist.
    pub const OSXSAVE: u64 = 1 << 18;
    /// `RDFSBASE`, `RDGSBASE`, `WRFSBASE` and `WRGSBASE` are enabled: without
    /// it they raise `#UD` even on a part that has them. Settable only on a
    /// part with [`Features::fsgsbase`](crate::Features::fsgsbase),
    /// for `OSXSAVE`'s reason.
    pub const FSGSBASE: u64 = 1 << 16;
}

/// The fields of `DR7`, the debug control register (*Intel SDM* volume 3
/// §17.2.4).
///
/// Four breakpoints, each with a local and a global enable in the low byte —
/// `L0 G0 L1 G1 …` — and a four-bit field from bit 16 up: `R/Wn`, the
/// condition, then `LENn`, the length. The local enables differ from the
/// global ones only in being cleared by a hardware task switch
/// (`Exec::switch_task`); either one arms a breakpoint.
pub mod dr7 {
    /// Every enable bit, local and global, of all four breakpoints.
    pub const ENABLES: u64 = 0xff;
    /// The four local enables, `L0`-`L3`: the ones a task switch clears.
    pub const LOCAL: u64 = 0x55;
    /// `GD`, general detect: a `MOV` to or from any debug register raises a
    /// `#DB` fault with `DR6.BD` set instead of executing, and entering the
    /// `#DB` handler clears this bit so the handler may use them.
    pub const GD: u64 = 1 << 13;
    /// `R/Wn = 00`: break on executing the instruction at the address.
    pub const EXECUTE: u8 = 0b00;
    /// `R/Wn = 01`: break on a data write.
    pub const WRITE: u8 = 0b01;
    /// `R/Wn = 10`: with `CR4.DE`, break on an I/O read or write of the port
    /// the address names; without it, undefined, and here nothing.
    pub const IO: u8 = 0b10;
    /// `R/Wn = 11`: break on a data read or write, not a fetch.
    pub const ACCESS: u8 = 0b11;

    /// Whether breakpoint `n` is enabled, locally or globally.
    #[inline]
    #[must_use]
    pub const fn enabled(dr7: u64, n: usize) -> bool {
        dr7 & (0b11 << (2 * n)) != 0
    }

    /// Breakpoint `n`'s `R/Wn` field.
    #[inline]
    #[must_use]
    pub const fn rw(dr7: u64, n: usize) -> u8 {
        ((dr7 >> (16 + 4 * n)) & 0b11) as u8
    }

    /// How many bytes breakpoint `n` covers: `LENn` of `00`, `01`, `10` and
    /// `11` is 1, 2, 8 and 4 bytes. Eight is the 64-bit encoding, and the
    /// SDM leaves it undefined outside long mode; it means eight here
    /// everywhere.
    #[inline]
    #[must_use]
    pub const fn len(dr7: u64, n: usize) -> u64 {
        match (dr7 >> (18 + 4 * n)) & 0b11 {
            0b00 => 1,
            0b01 => 2,
            0b10 => 8,
            _ => 4,
        }
    }
}

/// The bits of `DR6`, the debug status register, that the processor sets
/// (*Intel SDM* volume 3 §17.2.3). It never clears any of them but
/// `B0`-`B3`; a handler that wants a clean slate writes it.
pub mod dr6 {
    /// `B0`-`B3`: which breakpoints' conditions were met.
    pub const B_ALL: u32 = 0xf;
    /// `BD`: the exception is general detect — the instruction about to run
    /// accesses a debug register while `DR7.GD` is set.
    pub const BD: u32 = 1 << 13;
    /// `BS`: the exception was a single step (`EFLAGS.TF`).
    pub const BS: u32 = 1 << 14;
}

/// The bits of `XCR0`, the extended control register that says which state
/// components the XSAVE feature set manages.
///
/// The bit number *is* the state-component number: bit 0 is the x87 state,
/// bit 1 the SSE state, bit 2 the upper halves of the `YMM` registers, and so
/// on through the AVX-512 and supervisor components. Only the ones this core
/// has are named here. *Intel SDM* volume 1 §13.1 and §13.3.
pub mod xcr0 {
    /// State component 0: the x87 unit. Architecturally always set — `XSETBV`
    /// refuses a value with it clear.
    pub const X87: u64 = 1 << 0;
    /// State component 1: the `XMM` registers. (`MXCSR` belongs to it too,
    /// with the twist the `XSAVE` instruction pages spell out: it is saved
    /// when either this bit or [`AVX`] is requested.)
    pub const SSE: u64 = 1 << 1;
    /// State component 2: the upper 128 bits of the sixteen `YMM` registers.
    /// Named so the `XSETBV` rule that it needs [`SSE`] can be written down;
    /// no part here has it yet, so setting it is `#GP(0)`.
    pub const AVX: u64 = 1 << 2;
    /// What a processor reset leaves in `XCR0`: the x87 state alone.
    pub const RESET: u64 = X87;
}

/// The bits of `IA32_EFER`, the register long mode is armed from.
///
/// *AMD64 Architecture Programmer's Manual* volume 2 §3.1.7, and *Intel SDM*
/// volume 3 §2.2.1.
pub mod efer {
    /// `SYSCALL`/`SYSRET` enable.
    pub const SCE: u64 = 1 << 0;
    /// Long mode **enable**: software sets this to arm long mode.
    pub const LME: u64 = 1 << 8;
    /// Long mode **active**: the *processor* sets this when paging is enabled
    /// with `LME` on, and clears it when paging goes away.
    ///
    /// The two-bit dance is the whole of the mode transition: software cannot
    /// write `LMA`, and reading it back is how a guest knows it is in long
    /// mode rather than merely having asked to be.
    pub const LMA: u64 = 1 << 10;
    /// No-execute enable: bit 63 of a page-table entry stops being reserved.
    pub const NXE: u64 = 1 << 11;

    /// The bits software may write. `LMA` is conspicuously not among them.
    pub const WRITABLE: u64 = SCE | LME | NXE;
}

/// The addresses of the model-specific registers this core implements.
///
/// A short list on purpose: an unimplemented `RDMSR` raises `#GP`, which is
/// what hardware does for an address it does not have and what lets a guest
/// probe. Inventing a zero for every address is how an emulator convinces a
/// kernel that a feature exists.
pub mod msr {
    /// `IA32_TIME_STAMP_COUNTER`, the counter `RDTSC` reads.
    ///
    /// *Intel SDM* volume 4 Table 2-2, and volume 3 §17.17 for the counter
    /// itself.
    pub const TSC: u32 = 0x10;
    /// `IA32_BIOS_SIGN_ID`: the revision of the microcode update in force.
    ///
    /// *Intel SDM* volume 3 §10.11.2. Software reads it by the ritual that
    /// section prescribes -- write zero, execute `CPUID` leaf 1, read the high
    /// doubleword -- and this core answers **zero**, which is what a processor
    /// running with no update loaded reports. That is a fact rather than a
    /// stand-in: nothing here loads microcode, and there is no revision.
    pub const BIOS_SIGN_ID: u32 = 0x8b;
    /// `IA32_PLATFORM_ID`: which of eight platforms this processor is for.
    ///
    /// *Intel SDM* volume 4 Table 2-2 and volume 3 §10.11.1. **Read-only** —
    /// bits 52:50 hold the identifier and every other bit is reserved — and a
    /// `WRMSR` to it falls through to `#GP(0)` with every other address this
    /// core does not write.
    ///
    /// Zero, and for the same reason [`BIOS_SIGN_ID`] is: the identifier
    /// exists so that software can pick the microcode update built for its
    /// socket out of a container holding several, by matching the bit this
    /// field selects against an update's processor-flags mask. Nothing here
    /// loads microcode, so there is one platform and it is the first.
    ///
    /// It is modelled because a firmware that has been told `GenuineIntel` by
    /// `CPUID` is entitled to read it. EDK II's `AsmReadMsr64 (0x17)` is where
    /// `q35-uefi` stopped once its exception handler worked at all, and a
    /// `#GP` for an architectural Intel register on a core claiming to be an
    /// Intel part is this core being wrong rather than the firmware.
    pub const PLATFORM_ID: u32 = 0x17;
    /// `IA32_APIC_BASE`: the local APIC's enable bit, its bootstrap-processor
    /// flag, and the physical address of its register page.
    ///
    /// *Intel SDM* volume 3A §10.4.4 and volume 4 Table 2-2. The one register
    /// here whose state does not live in this core: see
    /// [`apic_base`](super::apic_base) and
    /// [`LocalController`](rsemu_core::wire::LocalController).
    pub const APIC_BASE: u32 = 0x1b;
    /// `IA32_MISC_ENABLE`: the architectural feature-control register.
    ///
    /// *Intel SDM* volume 4 Table 2-2. Present on every Intel part from the P6
    /// family on, which is why it is gated on
    /// [`Features::msr`](super::super::Features::msr) rather than on anything
    /// finer: this core has no bit that says "P6 or later", and every part it
    /// can be configured as that has model-specific registers at all also has
    /// this one.
    ///
    /// It is modelled because a 64-bit Linux reads it *before it has an
    /// interrupt descriptor table* -- the decompressor's processor check
    /// clears the execute-disable lock through it -- so a `#GP` for an
    /// unimplemented address becomes a triple fault with no output at all.
    pub const MISC_ENABLE: u32 = 0x1a0;
    /// `IA32_MTRRCAP`: how many memory-type range registers there are and
    /// which kinds.
    ///
    /// Read-only, and a `WRMSR` to it raises `#GP(0)`. See [`super::mtrr`] for
    /// what this core reports and why the ranges are stored rather than obeyed.
    pub const MTRRCAP: u32 = 0xfe;
    /// `IA32_MTRR_PHYSBASE0`. The variable ranges are base/mask **pairs** at
    /// consecutive addresses, so range `n` is at `0x200 + 2n` and `0x201 + 2n`.
    pub const MTRR_PHYSBASE0: u32 = 0x200;
    /// One past the last variable-range register, `IA32_MTRR_PHYSMASK7`.
    pub const MTRR_PHYS_END: u32 = MTRR_PHYSBASE0 + 2 * super::mtrr::VCNT;
    /// `IA32_MTRR_FIX64K_00000`: eight types for the first 512 KiB.
    pub const MTRR_FIX64K: u32 = 0x250;
    /// `IA32_MTRR_FIX16K_80000` and `_A0000`.
    pub const MTRR_FIX16K: u32 = 0x258;
    /// `IA32_MTRR_FIX4K_C0000` through `_F8000`: eight registers.
    pub const MTRR_FIX4K: u32 = 0x268;
    /// `IA32_MTRR_DEF_TYPE`: the type outside every range, and the two enables.
    pub const MTRR_DEF_TYPE: u32 = 0x2ff;
    /// `IA32_EFER`.
    pub const EFER: u32 = 0xc000_0080;
    /// `IA32_STAR`.
    pub const STAR: u32 = 0xc000_0081;
    /// `IA32_LSTAR`.
    pub const LSTAR: u32 = 0xc000_0082;
    /// `IA32_CSTAR`.
    pub const CSTAR: u32 = 0xc000_0083;
    /// `IA32_FMASK`.
    pub const SFMASK: u32 = 0xc000_0084;
    /// `IA32_FS_BASE`.
    pub const FS_BASE: u32 = 0xc000_0100;
    /// `IA32_TSC_AUX`: the doubleword `RDTSCP` returns in `ECX` beside the
    /// counter — an operating system keeps its processor number here. Its
    /// upper half is reserved. Exists on a part with
    /// [`Features::rdtscp`](crate::Features::rdtscp).
    pub const TSC_AUX: u32 = 0xc000_0103;
    /// `IA32_GS_BASE`.
    pub const GS_BASE: u32 = 0xc000_0101;
    /// `IA32_KERNEL_GS_BASE`.
    pub const KERNEL_GS_BASE: u32 = 0xc000_0102;
}

/// The fields of [`msr::APIC_BASE`].
///
/// *Intel SDM* volume 3A §10.4.4, figure "IA32_APIC_BASE MSR".
pub mod apic_base {
    /// Bit 8: this processor is the bootstrap processor.
    ///
    /// Read-only. Which processor came out of the power-up arbitration first
    /// is not something software gets to change afterwards, and a `WRMSR` that
    /// tried would be rewriting history rather than hardware.
    pub const BSP: u64 = 1 << 8;
    /// Bit 10: x2APIC mode. Not implemented — its register set is a different
    /// interface, not a flag — so a write that sets it raises `#GP`.
    pub const X2APIC: u64 = 1 << 10;
    /// Bit 11: the global enable. Clearing it makes the local APIC transparent,
    /// with `LINT0` becoming the processor's `INTR` and `LINT1` its `NMI`
    /// (SDM Vol 3A §10.4.3).
    pub const ENABLE: u64 = 1 << 11;
    /// Bits 12 up to the physical address width, which is the 40 bits `CPUID`
    /// leaf `8000_0008` reports here: the register page's physical address.
    ///
    /// **Reported, not obeyed.** Moving the window is a retopology of the
    /// address space, and a device does not get to do that to itself — a
    /// machine file's `map` places the page. A guest that writes a different
    /// base reads it back and finds the registers where they were.
    pub const BASE: u64 = 0x0000_00ff_ffff_f000;

    /// The bits a `WRMSR` may set. Everything else is reserved, and a reserved
    /// bit written raises `#GP(0)` rather than being dropped.
    pub const WRITABLE: u64 = ENABLE | BASE;
}

/// The fields of [`msr::MISC_ENABLE`] this core implements.
///
/// Two of the several the *Intel SDM* defines, and the rest are refused rather
/// than stored: a bit that controls a feature this core does not have would be
/// a knob connected to nothing, and a guest that set one and believed it is
/// what `ROADMAP.md` §0 asks emulators not to do.
pub mod misc_enable {
    /// Bit 0: fast-strings enable -- whether `REP MOVS` and `REP STOS` use the
    /// processor's wide-move path.
    ///
    /// Set out of reset, which is what every part it exists on comes up with,
    /// and stored rather than obeyed: this core's string operations move a
    /// byte at a time whatever it says, and the *result* is identical either
    /// way. Only the timing differs, and this core's timing is documented
    /// rather than measured (see the module docs).
    pub const FAST_STRINGS: u64 = 1 << 0;
    /// Bit 34: execute-disable lock -- when set, `CPUID` stops reporting the
    /// no-execute page bit.
    ///
    /// Obeyed, and it is the reason this register is modelled at all: firmware
    /// on some parts sets it, and an operating system clears it before it
    /// looks for `NX`.
    pub const XD_DISABLE: u64 = 1 << 34;

    /// What this core comes out of reset with.
    pub const RESET: u64 = FAST_STRINGS;

    /// The bits a `WRMSR` may set; anything else raises `#GP(0)`, as it does
    /// for the reserved bits of [`super::apic_base`].
    pub const WRITABLE: u64 = FAST_STRINGS | XD_DISABLE;
}

/// The memory-type range registers: what this core reports, and what it does
/// with what a guest writes.
///
/// **Every long-mode part has these.** They are not an extension a machine
/// description can plausibly leave out: the `MTRR` bit in `CPUID` leaf 1 has
/// been set on every processor since the Pentium Pro, and firmware and
/// operating systems both assume them. Linux is the concrete case — with the
/// bit clear it reports `MTRRs disabled (not available)`, `pmd_set_huge` then
/// refuses every 2 MiB mapping "due to MTRR override", and a kernel built with
/// `CONFIG_DEBUG_VM_PGTABLE` warns twice on the way past. So
/// [`Features::mtrr`](super::Features::mtrr) is part of the `x86-64` preset,
/// and a part configured without it is one a machine file asked for.
///
/// # Stored and reported, not obeyed — and why that is honest here
///
/// [`misc_enable`]'s rule is that a bit controlling a feature this core does
/// not have must be refused rather than stored, because a guest that sets one
/// and believes it has been misled. A memory *type* is the case where storing
/// is the whole truth rather than a shortcut, and the argument is worth writing
/// down rather than assumed:
///
/// * A type says what the **cache** may do — combine writes, defer them,
///   speculate a read, reorder against a neighbouring access.
/// * This core has no cache. Every load and every store is one bus transaction,
///   made in program order, reaching the device or the RAM immediately.
/// * That behaviour satisfies `UC`, the strongest type, and `UC` is a legal
///   implementation of every weaker one: `WB` permits a write to reach memory
///   immediately, `WC` permits writes not to be combined, `WT` and `WP` are
///   both stricter than they need to be here.
///
/// So the registers are architectural state that round-trips a snapshot, the
/// reserved bits and the invalid types are refused exactly as hardware refuses
/// them — which is what lets a guest probe — and no guest can construct an
/// experiment that distinguishes the answer this core gives from a processor
/// whose caches are all disabled. Add a cache model and these stop being
/// storage; until then they are not a knob connected to nothing, they are a
/// knob whose every setting the machine already honours.
///
/// *Intel SDM* volume 3A §12.11 ("Memory Type Range Registers"), tables 12-8
/// through 12-10, and volume 4 Table 2-2 for the addresses.
pub mod mtrr {
    /// How many variable ranges this core has: the architectural maximum a
    /// `VCNT` field can name in one nibble's worth of use, and what every part
    /// since the Pentium Pro reports.
    pub const VCNT: u32 = 8;

    /// [`msr::MTRRCAP`](super::msr::MTRRCAP)'s value.
    ///
    /// `VCNT` = 8, `FIX` (bit 8) set because the eleven fixed-range registers
    /// are implemented, `WC` (bit 10) set because write-combining is one of
    /// the types a range may name, and `SMRR` (bit 11) clear because system
    /// management mode is not implemented and a range that guarded it would
    /// guard nothing.
    pub const CAP: u64 = (VCNT as u64) | FIX | WC;

    /// Bit 8 of [`CAP`]: the fixed-range registers exist.
    pub const FIX: u64 = 1 << 8;
    /// Bit 10 of [`CAP`]: write-combining is an available type.
    pub const WC: u64 = 1 << 10;

    /// Bit 10 of [`msr::MTRR_DEF_TYPE`](super::msr::MTRR_DEF_TYPE): the
    /// fixed-range registers are consulted.
    pub const DEF_FE: u64 = 1 << 10;
    /// Bit 11: the whole mechanism is enabled. Clear out of reset, which is
    /// what makes everything uncacheable until firmware has programmed the
    /// ranges.
    pub const DEF_E: u64 = 1 << 11;
    /// The bits of `IA32_MTRR_DEF_TYPE` outside the type field. Anything else
    /// is reserved and a write that sets one raises `#GP(0)`.
    pub const DEF_WRITABLE: u64 = DEF_FE | DEF_E | 0xff;

    /// Bit 11 of a `PHYSMASK` register: this range is in use.
    pub const MASK_VALID: u64 = 1 << 11;

    /// The physical-address field of a `PHYSBASE` or `PHYSMASK` register.
    ///
    /// Bits 12 up to the physical address width, which `CPUID` leaf
    /// `8000_0008` reports as 40 here. A write that sets a bit above it raises
    /// `#GP(0)`, which is how software discovers the width if it did not ask.
    pub const PHYS_FIELD: u64 = 0x0000_00ff_ffff_f000;

    /// How many fixed-range registers there are: one 64 KiB, two 16 KiB and
    /// eight 4 KiB, covering the first megabyte between them.
    pub const FIXED_COUNT: usize = 11;

    /// Whether `ty` is one of the five memory types the architecture defines.
    ///
    /// 2 and 3 are reserved and so is everything above 6; a `WRMSR` naming one
    /// raises `#GP(0)` rather than storing it. That refusal is load-bearing: it
    /// is how software finds out what a processor supports (*Intel SDM* volume
    /// 3A table 12-8).
    #[must_use]
    pub const fn valid_type(ty: u8) -> bool {
        matches!(ty, 0 | 1 | 4 | 5 | 6)
    }
}

/// Whether an address is canonical: bits 63-48 must all equal bit 47.
///
/// The rule that keeps a 64-bit address space from quietly becoming a 64-bit
/// *pointer* space — software cannot store a tag in the top bits and expect
/// the processor to ignore it, which is exactly what it was invented to
/// prevent. A non-canonical address raises `#GP(0)`, or `#SS(0)` through the
/// stack segment, *before* any translation is attempted.
///
/// *Intel SDM* volume 1 §3.3.7.1.
#[inline]
#[must_use]
pub const fn canonical(addr: u64) -> bool {
    // Sign-extend bit 47 and compare. Written as a shift pair rather than a
    // mask so that widening the implemented linear address to 57 bits later is
    // one constant.
    ((addr << 16) as i64 >> 16) as u64 == addr
}

/// A code segment about to be cached in `CS`, with the privilege level the
/// processor will be *running at* written into the cached `DPL`.
///
/// The privilege level is processor state rather than a property of the
/// descriptor, and the cached descriptor is where the processor keeps it —
/// which is why [`Exec::cpl`](super::exec) reads it from here. Writing the
/// level rather than the table's `DPL` is the difference that matters for a
/// **conforming** code segment: a transfer to one does not change privilege,
/// so its `DPL` is at or below the level the caller keeps running at (*Intel
/// SDM* Vol 3A §5.8.1.2), and caching the table's value would hand a ring-3
/// caller ring 0.
///
/// Every other cached field is the descriptor's own.
#[must_use]
const fn running_at(seg: SegReg, cpl: u8) -> SegReg {
    SegReg {
        ar: (seg.ar & !ar::DPL) | (((cpl & 3) as u32) << ar::DPL_SHIFT),
        ..seg
    }
}

/// A segment register as a **virtual-8086** task holds one.
///
/// No descriptor is read: the base is `selector << 4` and the limit is 64 KiB,
/// which is an 8086's arithmetic and is the whole point of the mode (*Intel
/// SDM* Vol 3A §20.2.2). The access rights are a real-mode segment's with
/// `DPL` 3, because a virtual-8086 task runs at privilege 3 (§20.2.4) and this
/// is where [`Exec::cpl`](super::exec) keeps the level.
#[must_use]
const fn v86_seg(selector: u16, code: bool) -> SegReg {
    let rights = if code { ar::REAL_CODE } else { ar::REAL_DATA };
    SegReg {
        selector,
        base: (selector as u64) << 4,
        limit: 0xffff,
        ar: rights | (3 << ar::DPL_SHIFT),
    }
}

/// The system-register file: everything that is architectural state but is not
/// a general register.
///
/// One struct rather than fields scattered through the execution state,
/// because a task switch replaces almost all of it at once and a snapshot has
/// to write all of it in a fixed order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sys {
    /// The six segment registers with their cached descriptors, indexed by
    /// [`seg::ES`] through [`seg::GS`].
    pub segs: [SegReg; seg::COUNT],
    /// The global descriptor table register.
    pub gdtr: TableReg,
    /// The interrupt descriptor table register. In real mode this is the
    /// vector table's base and limit — which is why `LIDT` can move the
    /// vectors of a real-mode 386 and cannot move an 8086's.
    pub idtr: TableReg,
    /// The local descriptor table register: a selector plus its descriptor.
    pub ldtr: SegReg,
    /// The task register: the current task state segment.
    pub task: SegReg,
    /// Control register 0.
    pub cr0: u32,
    /// Control register 2: the linear address of the last page fault.
    pub cr2: u64,
    /// Control register 3: the top page table's physical base, plus its
    /// low-bit flags on later parts.
    pub cr3: u64,
    /// Control register 4: the extension enables, `PAE` among them.
    ///
    /// Present in the struct on every part and writable only where
    /// [`Features::cr4`](super::Features::cr4) says so — the register file
    /// has one shape, and which parts of it exist is a property of the
    /// instance rather than of the type (`ROADMAP.md` §6.1.1).
    pub cr4: u64,
    /// The extended feature enable register, `IA32_EFER`.
    ///
    /// A model-specific register rather than a control register, which is
    /// how long mode came to be armed by a `WRMSR` and entered by a write
    /// to `CR0`.
    pub efer: u64,
    /// `IA32_MISC_ENABLE`: the architectural feature-control register.
    ///
    /// Here beside `efer` for the reason `efer` is here: it is a
    /// model-specific register whose state belongs to the processor. See
    /// [`misc_enable`] for the two bits that mean anything.
    pub misc_enable: u64,
    /// `IA32_FS_BASE`: the base `FS` uses in 64-bit mode.
    pub fs_base: u64,
    /// `IA32_GS_BASE`: the base `GS` uses in 64-bit mode.
    pub gs_base: u64,
    /// `IA32_KERNEL_GS_BASE`: the base `SWAPGS` exchanges `GS` with.
    pub kernel_gs_base: u64,
    /// `IA32_STAR`: the selectors `SYSCALL` and `SYSRET` load.
    pub star: u64,
    /// `IA32_LSTAR`: the 64-bit entry point `SYSCALL` jumps to.
    pub lstar: u64,
    /// `IA32_CSTAR`: the entry point a `SYSCALL` from compatibility mode
    /// jumps to.
    pub cstar: u64,
    /// `IA32_FMASK`: the flags `SYSCALL` clears.
    pub sfmask: u64,
    /// `XCR0`: which state components the XSAVE feature set manages. See
    /// [`xcr0`] for its bits.
    ///
    /// Here rather than with the floating-point state because it is a
    /// *control* register — written only at `CPL` 0 by `XSETBV`, and part of
    /// what a reset puts back — and it has the value [`xcr0::RESET`] on every
    /// part, including those without the feature, where nothing can read it.
    pub xcr0: u64,
    /// The eight variable memory-type ranges, as base/mask **pairs** in the
    /// order the model-specific registers appear: index `2n` is range `n`'s
    /// `PHYSBASE` and `2n + 1` its `PHYSMASK`.
    ///
    /// One flat array rather than eight structs because a snapshot writes them
    /// in a fixed order and `RDMSR` indexes them by address arithmetic; a
    /// struct per range would be two orderings to keep in step. See [`mtrr`]
    /// for what is done with them.
    pub mtrr_var: [u64; 2 * mtrr::VCNT as usize],
    /// The eleven fixed memory-type ranges, in `RDMSR` address order: the one
    /// 64 KiB register, then the two 16 KiB, then the eight 4 KiB.
    pub mtrr_fix: [u64; mtrr::FIXED_COUNT],
    /// `IA32_MTRR_DEF_TYPE`: the type outside every range, plus the fixed-range
    /// enable and the global enable.
    pub mtrr_def_type: u64,
    /// The eight debug registers. `DR0`-`DR3` are addresses, `DR6` is the
    /// status and `DR7` the control word.
    pub dr: [u64; 8],
    /// The test registers. On a 386 only `TR6` and `TR7` exist, and they poke
    /// at the translation-lookaside buffer directly.
    pub test: [u32; 8],
    /// `IA32_TSC_AUX`, which `RDTSCP` reads into `ECX`. Only the low
    /// doubleword is writable.
    pub tsc_aux: u64,
}

impl Sys {
    /// The state a 386 or 486 reset leaves behind.
    ///
    /// `CS` is the interesting one: the *selector* is `f000` but the cached
    /// *base* is `ffff0000`, so `CS:EIP` of `f000:fff0` addresses physical
    /// `fffffff0` — sixteen bytes below the top of the 4 GiB space, where the
    /// ROM is. The first far jump reloads `CS` in real mode, which recomputes
    /// the base as `selector << 4` and drops the processor into the first
    /// megabyte for good. Every PC firmware image begins with that jump, and
    /// an emulator that resets to a base of `000f0000` runs the ROM's *second*
    /// copy or nothing at all.
    #[must_use]
    pub fn reset() -> Sys {
        let mut segs = [SegReg::real_data(0); seg::COUNT];
        segs[seg::CS as usize] = SegReg {
            selector: 0xf000,
            base: 0xffff_0000,
            limit: 0xffff,
            ar: ar::REAL_CODE,
        };
        Sys {
            segs,
            gdtr: TableReg { base: 0, limit: 0 },
            // The real-mode interrupt vector table: 256 entries of four bytes.
            idtr: TableReg {
                base: 0,
                limit: 0x3ff,
            },
            ldtr: SegReg::null(),
            task: SegReg::null(),
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            efer: 0,
            misc_enable: misc_enable::RESET,
            fs_base: 0,
            gs_base: 0,
            kernel_gs_base: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            sfmask: 0,
            xcr0: xcr0::RESET,
            // The variable and fixed ranges are architecturally *undefined*
            // out of reset and `IA32_MTRR_DEF_TYPE` is not: its enable bit is
            // clear, which is what makes the undefined ranges harmless and
            // makes everything uncacheable until firmware has programmed them.
            // Zero is both a legal undefined value and the reproducible one,
            // which is what a deterministic emulator needs.
            mtrr_var: [0; 2 * mtrr::VCNT as usize],
            mtrr_fix: [0; mtrr::FIXED_COUNT],
            mtrr_def_type: 0,
            dr: [0, 0, 0, 0, 0, 0, 0xffff_0ff0, 0x0000_0400],
            test: [0; 8],
            tsc_aux: 0,
        }
    }

    /// The state an 8086 has: no protection at all, and segment bases that are
    /// always the selector shifted by four.
    #[must_use]
    pub fn reset_8086() -> Sys {
        let mut sys = Sys::reset();
        sys.segs = [SegReg::real_data(0); seg::COUNT];
        sys.segs[seg::CS as usize] = SegReg::real_code(0xffff);
        sys.dr = [0; 8];
        sys
    }

    /// Whether protected mode is on.
    #[inline]
    #[must_use]
    pub const fn protected(&self) -> bool {
        self.cr0 & cr0::PE != 0
    }

    /// Whether paging is on. Paging without protection is impossible: the
    /// processor refuses to set `PG` while `PE` is clear.
    #[inline]
    #[must_use]
    pub const fn paging(&self) -> bool {
        self.cr0 & cr0::PG != 0
    }

    /// Whether long mode is **active** — `EFER.LMA`, which the processor sets
    /// when paging is enabled with `EFER.LME`.
    ///
    /// True in *both* of long mode's submodes: this says the four-level walk
    /// is in force and the 64-bit interrupt and task structures are, not that
    /// the current code segment is 64-bit. [`Sys::sixty_four`] says that.
    #[inline]
    #[must_use]
    pub const fn long_mode(&self) -> bool {
        self.efer & efer::LMA != 0
    }

    /// Whether the processor is executing in **64-bit mode** rather than
    /// compatibility mode.
    ///
    /// Long mode active *and* the current code segment's `L` bit set. The two
    /// are genuinely different processors from software's point of view — one
    /// has sixteen 64-bit registers and no segmentation, the other runs a
    /// 32-bit binary unchanged — and both are reached through the same page
    /// tables, which is the point of the design.
    ///
    /// *AMD64 Architecture Programmer's Manual* volume 2 §1.3.
    #[inline]
    #[must_use]
    pub const fn sixty_four(&self) -> bool {
        self.long_mode() && self.seg(seg::CS).long()
    }

    /// Which paging scheme is in force.
    ///
    /// The three inputs do not compose the way their names suggest: `PG`
    /// alone is the two-level walk, `PG` with `PAE` is the three-level one,
    /// and `PG` with `PAE` **and** `LMA` is the four-level one — while `PAE`
    /// without `PG` is no paging at all, however set the bit is.
    #[inline]
    #[must_use]
    pub const fn paging_mode(&self, features: super::Features) -> paging::Mode {
        if self.cr0 & cr0::PG == 0 {
            return paging::Mode::Off;
        }
        if !features.pae || self.cr4 & cr4::PAE == 0 {
            return paging::Mode::Legacy;
        }
        if self.long_mode() {
            paging::Mode::Ia32e
        } else {
            paging::Mode::Pae
        }
    }

    /// Everything a page-table walk needs, gathered in one value.
    #[must_use]
    pub fn tables(&self, features: super::Features) -> paging::Tables {
        paging::Tables {
            mode: self.paging_mode(features),
            cr3: self.cr3,
            pse: features.pse && self.cr4 & cr4::PSE != 0,
            nxe: features.nx && self.efer & efer::NXE != 0,
            wp: features.extras_486 && self.cr0 & cr0::WP != 0,
        }
    }

    /// A segment register.
    #[inline]
    #[must_use]
    pub const fn seg(&self, index: u8) -> SegReg {
        self.segs[(index as usize) % seg::COUNT]
    }

    /// A mutable segment register.
    #[inline]
    pub const fn seg_mut(&mut self, index: u8) -> &mut SegReg {
        &mut self.segs[(index as usize) % seg::COUNT]
    }
}

impl Default for Sys {
    fn default() -> Self {
        Sys::reset()
    }
}

// ---------------------------------------------------------------------------
// The task state segment
// ---------------------------------------------------------------------------

/// Byte offsets within a 32-bit task state segment.
///
/// Only the fields the architecture itself reads or writes are named; the rest
/// of the 104-byte minimum is the general register image, which is walked by
/// offset.
pub mod tss32 {
    /// The selector of the task that called this one.
    pub const BACK_LINK: u64 = 0x00;
    /// The privilege-0 stack pointer.
    pub const ESP0: u64 = 0x04;
    /// The privilege-0 stack selector.
    pub const SS0: u64 = 0x08;
    /// The page directory base for this task.
    pub const CR3: u64 = 0x1c;
    /// The saved instruction pointer.
    pub const EIP: u64 = 0x20;
    /// The saved flags.
    pub const EFLAGS: u64 = 0x24;
    /// The first of the eight saved general registers, in ModRM order.
    pub const EAX: u64 = 0x28;
    /// The first of the six saved selectors: `ES`, `CS`, `SS`, `DS`, `FS`,
    /// `GS` — which is *not* the ModRM segment order, and getting it wrong
    /// swaps the code and stack segments of every switched-to task.
    pub const ES: u64 = 0x48;
    /// The task's local descriptor table selector.
    pub const LDT: u64 = 0x60;
    /// The debug trap flag, bit 0 of the word at 0x64.
    pub const TRAP: u64 = 0x64;
    /// The offset of the I/O permission bitmap, in the halfword at 0x66.
    pub const IOMAP_BASE: u64 = 0x66;
    /// The smallest legal limit for a 32-bit TSS: the fixed area is 104 bytes
    /// and the limit is inclusive.
    pub const MIN_LIMIT: u64 = 0x67;
}

/// Where the `n`th privilege level's stack pointer and selector live in a
/// 32-bit task state segment.
///
/// `ESP0` at 4 and `SS0` at 8, then eight bytes per level.
#[must_use]
pub const fn tss32_stack(level: u8) -> (u64, u64) {
    let base = 4 + (level as u64 & 3) * 8;
    (base, base + 4)
}

/// The order the six selectors appear in a task state segment, as segment
/// register numbers.
///
/// `ES CS SS DS FS GS` — the numbering the TSS uses, which differs from the
/// ModRM numbering only in that `CS` and `ES` are not swapped. Written out so
/// the difference is visible rather than assumed.
pub const TSS_SEG_ORDER: [u8; 6] = [seg::ES, seg::CS, seg::SS, seg::DS, seg::FS, seg::GS];

// ---------------------------------------------------------------------------
// The interpreter's half: everything that touches the bus
// ---------------------------------------------------------------------------

use super::exec::{Ex, Exec, Fault, Origin, VEC_GP, VEC_NP, VEC_SS, VEC_TS, VEC_UD};
use super::flags;
use super::isa::{Fields, Op};
use rsemu_core::value::Width;

/// Byte offset of the task-priority register within a local APIC's register
/// page — *Intel SDM* volume 3A §11.4.4, table 11-1.
///
/// This is where `CR8` lives; see [`Exec::read_task_priority`].
/// `accel::state` names the same offset for the same reason and the two cannot
/// share one constant: that module is `std` and feature-gated, and `cpu/` is
/// neither.
const APIC_TPR: u64 = 0x80;

/// Where an interrupt's stack frame begins.
///
/// **In long mode the processor aligns `RSP` down to a sixteen-byte boundary
/// before it pushes anything** — *Intel SDM* volume 3A §6.14.2, "Stack Frame",
/// and *AMD64 Architecture Programmer's Manual* volume 2 §8.9.3, which say it
/// in the same words. The value *pushed* is the unaligned one, so `IRET` puts
/// the interrupted stack back exactly as it was and nothing outside the
/// handler can tell it happened.
///
/// It is not cosmetic, and a UEFI firmware is what proves it. `FXSAVE`
/// requires a sixteen-byte aligned operand and raises `#GP(0)` otherwise, and
/// EDK II's `CommonInterruptEntry` builds that operand out of `RSP` — so
/// without this the firmware's first exception handler faulted on its own
/// `FXSAVE`, took a second `#GP` for it, and recursed until the stack walked
/// off the identity map (`docs/platforms/q35-uefi.md`).
///
/// Only long mode. No 32-bit or 16-bit delivery aligns anything, and a
/// **call gate** does not either even in 64-bit mode (SDM volume 3A §5.8.5.1
/// loads `RSP` from the task state segment and leaves it alone), which is why
/// this is a function taking the mode rather than a mask applied at the one
/// place stacks are switched.
const fn aligned_frame(sp: u64, long: bool) -> u64 {
    if long { sp & !0xf } else { sp }
}

/// Which memory-type range register an `RDMSR`/`WRMSR` address names.
///
/// The whole family is decided in one place so that the read and the write
/// cannot disagree about which addresses exist: an address this returns `None`
/// for falls through to the ordinary match and ends as `#GP(0)`, which is what
/// a processor does for a register it does not have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MtrrSlot {
    /// `IA32_MTRRCAP`, read-only.
    Cap,
    /// `IA32_MTRR_DEF_TYPE`.
    DefType,
    /// A `PHYSBASE`, at index `n` of [`Sys::mtrr_var`].
    Base(usize),
    /// A `PHYSMASK`, at index `n` of [`Sys::mtrr_var`].
    Mask(usize),
    /// A fixed range, at index `n` of [`Sys::mtrr_fix`].
    Fixed(usize),
}

/// Which memory-type range register `index` names, if any.
fn mtrr_index(index: u32) -> Option<MtrrSlot> {
    match index {
        msr::MTRRCAP => Some(MtrrSlot::Cap),
        msr::MTRR_DEF_TYPE => Some(MtrrSlot::DefType),
        n if (msr::MTRR_PHYSBASE0..msr::MTRR_PHYS_END).contains(&n) => {
            let slot = (n - msr::MTRR_PHYSBASE0) as usize;
            if slot.is_multiple_of(2) {
                Some(MtrrSlot::Base(slot))
            } else {
                Some(MtrrSlot::Mask(slot))
            }
        }
        // The eleven fixed ranges are at three disjoint runs of addresses, and
        // the gaps between the runs are not registers.
        msr::MTRR_FIX64K => Some(MtrrSlot::Fixed(0)),
        n if (msr::MTRR_FIX16K..msr::MTRR_FIX16K + 2).contains(&n) => {
            Some(MtrrSlot::Fixed(1 + (n - msr::MTRR_FIX16K) as usize))
        }
        n if (msr::MTRR_FIX4K..msr::MTRR_FIX4K + 8).contains(&n) => {
            Some(MtrrSlot::Fixed(3 + (n - msr::MTRR_FIX4K) as usize))
        }
        _ => None,
    }
}

impl MtrrSlot {
    /// What `RDMSR` reads back.
    fn read(self, sys: &Sys) -> u64 {
        match self {
            MtrrSlot::Cap => mtrr::CAP,
            MtrrSlot::DefType => sys.mtrr_def_type,
            MtrrSlot::Base(n) | MtrrSlot::Mask(n) => sys.mtrr_var[n],
            MtrrSlot::Fixed(n) => sys.mtrr_fix[n],
        }
    }

    /// What `WRMSR` accepts.
    ///
    /// Every refusal here is one hardware makes, and each is what lets a guest
    /// *probe* rather than believe: a reserved bit accepted is a feature a
    /// kernel thinks it turned on, and a physical-address bit above the
    /// implemented width accepted is a range it thinks it covered.
    ///
    /// # Errors
    ///
    /// `#GP(0)` for a write to the read-only capability register, for a
    /// reserved bit, for an address bit past the 40 `CPUID` leaf `8000_0008`
    /// reports, and for a memory type the architecture does not define.
    fn write(self, sys: &mut Sys, value: u64) -> Ex<()> {
        match self {
            // Read-only: how many ranges a processor has is not something
            // software gets to change.
            MtrrSlot::Cap => Err(Fault::gp(0)),
            MtrrSlot::DefType => {
                if value & !mtrr::DEF_WRITABLE != 0 || !mtrr::valid_type(value as u8) {
                    return Err(Fault::gp(0));
                }
                sys.mtrr_def_type = value;
                Ok(())
            }
            MtrrSlot::Base(n) => {
                // Bits 7:0 are the type and bits 12 up are the base. The eight
                // bits between them are reserved, and so is everything above
                // the physical address width.
                if value & !(mtrr::PHYS_FIELD | 0xff) != 0 || !mtrr::valid_type(value as u8) {
                    return Err(Fault::gp(0));
                }
                sys.mtrr_var[n] = value;
                Ok(())
            }
            MtrrSlot::Mask(n) => {
                if value & !(mtrr::PHYS_FIELD | mtrr::MASK_VALID) != 0 {
                    return Err(Fault::gp(0));
                }
                sys.mtrr_var[n] = value;
                Ok(())
            }
            MtrrSlot::Fixed(n) => {
                // Eight independent types in one register, and *every* one of
                // them has to be legal: a write with one bad byte is refused
                // whole rather than storing the seven good ones.
                for byte in value.to_le_bytes() {
                    if !mtrr::valid_type(byte) {
                        return Err(Fault::gp(0));
                    }
                }
                sys.mtrr_fix[n] = value;
                Ok(())
            }
        }
    }
}

/// Which way a task switch was entered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SwitchKind {
    /// An `IRET` following the back link out of a nested task.
    Return,
}

impl Exec<'_> {
    /// Refuse an instruction that only exists in protected mode.
    ///
    /// `SLDT`, `STR`, `LLDT`, `LTR`, `LAR`, `LSL`, `VERR`, `VERW` and `ARPL`
    /// are all `#UD` in real mode — not no-ops, and not silently useful.
    ///
    /// **And in virtual-8086 mode**, which is protected mode with `EFLAGS.VM`
    /// set and is nonetheless an 8086 as far as these nine are concerned.
    /// *Intel SDM* volume 2 says so once per instruction, under "Virtual-8086
    /// Mode Exceptions": "#UD The ARPL instruction is not recognized in
    /// virtual-8086 mode", and the same sentence for `SLDT`, `STR`, `LLDT`,
    /// `LTR`, `VERR` and `VERW`; "#UD The LAR instruction cannot be executed
    /// in virtual-8086 mode", and the same for `LSL`. A virtual-8086 monitor
    /// can rely on it: `63` is a one-byte trap into the monitor that costs
    /// the task no opcode it could have used.
    pub(super) fn require_protected(&self) -> Ex<()> {
        if self.protected() && !self.v86() {
            Ok(())
        } else {
            Err(Fault::bare(VEC_UD))
        }
    }

    /// Refuse an instruction a program at this privilege level may not run.
    pub(super) fn require_ring0(&self) -> Ex<()> {
        if self.protected() && self.cpl() != 0 {
            Err(Fault::gp(0))
        } else {
            Ok(())
        }
    }

    /// Which vector a fault against this segment register raises.
    ///
    /// Anything to do with the stack segment is `#SS`, everything else is
    /// `#GP`. The distinction is not cosmetic: an operating system's `#SS`
    /// handler runs on a known-good stack precisely because the fault it
    /// handles says the current one is unusable.
    const fn seg_fault_vector(sr: u8) -> u8 {
        if sr == seg::SS { VEC_SS } else { VEC_GP }
    }

    /// Turn a `segment:offset` pair into a linear address, checking the
    /// segment's limit and its access rights on the way.
    #[inline]
    pub(super) fn seg_linear(&mut self, sr: u8, offset: u64, size: u64, write: bool) -> Ex<u64> {
        let s = self.state.sys.seg(sr);
        let vector = Self::seg_fault_vector(sr);
        if self.sixty_four() {
            // 64-bit mode has no segmentation worth the name: `CS`, `DS`,
            // `ES` and `SS` are treated as having a base of zero and no limit,
            // and their present and type bits are not consulted either. `FS`
            // and `GS` survive, with a base that comes from an MSR rather than
            // from a descriptor — which is why they are the two every 64-bit
            // ABI puts thread-local storage behind.
            //
            // What replaces the limit check is the canonical check: the
            // address must be a sign-extension of bit 47, and it is `#GP(0)`
            // — or `#SS(0)` through the stack — if it is not. *Intel SDM*
            // volume 3 §3.4.4 and volume 1 §3.3.7.1.
            let base = match sr {
                seg::FS => self.state.sys.fs_base,
                seg::GS => self.state.sys.gs_base,
                _ => 0,
            };
            let lin = base.wrapping_add(offset);
            if !canonical(lin) {
                return Err(Fault::coded(vector, 0));
            }
            return Ok(lin);
        }
        // A virtual-8086 task gets an 8086's segmentation and an 8086's
        // protection, which is none: the type and access-rights checks are not
        // made at all (*Intel SDM* Vol 3A §20.2.2), so a program may write
        // through `CS` the way a `.COM` file patches its own code. The limit
        // check below stays, because the offset still may not leave the 64 KiB
        // window, and paging still applies underneath.
        if self.protected() && !self.v86() {
            // A null selector leaves the register unusable rather than
            // pointing at address zero, and using it is a fault — which is
            // what makes clearing `DS` on the way to user mode a safety
            // measure rather than a formality.
            if !s.present() {
                return Err(Fault::coded(vector, 0));
            }
            if write && !s.writable() {
                return Err(Fault::coded(vector, 0));
            }
            if !write && !s.readable() {
                return Err(Fault::coded(vector, 0));
            }
        }
        if !s.in_bounds(offset, size) {
            return Err(Fault::coded(vector, 0));
        }
        Ok(linear32(s.base, offset))
    }

    // -- Descriptor tables ---------------------------------------------

    /// Read the eight bytes a selector names.
    ///
    /// The error code of every fault this raises is the selector with its
    /// bottom two bits cleared, which is what a handler needs to identify the
    /// descriptor without the caller's requested privilege level in the way.
    pub(super) fn descriptor(&mut self, selector: u16, vector: u8) -> Ex<RawDesc> {
        let sel = Selector(selector);
        let table = if sel.is_ldt() {
            let ldtr = self.state.sys.ldtr;
            if !ldtr.present() {
                return Err(Fault::coded(vector, u32::from(selector & 0xfffc)));
            }
            TableReg {
                base: ldtr.base,
                limit: ldtr.limit,
            }
        } else {
            self.state.sys.gdtr
        };
        if sel.offset() + 7 > table.limit {
            return Err(Fault::coded(vector, u32::from(selector & 0xfffc)));
        }
        let addr = table.base.wrapping_add(u64::from(sel.offset()));
        let low = self.sys_read32(addr)?;
        let high = self.sys_read32(addr.wrapping_add(4))?;
        // In long mode a **system** descriptor is sixteen bytes: the extra
        // doubleword carries the top half of the base. A code or data
        // descriptor stays eight, because it has no base to widen. Which kind
        // this is is the `S` bit, so the second half can only be read once the
        // first has been.
        let system = high & ar::S == 0;
        let upper = if self.state.sys.long_mode() && system {
            if sel.offset() + 15 > table.limit {
                return Err(Fault::coded(vector, u32::from(selector & 0xfffc)));
            }
            self.sys_read32(addr.wrapping_add(8))?
        } else {
            0
        };
        Ok(RawDesc { low, high, upper })
    }

    /// Set a descriptor's accessed bit, as loading a selector does.
    ///
    /// Software can see this: a kernel that watches the bit knows which
    /// segments a task has touched. Skipping the write when the bit is already
    /// set is what hardware does and keeps a read-only descriptor table from
    /// being written on every load.
    fn mark_accessed(&mut self, selector: u16, desc: RawDesc) -> Ex<()> {
        if desc.high & ar::ACCESSED != 0 {
            return Ok(());
        }
        let sel = Selector(selector);
        let table = if sel.is_ldt() {
            let ldtr = self.state.sys.ldtr;
            TableReg {
                base: ldtr.base,
                limit: ldtr.limit,
            }
        } else {
            self.state.sys.gdtr
        };
        let addr = table
            .base
            .wrapping_add(u64::from(sel.offset()))
            .wrapping_add(4);
        self.sys_write32(addr, desc.high | ar::ACCESSED)
    }

    /// Rewrite a system descriptor's type field, as marking a task state
    /// segment busy or available does.
    fn set_sys_type(&mut self, selector: u16, kind: u8) -> Ex<()> {
        let sel = Selector(selector);
        let table = self.state.sys.gdtr;
        let addr = table
            .base
            .wrapping_add(u64::from(sel.offset()))
            .wrapping_add(4);
        let high = self.sys_read32(addr)?;
        let updated = (high & !0x0000_0f00) | (u32::from(kind) << 8);
        self.sys_write32(addr, updated)
    }

    // -- Loading a segment register ------------------------------------

    /// Load one of `DS`, `ES`, `FS`, `GS` or `SS`.
    ///
    /// `CS` never comes through here: the only way to change the code segment
    /// is a control transfer, which has its own checks and its own faults.
    ///
    /// # `FS`, `GS` and their base registers
    ///
    /// On a long-mode part the hidden base of `FS` and of `GS` *is*
    /// `IA32_FS_BASE` and `IA32_GS_BASE` — one register with two ways in —
    /// so a selector load moves the model-specific register too (*Intel SDM*
    /// volume 3A §3.4.4, "Segment Loading Instructions in IA-32e Mode"):
    /// "Normal segment loads (MOV to Sreg and POP Sreg) into FS and GS load a
    /// standard 32-bit base value in the hidden portion of the segment
    /// register. The base address bits above the standard 32 bits are cleared
    /// to 0", and "The hidden descriptor register fields for FS.base and
    /// GS.base are physically mapped to MSRs".
    ///
    /// [`Sys::fs_base`] and [`Sys::gs_base`] are what a 64-bit access adds, so
    /// a load that left them alone gave `mov fs, ax` no effect at all in
    /// 64-bit mode: the next `fs:` access still used whatever `WRMSR` had last
    /// written. A **null** selector is the one load that leaves them — what
    /// that does to the base differs between vendors, and keeping it is what
    /// an operating system that zeroes the selector and *then* writes the
    /// base register is unaffected by.
    pub(super) fn load_segment(&mut self, index: u8, selector: u16) -> Ex<()> {
        self.load_segment_cache(index, selector)?;
        self.sync_long_base(index);
        Ok(())
    }

    /// Carry a freshly loaded `FS` or `GS` descriptor-cache base across to
    /// [`Sys::fs_base`] / [`Sys::gs_base`] — the second half of
    /// [`Exec::load_segment`], for the paths that fill the cache without
    /// going through it.
    fn sync_long_base(&mut self, index: u8) {
        if self.cfg.features.long && matches!(index, seg::FS | seg::GS) {
            let loaded = self.state.sys.seg(index);
            // In protected mode a null selector marks the register unusable
            // and is skipped; in real and virtual-8086 mode zero is an
            // ordinary segment value with a base of zero.
            if loaded.present() || !self.protected() || self.v86() {
                let base = loaded.base & 0xffff_ffff;
                if index == seg::FS {
                    self.state.sys.fs_base = base;
                } else {
                    self.state.sys.gs_base = base;
                }
            }
        }
    }

    /// [`Exec::load_segment`] as far as the descriptor cache.
    fn load_segment_cache(&mut self, index: u8, selector: u16) -> Ex<()> {
        if index >= seg::COUNT as u8 {
            return Err(Fault::bare(VEC_UD));
        }
        if self.v86() {
            // A virtual-8086 task's segment registers are an 8086's: the
            // value written is shifted, the limit is 64 KiB, and no descriptor
            // table is consulted (*Intel SDM* Vol 3A §20.2.2). Unlike real
            // mode this does **not** keep whatever was cached — there is no
            // unreal mode inside a virtual-8086 task, because the mode was
            // entered from protected mode and the caches were reloaded then.
            *self.state.sys.seg_mut(index) = v86_seg(selector, index == seg::CS);
            self.state.regs.set_segment(index, selector);
            if index == seg::SS {
                self.state.int_shadow = true;
            }
            return Ok(());
        }
        if !self.protected() {
            // Real mode recomputes the base and **leaves the limit and the
            // access rights alone**. That is not a shortcut: it is what makes
            // "unreal mode" work on real silicon, and firmware relies on it to
            // reach memory above 1 MiB without leaving real mode.
            let cached = self.state.sys.seg(index);
            let entry = self.state.sys.seg_mut(index);
            entry.selector = selector;
            entry.base = u64::from(selector) << 4;
            if !cached.present() {
                // Nothing valid was ever loaded here; give it the real-mode
                // defaults rather than a zero limit that would fault at once.
                entry.limit = 0xffff;
                entry.ar = ar::REAL_DATA;
            }
            self.state.regs.set_segment(index, selector);
            if index == seg::SS {
                self.state.int_shadow = true;
            }
            return Ok(());
        }

        let sel = Selector(selector);
        let cpl = self.cpl();
        if index == seg::SS {
            // The stack is the one segment that may not be null, must be
            // writable, and must be at exactly the current privilege level.
            if sel.is_null() {
                // Except in 64-bit mode below ring 3, where it may: `SS` has
                // no base and no limit there, and what the selector is kept
                // for is its privilege level (*Intel SDM* volume 3 §5.4.1,
                // "NULL Segment Selector Checking"). The first thing a 64-bit
                // Linux does after its long jump is load all six segment
                // registers with zero, so a core that refuses this one takes a
                // `#GP` with no interrupt descriptor table loaded — which is a
                // triple fault, ten instructions into the kernel, with nothing
                // printed. The same rule the long-mode `IRET` below already
                // follows for a null stack selector popped off the frame.
                if self.state.sys.sixty_four() && cpl != 3 {
                    *self.state.sys.seg_mut(index) = SegReg {
                        selector,
                        base: 0,
                        limit: 0,
                        ar: ar::PRESENT | ar::S | ar::RW | ar::ACCESSED,
                    };
                    self.state.regs.ss = selector;
                    self.state.int_shadow = true;
                    return Ok(());
                }
                return Err(Fault::gp(0));
            }
            let desc = self.descriptor(selector, VEC_GP)?;
            if !desc.is_app()
                || desc.high & ar::CODE != 0
                || desc.high & ar::RW == 0
                || sel.rpl() != cpl
                || desc.dpl() != cpl
            {
                return Err(Fault::gp(u32::from(selector & 0xfffc)));
            }
            if !desc.present() {
                return Err(Fault::coded(VEC_SS, u32::from(selector & 0xfffc)));
            }
            self.mark_accessed(selector, desc)?;
            *self.state.sys.seg_mut(index) = desc.to_seg(selector);
            self.state.regs.ss = selector;
            // Every write to `SS` inhibits interrupts for one instruction,
            // whichever encoding did it, so that `mov ss,ax` / `mov esp,ebx`
            // cannot be split by an interrupt landing on a half-changed stack.
            self.state.int_shadow = true;
            return Ok(());
        }

        if sel.is_null() {
            // Legal, and the register becomes unusable rather than pointing
            // anywhere. Using it afterwards is `#GP(0)`.
            *self.state.sys.seg_mut(index) = SegReg::null();
            self.state.regs.set_segment(index, selector);
            return Ok(());
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        let readable_code = desc.is_app() && desc.high & ar::CODE != 0 && desc.high & ar::RW != 0;
        let data = desc.is_app() && desc.high & ar::CODE == 0;
        if !(readable_code || data) {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        // A conforming code segment is reachable from anywhere; everything
        // else has to be at least as privileged as both the caller and the
        // selector's own request.
        let conforming = desc.high & (ar::CODE | ar::DC) == (ar::CODE | ar::DC);
        if !conforming {
            let effective = if cpl > sel.rpl() { cpl } else { sel.rpl() };
            if effective > desc.dpl() {
                return Err(Fault::gp(u32::from(selector & 0xfffc)));
            }
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }
        self.mark_accessed(selector, desc)?;
        *self.state.sys.seg_mut(index) = desc.to_seg(selector);
        self.state.regs.set_segment(index, selector);
        Ok(())
    }

    /// Load `CS` from an already-validated descriptor, at a given privilege.
    fn commit_cs(&mut self, selector: u16, desc: RawDesc, cpl: u8) {
        let selector = Selector(selector).with_rpl(cpl).0;
        let seg = running_at(desc.to_seg(selector), cpl);
        *self.state.sys.seg_mut(seg::CS) = seg;
        self.state.regs.cs = selector;
        self.state.queue.flush();
    }

    // -- Far control transfer ------------------------------------------

    /// A far jump or call: real mode, a code segment, a call gate, a task
    /// gate, or a task state segment.
    pub(super) fn far_transfer(
        &mut self,
        selector: u16,
        offset: u64,
        is_call: bool,
        opsize: u8,
    ) -> Ex<()> {
        // A virtual-8086 task's far transfers are an 8086's, because its
        // segment registers are (*Intel SDM* Vol 3A §20.2.2) — the cached
        // rights already say privilege 3, so the base is all that moves.
        if !self.protected() || self.v86() {
            if is_call {
                let cs = self.state.regs.cs;
                let ip = self.state.regs.rip;
                // Both or neither ([`Exec::require_pushes`]).
                self.require_pushes(2 * u64::from(opsize))?;
                self.push(u64::from(cs), opsize)?;
                self.push(ip, opsize)?;
            }
            let entry = self.state.sys.seg_mut(seg::CS);
            entry.selector = selector;
            entry.base = u64::from(selector) << 4;
            if !entry.present() {
                entry.limit = 0xffff;
                entry.ar = ar::REAL_CODE;
            }
            self.state.regs.cs = selector;
            self.state.regs.rip = if opsize == 2 { offset & 0xffff } else { offset };
            self.state.queue.flush();
            return Ok(());
        }

        let sel = Selector(selector);
        if sel.is_null() {
            return Err(Fault::gp(0));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        let cpl = self.cpl();

        if desc.is_app() {
            if desc.high & ar::CODE == 0 {
                return Err(Fault::gp(u32::from(selector & 0xfffc)));
            }
            let conforming = desc.high & ar::DC != 0;
            let ok = if conforming {
                desc.dpl() <= cpl
            } else {
                desc.dpl() == cpl && sel.rpl() <= cpl
            };
            if !ok {
                return Err(Fault::gp(u32::from(selector & 0xfffc)));
            }
            if !desc.present() {
                return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
            }
            let target = desc.to_seg(selector);
            // `L = 1` with `D = 1` is an invalid combination rather than a
            // reserved one: there is no 64-bit code segment with 32-bit
            // defaults, and hardware faults rather than choosing (*AMD64
            // Architecture Programmer's Manual* volume 2 §4.8.1).
            if self.state.sys.long_mode() && target.long() && target.big() {
                return Err(Fault::gp(u32::from(selector & 0xfffc)));
            }
            // A 64-bit target has no limit to check, and the offset must be
            // canonical instead.
            if target.long() && self.state.sys.long_mode() {
                if !canonical(offset) {
                    return Err(Fault::gp(0));
                }
            } else if !target.in_bounds(offset, 1) {
                return Err(Fault::gp(0));
            }
            if is_call {
                let cs = self.state.regs.cs;
                let ip = self.state.regs.rip;
                // Both or neither ([`Exec::require_pushes`]).
                self.require_pushes(2 * u64::from(opsize))?;
                self.push(u64::from(cs), opsize)?;
                self.push(ip, opsize)?;
            }
            self.mark_accessed(selector, desc)?;
            self.commit_cs(selector, desc, cpl);
            self.state.regs.rip = offset;
            return Ok(());
        }

        // Long mode has **no hardware task switching**: type 5 does not exist
        // there, and type 9 is a table of stack pointers rather than a task's
        // saved state. Falling through to `switch_task` would load a register
        // image out of a structure that holds none.
        if self.state.sys.long_mode()
            && matches!(
                desc.kind(),
                sys_type::TASK_GATE
                    | sys_type::TSS16_AVAIL
                    | sys_type::TSS16_BUSY
                    | sys_type::TSS32_AVAIL
                    | sys_type::TSS32_BUSY
            )
        {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        match desc.kind() {
            sys_type::CALL_GATE16 | sys_type::CALL_GATE32 => {
                self.call_gate(selector, desc, is_call)
            }
            sys_type::TASK_GATE => {
                if desc.dpl() < cpl || desc.dpl() < sel.rpl() {
                    return Err(Fault::gp(u32::from(selector & 0xfffc)));
                }
                if !desc.present() {
                    return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
                }
                self.switch_task(desc.gate_selector(), is_call, None)
            }
            sys_type::TSS32_AVAIL | sys_type::TSS16_AVAIL => {
                if desc.dpl() < cpl || desc.dpl() < sel.rpl() {
                    return Err(Fault::gp(u32::from(selector & 0xfffc)));
                }
                self.switch_task(selector, is_call, None)
            }
            _ => Err(Fault::gp(u32::from(selector & 0xfffc))),
        }
    }

    /// A call or jump through a call gate, which is how a program at one
    /// privilege level enters code at a higher one.
    fn call_gate(&mut self, gate_sel: u16, gate: RawDesc, is_call: bool) -> Ex<()> {
        let cpl = self.cpl();
        let sel = Selector(gate_sel);
        if gate.dpl() < cpl || gate.dpl() < sel.rpl() {
            return Err(Fault::gp(u32::from(gate_sel & 0xfffc)));
        }
        if !gate.present() {
            return Err(Fault::coded(VEC_NP, u32::from(gate_sel & 0xfffc)));
        }
        let gate32 = gate.kind() == sys_type::CALL_GATE32;
        let size = if gate32 { 4u8 } else { 2u8 };
        let target_sel = gate.gate_selector();
        if Selector(target_sel).is_null() {
            return Err(Fault::gp(0));
        }
        let target = self.descriptor(target_sel, VEC_GP)?;
        if !target.is_app() || target.high & ar::CODE == 0 || target.dpl() > cpl {
            return Err(Fault::gp(u32::from(target_sel & 0xfffc)));
        }
        if !target.present() {
            return Err(Fault::coded(VEC_NP, u32::from(target_sel & 0xfffc)));
        }
        let conforming = target.high & ar::DC != 0;
        // A long-mode call gate is sixteen bytes with a 64-bit offset, and it
        // reuses the 32-bit gate's type — there is no separate encoding,
        // because there is no 32-bit call gate in long mode to collide with.
        let long = self.state.sys.long_mode();
        let offset = if long {
            gate.gate_offset64()
        } else if gate32 {
            u64::from(gate.gate_offset())
        } else {
            u64::from(gate.gate_offset() & 0xffff)
        };
        let size = if long { 8u8 } else { size };

        if !conforming && target.dpl() < cpl && is_call {
            // The privilege really changes, so the stack does too: the new one
            // comes out of the task state segment, and the caller's is saved
            // on it along with the parameters the gate says to copy.
            let new_cpl = target.dpl();
            let (ss_sel, new_sp) = self.tss_stack(new_cpl)?;
            let ss_desc = self.validate_stack(ss_sel, new_cpl)?;
            let argc = gate.gate_argc();
            let mut args = [0u64; 31];
            for (i, slot) in args.iter_mut().enumerate().take(argc as usize) {
                let off = self.sp().wrapping_add(u64::from(size) * (i as u64));
                *slot = self.read_mem(seg::SS, off, size)?;
            }
            let old_ss = self.state.regs.ss;
            let old_sp = self.sp();
            let old_cs = self.state.regs.cs;
            let old_ip = self.state.regs.rip;

            self.commit_cs(target_sel, target, new_cpl);
            *self.state.sys.seg_mut(seg::SS) = ss_desc.to_seg(ss_sel);
            self.state.regs.ss = ss_sel;
            self.set_sp(new_sp);

            // The whole frame or none of it ([`Exec::require_pushes`]).
            self.require_pushes(u64::from(size) * (4 + u64::from(argc)))?;
            self.push(u64::from(old_ss), size)?;
            self.push(old_sp, size)?;
            for i in (0..argc as usize).rev() {
                self.push(args[i], size)?;
            }
            self.push(u64::from(old_cs), size)?;
            self.push(old_ip, size)?;
            self.state.regs.rip = offset;
            return Ok(());
        }

        if is_call {
            let cs = self.state.regs.cs;
            let ip = self.state.regs.rip;
            self.require_pushes(2 * u64::from(size))?;
            self.push(u64::from(cs), size)?;
            self.push(ip, size)?;
        }
        let new_cpl = if conforming {
            cpl
        } else if target.dpl() > cpl {
            target.dpl()
        } else {
            cpl
        };
        self.commit_cs(target_sel, target, new_cpl);
        self.state.regs.rip = offset;
        Ok(())
    }

    /// The stack pointer and selector a given privilege level uses, out of the
    /// current task state segment.
    fn tss_stack(&mut self, level: u8) -> Ex<(u16, u64)> {
        let tss = self.state.sys.task;
        if !tss.present() {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        let wide =
            tss.sys_type() == sys_type::TSS32_AVAIL || tss.sys_type() == sys_type::TSS32_BUSY;
        let (esp_off, ss_off) = if wide {
            tss32_stack(level)
        } else {
            // A 286 task state segment packs the same six values into
            // halfwords starting at offset 2.
            let base = 2 + (u64::from(level) & 3) * 4;
            (base, base + 2)
        };
        if ss_off + 3 > u64::from(tss.limit) {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        let sp = if wide {
            u64::from(self.sys_read32(tss.base.wrapping_add(esp_off))?)
        } else {
            u64::from(self.sys_read16(tss.base.wrapping_add(esp_off))?)
        };
        let ss = self.sys_read16(tss.base.wrapping_add(ss_off))? as u16;
        Ok((ss, sp))
    }

    /// `RSP0`, `RSP1` or `RSP2` out of the 64-bit task state segment.
    ///
    /// The 64-bit task state segment is not a task's saved state at all — long
    /// mode dropped hardware task switching — it is a table of seven stack
    /// pointers and three privilege-level stacks, and nothing else. `RSP0` is
    /// at offset 4, and each is eight bytes (*Intel SDM* volume 3 §7.7).
    fn tss_rsp(&mut self, level: u8) -> Ex<u64> {
        let tss = self.state.sys.task;
        if !tss.present() {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        let offset = 4 + u64::from(level & 3) * 8;
        if offset + 7 > u64::from(tss.limit) {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        self.sys_read(tss.base.wrapping_add(offset), 8)
    }

    /// One of the seven interrupt-stack-table pointers.
    ///
    /// `IST1` is at offset 36, and each is eight bytes. The mechanism exists
    /// so that a handler for a fault that may have destroyed the kernel stack
    /// — `#DF`, `#NMI`, `#MC` — lands on a stack chosen by the *gate* rather
    /// than by the privilege change, which in those cases has not happened.
    fn tss_ist(&mut self, index: u8) -> Ex<u64> {
        let tss = self.state.sys.task;
        if !tss.present() || index == 0 || index > 7 {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        let offset = 36 - 8 + u64::from(index) * 8;
        if offset + 7 > u64::from(tss.limit) {
            return Err(Fault::coded(VEC_TS, u32::from(tss.selector & 0xfffc)));
        }
        self.sys_read(tss.base.wrapping_add(offset), 8)
    }

    /// Check that a selector names a stack usable at a given privilege level.
    fn validate_stack(&mut self, selector: u16, level: u8) -> Ex<RawDesc> {
        let sel = Selector(selector);
        if sel.is_null() || sel.rpl() != level {
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_TS)?;
        if !desc.is_app()
            || desc.high & ar::CODE != 0
            || desc.high & ar::RW == 0
            || desc.dpl() != level
        {
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_SS, u32::from(selector & 0xfffc)));
        }
        Ok(desc)
    }

    /// The check every far return and `IRET` makes on the instruction
    /// pointer it is about to load, against the code segment it is about to
    /// load it into.
    ///
    /// *Intel SDM* (325462-093US) volume 2, `IRET`, "Operation", in each of
    /// `RETURN-TO-SAME-PRIVILEGE-LEVEL` and `RETURN-TO-OUTER-PRIVILEGE-LEVEL`:
    /// "IF new mode != 64-Bit Mode THEN IF EIP is not within CS limit THEN
    /// #GP(0); FI; ELSE (* new mode = 64-bit mode *) IF RIP is non-canonical
    /// THEN #GP(0); FI; FI;" — and `RET`, the same two tests: "IF the return
    /// instruction pointer is not within the return code segment limit THEN
    /// #GP(0); FI; IF the return instruction pointer is not within canonical
    /// address space THEN #GP(0); FI;".
    ///
    /// It has to be made *here*, before anything is committed: the fault
    /// belongs to the returning instruction, at the privilege it was executed
    /// at, with its own `CS:IP` on the handler's frame. Left to the next
    /// fetch, the same bad pointer faults at the *destination* — after the
    /// privilege change, on the destination's stack, naming an address that
    /// was never an instruction.
    fn check_return_ip(&self, target: SegReg, ip: u64) -> Ex<()> {
        let ok = if self.state.sys.long_mode() && target.long() {
            canonical(ip)
        } else {
            target.in_bounds(ip, 1)
        };
        if ok { Ok(()) } else { Err(Fault::gp(0)) }
    }

    /// A far return.
    pub(super) fn return_far(&mut self, opsize: u8, extra: u64) -> Ex<()> {
        let ip = self.pop(opsize)?;
        let selector = self.pop(opsize)? as u16;
        if !self.protected() || self.v86() {
            let entry = self.state.sys.seg_mut(seg::CS);
            entry.selector = selector;
            entry.base = u64::from(selector) << 4;
            self.state.regs.cs = selector;
            self.state.regs.rip = if opsize == 2 { ip & 0xffff } else { ip };
            let sp = self.sp().wrapping_add(extra);
            self.set_sp(sp);
            self.state.queue.flush();
            return Ok(());
        }
        let sp = self.sp().wrapping_add(extra);
        self.set_sp(sp);

        let sel = Selector(selector);
        if sel.is_null() {
            return Err(Fault::gp(0));
        }
        let cpl = self.cpl();
        if sel.rpl() < cpl {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        if !desc.is_app() || desc.high & ar::CODE == 0 {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let conforming = desc.high & ar::DC != 0;
        let ok = if conforming {
            desc.dpl() <= sel.rpl()
        } else {
            desc.dpl() == sel.rpl()
        };
        if !ok {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }
        let ip = if opsize == 2 { ip & 0xffff } else { ip };

        if sel.rpl() > cpl {
            // Returning outward: the caller's stack comes back off this one.
            let new_sp = self.pop(opsize)?;
            let new_ss = self.pop(opsize)? as u16;
            let ss_desc = self.validate_return_stack(new_ss, sel.rpl())?;
            self.check_return_ip(desc.to_seg(selector), ip)?;
            self.commit_cs(selector, desc, sel.rpl());
            *self.state.sys.seg_mut(seg::SS) = ss_desc.to_seg(new_ss);
            self.state.regs.ss = new_ss;
            self.set_sp(new_sp.wrapping_add(extra));
            self.state.regs.rip = ip;
            self.drop_privileged_segments(sel.rpl());
            return Ok(());
        }
        self.check_return_ip(desc.to_seg(selector), ip)?;
        self.commit_cs(selector, desc, cpl);
        self.state.regs.rip = ip;
        Ok(())
    }

    /// The stack check a far return makes, which faults as `#GP`/`#SS` rather
    /// than `#TS` because no task state segment was involved.
    fn validate_return_stack(&mut self, selector: u16, level: u8) -> Ex<RawDesc> {
        let sel = Selector(selector);
        if sel.is_null() || sel.rpl() != level {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        if !desc.is_app()
            || desc.high & ar::CODE != 0
            || desc.high & ar::RW == 0
            || desc.dpl() != level
        {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_SS, u32::from(selector & 0xfffc)));
        }
        Ok(desc)
    }

    /// After returning to a less privileged level, discard any data segment
    /// the new level may not use.
    ///
    /// Without this a program could keep a privileged selector across a return
    /// and read kernel memory with it — the "stale selector" hole the
    /// architecture closes here rather than at the point of use.
    fn drop_privileged_segments(&mut self, cpl: u8) {
        for index in [seg::ES, seg::DS, seg::FS, seg::GS] {
            let s = self.state.sys.seg(index);
            if !s.present() {
                continue;
            }
            let conforming = s.is_code() && s.ar & ar::DC != 0;
            if !conforming && s.dpl() < cpl {
                *self.state.sys.seg_mut(index) = SegReg::null();
                self.state.regs.set_segment(index, 0);
            }
        }
    }

    /// `IRET`, which is a far return that also restores the flags — or, with
    /// `NT` set, a task switch back to the caller.
    pub(super) fn iret(&mut self, opsize: u8) -> Ex<()> {
        if !self.protected() {
            let ip = self.pop(opsize)?;
            let cs = self.pop(opsize)? as u16;
            let fl = self.pop(opsize)?;
            let entry = self.state.sys.seg_mut(seg::CS);
            entry.selector = cs;
            entry.base = u64::from(cs) << 4;
            self.state.regs.cs = cs;
            self.state.regs.rip = if opsize == 2 { ip & 0xffff } else { ip };
            let kept: u32 = if opsize == 2 { 0xffff_0000 } else { 0 };
            let old = self.state.regs.eflags;
            self.set_flags((fl as u32 & !kept) | (old & kept));
            self.state.queue.flush();
            return Ok(());
        }
        if self.v86() {
            // Inside the task. `IRET` is one of the six instructions
            // virtual-8086 mode makes `IOPL`-sensitive (*Intel SDM* Vol 3A
            // §20.2.7): at `IOPL` 3 it is the 8086's, and below that it is
            // `#GP(0)` so that the monitor emulates it and can see what the
            // task was doing.
            if self.state.regs.iopl() != 3 {
                return Err(Fault::gp(0));
            }
            let ip = self.pop(opsize)?;
            let cs = self.pop(opsize)? as u16;
            let fl = self.pop(opsize)? as u32;
            *self.state.sys.seg_mut(seg::CS) = v86_seg(cs, true);
            self.state.regs.cs = cs;
            self.state.regs.rip = u64::from(ip as u16);
            // `VM` and `IOPL` are the monitor's, not the task's; the task may
            // not leave the mode or raise its own privilege by returning.
            let mut keep = flags::VM | flags::IOPL;
            if opsize == 2 {
                keep |= 0xffff_0000;
            }
            let old = self.state.regs.eflags;
            self.set_flags((fl & !keep) | (old & keep));
            self.state.queue.flush();
            return Ok(());
        }
        if self.flag(flags::NT) {
            // Long mode has no hardware task switching, so it has no nested
            // task to return to either, and the task state segment there
            // holds no back link — offset zero is reserved. *Intel SDM*
            // volume 2, `IRET`, "Operation": "IA-32e-MODE: IF NT = 1 THEN
            // #GP(0);", and under both "Compatibility Mode Exceptions" and
            // "64-Bit Mode Exceptions": "#GP(0) If EFLAGS.NT[bit 14] = 1."
            if self.state.sys.long_mode() {
                return Err(Fault::gp(0));
            }
            // A nested task returns to whoever called it, named by the back
            // link at offset zero of the current task state segment.
            let tss = self.state.sys.task;
            let back = self.sys_read16(tss.base)? as u16;
            return self.switch_task(back, false, Some(SwitchKind::Return));
        }

        let ip = self.pop(opsize)?;
        let selector = self.pop(opsize)? as u16;
        let fl = self.pop(opsize)?;
        let cpl = self.cpl();
        // The way *into* virtual-8086 mode, and the only way there is: an
        // `IRET` executed at privilege 0 off a frame whose flags image has
        // `VM` set (*Intel SDM* Vol 3A §20.2.1, and Vol 2A's `IRET`
        // pseudocode, `RETURN-TO-VIRTUAL-8086-MODE`). The popped selector is
        // an 8086 segment rather than a selector, so this has to be decided
        // before anything looks it up in a descriptor table — which is what a
        // core without the mode does, and it answers `#GP` with the segment
        // value as the error code.
        if cpl == 0 && opsize == 4 && !self.state.sys.long_mode() && fl as u32 & flags::VM != 0 {
            return self.enter_v86(ip, selector, fl as u32);
        }
        let sel = Selector(selector);
        if sel.is_null() {
            return Err(Fault::gp(0));
        }
        if sel.rpl() < cpl {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        if !desc.is_app() || desc.high & ar::CODE == 0 {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let conforming = desc.high & ar::DC != 0;
        let ok = if conforming {
            desc.dpl() <= sel.rpl()
        } else {
            desc.dpl() == sel.rpl()
        };
        if !ok {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }

        // In 64-bit mode `IRET` **always** pops `SS:RSP`, because the
        // interrupt always pushed it. That is the difference that breaks a
        // 32-bit `IRET` reused unchanged: the frame is five words, not three,
        // and popping three leaves the stack two deep in the wrong place.
        //
        // **64-bit mode, not long mode.** An `IRET` executed by a 32-bit code
        // segment under `EFER.LMA` is the legacy instruction and pops the
        // stack only when it returns outward (*Intel SDM* volume 2, `IRET`,
        // "Operation", `IA-32e-MODE`: "IF CS.RPL > CPL THEN GOTO
        // RETURN-TO-OUTER-PRIVILEGE-LEVEL; ELSE IF instruction began in
        // 64-Bit Mode THEN ... ESP := Pop(); SS := Pop();"). Asking `LMA`
        // here made a same-privilege `IRETD` in compatibility mode eat two
        // more doublewords and load `SS` from whatever the second was.
        let long = self.sixty_four();
        let outward = sel.rpl() > cpl;
        let ip = match opsize {
            2 => ip & 0xffff,
            4 => ip & 0xffff_ffff,
            _ => ip,
        };
        if long || outward {
            let new_sp = self.pop(opsize)?;
            let new_ss = self.pop(opsize)? as u16;
            let new_cpl = sel.rpl();
            // Everything that can fault comes before the first commit: a
            // fault rolls the register file back, not the descriptor caches,
            // so a `CS` committed ahead of a refused stack segment would
            // deliver that fault at the *new* privilege level.
            let ss = if long && Selector(new_ss).is_null() {
                // Returning to 64-bit code with a null stack selector is
                // legal: `SS` has no base or limit there, and the selector is
                // kept only for its privilege level.
                SegReg {
                    selector: new_ss,
                    base: 0,
                    limit: 0,
                    ar: ar::PRESENT | ar::S | ar::RW | ar::ACCESSED,
                }
            } else {
                self.validate_return_stack(new_ss, new_cpl)?.to_seg(new_ss)
            };
            self.check_return_ip(desc.to_seg(selector), ip)?;
            self.commit_cs(selector, desc, new_cpl);
            *self.state.sys.seg_mut(seg::SS) = ss;
            self.state.regs.ss = new_ss;
            self.set_sp(new_sp);
        } else {
            self.check_return_ip(desc.to_seg(selector), ip)?;
            self.commit_cs(selector, desc, cpl);
        }
        self.state.regs.rip = ip;
        self.restore_flags(fl, cpl, opsize);
        if outward {
            self.drop_privileged_segments(sel.rpl());
        }
        Ok(())
    }

    /// Finish the `IRET` that enters virtual-8086 mode.
    ///
    /// The frame is nine doublewords where an ordinary one is three: `EIP`,
    /// `CS` and `EFLAGS` are followed by `ESP`, `SS`, `ES`, `DS`, `FS` and
    /// `GS`, because the task being resumed has an 8086's six segment
    /// registers and not one of them names a descriptor. The caller has
    /// already popped the first three and hands them across.
    ///
    /// *Intel SDM* Vol 3A §20.2.1; the order is Vol 2A's `IRET` pseudocode.
    fn enter_v86(&mut self, ip: u64, cs: u16, fl: u32) -> Ex<()> {
        let sp = self.pop(4)?;
        let ss = self.pop(4)? as u16;
        let es = self.pop(4)? as u16;
        let ds = self.pop(4)? as u16;
        let fs = self.pop(4)? as u16;
        let gs = self.pop(4)? as u16;
        // `RETURN-TO-VIRTUAL-8086-MODE` opens with "IF EIP not within CS
        // limit THEN #GP(0); FI;" (*Intel SDM* volume 2, `IRET`,
        // "Operation"), and the limit of an 8086 segment is 64 KiB. Checked
        // before the flags are written, because from there on the fault
        // would be delivered out of the task rather than to the monitor
        // that built the frame — and never truncated to sixteen bits, which
        // resumed the task somewhere the monitor did not ask for.
        if ip > 0xffff {
            return Err(Fault::gp(0));
        }
        // The flags first, because `VM` is what makes everything below an
        // 8086 load and what makes [`Exec::cpl`](super::exec) answer 3 from
        // here on. `RF` comes back with them: it is how a debug handler steps
        // over the instruction breakpoint it was entered for (*Intel SDM*
        // volume 3 §17.3.1.1, "IRETD/IRETQ ... transfer the RF image from the
        // stack to the EFLAGS register").
        self.set_flags(fl);
        *self.state.sys.seg_mut(seg::CS) = v86_seg(cs, true);
        self.state.regs.cs = cs;
        self.state.regs.rip = u64::from(ip as u16);
        for (index, selector) in [
            (seg::SS, ss),
            (seg::ES, es),
            (seg::DS, ds),
            (seg::FS, fs),
            (seg::GS, gs),
        ] {
            *self.state.sys.seg_mut(index) = v86_seg(selector, false);
            self.state.regs.set_segment(index, selector);
            // `FS` and `GS` have a second copy of their base on a part with
            // long mode, and this is a load of them like any other.
            self.sync_long_base(index);
        }
        // `ESP` in full rather than through `set_sp`: the frame carries the
        // whole register and the task's stack segment is sixteen-bit, so
        // `set_sp` would write only `SP` and drop the rest.
        self.state.regs.rsp = sp & 0xffff_ffff;
        self.state.queue.flush();
        Ok(())
    }

    /// Put the flags back after an `IRET`, keeping the fields this privilege
    /// level may not change.
    fn restore_flags(&mut self, value: u64, cpl: u8, opsize: u8) {
        let old = self.state.regs.eflags;
        let value = value as u32;
        let mut keep = flags::VM;
        if cpl > self.state.regs.iopl() {
            keep |= flags::IF;
        }
        if cpl > 0 {
            keep |= flags::IOPL;
        }
        if opsize == 2 {
            keep |= 0xffff_0000;
        }
        // `RF` is restored, not cleared: an `RF` of 1 in the frame is how a
        // debug handler resumes the instruction its breakpoint faulted on
        // without faulting again, and the processor clears it once that
        // instruction has passed the check (*Intel SDM* volume 3 §17.3.1.1;
        // `Exec::step`).
        self.set_flags((value & !keep) | (old & keep));
    }

    // -- Interrupts and gates ------------------------------------------

    /// The privilege check `INT n` makes and an exception does not.
    ///
    /// A user program may only invoke a gate whose descriptor privilege level
    /// is at least its own — which is how an operating system exposes `INT 80`
    /// to user space while keeping the rest of the table to itself.
    pub(super) fn check_software_gate(&mut self, vector: u8) -> Ex<()> {
        let stride = if self.state.sys.long_mode() { 16 } else { 8 };
        let offset = u32::from(vector) * stride;
        let idtr = self.state.sys.idtr;
        if offset + stride - 1 > idtr.limit {
            return Err(Fault::gp(u32::from(vector) * 8 + 2));
        }
        let high = self.sys_read32(idtr.base.wrapping_add(u64::from(offset)).wrapping_add(4))?;
        let dpl = ((high & ar::DPL) >> ar::DPL_SHIFT) as u8;
        if dpl < self.cpl() {
            return Err(Fault::gp(u32::from(vector) * 8 + 2));
        }
        Ok(())
    }

    /// Take an interrupt or exception.
    ///
    /// Three different sequences hide behind one name, and which one runs is
    /// the difference between a working machine and a mystery: the 8086's, a
    /// 386's in real mode, and a 386's in protected mode.
    ///
    /// Also the one place the `exc` trace channel counts: every event that
    /// enters a guest handler — on every engine, since a translated block's
    /// fault is handed to [`Exec::deliver`] and an interrupt is only ever
    /// taken at the interpreter's instruction boundary — comes through here,
    /// and an event the exit mask gives the host never does. Counted after
    /// the sequence succeeds, so a delivery that faults part way and is
    /// replaced by what it raised counts as what replaced it.
    pub(super) fn take_interrupt(
        &mut self,
        vector: u8,
        error: Option<u32>,
        origin: Origin,
    ) -> Ex<()> {
        self.state.halted = false;
        if self.legacy() {
            self.legacy_interrupt(vector)?;
        } else if self.protected() {
            self.protected_interrupt(vector, error)?;
        } else {
            self.real_interrupt(vector)?;
        }
        // Entering the debug-exception handler clears `DR7.GD`, so a handler
        // for a general-detect fault can read and write the registers the bit
        // protects (*Intel SDM* volume 3B §20.2.4). Any `#DB` the processor
        // raises enters that handler; `INT 1` is a software interrupt that
        // happens to share its vector, and is not one.
        if vector == super::exec::VEC_DEBUG && origin == Origin::Exception {
            self.state.sys.dr[7] &= !dr7::GD;
        }
        self.lines.count_event(vector, origin);
        Ok(())
    }

    /// The 8086's interrupt sequence.
    ///
    /// The order is the one the hardware traces show, and it is not the order
    /// the manual's prose suggests: **the vector is read first**, before
    /// anything is pushed. Then flags, then `CS`, then the return `IP` — and
    /// `IF` and `TF` are cleared between the flags push and the `CS` push, so
    /// the saved flags still have them.
    fn legacy_interrupt(&mut self, vector: u8) -> Ex<()> {
        let base = u32::from(vector) << 2;
        let target_ip = self.read_ivt(base);
        let target_cs = self.read_ivt(base.wrapping_add(2));

        let saved = u64::from(self.state.regs.eflags);
        self.push(saved, 2)?;
        self.set_flag(flags::IF | flags::TF, false);
        let cs = self.state.regs.cs;
        let ip = self.state.regs.rip & 0xffff;
        self.push(u64::from(cs), 2)?;
        self.push(ip, 2)?;

        self.state.regs.cs = target_cs as u16;
        self.state.regs.rip = target_ip;
        let entry = self.state.sys.seg_mut(seg::CS);
        entry.selector = target_cs as u16;
        entry.base = (target_cs & 0xffff) << 4;
        self.state.queue.flush();
        Ok(())
    }

    /// One halfword of the 8086's vector table.
    ///
    /// Read through segment zero with the 8086's own adder, so the 1 MiB wrap
    /// applies to it exactly as it does to every other access.
    fn read_ivt(&mut self, offset: u32) -> u64 {
        let low = super::linear(0, offset as u16);
        let high = super::linear(0, (offset as u16).wrapping_add(1));
        let lo = self.phys_read(low, 1);
        let hi = self.phys_read(high, 1);
        lo | (hi << 8)
    }

    /// A 386's real-mode interrupt sequence.
    ///
    /// Almost the 8086's, with one difference that matters: the vector table's
    /// position comes from `IDTR`, which `LIDT` can move. A real-mode 386 with
    /// a relocated `IDTR` is how some protected-mode monitors keep their own
    /// vectors while running real-mode code.
    fn real_interrupt(&mut self, vector: u8) -> Ex<()> {
        let offset = u32::from(vector) * 4;
        let idtr = self.state.sys.idtr;
        if offset + 3 > idtr.limit {
            return Err(Fault::gp(u32::from(vector) * 8 + 2));
        }
        let entry_addr = idtr.base.wrapping_add(u64::from(offset));
        let target_ip = u64::from(self.sys_read16(entry_addr)?);
        let target_cs = self.sys_read16(entry_addr.wrapping_add(2))? as u16;

        let saved = u64::from(self.state.regs.eflags);
        let cs = self.state.regs.cs;
        let ip = self.state.regs.rip & 0xffff;
        self.require_pushes(6)?;
        self.push(saved, 2)?;
        self.push(u64::from(cs), 2)?;
        self.push(ip, 2)?;
        self.set_flag(flags::IF | flags::TF | flags::AC | flags::RF, false);

        self.state.regs.cs = target_cs;
        self.state.regs.rip = target_ip;
        let entry = self.state.sys.seg_mut(seg::CS);
        entry.selector = target_cs;
        entry.base = u64::from(target_cs) << 4;
        self.state.queue.flush();
        Ok(())
    }

    /// The protected-mode interrupt sequence: a gate out of the interrupt
    /// descriptor table, and possibly a stack switch to go with it.
    #[allow(clippy::too_many_lines)]
    fn protected_interrupt(&mut self, vector: u8, error: Option<u32>) -> Ex<()> {
        // Long mode doubled the interrupt descriptor table's entries, so the
        // *stride* changes with the mode. An emulator that keeps eight here
        // reads the second half of the previous gate and lands somewhere
        // plausible-looking, which is the worst way for this to fail.
        let long = self.state.sys.long_mode();
        let stride: u32 = if long { 16 } else { 8 };
        let index = u32::from(vector) * stride;
        let idtr = self.state.sys.idtr;
        // The error code of a fault *about the table itself* names the entry,
        // with bit 1 set to say the interrupt descriptor table rather than the
        // global one.
        let table_error = u32::from(vector) * 8 + 2;
        if index + stride - 1 > idtr.limit {
            return Err(Fault::gp(table_error));
        }
        let addr = idtr.base.wrapping_add(u64::from(index));
        let gate = RawDesc {
            low: self.sys_read32(addr)?,
            high: self.sys_read32(addr.wrapping_add(4))?,
            upper: if long {
                self.sys_read32(addr.wrapping_add(8))?
            } else {
                0
            },
        };
        if gate.is_app() {
            return Err(Fault::gp(table_error));
        }
        let kind = gate.kind();
        if kind == sys_type::TASK_GATE && !long {
            if !gate.present() {
                return Err(Fault::coded(VEC_NP, table_error));
            }
            self.switch_task(gate.gate_selector(), true, None)?;
            if let Some(code) = error {
                self.push(u64::from(code), 4)?;
            }
            return Ok(());
        }
        let gate32 = matches!(kind, sys_type::INT_GATE32 | sys_type::TRAP_GATE32);
        let gate16 = matches!(kind, sys_type::INT_GATE16 | sys_type::TRAP_GATE16);
        // In long mode the 32-bit gate types are reused for the 64-bit gates —
        // there is no separate encoding — and the 16-bit ones are invalid.
        if !gate32 && (!gate16 || long) {
            return Err(Fault::gp(table_error));
        }
        if !gate.present() {
            return Err(Fault::coded(VEC_NP, table_error));
        }
        let interrupt_gate = matches!(kind, sys_type::INT_GATE16 | sys_type::INT_GATE32);
        let size = if long {
            8u8
        } else if gate32 {
            4u8
        } else {
            2u8
        };

        let target_sel = gate.gate_selector();
        if Selector(target_sel).is_null() {
            return Err(Fault::gp(0));
        }
        let target = self.descriptor(target_sel, VEC_GP)?;
        let cpl = self.cpl();
        if !target.is_app() || target.high & ar::CODE == 0 || target.dpl() > cpl {
            return Err(Fault::gp(u32::from(target_sel & 0xfffc)));
        }
        // Leaving a virtual-8086 task is a jump to the *monitor*, and nowhere
        // else: the gate has to be a 32-bit one and its code segment has to be
        // at privilege 0, because a handler at any other level could not build
        // the nine-doubleword frame this pushes or restore it (*Intel SDM*
        // Vol 3A §20.3.1). A 16-bit gate or a `DPL` above zero is `#GP`, which
        // is how an operating system that forgot finds out.
        let from_v86 = self.flag(flags::VM);
        if from_v86 && (!gate32 || target.dpl() != 0) {
            return Err(Fault::gp(u32::from(target_sel & 0xfffc)));
        }
        if !target.present() {
            return Err(Fault::coded(VEC_NP, u32::from(target_sel & 0xfffc)));
        }
        let conforming = target.high & ar::DC != 0;
        let offset = if long {
            gate.gate_offset64()
        } else if gate32 {
            u64::from(gate.gate_offset())
        } else {
            u64::from(gate.gate_offset() & 0xffff)
        };

        let old_flags = u64::from(self.state.regs.eflags);
        let old_cs = self.state.regs.cs;
        let old_ip = self.state.regs.rip;

        // Long mode pushes `SS:RSP` **always**, even without a privilege
        // change, and it switches stacks whenever the gate names an interrupt
        // stack table entry. Both exist so that a handler never has to trust
        // the stack it was interrupted on — the 32-bit design, which only
        // switched on a ring change, could not protect a ring-0 fault.
        let ist = if long { gate.gate_ist() } else { 0 };
        let switching = from_v86 || (!conforming && target.dpl() < cpl) || ist != 0;
        if switching {
            let new_cpl = if from_v86 {
                0
            } else if conforming {
                cpl
            } else {
                target.dpl()
            };
            let (ss_sel, new_sp) = if ist != 0 {
                (0u16, self.tss_ist(ist)?)
            } else if long {
                // A 64-bit stack switch loads a *null* `SS` with the new
                // privilege level in its selector: there is no stack
                // descriptor to validate, only `RSP0` out of the 64-bit task
                // state segment.
                (u16::from(new_cpl), self.tss_rsp(new_cpl)?)
            } else {
                self.tss_stack(new_cpl)?
            };
            let old_ss = self.state.regs.ss;
            // A virtual-8086 task's stack segment is sixteen-bit, so `sp()`
            // would give back `SP` alone; the frame carries the whole `ESP`.
            let old_sp = if from_v86 {
                self.state.regs.rsp & 0xffff_ffff
            } else {
                self.sp()
            };
            let old_data = [
                self.state.regs.gs,
                self.state.regs.fs,
                self.state.regs.ds,
                self.state.regs.es,
            ];

            // `VM` goes out before anything else, because it is what decides
            // whether the pushes below are a privilege-3 task's or the
            // monitor's — and they are the monitor's. The *saved* flags word
            // was taken above and still has the bit, which is what the
            // matching `IRET` needs to find (§20.3.1).
            if from_v86 {
                self.state.regs.eflags &= !flags::VM;
            }
            // `CS` is committed before the pushes so that the writes are made
            // at the *new* privilege level: a page marked supervisor-only is
            // exactly where a ring-0 stack lives.
            self.commit_cs(target_sel, target, new_cpl);
            if long {
                *self.state.sys.seg_mut(seg::SS) = SegReg {
                    selector: ss_sel,
                    base: 0,
                    limit: 0,
                    ar: ar::PRESENT | ar::S | ar::RW | ar::ACCESSED,
                };
            } else {
                let ss_desc = self.validate_stack(ss_sel, new_cpl)?;
                *self.state.sys.seg_mut(seg::SS) = ss_desc.to_seg(ss_sel);
            }
            self.state.regs.ss = ss_sel;
            self.set_sp(aligned_frame(new_sp, long));

            // The whole frame or none of it, the error code included
            // ([`Exec::require_pushes`]).
            let extra = u64::from(error.is_some());
            let items = if from_v86 { 9 } else { 5 } + extra;
            self.require_pushes(u64::from(size) * items)?;
            if from_v86 {
                // Four more doublewords under the ordinary five: the task's
                // data segments, which the handler cannot reach any other way
                // because they are about to be nulled. `GS`, `FS`, `DS`, `ES`,
                // in that order, so that the frame reads `ES`, `DS`, `FS`,
                // `GS` upwards from the stack pointer (§20.3.1).
                for selector in old_data {
                    self.push(u64::from(selector), 4)?;
                }
            }
            self.push(u64::from(old_ss), size)?;
            self.push(old_sp, size)?;
            self.push(old_flags, size)?;
            self.push(u64::from(old_cs), size)?;
            self.push(old_ip, size)?;
            if from_v86 {
                // And the handler starts with nothing loaded: an 8086 segment
                // value in a protected-mode data segment register would name
                // a descriptor nobody meant.
                for index in [seg::ES, seg::DS, seg::FS, seg::GS] {
                    *self.state.sys.seg_mut(index) = SegReg::null();
                    self.state.regs.set_segment(index, 0);
                }
            }
        } else if long {
            let new_cpl = if conforming {
                cpl
            } else {
                target.dpl().max(cpl)
            };
            let old_ss = self.state.regs.ss;
            let old_sp = self.sp();
            self.commit_cs(target_sel, target, new_cpl);
            self.set_sp(aligned_frame(old_sp, long));
            self.require_pushes(u64::from(size) * (5 + u64::from(error.is_some())))?;
            self.push(u64::from(old_ss), size)?;
            self.push(old_sp, size)?;
            self.push(old_flags, size)?;
            self.push(u64::from(old_cs), size)?;
            self.push(old_ip, size)?;
        } else {
            let new_cpl = if conforming {
                cpl
            } else if target.dpl() > cpl {
                target.dpl()
            } else {
                cpl
            };
            self.commit_cs(target_sel, target, new_cpl);
            self.require_pushes(u64::from(size) * (3 + u64::from(error.is_some())))?;
            self.push(old_flags, size)?;
            self.push(u64::from(old_cs), size)?;
            self.push(old_ip, size)?;
        }
        if let Some(code) = error {
            self.push(u64::from(code), size)?;
        }
        self.state.regs.rip = offset;
        // A trap gate leaves interrupts enabled — which is the whole
        // difference between the two, and why a system call goes through a
        // trap gate and a device interrupt through an interrupt gate.
        let mut clear = flags::TF | flags::NT | flags::VM | flags::RF;
        if interrupt_gate {
            clear |= flags::IF;
        }
        self.state.regs.eflags &= !clear;
        Ok(())
    }

    // -- Task switching -------------------------------------------------

    /// A task switch to the task state segment `selector` names.
    ///
    /// The three ways in differ only in what happens to the busy bit and the
    /// back link: a jump leaves no link, a call or an interrupt sets one and
    /// sets `NT`, and an `IRET` with `NT` set follows one back.
    #[allow(clippy::too_many_lines)]
    pub(super) fn switch_task(
        &mut self,
        selector: u16,
        nested: bool,
        kind: Option<SwitchKind>,
    ) -> Ex<()> {
        let returning = matches!(kind, Some(SwitchKind::Return));
        let sel = Selector(selector);
        if sel.is_null() || sel.is_ldt() {
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        if desc.is_app() {
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }
        let wide = match desc.kind() {
            sys_type::TSS32_AVAIL => true,
            sys_type::TSS32_BUSY if returning => true,
            sys_type::TSS16_AVAIL => false,
            sys_type::TSS16_BUSY if returning => false,
            _ => return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc))),
        };
        if !wide {
            // A 286 task state segment holds no `EIP`, no 32-bit registers and
            // no `CR3`, so switching to one would silently truncate the task's
            // state. Refusing is the honest answer until it is implemented.
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }
        let new_tss = desc.to_seg(selector);
        if u64::from(new_tss.limit) < tss32::MIN_LIMIT {
            return Err(Fault::coded(VEC_TS, u32::from(selector & 0xfffc)));
        }

        // 1. Save the outgoing task, if there is one.
        let outgoing = self.state.sys.task;
        if outgoing.present() {
            self.save_task_state(outgoing)?;
            if returning {
                self.set_sys_type(outgoing.selector, sys_type::TSS32_AVAIL)?;
            }
        }

        // 2. Read the incoming task's saved state.
        let base = new_tss.base;
        let cr3 = self.sys_read32(base.wrapping_add(tss32::CR3))?;
        let eip = self.sys_read32(base.wrapping_add(tss32::EIP))?;
        let eflags = self.sys_read32(base.wrapping_add(tss32::EFLAGS))?;
        let mut gpr = [0u32; 8];
        for (i, slot) in gpr.iter_mut().enumerate() {
            *slot = self.sys_read32(base.wrapping_add(tss32::EAX + 4 * i as u64))?;
        }
        let mut selectors = [0u16; 6];
        for (i, slot) in selectors.iter_mut().enumerate() {
            *slot = self.sys_read16(base.wrapping_add(tss32::ES + 4 * i as u64))? as u16;
        }
        let ldt = self.sys_read16(base.wrapping_add(tss32::LDT))? as u16;

        if !returning && nested {
            // The incoming task points back at the one it interrupted.
            let previous = u32::from(self.state.sys.task.selector);
            self.sys_write32(base, previous)?;
        }
        if !returning {
            self.set_sys_type(selector, sys_type::TSS32_BUSY)?;
        }

        // 3. Commit.
        self.state.sys.task = SegReg {
            ar: (new_tss.ar & !0x0000_0f00) | (u32::from(sys_type::TSS32_BUSY) << 8),
            ..new_tss
        };
        // A task switch always sets `TS`, so the first coprocessor instruction
        // in the new task traps and the operating system can swap the
        // floating-point state lazily.
        self.state.sys.cr0 |= cr0::TS;
        // And it clears the local breakpoint enables, `L0`-`L3`, which is the
        // whole difference between them and the global ones: a breakpoint
        // armed for one task does not follow the processor into the next
        // (*Intel SDM* volume 3B §20.2.4).
        self.state.sys.dr[7] &= !dr7::LOCAL;
        if self.state.sys.paging() {
            self.state.sys.cr3 = u64::from(cr3);
            self.state.tlb.flush();
        }

        for (i, value) in gpr.iter().enumerate() {
            self.state.regs.set_dword(i as u8, *value);
        }
        self.state.regs.rip = u64::from(eip);
        let mut flags_value = eflags;
        if !returning && nested {
            flags_value |= flags::NT;
        } else if returning {
            flags_value &= !flags::NT;
        }
        self.set_flags(flags_value);

        // 4. Reload the descriptor caches, `LDTR` first: the segment selectors
        //    may name entries in the new task's local table, which does not
        //    exist until this line runs.
        self.load_ldtr(ldt)?;
        // `CS` is loaded without the usual privilege arithmetic, because the
        // new task's privilege level is whatever its own `CS` says it is.
        let cs_sel = selectors[1];
        let cs_desc = self.descriptor(cs_sel, VEC_TS)?;
        if !cs_desc.is_app() || cs_desc.high & ar::CODE == 0 {
            return Err(Fault::coded(VEC_TS, u32::from(cs_sel & 0xfffc)));
        }
        // The new task runs at the level its own `CS` selector names, and that
        // level goes into the cached descriptor with it.
        *self.state.sys.seg_mut(seg::CS) = running_at(cs_desc.to_seg(cs_sel), (cs_sel & 3) as u8);
        self.state.regs.cs = cs_sel;
        self.state.queue.flush();

        for (i, index) in TSS_SEG_ORDER.iter().enumerate() {
            if *index == seg::CS {
                continue;
            }
            let value = selectors[i];
            if *index == seg::SS {
                let stack = self.validate_stack(value, (cs_sel & 3) as u8)?;
                *self.state.sys.seg_mut(seg::SS) = stack.to_seg(value);
                self.state.regs.ss = value;
            } else {
                self.load_segment(*index, value)?;
            }
        }
        Ok(())
    }

    /// Write the outgoing task's state into its own task state segment.
    fn save_task_state(&mut self, tss: SegReg) -> Ex<()> {
        let base = tss.base;
        let eip = self.state.regs.rip;
        self.sys_write32(base.wrapping_add(tss32::EIP), eip as u32)?;
        let eflags = self.state.regs.eflags;
        self.sys_write32(base.wrapping_add(tss32::EFLAGS), eflags)?;
        for i in 0..8u8 {
            let value = self.state.regs.dword(i);
            self.sys_write32(base.wrapping_add(tss32::EAX + 4 * u64::from(i)), value)?;
        }
        for (i, index) in TSS_SEG_ORDER.iter().enumerate() {
            let value = u32::from(self.state.regs.segment(*index));
            self.sys_write32(base.wrapping_add(tss32::ES + 4 * i as u64), value)?;
        }
        let ldt = u32::from(self.state.sys.ldtr.selector);
        self.sys_write32(base.wrapping_add(tss32::LDT), ldt)
    }

    /// Load the local descriptor table register.
    fn load_ldtr(&mut self, selector: u16) -> Ex<()> {
        let sel = Selector(selector);
        if sel.is_null() {
            self.state.sys.ldtr = SegReg::null();
            return Ok(());
        }
        if sel.is_ldt() {
            // A local descriptor table cannot live in a local descriptor
            // table; the selector has to name the global one.
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        if desc.is_app() || desc.kind() != sys_type::LDT {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }
        self.state.sys.ldtr = desc.to_seg(selector);
        Ok(())
    }

    // -- The system instructions ---------------------------------------

    /// `LGDT` and `LIDT`: six bytes of limit and base out of memory.
    pub(super) fn load_table_register(&mut self, f: &Fields) -> Ex<()> {
        self.require_ring0()?;
        if f.rm_is_register() {
            return Err(Fault::bare(VEC_UD));
        }
        let (sr, off) = self.ea();
        // In 64-bit mode the pseudo-descriptor is ten bytes, not six: the
        // base is a full linear address and there is no 16-bit form. That
        // is why the width comes from the mode rather than from `opsize`,
        // which a `66` prefix could otherwise narrow.
        let width = if self.sixty_four() { 8u8 } else { 4 };
        let (limit, base) = self.grouped(|this| {
            let limit = this.read_mem(sr, off, 2)? as u32;
            let base = this.read_mem(sr, off.wrapping_add(2), width)?;
            Ok((limit, base))
        })?;
        // With a 16-bit operand size only twenty-four bits of base are loaded,
        // which is the 286 compatibility this instruction carries. The top
        // byte is not read from somewhere else — it is discarded.
        let base = if f.opsize == 2 && !self.sixty_four() {
            base & 0x00ff_ffff
        } else {
            base
        };
        let reg = TableReg { base, limit };
        if f.insn.op == Op::LGDT {
            self.state.sys.gdtr = reg;
        } else {
            self.state.sys.idtr = reg;
        }
        Ok(())
    }

    /// `SGDT` and `SIDT`.
    pub(super) fn store_table_register(&mut self, f: &Fields) -> Ex<()> {
        if f.rm_is_register() {
            return Err(Fault::bare(VEC_UD));
        }
        let reg = if f.insn.op == Op::SGDT {
            self.state.sys.gdtr
        } else {
            self.state.sys.idtr
        };
        let (sr, off) = self.ea();
        let width = if self.sixty_four() { 8u8 } else { 4 };
        let base = if f.opsize == 2 && !self.sixty_four() {
            reg.base & 0x00ff_ffff
        } else {
            reg.base
        };
        self.require_store(sr, off, 2 + u64::from(width))?;
        self.grouped(|this| {
            this.write_mem(sr, off, 2, u64::from(reg.limit & 0xffff))?;
            this.write_mem(sr, off.wrapping_add(2), width, base)
        })
    }

    /// `LLDT` and `LTR`.
    pub(super) fn load_system_selector(&mut self, f: &Fields) -> Ex<()> {
        self.require_protected()?;
        self.require_ring0()?;
        let selector = self.read_arg(f, f.insn.dst, 2)? as u16;
        if f.insn.op == Op::LLDT {
            return self.load_ldtr(selector);
        }
        let sel = Selector(selector);
        if sel.is_null() || sel.is_ldt() {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        let desc = self.descriptor(selector, VEC_GP)?;
        // Long mode reuses type 9 for its own task state segment — a table of
        // stack pointers rather than a task's saved state — and drops the
        // 286 form entirely.
        let kinds: &[u8] = if self.state.sys.long_mode() {
            &[sys_type::TSS32_AVAIL]
        } else {
            &[sys_type::TSS16_AVAIL, sys_type::TSS32_AVAIL]
        };
        if desc.is_app() || !kinds.contains(&desc.kind()) {
            return Err(Fault::gp(u32::from(selector & 0xfffc)));
        }
        if !desc.present() {
            return Err(Fault::coded(VEC_NP, u32::from(selector & 0xfffc)));
        }
        // Loading the task register marks the segment busy, which is what
        // stops a second task from being switched into the same state.
        let busy = if desc.kind() == sys_type::TSS32_AVAIL {
            sys_type::TSS32_BUSY
        } else {
            sys_type::TSS16_BUSY
        };
        self.set_sys_type(selector, busy)?;
        self.state.sys.task = SegReg {
            ar: (desc.ar() & !0x0000_0f00) | (u32::from(busy) << 8),
            ..desc.to_seg(selector)
        };
        Ok(())
    }

    /// `LMSW`, the 286's way into protected mode.
    ///
    /// It reaches only the low four bits of `CR0`, and it famously **cannot
    /// clear `PE`**: the 286 had no way back out of protected mode at all, and
    /// the 386 kept the asymmetry so that 286 software behaves the same way.
    /// Leaving protected mode on a 386 needs `MOV CR0`.
    pub(super) fn lmsw(&mut self, f: &Fields) -> Ex<()> {
        self.require_ring0()?;
        let value = self.read_arg(f, f.insn.dst, 2)?;
        let old = self.state.sys.cr0;
        self.state.sys.cr0 = (old & !cr0::MSW) | (value as u32 & cr0::MSW) | (old & cr0::PE);
        Ok(())
    }

    /// Read a descriptor without loading it, for `LAR`, `LSL`, `VERR` and
    /// `VERW`.
    ///
    /// A selector past the end of its table is a *miss*, not a fault: that is
    /// the difference between asking and loading, and it is why these four
    /// instructions exist.
    fn probe(&mut self, selector: u16) -> Ex<Option<RawDesc>> {
        let sel = Selector(selector);
        if sel.is_null() {
            return Ok(None);
        }
        let table = if sel.is_ldt() {
            let ldtr = self.state.sys.ldtr;
            if !ldtr.present() {
                return Ok(None);
            }
            TableReg {
                base: ldtr.base,
                limit: ldtr.limit,
            }
        } else {
            self.state.sys.gdtr
        };
        if sel.offset() + 7 > table.limit {
            return Ok(None);
        }
        let addr = table.base.wrapping_add(u64::from(sel.offset()));
        let low = self.sys_read32(addr)?;
        let high = self.sys_read32(addr.wrapping_add(4))?;
        Ok(Some(RawDesc {
            low,
            high,
            upper: 0,
        }))
    }

    /// Whether a descriptor is visible from the current privilege level.
    fn descriptor_visible(&self, desc: RawDesc, sel: Selector) -> bool {
        let conforming = desc.is_app() && desc.high & (ar::CODE | ar::DC) == (ar::CODE | ar::DC);
        let effective = if self.cpl() > sel.rpl() {
            self.cpl()
        } else {
            sel.rpl()
        };
        conforming || desc.dpl() >= effective
    }

    /// `LAR` and `LSL`: ask about a descriptor without loading it.
    ///
    /// Both set `ZF` to say whether the selector is visible at all, which is
    /// the only way a program can probe a descriptor table without risking a
    /// fault.
    pub(super) fn lar_lsl(&mut self, f: &Fields) -> Ex<()> {
        self.require_protected()?;
        let selector = self.read_arg(f, f.insn.src, 2)? as u16;
        let Some(desc) = self.probe(selector)? else {
            self.set_flag(flags::ZF, false);
            return Ok(());
        };
        let visible = self.descriptor_visible(desc, Selector(selector));
        let usable = if f.insn.op == Op::LAR {
            // `LAR` refuses the descriptor types that have no meaningful
            // access-rights byte to report.
            desc.is_app()
                || matches!(
                    desc.kind(),
                    sys_type::TSS16_AVAIL
                        | sys_type::LDT
                        | sys_type::TSS16_BUSY
                        | sys_type::CALL_GATE16
                        | sys_type::TASK_GATE
                        | sys_type::TSS32_AVAIL
                        | sys_type::TSS32_BUSY
                        | sys_type::CALL_GATE32
                )
        } else {
            // `LSL` works only on segments and task state segments — a gate
            // has no limit.
            desc.is_app()
                || matches!(
                    desc.kind(),
                    sys_type::TSS16_AVAIL
                        | sys_type::LDT
                        | sys_type::TSS16_BUSY
                        | sys_type::TSS32_AVAIL
                        | sys_type::TSS32_BUSY
                )
        };
        if !visible || !usable {
            self.set_flag(flags::ZF, false);
            return Ok(());
        }
        self.set_flag(flags::ZF, true);
        let value = u64::from(if f.insn.op == Op::LAR {
            desc.ar()
        } else {
            desc.limit()
        });
        let opsize = f.opsize;
        self.write_arg(f, f.insn.dst, opsize, value)
    }

    /// `VERR` and `VERW`: can this privilege level read, or write, that
    /// segment?
    pub(super) fn verify(&mut self, f: &Fields) -> Ex<()> {
        self.require_protected()?;
        let selector = self.read_arg(f, f.insn.dst, 2)? as u16;
        let Some(desc) = self.probe(selector)? else {
            self.set_flag(flags::ZF, false);
            return Ok(());
        };
        // Whether the segment is *present* is not asked. *Intel SDM* volume
        // 2, `VERR/VERW`, "Operation": "IF SegmentDescriptor(DescriptorType)
        // = 0 (* System segment *) or (SegmentDescriptor(Type) != conforming
        // code segment) and (CPL > DPL) or (RPL > DPL) THEN ZF := 0; ELSE IF
        // ((Instruction = VERR) and (Segment readable)) or ((Instruction =
        // VERW) and (Segment writable)) THEN ZF := 1;" — and an x86 host
        // verifies a not-present data segment with `ZF` set.
        if !desc.is_app() {
            self.set_flag(flags::ZF, false);
            return Ok(());
        }
        let visible = self.descriptor_visible(desc, Selector(selector));
        let code = desc.high & ar::CODE != 0;
        let ok = if f.insn.op == Op::VERR {
            visible && (!code || desc.high & ar::RW != 0)
        } else {
            visible && !code && desc.high & ar::RW != 0
        };
        self.set_flag(flags::ZF, ok);
        Ok(())
    }

    /// `ARPL`: raise a selector's requested privilege level to the caller's.
    ///
    /// The instruction an operating system runs on every selector a user
    /// program hands it, so that a ring-3 caller cannot pass a selector with
    /// `RPL` 0 and have the kernel dereference it on its behalf.
    pub(super) fn arpl(&mut self, f: &Fields) -> Ex<()> {
        self.require_protected()?;
        let dst = self.read_arg(f, f.insn.dst, 2)? as u16;
        let src = self.read_arg(f, f.insn.src, 2)? as u16;
        if dst & 3 < src & 3 {
            self.set_flag(flags::ZF, true);
            let raised = (dst & 0xfffc) | (src & 3);
            self.write_arg(f, f.insn.dst, 2, u64::from(raised))?;
        } else {
            self.set_flag(flags::ZF, false);
        }
        Ok(())
    }

    // -- Control, debug and test registers -----------------------------

    /// `MOV r32, CRn`.
    pub(super) fn read_control(&mut self, index: u8) -> Ex<u64> {
        self.require_ring0()?;
        match index {
            0 => Ok(u64::from(self.state.sys.cr0)),
            2 => Ok(self.state.sys.cr2),
            3 => Ok(self.state.sys.cr3),
            4 if self.cfg.features.cr4 => Ok(self.state.sys.cr4),
            // `CR8` is the task-priority register and exists **only in 64-bit
            // mode** (*Intel SDM* volume 3A §2.5). The guard is the
            // architecture's rather than the decoder's: `REX.R` is what turns
            // `CR0` into `CR8`, and outside 64-bit mode a `0x44` byte is
            // `INC ESP`, so the encoding cannot be reached there anyway.
            8 if self.sixty_four() => Ok(self.read_task_priority()),
            // `CR1` is reserved and `CR4` arrived with the Pentium; naming one
            // on a part that has none is an invalid opcode, not a read of
            // zero — a guest probes with exactly this. `CR5`-`CR7` and
            // `CR9`-`CR15` are reserved on every part and land here too.
            _ => Err(Fault::bare(VEC_UD)),
        }
    }

    /// Where this core's local APIC keeps its registers, as the processor
    /// believes.
    ///
    /// `IA32_APIC_BASE`'s page frame, and `None` both when no machine wired a
    /// local controller to this core and when one is wired but software has
    /// hardware-disabled it — a disabled APIC has no register page at all (SDM
    /// Vol 3A §10.4.3), which is what `dev::pc::apic` models.
    ///
    /// The address is the one the *register* reports rather than the one a
    /// machine file mapped. Those can differ only if a guest moved
    /// `IA32_APIC_BASE`, which [`apic_base::BASE`] already records as reported
    /// and not obeyed; this inherits that gap rather than opening a second one.
    fn apic_page(&self) -> Option<u64> {
        let base = self.lines.base_register()?;
        (base & apic_base::ENABLE != 0).then_some(base & apic_base::BASE)
    }

    /// `CR8`, read where it actually lives.
    ///
    /// **There is no `cr8` field anywhere in this core, and that is the
    /// design.** `CR8` is not a register the processor owns: it is the top
    /// nibble of the local APIC's task-priority register, reached over a
    /// dedicated path (SDM Vol 3A §11.8.6.1), and rsemu models that APIC as a
    /// device. A shadow copy in [`Sys`] would be a second home for one piece
    /// of state, and an operating system that set its priority through
    /// `MOV CR8` and read it back through the APIC's register page — or the
    /// other way round — would get two different answers, which would look
    /// like an interrupt-delivery bug rather than a register bug. So the
    /// transfer goes the only way a device can be reached: an access to its
    /// register page, the same route `accel::state::tpr_through_space` takes
    /// for an accelerated vCPU.
    ///
    /// It also means `CR8` is **not** in the snapshot: the APIC's chunk
    /// carries the byte, and a core that saved its own copy could restore a
    /// machine in which the two disagreed.
    ///
    /// A core with no local controller has no task-priority register and
    /// therefore no priority class that could block anything — its `INTR` pin
    /// comes from an 8259A, whose priorities the processor never sees — so it
    /// reads zero.
    fn read_task_priority(&self) -> u64 {
        let Some(page) = self.apic_page() else {
            return 0;
        };
        match self.mem.read(page + APIC_TPR, Width::U32, self.attrs) {
            Ok(tpr) => (tpr >> 4) & 0xf,
            Err(_) => 0,
        }
    }

    /// `CR8`, written where it actually lives.
    ///
    /// The value is the priority *class* and it lands in `TPR[7:4]`. The
    /// task-priority sub-class in `TPR[3:0]` is not reachable through `CR8`
    /// and goes to zero with it — the same shift `tpr_through_space` performs,
    /// and the reason the SDM tells software to use one of the two routes
    /// rather than mix them (Vol 3A §11.8.6.1).
    ///
    /// The store is an ordinary write to the APIC's register page, so the
    /// device re-evaluates what it has pending and drives this core's `INTR`
    /// pin from inside it — which is how **lowering** the priority class makes
    /// a blocked interrupt deliverable. That pin is a latch the run loop reads
    /// at the next instruction boundary, so the delivery lands after this
    /// instruction retires rather than in the middle of it, which is the
    /// ordering a serializing instruction owes.
    fn write_task_priority(&mut self, class: u64) {
        let Some(page) = self.apic_page() else {
            return;
        };
        let _ = self
            .mem
            .write(page + APIC_TPR, Width::U32, class << 4, self.attrs);
    }

    /// `MOV CRn, r`.
    ///
    /// The three writes that change the processor's *mode* all land here, and
    /// the ordering rules between them are the whole of the long-mode
    /// transition (*Intel SDM* volume 3 §9.8.5):
    ///
    /// 1. `CR0.PG` is cleared, so nothing is translating.
    /// 2. `CR4.PAE` is set, because the four-level walk is the PAE walk.
    /// 3. `CR3` is loaded with the `PML4`'s address.
    /// 4. `EFER.LME` is set — through a `WRMSR`, not through here.
    /// 5. `CR0.PG` is set again, and *the processor* sets `EFER.LMA`.
    ///
    /// Only step 5 makes the transition; the rest are prerequisites, and each
    /// is enforced below rather than assumed.
    pub(super) fn write_control(&mut self, index: u8, value: u64) -> Ex<()> {
        self.require_ring0()?;
        match index {
            0 => {
                let valid = if self.cfg.features.extras_486 {
                    cr0::VALID_486
                } else {
                    cr0::VALID_386
                };
                let old = self.state.sys.cr0;
                // The upper half exists only for a 64-bit `MOV`, and no bit
                // of it does anything: *Intel SDM* volume 3A §2.5,
                // "Attempting to set any reserved bits in CR0[31:0] is
                // ignored. Attempting to set any reserved bits in CR0[63:32]
                // results in a general-protection exception, #GP(0)."
                if value >> 32 != 0 {
                    return Err(Fault::gp(0));
                }
                let new = (value as u32) & valid;
                // Paging without protection is impossible: the page tables are
                // walked with linear addresses, and without segmentation there
                // is nothing for them to protect.
                if new & cr0::PG != 0 && new & cr0::PE == 0 {
                    return Err(Fault::gp(0));
                }
                let lme = self.state.sys.efer & efer::LME != 0;
                if new & cr0::PG != 0 && old & cr0::PG == 0 && lme {
                    // Entering long mode. `CR4.PAE` must already be set: the
                    // four-level walk *is* the PAE walk with a level added, so
                    // there is no long mode without it.
                    if self.state.sys.cr4 & cr4::PAE == 0 {
                        return Err(Fault::gp(0));
                    }
                    self.state.sys.efer |= efer::LMA;
                } else if new & cr0::PG == 0 && old & cr0::PG != 0 {
                    // Leaving paging leaves long mode with it — `LMA` is a
                    // status bit, not a latch.
                    self.state.sys.efer &= !efer::LMA;
                }
                self.state.sys.cr0 = new;
                if (old ^ new) & (cr0::PG | cr0::WP | cr0::PE) != 0 {
                    self.state.tlb.flush();
                }
                self.state.queue.flush();
                Ok(())
            }
            2 => {
                self.state.sys.cr2 = value;
                Ok(())
            }
            3 => {
                self.state.sys.cr3 = value;
                // Every write to `CR3` flushes the whole buffer, which is how
                // an operating system switches address spaces.
                self.state.tlb.flush();
                Ok(())
            }
            4 if self.cfg.features.cr4 => {
                let old = self.state.sys.cr4;
                // Only the bits this core models have storage, and the rest
                // are reserved on the part it presents — `CPUID` advertises
                // none of the features behind them. *Intel SDM* volume 3A
                // §2.5: "Attempting to set any reserved bits in CR4 results
                // in a general-protection exception, #GP(0)." Dropping the
                // bit instead told a guest probing for, say, `SMEP` that the
                // write had worked.
                let valid = cr4::VME
                    | cr4::PVI
                    | cr4::TSD
                    | cr4::DE
                    | cr4::PSE
                    | cr4::PAE
                    | cr4::MCE
                    | cr4::PGE
                    | cr4::PCE
                    | cr4::OSFXSR
                    | cr4::OSXMMEXCPT
                    | cr4::OSXSAVE
                    | cr4::FSGSBASE;
                // Unlike the bits above, `OSXSAVE` on a part without the XSAVE
                // feature set is refused rather than dropped: it is a reserved
                // bit there, and a reserved `CR4` bit is `#GP(0)` (*Intel SDM*
                // volume 3 §2.5).
                if value & cr4::OSXSAVE != 0 && !self.cfg.features.xsave {
                    return Err(Fault::gp(0));
                }
                if value & cr4::FSGSBASE != 0 && !self.cfg.features.fsgsbase {
                    return Err(Fault::gp(0));
                }
                if value & !valid != 0 {
                    return Err(Fault::gp(0));
                }
                let new = value;
                // `CR4.PAE` cannot be cleared while long mode is active: the
                // page tables under the processor's feet would change shape.
                if self.state.sys.long_mode() && new & cr4::PAE == 0 {
                    return Err(Fault::gp(0));
                }
                self.state.sys.cr4 = new;
                if (old ^ new) & (cr4::PAE | cr4::PSE | cr4::PGE) != 0 {
                    self.state.tlb.flush();
                }
                Ok(())
            }
            // The task-priority register, in 64-bit mode only — see
            // [`Exec::read_task_priority`] for why there is nothing here to
            // assign to.
            8 if self.sixty_four() => {
                // Bits 63:4 do not exist. A write that names one is `#GP(0)`
                // rather than a silent truncation (SDM Vol 3A §2.5), so a
                // guest that thought it was setting a priority class of
                // sixteen finds out.
                if value & !0xf != 0 {
                    return Err(Fault::gp(0));
                }
                self.write_task_priority(value);
                Ok(())
            }
            _ => Err(Fault::bare(VEC_UD)),
        }
    }

    /// `RDMSR`: read the model-specific register `ECX` names into `EDX:EAX`.
    ///
    /// # Errors
    ///
    /// `#GP(0)` outside ring 0 or for an address this core does not implement,
    /// and `#UD` on a part with no model-specific registers at all.
    pub(super) fn rdmsr(&mut self) -> Ex<()> {
        if !self.cfg.features.msr {
            return Err(Fault::bare(VEC_UD));
        }
        self.require_ring0()?;
        let index = self.state.regs.rcx as u32;
        let value = self.msr_read(index)?;
        // `EDX:EAX`, and each half **zero-extends** into its 64-bit register
        // as any other 32-bit write does.
        self.state.regs.set_dword(0, value as u32);
        self.state.regs.set_dword(2, (value >> 32) as u32);
        Ok(())
    }

    /// `WRMSR`: write `EDX:EAX` to the model-specific register `ECX` names.
    ///
    /// # Errors
    ///
    /// As [`Exec::rdmsr`], plus `#GP(0)` for a value the register refuses.
    pub(super) fn wrmsr(&mut self) -> Ex<()> {
        if !self.cfg.features.msr {
            return Err(Fault::bare(VEC_UD));
        }
        self.require_ring0()?;
        let index = self.state.regs.rcx as u32;
        let value =
            u64::from(self.state.regs.rax as u32) | (u64::from(self.state.regs.rdx as u32) << 32);
        self.msr_write(index, value)
    }

    /// `RDTSC`: the time-stamp counter into `EDX:EAX`.
    ///
    /// The counter is [`State::tsc`](super::exec::State::tsc), this core's
    /// position in its clock domain — documented timing rather than measured
    /// timing, as the module documentation says of every cycle figure here.
    /// `CPUID` has always reported the `TSC` bit alongside `MSR`; until this
    /// existed that claim was a lie, and a guest that calibrated against it got
    /// an invalid-opcode exception.
    ///
    /// **Not [`State::cycles`](super::exec::State::cycles) raw.** That count
    /// includes the part of the instruction in flight that ran past the
    /// scheduler's grant, and a processor reading it stands ahead of every
    /// other processor on its crystal by that much — which a guest checking
    /// its processors against each other measures and calls a warp.
    ///
    /// # Errors
    ///
    /// `#UD` on a part with no time-stamp counter, and `#GP(0)` outside ring 0
    /// while `CR4.TSD` is set (*Intel SDM* volume 3 §2.5).
    pub(super) fn rdtsc(&mut self) -> Ex<()> {
        if !self.cfg.features.msr {
            return Err(Fault::bare(VEC_UD));
        }
        if self.state.sys.cr4 & cr4::TSD != 0 {
            self.require_ring0()?;
        }
        let tsc = self.tsc();
        self.state.regs.set_dword(0, tsc as u32);
        self.state.regs.set_dword(2, (tsc >> 32) as u32);
        Ok(())
    }

    /// `RDTSCP`: [`rdtsc`](Exec::rdtsc), and `IA32_TSC_AUX` into `ECX`.
    ///
    /// The same counter and the same `CR4.TSD` rule. The ordering it adds —
    /// waiting for every earlier instruction to finish before it reads — is
    /// what an interpreter does anyway. All three writes are doublewords, so
    /// each zero-extends in 64-bit mode (*Intel SDM* volume 2, `RDTSCP`).
    ///
    /// # Errors
    ///
    /// `#UD` on a part without [`Features::rdtscp`](crate::Features::rdtscp),
    /// and `#GP(0)` outside ring 0 while `CR4.TSD` is set.
    pub(super) fn rdtscp(&mut self) -> Ex<()> {
        if !self.cfg.features.rdtscp {
            return Err(Fault::bare(VEC_UD));
        }
        self.rdtsc()?;
        let aux = self.state.sys.tsc_aux as u32;
        self.state.regs.set_dword(1, aux);
        Ok(())
    }

    fn msr_read(&mut self, index: u32) -> Ex<u64> {
        // The two registers whose state is not in `Sys`, first: the counter,
        // and the one that lives in this core's own interrupt controller.
        match index {
            msr::TSC => return Ok(self.tsc()),
            // `#GP` rather than a plausible zero when no local controller is
            // wired: a core with no APIC does not have this register, and a
            // guest that read zero would conclude its APIC was disabled rather
            // than absent.
            msr::APIC_BASE => return self.lines.base_register().ok_or(Fault::gp(0)),
            _ => {}
        }
        if self.cfg.features.mtrr
            && let Some(value) = mtrr_index(index).map(|slot| slot.read(&self.state.sys))
        {
            return Ok(value);
        }
        let sys = &self.state.sys;
        let value = match index {
            msr::EFER if self.cfg.features.long => sys.efer,
            msr::MISC_ENABLE => sys.misc_enable,
            // The revision of the microcode update in force, in the high
            // doubleword. There is none, so it is zero -- see the constant.
            msr::BIOS_SIGN_ID => 0,
            // Platform zero of eight, read-only -- see the constant.
            msr::PLATFORM_ID => 0,
            msr::STAR if self.cfg.features.syscall => sys.star,
            msr::LSTAR if self.cfg.features.syscall => sys.lstar,
            msr::CSTAR if self.cfg.features.syscall => sys.cstar,
            msr::SFMASK if self.cfg.features.syscall => sys.sfmask,
            msr::FS_BASE if self.cfg.features.long => sys.fs_base,
            msr::TSC_AUX if self.cfg.features.rdtscp => sys.tsc_aux,
            msr::GS_BASE if self.cfg.features.long => sys.gs_base,
            msr::KERNEL_GS_BASE if self.cfg.features.long => sys.kernel_gs_base,
            _ => return Err(Fault::gp(0)),
        };
        Ok(value)
    }

    fn msr_write(&mut self, index: u32, value: u64) -> Ex<()> {
        if self.cfg.features.mtrr
            && let Some(slot) = mtrr_index(index)
        {
            return slot.write(&mut self.state.sys, value);
        }
        match index {
            // Writing the counter is what a hypervisor or a firmware
            // synchronising two processors does (*Intel SDM* volume 3 §17.17.3).
            // It moves the count this core charges against, which is the same
            // counter `RDTSC` reads, so the two cannot disagree — and it moves
            // the counter rather than the processor, so what is left of this
            // round's grant is untouched (`State::set_tsc`).
            msr::TSC => {
                self.set_tsc(value);
                Ok(())
            }
            // The base-address field is stored and reported but does not move
            // the window — `apic_base::BASE` says why — so this is not a
            // retopology, it is a write into the controller's own state.
            msr::APIC_BASE => {
                // Everything outside these three fields is reserved, and
                // `apic_base::X2APIC` is deliberately among them: x2APIC is a
                // different register interface rather than a flag, so a write
                // that tried to enable it is refused. That is what lets a guest
                // *probe* for x2APIC instead of believing it turned it on.
                if value & !(apic_base::WRITABLE | apic_base::BSP) != 0 {
                    return Err(Fault::gp(0));
                }
                let Some(current) = self.lines.base_register() else {
                    return Err(Fault::gp(0));
                };
                // The bootstrap-processor flag is read-only: whatever software
                // wrote there is discarded and the controller's own bit kept,
                // exactly as `EFER.LMA` is handled below.
                let merged = (value & apic_base::WRITABLE) | (current & apic_base::BSP);
                if !self.lines.set_base_register(merged) {
                    return Err(Fault::gp(0));
                }
                Ok(())
            }
            msr::MISC_ENABLE => {
                // Strict about the bits it does not have, exactly as
                // `IA32_APIC_BASE` above is: a reserved bit accepted here is a
                // feature a guest thinks it turned on.
                if value & !misc_enable::WRITABLE != 0 {
                    return Err(Fault::gp(0));
                }
                self.state.sys.misc_enable = value;
                Ok(())
            }
            // Write-to-clear, and there is nothing to clear. *Intel SDM*
            // volume 3 §10.11.2 has software write zero here before the
            // `CPUID` that loads the revision, so the write is part of an
            // ordinary read and must not fault.
            msr::BIOS_SIGN_ID => Ok(()),
            msr::EFER if self.cfg.features.long => {
                // `LME` may not be changed while paging is on: the transition
                // is defined only across a `CR0.PG` edge, and allowing it
                // would leave `LMA` describing a walk that never happened.
                let old = self.state.sys.efer;
                // A bit with no feature behind it is reserved on this part,
                // and *Intel SDM* volume 2, `WRMSR`: "#GP(0) ... If the
                // value in EDX:EAX sets bits that are reserved in the MSR
                // specified by ECX." `LMA` is the one exception: it is the
                // processor's status bit, and a write of it is discarded
                // below rather than refused, so that software can write back
                // what it read.
                let mut writable = efer::WRITABLE;
                if !self.cfg.features.nx {
                    writable &= !efer::NXE;
                }
                if !self.cfg.features.syscall {
                    writable &= !efer::SCE;
                }
                if value & !(writable | efer::LMA) != 0 {
                    return Err(Fault::gp(0));
                }
                let new = value & writable;
                if (old ^ new) & efer::LME != 0 && self.state.sys.cr0 & cr0::PG != 0 {
                    return Err(Fault::gp(0));
                }
                // `LMA` is read-only: whatever software wrote there is
                // discarded and the processor's own bit is kept.
                self.state.sys.efer = new | (old & efer::LMA);
                if (old ^ new) & efer::NXE != 0 {
                    self.state.tlb.flush();
                }
                Ok(())
            }
            msr::STAR if self.cfg.features.syscall => {
                self.state.sys.star = value;
                Ok(())
            }
            msr::LSTAR if self.cfg.features.syscall => {
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                self.state.sys.lstar = value;
                Ok(())
            }
            msr::CSTAR if self.cfg.features.syscall => {
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                self.state.sys.cstar = value;
                Ok(())
            }
            msr::SFMASK if self.cfg.features.syscall => {
                self.state.sys.sfmask = value;
                Ok(())
            }
            // Bits 63:32 are reserved (*Intel SDM* volume 4 Table 2-2).
            msr::TSC_AUX if self.cfg.features.rdtscp => {
                if value >> 32 != 0 {
                    return Err(Fault::gp(0));
                }
                self.state.sys.tsc_aux = value;
                Ok(())
            }
            // Writing a segment base MSR writes the *hidden* base of the
            // register too, which is the only way to give `FS` or `GS` a base
            // in 64-bit mode — there is no descriptor involved.
            msr::FS_BASE if self.cfg.features.long => {
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                self.state.sys.fs_base = value;
                self.state.sys.seg_mut(seg::FS).base = value;
                Ok(())
            }
            msr::GS_BASE if self.cfg.features.long => {
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                self.state.sys.gs_base = value;
                self.state.sys.seg_mut(seg::GS).base = value;
                Ok(())
            }
            msr::KERNEL_GS_BASE if self.cfg.features.long => {
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                self.state.sys.kernel_gs_base = value;
                Ok(())
            }
            _ => Err(Fault::gp(0)),
        }
    }

    /// A code or data segment as `SYSCALL` and `SYSRET` synthesise one.
    ///
    /// Neither instruction reads the descriptor table at all: the selectors
    /// come from `IA32_STAR` and the *descriptors* are fixed by the
    /// architecture. That is the whole speed-up — a system call that walks the
    /// GDT is a system call that touches memory — and it is also why an
    /// operating system has to lay its GDT out in the order `STAR` assumes
    /// rather than the other way round.
    fn syscall_seg(selector: u16, dpl: u8, code: bool, long: bool) -> SegReg {
        let mut ar = ar::PRESENT | ar::S | ar::RW | ar::ACCESSED | ar::GRANULAR;
        if code {
            ar |= ar::CODE;
            if long {
                ar |= ar::L;
            } else {
                ar |= ar::DB;
            }
        } else {
            ar |= ar::DB;
        }
        // The `DPL` the architecture fixes is the level the instruction lands
        // at — 0 for `SYSCALL`, 3 for `SYSRET` (*Intel SDM* Vol 2B: "CS.DPL
        // := 0; ... SS.DPL := 0;" and "CS.DPL := 3; ... SS.DPL := 3;") — and
        // `Exec::cpl` reads it back out of the code segment built here. It
        // is the caller's to state rather than the selector's low bits:
        // `SYSCALL` does not clear them in the `SS` it loads.
        ar |= u32::from(dpl & 3) << ar::DPL_SHIFT;
        SegReg {
            selector,
            base: 0,
            limit: 0xffff_ffff,
            ar,
        }
    }

    /// `SYSCALL`: the fast path into the kernel.
    ///
    /// `RCX` takes the return address and `R11` the flags — *not* the stack,
    /// which is left exactly as user mode had it. A kernel's first job after
    /// `SYSCALL` is therefore to find a stack of its own, which is what
    /// `SWAPGS` and a per-CPU structure behind `GS` are for.
    ///
    /// *AMD64 Architecture Programmer's Manual* volume 3, `SYSCALL`.
    ///
    /// # Errors
    ///
    /// `#UD` where the feature is absent, `EFER.SCE` is clear, or the
    /// processor is not in 64-bit mode.
    pub(super) fn syscall(&mut self) -> Ex<()> {
        if !self.cfg.features.syscall || self.state.sys.efer & efer::SCE == 0 || !self.sixty_four()
        {
            return Err(Fault::bare(VEC_UD));
        }
        let sys = self.state.sys;
        // `STAR[47:32]` is the kernel's `CS`; `SS` is that plus eight, which
        // is why the GDT has to hold them adjacently.
        let field = (sys.star >> 32) as u16;
        let cs_sel = field & 0xfffc;
        // Eight past the *field*, not past the `CS` it was masked into:
        // *Intel SDM* volume 2, `SYSCALL`, "Operation": "CS.Selector :=
        // IA32_STAR[47:32] AND FFFCH (* Operating system provides CS; RPL
        // forced to 0 *)" but "SS.Selector := IA32_STAR[47:32] + 8; (* SS
        // just above CS *)" — the low two bits survive into `SS`, which is
        // what a guest reads back with `mov ax, ss` or finds on an interrupt
        // frame.
        //
        // A selector is sixteen bits and the sum is the guest's: `STAR` is
        // whatever ring 0 wrote, so this wraps rather than trusting the
        // build profile to (CLAUDE.md, "Arithmetic").
        let ss_sel = field.wrapping_add(8);
        self.state.regs.rcx = self.state.regs.rip;
        self.state.regs.r[3] = u64::from(self.state.regs.eflags);
        self.state.regs.rip = sys.lstar;
        *self.state.sys.seg_mut(seg::CS) = Self::syscall_seg(cs_sel, 0, true, true);
        *self.state.sys.seg_mut(seg::SS) = Self::syscall_seg(ss_sel, 0, false, true);
        self.state.regs.cs = cs_sel;
        self.state.regs.ss = ss_sel;
        let masked = self.state.regs.eflags & !(sys.sfmask as u32) & !flags::RF;
        self.set_flags(masked);
        self.state.queue.flush();
        Ok(())
    }

    /// `SYSRET`: back out again.
    ///
    /// `REX.W` selects the 64-bit form, which returns to 64-bit mode; without
    /// it the return is to compatibility mode, and the selectors differ by
    /// sixteen rather than by nothing. Returning always lands at privilege 3 —
    /// there is no other level `SYSRET` can reach, which is why a kernel
    /// cannot use it to return to itself.
    ///
    /// # Errors
    ///
    /// `#UD` outside 64-bit mode, `#GP(0)` outside ring 0.
    pub(super) fn sysret(&mut self, opsize: u8) -> Ex<()> {
        if !self.cfg.features.syscall || self.state.sys.efer & efer::SCE == 0 || !self.sixty_four()
        {
            return Err(Fault::bare(VEC_UD));
        }
        self.require_ring0()?;
        let sys = self.state.sys;
        let base = (sys.star >> 48) as u16;
        let wide = opsize == 8;
        // `STAR[63:48]` names the compatibility-mode `CS`; the 64-bit one is
        // sixteen further on, and both come back at privilege 3.
        let cs_sel = base.wrapping_add(if wide { 16 } else { 0 }) | 3;
        let ss_sel = base.wrapping_add(8) | 3;
        let target = self.state.regs.rcx;
        if wide && !canonical(target) {
            return Err(Fault::gp(0));
        }
        *self.state.sys.seg_mut(seg::CS) = Self::syscall_seg(cs_sel, 3, true, wide);
        *self.state.sys.seg_mut(seg::SS) = Self::syscall_seg(ss_sel, 3, false, false);
        self.state.regs.cs = cs_sel;
        self.state.regs.ss = ss_sel;
        self.state.regs.rip = if wide { target } else { target & 0xffff_ffff };
        // `R11` carries the flags back, and `RF` and `VM` are cleared rather
        // than restored — the same rule `IRET` follows.
        let restored = (self.state.regs.r[3] as u32) & !(flags::RF | flags::VM);
        self.set_flags(restored);
        self.state.queue.flush();
        Ok(())
    }

    /// `SWAPGS`: exchange the `GS` base with `IA32_KERNEL_GS_BASE`.
    ///
    /// One instruction because it has to be atomic with respect to an
    /// interrupt: a kernel entered from user mode has no register it can
    /// safely clobber to find its own state, so the exchange is the first
    /// thing it does and nothing may run between the two halves.
    ///
    /// # Errors
    ///
    /// `#UD` outside 64-bit mode, `#GP(0)` outside ring 0.
    pub(super) fn swapgs(&mut self) -> Ex<()> {
        if !self.sixty_four() {
            return Err(Fault::bare(VEC_UD));
        }
        self.require_ring0()?;
        let sys = &mut self.state.sys;
        ::core::mem::swap(&mut sys.gs_base, &mut sys.kernel_gs_base);
        sys.seg_mut(seg::GS).base = sys.gs_base;
        Ok(())
    }

    /// `RDFSBASE`, `RDGSBASE`, `WRFSBASE` and `WRGSBASE`: move a segment base
    /// to or from a general register, at four bytes or with `REX.W` eight.
    ///
    /// The `IA32_FS_BASE`/`IA32_GS_BASE` model-specific registers without
    /// `WRMSR`'s privilege — which is the point: a thread library switches
    /// its thread pointer without a system call. A write moves the hidden
    /// base of the register as well, as the MSR write does; a 32-bit write
    /// zero-extends, and a 64-bit one must be canonical (*Intel SDM* volume 2,
    /// `RDFSBASE/RDGSBASE` and `WRFSBASE/WRGSBASE`).
    ///
    /// # Errors
    ///
    /// `#UD` on a part without [`Features::fsgsbase`](crate::Features::fsgsbase),
    /// outside 64-bit mode, or with `CR4.FSGSBASE` clear; `#GP(0)` for a
    /// non-canonical base.
    pub(super) fn segment_base(&mut self, f: &Fields, op: Op) -> Ex<()> {
        if !self.cfg.features.fsgsbase
            || !self.sixty_four()
            || self.state.sys.cr4 & cr4::FSGSBASE == 0
        {
            return Err(Fault::bare(VEC_UD));
        }
        let width = if f.rex_w() { 8 } else { 4 };
        match op {
            Op::RDFSBASE | Op::RDGSBASE => {
                let base = if op == Op::RDFSBASE {
                    self.state.sys.fs_base
                } else {
                    self.state.sys.gs_base
                };
                self.write_arg(f, f.insn.dst, width, base)?;
            }
            _ => {
                let value = self.read_arg(f, f.insn.src, width)?;
                if !canonical(value) {
                    return Err(Fault::gp(0));
                }
                let (index, sys) = (
                    if op == Op::WRFSBASE { seg::FS } else { seg::GS },
                    &mut self.state.sys,
                );
                if index == seg::FS {
                    sys.fs_base = value;
                } else {
                    sys.gs_base = value;
                }
                sys.seg_mut(index).base = value;
            }
        }
        Ok(())
    }

    /// `MOV r32, DRn`.
    ///
    /// The breakpoints `DR7` arms fire: execution breakpoints as a fault
    /// before the instruction, data and I/O breakpoints as a trap after it,
    /// each raising `#DB` with `DR6` saying which (`Exec::step`). See
    /// [`Exec::debug_register`] for what a `MOV` to or from one checks.
    pub(super) fn read_debug(&mut self, index: u8) -> Ex<u64> {
        let n = self.debug_register(index)?;
        Ok(self.state.sys.dr[n])
    }

    /// `MOV DRn, r32`.
    ///
    /// In 64-bit mode the upper halves of `DR6` and `DR7` are reserved, and
    /// writing a one into either is `#GP(0)` (*Intel SDM* volume 2, `MOV`
    /// to/from debug registers, 64-bit mode exceptions).
    pub(super) fn write_debug(&mut self, index: u8, value: u64) -> Ex<()> {
        let n = self.debug_register(index)?;
        if n >= 6 && self.sixty_four() && value >> 32 != 0 {
            return Err(Fault::gp(0));
        }
        self.state.sys.dr[n] = value;
        Ok(())
    }

    /// The checks every `MOV` to or from a debug register makes, in order,
    /// and the register it reaches (*Intel SDM* volume 2, `MOV`—Move to/from
    /// Debug Registers; volume 3B §20.2.2, §20.2.4, §20.3.1.3):
    ///
    /// 1. privilege 0, or `#GP(0)` — which is also virtual-8086 mode's answer;
    /// 2. `REX.R` naming `DR8` or above is `#UD`;
    /// 3. with `CR4.DE` set, `DR4` and `DR5` are reserved and `#UD`; without
    ///    it they alias `DR6` and `DR7`, as on a 386 and a 486;
    /// 4. with `DR7.GD` set, **general detect**: a `#DB` *fault* before the
    ///    instruction does anything, with `DR6.BD` set to say why. The
    ///    delivery clears `GD` (`Exec::deliver_from`) so the handler can
    ///    reach the registers it is protecting.
    pub(super) fn debug_register(&mut self, index: u8) -> Ex<usize> {
        self.require_ring0()?;
        if index > 7 {
            return Err(Fault::bare(VEC_UD));
        }
        let n = match index {
            4 | 5 if self.state.sys.cr4 & cr4::DE != 0 => return Err(Fault::bare(VEC_UD)),
            4 => 6,
            5 => 7,
            other => other,
        };
        if self.state.sys.dr[7] & dr7::GD != 0 {
            self.state.sys.dr[6] |= u64::from(dr6::BD);
            return Err(Fault::bare(super::exec::VEC_DEBUG));
        }
        Ok(usize::from(n))
    }

    /// `MOV r32, TRn`: the 386's translation-lookaside-buffer test registers.
    pub(super) fn read_test(&mut self, index: u8) -> Ex<u64> {
        self.require_ring0()?;
        if index < 6 {
            return Err(Fault::bare(VEC_UD));
        }
        Ok(u64::from(self.state.sys.test[(index & 7) as usize]))
    }

    /// `MOV TRn, r32`.
    ///
    /// Stored and otherwise ignored. Writing `TR7` on real silicon injects an
    /// entry into the translation buffer; here the buffer is a cache of the
    /// page tables and nothing else, so an injected entry would have nothing
    /// to be consistent with.
    pub(super) fn write_test(&mut self, index: u8, value: u64) -> Ex<()> {
        self.require_ring0()?;
        if index < 6 {
            return Err(Fault::bare(VEC_UD));
        }
        self.state.sys.test[(index & 7) as usize] = value as u32;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
