//! Address translation: the two-, three- and four-level walks, and the
//! translation-lookaside buffer.
//!
//! The page unit sits *behind* segmentation: `segment:offset` becomes a linear
//! address, and only then does paging turn that into a physical one.
//! Everything here operates on linear addresses, and the physical addresses it
//! produces are what reach [`AddressSpace`].
//!
//! # One walk, four modes
//!
//! There are four paging modes and they are the *same walk* at different
//! depths, which is why [`walk`] is one function taking a [`Mode`] rather than
//! four functions that would drift apart:
//!
//! | Mode | Levels | Entry | Top table | Large pages |
//! | --- | --- | --- | --- | --- |
//! | [`Mode::Off`] | — | — | — | linear *is* physical |
//! | [`Mode::Legacy`] | 2 | 4 bytes | 1024-entry directory at `CR3` | 4 MiB with `CR4.PSE` |
//! | [`Mode::Pae`] | 3 | 8 bytes | **4**-entry pointer table at `CR3` | 2 MiB |
//! | [`Mode::Ia32e`] | 4 | 8 bytes | 512-entry `PML4` at `CR3` | 2 MiB and 1 GiB |
//!
//! The four-entry page-directory-pointer table is the one that catches people
//! out: in PAE it is indexed by two bits, is aligned to 32 bytes rather than a
//! page, and its entries carry **no** `R/W` or `U/S` bits — those appear only
//! when the same structure is reused as a level of an IA-32e walk. Modelling
//! the difference is what [`Mode::top_index_bits`] and [`Mode::level_perms`]
//! are for.
//!
//! # Why the debug walk shares the code
//!
//! `Device::debug_translate` needs the same translation with none of the side
//! effects: no accessed or dirty bit, no `CR2`, no TLB fill, no cycles
//! charged. Writing a second walk for it is how the two get out of step — one
//! gains 1 GiB pages and the other does not — so [`walk`] is parameterised by
//! how it *reads* an entry and returns the entries it touched, and the caller
//! decides whether to write anything back. The executing walk writes; the
//! debug path reads with `MemAttrs::DEBUG` and writes nothing.
//!
//! # Why the TLB is modelled rather than skipped
//!
//! A walk is two to four memory reads, so caching them is a large speed-up;
//! but that is not the reason it is here. The reason is that the accessed and
//! dirty bits are written *by the walk*, and software can see when they are
//! written. A model with no TLB writes them on every access, which is wrong in
//! a way that a demand-paging kernel notices. A model with one writes them
//! once, which is what hardware does.
//!
//! There are **two** of them on a part that has two — see [`Buffers`] for
//! which parts those are and where the numbers come from. One buffer is not a
//! simplification of two: with a single array a data operand far enough from
//! the code page throws the code page's translation out, and the *next
//! instruction fetch* pays for a walk. That is what a 386 and a 486 do and it
//! is modelled for them; it is not what anything since the Pentium does, and
//! modelling it there cost more than fidelity — it put a walk at a point no
//! static analysis of a translated block can predict, which is why
//! [`super::lift`] refused paged code.
//!
//! The TLB is **derived state**: it is re-derivable from the page tables, so
//! CLAUDE.md's rule applies and it is never serialized. It is flushed on every
//! write to `CR3`, on `INVLPG`, on any change to `CR0.PG`, `CR0.WP`, `CR4.PAE`
//! or `EFER.LME`, on a task switch that reloads `CR3`, and whenever the
//! address space's topology generation changes underneath us.
//!
//! # Sources
//!
//! Intel's *80386 Programmer's Reference Manual* §5.2 ("Page Translation") and
//! §9.9 ("Page Fault") for the two-level walk, the accessed/dirty rules and
//! the error code's three bits; the *Intel SDM* volume 3 chapter 4 ("Paging")
//! for PAE (§4.4), IA-32e (§4.5), the large-page forms and the error code's
//! later bits; and the *AMD64 Architecture Programmer's Manual* volume 2
//! chapter 5, which describes the four-level walk AMD designed and is clearer
//! about which fields are ignored at which level.
//!
//! [`AddressSpace`]: crate::core::space::AddressSpace

/// The bits of a page-table entry, at every level and in every mode.
///
/// One set of constants because the *positions* really are shared: what
/// changes between modes is the entry's width and which of these bits are
/// consulted, not where they sit.
pub mod pte {
    /// Present. When clear, every other bit is software's to use.
    pub const PRESENT: u64 = 1 << 0;
    /// Writable.
    pub const WRITABLE: u64 = 1 << 1;
    /// User: accessible at privilege level 3.
    pub const USER: u64 = 1 << 2;
    /// Write-through (80486).
    pub const PWT: u64 = 1 << 3;
    /// Cache disable (80486).
    pub const PCD: u64 = 1 << 4;
    /// Accessed: set by the processor on any use of this entry.
    pub const ACCESSED: u64 = 1 << 5;
    /// Dirty: set by the processor on a write through this entry. Defined
    /// only in an entry that maps a page.
    pub const DIRTY: u64 = 1 << 6;
    /// Page size: this entry maps a large page rather than naming the next
    /// table. Reserved in a level that has no large-page form.
    pub const PAGE_SIZE: u64 = 1 << 7;
    /// Global: the translation survives a `CR3` reload, when `CR4.PGE` is set.
    pub const GLOBAL: u64 = 1 << 8;
    /// Execute-disable, bit 63, when `EFER.NXE` is set. Reserved otherwise,
    /// which is why setting it without `NXE` is a reserved-bit page fault
    /// rather than a no-op.
    pub const NX: u64 = 1 << 63;

    /// The frame address in a 4-byte (legacy) entry.
    pub const FRAME32: u64 = 0xffff_f000;
    /// The frame address in an 8-byte entry, with a 52-bit physical address.
    pub const FRAME64: u64 = 0x000f_ffff_ffff_f000;
    /// The 4 MiB frame address in a legacy directory entry with `PS` set.
    ///
    /// Bits 21-13 of such an entry are the physical address's bits 39-32 —
    /// the "PSE-36" extension — which this core does not model: a 4 MiB page
    /// lives below 4 GiB here, and those bits are ignored rather than
    /// rejected.
    pub const FRAME_4M: u64 = 0xffc0_0000;
}

/// The three bits of a page-fault error code, and the two later parts added.
pub mod pf {
    /// Set when the fault was a protection violation rather than a
    /// not-present page. The distinction matters: a kernel's fault handler
    /// branches on it before anything else.
    pub const PROTECTION: u32 = 1 << 0;
    /// Set when the access that faulted was a write.
    pub const WRITE: u32 = 1 << 1;
    /// Set when the access that faulted was made at privilege level 3.
    pub const USER: u32 = 1 << 2;
    /// Set when a reserved bit was set in one of the entries the walk read.
    /// Only reachable where there *are* reserved bits, which is PAE and
    /// IA-32e.
    pub const RESERVED: u32 = 1 << 3;
    /// Set when the access that faulted was an instruction fetch and
    /// `EFER.NXE` is on.
    pub const FETCH: u32 = 1 << 4;
}

/// Which translation scheme is in force.
///
/// Derived from `CR0.PG`, `CR4.PAE` and `EFER.LMA` together — no one of the
/// three decides it — which is why this is computed in one place
/// ([`super::prot::Sys::paging_mode`]) rather than at every point of use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// `CR0.PG` clear: the linear address is the physical address.
    Off,
    /// Two levels of 4-byte entries. A 386, a 486, or any later part with
    /// `CR4.PAE` clear.
    Legacy,
    /// Three levels of 8-byte entries: `CR4.PAE` set and long mode off.
    Pae,
    /// Four levels of 8-byte entries: IA-32e paging, which long mode requires.
    Ia32e,
}

impl Mode {
    /// How many levels the walk descends, top table included.
    #[must_use]
    pub const fn levels(self) -> u8 {
        match self {
            Mode::Off => 0,
            Mode::Legacy => 2,
            Mode::Pae => 3,
            Mode::Ia32e => 4,
        }
    }

    /// How many bytes one entry occupies.
    #[must_use]
    pub const fn entry_bytes(self) -> u8 {
        match self {
            Mode::Legacy => 4,
            _ => 8,
        }
    }

    /// How many address bits index the **top** table.
    ///
    /// Ten for a legacy directory, **two** for a PAE pointer table, nine for a
    /// `PML4`. The PAE answer is the odd one and it is not a rounding of nine:
    /// the table really has four entries and really is only 32 bytes long.
    #[must_use]
    pub const fn top_index_bits(self) -> u32 {
        match self {
            Mode::Off => 0,
            Mode::Legacy => 10,
            Mode::Pae => 2,
            Mode::Ia32e => 9,
        }
    }

    /// How many address bits index every level below the top.
    #[must_use]
    pub const fn index_bits(self) -> u32 {
        match self {
            Mode::Legacy => 10,
            _ => 9,
        }
    }

    /// The mask `CR3` is taken through to find the top table.
    ///
    /// A PAE pointer table is 32-byte aligned, not page aligned, which is the
    /// one place `CR3` is not simply masked to a frame.
    #[must_use]
    pub const fn cr3_mask(self) -> u64 {
        match self {
            Mode::Off => 0,
            Mode::Legacy => pte::FRAME32,
            Mode::Pae => 0xffff_ffe0,
            Mode::Ia32e => pte::FRAME64,
        }
    }

    /// Whether entries at `level` (0 = top) carry `R/W` and `U/S` bits that
    /// take part in the permission conjunction.
    ///
    /// A PAE page-directory-pointer entry does not: bits 1, 2 and 63 are
    /// reserved there and the processor ignores them (*Intel SDM* volume 3
    /// §4.4.2, table 4-8). The identical structure in an IA-32e walk *does*
    /// carry them, which is exactly the sort of difference a shared walk has
    /// to be told rather than assume.
    #[must_use]
    pub const fn level_perms(self, level: u8) -> bool {
        !(matches!(self, Mode::Pae) && level == 0)
    }
}

/// How many entries the instruction buffer holds.
///
/// A power of two so the index is a mask. Thirty-two is the 386's figure, the
/// 486's, and the Pentium's code-TLB figure; it is the one number that does
/// not change across the parts this core spans.
pub const ITLB_ENTRIES: usize = 32;

/// How many entries the data buffer holds, on a part that has one.
///
/// Sixty-four, the Pentium's data-TLB figure. On a part with [`Buffers::Unified`]
/// this array is never touched and every access indexes the instruction one, so
/// a 386 and a 486 keep exactly the thirty-two slots they document.
pub const DTLB_ENTRIES: usize = 64;

/// How a part organizes its translation-lookaside buffers.
///
/// A property of the *part*, the way the clock table and the opcode map are,
/// which is why it comes from [`super::Variant::buffers`] and **not** from
/// [`super::Features`]: `ROADMAP.md` §6.1.1's lattice describes what software
/// can ask for by name, and no `CPUID` leaf this core implements reports a TLB
/// geometry. What software *can* observe is which translations survive a given
/// access pattern — that is exactly what this changes, and it is timing rather
/// than architecture.
///
/// Entry counts are not architectural either: nothing can count the entries,
/// only notice that a walk happened. So the numbers below are fidelity to a
/// documented part rather than something a guest may depend on, and the
/// *organization* — one buffer or two — is the half that matters, because it
/// decides whether a data access can throw away a code translation.
///
/// # Sources
///
/// * *Intel 80386 Programmer's Reference Manual* §5.2, "Translation Lookaside
///   Buffer": **one** 32-entry, four-way set-associative buffer, consulted by
///   every paged access.
/// * *Intel486 Microprocessor Family Programmer's Reference Manual*, chapter 4
///   (Memory Management), "Translation Lookaside Buffer": the same
///   organization. The 486 added an on-chip cache — a **unified** one —
///   `CR0.WP` and `INVLPG`; it did **not** add a second translation buffer.
///   Worth stating plainly, because "since the 486" is the wrong answer that
///   gets assumed: the split follows the split cache, and the split cache is
///   a P5 change.
/// * *Intel Pentium Processor Family Developer's Manual*, "Memory Management"
///   and the cache organization it describes: the P5 splits the on-chip cache
///   into a code half and a data half, and each half gets its **own** buffer —
///   a 32-entry code TLB and a 64-entry data TLB for 4-KByte pages, with
///   separate buffers again for 4-MByte pages. Every later part, Intel or AMD,
///   has separate instruction and data buffers; *AMD64 Architecture
///   Programmer's Manual* volume 2 §5.5 describes them as such for the part
///   family [`super::Variant::X86_64`] models.
/// * *Intel SDM* volume 3A §4.10.2 states the architectural rule that makes
///   the difference invisible except through timing: the processor *may* cache
///   translations, with no promise about how many, in what, or for how long.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Buffers {
    /// One buffer for fetches and data alike: a 386, a 486, and — vacuously,
    /// since they cannot page at all — the 16-bit parts.
    Unified,
    /// Separate instruction and data buffers: a Pentium and everything after
    /// it, this core's `x86-64` included.
    Split,
}

/// One cached translation, always of a 4 KiB region.
///
/// A large page fills several of these rather than one wide entry. That costs
/// a walk per 4 KiB the first time and buys a lookup that never has to ask how
/// big the page was — and since software cannot observe the buffer's contents,
/// only whether a walk happened, it is indistinguishable from the alternative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlbEntry {
    /// The linear page number, or [`TlbEntry::EMPTY`].
    pub page: u64,
    /// The physical frame address, already masked.
    pub frame: u64,
    /// The `U/S` bit, ANDed across every level.
    pub user: bool,
    /// The `R/W` bit, ANDed across every level.
    pub writable: bool,
    /// The execute-disable bit, ORed across every level.
    pub no_execute: bool,
    /// Whether the dirty bit is already set in the entry that maps the page.
    /// When it is not, a write has to go the long way round to set it.
    pub dirty: bool,
}

impl TlbEntry {
    /// The tag that means "nothing cached here".
    ///
    /// A linear page number is at most 36 bits, so `u64::MAX` cannot collide
    /// with a real one.
    pub const EMPTY: u64 = u64::MAX;

    /// An empty entry.
    #[must_use]
    pub const fn empty() -> TlbEntry {
        TlbEntry {
            page: TlbEntry::EMPTY,
            frame: 0,
            user: false,
            writable: false,
            no_execute: false,
            dirty: false,
        }
    }
}

/// Direct-mapped translation-lookaside buffers: one for fetches, one for data,
/// or one for both on a part that has only one.
///
/// Direct-mapped rather than associative because the replacement policy is not
/// observable and a deterministic index keeps the whole thing reproducible:
/// the same guest run evicts the same entries on every host, which is what
/// `ROADMAP.md` §0 asks of everything in the emulation core.
///
/// # Why the halves are separate, which is not a micro-optimization
///
/// With one array, a data operand far enough from the code page evicts the
/// code page's own translation, and the *next instruction fetch* re-walks and
/// charges two to four bus reads for it. That is real on hardware with a
/// unified buffer and it is why the 386 and the 486 keep it here. It is *not*
/// real on anything since, and modelling it there costs more than fidelity:
/// the walk lands at a point no static analysis of a block can predict, so
/// [`super::lift`] cannot charge it and has to refuse paged code outright. On
/// a part whose hardware has two buffers, a block's only fetch translation is
/// the one at its entry.
///
/// Both halves live in this one type because `INVLPG`, a `CR3` reload and a
/// topology change all reach *both*, and splitting them into two objects would
/// make forgetting one of those a one-line mistake.
///
/// Derived state, and therefore never serialized (`CLAUDE.md`, Devices): the
/// snapshot chunk carries no buffer and a restored machine simply re-walks.
#[derive(Debug)]
pub struct Tlb {
    /// Instruction translations — and, on [`Buffers::Unified`], data ones too.
    insn: [TlbEntry; ITLB_ENTRIES],
    /// Data translations. Untouched on [`Buffers::Unified`].
    data: [TlbEntry; DTLB_ENTRIES],
    /// Which of the two arrangements this part has.
    buffers: Buffers,
    /// The address-space topology generation these translations were taken
    /// under. A remap invalidates them all.
    generation: u64,
    /// The host half of the same answers, for a code generator that inlines a
    /// load. See [`Tlb::attach_shadow`].
    #[cfg(feature = "jit")]
    shadow: Option<alloc::boxed::Box<crate::jit::Tlb>>,
}

/// A clone carries the translations and **not** the shadow.
///
/// The only caller is `Device::save`, which lifts a whole `super::exec::State`
/// out from under the lock to serialize it, and a snapshot carries no derived
/// state at all — this buffer included (`CLAUDE.md`, *Devices*). Dropping the
/// shadow is always sound in the direction that matters: a table with no shadow
/// publishes no [`crate::jit::MemPlan`], so every access takes the call. The
/// *original* keeps its own, which stays in lockstep with the translations the
/// original still holds.
impl Clone for Tlb {
    fn clone(&self) -> Tlb {
        Tlb {
            insn: self.insn,
            data: self.data,
            buffers: self.buffers,
            generation: self.generation,
            #[cfg(feature = "jit")]
            shadow: None,
        }
    }
}

impl Tlb {
    /// An empty pair of buffers, arranged as `buffers` says.
    #[must_use]
    pub const fn new(buffers: Buffers) -> Tlb {
        Tlb {
            insn: [TlbEntry::empty(); ITLB_ENTRIES],
            data: [TlbEntry::empty(); DTLB_ENTRIES],
            buffers,
            generation: 0,
            #[cfg(feature = "jit")]
            shadow: None,
        }
    }

    /// Give this buffer a [`jit::Tlb`](crate::jit::Tlb) shadow over `space`.
    ///
    /// # What the shadow is
    ///
    /// This table answers *linear page → physical frame*, which is half of what
    /// a compiled load needs; the other half is *physical page → host address*,
    /// and that is what `jit::Tlb` caches. The shadow is that second half,
    /// indexed by the **same** linear page in the **same** slot, so a compiled
    /// load reaches guest memory in a mask, a compare and an add —
    /// `ROADMAP.md` §9.1's first mechanism, inlined.
    ///
    /// # Why it lives here rather than beside the engine
    ///
    /// Because the condition a hit has to satisfy is *"a hit here implies a hit
    /// in the table that owes the walk"*, and the only way to guarantee that is
    /// to write the two in lockstep — same index, same page, same moment. Every
    /// eviction this table makes is an eviction of the shadow slot, and every
    /// one of them happens in a method of this type: [`Tlb::insert`],
    /// [`Tlb::invalidate`], [`Tlb::flush`] and [`Tlb::sync`]. A shadow kept
    /// next to the engine would not hear about the ones an *interpreted*
    /// instruction makes, and a core is reachable through `Cpu::step`, a
    /// monitor and a debugger without entering the dispatcher at all.
    ///
    /// # Two things this core has that A64 and RISC-V do not
    ///
    /// * **One data array serves loads and stores.** `cpu::arm::a64::mmu`
    ///   keeps a separate array per access kind, so filling a load entry can
    ///   never evict a store one; here it can, so [`Tlb::insert`] clears the
    ///   shadow slot in **both** sets and the fill that follows rewrites only
    ///   the one the walk was for.
    /// * **Only a part with [`Buffers::Split`] gets one.** On a unified part a
    ///   data translation lands in the thirty-two-slot instruction array, which
    ///   a sixty-four-slot shadow cannot index in lockstep with. `super::lift`
    ///   already refuses paged code on those parts for its own reason, so
    ///   nothing is lost that was reachable.
    #[cfg(feature = "jit")]
    pub fn attach_shadow(&mut self, space: alloc::sync::Arc<crate::core::space::AddressSpace>) {
        if !matches!(self.buffers, Buffers::Split) {
            return;
        }
        let shadow = crate::jit::Tlb::with_entries(space, DTLB_ENTRIES as u64);
        debug_assert_eq!(
            shadow.entries(),
            DTLB_ENTRIES as u64,
            "the shadow must index exactly as the data array does"
        );
        self.shadow = Some(alloc::boxed::Box::new(shadow));
    }

    /// The shadow, if one was attached.
    #[cfg(feature = "jit")]
    #[inline]
    pub fn shadow_mut(&mut self) -> Option<&mut crate::jit::Tlb> {
        self.shadow.as_deref_mut()
    }

    /// Whether a shadow is attached.
    #[cfg(feature = "jit")]
    #[inline]
    #[must_use]
    pub fn has_shadow(&self) -> bool {
        self.shadow.is_some()
    }

    /// How this part's buffers are arranged.
    #[must_use]
    pub const fn buffers(&self) -> Buffers {
        self.buffers
    }

    /// Whether an access of this kind uses the data array.
    ///
    /// The one place the arrangement is consulted: on a unified part every
    /// access lands in [`Tlb::insn`](Tlb), which is the thirty-two-slot array
    /// a 386 and a 486 document, so their behaviour is unchanged by this type
    /// having a second one.
    #[inline]
    const fn in_data(&self, fetch: bool) -> bool {
        !fetch && matches!(self.buffers, Buffers::Split)
    }

    /// Discard every cached translation, in both halves.
    pub fn flush(&mut self) {
        let mut i = 0;
        while i < ITLB_ENTRIES {
            self.insn[i] = TlbEntry::empty();
            i += 1;
        }
        let mut i = 0;
        while i < DTLB_ENTRIES {
            self.data[i] = TlbEntry::empty();
            i += 1;
        }
        // The shadow is only ever as live as this table is, so it goes with
        // it. Losing it costs a refill; keeping an entry after this table
        // dropped the matching one would let a compiled access skip a walk
        // this table has just made itself owe again.
        #[cfg(feature = "jit")]
        if let Some(shadow) = self.shadow.as_mut() {
            shadow.flush();
        }
    }

    /// Discard the translation for one linear address, as `INVLPG` does.
    ///
    /// Both halves, because `INVLPG` invalidates *the* translation for a page
    /// and the processor has no notion of invalidating only the data copy
    /// (*Intel SDM* volume 2, `INVLPG`; volume 3A §4.10.4.1).
    pub fn invalidate(&mut self, linear: u64) {
        let page = linear >> 12;
        let slot = (page as usize) % ITLB_ENTRIES;
        if self.insn[slot].page == page {
            self.insn[slot] = TlbEntry::empty();
        }
        let slot = (page as usize) % DTLB_ENTRIES;
        if self.data[slot].page == page {
            self.data[slot] = TlbEntry::empty();
        }
        // Unconditionally, and in both of the shadow's sets: a shadow entry
        // that outlived the translation it shadows is exactly the promise
        // `jit::fast` forbids, and an `INVLPG` is rare enough that clearing a
        // slot that was already empty costs nothing worth measuring.
        #[cfg(feature = "jit")]
        if let Some(shadow) = self.shadow.as_mut() {
            shadow.invalidate_page(linear);
        }
    }

    /// Discard everything if the address space has been remapped since these
    /// translations were taken.
    ///
    /// Called before every lookup. The generation counter is read without a
    /// lock by design (`core::space`), so this is one relaxed load per access.
    pub fn sync(&mut self, generation: u64) {
        if self.generation != generation {
            self.generation = generation;
            self.flush();
        }
        // The shadow holds *host pointers*, so a remap retires them whether or
        // not this table had anything cached — and its own epoch has to move
        // with this one or `Tlb::plan` would hand generated code a tag built
        // from a generation the table is no longer filling under.
        #[cfg(feature = "jit")]
        if let Some(shadow) = self.shadow.as_mut() {
            shadow.sync(crate::jit::Epoch {
                topology: generation,
                translation: 0,
            });
        }
    }

    /// Look one linear page up in the half `fetch` selects.
    #[inline]
    #[must_use]
    pub const fn get(&self, linear: u64, fetch: bool) -> Option<TlbEntry> {
        let page = linear >> 12;
        let entry = if self.in_data(fetch) {
            self.data[(page as usize) % DTLB_ENTRIES]
        } else {
            self.insn[(page as usize) % ITLB_ENTRIES]
        };
        if entry.page == page {
            Some(entry)
        } else {
            None
        }
    }

    /// The frame an instruction **fetch** from `linear` resolves to, if this
    /// buffer can answer without being synchronised first: it is current for
    /// `generation`, it has no shadow to keep in step, and the entry permits
    /// the fetch. `None` is "synchronise and look", never a refusal — see
    /// [`Tlb::data_hit`], which is the same probe for the other half.
    #[inline]
    #[must_use]
    pub fn fetch_hit(&self, linear: u64, generation: u64, user: bool) -> Option<u64> {
        #[cfg(feature = "jit")]
        if self.shadow.is_some() {
            return None;
        }
        if self.generation != generation {
            return None;
        }
        let page = linear >> 12;
        let entry = &self.insn[(page as usize) % ITLB_ENTRIES];
        (entry.page == page && (!user || entry.user) && !entry.no_execute).then_some(entry.frame)
    }

    /// The frame a **data** access to `linear` resolves to, if this buffer
    /// can answer on its own — [`Exec::translate_access`]'s hit, and nothing
    /// else of it.
    ///
    /// `None` is "ask `translate_access`", never a refusal: that function then
    /// finds the same entry and decides, or finds none and walks. So each
    /// condition here is one under which its hit branch would have returned
    /// this frame and changed nothing:
    ///
    /// * **The buffer is current** for `generation`. A stale one has to be
    ///   flushed first, and [`Tlb::sync`] is where that happens.
    /// * **There is no shadow.** A hit refreshes the compiled path's shadow
    ///   slot (`Exec::refresh_shadow`), which is a write this probe does not
    ///   make. Only a translating engine attaches one.
    /// * **The entry permits it without consulting `CR0.WP`**: a user access
    ///   needs the `U/S` bit; a write needs the `R/W` bit — with it set,
    ///   [`write_allowed`] is true whatever `WP` and the privilege are — and
    ///   needs the dirty bit already set, because a first write owes the walk
    ///   that sets it.
    ///
    /// The no-execute bit is not consulted, as it is not for a data access
    /// there either.
    #[inline]
    #[must_use]
    pub fn data_hit(&self, linear: u64, generation: u64, write: bool, user: bool) -> Option<u64> {
        #[cfg(feature = "jit")]
        if self.shadow.is_some() {
            return None;
        }
        if self.generation != generation {
            return None;
        }
        let page = linear >> 12;
        let entry = if matches!(self.buffers, Buffers::Split) {
            &self.data[(page as usize) % DTLB_ENTRIES]
        } else {
            &self.insn[(page as usize) % ITLB_ENTRIES]
        };
        let permitted = (!user || entry.user) && (!write || (entry.writable && entry.dirty));
        (entry.page == page && permitted).then_some(entry.frame)
    }

    /// Record a translation in the half `fetch` selects.
    pub fn insert(&mut self, entry: TlbEntry, fetch: bool) {
        if self.in_data(fetch) {
            self.data[(entry.page as usize) % DTLB_ENTRIES] = entry;
            // Whatever the shadow held at this index belonged to the page this
            // insert has just evicted, in *both* sets — this core's data array
            // is one array for loads and stores alike, so a load's walk evicts
            // the entry a store was using. `Exec::refresh_shadow` rewrites the
            // one set this walk was actually for, immediately after.
            #[cfg(feature = "jit")]
            if let Some(shadow) = self.shadow.as_mut() {
                shadow.invalidate_page(entry.page << 12);
            }
        } else {
            self.insn[(entry.page as usize) % ITLB_ENTRIES] = entry;
        }
    }

    /// How many entries hold a translation, across both halves. Diagnostics
    /// only — software cannot see this, and nothing guest-visible may depend
    /// on it.
    #[must_use]
    pub fn occupancy(&self) -> usize {
        let live = |e: &&TlbEntry| e.page != TlbEntry::EMPTY;
        self.insn.iter().filter(live).count() + self.data.iter().filter(live).count()
    }
}

/// The page-fault error code for one failed access.
///
/// `present` is whether the page *was* present — a protection violation — as
/// opposed to a missing translation.
#[must_use]
pub const fn fault_code(present: bool, write: bool, user: bool) -> u32 {
    let mut code = 0;
    if present {
        code |= pf::PROTECTION;
    }
    if write {
        code |= pf::WRITE;
    }
    if user {
        code |= pf::USER;
    }
    code
}

/// Whether a write is permitted through an entry with these effective bits.
///
/// The supervisor case is the interesting one. On a 386 the kernel may write
/// any present page whatever the read-only bit says; the 486 added `CR0.WP`
/// so that it could be made to obey, which is what copy-on-write in kernel
/// space needs. Passing `wp` false therefore models a 386 exactly.
#[must_use]
pub const fn write_allowed(writable: bool, user_access: bool, wp: bool) -> bool {
    if writable {
        return true;
    }
    !user_access && !wp
}

// ---------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------

/// What one access is asking for, as the walk needs to know it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Access {
    /// The access writes.
    pub write: bool,
    /// The access is made at privilege level 3.
    pub user: bool,
    /// The access is an instruction fetch, so execute-disable applies.
    pub fetch: bool,
}

impl Access {
    /// A supervisor read — how the processor walks its own structures.
    pub const SYSTEM: Access = Access {
        write: false,
        user: false,
        fetch: false,
    };

    /// A data read or write at a privilege level.
    #[must_use]
    pub const fn data(write: bool, user: bool) -> Access {
        Access {
            write,
            user,
            fetch: false,
        }
    }

    /// An instruction fetch at a privilege level.
    #[must_use]
    pub const fn fetch(user: bool) -> Access {
        Access {
            write: false,
            user,
            fetch: true,
        }
    }
}

/// The parts of the system register file a walk depends on.
///
/// Passed as a value rather than borrowed from `Sys` so that the debug walk,
/// which holds a snapshot, and the executing walk, which holds the live state,
/// go through exactly the same code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tables {
    /// Which scheme is in force.
    pub mode: Mode,
    /// `CR3`, in its raw form; the mode decides how much of it is the base.
    pub cr3: u64,
    /// `CR4.PSE`: 4 MiB pages in a legacy walk.
    pub pse: bool,
    /// `EFER.NXE`: bit 63 of an entry means execute-disable rather than
    /// reserved.
    pub nxe: bool,
    /// `CR0.WP`: the supervisor obeys the read-only bit.
    pub wp: bool,
}

/// One completed walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Walk {
    /// The physical address the linear one translates to.
    pub phys: u64,
    /// The effective `U/S` bit: the conjunction across every level that has
    /// one.
    pub user: bool,
    /// The effective `R/W` bit.
    pub writable: bool,
    /// The effective execute-disable bit: the *disjunction* across levels,
    /// because any level may forbid execution.
    pub no_execute: bool,
    /// Whether the entry that maps the page is global.
    pub global: bool,
    /// The entries the walk read, top-down: `(physical address, value)`.
    pub entries: [(u64, u64); 4],
    /// How many of `entries` are filled.
    pub depth: u8,
}

impl Walk {
    /// The entry that maps the page — the last one read.
    #[must_use]
    pub const fn leaf(&self) -> (u64, u64) {
        self.entries[(self.depth as usize) - 1]
    }
}

/// Why a walk did not produce a translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkFail {
    /// An entry had its present bit clear.
    NotPresent,
    /// An entry had a reserved bit set.
    Reserved,
}

/// Walk the page tables for one linear address, reading entries through
/// `read` and writing nothing.
///
/// `read` takes a physical address and an entry width in bytes. Making it a
/// parameter is what lets the executing walk charge bus cycles and the debug
/// walk use `MemAttrs::DEBUG` without either of them owning a second copy of
/// the walk itself.
///
/// The permission bits are returned rather than checked: whether an access is
/// *allowed* depends on `CR0.WP` and on whether it was a fetch, and deciding
/// that here would mean the debug walk — which must answer "where is this
/// page" regardless of permissions — could not share the code.
///
/// # Errors
///
/// [`WalkFail::NotPresent`] or [`WalkFail::Reserved`], which the caller turns
/// into a page fault with the right error code.
///
/// # Panics
///
/// If called with [`Mode::Off`], which has no walk to do.
pub fn walk<R>(t: Tables, linear: u64, read: &mut R) -> Result<Walk, WalkFail>
where
    R: FnMut(u64, u8) -> u64,
{
    let levels = t.mode.levels();
    assert!(levels > 0, "Mode::Off has no walk");
    let width = t.mode.entry_bytes();
    let mut table = t.cr3 & t.mode.cr3_mask();
    let mut user = true;
    let mut writable = true;
    let mut no_execute = false;
    let mut entries = [(0u64, 0u64); 4];

    // The shift of the top level's index. Each level below it moves down by
    // `index_bits`, so 10/10/12, 2/9/9/12 and 9/9/9/9/12 all come out of the
    // same two lines.
    let mut shift = 12 + t.mode.index_bits() * u32::from(levels - 1);
    for level in 0..levels {
        let bits = if level == 0 {
            t.mode.top_index_bits()
        } else {
            t.mode.index_bits()
        };
        let index = (linear >> shift) & ((1u64 << bits) - 1);
        let addr = table.wrapping_add(index * u64::from(width));
        let entry = read(addr, width);
        entries[level as usize] = (addr, entry);
        if entry & pte::PRESENT == 0 {
            return Err(WalkFail::NotPresent);
        }
        if reserved_set(t, entry, level, levels) {
            return Err(WalkFail::Reserved);
        }
        if t.mode.level_perms(level) {
            user &= entry & pte::USER != 0;
            writable &= entry & pte::WRITABLE != 0;
            if t.nxe {
                no_execute |= entry & pte::NX != 0;
            }
        }

        let last = level + 1 == levels;
        let large = !last && entry & pte::PAGE_SIZE != 0 && large_allowed(t, level);
        if last || large {
            let frame_mask = if width == 4 {
                if large { pte::FRAME_4M } else { pte::FRAME32 }
            } else {
                pte::FRAME64
            };
            // A large page's frame is masked at *its* granularity and the
            // offset is everything below it, computed from the shift this
            // level was reached at — so 4 MiB, 2 MiB and 1 GiB need no
            // special cases of their own.
            let page_shift = if large { shift } else { 12 };
            let page_mask = (1u64 << page_shift) - 1;
            return Ok(Walk {
                phys: ((entry & frame_mask) & !page_mask) | (linear & page_mask),
                user,
                writable,
                no_execute,
                global: entry & pte::GLOBAL != 0,
                entries,
                depth: level + 1,
            });
        }
        table = entry
            & if width == 4 {
                pte::FRAME32
            } else {
                pte::FRAME64
            };
        shift -= t.mode.index_bits();
    }
    unreachable!("the last level always returns")
}

/// Whether this entry sets a bit the mode reserves.
///
/// Two are checked, and they are the two a real guest trips over: `PS` in a
/// level that has no large-page form, and `NX` without `EFER.NXE`. The
/// physical-address bits above the part's width are not checked, because this
/// core's address space is narrower than 52 bits anyway and rejecting them
/// would fault on an address nothing could have reached.
const fn reserved_set(t: Tables, entry: u64, level: u8, levels: u8) -> bool {
    if !t.nxe && t.mode.entry_bytes() == 8 && entry & pte::NX != 0 {
        return true;
    }
    // `PS` in the last level is the page-attribute-table bit, not a size.
    //
    // And in a **32-bit** page directory with `CR4.PSE` clear it is not a
    // size either, nor reserved: it is ignored, and the entry names a page
    // table like any other. *Intel SDM* volume 3A §5.3: "If CR4.PSE = 0 or
    // the PDE's PS flag is 0, a 4-KByte naturally aligned page table is
    // located at the physical address specified in bits 31:12 of the PDE",
    // and Table 5-5's row for bit 7: "If CR4.PSE = 1, must be 0 (otherwise,
    // this entry maps a 4-MByte page; see Table 5-4); otherwise, ignored".
    // A 386 has no `CR4` at all, so on that part every directory entry is
    // this case.
    if matches!(t.mode, Mode::Legacy) {
        return false;
    }
    if entry & pte::PAGE_SIZE != 0 && level + 1 < levels && !large_allowed(t, level) {
        return true;
    }
    false
}

/// Whether a `PS` bit at this level really means a large page.
///
/// A legacy directory entry needs `CR4.PSE`; a PAE or IA-32e directory entry
/// always may; a `PML4` entry never may; and an IA-32e pointer-table entry
/// maps a 1 GiB page, which this core supports because the walk falls out of
/// the same arithmetic and refusing would be a special case rather than a
/// saving.
const fn large_allowed(t: Tables, level: u8) -> bool {
    match t.mode {
        Mode::Off => false,
        Mode::Legacy => t.pse && level == 0,
        Mode::Pae => level == 1,
        Mode::Ia32e => level == 1 || level == 2,
    }
}

use super::exec::{Ex, Exec, Fault, VEC_PF};
use crate::core::device::DebugTranslation;
use crate::core::space::{AddressSpace, MemAttrs};
use crate::core::value::Width;

impl Exec<'_> {
    /// Turn a linear address into a physical one.
    ///
    /// `access` describes the access being made, not the page: it decides
    /// which permission bits are consulted and what the error code says if the
    /// access is refused.
    ///
    /// The caller checks [`super::prot::Sys::paging`] first — an unpaged
    /// processor has no translation to do and no accessed bits to set, and
    /// going through here anyway would charge phantom bus cycles per access.
    pub(super) fn translate_access(&mut self, linear: u64, access: Access) -> Ex<u64> {
        let generation = self.mem.generation();
        self.state.tlb.sync(generation);
        let t = self.state.sys.tables(self.cfg.features);
        let write = access.write;
        let user = access.user;

        if let Some(entry) = self.state.tlb.get(linear, access.fetch) {
            let allowed = (!user || entry.user)
                && (!write || write_allowed(entry.writable, user, t.wp))
                && !(access.fetch && entry.no_execute);
            if allowed && (!write || entry.dirty) {
                // A hit fills no entry, so nothing invalidated the shadow's
                // slot and nothing is about to rewrite it. That is exactly the
                // case the shadow would otherwise never reach: a page whose
                // entry was made by a *load* walk has an empty store set, and
                // its dirty bit is usually already set, so every later store to
                // it returns here and the inlined path would never once be
                // taken. The guard is one index and one compare.
                #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
                self.refresh_shadow(access, linear, entry.frame | (linear & 0xfff), false);
                return Ok(entry.frame | (linear & 0xfff));
            }
            if !allowed {
                return Err(self.page_fault(linear, access, true, entry.no_execute));
            }
            // Permitted, but the dirty bit is not set yet. Fall through to the
            // walk so that the write reaches the page table, because software
            // can see when it does.
        }

        let walked = {
            let mut read = |addr: u64, width: u8| -> u64 { self.phys_read(addr, width) };
            match walk(t, linear, &mut read) {
                Ok(w) => w,
                Err(fail) => {
                    let present = matches!(fail, WalkFail::Reserved);
                    let mut fault = self.page_fault(linear, access, present, false);
                    if matches!(fail, WalkFail::Reserved) {
                        fault.error = fault.error.map(|e| e | pf::RESERVED);
                    }
                    return Err(fault);
                }
            }
        };

        if (user && !walked.user)
            || (write && !write_allowed(walked.writable, user, t.wp))
            || (access.fetch && walked.no_execute)
        {
            return Err(self.page_fault(linear, access, true, walked.no_execute));
        }

        // The accessed and dirty bits are written by the walk itself, which is
        // why a translation-lookaside buffer has to exist here: without one,
        // every access would rewrite them and a kernel watching for the write
        // would see the wrong thing.
        let width = t.mode.entry_bytes();
        let depth = usize::from(walked.depth);
        for (level, (addr, value)) in walked.entries.iter().copied().enumerate().take(depth) {
            let mut want = pte::ACCESSED;
            if level + 1 == depth && write {
                want |= pte::DIRTY;
            }
            if value & want != want {
                self.phys_write(addr, width, value | want);
            }
        }

        let (_, leaf) = walked.leaf();
        self.state.tlb.insert(
            TlbEntry {
                page: linear >> 12,
                frame: walked.phys & !0xfff,
                user: walked.user,
                writable: walked.writable,
                no_execute: walked.no_execute,
                dirty: leaf & pte::DIRTY != 0 || write,
            },
            access.fetch,
        );
        // In lockstep with the insert above, at the same index, for the same
        // linear page — which is the whole of what makes an inlined access
        // indistinguishable from this one. A hit in the shadow then implies a
        // hit here, so the walk it skips is a walk that has already happened
        // and has already been charged.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        self.refresh_shadow(access, linear, walked.phys, true);
        Ok(walked.phys)
    }

    /// Write the shadow's slot for this page, so a compiled access may serve it
    /// without calling back.
    ///
    /// Loads and stores only — the backend inlines nothing else
    /// (`jit::x86::compile`, `Compiler::inlinable`) — and only under the
    /// conditions that make a hit here mean exactly what a hit in this core's
    /// own buffer means:
    ///
    /// * **The A20 gate must be open.** `Exec::masked` folds bit 20 out of the
    ///   physical address on the way to the bus, and the shadow's host pointer
    ///   was resolved from the address *before* that fold. With the gate shut
    ///   the two are different pages. `lift::World::of` refuses a machine with
    ///   the gate shut for its own reason, so nothing compiled can read what
    ///   this refusal keeps out — but a fill is cheaper to skip than to reason
    ///   about later.
    /// * **A store entry is filled only by a walk *for a store*.** That walk is
    ///   what checked `R/W` against `CR0.WP` and what set the leaf's dirty bit;
    ///   filling the store set from a read's answer would lose both, and this
    ///   core's read hit does not consult either.
    /// * **A write's answer also fills the load set.** One walk, two sets,
    ///   because a page this core may write at this privilege is a page it may
    ///   read at it — and a read-modify-write instruction would otherwise walk
    ///   twice for the two halves of one access.
    ///
    /// `phys` is the **whole** physical address, offset included, and not the
    /// frame: `jit::Tlb::fill` refuses a page whose virtual and physical offsets
    /// disagree, because a translation preserves them and one that does not is
    /// not a page translation. Handing it a frame refuses every page but the
    /// one an access happens to reach at offset zero.
    ///
    /// The privilege rides in the tag rather than being checked here, which is
    /// what lets a supervisor entry and a user entry for the same page coexist
    /// at one index the way this core's own buffer cannot: the tag is compared
    /// by generated code, so a level that does not match is a miss and a miss
    /// is the slow path.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    fn refresh_shadow(&mut self, access: Access, linear: u64, phys: u64, walked: bool) {
        if access.fetch || self.lines.a20_mask() != u32::MAX {
            return;
        }
        let ctx = crate::jit::Context {
            level: if access.user { 3 } else { 0 },
            translating: true,
        };
        let Some(shadow) = self.state.tlb.shadow_mut() else {
            return;
        };
        let kind = if access.write {
            crate::ir::AccessKind::Store
        } else {
            crate::ir::AccessKind::Load
        };
        if walked {
            shadow.fill(kind, linear, phys, ctx);
            // A walk for a store answers the load's question too, and a
            // read-modify-write would otherwise walk twice for the two halves of
            // one access. Only on the walk: doing it on a *hit* would re-probe
            // the flat view every time a store page and a load page shared an
            // index, which is a per-access cost where a walk is a per-page one.
            if access.write {
                shadow.fill(crate::ir::AccessKind::Load, linear, phys, ctx);
            }
        } else if !shadow.caches(kind, linear, ctx) {
            shadow.fill(kind, linear, phys, ctx);
        }
    }

    /// The table an inlined access of this kind resolves through, if generated
    /// code may use it.
    ///
    /// Read once per block by `cpu::x86::engine`'s [`FastMem`] implementation.
    /// Three refusals, each a case where a hit would not mean what a hit in
    /// this core's own path means:
    ///
    /// * **paging off**, where nothing fills this table and the shadow's
    ///   entries were all taken under a translation that is no longer running;
    /// * **the A20 gate shut**, for the reason [`Exec::refresh_shadow`] gives;
    /// * **no shadow**, which is every part with [`Buffers::Unified`] and every
    ///   build with no translation runtime.
    ///
    /// [`FastMem`]: crate::jit::FastMem
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    pub(super) fn mem_plan(&mut self, kind: crate::ir::AccessKind) -> Option<crate::jit::MemPlan> {
        if !self.state.sys.paging() || self.lines.a20_mask() != u32::MAX {
            return None;
        }
        let ctx = crate::jit::Context {
            level: if self.cpl() == 3 { 3 } else { 0 },
            translating: true,
        };
        let generation = self.mem.generation();
        self.state.tlb.sync(generation);
        let shadow = self.state.tlb.shadow_mut()?;
        Some(shadow.plan(kind, ctx))
    }

    /// A data read or write — the common case, and the one every operand
    /// takes.
    ///
    /// Answered from [`Tlb::data_hit`] where the buffer can answer alone, so
    /// that a hit is a probe inlined at the access and the walk — with the
    /// control-register reads that assemble its inputs (`Sys::tables`), which
    /// a hit never looks at — stays out of line behind it.
    #[inline]
    pub(super) fn translate(&mut self, linear: u64, write: bool, user: bool) -> Ex<u64> {
        if let Some(frame) = self
            .state
            .tlb
            .data_hit(linear, self.mem.generation(), write, user)
        {
            // Under the probe's conditions the full path is its hit branch,
            // which charges nothing and writes nothing, so asking it as well
            // changes no state — and makes every data access of every debug
            // test a comparison of the two.
            debug_assert_eq!(
                self.translate_access(linear, Access::data(write, user)),
                Ok(frame | (linear & 0xfff)),
                "the inlined data-TLB probe and the full path disagree"
            );
            return Ok(frame | (linear & 0xfff));
        }
        self.translate_access(linear, Access::data(write, user))
    }

    /// Latch `CR2` and build the page fault for a refused access.
    fn page_fault(&mut self, linear: u64, access: Access, present: bool, nx: bool) -> Fault {
        self.state.sys.cr2 = linear;
        let mut code = fault_code(present, access.write, access.user);
        // The instruction-fetch bit exists only where execute-disable does;
        // reporting it otherwise would tell a handler about a distinction its
        // processor cannot make.
        if access.fetch && nx {
            code |= pf::FETCH;
        }
        Fault::coded(VEC_PF, code)
    }
}

/// Where a linear address lives, as a debugger asks it — **without touching
/// anything**.
///
/// The executing walk cannot be reused here, and that is the whole reason
/// `Device::debug_translate` is a separate entry point: the real walk sets the
/// accessed and dirty bits, fills the TLB and latches `CR2`. Every one of
/// those is guest-visible, and a debugger that caused them would be changing
/// what it came to look at (`ROADMAP.md` §15, invariant 5). So this shares the
/// [`walk`] and not the side effects: it reads every entry with
/// `MemAttrs::DEBUG` — a page table can sit under an MMIO region — and
/// answers *where the page is*, not whether an access would be allowed. A
/// debugger showing a user page while the core is in ring 0 is doing its job.
pub(super) fn debug_translate(
    sys: &super::prot::Sys,
    features: super::Features,
    space: &AddressSpace,
    linear: u64,
) -> DebugTranslation {
    let t = sys.tables(features);
    if matches!(t.mode, Mode::Off) {
        // Not a failure to translate: with `CR0.PG` clear the linear address
        // *is* the physical one, and saying so is a different fact from "the
        // tables map nothing here".
        return DebugTranslation::Identity;
    }
    let mut failed = false;
    let mut read = |addr: u64, width: u8| -> u64 {
        let w = if width == 4 { Width::U32 } else { Width::U64 };
        match space.read(addr, w, MemAttrs::DEBUG) {
            Ok(value) => value,
            Err(_) => {
                failed = true;
                0
            }
        }
    };
    match walk(t, linear, &mut read) {
        Ok(w) if !failed => DebugTranslation::Mapped(w.phys),
        _ => DebugTranslation::Unmapped,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn an_error_code_names_the_three_things_a_handler_branches_on() {
        assert_eq!(fault_code(false, false, false), 0);
        assert_eq!(fault_code(true, false, false), 1);
        assert_eq!(fault_code(false, true, false), 2);
        assert_eq!(fault_code(true, true, true), 7);
    }

    #[test]
    fn the_kernel_may_write_a_read_only_page_only_without_write_protect() {
        // A 386 has no CR0.WP, so this is what a 386 does.
        assert!(write_allowed(false, false, false));
        // A 486 with WP set obeys the page tables even in ring 0.
        assert!(!write_allowed(false, false, true));
        // User space never gets the exemption.
        assert!(!write_allowed(false, true, false));
        assert!(write_allowed(true, true, true));
    }

    /// An entry mapping `page` to a distinguishable frame.
    fn entry_for(page: u64) -> TlbEntry {
        TlbEntry {
            page,
            frame: page << 12 | 0x9000_0000,
            user: true,
            writable: true,
            no_execute: false,
            dirty: true,
        }
    }

    #[test]
    fn a_lookup_misses_after_a_flush_and_after_an_invalidate() {
        let mut tlb = Tlb::new(Buffers::Split);
        let entry = entry_for(0x1_2345);
        tlb.insert(entry, false);
        assert_eq!(
            tlb.get(0x1234_5678, false).map(|e| e.frame),
            Some(entry.frame)
        );
        // A different page in the same slot is a miss, not a wrong hit.
        assert!(
            tlb.get(0x1234_5678 + (DTLB_ENTRIES as u64) * 0x1000, false)
                .is_none()
        );
        tlb.invalidate(0x1234_5000);
        assert!(tlb.get(0x1234_5678, false).is_none());

        tlb.insert(entry, false);
        assert_eq!(tlb.occupancy(), 1);
        tlb.flush();
        assert_eq!(tlb.occupancy(), 0);
    }

    #[test]
    fn a_topology_change_invalidates_every_translation() {
        let mut tlb = Tlb::new(Buffers::Split);
        tlb.sync(7);
        tlb.insert(entry_for(4), true);
        tlb.insert(entry_for(5), false);
        assert!(tlb.get(0x4000, true).is_some());
        tlb.sync(7);
        assert!(tlb.get(0x4000, true).is_some());
        tlb.sync(8);
        // Both halves, not just the one the next access happens to use.
        assert!(tlb.get(0x4000, true).is_none());
        assert!(tlb.get(0x5000, false).is_none());
    }

    #[test]
    fn a_split_buffer_lets_a_data_access_miss_without_evicting_the_code_page() {
        // The whole point of the split, stated as the thing a lifted block
        // depends on: a code translation survives any number of data accesses
        // that collide with it in a unified index.
        let mut tlb = Tlb::new(Buffers::Split);
        let code = 0x10;
        tlb.insert(entry_for(code), true);
        for n in 1..8u64 {
            // Pages that land in the *instruction* array's slot for `code`.
            tlb.insert(entry_for(code + n * ITLB_ENTRIES as u64), false);
        }
        assert!(tlb.get(code << 12, true).is_some());
    }

    #[test]
    fn a_unified_buffer_is_the_thirty_two_slot_array_a_386_documents() {
        // A 386 and a 486 have one buffer, so the same access pattern *does*
        // throw the code translation away — and the data half is never
        // touched, so this really is the pre-split array and not a wider one.
        let mut tlb = Tlb::new(Buffers::Unified);
        let code = 0x10;
        tlb.insert(entry_for(code), true);
        tlb.insert(entry_for(code + ITLB_ENTRIES as u64), false);
        assert!(tlb.get(code << 12, true).is_none());
        assert_eq!(tlb.occupancy(), 1);
        // And a data lookup finds what a fetch inserted, which is what "one
        // buffer" means.
        tlb.insert(entry_for(code), true);
        assert!(tlb.get(code << 12, false).is_some());
    }

    #[test]
    fn invlpg_reaches_both_halves() {
        let mut tlb = Tlb::new(Buffers::Split);
        // A page whose two slots differ: 0x21 % 32 == 1, 0x21 % 64 == 33.
        let page = 0x21;
        tlb.insert(entry_for(page), true);
        tlb.insert(entry_for(page), false);
        assert_eq!(tlb.occupancy(), 2);
        tlb.invalidate(page << 12);
        assert_eq!(tlb.occupancy(), 0);
    }

    #[test]
    fn the_split_is_a_property_of_the_part_and_the_pentium_is_where_it_starts() {
        use super::super::Variant;
        // The 486 is the one that gets assumed wrong: it added an on-chip
        // cache, `CR0.WP` and `INVLPG`, and kept the 386's single buffer.
        assert_eq!(Variant::I80386.buffers(), Buffers::Unified);
        assert_eq!(Variant::I80486.buffers(), Buffers::Unified);
        assert_eq!(Variant::X86_64.buffers(), Buffers::Split);
    }

    /// Walk over a list of `(address, value)` pairs, so the four modes can be
    /// checked without a whole machine.
    fn walk_over(t: Tables, linear: u64, table: &[(u64, u64)]) -> Result<Walk, WalkFail> {
        let mut reads: Vec<u64> = Vec::new();
        let mut read = |addr: u64, _w: u8| -> u64 {
            reads.push(addr);
            table
                .iter()
                .find(|(a, _)| *a == addr)
                .map_or(0, |(_, v)| *v)
        };
        walk(t, linear, &mut read)
    }

    fn tables(mode: Mode, cr3: u64) -> Tables {
        Tables {
            mode,
            cr3,
            pse: true,
            nxe: true,
            wp: false,
        }
    }

    #[test]
    fn a_legacy_walk_indexes_ten_bits_then_ten_then_twelve() {
        // 80386 PRM §5.2: directory index is bits 31-22, table index 21-12.
        let t = tables(Mode::Legacy, 0x1000);
        let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
        // 0x0080_4123: directory entry 2, table entry 4, offset 0x123.
        let w = walk_over(
            t,
            0x0080_4123,
            &[
                (0x1000 + 2 * 4, 0x2000 | flags),
                (0x2000 + 4 * 4, 0x9000 | flags),
            ],
        )
        .expect("both levels present");
        assert_eq!(w.phys, 0x9123);
        assert_eq!(w.depth, 2);
        assert!(w.user && w.writable);
    }

    #[test]
    fn a_legacy_directory_entry_with_ps_maps_four_megabytes() {
        let t = tables(Mode::Legacy, 0x1000);
        let w = walk_over(
            t,
            0x0080_4123,
            &[(
                0x1000 + 2 * 4,
                0x0080_0000 | pte::PRESENT | pte::WRITABLE | pte::PAGE_SIZE,
            )],
        )
        .expect("the directory entry maps the page itself");
        // The offset within a 4 MiB page is the low 22 bits.
        assert_eq!(w.phys, 0x0080_0000 | 0x4123);
        assert_eq!(w.depth, 1);
    }

    /// *Intel SDM* volume 3A §5.3, Table 5-5, bit 7 of a 32-bit page-directory
    /// entry: "If CR4.PSE = 1, must be 0 (otherwise, this entry maps a 4-MByte
    /// page; see Table 5-4); otherwise, ignored". This used to be a
    /// reserved-bit page fault, and a test here said so.
    #[test]
    fn a_directory_entry_with_ps_and_no_cr4_pse_names_a_page_table() {
        let mut t = tables(Mode::Legacy, 0x1000);
        t.pse = false;
        let w = walk_over(
            t,
            0x0080_4123,
            &[
                (0x1000 + 2 * 4, 0x0080_0000 | pte::PRESENT | pte::PAGE_SIZE),
                (0x0080_0000 + 4 * 4, 0x0123_4000 | pte::PRESENT),
            ],
        )
        .expect("PS without CR4.PSE is ignored, and the walk goes on");
        assert_eq!(w.phys, 0x0123_4123, "through the page table");
        assert_eq!(w.depth, 2);
        // With `CR4.PSE` set the same entry is the 4 MiB page it says it is.
        t.pse = true;
        let w = walk_over(
            t,
            0x0080_4123,
            &[(0x1000 + 2 * 4, 0x0080_0000 | pte::PRESENT | pte::PAGE_SIZE)],
        )
        .expect("a large page");
        assert_eq!(w.depth, 1);
    }

    #[test]
    fn a_pae_pointer_table_has_four_entries_and_no_permission_bits() {
        // SDM volume 3 §4.4.2: CR3 is 32-byte aligned, the index is two bits,
        // and a PDPTE carries no R/W or U/S.
        let t = tables(Mode::Pae, 0xff20);
        let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
        let w = walk_over(
            t,
            0xc040_2123,
            &[
                // Bits 31-30 of 0xc040_2123 are 3.
                (0xff20 + 3 * 8, 0x2_0000 | pte::PRESENT),
                // Bits 29-21 are 2.
                (0x2_0000 + 2 * 8, 0x3_0000 | flags),
                // Bits 20-12 are 2.
                (0x3_0000 + 2 * 8, 0x4_0000 | flags),
            ],
        )
        .expect("three levels present");
        assert_eq!(w.phys, 0x4_0123);
        assert_eq!(w.depth, 3);
        // The pointer entry set neither bit, and it must not have narrowed the
        // permissions to nothing.
        assert!(w.user && w.writable);
    }

    #[test]
    fn an_ia32e_walk_descends_four_levels_of_nine_bits() {
        let t = tables(Mode::Ia32e, 0x1000);
        let linear = 0x0000_7f80_1234_5678u64;
        let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
        let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
        let w = walk_over(
            t,
            linear,
            &[
                (0x1000 + i(39), 0x2000 | flags),
                (0x2000 + i(30), 0x3000 | flags),
                (0x3000 + i(21), 0x4000 | flags),
                (0x4000 + i(12), 0x5000 | flags),
            ],
        )
        .expect("four levels present");
        assert_eq!(w.phys, 0x5678);
        assert_eq!(w.depth, 4);
    }

    #[test]
    fn an_ia32e_directory_entry_with_ps_maps_two_megabytes() {
        let t = tables(Mode::Ia32e, 0x1000);
        let linear = 0x0000_0000_0020_3456u64;
        let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
        let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
        let w = walk_over(
            t,
            linear,
            &[
                (0x1000 + i(39), 0x2000 | flags),
                (0x2000 + i(30), 0x3000 | flags),
                (0x3000 + i(21), 0x20_0000 | flags | pte::PAGE_SIZE),
            ],
        )
        .expect("the directory entry maps the page");
        assert_eq!(w.phys, 0x20_0000 | 0x3456);
        assert_eq!(w.depth, 3);
    }

    #[test]
    fn an_ia32e_pointer_entry_with_ps_maps_a_gigabyte() {
        let t = tables(Mode::Ia32e, 0x1000);
        let linear = 0x0000_0000_4020_3456u64;
        let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
        let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
        let w = walk_over(
            t,
            linear,
            &[
                (0x1000 + i(39), 0x2000 | flags),
                (0x2000 + i(30), 0x4000_0000 | flags | pte::PAGE_SIZE),
            ],
        )
        .expect("the pointer entry maps the page");
        assert_eq!(w.phys, 0x4000_0000 | 0x0020_3456);
        assert_eq!(w.depth, 2);
    }

    #[test]
    fn a_pml4_entry_may_not_set_ps() {
        let t = tables(Mode::Ia32e, 0x1000);
        let err = walk_over(t, 0, &[(0x1000, 0x2000 | pte::PRESENT | pte::PAGE_SIZE)])
            .expect_err("PS is reserved in a PML4 entry");
        assert_eq!(err, WalkFail::Reserved);
    }

    #[test]
    fn the_execute_disable_bit_is_reserved_without_efer_nxe() {
        let mut t = tables(Mode::Ia32e, 0x1000);
        t.nxe = false;
        let err = walk_over(t, 0, &[(0x1000, 0x2000 | pte::PRESENT | pte::NX)])
            .expect_err("bit 63 is reserved with NXE clear");
        assert_eq!(err, WalkFail::Reserved);
    }

    #[test]
    fn permissions_are_the_conjunction_of_every_level() {
        let t = tables(Mode::Ia32e, 0x1000);
        // A user page under a supervisor-only entry is not user-accessible,
        // and a writable page under a read-only one is not writable.
        let w = walk_over(
            t,
            0,
            &[
                (0x1000, 0x2000 | pte::PRESENT | pte::WRITABLE),
                (0x2000, 0x3000 | pte::PRESENT | pte::WRITABLE | pte::USER),
                (0x3000, 0x4000 | pte::PRESENT | pte::USER),
                (0x4000, 0x5000 | pte::PRESENT | pte::WRITABLE | pte::USER),
            ],
        )
        .expect("present at every level");
        assert!(!w.user);
        assert!(!w.writable);
    }

    #[test]
    fn a_missing_entry_reports_which_kind_of_failure_it_was() {
        let t = tables(Mode::Ia32e, 0x1000);
        assert_eq!(walk_over(t, 0, &[]), Err(WalkFail::NotPresent));
    }
}
