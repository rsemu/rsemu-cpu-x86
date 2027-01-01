use super::*;
use crate::differential::{self, Case};
use crate::paging::pte;
use crate::{Engine, X86};
use rsemu_core::space::{RamStore, Region};

/// A core on `space`, in the world `case` describes, running on `engine`.
fn core(case: &Case, space: Arc<AddressSpace>, engine: Engine) -> X86 {
    differential::oracle(case, space).with_engine(engine)
}

/// The byte the open bus is holding — architectural state that is in the
/// snapshot and therefore in the machine's state hash, and the one column
/// a translated block gets wrong for free because it makes no fetches.
fn open_bus(cpu: &X86) -> u8 {
    cpu.session.lock().state.open_bus
}

/// A one-register block that asserts this core's `INTR` pin when it is
/// read, and does nothing else.
#[derive(Debug)]
struct RaiseOnRead {
    cpu: rsemu_core::sync::Mutex<alloc::sync::Weak<X86>>,
}

impl rsemu_core::space::MemOps for RaiseOnRead {
    fn read(&self, _offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        if attrs.debug {
            return Ok(());
        }
        if let Some(cpu) = self.cpu.lock().upgrade() {
            cpu.set_intr_vector(0x20);
            cpu.set_intr(true);
        }
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        if let Some(cpu) = self.cpu.lock().upgrade() {
            cpu.set_intr_vector(0x20);
            cpu.set_intr(true);
        }
        Ok(())
    }
}

/// `program` at [`differential::BASE`], with [`RaiseOnRead`] on the last
/// page of the data segment.
fn raising_core(engine: Engine, program: &[u8]) -> Arc<X86> {
    let case = Case::new(program.to_vec()).with_eflags(flags::ALWAYS_SET | flags::IF);
    let ram = Arc::new(RamStore::new(RAISER_RAM));
    for (n, byte) in program.iter().enumerate() {
        ram.write_u8(n as u64, *byte).expect("the program fits");
    }
    let dev = Arc::new(RaiseOnRead {
        cpu: rsemu_core::sync::Mutex::with_rank(
            rsemu_core::sync::LockRank::LEAF,
            alloc::sync::Weak::new(),
        ),
    });
    let space = AddressSpace::new("mem", 32);
    {
        let mut topo = space.topology();
        topo.map(Region::ram("ram", ram), differential::BASE)
            .expect("one region maps");
        topo.map(
            Region::io(
                "raiser",
                0x1000,
                Arc::clone(&dev) as Arc<dyn rsemu_core::space::MemOps>,
            ),
            differential::BASE + RAISER_RAM,
        )
        .expect("it does not overlap the RAM");
    }
    let cpu = Arc::new(core(&case, Arc::new(space), engine));
    *dev.cpu.lock() = Arc::downgrade(&cpu);
    cpu
}

/// How much plain RAM [`raising_core`] maps before the device page.
const RAISER_RAM: u64 = 3 * 4096;

/// A load from a device that raises `INTR`, three instructions from the
/// end of a lifted trace.
///
/// ```text
///   top:
///     8b 1d 00 30 00 00   mov ebx, [0x3000]   ; the device: raises INTR
///     40                  inc eax
///     40                  inc eax
///     40                  inc eax
///     eb f5               jmp top
/// ```
const RAISER: [u8; 11] = [
    0x8b, 0x1d, 0x00, 0x30, 0x00, 0x00, // mov ebx, [0x3000]
    0x40, // inc eax
    0x40, // inc eax
    0x40, // inc eax
    0xeb, 0xf5, // jmp top
];

/// The same, with a **store**. A store is only the last instruction of its
/// block under [`Smc::EndBlock`], which `admit` picks under paging; this
/// case is unpaged, so the policy is [`Smc::Guard`] and the three `inc`s
/// below are in the same block as the write that raises `INTR`.
///
/// ```text
///   top:
///     89 05 00 30 00 00   mov [0x3000], eax   ; the device: raises INTR
///     40                  inc eax
///     40                  inc eax
///     40                  inc eax
///     eb f5               jmp top
/// ```
const RAISER_STORE: [u8; 11] = [
    0x89, 0x05, 0x00, 0x30, 0x00, 0x00, // mov [0x3000], eax
    0x40, // inc eax
    0x40, // inc eax
    0x40, // inc eax
    0xeb, 0xf5, // jmp top
];

/// Both engines against the interpreter on `program`, which raises `INTR`
/// from inside a block.
fn agree_on_a_raiser(program: &[u8]) {
    for engine in [Engine::Jit, Engine::JitHost] {
        let interp = raising_core(Engine::Interp, program);
        let jit = raising_core(engine, program);
        for n in 0..4 {
            let a = interp.run_budget(4_000);
            let b = jit.run_budget(4_000);
            assert_eq!(a, b, "quantum {n}: different budgets under {engine:?}");
        }
        assert!(
            interp.is_halted(),
            "the fixture never took the interrupt, so it tested nothing"
        );
        assert_eq!(
            interp.regs().qword(0),
            jit.regs().qword(0),
            "EAX under {engine:?}: the interpreter says {:#x}, the JIT says {:#x}",
            interp.regs().qword(0),
            jit.regs().qword(0),
        );
        assert_eq!(interp.regs().rip, jit.regs().rip, "RIP under {engine:?}");
        assert_eq!(interp.cycles(), jit.cycles(), "cycles under {engine:?}");
    }
}

/// A legacy page **directory** that lives in a device rather than in DRAM,
/// and asserts `INTR` on the `at`-th walk that reads it.
///
/// Not a hypothetical shape. `CR3` is a guest-written register and
/// `paging::walk` masks it rather than range-checking it, and the entries
/// come back through `Exec::phys_read` — the ordinary address space, with
/// `MemAttrs::debug` clear — so whatever is mapped there answers and gets
/// to do what it likes. Every `pc-at` and `q35` board maps `pc.hpet` at
/// `0xfed0_0000` with constraints of `U32` and `U64`, which is exactly the
/// width of a legacy or an IA-32e descriptor read; the HPET is lazily
/// advanced, so answering catches it up to this core and requests a vector
/// for any comparator that expired. That is this device, with the
/// incidental parts removed.
#[derive(Debug)]
struct DirectoryThatRaises {
    cpu: rsemu_core::sync::Mutex<alloc::sync::Weak<X86>>,
    /// How many walks have read it, and which one raises.
    seen: rsemu_core::sync::AtomicU64,
    at: u64,
}

impl rsemu_core::space::MemOps for DirectoryThatRaises {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        // Only index 0 is ever asked for: every linear address this
        // fixture uses is below 4 MiB, so `linear >> 22` is zero.
        let word = if offset == 0 {
            differential::PTAB | pte::PRESENT | pte::WRITABLE
        } else {
            0
        };
        for (i, byte) in dst.iter_mut().enumerate() {
            *byte = (word >> (8 * i)) as u8;
        }
        if attrs.debug {
            return Ok(());
        }
        if self.seen.fetch_add(1, rsemu_core::sync::Ordering::Relaxed) == self.at
            && let Some(cpu) = self.cpu.lock().upgrade()
        {
            cpu.set_intr_vector(0x20);
            cpu.set_intr(true);
        }
        Ok(())
    }

    /// The walk's accessed-bit write-back lands here and is dropped, so
    /// the bit never sticks and every walk writes it again. Deterministic,
    /// identical under both engines, and deliberately silent: this fixture
    /// is about what a *read* can do.
    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        Ok(())
    }
}

/// Where [`DirectoryThatRaises`] is mapped, and therefore what `CR3`
/// points at: just past the eight physical pages a paged case uses, so
/// nothing overlaps.
const PDIR_DEV: u64 = differential::BASE + differential::PAGED_RAM_SIZE;

/// A paged core whose page directory is [`DirectoryThatRaises`].
///
/// The physical layout is `differential::machine`'s for a paged case —
/// the page table at [`differential::PTAB`], the four guest pages at
/// [`differential::PAGED_PROGRAM`] — with the *directory* moved out of
/// RAM and into the device. `map_pages`' own directory entry is the one
/// thing this does not write, because the device is it.
fn walking_core(engine: Engine, at: u64) -> Arc<X86> {
    let case = Case::new(alloc::vec![])
        .paged()
        .with_eflags(flags::ALWAYS_SET | flags::IF);
    let ram = Arc::new(RamStore::new(differential::PAGED_RAM_SIZE));
    let put = |at: u64, bytes: &[u8]| {
        for (n, byte) in bytes.iter().enumerate() {
            ram.write_u8(at - differential::BASE + n as u64, *byte)
                .expect("inside the physical RAM");
        }
    };
    put(differential::PAGED_PROGRAM, &INVLPG_LOOP);
    put(differential::PAGED_PROGRAM + 0x1000, &INVLPG_LOOP_TAIL);
    // The page table the device's one directory entry points at: the four
    // guest pages, identity in the sense that matters — linear `BASE + k`
    // pages onto physical `PAGED_PROGRAM + k` pages, which is what
    // `differential::map_pages` writes.
    let first = (differential::BASE >> 12) & 0x3ff;
    for k in 0..differential::RAM_SIZE / 4096 {
        let entry = (differential::PAGED_PROGRAM + k * 4096) | pte::PRESENT | pte::WRITABLE;
        put(
            differential::PTAB + 4 * (first + k),
            &(entry as u32).to_le_bytes(),
        );
    }
    let dir = Arc::new(DirectoryThatRaises {
        cpu: rsemu_core::sync::Mutex::with_rank(
            rsemu_core::sync::LockRank::LEAF,
            alloc::sync::Weak::new(),
        ),
        seen: rsemu_core::sync::AtomicU64::new(0),
        at,
    });
    let space = AddressSpace::new("mem", 32);
    {
        let mut topo = space.topology();
        topo.map(Region::ram("ram", ram), differential::BASE)
            .expect("one region maps");
        topo.map(
            Region::io(
                "directory",
                0x1000,
                Arc::clone(&dir) as Arc<dyn rsemu_core::space::MemOps>,
            ),
            PDIR_DEV,
        )
        .expect("it does not overlap the RAM");
    }
    let cpu = Arc::new(core(&case, Arc::new(space), engine));
    let mut sys = cpu.sys();
    sys.cr3 = PDIR_DEV;
    cpu.set_sys(sys);
    *dir.cpu.lock() = Arc::downgrade(&cpu);
    cpu
}

/// A loop that flushes its own translations and then runs **across a page
/// boundary**, so both of the two places a cold walk can happen are on it.
///
/// `INVLPG` is outside the lifted subset, so `advance` interprets it and
/// returns; the next call starts at `BASE + 0x0f` with nothing in the
/// translation buffer for this page and walks in [`admit`]'s **prologue**.
/// The `jmp` then leaves the page, and the successor's entry translation
/// is a second cold walk — this one inside `Frontend::enter`, at a
/// *chained* boundary, which is a different call site with the same
/// window.
///
/// ```text
///   top:                            ; linear BASE
///     40                inc eax
///     0f 01 3d 00100000 invlpg [0x1000]   ; the next page
///     0f 01 3d 00000000 invlpg [0]        ; this one, from on top of it
///     43                inc ebx
///     43                inc ebx
///     e9 ea0f0000       jmp  far          ; to BASE + 0x1000
/// ```
const INVLPG_LOOP: [u8; 22] = [
    0x40, // inc eax
    0x0f, 0x01, 0x3d, 0x00, 0x10, 0x00, 0x00, // invlpg [ds:0x1000]
    0x0f, 0x01, 0x3d, 0x00, 0x00, 0x00, 0x00, // invlpg [ds:0]
    0x43, // inc ebx
    0x43, // inc ebx
    0xe9, 0xea, 0x0f, 0x00, 0x00, // jmp BASE + 0x1000
];

/// The other page of [`INVLPG_LOOP`], at linear `BASE + 0x1000`.
///
/// ```text
///   far:
///     41 41 41          inc ecx  (three times)
///     e9 f8efffff       jmp top
/// ```
const INVLPG_LOOP_TAIL: [u8; 8] = [
    0x41, 0x41, 0x41, // inc ecx
    0xe9, 0xf8, 0xef, 0xff, 0xff, // jmp BASE
];

#[test]
fn a_walk_that_raises_intr_is_taken_where_the_interpreter_takes_it() {
    // The window `admit` closes with `Admitted::leave`, and the one the
    // module docs used to argue away with "on a PC that is empty — page
    // tables live in DRAM". Where a *board* puts them is not the question:
    // `CR3` is the guest's, and nothing between it and the bus says a
    // descriptor has to come out of RAM.
    //
    // `admit` asks the pins and *then* charges the entry fetch
    // translation, so the walk in between used to be unwatched: `INTR`
    // came up, nothing looked again, and the block ran on to its natural
    // end with `RIP` naming an instruction the interpreter had already
    // passed. Sweeping which walk raises puts the interrupt on the
    // prologue's translation and on a chained boundary's in turn.
    for engine in [Engine::Jit, Engine::JitHost] {
        let mut taken = 0usize;
        for at in 0..8u64 {
            let interp = walking_core(Engine::Interp, at);
            let jit = walking_core(engine, at);
            for n in 0..6 {
                let a = interp.run_budget(4_000);
                let b = jit.run_budget(4_000);
                assert_eq!(
                    a, b,
                    "walk {at}, quantum {n}: different budgets under {engine:?}"
                );
            }
            if interp.is_halted() {
                taken += 1;
            }
            assert_eq!(
                interp.regs().rip,
                jit.regs().rip,
                "walk {at} under {engine:?}: RIP {:#x} against {:#x}",
                interp.regs().rip,
                jit.regs().rip,
            );
            for r in 0..4u8 {
                assert_eq!(
                    interp.regs().qword(r),
                    jit.regs().qword(r),
                    "walk {at}, register {r} under {engine:?}"
                );
            }
            assert_eq!(
                interp.cycles(),
                jit.cycles(),
                "walk {at}: cycles under {engine:?}"
            );
            assert_eq!(
                interp.is_halted(),
                jit.is_halted(),
                "walk {at}: whether the core stopped, under {engine:?}"
            );
            let stats = jit.jit_stats().expect("a JIT core keeps statistics");
            assert!(stats.blocks > 0, "walk {at}: no block ran under {engine:?}");
        }
        assert!(
            taken > 0,
            "the fixture never took the interrupt under {engine:?}, so it \
                 proves nothing"
        );
    }
}

#[test]
fn a_load_that_raises_intr_is_taken_where_the_interpreter_takes_it() {
    agree_on_a_raiser(&RAISER);
}

#[test]
fn a_store_that_raises_intr_is_taken_where_the_interpreter_takes_it() {
    agree_on_a_raiser(&RAISER_STORE);
}

/// Every column a guest, a snapshot or a state hash can see, compared
/// between an interpreted core and a translated one.
///
/// `quanta` budgets of `budget` clocks each, handed out exactly as the
/// scheduler hands them out, so the *stopping point* is compared as well
/// as the arithmetic: a block that ran past a budget where an instruction
/// would not have puts the two cores on different instructions for the
/// rest of the run, and `State::debt` is what records that.
fn agree_on(case: &Case, engine: Engine, budget: u64, quanta: usize) -> X86 {
    agree_poking(case, engine, budget, quanta, |_, _| {})
}

/// The same, with `poke` applied to **both** cores before each quantum.
///
/// Everything the interpreter decides before it decodes — a pending reset,
/// an `NMI`, a maskable interrupt, the trap flag — arrives from outside the
/// register file, so a comparison that can only run a program cannot reach
/// any of it. This is how: whatever `poke` does to one core it does to the
/// other, at the same instant in each one's own run.
fn agree_poking(
    case: &Case,
    engine: Engine,
    budget: u64,
    quanta: usize,
    poke: impl Fn(&X86, usize),
) -> X86 {
    let (space_a, ram_a) = differential::machine(case);
    let (space_b, ram_b) = differential::machine(case);
    let interp = core(case, space_a, Engine::Interp);
    let jit = core(case, space_b, engine);
    for n in 0..quanta {
        poke(&interp, n);
        poke(&jit, n);
        let a = interp.run_budget(budget);
        let b = jit.run_budget(budget);
        assert_eq!(
            a, b,
            "quantum {n}: {engine:?} and the interpreter consumed different budgets"
        );
        let want = interp.regs();
        let got = jit.regs();
        for r in 0..16u8 {
            assert_eq!(
                want.qword(r),
                got.qword(r),
                "quantum {n}, register {r} under {engine:?}: the interpreter says \
                     {:#018x}, the JIT says {:#018x}",
                want.qword(r),
                got.qword(r),
            );
        }
        assert_eq!(want.rip, got.rip, "quantum {n}: the program counter");
        assert_eq!(want.eflags, got.eflags, "quantum {n}: EFLAGS");
        assert_eq!(
            interp.cycles(),
            jit.cycles(),
            "quantum {n}: the cycle counter. A compiled block must charge exactly \
                 what an interpreted one charges (ROADMAP.md §0)"
        );
        assert_eq!(
            interp.cycle_debt(),
            jit.cycle_debt(),
            "quantum {n}: the carried overrun"
        );
        assert_eq!(
            interp.is_halted(),
            jit.is_halted(),
            "quantum {n}: whether the core stopped"
        );
        // `CR2` is latched by a page fault and by nothing else, so it says
        // whether a *translation* went wrong somewhere neither the
        // registers nor the clock would show.
        assert_eq!(
            interp.sys().cr2,
            jit.sys().cr2,
            "quantum {n}: the faulting linear address"
        );
        assert_eq!(interp.sys().cr3, jit.sys().cr3, "quantum {n}: CR3");
        assert_eq!(
            open_bus(&interp),
            open_bus(&jit),
            "quantum {n}: the open bus. It is in the snapshot, so it is in the \
                 machine's state hash — and a block makes no instruction fetches, \
                 which is what `close_bus` is for"
        );
        memory_agrees(&ram_a, &ram_b, n);
    }
    jit
}

fn memory_agrees(want: &Arc<RamStore>, got: &Arc<RamStore>, quantum: usize) {
    let len = want.len();
    assert_eq!(len, got.len());
    for at in 0..len {
        let a = want.read_u8(at).expect("in range");
        let b = got.read_u8(at).expect("in range");
        assert_eq!(
            a, b,
            "quantum {quantum}: guest RAM differs at {at:#x}: {a:#04x} against {b:#04x}"
        );
    }
}

/// Both JIT engines against the interpreter: the host code generator is a
/// third implementation of the same block and the claim is about all three.
fn agree(case: &Case, budget: u64, quanta: usize) -> X86 {
    agree_on(case, Engine::Jit, budget, quanta);
    agree_on(case, Engine::JitHost, budget, quanta)
}

/// A loop that never ends, so a run of many quanta is many quanta of
/// *guest* rather than a halted processor being compared with itself.
///
/// ```text
///   mov eax, [ecx]        ; a load
///   add eax, 1            ; every flag
///   mov [ecx], eax        ; a store, which under paging ends the block
///   mov ebx, [edx+4]
///   add ebx, eax
///   mov [edx+4], ebx
///   shl ebx, 3
///   cmp eax, 0x1000
///   jne top               ; the back edge a trace merges
///   jmp top
/// ```
///
/// `ECX` and `EDX` are two of the pointers `Case::seeded` aims at the data
/// window, so the same bytes run in all three worlds.
const BUSY_LOOP: [u8; 27] = [
    0x8b, 0x01, // mov eax, [ecx]
    0x83, 0xc0, 0x01, // add eax, 1
    0x89, 0x01, // mov [ecx], eax
    0x8b, 0x5a, 0x04, // mov ebx, [edx+4]
    0x01, 0xc3, // add ebx, eax
    0x89, 0x5a, 0x04, // mov [edx+4], ebx
    0xc1, 0xe3, 0x03, // shl ebx, 3
    0x3d, 0x00, 0x10, 0x00, 0x00, // cmp eax, 0x1000
    0x75, 0xe7, // jne top
    0xeb, 0xe5, // jmp top
];

/// [`BUSY_LOOP`] in each of the four worlds `World::of` accepts: flat
/// 32-bit protected mode, the legacy two-level paged one, long mode, and
/// **compatibility mode** — long mode's four-level walk under a 32-bit
/// code segment, which is the world a 64-bit kernel is in whenever it runs
/// a 32-bit program and the one [`narrow_state_is_clean`] exists for.
fn busy(world: usize) -> Case {
    let case = Case::seeded(BUSY_LOOP.to_vec());
    match world {
        0 => case,
        1 => case.paged(),
        2 => case.long(),
        _ => case.compat(),
    }
}

/// How many of them there are, so a loop cannot silently stop covering one.
const WORLDS: usize = 4;

/// Whether this build has a host code generator at all.
///
/// `Engine::JitHost` is accepted on every target — it falls back to the
/// portable backend where there is nothing to generate code with — so the
/// three tests below, which exist to say the agreement was reached over the
/// *inlined* path, have nothing to observe on such a host and would assert
/// against a counter that can only be zero. macOS is the case in CI:
/// `aarch64-apple-darwin` matches neither backend, because `jit::arm64`'s
/// buffer and runtime are Linux-only.
///
/// Written as a `cfg!` expression rather than a `#[cfg]` item so it is
/// compiled in every configuration and read by plain `if`s. A `const` whose
/// only readers sit inside `#[cfg]` blocks is *dead code* in the builds that
/// gate them out, and `dead_code` is denied — that exact shape has broken
/// this tree twice.
const HOST_COMPILES: bool = cfg!(any(
    all(
        feature = "jit-x86",
        target_os = "linux",
        target_arch = "x86_64"
    ),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
));

/// A generated program, which is what the differential corpus runs.
fn seeded(seed: u64) -> Case {
    Case::seeded(differential::program(seed, 24))
}

fn seeded64(seed: u64) -> Case {
    Case::seeded(differential::program64(seed, 24)).long()
}

#[test]
fn a_flat_core_and_an_interpreted_one_agree_on_every_column() {
    let jit = agree(&seeded(0x51ee), 8_000, 8);
    let stats = jit.jit_stats().expect("a JIT core keeps statistics");
    assert!(stats.blocks > 0, "no block ran, so nothing was compared");
}

#[test]
fn a_paged_core_agrees_too_and_really_translates() {
    let jit = agree(&seeded(0x9a13).paged(), 8_000, 8);
    let stats = jit.jit_stats().expect("statistics");
    assert!(stats.blocks > 0, "no block ran under paging");
}

#[test]
fn a_long_mode_core_agrees_and_really_translates() {
    let jit = agree(&seeded64(0x2c07), 8_000, 8);
    let stats = jit.jit_stats().expect("statistics");
    assert!(stats.blocks > 0, "no block ran in long mode");
}

#[test]
fn the_same_agreement_holds_over_budgets_no_block_fits_in() {
    // Forty clocks is under what most blocks here charge end to end, so
    // nearly every block leaves part-way through at a guest instruction
    // boundary — which must give the same answer as interpreting
    // everything, and as blocks that run to a terminator.
    agree(&seeded(0x51ee), 40, 200);
    agree(&seeded64(0x2c07).paged(), 40, 200);
}

#[test]
fn several_generated_programs_agree_in_every_world() {
    for seed in 0..12u64 {
        agree_on(&seeded(seed * 7 + 1), Engine::Jit, 6_000, 6);
        agree_on(&seeded(seed * 7 + 1).paged(), Engine::JitHost, 6_000, 6);
        agree_on(&seeded64(seed * 13 + 3), Engine::JitHost, 6_000, 6);
        // Compatibility mode runs the *32-bit* corpus, because the decoder
        // is driven at `Bits::B32` there.
        agree_on(&seeded(seed * 11 + 5).compat(), Engine::JitHost, 6_000, 6);
    }
}

// -- the inlined memory path -----------------------------------------
//
// The differential harnesses above already say the two engines agree; what
// these say is that the agreement is reached over the *inlined* path rather
// than over a plan nothing ever published, and that the three things an
// inlined store walks past are paid.

/// The differential harness normally uses a small, relocated segment.
/// Point ECX and EDX at the same data with a flat 4 GiB descriptor.
fn flat_data(cpu: &X86) {
    let mut sys = cpu.sys();
    let ds = sys.seg_mut(seg::DS);
    let mut regs = cpu.regs();
    regs.rcx += ds.base;
    regs.rdx += ds.base;
    ds.base = 0;
    ds.limit = u32::MAX;
    cpu.set_sys(sys);
    cpu.set_regs(regs);
}

#[test]
fn paged_worlds_serve_flat_data_inline() {
    for world in 0..WORLDS {
        for flat in [false, true] {
            let jit = agree_poking(&busy(world), Engine::JitHost, 8_000, 8, |cpu, n| {
                if flat && n == 0 {
                    flat_data(cpu);
                }
            });
            let s = jit.jit_stats().expect("statistics");
            if HOST_COMPILES && (world == 2 || (flat && world != 0)) {
                assert!(
                    s.fast_loads > 0 && s.fast_stores > 0,
                    "world {world}: {s:?}"
                );
            } else {
                assert_eq!((s.fast_loads, s.fast_stores), (0, 0), "world {world}");
            }
        }
    }
}

/// Keep the same program and data TLB entries while replacing just DS,
/// as a segment load between blocks could. The descriptor has to be
/// checked even when a previously compiled block is reused.
#[test]
fn a_live_descriptor_change_can_take_the_inline_data_path_away() {
    use crate::prot::ar;
    for world in [1, 3] {
        for change in 0..5 {
            for engine in [Engine::Jit, Engine::JitHost] {
                let jit = agree_poking(&busy(world), engine, 8_000, 3, |cpu, n| match n {
                    0 => flat_data(cpu),
                    1 => {
                        let mut session = cpu.session.lock();
                        let ds = session.state.sys.seg_mut(seg::DS);
                        match change {
                            0 => ds.base = 4,
                            1 => ds.limit = 0xffff,
                            2 => ds.ar &= !ar::PRESENT,
                            3 => ds.ar &= !ar::RW,
                            _ => ds.ar |= ar::DC,
                        }
                    }
                    _ => {}
                });
                assert_eq!(jit.is_halted(), change != 0);
            }
        }
    }
}

/// An inlined access publishes this core's position, and an interpreted one
/// publishes the same number.
///
/// `TickCursor::set` is not bookkeeping: it compares the position against
/// the first tick at which some lazily-advanced device has an event of its
/// own and calls `TickCursor::reach`, which syncs every such device and
/// lets it drive its wires. **A lazily-advanced device's own event is
/// delivered by a publication and by nothing else**, so a block whose
/// accesses are all served inline used to stand still as far as every timer
/// on the machine was concerned. On `pc64` with a 6.12 kernel that showed
/// as `jit-host` leaving the interpreter at quantum 275 761 naming `intr`
/// **1 interpreted against 0 translated** — the 8254's edge, taken by one
/// core and not the other.
///
/// What is asserted is the publication rather than the delivery, because
/// arming a deadline is `core::sched`'s to do and is tested there. Two
/// cores, one budget at a time, and the published position compared after
/// each: they end every round on the same instruction with the same charge
/// count, so the last access of a round is the same access and the number
/// it published is the same number. Without the publication in
/// [`FastMem::note_fast_load`] the translated core's cursor lags by
/// however much of the round was inlined.
///
/// Long mode, because it is the only world that publishes an inlined path
/// at all — the test above is what says so.
#[test]
fn an_inlined_access_publishes_the_position_an_interpreted_one_publishes() {
    use rsemu_core::sched::TickCursor;

    let case = busy(2);
    let (space_a, _ram_a) = differential::machine(&case);
    let (space_b, _ram_b) = differential::machine(&case);
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    let (left, right) = (TickCursor::new(), TickCursor::new());
    interp.attach_cursor(&left);
    jit.attach_cursor(&right);
    for round in 0..8 {
        interp.run_budget(4_000);
        jit.run_budget(4_000);
        assert_eq!(
            left.get(),
            right.get(),
            "round {round}: the interpreter published position {} and the \
                 translated core {}. A lazily-advanced device's event is \
                 delivered by a publication and by nothing else",
            left.get(),
            right.get()
        );
    }
    let s = jit.jit_stats().expect("statistics");
    assert!(
        !HOST_COMPILES || (s.fast_loads > 0 && s.fast_stores > 0),
        "nothing was served inline, so this proves nothing"
    );
}

/// An inlined store marks the dirty bitmap an interpreted one marks.
///
/// Generated code writes through the host address the shadow carries, and
/// `RamStore::write_at` — which is what marks the bitmap — never runs. That
/// bitmap is the only record a framebuffer refresh or a live snapshot has
/// (`ROADMAP.md` §4.1), and losing it is silent in every other test here.
///
/// Compared against the interpreter rather than asserted against a page
/// number, because the page a generated program's store lands on is not
/// this test's business and the *set* of them is exactly the invariant.
#[test]
fn an_inlined_store_leaves_the_dirty_pages_an_interpreted_one_leaves() {
    let case = busy(2);
    let (space_a, ram_a) = differential::machine(&case);
    let (space_b, ram_b) = differential::machine(&case);
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    interp.run_budget(40_000);
    jit.run_budget(40_000);
    assert!(
        !HOST_COMPILES || jit.jit_stats().expect("statistics").fast_stores > 0,
        "no store was served inline, so this proves nothing"
    );
    let pages = |ram: &RamStore| {
        let mut out = alloc::vec::Vec::new();
        ram.for_each_dirty_page(|p| out.push(p));
        out
    };
    assert_eq!(
        pages(&ram_a),
        pages(&ram_b),
        "a compiled store left a different set of pages dirty"
    );
}

/// And it breaks a sibling's reservation, which `SpaceView::write` does for
/// every store that goes through the address space and nothing at all does
/// for one that does not.
///
/// One monitor slot per page of guest RAM, reserved on both machines, and
/// the two sets of survivors compared: a reservation that outlived a store
/// because the store happened to be compiled is a lost update in guest
/// software on whichever core held it.
#[test]
fn an_inlined_store_breaks_the_reservations_an_interpreted_one_breaks() {
    let case = busy(2);
    let (space_a, _ram_a) = differential::machine(&case);
    let (space_b, _ram_b) = differential::machine(&case);
    // A kibibyte is the widest granule a slot carries
    // (`monitor::MAX_GRANULE_SHIFT`), so this is four per page.
    let reserve = |space: &Arc<AddressSpace>| {
        (0..case.ram_size() / 1024)
            .map(|granule| {
                let slot = rsemu_core::space::MonitorSlot::new(Arc::clone(space), 10)
                    .expect("a monitor slot");
                slot.reserve(differential::BASE + granule * 1024);
                slot
            })
            .collect::<alloc::vec::Vec<_>>()
    };
    let held_a = reserve(&space_a);
    let held_b = reserve(&space_b);
    let interp = core(&case, Arc::clone(&space_a), Engine::Interp);
    let jit = core(&case, Arc::clone(&space_b), Engine::JitHost);
    interp.run_budget(40_000);
    jit.run_budget(40_000);
    assert!(
        !HOST_COMPILES || jit.jit_stats().expect("statistics").fast_stores > 0,
        "no store was served inline, so this proves nothing"
    );
    let survivors = |slots: &[rsemu_core::space::MonitorSlot]| {
        slots
            .iter()
            .map(|s| s.holds())
            .collect::<alloc::vec::Vec<_>>()
    };
    assert_eq!(
        survivors(&held_a),
        survivors(&held_b),
        "a compiled store left a reservation an interpreted one broke"
    );
}

#[test]
fn an_instruction_outside_the_subset_is_interpreted_and_charged_the_same() {
    // `cli`, `sti` and `pushf`/`popf` are all outside the lifted subset, so
    // every pass round this loop leaves the block cache and comes back —
    // which is the path `Costs`'s zero sentinel exists for.
    let program = alloc::vec![
        0xfa, // cli
        0x9c, // pushf
        0x9d, // popf
        0xfb, // sti
        0x40, // inc eax
        0xeb, 0xf9, // jmp back to the top
    ];
    let mut case = Case::seeded(program);
    case.regs[3] = 0;
    agree(&case, 8_000, 6);
}

/// The same claim where the boundary the frontend declines is on a page
/// whose fetch translation is **cold**, swept over the budgets that end a
/// quantum inside the walk.
///
/// This is the shape a real 6.12 kernel boot parted on, at quantum 223 573
/// of `pc64`; `docs/platforms/pc64.md` has the measurement. Two linear
/// pages, and the order they are reached in is the whole fixture:
///
/// * The first page **invalidates the second** — `INVLPG` is outside the
///   lifted subset, so it is also a declined boundary, but on a page whose
///   translation is hot and therefore free.
/// * Then it jumps to the second page. A block may not follow a branch off
///   its own page (`lift`: *"a block never leaves the linear page it
///   started on"*), so the successor is a **chained** boundary — and
///   `jit::dispatch` charges that boundary's entry fetch translation
///   through `Frontend::enter` *before* it asks whether a block may run
///   there. The translation is cold, so the charge is a two-level walk.
/// * The instruction standing there is `CLI`, also outside the subset, so
///   the answer is no and the boundary is declined with the walk already
///   paid for.
///
/// Nothing on the second page is fetched between the invalidation and that
/// boundary, which is what keeps the translation cold on every pass — an
/// `INVLPG` on its *own* page does not work, because the instruction after
/// it re-fills the entry through `admit` before the loop comes round.
///
/// The budgets are swept over a **contiguous** range because what has to be
/// reached is an allowance that runs out *inside* that walk, which is four
/// ticks wide — two descriptor reads at `Variant::bus_clocks`. A pass round
/// this loop is about fifty ticks, so eighty-one consecutive budgets over
/// twelve quanta each land there many times. Without the `Stop::Declined`
/// arm in [`advance`] this fails, naming `debt` 0 against the interpreter's
/// overshoot and a program counter one instruction behind it.
#[test]
fn a_declined_boundary_over_a_cold_page_retires_its_instruction() {
    let mut program = alloc::vec![
        0x40, // inc eax
        0x0f, 0x01, 0x3b, // invlpg [ebx]: cools the *second* page
        0xe9, 0xf7, 0x0f, 0x00, 0x00, // jmp +0xff7, onto that page
    ];
    // Never executed — the jump is over it — and never lifted either, since
    // the block ends at the branch.
    program.resize(0x1000, 0x90);
    program.extend_from_slice(&[
        0xfa, // cli: outside the subset, on the cold page
        0xe9, 0xfa, 0xef, 0xff, 0xff, // jmp -0x1006, back to the top
    ]);
    let mut case = Case::seeded(program).paged();
    // `EBX` is an offset in a data segment whose base is the code
    // segment's, so this names the second code page and nothing else.
    case.regs[3] = 0x1000;
    for budget in 200u64..=280 {
        let jit = agree_on(&case, Engine::Jit, budget, 12);
        let stats = jit.jit_stats().expect("statistics");
        assert!(
            stats.blocks > 0 && stats.interpreted > 0,
            "budget {budget}: {} blocks and {} interpreted instructions, so                  this guest never reached a declined boundary at all",
            stats.blocks,
            stats.interpreted
        );
        agree_on(&case, Engine::JitHost, budget, 12);
    }
}

#[test]
fn the_agreement_holds_at_the_budgets_a_block_leaves_part_way_through() {
    // A budget of a few thousand clocks lands *inside* a block rather than
    // between two, so this is the sweep [`Host::spent`] has to survive: a
    // block that stops one boundary early or one boundary late puts the
    // two engines on different instructions with different `State::debt`
    // for the rest of the run, and nothing else here would notice.
    //
    // The fixture is [`BUSY_LOOP`] rather than a generated program for a
    // reason worth writing down: a generated case runs twenty-four
    // instructions and halts, so every quantum after the first compares a
    // stopped processor with itself and the budget never decides anything.
    // That is how three mutations of the bound this replaced survived a
    // sweep that looked thorough.
    for budget in [1_400u64, 1_900, 2_600, 3_400, 4_200, 5_600, 7_000] {
        for world in 0..WORLDS {
            agree_on(&busy(world), Engine::Jit, budget, 24);
            agree_on(&busy(world), Engine::JitHost, budget, 24);
        }
    }
}

#[test]
fn a_block_given_a_whole_quantum_retires_more_than_one_instruction() {
    // The other side of the allowance, and the only assertion in this file
    // about the *shape* of a run rather than its result.
    //
    // A [`Host::spent`] that answered `true` at every boundary would be
    // **correct**: a block that retires one guest instruction and leaves is
    // exactly what the interpreter does, tick for tick, so `agree_on`
    // passes in every column and the engine is silently an interpreter
    // with a translator bolted on. A mutation sweep found it and nothing
    // else in the tree caught it.
    //
    // Eight thousand ticks is a whole scheduler quantum and every fixture
    // here loops, so a block really does run to a terminator. Two is a
    // floor with room under it: on a real 64-bit kernel a block covers
    // five guest instructions, and under [`Smc::EndBlock`] — the policy
    // paging forces, and the worst case here — [`BUSY_LOOP`]'s two stores
    // cut its ten instructions into pieces of three and six.
    for world in 0..WORLDS {
        for engine in [Engine::Jit, Engine::JitHost] {
            let jit = agree_on(&busy(world), engine, 8_000, 8);
            let stats = jit.jit_stats().expect("statistics");
            assert!(stats.blocks > 0, "world {world}: no block ran");
            assert!(
                stats.retired > 2 * stats.blocks,
                "world {world} under {engine:?}: {} instructions retired over {} \
                     blocks — a block is leaving at its first boundary rather than \
                     running",
                stats.retired,
                stats.blocks,
            );
        }
    }
}

#[test]
fn a_budget_no_whole_block_fits_in_still_retires_inside_one() {
    // What adopting [`IrHost::spent`] is *for*, asserted rather than left
    // to a boot log. Two thousand ticks is less than the cold worst case
    // the budget guard used to demand under paging (3 312) and more than
    // any block in [`BUSY_LOOP`] really spends, which is exactly the
    // window that guard closed: a boundary reached with less than the cold
    // bound left was interpreted, and the lift that would have contradicted
    // the bound was the thing that never ran. On a real 64-bit kernel that
    // was 2.02% of every guest instruction — three times everything
    // outside the lifted subset put together.
    //
    // A guard restored in any form fails this: `retired` collapses to zero
    // for the paged worlds, because every block there is refused.
    for world in [1, 2, 3] {
        for engine in [Engine::Jit, Engine::JitHost] {
            let jit = agree_on(&busy(world), engine, 2_000, 24);
            let stats = jit.jit_stats().expect("statistics");
            assert!(
                stats.retired > stats.interpreted,
                "world {world} under {engine:?}: {} retired against {} interpreted — a \
                     block is being refused for a budget it could have left part-way \
                     through",
                stats.retired,
                stats.interpreted,
            );
            // And nothing is re-translated to find that out. A block that
            // leaves is still in the cache, so a loop whose body is cached
            // is lifted a handful of times over twenty-four quanta rather
            // than once per pass.
            assert!(
                stats.translated < 64,
                "world {world} under {engine:?}: {} translations for {} blocks -- a \
                     block that left part-way through is being re-lifted",
                stats.translated,
                stats.blocks,
            );
        }
    }
}

/// `EFLAGS` with the trap flag set, which makes every instruction a
/// single-step exception.
fn with_trap_flag(case: Case) -> Case {
    case.with_eflags(flags::ALWAYS_SET | flags::TF)
}

#[test]
fn the_trap_flag_takes_the_instruction_away_from_the_block() {
    // `Exec::step` samples `TF` before it decodes and delivers the debug
    // exception *after* the instruction, so a block of sixteen would trap
    // fifteen instructions late. The interrupt table's limit is zero here,
    // so the first one shuts the processor down — at a cycle count both
    // engines have to agree on.
    agree(&with_trap_flag(busy(0)), 8_000, 4);
    agree(&with_trap_flag(busy(2)), 8_000, 4);
}

#[test]
fn a_pending_interrupt_is_taken_at_the_instruction_the_interpreter_takes_it_at() {
    // Three pins, each raised part-way through a run on both cores at the
    // same instant: a maskable interrupt with `IF` set, a non-maskable
    // one, and a reset request. Every one of them is something
    // `Exec::step` acts on before it decodes, and a block admitted with
    // one pending would take it up to sixteen instructions late.
    let case = busy(0).with_eflags(flags::ALWAYS_SET | flags::IF);
    for engine in [Engine::Jit, Engine::JitHost] {
        agree_poking(&case, engine, 4_000, 8, |cpu, n| {
            if n == 2 {
                cpu.set_intr_vector(0x20);
                cpu.set_intr(true);
            }
        });
        agree_poking(&case, engine, 4_000, 8, |cpu, n| {
            if n == 2 {
                cpu.pulse_nmi();
            }
        });
        agree_poking(&case, engine, 4_000, 8, |cpu, n| {
            if n == 2 {
                cpu.request_reset();
            }
        });
    }
}

/// A long-mode loop whose every pass makes a **computed** near transfer.
///
/// ```text
///   top:
///     48 ff c0            inc rax
///     e8 02 00 00 00      call +2       ; the subroutine below
///     eb f6               jmp top
///     c3                  ret
/// ```
///
/// `RET` was 34.2 M of the 46 M instructions this engine handed back on a
/// 900-second `pc64` boot — a function return is the commonest computed
/// transfer there is — and until `lift::TRANSFER` it ended a block in long
/// mode and cost a round trip through the interpreter. Every pass here
/// makes one, so a block really does execute the check.
const CALL_RET: [u8; 11] = [
    0x48, 0xff, 0xc0, // inc rax
    0xe8, 0x02, 0x00, 0x00, 0x00, // call +2
    0xeb, 0xf6, // jmp top
    0xc3, // ret
];

#[test]
fn a_computed_near_transfer_retires_inside_a_block_in_long_mode() {
    let case = Case::seeded(CALL_RET.to_vec()).long();
    let jit = agree(&case, 8_000, 8);
    let stats = jit.jit_stats().expect("statistics");
    assert!(stats.blocks > 0, "no block ran, so nothing was compared");
    // The loop is four instructions and every one of them is inside the
    // subset, so the overwhelming majority must retire in a block. A
    // frontend that had gone back to refusing the `RET` would still agree
    // with the interpreter here and would fail this.
    assert!(
        stats.retired > stats.interpreted * 4,
        "{} retired against {} interpreted: the return is not being lifted",
        stats.retired,
        stats.interpreted
    );
}

#[test]
fn a_non_canonical_computed_transfer_faults_the_same_in_every_engine() {
    // `movabs r15, 0x1234_5678_9abc_def0` — bits 63..47 are not all equal,
    // so it is not a canonical address — then `jmp r15`. `Exec::jump_near`
    // raises `#GP(0)` at the transfer with the pre-instruction state
    // restored; the fixture's interrupt table has a limit of zero, so the
    // first exception escalates and shuts the processor down, which is a
    // compared column.
    let program = alloc::vec![
        0x49, 0xbf, 0xf0, 0xde, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12, 0x41, 0xff, 0xe7,
    ];
    let case = Case::seeded(program).long();
    let jit = agree(&case, 8_000, 4);
    assert!(
        jit.is_halted(),
        "the fixture never faulted, so it tested nothing"
    );
}

#[test]
fn a_narrow_world_with_a_dirty_upper_half_is_left_to_the_interpreter() {
    // The precondition `lift::Lifter::read_reg` has below long mode: it
    // reads a 32-bit operand as the whole slot, while `Regs::dword`
    // truncates. Compatibility mode is where the two stop agreeing, and
    // this is that state written down — a 64-bit kernel's leftovers still
    // in the file when a 32-bit code segment runs.
    let case = seeded(0x7c3a);
    let (space_a, ram_a) = differential::machine(&case);
    let (space_b, ram_b) = differential::machine(&case);
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    for cpu in [&interp, &jit] {
        let mut regs = cpu.regs();
        for n in [0u8, 1, 2, 5, 6, 7] {
            regs.set_qword(n, regs.qword(n) | 0x0000_00ff_0000_0000);
        }
        cpu.set_regs(regs);
    }
    for n in 0..8 {
        assert_eq!(interp.run_budget(8_000), jit.run_budget(8_000));
        let (want, got) = (interp.regs(), jit.regs());
        for r in 0..16u8 {
            assert_eq!(want.qword(r), got.qword(r), "quantum {n}, register {r}");
        }
        assert_eq!(want.eflags, got.eflags, "quantum {n}: EFLAGS");
        assert_eq!(interp.cycles(), jit.cycles(), "quantum {n}: the clock");
        memory_agrees(&ram_a, &ram_b, n);
    }
}

/// Two programs at the same `EIP` in two different code segments.
///
/// `A` and `B` differ only in the constant they load, and each is a loop,
/// so which one a core is executing is visible in `EAX` forever.
/// `add eax, imm8` closed by a `jmp` back to itself: the constant
/// **accumulates**, so which code segment's block ran is visible in `EAX`
/// however many instructions the interpreter takes afterwards.
///
/// A `mov` of the constant would not do, and the first draft of this test
/// was one: the interpreter's own instruction at the end of a quantum
/// wrote the *right* answer over the stale block's wrong one, and the
/// fixture reported agreement while the engine served a translation from a
/// code segment that no longer existed.
const WORLD_A: [u8; 5] = [0x83, 0xc0, 0x11, 0xeb, 0xfb];
const WORLD_B: [u8; 5] = [0x83, 0xc0, 0x22, 0xeb, 0xfb];

#[test]
fn a_block_lifted_in_one_world_is_not_served_in_another() {
    // `lift::key` folds `World::generation` into the cache key under
    // `Origin::Flat`, and nothing in the crate keeps that counter —
    // `Boundary::world_of` does, by comparing. A counter that never moved
    // would serve `WORLD_A`'s block at `EIP` zero after `CS.base` had been
    // moved to `WORLD_B`, which is a stale translation with no store to
    // invalidate it and no page to invalidate it by.
    let case = Case::new(WORLD_A.to_vec());
    let (space_a, _a) = differential::machine(&case);
    let (space_b, _b) = differential::machine(&case);
    for space in [&space_a, &space_b] {
        for (n, byte) in WORLD_B.iter().enumerate() {
            space
                .write(
                    differential::BASE + 0x2000 + n as u64,
                    Width::U8,
                    u64::from(*byte),
                    MemAttrs::DEFAULT,
                )
                .expect("in RAM");
        }
    }
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    for (world, base) in [(0u64, 0u64), (1, 0x2000)] {
        for cpu in [&interp, &jit] {
            let mut sys = cpu.sys();
            sys.segs[usize::from(seg::CS)].base = differential::BASE + base;
            cpu.set_sys(sys);
            let mut regs = cpu.regs();
            regs.rip = 0;
            cpu.set_regs(regs);
        }
        for n in 0..6 {
            assert_eq!(interp.run_budget(6_000), jit.run_budget(6_000));
            assert_eq!(
                interp.regs().qword(0),
                jit.regs().qword(0),
                "world {world}, quantum {n}: the constant the loop loads says which \
                     code segment's block ran"
            );
            assert_eq!(interp.cycles(), jit.cycles());
        }
    }
    assert!(
        interp.regs().qword(0) > 0x1000,
        "the fixture never ran for long enough to accumulate anything"
    );
}

/// A loop that stores through `SS` and loads it back.
///
/// `89 04 24` and `8b 1c 24` use `ESP` as a SIB base, which selects the
/// **stack** segment rather than `DS` — so with the two segments at
/// different bases the bytes land somewhere a `DS` access would never
/// reach, and guest RAM says which one happened.
/// `EBX` **accumulates** what the load read, for the reason
/// [`WORLD_A`] spells out: a register the loop merely overwrites is
/// repaired by the interpreter's own next instruction at the end of a
/// quantum, and the comparison then agrees while the engine has been
/// reading through the wrong segment all along.
const THROUGH_SS: [u8; 10] = [
    0x89, 0x04, 0x24, // mov [esp], eax
    0x03, 0x1c, 0x24, // add ebx, [esp]
    0xff, 0xc0, // inc eax
    0xeb, 0xf6, // jmp back to the top
];

#[test]
fn an_access_goes_through_the_segment_the_frontend_named() {
    // `MemOp::seg` carries the register rather than the frontend folding a
    // base in, because the fault differs by register and the base is
    // hidden state. A host that ignored it would be right on every machine
    // whose segments share a base, which is every fixture in
    // `differential` — so this one moves `SS`.
    // `EAX` starts at something that is not zero, because guest RAM starts
    // at zero and a store of zero to the wrong address is invisible in it.
    let case = Case::new(THROUGH_SS.to_vec()).with_reg(0, 0x1234_5678);
    let (space_a, ram_a) = differential::machine(&case);
    let (space_b, ram_b) = differential::machine(&case);
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    for cpu in [&interp, &jit] {
        let mut sys = cpu.sys();
        sys.segs[usize::from(seg::SS)].base = differential::BASE + 0x1000;
        cpu.set_sys(sys);
    }
    for n in 0..8 {
        assert_eq!(interp.run_budget(6_000), jit.run_budget(6_000));
        assert_eq!(interp.cycles(), jit.cycles(), "quantum {n}: the clock");
        assert_eq!(
            interp.regs().qword(3),
            jit.regs().qword(3),
            "quantum {n}: what the load read back says which segment it went through"
        );
        memory_agrees(&ram_a, &ram_b, n);
    }
    assert!(
        jit.jit_stats().expect("statistics").blocks > 0,
        "no block ran, so the host's segment handling was never reached"
    );
    assert!(
        interp.regs().qword(3) > 0x1000,
        "the fixture never accumulated anything"
    );
}

/// A loop that rewrites the immediate of its own first instruction.
///
/// ```text
///   b8 05 00 00 00      mov eax, 5        ; the byte at +1 is the target
///   83 c0 01            add eax, 1
///   a3 00 11 00 00      mov [0x1100], eax ; a store on another page
///   88 05 01 00 00 00   mov [0x1], al     ; and one into this very block
///   eb eb               jmp back
/// ```
///
/// Every pass reads the immediate the pass before it wrote, so a stale
/// translation is visible in `EAX` immediately and in guest RAM after it.
const SELF_MODIFYING: [u8; 21] = [
    0xb8, 0x05, 0x00, 0x00, 0x00, // mov eax, 5
    0x83, 0xc0, 0x01, // add eax, 1
    0xa3, 0x00, 0x11, 0x00, 0x00, // mov [0x1100], eax
    0x88, 0x05, 0x01, 0x00, 0x00, 0x00, // mov [0x1], al
    0xeb, 0xeb, // jmp back to the top
];

#[test]
fn a_store_into_the_running_page_is_honoured_by_the_next_block() {
    // All three worlds, because [`SMC`] is now one mechanism in all of
    // them: [`Host::note_writes`] compares the guest-physical page a store
    // reached against the physical page the block's own bytes came from,
    // retires the run's allowance, and the dispatcher's page drain at the
    // next boundary is what throws the translation away. Physical at both
    // ends, which is the part a linear guard could not be — and the reason
    // the paged and long rows are the same mechanism as the flat one
    // rather than [`Smc::EndBlock`] standing in for it.
    agree(&Case::new(SELF_MODIFYING.to_vec()), 8_000, 12);
    agree(&Case::new(SELF_MODIFYING.to_vec()).paged(), 8_000, 12);
    agree(&Case::new(SELF_MODIFYING.to_vec()).long(), 8_000, 12);
}

/// A store that misses the code page costs no block boundary — with paging
/// **on**, where it used to cost one every time.
///
/// The `agree` fixtures above prove the two engines match; nothing in them
/// would notice [`SMC`] quietly reverting to [`Smc::EndBlock`], because
/// ending a block more often is *correct* and only slower. This is the
/// number that would move, on the engine rather than in the harness: the
/// loop below stores to a fixed address on another page once per pass, and
/// under [`Smc::EndBlock`] each of those was a block of its own.
#[test]
fn a_paged_store_that_misses_the_code_page_costs_no_boundary() {
    // ```text
    //   83 c0 01            add eax, 1
    //   a3 00 11 00 00      mov [0x1100], eax   ; another page entirely
    //   83 c3 01            add ebx, 1
    //   eb f5               jmp back to the top
    // ```
    const LOOP: [u8; 13] = [
        0x83, 0xc0, 0x01, // add eax, 1
        0xa3, 0x00, 0x11, 0x00, 0x00, // mov [0x1100], eax
        0x83, 0xc3, 0x01, // add ebx, 1
        0xeb, 0xf3, // jmp back
    ];
    let case = Case::new(LOOP.to_vec()).paged();
    let (space, _ram) = differential::machine(&case);
    let cpu = core(&case, space, Engine::JitHost);
    cpu.run_budget(20_000);
    let stats = cpu
        .jit_stats()
        .expect("a translated engine keeps statistics");
    assert!(stats.blocks > 0, "no block ran, so nothing was measured");
    // Three guest instructions and a taken branch per pass, all in the
    // entry page, so a trace covers whole passes. Under `Smc::EndBlock`
    // the store ended one block per pass and the ratio could not exceed
    // two; the assertion is deliberately well under what was measured
    // (about ten) so it is a policy check rather than a tuning check.
    let per_block = stats.retired as f64 / stats.blocks as f64;
    assert!(
        per_block > 4.0,
        "{per_block:.2} guest instructions per block: a store is ending the block again              ({stats:?})"
    );
}

#[test]
fn a_non_canonical_program_counter_is_the_interpreters_general_protection() {
    // `Exec::fetch_at` checks the canonical form *before* it translates
    // anything and raises `#GP(0)` rather than `#PF`, so a boundary that
    // went straight to the page tables would translate an address the
    // processor never had — and here it would succeed, because the low
    // forty-eight bits of this one are the window the fixture maps.
    let case = busy(2);
    let (space_a, _a) = differential::machine(&case);
    let (space_b, _b) = differential::machine(&case);
    let interp = core(&case, space_a, Engine::Interp);
    let jit = core(&case, space_b, Engine::JitHost);
    for cpu in [&interp, &jit] {
        let mut regs = cpu.regs();
        regs.rip = (1u64 << 48) | differential::BASE;
        cpu.set_regs(regs);
    }
    for n in 0..4 {
        assert_eq!(interp.run_budget(6_000), jit.run_budget(6_000));
        assert_eq!(interp.regs().rip, jit.regs().rip, "quantum {n}: RIP");
        assert_eq!(interp.cycles(), jit.cycles(), "quantum {n}: the clock");
        assert_eq!(interp.sys().cr2, jit.sys().cr2, "quantum {n}: CR2");
        assert_eq!(interp.is_halted(), jit.is_halted(), "quantum {n}: halted");
    }
    assert!(
        interp.is_halted(),
        "the fixture never faulted, so it tested nothing"
    );
}
