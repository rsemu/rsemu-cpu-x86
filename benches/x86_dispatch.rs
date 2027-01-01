//! What the x86 frontend's three policies actually bought, measured.
//!
//! The companion to `benches/jit_dispatch.rs`, which measures the same
//! translation runtime with the RISC-V frontend in front of it: the mechanisms
//! `ROADMAP.md` §9.1 lists, plus the two decisions x86 forced that RISC-V did
//! not have to make, plus — in the last column — the **x86-64 host code
//! generator** those mechanisms were all waiting for.
//!
//! # The ten configurations
//!
//! | | translation | block shape | flags | stores | memory |
//! | --- | --- | --- | --- | --- | --- |
//! | `interpreter` | none — `X86::step`, the oracle | — | — | — | `AddressSpace` |
//! | `lift-each` | re-lift every block, no cache | basic block | eager | end the block | `AddressSpace` |
//! | `cached` | block cache, exits chained | basic block | eager | end the block | `AddressSpace` |
//! | `+tlb` | block cache, exits chained | basic block | eager | end the block | `jit::Tlb` |
//! | `+extended` | " | a load no longer ends a block | eager | end the block | `jit::Tlb` |
//! | `+trace` | " | direct branches merged, with side exits | eager | end the block | `jit::Tlb` |
//! | `+elide` | " | trace | **elided** | end the block | `jit::Tlb` |
//! | `+guard` | " | trace | elided | **guarded in place** | `jit::Tlb` |
//! | `+hostguard` | " | trace | elided | **the host compares the physical page** | `jit::Tlb` |
//! | `+compiled` | " | trace | elided | guarded in place | `jit::Tlb`, and **compiled to host code** with its temporaries in a frame |
//! | `+allocated` | " | trace | elided | guarded in place | the same, with **linear-scan register allocation** |
//!
//! The last row is `ROADMAP.md` §9's first backend. Note what it does *not*
//! change: x86's loads still take a call, because a load's address here is an
//! effective address — the segment base is added and the limit checked before
//! anything reaches the TLB — so the backend refuses to inline a segmented
//! access and this column measures the code generator alone. The RISC-V bench
//! is where the inlined TLB shows.
//!
//! It is only a column where there is a backend: `jit-x86` is `cfg`-gated to
//! an x86-64 Linux host, and elsewhere it repeats `+guard`.
//!
//! The rows are cumulative on purpose, and the last two are what this file
//! exists for:
//!
//! * **`+elide`** is `lift::Flags::Elide`. Six flags are written by nearly
//!   every arithmetic instruction and read by almost none, and the IR's
//!   decision 1 states its own cost plainly — *"this design is strictly worse
//!   than eager packing until liveness and DCE exist"*. Dead-code elimination
//!   alone cannot collect it, because a temporary any boundary names is live
//!   by definition; the elision is what makes the boundaries stop naming the
//!   dead ones. This column is the difference.
//!
//!   **`cpu::x86::engine` does not ship this**, and the row is here to say
//!   what refusing it costs rather than what choosing it buys. A boundary that
//!   omits flags is a boundary the guest cannot be *resumed* from, and
//!   `IrHost::spent` resumes a guest from one — see the `FLAGS` constant in
//!   that file. The elision is still sound for every configuration here,
//!   because nothing in this harness hands a block a tick allowance.
//! * **`+guard`** is `lift::Smc::Guard`. x86 makes a coherent instruction
//!   cache architectural, so a store into a running block's own page has to be
//!   honoured before the next instruction. `Smc::EndBlock` is RISC-V's answer
//!   — a store is the last guest instruction in its block — and on x86 that
//!   costs a whole dispatch per store. The guard is three IR instructions
//!   instead, and `memcpy` is the workload where the difference is the whole
//!   loop.
//! * **`+hostguard`** is `lift::Smc::HostGuard`, **which is what
//!   `cpu::x86::engine` ships**, and it is the same comparison made by the
//!   host on the guest-*physical* page instead of by the block on the linear
//!   one. It emits nothing, so against `+guard` this column is three IR
//!   instructions per store removed and one `==` in `BenchHost::access`
//!   added — which on an IR interpreter is close to a wash and compiled is
//!   three real instructions.
//!
//!   Measured on a quiet host, five million guest instructions, best of three:
//!   the only row that moves is `memcpy`, **27.8 to 29.7 Mi/s (+6.8%)**, which
//!   is the only workload with a store in its loop. `alu-loop` 28.1 to 27.7,
//!   `branchy` 13.0 to 13.0 and `chain` 15.4 to 15.4 are the control, and
//!   `load-heavy` 35.7 to 32.8 is this benchmark's noise floor rather than a
//!   result: it has no store at all, so the two rows lift identically.
//!
//!   **The column understates it on purpose, and the understatement is the
//!   point.** What the policy is actually worth is not visible on any workload
//!   here: these guests are unpaged, so `+guard` was already available to
//!   them, and the row above is therefore the cheap half of the change. The
//!   expensive half is what it replaces *under paging*, where `Smc::Guard` is
//!   refused and the fallback was `Smc::EndBlock` — a whole dispatch per
//!   store, on every guest that pages. That is a real boot rather than a loop,
//!   and `benches/x86_linux_boot` is where it is measured: 5.21 guest
//!   instructions per block to 12.17.
//!
//! # The workloads
//!
//! Five 32-bit protected-mode programs, all inside the lifted subset, all
//! written here rather than fetched, because a commercial ROM cannot be
//! committed (CLAUDE.md, "Testing"):
//!
//! * **`alu-loop`** — six arithmetic instructions and a backward `jmp`. Every
//!   one of them writes all six flags and none of them reads one, which is the
//!   best case for elision and a case the TLB never sees.
//! * **`memcpy`** — a byte-at-a-time copy loop: a load, a store, four pointer
//!   instructions and a jump. The **store** is the whole point: under
//!   `Smc::EndBlock` it ends the block every iteration.
//! * **`load-heavy`** — four loads and a jump. Under the basic-block shape
//!   that is one guest instruction per block: the TLB's best case and the
//!   block cache's worst, which are the same fact.
//! * **`branchy`** — `cmp`/`jcc` pairs, where the flags really are read. The
//!   control case for `+elide`: nothing here is dead, so the column must show
//!   *no* win rather than a win the harness cannot see.
//! * **`chain`** — four blocks in a cycle, so the exits are patched in four
//!   directions and a lookup is a lookup rather than a self-loop.
//!
//! # The method
//!
//! Each configuration runs each workload for the same number of **guest
//! instructions**, not for the same wall time, and the run is checked against
//! the interpreter's final register file *and flags* first — a benchmark whose
//! guest quietly stopped doing the work looks like an enormous speedup, and
//! that is the most expensive mistake available in a file like this. The
//! reported figure is the best of `--reps` timed runs after one warm-up.
//!
//! **A dispatcher's budget is in blocks, and a trace is a much bigger block.**
//! `benches/jit_dispatch.rs` records that trap in full and this file inherits
//! its fix: the block budget is re-aimed at what is left after every call, and
//! the reported time is scaled by the instructions actually retired rather
//! than by the ones asked for.
//!
//! The machine is [`differential::machine`] and [`differential::oracle`] — the
//! same two the correctness harness builds, deliberately, so that a
//! configuration cannot be fast here and untested there.
//!
//! **`cargo bench` only.** The bench profile is `-O` with debug assertions
//! off; the same code under `cargo test` is several times slower and the
//! number means nothing. No `criterion` — the dependency policy is absolute
//! and an `Instant` loop is all this needs.
//!
//! Four million guest instructions is about the floor at which these numbers
//! stop moving: at four hundred thousand the columns were not even monotonic,
//! and a table that is not monotonic across cumulative rows is measuring the
//! host rather than the mechanism.
//!
//! # What the numbers said the first time, and what to make of them
//!
//! Recorded because two of the columns came out differently from how they were
//! expected to, and a benchmark whose surprises go unwritten gets re-run
//! forever by people who do not know they have already been explained. These
//! are one machine's figures, not a claim; re-run them.
//!
//! * **`+elide` is the whole story** — and it is the thing the engine gave up.
//!   `alu-loop` went 10.8 → 26.4 Mi/s and
//!   `memcpy` 12.7 → 27.5, both about 2.2x, from one change: the boundaries
//!   stopped naming flags nothing could observe, so dead-code elimination
//!   could finally take the popcount, the two comparisons and the mask behind
//!   each of them. `load-heavy` and `chain` moved by one percent — neither
//!   writes a flag — and `branchy`, which *reads* its flags, gained 1.36x
//!   rather than 2.2x. That spread is the claim: the win is exactly the dead
//!   flags and nothing else.
//! * **`+guard` was a wash, and the backend is what changed that.** It was
//!   expected to pay on `memcpy`, where `Smc::EndBlock` ends a block at every
//!   store; interpreted it cost about four percent instead, because the guard
//!   removes roughly fourteen dispatches out of fifteen and a dispatch is not
//!   what an IR interpreter spends its time on. The note written then said
//!   exactly when it would pay — *"once a host backend turns those three
//!   instructions into a not-taken compare and branch and a dispatch back into
//!   tens of instructions"* — and that is now measurable rather than predicted:
//!   compiled, `memcpy` runs at 171.8 Mi/s under `Smc::Guard` against
//!   137.0 Mi/s under `Smc::EndBlock` — a 25 % win, where the same comparison
//!   interpreted was a 4 % loss. The prediction was right and it is worth
//!   saying so, because the policy stayed the default on an argument rather
//!   than on a number.
//! * **The two workloads that were slower than the interpreter no longer
//!   are.** `branchy` and `chain` were 0.94x and 0.87x interpreted, for the
//!   reason recorded here: every row was one interpreter in front of another,
//!   and an x86 instruction with live flags lifts to fifteen IR instructions
//!   where an RV64I one lifts to two or three. Compiled they are about 8x and
//!   11x. The ratio is *larger* on x86 than on RISC-V for the same reason it
//!   was smaller before — fifteen IR instructions is fifteen dispatches saved.
//!
//! ```text
//! cargo bench --features jit-x86,cpu-x86-lift --bench x86_dispatch
//! cargo bench --features jit-x86,cpu-x86-lift --bench x86_dispatch -- --insns 20000000
//! cargo bench --features jit-x86,cpu-x86-lift --bench x86_dispatch -- --interp --reps 5
//! ```
//!
//! `--interp` prints a different table — the interpreter alone, in three
//! worlds — and is described at `interpreter_table`. `--compare` runs all three
//! production engines on those same rows with an exact clock budget. Use
//! `--budget N` to vary the scheduler quantum in that comparison. Add
//! `--strings BYTES` for full-span REP transfer and comparison rates in MB/s.
//!
//! What a wired local APIC costs an instruction is `rsemu-dev-pc`'s
//! `x86_apic_dispatch`, since that crate owns the APIC and depends on this
//! one (it was `--apic` while this benchmark lived in rsemu). It copies these
//! workloads, so a change to one belongs there too.

use std::sync::Arc;
use std::time::{Duration, Instant};

use rsemu_core::error::{BusError, Result};
use rsemu_core::space::{AddressSpace, MemAttrs, MemResult};
use rsemu_core::value::Width;
use rsemu_cpu_x86::differential::{self, BASE, Case, DATA, RAM_SIZE};
use rsemu_cpu_x86::isa::seg;
use rsemu_cpu_x86::lift::{
    self, FLAG_BITS, FLAG_SLOTS, Flags, RIP, SLOT_COUNT, Shape, Smc, World, r_slot,
};
use rsemu_ir::{AccessKind, InsnStart, IrHost, MemOp, RegSlot};
use rsemu_jit::{
    BlockCache, Context, DirtyPages, Dispatcher, Epoch, FastMem, Frontend, StoreLog, Tlb,
    Translation,
};

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    if args.compare {
        compare_table(&args);
        return;
    }
    if args.interp {
        interpreter_table(&args);
        return;
    }
    println!(
        "rsemu x86 jit benchmark — {} guest instructions per run, best of {}\n",
        args.insns, args.reps
    );
    println!(
        "{:<12} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11} {:>11}",
        "workload",
        "interpreter",
        "lift-each",
        "cached",
        "+tlb",
        "+extended",
        "+trace",
        "+elide",
        "+guard",
        "+hostguard",
        "+compiled",
        "+allocated",
    );

    // The ten configurations, in the order the table lists them. Each one
    // changes exactly one thing from the row above it, which is what lets a
    // number attach to a mechanism rather than to a release.
    let configs = [
        Config::new(false, false, Shape::BasicBlock, Flags::Eager, Smc::EndBlock),
        Config::new(true, false, Shape::BasicBlock, Flags::Eager, Smc::EndBlock),
        Config::new(true, true, Shape::BasicBlock, Flags::Eager, Smc::EndBlock),
        Config::new(true, true, Shape::Extended, Flags::Eager, Smc::EndBlock),
        Config::new(true, true, Shape::Trace, Flags::Eager, Smc::EndBlock),
        Config::new(true, true, Shape::Trace, Flags::Elide, Smc::EndBlock),
        Config::new(true, true, Shape::Trace, Flags::Elide, Smc::Guard),
        Config::new(true, true, Shape::Trace, Flags::Elide, Smc::HostGuard),
        Config::new(true, true, Shape::Trace, Flags::Elide, Smc::HostGuard).compiled(Regs::Frame),
        Config::new(true, true, Shape::Trace, Flags::Elide, Smc::HostGuard).compiled(Regs::Scan),
    ];

    for w in workloads() {
        let interp = best(args.reps, || run_interpreter(&w, args.insns));
        let mut times = Vec::new();
        for cfg in configs {
            times.push(best(args.reps, || run_translated(&w, args.insns, cfg)));
        }
        print!("{:<12} {:>11}", w.name, mips(args.insns, interp));
        for t in &times {
            print!(" {:>11}", mips(args.insns, *t));
        }
        println!();
        print!("{:<12} {:>11}", "", "1.00x");
        for t in &times {
            print!(" {:>11}", ratio(interp, *t));
        }
        println!();
        // The two compiled columns against each other, which is the number the
        // register allocator is actually accountable for. Against the
        // interpreter both are enormous and the difference between them is
        // invisible.
        if let (Some(frame), Some(scan)) = (times.iter().nth_back(1), times.last()) {
            println!(
                "{:<12} {:>107} {:>11}",
                "",
                "the allocator against the frame:",
                ratio(*frame, *scan)
            );
        }
    }
    println!(
        "\nEvery row was checked against the interpreter's final register file \
         and flags before it was timed."
    );
    println!();
    quantum(args.reps, args.insns);
}

// ---------------------------------------------------------------------------
// `--interp`: the interpreter alone, in every world it runs in
// ---------------------------------------------------------------------------

/// The interpreter tier and nothing else: `X86::step` and `X86::run_budget`
/// under [`Engine::Interp`](rsemu_cpu_x86::Engine::Interp), per workload and
/// per **world**.
///
/// The main table's workloads are all unpaged 32-bit protected mode, which is
/// the one world a real 64-bit guest spends none of its time in. So each of
/// them is run a second time under legacy paging ([`Case::paged`]), and a
/// second set written for 64-bit mode ([`Case::long`]) is run under IA-32e
/// paging with its data window at `differential::HIGH` — where a load is a
/// segment-free linear address, a data-TLB probe and a physical read, which is
/// what the interpreter's memory path is on such a guest.
///
/// Two columns, because they are two entry points with different overheads:
/// `step` is one call per guest instruction, and `run_budget` is the
/// scheduler's, at `machines/pc64.machine`'s ten thousand ticks. **Both are in
/// guest instructions per second**: a budget is in clocks, so the clocks the
/// `step` run charged for its instructions are counted first and `run_budget`
/// is then handed exactly that many, which is the same instructions.
///
/// Median of `--reps` runs with the range beside it. `--only <substring>`
/// keeps the rows whose `world/workload` name contains it and `--path step` or
/// `--path budget` one of the two columns, which is what makes one cell cheap
/// enough to put under `valgrind --tool=callgrind` and nothing else in the
/// profile: a cell is one warm-up and `--reps` runs, so the host instructions
/// per guest instruction are the total over `(reps + 1) * insns`.
fn interpreter_table(args: &Args) {
    println!(
        "rsemu x86 interpreter — {} guest instructions (or ticks) per run, median of {} (min–max)\n",
        args.insns, args.reps
    );
    println!(
        "{:<22} {:>28} {:>28}",
        "world/workload", "step, Mi/s", "run_budget(10000), Mi/s"
    );
    for (name, case, _) in cases(args) {
        let w = Workload { name: "", case };
        let step = args.path.step().then(|| {
            let took = spread(args.reps, || run_interpreter(&w, args.insns));
            spread_rate(args.insns, took)
        });
        let budget = args.path.budget().then(|| {
            let clocks = clocks_for(&w, args.insns);
            let took = spread(args.reps, || {
                run_core(&w, clocks, rsemu_cpu_x86::Engine::Interp, 10_000)
            });
            spread_rate(args.insns, took)
        });
        println!(
            "{:<22} {:>28} {:>28}",
            name,
            step.unwrap_or_else(|| "-".to_string()),
            budget.unwrap_or_else(|| "-".to_string())
        );
    }
}

/// Each five-instruction loop resets both indexes and the count. A
/// nonzero source and a zero destination make REPNE compare and scan
/// visit the full span, and make a missed move visible in the RAM check.
fn string_cases(len: u32) -> Vec<(String, Case, bool)> {
    let mut rows = Vec::new();
    for (name, op) in [
        ("movsb", [0xf3, 0xa4]),
        ("stosb", [0xf3, 0xaa]),
        ("cmpsb", [0xf2, 0xa6]),
        ("scasb", [0xf2, 0xae]),
    ] {
        for long in [false, true] {
            let mut code = Vec::new();
            for mov in [[0x89, 0xd6], [0x89, 0xdf]] {
                // SI from DX, DI from BX
                if long {
                    code.push(0x48);
                }
                code.extend(mov);
            }
            code.push(0xb9); // mov ecx, len
            code.extend(len.to_le_bytes());
            code.extend(op);
            code.extend(jmp_back(-((code.len() + 2) as i8)));
            let mut case = Case::new(code)
                .with_reg(0, 0x5a)
                .with_reg(2, DATA)
                .with_reg(3, DATA + 4096);
            case.pointers = (1 << 2) | (1 << 3);
            let (world, case) = if long {
                ("long64", case.long())
            } else {
                ("paged32", case.paged())
            };
            rows.push((format!("{world}/{name}"), case, false));
        }
    }
    rows
}

fn cases(args: &Args) -> Vec<(String, Case, bool)> {
    let mut rows = if let Some(len) = args.strings {
        string_cases(len)
    } else {
        let mut rows = Vec::new();
        for w in workloads() {
            rows.push((format!("prot32/{}", w.name), w.case, false));
        }
        for w in workloads() {
            rows.push((format!("paged32/{}", w.name), w.case.paged(), false));
        }
        for w in workloads64() {
            rows.push((format!("long64/{}", w.name), w.case, false));
        }
        if args.compare {
            for w in workloads_at(BASE) {
                if matches!(w.name, "load-heavy" | "memcpy") {
                    rows.push((format!("flat32/{}", w.name), w.case.paged(), true));
                }
            }
        }
        rows
    };
    if let Some(only) = &args.only {
        rows.retain(|(name, _, _)| name.contains(only));
        assert!(!rows.is_empty(), "no x86 workload matches {only:?}");
    }
    rows
}

/// Use the exact clocks for the requested number of steps. Leave calibration,
/// machine construction, counters and comparisons out of each timed region.
fn compare_table(args: &Args) {
    use rsemu_cpu_x86::Engine;

    let (units, heading) = match args.strings {
        Some(len) => {
            println!("{len} bytes per REP, one REP every five instructions");
            let bytes = (args.insns / 5)
                .checked_mul(u64::from(len))
                .expect("byte count overflow");
            (bytes, "MB/s (min–max)")
        }
        None => (args.insns, "Mi/s (min–max)"),
    };
    println!(
        "x86 run_budget, {} instructions, {} ticks per quantum, {} repetitions",
        args.insns, args.budget, args.reps
    );
    println!(
        "{:<22} {:<10} {:>24} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "world/workload",
        "engine",
        heading,
        "retired",
        "interpreted",
        "compiled",
        "fast loads",
        "fast stores"
    );
    for (name, case, flat_ds) in cases(args) {
        let build = |engine| {
            let (space, ram) = differential::machine(&case);
            if let Some(len) = args.strings {
                ram.fill(case.program_offset() + DATA, u64::from(len), 0x5a)
                    .unwrap();
            }
            let cpu = differential::oracle(&case, space).with_engine(engine);
            if flat_ds {
                let mut sys = cpu.sys();
                let ds = sys.seg_mut(seg::DS);
                ds.base = 0;
                ds.limit = u32::MAX;
                cpu.set_sys(sys);
            }
            (cpu, ram)
        };
        let (reference, ram) = build(Engine::Interp);
        let mut clocks = 0u64;
        for _ in 0..args.insns {
            let used = reference.step();
            assert_ne!(used, 0, "{name}: reference stopped");
            clocks = clocks.checked_add(used).expect("clock count overflow");
        }
        if let Some(len) = args.strings {
            let regs = reference.regs();
            assert_eq!(regs.rip, BASE, "{name}: complete loop");
            assert_eq!(regs.rcx, 0, "{name}: early REP termination");
            assert_eq!(regs.rdi, regs.rbx + u64::from(len), "{name}: destination");
        }
        let mut expected = vec![0; case.ram_size() as usize];
        ram.read_at(0, &mut expected).unwrap();
        let mut bytes = vec![0; expected.len()];
        for (label, engine) in [
            ("interp", Engine::Interp),
            ("jit", Engine::Jit),
            ("jit-host", Engine::JitHost),
        ] {
            let mut counters = None;
            let measured = spread(args.reps, || {
                let (cpu, ram) = build(engine);
                let took = time_core(&cpu, clocks, args.budget);
                assert_eq!(reference.cycles(), cpu.cycles(), "{name} {label}: cycles");
                assert_eq!(reference.regs(), cpu.regs(), "{name} {label}: registers");
                assert_eq!(reference.sys(), cpu.sys(), "{name} {label}: system state");
                ram.read_at(0, &mut bytes).unwrap();
                assert!(bytes == expected, "{name} {label}: memory");
                counters = cpu.jit_stats();
                took
            });
            let (retired, interpreted, compiled, loads, stores) =
                counters.map_or((0, args.insns, 0, 0, 0), |c| {
                    (
                        c.retired,
                        c.interpreted,
                        c.compiled,
                        c.fast_loads,
                        c.fast_stores,
                    )
                });
            println!(
                "{name:<22} {label:<10} {:>24} {retired:>12} {interpreted:>12} {compiled:>12} {loads:>12} {stores:>12}",
                spread_rate(units, measured)
            );
        }
    }
}

/// How many clocks the interpreter charges for `insns` instructions of `w`.
///
/// Counted over a sample and scaled, so that a profile of the `run_budget`
/// column is not one third `step`: every workload is a loop of a dozen
/// instructions at most, so twelve thousand of them is a thousand periods and
/// the scaling is good to a part in a thousand.
fn clocks_for(w: &Workload, insns: u64) -> u64 {
    const SAMPLE: u64 = 12_000;
    let (space, _ram) = differential::machine(&w.case);
    let cpu = differential::oracle(&w.case, space);
    let sample = SAMPLE.min(insns);
    let clocks: u64 = (0..sample).map(|_| cpu.step()).sum();
    (u128::from(clocks) * u128::from(insns) / u128::from(sample.max(1))) as u64
}

/// Which of [`interpreter_table`]'s two columns to run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Both,
    Step,
    Budget,
}

impl Path {
    fn step(self) -> bool {
        self != Path::Budget
    }
    fn budget(self) -> bool {
        self != Path::Step
    }
}

/// The median, the fastest and the slowest of `reps` timed runs after one
/// warm-up.
fn spread(reps: usize, mut f: impl FnMut() -> Duration) -> (Duration, Duration, Duration) {
    f();
    let mut times: Vec<Duration> = (0..reps.max(1)).map(|_| f()).collect();
    times.sort();
    (times[times.len() / 2], times[0], times[times.len() - 1])
}

fn spread_rate(units: u64, (median, fastest, slowest): (Duration, Duration, Duration)) -> String {
    let rate = |d: Duration| units as f64 / d.as_secs_f64() / 1e6;
    format!(
        "{:.1} ({:.1}–{:.1})",
        rate(median),
        rate(slowest),
        rate(fastest)
    )
}

/// The 64-bit workloads for `--interp` and `--compare`. Four loops match
/// [`workloads`] with the long-mode encodings. The others exercise near
/// calls and returns, integer extension and dependent stack accesses.
///
/// Pointer registers hold offsets into the data window and are marked in
/// [`Case::pointers`], so the harness rebases them to `differential::HIGH`.
fn workloads64() -> Vec<Workload> {
    let pointer = |case: Case, n: usize, offset: u64| {
        let mut case = case.with_reg(n, offset);
        case.pointers |= 1 << n;
        case
    };

    let mut alu = Vec::new();
    alu.extend_from_slice(&[0x48, 0x01, 0xc8]); // add rax, rcx
    alu.extend_from_slice(&[0x48, 0x29, 0xd3]); // sub rbx, rdx
    alu.extend_from_slice(&[0x4c, 0x31, 0xc7]); // xor rdi, r8
    alu.extend_from_slice(&[0x48, 0x21, 0xc5]); // and rbp, rax
    alu.extend_from_slice(&[0x49, 0x09, 0xd9]); // or  r9, rbx
    alu.extend_from_slice(&[0x48, 0x83, 0xc0, 0x03]); // add rax, 3
    let back = -(alu.len() as i32 + 2) as i8;
    alu.extend_from_slice(&jmp_back(back));

    let mut copy = Vec::new();
    copy.extend_from_slice(&[0x8a, 0x04, 0x1e]); // mov al, [rsi+rbx]
    copy.extend_from_slice(&[0x88, 0x04, 0x1f]); // mov [rdi+rbx], al
    copy.extend_from_slice(&[0xff, 0xc3]); // inc ebx
    copy.extend_from_slice(&alu_imm(4, 3, 0x7ff)); // and ebx, 0x7ff
    let back = -(copy.len() as i32 + 2) as i8;
    copy.extend_from_slice(&jmp_back(back));

    let mut loads = Vec::new();
    loads.extend_from_slice(&[0x48, 0x8b, 0x2b]); // mov rbp, [rbx]
    loads.extend_from_slice(&[0x48, 0x8b, 0x29]); // mov rbp, [rcx]
    loads.extend_from_slice(&[0x48, 0x8b, 0x2a]); // mov rbp, [rdx]
    loads.extend_from_slice(&[0x48, 0x8b, 0x2e]); // mov rbp, [rsi]
    let back = -(loads.len() as i32 + 2) as i8;
    loads.extend_from_slice(&jmp_back(back));

    let mut branchy = Vec::new();
    branchy.extend_from_slice(&[0x39, 0xc8]); // cmp eax, ecx
    branchy.extend_from_slice(&[0x7c, 0x04]); // jl +4
    branchy.extend_from_slice(&[0xff, 0xc0, 0xff, 0xc0]); // inc eax ; inc eax
    branchy.extend_from_slice(&[0x39, 0xda]); // cmp edx, ebx
    branchy.extend_from_slice(&[0x75, 0x02]); // jne +2
    branchy.extend_from_slice(&[0xff, 0xc3]); // inc ebx
    branchy.extend_from_slice(&[0x83, 0xc0, 0x01]); // add eax, 1
    let back = -(branchy.len() as i32 + 2) as i8;
    branchy.extend_from_slice(&jmp_back(back));

    // push, pop, call and ret: 0: push rax / 1: pop rcx / 2: call 9 /
    // 7: jmp 0 / 9: ret.
    let calls = vec![0x50, 0x59, 0xe8, 0x02, 0x00, 0x00, 0x00, 0xeb, 0xf7, 0xc3];

    // The low byte of EAX visits all 256 values. Below 128 the two
    // extensions agree, above it the signed comparison changes direction.
    let mut extend = vec![
        0x0f, 0xb6, 0xc8, // movzx ecx, al
        0x0f, 0xbe, 0xd0, // movsx edx, al
        0x8d, 0x5a, 0x20, // lea ebx, [rdx + 32]
        0x39, 0xcb, // cmp ebx, ecx
        0x0f, 0x9c, 0xc1, // setl cl
        0x0f, 0x4c, 0xda, // cmovl ebx, edx
        0xff, 0xc0, // inc eax
    ];
    extend.extend_from_slice(&jmp_back(-((extend.len() + 2) as i8)));

    // Reverse the four registers on each trip. Every pop depends on
    // a store and the stack pointer returns to its starting value.
    let stack = vec![
        0x50, 0x51, 0x52, 0x53, // push rax, rcx, rdx, rbx
        0x58, 0x59, 0x5a, 0x5b, // pop rax, rcx, rdx, rbx
        0xeb, 0xf6, // jmp to start
    ];

    vec![
        Workload {
            name: "alu-loop",
            case: Case::seeded(alu).long(),
        },
        Workload {
            name: "memcpy",
            case: pointer(pointer(Case::new(copy), 6, DATA), 7, DATA + 0x0800).long(),
        },
        Workload {
            name: "load-heavy",
            case: pointer(
                pointer(
                    pointer(pointer(Case::new(loads), 3, DATA + 0x10), 1, DATA + 0x400),
                    2,
                    DATA + 0x1000,
                ),
                6,
                DATA + 0x1800,
            )
            .long(),
        },
        Workload {
            name: "branchy",
            case: Case::seeded(branchy).long(),
        },
        Workload {
            name: "call-ret",
            case: Case::new(calls).long(),
        },
        Workload {
            name: "extend",
            case: Case::new(extend).long(),
        },
        Workload {
            name: "stack",
            case: Case::seeded(stack).long(),
        },
    ]
}

// ---------------------------------------------------------------------------
// Table two: the quantum
// ---------------------------------------------------------------------------

/// The scheduler budgets swept, in bus accesses.
///
/// `machines/pc64.machine` runs on **10 000**, which is the column that
/// matters; the rest bracket it so the shape of the curve is visible.
const BUDGETS: [u64; 6] = [64, 256, 1_024, 4_096, 10_000, 65_536];

/// Throughput through a whole [`X86`](rsemu_cpu_x86::X86), in quanta.
///
/// The table above drives [`Dispatcher`] from a host of its own, so it cannot
/// see `cpu::x86::engine::Host` at all — and that host is where the budget
/// seam and the interrupt seam both live. This one runs the real core, which
/// makes `IrHost::spent` measurable: it is asked at every guest instruction
/// boundary of every block, so anything added to it is felt here and nowhere
/// else in this file. The `interp` row shares no code with it and is the
/// control that says what the noise floor is.
fn quantum(reps: usize, insns: u64) {
    println!("the quantum: throughput against `X86::run_budget`'s budget\n");
    println!(
        "Millions of *bus accesses* per second — the currency the scheduler and \
         the seam\nboth speak, one per instruction plus one per memory access. \
         Read across a row.\n"
    );
    print!("{:<12} {:>10}", "engine", "workload");
    for budget in BUDGETS {
        print!(" {budget:>11}");
    }
    println!();
    for (name, engine) in [
        ("interp", rsemu_cpu_x86::Engine::Interp),
        ("jit", rsemu_cpu_x86::Engine::Jit),
        ("jit-host", rsemu_cpu_x86::Engine::JitHost),
    ] {
        for w in workloads() {
            print!("{name:<12} {:>10}", w.name);
            for budget in BUDGETS {
                let took = best(reps, || run_core(&w, insns, engine, budget));
                print!(" {:>11}", mips(insns, took));
            }
            println!();
        }
    }
}

/// Run one workload through a whole core, in quanta of `budget` ticks.
fn run_core(w: &Workload, insns: u64, engine: rsemu_cpu_x86::Engine, budget: u64) -> Duration {
    let (space, _ram) = differential::machine(&w.case);
    let cpu = differential::oracle(&w.case, space).with_engine(engine);
    let took = time_core(&cpu, insns, budget);
    assert!(
        !cpu.is_halted(),
        "{}: the guest trapped under {engine:?}",
        w.name
    );
    took
}

fn time_core(cpu: &rsemu_cpu_x86::X86, clocks: u64, budget: u64) -> Duration {
    let start = Instant::now();
    let mut left = clocks;
    while left > 0 {
        let ticks = budget.min(left);
        let used = cpu.run_budget(ticks);
        assert_eq!(used, ticks, "unexpected early exit");
        left -= used;
    }
    start.elapsed()
}

/// Millions of guest instructions per second, as a string.
fn mips(insns: u64, took: Duration) -> String {
    let secs = took.as_secs_f64();
    if secs <= 0.0 {
        return "-".into();
    }
    format!("{:.1} Mi/s", insns as f64 / secs / 1e6)
}

/// How much faster than the baseline, as a string.
fn ratio(base: Duration, other: Duration) -> String {
    if other.as_secs_f64() <= 0.0 {
        return "-".into();
    }
    format!("{:.2}x", base.as_secs_f64() / other.as_secs_f64())
}

/// The best of `reps` timed runs, after one warm-up.
fn best(reps: usize, mut f: impl FnMut() -> Duration) -> Duration {
    let _ = f();
    (0..reps.max(1)).map(|_| f()).min().unwrap_or_default()
}

/// One point in the configuration space.
#[derive(Debug, Clone, Copy)]
struct Config {
    cache: bool,
    tlb: bool,
    shape: Shape,
    flags: Flags,
    smc: Smc,
    /// Where a compiled block keeps its temporaries, or `None` when the blocks
    /// are interpreted rather than compiled.
    compiled: Option<Regs>,
}

impl Config {
    const fn new(cache: bool, tlb: bool, shape: Shape, flags: Flags, smc: Smc) -> Config {
        Config {
            cache,
            tlb,
            shape,
            flags,
            smc,
            compiled: None,
        }
    }

    /// The same configuration, executed by `ROADMAP.md` §9's x86-64 backend.
    const fn compiled(mut self, regs: Regs) -> Config {
        self.compiled = Some(regs);
        self
    }
}

/// Where a compiled block keeps its temporaries.
///
/// Mirrors `jit::x86::Regs` rather than naming it, so this file still builds
/// where the backend does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Regs {
    /// Every temporary in a frame slot: the backend before the allocator.
    Frame,
    /// Linear scan over the block's live intervals.
    Scan,
}

/// Attach the host code generator, where this build has one.
///
/// The backend is behind `jit-x86` and `cfg`-gated to an x86-64 Linux host, so
/// this file builds and runs everywhere; where there is no backend the compiled
/// column simply repeats the one beside it.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
fn with_backend(disp: Dispatcher, regs: Regs) -> Dispatcher {
    let mut engine = rsemu_jit::host::Engine::new().expect("a W^X code buffer");
    engine.set_regs(match regs {
        Regs::Frame => rsemu_jit::host::Regs::Frame,
        Regs::Scan => rsemu_jit::host::Regs::Scan,
    });
    disp.with_backend(engine)
}

#[cfg(not(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
)))]
fn with_backend(disp: Dispatcher, _regs: Regs) -> Dispatcher {
    disp
}

// ---------------------------------------------------------------------------
// The workloads
// ---------------------------------------------------------------------------

struct Workload {
    name: &'static str,
    case: Case,
}

/// `group 81 /ext r32, imm32`.
fn alu_imm(ext: u8, reg: u8, imm: u32) -> Vec<u8> {
    let mut out = vec![0x81, 0xc0 | (ext << 3) | reg];
    out.extend_from_slice(&imm.to_le_bytes());
    out
}

/// `jmp rel8`, backwards over `back` bytes counted from the end of the jump.
fn jmp_back(back: i8) -> Vec<u8> {
    vec![0xeb, back as u8]
}

fn workloads() -> Vec<Workload> {
    workloads_at(0)
}

fn workloads_at(base: u64) -> Vec<Workload> {
    // Two windows inside the data segment, 2 KiB apart, so the copy loop's
    // pointers can be wrapped back into them with an `and` and an `or`.
    let src = (base + DATA) as u32;
    let dst = src + 0x800;

    let mut alu = Vec::new();
    alu.extend_from_slice(&[0x01, 0xc8]); // add eax, ecx
    alu.extend_from_slice(&[0x29, 0xd3]); // sub ebx, edx
    alu.extend_from_slice(&[0x31, 0xf7]); // xor edi, esi
    alu.extend_from_slice(&[0x21, 0xc5]); // and ebp, eax
    alu.extend_from_slice(&[0x09, 0xd9]); // or ecx, ebx
    alu.extend_from_slice(&[0x83, 0xc0, 0x03]); // add eax, 3
    let back = -(alu.len() as i32 + 2) as i8;
    alu.extend_from_slice(&jmp_back(back));
    alu.push(0xf4);

    let mut copy = Vec::new();
    copy.extend_from_slice(&[0x8a, 0x06]); // mov al, [esi]
    copy.extend_from_slice(&[0x88, 0x07]); // mov [edi], al
    copy.extend_from_slice(&[0x46]); // inc esi
    copy.extend_from_slice(&[0x47]); // inc edi
    copy.extend_from_slice(&alu_imm(4, 6, 0x7ff)); // and esi, 0x7ff
    copy.extend_from_slice(&alu_imm(4, 7, 0x7ff)); // and edi, 0x7ff
    copy.extend_from_slice(&alu_imm(1, 6, src)); // or  esi, src
    copy.extend_from_slice(&alu_imm(1, 7, dst)); // or  edi, dst
    let back = -(copy.len() as i32 + 2) as i8;
    copy.extend_from_slice(&jmp_back(back));
    copy.push(0xf4);

    let mut loads = Vec::new();
    loads.extend_from_slice(&[0x8b, 0x2b]); // mov ebp, [ebx]
    loads.extend_from_slice(&[0x8b, 0x29]); // mov ebp, [ecx]
    loads.extend_from_slice(&[0x8b, 0x2a]); // mov ebp, [edx]
    loads.extend_from_slice(&[0x8b, 0x2e]); // mov ebp, [esi]
    let back = -(loads.len() as i32 + 2) as i8;
    loads.extend_from_slice(&jmp_back(back));
    loads.push(0xf4);

    let mut branchy = Vec::new();
    branchy.extend_from_slice(&[0x39, 0xc8]); // cmp eax, ecx
    branchy.extend_from_slice(&[0x7c, 0x02]); // jl +2
    branchy.extend_from_slice(&[0x40, 0x40]); // inc eax ; inc eax
    branchy.extend_from_slice(&[0x39, 0xda]); // cmp edx, ebx
    branchy.extend_from_slice(&[0x75, 0x01]); // jne +1
    branchy.extend_from_slice(&[0x43]); // inc ebx
    branchy.extend_from_slice(&[0x83, 0xc0, 0x01]); // add eax, 1
    let back = -(branchy.len() as i32 + 2) as i8;
    branchy.extend_from_slice(&jmp_back(back));
    branchy.push(0xf4);

    // Four blocks in a cycle: each `jmp` is a direct transfer, so the exits are
    // patched four ways and a chained edge is a real edge.
    let mut chain = Vec::new();
    for _ in 0..4 {
        chain.extend_from_slice(&[0x40]); // inc eax
        chain.extend_from_slice(&[0xeb, 0x00]); // jmp +0 (to the next block)
    }
    let back = -(chain.len() as i32 + 2) as i8;
    chain.extend_from_slice(&jmp_back(back));
    chain.push(0xf4);

    vec![
        Workload {
            name: "alu-loop",
            case: Case::seeded(alu),
        },
        Workload {
            name: "memcpy",
            case: Case::new(copy)
                .with_reg(6, u64::from(src))
                .with_reg(7, u64::from(dst)),
        },
        Workload {
            name: "load-heavy",
            // Four pointers, three of them in a different page from the first,
            // so the TLB answers about several entries rather than one.
            case: Case::new(loads)
                .with_reg(3, base + DATA + 0x11)
                .with_reg(1, base + DATA + 0x400)
                .with_reg(2, base + DATA + 0x1000)
                .with_reg(6, base + DATA + 0x1800),
        },
        Workload {
            name: "branchy",
            case: Case::seeded(branchy),
        },
        Workload {
            name: "chain",
            case: Case::seeded(chain),
        },
    ]
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

fn run_interpreter(w: &Workload, insns: u64) -> Duration {
    let (space, _ram) = differential::machine(&w.case);
    let cpu = differential::oracle(&w.case, space);
    let start = Instant::now();
    for _ in 0..insns {
        cpu.step();
    }
    let took = start.elapsed();
    assert!(!cpu.is_halted(), "{}: the guest trapped", w.name);
    took
}

/// The largest number of blocks one dispatcher call is asked for.
const BLOCK_BUDGET: usize = 4096;

/// The translated path, with every mechanism switched independently.
///
/// Checked against the interpreter before it is timed: the two must reach the
/// same eight registers *and the same flags* after the same number of guest
/// instructions, or the number below is measuring a guest that stopped working.
fn run_translated(w: &Workload, insns: u64, cfg: Config) -> Duration {
    let (space, _ram) = differential::machine(&w.case);
    let mut front = Lifter::new(&w.case, Arc::clone(&space), cfg);
    let mut host = BenchHost::new(&w.case, space, cfg.tlb);
    // "No cache" is one block per call plus a flush between, which also removes
    // chaining — a translator that re-lifts has no predecessor to patch.
    let mut disp =
        Dispatcher::with_cache(BlockCache::with_capacity(if cfg.cache { 1024 } else { 1 }));
    if let Some(regs) = cfg.compiled {
        disp = with_backend(disp, regs);
    }
    let mut budget = if cfg.cache { BLOCK_BUDGET } else { 1 };

    let start = Instant::now();
    let mut done = 0u64;
    let mut pc = BASE;
    while done < insns {
        let run = disp
            .run(&mut front, &mut host, pc, budget)
            .expect("the dispatcher runs");
        assert!(
            run.insns > 0,
            "{}: the dispatcher made no progress ({:?})",
            w.name,
            run.stop
        );
        done += run.insns as u64;
        pc = run.pc;
        if !cfg.cache {
            disp.cache_mut().flush();
        } else if run.blocks > 0 {
            // Re-aim at what is left. A budget in *blocks* means a trace can
            // overshoot the target by an order of magnitude.
            let per_block = (run.insns as u64 / run.blocks as u64).max(1);
            budget = usize::try_from((insns.saturating_sub(done) / per_block) + 1)
                .unwrap_or(BLOCK_BUDGET)
                .clamp(1, BLOCK_BUDGET);
        }
    }
    let took = start.elapsed();
    if std::env::var("RSEMU_BENCH_STATS").is_ok() {
        eprintln!("{} {cfg:?}: {done} insns, {:?}", w.name, disp.stats());
    }

    // The check. `done` is at least `insns`, so the oracle runs the same number
    // the translated path actually retired.
    let (oracle_space, _oracle_ram) = differential::machine(&w.case);
    let cpu = differential::oracle(&w.case, oracle_space);
    for _ in 0..done {
        cpu.step();
    }
    let regs = cpu.regs();
    for n in 0..16u8 {
        assert_eq!(
            regs.qword(n),
            host.slots[r_slot(n).0 as usize],
            "{}: register {n} disagrees after {done} instructions under {cfg:?}",
            w.name
        );
    }
    assert_eq!(
        regs.eflags,
        host.eflags(),
        "{}: the flags disagree after {done} instructions under {cfg:?}",
        w.name
    );

    // Scaled to the instruction target, because a configuration cannot always
    // stop exactly on it: what is reported is time *per guest instruction*.
    Duration::from_secs_f64(took.as_secs_f64() * insns as f64 / done as f64)
}

// ---------------------------------------------------------------------------
// The frontend and the host
// ---------------------------------------------------------------------------

struct Lifter {
    world: World,
    cfg: Config,
    space: Arc<AddressSpace>,
}

impl Lifter {
    fn new(case: &Case, space: Arc<AddressSpace>, cfg: Config) -> Lifter {
        Lifter {
            world: differential::world(case),
            cfg,
            space,
        }
    }
}

impl<H: ?Sized> Frontend<H> for Lifter {
    fn epoch(&mut self) -> Epoch {
        Epoch {
            topology: self.space.generation(),
            translation: 0,
        }
    }
    fn key(&mut self) -> u64 {
        lift::key(&self.world, self.cfg.shape, self.cfg.smc, self.cfg.flags)
    }
    fn pc_slot(&self) -> RegSlot {
        RIP
    }
    fn translate(&mut self, pc: u64) -> Result<Translation> {
        let space = Arc::clone(&self.space);
        let mut src = |addr: u64| {
            space
                .read(addr, Width::U8, MemAttrs::DEFAULT)
                .ok()
                .map(|v| v as u8)
        };
        let lifted = lift::lift(
            &self.world,
            pc,
            &mut src,
            lift::MAX_INSNS,
            self.cfg.shape,
            self.cfg.smc,
            self.cfg.flags,
        )?;
        Ok(Translation {
            page: lifted.page,
            insns: lifted.insns,
            block: lifted.block,
        })
    }
}

const RING0: Context = Context {
    level: 0,
    translating: false,
};

struct BenchHost {
    slots: [u64; SLOT_COUNT as usize],
    space: Arc<AddressSpace>,
    /// `None` runs every access through the address space, which is the
    /// baseline the TLB row is compared against.
    tlb: Option<Tlb>,
    base: [u64; seg::COUNT],
    limit: u64,
    dirty: DirtyPages,
    /// `Smc::HostGuard`'s comparator and its answer: the physical page the
    /// program is on, and whether a store has landed in it.
    ///
    /// Unconditional rather than switched on the row's policy, because what
    /// the `+hostguard` column is *for* is the cost of asking — one compare
    /// per store — and a host that only asked on the rows that use the policy
    /// would be measuring a different program on each row. None of the
    /// workloads writes its own code, so it never answers `true`; that it
    /// would is what `cpu::x86::differential` asserts.
    code_page: u64,
    smc: bool,
}

impl BenchHost {
    fn new(case: &Case, space: Arc<AddressSpace>, tlb: bool) -> BenchHost {
        let world = differential::world(case);
        let mut slots = [0u64; SLOT_COUNT as usize];
        // The case's own answer rather than a second copy of it: `start_regs`
        // is what the oracle and the differential host both begin from, and it
        // is where the stack pointer and the data-window pointers are decided.
        for (n, value) in case.start_regs().iter().enumerate() {
            slots[n] = *value;
        }
        slots[RIP.0 as usize] = BASE;
        // The reserved bit, which `Regs::normalise_flags` forces on.
        slots[lift::EFLAGS_REST.0 as usize] = 0x0002;
        BenchHost {
            slots,
            tlb: tlb.then(|| Tlb::new(Arc::clone(&space))),
            space,
            base: world.seg_base,
            limit: RAM_SIZE - 1,
            dirty: DirtyPages::new(),
            code_page: differential::code_page(case.paged),
            smc: false,
        }
    }

    fn eflags(&self) -> u32 {
        let mut value = self.slots[lift::EFLAGS_REST.0 as usize] as u32;
        for (i, bit) in FLAG_BITS.iter().enumerate() {
            if self.slots[FLAG_SLOTS[i].0 as usize] & 1 != 0 {
                value |= bit;
            }
        }
        value
    }

    fn access(&mut self, mem: &MemOp, addr: u64, value: Option<u64>) -> MemResult<u64> {
        let sr = mem.seg.map_or(seg::DS, |s| s.0);
        let size = mem.size.bytes();
        let last = addr.checked_add(size - 1).ok_or(BusError::Protected)?;
        if last > self.limit {
            return Err(BusError::Protected);
        }
        let lin = self.base[usize::from(sr)].wrapping_add(addr);
        match (&mut self.tlb, value) {
            (Some(tlb), None) => tlb.read(
                AccessKind::Load,
                lin,
                lin,
                mem.size,
                RING0,
                MemAttrs::DEFAULT,
            ),
            (Some(tlb), Some(v)) => {
                self.dirty.note(lin, size);
                self.smc |= lin & !0xfff == self.code_page;
                tlb.write(lin, lin, mem.size, v, RING0, MemAttrs::DEFAULT)
                    .map(|()| 0)
            }
            (None, None) => self.space.read(lin, mem.size, MemAttrs::DEFAULT),
            (None, Some(v)) => {
                self.dirty.note(lin, size);
                self.smc |= lin & !0xfff == self.code_page;
                self.space
                    .write(lin, mem.size, v, MemAttrs::DEFAULT)
                    .map(|()| 0)
            }
        }
    }
}

impl IrHost for BenchHost {
    fn read_slot(&mut self, slot: RegSlot) -> u128 {
        u128::from(self.slots[slot.0 as usize])
    }
    fn write_slot(&mut self, slot: RegSlot, value: u128) {
        self.slots[slot.0 as usize] = value as u64;
    }
    fn load(&mut self, mem: &MemOp, addr: u64) -> MemResult<u64> {
        self.access(mem, addr, None)
    }
    fn store(&mut self, mem: &MemOp, addr: u64, value: u64) -> MemResult {
        self.access(mem, addr, Some(value)).map(|_| ())
    }
    fn charge(&mut self, _ticks: u64) {}
    fn insn_start(&mut self, _mark: &InsnStart) {}
    /// `Smc::HostGuard`'s obligation: leave the block at the first boundary
    /// after a store into the page the code came from.
    fn spent(&self) -> bool {
        self.smc
    }
}

impl StoreLog for BenchHost {
    fn drain_dirty(&mut self, sink: &mut dyn FnMut(u64)) {
        self.dirty.drain_dirty(sink);
    }
}

/// **No fast path, and that is x86's answer rather than this file's.**
///
/// A load's address here is an effective address: `Segments::linear` adds the
/// segment base and checks the limit before anything reaches the TLB, and
/// `cpu::x86::lift` says so by giving every `MemOp` a `SegId`. The backend
/// refuses to inline a segmented access for exactly that reason, so publishing
/// a plan would change nothing — see `cpu::x86::differential`'s `FastMem` impl.
/// The compiled column below therefore measures the code generator alone, with
/// every guest access still a call.
impl FastMem for BenchHost {}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

struct Args {
    insns: u64,
    reps: usize,
    /// Print [`interpreter_table`] and nothing else.
    interp: bool,
    compare: bool,
    strings: Option<u32>,
    budget: u64,
    /// With `--interp` or `--compare`, keep only the rows whose name contains this.
    only: Option<String>,
    /// With `--interp`, which column to run.
    path: Path,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Args {
        let mut out = Args {
            insns: 5_000_000,
            reps: 3,
            interp: false,
            compare: false,
            strings: None,
            budget: 10_000,
            only: None,
            path: Path::Both,
        };
        let mut args = args;
        let mut budget_set = false;
        let mut insns_set = false;
        let mut smoke = false;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--insns" => {
                    insns_set = true;
                    smoke = false;
                    out.insns = args
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--insns needs an instruction count")
                }
                "--reps" => {
                    out.reps = args
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--reps needs a repetition count")
                }
                "--smoke" => {
                    smoke = true;
                    out.insns = 20_000;
                }
                "--strings" => {
                    out.strings = Some(
                        args.next()
                            .and_then(|v| v.parse().ok())
                            .filter(|n| (1..=4096).contains(n))
                            .expect("--strings needs a byte count from 1 to 4096"),
                    );
                }
                "--interp" => out.interp = true,
                "--compare" => out.compare = true,
                "--budget" => {
                    budget_set = true;
                    out.budget = args
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--budget needs a tick count");
                }
                "--only" => out.only = Some(args.next().expect("--only needs a workload name")),
                "--path" => {
                    out.path = match args.next().as_deref() {
                        Some("step") => Path::Step,
                        Some("budget") => Path::Budget,
                        _ => panic!("--path must be step or budget"),
                    };
                }
                "--bench" => {}
                "--help" | "-h" => {
                    println!(
                        "x86_dispatch [--interp [--path step|budget] | --compare [--budget N] [--strings BYTES]] [--only NAME] [--insns N] [--reps N] [--smoke]"
                    );
                    std::process::exit(0);
                }
                _ => panic!("unknown option {arg:?}"),
            }
        }
        assert!(
            out.insns > 0 && out.reps > 0 && out.budget > 0,
            "counts must be positive"
        );
        if out.strings.is_some() {
            assert!(out.compare, "--strings requires --compare");
            if smoke {
                out.insns = 100;
            } else if !insns_set {
                out.insns = 5_000;
            }
            assert!(
                out.insns.is_multiple_of(5),
                "--strings requires a multiple of five instructions"
            );
        }
        assert!(!(out.compare && out.interp), "choose --compare or --interp");
        assert!(out.compare || !budget_set, "--budget requires --compare");
        assert!(
            out.interp || out.path == Path::Both,
            "--path requires --interp"
        );
        assert!(
            out.interp || out.compare || out.only.is_none(),
            "--only requires --interp or --compare"
        );
        out
    }
}
