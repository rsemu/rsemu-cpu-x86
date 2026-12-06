use super::*;

/// The machine this harness builds must be the world the lifter is told it
/// is in, and [`World::of`] is the only thing that can say so.
///
/// Without this the two could drift and every case would still pass, for
/// the worst possible reason: the subject and the oracle would agree
/// because the subject was told what the oracle was doing.
#[test]
fn a_hand_written_world_is_the_one_world_of_finds() {
    for case in [
        Case::new(vec![0xf4]),
        Case::new(vec![0xf4]).paged(),
        Case::new(vec![0xf4]).long(),
        Case::new(vec![0xf4]).compat(),
    ] {
        let (space, _ram) = machine(&case);
        let cpu = oracle(&case, space);
        let want = world(&case);
        let found = World::of(
            &cpu.regs(),
            &cpu.sys(),
            &config(&case),
            cpu.a20_open(),
            0,
            want.origin,
        )
        .expect("the harness builds a world the frontend lifts");
        assert_eq!(found, want);
    }
}

/// The physical page [`world`] writes down must be the page the machine's
/// own tables resolve the entry to.
///
/// The one claim in a paged case that is written by hand rather than
/// derived, and the one that would make every paged case pass for the
/// wrong reason: a block keyed on a page its bytes did not come from is
/// exactly the stale translation the key exists to prevent, and a harness
/// that agreed with itself would never notice.
#[test]
fn a_paged_entry_resolves_to_the_page_the_world_claims() {
    let case = Case::new(vec![0xf4]).paged();
    let (space, _ram) = machine(&case);
    let mmu = Mmu::new(&case);
    let phys = mmu
        .phys_of(&space, world(&case).linear(BASE))
        .expect("the entry page is mapped");
    assert_eq!(phys & !0xfff, PAGED_PROGRAM);
    assert_ne!(phys & !0xfff, BASE, "an identity map would test nothing");
    assert_eq!(world(&case).origin, Origin::Paged { phys });
}

/// The paged world is a world the frontend lifts, and the interpreter
/// agrees with it instruction for instruction, flag for flag and tick for
/// tick — including the ticks the page-table walks cost and the accessed
/// and dirty bits they wrote, which [`memory`] compares along with the
/// rest of RAM.
#[test]
fn a_paged_case_agrees_with_the_interpreter() {
    // mov eax, [ebx] ; add eax, ecx ; mov [ebx+4], eax ; hlt
    let program = vec![0x8b, 0x03, 0x01, 0xc8, 0x89, 0x43, 0x04, 0xf4];
    let case = Case::seeded(program).paged();
    match compare(&case) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 3, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

/// A paged case really does write the accessed and dirty bits, so the
/// byte-for-byte memory comparison above is comparing something.
///
/// Asserted separately because "both engines left RAM identical" is true
/// of a machine where neither engine touched a page table at all, and that
/// would be a harness measuring nothing.
/// Compatibility mode is a **fourth world** rather than a re-run of the
/// paged one, and the walk is what says so.
///
/// The same bytes, the same segment bases, the same physical frames — and
/// four levels of eight-byte entries rather than two of four, which is two
/// more descriptor reads for every translation that misses the buffer.
/// That is a tick column, and both engines have to agree about it, so a
/// harness that had quietly built the legacy walk here would be running
/// `the_same_corpus_agrees_with_paging_on` a second time under a different
/// name.
#[test]
fn compatibility_mode_walks_four_levels_where_the_paged_world_walks_two() {
    // A load and a store through a data segment, so the walk happens and
    // the dirty bit is written.
    let program = vec![0x8b, 0x03, 0x89, 0x43, 0x04, 0xf4];
    let legacy = Case::seeded(program.clone()).paged();
    let compat = Case::seeded(program).compat();
    let (a, b) = match (compare(&legacy), compare(&compat)) {
        (Ok(a), Ok(b)) => (a, b),
        (a, b) => panic!("{a:?}\n{b:?}"),
    };
    let (
        Verdict::Agreed {
            insns: ia,
            ticks: ta,
        },
        Verdict::Agreed {
            insns: ib,
            ticks: tb,
        },
    ) = (a.clone(), b.clone())
    else {
        panic!("both worlds run this program to completion: {a:?} {b:?}");
    };
    assert_eq!(ia, ib, "the same bytes retire the same instructions");
    assert!(
        tb > ta,
        "compatibility mode cost no more than the two-level walk ({ta} against {tb}), so \
             it is not walking four levels"
    );
    // And it is the *32-bit* world, not long mode's: `World::of` derives
    // the code segment's width from `Sys::sixty_four`, which is `LMA` and
    // `CS.L` together.
    assert!(!world(&Case::new(vec![0xf4]).compat()).long());
}

#[test]
fn a_paged_case_writes_the_accessed_and_dirty_bits() {
    let program = vec![0x8b, 0x03, 0x89, 0x43, 0x04, 0xf4];
    let case = Case::seeded(program).paged();
    let (space, ram) = machine(&case);
    let before = ram
        .read_u8(PTAB - BASE + 4 * ((BASE >> 12) & 0x3ff))
        .unwrap();
    assert_eq!(u64::from(before) & (pte::ACCESSED | pte::DIRTY), 0);
    let cpu = oracle(&case, space);
    for _ in 0..3 {
        cpu.step();
    }
    // The code page: fetched, so accessed and not dirty.
    let code = ram
        .read_u8(PTAB - BASE + 4 * ((BASE >> 12) & 0x3ff))
        .unwrap();
    assert_eq!(u64::from(code) & pte::ACCESSED, pte::ACCESSED);
    assert_eq!(u64::from(code) & pte::DIRTY, 0);
    // The data page — the one `EBX` points into — written, so both.
    let touched = BASE + case.start_regs()[3];
    let data = ram
        .read_u8(PTAB - BASE + 4 * ((touched >> 12) & 0x3ff))
        .unwrap();
    assert_eq!(
        u64::from(data) & (pte::ACCESSED | pte::DIRTY),
        pte::ACCESSED | pte::DIRTY
    );
}

/// The fifth world: long mode, which is the fourth plus `CR4.PAE`,
/// `EFER.LME` and a code segment with its `L` bit set.
///
/// `48` in front of each instruction is `REX.W`, so every operand here is
/// sixty-four bits wide — the width at which `ADD`'s carry has no bit
/// above it to be read from and at which a `MUL` needs a double-width
/// product the IR has one opcode for.
#[test]
fn a_long_mode_case_agrees_with_the_interpreter() {
    // mov rax, [rbx] ; add rax, rcx ; mov [rbx+8], rax ; hlt
    let program = vec![
        0x48, 0x8b, 0x03, 0x48, 0x01, 0xc8, 0x48, 0x89, 0x43, 0x08, 0xf4,
    ];
    let case = Case::seeded(program).long();
    match compare(&case) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 3, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

/// The registers `REX` invented, which a 32-bit encoding cannot name at
/// all — and the four-level walk that reaches them.
#[test]
fn the_upper_eight_registers_are_reachable_and_compared() {
    // mov r12, [r11] ; add r12, r13 ; mov [r11+8], r12 ; hlt
    let program = vec![
        0x4d, 0x8b, 0x23, 0x4d, 0x01, 0xec, 0x4d, 0x89, 0x63, 0x08, 0xf4,
    ];
    let case = Case::seeded(program).long();
    match compare(&case) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 3, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

/// A 64-bit `MUL`, whose product does not fit in one temporary.
///
/// The instruction [`lift`]'s "What the IR could not say" named as the one
/// that would reach [`Opcode::MULU2`](crate::ir::Opcode::MULU2), and the
/// reason it stayed unexercised for three rounds.
#[test]
fn a_sixty_four_bit_multiply_agrees_in_both_halves() {
    for (a, b) in [
        (0x1234_5678_9abc_def0u64, 0xfedc_ba98_7654_3210u64),
        (u64::MAX, u64::MAX),
        (1 << 63, 3),
        (0, 0x55),
    ] {
        for op in [0xe3u8, 0xeb] {
            // mul rbx / imul rbx, then hlt.
            let program = vec![0x48, 0xf7, op, 0xf4];
            let case = Case::new(program)
                .with_reg(0, a)
                .with_reg(3, b)
                .with_reg(2, 0x0bad_0bad_0bad_0bad)
                .long();
            match compare(&case) {
                Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 1, .. }), "{v:?}"),
                Err(e) => panic!("{a:#x} * {b:#x} ({op:#x}): {e}"),
            }
        }
    }
}

/// A bit scan that finds nothing writes nothing — and in long mode
/// "nothing" is the whole register, not the operand.
///
/// `Exec::bit_scan` returns without touching the destination when the
/// source is zero. The frontend used to select the destination's old
/// *operand* and write that back, which is the same thing at sixteen bits
/// and clears the upper half of the register at thirty-two, where a
/// doubleword write zero-extends. [`synthesize64`] only ever scanned with
/// `REX.W`, and a random source is almost never zero, so nothing
/// generated reached it.
#[test]
fn a_bit_scan_of_zero_leaves_the_whole_register_alone() {
    let wide = 0x1234_5678_9abc_def0u64;
    for scan in [0xbcu8, 0xbd] {
        for source in [0u64, 0x0000_0100_0000_0000, 0x8000_0010, 1 << 63] {
            // bsf/bsr eax, ecx ; hlt — then at sixteen bits, at
            // sixty-four, and into a register only `REX.R` can name.
            for program in [
                vec![0x0f, scan, 0xc1, 0xf4],
                vec![0x66, 0x0f, scan, 0xc1, 0xf4],
                vec![0x48, 0x0f, scan, 0xc1, 0xf4],
                vec![0x44, 0x0f, scan, 0xf9, 0xf4],
            ] {
                let case = Case::new(program.clone())
                    .with_reg(0, wide)
                    .with_reg(15, wide)
                    .with_reg(1, source)
                    .long();
                match compare(&case) {
                    Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 1, .. }), "{v:?}"),
                    Err(e) => panic!("{program:02x?} with a source of {source:#x}: {e}"),
                }
            }
        }
    }
}

/// `RIP`-relative addressing: the one mode whose effective address depends
/// on the instruction's own length.
#[test]
fn a_rip_relative_operand_agrees() {
    // mov rax, [rip+0x1000] ; mov [rip+0x1008], rax ; hlt
    let mut program = vec![0x48, 0x8b, 0x05];
    program.extend_from_slice(&0x1000u32.to_le_bytes());
    program.extend_from_slice(&[0x48, 0x89, 0x05]);
    program.extend_from_slice(&0x1008u32.to_le_bytes());
    program.push(0xf4);
    let case = Case::seeded(program).long();
    match compare(&case) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 2, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

/// A 32-bit case cannot start with a register wider than the world it runs
/// in, however wide the field holding it is.
///
/// [`Case::regs`] is sixty-four bits because the host is, and the fuzz
/// target fills registers from its input — so a number above 2^32 in a
/// 32-bit case is reachable. It would put the two engines on different
/// values, because [`lift`]'s slot invariant is that a slot holds the
/// architectural register and a 32-bit read of one is therefore the whole
/// slot, while `Regs::dword` truncates. That is a harness bug that would
/// be reported as a frontend divergence, which is the worst shape a
/// harness bug can have.
#[test]
fn a_narrow_world_narrows_the_registers_it_starts_with() {
    let wide = 0x1234_5678_9abc_def0u64;
    let flat = Case::new(vec![0x01, 0xc8, 0xf4])
        .with_reg(0, wide)
        .with_reg(1, wide);
    assert_eq!(flat.start_regs()[0], 0x9abc_def0);
    // And it does not narrow the world that can hold it.
    let long = Case::new(vec![0xf4]).with_reg(0, wide).long();
    assert_eq!(long.start_regs()[0], wide);
    // The two engines then agree, which is the property the narrowing is
    // for rather than the narrowing itself.
    match compare(&flat) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 1, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn a_handful_of_instructions_agree() {
    // mov eax, 0x12345678 ; add eax, ecx ; sub eax, 1 ; inc ebx ; hlt
    let program = vec![
        0xb8, 0x78, 0x56, 0x34, 0x12, 0x01, 0xc8, 0x83, 0xe8, 0x01, 0x43, 0xf4,
    ];
    let case = Case::seeded(program);
    match compare(&case) {
        Ok(v) => assert!(matches!(v, Verdict::Agreed { insns: 4, .. }), "{v:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn the_generator_produces_programs_the_frontend_actually_lifts() {
    // A generator that had stopped producing encodings in the subset would
    // leave every sweep passing and measuring nothing.
    let mut lifted = 0usize;
    for n in 0..200u64 {
        let case = Case::seeded(program(0x1234_0000 + n, 6));
        if let Ok(Verdict::Agreed { insns, .. } | Verdict::Trapped { insns }) = compare(&case) {
            lifted += insns;
        }
    }
    assert!(lifted > 400, "only {lifted} guest instructions were lifted");
}

/// The same corpus, executed as host code.
///
/// x86 is where the backend earns its keep: `cpu::x86::lift` turns one
/// guest instruction with live flags into a dozen or more IR instructions —
/// a `popcount` for `PF`, an `extract` for `AF`, two comparisons and a
/// `movcond` — which is exactly the shape an interpreter is worst at and a
/// code generator is best at. It is also the only frontend in the tree that
/// emits `rotlc`, `mulu2`, `bswap`, `clz` and `ctz` at all, so this is the
/// only harness that covers those lowerings against a real guest.
#[cfg(any(
    all(feature = "jit-x86", target_os = "linux", target_arch = "x86_64"),
    all(
        feature = "jit-arm64",
        any(target_os = "linux", target_os = "macos"),
        target_arch = "aarch64"
    )
))]
mod compiled {
    use super::*;

    fn agreed(case: &Case, blocks: usize) -> CachedRun {
        match measure_compiled(case, blocks) {
            Ok(run) => run,
            Err(e) => panic!("diverged on the compiled path:\n{e}"),
        }
    }

    #[test]
    fn a_generated_corpus_agrees_when_it_is_compiled() {
        let mut compiled = 0u64;
        let mut steps = 0usize;
        for n in 0..400u64 {
            let case = Case::seeded(program(0x9e37_0000 + n, 6));
            let run = agreed(&case, 8);
            compiled += run.compiled;
            steps += run.insns_retired;
        }
        // The floor exists to catch a compiled path that was silently
        // skipped — a backend that refused everything would otherwise
        // report agreement with itself. It is therefore a property of the
        // *backend*, not of this corpus.
        //
        // `jit::x86` lowers everything this frontend emits, so more than
        // one block per case is the right floor there. `jit::arm64` refuses
        // a documented set — the rotates with carry, the divides, the
        // exclusives and atomics, `call_helper`, `phi`, `i128` and floats —
        // and an x86 guest reaches several of them often, so the same
        // corpus compiled 61 blocks there on the first run that ever
        // executed that backend. (It refused `POPCOUNT` and
        // `MULU2`/`MULS2` then too, and *that* was the one that mattered:
        // x86's parity flag lifts to a population count on nearly every ALU
        // instruction, so 61 was the count of blocks that never wrote
        // flags. Both are lowered now.) Nothing diverged: the blocks it
        // *did* compile agreed with the interpreter, which is what this
        // test is for. Keeping the x86 floor and asserting liveness
        // elsewhere says both of those things.
        #[cfg(all(feature = "jit-x86", target_arch = "x86_64"))]
        assert!(
            compiled > 400,
            "only {compiled} blocks were compiled across 400 cases"
        );
        #[cfg(not(all(feature = "jit-x86", target_arch = "x86_64")))]
        assert!(
            compiled > 0,
            "the host backend compiled nothing at all across 400 cases; \
                 a backend that refuses every block cannot disagree with anyone"
        );
        assert!(steps > 400, "only {steps} guest instructions retired");
    }

    #[test]
    fn every_policy_pair_agrees_when_it_is_compiled() {
        // The flag policy and the store policy are both in the cache key
        // and both change the IR a guest instruction lifts to — elision
        // removes the dead flag arithmetic, and the store guard adds a
        // load, a compare and a branch *inside* the block. A backend has to
        // be right about all four combinations.
        let mut empty = alloc::vec::Vec::new();
        for flags in [lift::Flags::Eager, lift::Flags::Elide] {
            for smc in [lift::Smc::EndBlock, lift::Smc::Guard] {
                let mut case = Case::seeded(program(0x5150_0001, 8));
                case.flags = flags;
                case.smc = smc;
                let run = agreed(&case, 12);
                if run.compiled == 0 {
                    empty.push(alloc::format!("{flags:?}/{smc:?}"));
                }
            }
        }
        // `agreed` has already panicked on any divergence, so what is left
        // is coverage — and coverage is not this test's to assert on every
        // backend.
        //
        // On `jit::x86` all four pairs compile, and a pair that stopped
        // compiling would be news, so require them. Elsewhere the sample is
        // one seeded eight-instruction program, and whether any of its four
        // pairs lands inside a backend's refusal set (the divides, the
        // atomics, `call_helper`, floats) is a fact about eight
        // instructions and not about the backend. Demanding even one
        // compile here was a guess, and it was wrong — the aarch64 job said
        // so, back when `POPCOUNT` was still refused there and every block
        // that wrote a flag went with it.
        //
        // Liveness is `a_generated_corpus_agrees_when_it_is_compiled`'s to
        // assert, where 400 cases make "the backend compiled nothing at
        // all" mean something. Here the pairs that compiled nothing are
        // reported and nothing more.
        #[cfg(all(feature = "jit-x86", target_arch = "x86_64"))]
        assert!(empty.is_empty(), "compiled nothing: {empty:?}");
        #[cfg(not(all(feature = "jit-x86", target_arch = "x86_64")))]
        if empty.len() == 4 {
            std::eprintln!(
                "note: this backend compiled none of the four policy pairs \
                     for one 8-instruction program ({empty:?}); the corpus test \
                     is what gates liveness"
            );
        }
    }
}

/// Every form the generator can draw must be one the frontend actually
/// lifts — or one of the two it is deliberately asked to refuse.
///
/// A form that quietly left the subset would keep every sweep passing: the
/// case would report [`Verdict::Nothing`], the thresholds are counted over
/// whole programs rather than over forms, and the coverage the form was
/// added for would simply stop happening. That is the failure this test
/// exists for, and it is checked form by form rather than in aggregate.
#[test]
fn every_generated_form_is_one_the_frontend_lifts() {
    for (long, forms) in [(false, 98u32), (true, 97u32)] {
        let mut refused = Vec::new();
        for form in 0..forms {
            let mut lifted = false;
            'draws: for draw in 0..64u32 {
                let fields = draw.wrapping_mul(0x9e37_79b9).rotate_left(draw % 32) ^ (draw << 7);
                let bytes = if long {
                    synthesize64(form, fields)
                } else {
                    synthesize(form, fields)
                };
                // Both parts the sweeps run, because one of them decides
                // whether an encoding is in the subset at all: `CMOVcc`
                // raises `#UD` on a 386 and the frontend refuses it there
                // (`World::cmov`), so a form carrying one lifts on the
                // wider part and nowhere else.
                for wide in [false, true] {
                    let case = Case::seeded(bytes.clone());
                    let case = if long {
                        case.long()
                    } else if wide {
                        Case {
                            variant: Variant::X86_64,
                            ..case
                        }
                    } else {
                        case
                    };
                    if !matches!(compare(&case), Ok(Verdict::Nothing)) {
                        lifted = true;
                        break 'draws;
                    }
                }
            }
            if !lifted {
                refused.push(form);
            }
        }
        assert!(
            refused.is_empty(),
            "{} form(s) the generator draws lift nothing at all: {refused:?}",
            refused.len(),
        );
    }
}

#[test]
fn the_synthesizer_is_total() {
    // Every pair of numbers has to encode *something*, or a fuzzer's byte
    // stream turns into an empty program rather than a case.
    for form in 0..64u32 {
        for fields in [0u32, 0x1234_5678, u32::MAX, 0x8000_0001] {
            assert!(!synthesize(form, fields).is_empty(), "{form}/{fields:#x}");
            assert!(
                !synthesize64(form, fields).is_empty(),
                "64 {form}/{fields:#x}"
            );
        }
    }
}

/// The long-mode generator has to produce programs the frontend actually
/// lifts, or a sweep over it passes while measuring nothing.
#[test]
fn the_long_mode_generator_produces_programs_the_frontend_lifts() {
    let mut lifted = 0usize;
    for n in 0..200u64 {
        let case = Case::seeded(program64(0x6400_0000 + n, 6)).long();
        if let Ok(Verdict::Agreed { insns, .. } | Verdict::Trapped { insns }) = compare(&case) {
            lifted += insns;
        }
    }
    assert!(lifted > 400, "only {lifted} guest instructions were lifted");
}
