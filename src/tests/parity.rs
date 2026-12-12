//! What a user-mode host running x86-64 and i386 Linux programs needs of the
//! core beyond the instruction set it already had: group 15's prefixed
//! forms decoded as the instructions they are, `CLFLUSH` and its two
//! siblings, FSGSBASE, `RDTSCP`, `RDRAND`/`RDSEED`, and the later parts'
//! `DAA` and `DAS`.
//!
//! Reference results are the *Intel SDM*'s, and where it leaves a choice,
//! what an x86-64 part did when the same bytes ran natively (each such
//! measurement says so where it is used).

use super::long_mode::{cpuid64, faults64, la, run64_on};
use super::*;
use crate::core::props::Props;
use crate::cpu::x86::prot::{cr4, msr};

/// `#UD`, `#GP` and `#PF`.
const UD: u64 = 6;
const GP: u64 = 13;
const PF: u64 = 14;

/// `mov rax, imm64`.
fn mov_rax(value: u64) -> Vec<u8> {
    let mut code = alloc::vec![0x48, 0xb8];
    code.extend_from_slice(&value.to_le_bytes());
    code
}

/// `mov ecx, imm32 ; mov eax, lo ; mov edx, hi ; wrmsr`.
fn wrmsr(index: u32, value: u64) -> Vec<u8> {
    let mut code = alloc::vec![0xb9];
    code.extend_from_slice(&index.to_le_bytes());
    code.push(0xb8);
    code.extend_from_slice(&(value as u32).to_le_bytes());
    code.push(0xba);
    code.extend_from_slice(&((value >> 32) as u32).to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x30]);
    code
}

// ---- Group 15 under a mandatory prefix --------------------------------------

/// The decode of every group-15 form with each prefix, against what an
/// x86-64 part did with the same bytes.
///
/// Measured natively on the host this was written on (an AMD Zen 5, which has
/// `CLFLUSHOPT`, `CLWB` and FSGSBASE and none of `PTWRITE`, `TPAUSE`,
/// `UMONITOR` or `UMWAIT`): every prefixed memory form but `66 /6` and
/// `66 /7` raised `SIGILL` and wrote nothing, as did every prefixed fence
/// and every register form but `F3 /0`-`/3`. The SDM's `NP` on the
/// unprefixed members permits exactly that.
#[test]
fn group_15_decodes_each_prefix_as_its_own_instruction() {
    use crate::cpu::x86::isa::{Bits, Gen, decode_stream_as};
    let decode = |bytes: &[u8]| {
        let mut at = 0usize;
        decode_stream_as(Gen::I386, Bits::B64, &mut || {
            let b = bytes.get(at).copied();
            at += 1;
            b
        })
        .insn
        .op
    };
    // Memory forms, `[rax]`, extension in bits 5:3 of the ModRM byte.
    let unprefixed = [
        Op::FXSAVE,
        Op::FXRSTOR,
        Op::LDMXCSR,
        Op::STMXCSR,
        Op::XSAVE,
        Op::XRSTOR,
        Op::XSAVEOPT,
        Op::CLFLUSH,
    ];
    for (ext, want) in unprefixed.into_iter().enumerate() {
        let modrm = (ext as u8) << 3;
        assert_eq!(decode(&[0x0f, 0xae, modrm]), want, "NP /{ext}");
        let with66 = match ext {
            6 => Op::CLWB,
            7 => Op::CLFLUSHOPT,
            _ => Op::UD,
        };
        assert_eq!(decode(&[0x66, 0x0f, 0xae, modrm]), with66, "66 /{ext}");
        assert_eq!(decode(&[0xf3, 0x0f, 0xae, modrm]), Op::UD, "F3 /{ext}");
        assert_eq!(decode(&[0xf2, 0x0f, 0xae, modrm]), Op::UD, "F2 /{ext}");
        // `REX.W` is not a mandatory prefix: `xsaveopt64` is still itself.
        assert_eq!(decode(&[0x48, 0x0f, 0xae, modrm]), want, "REX.W /{ext}");
    }
    // Register forms.
    let fences = [(5, Op::LFENCE), (6, Op::MFENCE), (7, Op::SFENCE)];
    for ext in 0..8u8 {
        let modrm = 0xc0 | (ext << 3);
        let plain = fences
            .iter()
            .find(|(e, _)| *e == ext)
            .map_or(Op::UD, |(_, op)| *op);
        assert_eq!(decode(&[0x0f, 0xae, modrm]), plain, "NP reg /{ext}");
        assert_eq!(decode(&[0x66, 0x0f, 0xae, modrm]), Op::UD, "66 reg /{ext}");
        assert_eq!(decode(&[0xf2, 0x0f, 0xae, modrm]), Op::UD, "F2 reg /{ext}");
        let f3 = [Op::RDFSBASE, Op::RDGSBASE, Op::WRFSBASE, Op::WRGSBASE]
            .get(usize::from(ext))
            .copied()
            .unwrap_or(Op::UD);
        assert_eq!(decode(&[0xf3, 0x0f, 0xae, modrm]), f3, "F3 reg /{ext}");
        assert_eq!(
            decode(&[0xf3, 0x48, 0x0f, 0xae, modrm]),
            f3,
            "F3 REX.W reg /{ext}"
        );
    }
    // A `66` beside the `F3` is outranked by it: still `RDFSBASE`.
    assert_eq!(decode(&[0x66, 0xf3, 0x0f, 0xae, 0xc0]), Op::RDFSBASE);

    // Group 9's register forms, and group 7's `/7` register forms.
    assert_eq!(decode(&[0x0f, 0xc7, 0xf0]), Op::RDRAND);
    assert_eq!(decode(&[0x66, 0x0f, 0xc7, 0xf0]), Op::RDRAND);
    assert_eq!(decode(&[0x0f, 0xc7, 0xf8]), Op::RDSEED);
    assert_eq!(decode(&[0xf3, 0x0f, 0xc7, 0xf0]), Op::UD, "NFx");
    assert_eq!(decode(&[0xf2, 0x0f, 0xc7, 0xf8]), Op::UD, "NFx");
    assert_eq!(
        decode(&[0xf3, 0x0f, 0xc7, 0xf8]),
        Op::UD,
        "RDPID is not here"
    );
    assert_eq!(
        decode(&[0x0f, 0xc7, 0x08]),
        Op::CMPXCHG8B,
        "memory form intact"
    );
    assert_eq!(decode(&[0x0f, 0x01, 0xf8]), Op::SWAPGS);
    assert_eq!(decode(&[0x0f, 0x01, 0xf9]), Op::RDTSCP);
    assert_eq!(decode(&[0x0f, 0x01, 0xfa]), Op::UD);
    assert_eq!(
        decode(&[0x0f, 0x01, 0x38]),
        Op::INVLPG,
        "memory form intact"
    );
}

#[test]
fn the_disassembler_names_the_new_instructions() {
    use crate::cpu::x86::disasm::disassemble_as;
    let at64 = |bytes: &[u8]| {
        let d = disassemble_as(isa::Gen::I386, isa::Bits::B64, 0, 0x1000, bytes);
        alloc::format!("{d}")
    };
    assert!(at64(&[0x66, 0x0f, 0xae, 0x30]).starts_with("clwb"));
    assert!(at64(&[0x66, 0x0f, 0xae, 0x38]).starts_with("clflushopt"));
    assert!(at64(&[0x0f, 0xae, 0x38]).starts_with("clflush"));
    assert_eq!(at64(&[0xf3, 0x48, 0x0f, 0xae, 0xc3]), "rdfsbase rbx");
    assert_eq!(at64(&[0xf3, 0x0f, 0xae, 0xd0]), "wrfsbase eax");
    assert_eq!(at64(&[0x48, 0x0f, 0xc7, 0xf0]), "rdrand rax");
    assert_eq!(at64(&[0x66, 0x0f, 0xc7, 0xf8]), "rdseed ax");
    assert_eq!(at64(&[0x0f, 0x01, 0xf9]), "rdtscp");
}

/// `66 0F AE /6` is `CLWB`: on a part without it a `#UD`, on one with it a
/// no-operation — and on neither the 512-byte-and-more `XSAVEOPT` store the
/// decoder used to make of it.
#[test]
fn clwb_is_not_xsaveopt() {
    let fill = |pc: &Pc| {
        for i in 0..1024 {
            pc.write(la::MARK + i, &[0x5a]);
        }
    };
    let untouched = |pc: &Pc| (0..1024).all(|i| pc.ram.read_u8(la::MARK + i).unwrap() == 0x5a);
    let mut code = mov_rax(la::MARK);
    code.extend_from_slice(&[0x66, 0x0f, 0xae, 0x30, 0xf4]);

    // Without `CLWB`, the v3 preset (which has XSAVE): `#UD`, nothing written.
    let v3 = Features::X86_64_V3;
    assert!(!v3.clwb);
    let pc = Pc::with_features(Variant::X86_64, v3);
    fill(&pc);
    pc.idt64(UD, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    let pc = run64_on(pc, cr4::OSFXSR | cr4::OSXSAVE, &code);
    assert_eq!(pc.regs().rip, la::HANDLER + 1, "#UD");
    assert!(untouched(&pc), "nothing was stored");

    // With it: executes, stores nothing.
    let with = Features {
        clflushopt: true,
        clwb: true,
        ..v3
    };
    let pc = Pc::with_features(Variant::X86_64, with);
    fill(&pc);
    let pc = run64_on(pc, cr4::OSFXSR | cr4::OSXSAVE, &code);
    assert_eq!(
        pc.regs().rip,
        la::CODE64 + code.len() as u64,
        "ran to the hlt"
    );
    assert!(untouched(&pc), "a write-back of a line writes nothing");

    // `CLFLUSHOPT` likewise.
    let mut code = mov_rax(la::MARK);
    code.extend_from_slice(&[0x66, 0x0f, 0xae, 0x38, 0xf4]);
    faults64(v3, UD, &code[..code.len() - 1]);
    let pc = run64_on(Pc::with_features(Variant::X86_64, with), 0, &code);
    assert_eq!(pc.regs().rip, la::CODE64 + code.len() as u64);
}

// ---- CLFLUSH ----------------------------------------------------------------

#[test]
fn clflush_is_reported_with_its_line_size_and_checks_its_operand() {
    let base = Features::X86_64;
    assert!(base.clflush, "every x86-64 part has it");
    let (_, ebx, _, edx) = cpuid64(base, 1, 0);
    assert_ne!(edx & (1 << 19), 0, "CPUID.01H:EDX.CLFSH");
    assert_eq!((ebx >> 8) & 0xff, 8, "eight quadwords: a 64-byte line");
    let none = Features {
        clflush: false,
        ..base
    };
    let (_, ebx, _, edx) = cpuid64(none, 1, 0);
    assert_eq!((edx & (1 << 19), ebx & 0xff00), (0, 0));

    // On a mapped line: nothing happens.
    let mut code = mov_rax(la::MARK);
    code.extend_from_slice(&[0x0f, 0xae, 0x38, 0xf4]);
    let pc = run64_on(Pc::with_features(Variant::X86_64, base), 0, &code);
    assert_eq!(pc.regs().rip, la::CODE64 + code.len() as u64);
    // Without the feature: `#UD`.
    faults64(none, UD, &code[..code.len() - 1]);
    // The fault check is a byte load's: an unmapped page is `#PF`, a
    // non-canonical address `#GP`. The test map covers the first 4 MiB.
    let mut code = mov_rax(0x80_0000);
    code.extend_from_slice(&[0x0f, 0xae, 0x38]);
    faults64(base, PF, &code);
    let mut code = mov_rax(0x8000_0000_0000);
    code.extend_from_slice(&[0x0f, 0xae, 0x38]);
    faults64(base, GP, &code);
}

// ---- FSGSBASE ---------------------------------------------------------------

#[test]
fn fsgsbase_moves_the_segment_bases_once_cr4_allows_it() {
    let v3 = Features::X86_64_V3;
    assert!(v3.fsgsbase);
    assert_eq!(cpuid64(v3, 7, 0).1 & 1, 1, "CPUID.07H:EBX.FSGSBASE");
    // mov rax, imm ; wrfsbase rax ; rdfsbase rbx ; wrgsbase rax ;
    // rdgsbase rcx ; mov eax, 0xdeadbeef ; wrfsbase eax ; rdfsbase rdx ; hlt
    let mut code = mov_rax(0x1234_5678_9abc);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xd0]);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xc3]);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xd8]);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xc9]);
    code.extend_from_slice(&[0xb8, 0xef, 0xbe, 0xad, 0xde]);
    code.extend_from_slice(&[0xf3, 0x0f, 0xae, 0xd0]);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xc2]);
    code.push(0xf4);
    let pc = run64_on(Pc::with_features(Variant::X86_64, v3), cr4::FSGSBASE, &code);
    let r = pc.regs();
    assert_eq!(r.rbx, 0x1234_5678_9abc, "RDFSBASE read what WRFSBASE wrote");
    assert_eq!(r.rcx, 0x1234_5678_9abc, "and the GS pair likewise");
    assert_eq!(r.rdx, 0xdead_beef, "a 32-bit write zero-extends");
    let sys = pc.cpu.sys();
    assert_eq!(sys.fs_base, 0xdead_beef);
    assert_eq!(
        sys.seg(isa::seg::FS).base,
        0xdead_beef,
        "the hidden base too"
    );
    assert_eq!(sys.gs_base, 0x1234_5678_9abc);
    assert_eq!(sys.seg(isa::seg::GS).base, 0x1234_5678_9abc);

    // `CR4.FSGSBASE` clear: `#UD`.
    let rd = [0xf3, 0x48, 0x0f, 0xae, 0xc3];
    faults64(v3, UD, &rd);
    // A part without the feature cannot set the bit at all.
    let pc = Pc::with_features(Variant::X86_64, Features::X86_64);
    pc.idt64(GP, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    // mov rax, cr4 ; bts rax, 16 ; mov cr4, rax ; hlt
    let code = [
        0x0f, 0x20, 0xe0, 0x48, 0x0f, 0xba, 0xe8, 0x10, 0x0f, 0x22, 0xe0, 0xf4,
    ];
    let pc = run64_on(pc, 0, &code);
    assert_eq!(pc.regs().rip, la::HANDLER + 1, "a reserved CR4 bit is #GP");

    // A non-canonical base is `#GP`.
    let pc = Pc::with_features(Variant::X86_64, v3);
    pc.idt64(GP, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    let mut code = mov_rax(0x8000_0000_0000);
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xae, 0xd0, 0xf4]);
    let pc = run64_on(pc, cr4::FSGSBASE, &code);
    assert_eq!(pc.regs().rip, la::HANDLER + 1);
    assert_eq!(pc.cpu.sys().fs_base, 0, "and the base is unchanged");
}

// ---- RDTSCP -----------------------------------------------------------------

#[test]
fn rdtscp_returns_the_counter_and_tsc_aux() {
    let v3 = Features::X86_64_V3;
    assert!(v3.rdtscp);
    assert_ne!(
        cpuid64(v3, 0x8000_0001, 0).3 & (1 << 27),
        0,
        "CPUID.80000001H:EDX.RDTSCP"
    );
    // wrmsr IA32_TSC_AUX ; rdtsc ; mov r8, rax ; rdtscp ; hlt
    let mut code = wrmsr(msr::TSC_AUX, 0x0000_0000_0000_0042);
    code.extend_from_slice(&[0x0f, 0x31, 0x49, 0x89, 0xc0]);
    code.extend_from_slice(&[0xb9, 0xff, 0xff, 0xff, 0xff]); // mov ecx, -1
    code.extend_from_slice(&[0x0f, 0x01, 0xf9, 0xf4]);
    let pc = run64_on(Pc::with_features(Variant::X86_64, v3), 0, &code);
    let r = pc.regs();
    assert_eq!(r.rcx, 0x42, "ECX is IA32_TSC_AUX, zero-extended");
    assert!(r.rax > r.r[0], "the counter moved on between the two reads");
    assert_eq!(pc.cpu.sys().tsc_aux, 0x42);

    // The upper half of `IA32_TSC_AUX` is reserved.
    let pc = Pc::with_features(Variant::X86_64, v3);
    pc.idt64(GP, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    let mut code = wrmsr(msr::TSC_AUX, 1 << 32);
    code.push(0xf4);
    let pc = run64_on(pc, 0, &code);
    assert_eq!(pc.regs().rip, la::HANDLER + 1);

    // Without the feature: `#UD`, and the register does not exist.
    faults64(Features::X86_64, UD, &[0x0f, 0x01, 0xf9]);
    let mut code = alloc::vec![0xb9];
    code.extend_from_slice(&msr::TSC_AUX.to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x32]);
    faults64(Features::X86_64, GP, &code);
}

// ---- RDRAND and RDSEED ------------------------------------------------------

/// `rdrand rax ; mov rbx, rax ; rdrand eax ; mov rcx, rax ; rdseed rdx ;
/// pushfq ; pop rsi ; hlt`, with `RAX` preset to all ones.
fn draw_code() -> Vec<u8> {
    let mut code = mov_rax(u64::MAX);
    code.extend_from_slice(&[0x48, 0x0f, 0xc7, 0xf0, 0x48, 0x89, 0xc3]);
    code.extend_from_slice(&[0x0f, 0xc7, 0xf0, 0x48, 0x89, 0xc1]);
    code.extend_from_slice(&[0x48, 0x0f, 0xc7, 0xfa]);
    code.extend_from_slice(&[0x9c, 0x5e, 0xf4]);
    code
}

fn draw(features: Features, seed: Option<u64>) -> Regs {
    let pc = Pc::with_features(Variant::X86_64, features);
    if let Some(seed) = seed {
        pc.cpu.set_random_seed(seed);
    }
    run64_on(pc, 0, &draw_code()).regs()
}

#[test]
fn rdrand_and_rdseed_draw_a_seeded_deterministic_stream() {
    let both = Features {
        rdseed: true,
        ..Features::X86_64_V3
    };
    let v3 = Features::X86_64_V3;
    assert!(v3.rdrand && !v3.rdseed, "v3 has RDRAND and not RDSEED");
    assert_ne!(cpuid64(both, 1, 0).2 & (1 << 30), 0, "CPUID.01H:ECX.RDRAND");
    assert_ne!(cpuid64(both, 7, 0).1 & (1 << 18), 0, "CPUID.07H:EBX.RDSEED");

    let a = draw(both, Some(7));
    // `core::rand::Stream` from the same seed is the reference.
    let mut stream = crate::core::rand::Stream::new(7);
    let first = stream.next_u64();
    let second = stream.next_u64();
    let third = stream.next_u64();
    assert_eq!(a.rbx, first, "a 64-bit draw is one step of the stream");
    assert_eq!(a.rcx, u64::from(second as u32), "a 32-bit one its low half");
    assert_eq!(a.rdx, third);
    let fl = a.rsi as u32;
    assert_ne!(fl & flags::CF, 0, "CF: the number is valid");
    assert_eq!(
        fl & (flags::OF | flags::SF | flags::ZF | flags::AF | flags::PF),
        0,
        "and the other five are cleared"
    );
    assert_eq!(draw(both, Some(7)), a, "the same seed, the same numbers");
    assert_ne!(
        draw(both, Some(8)).rbx,
        a.rbx,
        "another seed, another stream"
    );

    // A 16-bit draw writes only `AX`.
    let mut code = mov_rax(0x1111_2222_3333_4444);
    code.extend_from_slice(&[0x66, 0x0f, 0xc7, 0xf0, 0xf4]);
    let pc = Pc::with_features(Variant::X86_64, both);
    pc.cpu.set_random_seed(7);
    let r = run64_on(pc, 0, &code).regs();
    assert_eq!(r.rax, 0x1111_2222_3333_0000 | (first & 0xffff));

    // Without the features: `#UD`.
    faults64(Features::X86_64, UD, &[0x48, 0x0f, 0xc7, 0xf0]);
    faults64(Features::X86_64_V3, UD, &[0x48, 0x0f, 0xc7, 0xf8]);
    // An `F3` is not allowed in front of either.
    faults64(both, UD, &[0xf3, 0x0f, 0xc7, 0xf0]);
}

/// A machine description's `seed` is mixed with the instance path, so two
/// cores from one description draw different streams, and a reset starts the
/// stream over.
#[test]
fn the_seed_property_and_a_reset_decide_the_stream() {
    let props = Props::new()
        .with("variant", "x86-64")
        .with("level", "v3")
        .with("seed", 5u64);
    let cpu = X86::from_props(&props).expect("a v3 part with a seed");
    assert_eq!(cpu.config().features, Features::X86_64_V3);
    assert_eq!(cpu.seed, 5);
    let stream_of = |cpu: &X86| cpu.session.lock().state.rng;
    // Before realize the seed is the property's.
    assert_eq!(stream_of(&cpu).seed(), 0, "seeded at realize, not before");
    let seed = crate::core::rand::derive_seed(5, "/cpu0");
    cpu.session.lock().state.seed_random(seed, 0);
    let mut s = cpu.session.lock();
    let one = s.state.random();
    drop(s);
    cpu.reset(ResetKind::Cold);
    let mut s = cpu.session.lock();
    assert_eq!(s.state.rng.seed(), seed, "a reset keeps the seed");
    assert_eq!(s.state.rng_draws, 0, "and starts the stream over");
    assert_eq!(s.state.random(), one);
    assert_ne!(
        crate::core::rand::derive_seed(5, "/cpu1"),
        seed,
        "a second core's path gives a second stream"
    );
}

// ---- DAA and DAS ------------------------------------------------------------

/// The *Intel SDM*'s `DAA` and `DAS` ("Operation", volume 2), written out as
/// the manual has them: `(AL, CF, AF)` after.
fn sdm_bcd(subtract: bool, al: u8, cf: bool, af: bool) -> (u8, bool, bool) {
    let (old_al, old_cf) = (al, cf);
    let mut al = al;
    let mut cf = false;
    let low = (al & 0x0f) > 9 || af;
    if low {
        let (v, carry) = if subtract {
            al.overflowing_sub(6)
        } else {
            al.overflowing_add(6)
        };
        al = v;
        cf = old_cf || carry;
    }
    if old_al > 0x99 || old_cf {
        al = if subtract {
            al.wrapping_sub(0x60)
        } else {
            al.wrapping_add(0x60)
        };
        cf = true;
    } else if !subtract {
        // `DAA`'s second branch has an `ELSE CF ← 0`; `DAS`'s does not.
        cf = false;
    }
    (al, cf, low)
}

/// Execute `daa` or `das` once on `pc`, which is in 32-bit protected mode.
fn bcd_on(pc: &Pc, subtract: bool, al: u8, cf: bool, af: bool) -> (u8, u32) {
    pc.write(at::CODE0, &[if subtract { 0x2f } else { 0x27 }]);
    let mut r = pc.regs();
    r.rax = u64::from(al);
    r.rip = at::CODE0;
    r.eflags = flags::ALWAYS_SET | if cf { flags::CF } else { 0 } | if af { flags::AF } else { 0 };
    pc.cpu.set_regs(r);
    pc.cpu.step();
    let r = pc.regs();
    (r.rax as u8, r.eflags)
}

/// An x86-64 part — in a 32-bit code segment, where the two instructions
/// exist — follows the SDM over all 2048 inputs, `SF`, `ZF` and `PF` being
/// the result's. The 8088 keeps the corpus's rule.
#[test]
fn daa_and_das_follow_the_sdm_on_the_later_parts() {
    let pc = Pc::new(Variant::X86_64);
    pc.start_protected();
    for subtract in [false, true] {
        for cf in [false, true] {
            for af in [false, true] {
                for al in 0..=255u8 {
                    let (want, want_cf, want_af) = sdm_bcd(subtract, al, cf, af);
                    let (got, fl) = bcd_on(&pc, subtract, al, cf, af);
                    let what = alloc::format!(
                        "{} AL={al:#04x} CF={cf} AF={af}",
                        if subtract { "das" } else { "daa" }
                    );
                    assert_eq!(got, want, "{what}");
                    assert_eq!(fl & flags::CF != 0, want_cf, "{what}: CF");
                    assert_eq!(fl & flags::AF != 0, want_af, "{what}: AF");
                    assert_eq!(fl & flags::ZF != 0, want == 0, "{what}: ZF");
                    assert_eq!(fl & flags::SF != 0, want & 0x80 != 0, "{what}: SF");
                    assert_eq!(
                        fl & flags::PF != 0,
                        want.count_ones() % 2 == 0,
                        "{what}: PF"
                    );
                }
            }
        }
    }
    // Vectors measured natively, in a 32-bit process on an x86-64 part (AMD
    // Zen 5), where the two rules disagree: `(das?, AL, CF, AF) -> (AL, CF)`.
    for (subtract, al, cf, af, want, want_cf) in [
        (false, 0x9a, false, true, 0x00, true),
        (false, 0x9f, false, true, 0x05, true),
        (false, 0xfa, false, true, 0x60, true),
        (true, 0x00, false, true, 0xfa, true),
        (true, 0x05, false, true, 0xff, true),
        (true, 0x9a, false, true, 0x34, true),
    ] {
        let (got, fl) = bcd_on(&pc, subtract, al, cf, af);
        assert_eq!((got, fl & flags::CF != 0), (want, want_cf), "{al:#04x}");
    }

    // The 8088 keeps its own threshold: `daa` on `0x9a` with `AF` set
    // corrects the low digit alone.
    let pc = Pc::new(Variant::I8088);
    pc.start_real(0, 0x100);
    pc.write(0x100, &[0x27]);
    let mut r = pc.regs();
    r.rax = 0x9a;
    r.eflags |= flags::AF;
    pc.cpu.set_regs(r);
    pc.cpu.step();
    assert_eq!(pc.regs().rax as u8, 0xa0);
    assert_eq!(pc.regs().eflags & flags::CF, 0);
}

// ---- The snapshot ------------------------------------------------------------

/// `IA32_TSC_AUX` and the `RDRAND` stream's position come back from a
/// snapshot, and a second save is byte-identical.
#[test]
fn the_new_state_round_trips_through_a_snapshot() {
    use crate::core::state::StateReader;
    let features = Features {
        rdseed: true,
        ..Features::X86_64_V3
    };
    // wrmsr IA32_TSC_AUX ; rdrand rax ; rdrand rax ; hlt
    let mut code = wrmsr(msr::TSC_AUX, 0x77);
    code.extend_from_slice(&[0x48, 0x0f, 0xc7, 0xf0, 0x48, 0x0f, 0xc7, 0xf0, 0xf4]);
    let pc = Pc::with_features(Variant::X86_64, features);
    pc.cpu.set_random_seed(99);
    let pc = run64_on(pc, 0, &code);
    let save = |pc: &Pc| {
        let mut shape = MachineShape::new();
        shape.add_device("/cpu0", "cpu.x86").unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer
                .chunk("/cpu0", "cpu.x86", crate::cpu::x86::CLASS.version)
                .unwrap();
            pc.cpu.save(&mut chunk).unwrap();
        }
        writer.to_vec().unwrap()
    };
    let bytes = save(&pc);
    let next = pc.cpu.session.lock().state.random();

    pc.cpu.reset(ResetKind::Cold);
    assert_eq!(pc.cpu.sys().tsc_aux, 0, "a reset cleared it");
    let reader = StateReader::new(&bytes).unwrap();
    let (_, _, data) = reader.load_raw("/cpu0").unwrap();
    let mut chunk = ChunkReader::new(data);
    pc.cpu.load(&mut chunk).unwrap();
    chunk.end().unwrap();

    assert_eq!(pc.cpu.sys().tsc_aux, 0x77);
    assert_eq!(pc.cpu.session.lock().state.rng_draws, 2);
    assert_eq!(save(&pc), bytes, "an identical second save");
    assert_eq!(
        pc.cpu.session.lock().state.random(),
        next,
        "the stream resumes where it was, not where it started"
    );
}
