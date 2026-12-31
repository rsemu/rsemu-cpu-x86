//! What a user-mode host running x86-64 and i386 Linux programs needs of the
//! core beyond the instruction set it already had: group 15's prefixed
//! forms decoded as the instructions they are, `CLFLUSH` and its two
//! siblings, FSGSBASE, `RDTSCP`, `RDRAND`/`RDSEED`, the later parts' `DAA`
//! and `DAS`, the debug registers firing, and the host-side seams — the
//! `SYSCALL` exit's register writes, `#DB` as an exit, `cpuid` and the XSAVE
//! area.
//!
//! Reference results are the *Intel SDM*'s, and where it leaves a choice,
//! what an x86-64 part did when the same bytes ran natively (each such
//! measurement says so where it is used).

use super::long_mode::{cpuid64, enter_long_mode_code, faults64, la, run64_on};
use super::*;
use crate::prot::{cr4, dr6, msr, xcr0};
use crate::{Engine, FaultDetail};
use rsemu_core::exec::{Access as ExitAccess, Exit, ExitMask, ExitReason, ExitingCore};
use rsemu_core::props::Props;
use rsemu_core::sched::Budget;

/// `#UD`, `#GP`, `#PF` and `#DB`.
const UD: u64 = 6;
const GP: u64 = 13;
const PF: u64 = 14;
const DB: u8 = 1;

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

/// Every engine this build has, as `host_exits` runs them: the interpreter is
/// the oracle, and the translating engines must defer to it while a debug
/// breakpoint is armed.
fn engines() -> Vec<Engine> {
    #[allow(unused_mut)]
    let mut all = alloc::vec![Engine::Interp];
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    all.extend([Engine::Jit, Engine::JitHost]);
    all
}

/// A core with `features` on `engine`, brought into 64-bit mode at
/// privilege 0 by its own code, then running `code` at `la::CODE64`.
fn long64(features: Features, engine: Engine, code: &[u8]) -> Pc {
    let pc = Pc::with_features(Variant::X86_64, features);
    let cpu = X86::new(
        Config::default()
            .with_variant(Variant::X86_64)
            .with_features(features),
    )
    .with_engine(engine);
    cpu.attach_space(pc.cpu.space().expect("a memory space"));
    cpu.attach_io_space(pc.cpu.io_space().expect("an I/O space"));
    let pc = Pc {
        cpu: Arc::new(cpu),
        ..pc
    };
    pc.start_protected();
    let mut sys = pc.cpu.sys();
    sys.cr4 |= cr4::OSFXSR | cr4::OSXMMEXCPT;
    pc.cpu.set_sys(sys);
    pc.prepare_long();
    pc.write(at::CODE0, &enter_long_mode_code(la::CODE64));
    pc.write(la::CODE64, code);
    pc
}

fn exit(pc: &Pc, budget: u64) -> Option<Exit> {
    pc.cpu.run_to_exit(Budget::of(budget)).exit
}

/// Run until the core reaches 64-bit mode, so a host can arm something that
/// must not fire during the bring-up.
fn reach_64(pc: &Pc) {
    for _ in 0..200 {
        if pc.cpu.sys().sixty_four() {
            return;
        }
        pc.cpu.step();
    }
    panic!("never reached 64-bit mode");
}

/// A successful instruction and a fault in one interpreter borrow. The
/// restart image must include the first instruction's effects and none of
/// the second's, on both a cold decode and a memo hit.
#[test]
fn integer_faults_restore_only_the_faulting_instruction() {
    let bad = 1u64 << 63;
    for (code, address, vector) in [
        (&[0x48, 0x8b, 0x08][..], 0x80_0000, PF), // mov rcx, [rax]
        (&[0x48, 0x89, 0x08], 0x80_0000, PF),     // mov [rax], rcx
        (&[0x48, 0x03, 0x08], bad, GP),           // add rcx, [rax]
        (&[0x48, 0x01, 0x08], 0x20_0000, PF),     // add [rax], rcx
        (&[0xff, 0xd0], bad, GP),                 // call rax
        (&[0xc3], 0, GP),                         // ret
        (&[0xff, 0xe0], bad, GP),                 // jmp rax
    ] {
        let mut block = alloc::vec![0x41, 0xbb, 0x78, 0x56, 0x34, 0x12]; // mov r11d, imm
        let ip = la::CODE64 + block.len() as u64;
        block.extend_from_slice(code);
        let pc = long64(Features::X86_64, Engine::Interp, &block);
        reach_64(&pc);
        // Make the second large page read-only, so ADD updates its
        // flags before the store faults. Keep the stack writable.
        pc.write64(la::PD + 8, pc.read64(la::PD + 8) & !2);
        let mut sys = pc.cpu.sys();
        sys.cr0 |= cr0::WP;
        pc.cpu.set_sys(sys);
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        let mut regs = pc.regs();
        regs.rax = address;
        regs.rcx = 1;
        regs.rsp = la::MARK;
        regs.eflags |= flags::CF | flags::ZF;
        pc.write64(regs.rsp, bad);
        let mut expected = regs;
        expected.r[3] = 0x1234_5678;
        expected.rip = ip;
        for _ in 0..2 {
            pc.cpu.set_regs(regs);
            let fault = exit(&pc, 1000).expect("fault exit");
            assert_eq!(fault.reason, ExitReason::FAULT, "{code:x?}");
            assert_eq!(
                FaultDetail::from_detail(fault.detail).vector,
                vector as u8,
                "{code:x?}"
            );
            assert_eq!((fault.pc, fault.len), (ip, code.len() as u8));
            assert_eq!(pc.regs(), expected, "{code:x?}");
        }
    }
}

#[test]
fn invalid_lock_and_simd_prefixes_fault_before_any_effect_at_cpl3() {
    let pc = long64(Features::X86_64_V3, Engine::Interp, &[]);
    reach_64(&pc);
    let mut sys = pc.cpu.sys();
    let cs = sys.seg_mut(isa::seg::CS);
    cs.ar |= ar::DPL;
    cs.selector |= 3;
    let mut regs = pc.regs();
    regs.cs = cs.selector;
    regs.rax = la::MARK;
    regs.rcx = 1;
    regs.r[1] = 2;
    pc.cpu.set_sys(sys);
    pc.cpu.set_exit_mask(ExitMask::USER);
    let sse = pc.cpu.sse();
    let space = pc.cpu.space().unwrap();
    let taken = space.bus_lock().taken();
    for code in [
        &[0x66, 0xf0, 0x44, 0x11, 0xc9][..], // lock adc cx, r9w
        &[0xf0, 0x13, 0x08],                 // lock adc ecx, [rax]
        &[0xf0, 0x89, 0x08],                 // lock mov [rax], ecx
        &[0xf0, 0x90],                       // lock nop
        &[0xf2, 0x0f, 0x14, 0xce],
        &[0xf2, 0x0f, 0x15, 0xd7],
        &[0xf3, 0x0f, 0xc6, 0xed, 0xa1],
    ] {
        pc.write(la::CODE64, code);
        pc.cpu.set_regs(regs);
        let (_, fault) = pc.cpu.step_to_exit();
        let fault = fault.unwrap_or_else(|| panic!("{code:02x?} did not fault"));
        assert_eq!(fault.reason, ExitReason::FAULT);
        assert_eq!(FaultDetail::from_detail(fault.detail).vector, UD as u8);
        assert_eq!(fault.pc, la::CODE64);
        assert_eq!(pc.regs(), regs);
        assert_eq!(pc.cpu.sse(), sse);
        assert_eq!(space.bus_lock().taken(), taken);
        assert_eq!(pc.read32(la::MARK), 0);
    }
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
    use crate::isa::{Bits, Gen, decode_stream_as};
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
    assert_eq!(decode(&[0xf3, 0x0f, 0xc7, 0xf8]), Op::RDPID, "F3 /7");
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
    use crate::disasm::disassemble_as;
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
    let mut stream = rsemu_core::rand::Stream::new(7);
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
    let seed = rsemu_core::rand::derive_seed(5, "/cpu0");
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
        rsemu_core::rand::derive_seed(5, "/cpu1"),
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

// ---- SYSCALL's register writes on the host exit -----------------------------

#[test]
fn a_syscall_exit_can_keep_rcx_and_r11() {
    for engine in engines() {
        // mov eax, 60 ; syscall ; hlt
        let pc = long64(
            Features::X86_64,
            engine,
            &[0xb8, 60, 0, 0, 0, 0x0f, 0x05, 0xf4],
        );
        pc.cpu
            .set_exit_mask(ExitMask::NONE.with(ExitReason::SYSCALL));
        assert!(!pc.cpu.syscall_exit_writes(), "off by default");
        pc.cpu.set_syscall_exit_writes(true);
        let e = exit(&pc, 100_000).expect("an exit");
        assert_eq!(e.reason, ExitReason::SYSCALL, "{engine:?}");
        let r = pc.cpu.regs();
        assert_eq!(r.rip, la::CODE64 + 7, "past the instruction");
        assert_eq!(r.rcx, la::CODE64 + 7, "RCX: the return address");
        assert_eq!(r.r[3], u64::from(r.eflags), "R11: the flags");
        assert_eq!((r.cs, r.ss), (0x18, 0x10), "and nothing else of it");
    }
}

// ---- #DB: single step and the debug registers --------------------------------

/// `TF` set by `POPFQ`: the first trap is after the instruction that
/// follows, and with `FAULT` in the mask it is an exit past that
/// instruction, `DR6.BS` set.
#[test]
fn a_single_step_trap_is_an_exit_when_the_host_takes_faults() {
    for engine in engines() {
        // pushfq ; or qword [rsp], 0x100 ; popfq ; nop ; nop ; hlt
        let code = [
            0x9c, 0x48, 0x81, 0x0c, 0x24, 0x00, 0x01, 0x00, 0x00, 0x9d, 0x90, 0x90, 0xf4,
        ];
        let pc = long64(Features::X86_64, engine, &code);
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        let e = exit(&pc, 100_000).expect("an exit");
        assert_eq!(e.reason, ExitReason::FAULT, "{engine:?}");
        assert_eq!(FaultDetail::from_detail(e.detail).vector, DB);
        assert_eq!(FaultDetail::from_detail(e.detail).error, None);
        assert_eq!((e.pc, e.len), (la::CODE64 + 10, 1), "the first nop trapped");
        assert_eq!(pc.cpu.regs().rip, la::CODE64 + 11, "a trap: past it");
        assert_ne!(pc.cpu.sys().dr[6] & u64::from(dr6::BS), 0, "DR6.BS");
        // And the next instruction traps again.
        let e = exit(&pc, 1_000).expect("an exit");
        assert_eq!(e.pc, la::CODE64 + 11);
    }
}

/// `DR0` on an instruction: a fault before it, through the guest's table
/// with `DR6.B0` and the instruction's address pushed — and the handler's
/// `IRETQ` with `RF` set in the frame runs the instruction rather than
/// faulting again.
#[test]
fn an_execution_breakpoint_faults_before_the_instruction() {
    // nop ; mov eax, 1 ; hlt
    let code = [0x90, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xf4];
    let pc = long64(Features::X86_64, Engine::Interp, &code);
    // The handler sets `RF` in the frame and returns:
    // or dword [rsp+16], 0x10000 ; iretq
    pc.idt64(u64::from(DB), 0x18, la::HANDLER);
    pc.write(
        la::HANDLER,
        &[0x81, 0x4c, 0x24, 0x10, 0x00, 0x00, 0x01, 0x00, 0x48, 0xcf],
    );
    reach_64(&pc);
    let mut sys = pc.cpu.sys();
    sys.dr[0] = la::CODE64 + 1;
    sys.dr[7] = 1; // L0, execute, one byte
    pc.cpu.set_sys(sys);
    let before = pc.cpu.regs().rsp;
    pc.cpu.step(); // the nop
    pc.cpu.step(); // the breakpoint: into the handler
    let r = pc.regs();
    assert_eq!(r.rip, la::HANDLER, "#DB taken");
    assert_ne!(r.rax, 1, "nothing ran");
    assert_eq!(
        pc.read64(r.rsp),
        la::CODE64 + 1,
        "a fault: RIP is the instruction"
    );
    assert_eq!(pc.cpu.sys().dr[6] & 0xf, 1, "DR6.B0");
    assert_eq!(
        pc.read64(r.rsp + 16) & u64::from(flags::RF),
        0,
        "RF 0 pushed"
    );
    pc.run(10);
    let r = pc.regs();
    assert_eq!(r.rax, 1, "the IRETQ with RF ran the instruction once");
    assert!(pc.cpu.is_halted());
    assert_eq!(r.rsp, before, "and the frame is gone");
    assert_eq!(
        r.eflags & flags::RF,
        0,
        "RF cleared once the check was made"
    );
}

/// The same breakpoint with the host taking faults: an exit at the
/// instruction with an `Execute` access, again until the host sets `RF`.
#[test]
fn an_execution_breakpoint_is_a_fault_exit() {
    for engine in engines() {
        // nop ; mov eax, 1 ; hlt
        let code = [0x90, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xf4];
        let pc = long64(Features::X86_64, engine, &code);
        reach_64(&pc);
        pc.cpu.set_exit_mask(ExitMask::USER);
        let mut sys = pc.cpu.sys();
        sys.dr[1] = la::CODE64 + 1;
        sys.dr[7] = 1 << 3; // G1, execute
        pc.cpu.set_sys(sys);
        let e = exit(&pc, 10_000).expect("an exit");
        assert_eq!(e.reason, ExitReason::FAULT, "{engine:?}");
        assert_eq!(FaultDetail::from_detail(e.detail).vector, DB);
        assert_eq!((e.pc, e.len), (la::CODE64 + 1, 0));
        assert_eq!((e.address, e.access), (la::CODE64 + 1, ExitAccess::Execute));
        assert_eq!(pc.cpu.regs().rip, la::CODE64 + 1);
        assert_eq!(pc.cpu.sys().dr[6] & 0xf, 0b10, "DR6.B1");
        // Resumed as it stands, it stops again.
        let again = exit(&pc, 10_000).expect("an exit");
        assert_eq!(again.pc, e.pc);
        // With `RF`, the instruction runs.
        let mut r = pc.cpu.regs();
        r.eflags |= flags::RF;
        pc.cpu.set_regs(r);
        pc.cpu.set_exit_mask(ExitMask::USER.with(ExitReason::HALT));
        let e = exit(&pc, 10_000).expect("the hlt");
        assert_eq!(e.reason, ExitReason::HALT);
        assert_eq!(pc.cpu.regs().rax, 1);
        assert_eq!(pc.cpu.regs().eflags & flags::RF, 0);
    }
}

/// `DR2` armed on writes to a doubleword: a store into it traps *after* the
/// instruction, a load from it does not, and with `R/W = 11` the load does
/// too. Each as an exit, past the instruction, `DR6.B2` set.
#[test]
fn a_data_breakpoint_traps_after_the_access() {
    // mov dword [MARK+2], 0x1234 (an overlapping store) ; nop ;
    // mov eax, [MARK] ; nop ; hlt
    let mut code = alloc::vec![0xc7, 0x04, 0x25];
    code.extend_from_slice(&((la::MARK + 2) as u32).to_le_bytes());
    code.extend_from_slice(&0x1234u32.to_le_bytes());
    let store_len = code.len() as u64;
    code.push(0x90);
    code.extend_from_slice(&[0x8b, 0x04, 0x25]);
    code.extend_from_slice(&(la::MARK as u32).to_le_bytes());
    code.extend_from_slice(&[0x90, 0xf4]);
    let load_at = la::CODE64 + store_len + 1;
    for engine in engines() {
        for (rw, load_traps) in [(0b01u64, false), (0b11, true)] {
            let pc = long64(Features::X86_64, engine, &code);
            reach_64(&pc);
            pc.cpu.set_exit_mask(ExitMask::USER.with(ExitReason::HALT));
            let mut sys = pc.cpu.sys();
            sys.dr[2] = la::MARK;
            // G2, R/W2, LEN2 = 11 (four bytes)
            sys.dr[7] = (1 << 5) | (rw << 24) | (0b11 << 26);
            pc.cpu.set_sys(sys);
            let e = exit(&pc, 10_000).expect("the store traps");
            assert_eq!(e.reason, ExitReason::FAULT, "{engine:?}");
            assert_eq!(FaultDetail::from_detail(e.detail).vector, DB);
            assert_eq!((e.pc, u64::from(e.len)), (la::CODE64, store_len));
            assert_eq!(pc.cpu.regs().rip, la::CODE64 + store_len, "past it");
            assert_eq!(pc.read64(la::MARK) >> 16, 0x1234, "the store happened");
            assert_eq!(pc.cpu.sys().dr[6] & 0xf, 0b100, "DR6.B2");
            let e = exit(&pc, 10_000).expect("an exit");
            if load_traps {
                assert_eq!(e.reason, ExitReason::FAULT);
                assert_eq!(e.pc, load_at, "the load traps under R/W = 11");
                let e = exit(&pc, 10_000).expect("the hlt");
                assert_eq!(e.reason, ExitReason::HALT);
            } else {
                assert_eq!(e.reason, ExitReason::HALT, "a load passes R/W = 01");
            }
        }
    }
}

/// Without the host taking faults, a data breakpoint is a `#DB` through the
/// guest's table, pushing the state after the instruction.
#[test]
fn a_data_breakpoint_is_delivered_to_the_guest() {
    // mov byte [MARK+7], 1 ; nop ; hlt
    let mut code = alloc::vec![0xc6, 0x04, 0x25];
    code.extend_from_slice(&((la::MARK + 7) as u32).to_le_bytes());
    code.extend_from_slice(&[0x01, 0x90, 0xf4]);
    let pc = long64(Features::X86_64, Engine::Interp, &code);
    pc.idt64(u64::from(DB), 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    reach_64(&pc);
    let mut sys = pc.cpu.sys();
    sys.dr[3] = la::MARK; // eight bytes from here, so +7 is inside
    sys.dr[7] = (1 << 6) | (0b01 << 28) | (0b10 << 30);
    pc.cpu.set_sys(sys);
    pc.run(10);
    let r = pc.regs();
    assert_eq!(r.rip, la::HANDLER + 1, "#DB taken");
    assert_eq!(pc.read64(r.rsp), la::CODE64 + 8, "after the store");
    assert_eq!(pc.cpu.sys().dr[6] & 0xf, 0b1000, "DR6.B3");
}

/// `RFLAGS.RF`, bit 16.
const RF: u64 = 1 << 16;

/// General detect: with `DR7.GD` set, a `MOV` from a debug register is a
/// `#DB` *fault* — not executed, `RIP` on it, `DR6.BD` set, `RF = 1` in the
/// frame as for every fault — and entering the handler clears `GD`, so the
/// handler's own `MOV` from `DR6` runs (*Intel SDM* volume 3B §20.2.4,
/// §20.3.1.3).
#[test]
fn general_detect_faults_a_debug_register_access() {
    // mov rax, dr7 ; hlt — and the handler: mov rbx, dr6 ; hlt
    let pc = long64(Features::X86_64, Engine::Interp, &[0x0f, 0x21, 0xf8, 0xf4]);
    pc.idt64(u64::from(DB), 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0x0f, 0x21, 0xf3, 0xf4]);
    reach_64(&pc);
    let mut r = pc.cpu.regs();
    r.rax = 0x5555;
    pc.cpu.set_regs(r);
    let mut sys = pc.cpu.sys();
    sys.dr[7] = 1 << 13; // GD
    pc.cpu.set_sys(sys);
    pc.run(10);
    let r = pc.regs();
    assert_eq!(r.rip, la::HANDLER + 4, "#DB taken, and the handler ran");
    assert_eq!(r.rax, 0x5555, "the MOV did not execute");
    assert_eq!(pc.read64(r.rsp), la::CODE64, "a fault: RIP on the MOV");
    assert_ne!(pc.read64(r.rsp + 16) & RF, 0, "RF = 1 in the frame");
    assert_eq!(r.eflags & flags::RF, 0, "and clear in the handler");
    assert_eq!(pc.cpu.sys().dr[7] & (1 << 13), 0, "GD cleared on entry");
    assert_ne!(r.rbx & (1 << 13), 0, "DR6.BD, read by the handler");

    // As an exit it is a fault exit with vector 1 at the MOV.
    let pc = long64(Features::X86_64, Engine::Interp, &[0x0f, 0x23, 0xc0, 0xf4]);
    reach_64(&pc);
    pc.cpu.set_exit_mask(ExitMask::USER);
    let mut sys = pc.cpu.sys();
    sys.dr[7] = 1 << 13;
    pc.cpu.set_sys(sys);
    let e = exit(&pc, 10_000).expect("an exit");
    assert_eq!(e.reason, ExitReason::FAULT);
    assert_eq!(FaultDetail::from_detail(e.detail).vector, DB);
    assert_eq!(e.pc, la::CODE64);
    assert_ne!(pc.cpu.sys().dr[6] & (1 << 13), 0, "DR6.BD");
    assert_eq!(pc.cpu.sys().dr[0], 0, "the MOV to DR0 did not happen");
}

/// The other checks a debug-register `MOV` makes: `DR4` and `DR5` alias
/// `DR6` and `DR7` until `CR4.DE` makes them `#UD`; `REX.R` naming `DR8` is
/// `#UD`; and in 64-bit mode a one in the upper half of `DR6` or `DR7` is
/// `#GP(0)` (*Intel SDM* volume 2, `MOV`—Move to/from Debug Registers).
#[test]
fn debug_extensions_and_the_reserved_halves() {
    // mov rax, dr5 — `DR7` without `CR4.DE`.
    let pc = long64(Features::X86_64, Engine::Interp, &[0x0f, 0x21, 0xe8, 0xf4]);
    reach_64(&pc);
    let mut sys = pc.cpu.sys();
    sys.dr[7] = 0x400;
    pc.cpu.set_sys(sys);
    pc.run(10);
    assert_eq!(pc.regs().rax, 0x400, "DR5 is DR7");

    let ud = |cr4_de: bool, code: &[u8]| {
        let pc = long64(Features::X86_64, Engine::Interp, code);
        pc.idt64(UD, 0x18, la::HANDLER);
        pc.idt64(GP, 0x18, la::HANDLER2);
        pc.write(la::HANDLER, &[0xf4]);
        pc.write(la::HANDLER2, &[0xf4]);
        reach_64(&pc);
        if cr4_de {
            let mut sys = pc.cpu.sys();
            sys.cr4 |= cr4::DE;
            pc.cpu.set_sys(sys);
        }
        pc.run(10);
        pc.regs().rip
    };
    assert_eq!(
        ud(true, &[0x0f, 0x21, 0xe8, 0xf4]),
        la::HANDLER + 1,
        "DR5 with DE"
    );
    assert_eq!(
        ud(true, &[0x0f, 0x23, 0xe0, 0xf4]),
        la::HANDLER + 1,
        "DR4 with DE"
    );
    assert_eq!(
        ud(false, &[0x44, 0x0f, 0x21, 0xc0, 0xf4]),
        la::HANDLER + 1,
        "DR8"
    );
    // mov rax, 1 << 32 ; mov dr7, rax / mov dr6, rax / mov dr3, rax
    for (dr, faults) in [(7u8, true), (6, true), (3, false)] {
        let mut code = mov_rax(1 << 32);
        code.extend_from_slice(&[0x0f, 0x23, 0xc0 | (dr << 3), 0xf4]);
        let rip = ud(false, &code);
        if faults {
            assert_eq!(rip, la::HANDLER2 + 1, "DR{dr}'s upper half is reserved");
        } else {
            assert_eq!(rip, la::CODE64 + code.len() as u64, "DR{dr} is an address");
        }
    }
}

/// Every fault but an instruction breakpoint pushes `RF = 1`, on every
/// engine — a translated block's fault comes through the same delivery —
/// and an instruction breakpoint pushes the `RF` it found (*Intel SDM*
/// volume 3B §20.3.1.1).
#[test]
fn a_fault_pushes_rf_and_an_instruction_breakpoint_does_not() {
    for engine in engines() {
        // mov rax, 1 << 63 ; mov rbx, [rax] — non-canonical, #GP(0)
        let mut code = mov_rax(1 << 63);
        code.extend_from_slice(&[0x48, 0x8b, 0x18, 0xf4]);
        let pc = long64(Features::X86_64, engine, &code);
        pc.idt64(GP, 0x18, la::HANDLER);
        pc.write(la::HANDLER, &[0xf4]);
        pc.run(200);
        let r = pc.regs();
        assert_eq!(r.rip, la::HANDLER + 1, "{engine:?}: #GP taken");
        assert_eq!(
            pc.read64(r.rsp + 8),
            la::CODE64 + 10,
            "{engine:?}: on the load"
        );
        assert_ne!(pc.read64(r.rsp + 24) & RF, 0, "{engine:?}: RF = 1 pushed");
        assert_eq!(r.eflags & flags::RF, 0, "{engine:?}: clear in the handler");
    }

    // ud2 — and a #UD, with no error code.
    let pc = long64(Features::X86_64, Engine::Interp, &[0x0f, 0x0b]);
    pc.idt64(UD, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    pc.run(200);
    let r = pc.regs();
    assert_eq!(r.rip, la::HANDLER + 1);
    assert_ne!(pc.read64(r.rsp + 16) & RF, 0, "#UD pushes RF = 1");

    // An instruction breakpoint on a `nop`: RF = 0 in the frame, so the
    // handler's own decision — set it in the frame — is what steps over it.
    let pc = long64(Features::X86_64, Engine::Interp, &[0x90, 0xf4]);
    pc.idt64(u64::from(DB), 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    reach_64(&pc);
    let mut sys = pc.cpu.sys();
    sys.dr[0] = la::CODE64;
    sys.dr[7] = 1 << 1; // G0, execute
    pc.cpu.set_sys(sys);
    pc.run(10);
    let r = pc.regs();
    assert_eq!(r.rip, la::HANDLER + 1);
    assert_eq!(pc.read64(r.rsp), la::CODE64);
    assert_eq!(
        pc.read64(r.rsp + 16) & RF,
        0,
        "the breakpoint pushes RF = 0"
    );
}

/// With `CR4.DE`, `R/Wn = 10` is an I/O breakpoint: a trap after an `IN` or
/// `OUT` touching a port in the breakpoint's range, `DR6.Bn` saying which;
/// without `CR4.DE` it fires on nothing (*Intel SDM* volume 3B §20.2.4,
/// §20.2.5, §20.3.1.2).
#[test]
fn an_io_breakpoint_traps_after_the_port_access() {
    // mov dx, 0x61 ; in al, dx ; mov dx, 0x5e ; in eax, dx ;
    // mov dx, 0x60 ; out dx, al ; hlt
    let code = [
        0x66, 0xba, 0x61, 0x00, 0xec, 0x66, 0xba, 0x5e, 0x00, 0xed, 0x66, 0xba, 0x60, 0x00, 0xee,
        0xf4,
    ];
    let in_al = la::CODE64 + 4;
    let in_eax = la::CODE64 + 9;
    let out = la::CODE64 + 14;
    let traps = |de: bool, len: u64| -> Vec<u64> {
        let pc = long64(Features::X86_64, Engine::Interp, &code);
        reach_64(&pc);
        pc.cpu.set_exit_mask(ExitMask::USER.with(ExitReason::HALT));
        let mut sys = pc.cpu.sys();
        if de {
            sys.cr4 |= cr4::DE;
        }
        sys.dr[1] = 0x60;
        // G1, R/W1 = 10, LEN1
        sys.dr[7] = (1 << 3) | (0b10 << 20) | (len << 22);
        pc.cpu.set_sys(sys);
        let mut at = Vec::new();
        loop {
            let e = exit(&pc, 10_000).expect("an exit");
            if e.reason == ExitReason::HALT {
                return at;
            }
            assert_eq!(e.reason, ExitReason::FAULT);
            assert_eq!(FaultDetail::from_detail(e.detail).vector, DB);
            assert_eq!(pc.cpu.sys().dr[6] & 0xf, 0b10, "DR6.B1");
            assert_eq!(pc.cpu.regs().rip, e.pc + u64::from(e.len), "a trap");
            at.push(e.pc);
        }
    };
    assert_eq!(traps(true, 0b00), [in_eax, out], "one byte at 0x60");
    assert_eq!(
        traps(true, 0b01),
        [in_al, in_eax, out],
        "two bytes, 0x60-0x61"
    );
    assert!(traps(false, 0b01).is_empty(), "undefined without CR4.DE");
}

// ---- The host's queries: CPUID and the XSAVE area ---------------------------

/// `X86::cpuid` answers what the instruction loads.
#[test]
fn the_cpuid_query_is_what_the_instruction_answers() {
    let features = Features {
        rdseed: true,
        clflushopt: true,
        clwb: true,
        ..Features::X86_64_V3
    };
    let cpu = Pc::with_features(Variant::X86_64, features).cpu;
    for (leaf, sub) in [
        (0, 0),
        (1, 0),
        (2, 0),
        (7, 0),
        (7, 1),
        (0xd, 0),
        (0xd, 1),
        (0xd, 2),
        (0x15, 0),
        (0x8000_0000, 0),
        (0x8000_0001, 0),
        (0x8000_0007, 0),
        (0x8000_0008, 0),
    ] {
        let (a, b, c, d) = cpuid64(features, leaf, sub);
        assert_eq!(cpu.cpuid(leaf, sub), [a, b, c, d], "leaf {leaf:#x}.{sub}");
    }
    assert_eq!(
        cpu.cpuid(7, 0)[1] & ((1 << 23) | (1 << 24)),
        (1 << 23) | (1 << 24),
        "CLFLUSHOPT and CLWB"
    );
    // A part without `CPUID` answers nothing.
    assert_eq!(Pc::new(Variant::I80386).cpu.cpuid(0, 0), [0; 4]);
}

/// The area `X86::xsave_area` builds is byte for byte the one `XSAVE64`
/// writes, and `X86::xrstor_area` puts it back.
#[test]
fn xsave_area_matches_the_instruction() {
    const AREA: u64 = 0x2_c000;
    // xor ecx, ecx ; mov eax, 7 ; xor edx, edx ; xsetbv ;
    // vpcmpeqd ymm3, ymm3, ymm3 ; fld1 ; fldpi ;
    // mov eax, 7 ; xor edx, edx ; mov rdi, AREA ; xsave64 [rdi] ; hlt
    let mut code = alloc::vec![
        0x31, 0xc9, 0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x0f, 0x01, 0xd1, 0xc5, 0xe5, 0x76,
        0xdb, 0xd9, 0xe8, 0xd9, 0xeb, 0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x48, 0xbf,
    ];
    code.extend_from_slice(&AREA.to_le_bytes());
    code.extend_from_slice(&[0x48, 0x0f, 0xae, 0x27, 0xf4]);
    let pc = Pc::with_features(Variant::X86_64, Features::X86_64_V3);
    let pc = run64_on(pc, cr4::OSFXSR | cr4::OSXMMEXCPT | cr4::OSXSAVE, &code);
    assert_eq!(
        pc.regs().rip,
        la::CODE64 + code.len() as u64,
        "ran to the hlt"
    );
    let image = pc.cpu.xsave_area(xcr0::X87 | xcr0::SSE | xcr0::AVX);
    assert_eq!(image.len(), 832, "the legacy region, the header, AVX");
    let guest: Vec<u8> = (0..image.len() as u64)
        .map(|i| pc.ram.read_u8(AREA + i).unwrap())
        .collect();
    assert_eq!(image, guest, "the same bytes the instruction wrote");
    assert_eq!(image[512], 0b111, "XSTATE_BV: all three in use");

    // Put it back over a cleared state. The x87 selectors are not in the
    // 64-bit image, so the comparison is of what the image holds.
    let sse = pc.cpu.sse();
    pc.cpu.set_x87(crate::fpu::X87::new());
    pc.cpu.set_sse(crate::fpu::Sse::new());
    pc.cpu
        .xrstor_area(&image, xcr0::X87 | xcr0::SSE | xcr0::AVX)
        .expect("a valid area");
    assert_eq!(pc.cpu.sse(), sse);
    assert_eq!(
        pc.cpu.xsave_area(0b111),
        image,
        "and saving it again agrees"
    );

    // A component left out of `rfbm` is neither saved nor restored; a
    // reserved `MXCSR` bit, and a compacted header whose `XSTATE_BV` names
    // components its `XCOMP_BV` does not lay out, are refused whole.
    let sse_only = pc.cpu.xsave_area(xcr0::SSE);
    assert_eq!(sse_only[512], 0b010);
    assert!(sse_only[576..].iter().all(|b| *b == 0), "no AVX component");
    let mut bad = image.clone();
    bad[24..28].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    assert!(pc.cpu.xrstor_area(&bad, xcr0::SSE).is_err());
    let mut bad = image.clone();
    bad[520 + 7] = 0x80;
    assert!(pc.cpu.xrstor_area(&bad, xcr0::SSE).is_err());
    assert!(
        pc.cpu.xrstor_area(&image[..600], 0b111).is_err(),
        "too short"
    );
    assert_eq!(pc.cpu.sse(), sse, "and a refusal changed nothing");
}

/// `XSAVEC64` into guest memory, then the image straight back through
/// `X86::xrstor_area`: the compacted format round-trips, and the rules that
/// differ from the standard form's hold.
#[test]
fn xrstor_area_reads_the_area_xsavec_writes() {
    const AREA: u64 = 0x2_c000;
    // xor ecx, ecx ; mov eax, 7 ; xor edx, edx ; xsetbv ;
    // vpcmpeqd ymm3, ymm3, ymm3 ; fld1 ; fldpi ; <extra> ;
    // mov eax, 7 ; xor edx, edx ; mov rdi, AREA ; xsavec64 [rdi] ; hlt
    let program = |extra: &[u8]| {
        let mut code = alloc::vec![
            0x31, 0xc9, 0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x0f, 0x01, 0xd1, 0xc5, 0xe5,
            0x76, 0xdb, 0xd9, 0xe8, 0xd9, 0xeb,
        ];
        code.extend_from_slice(extra);
        code.extend_from_slice(&[0xb8, 0x07, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x48, 0xbf]);
        code.extend_from_slice(&AREA.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x0f, 0xc7, 0x27, 0xf4]);
        let pc = Pc::with_features(Variant::X86_64, Features::X86_64_V3);
        let pc = run64_on(pc, cr4::OSFXSR | cr4::OSXMMEXCPT | cr4::OSXSAVE, &code);
        assert_eq!(
            pc.regs().rip,
            la::CODE64 + code.len() as u64,
            "ran to the hlt"
        );
        pc
    };
    let guest_area = |pc: &Pc, len: u64| -> Vec<u8> {
        (0..len)
            .map(|i| pc.ram.read_u8(AREA + i).unwrap())
            .collect()
    };

    // Everything in use: XCOMP_BV is RFBM with bit 63, and AVX's 256 bytes
    // follow the header unaligned.
    let pc = program(&[]);
    let area = guest_area(&pc, 832);
    assert_eq!(area[512], 0b111, "XSTATE_BV");
    assert_eq!(
        area[520..528],
        (0b111u64 | 1 << 63).to_le_bytes(),
        "XCOMP_BV"
    );
    let x87 = pc.cpu.x87();
    let sse = pc.cpu.sse();
    assert_ne!(sse.ymm_hi[3], [0; 2], "YMM3's upper half is in the area");
    pc.cpu.set_x87(crate::fpu::X87::new());
    pc.cpu.set_sse(crate::fpu::Sse::new());
    pc.cpu
        .xrstor_area(&area, 0b111)
        .expect("a compacted area XSAVEC wrote");
    assert_eq!(pc.cpu.sse(), sse, "XMM, YMM upper halves and MXCSR back");
    // The x87 selectors are not in the 64-bit image, so the comparison is
    // of what the image holds.
    let back = pc.cpu.x87();
    for i in 0..8 {
        assert_eq!(back.raw(i), x87.raw(i), "ST({i})");
    }
    assert_eq!(back.status, x87.status);
    assert_eq!(back.control, x87.control);
    assert_eq!(back.abridged_tag(), x87.abridged_tag());
    // The same state as a standard area agrees with what a standard save
    // of the original would have been: one state, two formats.
    let standard = pc.cpu.xsave_area(0b111);
    pc.cpu.set_sse(crate::fpu::Sse::new());
    pc.cpu.xrstor_area(&standard, 0b111).expect("standard");
    assert_eq!(pc.cpu.sse(), sse);

    // `ymm3` all ones, then `vzeroupper`: AVX not in use, so XSAVEC leaves
    // it out of XSTATE_BV and writes nothing for it. Restoring puts the
    // upper halves in their initial configuration, whatever they held.
    let pc = program(&[0xc5, 0xf8, 0x77]);
    let area = guest_area(&pc, 832);
    assert_eq!(area[512], 0b011, "AVX at its initial configuration");
    let mut dirty = pc.cpu.sse();
    dirty.ymm_hi[5] = [1, 2];
    pc.cpu.set_sse(dirty);
    pc.cpu.xrstor_area(&area, 0b111).expect("valid");
    assert_eq!(pc.cpu.sse().ymm_hi, [[0; 2]; 16], "initialised, not read");

    // MXCSR is the SSE component's in the compacted form: with XSTATE_BV[1]
    // clear it is reset to 1F80h even when AVX is requested, and AVX alone
    // does not touch it — where the standard form loads it for either.
    let mut sse_init = area.clone();
    sse_init[512] = 0b001;
    let mut odd = pc.cpu.sse();
    odd.mxcsr = 0x1f80 ^ 0x6000; // round toward zero
    pc.cpu.set_sse(odd);
    pc.cpu.xrstor_area(&sse_init, 0b100).expect("AVX alone");
    assert_eq!(pc.cpu.sse().mxcsr, odd.mxcsr, "AVX alone leaves MXCSR");
    pc.cpu.xrstor_area(&sse_init, 0b110).expect("SSE and AVX");
    assert_eq!(pc.cpu.sse().mxcsr, 0x1f80, "reset with the SSE component");
    assert_eq!(pc.cpu.sse().xmm, [[0; 2]; 16]);

    // A component RFBM requests that XCOMP_BV does not lay out is put in
    // its initial configuration, and a component XCOMP_BV does lay out
    // moves the ones after it.
    let pc = program(&[]);
    let area = guest_area(&pc, 832);
    let sse = pc.cpu.sse();
    let mut no_avx = area[..576].to_vec();
    no_avx[512..520].copy_from_slice(&0b011u64.to_le_bytes());
    no_avx[520..528].copy_from_slice(&(0b011u64 | 1 << 63).to_le_bytes());
    pc.cpu
        .xrstor_area(&no_avx, 0b111)
        .expect("576 bytes are enough");
    assert_eq!(pc.cpu.sse().ymm_hi, [[0; 2]; 16]);
    assert_eq!(pc.cpu.sse().xmm, sse.xmm);

    // Refusals, each leaving the core as it was.
    let before = pc.cpu.sse();
    let refuse = |bytes: &[u8], rfbm: u64, why: &str| {
        assert!(pc.cpu.xrstor_area(bytes, rfbm).is_err(), "{why}");
        assert_eq!(pc.cpu.sse(), before, "{why}: nothing changed");
    };
    let mut bad = area.clone();
    bad[520..528].copy_from_slice(&(0b1011u64 | 1 << 63).to_le_bytes());
    refuse(&bad, 0b111, "XCOMP_BV names a component the part lacks");
    let mut bad = area.clone();
    bad[520..528].copy_from_slice(&(0b011u64 | 1 << 63).to_le_bytes());
    refuse(&bad, 0b111, "XSTATE_BV names AVX, XCOMP_BV does not");
    let mut bad = area.clone();
    bad[560] = 1;
    refuse(&bad, 0b111, "a reserved header byte");
    let mut bad = area.clone();
    bad[24..28].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
    refuse(&bad, 0b010, "a reserved MXCSR bit it would load");
    refuse(&area[..700], 0b111, "too short for AVX");

    // A part with FXSR and no XSAVE has no compacted form to read.
    let fx = Pc::with_features(Variant::X86_64, Features::X86_64);
    assert!(fx.cpu.xrstor_area(&area, 0b011).is_err());
    let mut legacy = area.clone();
    legacy[520..528].fill(0);
    legacy[512] = 0b011;
    fx.cpu
        .xrstor_area(&legacy[..576], 0b011)
        .expect("its standard area");
}

// ---- The snapshot ------------------------------------------------------------

/// `IA32_TSC_AUX`, a debug trap held over a shadow, and the `RDRAND`
/// stream's position come back from a snapshot, and a second save is
/// byte-identical.
#[test]
fn the_new_state_round_trips_through_a_snapshot() {
    use rsemu_core::state::StateReader;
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
    pc.cpu.session.lock().state.pending_db = dr6::BS;
    let save = |pc: &Pc| {
        let mut shape = MachineShape::new();
        shape.add_device("/cpu0", "cpu.x86").unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer
                .chunk("/cpu0", "cpu.x86", crate::CLASS.version)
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
    assert_eq!(pc.cpu.session.lock().state.pending_db, dr6::BS);
    assert_eq!(pc.cpu.session.lock().state.rng_draws, 2);
    assert_eq!(save(&pc), bytes, "an identical second save");
    assert_eq!(
        pc.cpu.session.lock().state.random(),
        next,
        "the stream resumes where it was, not where it started"
    );
}
