//! The time-stamp counter's declared rate and the two instructions that read
//! the processor's identity beside it: `CPUID` leaves `15h` and `16h`, the
//! `tsc-hz` property, and `RDPID`.
//!
//! Reference results are the *Intel SDM*'s (325462-093): volume 1 tables
//! 21-53 and 21-54 for the two leaves, volume 3B §20.17 for the counter and
//! §22.7.3 for how software turns leaf `15h` into a frequency.

use super::long_mode::{cpuid64, faults64, la, run64_on};
use super::*;
use crate::core::props::Props;
use crate::cpu::x86::prot::msr;

/// `#UD`.
const UD: u64 = 6;

/// `CPUID` executed by a 64-bit guest on a core built from `config`:
/// `[EAX, EBX, ECX, EDX]`.
fn guest_cpuid(config: Config, leaf: u32) -> [u32; 4] {
    let mut code = alloc::vec![0xb8];
    code.extend_from_slice(&leaf.to_le_bytes());
    code.extend_from_slice(&[0x31, 0xc9, 0x0f, 0xa2, 0xf4]); // xor ecx, ecx ; cpuid ; hlt
    let pc = run64_on(Pc::with_config(config), 0, &code);
    let r = pc.regs();
    [r.rax as u32, r.rbx as u32, r.rcx as u32, r.rdx as u32]
}

/// What a guest computes from leaf `15h`: `ECX × EBX ÷ EAX` (§22.7.3).
fn leaf15_hz(words: [u32; 4]) -> u64 {
    let [a, b, c, _] = words;
    u64::from(c) * u64::from(b) / u64::from(a)
}

/// Without a declared rate nothing changes: the maximum basic leaf is what
/// the features make it, and `15h` and `16h` answer nothing.
#[test]
fn no_rate_reports_no_frequency() {
    let v1 = Config::X86_64;
    assert_eq!(v1.tsc_hz, 0);
    assert_eq!(guest_cpuid(v1, 0)[0], 1, "v1's highest leaf");
    let v3 = Config::X86_64.with_features(Features::X86_64_V3);
    assert_eq!(guest_cpuid(v3, 0)[0], 0xd, "XSAVE's leaf is the highest");
    assert_eq!(guest_cpuid(v3, 0x15), [0; 4]);
    assert_eq!(guest_cpuid(v3, 0x16), [0; 4]);
    assert_eq!(v3.tsc_ratio(), None);
}

/// A declared rate raises the maximum to `16h` and is reported in both
/// leaves, exactly in `15h` and in MHz in `16h`; the invariant bit stays.
#[test]
fn a_declared_rate_is_reported_in_leaves_15h_and_16h() {
    let config = Config::X86_64.with_tsc_hz(2_500_000_000);
    assert_eq!(guest_cpuid(config, 0)[0], 0x16, "the maximum basic leaf");
    let leaf15 = guest_cpuid(config, 0x15);
    assert_eq!(
        leaf15,
        [1, 1, 2_500_000_000, 0],
        "the rate as its own crystal"
    );
    assert_eq!(leaf15_hz(leaf15), 2_500_000_000);
    assert_eq!(guest_cpuid(config, 0x16), [2500, 2500, 2500, 0]);
    assert_eq!(
        guest_cpuid(config, 0x8000_0007)[3],
        1 << 8,
        "CPUID.80000007H:EDX.TSC_INVARIANT"
    );
    // The leaves between XSAVE's and these say "absent", and leaf 7 and
    // `0Dh` on a part without their features still say nothing.
    for leaf in [7, 0xd, 0xe, 0xf, 0x10, 0x12, 0x14] {
        assert_eq!(guest_cpuid(config, leaf), [0; 4], "leaf {leaf:#x}");
    }
    // `X86::cpuid` is the same words.
    let pc = Pc::with_config(config);
    for leaf in [0, 0x15, 0x16, 0x8000_0007] {
        assert_eq!(pc.cpu.cpuid(leaf, 0), guest_cpuid(config, leaf));
    }
    // And a v3 part keeps its XSAVE leaf under the higher maximum.
    let v3 = Config::X86_64
        .with_features(Features::X86_64_V3)
        .with_tsc_hz(3_000_000_000);
    assert_eq!(guest_cpuid(v3, 0)[0], 0x16);
    let (a, b, c, d) = cpuid64(Features::X86_64_V3, 0xd, 0);
    assert_eq!(Pc::with_config(v3).cpu.cpuid(0xd, 0), [a, b, c, d]);
}

/// A rate past thirty-two bits is a crystal times a whole ratio, and the
/// product is the rate with nothing lost; one that is not a whole number of
/// MHz still has an exact leaf `15h` and a truncated `16h`.
#[test]
fn every_reportable_rate_comes_back_exactly() {
    let hz = 5_000_000_000;
    let config = Config::X86_64.with_tsc_hz(hz);
    assert_eq!(config.tsc_ratio(), Some((2, 2_500_000_000)));
    let leaf15 = guest_cpuid(config, 0x15);
    assert_eq!(leaf15, [1, 2, 2_500_000_000, 0]);
    assert_eq!(leaf15_hz(leaf15), hz);
    assert_eq!(guest_cpuid(config, 0x16)[0], 5000);

    for hz in [
        1,
        999_999,
        1_000_000,
        14_318_180,
        u64::from(u32::MAX),
        u64::from(u32::MAX) + 1,
        12_345_678_901,
        Config::MAX_TSC_HZ - 1,
    ] {
        let config = Config::X86_64.with_tsc_hz(hz);
        let (b, c) = config.tsc_ratio().expect("reportable");
        assert_eq!(u64::from(b) * u64::from(c), hz, "{hz} Hz");
        assert_eq!(
            Pc::with_config(config).cpu.cpuid(0x16, 0)[0],
            (hz / 1_000_000) as u32,
            "{hz} Hz in whole MHz"
        );
    }
    // A sub-megahertz rate truncates to zero MHz, which leaf `16h` means as
    // "not supported"; leaf `15h` still carries it.
    let slow = Pc::with_config(Config::X86_64.with_tsc_hz(32_768)).cpu;
    assert_eq!(slow.cpuid(0x16, 0), [0; 4]);
    assert_eq!(slow.cpuid(0x15, 0), [1, 1, 32_768, 0]);

    // The smallest prime above four gigahertz is no product of two 32-bit
    // numbers, and above the cap leaf `16h` cannot hold it: no ratio either
    // way, and leaf `15h` says "not enumerated".
    let prime = 4_294_967_311;
    for hz in [prime, Config::MAX_TSC_HZ + 1] {
        let config = Config::X86_64.with_tsc_hz(hz);
        assert_eq!(config.tsc_ratio(), None, "{hz} Hz");
        assert_eq!(Pc::with_config(config).cpu.cpuid(0x15, 0), [0; 4]);
    }
}

/// The counter advances one count per tick of the core's domain, so a
/// budget of one declared second advances it by exactly the declared rate —
/// executing, and halted, which is the invariant counter's promise.
#[test]
fn the_counter_runs_at_the_declared_rate() {
    // A rate small enough to run a second of quickly: 50 kHz.
    let hz = 50_000;
    let pc = Pc::with_config(Config::X86_64.with_tsc_hz(hz));
    pc.start_protected();
    pc.write(at::CODE0, &[0xeb, 0xfe]); // jmp $
    let before = pc.cpu.tsc();
    assert_eq!(pc.cpu.run_budget(hz), hz);
    let after = pc.cpu.tsc();
    assert_eq!(after - before, hz, "one declared second, executing");
    let [a, b, c, _] = pc.cpu.cpuid(0x15, 0);
    assert_eq!(
        (after - before) * u64::from(a) / (u64::from(c) * u64::from(b)),
        1,
        "and a guest calibrated by leaf 15h measures one second"
    );

    // Halted, by an `HLT` the guest executes.
    let pc = Pc::with_config(Config::X86_64.with_tsc_hz(hz));
    pc.start_protected();
    pc.write(at::CODE0, &[0xf4]);
    pc.cpu.step();
    assert!(pc.cpu.session.lock().state.halted);
    let before = pc.cpu.tsc();
    pc.cpu.run_budget(hz / 2);
    pc.cpu.run_budget(hz / 2);
    assert_eq!(pc.cpu.tsc() - before, hz, "one declared second, halted");

    // What the guest reads: two `RDTSC`s around a known run of instructions
    // differ by the ticks charged between them, whatever the rate says.
    // rdtsc ; shl rdx, 32 ; or rax, rdx ; mov r8, rax ;
    // nop ×4 ; rdtsc ; shl rdx, 32 ; or rax, rdx ; hlt
    let code = [
        0x0f, 0x31, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x89, 0xc0, 0x90, 0x90, 0x90,
        0x90, 0x0f, 0x31, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0xf4,
    ];
    let slow = run64_on(
        Pc::with_config(Config::X86_64.with_tsc_hz(1_000_000)),
        0,
        &code,
    );
    let fast = run64_on(
        Pc::with_config(Config::X86_64.with_tsc_hz(4_000_000_000)),
        0,
        &code,
    );
    let delta = |pc: &Pc| pc.regs().rax - pc.regs().r[0];
    assert!(delta(&slow) > 0);
    assert_eq!(
        delta(&slow),
        delta(&fast),
        "the rate is a report about the count, not a scale on it"
    );
}

/// `tsc-hz` is a machine-file property, refused where it cannot be reported.
#[test]
fn the_tsc_hz_property() {
    let props = |hz: u64| Props::new().with("variant", "x86-64").with("tsc-hz", hz);
    let cpu = X86::from_props(&props(2_400_000_000)).expect("a reportable rate");
    assert_eq!(cpu.config().tsc_hz, 2_400_000_000);
    assert_eq!(cpu.cpuid(0x15, 0), [1, 1, 2_400_000_000, 0]);
    let cpu = X86::from_props(&Props::new().with("variant", "x86-64")).unwrap();
    assert_eq!(cpu.config().tsc_hz, 0, "absent is zero");
    assert_eq!(cpu.cpuid(0x15, 0), [0; 4]);

    for (why, p) in [
        ("prime above 2^32", props(4_294_967_311)),
        ("too many MHz", props(Config::MAX_TSC_HZ + 1)),
        ("no counter", props(1_000_000_000).with("msr", false)),
        (
            "no CPUID",
            Props::new()
                .with("variant", "386")
                .with("tsc-hz", 1_000_000u64),
        ),
    ] {
        assert!(X86::from_props(&p).is_err(), "{why}");
    }
}
// ---- RDPID -------------------------------------------------------------------

/// `RDPID` reads `IA32_TSC_AUX` into a register at the mode's width, whatever
/// the operand-size prefixes say, and `CPUID.07H.0:ECX[22]` reports it.
#[test]
fn rdpid_reads_tsc_aux() {
    let features = Features {
        rdpid: true,
        ..Features::X86_64_V3
    };
    assert_ne!(
        cpuid64(features, 7, 0).2 & (1 << 22),
        0,
        "CPUID.07H.00H:ECX.RDPID"
    );
    assert_eq!(cpuid64(Features::X86_64_V3, 7, 0).2 & (1 << 22), 0);

    // wrmsr IA32_TSC_AUX, 0x1234_5678 ; mov rax, -1 ; mov r9, -1 ;
    // rdpid rax ; 66 rdpid r9 (REX.B, the prefix ignored) ; hlt
    let mut code = alloc::vec![0xb9];
    code.extend_from_slice(&msr::TSC_AUX.to_le_bytes());
    code.extend_from_slice(&[0xb8, 0x78, 0x56, 0x34, 0x12, 0x31, 0xd2, 0x0f, 0x30]);
    code.extend_from_slice(&[0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff]); // mov rax, -1
    code.extend_from_slice(&[0x49, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff]); // mov r9, -1
    code.extend_from_slice(&[0xf3, 0x0f, 0xc7, 0xf8]); // rdpid rax
    code.extend_from_slice(&[0x66, 0xf3, 0x41, 0x0f, 0xc7, 0xf9]); // rdpid r9, with 66
    code.push(0xf4);
    let pc = run64_on(Pc::with_features(Variant::X86_64, features), 0, &code);
    let r = pc.regs();
    assert_eq!(r.rax, 0x1234_5678, "all sixty-four bits written");
    assert_eq!(r.r[1], 0x1234_5678, "and a 66 does not narrow it");
    assert_eq!(r.rip, la::CODE64 + code.len() as u64, "ran to the hlt");

    // Without the feature it is `#UD`, and `F2` in front is `#UD` either way.
    faults64(Features::X86_64_V3, UD, &[0xf3, 0x0f, 0xc7, 0xf8]);
    faults64(features, UD, &[0xf2, 0x0f, 0xc7, 0xf8]);
    // A memory operand is not an encoding of it.
    faults64(features, UD, &[0xf3, 0x0f, 0xc7, 0x38]);
}

/// The decoder and the disassembler agree on it.
#[test]
fn rdpid_decodes_and_disassembles() {
    use crate::cpu::x86::isa::{Bits, Gen, decode_stream_as};
    let decode = |bits: Bits, bytes: &[u8]| {
        let mut at = 0usize;
        decode_stream_as(Gen::I386, bits, &mut || {
            let b = bytes.get(at).copied();
            at += 1;
            b
        })
    };
    let f = decode(Bits::B64, &[0xf3, 0x0f, 0xc7, 0xf8]);
    assert_eq!(f.insn.op, Op::RDPID);
    assert_eq!(f.opsize, 8, "r64 in 64-bit mode");
    let f = decode(Bits::B64, &[0x66, 0xf3, 0x0f, 0xc7, 0xf8]);
    assert_eq!(f.opsize, 8, "the 66 does not narrow it");
    let f = decode(Bits::B32, &[0x66, 0xf3, 0x0f, 0xc7, 0xf8]);
    assert_eq!(f.opsize, 4, "r32 elsewhere");
    assert_eq!(decode(Bits::B64, &[0x0f, 0xc7, 0xf8]).insn.op, Op::RDSEED);

    let listing = |bits: Bits, bytes: &[u8]| {
        let d = crate::cpu::x86::disasm::disassemble_as(Gen::I386, bits, 0, 0x1000, bytes);
        alloc::format!("{d}")
    };
    assert_eq!(listing(Bits::B64, &[0xf3, 0x0f, 0xc7, 0xf8]), "rdpid rax");
    assert_eq!(
        listing(Bits::B64, &[0x66, 0xf3, 0x41, 0x0f, 0xc7, 0xf9]),
        "rdpid r9"
    );
    assert_eq!(listing(Bits::B32, &[0xf3, 0x0f, 0xc7, 0xfb]), "rdpid ebx");
}

/// A machine file turns it on by name, beside the `RDTSCP` it needs.
#[test]
fn the_rdpid_property_needs_rdtscp() {
    let cpu = X86::from_props(
        &Props::new()
            .with("variant", "x86-64")
            .with("level", "v3")
            .with("rdpid", true),
    )
    .expect("v3 has RDTSCP");
    assert!(cpu.config().features.rdpid);
    assert!(
        X86::from_props(&Props::new().with("variant", "x86-64").with("rdpid", true),).is_err(),
        "the v1 preset has no RDTSCP, so no IA32_TSC_AUX to read"
    );
}
