//! What a user-mode host running x86-64 and i386 Linux programs needs of the
//! core beyond what it already had, one section per gap.
//!
//! Reference results are the *Intel SDM*'s, and where it leaves a choice,
//! what an x86-64 part did when the same bytes ran natively (each such
//! measurement says so where it is used).

use super::long_mode::{la, run64_on};
use super::*;
use crate::cpu::x86::prot::cr4;

/// `#UD`.
const UD: u64 = 6;

// ---- Group 15 under a mandatory prefix --------------------------------------

/// Every group-15 form with a `66`, `F2` or `F3` in front decodes as
/// undefined, and `REX.W` — not a mandatory prefix — changes nothing.
///
/// Against what an x86-64 part did with the same bytes, run natively on the
/// host this was written on: every prefixed memory form but `66 /6` and
/// `66 /7` (`CLWB` and `CLFLUSHOPT`, which it has and this core does not)
/// raised `SIGILL` and wrote nothing, as did every prefixed fence.
#[test]
fn group_15_with_a_mandatory_prefix_is_not_the_unprefixed_instruction() {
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
    let unprefixed = [
        Op::FXSAVE,
        Op::FXRSTOR,
        Op::LDMXCSR,
        Op::STMXCSR,
        Op::XSAVE,
        Op::XRSTOR,
        Op::XSAVEOPT,
        Op::UD,
    ];
    for (ext, want) in unprefixed.into_iter().enumerate() {
        let modrm = (ext as u8) << 3;
        assert_eq!(decode(&[0x0f, 0xae, modrm]), want, "NP /{ext}");
        assert_eq!(decode(&[0x48, 0x0f, 0xae, modrm]), want, "REX.W /{ext}");
        for prefix in [0x66, 0xf3, 0xf2] {
            assert_eq!(
                decode(&[prefix, 0x0f, 0xae, modrm]),
                Op::UD,
                "{prefix:02x} /{ext}"
            );
            assert_eq!(
                decode(&[prefix, 0x0f, 0xae, 0xc0 | modrm]),
                Op::UD,
                "{prefix:02x} reg /{ext}"
            );
        }
    }
    assert_eq!(decode(&[0x0f, 0xae, 0xf0]), Op::MFENCE);
}

/// `66 0F AE /6` is `CLWB`, which this core does not have: `#UD`, and not
/// the 512-byte-and-more `XSAVEOPT` store it used to be decoded as.
#[test]
fn clwb_is_not_xsaveopt() {
    let pc = Pc::with_features(Variant::X86_64, Features::X86_64_V3);
    for i in 0..1024 {
        pc.write(la::MARK + i, &[0x5a]);
    }
    pc.idt64(UD, 0x18, la::HANDLER);
    pc.write(la::HANDLER, &[0xf4]);
    // mov rax, MARK ; clwb [rax] ; hlt
    let mut code = alloc::vec![0x48, 0xb8];
    code.extend_from_slice(&la::MARK.to_le_bytes());
    code.extend_from_slice(&[0x66, 0x0f, 0xae, 0x30, 0xf4]);
    let pc = run64_on(pc, cr4::OSFXSR | cr4::OSXSAVE, &code);
    assert_eq!(pc.regs().rip, la::HANDLER + 1, "#UD");
    assert!(
        (0..1024).all(|i| pc.ram.read_u8(la::MARK + i).unwrap() == 0x5a),
        "nothing was stored"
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
