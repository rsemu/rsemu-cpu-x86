//! What a user-mode host running x86-64 and i386 Linux programs needs of the
//! core beyond what it already had, one section per gap.
//!
//! Reference results are the *Intel SDM*'s, and where it leaves a choice,
//! what an x86-64 part did when the same bytes ran natively (each such
//! measurement says so where it is used).

use super::*;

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
