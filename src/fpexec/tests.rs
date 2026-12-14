use super::*;
use crate::testkit::{Pc, at};

/// Every row was read back from `MXCSR` on an x86 host after the one
/// instruction named, all exceptions masked — see [`operand_flags`].
#[test]
fn a_comparison_with_a_nan_does_not_report_a_denormal_operand() {
    let env = Env::X86_SSE;
    let den = 1u64;
    let one = 0x3ff0_0000_0000_0000u64;
    let qnan = 0x7ff8_0000_0000_0000u64;
    let snan = 0x7ff0_0000_0000_0001u64;
    let (none, ie, de) = (Flags::NONE, Flags::INVALID, Flags::DENORMAL);
    // UCOMISD
    assert_eq!(ordered_pair::<B64>(qnan, den, false, env).1, none);
    assert_eq!(ordered_pair::<B64>(den, qnan, false, env).1, none);
    assert_eq!(ordered_pair::<B64>(snan, den, false, env).1, ie);
    assert_eq!(ordered_pair::<B64>(one, den, false, env).1, de);
    // COMISD
    assert_eq!(ordered_pair::<B64>(qnan, den, true, env).1, ie);
    assert_eq!(ordered_pair::<B64>(one, den, true, env).1, de);
    // CMPEQSD, CMPLTSD, CMPUNORDSD
    assert_eq!(predicate::<B64>(qnan, den, 0, env), (false, none));
    assert_eq!(predicate::<B64>(qnan, den, 1, env), (false, ie));
    assert_eq!(predicate::<B64>(snan, den, 1, env), (false, ie));
    assert_eq!(predicate::<B64>(den, qnan, 3, env), (true, none));
    assert_eq!(predicate::<B64>(one, den, 0, env), (false, de));
    // UCOMISS, CMPEQSS
    assert_eq!(ordered_pair::<B32>(0x7fc0_0000, 1, false, env).1, none);
    assert_eq!(predicate::<B32>(0x7fc0_0000, 1, 0, env), (false, none));
}

#[test]
fn x87_faddp_reports_the_rounded_significand_in_fnstsw() {
    let pc = Pc::new(crate::Variant::X86_64);
    pc.start_protected();
    // At 1.0 the last place is 2^-63. The addend is three quarters
    // of that, so nearest-even rounds the sum to the next larger value.
    pc.write(0xb000, &0x3bf8_0000_0000_0000u64.to_le_bytes());
    pc.write(
        at::CODE0,
        &[
            0xdb, 0xe3, 0xd9, 0xe8, // fninit, fld1
            0xdd, 0x05, 0, 0xb0, 0, 0, // fld m64fp
            0xde, 0xc1, 0xdf, 0xe0, 0xf4, // faddp, fnstsw ax, hlt
        ],
    );
    assert!(pc.run(10) < 10);
    assert_eq!(pc.regs().rax as u16, 0x3a20);
    assert_eq!(pc.cpu.x87().raw(0), F80::new(0x3fff, (1 << 63) + 1));
}

#[test]
fn x87_fdivr_reports_magnitude_for_both_signs_at_each_precision() {
    let pc = Pc::new(crate::Variant::X86_64);
    pc.write(at::CODE0, &[0xd8, 0xf9]); // fdivr st(0), st(1)
    for precision in [Precision::Extended, Precision::Double, Precision::Single] {
        for sign in [0, 0x8000] {
            // 1/3 repeats 10 in binary. A tie is impossible, and only the
            // 53-bit significand drops a zero as its first discarded bit.
            for (rc, up) in [
                (0, precision != Precision::Double),
                (1, sign != 0),
                (2, sign == 0),
                (3, false),
            ] {
                pc.start_protected();
                let mut x = X87::new();
                x.control = (cw::RESET & !cw::PC)
                    | (precision.pc() as u16) << cw::PC_SHIFT
                    | rc << cw::RC_SHIFT;
                x.set(0, F80::new(0x4000, 3 << 62)); // 3
                x.set(1, F80::new(0x3fff | sign, 1 << 63)); // ±1
                if !up {
                    x.status |= sw::C1;
                }
                pc.cpu.set_x87(x);
                pc.cpu.step();
                let got = pc.cpu.x87();
                assert_eq!(got.raw(0).sign_exp, 0x3ffd | sign);
                assert_eq!(got.status & sw::PE, sw::PE);
                assert_eq!(
                    got.status & sw::C1 != 0,
                    up,
                    "{precision:?}, sign={sign}, rc={rc}"
                );
            }
        }
    }
}

#[test]
fn x87_c1_is_replaced_by_each_arithmetic_result_even_when_pe_sticks() {
    let pc = Pc::new(crate::Variant::X86_64);
    pc.start_protected();
    pc.write32(0xb000, 1);
    pc.write(
        at::CODE0,
        &[
            0xda, 0x3d, 0, 0xb0, 0, 0, // fidivr m32int, 1/3
            0xd8, 0xc0, // fadd st(0), st(0), exact
        ],
    );
    let mut x = X87::new();
    x.set(0, F80::new(0x4000, 3 << 62));
    pc.cpu.set_x87(x);
    pc.cpu.step();
    assert_eq!(pc.cpu.x87().status, sw::PE | sw::C1);
    pc.cpu.step();
    assert_eq!(pc.cpu.x87().status, sw::PE);
}

#[test]
fn x87_arithmetic_commits_the_result_before_an_unmasked_precision_fault() {
    let pc = Pc::new(crate::Variant::X86_64);
    pc.start_protected();
    pc.write(at::CODE0, &[0xde, 0xc1]); // faddp
    let mut x = X87::new();
    x.control &= !cw::PM;
    x.set_top(6);
    x.set(0, F80::new(0x3fff - 64, 3 << 62));
    x.set(1, konst::ONE);
    pc.cpu.set_x87(x);
    pc.cpu.step();
    let got = pc.cpu.x87();
    assert_eq!(got.status, 0xbaa0, "TOP=7, busy, pending, precision, C1");
    assert_eq!(got.raw(0), F80::new(0x3fff, (1 << 63) + 1));
}

#[test]
fn x87_fscale_distinguishes_infinite_from_overflowing_finite_exponents() {
    let pc = Pc::new(crate::Variant::X86_64);
    pc.write(at::CODE0, &[0xd9, 0xfd]); // fscale
    let neg_inf = F80::new(0xffff, 1 << 63);
    let tiny = F80::new(0, 1);
    for (a, b, result, status) in [
        (
            konst::ONE,
            F80::MAX_FINITE,
            F80::INFINITY,
            sw::OE | sw::PE | sw::C1,
        ),
        (konst::ONE, F80::INFINITY, F80::INFINITY, 0),
        (konst::ONE, neg_inf, F80::ZERO, 0),
        (F80::ZERO, F80::INFINITY, F80::INDEFINITE, sw::IE),
        (F80::INFINITY, neg_inf, F80::INDEFINITE, sw::IE),
        (konst::ONE, tiny, konst::ONE, sw::DE),
        (konst::ONE, F80::new(0, 1 << 63), konst::ONE, sw::DE),
        (F80::INDEFINITE, tiny, F80::INDEFINITE, 0),
    ] {
        pc.start_protected();
        let mut x = X87::new();
        x.set(0, a);
        x.set(1, b);
        x.status |= sw::C1;
        pc.cpu.set_x87(x);
        pc.cpu.step();
        let got = pc.cpu.x87();
        assert_eq!(got.status, status, "{a:?} scaled by {b:?}");
        assert_eq!(got.raw(0), result);
    }
}
