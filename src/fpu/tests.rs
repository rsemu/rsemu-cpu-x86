use super::*;

#[test]
fn a_fresh_stack_is_entirely_empty() {
    // SDM volume 1 §8.1.5: `FNINIT` leaves the tag word all ones, which is
    // eight empty registers — not eight zeros.
    let f = X87::new();
    assert_eq!(f.tag, 0xffff);
    for i in 0..8 {
        assert_eq!(f.tag_at(i), Tag::Empty);
        assert!(!f.occupied(i));
    }
    assert_eq!(f.control, 0x037f);
    assert_eq!(f.top(), 0);
}

#[test]
fn st_i_rotates_with_top() {
    // §8.1.7: ST(i) is physical register (TOP + i) mod 8.
    let mut f = X87::new();
    f.set_top(5);
    assert_eq!(f.phys(0), 5);
    assert_eq!(f.phys(3), 0);
    assert_eq!(f.phys(4), 1);
}

#[test]
fn a_zero_tags_as_zero_and_a_nan_as_special() {
    let mut f = X87::new();
    f.set(0, F80::ZERO);
    assert_eq!(f.tag_at(f.phys(0)), Tag::Zero);
    f.set(0, F80::INDEFINITE);
    assert_eq!(f.tag_at(f.phys(0)), Tag::Special);
    f.set(0, F80::new(0x3fff, 1 << 63));
    assert_eq!(f.tag_at(f.phys(0)), Tag::Valid);
}

#[test]
fn pop_frees_the_register_it_leaves_behind() {
    let mut f = X87::new();
    f.dec_top();
    f.set(0, F80::ZERO);
    let was = f.phys(0);
    f.pop();
    assert_eq!(f.tag_at(was), Tag::Empty);
    assert_eq!(f.top(), 0);
}

#[test]
fn incstp_is_not_a_pop() {
    // SDM volume 2, `FINCSTP`: "this instruction does not change the tag
    // word" — the register it steps over stays occupied.
    let mut f = X87::new();
    f.dec_top();
    f.set(0, F80::ZERO);
    let was = f.phys(0);
    f.inc_top();
    assert_eq!(f.tag_at(was), Tag::Zero);
}

#[test]
fn a_masked_exception_is_sticky_and_does_not_summarise() {
    let mut f = X87::new();
    assert!(!f.raise(Flags::INVALID | Flags::INEXACT));
    assert_eq!(f.status & sw::EXCEPTIONS, sw::IE | sw::PE);
    assert_eq!(f.status & sw::ES, 0);
    assert!(!f.pending());
}

#[test]
fn an_unmasked_exception_sets_the_summary_and_the_busy_bit() {
    let mut f = X87::new();
    f.control &= !cw::IM;
    assert!(f.raise(Flags::INVALID));
    assert!(f.pending());
    assert_ne!(f.status & sw::B, 0);
    f.clear_exceptions();
    assert!(!f.pending());
    assert_eq!(f.status & sw::B, 0);
}

#[test]
fn a_stack_fault_says_which_direction_it_was() {
    // §8.5.1.1: C1 is set for an overflow and cleared for an underflow.
    let mut f = X87::new();
    f.stack_fault(true);
    assert_ne!(f.status & sw::C1, 0);
    assert_ne!(f.status & sw::SF, 0);
    f.status &= !(sw::C1 | sw::SF);
    f.stack_fault(false);
    assert_eq!(f.status & sw::C1, 0);
    assert_ne!(f.status & sw::SF, 0);
}

#[test]
fn precision_control_selects_the_three_precisions() {
    // §8.1.5.2. The reserved encoding 01 is a documented choice rather
    // than a measurement — see `X87::precision`.
    let mut f = X87::new();
    for (bits, want) in [
        (0u16, Precision::Single),
        (1, Precision::Extended),
        (2, Precision::Double),
        (3, Precision::Extended),
    ] {
        f.control = (f.control & !cw::PC) | (bits << cw::PC_SHIFT);
        assert_eq!(f.precision(), want, "PC = {bits:02b}");
    }
}

#[test]
fn rounding_control_maps_onto_the_four_directions() {
    let mut f = X87::new();
    for (bits, want) in [
        (0u16, Round::TiesEven),
        (1, Round::TowardNegative),
        (2, Round::TowardPositive),
        (3, Round::TowardZero),
    ] {
        f.control = (f.control & !cw::RC) | (bits << cw::RC_SHIFT);
        assert_eq!(f.round(), want);
        assert_eq!(f.env().round, want);
    }
}

#[test]
fn the_abridged_tag_word_round_trips_through_a_save() {
    // `TOP` is 6, so a physical-indexed abridgement and a stack-relative
    // one disagree — which is what makes this a test of the convention
    // rather than of the bit twiddling. The bits are physical and the
    // images are stack-ordered, exactly as `FNSAVE` pairs them.
    let mut f = X87::new();
    f.dec_top();
    f.set(0, F80::ZERO);
    f.dec_top();
    f.set(0, F80::INDEFINITE);
    assert_eq!(f.top(), 6);
    let bits = f.abridged_tag();
    assert_eq!(bits, 0b1100_0000, "R6 and R7 are occupied, not R0 and R1");

    // Restore the way `FXRSTOR` does: the eight images in `ST(i)` order
    // through the restored `TOP`, then the tags.
    let images: [F80; 8] = ::core::array::from_fn(|i| f.raw(i as u8));
    let mut g = X87::new();
    g.set_top(f.top());
    for (i, value) in images.into_iter().enumerate() {
        let p = g.phys(i as u8);
        g.regs[p as usize] = value;
    }
    g.set_abridged_tag(bits);
    assert_eq!(g.tag, f.tag);
    assert_eq!(g.regs, f.regs);
}

#[test]
fn a_denormal_tags_special_and_so_does_a_pseudo_denormal() {
    // §8.1.7: `Special` is "invalid, infinity **or denormal**", so a
    // subnormal does not tag `Valid` however ordinary a value it is. A
    // pseudo-denormal — exponent field zero with the integer bit set —
    // tags `Special` too, even though it encodes a normal number: the tag
    // describes the bits.
    let mut f = X87::new();
    f.set(0, F80::new(0, 1));
    assert_eq!(f.tag_at(f.phys(0)), Tag::Special, "the smallest subnormal");
    f.set(0, F80::new(0, 1 << 63));
    assert_eq!(f.tag_at(f.phys(0)), Tag::Special, "a pseudo-denormal");
    // An unnormal: a non-zero exponent with the integer bit clear.
    f.set(0, F80::new(0x4000, 1));
    assert_eq!(f.tag_at(f.phys(0)), Tag::Special, "an unnormal");
    f.set(0, F80::new(0x4000, 1 << 63));
    assert_eq!(f.tag_at(f.phys(0)), Tag::Valid, "and an ordinary 2.0");
}

#[test]
fn an_unmasked_sse_exception_still_records_which_one_it_was() {
    // `#XM` carries no error code, so `MXCSR` is the only way the handler
    // can tell an overflow from a divide by zero (§11.5.3). A flag left
    // clear here reads as "spurious" and the guest spins.
    let mut s = Sse::new();
    s.mxcsr &= !mxcsr::ZM;
    assert!(s.raise(Flags::DIV_BY_ZERO));
    assert_ne!(s.mxcsr & mxcsr::ZE, 0, "the cause is legible");
    // And the classification a handler performs — unmasked flags that are
    // set — names exactly that exception.
    let cause = (!s.mxcsr >> mxcsr::MASK_SHIFT) & s.mxcsr & mxcsr::EXCEPTIONS;
    assert_eq!(cause, mxcsr::ZE);
}

#[test]
fn mxcsr_resets_with_everything_masked() {
    let s = Sse::new();
    assert_eq!(s.mxcsr, 0x1f80);
    assert_eq!(s.round(), Round::TiesEven);
    assert_eq!(s.unmasked(), 0);
}

#[test]
fn mxcsr_flush_and_denormal_bits_reach_the_environment() {
    let mut s = Sse::new();
    s.mxcsr |= mxcsr::FTZ | mxcsr::DAZ;
    let env = s.env();
    assert!(env.flush_outputs);
    assert!(env.subnormal_inputs.flushes());
    assert!(!env.subnormal_inputs.reports());
}

#[test]
fn a_masked_sse_exception_is_recorded_and_does_not_fault() {
    let mut s = Sse::new();
    assert!(!s.raise(Flags::INEXACT));
    assert_ne!(s.mxcsr & mxcsr::PE, 0);
    assert_eq!(s.unmasked(), 0);
}

#[test]
fn a_scalar_write_leaves_the_high_half_alone() {
    let mut s = Sse::new();
    s.set(1, [0x1111_1111_1111_1111, 0x2222_2222_2222_2222]);
    s.set_low(1, 0xdead);
    assert_eq!(s.get(1), [0xdead, 0x2222_2222_2222_2222]);
}
