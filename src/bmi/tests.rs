use super::*;

#[test]
fn pdep_and_pext_deposit_and_gather_in_order() {
    // The *Intel SDM* volume 2 `PEXT` figure's shape, checked by hand:
    // the mask's set nibbles pick 0x1, 0x2, 0x5, 0x6, 0x7 out of
    // 0x12345678 and pack them low.
    assert_eq!(pext(0x1234_5678, 0xff00_fff0), 0x1_2567);
    assert_eq!(pdep(0x1_2567, 0xff00_fff0), 0x1200_5670);
    // A dense mask is the identity on the bits it covers; an empty one
    // gives nothing.
    assert_eq!(pext(0xdead_beef, u64::MAX), 0xdead_beef);
    assert_eq!(pdep(0xdead_beef, u64::MAX), 0xdead_beef);
    assert_eq!(pext(u64::MAX, 0), 0);
    assert_eq!(pdep(u64::MAX, 0), 0);
    // Sparse: every other bit.
    assert_eq!(pdep(0b1011, 0b0101_0101), 0b0100_0101);
    assert_eq!(pext(0b0100_0101, 0b0101_0101), 0b1011);
    // The top bit of a 64-bit mask.
    assert_eq!(pdep(1, 1 << 63), 1 << 63);
    assert_eq!(pext(1 << 63, 1 << 63), 1);
    // The two invert one another on the mask's bits.
    for (src, mask) in [
        (0x0123_4567_89ab_cdef, 0xf0f0_0ff0_1234_8001u64),
        (!0, 0x8421),
    ] {
        assert_eq!(
            pext(pdep(src, mask), mask),
            src & ((1 << mask.count_ones()) - 1)
        );
    }
}

#[test]
fn bextr_cuts_at_the_width_and_reads_eight_bit_fields() {
    // start 4, length 8.
    assert_eq!(bextr(0x1234_5678, 0x0804, 32), 0x67);
    // Length zero, start past the width, start exactly at it.
    assert_eq!(bextr(0x1234_5678, 0x0004, 32), 0);
    assert_eq!(bextr(u64::MAX, 0x0840, 64), 0);
    assert_eq!(bextr(0xffff_ffff, 0x0820, 32), 0);
    // A field that runs off the top stops there.
    assert_eq!(bextr(0xf000_0000, 0xff1c, 32), 0xf);
    assert_eq!(bextr(u64::MAX, 0xff00, 64), u64::MAX);
    // Bits above 15 of the control are not part of it.
    assert_eq!(bextr(0xff, 0xdead_0000_0404, 64), 0xf);
}

#[test]
fn bzhi_keeps_the_bits_below_the_index() {
    assert_eq!(bzhi(0xffff_ffff, 4, 32), (0xf, false));
    assert_eq!(bzhi(0xffff_ffff, 0, 32), (0, false));
    assert_eq!(bzhi(0xffff_ffff, 31, 32), (0x7fff_ffff, false));
    // At or past the width: the source whole, and `CF`.
    assert_eq!(bzhi(0xffff_ffff, 32, 32), (0xffff_ffff, true));
    assert_eq!(bzhi(u64::MAX, 64, 64), (u64::MAX, true));
    assert_eq!(bzhi(u64::MAX, 63, 64), (u64::MAX >> 1, false));
    // Only the low byte of the index counts: 0x104 is 4.
    assert_eq!(bzhi(0xff, 0x104, 32), (0xf, false));
}

#[test]
fn rotate_right_stays_inside_the_operand() {
    assert_eq!(rotate_right(0x1, 1, 32), 0x8000_0000);
    assert_eq!(rotate_right(0x1, 1, 64), 1 << 63);
    assert_eq!(rotate_right(0x1234_5678, 8, 32), 0x7812_3456);
}
