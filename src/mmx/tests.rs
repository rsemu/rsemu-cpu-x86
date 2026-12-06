use super::*;

#[test]
fn a_pack_puts_the_source_in_the_upper_half() {
    // Words [0x0100, 0xff80, 0x0005, 0x7fff] and [-1, 0, 0x8000, 1]:
    // signed saturation to bytes, destination first.
    let dst = 0x7fff_0005_ff80_0100;
    let src = 0x0001_8000_0000_ffff;
    assert_eq!(lanes(Op::PACKSSWB, dst, src), 0x0180_00ff_7f05_807f);
    assert_eq!(lanes(Op::PACKUSWB, dst, src), 0x0100_0000_ff05_00ff);
}

#[test]
fn a_high_unpack_interleaves_the_upper_half_of_a_quadword() {
    let a = 0x8786_8584_8382_8180;
    let b = 0x9796_9594_9392_9190;
    assert_eq!(lanes(Op::PUNPCKHBW, a, b), 0x9787_9686_9585_9484);
    assert_eq!(lanes(Op::PUNPCKLBW, a, b), 0x9383_9282_9181_9080);
    assert_eq!(lanes(Op::PUNPCKHWD, a, b), 0x9796_8786_9594_8584);
    assert_eq!(lanes(Op::PUNPCKHDQ, a, b), 0x9796_9594_8786_8584);
}

#[test]
fn psadbw_on_a_quadword_is_one_sum_in_the_low_word() {
    let a = 0x0000_0000_0000_00ff;
    let b = 0x0101_0101_0101_0100;
    assert_eq!(lanes(Op::PSADBW, a, b), 0xff + 7);
}
