use super::*;

/// A handful of exact single-precision constants.
const ONE: u64 = 0x3f80_0000;
const TWO: u64 = 0x4000_0000;
const THREE: u64 = 0x4040_0000;
const FOUR: u64 = 0x4080_0000;
const FIVE: u64 = 0x40a0_0000;
const SEVEN: u64 = 0x40e0_0000;
const MINUS_ONE: u64 = 0xbf80_0000;

#[test]
fn haddps_pairs_the_destination_then_the_source() {
    // d = [1, 2, 3, 4], s = [1, 4, 3, 4]: [3, 7, 5, 7].
    let d = of_singles([ONE, TWO, THREE, FOUR]);
    let s = of_singles([ONE, FOUR, THREE, FOUR]);
    let (out, flags) = horizontal(Op::HADDPS, d, s, Env::X86_SSE);
    assert_eq!(out, of_singles([THREE, SEVEN, FIVE, SEVEN]));
    assert_eq!(flags, Flags::NONE);
    // HSUBPS is the even lane minus the odd: [-1, -1, -3, -1].
    let (out, _) = horizontal(Op::HSUBPS, d, s, Env::X86_SSE);
    assert_eq!(singles(out), [MINUS_ONE, MINUS_ONE, 0xc040_0000, MINUS_ONE]);
}

#[test]
fn addsub_subtracts_the_even_lanes_and_adds_the_odd() {
    let d = of_singles([FOUR, FOUR, FOUR, FOUR]);
    let s = of_singles([ONE, ONE, ONE, ONE]);
    let (out, _) = horizontal(Op::ADDSUBPS, d, s, Env::X86_SSE);
    assert_eq!(out, of_singles([THREE, FIVE, THREE, FIVE]));
    // The doubles: 4 - 1 and 4 + 1.
    let d = [0x4010_0000_0000_0000, 0x4010_0000_0000_0000];
    let s = [0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000];
    let (out, _) = horizontal(Op::ADDSUBPD, d, s, Env::X86_SSE);
    assert_eq!(out, [0x4008_0000_0000_0000, 0x4014_0000_0000_0000]);
    // HADDPD: 4 + 4 in the low lane, 1 + 1 in the high.
    let (out, _) = horizontal(Op::HADDPD, d, s, Env::X86_SSE);
    assert_eq!(out, [0x4020_0000_0000_0000, 0x4000_0000_0000_0000]);
    let (out, _) = horizontal(Op::HSUBPD, d, s, Env::X86_SSE);
    assert_eq!(out, [0, 0]);
}

#[test]
fn pshufb_indexes_with_four_bits_or_three_and_zeroes_on_bit_seven() {
    let table = [0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908];
    // Reverse the bytes, but zero byte 1 (bit 7 of its control) and
    // index 0x1f in byte 15, which an XMM register reads as 0x0f.
    let ctl = of_bytes([
        0x0f, 0x80, 0x0d, 0x0c, 0x0b, 0x0a, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        0x1f,
    ]);
    let out = bytes(ssse3(Op::PSHUFB, table, ctl, 16, 0));
    assert_eq!(out, [15, 0, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 15]);
    // On an MM register the index is three bits: 0x0f reads byte 7.
    let out = bytes(ssse3(Op::PSHUFB, table, ctl, 8, 0));
    assert_eq!(&out[..8], &[7, 0, 5, 4, 3, 2, 1, 0]);
    assert_eq!(&out[8..], &[0; 8]);
}

#[test]
fn palignr_shifts_the_concatenation_with_the_source_low() {
    let d = [0x1716_1514_1312_1110, 0x1f1e_1d1c_1b1a_1918];
    let s = [0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908];
    // Shift 4: source bytes 4..15, then destination bytes 0..3.
    let out = bytes(ssse3(Op::PALIGNR, d, s, 16, 4));
    let want: [u8; 16] = ::core::array::from_fn(|i| {
        let k = i + 4;
        if k < 16 {
            k as u8
        } else {
            0x10 + (k - 16) as u8
        }
    });
    assert_eq!(out, want);
    // 16 is the destination alone; 32 and over is zero.
    assert_eq!(ssse3(Op::PALIGNR, d, s, 16, 16), d);
    assert_eq!(ssse3(Op::PALIGNR, d, s, 16, 24)[1], 0);
    assert_eq!(ssse3(Op::PALIGNR, d, s, 16, 32), [0, 0]);
    // MM: the concatenation is sixteen bytes; shift 3.
    let out = ssse3(Op::PALIGNR, d, s, 8, 3)[0];
    assert_eq!(out, 0x1211_1007_0605_0403);
}

#[test]
fn the_horizontal_word_operations_pair_destination_then_source() {
    let d = of_words([1, 2, 3, 4, 0x7fff, 1, -0x8000, 1]);
    let s = of_words([10, 20, 30, 40, 50, 60, 70, 80]);
    assert_eq!(
        words(ssse3(Op::PHADDW, d, s, 16, 0)),
        [3, 7, -0x8000, -0x7fff, 30, 70, 110, 150]
    );
    assert_eq!(
        words(ssse3(Op::PHADDSW, d, s, 16, 0)),
        [3, 7, 0x7fff, -0x7fff, 30, 70, 110, 150]
    );
    assert_eq!(
        words(ssse3(Op::PHSUBSW, d, s, 16, 0)),
        [-1, -1, 0x7ffe, -0x8000, -10, -10, -10, -10]
    );
    // On MM operands: two pairs from each, d = [1, 2, 3, 4].
    assert_eq!(
        words(ssse3(Op::PHSUBW, d, s, 8, 0)),
        [-1, -1, -10, -10, 0, 0, 0, 0]
    );
    let d = of_dwords([1, 2, 3, 4]);
    let s = of_dwords([5, 7, 11, 13]);
    assert_eq!(dwords(ssse3(Op::PHADDD, d, s, 16, 0)), [3, 7, 12, 24]);
    assert_eq!(dwords(ssse3(Op::PHSUBD, d, s, 8, 0)), [-1, -2, 0, 0]);
}

#[test]
fn pmaddubsw_is_unsigned_times_signed_with_saturation() {
    // 255 * 127 + 255 * 127 = 64770, which saturates to 32767; and
    // 200 * -1 + 3 * 2 = -194.
    let mut d = [0u8; 16];
    let mut s = [0u8; 16];
    d[..4].copy_from_slice(&[255, 255, 200, 3]);
    s[..4].copy_from_slice(&[127, 127, 0xff, 2]);
    let out = words(ssse3(Op::PMADDUBSW, of_bytes(d), of_bytes(s), 16, 0));
    assert_eq!(&out[..2], &[0x7fff, -194]);
}

#[test]
fn pmulhrsw_rounds_the_scaled_product() {
    // 0x4000 * 0x4000 = 2^28; >> 14 = 2^14; + 1; >> 1 = 0x2000.
    // -0x8000 * -0x8000 = 2^30 comes out as 0x8000 — the one case that
    // overflows a word, and it wraps to -0x8000.
    // 3 * 0x4000 = 0xc000; >> 14 = 3; + 1 = 4; >> 1 = 2. And -3 gives
    // -0xc000 >> 14 = -3; + 1 = -2; >> 1 = -1.
    let d = of_words([0x4000, -0x8000, 3, -3, 0, 0, 0, 0]);
    let s = of_words([0x4000, -0x8000, 0x4000, 0x4000, 0, 0, 0, 0]);
    assert_eq!(
        words(ssse3(Op::PMULHRSW, d, s, 16, 0)),
        [0x2000, -0x8000, 2, -1, 0, 0, 0, 0]
    );
}

#[test]
fn psign_and_pabs_follow_the_sign_of_the_source() {
    let d = of_bytes([5; 16]);
    let mut s = [0u8; 16];
    s[..3].copy_from_slice(&[0xff, 0, 1]);
    let out = bytes(ssse3(Op::PSIGNB, d, of_bytes(s), 16, 0));
    assert_eq!(&out[..3], &[0xfb, 0, 5]);
    // -128 has no positive counterpart: its absolute value is 0x80,
    // read unsigned.
    let mut s = [0u8; 16];
    s[..3].copy_from_slice(&[0x80, 0xff, 1]);
    assert_eq!(
        &bytes(ssse3(Op::PABSB, d, of_bytes(s), 16, 0))[..3],
        &[0x80, 1, 1]
    );
    let s = of_dwords([i32::MIN, -7, 7, 0]);
    assert_eq!(
        ssse3(Op::PABSD, d, s, 16, 0),
        of_dwords([i32::MIN, 7, 7, 0])
    );
    assert_eq!(
        dwords(ssse3(Op::PSIGND, of_dwords([9, 9, 9, 9]), s, 16, 0)),
        [-9, -9, 9, 0]
    );
}

#[test]
fn the_widening_moves_extend_exactly_the_lanes_they_read() {
    let src = 0x8877_6655_4433_2211;
    // Bytes 0x11, 0x22, ... widened to words: positive, so the same
    // either way, until 0x88, which is negative.
    assert_eq!(
        words(widen(src, 1, 2, true)),
        [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, -0x78]
    );
    assert_eq!(words(widen(src, 1, 2, false))[7], 0x88);
    // Two words of 0xfffe, 0x8001 sign-extended to quadwords.
    assert_eq!(
        widen(0x8001_fffe, 2, 8, true),
        [0xffff_ffff_ffff_fffe, 0xffff_ffff_ffff_8001]
    );
    assert_eq!(widen(0x8001_fffe, 2, 8, false), [0xfffe, 0x8001]);
    // Two bytes to quadwords reads only two bytes.
    assert_eq!(widen(0xffff_ff80, 1, 8, true), [u64::MAX - 0x7f, u64::MAX]);
    assert_eq!(
        widen(0x8000_0000_7fff_ffff, 4, 8, true),
        [0x7fff_ffff, 0xffff_ffff_8000_0000]
    );
}

#[test]
fn the_integer_gaps_sse2_left() {
    let none = [0, 0];
    // PACKUSDW saturates signed doublewords to unsigned words.
    let d = of_dwords([-1, 0x1_0000, 0x1234, 0xffff]);
    let s = of_dwords([i32::MIN, i32::MAX, 0, 1]);
    assert_eq!(
        words(sse41(Op::PACKUSDW, d, s, none, 0)).map(|w| w as u16),
        [0, 0xffff, 0x1234, 0xffff, 0, 0xffff, 0, 1]
    );
    // PMULDQ: the even signed doublewords, to quadwords.
    let d = of_dwords([-2, 99, 3, 99]);
    let s = of_dwords([5, 99, -7, 99]);
    assert_eq!(
        sse41(Op::PMULDQ, d, s, none, 0),
        [-10i64 as u64, -21i64 as u64]
    );
    assert_eq!(
        dwords(sse41(Op::PMULLD, d, s, none, 0)),
        [-10, 9801, -21, 9801]
    );
    // The four new widths of minimum and maximum.
    let d = of_dwords([-1, 5, 0, 7]);
    let s = of_dwords([1, -5, 0, 8]);
    assert_eq!(dwords(sse41(Op::PMINSD, d, s, none, 0)), [-1, -5, 0, 7]);
    assert_eq!(dwords(sse41(Op::PMAXUD, d, s, none, 0)), [-1, -5, 0, 8]);
    assert_eq!(dwords(sse41(Op::PMINUD, d, s, none, 0)), [1, 5, 0, 7]);
    let d = of_words([-1, 2, 0, 0, 0, 0, 0, 0]);
    let s = of_words([1, -2, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&words(sse41(Op::PMINUW, d, s, none, 0))[..2], &[1, 2]);
    assert_eq!(&words(sse41(Op::PMAXUW, d, s, none, 0))[..2], &[-1, -2]);
    // PCMPEQQ.
    assert_eq!(sse41(Op::PCMPEQQ, [1, 2], [1, 3], none, 0), [u64::MAX, 0]);
}

#[test]
fn phminposuw_finds_the_first_smallest_word() {
    let s = of_words([5, 3, 9, 3, -1, 7, 8, 4]);
    // 3 at index 1 beats the 3 at index 3; -1 is 0xffff, the largest.
    assert_eq!(sse41(Op::PHMINPOSUW, [!0, !0], s, [0, 0], 0), [0x1_0003, 0]);
}

#[test]
fn mpsadbw_slides_the_destination_block_against_a_fixed_source_one() {
    let d = of_bytes(::core::array::from_fn(|i| i as u8));
    let s = of_bytes([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    // imm 0: |i + j - 0| summed over j = 4i + 6.
    let want: [i16; 8] = ::core::array::from_fn(|i| 4 * i as i16 + 6);
    assert_eq!(words(sse41(Op::MPSADBW, d, s, [0, 0], 0)), want);
    // imm 0b101: the destination from byte 4, the source block from
    // byte 4 (all ones): |4 + i + j - 1| summed = 4i + 18.
    let want: [i16; 8] = ::core::array::from_fn(|i| 4 * i as i16 + 18);
    assert_eq!(words(sse41(Op::MPSADBW, d, s, [0, 0], 0b101)), want);
}

#[test]
fn the_blends_select_by_immediate_or_by_xmm0s_signs() {
    let d = [0x1111_1111_1111_1111, 0x2222_2222_2222_2222];
    let s = [0xaaaa_aaaa_aaaa_aaaa, 0xbbbb_bbbb_bbbb_bbbb];
    assert_eq!(sse41(Op::BLENDPD, d, s, [0, 0], 0b10), [d[0], s[1]]);
    assert_eq!(
        sse41(Op::BLENDPS, d, s, [0, 0], 0b0110),
        [0xaaaa_aaaa_1111_1111, 0x2222_2222_bbbb_bbbb]
    );
    assert_eq!(
        sse41(Op::PBLENDW, d, s, [0, 0], 0b1000_0001),
        [0x1111_1111_1111_aaaa, 0xbbbb_2222_2222_2222]
    );
    // Variable: only the top bit of each mask lane counts.
    let mask = [0x0000_0000_8000_007f, 0x8000_0000_0000_0000];
    assert_eq!(
        sse41(Op::PBLENDVB, d, s, mask, 0),
        [0x1111_1111_aa11_1111, 0xbb22_2222_2222_2222]
    );
    assert_eq!(
        sse41(Op::BLENDVPS, d, s, mask, 0),
        [0x1111_1111_aaaa_aaaa, 0xbbbb_bbbb_2222_2222]
    );
    assert_eq!(sse41(Op::BLENDVPD, d, s, mask, 0), [d[0], s[1]]);
}

#[test]
fn the_rounds_take_their_mode_from_the_immediate_or_from_mxcsr() {
    // 2.5 and -2.5 under each of the four modes: nearest-even gives 2
    // and -2, down 2 and -3, up 3 and -2, truncation 2 and -2.
    let src = of_singles([0x4020_0000, 0xc020_0000, 0, 0]);
    for (imm, want) in [
        (0u8, [0x4000_0000, 0xc000_0000]),
        (1, [0x4000_0000, 0xc040_0000]),
        (2, [0x4040_0000, 0xc000_0000]),
        (3, [0x4000_0000, 0xc000_0000]),
    ] {
        let (out, flags) = round(Op::ROUNDPS, [0, 0], src, imm, Env::X86_SSE);
        assert_eq!(&singles(out)[..2], &want, "imm {imm}");
        assert!(flags.contains(Flags::INEXACT), "imm {imm}");
    }
    // imm[2]: MXCSR's mode — here toward positive — whatever imm[1:0]
    // says; and imm[3] suppresses the precision exception.
    let up = Env::X86_SSE.round(Round::TowardPositive);
    let (out, flags) = round(Op::ROUNDPS, [0, 0], src, 0b1100, up);
    assert_eq!(&singles(out)[..2], &[0x4040_0000, 0xc000_0000]);
    assert_eq!(flags, Flags::NONE);
    // The scalar double form keeps the destination's high lane.
    let (out, _) = round(
        Op::ROUNDSD,
        [7, 0x1234],
        [0x3ff8_0000_0000_0000, 0],
        3,
        Env::X86_SSE,
    );
    assert_eq!(out, [0x3ff0_0000_0000_0000, 0x1234]);
    // A signalling NaN is invalid; a denormal is *not* a denormal
    // exception, which the arithmetic would raise.
    let (_, flags) = round(Op::ROUNDSS, [0, 0], [0x7fa0_0000, 0], 0, Env::X86_SSE);
    assert!(flags.contains(Flags::INVALID));
    let (out, flags) = round(Op::ROUNDSS, [0, 0], [1, 0], 8, Env::X86_SSE);
    assert_eq!(out, [0, 0]);
    assert_eq!(flags, Flags::NONE);
}

#[test]
fn the_dot_products_select_inputs_and_broadcast_the_sum() {
    let d = of_singles([ONE, TWO, THREE, FOUR]);
    let s = of_singles([FIVE, 0x40c0_0000, SEVEN, 0x4100_0000]); // 5 6 7 8
    // All four products, the sum in lane 0: 5 + 12 + 21 + 32 = 70.
    let (out, flags) = dot(Op::DPPS, d, s, 0xf1, Env::X86_SSE);
    assert_eq!(singles(out), [0x428c_0000, 0, 0, 0]);
    assert_eq!(flags, Flags::NONE);
    // Only the low two products, broadcast everywhere: 17.
    let (out, _) = dot(Op::DPPS, d, s, 0x3f, Env::X86_SSE);
    assert_eq!(singles(out), [0x4188_0000; 4]);
    // DPPD: 1.5 * 2 + 2 * 4 = 11 into the high lane only.
    let d = [0x3ff8_0000_0000_0000, 0x4000_0000_0000_0000];
    let s = [0x4000_0000_0000_0000, 0x4010_0000_0000_0000];
    let (out, _) = dot(Op::DPPD, d, s, 0x32, Env::X86_SSE);
    assert_eq!(out, [0, 0x4026_0000_0000_0000]);
}

/// A string as a register, zero-padded.
fn text(s: &[u8]) -> [u64; 2] {
    let mut b = [0u8; 16];
    b[..s.len()].copy_from_slice(s);
    of_bytes(b)
}

#[test]
fn crc32c_of_the_check_string_is_the_castagnoli_check_value() {
    // The standard check: CRC-32C of "123456789", with the conventional
    // all-ones start and final inversion, is 0xE3069283 — a property of
    // the polynomial, which is iSCSI's (RFC 3720), and computable from it
    // alone. Byte at a time and in wider pieces agree, because the
    // instruction consumes its source least significant byte first.
    let msg = b"123456789";
    let bytewise = msg.iter().fold(!0u32, |c, &b| crc32c(c, u64::from(b), 1));
    assert_eq!(!bytewise, 0xe306_9283);
    let mut q = [0u8; 8];
    q.copy_from_slice(&msg[..8]);
    let wide = crc32c(!0, u64::from_le_bytes(q), 8);
    assert_eq!(!crc32c(wide, u64::from(msg[8]), 1), 0xe306_9283);
    let mut d = [0u8; 4];
    d.copy_from_slice(&msg[..4]);
    let c = crc32c(!0, u64::from(u32::from_le_bytes(d)), 4);
    let c = crc32c(c, u64::from(u16::from_le_bytes([msg[4], msg[5]])), 2);
    let c = crc32c(c, u64::from(u16::from_le_bytes([msg[6], msg[7]])), 2);
    assert_eq!(!crc32c(c, u64::from(msg[8]), 1), 0xe306_9283);
}

#[test]
fn equal_any_finds_the_members_of_a_set() {
    // strpbrk("Hello, world!", "aeiou"): 'e' at 1, 'o' at 4 and 8.
    let set = text(b"aeiou");
    let s = text(b"Hello, world!");
    assert_eq!(pcmpstr(set, s, 5, 13, 0x00), 0b1_0001_0010);
    // Negated: every *other* bit, invalid tail included.
    assert_eq!(pcmpstr(set, s, 5, 13, 0x10), !0b1_0001_0010);
    // Masked negative: negated only within the string.
    assert_eq!(pcmpstr(set, s, 5, 13, 0x30), 0b1_1110_1110_1101);
    assert_eq!(implicit_length(set, false), 5);
    assert_eq!(implicit_length(s, false), 13);
}

#[test]
fn ranges_take_the_first_operand_in_pairs() {
    // [a-z] over "Hello": the four lower-case letters.
    let r = text(b"az");
    assert_eq!(pcmpstr(r, text(b"Hello"), 2, 5, 0x04), 0b1_1110);
    // An odd count leaves the last bound unpaired, and unused.
    assert_eq!(pcmpstr(text(b"azH"), text(b"Hello"), 3, 5, 0x04), 0b1_1110);
    // Signed words: [-10, 10] over [-20, -5, 0, 15].
    let bounds = of_words([-10, 10, 0, 0, 0, 0, 0, 0]);
    let v = of_words([-20, -5, 0, 15, 0, 0, 0, 0]);
    assert_eq!(pcmpstr(bounds, v, 2, 4, 0x07), 0b0110);
    // The same bits as unsigned words: 0xfff6..0x000a is an empty range.
    assert_eq!(pcmpstr(bounds, v, 2, 4, 0x05), 0);
}

#[test]
fn equal_each_is_a_string_compare() {
    // "hello" against "help!": the first difference is at 3, and past
    // both ends the strings agree.
    let r = pcmpstr(text(b"hello"), text(b"help!"), 5, 5, 0x08);
    assert_eq!(r, 0xffe7);
    // With negative polarity, the lowest set bit is the first mismatch.
    assert_eq!(pcmpstr(text(b"hello"), text(b"help!"), 5, 5, 0x18), 0x0018);
    // One string longer than the other: the extra element mismatches.
    assert_eq!(pcmpstr(text(b"ab"), text(b"abc"), 2, 3, 0x08), 0xfffb);
}

#[test]
fn equal_ordered_is_a_substring_search_with_a_partial_tail() {
    // strstr("hello world", "lo") is at 3, and only there.
    assert_eq!(
        pcmpstr(text(b"lo"), text(b"hello world"), 2, 11, 0x0c),
        1 << 3
    );
    // A needle that runs off the end of the register matches as far as
    // it goes: "lo" against sixteen bytes ending in 'l' reports 15.
    let hay = text(b"xxxxxxxxxxxxxxxl");
    assert_eq!(pcmpstr(text(b"lo"), hay, 2, 16, 0x0c), 1 << 15);
    // But not when the haystack *string* has ended before the register:
    // the needle's next element is valid and the haystack's is not.
    assert_eq!(pcmpstr(text(b"lo"), text(b"hel"), 2, 3, 0x0c), 0);
}

#[test]
fn the_mask_output_widens_to_elements() {
    assert_eq!(expand_mask(0b101, false), [0x0000_0000_00ff_00ff, 0]);
    assert_eq!(expand_mask(0x81, true), [0xffff, 0xffff_0000_0000_0000]);
}

#[test]
fn a_signalling_nan_in_one_lane_reports_invalid() {
    let d = of_singles([ONE, 0x7fa0_0000, ONE, ONE]);
    let (_, flags) = horizontal(Op::HADDPS, d, d, Env::X86_SSE);
    assert!(flags.contains(Flags::INVALID));
}
