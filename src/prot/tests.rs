use super::*;

#[test]
fn a_selector_splits_into_index_table_and_privilege() {
    let s = Selector(0x0023);
    assert_eq!(s.index(), 4);
    assert_eq!(s.offset(), 0x20);
    assert!(!s.is_ldt());
    assert_eq!(s.rpl(), 3);
    assert!(!s.is_null());

    let local = Selector(0x000f);
    assert!(local.is_ldt());
    assert_eq!(local.index(), 1);

    // Every selector whose top thirteen bits are zero is null, whatever
    // its requested privilege level says.
    assert!(Selector(0).is_null());
    assert!(Selector(3).is_null());
    assert!(!Selector(8).is_null());
}

#[test]
fn a_descriptor_reassembles_its_base_from_three_fields() {
    // Base 0x12345678, limit 0xfffff, granular, 32-bit code segment.
    let d = RawDesc {
        low: 0x5678_ffff,
        high: 0x00cf_9a12 | 0x3400_0000,
        upper: 0,
    };
    assert_eq!(d.base(), 0x3412_5678);
    assert_eq!(d.limit(), 0xffff_ffff);
    assert!(d.present());
    assert!(d.is_app());
    assert_eq!(d.dpl(), 0);
}

#[test]
fn granularity_fills_the_low_twelve_bits_with_ones() {
    // A granular limit of zero covers a whole page, not one byte: that is
    // what makes `G` with 0xfffff reach exactly 4 GiB.
    let d = RawDesc {
        low: 0x0000_0000,
        high: 0x0080_9200,
        upper: 0,
    };
    assert_eq!(d.limit(), 0xfff);
}

#[test]
fn an_expand_down_segment_covers_the_top_of_its_range() {
    // A stack segment with limit 0x0fff and B clear: legal offsets are
    // 0x1000 through 0xffff.
    let s = SegReg {
        selector: 0x10,
        base: 0,
        limit: 0x0fff,
        ar: ar::PRESENT | ar::S | ar::RW | ar::DC,
    };
    assert!(s.expand_down());
    assert!(!s.in_bounds(0x0fff, 1));
    assert!(s.in_bounds(0x1000, 1));
    assert!(s.in_bounds(0xfffe, 2));
    assert!(!s.in_bounds(0xffff, 2));
}

#[test]
fn an_ordinary_segment_rejects_an_access_that_straddles_its_limit() {
    let s = SegReg::real_data(0x1000);
    assert_eq!(s.base, 0x1_0000);
    assert!(s.in_bounds(0xfffe, 2));
    assert!(!s.in_bounds(0xffff, 2));
    assert!(s.in_bounds(0xffff, 1));
    // An access that would wrap the 32-bit space is outside every segment.
    assert!(!s.in_bounds(0xffff_ffff, 4));
}

#[test]
fn a_code_segment_is_never_writable_however_its_flags_read() {
    let code = SegReg {
        selector: 8,
        base: 0,
        limit: 0xffff,
        ar: ar::PRESENT | ar::S | ar::CODE | ar::RW,
    };
    assert!(code.readable());
    assert!(!code.writable());
    let data = SegReg::real_data(0);
    assert!(data.readable());
    assert!(data.writable());
}

#[test]
fn the_reset_code_segment_addresses_the_top_of_the_space() {
    // The detail every 386 emulator has to get right for firmware to run:
    // the selector says f000 but the cached base says ffff0000.
    let sys = Sys::reset();
    let cs = sys.seg(seg::CS);
    assert_eq!(cs.selector, 0xf000);
    assert_eq!(cs.base, 0xffff_0000);
    assert_eq!(cs.base.wrapping_add(0xfff0), 0xffff_fff0);
    assert!(!sys.protected());
    assert!(!sys.paging());
}

#[test]
fn a_gate_splits_its_offset_around_the_access_byte() {
    let g = RawDesc {
        low: 0x0008_1234,
        high: 0xabcd_8e00,
        upper: 0,
    };
    assert_eq!(g.gate_selector(), 8);
    assert_eq!(g.gate_offset(), 0xabcd_1234);
    assert_eq!(g.kind(), sys_type::INT_GATE32);
    assert!(g.present());
    assert!(!g.is_app());
}
