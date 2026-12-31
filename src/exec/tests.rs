use alloc::sync::Arc;

use super::*;
use rsemu_core::space::{RamStore, Region};

/// [`Decoded::window`] reads aligned words and shifts; the bytes it
/// returns have to be the bytes a fetch reads one at a time, at every
/// alignment, for every length, up to the last byte of the page.
#[test]
fn a_window_of_the_instruction_stream_is_its_bytes_in_order() {
    const PAGE: u64 = 0x1000;
    let ram = Arc::new(RamStore::new(2 * PAGE));
    for i in 0..2 * PAGE {
        // No two neighbours alike, and no period of eight.
        ram.write_u8(i, (i.wrapping_mul(37) ^ (i >> 5)) as u8)
            .expect("in the store");
    }
    let mem = AddressSpace::new("mem", 32);
    mem.topology()
        .map(Region::ram("ram", ram.clone()), 0)
        .expect("maps");
    // The second page, so a read that ran off either end of it would
    // find memory there and return the wrong bytes rather than fail.
    let span = mem
        .direct_span(PAGE, PAGE, Perms::READ)
        .expect("plain RAM resolves");
    let starts = (0..24).chain(PAGE - 24..PAGE);
    for at in starts {
        for n in 1..=8u64.min(PAGE - at) {
            let mut want = 0u64;
            for i in 0..n {
                want |= u64::from(ram.read_u8(PAGE + at + i).expect("in the store")) << (8 * i);
            }
            let got = Decoded::window(&span, at, n).expect("inside the page");
            assert_eq!(got & Decoded::low_bytes(n), want, "at {at:#x}, {n} bytes");
        }
    }
}

#[test]
fn a_decode_is_keyed_by_the_bytes_it_consumed_even_if_a_writer_changes_ram() {
    // MOV rax, imm64. Change the first and last immediate bytes right
    // after they are fetched, before the memo entry is published.
    let bytes = [0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8];
    let ram = Arc::new(RamStore::new(4096));
    let mem = AddressSpace::new("mem", 32);
    mem.topology()
        .map(Region::ram("ram", ram.clone()), 0)
        .unwrap();
    let span = mem.direct_span(0, 4096, Perms::READ).unwrap();
    let mut memo = DecodeMemo::new();
    for base in [0, 7, 4086] {
        for (i, byte) in bytes.iter().enumerate() {
            ram.write_u8(base + i as u64, *byte).unwrap();
        }
        let slot = memo
            .decode(base, isa::Gen::I386, Bits::B64, |i| {
                let byte = span.read_u8(base + i)?;
                if i == 2 || i == 9 {
                    ram.write_u8(base + i, !byte).unwrap();
                }
                Some(byte)
            })
            .unwrap();
        let d = &memo.slots[slot];
        assert_eq!(d.fields.imm, 0x0807_0605_0403_0201);
        assert_eq!(d.last, 8);
        let lookup = || memo.lookup(base, Bits::B64, 4096 - base, &span, base);
        assert_eq!(lookup(), None);
        ram.write_u8(base + 2, 1).unwrap();
        assert_eq!(lookup(), None, "the high word also changed");
        ram.write_u8(base + 9, 8).unwrap();
        assert_eq!(lookup(), Some(slot));
    }
}

#[test]
fn the_memo_rejects_a_short_or_overlong_stream_without_publishing_a_key() {
    let mut memo = DecodeMemo::new();
    let fetch = |at| if at == 0 { Some(0xb8) } else { None };
    assert_eq!(memo.decode(0, isa::Gen::I386, Bits::B32, fetch), None);
    assert_eq!(
        memo.decode(0, isa::Gen::I386, Bits::B32, |_| Some(0x66)),
        None
    );
    assert!(memo.is_empty());
}
