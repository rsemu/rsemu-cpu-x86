use alloc::sync::Arc;

use super::*;
use crate::core::space::{RamStore, Region};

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
