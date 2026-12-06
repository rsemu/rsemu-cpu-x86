use super::*;
use alloc::vec::Vec;

#[test]
fn an_error_code_names_the_three_things_a_handler_branches_on() {
    assert_eq!(fault_code(false, false, false), 0);
    assert_eq!(fault_code(true, false, false), 1);
    assert_eq!(fault_code(false, true, false), 2);
    assert_eq!(fault_code(true, true, true), 7);
}

#[test]
fn the_kernel_may_write_a_read_only_page_only_without_write_protect() {
    // A 386 has no CR0.WP, so this is what a 386 does.
    assert!(write_allowed(false, false, false));
    // A 486 with WP set obeys the page tables even in ring 0.
    assert!(!write_allowed(false, false, true));
    // User space never gets the exemption.
    assert!(!write_allowed(false, true, false));
    assert!(write_allowed(true, true, true));
}

/// An entry mapping `page` to a distinguishable frame.
fn entry_for(page: u64) -> TlbEntry {
    TlbEntry {
        page,
        frame: page << 12 | 0x9000_0000,
        user: true,
        writable: true,
        no_execute: false,
        dirty: true,
    }
}

#[test]
fn a_lookup_misses_after_a_flush_and_after_an_invalidate() {
    let mut tlb = Tlb::new(Buffers::Split);
    let entry = entry_for(0x1_2345);
    tlb.insert(entry, false);
    assert_eq!(
        tlb.get(0x1234_5678, false).map(|e| e.frame),
        Some(entry.frame)
    );
    // A different page in the same slot is a miss, not a wrong hit.
    assert!(
        tlb.get(0x1234_5678 + (DTLB_ENTRIES as u64) * 0x1000, false)
            .is_none()
    );
    tlb.invalidate(0x1234_5000);
    assert!(tlb.get(0x1234_5678, false).is_none());

    tlb.insert(entry, false);
    assert_eq!(tlb.occupancy(), 1);
    tlb.flush();
    assert_eq!(tlb.occupancy(), 0);
}

#[test]
fn a_topology_change_invalidates_every_translation() {
    let mut tlb = Tlb::new(Buffers::Split);
    tlb.sync(7);
    tlb.insert(entry_for(4), true);
    tlb.insert(entry_for(5), false);
    assert!(tlb.get(0x4000, true).is_some());
    tlb.sync(7);
    assert!(tlb.get(0x4000, true).is_some());
    tlb.sync(8);
    // Both halves, not just the one the next access happens to use.
    assert!(tlb.get(0x4000, true).is_none());
    assert!(tlb.get(0x5000, false).is_none());
}

#[test]
fn a_split_buffer_lets_a_data_access_miss_without_evicting_the_code_page() {
    // The whole point of the split, stated as the thing a lifted block
    // depends on: a code translation survives any number of data accesses
    // that collide with it in a unified index.
    let mut tlb = Tlb::new(Buffers::Split);
    let code = 0x10;
    tlb.insert(entry_for(code), true);
    for n in 1..8u64 {
        // Pages that land in the *instruction* array's slot for `code`.
        tlb.insert(entry_for(code + n * ITLB_ENTRIES as u64), false);
    }
    assert!(tlb.get(code << 12, true).is_some());
}

#[test]
fn a_unified_buffer_is_the_thirty_two_slot_array_a_386_documents() {
    // A 386 and a 486 have one buffer, so the same access pattern *does*
    // throw the code translation away — and the data half is never
    // touched, so this really is the pre-split array and not a wider one.
    let mut tlb = Tlb::new(Buffers::Unified);
    let code = 0x10;
    tlb.insert(entry_for(code), true);
    tlb.insert(entry_for(code + ITLB_ENTRIES as u64), false);
    assert!(tlb.get(code << 12, true).is_none());
    assert_eq!(tlb.occupancy(), 1);
    // And a data lookup finds what a fetch inserted, which is what "one
    // buffer" means.
    tlb.insert(entry_for(code), true);
    assert!(tlb.get(code << 12, false).is_some());
}

#[test]
fn invlpg_reaches_both_halves() {
    let mut tlb = Tlb::new(Buffers::Split);
    // A page whose two slots differ: 0x21 % 32 == 1, 0x21 % 64 == 33.
    let page = 0x21;
    tlb.insert(entry_for(page), true);
    tlb.insert(entry_for(page), false);
    assert_eq!(tlb.occupancy(), 2);
    tlb.invalidate(page << 12);
    assert_eq!(tlb.occupancy(), 0);
}

#[test]
fn the_split_is_a_property_of_the_part_and_the_pentium_is_where_it_starts() {
    use super::super::Variant;
    // The 486 is the one that gets assumed wrong: it added an on-chip
    // cache, `CR0.WP` and `INVLPG`, and kept the 386's single buffer.
    assert_eq!(Variant::I80386.buffers(), Buffers::Unified);
    assert_eq!(Variant::I80486.buffers(), Buffers::Unified);
    assert_eq!(Variant::X86_64.buffers(), Buffers::Split);
}

/// Walk over a list of `(address, value)` pairs, so the four modes can be
/// checked without a whole machine.
fn walk_over(t: Tables, linear: u64, table: &[(u64, u64)]) -> Result<Walk, WalkFail> {
    let mut reads: Vec<u64> = Vec::new();
    let mut read = |addr: u64, _w: u8| -> u64 {
        reads.push(addr);
        table
            .iter()
            .find(|(a, _)| *a == addr)
            .map_or(0, |(_, v)| *v)
    };
    walk(t, linear, &mut read)
}

fn tables(mode: Mode, cr3: u64) -> Tables {
    Tables {
        mode,
        cr3,
        pse: true,
        nxe: true,
        wp: false,
    }
}

#[test]
fn a_legacy_walk_indexes_ten_bits_then_ten_then_twelve() {
    // 80386 PRM §5.2: directory index is bits 31-22, table index 21-12.
    let t = tables(Mode::Legacy, 0x1000);
    let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
    // 0x0080_4123: directory entry 2, table entry 4, offset 0x123.
    let w = walk_over(
        t,
        0x0080_4123,
        &[
            (0x1000 + 2 * 4, 0x2000 | flags),
            (0x2000 + 4 * 4, 0x9000 | flags),
        ],
    )
    .expect("both levels present");
    assert_eq!(w.phys, 0x9123);
    assert_eq!(w.depth, 2);
    assert!(w.user && w.writable);
}

#[test]
fn a_legacy_directory_entry_with_ps_maps_four_megabytes() {
    let t = tables(Mode::Legacy, 0x1000);
    let w = walk_over(
        t,
        0x0080_4123,
        &[(
            0x1000 + 2 * 4,
            0x0080_0000 | pte::PRESENT | pte::WRITABLE | pte::PAGE_SIZE,
        )],
    )
    .expect("the directory entry maps the page itself");
    // The offset within a 4 MiB page is the low 22 bits.
    assert_eq!(w.phys, 0x0080_0000 | 0x4123);
    assert_eq!(w.depth, 1);
}

/// *Intel SDM* volume 3A §5.3, Table 5-5, bit 7 of a 32-bit page-directory
/// entry: "If CR4.PSE = 1, must be 0 (otherwise, this entry maps a 4-MByte
/// page; see Table 5-4); otherwise, ignored". This used to be a
/// reserved-bit page fault, and a test here said so.
#[test]
fn a_directory_entry_with_ps_and_no_cr4_pse_names_a_page_table() {
    let mut t = tables(Mode::Legacy, 0x1000);
    t.pse = false;
    let w = walk_over(
        t,
        0x0080_4123,
        &[
            (0x1000 + 2 * 4, 0x0080_0000 | pte::PRESENT | pte::PAGE_SIZE),
            (0x0080_0000 + 4 * 4, 0x0123_4000 | pte::PRESENT),
        ],
    )
    .expect("PS without CR4.PSE is ignored, and the walk goes on");
    assert_eq!(w.phys, 0x0123_4123, "through the page table");
    assert_eq!(w.depth, 2);
    // With `CR4.PSE` set the same entry is the 4 MiB page it says it is.
    t.pse = true;
    let w = walk_over(
        t,
        0x0080_4123,
        &[(0x1000 + 2 * 4, 0x0080_0000 | pte::PRESENT | pte::PAGE_SIZE)],
    )
    .expect("a large page");
    assert_eq!(w.depth, 1);
}

#[test]
fn a_pae_pointer_table_has_four_entries_and_no_permission_bits() {
    // SDM volume 3 §4.4.2: CR3 is 32-byte aligned, the index is two bits,
    // and a PDPTE carries no R/W or U/S.
    let t = tables(Mode::Pae, 0xff20);
    let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
    let w = walk_over(
        t,
        0xc040_2123,
        &[
            // Bits 31-30 of 0xc040_2123 are 3.
            (0xff20 + 3 * 8, 0x2_0000 | pte::PRESENT),
            // Bits 29-21 are 2.
            (0x2_0000 + 2 * 8, 0x3_0000 | flags),
            // Bits 20-12 are 2.
            (0x3_0000 + 2 * 8, 0x4_0000 | flags),
        ],
    )
    .expect("three levels present");
    assert_eq!(w.phys, 0x4_0123);
    assert_eq!(w.depth, 3);
    // The pointer entry set neither bit, and it must not have narrowed the
    // permissions to nothing.
    assert!(w.user && w.writable);
}

#[test]
fn an_ia32e_walk_descends_four_levels_of_nine_bits() {
    let t = tables(Mode::Ia32e, 0x1000);
    let linear = 0x0000_7f80_1234_5678u64;
    let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
    let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
    let w = walk_over(
        t,
        linear,
        &[
            (0x1000 + i(39), 0x2000 | flags),
            (0x2000 + i(30), 0x3000 | flags),
            (0x3000 + i(21), 0x4000 | flags),
            (0x4000 + i(12), 0x5000 | flags),
        ],
    )
    .expect("four levels present");
    assert_eq!(w.phys, 0x5678);
    assert_eq!(w.depth, 4);
}

#[test]
fn an_ia32e_directory_entry_with_ps_maps_two_megabytes() {
    let t = tables(Mode::Ia32e, 0x1000);
    let linear = 0x0000_0000_0020_3456u64;
    let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
    let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
    let w = walk_over(
        t,
        linear,
        &[
            (0x1000 + i(39), 0x2000 | flags),
            (0x2000 + i(30), 0x3000 | flags),
            (0x3000 + i(21), 0x20_0000 | flags | pte::PAGE_SIZE),
        ],
    )
    .expect("the directory entry maps the page");
    assert_eq!(w.phys, 0x20_0000 | 0x3456);
    assert_eq!(w.depth, 3);
}

#[test]
fn an_ia32e_pointer_entry_with_ps_maps_a_gigabyte() {
    let t = tables(Mode::Ia32e, 0x1000);
    let linear = 0x0000_0000_4020_3456u64;
    let i = |shift: u32| ((linear >> shift) & 0x1ff) * 8;
    let flags = pte::PRESENT | pte::WRITABLE | pte::USER;
    let w = walk_over(
        t,
        linear,
        &[
            (0x1000 + i(39), 0x2000 | flags),
            (0x2000 + i(30), 0x4000_0000 | flags | pte::PAGE_SIZE),
        ],
    )
    .expect("the pointer entry maps the page");
    assert_eq!(w.phys, 0x4000_0000 | 0x0020_3456);
    assert_eq!(w.depth, 2);
}

#[test]
fn a_pml4_entry_may_not_set_ps() {
    let t = tables(Mode::Ia32e, 0x1000);
    let err = walk_over(t, 0, &[(0x1000, 0x2000 | pte::PRESENT | pte::PAGE_SIZE)])
        .expect_err("PS is reserved in a PML4 entry");
    assert_eq!(err, WalkFail::Reserved);
}

#[test]
fn the_execute_disable_bit_is_reserved_without_efer_nxe() {
    let mut t = tables(Mode::Ia32e, 0x1000);
    t.nxe = false;
    let err = walk_over(t, 0, &[(0x1000, 0x2000 | pte::PRESENT | pte::NX)])
        .expect_err("bit 63 is reserved with NXE clear");
    assert_eq!(err, WalkFail::Reserved);
}

#[test]
fn permissions_are_the_conjunction_of_every_level() {
    let t = tables(Mode::Ia32e, 0x1000);
    // A user page under a supervisor-only entry is not user-accessible,
    // and a writable page under a read-only one is not writable.
    let w = walk_over(
        t,
        0,
        &[
            (0x1000, 0x2000 | pte::PRESENT | pte::WRITABLE),
            (0x2000, 0x3000 | pte::PRESENT | pte::WRITABLE | pte::USER),
            (0x3000, 0x4000 | pte::PRESENT | pte::USER),
            (0x4000, 0x5000 | pte::PRESENT | pte::WRITABLE | pte::USER),
        ],
    )
    .expect("present at every level");
    assert!(!w.user);
    assert!(!w.writable);
}

#[test]
fn a_missing_entry_reports_which_kind_of_failure_it_was() {
    let t = tables(Mode::Ia32e, 0x1000);
    assert_eq!(walk_over(t, 0, &[]), Err(WalkFail::NotPresent));
}
