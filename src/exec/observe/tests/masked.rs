//! `MASKMOVDQU` and `MASKMOVQ` where the window at `[DS:rDI]` reaches the
//! top of the offsets or of the address space, at each address size.
//!
//! What the manuals say and how it is read is on
//! `Exec::masked_byte_store`: the window is an operand of sixteen or eight
//! bytes whatever the mask selects, the segment's checks are made of all of
//! it, only a selected byte can fault in the pages, and nothing is stored
//! by an instruction that faults.

use super::*;
use crate::hostexit::FaultDetail;

const VEC_SS: u8 = 12;
const VEC_GP: u8 = 13;
const VEC_PF: u8 = 14;

/// `maskmovdqu xmm1, xmm2` and `maskmovq mm1, mm2`.
const DQU: &[u8] = &[0x66, 0x0f, 0xf7, 0xca];
const Q: &[u8] = &[0x0f, 0xf7, 0xca];

/// The data: byte `i` of the window is stored as `0x11 * (i + 1)`, more or
/// less — sixteen bytes that are all different and none `0xee`.
const DATA: [u8; 16] = [
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,
];

/// Put [`DATA`] in `XMM1` and `MM1`, and a mask selecting the bytes whose
/// bit is set in `selected` in `XMM2` and `MM2`. An unselected mask byte has
/// every bit but the top one.
fn arm(pc: &Pc, selected: u16) {
    let mut mask = [0x7fu8; 16];
    for (i, byte) in mask.iter_mut().enumerate() {
        if (selected >> i) & 1 != 0 {
            *byte = 0x80;
        }
    }
    let q = |bytes: &[u8; 16], half: usize| {
        u64::from_le_bytes(bytes[8 * half..8 * half + 8].try_into().unwrap())
    };
    let mut session = pc.cpu.session.lock();
    session.state.sse.xmm[1] = [q(&DATA, 0), q(&DATA, 1)];
    session.state.sse.xmm[2] = [q(&mask, 0), q(&mask, 1)];
    session.state.x87.set_mm(1, q(&DATA, 0));
    session.state.x87.set_mm(2, q(&mask, 0));
}

/// Set `RDI`, hand faults to the host, and execute `code` under a watch:
/// the exit, and what the observer was shown.
fn store(pc: &Pc, at: u64, rdi: u64, code: &[u8]) -> (Option<Exit>, Vec<Brief>) {
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    let mut regs = pc.regs();
    regs.rdi = rdi;
    pc.cpu.set_regs(regs);
    load(pc, at, &[code]);
    let log = watch_all(pc);
    let (_, exit) = pc.cpu.step_to_exit();
    (exit, brief(&log.take()))
}

/// The vector and error code of a fault exit.
fn fault_of(exit: Option<Exit>, what: &str) -> (u8, Option<u32>) {
    let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
    assert_eq!(exit.reason, ExitReason::FAULT, "{what}");
    let detail = FaultDetail::from_detail(exit.detail);
    (detail.vector, detail.error)
}

/// The records of a store of the bytes in `selected` to a window whose byte
/// `i` is at linear address `linear(i)`.
fn stores(pc: u64, selected: u16, linear: impl Fn(u64) -> u64) -> Vec<Brief> {
    (0..16u64)
        .filter(|i| (selected >> i) & 1 != 0)
        .map(|i| (Store, pc, linear(i), 1, Some(u64::from(DATA[i as usize]))))
        .collect()
}

#[test]
fn a_window_past_a_16_bit_segments_last_offset_is_refused_whatever_the_mask() {
    // `DS` is 64 KiB: with `DI = 0xfff8` the sixteen bytes end eight past
    // the limit, and the eight of `MASKMOVQ` end on it.
    for selected in [0u16, 0x0001, 0x8000, 0xffff] {
        let what = alloc::format!("selected = {selected:#x}");
        let pc = pm16();
        pc.write(DATA16 + 0xfff0, &[0xee; 16]);
        pc.write(DATA16, &[0xee; 16]);
        arm(&pc, selected);
        let (exit, seen) = store(&pc, CODE16 + IP16, 0xfff8, DQU);
        assert_eq!(fault_of(exit, &what), (VEC_GP, Some(0)), "{what}");
        assert_eq!(seen, [], "{what}");
        for i in 0..16 {
            // Neither the bytes under the limit nor a wrap to offset zero.
            assert_eq!(pc.ram.read_u8(DATA16 + 0xfff0 + i).unwrap(), 0xee, "{what}");
            assert_eq!(pc.ram.read_u8(DATA16 + i).unwrap(), 0xee, "{what}");
        }

        // Through the stack segment the fault is the stack's.
        let pc = pm16();
        arm(&pc, selected);
        let (exit, seen) = store(&pc, CODE16 + IP16, 0xfff8, &[0x36, 0x66, 0x0f, 0xf7, 0xca]);
        assert_eq!(fault_of(exit, &what), (VEC_SS, Some(0)), "{what}");
        assert_eq!(seen, [], "{what}");

        // Eight bytes that end on the limit are an ordinary store...
        let pc = pm16();
        pc.write(DATA16 + 0xfff8, &[0xee; 8]);
        arm(&pc, selected);
        let (exit, seen) = store(&pc, CODE16 + IP16, 0xfff8, Q);
        assert_eq!(exit, None, "{what}");
        assert_eq!(
            seen,
            stores(IP16, selected & 0xff, |i| DATA16 + 0xfff8 + i),
            "{what}"
        );
        // ...and eight that end past it are not.
        let pc = pm16();
        pc.write(DATA16 + 0xfff8, &[0xee; 8]);
        arm(&pc, selected);
        let (exit, seen) = store(&pc, CODE16 + IP16, 0xfffc, Q);
        assert_eq!(fault_of(exit, &what), (VEC_GP, Some(0)), "{what}");
        assert_eq!(seen, [], "{what}");
        for i in 0..8 {
            assert_eq!(pc.ram.read_u8(DATA16 + 0xfff8 + i).unwrap(), 0xee, "{what}");
        }
    }
}

#[test]
fn a_16_bit_address_in_a_wider_segment_does_not_wrap_the_window() {
    // An address-size prefix in a flat 32-bit segment: the address is `DI`
    // — the top half of `EDI` is not part of it — and the window continues
    // above offset `0xffff`, which the 4 GiB limit admits, as any operand's
    // would.
    for (code, len) in [
        (&[0x67, 0x66, 0x0f, 0xf7, 0xca][..], 16u64),
        (&[0x67, 0x0f, 0xf7, 0xca][..], 8),
    ] {
        let pc = pm32();
        pc.write(0xfff0, &[0xee; 0x20]);
        pc.write(0, &[0xee; 0x10]);
        let before: Vec<u8> = (0..0x10).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        arm(&pc, 0xffff);
        let rdi = 0x1234_0000 | (0x1_0000 - len / 2);
        let (exit, seen) = store(&pc, at::CODE0, rdi, code);
        assert_eq!(exit, None);
        let first = 0x1_0000 - len / 2;
        let selected = if len == 16 { 0xffff } else { 0xff };
        assert_eq!(seen, stores(at::CODE0, selected, |i| first + i));
        for i in 0..len {
            assert_eq!(pc.ram.read_u8(first + i).unwrap(), DATA[i as usize]);
        }
        let after: Vec<u8> = (0..0x10).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        assert_eq!(before, after, "nothing at offset zero");
    }
}

#[test]
fn a_window_that_would_carry_out_of_a_32_bit_offset_is_refused_whatever_the_mask() {
    for selected in [0u16, 0x0001, 0x8000, 0xffff] {
        for (code, rdi, fits) in [
            (DQU, 0xffff_fff8u64, false),
            (DQU, 0xffff_fff0, true),
            (Q, 0xffff_fffc, false),
            (Q, 0xffff_fff8, true),
        ] {
            let what = alloc::format!("selected = {selected:#x}, edi = {rdi:#x}");
            let pc = pm32();
            pc.rom.write_u8(0xfff0, 0xee).unwrap();
            pc.write(0, &[0xee; 0x10]);
            arm(&pc, selected);
            let (exit, seen) = store(&pc, at::CODE0, rdi, code);
            if fits {
                // The last bytes of the offsets, which are the last of the
                // ROM's mapping here.
                assert_eq!(exit, None, "{what}");
                let len = if code == DQU { 16 } else { 8 };
                let selected = selected & (0xffff >> (16 - len));
                assert_eq!(seen, stores(at::CODE0, selected, |i| rdi + i), "{what}");
            } else {
                assert_eq!(fault_of(exit, &what), (VEC_GP, Some(0)), "{what}");
                assert_eq!(seen, [], "{what}");
            }
            for i in 0..0x10 {
                assert_eq!(pc.ram.read_u8(i).unwrap(), 0xee, "{what}: wrapped to zero");
            }
        }
    }
}

#[test]
fn a_window_whose_linear_addresses_wrap_at_4_gib_is_stored_on_both_sides() {
    // The offsets do not wrap — they are 0xff8 to 0x1007 of a segment based
    // a page below the top — and the linear addresses do,
    // as a base plus an offset wraps outside 64-bit mode.
    const BASE: u64 = 0xffff_f000;
    for selected in [0xffffu16, 0xff00, 0x00ff, 0x8001] {
        let what = alloc::format!("selected = {selected:#x}");
        let pc = pm32();
        let mut sys = pc.cpu.sys();
        sys.segs[usize::from(seg::DS)].base = BASE;
        pc.cpu.set_sys(sys);
        let low: Vec<u8> = (0..8).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        for i in 0..8 {
            pc.rom.write_u8(0xfff8 + i, 0xee).unwrap();
        }
        arm(&pc, selected);
        let (exit, seen) = store(&pc, at::CODE0, 0xff8, DQU);
        assert_eq!(exit, None, "{what}");
        let linear = |i: u64| (BASE + 0xff8 + i) & 0xffff_ffff;
        assert_eq!(seen, stores(at::CODE0, selected, linear), "{what}");
        for i in 0..16u64 {
            let held = if i < 8 {
                pc.rom.read_u8(0xfff8 + i).unwrap()
            } else {
                pc.ram.read_u8(i - 8).unwrap()
            };
            let was = if i < 8 { 0xee } else { low[i as usize - 8] };
            let wanted = if (selected >> i) & 1 != 0 {
                DATA[i as usize]
            } else {
                was
            };
            assert_eq!(held, wanted, "{what}, byte {i}");
        }
    }
}

/// [`long`] with its last 2 MiB of linear addresses mapped onto the
/// megabytes [`ALIAS`] maps, so the top of the address space is there.
fn long_with_top() -> Pc {
    let pc = long();
    let table = pte::PRESENT | pte::WRITABLE | pte::USER;
    let (pdpt, pdir) = (PDIR + 0x1000, PDIR + 0x2000);
    pc.write(PML4 + 8 * 511, &(pdpt | table).to_le_bytes());
    pc.write(pdpt + 8 * 511, &(pdir | table).to_le_bytes());
    pc.write(
        pdir + 8 * 511,
        &(ALIASED | table | pte::PAGE_SIZE).to_le_bytes(),
    );
    pc
}

#[test]
fn a_window_at_the_top_of_the_64_bit_address_space_continues_at_zero() {
    // The last eight bytes of the address space and the first eight: every
    // one a canonical address, and linear addresses wrap at 2^64.
    const TOP: u64 = 0xffff_ffff_ffff_fff8;
    const TOP_PHYSICAL: u64 = ALIASED + 0x20_0000 - 8;
    for selected in [0xffffu16, 0xff00, 0x00ff, 0x8001, 0] {
        let what = alloc::format!("selected = {selected:#x}");
        let pc = long_with_top();
        pc.write(TOP_PHYSICAL, &[0xee; 8]);
        let low: Vec<u8> = (0..8).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        arm(&pc, selected);
        let (exit, seen) = store(&pc, at::CODE0, TOP, DQU);
        assert_eq!(exit, None, "{what}");
        assert_eq!(
            seen,
            stores(at::CODE0, selected, |i| TOP.wrapping_add(i)),
            "{what}"
        );
        for i in 0..16u64 {
            let (held, was) = if i < 8 {
                (pc.ram.read_u8(TOP_PHYSICAL + i).unwrap(), 0xee)
            } else {
                (pc.ram.read_u8(i - 8).unwrap(), low[i as usize - 8])
            };
            let wanted = if (selected >> i) & 1 != 0 {
                DATA[i as usize]
            } else {
                was
            };
            assert_eq!(held, wanted, "{what}, byte {i}");
        }
    }
}

#[test]
fn a_window_that_leaves_the_canonical_addresses_is_refused_whatever_the_mask() {
    // The last canonical address of the lower half is 0x7fff_ffff_ffff.
    for selected in [0u16, 0x0001, 0x8000, 0xffff] {
        let what = alloc::format!("selected = {selected:#x}");
        let pc = long();
        arm(&pc, selected);
        let (exit, seen) = store(&pc, at::CODE0, 0x7fff_ffff_fff8, DQU);
        assert_eq!(fault_of(exit, &what), (VEC_GP, Some(0)), "{what}");
        assert_eq!(seen, [], "{what}");
        // Eight bytes that end on the last canonical address are an operand
        // like any other: nothing is mapped there, so it page-faults for a
        // byte that is selected and does nothing at all otherwise.
        let pc = long();
        arm(&pc, selected);
        let (exit, seen) = store(&pc, at::CODE0, 0x7fff_ffff_fff8, Q);
        assert_eq!(seen, [], "{what}");
        if selected & 0xff == 0 {
            assert_eq!(exit, None, "{what}");
        } else {
            let first = u64::from((selected & 0xff).trailing_zeros());
            let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
            assert_eq!(exit.address, 0x7fff_ffff_fff8 + first, "{what}");
            assert_eq!(fault_of(Some(exit), &what).0, VEC_PF, "{what}");
        }
    }
}

#[test]
fn a_32_bit_address_in_64_bit_mode_does_not_wrap_the_window() {
    // `EDI` is zero-extended into the address and the window continues past
    // 4 GiB, where nothing is mapped: the byte that faults is above it, not
    // at zero.
    for (code, selected, at) in [
        (
            &[0x67, 0x66, 0x0f, 0xf7, 0xca][..],
            0x0200u16,
            0x1_0000_0001u64,
        ),
        (&[0x67, 0x0f, 0xf7, 0xca][..], 0x0040, 0x1_0000_0002),
    ] {
        let pc = long();
        let low: Vec<u8> = (0..8).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        arm(&pc, selected);
        let rdi = 0xabcd_ef01_0000_0000
            | if selected == 0x0200 {
                0xffff_fff8
            } else {
                0xffff_fffc
            };
        let (exit, seen) = store(&pc, at::CODE0, rdi, code);
        let exit = exit.expect("nothing is mapped above 6 MiB");
        assert_eq!((exit.address, exit.access), (at, Access::Write));
        assert_eq!(fault_of(Some(exit), "").0, VEC_PF);
        assert_eq!(seen, []);
        let after: Vec<u8> = (0..8).map(|i| pc.ram.read_u8(i).unwrap()).collect();
        assert_eq!(low, after);
    }
}

#[test]
fn a_masked_store_that_faults_on_its_second_page_stores_nothing() {
    // Nothing is mapped above 6 MiB in the long-mode world. Bytes 0, 2 and
    // 3 of the window are below that and bytes 4 and 5 above.
    const END: u64 = ALIAS + 0x20_0000;
    const END_PHYSICAL: u64 = ALIASED + 0x20_0000;
    for (code, selected, faults) in [
        (DQU, 0x003du16, Some(END)),
        (DQU, 0x8001, Some(END + 11)),
        (Q, 0x0091, Some(END)),
        // Nothing selected above the end: nothing there is touched.
        (DQU, 0x000d, None),
        (Q, 0x0009, None),
    ] {
        let what = alloc::format!("selected = {selected:#x}, {} bytes", code.len());
        let pc = long();
        pc.write(END_PHYSICAL - 4, &[0xee; 4]);
        arm(&pc, selected);
        let (exit, seen) = store(&pc, at::CODE0, END - 4, code);
        match faults {
            Some(address) => {
                let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
                assert_eq!(
                    (exit.address, exit.access),
                    (address, Access::Write),
                    "{what}"
                );
                assert_eq!(fault_of(Some(exit), &what).0, VEC_PF, "{what}");
                assert_eq!(seen, [], "{what}");
                assert_eq!(pc.read32(END_PHYSICAL - 4), 0xeeee_eeee, "{what}: torn");
            }
            None => {
                assert_eq!(exit, None, "{what}");
                assert_eq!(seen, stores(at::CODE0, selected, |i| END - 4 + i), "{what}");
            }
        }
    }
}

#[test]
fn a_masked_vector_store_that_faults_on_a_later_element_stores_nothing() {
    // `vmaskmovps [END - 8], ymm2, ymm1` with elements 0, 1 and 3 selected:
    // the first two are mapped and the fourth is not.
    const END: u64 = ALIAS + 0x20_0000;
    const END_PHYSICAL: u64 = ALIASED + 0x20_0000;
    let pc = long();
    pc.write(END_PHYSICAL - 8, &[0xee; 8]);
    {
        let mut session = pc.cpu.session.lock();
        session.state.sse.xmm[1] = [0x2222_2222_1111_1111, 0x4444_4444_3333_3333];
        session.state.sse.ymm_hi[1] = [0; 2];
        session.state.sse.xmm[2] = [0x8000_0000_8000_0000, 0x8000_0000_0000_0000];
        session.state.sse.ymm_hi[2] = [0; 2];
    }
    // vmaskmovps m256, ymm2, ymm1: VEX.256.66.0F38.W0 2E /r, [disp32].
    let mut code = alloc::vec![0xc4, 0xe2, 0x6d, 0x2e, 0x0c, 0x25];
    code.extend_from_slice(&((END - 8) as u32).to_le_bytes());
    let (exit, seen) = store(&pc, at::CODE0, 0, &code);
    let exit = exit.expect("the fourth element is not mapped");
    assert_eq!((exit.address, exit.access), (END + 4, Access::Write));
    assert_eq!(seen, []);
    assert_eq!(pc.read32(END_PHYSICAL - 8), 0xeeee_eeee, "torn");
    assert_eq!(pc.read32(END_PHYSICAL - 4), 0xeeee_eeee, "torn");
}
