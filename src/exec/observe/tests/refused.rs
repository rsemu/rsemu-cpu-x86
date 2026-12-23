//! An address space that refuses a page — a level-3 host's unmapped or
//! read-only one — under an access that lies on it and on the page before:
//! the fault names the first byte that was refused, nothing has been
//! written, and the observer has been shown nothing.

use rsemu_core::error::BusError;
use rsemu_core::space::{
    AccessConstraints, Mapping, MappingId, MemAttrs, MemOps, MemResult, Region,
};

use super::*;
use crate::hostexit::FaultDetail;

/// A page the address space refuses, as a device over the RAM: one mapping
/// with fewer permissions would let the access through to the RAM
/// underneath, which is how the space resolves an overlap.
#[derive(Debug)]
pub(super) struct Refused(pub(super) Refusal);

/// How the page is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Refusal {
    /// Nothing is there: loads and stores are refused, a debugger's
    /// included, as not present.
    Unmapped,
    /// A page of `0xee` that may be read and not written.
    ReadOnly,
}

impl MemOps for Refused {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        match self.0 {
            Refusal::Unmapped => Err(BusError::Unassigned),
            Refusal::ReadOnly => {
                dst.fill(0xee);
                Ok(())
            }
        }
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        Err(match self.0 {
            Refusal::Unmapped => BusError::Unassigned,
            Refusal::ReadOnly => BusError::Protected,
        })
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

/// Put a refusing page over the RAM at physical `at`.
pub(super) fn refuse(pc: &Pc, at: u64, how: Refusal) -> MappingId {
    let region = Region::io("refused", 0x1000, Arc::new(Refused(how)));
    pc.cpu
        .space()
        .expect("the core has its space")
        .topology()
        .map_with(Mapping::new(region, at).with_priority(1))
        .expect("over the RAM")
}

/// One of the three worlds, with a page at `edge` that will be refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum World {
    Pm16,
    Pm32,
    Long,
}

impl World {
    /// The linear address of the refused page's first byte.
    fn edge(self) -> u64 {
        match self {
            World::Pm16 => DATA16 + 0x5000,
            World::Pm32 => 0x30_1000,
            World::Long => ALIAS + 0x5000,
        }
    }

    /// Where that byte is in RAM.
    fn edge_physical(self) -> u64 {
        match self {
            World::Long => ALIASED + 0x5000,
            _ => self.edge(),
        }
    }

    /// The `IP` of the first instruction, and where its bytes go.
    fn origin(self) -> (u64, u64) {
        match self {
            World::Pm16 => (IP16, CODE16 + IP16),
            _ => (at::CODE0, at::CODE0),
        }
    }

    fn build(self) -> Pc {
        let pc = match self {
            World::Pm16 => pm16(),
            World::Pm32 => pm32(),
            World::Long => long(),
        };
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        pc
    }

    /// `opcode` — prefixes, opcode bytes, and the register field of its
    /// ModRM byte — with a memory operand `back` bytes before the edge.
    fn insn(self, opcode: &[u8], reg: u8, back: i64, immediate: &[u8]) -> Vec<u8> {
        let mut code = Vec::from(opcode);
        let target = self.edge().wrapping_add_signed(-back);
        match self {
            World::Pm16 => {
                code.push(reg << 3 | 6); // [disp16]
                code.extend_from_slice(&((target - DATA16) as u16).to_le_bytes());
            }
            World::Pm32 => {
                code.push(reg << 3 | 5); // [disp32]
                code.extend_from_slice(&(target as u32).to_le_bytes());
            }
            World::Long => {
                code.extend_from_slice(&[reg << 3 | 4, 0x25]); // [disp32], by SIB
                code.extend_from_slice(&(target as u32).to_le_bytes());
            }
        }
        code.extend_from_slice(immediate);
        code
    }
}

/// A store that lies on the page before the edge and on the refused one.
struct Case {
    what: &'static str,
    /// Prefixes and opcode, and the ModRM register field.
    opcode: &'static [u8],
    reg: u8,
    immediate: &'static [u8],
    /// How far before the edge the operand starts, and how long it is.
    back: i64,
    len: u64,
    /// The worlds it is encoded for as written.
    worlds: &'static [World],
}

const ALL: &[World] = &[World::Pm16, World::Pm32, World::Long];
const WIDE: &[World] = &[World::Pm32, World::Long];

/// Every way the interpreter stores an operand: one transfer on two pages,
/// several transfers, and an image of many fields.
const STORES: &[Case] = &[
    Case {
        what: "mov word [edge - 1], 0x3344",
        opcode: &[0xc7],
        reg: 0,
        immediate: &[0x44, 0x33],
        back: 1,
        len: 2,
        worlds: &[World::Pm16],
    },
    Case {
        what: "mov dword [edge - 2], 0x11223344",
        opcode: &[0xc7],
        reg: 0,
        immediate: &[0x44, 0x33, 0x22, 0x11],
        back: 2,
        len: 4,
        worlds: WIDE,
    },
    Case {
        what: "mov dword [edge - 2], 0x11223344 (operand-size prefix)",
        opcode: &[0x66, 0xc7],
        reg: 0,
        immediate: &[0x44, 0x33, 0x22, 0x11],
        back: 2,
        len: 4,
        worlds: &[World::Pm16],
    },
    Case {
        what: "mov [edge - 3], rax",
        opcode: &[0x48, 0x89],
        reg: 0,
        immediate: &[],
        back: 3,
        len: 8,
        worlds: &[World::Long],
    },
    Case {
        what: "movdqu [edge - 8], xmm1",
        opcode: &[0xf3, 0x0f, 0x7f],
        reg: 1,
        immediate: &[],
        back: 8,
        len: 16,
        worlds: ALL,
    },
    Case {
        what: "movdqu [edge - 5], xmm1",
        opcode: &[0xf3, 0x0f, 0x7f],
        reg: 1,
        immediate: &[],
        back: 5,
        len: 16,
        worlds: ALL,
    },
    Case {
        what: "vmovdqu [edge - 24], ymm1",
        opcode: &[0xc5, 0xfe, 0x7f],
        reg: 1,
        immediate: &[],
        back: 24,
        len: 32,
        worlds: WIDE,
    },
    Case {
        what: "fstp tword [edge - 9]",
        opcode: &[0xdb],
        reg: 7,
        immediate: &[],
        back: 9,
        len: 10,
        worlds: ALL,
    },
    Case {
        what: "fnstenv [edge - 6]",
        opcode: &[0xd9],
        reg: 6,
        immediate: &[],
        back: 6,
        len: 14,
        worlds: ALL,
    },
    Case {
        what: "fnsave [edge - 50]",
        opcode: &[0xdd],
        reg: 6,
        immediate: &[],
        back: 50,
        len: 94,
        worlds: ALL,
    },
    Case {
        what: "fxsave [edge - 0x100]",
        opcode: &[0x0f, 0xae],
        reg: 0,
        immediate: &[],
        back: 0x100,
        len: 512,
        worlds: ALL,
    },
    Case {
        what: "xsave [edge - 0x100]",
        opcode: &[0x0f, 0xae],
        reg: 4,
        immediate: &[],
        back: 0x100,
        len: 832,
        worlds: ALL,
    },
    // The same area with the edge further along it: under the header, at
    // the start of the AVX component, and inside that component.
    Case {
        what: "xsave [edge - 0x200]",
        opcode: &[0x0f, 0xae],
        reg: 4,
        immediate: &[],
        back: 0x200,
        len: 832,
        worlds: ALL,
    },
    Case {
        what: "xsave [edge - 0x240]",
        opcode: &[0x0f, 0xae],
        reg: 4,
        immediate: &[],
        back: 0x240,
        len: 832,
        worlds: ALL,
    },
    Case {
        what: "xsave [edge - 0x280]",
        opcode: &[0x0f, 0xae],
        reg: 4,
        immediate: &[],
        back: 0x280,
        len: 832,
        worlds: ALL,
    },
    Case {
        what: "xsaveopt [edge - 0x280]",
        opcode: &[0x0f, 0xae],
        reg: 6,
        immediate: &[],
        back: 0x280,
        len: 832,
        worlds: ALL,
    },
    Case {
        what: "xsavec [edge - 0x240]",
        opcode: &[0x0f, 0xc7],
        reg: 4,
        immediate: &[],
        back: 0x240,
        len: 832,
        worlds: ALL,
    },
    Case {
        what: "xsavec [edge - 0x280]",
        opcode: &[0x0f, 0xc7],
        reg: 4,
        immediate: &[],
        back: 0x280,
        len: 832,
        worlds: ALL,
    },
];

/// The vector and error code of a fault exit.
fn fault_of(exit: &Exit) -> (u8, u32) {
    assert_eq!(exit.reason, ExitReason::FAULT);
    let detail = FaultDetail::from_detail(exit.detail);
    (detail.vector, detail.error.expect("a page fault has one"))
}

/// The page-fault error code's bits: the page was present, and the access
/// was a write.
const PRESENT: u32 = 1;
const WRITE: u32 = 2;

/// The bytes of RAM under and around the edge: the page before it and the
/// refused page's own RAM, which is still there underneath.
fn snapshot(pc: &Pc, world: World) -> Vec<u8> {
    let first = world.edge_physical() - 0x1000;
    (0..0x2000)
        .map(|i| pc.ram.read_u8(first + i).unwrap())
        .collect()
}

#[test]
fn a_store_onto_a_refused_page_writes_nothing_and_names_the_first_refused_byte() {
    for case in STORES {
        for &world in case.worlds {
            for how in [Refusal::Unmapped, Refusal::ReadOnly] {
                for watched in [false, true] {
                    // The x87 images are fourteen bytes longer where the
                    // operand size is thirty-two bits.
                    let x87 = matches!(case.opcode, [0xd9] | [0xdd]);
                    let len = case.len + if x87 && world != World::Pm16 { 14 } else { 0 };
                    let what = alloc::format!("{}, {world:?}, {how:?}, {watched}", case.what);
                    let pc = world.build();
                    let (origin, code_at) = world.origin();
                    let store = world.insn(case.opcode, case.reg, case.back, case.immediate);
                    // Something to store that is not what memory holds.
                    let setup: &[u8] = &[0xd9, 0xe8]; // fld1
                    load(&pc, code_at, &[setup, &store]);
                    let mut regs = pc.regs();
                    regs.rax = 7; // and `XSAVE`'s feature mask
                    regs.rdx = 0;
                    pc.cpu.set_regs(regs);
                    {
                        let mut session = pc.cpu.session.lock();
                        session.state.sse.xmm[1] = [0x0102_0304_0506_0708, 0x1112_1314_1516_1718];
                        session.state.sse.ymm_hi[1] =
                            [0x2122_2324_2526_2728, 0x3132_3334_3536_3738];
                    }
                    let edge = world.edge_physical();
                    pc.write(edge - 0x1000, &[0xee; 0x2000]);
                    // An `XSAVE` header that is not garbage.
                    let area = edge.wrapping_add_signed(-case.back);
                    if len == 832 {
                        pc.write(area + 512, &[0; 64]);
                    }
                    let mapping = refuse(&pc, edge, how);
                    assert_ne!(pc.cpu.step(), 0);
                    let before = (snapshot(&pc, world), pc.regs());
                    let log = watched.then(|| watch_all(&pc));

                    let (_, exit) = pc.cpu.step_to_exit();
                    let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
                    let present = if how == Refusal::ReadOnly { PRESENT } else { 0 };
                    assert_eq!(fault_of(&exit), (14, present | WRITE), "{what}");
                    assert_eq!(
                        (exit.address, exit.access),
                        (world.edge(), Access::Write),
                        "{what}: the byte a handler has to make writable"
                    );
                    assert_eq!(exit.pc, origin + 2, "{what}");
                    assert!(before == (snapshot(&pc, world), pc.regs()), "{what}: torn");
                    if let Some(log) = &log {
                        // Not even the header `XSAVE` loads before it stores:
                        // the area was refused first.
                        assert!(log.is_empty(), "{what}: {:?}", log.snapshot());
                    }

                    // The handler maps the page and the instruction is made
                    // again: now it stores, and the records are its bytes.
                    pc.cpu
                        .space()
                        .unwrap()
                        .topology()
                        .unmap(mapping)
                        .expect("the mapping is there");
                    let (_, exit) = pc.cpu.step_to_exit();
                    assert_eq!(exit, None, "{what}: the page is there now");
                    assert!(before.0 != snapshot(&pc, world), "{what}: stored");
                    if let Some(log) = &log {
                        let seen = log.take();
                        let linear = world.edge().wrapping_add_signed(-case.back);
                        let first = linear + edge - world.edge();
                        let mut stored = 0;
                        for access in seen.iter().filter(|a| a.is_store()) {
                            assert!(access.address() >= linear, "{what}");
                            assert!(
                                access.address() + u64::from(access.width()) <= linear + len,
                                "{what}"
                            );
                            stored += u64::from(access.width());
                            let at = access.address() - linear + first;
                            for (i, byte) in access.bytes().iter().enumerate() {
                                assert_eq!(pc.ram.read_u8(at + i as u64).unwrap(), *byte, "{what}");
                            }
                        }
                        assert!(stored > 0 && stored <= len, "{what}");
                        if len <= 32 {
                            assert_eq!(seen.len(), 1, "{what}: one operand");
                            assert_eq!(stored, len, "{what}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn an_extended_state_save_is_not_refused_for_a_page_it_would_not_write() {
    // The legacy region is on the refused page and the header and the AVX
    // component on the page after it. A save that was asked for nothing in
    // the legacy region writes nothing there, so it is made: `XSAVE` with
    // an empty mask rewrites `XSTATE_BV` alone, and `XSAVEC` asked for AVX
    // writes the two header fields and that component.
    for world in [World::Pm16, World::Pm32, World::Long] {
        for (what, opcode, mask, written) in [
            ("xsave, nothing requested", &[0x0f, 0xae][..], 0u64, 8u64),
            ("xsavec, AVX requested", &[0x0f, 0xc7][..], 4, 16 + 128),
        ] {
            let what = alloc::format!("{what}, {world:?}");
            let pc = world.build();
            let (_, code_at) = world.origin();
            // 512 bytes before the end of the refused page.
            load(&pc, code_at, &[&world.insn(opcode, 4, -0xe00, &[])]);
            let mut regs = pc.regs();
            regs.rax = mask;
            regs.rdx = 0;
            pc.cpu.set_regs(regs);
            pc.cpu.session.lock().state.sse.ymm_hi[1] = [0x2122_2324_2526_2728, 1];
            let edge = world.edge_physical();
            pc.write(edge, &[0xee; 0x1000]);
            pc.write(edge + 0x1000, &[0; 0x400]);
            refuse(&pc, edge, Refusal::Unmapped);
            let log = watch_all(&pc);
            let (_, exit) = pc.cpu.step_to_exit();
            assert_eq!(exit, None, "{what}");
            let stores: Vec<MemAccess> = log.take().into_iter().filter(|a| a.is_store()).collect();
            assert!(!stores.is_empty(), "{what}");
            let wide = if world == World::Long { 128 } else { 0 };
            let total: u64 = stores.iter().map(|a| u64::from(a.width())).sum();
            assert_eq!(total, written + if mask == 4 { wide } else { 0 }, "{what}");
            for access in &stores {
                assert!(
                    access.address() >= world.edge() + 0x1000,
                    "{what}: {access:?}"
                );
            }
        }
    }
}

#[test]
fn an_extended_state_save_that_page_faults_past_its_header_writes_nothing() {
    // Not the address space this time but the page tables: nothing is
    // mapped above 6 MiB in the long-mode world, and the area ends there —
    // the legacy region and the header below, the AVX component above.
    const END: u64 = ALIAS + 0x20_0000;
    for (what, opcode, back) in [
        ("xsave", &[0x0f, 0xae][..], 0x240u64),
        ("xsave", &[0x0f, 0xae][..], 0x280),
        ("xsavec", &[0x0f, 0xc7][..], 0x240),
        ("xsavec", &[0x0f, 0xc7][..], 0x2c0),
    ] {
        let what = alloc::format!("{what} [end - {back:#x}]");
        let pc = World::Long.build();
        let mut code = Vec::from(opcode);
        code.extend_from_slice(&[4 << 3 | 4, 0x25]);
        code.extend_from_slice(&((END - back) as u32).to_le_bytes());
        load(&pc, at::CODE0, &[&code]);
        let mut regs = pc.regs();
        regs.rax = 7;
        regs.rdx = 0;
        pc.cpu.set_regs(regs);
        {
            let mut session = pc.cpu.session.lock();
            session.state.sse.xmm[1] = [0x0102_0304_0506_0708, 0x1112_1314_1516_1718];
            session.state.sse.ymm_hi[1] = [0x2122_2324_2526_2728, 0x3132_3334_3536_3738];
        }
        // The last megabytes of the alias are the last of what it maps.
        let physical = ALIASED + 0x20_0000 - 0x1000;
        pc.write(physical, &[0xee; 0x1000]);
        pc.write(physical + 0x1000 - back + 512, &[0; 64]);
        let before: Vec<u8> = (0..0x1000)
            .map(|i| pc.ram.read_u8(physical + i).unwrap())
            .collect();
        let log = watch_all(&pc);
        let (_, exit) = pc.cpu.step_to_exit();
        let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
        assert_eq!(fault_of(&exit), (14, WRITE), "{what}");
        assert_eq!((exit.address, exit.access), (END, Access::Write), "{what}");
        let after: Vec<u8> = (0..0x1000)
            .map(|i| pc.ram.read_u8(physical + i).unwrap())
            .collect();
        assert!(before == after, "{what}: torn");
        assert!(log.is_empty(), "{what}: {:?}", log.snapshot());
    }
}

#[test]
fn a_byte_masked_store_onto_a_refused_page_writes_nothing() {
    // `maskmovdqu xmm1, xmm2` and `maskmovq mm1, mm2` at `[DS:rDI]`, the
    // window four bytes before the edge: bytes 0 and 2 are selected before
    // it and byte 6 after.
    for world in [World::Pm16, World::Pm32, World::Long] {
        for code in [&[0x66, 0x0f, 0xf7, 0xca][..], &[0x0f, 0xf7, 0xca][..]] {
            for how in [Refusal::Unmapped, Refusal::ReadOnly] {
                let what = alloc::format!("{} bytes, {world:?}, {how:?}", code.len());
                let pc = world.build();
                let (_, code_at) = world.origin();
                load(&pc, code_at, &[code]);
                let mut regs = pc.regs();
                regs.rdi = match world {
                    World::Pm16 => world.edge() - DATA16 - 4,
                    _ => world.edge() - 4,
                };
                pc.cpu.set_regs(regs);
                {
                    let mut session = pc.cpu.session.lock();
                    session.state.sse.xmm[1] = [0x0807_0605_0403_0201, 0];
                    session.state.sse.xmm[2] = [0x0080_0000_0080_0080, 0];
                    session.state.x87.set_mm(1, 0x0807_0605_0403_0201);
                    session.state.x87.set_mm(2, 0x0080_0000_0080_0080);
                }
                let edge = world.edge_physical();
                pc.write(edge - 0x1000, &[0xee; 0x2000]);
                let mapping = refuse(&pc, edge, how);
                let before = snapshot(&pc, world);
                let log = watch_all(&pc);
                let (_, exit) = pc.cpu.step_to_exit();
                let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
                let present = if how == Refusal::ReadOnly { PRESENT } else { 0 };
                assert_eq!(fault_of(&exit), (14, present | WRITE), "{what}");
                assert_eq!(exit.address, world.edge() + 2, "{what}: the selected byte");
                assert!(before == snapshot(&pc, world), "{what}: torn");
                assert!(log.is_empty(), "{what}: {:?}", log.snapshot());

                pc.cpu
                    .space()
                    .unwrap()
                    .topology()
                    .unmap(mapping)
                    .expect("the mapping is there");
                let (_, exit) = pc.cpu.step_to_exit();
                assert_eq!(exit, None, "{what}: the page is there now");
                let seen: Vec<(u64, Option<u64>)> = log
                    .take()
                    .iter()
                    .map(|a| (a.address() + 4 - world.edge(), a.value()))
                    .collect();
                assert_eq!(seen, [(0, Some(1)), (2, Some(3)), (6, Some(7))], "{what}");
            }
        }
    }
}

#[test]
fn a_store_whose_first_page_is_refused_names_its_first_byte_and_leaves_the_second_alone() {
    // The refused page is the one the store starts on; the page after it is
    // ordinary RAM.
    for world in [World::Pm16, World::Pm32, World::Long] {
        for (what, opcode, reg, back) in [
            ("mov [end - 2], eax", &[0x66u8, 0x89][..], 0u8, -0xffei64),
            ("movdqu [end - 8], xmm1", &[0xf3, 0x0f, 0x7f][..], 1, -0xff8),
        ] {
            // In a 32-bit code segment the prefix would make it a word, of
            // which one byte is still on each page.
            let pc = world.build();
            let (_, code_at) = world.origin();
            let store = world.insn(opcode, reg, back, &[]);
            load(&pc, code_at, &[&store]);
            let edge = world.edge_physical();
            pc.write(edge, &[0xee; 0x2000]);
            refuse(&pc, edge, Refusal::Unmapped);
            let before = (0..0x1000)
                .map(|i| pc.ram.read_u8(edge + 0x1000 + i).unwrap())
                .collect::<Vec<u8>>();
            let log = watch_all(&pc);
            let (_, exit) = pc.cpu.step_to_exit();
            let exit = exit.unwrap_or_else(|| panic!("{what}, {world:?}: no fault"));
            assert_eq!(fault_of(&exit), (14, WRITE), "{what}, {world:?}");
            assert_eq!(
                exit.address,
                world.edge().wrapping_add_signed(-back),
                "{what}, {world:?}"
            );
            let after = (0..0x1000)
                .map(|i| pc.ram.read_u8(edge + 0x1000 + i).unwrap())
                .collect::<Vec<u8>>();
            assert!(before == after, "{what}, {world:?}: torn");
            assert!(log.is_empty(), "{what}, {world:?}");
        }
    }
}

#[test]
fn a_load_off_the_end_of_a_mapping_names_the_first_refused_byte() {
    for world in [World::Pm16, World::Pm32, World::Long] {
        // (what, opcode, register field, bytes before the edge)
        let loads: [(&str, &[u8], u8, i64); 4] = [
            ("mov ax/eax, [edge - 1]", &[0x8b], 0, 1),
            ("mov eax/ax, [edge - 1]", &[0x66, 0x8b], 0, 1),
            ("movdqu xmm1, [edge - 8]", &[0xf3, 0x0f, 0x6f], 1, 8),
            ("movdqu xmm1, [edge - 5]", &[0xf3, 0x0f, 0x6f], 1, 5),
        ];
        for (what, opcode, reg, back) in loads {
            let pc = world.build();
            let (origin, code_at) = world.origin();
            load(&pc, code_at, &[&world.insn(opcode, reg, back, &[])]);
            refuse(&pc, world.edge_physical(), Refusal::Unmapped);
            let before = pc.regs();
            let log = watch_all(&pc);
            let (_, exit) = pc.cpu.step_to_exit();
            let exit = exit.unwrap_or_else(|| panic!("{what}, {world:?}: no fault"));
            assert_eq!(fault_of(&exit), (14, 0), "{what}, {world:?}");
            assert_eq!(
                (exit.address, exit.access, exit.pc),
                (world.edge(), Access::Read, origin),
                "{what}, {world:?}: the byte a handler has to map"
            );
            assert_eq!(pc.regs(), before, "{what}, {world:?}");
            assert!(log.is_empty(), "{what}, {world:?}: half an operand");
        }
        // And one wholly on the refused page still names its own first byte.
        let pc = world.build();
        let (_, code_at) = world.origin();
        load(&pc, code_at, &[&world.insn(&[0x8b], 0, -0x10, &[])]);
        refuse(&pc, world.edge_physical(), Refusal::Unmapped);
        let (_, exit) = pc.cpu.step_to_exit();
        assert_eq!(exit.expect("refused").address, world.edge() + 0x10);
    }
}

#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
mod engines {
    use super::*;
    use crate::Engine;

    /// What a host sees of `code` executed at [`at::CODE0`] on `engine`
    /// with the page at the edge refused: the exit, the registers, and the
    /// RAM either side of the edge.
    fn outcome(engine: Engine, world: World, code: &[u8]) -> (Option<Exit>, crate::Regs, Vec<u8>) {
        let pc = super::super::engines::on(engine, world == World::Long);
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        let edge = world.edge_physical();
        pc.write(edge - 0x1000, &[0xee; 0x2000]);
        // A loop first, so that a translating engine has blocks to run the
        // access from: `mov ecx, 50; l: dec ecx; jnz l`.
        let warm: &[u8] = &[0xb9, 0x32, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xfc];
        load(&pc, at::CODE0, &[warm, code]);
        refuse(&pc, edge, Refusal::Unmapped);
        let mut regs = pc.regs();
        regs.rax = 0x1122_3344_5566_7788;
        regs.rip = at::CODE0;
        pc.cpu.set_regs(regs);
        pc.cpu.session.lock().state.halted = false;
        let run = pc.cpu.run_to_exit_ticks(1_000_000);
        (run.exit, pc.regs(), snapshot(&pc, world))
    }

    #[test]
    fn every_engine_refuses_the_same_byte_and_writes_nothing() {
        for world in [World::Pm32, World::Long] {
            let cases: [(&str, Vec<u8>, bool); 3] = [
                ("mov [edge - 2], eax", world.insn(&[0x89], 0, 2, &[]), true),
                ("mov eax, [edge - 2]", world.insn(&[0x8b], 0, 2, &[]), false),
                (
                    "movdqu [edge - 8], xmm1",
                    world.insn(&[0xf3, 0x0f, 0x7f], 1, 8, &[]),
                    true,
                ),
            ];
            for (what, code, store) in cases {
                let (exit, regs, ram) = outcome(Engine::Interp, world, &code);
                let fault = exit.unwrap_or_else(|| panic!("{what}, {world:?}: no fault"));
                let access = if store { Access::Write } else { Access::Read };
                assert_eq!(
                    (fault.address, fault.access),
                    (world.edge(), access),
                    "{what}, {world:?}"
                );
                assert_eq!(fault.pc, at::CODE0 + 9, "{what}, {world:?}");
                assert!(ram.iter().all(|&b| b == 0xee), "{what}, {world:?}: torn");
                for engine in [Engine::Jit, Engine::JitHost] {
                    let got = outcome(engine, world, &code);
                    assert!(
                        got == (exit, regs, ram.clone()),
                        "{what}, {world:?}, {engine:?}: {:?} and not {:?}",
                        got.0,
                        exit
                    );
                }
            }
        }
    }
}
