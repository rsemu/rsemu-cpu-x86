//! The operands the interpreter moves in more than one transfer, and the
//! instructions that touch only part of theirs: state images held against
//! what the bus saw, gathers and masked moves an element at a time, and the
//! segment limit of a 16-bit protected-mode task.

use alloc::collections::BTreeSet;
use alloc::vec;

use rsemu_core::space::{AccessConstraints, MemAttrs, MemOps, MemResult, Region};

use super::*;
use crate::hostexit::FaultDetail;

/// A page that is a device rather than RAM: it holds bytes as RAM does, and
/// keeps every byte the processor moved over the bus to or from it.
///
/// What the records of an instruction are held against. It is told about an
/// access by the address space, below everything the observer hangs off, so
/// the two agree only if the interpreter reports what it does.
#[derive(Debug)]
struct Bus {
    state: Mutex<BusState>,
}

/// The page's bytes, and `(kind, offset, byte)` for each one moved.
#[derive(Debug)]
struct BusState {
    cells: Vec<u8>,
    moved: Vec<(MemAccessKind, u64, u8)>,
}

impl Bus {
    const LEN: u64 = 0x1000;

    /// Put a page of `fill` over the RAM at physical `at`.
    fn map(pc: &Pc, at: u64, fill: u8) -> Arc<Bus> {
        let bus = Arc::new(Bus {
            state: Mutex::with_rank(
                LockRank::LEAF,
                BusState {
                    cells: vec![fill; Bus::LEN as usize],
                    moved: Vec::new(),
                },
            ),
        });
        pc.cpu
            .space()
            .expect("the core has its space")
            .topology()
            .map_with_priority(Region::io("bus", Bus::LEN, bus.clone()), at, 1)
            .expect("over the RAM");
        bus
    }

    /// What was moved since the last call.
    fn take(&self) -> Vec<(MemAccessKind, u64, u8)> {
        ::core::mem::take(&mut self.state.lock().moved)
    }

    fn cells(&self) -> Vec<u8> {
        self.state.lock().cells.clone()
    }

    /// Set bytes the way a host does: not a bus access.
    fn poke(&self, offset: u64, bytes: &[u8]) {
        let at = offset as usize;
        self.state.lock().cells[at..at + bytes.len()].copy_from_slice(bytes);
    }
}

impl MemOps for Bus {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        let mut state = self.state.lock();
        for (i, slot) in dst.iter_mut().enumerate() {
            let at = offset + i as u64;
            *slot = state.cells[at as usize];
            if !attrs.debug {
                state.moved.push((Load, at, *slot));
            }
        }
        Ok(())
    }

    fn write(&self, offset: u64, src: &[u8], attrs: MemAttrs) -> MemResult {
        let mut state = self.state.lock();
        for (i, byte) in src.iter().enumerate() {
            let at = offset + i as u64;
            state.cells[at as usize] = *byte;
            if !attrs.debug {
                state.moved.push((Store, at, *byte));
            }
        }
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

/// Execute one instruction and take what it reported.
fn step(pc: &Pc, log: &AccessLog) -> Vec<MemAccess> {
    assert_ne!(pc.cpu.step(), 0, "the core is running");
    log.take()
}

/// Hold the records of the instruction at `insn` against what `bus`, whose
/// first byte is at linear address `linear`, saw it do: the same bytes at
/// the same addresses, each exactly once, loads before stores, each kind in
/// ascending order with no record over another, and every store in memory.
///
/// Returns how many bytes were loaded and how many stored.
fn against_bus(seen: &[MemAccess], bus: &Bus, linear: u64, insn: u64) -> (usize, usize) {
    let mut reported = Vec::new();
    let mut last: Option<(bool, u64)> = None;
    for access in seen {
        assert_eq!(access.pc(), insn);
        assert!((1..=MemAccess::MAX_WIDTH).contains(&usize::from(access.width())));
        if let Some((store, end)) = last {
            assert!(store <= access.is_store(), "loads before stores");
            if store == access.is_store() {
                assert!(access.address() >= end, "ascending, none over another");
            }
        }
        last = Some((
            access.is_store(),
            access.address() + u64::from(access.width()),
        ));
        for (i, byte) in access.bytes().iter().enumerate() {
            reported.push((access.is_store(), access.address() + i as u64, *byte));
        }
    }
    let mut moved: Vec<(bool, u64, u8)> = bus
        .take()
        .into_iter()
        .map(|(kind, offset, byte)| (kind.is_store(), linear + offset, byte))
        .collect();
    moved.sort_unstable();
    assert_eq!(reported, moved, "the records are what the bus saw");
    let cells = bus.cells();
    for &(store, address, byte) in &reported {
        if store {
            assert_eq!(cells[(address - linear) as usize], byte);
        }
    }
    let stores = reported.iter().filter(|r| r.0).count();
    (reported.len() - stores, stores)
}

/// The records of one image of `len` bytes at `first` that has no gaps: each
/// begins where the one before it ended, and none but the last is short of
/// what the next transfer — eight bytes at most — would have overfilled.
fn contiguous(seen: &[MemAccess], first: u64, len: u64) {
    let mut next = first;
    for (i, access) in seen.iter().enumerate() {
        assert_eq!(access.address(), next);
        next += u64::from(access.width());
        if i + 1 != seen.len() {
            assert!(usize::from(access.width()) > MemAccess::MAX_WIDTH - 8);
        }
    }
    assert_eq!(next, first + len);
}

/// The addresses the records of `kind` cover.
fn covered(seen: &[MemAccess], kind: MemAccessKind) -> BTreeSet<u64> {
    seen.iter()
        .filter(|a| a.kind() == kind)
        .flat_map(|a| a.address()..a.address() + u64::from(a.width()))
        .collect()
}

fn set_ymm(pc: &Pc, n: usize, q: [u64; 4]) {
    let mut session = pc.cpu.session.lock();
    session.state.sse.xmm[n] = [q[0], q[1]];
    session.state.sse.ymm_hi[n] = [q[2], q[3]];
}

fn ymm(pc: &Pc, n: usize) -> [u64; 4] {
    let session = pc.cpu.session.lock();
    let (lo, hi) = (session.state.sse.xmm[n], session.state.sse.ymm_hi[n]);
    [lo[0], lo[1], hi[0], hi[1]]
}

/// Eight doublewords as a `YMM` register holds them.
fn dwords(d: [u32; 8]) -> [u64; 4] {
    ::core::array::from_fn(|i| u64::from(d[2 * i]) | (u64::from(d[2 * i + 1]) << 32))
}

/// A part at the x86-64-v3 level — AVX2, and so the gathers — in [`long`]'s
/// world.
fn long_v3() -> Pc {
    long_from(protected(Features::X86_64_V3))
}

/// The vector and the error code of a fault the host was handed.
fn fault_of(exit: &Exit) -> (u8, Option<u32>) {
    assert_eq!(exit.reason, ExitReason::FAULT);
    let detail = FaultDetail::from_detail(exit.detail);
    (detail.vector, detail.error)
}

const VEC_SS: u8 = 12;
const VEC_GP: u8 = 13;
const VEC_PF: u8 = 14;

#[test]
fn an_x87_environment_and_state_image_agree_with_the_bus_at_both_widths() {
    // The 16-bit forms are fourteen and ninety-four bytes, the 32-bit ones
    // twenty-eight and a hundred and eight; an operand-size prefix asks a
    // code segment for the form that is not its own (*Intel SDM* volume 1
    // §8.1.10, figures 8-9 to 8-12).
    for (sixteen, prefix) in [(false, false), (false, true), (true, false), (true, true)] {
        let wide = sixteen == prefix;
        let pc = if sixteen { pm16() } else { pm32() };
        let (linear, code, origin) = if sixteen {
            (DATA16 + 0x4000, CODE16 + IP16, IP16)
        } else {
            (0x30_0000, at::CODE0, at::CODE0)
        };
        let bus = Bus::map(&pc, linear, 0xcc);
        // Neither aligned to anything.
        let (env, image) = (0x41u64, 0x103u64);
        let insn = |opcode: u8, extension: u8, offset: u64| {
            let mut bytes = Vec::new();
            if prefix {
                bytes.push(0x66);
            }
            bytes.push(opcode);
            if sixteen {
                bytes.push(extension << 3 | 6); // [disp16]
                bytes.extend_from_slice(&(0x4000 + offset as u16).to_le_bytes());
            } else {
                bytes.push(extension << 3 | 5); // [disp32]
                bytes.extend_from_slice(&((linear + offset) as u32).to_le_bytes());
            }
            bytes
        };
        let program = [
            Vec::from([0xd9, 0xe8]), // fld1
            Vec::from([0xd9, 0xeb]), // fldpi
            insn(0xd9, 6, env),      // fnstenv
            insn(0xd9, 4, env),      // fldenv
            insn(0xdd, 6, image),    // fnsave
            insn(0xdd, 4, image),    // frstor
        ];
        let refs: Vec<&[u8]> = program.iter().map(Vec::as_slice).collect();
        let starts = load(&pc, code, &refs);
        assert_ne!(pc.cpu.step(), 0);
        assert_ne!(pc.cpu.step(), 0);
        let log = watch_all(&pc);
        let env_len: u64 = if wide { 28 } else { 14 };
        let image_len = env_len + 80;
        let what = alloc::format!("sixteen = {sixteen}, prefix = {prefix}");

        let seen = step(&pc, &log);
        let moved = against_bus(&seen, &bus, linear, origin + starts[2]);
        assert_eq!(moved, (0, env_len as usize), "fnstenv, {what}");
        assert_eq!(seen.len(), 1, "an environment is one operand");
        assert_eq!(seen[0].address(), linear + env);

        let seen = step(&pc, &log);
        let moved = against_bus(&seen, &bus, linear, origin + starts[3]);
        assert_eq!(moved, (env_len as usize, 0), "fldenv, {what}");
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].address(), linear + env);

        let seen = step(&pc, &log);
        let moved = against_bus(&seen, &bus, linear, origin + starts[4]);
        assert_eq!(moved, (0, image_len as usize), "fnsave, {what}");
        contiguous(&seen, linear + image, image_len);

        let seen = step(&pc, &log);
        let moved = against_bus(&seen, &bus, linear, origin + starts[5]);
        assert_eq!(moved, (image_len as usize, 0), "frstor, {what}");
        contiguous(&seen, linear + image, image_len);

        // Nothing either side of either image was touched.
        let cells = bus.cells();
        for (at, len) in [(env, env_len), (image, image_len)] {
            assert_eq!(cells[(at - 1) as usize], 0xcc);
            assert_eq!(cells[(at + len) as usize], 0xcc);
        }
    }
}

#[test]
fn an_extended_state_image_agrees_with_the_bus_in_every_form() {
    // Four areas, each 64-byte aligned as the instructions require.
    const FX: u64 = 0;
    const STANDARD: u64 = 0x200;
    const COMPACTED: u64 = 0x580;
    const OPTIMIZED: u64 = 0x8c0;
    const HEADER: u64 = 512;
    for sixty_four in [false, true] {
        let pc = if sixty_four { long() } else { pm32() };
        // In 64-bit mode through a page whose translation is not the
        // identity.
        let (physical, linear) = if sixty_four {
            (ALIASED + 0x4000, ALIAS + 0x4000)
        } else {
            (0x30_0000, 0x30_0000)
        };
        let bus = Bus::map(&pc, physical, 0xcc);
        // What an operating system does before it first saves into an area:
        // `XRSTOR` refuses a header with anything in its reserved bytes.
        for area in [STANDARD, COMPACTED, OPTIMIZED] {
            bus.poke(area + HEADER, &[0; 64]);
        }
        set_ymm(&pc, 1, [0x1111, 0x2222, 0, 0]);
        set_ymm(&pc, 2, [0x3333, 0x4444, 0x5555, 0x6666]);
        let mut regs = pc.regs();
        regs.rax = 7; // x87, SSE and AVX
        regs.rdx = 0;
        pc.cpu.set_regs(regs);
        // `[disp32]` by way of a SIB byte, which means the same in both
        // modes; `REX.W` asks 64-bit mode for the 64-bit x87 pointers.
        let insn = |opcode: u8, extension: u8, area: u64| {
            let mut bytes = Vec::new();
            if sixty_four {
                bytes.push(0x48);
            }
            bytes.extend_from_slice(&[0x0f, opcode, extension << 3 | 4, 0x25]);
            bytes.extend_from_slice(&((linear + area) as u32).to_le_bytes());
            bytes
        };
        let program = [
            Vec::from([0xd9, 0xe8]),  // fld1
            insn(0xae, 0, FX),        // fxsave
            insn(0xae, 1, FX),        // fxrstor
            insn(0xae, 4, STANDARD),  // xsave
            insn(0xae, 5, STANDARD),  // xrstor
            insn(0xae, 6, OPTIMIZED), // xsaveopt
            insn(0xc7, 4, COMPACTED), // xsavec
            insn(0xae, 5, COMPACTED), // xrstor
            insn(0xae, 5, OPTIMIZED), // xrstor
        ];
        let refs: Vec<&[u8]> = program.iter().map(Vec::as_slice).collect();
        let starts = load(&pc, at::CODE0, &refs);
        assert_ne!(pc.cpu.step(), 0);
        let log = watch_all(&pc);
        let mut next = 1;
        // One instruction: its records against the bus, the bytes it loaded
        // and stored, and the addresses of each kind relative to `area`.
        let mut one = |area: u64| {
            let seen = step(&pc, &log);
            let moved = against_bus(&seen, &bus, linear, at::CODE0 + starts[next]);
            assert_eq!(
                seen[0].physical(),
                Some(physical + (seen[0].address() - linear))
            );
            next += 1;
            let relative = |kind| -> BTreeSet<u64> {
                covered(&seen, kind)
                    .into_iter()
                    .map(|a| a - linear - area)
                    .collect()
            };
            (moved, relative(Load), relative(Store))
        };
        let has = |set: &BTreeSet<u64>, range: ::core::ops::Range<u64>| {
            range.clone().all(|a| set.contains(&a))
        };
        // The legacy region: the control word, `MXCSR`, `ST(0)`, and as many
        // `XMM` registers as the mode has (*Intel SDM* volume 1 §13.4.1).
        let xmm_end: u64 = if sixty_four { 416 } else { 288 };
        let ymm_end: u64 = 576 + (xmm_end - 160);
        let legacy = |set: &BTreeSet<u64>, xmm_end: u64| {
            has(set, 0..2) && has(set, 24..28) && has(set, 32..42) && has(set, 160..xmm_end)
        };

        // FXSAVE and FXRSTOR: the legacy region and nothing past it.
        let ((loads, stores), _, stored) = one(FX);
        assert!(loads == 0 && stores > 0);
        assert!(legacy(&stored, 288));
        assert!(stored.iter().all(|&a| a < 512));
        let ((loads, stores), loaded, _) = one(FX);
        assert!(loads > 0 && stores == 0);
        assert!(legacy(&loaded, 288));
        assert!(loaded.iter().all(|&a| a < 512));

        // XSAVE reads `XSTATE_BV`, to keep the bits it was not asked about,
        // and writes it last.
        let ((loads, _), loaded, stored) = one(STANDARD);
        assert_eq!(loads, 8);
        assert!(has(&loaded, HEADER..HEADER + 8));
        assert!(legacy(&stored, xmm_end));
        assert!(has(&stored, HEADER..HEADER + 8) && !stored.contains(&(HEADER + 8)));
        assert!(has(&stored, 576..ymm_end));
        assert!(!stored.contains(&xmm_end) && !stored.contains(&ymm_end));
        assert_eq!(bus.cells()[(STANDARD + HEADER) as usize], 7);
        let standard = stored;

        let ((_, stores), loaded, _) = one(STANDARD);
        assert_eq!(stores, 0, "a restore stores nothing");
        assert!(legacy(&loaded, xmm_end));
        assert!(has(&loaded, HEADER..HEADER + 16));
        assert!(has(&loaded, 576..ymm_end));
        assert!(!loaded.contains(&xmm_end) && !loaded.contains(&ymm_end));

        // XSAVEOPT may leave out what it need not write; this one does not.
        let ((loads, _), _, stored) = one(OPTIMIZED);
        assert_eq!(loads, 8);
        assert_eq!(stored, standard);

        // XSAVEC writes both header fields outright and reads neither.
        let ((loads, _), _, stored) = one(COMPACTED);
        assert_eq!(loads, 0);
        assert!(legacy(&stored, xmm_end));
        assert!(has(&stored, HEADER..HEADER + 16) && !stored.contains(&(HEADER + 16)));
        assert!(has(&stored, 576..ymm_end) && !stored.contains(&ymm_end));

        for _ in 0..2 {
            let ((loads, stores), loaded, _) = one(0);
            assert!(loads > 0 && stores == 0);
            assert!(!loaded.is_empty());
        }
        assert_eq!(ymm(&pc, 1), [0x1111, 0x2222, 0, 0]);
        assert_eq!(ymm(&pc, 2), [0x3333, 0x4444, 0x5555, 0x6666]);
    }
}

/// Where the gathers and the masked moves find their memory: in [`long`]'s
/// aliased megabytes, so not where its frame is.
const TABLE: u64 = ALIAS + 0x4000;
/// The first address [`long`] maps nothing at.
const UNMAPPED: u64 = 0x60_0000;
/// The sign of a doubleword mask element: the element is wanted.
const ON: u32 = 0x8000_0000;
/// A mask element with every bit but the one that matters.
const OFF: u32 = 0x7fff_ffff;

/// The doubleword the table holds at index `i`.
fn entry(i: u32) -> u32 {
    0x1000_0000 + i
}

/// [`long_v3`] with sixteen doublewords at [`TABLE`].
fn with_table() -> Pc {
    let pc = long_v3();
    for i in 0..16u32 {
        pc.write(ALIASED + 0x4000 + 4 * u64::from(i), &entry(i).to_le_bytes());
    }
    pc
}

/// `vpgatherdd ymm1, [TABLE + ymm2*4], ymm3`.
fn vpgatherdd() -> Vec<u8> {
    let mut code = Vec::from([0xc4, 0xe2, 0x65, 0x90, 0x0c, 0x95]);
    code.extend_from_slice(&(TABLE as u32).to_le_bytes());
    code
}

#[test]
fn a_gather_reports_the_elements_its_mask_selects_in_element_order() {
    let pc = with_table();
    let index = [5, 1, 0, 9, 3, 3, 7, 2];
    let mask = [ON, 0, ON, ON, OFF, ON | 1, 0, ON];
    set_ymm(&pc, 1, dwords([0xdddd_dddd; 8]));
    set_ymm(&pc, 2, dwords(index));
    set_ymm(&pc, 3, dwords(mask));
    load(&pc, at::CODE0, &[&vpgatherdd()]);
    let log = watch_all(&pc);
    let seen = step(&pc, &log);
    let wanted: Vec<usize> = (0..8).filter(|&i| mask[i] & ON != 0).collect();
    assert_eq!(wanted, [0, 2, 3, 5, 7]);
    // One load an element, in the order the elements are fetched — which is
    // not ascending — and the same address twice when two elements name it.
    let expected: Vec<Brief> = wanted
        .iter()
        .map(|&i| {
            let at = TABLE + 4 * u64::from(index[i]);
            (Load, at::CODE0, at, 4, Some(u64::from(entry(index[i]))))
        })
        .collect();
    assert_eq!(brief(&seen), expected);
    assert_eq!(
        seen[0].physical(),
        Some(ALIASED + 0x4000 + 4 * u64::from(index[0]))
    );
    let result: [u32; 8] = ::core::array::from_fn(|i| {
        if wanted.contains(&i) {
            entry(index[i])
        } else {
            0xdddd_dddd
        }
    });
    assert_eq!(ymm(&pc, 1), dwords(result));
    assert_eq!(ymm(&pc, 3), [0; 4], "the mask is spent");
}

#[test]
fn a_gather_of_quadwords_reports_eight_bytes_an_element() {
    let pc = with_table();
    set_ymm(&pc, 2, [3, 1, 0, 0]);
    set_ymm(&pc, 3, [0, 1 << 63, 0, 0]);
    // vgatherqpd xmm1, [TABLE + xmm2*8], xmm3
    let mut code = Vec::from([0xc4, 0xe2, 0xe1, 0x93, 0x0c, 0xd5]);
    code.extend_from_slice(&(TABLE as u32).to_le_bytes());
    load(&pc, at::CODE0, &[&code]);
    let log = watch_all(&pc);
    let seen = step(&pc, &log);
    let value = u64::from(entry(2)) | (u64::from(entry(3)) << 32);
    assert_eq!(brief(&seen), [(Load, at::CODE0, TABLE + 8, 8, Some(value))]);
    assert_eq!(ymm(&pc, 1), [0, value, 0, 0]);
}

#[test]
fn a_gather_that_faults_reports_the_elements_before_the_fault_and_the_rest_on_restart() {
    let pc = with_table();
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    // The third element is in a page nothing maps.
    let beyond = ((UNMAPPED - TABLE) / 4) as u32;
    let mut index = [4, 6, beyond, 1, 0, 2, 3, 5];
    set_ymm(&pc, 1, dwords([0xdddd_dddd; 8]));
    set_ymm(&pc, 2, dwords(index));
    set_ymm(&pc, 3, dwords([ON; 8]));
    load(&pc, at::CODE0, &[&vpgatherdd()]);
    let log = watch_all(&pc);
    let load_of = |i: usize, index: &[u32; 8]| -> Brief {
        let at = TABLE + 4 * u64::from(index[i]);
        (Load, at::CODE0, at, 4, Some(u64::from(entry(index[i]))))
    };

    let (_, exit) = pc.cpu.step_to_exit();
    let exit = exit.expect("the third element faults");
    assert_eq!(fault_of(&exit).0, VEC_PF);
    assert_eq!((exit.address, exit.access), (UNMAPPED, Access::Read));
    assert_eq!(
        brief(&log.take()),
        [load_of(0, &index), load_of(1, &index)],
        "the two elements fetched, and nothing for the one that faulted"
    );
    // The mask is the progress record: clear for what was fetched.
    let all = u32::MAX;
    assert_eq!(ymm(&pc, 3), dwords([0, 0, all, all, all, all, all, all]));
    assert_eq!(pc.regs().rip, at::CODE0);

    // The handler maps the page — here, the index is repaired — and the
    // instruction is executed again: only what is left is fetched.
    index[2] = 7;
    set_ymm(&pc, 2, dwords(index));
    let seen = step(&pc, &log);
    let rest: Vec<Brief> = (2..8).map(|i| load_of(i, &index)).collect();
    assert_eq!(brief(&seen), rest);
    assert_eq!(ymm(&pc, 1), dwords(index.map(entry)));
}

/// `opcode` of the `0F 38` map with a 256-bit `VEX` prefix, `ymm1` as its
/// register operand, `ymm<mask>` in `VEX.vvvv` and `[address]` as its memory
/// operand.
fn masked_move(opcode: u8, w: bool, mask: u8, address: u64) -> Vec<u8> {
    let vex = (u8::from(w) << 7) | ((!mask & 0xf) << 3) | 0x05;
    let mut code = Vec::from([0xc4, 0xe2, vex, opcode, 0x0c, 0x25]);
    code.extend_from_slice(&(address as u32).to_le_bytes());
    code
}

#[test]
fn a_masked_vector_move_reports_one_record_an_element_it_touches() {
    // (load, store, `VEX.W`, element size, name)
    let forms: [(u8, u8, bool, u8, &str); 4] = [
        (0x2c, 0x2e, false, 4, "vmaskmovps"),
        (0x2d, 0x2f, false, 8, "vmaskmovpd"),
        (0x8c, 0x8e, false, 4, "vpmaskmovd"),
        (0x8c, 0x8e, true, 8, "vpmaskmovq"),
    ];
    const TARGET: u64 = TABLE + 0x100;
    for (load_op, store_op, w, size, name) in forms {
        let pc = with_table();
        pc.write(ALIASED + 0x4100, &[0xee; 32]);
        // The mask in `ymm3` or `ymm4`: the sign of each element.
        let (mask, wanted): (u8, Vec<u64>) = if size == 4 {
            set_ymm(&pc, 3, dwords([OFF, ON, 0, 0, ON | 1, 0, ON, OFF]));
            (3, Vec::from([1, 4, 6]))
        } else {
            set_ymm(&pc, 4, [1 << 63, u64::MAX >> 1, 0, 1 << 63]);
            (4, Vec::from([0, 3]))
        };
        let size64 = u64::from(size);
        let element = |i: u64| -> u64 {
            let low = u64::from(entry((i * size64 / 4) as u32));
            if size == 4 {
                low
            } else {
                low | (u64::from(entry((i * 2 + 1) as u32)) << 32)
            }
        };
        let starts = load(
            &pc,
            at::CODE0,
            &[
                &masked_move(load_op, w, mask, TABLE),
                &masked_move(store_op, w, mask, TARGET),
            ],
        );
        let log = watch_all(&pc);

        let seen = step(&pc, &log);
        let loads: Vec<Brief> = wanted
            .iter()
            .map(|&i| (Load, at::CODE0, TABLE + i * size64, size, Some(element(i))))
            .collect();
        assert_eq!(brief(&seen), loads, "{name}");

        // What was loaded goes back out through the same mask.
        let seen = step(&pc, &log);
        let insn = at::CODE0 + starts[1];
        let stores: Vec<Brief> = wanted
            .iter()
            .map(|&i| (Store, insn, TARGET + i * size64, size, Some(element(i))))
            .collect();
        assert_eq!(brief(&seen), stores, "{name}");
        // And memory holds those elements and nothing else.
        for i in 0..32 / size64 {
            for b in 0..size64 {
                let at = i * size64 + b;
                let byte = pc.ram.read_u8(ALIASED + 0x4100 + at).unwrap();
                if wanted.contains(&i) {
                    assert_eq!(byte, element(i).to_le_bytes()[b as usize], "{name}");
                } else {
                    assert_eq!(byte, 0xee, "{name}: an element left alone");
                }
            }
        }
    }
}

#[test]
fn a_masked_vector_move_over_the_end_of_a_mapping_faults_only_for_a_wanted_element() {
    // Two doublewords mapped, the rest of the operand not.
    const EDGE: u64 = UNMAPPED - 8;
    const EDGE_PHYSICAL: u64 = ALIASED + 0x20_0000 - 8;
    let data = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    for (wanted_past_the_edge, store) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let pc = long_v3();
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        pc.write(
            EDGE_PHYSICAL,
            &[0xa1, 0xa2, 0xa3, 0xa4, 0xb1, 0xb2, 0xb3, 0xb4],
        );
        set_ymm(&pc, 1, dwords(data));
        let third = if wanted_past_the_edge { ON } else { 0 };
        set_ymm(&pc, 3, dwords([ON, ON, third, 0, 0, 0, 0, 0]));
        let opcode = if store { 0x2e } else { 0x2c }; // vmaskmovps
        load(&pc, at::CODE0, &[&masked_move(opcode, false, 3, EDGE)]);
        let log = watch_all(&pc);
        let (_, exit) = pc.cpu.step_to_exit();
        let what = alloc::format!("past = {wanted_past_the_edge}, store = {store}");
        if wanted_past_the_edge {
            let exit = exit.expect("the third element faults");
            assert_eq!(fault_of(&exit).0, VEC_PF, "{what}");
            let access = if store { Access::Write } else { Access::Read };
            assert_eq!((exit.address, exit.access), (UNMAPPED, access), "{what}");
        } else {
            assert!(exit.is_none(), "{what}: nothing wanted is unmapped");
        }
        // A store that faults has stored nothing: every wanted element is
        // checked before the first is written.
        if store && wanted_past_the_edge {
            assert_eq!(brief(&log.take()), [], "{what}");
            assert_eq!(pc.read32(EDGE_PHYSICAL), 0xa4a3_a2a1, "{what}: torn");
            assert_eq!(pc.read32(EDGE_PHYSICAL + 4), 0xb4b3_b2b1, "{what}: torn");
            continue;
        }
        // Otherwise the two elements in the mapped page were moved, and
        // they are all that is reported — the loads of a load that then
        // faulted included, since they were made.
        let expected: [Brief; 2] = if store {
            [
                (Store, at::CODE0, EDGE, 4, Some(0x11)),
                (Store, at::CODE0, EDGE + 4, 4, Some(0x22)),
            ]
        } else {
            [
                (Load, at::CODE0, EDGE, 4, Some(0xa4a3_a2a1)),
                (Load, at::CODE0, EDGE + 4, 4, Some(0xb4b3_b2b1)),
            ]
        };
        assert_eq!(brief(&log.take()), expected, "{what}");
        if store {
            assert_eq!(pc.read32(EDGE_PHYSICAL), 0x11, "{what}");
            assert_eq!(pc.read32(EDGE_PHYSICAL + 4), 0x22, "{what}");
        }
    }
}

#[test]
fn a_byte_masked_store_reports_one_record_a_byte_it_writes() {
    // MASKMOVQ in the 16-bit world: `DS:DI`, bytes 0, 3 and 7.
    let pc = pm16();
    pc.write(DATA16 + 0x2000, &[0xee; 8]);
    {
        let mut session = pc.cpu.session.lock();
        session.state.x87.set_mm(1, 0x0807_0605_0403_0201);
        session.state.x87.set_mm(2, 0x8000_0000_8000_0080);
    }
    let mut regs = pc.regs();
    regs.rdi = 0x2000;
    pc.cpu.set_regs(regs);
    load(&pc, CODE16 + IP16, &[&[0x0f, 0xf7, 0xca]]); // maskmovq mm1, mm2
    let log = watch_all(&pc);
    let seen = step(&pc, &log);
    assert_eq!(
        brief(&seen),
        [
            (Store, IP16, DATA16 + 0x2000, 1, Some(0x01)),
            (Store, IP16, DATA16 + 0x2003, 1, Some(0x04)),
            (Store, IP16, DATA16 + 0x2007, 1, Some(0x08)),
        ]
    );
    let mut now = [0u8; 8];
    for (i, byte) in now.iter_mut().enumerate() {
        *byte = pc.ram.read_u8(DATA16 + 0x2000 + i as u64).unwrap();
    }
    assert_eq!(now, [0x01, 0xee, 0xee, 0x04, 0xee, 0xee, 0xee, 0x08]);

    // MASKMOVDQU in 64-bit mode over the end of a mapping: a selected byte
    // past it faults, and none of the bytes before it has been stored.
    const EDGE: u64 = UNMAPPED - 4;
    const EDGE_PHYSICAL: u64 = ALIASED + 0x20_0000 - 4;
    let pc = long();
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    pc.write(EDGE_PHYSICAL, &[0xee; 4]);
    set_ymm(&pc, 1, [0x0807_0605_0403_0201, 0x100f_0e0d_0c0b_0a09, 0, 0]);
    // Bytes 0, 2 and 3 are mapped; 4 and 5 are not.
    set_ymm(&pc, 2, [0x0000_8080_8080_0080, 0, 0, 0]);
    let mut regs = pc.regs();
    regs.rdi = EDGE;
    pc.cpu.set_regs(regs);
    load(&pc, at::CODE0, &[&[0x66, 0x0f, 0xf7, 0xca]]); // maskmovdqu xmm1, xmm2
    let log = watch_all(&pc);
    let (_, exit) = pc.cpu.step_to_exit();
    let exit = exit.expect("the fifth byte faults");
    assert_eq!(fault_of(&exit).0, VEC_PF);
    assert_eq!((exit.address, exit.access), (UNMAPPED, Access::Write));
    assert_eq!(brief(&log.take()), []);
    assert_eq!(pc.read32(EDGE_PHYSICAL), 0xeeee_eeee);
}

/// [`pm16`] with the data segment cut to 4 KiB and the stack segment to
/// 36 KiB, both still based at [`DATA16`], and faults handed to the host.
fn pm16_limited() -> Pc {
    let pc = pm16();
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    let mut sys = pc.cpu.sys();
    sys.segs[usize::from(seg::DS)].limit = 0xfff;
    sys.segs[usize::from(seg::SS)].limit = 0x8fff;
    pc.cpu.set_sys(sys);
    pc
}

#[test]
fn an_access_over_a_16_bit_segment_limit_faults_and_is_not_reported() {
    // (what, instruction, the fault's vector, the bytes it must not touch)
    let refused: [(&str, &[u8], u8, u64); 7] = [
        // The last byte of the word is one past the limit.
        (
            "mov word [0x0fff], 0x1234",
            &[0xc7, 0x06, 0xff, 0x0f, 0x34, 0x12],
            VEC_GP,
            0xfff,
        ),
        ("mov ax, [0x0fff]", &[0xa1, 0xff, 0x0f], VEC_GP, 0xfff),
        (
            "mov byte [0x1000], 0x56",
            &[0xc6, 0x06, 0x00, 0x10, 0x56],
            VEC_GP,
            0x1000,
        ),
        // Sixteen bytes of which the first eight are inside the limit.
        (
            "movdqu [0x0ff8], xmm0",
            &[0xf3, 0x0f, 0x7f, 0x06, 0xf8, 0x0f],
            VEC_GP,
            0xff8,
        ),
        ("fnsave [0x0fc0]", &[0xdd, 0x36, 0xc0, 0x0f], VEC_GP, 0xfc0),
        // The stack segment's limit is a stack fault.
        ("mov [bp], ax", &[0x89, 0x46, 0x00], VEC_SS, 0x9000),
        ("push ax", &[0x50], VEC_SS, 0x8fff),
    ];
    for (what, code, vector, at) in refused {
        let pc = pm16_limited();
        pc.write(DATA16 + at - 8, &[0xee; 0x80]);
        let mut regs = pc.regs();
        regs.rbp = 0x9000;
        regs.rsp = 0x9001; // the pushed word would end one past the limit
        pc.cpu.set_regs(regs);
        load(&pc, CODE16 + IP16, &[code]);
        let log = watch_all(&pc);
        let (_, exit) = pc.cpu.step_to_exit();
        let exit = exit.unwrap_or_else(|| panic!("{what} faults"));
        assert_eq!(fault_of(&exit), (vector, Some(0)), "{what}");
        assert_eq!(exit.pc, IP16, "{what}");
        assert!(log.is_empty(), "{what}: {:?}", log.snapshot());
        for i in 0..0x80 {
            let byte = pc.ram.read_u8(DATA16 + at - 8 + i).unwrap();
            assert_eq!(byte, 0xee, "{what}: memory is as it was");
        }
    }

    // The limit is the last offset that may be used, and an access that
    // ends on it is an access like any other.
    let pc = pm16_limited();
    let mut regs = pc.regs();
    regs.rax = 0xbeef;
    regs.rbp = 0x8ffe;
    pc.cpu.set_regs(regs);
    let starts = load(
        &pc,
        CODE16 + IP16,
        &[
            &[0xc6, 0x06, 0xff, 0x0f, 0x56], // mov byte [0x0fff], 0x56
            &[0x89, 0x46, 0x00],             // mov [bp], ax
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    assert_eq!(
        brief(&log.take()),
        [
            (Store, IP16, DATA16 + 0xfff, 1, Some(0x56)),
            (Store, IP16 + starts[1], DATA16 + 0x8ffe, 2, Some(0xbeef)),
        ]
    );
}

#[test]
fn a_far_pointer_load_is_one_record_of_the_offset_and_the_selector() {
    const SELECTOR: u16 = 0x28;
    const BASE: u64 = 0x5_0000;
    let world = || {
        let pc = pm16_limited();
        pc.gdt(
            u64::from(SELECTOR >> 3),
            crate::testkit::descriptor(BASE, 0xffff, rights::DATA16),
        );
        // A 16:16 pointer at 0x0800 and a 16:32 one at 0x0810.
        pc.write(DATA16 + 0x800, &[0x34, 0x12, 0x28, 0x00]);
        pc.write(DATA16 + 0x810, &[0x78, 0x56, 0x34, 0x12, 0x28, 0x00]);
        pc
    };

    let pc = world();
    let starts = load(
        &pc,
        CODE16 + IP16,
        &[
            &[0xc4, 0x1e, 0x00, 0x08],       // les bx, [0x0800]
            &[0x66, 0xc4, 0x0e, 0x10, 0x08], // les ecx, [0x0810]
            &[0xc5, 0x36, 0x00, 0x08],       // lds si, [0x0800]
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    // The offset, then the selector above it: one operand, read whole.
    assert_eq!(
        brief(&log.take()),
        [
            (Load, IP16, DATA16 + 0x800, 4, Some(0x0028_1234)),
            (
                Load,
                IP16 + starts[1],
                DATA16 + 0x810,
                6,
                Some(0x0028_1234_5678)
            ),
            (Load, IP16 + starts[2], DATA16 + 0x800, 4, Some(0x0028_1234)),
        ]
    );
    let regs = pc.regs();
    assert_eq!((regs.es, regs.ds), (SELECTOR, SELECTOR));
    assert_eq!(
        (regs.rbx & 0xffff, regs.rcx & 0xffff_ffff, regs.rsi & 0xffff),
        (0x1234, 0x1234_5678, 0x1234)
    );
    let sys = pc.cpu.sys();
    assert_eq!(sys.segs[usize::from(seg::ES)].base, BASE);
    assert_eq!(sys.segs[usize::from(seg::DS)].base, BASE);

    // A selector the descriptor table has no entry for: the operand was
    // read, so the load is reported, and then the instruction faults.
    let pc = world();
    pc.write(DATA16 + 0x802, &[0x40, 0x01]);
    load(&pc, CODE16 + IP16, &[&[0xc4, 0x1e, 0x00, 0x08]]);
    let log = watch_all(&pc);
    let (_, exit) = pc.cpu.step_to_exit();
    assert_eq!(
        fault_of(&exit.expect("no such descriptor")),
        (VEC_GP, Some(0x140))
    );
    assert_eq!(
        brief(&log.take()),
        [(Load, IP16, DATA16 + 0x800, 4, Some(0x0140_1234))]
    );
    assert_eq!(pc.regs().es, 0x20, "and nothing was loaded");

    // A pointer whose selector lies past the segment limit: the operand was
    // never read, and half of one is not reported.
    let pc = world();
    load(&pc, CODE16 + IP16, &[&[0xc4, 0x1e, 0xfe, 0x0f]]); // les bx, [0x0ffe]
    let log = watch_all(&pc);
    let (_, exit) = pc.cpu.step_to_exit();
    assert_eq!(fault_of(&exit.expect("over the limit")), (VEC_GP, Some(0)));
    assert!(log.is_empty(), "{:?}", log.snapshot());
}

#[test]
fn a_vector_store_over_the_end_of_a_mapping_stores_and_reports_nothing() {
    // Sixteen and thirty-two bytes of which the first eight are mapped, and
    // an `m80fp` with only its exponent on the page that is not: the pages
    // are asked for before the first transfer, not by each.
    const EDGE_PHYSICAL: u64 = ALIASED + 0x20_0000 - 8;
    let stores: [(&str, &[u8]); 3] = [
        ("movdqu [EDGE], xmm1", &[0xf3, 0x0f, 0x7f, 0x0c, 0x25]),
        ("vmovdqu [EDGE], ymm1", &[0xc5, 0xfe, 0x7f, 0x0c, 0x25]),
        ("fstp tword [EDGE]", &[0xdb, 0x3c, 0x25]),
    ];
    for (what, opcode) in stores {
        let pc = long();
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        pc.write(EDGE_PHYSICAL, &[0xee; 8]);
        set_ymm(&pc, 1, [0x1111, 0x2222, 0x3333, 0x4444]);
        let mut store = Vec::from(opcode);
        store.extend_from_slice(&((UNMAPPED - 8) as u32).to_le_bytes());
        load(&pc, at::CODE0, &[&[0xd9, 0xe8], &store]); // fld1 first
        assert_ne!(pc.cpu.step(), 0);
        let log = watch_all(&pc);
        let (_, exit) = pc.cpu.step_to_exit();
        let exit = exit.unwrap_or_else(|| panic!("{what} faults"));
        assert_eq!(fault_of(&exit).0, VEC_PF, "{what}");
        assert_eq!(
            (exit.address, exit.access),
            (UNMAPPED, Access::Write),
            "{what}"
        );
        assert!(log.is_empty(), "{what}: {:?}", log.snapshot());
        for i in 0..8 {
            assert_eq!(pc.ram.read_u8(EDGE_PHYSICAL + i).unwrap(), 0xee, "{what}");
        }
    }
}
