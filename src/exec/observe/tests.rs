//! The access observer on the three worlds a user-mode consumer runs: 16-bit
//! protected mode with based segments, flat 32-bit protected mode, and
//! 64-bit long mode with a page mapped away from its linear address.

use alloc::sync::Arc;
use alloc::vec::Vec;

use rsemu_core::device::{Device, ResetKind};
use rsemu_core::exec::observe::{
    AccessKinds, AccessLog, AccessObserver, AccessWatch, MemAccess, MemAccessKind, Verdict,
    WatchSet,
};
use rsemu_core::exec::{Access, Exit, ExitMask, ExitReason, ExitingCore};
use rsemu_core::sync::{LockRank, Mutex};

use crate::isa::seg;
use crate::paging::pte;
use crate::prot::{SegReg, ar, cr0, cr4, efer, sys_type, xcr0};
use crate::testkit::{Pc, at, gate, rights};
use crate::{Features, Variant};

use MemAccessKind::{Load, Store};

/// Where the 16-bit world's code segment starts, linearly.
const CODE16: u64 = 0x1_0000;
/// Where its data and stack segment starts.
const DATA16: u64 = 0x2_0000;
/// The instruction pointer the 16-bit world starts at.
const IP16: u64 = 0x100;
/// Where the long-mode world maps physical 2 MiB a second time: an address
/// whose translation is not the identity.
const ALIAS: u64 = 0x40_0000;
/// The physical address [`ALIAS`] maps to.
const ALIASED: u64 = 0x20_0000;

/// A part with every vector extension the interpreter has, in flat 32-bit
/// protected mode with the operating-system bits for SSE and AVX set.
fn pm32() -> Pc {
    protected(Features {
        xsave: true,
        avx: true,
        ..Features::X86_64_V2
    })
}

/// [`pm32`] for a part with `features`.
fn protected(features: Features) -> Pc {
    let pc = Pc::with_features(Variant::X86_64, features);
    pc.start_protected();
    let mut sys = pc.cpu.sys();
    sys.cr4 |= cr4::OSFXSR | cr4::OSXMMEXCPT | cr4::OSXSAVE;
    sys.xcr0 = xcr0::X87 | xcr0::SSE | xcr0::AVX;
    pc.cpu.set_sys(sys);
    pc
}

/// The same part in 16-bit protected mode: a code segment based at
/// [`CODE16`] and one data segment, also the stack, based at [`DATA16`],
/// each 64 KiB — the shape of a Win16 task.
fn pm16() -> Pc {
    let pc = pm32();
    let mut sys = pc.cpu.sys();
    sys.segs[usize::from(seg::CS)] = SegReg {
        selector: 0x18,
        base: CODE16,
        limit: 0xffff,
        ar: rights::CODE16,
    };
    for index in [seg::DS, seg::ES, seg::SS] {
        sys.segs[usize::from(index)] = SegReg {
            selector: 0x20,
            base: DATA16,
            limit: 0xffff,
            ar: rights::DATA16,
        };
    }
    pc.cpu.set_sys(sys);
    let mut regs = pc.regs();
    regs.cs = 0x18;
    regs.ds = 0x20;
    regs.es = 0x20;
    regs.ss = 0x20;
    regs.rip = IP16;
    regs.rsp = 0x8000;
    pc.cpu.set_regs(regs);
    pc
}

/// The same part in 64-bit mode: the first 4 MiB mapped onto themselves with
/// two large pages, and the third 2 MiB of linear space — [`ALIAS`] — mapped
/// onto the second of physical. Nothing is mapped above 6 MiB.
fn long() -> Pc {
    long_from(pm32())
}

/// Where [`long`] puts its three tables: one page each, adjacent.
const PML4: u64 = 0x1_0000;
const PDPT: u64 = 0x1_1000;
const PDIR: u64 = 0x1_2000;

/// [`long`] entered from `pc`, a part in flat 32-bit protected mode.
fn long_from(pc: Pc) -> Pc {
    let table = pte::PRESENT | pte::WRITABLE | pte::USER;
    let large = table | pte::PAGE_SIZE;
    pc.write(PML4, &(PDPT | table).to_le_bytes());
    pc.write(PDPT, &(PDIR | table).to_le_bytes());
    pc.write(PDIR, &large.to_le_bytes());
    pc.write(PDIR + 8, &(ALIASED | large).to_le_bytes());
    pc.write(PDIR + 16, &(ALIASED | large).to_le_bytes());
    let mut sys = pc.cpu.sys();
    sys.cr4 |= cr4::PAE;
    sys.cr3 = PML4;
    sys.efer |= efer::LME | efer::LMA;
    sys.cr0 |= cr0::PG;
    sys.segs[usize::from(seg::CS)].ar =
        ar::PRESENT | ar::S | ar::CODE | ar::RW | ar::ACCESSED | ar::L | ar::GRANULAR;
    pc.cpu.set_sys(sys);
    pc
}

/// Instructions laid end to end, and the offset each starts at.
fn assemble(instructions: &[&[u8]]) -> (Vec<u8>, Vec<u64>) {
    let mut code = Vec::new();
    let mut starts = Vec::new();
    for bytes in instructions {
        starts.push(code.len() as u64);
        code.extend_from_slice(bytes);
    }
    (code, starts)
}

/// Put `instructions` and a `hlt` at physical `at`, and return the offset
/// each starts at within them.
fn load(pc: &Pc, at: u64, instructions: &[&[u8]]) -> Vec<u64> {
    let (mut code, starts) = assemble(instructions);
    code.push(0xf4);
    pc.write(at, &code);
    starts
}

/// Attach a log that is shown everything.
fn watch_all(pc: &Pc) -> Arc<AccessLog> {
    let log = Arc::new(AccessLog::new());
    assert!(
        pc.cpu
            .set_access_watch(Some(AccessWatch::everything(AccessKinds::ALL, log.clone())))
    );
    log
}

/// Step to the `hlt`.
fn run(pc: &Pc) {
    assert!(pc.run(1000) < 1000, "the program halted");
}

/// What a test compares a record against: kind, instruction, linear address,
/// width and — for an access of at most eight bytes — value.
type Brief = (MemAccessKind, u64, u64, u8, Option<u64>);

fn brief(log: &[MemAccess]) -> Vec<Brief> {
    log.iter()
        .map(|a| (a.kind(), a.pc(), a.address(), a.width(), a.value()))
        .collect()
}

/// The observer a debugger attaches: logs, and asks the core to stop for a
/// store that touches one address.
#[derive(Debug)]
struct StopAt {
    address: u64,
    kind: MemAccessKind,
    seen: Mutex<Vec<MemAccess>>,
}

impl StopAt {
    fn new(kind: MemAccessKind, address: u64) -> Arc<StopAt> {
        Arc::new(StopAt {
            address,
            kind,
            seen: Mutex::with_rank(LockRank::LEAF, Vec::new()),
        })
    }

    fn take(&self) -> Vec<MemAccess> {
        ::core::mem::take(&mut *self.seen.lock())
    }
}

impl AccessObserver for StopAt {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.seen.lock().push(*access);
        let last = access.address() + u64::from(access.width()) - 1;
        if access.kind() == self.kind && (access.address()..=last).contains(&self.address) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// Step until the core exits or halts.
fn step_to_exit(pc: &Pc) -> Option<Exit> {
    for _ in 0..1000 {
        let (used, exit) = pc.cpu.step_to_exit();
        if exit.is_some() || used == 0 {
            return exit;
        }
    }
    panic!("the program neither exited nor halted");
}

#[test]
fn the_core_says_what_it_observes_and_an_empty_watch_is_no_watch() {
    let pc = pm32();
    assert_eq!(pc.cpu.observable_accesses(), AccessKinds::ALL);
    assert!(pc.cpu.access_watch().is_none());
    let log: Arc<AccessLog> = Arc::new(AccessLog::new());
    assert!(
        pc.cpu
            .set_access_watch(Some(AccessWatch::new(WatchSet::new(), log.clone())))
    );
    assert!(pc.cpu.access_watch().is_none(), "an empty set detaches");
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x7000..0x7010);
    assert!(
        pc.cpu
            .set_access_watch(Some(AccessWatch::new(set.clone(), log)))
    );
    assert_eq!(pc.cpu.access_watch().expect("attached").set(), &set);
    // Configuration: a reset leaves it attached.
    pc.cpu.reset(ResetKind::Cold);
    assert_eq!(pc.cpu.access_watch().expect("still attached").set(), &set);
    assert!(pc.cpu.set_access_watch(None));
    assert!(pc.cpu.access_watch().is_none());
}

#[test]
fn flat_32_bit_stores_and_loads_report_width_value_and_instruction() {
    let pc = pm32();
    let starts = load(
        &pc,
        at::CODE0,
        &[
            &[0xc6, 0x05, 0x00, 0x70, 0x00, 0x00, 0x11], // mov byte [0x7000], 0x11
            &[0x66, 0xc7, 0x05, 0x04, 0x70, 0x00, 0x00, 0x22, 0x33], // mov word [0x7004], 0x3322
            &[0xc7, 0x05, 0x08, 0x70, 0x00, 0x00, 0x44, 0x55, 0x66, 0x77], // mov dword [0x7008], ..
            &[0x8b, 0x05, 0x08, 0x70, 0x00, 0x00],       // mov eax, [0x7008]
            &[0x0f, 0xb6, 0x1d, 0x00, 0x70, 0x00, 0x00], // movzx ebx, byte [0x7000]
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    let pc_of = |n: usize| at::CODE0 + starts[n];
    assert_eq!(
        brief(&seen),
        [
            (Store, pc_of(0), 0x7000, 1, Some(0x11)),
            (Store, pc_of(1), 0x7004, 2, Some(0x3322)),
            (Store, pc_of(2), 0x7008, 4, Some(0x7766_5544)),
            (Load, pc_of(3), 0x7008, 4, Some(0x7766_5544)),
            (Load, pc_of(4), 0x7000, 1, Some(0x11)),
        ]
    );
    // No translation in force: the physical address is the linear one.
    assert!(seen.iter().all(|a| a.physical() == Some(a.address())));
    assert_eq!(pc.regs().rax, 0x7766_5544);
}

#[test]
fn sixteen_bit_protected_mode_reports_linear_addresses_and_ip() {
    let pc = pm16();
    let starts = load(
        &pc,
        CODE16 + IP16,
        &[
            &[0xc7, 0x06, 0x00, 0x10, 0x34, 0x12], // mov word [0x1000], 0x1234
            &[0x66, 0xc7, 0x06, 0x10, 0x10, 0x78, 0x56, 0x34, 0x12], // mov dword [0x1010], ..
            &[0xc6, 0x06, 0x20, 0x10, 0x5a],       // mov byte [0x1020], 0x5a
            &[0xa1, 0x00, 0x10],                   // mov ax, [0x1000]
            &[0x50],                               // push ax
            &[0x5b],                               // pop bx
            &[0xe8, 0x01, 0x00],                   // call +1
            &[0xf4],                               // hlt
            &[0xc3],                               // ret
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let ip = |n: usize| IP16 + starts[n];
    let top = DATA16 + 0x8000 - 2;
    assert_eq!(
        brief(&log.take()),
        [
            (Store, ip(0), DATA16 + 0x1000, 2, Some(0x1234)),
            (Store, ip(1), DATA16 + 0x1010, 4, Some(0x1234_5678)),
            (Store, ip(2), DATA16 + 0x1020, 1, Some(0x5a)),
            (Load, ip(3), DATA16 + 0x1000, 2, Some(0x1234)),
            (Store, ip(4), top, 2, Some(0x1234)),
            (Load, ip(5), top, 2, Some(0x1234)),
            // The return address is an offset in the code segment.
            (Store, ip(6), top, 2, Some(ip(7))),
            (Load, ip(8), top, 2, Some(ip(7))),
        ]
    );
    assert_eq!(pc.regs().rbx & 0xffff, 0x1234);
}

#[test]
fn long_mode_reports_eight_byte_accesses_with_their_physical_address() {
    let pc = long();
    let mut regs = pc.regs();
    regs.rax = 0x1122_3344_5566_7788;
    pc.cpu.set_regs(regs);
    let starts = load(
        &pc,
        at::CODE0,
        &[
            &[0x48, 0x89, 0x04, 0x25, 0x00, 0x70, 0x40, 0x00], // mov [0x407000], rax
            &[0x48, 0x8b, 0x1c, 0x25, 0x00, 0x70, 0x40, 0x00], // mov rbx, [0x407000]
            &[0x50],                                           // push rax
            &[0x59],                                           // pop rcx
            &[0xe8, 0x01, 0x00, 0x00, 0x00],                   // call +1
            &[0xf4],                                           // hlt
            &[0xc3],                                           // ret
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    let pc_of = |n: usize| at::CODE0 + starts[n];
    let value = 0x1122_3344_5566_7788;
    let top = at::STACK0 - 8;
    assert_eq!(
        brief(&seen),
        [
            (Store, pc_of(0), ALIAS + 0x7000, 8, Some(value)),
            (Load, pc_of(1), ALIAS + 0x7000, 8, Some(value)),
            (Store, pc_of(2), top, 8, Some(value)),
            (Load, pc_of(3), top, 8, Some(value)),
            (Store, pc_of(4), top, 8, Some(pc_of(5))),
            (Load, pc_of(6), top, 8, Some(pc_of(5))),
        ]
    );
    assert_eq!(seen[0].physical(), Some(ALIASED + 0x7000));
    assert_eq!(seen[1].physical(), Some(ALIASED + 0x7000));
    assert_eq!(
        seen[2].physical(),
        Some(top),
        "the stack is mapped onto itself"
    );
    assert_eq!(pc.regs().rbx, value);
}

#[test]
fn push_pop_and_call_report_the_stack_in_32_bit_mode() {
    let pc = pm32();
    let mut regs = pc.regs();
    regs.rax = 0xdead_beef;
    pc.cpu.set_regs(regs);
    let starts = load(
        &pc,
        at::CODE0,
        &[
            &[0x50],                         // push eax
            &[0x5b],                         // pop ebx
            &[0xe8, 0x01, 0x00, 0x00, 0x00], // call +1
            &[0xf4],                         // hlt
            &[0xc3],                         // ret
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let pc_of = |n: usize| at::CODE0 + starts[n];
    let top = at::STACK0 - 4;
    assert_eq!(
        brief(&log.take()),
        [
            (Store, pc_of(0), top, 4, Some(0xdead_beef)),
            (Load, pc_of(1), top, 4, Some(0xdead_beef)),
            (Store, pc_of(2), top, 4, Some(pc_of(3))),
            (Load, pc_of(4), top, 4, Some(pc_of(3))),
        ]
    );
}

#[test]
fn pusha_reports_one_record_a_register() {
    let pc = pm32();
    load(&pc, at::CODE0, &[&[0x60]]); // pushad
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    assert_eq!(seen.len(), 8);
    for (n, access) in seen.iter().enumerate() {
        assert_eq!(access.kind(), Store);
        assert_eq!(access.width(), 4);
        assert_eq!(access.pc(), at::CODE0);
        assert_eq!(access.address(), at::STACK0 - 4 * (n as u64 + 1));
    }
}

#[test]
fn a_vector_store_is_one_record_of_sixteen_or_thirty_two_bytes() {
    for world in [pm32, long] {
        let pc = world();
        let pattern: Vec<u8> = (0..32u8).map(|n| 0xa0 ^ n.wrapping_mul(7)).collect();
        pc.write(0x7000, &pattern);
        let starts = load(
            &pc,
            at::CODE0,
            &[
                &[0xc5, 0xfe, 0x6f, 0x04, 0x25, 0x00, 0x70, 0x00, 0x00], // vmovdqu ymm0, [0x7000]
                &[0xc5, 0xfe, 0x7f, 0x04, 0x25, 0x40, 0x70, 0x00, 0x00], // vmovdqu [0x7040], ymm0
                &[0x0f, 0x10, 0x0c, 0x25, 0x08, 0x70, 0x00, 0x00],       // movups xmm1, [0x7008]
                &[0x0f, 0x11, 0x0c, 0x25, 0x80, 0x70, 0x00, 0x00],       // movups [0x7080], xmm1
                &[0x66, 0x0f, 0xd6, 0x0c, 0x25, 0xc0, 0x70, 0x00, 0x00], // movq [0x70c0], xmm1
            ],
        );
        let log = watch_all(&pc);
        run(&pc);
        let seen = log.take();
        let shape: Vec<_> = seen
            .iter()
            .map(|a| (a.kind(), a.pc() - at::CODE0, a.address(), a.width()))
            .collect();
        assert_eq!(
            shape,
            [
                (Load, starts[0], 0x7000, 32),
                (Store, starts[1], 0x7040, 32),
                (Load, starts[2], 0x7008, 16),
                (Store, starts[3], 0x7080, 16),
                (Store, starts[4], 0x70c0, 8),
            ]
        );
        assert_eq!(seen[0].bytes(), &pattern[..]);
        assert_eq!(seen[1].bytes(), &pattern[..]);
        assert_eq!(seen[2].bytes(), &pattern[8..24]);
        assert_eq!(seen[3].bytes(), &pattern[8..24]);
        assert_eq!(
            seen[3].value_wide(),
            Some(u128::from_le_bytes(pattern[8..24].try_into().unwrap()))
        );
        assert_eq!(seen[1].physical(), Some(0x7040));
    }
}

#[test]
fn an_x87_extended_store_is_one_record_of_ten_bytes() {
    let pc = pm32();
    load(
        &pc,
        at::CODE0,
        &[
            &[0xd9, 0xe8],                         // fld1
            &[0xdb, 0x3d, 0x00, 0x70, 0x00, 0x00], // fstp tword [0x7000]
            &[0xdb, 0x2d, 0x00, 0x70, 0x00, 0x00], // fld tword [0x7000]
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    let one = [0, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x3f];
    assert_eq!(seen.len(), 2);
    assert_eq!((seen[0].kind(), seen[0].address()), (Store, 0x7000));
    assert_eq!(seen[0].bytes(), &one);
    assert_eq!((seen[1].kind(), seen[1].address()), (Load, 0x7000));
    assert_eq!(seen[1].bytes(), &one);
}

#[test]
fn a_state_image_is_cut_into_ascending_consecutive_records() {
    let pc = pm32();
    pc.write(0x7000, &[0xcc; 512]);
    load(
        &pc,
        at::CODE0,
        &[&[0x0f, 0xae, 0x05, 0x00, 0x70, 0x00, 0x00]],
    ); // fxsave [0x7000]
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    assert!(seen.len() > 1);
    assert_eq!(seen[0].address(), 0x7000);
    let mut end = 0x7000;
    for access in &seen {
        assert_eq!(access.kind(), Store);
        assert_eq!(access.pc(), at::CODE0);
        assert!(access.address() >= end, "ascending and not overlapping");
        end = access.address() + u64::from(access.width());
        // And each is what memory now holds there.
        for (i, byte) in access.bytes().iter().enumerate() {
            assert_eq!(pc.ram.read_u8(access.address() + i as u64).unwrap(), *byte);
        }
    }
    assert_eq!(end, 0x7000 + 416, "the last XMM register ends the image");
    // The registers are sixteen bytes each and adjacent, so the records over
    // them are full ones.
    assert!(
        seen.iter()
            .any(|a| usize::from(a.width()) == MemAccess::MAX_WIDTH)
    );
}

#[test]
fn a_repeated_string_instruction_reports_every_element() {
    let pc = pm32();
    pc.write(0x7000, &[1, 2, 3]);
    let mut regs = pc.regs();
    regs.rcx = 3;
    regs.rsi = 0x7000;
    regs.rdi = 0x7100;
    regs.rax = 0xaabb_ccdd;
    pc.cpu.set_regs(regs);
    let starts = load(
        &pc,
        at::CODE0,
        &[
            &[0xf3, 0xa4],                   // rep movsb
            &[0xb9, 0x02, 0x00, 0x00, 0x00], // mov ecx, 2
            &[0xf3, 0xab],                   // rep stosd
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let movs = at::CODE0 + starts[0];
    let stos = at::CODE0 + starts[2];
    assert_eq!(
        brief(&log.take()),
        [
            (Load, movs, 0x7000, 1, Some(1)),
            (Store, movs, 0x7100, 1, Some(1)),
            (Load, movs, 0x7001, 1, Some(2)),
            (Store, movs, 0x7101, 1, Some(2)),
            (Load, movs, 0x7002, 1, Some(3)),
            (Store, movs, 0x7102, 1, Some(3)),
            (Store, stos, 0x7103, 4, Some(0xaabb_ccdd)),
            (Store, stos, 0x7107, 4, Some(0xaabb_ccdd)),
        ]
    );
}

#[test]
fn a_repeated_string_instruction_reports_every_element_in_16_bit_mode() {
    let pc = pm16();
    pc.write(DATA16 + 0x1000, &[0x11, 0x22, 0x33, 0x44]);
    let mut regs = pc.regs();
    regs.rcx = 2;
    regs.rsi = 0x1000;
    regs.rdi = 0x1100;
    pc.cpu.set_regs(regs);
    load(&pc, CODE16 + IP16, &[&[0xf3, 0xa5]]); // rep movsw
    let log = watch_all(&pc);
    run(&pc);
    assert_eq!(
        brief(&log.take()),
        [
            (Load, IP16, DATA16 + 0x1000, 2, Some(0x2211)),
            (Store, IP16, DATA16 + 0x1100, 2, Some(0x2211)),
            (Load, IP16, DATA16 + 0x1002, 2, Some(0x4433)),
            (Store, IP16, DATA16 + 0x1102, 2, Some(0x4433)),
        ]
    );
}

#[test]
fn a_store_split_across_two_pages_is_one_record() {
    let pc = long();
    let mut regs = pc.regs();
    regs.rax = 0x0807_0605_0403_0201;
    pc.cpu.set_regs(regs);
    load(
        &pc,
        at::CODE0,
        &[
            &[0x48, 0x89, 0x04, 0x25, 0xfc, 0x0f, 0x40, 0x00], // mov [0x400ffc], rax
            &[0x48, 0x8b, 0x1c, 0x25, 0xfc, 0x0f, 0x40, 0x00], // mov rbx, [0x400ffc]
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    let seen = log.take();
    assert_eq!(
        brief(&seen),
        [
            (
                Store,
                at::CODE0,
                ALIAS + 0xffc,
                8,
                Some(0x0807_0605_0403_0201)
            ),
            (
                Load,
                at::CODE0 + 8,
                ALIAS + 0xffc,
                8,
                Some(0x0807_0605_0403_0201)
            ),
        ]
    );
    assert_eq!(seen[0].physical(), Some(ALIASED + 0xffc));
    assert_eq!(pc.read32(ALIASED + 0xffc), 0x0403_0201);
    assert_eq!(pc.read32(ALIASED + 0x1000), 0x0807_0605);
}

#[test]
fn a_store_that_faults_is_not_reported() {
    // A page that is not mapped, then one that is only half mapped: the
    // split store translates both pages before it writes either.
    for target in [0x80_0000u32, 0x5f_fffc] {
        let pc = long();
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        let mut code = Vec::from([0x48, 0x89, 0x04, 0x25]); // mov [target], rax
        code.extend_from_slice(&target.to_le_bytes());
        load(&pc, at::CODE0, &[&code]);
        let log = watch_all(&pc);
        let exit = step_to_exit(&pc).expect("the store faults");
        assert_eq!(exit.reason, ExitReason::FAULT);
        assert_eq!(exit.access, Access::Write);
        assert!(log.is_empty(), "{:?}", log.snapshot());
    }
    // And one refused by its segment's limit, in the 16-bit world.
    let pc = pm16();
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    let mut sys = pc.cpu.sys();
    sys.segs[usize::from(seg::DS)].limit = 0xfff;
    pc.cpu.set_sys(sys);
    load(&pc, CODE16 + IP16, &[&[0xc7, 0x06, 0x00, 0x10, 0x34, 0x12]]); // mov word [0x1000], ..
    let log = watch_all(&pc);
    let exit = step_to_exit(&pc).expect("the store faults");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert!(log.is_empty());
}

#[test]
fn an_exception_frame_delivered_in_the_guest_is_reported_against_the_faulting_instruction() {
    const HANDLER: u64 = 0x3800;
    let pc = pm32();
    pc.idt(6, gate(0x08, HANDLER as u32, sys_type::INT_GATE32, 0));
    pc.write(HANDLER, &[0xf4]);
    let starts = load(&pc, at::CODE0, &[&[0x90], &[0x0f, 0x0b]]); // nop; ud2
    let log = watch_all(&pc);
    run(&pc);
    let ud2 = at::CODE0 + starts[1];
    let seen = brief(&log.take());
    // The flags, then the code segment, then the address of the instruction.
    assert_eq!(seen.len(), 3);
    assert_eq!(
        (seen[0].0, seen[0].1, seen[0].2, seen[0].3),
        (Store, ud2, at::STACK0 - 4, 4)
    );
    assert_eq!(seen[1], (Store, ud2, at::STACK0 - 8, 4, Some(0x08)));
    assert_eq!(seen[2], (Store, ud2, at::STACK0 - 12, 4, Some(ud2)));
    assert_eq!(pc.regs().rip, HANDLER + 1);
}

#[test]
fn the_set_filters_by_kind_and_by_address() {
    let pc = pm32();
    let mut regs = pc.regs();
    regs.rax = 0x55;
    pc.cpu.set_regs(regs);
    load(
        &pc,
        at::CODE0,
        &[
            &[0xc6, 0x05, 0x00, 0x70, 0x00, 0x00, 0x11], // mov byte [0x7000], 0x11
            &[0x66, 0xc7, 0x05, 0x04, 0x70, 0x00, 0x00, 0x22, 0x33], // mov word [0x7004], 0x3322
            &[0x8b, 0x1d, 0x04, 0x70, 0x00, 0x00],       // mov ebx, [0x7004]
            &[0x0f, 0x11, 0x05, 0xf8, 0x6f, 0x00, 0x00], // movups [0x6ff8], xmm0
            &[0x0f, 0x11, 0x05, 0x06, 0x70, 0x00, 0x00], // movups [0x7006], xmm0
            &[0x50],                                     // push eax
        ],
    );
    let log = Arc::new(AccessLog::new());
    let mut set = WatchSet::new();
    set.watch(AccessKinds::STORE, 0x7004..0x7006);
    assert!(
        pc.cpu
            .set_access_watch(Some(AccessWatch::new(set, log.clone())))
    );
    run(&pc);
    let seen = log.take();
    let shape: Vec<_> = seen.iter().map(|a| (a.address(), a.width())).collect();
    // The word store, and the one vector store with a byte in the range —
    // whole, though only its last four bytes are armed.
    assert_eq!(shape, [(0x7004, 2), (0x6ff8, 16)]);
    assert!(seen.iter().all(MemAccess::is_store));
}

#[test]
fn an_access_that_wraps_the_32_bit_linear_space_is_matched_on_both_pieces() {
    // A data segment based so that offset 0x1000 is the last two bytes of
    // the 4 GiB space, where the ROM window is: a four-byte load there
    // finishes at linear zero.
    let pc = pm32();
    pc.rom(0xfffe, &[0xaa, 0xbb]);
    pc.write(0, &[0xcc, 0xdd]);
    let mut sys = pc.cpu.sys();
    sys.segs[usize::from(seg::FS)].base = 0xffff_effe;
    sys.cr0 |= cr0::PG;
    sys.cr3 = at::PDIR;
    pc.cpu.set_sys(sys);
    // Paging on, the low 4 MiB and the top 4 MiB each mapped onto
    // themselves with a large page... which a 32-bit walk has only with PSE,
    // so two page tables instead.
    let entry = pte::PRESENT | pte::WRITABLE;
    pc.write32(at::PDIR, at::PTAB | entry);
    for n in 0..16u64 {
        pc.write32(at::PTAB + 4 * n, (n << 12) | entry);
    }
    pc.write32(at::PDIR + 4 * 1023, 0xb000 | entry);
    pc.write32(0xb000 + 4 * 1023, 0xffff_f000 | entry);
    load(&pc, at::CODE0, &[&[0x64, 0xa1, 0x00, 0x10, 0x00, 0x00]]); // mov eax, fs:[0x1000]
    for (range, hit) in [
        (0x0..0x2u64, true),
        (0xffff_fffe..0xffff_ffffu64, true),
        (0x2..0x1000u64, false),
        (0x1_0000_0000..0x1_0000_0002u64, false),
    ] {
        let mut regs = pc.regs();
        regs.rip = at::CODE0;
        pc.cpu.set_regs(regs);
        pc.cpu.session.lock().state.halted = false;
        let log = Arc::new(AccessLog::new());
        let mut set = WatchSet::new();
        set.watch(AccessKinds::LOAD, range.clone());
        assert!(
            pc.cpu
                .set_access_watch(Some(AccessWatch::new(set, log.clone())))
        );
        run(&pc);
        assert_eq!(pc.regs().rax, 0xddcc_bbaa);
        let seen = brief(&log.take());
        if hit {
            assert_eq!(
                seen,
                [(Load, at::CODE0, 0xffff_fffe, 4, Some(0xddcc_bbaa))],
                "{range:x?}"
            );
        } else {
            assert!(seen.is_empty(), "{range:x?}");
        }
    }
}

#[test]
fn a_compare_and_exchange_that_does_not_match_reports_its_load_only() {
    for lock in [false, true] {
        let pc = pm32();
        pc.write32(0x7000, 5);
        let mut regs = pc.regs();
        regs.rax = 4; // does not match
        regs.rcx = 9;
        pc.cpu.set_regs(regs);
        let cmpxchg: &[u8] = if lock {
            &[0xf0, 0x0f, 0xb1, 0x0d, 0x00, 0x70, 0x00, 0x00] // lock cmpxchg [0x7000], ecx
        } else {
            &[0x0f, 0xb1, 0x0d, 0x00, 0x70, 0x00, 0x00]
        };
        let starts = load(
            &pc,
            at::CODE0,
            &[
                cmpxchg,
                cmpxchg,                               // eax is 5 now: matches
                &[0x87, 0x05, 0x00, 0x70, 0x00, 0x00], // xchg [0x7000], eax
            ],
        );
        let log = watch_all(&pc);
        run(&pc);
        let pc_of = |n: usize| at::CODE0 + starts[n];
        assert_eq!(
            brief(&log.take()),
            [
                (Load, pc_of(0), 0x7000, 4, Some(5)),
                (Load, pc_of(1), 0x7000, 4, Some(5)),
                (Store, pc_of(1), 0x7000, 4, Some(9)),
                (Load, pc_of(2), 0x7000, 4, Some(9)),
                (Store, pc_of(2), 0x7000, 4, Some(5)),
            ],
            "lock = {lock}"
        );
    }
}

#[test]
fn cmpxchg8b_is_one_operand_and_its_failed_write_back_is_no_store() {
    let pc = pm32();
    pc.write(0x7000, &[1, 2, 3, 4, 5, 6, 7, 8]);
    let mut regs = pc.regs();
    regs.rax = 0; // does not match
    regs.rdx = 0;
    regs.rbx = 0x1111_1111;
    regs.rcx = 0x2222_2222;
    pc.cpu.set_regs(regs);
    let insn: &[u8] = &[0x0f, 0xc7, 0x0d, 0x00, 0x70, 0x00, 0x00]; // cmpxchg8b [0x7000]
    let starts = load(&pc, at::CODE0, &[insn, insn]);
    let log = watch_all(&pc);
    run(&pc);
    assert_eq!(
        brief(&log.take()),
        [
            (Load, at::CODE0, 0x7000, 8, Some(0x0807_0605_0403_0201)),
            (
                Load,
                at::CODE0 + starts[1],
                0x7000,
                8,
                Some(0x0807_0605_0403_0201)
            ),
            (
                Store,
                at::CODE0 + starts[1],
                0x7000,
                8,
                Some(0x2222_2222_1111_1111)
            ),
        ]
    );
}

#[test]
fn a_stop_leaves_with_a_watch_exit_once_the_instruction_is_complete() {
    let pc = pm32();
    let starts = load(
        &pc,
        at::CODE0,
        &[
            &[0xc6, 0x05, 0x00, 0x70, 0x00, 0x00, 0x11], // mov byte [0x7000], 0x11
            &[0x66, 0xc7, 0x05, 0x04, 0x70, 0x00, 0x00, 0x22, 0x33], // mov word [0x7004], 0x3322
            &[0x90],                                     // nop
        ],
    );
    let observer = StopAt::new(Store, 0x7005);
    assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        observer.clone()
    ))));
    // The mask is empty: attaching the observer is the request.
    assert_eq!(pc.cpu.exit_mask(), ExitMask::NONE);
    let exit = step_to_exit(&pc).expect("the observer stops the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!(exit.pc, at::CODE0 + starts[1]);
    assert_eq!(exit.len, 9);
    assert_eq!(exit.address, 0x7004);
    assert_eq!(exit.access, Access::Write);
    assert_eq!(exit.detail, 2);
    // The instruction completed: the bytes are in memory and the core is
    // past it.
    assert_eq!(pc.read32(0x7004) & 0xffff, 0x3322);
    assert_eq!(pc.cpu.pc(), at::CODE0 + starts[2]);
    assert_eq!(observer.take().len(), 2);
    // Resuming carries on, and stops for nothing else.
    assert_eq!(step_to_exit(&pc), None);
    assert_eq!(pc.regs().rip, at::CODE0 + starts[2] + 2);
}

#[test]
fn a_stop_on_a_call_leaves_the_core_at_the_target() {
    let pc = pm16();
    let starts = load(
        &pc,
        CODE16 + IP16,
        &[
            &[0xe8, 0x01, 0x00], // call +1
            &[0xf4],             // hlt
            &[0xc3],             // ret
        ],
    );
    let top = DATA16 + 0x8000 - 2;
    let observer = StopAt::new(Store, top);
    assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::STORE,
        observer.clone()
    ))));
    let exit = step_to_exit(&pc).expect("the push stops the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (IP16, 3));
    assert_eq!(
        (exit.address, exit.access, exit.detail),
        (top, Access::Write, 2)
    );
    assert_eq!(pc.cpu.pc(), IP16 + starts[2]);
}

#[test]
fn a_stop_inside_a_repeat_leaves_after_the_iteration_that_asked() {
    let pc = pm32();
    let mut regs = pc.regs();
    regs.rcx = 4;
    regs.rdi = 0x7100;
    regs.rax = 0x5a;
    pc.cpu.set_regs(regs);
    load(&pc, at::CODE0, &[&[0xf3, 0xaa]]); // rep stosb
    let observer = StopAt::new(Store, 0x7101);
    assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::STORE,
        observer.clone()
    ))));
    let exit = step_to_exit(&pc).expect("the second store stops the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (at::CODE0, 2));
    assert_eq!((exit.address, exit.detail), (0x7101, 1));
    // Two iterations done, two to go, and the core is on the prefix again.
    let regs = pc.regs();
    assert_eq!((regs.rcx, regs.rdi, regs.rip), (2, 0x7102, at::CODE0));
    assert_eq!(observer.take().len(), 2);
    assert_eq!(step_to_exit(&pc), None);
    assert_eq!(pc.regs().rcx, 0);
    assert_eq!(
        brief(&observer.take()),
        [
            (Store, at::CODE0, 0x7102, 1, Some(0x5a)),
            (Store, at::CODE0, 0x7103, 1, Some(0x5a)),
        ]
    );
}

#[test]
fn repeated_comparisons_publish_flags_at_watch_stops_and_completion() {
    use crate::flags::{AF, CF, OF, PF, SF, ZF};
    let mask = CF | PF | AF | ZF | SF | OF;
    // 0x80 - 1 = 0x7f overflows and borrows from bit four.
    for (prefix, data, stopped, finished) in [
        (0xf2, [0x7e, 1, 0x80], OF | AF, ZF | PF),
        (0xf3, [0x80, 0x80, 1], ZF | PF, OF | AF),
    ] {
        for op in [0xa6, 0xae] {
            // CMPSB, SCASB
            let pc = pm32();
            pc.write(0x7000, &[0x80; 4]);
            pc.write(0x7100, &data);
            let mut regs = pc.regs();
            regs.rcx = 4;
            regs.rsi = 0x7000;
            regs.rdi = 0x7100;
            regs.rax = 0x80;
            regs.eflags |= CF;
            pc.cpu.set_regs(regs);
            load(&pc, at::CODE0, &[&[prefix, op]]);
            assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
                AccessKinds::LOAD,
                StopAt::new(Load, 0x7101)
            ))));
            assert_eq!(step_to_exit(&pc).unwrap().reason, ExitReason::WATCH);
            let regs = pc.regs();
            assert_eq!((regs.rcx, regs.rdi, regs.rip), (2, 0x7102, at::CODE0));
            assert_eq!(regs.eflags & mask, stopped);
            assert_eq!(pc.cpu.step_to_exit().1, None);
            let regs = pc.regs();
            assert_eq!((regs.rcx, regs.rdi, regs.rip), (1, 0x7103, at::CODE0 + 2));
            assert_eq!(regs.eflags & mask, finished);
        }
    }
}

#[test]
fn a_stop_is_dropped_when_the_instruction_faults() {
    let pc = long();
    pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
    pc.write(0x7000, &[0x77]);
    let mut regs = pc.regs();
    regs.rsi = 0x7000;
    regs.rdi = 0x80_0000; // not mapped
    pc.cpu.set_regs(regs);
    load(&pc, at::CODE0, &[&[0xa4]]); // movsb
    let observer = StopAt::new(Load, 0x7000);
    assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
        AccessKinds::ALL,
        observer.clone()
    ))));
    let (_, exit) = pc.cpu.step_to_exit();
    let exit = exit.expect("the store faults");
    assert_eq!(exit.reason, ExitReason::FAULT);
    assert_eq!(exit.address, 0x80_0000);
    // The load happened and was shown; the stop it asked for went with the
    // instruction.
    assert_eq!(
        brief(&observer.take()),
        [(Load, at::CODE0, 0x7000, 1, Some(0x77))]
    );
    // Mapped now, the restarted instruction loads again, stores, and stops.
    let mut regs = pc.regs();
    regs.rdi = 0x7100;
    pc.cpu.set_regs(regs);
    let (_, exit) = pc.cpu.step_to_exit();
    assert_eq!(exit.expect("it completes").reason, ExitReason::WATCH);
    assert_eq!(observer.take().len(), 2);
}

#[test]
fn an_8086_reports_twenty_bit_addresses_and_splits_a_word_that_wraps_its_segment() {
    let pc = Pc::new(Variant::I8086);
    pc.start_real(0x100, 0);
    let mut regs = pc.regs();
    regs.ds = 0x300;
    regs.ss = 0x200;
    regs.rsp = 0x100;
    regs.rax = 0xbeef;
    pc.cpu.set_regs(regs);
    let starts = load(
        &pc,
        0x1000,
        &[
            &[0xa3, 0x34, 0x12], // mov [0x1234], ax
            &[0x50],             // push ax
            &[0xa3, 0xff, 0xff], // mov [0xffff], ax
            &[0xa0, 0x34, 0x12], // mov al, [0x1234]
        ],
    );
    let log = watch_all(&pc);
    run(&pc);
    assert_eq!(
        brief(&log.take()),
        [
            (Store, starts[0], 0x3000 + 0x1234, 2, Some(0xbeef)),
            (Store, starts[1], 0x2000 + 0xfe, 2, Some(0xbeef)),
            // The second byte of a word at offset 0xffff is at offset zero.
            (Store, starts[2], 0x3000 + 0xffff, 1, Some(0xef)),
            (Store, starts[2], 0x3000, 1, Some(0xbe)),
            (Load, starts[3], 0x3000 + 0x1234, 1, Some(0xef)),
        ]
    );
}

/// A program with stores, loads, a stack round trip and a taken branch in
/// it: everything the detached path and the engines are compared on. The
/// same bytes mean the same thing in 32-bit and in 64-bit mode.
fn workload() -> Vec<&'static [u8]> {
    Vec::from([
        &[0xb9, 0x05, 0x00, 0x00, 0x00][..],         // mov ecx, 5
        &[0x89, 0x0c, 0x25, 0x00, 0x70, 0x00, 0x00], // loop: mov [0x7000], ecx
        &[0x8b, 0x14, 0x25, 0x00, 0x70, 0x00, 0x00], // mov edx, [0x7000]
        &[0x01, 0xd0],                               // add eax, edx
        &[0x50],                                     // push eax
        &[0x5b],                                     // pop ebx
        &[0xff, 0xc9],                               // dec ecx
        &[0x75, 0xea],                               // jnz loop
    ])
}

#[test]
fn a_watched_run_and_an_unwatched_one_are_the_same_run() {
    let run_one = |watched: bool| {
        let pc = pm32();
        load(&pc, at::CODE0, &workload());
        let log = watched.then(|| watch_all(&pc));
        run(&pc);
        (pc.regs(), pc.cpu.cycles(), log.map(|log| log.take()))
    };
    let (regs, cycles, none) = run_one(false);
    let (watched_regs, watched_cycles, log) = run_one(true);
    assert!(none.is_none());
    assert_eq!(regs, watched_regs);
    assert_eq!(cycles, watched_cycles, "an observer is not visible in time");
    assert_eq!(log.expect("watched").len(), 20);
    assert_eq!(regs.rax, 15);
}

#[test]
fn detaching_stops_the_reports() {
    let pc = pm32();
    load(&pc, at::CODE0, &workload());
    let log = watch_all(&pc);
    run(&pc);
    assert_eq!(log.take().len(), 20);
    assert!(pc.cpu.set_access_watch(None));
    let mut regs = pc.regs();
    regs.rip = at::CODE0;
    pc.cpu.set_regs(regs);
    pc.cpu.session.lock().state.halted = false;
    run(&pc);
    assert!(log.is_empty());
}

mod fetch;
mod locked;
mod masked;
mod refused;
mod scheduled;
mod torn;
mod wide;

#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
mod engines {
    use super::*;
    use crate::{Config, Engine, X86};
    use rsemu_core::space::{AddressSpace, RamStore, Region};

    /// [`Pc`] around a core on `engine`, in the world `enter` puts it in.
    pub(super) fn on(engine: Engine, long: bool) -> Pc {
        // The world is built on an interpreted `Pc`, and its memory and
        // registers are then handed to a core on the engine under test.
        let model = if long { super::long() } else { pm32() };
        let config = Config::default()
            .with_variant(Variant::X86_64)
            .with_features(Features {
                xsave: true,
                avx: true,
                ..Features::X86_64_V2
            });
        let mem = AddressSpace::new("mem", 32);
        mem.topology()
            .map(Region::ram("ram", model.ram.clone()), 0)
            .expect("4 MiB at zero");
        let cpu = Arc::new(X86::new(config).with_engine(engine));
        cpu.attach_space(Arc::new(mem));
        cpu.set_sys(model.cpu.sys());
        cpu.set_regs(model.regs());
        cpu.session.lock().state.reset_pending = false;
        Pc {
            cpu,
            ram: model.ram.clone(),
            rom: Arc::new(RamStore::new(0x1000)),
            ports: Arc::new(RamStore::new(0x1000)),
        }
    }

    /// Run the workload from the top to its `hlt`.
    fn go(pc: &Pc) {
        let mut regs = pc.regs();
        regs.rip = at::CODE0;
        regs.rax = 0;
        pc.cpu.set_regs(regs);
        pc.cpu.session.lock().state.halted = false;
        pc.cpu.run(1_000_000);
        assert_eq!(pc.regs().rax, 15, "the loop ran to its end");
    }

    #[test]
    fn every_engine_reports_the_interpreters_records_in_its_order() {
        for long in [false, true] {
            let interp = on(Engine::Interp, long);
            load(&interp, at::CODE0, &workload());
            let log = watch_all(&interp);
            go(&interp);
            let oracle = log.take();
            assert_eq!(oracle.len(), 20);
            for engine in [Engine::Jit, Engine::JitHost] {
                let pc = on(engine, long);
                load(&pc, at::CODE0, &workload());
                assert_eq!(pc.cpu.observable_accesses(), AccessKinds::ALL);
                // Warm first, unwatched: the blocks this run caches are the
                // ones attaching has to keep from running.
                go(&pc);
                let stats = pc.cpu.jit_stats().expect("a translating engine");
                assert!(stats.translated > 0, "{engine:?} translated nothing");
                let log = watch_all(&pc);
                go(&pc);
                assert_eq!(log.take(), oracle, "{engine:?}, long = {long}");
                // Detached, it translates again and reports nothing.
                assert!(pc.cpu.set_access_watch(None));
                go(&pc);
                assert!(log.is_empty());
                assert_eq!(pc.regs(), interp.regs(), "{engine:?}, long = {long}");
            }
        }
    }

    #[test]
    fn a_stop_under_a_translating_engine_is_the_interpreters_exit() {
        let exit_of = |engine: Engine| {
            let pc = on(engine, false);
            load(&pc, at::CODE0, &workload());
            go(&pc);
            let mut regs = pc.regs();
            regs.rip = at::CODE0;
            regs.rax = 0;
            pc.cpu.set_regs(regs);
            pc.cpu.session.lock().state.halted = false;
            let observer = StopAt::new(Store, at::STACK0 - 4);
            assert!(pc.cpu.set_access_watch(Some(AccessWatch::everything(
                AccessKinds::STORE,
                observer.clone()
            ))));
            let run = pc.cpu.run_to_exit_ticks(1_000_000);
            (
                run.exit.expect("the push stops the core"),
                pc.regs(),
                observer.take(),
            )
        };
        let (exit, regs, seen) = exit_of(Engine::Interp);
        assert_eq!(exit.reason, ExitReason::WATCH);
        assert_eq!(exit.address, at::STACK0 - 4);
        assert_eq!(seen.len(), 2);
        for engine in [Engine::Jit, Engine::JitHost] {
            assert_eq!(exit_of(engine), (exit, regs, seen.clone()), "{engine:?}");
        }
    }
}
