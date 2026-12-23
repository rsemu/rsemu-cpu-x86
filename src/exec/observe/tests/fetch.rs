//! Instruction fetches, which no observer is shown and no watch covers.
//!
//! `rsemu_core::exec::observe` has two kinds of access, a load and a store
//! (`MemAccessKind`), and says of the third thing a core does with memory:
//! "**Not** reported, because none of them is the guest program touching
//! memory: instruction fetches", and of `Access`, which does have a fetch,
//! that "neither is ever observed". So there is no watch on execution to
//! arm: a watch whose ranges cover an instruction's own bytes is not asked
//! about them, cannot stop the core for them, and does not change how the
//! instruction is fetched.
//!
//! What *can* refuse a fetch is the address space — a level-3 host's page
//! that is not mapped, or that may be read and not executed. An instruction
//! that starts on the page before one is fetched a byte at a time, and the
//! byte that is refused is the fault: it names that byte and says
//! `Execute`, the instruction has done nothing, and an observer has been
//! shown nothing.

use rsemu_core::space::{Mapping, MappingId, Perms, RamStore, Region};

use super::refused::{Refusal, refuse};
use super::*;
use crate::hostexit::FaultDetail;

/// How the page the instruction runs onto is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum How {
    /// Nothing is there.
    Unmapped,
    /// RAM holding the instruction's bytes, which may be read and written
    /// and not executed.
    NoExecute,
}

/// One of the three worlds, with code that ends at `edge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum World {
    Pm16,
    Pm32,
    Long,
}

impl World {
    fn build(self) -> Pc {
        let pc = match self {
            World::Pm16 => pm16(),
            World::Pm32 => pm32(),
            World::Long => long(),
        };
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        pc
    }

    /// The first byte of the page that will be refused: as the instruction
    /// pointer names it, linearly, and physically.
    fn edge(self) -> (u64, u64, u64) {
        match self {
            World::Pm16 => (0x5000, CODE16 + 0x5000, CODE16 + 0x5000),
            World::Pm32 => (0x30_1000, 0x30_1000, 0x30_1000),
            World::Long => (ALIAS + 0x5000, ALIAS + 0x5000, ALIASED + 0x5000),
        }
    }

    /// Where the instruction stores: linearly and physically, well away
    /// from its own bytes.
    fn target(self) -> (u64, u64) {
        match self {
            World::Pm16 => (DATA16 + 0x2000, DATA16 + 0x2000),
            World::Pm32 => (0x20_0000, 0x20_0000),
            World::Long => (ALIAS + 0x9000, ALIASED + 0x9000),
        }
    }

    /// `mov byte [target], 0x5a`.
    fn store(self) -> Vec<u8> {
        let (target, _) = self.target();
        let mut code = alloc::vec![0xc6];
        match self {
            World::Pm16 => {
                code.push(0x06); // [disp16]
                code.extend_from_slice(&((target - DATA16) as u16).to_le_bytes());
            }
            World::Pm32 => {
                code.push(0x05); // [disp32]
                code.extend_from_slice(&(target as u32).to_le_bytes());
            }
            World::Long => {
                code.extend_from_slice(&[0x04, 0x25]); // [disp32], by SIB
                code.extend_from_slice(&(target as u32).to_le_bytes());
            }
        }
        code.push(0x5a);
        code
    }
}

/// Refuse the page at physical `at`, which holds `bytes` of the instruction.
fn refuse_page(pc: &Pc, at: u64, how: How) -> MappingId {
    match how {
        How::Unmapped => refuse(pc, at, Refusal::Unmapped),
        How::NoExecute => {
            let store = Arc::new(RamStore::new(0x1000));
            for i in 0..0x1000 {
                store.write_u8(i, pc.ram.read_u8(at + i).unwrap()).unwrap();
            }
            pc.cpu
                .space()
                .expect("the core has its space")
                .topology()
                .map_with(
                    Mapping::new(Region::ram("data", store), at)
                        .with_priority(1)
                        .with_perms(Perms::RW),
                )
                .expect("over the RAM")
        }
    }
}

#[test]
fn a_fetch_that_runs_onto_a_refused_page_names_that_byte_and_does_nothing() {
    for world in [World::Pm16, World::Pm32, World::Long] {
        let code = world.store();
        // Every split: the whole instruction on the refused page, and each
        // number of its bytes on the page before.
        for before in 0..code.len() as u64 {
            for how in [How::Unmapped, How::NoExecute] {
                for watched in [false, true] {
                    let what =
                        alloc::format!("{world:?}, {before} bytes before, {how:?}, {watched}");
                    let pc = world.build();
                    let (ip, linear, physical) = world.edge();
                    let (_, target) = world.target();
                    pc.write(physical - before, &code);
                    pc.write(physical - before + code.len() as u64, &[0xf4]);
                    pc.write(target, &[0xee]);
                    let mut regs = pc.regs();
                    regs.rip = ip - before;
                    pc.cpu.set_regs(regs);
                    let mapping = refuse_page(&pc, physical, how);
                    let entry = pc.regs();
                    let log = watched.then(|| watch_all(&pc));

                    let (_, exit) = pc.cpu.step_to_exit();
                    let exit = exit.unwrap_or_else(|| panic!("{what}: no fault"));
                    assert_eq!(exit.reason, ExitReason::FAULT, "{what}");
                    let detail = FaultDetail::from_detail(exit.detail);
                    assert_eq!(detail.vector, 14, "{what}");
                    // Present where the page is there and may not be
                    // executed; and not a write.
                    let error = detail.error.expect("a page fault has one");
                    assert_eq!(error & 1, u32::from(how == How::NoExecute), "{what}");
                    assert_eq!(error & 2, 0, "{what}");
                    assert_eq!(
                        (exit.address, exit.access, exit.pc),
                        (linear, Access::Execute, ip - before),
                        "{what}: the byte a handler has to map"
                    );
                    assert_eq!(pc.regs(), entry, "{what}");
                    assert_eq!(pc.ram.read_u8(target).unwrap(), 0xee, "{what}");
                    if let Some(log) = &log {
                        assert!(log.is_empty(), "{what}: {:?}", log.snapshot());
                    }

                    // The handler maps the page, and the instruction is
                    // fetched again from its first byte.
                    pc.cpu
                        .space()
                        .unwrap()
                        .topology()
                        .unmap(mapping)
                        .expect("the mapping is there");
                    let (_, exit) = pc.cpu.step_to_exit();
                    assert_eq!(exit, None, "{what}: the page is there now");
                    assert_eq!(pc.ram.read_u8(target).unwrap(), 0x5a, "{what}");
                    if let Some(log) = &log {
                        let (address, _) = world.target();
                        assert_eq!(
                            brief(&log.take()),
                            [(Store, ip - before, address, 1, Some(0x5a))],
                            "{what}: the store, and no fetch"
                        );
                    }
                }
            }
        }
    }
}

/// An observer that asks the core to stop for everything it is shown.
#[derive(Debug, Default)]
struct StopAlways(Mutex<Vec<MemAccess>>);

impl AccessObserver for StopAlways {
    fn access(&self, access: &MemAccess) -> Verdict {
        self.0.lock().push(*access);
        Verdict::Stop
    }
}

#[test]
fn a_watch_over_an_instructions_own_bytes_is_not_asked_about_its_fetch() {
    for world in [World::Pm16, World::Pm32, World::Long] {
        let pc = world.build();
        let (ip, linear, physical) = world.edge();
        // `mov ax/eax, imm` across the page boundary, then the store, whose
        // operand is not watched.
        let mov: &[u8] = if world == World::Pm16 {
            &[0xb8, 0x34, 0x12]
        } else {
            &[0xb8, 0x78, 0x56, 0x34, 0x12]
        };
        let store = world.store();
        pc.write(physical - 2, mov);
        pc.write(physical - 2 + mov.len() as u64, &store);
        let mut regs = pc.regs();
        regs.rip = ip - 2;
        regs.rax = 0;
        pc.cpu.set_regs(regs);
        // Armed for both kinds on both pages the code lies on, and nowhere
        // else.
        let observer = Arc::new(StopAlways::default());
        let mut set = WatchSet::new();
        set.watch(AccessKinds::ALL, linear - 0x1000..linear + 0x1000);
        assert!(
            pc.cpu
                .set_access_watch(Some(AccessWatch::new(set, observer.clone())))
        );
        for _ in 0..2 {
            let (_, exit) = pc.cpu.step_to_exit();
            assert_eq!(exit, None, "{world:?}: nothing to stop for");
        }
        assert!(observer.0.lock().is_empty(), "{world:?}");
        let moved = if world == World::Pm16 {
            0x1234
        } else {
            0x1234_5678
        };
        assert_eq!(pc.regs().rax, moved, "{world:?}: fetched across the pages");
        assert_eq!(pc.ram.read_u8(world.target().1).unwrap(), 0x5a, "{world:?}");

        // A load *of* those bytes as data is an access like any other.
        let pc = world.build();
        // `mov al, [edge]`: through `CS` in the 16-bit world, where the data
        // segment is elsewhere.
        let load_code: Vec<u8> = match world {
            World::Pm16 => alloc::vec![0x2e, 0xa0, 0x00, 0x50],
            World::Pm32 => {
                let mut code = alloc::vec![0xa0];
                code.extend_from_slice(&(linear as u32).to_le_bytes());
                code
            }
            World::Long => {
                let mut code = alloc::vec![0xa0];
                code.extend_from_slice(&linear.to_le_bytes());
                code
            }
        };
        pc.write(physical - 2, &load_code);
        let mut regs = pc.regs();
        regs.rip = ip - 2;
        pc.cpu.set_regs(regs);
        let observer = Arc::new(StopAlways::default());
        let mut set = WatchSet::new();
        set.watch(AccessKinds::ALL, linear - 0x1000..linear + 0x1000);
        assert!(
            pc.cpu
                .set_access_watch(Some(AccessWatch::new(set, observer.clone())))
        );
        let (_, exit) = pc.cpu.step_to_exit();
        let exit = exit.unwrap_or_else(|| panic!("{world:?}: the load was watched"));
        assert_eq!(exit.reason, ExitReason::WATCH, "{world:?}");
        assert_eq!(
            (exit.address, exit.access, exit.pc),
            (linear, Access::Read, ip - 2)
        );
        let byte = u64::from(load_code[2]);
        assert_eq!(
            brief(&observer.0.lock()),
            [(Load, ip - 2, linear, 1, Some(byte))],
            "{world:?}"
        );
    }
}

#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
mod engines {
    use super::*;
    use crate::Engine;

    /// Where the store's bytes run onto a refused page, in the megabytes
    /// both worlds map onto themselves.
    const EDGE: u64 = 0x30_1000;
    const TARGET: u64 = 0x20_0000;

    /// What a host sees of a loop at [`at::CODE0`] that then jumps to a
    /// store `before` bytes ahead of the refused page: the exit, the
    /// registers, and the byte the store would have written.
    fn outcome(engine: Engine, long: bool, before: u64) -> (Option<Exit>, crate::Regs, u8) {
        let pc = super::super::engines::on(engine, long);
        pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
        // `mov byte [TARGET], 0x5a`, by a SIB byte so it is the same in
        // both worlds.
        let mut store = alloc::vec![0xc6, 0x04, 0x25];
        store.extend_from_slice(&(TARGET as u32).to_le_bytes());
        store.push(0x5a);
        pc.write(EDGE - before, &store);
        pc.write(TARGET, &[0xee]);
        // A loop first, so that a translating engine has blocks to leave:
        // `mov ecx, 50; l: dec ecx; jnz l; jmp store`.
        let warm: &[u8] = &[0xb9, 0x32, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xfc];
        let mut jump = alloc::vec![0xe9];
        let from = at::CODE0 + warm.len() as u64 + 5;
        jump.extend_from_slice(&((EDGE - before - from) as u32).to_le_bytes());
        load(&pc, at::CODE0, &[warm, &jump]);
        refuse(&pc, EDGE, Refusal::Unmapped);
        let mut regs = pc.regs();
        regs.rip = at::CODE0;
        pc.cpu.set_regs(regs);
        pc.cpu.session.lock().state.halted = false;
        let run = pc.cpu.run_to_exit_ticks(1_000_000);
        (run.exit, pc.regs(), pc.ram.read_u8(TARGET).unwrap())
    }

    #[test]
    fn every_engine_refuses_the_same_fetched_byte() {
        for long in [false, true] {
            for before in [0, 1, 3, 7] {
                let what = alloc::format!("long = {long}, {before} bytes before");
                let (exit, regs, byte) = outcome(Engine::Interp, long, before);
                let fault = exit.unwrap_or_else(|| panic!("{what}: no fault"));
                assert_eq!(
                    (fault.address, fault.access, fault.pc),
                    (EDGE, Access::Execute, EDGE - before),
                    "{what}"
                );
                assert_eq!((regs.rip, byte), (EDGE - before, 0xee), "{what}");
                for engine in [Engine::Jit, Engine::JitHost] {
                    let got = outcome(engine, long, before);
                    assert!(
                        got == (exit, regs, byte),
                        "{what}, {engine:?}: {:?} and not {:?}",
                        got.0,
                        exit
                    );
                }
            }
        }
    }
}
