//! A `LOCK`ed instruction whose store loses to another processor's plain
//! store and is made again: what the observer is shown is the attempt that
//! stood.
//!
//! The other processor is played by the page tables. They are put in a
//! device, and each time the processor reads an entry — which it does while
//! it walks them, and at no other time — the device stores to the locked
//! instruction's operand, the way a sibling core's `MOV` would. The walk
//! that sets the dirty bit comes between the instruction's load and its
//! store, so the store finds the operand changed, and nothing about the
//! interleaving is left to chance.
//!
//! The operand is a byte, because a byte is what every build can
//! compare-and-exchange in guest RAM: without `ram-wide` a wider locked
//! store is not checked against its load at all
//! (`RamStore::update_value`).

use rsemu_core::space::{AccessConstraints, MemAttrs, MemOps, MemResult, RamStore, Region};

use super::*;

/// The operand, in [`long`]'s aliased megabytes.
const OPERAND: u64 = ALIAS + 0x5000;
/// Where it is in RAM.
const OPERAND_PHYSICAL: u64 = ALIASED + 0x5000;
/// The three tables are adjacent pages.
const TABLES_LEN: u64 = PDIR + 0x1000 - PML4;

/// [`long`]'s page tables as a device that stores to the operand on every
/// read the processor makes of them.
#[derive(Debug)]
struct Tables {
    ram: Arc<RamStore>,
    state: Mutex<TablesState>,
}

/// The tables' bytes, and how many stores the sibling has made.
#[derive(Debug)]
struct TablesState {
    cells: Vec<u8>,
    stores: u32,
}

impl Tables {
    /// Move the tables `pc` built in RAM into a device over them.
    fn map(pc: &Pc) -> Arc<Tables> {
        let cells = (0..TABLES_LEN)
            .map(|i| pc.ram.read_u8(PML4 + i).unwrap())
            .collect();
        let tables = Arc::new(Tables {
            ram: pc.ram.clone(),
            state: Mutex::with_rank(LockRank::LEAF, TablesState { cells, stores: 0 }),
        });
        pc.cpu
            .space()
            .expect("the core has its space")
            .topology()
            .map_with_priority(Region::io("tables", TABLES_LEN, tables.clone()), PML4, 1)
            .expect("over the RAM");
        tables
    }

    /// The value the sibling's `n`th store wrote.
    fn value(n: u32) -> u64 {
        0x10 * u64::from(n)
    }

    fn stores(&self) -> u32 {
        self.state.lock().stores
    }
}

impl MemOps for Tables {
    fn read(&self, offset: u64, dst: &mut [u8], attrs: MemAttrs) -> MemResult {
        let stores = {
            let mut state = self.state.lock();
            let at = offset as usize;
            dst.copy_from_slice(&state.cells[at..at + dst.len()]);
            if attrs.debug {
                return Ok(());
            }
            state.stores += 1;
            state.stores
        };
        // The sibling's store: plain, straight into the RAM both share.
        self.ram
            .write_u8(OPERAND_PHYSICAL, Tables::value(stores) as u8)
    }

    fn write(&self, offset: u64, src: &[u8], _attrs: MemAttrs) -> MemResult {
        let at = offset as usize;
        self.state.lock().cells[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn constraints(&self) -> AccessConstraints {
        AccessConstraints::ANY
    }
}

/// `opcode` bytes, then `[OPERAND]` with register field `reg`.
fn on_operand(opcode: &[u8], reg: u8) -> Vec<u8> {
    let mut code = Vec::from(opcode);
    code.extend_from_slice(&[reg << 3 | 4, 0x25]);
    code.extend_from_slice(&(OPERAND as u32).to_le_bytes());
    code
}

/// Execute `code` once with `al` and `cl` set, the sibling storing
/// between its load and its store, and return the register file, the
/// operand, and what an observer was shown if one was `watched`.
fn contended(code: &[u8], al: u64, cl: u64, watched: bool) -> (u64, u64, Option<Vec<Brief>>) {
    let pc = long();
    let tables = Tables::map(&pc);
    let mut regs = pc.regs();
    regs.rax = al;
    regs.rcx = cl;
    pc.cpu.set_regs(regs);
    load(&pc, at::CODE0, &[code]);
    let log = watched.then(|| watch_all(&pc));
    assert_ne!(pc.cpu.step(), 0);
    // Three entries a walk — the tables map 2 MiB pages — and three walks:
    // for the fetch, for the load, and for the store, which has the dirty
    // bit to set. Nothing is walked when the instruction is made again.
    assert_eq!(tables.stores(), 9);
    assert_eq!(pc.regs().rip, at::CODE0 + code.len() as u64);
    (
        pc.regs().rax,
        u64::from(pc.ram.read_u8(OPERAND_PHYSICAL).unwrap()),
        log.map(|log| brief(&log.take())),
    )
}

/// What the operand held when the instruction first loaded it, and what the
/// sibling had made of it by the time the instruction came to store.
const FIRST: u64 = 0x60;
const LAST: u64 = 0x90;

#[test]
fn a_locked_instruction_made_again_reports_the_attempt_that_stood() {
    assert_eq!((Tables::value(6), Tables::value(9)), (FIRST, LAST));
    let inc = on_operand(&[0xf0, 0xfe], 0); // lock inc byte [OPERAND]
    for watched in [false, true] {
        let (_, operand, seen) = contended(&inc, 0, 0, watched);
        // One more than the sibling's last store, which was therefore not
        // overwritten: the first attempt loaded 0x60 and would have stored
        // 0x61.
        assert_eq!(operand, LAST + 1, "watched = {watched}");
        if let Some(seen) = seen {
            assert_eq!(
                seen,
                [
                    (Load, at::CODE0, OPERAND, 1, Some(LAST)),
                    (Store, at::CODE0, OPERAND, 1, Some(LAST + 1)),
                ],
                "one load and one store, and neither from the attempt that lost"
            );
        }
    }
}

#[test]
fn an_exchange_made_again_reports_once() {
    // `XCHG` with memory locks without the prefix.
    let xchg = on_operand(&[0x86], 0); // xchg [OPERAND], al
    for watched in [false, true] {
        let (al, operand, seen) = contended(&xchg, 0x77, 0, watched);
        assert_eq!((al, operand), (LAST, 0x77), "watched = {watched}");
        if let Some(seen) = seen {
            assert_eq!(
                seen,
                [
                    (Load, at::CODE0, OPERAND, 1, Some(LAST)),
                    (Store, at::CODE0, OPERAND, 1, Some(0x77)),
                ]
            );
        }
    }
}

#[test]
fn a_compare_and_exchange_that_matched_and_lost_reports_the_load_that_did_not_match() {
    // `AL` is what the operand holds when it is first loaded, so the first
    // attempt matches and goes to store `CL`. By then the operand has
    // changed: the attempt is made again, and this time does not match.
    let cmpxchg = on_operand(&[0xf0, 0x0f, 0xb0], 1); // lock cmpxchg [OPERAND], cl
    for watched in [false, true] {
        let (al, operand, seen) = contended(&cmpxchg, FIRST, 9, watched);
        assert_eq!((al, operand), (LAST, LAST), "watched = {watched}");
        if let Some(seen) = seen {
            assert_eq!(seen, [(Load, at::CODE0, OPERAND, 1, Some(LAST))]);
        }
    }
}
