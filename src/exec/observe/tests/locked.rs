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
//! A byte is what every build can compare-and-exchange in guest RAM as one
//! host operation. A wider operand is one too where it is naturally aligned
//! and the build has `ram-wide` (`RamStore::update_value`); anywhere else the
//! interpreter checks it a byte at a time against what it loaded, all of it
//! before any of it is stored (`Exec::locked_write_bytes`). Both are here,
//! and the second half of this file is the same in either build.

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
    /// The byte the sibling stores to, physically.
    target: u64,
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
        Tables::map_onto(pc, OPERAND_PHYSICAL)
    }

    /// [`Tables::map`] with the sibling storing to the byte at `target`.
    fn map_onto(pc: &Pc, target: u64) -> Arc<Tables> {
        let cells = (0..TABLES_LEN)
            .map(|i| pc.ram.read_u8(PML4 + i).unwrap())
            .collect();
        let tables = Arc::new(Tables {
            ram: pc.ram.clone(),
            target,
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
        self.ram.write_u8(self.target, Tables::value(stores) as u8)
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

/// `opcode` bytes, then `[OPERAND + skew]` with register field `reg`.
fn on_skewed(opcode: &[u8], reg: u8, skew: u64) -> Vec<u8> {
    let mut code = Vec::from(opcode);
    code.extend_from_slice(&[reg << 3 | 4, 0x25]);
    code.extend_from_slice(&((OPERAND + skew) as u32).to_le_bytes());
    code
}

/// An operand of `width` bytes at `OPERAND + skew`, holding `initial`, of
/// which the sibling stores to byte `byte`.
#[derive(Debug, Clone, Copy)]
struct Wide {
    skew: u64,
    width: u8,
    byte: u64,
    initial: u64,
}

impl Wide {
    /// `initial` with the sibling's `n`th store in it.
    fn after(self, n: u32) -> u64 {
        let shift = 8 * self.byte;
        (self.initial & !(0xff << shift)) | (Tables::value(n) << shift)
    }

    /// How many times the tables are walked: for the fetch, and for the load
    /// and for the store of each page the operand lies on.
    fn walks(self) -> u32 {
        let pages = if (self.skew & 0xfff) + u64::from(self.width) > 0x1000 {
            2
        } else {
            1
        };
        1 + 2 * pages
    }

    /// What the operand held when the instruction first loaded it — when
    /// the walk for the last page it lies on was done.
    fn first(self) -> u64 {
        self.after(self.walks().div_ceil(2) * 3)
    }

    /// What the sibling had made of it by the time the instruction came to
    /// store.
    fn last(self) -> u64 {
        self.after(self.walks() * 3)
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - 8 * u32::from(self.width))
    }

    /// [`contended`] for this operand: `rax` and `rcx` set, and the register
    /// file, the operand and the records afterwards.
    fn contended(
        self,
        code: &[u8],
        rax: u64,
        rcx: u64,
        watched: bool,
    ) -> (u64, u64, Option<Vec<Brief>>) {
        let pc = long();
        let physical = OPERAND_PHYSICAL + self.skew;
        pc.write(
            physical,
            &self.initial.to_le_bytes()[..usize::from(self.width)],
        );
        let tables = Tables::map_onto(&pc, physical + self.byte);
        let mut regs = pc.regs();
        regs.rax = rax;
        regs.rcx = rcx;
        pc.cpu.set_regs(regs);
        load(&pc, at::CODE0, &[code]);
        let log = watched.then(|| watch_all(&pc));
        assert_ne!(pc.cpu.step(), 0);
        assert_eq!(tables.stores(), self.walks() * 3);
        assert_eq!(pc.regs().rip, at::CODE0 + code.len() as u64);
        let mut held = [0u8; 8];
        for (i, byte) in held.iter_mut().enumerate().take(usize::from(self.width)) {
            *byte = pc.ram.read_u8(physical + i as u64).unwrap();
        }
        (
            pc.regs().rax,
            u64::from_le_bytes(held),
            log.map(|log| brief(&log.take())),
        )
    }
}

/// Operands wider than a byte: naturally aligned, where a build with
/// `ram-wide` exchanges them as one host operation, and not, where no build
/// can. The sibling stores to a byte that is not the first, and the value
/// is one whose increment carries, so an attempt that stored a byte at a
/// time until it met the changed one would have left the low bytes behind.
const WIDE: &[Wide] = &[
    Wide {
        skew: 0,
        width: 2,
        byte: 1,
        initial: 0x11ff,
    },
    Wide {
        skew: 0,
        width: 4,
        byte: 2,
        initial: 0xaa00_bbff,
    },
    Wide {
        skew: 1,
        width: 4,
        byte: 3,
        initial: 0xaa00_bbff,
    },
    Wide {
        skew: 0,
        width: 8,
        byte: 5,
        initial: 0x0102_0304_05ff_ffff,
    },
    Wide {
        skew: 3,
        width: 8,
        byte: 7,
        initial: 0x0102_0304_05ff_ffff,
    },
    // On two pages, where the interpreter loads and stores a byte at a time
    // and the sibling's byte is on the second.
    Wide {
        skew: 0xffe,
        width: 4,
        byte: 3,
        initial: 0xaa00_bbff,
    },
    Wide {
        skew: 0xffb,
        width: 8,
        byte: 6,
        initial: 0x0102_0304_05ff_ffff,
    },
];

impl Wide {
    /// The operand-size prefix this width needs in 64-bit mode, and the
    /// record's value field for `value`.
    fn prefix(self) -> &'static [u8] {
        match self.width {
            2 => &[0x66],
            8 => &[0x48],
            _ => &[],
        }
    }
}

#[test]
fn a_wide_locked_store_that_lost_is_made_again_and_never_in_part() {
    for &wide in WIDE {
        // `lock inc [operand]`: the lock prefix, then the operand size.
        let mut opcode = alloc::vec![0xf0];
        opcode.extend_from_slice(wide.prefix());
        opcode.push(0xff);
        let inc = on_skewed(&opcode, 0, wide.skew);
        for watched in [false, true] {
            let what = alloc::format!("{wide:?}, watched = {watched}");
            let (_, operand, seen) = wide.contended(&inc, 0, 0, watched);
            let last = wide.last();
            // One more than what the sibling left, whole: the attempt that
            // loaded the sixth store's value stored none of its bytes.
            assert_eq!(operand, last.wrapping_add(1) & wide.mask(), "{what}");
            if let Some(seen) = seen {
                let at = OPERAND + wide.skew;
                assert_eq!(
                    seen,
                    [
                        (Load, at::CODE0, at, wide.width, Some(last)),
                        (
                            Store,
                            at::CODE0,
                            at,
                            wide.width,
                            Some(last.wrapping_add(1) & wide.mask())
                        ),
                    ],
                    "{what}"
                );
            }
        }
    }
}

#[test]
fn a_wide_exchange_and_a_wide_compare_and_exchange_are_made_again_too() {
    for &wide in WIDE {
        let mut xchg = Vec::from(wide.prefix());
        xchg.push(0x87); // xchg [operand], rax
        let xchg = on_skewed(&xchg, 0, wide.skew);
        let mut cmpxchg = alloc::vec![0xf0];
        cmpxchg.extend_from_slice(wide.prefix());
        cmpxchg.extend_from_slice(&[0x0f, 0xb1]); // lock cmpxchg [operand], rcx
        let cmpxchg = on_skewed(&cmpxchg, 1, wide.skew);
        let (first, last) = (wide.first(), wide.last());
        for watched in [false, true] {
            let what = alloc::format!("{wide:?}, watched = {watched}");
            let (rax, operand, _) = wide.contended(&xchg, 0x77, 0, watched);
            assert_eq!((rax & wide.mask(), operand), (last, 0x77), "{what}");
            // `rax` is what the operand holds when it is first loaded: the
            // first attempt matches, loses its store, and is made again —
            // when it no longer matches, and stores nothing.
            let (rax, operand, seen) = wide.contended(&cmpxchg, first, 9, watched);
            assert_eq!((rax & wide.mask(), operand), (last, last), "{what}");
            if let Some(seen) = seen {
                let at = OPERAND + wide.skew;
                assert_eq!(
                    seen,
                    [(Load, at::CODE0, at, wide.width, Some(last))],
                    "{what}"
                );
            }
        }
    }
}
