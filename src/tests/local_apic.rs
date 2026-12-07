//! A core with a local interrupt controller, run a budget at a time.
//!
//! `X86::interpret` holds the execution lock across a whole run, and a local
//! controller may only be asked with that lock released
//! (`LocalController::take_startup`). What lets the two coexist is the
//! controller's [`Notice`]: a run goes on while it is clear and ends at the
//! instruction that finds it up. These tests are the claim that this is the
//! machine the per-instruction ask ran — every one of them compares a core
//! whose controller watches against a twin whose controller makes no promise,
//! which is asked before every instruction exactly as every controller was
//! before the notice existed.
//!
//! These use a scripted controller and need no device. The same claims with a
//! real `pc.lapic`, one test per thing that can make it interrupt, are the
//! PC family's (`dev/pc/apic/cpu_tests.rs`).

use super::*;
use crate::core::space::{MemAttrs, MemOps, MemResult};
use crate::core::state::StateReader;
use crate::core::sync::{AtomicU64, Mutex, Ordering};
use crate::core::wire::{LocalController, Notice, Startup};

/// `inc eax ; inc ebx ; jmp` back to the first: a loop that only counts.
const SPIN: [u8; 4] = [0x40, 0x43, 0xeb, 0xfc];

/// A controller that answers what a test last told it to.
#[derive(Debug)]
struct Scripted {
    /// Whether it promises to raise a notice when its answer moves.
    watches: bool,
    notice: Mutex<Option<Arc<Notice>>>,
    answer: Mutex<Startup>,
    asks: AtomicU64,
}

impl Scripted {
    fn new(watches: bool) -> Arc<Scripted> {
        Arc::new(Scripted {
            watches,
            notice: Mutex::new(None),
            answer: Mutex::new(Startup::NONE),
            asks: AtomicU64::new(0),
        })
    }

    /// Change the answer, and say so the way `LocalController::watch` asks.
    fn set(&self, change: impl FnOnce(&mut Startup)) {
        change(&mut self.answer.lock());
        // One lock at a time: the two are at the same rank.
        let notice = self.notice.lock().clone();
        if let Some(notice) = notice {
            notice.raise();
        }
    }

    fn asks(&self) -> u64 {
        self.asks.load(Ordering::Relaxed)
    }

    /// Wire it to `pc`'s core. The core keeps a weak reference, so the caller
    /// keeps the controller.
    fn attach(self: &Arc<Scripted>, pc: &Pc) {
        let peer: Arc<dyn LocalController> = self.clone();
        pc.cpu
            .attach_local_controller("intr", Arc::downgrade(&peer));
    }
}

impl LocalController for Scripted {
    fn take_startup(&self) -> Startup {
        self.asks.fetch_add(1, Ordering::Relaxed);
        let mut answer = self.answer.lock();
        let out = *answer;
        // The two one-shot halves are consumed; the level stays.
        answer.init = false;
        answer.page = None;
        out
    }

    fn watch(&self, notice: &Arc<Notice>) -> bool {
        if !self.watches {
            return false;
        }
        *self.notice.lock() = Some(Arc::clone(notice));
        notice.raise();
        true
    }
}

/// A core spinning in protected mode with `intc` wired to it.
fn spinning(intc: &Arc<Scripted>) -> Pc {
    let pc = pc386();
    intc.attach(&pc);
    pc.start_protected();
    pc.write(at::CODE0, &SPIN);
    pc
}

#[test]
fn a_watching_controller_is_asked_once_and_then_only_when_it_says_so() {
    let intc = Scripted::new(true);
    let pc = spinning(&intc);
    for _ in 0..10 {
        assert_eq!(pc.cpu.run_budget(1_000), 1_000);
    }
    assert!(pc.regs().rax > 100, "the loop ran");
    assert_eq!(intc.asks(), 1, "once, for being wired, and never again");

    // And one step at a time it is the same: a clear notice is not an ask.
    for _ in 0..50 {
        assert!(pc.cpu.step() > 0);
    }
    assert_eq!(intc.asks(), 1);

    intc.set(|answer| answer.init = true);
    assert_eq!(pc.cpu.run_budget(1_000), 1_000);
    assert_eq!(intc.asks(), 2, "asked because it said so");
    assert!(pc.cpu.is_waiting_for_startup(), "and the INIT was taken");
}

#[test]
fn a_controller_that_makes_no_promise_is_asked_before_every_instruction() {
    let intc = Scripted::new(false);
    let pc = spinning(&intc);
    let mut steps = 0u64;
    for _ in 0..300 {
        assert!(pc.cpu.step() > 0);
        steps += 1;
    }
    assert_eq!(intc.asks(), steps, "one ask per instruction, stepped");
    let before = pc.regs();
    assert_eq!(pc.cpu.run_budget(1_000), 1_000);
    let after = pc.regs();
    // Three instructions a turn of the loop, and both counters started level.
    let ran = (after.rax - before.rax) + (after.rbx - before.rbx);
    assert!(ran > 50, "the loop ran");
    assert!(
        intc.asks() - steps >= ran,
        "and one ask per instruction inside a budget too: {} asks for at least {ran} instructions",
        intc.asks() - steps
    );
}

/// A region whose every write makes a controller report an INIT: the shape of
/// a processor writing an INIT to its own interrupt command register.
#[derive(Debug)]
struct InitPort(Arc<Scripted>);

impl MemOps for InitPort {
    fn read(&self, _offset: u64, dst: &mut [u8], _attrs: MemAttrs) -> MemResult {
        dst.fill(0);
        Ok(())
    }

    fn write(&self, _offset: u64, _src: &[u8], _attrs: MemAttrs) -> MemResult {
        self.0.set(|answer| answer.init = true);
        Ok(())
    }
}

/// The notice is read between every two instructions of a run, not once at
/// the top of it: an INIT the run's own instruction caused is taken before
/// the instruction after it, which is where a core asking every time took it.
#[test]
fn an_init_caused_inside_a_run_is_taken_at_the_next_instruction() {
    for watches in [true, false] {
        let intc = Scripted::new(watches);
        let pc = pc386();
        intc.attach(&pc);
        pc.cpu
            .space()
            .expect("a memory space")
            .topology()
            .map(
                Region::io("init", 0x1000, Arc::new(InitPort(intc.clone()))),
                0x0080_0000,
            )
            .expect("free above the RAM");
        pc.start_protected();
        // mov [0x800000], eax ; inc ebx ; inc ebx ; jmp $
        pc.write(
            at::CODE0,
            &[0xa3, 0x00, 0x00, 0x80, 0x00, 0x43, 0x43, 0xeb, 0xfe],
        );
        let mut regs = pc.regs();
        regs.rbx = 0;
        pc.cpu.set_regs(regs);
        assert_eq!(pc.cpu.run_budget(1_000), 1_000);
        let regs = pc.regs();
        assert_eq!(
            regs.rbx, 0,
            "watches={watches}: the INIT ran before either increment"
        );
        assert_eq!((regs.cs, regs.rip), (0xf000, 0xfff0), "watches={watches}");
        assert!(pc.cpu.is_waiting_for_startup(), "watches={watches}");
    }
}

/// The INIT level a core holds is what its controller last answered, and a
/// snapshot load replaces it with what the snapshot said. The notice is not in
/// the snapshot, so the load has to raise it — or a core restored as *held*
/// beside a controller that has since let go would never ask, and never run.
#[test]
fn a_snapshot_load_makes_the_core_ask_its_controller_again() {
    let intc = Scripted::new(true);
    let pc = spinning(&intc);
    intc.set(|answer| answer.held = true);
    assert_eq!(pc.cpu.step(), 0, "held in reset by the INIT line");
    assert!(pc.cpu.init_held());

    let mut shape = MachineShape::new();
    shape.add_device("/cpu0", "cpu.x86").unwrap();
    let mut writer = StateWriter::new(shape);
    {
        let mut chunk = writer.chunk("/cpu0", "cpu.x86", 6).unwrap();
        pc.cpu.save(&mut chunk).unwrap();
    }
    let bytes = writer.to_vec().unwrap();

    intc.set(|answer| answer.held = false);
    assert!(pc.cpu.step() > 0, "the line dropped and the core ran");
    assert!(!pc.cpu.lines.intc_notice.is_raised());
    let asked = intc.asks();

    let reader = StateReader::new(&bytes).unwrap();
    let (_, _, data) = reader.load_raw("/cpu0").unwrap();
    pc.cpu.load(&mut ChunkReader::new(data)).unwrap();
    assert!(pc.cpu.init_held(), "the snapshot's level, for the moment");
    assert!(
        pc.cpu.lines.intc_notice.is_raised(),
        "derived, so the load raised it"
    );
    assert!(
        pc.cpu.step() > 0,
        "the controller was asked again, said the line is low, and the core ran"
    );
    assert_eq!(intc.asks(), asked + 1);
}

/// Wiring a second controller forgets what the first one promised: the new
/// one is asked, and goes on being asked if it does not watch.
#[test]
fn rewiring_the_controller_starts_from_an_ask() {
    let watching = Scripted::new(true);
    let pc = spinning(&watching);
    assert_eq!(pc.cpu.run_budget(1_000), 1_000);
    assert_eq!(watching.asks(), 1);

    let silent = Scripted::new(false);
    silent.attach(&pc);
    assert!(pc.cpu.step() > 0);
    assert!(pc.cpu.step() > 0);
    assert_eq!(silent.asks(), 2, "no promise, so every boundary");
    assert_eq!(watching.asks(), 1, "and the old one is out of the picture");
}
