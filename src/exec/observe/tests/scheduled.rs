//! The observer on a core the scheduler drives: [`Device::run`] returns a
//! tick count, so the `WATCH` exit goes to [`Device::take_access_stop`]
//! (`core::exec::observe`, "Stopping a core the machine runs").

use rsemu_core::sched::Budget;

use super::*;

/// The loop every test here runs, from [`at::CODE0`]: a store to `0x7000`
/// and a load of it each time round, for ever.
///
/// ```text
///   b9 00 00 00 00         mov ecx, 0
/// loop:
///   ff c1                  inc ecx
///   89 0c 25 00 70 00 00   mov [0x7000], ecx
///   8b 14 25 00 70 00 00   mov edx, [0x7000]
///   01 d0                  add eax, edx
///   eb ec                  jmp loop
/// ```
const LOOP: [u8; 25] = [
    0xb9, 0x00, 0x00, 0x00, 0x00, 0xff, 0xc1, 0x89, 0x0c, 0x25, 0x00, 0x70, 0x00, 0x00, 0x8b, 0x14,
    0x25, 0x00, 0x70, 0x00, 0x00, 0x01, 0xd0, 0xeb, 0xec,
];
/// The store, and the instruction after it.
const STORE: u64 = at::CODE0 + 7;
const AFTER: u64 = STORE + 7;

/// Stops the core for the store of one value.
#[derive(Debug)]
struct StopOnValue(u64);

impl AccessObserver for StopOnValue {
    fn access(&self, access: &MemAccess) -> Verdict {
        if access.is_store() && access.value() == Some(self.0) {
            Verdict::Stop
        } else {
            Verdict::Continue
        }
    }
}

/// [`pm32`] at the top of [`LOOP`], with a watch attached through the
/// `Device` methods a machine uses that stops for the store of `stop_on`.
fn looping(stop_on: Option<u64>) -> Pc {
    let pc = pm32();
    pc.write(at::CODE0, &LOOP);
    let device: &dyn Device = &*pc.cpu;
    assert_eq!(device.access_watch_kinds(), AccessKinds::ALL);
    if let Some(value) = stop_on {
        let mut set = WatchSet::new();
        set.watch(AccessKinds::STORE, 0x7000..0x7004);
        let watch = AccessWatch::new(set, Arc::new(StopOnValue(value)));
        assert!(device.attach_access_watch(Some(watch)));
        assert!(pc.cpu.access_watch().is_some(), "the one seam, two routes");
    }
    pc
}

/// Run `pc` in budgets of `budget` ticks until it stops for an observer or
/// has been handed `limit` ticks, never letting it report more than it was
/// given. Returns the ticks reported and the stop.
fn drive(pc: &Pc, budget: u64, limit: u64) -> (u64, Option<Exit>) {
    let device: &dyn Device = &*pc.cpu;
    let mut reported = 0;
    while reported < limit {
        let consumed = device.run(Budget::of(budget)).ticks;
        assert!(consumed <= budget, "a report is never over the budget");
        reported += consumed;
        if let Some(exit) = device.take_access_stop() {
            assert_eq!(device.take_access_stop(), None, "handed out once");
            return (reported, Some(exit));
        }
        assert_eq!(consumed, budget, "only a stop returns short");
    }
    (reported, None)
}

#[test]
fn a_scheduled_core_ends_its_run_on_the_instruction_and_keeps_the_exit() {
    let pc = looping(Some(5));
    let (reported, exit) = drive(&pc, 1_000_000, 1_000_000);
    let exit = exit.expect("the fifth store stops the core");
    assert_eq!(exit.reason, ExitReason::WATCH);
    assert_eq!((exit.pc, exit.len), (STORE, 7));
    assert_eq!((exit.address, exit.access), (0x7000, Access::Write));
    assert_eq!(exit.detail, 4);
    // The store is complete and nothing after it has run.
    let regs = pc.regs();
    assert_eq!((regs.rip, regs.rcx, regs.rdx), (AFTER, 5, 4));
    assert_eq!(pc.read32(0x7000), 5);
    // What was reported is what was executed: short of the budget, with
    // nothing carried.
    assert!(reported < 1_000_000);
    assert_eq!(reported, pc.cpu.cycles());
    assert_eq!(pc.cpu.cycle_debt(), 0);

    // Not a halt: the next call carries on from the next instruction, with
    // no stop pending, and the observer does not ask again.
    let (_, exit) = drive(&pc, 1000, 10_000);
    assert_eq!(exit, None);
    assert!(pc.regs().rcx > 5);
}

#[test]
fn a_stop_is_the_same_stop_however_the_budget_is_cut() {
    let whole = looping(Some(40));
    let (reported, exit) = drive(&whole, 1_000_000, 1_000_000);
    let exit = exit.expect("the fortieth store stops the core");
    let want = (exit, whole.regs(), whole.cpu.cycles());
    assert_eq!(reported, want.2);
    // Budgets shorter than an instruction, and ones that end inside the
    // store: the overrun is carried as debt, and the core stops on the same
    // instruction after the same number of cycles.
    for budget in [1, 2, 3, 5, 7, 64, 1000] {
        let pc = looping(Some(40));
        let (reported, exit) = drive(&pc, budget, 1_000_000);
        let got = (exit.expect("it stops"), pc.regs(), pc.cpu.cycles());
        assert_eq!(got, want, "budget = {budget}");
        assert_eq!(
            reported + pc.cpu.cycle_debt(),
            want.2,
            "budget = {budget}: every cycle is reported or owed"
        );
    }
}

#[test]
fn a_scheduled_core_nobody_watches_keeps_no_stop_and_runs_as_before() {
    let detached = looping(None);
    let watched = looping(Some(u64::MAX)); // an observer that never asks
    for pc in [&detached, &watched] {
        let (reported, exit) = drive(pc, 777, 77_700);
        assert_eq!((reported, exit), (77_700, None));
    }
    assert_eq!(detached.regs(), watched.regs());
    assert_eq!(detached.cpu.cycles(), watched.cpu.cycles());
    assert_eq!(detached.cpu.cycle_debt(), watched.cpu.cycle_debt());

    // A stop nobody took is replaced by the next, and detaching through the
    // device stops the reports.
    let pc = looping(Some(3));
    let device: &dyn Device = &*pc.cpu;
    let _ = device.run(Budget::of(1_000_000));
    assert!(device.attach_access_watch(None));
    assert!(pc.cpu.access_watch().is_none());
    assert_eq!(device.run(Budget::of(500)).ticks, 500);
    let stop = device.take_access_stop().expect("still held");
    assert_eq!(stop.pc, STORE);
}
