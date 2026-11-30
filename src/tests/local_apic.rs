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
//! The first half uses a scripted controller and needs no device. The second
//! wires a real `pc.lapic` and goes through each thing that can make it
//! interrupt, one test apiece.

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

/// A real `pc.lapic` in front of the core, and every way it has of
/// interrupting.
#[cfg(feature = "dev-pc-apic")]
mod wired {
    use super::*;
    use crate::core::value::Width;
    use crate::core::wire::{Level, Wire, WireId, WireIdAllocator, WireSink, WireSource};
    use crate::cpu::x86::Engine;
    use crate::dev::pc::apic::{ApicBus, LocalApic};

    /// Where the processor's own APIC is mapped, above the harness's RAM.
    const APIC_AT: u64 = 0x0080_0000;
    /// And the APIC of a second processor, which is all of it these tests
    /// need: something else on the bus to send the Start-Up from.
    const OTHER_AT: u64 = 0x0090_0000;

    // Register offsets, *Intel SDM* Vol 3A Table 10-1.
    const TPR: u64 = 0x080;
    const EOI: u64 = 0x0b0;
    const SVR: u64 = 0x0f0;
    const ICR_LOW: u64 = 0x300;
    const ICR_HIGH: u64 = 0x310;
    const LVT_TIMER: u64 = 0x320;
    const LVT_LINT0: u64 = 0x350;
    const TIMER_INIT: u64 = 0x380;

    /// Interrupt command register values (SDM Vol 3A §10.6.1): bit 18 is the
    /// *self* shorthand, bits 8-10 the delivery mode, 14 the level and 15 the
    /// trigger mode.
    const TO_SELF: u32 = 1 << 18;
    const NMI: u32 = 0b100 << 8;
    const INIT_ASSERT: u32 = (0b101 << 8) | (1 << 14) | (1 << 15);
    const INIT_DEASSERT: u32 = (0b101 << 8) | (1 << 15);
    const STARTUP: u32 = 0b110 << 8;

    /// The vector these tests interrupt on, and a higher-priority one.
    const VECTOR: u32 = 0x41;
    const HIGHER: u32 = 0x51;

    /// Where the handler that ends a test sits, and the one that does not.
    const FINAL: u64 = 0x3800;
    const NESTED: u64 = 0x3900;

    /// The real controller, counting how often its processor asks — and, for
    /// the reference machine, declining to promise anything, which is what
    /// puts that machine on the path every core with a controller used to
    /// take.
    #[derive(Debug)]
    struct Counted {
        inner: Arc<dyn LocalController>,
        watches: bool,
        asks: AtomicU64,
    }

    impl LocalController for Counted {
        fn take_startup(&self) -> Startup {
            self.asks.fetch_add(1, Ordering::Relaxed);
            self.inner.take_startup()
        }

        fn watch(&self, notice: &Arc<Notice>) -> bool {
            self.watches && self.inner.watch(notice)
        }

        fn base_register(&self) -> u64 {
            self.inner.base_register()
        }

        fn set_base_register(&self, value: u64) {
            self.inner.set_base_register(value);
        }
    }

    struct Rig {
        pc: Pc,
        apic: LocalApic,
        /// Held for the roster: the bus keeps weak references.
        _other: LocalApic,
        intc: Arc<Counted>,
        lint0: Arc<dyn WireSink>,
        lint_src: WireId,
    }

    impl Rig {
        fn new(watches: bool) -> Rig {
            Rig::on(watches, Engine::Interp)
        }

        /// The same rig with its processor on a chosen engine.
        fn on(watches: bool, engine: Engine) -> Rig {
            let pc = pc386();
            // The harness builds an interpreted core; this one takes its
            // place over the same two spaces.
            let cpu = X86::new(
                Config::default()
                    .with_variant(Variant::I80486)
                    .with_features(Variant::I80486.features()),
            )
            .with_engine(engine);
            cpu.attach_space(pc.cpu.space().expect("a memory space"));
            cpu.attach_io_space(pc.cpu.io_space().expect("an I/O space"));
            let pc = Pc {
                cpu: Arc::new(cpu),
                ..pc
            };
            let bus = Arc::new(ApicBus::new());
            let apic = LocalApic::with_bus(0, true, Arc::clone(&bus));
            let other = LocalApic::with_bus(1, false, Arc::clone(&bus));
            let mut deferred = Deferred::new();
            let hosts = crate::core::HostObjects::new();
            for part in [&apic, &other] {
                let mut ctx =
                    RealizeCtx::new("/lapic", RequesterId::ANONYMOUS, &mut deferred, &hosts);
                part.realize(&mut ctx).expect("joins the bus");
            }
            let space = pc.cpu.space().expect("a memory space");
            for (part, base) in [(&apic, APIC_AT), (&other, OTHER_AT)] {
                space
                    .topology()
                    .map(part.region("regs").expect("a register page"), base)
                    .expect("free above the RAM");
            }

            // What a machine's realizer does with `wire lapic0.intr ->
            // cpu0.intr` and its `nmi` twin: a net per pin, the acknowledge
            // and the controller offered along the first.
            let ids = WireIdAllocator::new();
            for port in ["intr", "nmi"] {
                let id = ids.alloc();
                let pin = pc.cpu.sink(port, &[id]).expect("the core has the pin");
                let wire = Wire::builder()
                    .source(id)
                    .sink(pin.sink, pin.line)
                    .build_shared();
                apic.connect(port, WireSource::new(wire, id))
                    .expect("the APIC drives it");
            }
            let ack = apic.int_ack("intr").expect("offered on `intr`");
            pc.cpu.attach_int_ack("intr", Arc::downgrade(&ack));
            let intc = Arc::new(Counted {
                inner: apic.local_controller("intr").expect("offered on `intr`"),
                watches,
                asks: AtomicU64::new(0),
            });
            let peer: Arc<dyn LocalController> = intc.clone();
            pc.cpu
                .attach_local_controller("intr", Arc::downgrade(&peer));

            let lint_src = ids.alloc();
            let lint0 = apic.sink("lint0", &[lint_src]).expect("a LINT0 pin").sink;

            pc.start_protected();
            let mut regs = pc.regs();
            regs.eflags |= flags::IF;
            pc.cpu.set_regs(regs);
            for vector in [2, u64::from(VECTOR), 0xff] {
                pc.idt(vector, gate(0x08, FINAL as u32, sys_type::INT_GATE32, 0));
            }
            pc.idt(
                u64::from(HIGHER),
                gate(0x08, NESTED as u32, sys_type::INT_GATE32, 0),
            );
            // mov ecx, eax ; hlt -- where the interrupt landed, kept.
            pc.write(FINAL, &[0x89, 0xc1, 0xf4]);
            let rig = Rig {
                pc,
                apic,
                _other: other,
                intc,
                lint0,
                lint_src,
            };
            // Software-enabled, which is what firmware does first and what an
            // LVT entry needs before it delivers anything.
            rig.poke(APIC_AT + SVR, 0x1ff);
            rig
        }

        /// A register write from outside the guest, through the space.
        fn poke(&self, addr: u64, value: u32) {
            self.pc
                .cpu
                .space()
                .expect("a memory space")
                .write(addr, Width::U32, u64::from(value), MemAttrs::DEFAULT)
                .expect("a 32-bit aligned register write");
        }

        fn drive_lint0(&self, level: Level) {
            self.lint0.set_level(self.lint_src, 0, level);
        }

        fn asks(&self) -> u64 {
            self.intc.asks.load(Ordering::Relaxed)
        }

        /// Everything a boundary in the wrong place would move.
        fn observe(&self) -> (Regs, u64, u64, bool, bool, bool) {
            let cpu = &self.pc.cpu;
            (
                cpu.regs(),
                cpu.cycles(),
                cpu.cycle_debt(),
                cpu.is_halted(),
                cpu.is_waiting_for_startup(),
                cpu.init_held(),
            )
        }
    }

    /// `mov dword [APIC_AT + reg], value`.
    fn store(reg: u64, value: u32) -> Vec<u8> {
        let mut code = alloc::vec![0xc7, 0x05];
        code.extend_from_slice(&((APIC_AT + reg) as u32).to_le_bytes());
        code.extend_from_slice(&value.to_le_bytes());
        code
    }

    /// `parts` one after another, with [`SPIN`] behind them.
    fn program(parts: &[&[u8]]) -> Vec<u8> {
        let mut code: Vec<u8> = parts.concat();
        code.extend_from_slice(&SPIN);
        code
    }

    /// `inc eax` three times: something to be interrupted after.
    const WARM_UP: [u8; 3] = [0x40, 0x40, 0x40];

    /// The round an event from outside the guest arrives before.
    const EVENT_ROUND: u64 = 200;

    /// Run `code` on a core whose controller watches and on one whose
    /// controller is asked before every instruction, through four hundred
    /// budgets of every length from one tick to a couple of hundred, and
    /// insist they are the same machine after each.
    ///
    /// `setup` runs on both before the first budget and `event` on both before
    /// budget [`EVENT_ROUND`]. The watching machine comes back for the test to
    /// look at where it ended up.
    fn agree(code: &[u8], setup: impl Fn(&Rig), event: impl Fn(&Rig)) -> Rig {
        let run = Rig::new(true);
        let reference = Rig::new(false);
        for rig in [&run, &reference] {
            rig.pc.write(at::CODE0, code);
            setup(rig);
        }
        for round in 0..400u64 {
            if round == EVENT_ROUND {
                event(&run);
                event(&reference);
            }
            let ticks = 1 + (round * 7) % 211;
            assert_eq!(run.pc.cpu.run_budget(ticks), ticks);
            assert_eq!(reference.pc.cpu.run_budget(ticks), ticks);
            assert_eq!(run.observe(), reference.observe(), "round {round}");
        }
        assert!(
            reference.asks() >= 400,
            "the reference really was asked at every boundary: {}",
            reference.asks()
        );
        assert!(
            run.asks() <= 4,
            "and the watching core only when told: {}",
            run.asks()
        );
        run
    }

    /// The machine took an interrupt and is sitting in the final handler.
    fn landed(rig: &Rig) -> Regs {
        let regs = rig.pc.regs();
        assert!(rig.pc.cpu.is_halted(), "the handler's HLT");
        assert_eq!(regs.rip, FINAL + 3, "in the final handler");
        assert!(regs.rcx > 0, "after the loop had run");
        regs
    }

    #[test]
    fn a_budget_with_a_local_apic_wired_is_the_steps_it_replaces() {
        // Nothing interrupts: the plain case, and the one the lock was being
        // taken for forty million times a second.
        let rig = agree(&program(&[]), |_| {}, |_| {});
        assert!(rig.pc.regs().rax > 1_000, "the loop ran");
        assert_eq!(rig.asks(), 1, "one ask, for being wired");
    }

    #[test]
    fn an_interprocessor_interrupt_is_taken_at_the_same_boundary() {
        let code = program(&[&WARM_UP, &store(ICR_LOW, TO_SELF | VECTOR)]);
        let rig = agree(&code, |_| {}, |_| {});
        assert_eq!(landed(&rig).rcx, 3, "straight after the write that sent it");
    }

    #[test]
    fn lowering_the_task_priority_delivers_at_the_same_boundary() {
        let code = program(&[
            &store(TPR, 0xf0),
            &store(ICR_LOW, TO_SELF | VECTOR),
            &WARM_UP,
            &store(TPR, 0),
        ]);
        let rig = agree(&code, |_| {}, |_| {});
        assert_eq!(
            landed(&rig).rcx,
            3,
            "held off by the priority, and taken when it dropped"
        );
    }

    #[test]
    fn an_end_of_interrupt_delivers_what_it_was_holding_off() {
        // The higher vector's handler requests the lower one, re-enables
        // interrupts, and only then writes the end-of-interrupt: the lower
        // request is in the way of nothing until that write.
        let nested = program(&[
            &store(ICR_LOW, TO_SELF | VECTOR),
            &[0xfb, 0x40, 0x40],
            &store(EOI, 0),
            &[0x40, 0x40],
        ]);
        let code = program(&[&store(ICR_LOW, TO_SELF | HIGHER)]);
        let rig = agree(&code, |rig| rig.pc.write(NESTED, &nested), |_| {});
        assert_eq!(landed(&rig).rcx, 2, "after the two increments before it");
    }

    #[test]
    fn unmasking_a_local_vector_delivers_at_the_same_boundary() {
        // LINT0 as `ExtINT`, masked, with the pin already high: the request
        // exists and the mask bit is all that stands in front of it. Nothing
        // answers the forwarded acknowledge here, so the vector is the
        // spurious one.
        let code = program(&[&WARM_UP, &store(LVT_LINT0, 0x700)]);
        let rig = agree(
            &code,
            |rig| {
                rig.poke(APIC_AT + LVT_LINT0, 0x1_0700);
                rig.drive_lint0(Level::High);
            },
            |_| {},
        );
        assert_eq!(landed(&rig).rcx, 3);
    }

    #[test]
    fn a_non_maskable_interrupt_is_taken_at_the_same_boundary() {
        let code = program(&[&WARM_UP, &store(ICR_LOW, TO_SELF | NMI)]);
        let rig = agree(&code, |_| {}, |_| {});
        assert_eq!(landed(&rig).rcx, 3);
    }

    #[test]
    fn a_line_changing_from_outside_is_taken_at_the_same_boundary() {
        let rig = agree(
            &program(&[]),
            |rig| rig.poke(APIC_AT + LVT_LINT0, VECTOR),
            |rig| rig.drive_lint0(Level::High),
        );
        landed(&rig);
    }

    #[test]
    fn the_timer_expiring_is_taken_at_the_same_boundary() {
        let code = program(&[&store(LVT_TIMER, VECTOR), &store(TIMER_INIT, 1_000)]);
        let rig = agree(
            &code,
            |_| {},
            // The scheduler's part, by hand: this harness has no clock domain
            // to catch the APIC up from.
            |rig| rig.apic.advance_to(1_000_000),
        );
        landed(&rig);
    }

    #[test]
    fn an_init_and_a_start_up_are_taken_at_the_same_boundaries() {
        // The processor INITs itself mid-run, and then something else on the
        // bus drops the line and names a page -- the MP specification's
        // sequence (v1.4 section B.4), with its first step self-inflicted so
        // that it lands inside a run rather than between two.
        let code = program(&[&WARM_UP, &store(ICR_LOW, TO_SELF | INIT_ASSERT)]);
        let rig = agree(
            &code,
            // inc ax ; jmp back -- sixteen-bit code at the page the Start-Up
            // names.
            |rig| rig.pc.write(0x8000, &[0x40, 0xeb, 0xfd]),
            |rig| {
                assert!(rig.pc.cpu.is_waiting_for_startup(), "the INIT was taken");
                assert!(rig.pc.cpu.init_held(), "and the line is still up");
                rig.poke(OTHER_AT + ICR_HIGH, 0);
                rig.poke(OTHER_AT + ICR_LOW, INIT_DEASSERT);
                rig.poke(OTHER_AT + ICR_LOW, STARTUP | 0x08);
            },
        );
        let regs = rig.pc.regs();
        assert!(
            !rig.pc.cpu.is_waiting_for_startup(),
            "the Start-Up was taken"
        );
        assert_eq!(regs.cs, 0x0800, "at the page it named");
        assert!(regs.rax > 100, "and the processor is running there");
        assert_eq!(rig.asks(), 3, "wired, the INIT, and the line and page");
    }

    /// Every engine this build has, the oracle first.
    fn engines() -> Vec<Engine> {
        #[allow(unused_mut)]
        let mut all = alloc::vec![Engine::Interp];
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        all.extend([Engine::Jit, Engine::JitHost]);
        all
    }

    /// Where a store that must never happen would land: RAM, which an INIT
    /// leaves alone where it clears the registers that could have counted.
    const MARK: u64 = 0x5000;

    /// `mov dword [MARK], 0x600d600d`.
    fn mark() -> Vec<u8> {
        let mut code = alloc::vec![0xc7, 0x05];
        code.extend_from_slice(&(MARK as u32).to_le_bytes());
        code.extend_from_slice(&0x600d_600du32.to_le_bytes());
        code
    }

    /// Run `code` on `engine` and on the oracle through the same budgets, and
    /// insist they are the same machine after each. `budget` gives round
    /// `n`'s length.
    ///
    /// The oracle is the interpreter with a controller that makes no promise,
    /// so it is asked before every instruction: the definition of where an
    /// INIT is taken. `watches` is for the core under test, which comes back.
    fn engines_agree(
        code: &[u8],
        engine: Engine,
        watches: bool,
        setup: impl Fn(&Rig),
        budget: impl Fn(u64) -> u64,
    ) -> Rig {
        let oracle = Rig::on(false, Engine::Interp);
        let run = Rig::on(watches, engine);
        for rig in [&oracle, &run] {
            rig.pc.write(at::CODE0, code);
            setup(rig);
        }
        for round in 0..40u64 {
            let ticks = budget(round);
            assert_eq!(oracle.pc.cpu.run_budget(ticks), ticks);
            assert_eq!(run.pc.cpu.run_budget(ticks), ticks);
            assert_eq!(
                run.observe(),
                oracle.observe(),
                "{engine:?}, watches={watches}, round {round} of {ticks} ticks"
            );
            assert_eq!(
                run.pc.read32(MARK),
                oracle.pc.read32(MARK),
                "{engine:?}, watches={watches}, round {round}"
            );
        }
        run
    }

    /// Round `n`'s budget, in ticks.
    type Budgets = fn(u64) -> u64;

    /// The two shapes of budget the comparisons below are made under: one
    /// long enough that a whole chain of blocks fits in the first, which is
    /// where a block's own store is mid-block; and short ones of every
    /// length, which put a budget's end on every instruction in turn.
    fn budgets() -> [(&'static str, Budgets); 2] {
        [
            ("long", |_| 10_000),
            ("short", |round| 1 + (round * 7) % 53),
        ]
    }

    /// A processor that sends itself an INIT takes it before its next
    /// instruction, on every engine.
    ///
    /// The message is addressed rather than sent with the *self* shorthand:
    /// the destination field names this processor's own APIC ID, 0, in
    /// physical mode (bit 11 clear), with the level bit (14) set and the
    /// trigger mode (15) level, which is "INIT" rather than "INIT level
    /// de-assert" (the interrupt command register, SDM Vol 3A §10.6.1).
    ///
    /// The store is the fifth instruction of a straight line, so a translated
    /// engine meets it in the middle of a block. The interpreter reads the
    /// controller's notice after every instruction; a block has to leave at
    /// the boundary the store ends on, or the instructions behind it run on a
    /// processor that was reset before them.
    #[test]
    fn an_init_a_processor_sends_itself_is_taken_where_the_interpreter_takes_it() {
        let code = program(&[
            &WARM_UP,
            &store(ICR_HIGH, 0),
            &store(ICR_LOW, INIT_ASSERT),
            &mark(),
            &WARM_UP,
        ]);
        for engine in engines() {
            for watches in [true, false] {
                for (name, budget) in budgets() {
                    let rig = engines_agree(&code, engine, watches, |_| {}, budget);
                    let what = alloc::format!("{engine:?}/{name}, watches={watches}");
                    let regs = rig.pc.regs();
                    assert_eq!(rig.pc.read32(MARK), 0, "{what}: nothing ran after it");
                    assert_eq!((regs.cs, regs.rip), (0xf000, 0xfff0), "{what}");
                    assert!(rig.pc.cpu.is_waiting_for_startup(), "{what}");
                    assert!(rig.pc.cpu.init_held(), "{what}: still asserted");
                    // The comparison means nothing if the interpreter ran the
                    // store on the translated core's behalf: three increments
                    // and the two register writes retired inside a block, and
                    // nothing after them did.
                    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
                    if engine != Engine::Interp && watches && name == "long" {
                        let stats = rig.pc.cpu.jit_stats().expect("a translating core");
                        assert_eq!(stats.retired, 5, "{what}: {stats:?}");
                    }
                }
            }
        }
    }

    /// A processor cannot start itself up, and no engine lets it.
    ///
    /// A Start-Up is accepted only by a processor waiting for one (MP
    /// specification v1.4 §B.4; SDM Vol 3A §10.6.1 lists it as delivery mode
    /// `110`), and a processor that is waiting executes nothing, so there is
    /// no instruction it could send one with: a single core has no way to
    /// cause a Start-Up it then accepts. What it can do is write the whole
    /// sequence in a straight line -- INIT, the level de-assert, the Start-Up
    /// -- and the INIT is taken after the first write, leaving the other two
    /// unexecuted and the line still asserted.
    ///
    /// An engine that asked its controller only at the end of the block would
    /// run all three, find an INIT, a released line and a page together, and
    /// come out of reset at the page: a processor that restarted itself.
    #[test]
    fn a_processor_cannot_start_itself_up_on_any_engine() {
        let code = program(&[
            &WARM_UP,
            &store(ICR_HIGH, 0),
            &store(ICR_LOW, INIT_ASSERT),
            &store(ICR_LOW, INIT_DEASSERT),
            &store(ICR_LOW, STARTUP | 0x08),
            &mark(),
        ]);
        for engine in engines() {
            for watches in [true, false] {
                for (name, budget) in budgets() {
                    let rig = engines_agree(
                        &code,
                        engine,
                        watches,
                        // inc ax ; jmp back -- where the Start-Up would land.
                        |rig| rig.pc.write(0x8000, &[0x40, 0xeb, 0xfd]),
                        budget,
                    );
                    let what = alloc::format!("{engine:?}/{name}, watches={watches}");
                    let regs = rig.pc.regs();
                    assert!(rig.pc.cpu.is_waiting_for_startup(), "{what}");
                    assert!(rig.pc.cpu.init_held(), "{what}: the de-assert never ran");
                    assert_eq!((regs.cs, regs.rip), (0xf000, 0xfff0), "{what}");
                    assert_eq!(rig.pc.read32(MARK), 0, "{what}");
                    assert!(
                        rig.apic.waiting_for_startup(),
                        "{what}: and the APIC was sent no Start-Up"
                    );
                }
            }
        }
    }

    #[test]
    fn the_core_gives_its_notice_back_when_the_machine_goes() {
        // The reference runs one way -- the APIC keeps the core's notice and
        // the notice names nothing -- so the notice closes no cycle and is
        // freed with the machine.
        let rig = Rig::new(true);
        let notice = Arc::clone(&rig.pc.cpu.lines.intc_notice);
        // This handle, the core's own, and the APIC's.
        assert_eq!(Arc::strong_count(&notice), 3);
        drop(rig);
        assert_eq!(Arc::strong_count(&notice), 1);
    }
}
