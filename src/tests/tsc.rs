//! A time-stamp counter supplied from outside the core and shared between
//! the cores of a machine (`crate::tsc`, [`X86::attach_tsc`]).

use super::*;
use crate::prot::msr;
use crate::{ClockTsc, TscSource};
use rsemu_core::sched::HostClock;
use rsemu_core::state::StateReader;
use rsemu_core::sync::{AtomicU64, Ordering};

/// A clock the test steps by hand: deterministic, as an embedder's own
/// virtual clock is.
#[derive(Debug, Default)]
struct Stepped(AtomicU64);

impl Stepped {
    fn set(&self, nanos: u64) {
        self.0.store(nanos, Ordering::Relaxed);
    }
}

impl HostClock for Stepped {
    fn monotonic_nanos(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// `rdtsc ; hlt`.
const RDTSC: &[u8] = &[0x0f, 0x31, 0xf4];
/// `rdtscp ; hlt`.
const RDTSCP: &[u8] = &[0x0f, 0x01, 0xf9, 0xf4];

/// `mov ecx, IA32_TIME_STAMP_COUNTER ; rdmsr ; hlt`.
fn rdmsr_tsc() -> Vec<u8> {
    let mut code = alloc::vec![0xb9];
    code.extend_from_slice(&msr::TSC.to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x32, 0xf4]);
    code
}

/// `mov ecx, IA32_TIME_STAMP_COUNTER ; mov eax, lo ; mov edx, hi ; wrmsr ;
/// hlt`.
fn wrmsr_tsc(value: u64) -> Vec<u8> {
    let mut code = alloc::vec![0xb9];
    code.extend_from_slice(&msr::TSC.to_le_bytes());
    code.push(0xb8);
    code.extend_from_slice(&(value as u32).to_le_bytes());
    code.push(0xba);
    code.extend_from_slice(&((value >> 32) as u32).to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x30, 0xf4]);
    code
}

/// A core in flat 32-bit protected mode at privilege 0, with `RDTSCP`.
fn core() -> Pc {
    let pc = Pc::with_features(
        Variant::X86_64,
        Features {
            rdtscp: true,
            ..Features::X86_64
        },
    );
    pc.start_protected();
    pc
}

/// Run `code` on `pc` from the top to its `hlt`, and give back `EDX:EAX`.
fn edx_eax(pc: &Pc, code: &[u8]) -> u64 {
    pc.write(at::CODE0, code);
    let mut regs = pc.regs();
    regs.rip = at::CODE0;
    pc.cpu.set_regs(regs);
    pc.cpu.session.lock().state.halted = false;
    assert!(pc.run(50) < 50, "the program reached its hlt");
    let regs = pc.regs();
    assert_eq!(regs.rip, at::CODE0 + code.len() as u64, "and did not fault");
    ((regs.rdx & 0xffff_ffff) << 32) | (regs.rax & 0xffff_ffff)
}

/// Two cores on one [`ClockTsc`], as `(clock, counter, [a, b])`.
fn pair(hz: u64) -> (Arc<Stepped>, Arc<ClockTsc>, [Pc; 2]) {
    let clock = Arc::new(Stepped::default());
    let tsc = Arc::new(ClockTsc::new(clock.clone(), hz));
    let cores = [core(), core()];
    for pc in &cores {
        pc.cpu.attach_tsc(tsc.clone());
    }
    (clock, tsc, cores)
}

/// The thing asked for: every core of the machine reads one counter, by all
/// three routes, and it advances at the stated rate against the clock.
#[test]
fn two_cores_on_one_source_read_one_counter_at_its_rate() {
    let (clock, tsc, [a, b]) = pair(3_000_000_000);
    // The cores have done different amounts of work, which is what made
    // their own counts disagree.
    for _ in 0..7 {
        edx_eax(&a, RDTSC);
    }
    assert_ne!(a.cpu.cycles(), b.cpu.cycles());

    let mut last = 0;
    for nanos in [0u64, 1, 333, 1_000_000, 1_000_000_007, 86_400_000_000_000] {
        clock.set(nanos);
        // Exact integer arithmetic: three ticks a nanosecond.
        let expected = nanos * 3;
        assert_eq!(tsc.ticks_at(nanos), expected);
        for pc in [&a, &b] {
            assert_eq!(edx_eax(pc, RDTSC), expected, "RDTSC at {nanos} ns");
            assert_eq!(edx_eax(pc, RDTSCP), expected, "RDTSCP at {nanos} ns");
            assert_eq!(edx_eax(pc, &rdmsr_tsc()), expected, "RDMSR at {nanos} ns");
            assert_eq!(pc.cpu.tsc(), expected, "and from outside");
        }
        assert!(expected >= last, "and it never steps back");
        last = expected;
    }
}

/// A rate that does not divide a nanosecond rounds down and loses nothing
/// over time: the scale is of the whole reading, not of a step.
#[test]
fn a_rate_is_applied_to_the_whole_reading_without_drift() {
    let (clock, tsc, [a, _]) = pair(2_400_000_001);
    let mut last = 0;
    for nanos in (0..2_000u64).chain([999_999_999, 1_000_000_000, 7_000_000_000]) {
        clock.set(nanos);
        let expected = (u128::from(nanos) * 2_400_000_001 / 1_000_000_000) as u64;
        let read = edx_eax(&a, RDTSC);
        assert_eq!(read, expected);
        assert!(read >= last, "monotonic through the rounding");
        last = read;
    }
    clock.set(1_000_000_000);
    assert_eq!(tsc.ticks(), 2_400_000_001, "one second is exactly the rate");
    assert_eq!(tsc.hz(), 2_400_000_001);
}

/// A write to `IA32_TSC` moves the processor that made it and no other, and
/// counting goes on from the value written at the source's rate.
#[test]
fn a_write_moves_one_core_and_the_source_stays_everyones() {
    let (clock, tsc, [a, b]) = pair(1_000_000_000);
    clock.set(5_000);
    edx_eax(&a, &wrmsr_tsc(0x1234_5678_9abc));
    assert_eq!(edx_eax(&a, RDTSC), 0x1234_5678_9abc, "read back");
    assert_eq!(edx_eax(&b, RDTSC), 5_000, "the sibling did not move");
    assert_eq!(tsc.ticks(), 5_000, "and neither did the source");
    clock.set(5_100);
    assert_eq!(
        edx_eax(&a, RDTSC),
        0x1234_5678_9abc + 100,
        "and it counts on"
    );
    assert_eq!(edx_eax(&b, RDTSC), 5_100);

    // `set_cycles` is the same write made by the host.
    b.cpu.set_cycles(42);
    assert_eq!(edx_eax(&b, RDTSC), 42);
    assert_eq!(edx_eax(&a, RDTSC), 0x1234_5678_9abc + 100);

    // Moving the base moves every core, each by the same amount.
    tsc.set_at(5_100, 1_000_000);
    assert_eq!(edx_eax(&b, RDTSC), 42 + (1_000_000 - 5_100));
    // Attaching again drops the offset: the core reads the source exactly.
    a.cpu.attach_tsc(tsc.clone());
    assert_eq!(edx_eax(&a, RDTSC), 1_000_000);
}

/// An [`AtomicU64`] is a source: a cell the embedder publishes a count into.
#[test]
fn a_cell_is_a_source() {
    let cell = Arc::new(AtomicU64::new(0));
    let [a, b] = [core(), core()];
    a.cpu.attach_tsc(cell.clone());
    b.cpu.attach_tsc(cell.clone());
    for value in [0u64, 9, 0xffff_ffff_0000_0001, u64::MAX] {
        cell.store(value, Ordering::Relaxed);
        assert_eq!(edx_eax(&a, RDTSC), value);
        assert_eq!(edx_eax(&b, &rdmsr_tsc()), value);
    }
}

/// A core nobody gave a source to is the core it was: the counter is its own
/// charge count, read and written as before, and the type that carries a
/// source costs it nothing it can observe.
#[test]
fn without_a_source_the_counter_is_the_cores_own_count() {
    let plain = core();
    // A second core that has a source for a while and gives it back.
    let lent = core();
    let (clock, tsc, _) = pair(1_000_000_000);
    clock.set(77);
    lent.cpu.attach_tsc(tsc);
    assert_eq!(lent.cpu.tsc(), 77);
    assert!(lent.cpu.detach_tsc().is_some());
    assert_eq!(lent.cpu.tsc(), 77, "it counts on from what it last read");
    assert!(lent.cpu.detach_tsc().is_none());

    // The plain core: every read is the charge count where the read is made,
    // exactly as it was before a source could exist.
    let mut last = 0;
    for _ in 0..5 {
        let before = plain.cpu.cycles();
        let read = edx_eax(&plain, RDTSC);
        let after = plain.cpu.cycles();
        assert!(
            before < read && read <= after,
            "{before} < {read} <= {after}"
        );
        assert!(read > last);
        last = read;
        assert_eq!(plain.cpu.tsc(), after, "no debt outside a budget");
    }
    edx_eax(&plain, &wrmsr_tsc(1 << 40));
    assert!(
        plain.cpu.cycles() >= 1 << 40,
        "a write moves the count itself"
    );
    plain.cpu.set_cycles(123);
    assert_eq!(plain.cpu.cycles(), 123);
}

/// A snapshot is the same bytes with a source attached as without, and a
/// restore leaves the core reading its source exactly.
#[test]
fn a_source_is_wiring_that_no_snapshot_carries() {
    let save = |pc: &Pc| {
        let mut shape = MachineShape::new();
        shape.add_device("/cpu0", "cpu.x86").unwrap();
        let mut writer = StateWriter::new(shape);
        {
            let mut chunk = writer
                .chunk("/cpu0", "cpu.x86", crate::CLASS.version)
                .unwrap();
            pc.cpu.save(&mut chunk).unwrap();
        }
        writer.to_vec().unwrap()
    };
    let (clock, tsc, [a, b]) = pair(1_000);
    clock.set(4_000_000);
    // The same work on a core with a source and on one without.
    let plain = core();
    for pc in [&a, &plain] {
        edx_eax(pc, &[0x90, 0x90, 0xf4]);
    }
    let with_source = save(&a);
    assert!(
        with_source == save(&plain),
        "the source is not in the chunk"
    );
    a.cpu.set_cycles(9_999);
    assert_eq!(a.cpu.tsc(), 9_999);
    assert!(save(&a) == with_source, "nor is the offset a write leaves");

    // Restored into a core on the source: synchronised with it, the write
    // forgotten, as a core leaving reset is.
    let reader = StateReader::new(&with_source).unwrap();
    let (_, _, data) = reader.load_raw("/cpu0").unwrap();
    a.cpu.load(&mut ChunkReader::new(data)).unwrap();
    assert_eq!(a.cpu.tsc(), tsc.ticks());
    assert_eq!(a.cpu.tsc(), b.cpu.tsc());
    // Restored into a core with none: its own count, from the chunk.
    let (_, _, data) = reader.load_raw("/cpu0").unwrap();
    plain.cpu.load(&mut ChunkReader::new(data)).unwrap();
    assert_eq!(plain.cpu.tsc(), plain.cpu.cycles());
    // The embedder's half: one reading saved beside the snapshot, given back.
    let saved_ticks = tsc.ticks_at(4_000_000);
    clock.set(9_000_000);
    assert_eq!(a.cpu.tsc(), saved_ticks + 5, "the clock went on meanwhile");
    tsc.set_at(clock.monotonic_nanos(), saved_ticks);
    assert_eq!(a.cpu.tsc(), saved_ticks, "and the counter is put back");
    assert_eq!(b.cpu.tsc(), saved_ticks, "for every core at once");
}

/// A power-on reset resynchronises a core with its source; the source stays
/// attached.
#[test]
fn a_power_on_reset_keeps_the_source_and_drops_the_offset() {
    let (clock, _, [a, _]) = pair(1_000_000_000);
    clock.set(10);
    a.cpu.set_cycles(1_000_000);
    assert_eq!(a.cpu.tsc(), 1_000_000);
    Device::reset(&*a.cpu, ResetKind::Cold);
    assert_eq!(a.cpu.tsc(), 10);
}

/// The same counter under every engine: no engine translates a read of it.
#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
#[test]
fn every_engine_reads_the_source() {
    use crate::Engine;
    use rsemu_core::space::{AddressSpace, RamStore, Region};

    let clock = Arc::new(Stepped::default());
    let tsc = Arc::new(ClockTsc::new(clock.clone(), 2_000_000_000));
    for engine in [Engine::Interp, Engine::Jit, Engine::JitHost] {
        let model = core();
        let mem = AddressSpace::new("mem", 32);
        mem.topology()
            .map(Region::ram("ram", model.ram.clone()), 0)
            .expect("mapped at zero");
        let cpu = Arc::new(X86::new(model.cpu.config()).with_engine(engine));
        cpu.attach_space(Arc::new(mem));
        cpu.set_sys(model.cpu.sys());
        cpu.set_regs(model.regs());
        cpu.session.lock().state.reset_pending = false;
        cpu.attach_tsc(tsc.clone());
        let pc = Pc {
            cpu,
            ram: model.ram.clone(),
            rom: Arc::new(RamStore::new(0x1000)),
            ports: Arc::new(RamStore::new(0x1000)),
        };
        // A loop first, so a translating engine has blocks to run before it
        // meets the read: mov ecx, 50 ; dec ecx ; jnz -3 ; rdtsc ; hlt.
        let code = [0xb9, 50, 0, 0, 0, 0x49, 0x75, 0xfd, 0x0f, 0x31, 0xf4];
        for nanos in [500u64, 501, 1_000_000] {
            clock.set(nanos);
            pc.write(at::CODE0, &code);
            let mut regs = pc.regs();
            regs.rip = at::CODE0;
            pc.cpu.set_regs(regs);
            pc.cpu.session.lock().state.halted = false;
            pc.cpu.run(100_000);
            let regs = pc.regs();
            assert_eq!(regs.rip, at::CODE0 + code.len() as u64, "{engine:?}");
            assert_eq!(
                ((regs.rdx & 0xffff_ffff) << 32) | (regs.rax & 0xffff_ffff),
                nanos * 2,
                "{engine:?} at {nanos} ns"
            );
        }
    }
}
