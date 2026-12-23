//! One time-stamp counter for the cores of a machine, driven by the host's
//! clock, with each core on a host thread of its own — the arrangement a
//! user-mode embedder publishing a paravirtual clock page runs
//! (`rsemu_cpu_x86::tsc`, rsemu/rsemu#331).
//!
//! The unit tests hold the arithmetic and the architecture on a clock they
//! step by hand. This one is the opt-in case: `MonotonicClock`, read from
//! two threads at once, where what has to hold is that no core ever reads a
//! value below one any core had already read.

#![cfg(all(feature = "cpu-x86", feature = "std", target_has_atomic = "64"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rsemu_core::host::clock::MonotonicClock;
use rsemu_core::space::{AddressSpace, MemAttrs, RamStore, Region};
use rsemu_cpu_x86::{ClockTsc, Config, TscSource, Variant, X86};

/// `rdtsc ; jmp $-2`, at `0000:0000`.
const PROGRAM: &[u8] = &[0x0f, 0x31, 0xeb, 0xfc];
/// `jmp far 0000:0000`, at the reset vector.
const RESET_JUMP: &[u8] = &[0xea, 0x00, 0x00, 0x00, 0x00];
/// The counter's rate: three ticks a nanosecond.
const HZ: u64 = 3_000_000_000;
/// How many times each core reads the counter.
const READS: usize = 20_000;

fn core(tsc: &Arc<ClockTsc>) -> Arc<X86> {
    let space = Arc::new(AddressSpace::new("mem", 32));
    space
        .topology()
        .map(Region::ram("ram", Arc::new(RamStore::new(0x1_0000))), 0)
        .expect("64 KiB at zero");
    space
        .topology()
        .map(
            Region::ram("rom", Arc::new(RamStore::new(0x1_0000))),
            0xffff_0000,
        )
        .expect("64 KiB at the top");
    space
        .write_bytes(0, PROGRAM, MemAttrs::DEFAULT)
        .expect("the program lands");
    space
        .write_bytes(0xffff_fff0, RESET_JUMP, MemAttrs::DEFAULT)
        .expect("the reset vector lands");
    let cpu = Arc::new(X86::new(Config::default().with_variant(Variant::X86_64)));
    cpu.attach_space(space);
    cpu.attach_tsc(Arc::clone(tsc) as Arc<dyn TscSource>);
    cpu
}

#[test]
fn two_cores_on_two_threads_never_see_the_shared_counter_step_back() {
    let tsc = Arc::new(ClockTsc::new(Arc::new(MonotonicClock::new()), HZ));
    // The highest value any core has read so far.
    let seen = Arc::new(AtomicU64::new(0));
    std::thread::scope(|s| {
        for _ in 0..2 {
            let cpu = core(&tsc);
            let (tsc, seen) = (Arc::clone(&tsc), Arc::clone(&seen));
            s.spawn(move || {
                let mut reads = 0;
                let mut own = 0;
                for _ in 0..READS * 2 + 8 {
                    // Taken before the instruction, so a counter that is one
                    // counter cannot answer below them.
                    let others = seen.load(Ordering::SeqCst);
                    let before = tsc.ticks();
                    assert!(cpu.step() > 0, "the core runs");
                    let regs = cpu.regs();
                    if regs.rip != 2 {
                        continue; // the reset, or the jump back
                    }
                    let read = ((regs.rdx & 0xffff_ffff) << 32) | (regs.rax & 0xffff_ffff);
                    let after = tsc.ticks();
                    assert!(
                        before <= read && read <= after,
                        "RDTSC is the source where the instruction ran: \
                         {before} <= {read} <= {after}"
                    );
                    assert!(read >= own, "monotonic on one core");
                    assert!(read >= others, "and across the two");
                    own = read;
                    seen.fetch_max(read, Ordering::SeqCst);
                    reads += 1;
                }
                assert!(reads >= READS, "the core read the counter {reads} times");
            });
        }
    });
    // The rate, against the same clock: what the embedder would publish.
    let nanos = 2_000_000_000;
    assert_eq!(tsc.ticks_at(nanos), 2 * HZ);
}
