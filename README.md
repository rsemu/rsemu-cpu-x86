# rsemu-cpu-x86

[![CI](https://github.com/rsemu/rsemu-cpu-x86/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-cpu-x86/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-cpu-x86.svg)](https://crates.io/crates/rsemu-cpu-x86)
[![docs.rs](https://img.shields.io/docsrs/rsemu-cpu-x86)](https://docs.rs/rsemu-cpu-x86)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

x86 (16/32/64-bit) CPU core for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

Add these dependencies to `Cargo.toml`.

```toml
[dependencies]
rsemu-core = "0.2"
rsemu-cpu-x86 = { version = "0.4", features = ["cpu-x86"] }
```

Put this in `src/main.rs` and run `cargo run` to check the registered classes.

```rust
use rsemu_core::machine::Catalog;

fn main() -> rsemu_core::Result<()> {
    let mut catalog = Catalog::new();
    rsemu_cpu_x86::register(&mut catalog)?;
    assert!(catalog.registry().get("cpu.x86").is_some());
    Ok(())
}
```

Component features include `cpu-x86`, `cpu-x86-lift`.
The default features are `std` and `cpu-x86`. See [Cargo.toml](Cargo.toml) for
the full feature list. For a `no_std` build with `alloc`, set `default-features
= false` on both dependencies and keep the component features you need.

The rsemu dependencies declared by this crate are `rsemu-float`, `rsemu-core`,
`rsemu-ir`, `rsemu-jit`.

## Developing

Clone [rsemu-dev](https://github.com/rsemu/rsemu-dev) and run these commands
from its root.

```sh
./clone-all.sh
cd crates/rsemu-cpu-x86
cargo test --all-features
```

The script checks out the crates side by side and writes
`crates/.cargo/config.toml`. Run Cargo inside the crate directory to use
the local dependencies. Each checkout has its own Git history.

See [the project guidelines](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md)
for design rules, source provenance and commit conventions.

## Comparing execution engines

Use the 15 interpreter loops to compare the interpreter, portable JIT and host
JIT in 32-bit protected mode, with legacy paging and in long mode.

```sh
cargo bench --all-features --bench x86_dispatch -- --compare --insns 1000000 --reps 5
cargo bench --all-features --bench x86_dispatch -- --compare --only paged32/load-heavy --budget 500
```

Two additional `flat32` rows use a zero-based, writable DS covering
4 GiB with paging enabled. The `paged32` rows keep the original relocated,
limited segment. The host JIT checks the current descriptor before
inlining data accesses, including in compatibility mode. Stack, FS and GS
accesses in 32-bit code retain their segment checks.

The reference steps exactly the requested instruction count. Each engine
runs for that many guest clocks in quanta of up to `--budget` ticks
(default 10,000). The harness checks registers, system state, cycles and
all RAM on every run, including warm-up. It times only the budget loop.
The last five columns count instructions retired in blocks, interpreted
instructions, executions of compiled blocks, inline loads and inline
stores. A zero compiled count can indicate fallback to the portable JIT.

### Measuring repeated string operations

```sh
cargo bench --all-features --bench x86_dispatch -- --compare --strings 1024 --reps 5
cargo bench --all-features --bench x86_dispatch -- --compare --strings 31 --only long64/cmpsb --insns 50000
```

This selects eight loops in paged 32-bit and 64-bit modes. Each loop
sets the source, destination and count, runs `REP MOVSB`, `REP STOSB`,
`REPNE CMPSB` or `REPNE SCASB`, then jumps back. The compare and scan
traverse the full range. The benchmark checks the final count, destination
and instruction pointer in addition to the engine comparisons above.

Choose 1 to 4096 bytes per REP and a multiple of five instructions
(default 5,000, or 100 with `--smoke`). Rates count one megabyte per
million elements, including loop setup time. A move counts each byte
once even though it reads and writes it.

## Measuring the interpreter

Run the budgeted interpreter workloads with paging off, with legacy
paging and in 64-bit mode. The harness reports median guest instruction
throughput and the range over the requested repetitions.

```sh
cargo bench --all-features --bench x86_dispatch -- --interp --path budget --insns 10000000 --reps 7
```

To isolate a row, add `--only long64/alu-loop` or `--only paged32/memcpy`.
Use `--only long64/extend` for signed and unsigned extensions followed by
`LEA`, `SETcc` and `CMOV`. Both outcomes occur over 256 loop iterations.
Use `--only long64/stack` for four pushes and four dependent pops. Both
workloads also support `--compare` to check all three engines.

For Callgrind, count instructions inside `X86::run_budget` and include the
warm-up when dividing by guest instructions. On x86-64, one million guest
instructions and one repetition plus the warm-up gave these counts with
the aligned fetch check, cached integer operand selection, narrower
register reads, deferred register snapshots and borrowing decoded instructions.

| Workload | Previous | Fetch and operand cache | Plus register reads | Plus deferred snapshots | Plus borrowed decodes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `long64/alu-loop` | 755 | 641 | 588 | 562 | 548 |
| `long64/call-ret` | 812 | 783 | 781 | 778 | 759 |
| `long64/load-heavy` | 849 | 765 | 755 | 732 | 718 |
| `paged32/memcpy` | 779 | 687 | 650 | 625 | 611 |
| `prot32/branchy` | 668 | 582 | 551 | 527 | 509 |

Ordinary in-page integer instructions save the instruction pointer,
stack pointer and flags. On a fault the interpreter reconstructs the
remaining register image from unchanged registers. A byte-at-a-time
fetch, locked operation or instruction with more complex restart
semantics still takes the full snapshot up front.

The interpreter borrows the decoded fields in place. On a miss, the
cache key comes directly from the bytes consumed by the decoder, even
when a second core changes RAM during the fetch. Each hit compares the
instruction bytes again. The cache remembers the register numbers and
addressing form. Values, effective addresses,
access checks and bus cycles still come from the current instruction.

The interpreter also borrows the decoded execution plan, skips address
preparation for register-only operations and charges fetch and base
execution together for in-page instructions. In a paired Callgrind
run on x86-64 Linux, the changes including inlined addition and
subtraction reduced the following host instruction counts inside
`run_budget`. Each row includes one million guest instructions plus
the same warm-up.

| Workload | Before (millions) | After (millions) |
| --- | ---: | ---: |
| `long64/alu-loop` | 1,068.7 | 1,052.1 |
| `long64/call-ret` | 1,491.7 | 1,466.9 |
| `long64/load-heavy` | 1,428.2 | 1,417.8 |
| `paged32/memcpy` | 1,201.2 | 1,181.2 |
| `prot32/branchy` | 997.7 | 975.2 |

## Inspecting a running core

`Machine::diagnostics()` includes the x86 cycle charge, cycle debt,
halt, shutdown and wait-for-SIPI flags, bus fault count and, after a
bus fault, its most recent address. Subtract `cycle_debt` from
`cycles` to recover the elapsed CPU ticks.

Once the translation engine has run, `jit_retired` and
`jit_interpreted` count guest instructions. Compare `jit_compiled`
with `jit_blocks` to see how often blocks ran as native code.
`jit_fast_loads` and `jit_fast_stores` count direct memory operations
in generated code. The `jit_` fields are host statistics and are
excluded from guest checkpoints.

## Comparing string operations with hardware

On x86-64 Linux the native comparison can exercise MOVS, STOS, LODS,
CMPS and SCAS. It varies the element width, address size, direction,
alignment and repeat count. Both operand ranges stay inside two pages
of test RAM and can overlap. The comparison checks all general registers,
flags and RAM against the host after each instruction.

```sh
RSEMU_X86_NATIVE_ONLY=strings RSEMU_X86_NATIVE_DIFF=100000 RSEMU_X86_NATIVE_SEED=42 \
  cargo test --release --all-features --test x86_native_diff -- --nocapture
```

A repeated comparison needs only equality to decide whether to
continue. The CPU computes the full arithmetic flags at completion
or a stop between iterations. On a guest fault, the count and indexes
retain progress and the flags return to their values at entry.

## Comparing stack frames with hardware

On x86-64 Linux, run the same `ENTER` and `LEAVE` instructions on the
host processor and in the emulator. The generator includes nested
frames, overlapping display pointers and unaligned stack accesses at
the edges of mapped memory.

```sh
RSEMU_X86_NATIVE_ONLY=frame RSEMU_X86_NATIVE_DIFF=100000 RSEMU_X86_NATIVE_SEED=42 \
  cargo test --release --all-features --test x86_native_diff -- --nocapture
```

The comparison checks exception vectors and page fault addresses.
When `ENTER` faults, the emulator checks the operands before making
any pushes. Hardware can leave partial writes, so the comparison skips
stack contents for that case.

## License

MIT. See [LICENSE](LICENSE).
