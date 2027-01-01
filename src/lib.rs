//! Intel x86: the 8086 and 8088 in real mode, the 80386 and 80486 with
//! protection, paging and 32-bit operands, and x86-64 with long mode.

// Keep the summary when this component is disabled. The links below need its API.
#![cfg(feature = "cpu-x86")]
//!
//! `ROADMAP.md` §6 calls x86 "the hard one". One interpreter covers every
//! part, selected by [`Variant`] and [`Features`] rather than by a second
//! module, because the generations really are close to a superset chain — and
//! where they are not, the difference is named and modelled rather than
//! flattened (the table in the private `exec` module lists all ten, and
//! [`isa::L64`] lists the ones long mode added).
//!
//! # The lattice, not the ladder
//!
//! [`Variant`] names a *part* and [`Features`] says what it has, and the two
//! are separate on purpose (`ROADMAP.md` §6.1.1). `PAE` arrived on a Pentium
//! Pro with no long mode; `SYSCALL` on an AMD K6 with no 64-bit anything;
//! `NX` on parts that shipped both with and without it inside one model
//! number. So a decode or execute site asks whether the *feature* is present,
//! never whether the variant is at least some other variant — and [`Variant`]
//! is deliberately not `Ord`, so it cannot grow the comparison that would make
//! that possible.
//!
//! # What is modelled
//!
//! **Real mode, on every part.** `segment:offset` through a 20-bit adder on an
//! 8086, with the address wrapping at 1 MiB — `0xffff:0x0010` is physical
//! `0x00000`, which is the behaviour the A20 gate was later invented to
//! suppress. On a 386 the same instructions go through a cached descriptor
//! instead, so the address is 32 bits and the segment's limit is checked.
//!
//! **Every 8086 instruction**, the undocumented encodings included, because
//! the 8086 has no invalid-opcode exception and the hardware corpus tests all
//! of them: `SALC`, `SETMO`, `POP CS`, the `60`-`6F` jump aliases, the second
//! `RET` encodings, and the group extensions Intel left blank. The undefined
//! *flag* results with them: each was matched against silicon rather than
//! guessed, and `exec` documents them one by one.
//!
//! **The 80186 and 80386 additions**: `PUSHA`/`POPA`, `ENTER`/`LEAVE`,
//! `BOUND`, `INS`/`OUTS`, the immediate shifts, the three-operand `IMUL`, and
//! the whole two-byte `0F` page — `MOVZX`/`MOVSX`, `BSF`/`BSR`, the bit tests,
//! `SHLD`/`SHRD`, `SETcc`, the near conditional jumps, `LSS`/`LFS`/`LGS`, and
//! the control-, debug- and test-register moves. On an 80486, `CPUID`,
//! `BSWAP`, `XADD`, `CMPXCHG`, `INVLPG` and the cache instructions.
//!
//! **Protected mode** ([`prot`]): the global, local and interrupt descriptor
//! tables; segment registers as a selector plus a **cached descriptor**, which
//! is what makes a live descriptor edit invisible until a reload and what
//! makes unreal mode work; privilege levels with the `CPL`/`RPL`/`DPL` checks;
//! call, interrupt, trap and task gates; the task state segment, its
//! privilege-0 stack and its I/O permission bitmap; and task switching.
//!
//! **Paging** ([`paging`]): one walk at four depths — off, the two-level
//! directory and table, PAE's three levels of 64-bit entries, and IA-32e's
//! four — with 4 MiB, 2 MiB and 1 GiB pages, `CR2` and `CR3`, the accessed and
//! dirty bits written by the walk itself, a translation-lookaside buffer so
//! they are written once rather than on every access, `INVLPG`, and page
//! faults with their error code. The debug walk shares the same function
//! rather than duplicating it.
//!
//! **Long mode** ([`prot`], [`isa`]): `EFER.LME` and the `LMA` bit the
//! processor sets for itself when paging comes on; `CR4` and the
//! model-specific registers; the `REX` prefix, sixteen 64-bit registers, and
//! `RIP`-relative addressing; the changed default operand sizes and the
//! twenty-odd encodings long mode reclaimed; 64-bit and compatibility submodes
//! with the descriptor `L` bit that selects them; sixteen-byte system
//! descriptors and interrupt gates with their interrupt-stack table; the
//! canonical-address rule; and `SYSCALL`, `SYSRET` and `SWAPGS`.
//!
//! **The x87 unit** ([`fpu`], and [`rsemu_float`] for the arithmetic): the
//! eight-register rotating stack with its tag word, the control word's
//! precision and rounding control, the status word's condition codes, the six
//! exception masks and the deferred `#MF` they produce, `FXCH` and the stack
//! overflow and underflow rules, the environment and whole-unit save formats,
//! and the 80-bit double extended format itself. **In software throughout** —
//! there is no host `f32` or `f64` anywhere on the path from an escape to a
//! result, which is what makes two hosts agree bit for bit (`ROADMAP.md`
//! §9.1).
//!
//! **SSE and SSE2** ([`fpu`] again): sixteen `XMM` registers, `MXCSR` with its
//! rounding, flush-to-zero and denormals-are-zero bits mapped onto
//! [`rsemu_float::Env`], the scalar and packed single- and double-precision
//! arithmetic, the compares that write `EFLAGS` and the ones that write a
//! lane mask, the conversions, the shuffles, SSE2's whole packed-**integer**
//! half — the adds and subtracts at four widths with and without saturation,
//! the compares, the packs and unpacks, the shifts by an immediate and by a
//! register, the multiplies, `PSADBW`, `PSHUFD` and the two half-register word
//! shuffles, `PMOVMSKB`, `PINSRW`/`PEXTRW` — and `FXSAVE`/`FXRSTOR`.
//! `CR4.OSFXSR` and `CR4.OSXMMEXCPT` now decide something: without the first
//! an SSE instruction is `#UD`, and without the second an unmasked SIMD
//! exception is `#UD` rather than `#XM`.
//!
//! **The XSAVE feature set** (`xsave`, off in every preset): `XCR0` with
//! `XGETBV`/`XSETBV`, `CR4.OSXSAVE` and its live echo in `CPUID` leaf 1, leaf
//! `0Dh`'s enumeration, and `XSAVE`, `XSAVEOPT`, `XSAVEC` and `XRSTOR` (both
//! formats) over the x87 and SSE components, with the header rules and the
//! init optimisation. `XGETBV` with `ECX = 1` reports an exact `XINUSE`.
//! The components above the legacy region are one table, whose one row is
//! AVX's `YMM` upper halves. See `xsave.rs`.
//!
//! **AVX** (`avx`, off in every preset; needs `xsave` and `sse42`): the VEX
//! prefix, decoded in `isa` where each legacy row says whether and how it is
//! reached through one (*Intel SDM* volume 2 appendix A's `v`/`v1` marks,
//! [`isa::Vex`]); the sixteen `YMM` registers, whose upper halves a legacy SSE
//! write keeps and a `VEX.128` write zeroes; the gate (`#UD` without the
//! feature, outside protected mode, without `CR4.OSXSAVE` or with `XCR0[2:1]`
//! not `11b`, then `#NM` for `CR0.TS` — and `CR0.EM` ignored); every
//! floating-point SSE–SSE4.1 instruction at 128 and 256 bits with a
//! non-destructive third operand, all thirty-two `VCMP` predicates, every
//! integer SSE2–SSE4.2 instruction at 128 bits, and AVX's own broadcasts,
//! 128-bit inserts, extracts and permutes, in-lane permutes, masked moves
//! (masked-off elements are never accessed), `VTESTPS`/`PD`, the is4 blends
//! and `VZEROUPPER`/`VZEROALL`. The 256-bit lanes run the same kernels SSE
//! does, once per 128-bit half. See `avx.rs`.
//!
//! **AVX2, FMA and F16C** (`avx2`, `fma`, `f16c`, off in every preset; each
//! needs `avx`): the 256-bit integer forms, with the cross-lane widening
//! moves, `VPMOVMSKB` and the shift counts done as the SDM says rather than
//! per lane; the integer broadcasts and 128-bit moves, the cross-lane
//! permutes, `VPBLENDD`, the variable shifts, `VPMASKMOVD`/`Q` and the
//! gathers (VSIB addressing, the mask as a restartable progress record); the
//! sixty fused multiply-adds, rounded once with the SDM's NaN order; and the
//! half-precision conversions.
//!
//! **MMX** (`mmx`): the eight `MM` registers, which are the significands of
//! the eight x87 registers rather than storage of their own, with the
//! architectural side effects of that aliasing — every MMX instruction sets
//! `TOP` to zero and the tag word to all-valid, a write to `MMn` sets the
//! exponent and sign of physical register `n` to all ones, and `EMMS` empties
//! the tag word — so `FSAVE` and `FXSAVE` carry the MMX state without knowing
//! it exists. The whole integer set, SSE's additions on `MM` registers, and
//! SSE2's (`PADDQ`, `PSUBQ`, `PMULUDQ`, `MOVQ2DQ`, `MOVDQ2Q`, the `CVT*PI*`
//! conversions).
//!
//! **The model-specific registers** ([`prot::msr`]): `RDMSR` and `WRMSR`
//! reaching `IA32_EFER`, the four `SYSCALL` registers, the three segment-base
//! registers, the time-stamp counter that `RDTSC` also reads,
//! `IA32_TSC_AUX` that `RDTSCP` reads beside it — the counter is the core's
//! own count unless the embedder supplies one, which the cores of a machine
//! can then share ([`tsc`], [`X86::attach_tsc`]) —
//! `IA32_MISC_ENABLE`, the twenty memory-type range registers
//! ([`prot::mtrr`]), and
//! `IA32_APIC_BASE` — which is the one whose *state* is not in the processor at
//! all, and reaches this core's own interrupt controller through
//! [`rsemu_core::wire::LocalController`]. An address this
//! core does not implement raises `#GP(0)`; a guest that read a plausible zero
//! instead would conclude a feature was present and disabled, and misbehave a
//! long way from the cause.
//!
//! **Starting a second processor**: the INIT and Start-Up pair, which is what
//! makes an application processor possible. `INIT` — a pin, or a message from
//! this core's own local interrupt controller — is a *lesser* restart than
//! `RESET`: it leaves the processor in the **wait-for-SIPI** state rather than
//! fetching from the reset vector, and nothing but a Start-Up moves it from
//! there, not an `INTR` and not an `NMI`. A Start-Up names a page, and the
//! processor begins executing at `CS:IP = page << 8 : 0`. See
//! [`X86::request_init`] and [`X86::start_up`], the *MultiProcessor
//! Specification* v1.4 §B.4 for the sequence a guest writes, and
//! `tests/pc_apic_smp.rs` for a guest writing it.
//!
//! **The exception model**: faults, traps and aborts, with the vectors and
//! error codes the manual gives them; faults restart the instruction they came
//! from; and the double-fault table decides whether a second exception is
//! taken on its own or escalates, with a third shutting the processor down.
//!
//! **Exits to the host** ([`ExitingCore`], `core::exec`): `SYSCALL`,
//! `SYSENTER` and a host-selected set of `INT n` vectors
//! ([`X86::set_syscall_vectors`]), every exception an instruction raises,
//! `HLT`, `INT3`/`ICEBP`, and host-armed execution breakpoints on linear
//! addresses ([`X86::add_breakpoint`], [`X86::add_breakpoint_range`]) can each
//! leave the core instead of reaching the guest, on every engine. That is what
//! a user-mode personality runs a guest on. `docs/cpu/x86.md` ("Exits to the
//! host") has where each one leaves `RIP` and what [`FaultDetail`] carries.
//!
//! **An observer for the guest's memory accesses** (`core::exec::observe`,
//! [`ExitingCore::set_access_watch`]): every load and store an instruction
//! makes for its operands — the stack and an exception's frame included —
//! reported with its linear and physical address, the operand's width, the
//! bytes and the instruction's address, to an observer that can also ask for
//! [`ExitReason::WATCH`]. In every mode and under every engine; nothing on the
//! operand path but one test when none is attached. `docs/cpu/x86.md`
//! ("Observing memory accesses") says what a record is.
//!
//! A separate I/O address space for `IN`/`OUT`, supplied by the machine as a
//! second [`AddressSpace`] — not a corner of memory, which is what the
//! architecture says and what a PC's chipset relies on.
//!
//! # What is not
//!
//! - **The x87 transcendentals are correctly rounded, not reproduced.**
//!   `F2XM1`, `FYL2X`, `FYL2XP1`, `FPTAN`, `FPATAN`, `FSIN`, `FCOS` and
//!   `FSINCOS` return the exact result rounded once
//!   ([`rsemu_float::elementary`]), which is inside the architectural bound
//!   on every part but is not any one part's low bits — and for a huge
//!   argument near a multiple of `pi` it is the true sine, where silicon
//!   reduces against a 66-bit `pi`.
//! - **No `FERR#` pin.** An unmasked x87 exception is delivered as `#MF` only
//!   with `CR0.NE` set; with it clear a real PC routes the exception through
//!   the chipset to IRQ 13, and no wire models that, so the exception stays
//!   pending instead of being delivered down a path that does not exist.
//! - **No `MONITOR`/`MWAIT`**: SSE3 is here otherwise ([`Features::sse3`]),
//!   and those two raise `#UD` with their own `CPUID` bit clear. SSSE3,
//!   SSE4.1 and SSE4.2 are here ([`Features::ssse3`], [`Features::sse41`],
//!   [`Features::sse42`]), and so is `POPCNT` ([`Features::popcnt`]) —
//!   with `CMPXCHG16B` and 64-bit `LAHF`/`SAHF`, the whole x86-64-v2 level
//!   ([`Features::X86_64_V2`]). `LZCNT` is here too ([`Features::lzcnt`]);
//!   without it `F3 0F BD` executes as `BSR`. So is `MOVBE`
//!   ([`Features::movbe`]). AVX is here too ([`Features::avx`]: the VEX
//!   encoding, the `YMM` registers, XSAVE component 2), and so are AVX2, FMA
//!   and F16C ([`Features::avx2`], [`Features::fma`], [`Features::f16c`])
//!   and the VEX-encoded general-register instructions, BMI1 and BMI2
//!   ([`Features::bmi1`], [`Features::bmi2`], with `TZCNT`) — the whole
//!   x86-64-v3 level ([`Features::X86_64_V3`], `level = "v3"`).
//! - **No misaligned-SSE mode.** A sixteen-byte memory operand of a legacy
//!   SSE encoding must be sixteen-byte aligned and is `#GP(0)` otherwise,
//!   ahead of any fault the access would raise; the unaligned moves,
//!   `LDDQU` and the SSE4.2 string compares are excused, as are narrower
//!   operands and every VEX encoding but the aligned moves. AMD's
//!   `MXCSR.MM`, which lifts the requirement, is a reserved `MXCSR` bit here.
//! - **No `XSAVES`/`XRSTORS`**, and so no `IA32_XSS`: they exist for
//!   supervisor state components, and there are none to save. `CPUID` leaf
//!   `0Dh` says so.
//! - **No hardware task switching in long mode**, which is the architecture:
//!   a far transfer to a task gate or a task state segment is `#GP` there, and
//!   the 64-bit task state segment is read only for its stack pointers.
//! - **No virtual-address width above 48 bits.** Five-level paging (`LA57`)
//!   is not implemented, and `CPUID` leaf `8000_0008` reports 48.
//! - **Virtual-8086 mode, but none of the extensions.** The mode is here: an
//!   `IRET` from privilege 0 off a frame whose flags image has `VM` set enters
//!   a task with an 8086's segmentation and no segment protection, the six
//!   `IOPL`-sensitive instructions fault below `IOPL` 3, the I/O permission
//!   bitmap is consulted whatever `IOPL` says, and an interrupt leaves through
//!   the protected-mode table pushing the nine-doubleword frame (*Intel SDM*
//!   Vol 3A §20.2, §20.3). `CR4.VME`, `CR4.PVI` and the interrupt-redirection
//!   bitmap are **not**, so `EFLAGS.VIF` and `VIP` still have no storage; a
//!   monitor that wanted them would be told a mechanism exists behind them.
//! - **The debug registers fire.** `DR7` arms execution breakpoints (a `#DB`
//!   fault before the instruction, `RF` to step over), data breakpoints on
//!   writes or on reads and writes, and — with `CR4.DE` — I/O breakpoints on
//!   port accesses (each a `#DB` trap after the instruction), at one, two,
//!   four or eight bytes, with `DR6` saying which; single step sets
//!   `DR6.BS`. General detect (`DR7.GD`) makes a debug-register `MOV` a `#DB`
//!   fault with `DR6.BD`, and entering the handler clears it. Every other
//!   fault pushes `RF = 1`, and a task switch clears the local enables.
//!   Not modelled: the task-state segment's `T` bit (`DR6.BT`), which no
//!   long-mode guest can reach. `TR6`/`TR7` store and do nothing. The *host's* execution breakpoints
//!   ([`X86::add_breakpoint`]) are a separate mechanism and fire as an exit.
//! - **No alignment check.** `CR0.AM` and `EFLAGS.AC` have storage; no `#AC`
//!   is ever raised.
//! - **`LOCK` holds a bus lock, and against a *plain* store it still does
//!   not.** `CMPXCHG`, `XADD`, `XCHG` with a memory operand — locked
//!   *implicitly*, prefix or not (*Intel SDM* volume 2, `XCHG`) — and
//!   `CMPXCHG8B`/`CMPXCHG16B` are each an `Exec::read_mem` followed by an
//!   `Exec::write_mem`, with a window between them. `Exec::instruction` now
//!   holds [`AddressSpace::bus_lock`] across the whole of one of these
//!   whenever `LOCK#` is asserted, so the window is closed against another
//!   master's *locked* access — which is what every guest spinlock, refcount
//!   and futex is on both sides of the contention. A plain store by a sibling
//!   can still land in it, where hardware would have held it off.
//!
//!   The *barrier* half is not a gap and is worth saying so, because a mutex
//!   does not supply it and for a while this one did not: `BusLock` fences at
//!   `SeqCst` on the way in and on the way out, so a locked instruction is
//!   ordered against this core's own earlier and later accesses the way
//!   *Intel SDM* volume 3 §9.1.2 requires. That is the property `smp_mb()`
//!   uses, `lock addl $0, -4(%rsp)` being what an x86-64 Linux emits for it.
//!
//!   Where the line is drawn and why is
//!   [`rsemu_core::space::BusLock`]'s "What it does not
//!   make atomic"; the short form is that closing the plain-store half means
//!   every store in the machine taking that lock, and a plain store racing a
//!   locked read-modify-write is already a data race in the guest's own terms.
//!
//!   The justification the ignored `LOCK` used to carry — *one core, one bus,
//!   and nothing to contend with* — was false and is worth recording as such:
//!   `pc-at-smp`, `q35-linux-smp` and `pc-apic` all declare two processors,
//!   `ThreadingMode::Parallel` is implemented, and `q35-linux-smp` boots a
//!   stock kernel that reports two. Two cores adding one to a shared word
//!   twenty thousand times each returned about 35 000 of 40 000; see
//!   `tests/x86_bus_lock.rs`, which is that measurement.
//!
//!   One lock serves every engine, because the exposure was the
//!   *interpreter's* alone: `cpu::x86::lift::classify` refuses a `LOCK` prefix
//!   outright and none of these four encodings is in the lifted subset, so a
//!   translated build reaches the same code.
//!
//!   **The exclusive monitor RISC-V and AArch64 use is not the answer here**,
//!   and the difference is the whole design question. `LR`/`SC` and
//!   `LDXR`/`STXR` are a *pair* with an architectural failure outcome, so a
//!   global monitor can break a reservation and the store reports that it was
//!   broken; the guest's own loop retries. x86 has no pair, no reservation and
//!   no failure outcome, so a monitor that is licensed to clear spuriously
//!   would turn `LOCK XADD` into a wrong answer rather than into a retry. The
//!   two objects compose without knowing about each other all the same: a
//!   locked write still leaves through `SpaceView::write_span`, so it breaks a
//!   sibling's reservation on the way past.
//!
//!   On the 386 and later the decoder rejects `LOCK` unless the resolved
//!   operation supports locking and its destination is memory. An invalid
//!   prefix raises `#UD` before a bus transaction. The 8086 and 8088 accept
//!   the prefix without checking the operation.
//!
//! [`AddressSpace::bus_lock`]: rsemu_core::space::AddressSpace::bus_lock
//! - **The accessed bit** is set when a selector is loaded by `MOV Sreg` or by
//!   a far transfer to a code segment, but not by the segment loads a gate,
//!   an `IRET` or a task switch performs. Hardware sets it in all of them.
//! - **No 286-format task state segment.** Switching to one raises `#TS`
//!   rather than silently truncating the state it cannot hold.
//! - **No A20 gate.** Masking address line 20 happens between the processor
//!   and memory on a PC, so it belongs to the chipset, not here.
//! - Cycle *counts* are documented timing, not measured timing: the bus
//!   interface unit's prefetching is not overlapped with execution, so a count
//!   taken over a long run is an upper bound.
//!
//! # Accuracy is measured
//!
//! `SingleStepTests/8088` is a hardware-generated corpus: ten thousand vectors
//! per opcode, captured from a real AMD D8088 with an Arduino interposer,
//! complete with the bus trace. The private `conformance` module runs it
//! **twice** — once as an 8088, which is what it was captured from, and once
//! as an 80386, where every disagreement is traced to a documented difference
//! between the parts. `ROADMAP.md` §0 asks for accuracy to be measured rather
//! than asserted, and on this architecture there is no other honest way to
//! claim anything.
//!
//! # Assembling one
//!
//! ```
//! use std::sync::Arc;
//! use rsemu_core::space::{AddressSpace, RamStore, Region};
//! use rsemu_cpu_x86::{Config, X86};
//!
//! // A megabyte of RAM, and `mov ax, 0x1234` at the reset vector.
//! let ram = Arc::new(RamStore::new(0x10_0000));
//! for (i, b) in [0xb8u8, 0x34, 0x12].into_iter().enumerate() {
//!     ram.write_u8(0xffff0 + i as u64, b).unwrap();
//! }
//!
//! let mem = AddressSpace::new("mem", 20);
//! mem.topology().map(Region::ram("ram", ram), 0).unwrap();
//!
//! let cpu = X86::new(Config::default());   // an 8088
//! cpu.attach_space(Arc::new(mem));
//! cpu.step();                       // the reset sequence
//! assert_eq!(cpu.regs().cs, 0xffff);
//! cpu.step();                       // mov ax, 0x1234
//! assert_eq!(cpu.regs().rax & 0xffff, 0x1234);
//! ```
//!
//! A 386 or a 486 resets differently, and the difference is the one that
//! decides whether firmware runs: the `CS` *selector* is `f000` but its cached
//! *base* is `ffff0000`, so the first instruction is fetched from physical
//! `fffffff0`, sixteen bytes below the top of the address space. See
//! [`prot::Sys::reset`].
//!
//! # Modules
//!
//! | Module | Holds |
//! | --- | --- |
//! | [`isa`] | the one declarative instruction table — three opcode maps and the group tables — and the stream decoder both the interpreter and the disassembler use |
//! | [`disasm`] | the disassembler generated from those tables |
//! | [`prot`] | descriptors, selectors, the system register file, and the protected-mode control transfers |
//! | [`paging`] | the page-table walk and the translation-lookaside buffer |
//! | `exec` (private) | the interpreter, its flag rules, and the undefined-flag notes |
//!
//! # Sources
//!
//! Hardware documentation only (`ROADMAP.md` §1): Intel's *iAPX 86/88, 186/188
//! User's Manual* and *8086 Family User's Manual* for the 16-bit parts (
//! bitsavers has the originals), the **80386 Programmer's Reference Manual**
//! for protection, paging, the exception model and the 32-bit instruction
//! forms, the *Intel SDM* volume 3 for the same material restated, and
//! sandpile.org's encoding tables for what the manuals leave out. Undefined
//! behaviour was measured against `SingleStepTests/8088` (MIT), which is
//! hardware output rather than anyone's emulator, and the 32-bit encodings
//! were cross-checked against GNU `as` and `objdump`.
//!
//! For **long mode**: the *Intel SDM* volume 2 for `REX`, the changed operand
//! sizes and the reclaimed encodings, and volume 3 chapters 4 (paging), 6
//! (the 64-bit interrupt descriptor table) and 9.8.5 (the activation
//! sequence); and the *AMD64 Architecture Programmer's Manual* volumes 2 and
//! 3, which are clearer on the parts AMD designed — the submodes, `SYSCALL`,
//! and which descriptor fields stop being read. Every non-obvious behaviour
//! carries its volume and section where it is implemented.
//!
//! **No copyleft emulator was consulted** — `docs/cpu/x86.md` names the three
//! that people reach for when x86 gets hard and records that all three are
//! forbidden.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

/// Package version of this crate, for recording the build alongside a snapshot.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

mod avx;
mod bmi;
pub mod disasm;
mod exec;
pub mod gdb;
#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
pub mod trace;

#[cfg(feature = "cpu-x86-lift")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-x86-lift")))]
pub mod differential;
#[cfg(feature = "cpu-x86-lift")]
#[cfg_attr(docsrs, doc(cfg(feature = "cpu-x86-lift")))]
pub mod lift;

// The translated execution engine needs the frontend *and* the translation
// runtime, so it is the intersection rather than either one.
#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
mod engine;

#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
#[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-x86-lift", feature = "jit"))))]
pub use engine::Stats as JitStats;

mod fpexec;
pub mod fpu;
mod hostexit;
pub mod isa;
mod mmx;
pub mod paging;
pub mod prot;
mod simd;
pub mod tsc;
mod xsave;

#[cfg(test)]
mod tests;

// The bare machine the tests run on: the core's tests and the PC family's
// (`docs/split/design.md` §4). Not API.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod testkit;

// A real firmware image, read from wherever an environment variable points and
// never vendored — the same rule the conformance corpus follows
// (`ROADMAP.md` §1, §12).
#[cfg(all(test, feature = "std"))]
mod firmware;

// The conformance runner reads a downloaded corpus off the filesystem, so it
// exists only where there is one (`ROADMAP.md` §12).
#[cfg(all(test, feature = "std"))]
mod conformance;

use ::core::fmt;
use ::core::ops::Range;
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use rsemu_core::device::{
    DebugTranslation, Device, DeviceClass, Initiator, PropertySpec, RealizeCtx, ResetKind, SinkPin,
};
use rsemu_core::error::{Error, Result};
use rsemu_core::exec::observe::{AccessKinds, AccessWatch};
use rsemu_core::exec::{Exit, ExitMask, ExitReason, ExitingCore, Run};
use rsemu_core::props::{Props, ValueKind, check_enum};
use rsemu_core::registry::Registry;
use rsemu_core::sched::{Budget, Consumed, TickCursor};
use rsemu_core::space::{AddressSpace, MemAttrs, RequesterId};
use rsemu_core::state::{ChunkReader, ChunkWriter, Sink, Source};
use rsemu_core::sync::{self, AtomicBool, AtomicU32, LockRank, Ordering};
use rsemu_core::value::Width;
use rsemu_core::wire::{
    FanIn, IntAck, IntAckCycle, IntAckHandlers, IntAckResponse, Level, LocalController, Notice,
    Resolve, WireId, WireSink,
};

use exec::observe::Observing;
use exec::{Exec, Position, State};
use hostexit::HostExits;

pub use hostexit::{FaultDetail, VectorSet};
#[cfg(target_has_atomic = "64")]
pub use tsc::ClockTsc;
pub use tsc::TscSource;

/// The flags register.
///
/// Bits 1, 12, 13, 14 and 15 have no storage on an 8086: they read as one.
/// Bits 3 and 5 read as zero. That is not a convention this core invented —
/// it is what the corpus's captured flag words show on every vector, and
/// [`Regs::normalise_flags`] is where it is enforced.
pub mod flags {
    /// Carry.
    pub const CF: u32 = 0x0001;
    /// Parity of the low eight bits of the result.
    pub const PF: u32 = 0x0004;
    /// Auxiliary (BCD) carry out of bit 3.
    pub const AF: u32 = 0x0010;
    /// Zero.
    pub const ZF: u32 = 0x0040;
    /// Sign — a copy of the result's most significant bit.
    pub const SF: u32 = 0x0080;
    /// Trap: take a type-1 interrupt after every instruction.
    pub const TF: u32 = 0x0100;
    /// Interrupt enable, for the maskable `INTR` input only.
    pub const IF: u32 = 0x0200;
    /// Direction: string operations count down when set.
    pub const DF: u32 = 0x0400;
    /// Signed overflow.
    pub const OF: u32 = 0x0800;
    /// I/O privilege level, bits 12-13 (80286 and later).
    ///
    /// The highest privilege level at which `IN`, `OUT`, `CLI` and `STI` are
    /// allowed without consulting the task's I/O permission bitmap.
    pub const IOPL: u32 = 0x3000;
    /// How far to shift [`IOPL`] down to get the level itself.
    pub const IOPL_SHIFT: u32 = 12;
    /// Nested task, bit 14: `IRET` switches tasks back rather than returning.
    pub const NT: u32 = 0x4000;
    /// Resume, bit 16 (80386): suppress debug faults for one instruction.
    pub const RF: u32 = 0x0001_0000;
    /// Virtual 8086 mode, bit 17 (80386).
    pub const VM: u32 = 0x0002_0000;
    /// Alignment check, bit 18 (80486).
    pub const AC: u32 = 0x0004_0000;
    /// Identification, bit 21 (late 80486 and later).
    ///
    /// The one flag that means nothing by itself: it controls nothing, it is
    /// set and cleared by nothing the processor does, and its whole purpose is
    /// that software can *write* it. "The ability of a program to set or clear
    /// this flag is one way to determine whether a processor supports the
    /// `CPUID` instruction" — *Intel SDM* Vol 1 §3.4.3.3, and Vol 2A's `CPUID`
    /// entry says the same from the other side.
    ///
    /// So a core with `CPUID` and no storage here answers the standard probe —
    /// `PUSHFD`, flip bit 21, `POPFD`, `PUSHFD`, compare — with *no processor
    /// identification*, and the guest concludes it is on a pre-`CPUID` part.
    /// Which is what a Linux application-processor trampoline concluded on
    /// `q35-linux-smp`: a Start-Up leaves a processor in sixteen-bit real mode
    /// (Vol 3A §8.4.3), the code waiting for it there opens with that probe,
    /// it read the flag back unchanged, and it halted rather than entering
    /// long mode. The bootstrap processor's own path never asks, which is why
    /// a one-processor board looked healthy for months.
    ///
    /// Bits 19 and 20 — `VIF` and `VIP` — are deliberately *not* here. They
    /// are storage only where `CR4.VME` or `CR4.PVI` gives the processor
    /// virtual interrupts to keep, which this core does not model at all
    /// (§3.4.3.3 again); a guest that finds them writable would be told a
    /// mechanism exists behind them.
    pub const ID: u32 = 0x0020_0000;

    /// Every bit that has storage on an 8086.
    pub const DEFINED: u32 = CF | PF | AF | ZF | SF | TF | IF | DF | OF;

    /// The bits that always read as one on an 8086.
    ///
    /// Bits 12-15 gained meanings on the 80286 and 80386, which is why this
    /// is the *8086's* constant and not the architecture's.
    pub const RESERVED_SET: u32 = 0xf002;

    /// Every bit that has storage on an 80286 or 80386.
    pub const DEFINED_386: u32 = DEFINED | IOPL | NT | RF | VM;

    /// Every bit that has storage on an 80486.
    pub const DEFINED_486: u32 = DEFINED_386 | AC;

    /// Bit 1 reads as one on every part in the family.
    pub const ALWAYS_SET: u32 = 0x0002;

    /// The bits `POPF` and `IRET` may never write.
    ///
    /// `VM` and `RF` are settable only by a task switch or by `IRET` from a
    /// stack frame that has them; letting `POPF` set `VM` would be a
    /// privilege escalation, which is exactly why the 386 forbids it.
    pub const POPF_FORBIDDEN: u32 = VM | RF;

    /// The status bits `SAHF` and `LAHF` move between `AH` and the flags.
    pub const LOW_BYTE: u32 = CF | PF | AF | ZF | SF;
}

/// Which part this is.
///
/// A construction property rather than a second module, because the x86
/// generations are close to a superset chain: one interpreter covers all four,
/// and the differences that are *not* supersets — sixteen reclaimed opcodes,
/// the flags register growing bits, `PUSH SP` changing what it pushes, the
/// shift count gaining a mask — are selected here (`ROADMAP.md` §6.1.1, and
/// the same argument the 6502 core makes for its three parts).
///
/// Deliberately **not** `Ord`: `ROADMAP.md` §6.1.1's whole point is that
/// `if variant >= X` is the bug, and a type that cannot be compared cannot
/// grow one. Ask [`Features`] instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Variant {
    /// 16-bit external bus, six-byte prefetch queue, real mode only.
    I8086,
    /// 8-bit external bus, four-byte prefetch queue. The IBM PC's processor,
    /// and the one `SingleStepTests/8088` was captured from.
    I8088,
    /// The 80386: 32-bit registers and addressing, protected mode with
    /// descriptors and privilege levels, two-level paging, and the two-byte
    /// opcode map.
    I80386,
    /// The 80486: everything the 386 has, plus `CPUID`, `BSWAP`, `XADD`,
    /// `CMPXCHG`, `INVLPG`, the cache-control instructions, and `CR0.WP`.
    ///
    /// This is the variant firmware wants: SeaBIOS executes `CPUID`, which a
    /// 386 answers with an invalid-opcode exception.
    I80486,
    /// A generic x86-64 part: everything the 486 has, plus `CR4`, the
    /// model-specific registers, physical address extension, four-level
    /// paging, and long mode with its `REX` prefix and sixteen 64-bit
    /// registers.
    ///
    /// Deliberately not named after a chip. What distinguishes one x86-64 from
    /// another is a set of *independently selectable* extensions — [`Features`]
    /// — and a name here would imply a fixed bundle of them. This is the
    /// baseline: the architecture AMD introduced, with the pieces every part
    /// implementing it has to have. [`Features::X86_64_V2`] — the `level =
    /// "v2"` property — is the same part with the next level's extensions, and
    /// [`Features::X86_64_V3`] (`level = "v3"`) the level after that.
    X86_64,
}

/// The extensions an instance has, selected independently of the part.
///
/// `ROADMAP.md` §6.1.1: a lattice, not a ladder. x86 gets this wrong more
/// often than most architectures because the marketing names *look* linear —
/// but `PAE` arrived on a Pentium Pro without long mode, `CMOV` on a Pentium
/// Pro but not on the contemporary Cyrix parts, `SYSCALL` on an AMD K6 with no
/// 64-bit anything, and `NX` on parts that shipped both with and without it
/// inside the same model number. So a decode site asks whether the *feature*
/// is present, never whether the variant is at least some other variant, and
/// there is no `PartialOrd` on [`Variant`] for it to reach for.
///
/// Total and un-`cfg`'d, as `riscv::Extensions` is: every field exists in
/// every build, so `Features` is one type with one shape.
///
/// `#[non_exhaustive]`: start from a part's set and change fields, so the
/// next extension (as `mmx` was) is not a breaking change to every caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Features {
    /// The 80486 additions: `CPUID`, `BSWAP`, `XADD`, `CMPXCHG`, `INVLPG`, the
    /// cache-control instructions, and `CR0.WP`.
    pub extras_486: bool,
    /// `CR4` exists. Everything below it in this struct needs a bit in it, so
    /// a part with an extension and no `CR4` is not expressible — which is
    /// correct, because no such part exists.
    pub cr4: bool,
    /// The model-specific registers, `RDMSR` and `WRMSR`.
    pub msr: bool,
    /// The memory-type range registers, and `CPUID` leaf 1's `MTRR` bit.
    ///
    /// Separate from [`msr`](Features::msr) because a part can have
    /// model-specific registers without these — the earliest ones did — but
    /// **every long-mode part has them**, which is why the `x86-64` preset
    /// carries it. A guest told otherwise loses its large mappings: Linux
    /// reports `MTRRs disabled (not available)` and then refuses every 2 MiB
    /// page. See [`prot::mtrr`] for what a write to one does here.
    pub mtrr: bool,
    /// Physical address extension: `CR4.PAE`, 64-bit page-table entries, and
    /// the three-level walk.
    pub pae: bool,
    /// Long mode: `EFER.LME`/`LMA`, four-level paging, the `REX` prefix, the
    /// sixteen 64-bit registers, and 64-bit and compatibility submodes.
    ///
    /// Implies [`pae`](Features::pae) at *construction* — a long-mode part
    /// without physical address extension cannot exist, because the four-level
    /// walk is the PAE walk with a level added — and [`Features::validate`] says
    /// so rather than silently turning it on.
    pub long: bool,
    /// The no-execute page bit: `EFER.NXE` and bit 63 of a page-table entry.
    pub nx: bool,
    /// `SYSCALL` and `SYSRET`, with `STAR`, `LSTAR`, `CSTAR` and `SFMASK`.
    pub syscall: bool,
    /// The conditional moves, `CMOVcc` and their `FCMOV` counterparts. Only
    /// the integer half is implemented here; the floating-point half belongs
    /// to whoever lands x87.
    pub cmov: bool,
    /// The page-size extension: `CR4.PSE` and 4 MiB pages in a legacy
    /// two-level walk.
    pub pse: bool,
    /// Global pages: `CR4.PGE` and bit 8 of a page-table entry.
    pub pge: bool,
    /// An on-die x87 floating-point unit: the eight-register stack, the
    /// `D8`-`DF` escapes, and `CPUID` leaf 1's `FPU` bit.
    ///
    /// A *part* property rather than an architectural level, which is the
    /// whole reason it is here: an 80386 needed a separate 80387 and shipped
    /// far more often without one, a 486SX had the unit fused off, and a 486DX
    /// has it. All three are the same instruction set otherwise.
    pub fpu: bool,
    /// `CMPXCHG8B`, and `CPUID`'s `CX8` bit. A Pentium addition — the 486
    /// does not have it, and Linux checks for it by name.
    pub cx8: bool,
    /// `FXSAVE`/`FXRSTOR` and the `CR4.OSFXSR` bit that means something.
    ///
    /// Separable from [`sse`](Features::sse) in exactly one direction: a part
    /// can have `FXSR` without `SSE` — the Pentium II did — but not the other
    /// way, because `CR4.OSFXSR` is how an operating system says it has
    /// somewhere to save the SSE state. [`Features::validate`] enforces it.
    pub fxsr: bool,
    /// SSE: the sixteen `XMM` registers, `MXCSR`, and the single-precision
    /// scalar and packed instructions.
    pub sse: bool,
    /// SSE2: the double-precision half, the packed-integer logic, and the
    /// conversions between them. Requires [`sse`](Features::sse).
    pub sse2: bool,
    /// MMX: the eight 64-bit `MM` registers and the packed-integer
    /// instructions on them, and `CPUID` leaf 1's `MMX` bit.
    ///
    /// The registers are not new storage — they are the significands of the
    /// eight x87 registers (*Intel SDM* volume 1 §9.5) — so it requires
    /// [`fpu`](Features::fpu). [`sse`](Features::sse) requires it in turn:
    /// SSE added integer instructions on `MM` registers, and no part shipped
    /// SSE without MMX. A Pentium MMX, a Pentium II and everything later has
    /// it; a Pentium Pro and everything earlier does not.
    pub mmx: bool,
    /// SSE3: the horizontal and alternating arithmetic (`HADDPS`, `HSUBPD`,
    /// `ADDSUBPS` and their siblings), the duplicating loads (`MOVDDUP`,
    /// `MOVSLDUP`, `MOVSHDUP`), `LDDQU`, and `FISTTP`, the truncating x87
    /// integer store. `CPUID.01H:ECX[0]`. Requires [`sse2`](Features::sse2).
    ///
    /// `MONITOR` and `MWAIT` are SSE3's too and are **not** here: they raise
    /// `#UD`, and the separate bit that announces them, `CPUID.01H:ECX[3]`,
    /// stays clear — a guest asks that bit rather than the SSE3 one before
    /// using them (*Intel SDM* volume 2, `MONITOR`).
    pub sse3: bool,
    /// The XSAVE feature set: `XCR0`, `CR4.OSXSAVE`, `XGETBV`/`XSETBV`, and
    /// `XSAVE`, `XSAVEOPT`, `XSAVEC` and `XRSTOR` over the state components
    /// `XCR0` enables (*Intel SDM* volume 1 chapter 13).
    ///
    /// Requires [`sse`](Features::sse) — the area's first 512 bytes *are*
    /// `FXSAVE`'s image, x87 and SSE state together — and
    /// [`cr4`](Features::cr4), where `OSXSAVE` lives. Off in
    /// [`X86_64`](Features::X86_64) because the AMD64 baseline predates it by
    /// years; it is the prerequisite AVX is built on.
    pub xsave: bool,
    /// Supplemental SSE3: `PSHUFB`, `PALIGNR`, the horizontal integer adds
    /// and subtracts, `PMADDUBSW`, `PMULHRSW`, `PSIGN*` and `PABS*`, each on
    /// `MM` and on `XMM` registers. `CPUID.01H:ECX[9]`. Requires
    /// [`sse3`](Features::sse3).
    pub ssse3: bool,
    /// SSE4.1: the blends, `PTEST`, the widening moves, the rounds, the
    /// dot products, `MPSADBW`, `PHMINPOSUW`, the byte/doubleword
    /// extractions and insertions and the rest of the packed-integer gaps
    /// SSE2 left. `CPUID.01H:ECX[19]`. Requires [`ssse3`](Features::ssse3).
    pub sse41: bool,
    /// SSE4.2: the four string compares (`PCMPESTRI`, `PCMPESTRM`,
    /// `PCMPISTRI`, `PCMPISTRM`), `PCMPGTQ`, and `CRC32` — a
    /// general-purpose instruction that answers to this bit alone.
    /// `CPUID.01H:ECX[20]`. Requires [`sse41`](Features::sse41).
    pub sse42: bool,
    /// `POPCNT`, and `CPUID.01H:ECX[23]`. Its own bit rather than part of
    /// SSE4.2, though the two arrived together; requires
    /// [`sse2`](Features::sse2), because no part had it without.
    pub popcnt: bool,
    /// `CMPXCHG16B` — `CMPXCHG8B` with `REX.W` — and `CPUID.01H:ECX[13]`.
    /// Requires [`cx8`](Features::cx8) and [`long`](Features::long): the
    /// instruction exists only in 64-bit mode. The first long-mode parts did
    /// not have it, which is why the baseline preset does not either.
    pub cx16: bool,
    /// `LAHF` and `SAHF` in 64-bit mode, and `CPUID.80000001H:ECX[0]`.
    /// They work in every other mode on every part; in 64-bit mode they are
    /// `#UD` without this, as on the first long-mode parts. Requires
    /// [`long`](Features::long). Linux calls it `lahf_lm`.
    pub lahf_lm: bool,
    /// `LZCNT` (`F3 0F BD`), and `CPUID.80000001H:ECX[5]` — AMD's `ABM`
    /// bit, which Intel calls `LZCNT`. Without it the encoding is not `#UD`
    /// but `BSR`: the `F3` is ignored (*Intel SDM* volume 2, `LZCNT`).
    /// Requires [`long`](Features::long), because the only place to announce
    /// it is an extended leaf this core answers only for a long-mode part,
    /// and every part that had it had long mode.
    pub lzcnt: bool,
    /// `MOVBE` (`0F 38 F0`/`F1`, memory forms only), and
    /// `CPUID.01H:ECX[22]`. Requires [`extras_486`](Features::extras_486):
    /// it is `BSWAP` fused with a load or a store, and its bit is reported
    /// by `CPUID`. Not [`long`](Features::long) — the first parts with it
    /// were 32-bit Atoms.
    pub movbe: bool,
    /// AVX: the VEX encoding, the `YMM` registers, and `CPUID.01H:ECX[28]`.
    ///
    /// Every floating-point SSE–SSE4.1 instruction at 128 and 256 bits with a
    /// non-destructive third operand, the integer SSE2–SSE4.2 instructions at
    /// 128 bits (the 256-bit integer forms are AVX2's), and AVX's own:
    /// `VBROADCAST*`, `VINSERTF128`, `VEXTRACTF128`, `VPERM2F128`,
    /// `VPERMILPS`/`PD`, `VMASKMOVPS`/`PD`, `VTESTPS`/`PD`, the is4
    /// `VBLENDV*`, `VZEROUPPER` and `VZEROALL`. Their state is XSAVE
    /// component 2, and an operating system enables them by setting
    /// `XCR0[2:1]` with `XSETBV` (*Intel SDM* volume 1 §14.3).
    ///
    /// Requires [`xsave`](Features::xsave) — there is no other way to turn
    /// it on — and [`sse42`](Features::sse42): every VEX.128 form of an SSE4.2
    /// instruction is an AVX instruction, so a part with AVX and without
    /// SSE4.2 would have the VEX form of an instruction it lacks. No such part
    /// shipped, and the System V ABI's x86-64-v3 level assumes the chain.
    pub avx: bool,
    /// BMI1 — `ANDN`, `BEXTR`, `BLSI`, `BLSMSK`, `BLSR` and `TZCNT` — and
    /// `CPUID.(EAX=07H,ECX=0):EBX[3]`.
    ///
    /// General-register instructions, VEX-encoded but for `TZCNT`, so the
    /// gate is this bit, `VEX.L = 0`, and VEX's own rule that the prefix is
    /// `#UD` in real-address and virtual-8086 mode — not `CR4.OSXSAVE`,
    /// `XCR0` or `CR0.TS` (*Intel SDM* volume 2 §2.5.1, the type 13
    /// exception class). Without it `F3 0F BC` is `BSF`, not `#UD`.
    ///
    /// Requires [`extras_486`](Features::extras_486), for `CPUID` to say so,
    /// and nothing else: it does not need [`avx`](Features::avx) — parts
    /// with AVX fused off still have BMI — nor [`long`](Features::long),
    /// since every form but the `VEX.W1` ones exists in 32-bit mode.
    pub bmi1: bool,
    /// BMI2 — `BZHI`, `MULX`, `PDEP`, `PEXT`, `RORX`, `SARX`, `SHLX` and
    /// `SHRX` — and `CPUID.(EAX=07H,ECX=0):EBX[8]`. Gated as
    /// [`bmi1`](Features::bmi1) is, and independent of it: no instruction of
    /// one uses the other, and they are separate bits.
    pub bmi2: bool,
    /// AVX2: the `VEX.256` forms of the integer SSE2–SSE4.1 instructions,
    /// and AVX2's own — the integer broadcasts and 128-bit moves, the
    /// cross-lane permutes `VPERMD`/`VPERMPS`/`VPERMQ`/`VPERMPD`,
    /// `VPBLENDD`, the shifts by a vector of counts, `VPMASKMOVD`/`Q` and
    /// the gathers. `CPUID.(EAX=07H,ECX=0):EBX[5]`. Requires
    /// [`avx`](Features::avx).
    pub avx2: bool,
    /// FMA: the fused multiply-adds, `VFMADD*`, `VFMSUB*`, `VFNMADD*`,
    /// `VFNMSUB*`, `VFMADDSUB*` and `VFMSUBADD*` in their three operand
    /// orders, rounded once. `CPUID.01H:ECX[12]`. Requires
    /// [`avx`](Features::avx): every one is VEX-encoded.
    pub fma: bool,
    /// F16C: `VCVTPH2PS` and `VCVTPS2PH`, the conversions between half and
    /// single precision. `CPUID.01H:ECX[29]`. Requires
    /// [`avx`](Features::avx).
    pub f16c: bool,
    /// `CLFLUSH` (`NP 0F AE /7`), and `CPUID.01H:EDX[19]` with the flush
    /// line size, eight quadwords, in `CPUID.01H:EBX[15:8]`.
    ///
    /// A cache this core does not have is a cache with nothing to flush, so
    /// the instruction is the ordering point and the **fault check** it is
    /// architecturally — the operand's segment and page are checked as for a
    /// byte load — and writes nothing (*Intel SDM* volume 2, `CLFLUSH`).
    /// Every x86-64 part has it (it arrived with SSE2), so the
    /// [`X86_64`](Features::X86_64) preset carries it. Requires
    /// [`extras_486`](Features::extras_486), for `CPUID` to say so.
    pub clflush: bool,
    /// `CLFLUSHOPT` (`66 0F AE /7`), and `CPUID.(EAX=07H,ECX=0):EBX[23]`.
    /// The same no-operation with the same fault check as
    /// [`clflush`](Features::clflush); its weaker ordering is not observable
    /// on a core with no cache. Requires [`clflush`](Features::clflush).
    pub clflushopt: bool,
    /// `CLWB` (`66 0F AE /6`), and `CPUID.(EAX=07H,ECX=0):EBX[24]`. Likewise,
    /// and likewise requires [`clflush`](Features::clflush).
    ///
    /// Without it the encoding is `#UD` — **not** `XSAVEOPT`, which shares
    /// its extension and differs only by the `66` (`isa::GROUP15_66`).
    pub clwb: bool,
    /// The FSGSBASE instructions — `RDFSBASE`, `RDGSBASE`, `WRFSBASE` and
    /// `WRGSBASE` (`F3 0F AE /0`-`/3`) — and `CPUID.(EAX=07H,ECX=0):EBX[0]`.
    ///
    /// 64-bit mode only, and `#UD` there too until the operating system sets
    /// `CR4.FSGSBASE`, which is writable only on a part with this (*Intel
    /// SDM* volume 2, `RDFSBASE/RDGSBASE`; volume 3 §2.5). Requires
    /// [`long`](Features::long).
    pub fsgsbase: bool,
    /// `RDTSCP` (`0F 01 F9`) and the `IA32_TSC_AUX` register it reads, and
    /// `CPUID.80000001H:EDX[27]`. Requires [`long`](Features::long) — the
    /// bit is in an extended leaf this core answers only for a long-mode
    /// part — and [`msr`](Features::msr), where the counter and
    /// `IA32_TSC_AUX` live.
    pub rdtscp: bool,
    /// `RDRAND` (`0F C7 /6`, register form), and `CPUID.01H:ECX[30]`.
    ///
    /// The numbers come from a **deterministic** generator: a seeded
    /// SplitMix64 (`core::rand`) whose position is part of the snapshot, so
    /// that two runs of one machine draw the same values and a restored one
    /// carries on where it was (CLAUDE.md, "Determinism"). Its seed is the
    /// `seed` property mixed with the instance path, or
    /// [`X86::set_random_seed`] for a host that builds its own core. Every
    /// draw succeeds (`CF = 1`). Requires
    /// [`extras_486`](Features::extras_486).
    pub rdrand: bool,
    /// `RDSEED` (`0F C7 /7`, register form), and
    /// `CPUID.(EAX=07H,ECX=0):EBX[18]`. The same generator as
    /// [`rdrand`](Features::rdrand), for the same reason: nothing an emulator
    /// built to do the same thing twice hands out is entropy, whichever
    /// instruction asked. Requires [`extras_486`](Features::extras_486).
    pub rdseed: bool,
    /// `RDPID` (`F3 0F C7 /7`, register form), and
    /// `CPUID.(EAX=07H,ECX=0):ECX[22]`: `IA32_TSC_AUX` into a general
    /// register, thirty-two bits wide outside 64-bit mode and sixty-four in
    /// it, whatever `66` or `REX.W` say (*Intel SDM* volume 2, `RDPID`).
    ///
    /// The processor-identity half of [`rdtscp`](Features::rdtscp) without
    /// the counter, and unlike it not gated by `CR4.TSD` — which is what
    /// lets an operating system's user-space `getcpu` read the number its
    /// kernel left in `IA32_TSC_AUX` with one unprivileged instruction.
    /// Requires `rdtscp`: the register it reads is that feature's, and no
    /// part has shipped one without the other.
    pub rdpid: bool,
}

impl Features {
    /// Nothing beyond the base architecture — an 8086, an 8088 or a 386.
    pub const NONE: Features = Features {
        extras_486: false,
        cr4: false,
        msr: false,
        mtrr: false,
        pae: false,
        long: false,
        nx: false,
        syscall: false,
        cmov: false,
        pse: false,
        pge: false,
        fpu: false,
        cx8: false,
        fxsr: false,
        sse: false,
        sse2: false,
        mmx: false,
        sse3: false,
        xsave: false,
        ssse3: false,
        sse41: false,
        sse42: false,
        popcnt: false,
        cx16: false,
        lahf_lm: false,
        lzcnt: false,
        movbe: false,
        avx: false,
        bmi1: false,
        bmi2: false,
        avx2: false,
        fma: false,
        f16c: false,
        clflush: false,
        clflushopt: false,
        clwb: false,
        fsgsbase: false,
        rdtscp: false,
        rdrand: false,
        rdseed: false,
        rdpid: false,
    };

    /// What an 80486DX has: the 486 additions and an on-die x87 unit.
    ///
    /// `CMPXCHG8B` is deliberately absent — it arrived with the Pentium, and a
    /// guest that probes `CPUID`'s `CX8` bit on a part claiming family 4 and
    /// finds it set has been told something no 486 was ever true of.
    pub const I80486: Features = Features {
        extras_486: true,
        fpu: true,
        ..Features::NONE
    };

    /// An 80486SX: the same part with the floating-point unit fused off.
    ///
    /// Here because it is the cleanest demonstration of what §6.1.1 is for —
    /// one bit of difference inside one model number, expressible without a
    /// second [`Variant`].
    pub const I80486SX: Features = Features {
        fpu: false,
        ..Features::I80486
    };

    /// What the baseline x86-64 part has.
    ///
    /// Every one of these is architecturally required of a processor that
    /// enters long mode (*AMD64 Architecture Programmer's Manual* volume 2
    /// §1.2, and the *Intel SDM* volume 3 §9.8.5 sequence, which cannot be
    /// executed without `CR4.PAE` and the `EFER` MSR).
    pub const X86_64: Features = Features {
        extras_486: true,
        cr4: true,
        msr: true,
        mtrr: true,
        pae: true,
        long: true,
        nx: true,
        syscall: true,
        cmov: true,
        pse: true,
        pge: true,
        fpu: true,
        cx8: true,
        fxsr: true,
        sse: true,
        sse2: true,
        mmx: true,
        sse3: false,
        xsave: false,
        ssse3: false,
        sse41: false,
        sse42: false,
        popcnt: false,
        cx16: false,
        lahf_lm: false,
        lzcnt: false,
        movbe: false,
        avx: false,
        bmi1: false,
        bmi2: false,
        avx2: false,
        fma: false,
        f16c: false,
        // `CLFLUSH` came with SSE2, which every x86-64 part has.
        clflush: true,
        clflushopt: false,
        clwb: false,
        fsgsbase: false,
        rdtscp: false,
        rdrand: false,
        rdseed: false,
        rdpid: false,
    };

    /// The x86-64-v2 micro-architecture level: the baseline plus
    /// `CMPXCHG16B`, `LAHF`/`SAHF` in 64-bit mode, `POPCNT`, SSE3, SSSE3,
    /// SSE4.1 and SSE4.2.
    ///
    /// The level is the *System V AMD64 ABI*'s (§3.1.1, "Processor
    /// Architecture", micro-architecture levels), which is the list
    /// distributions build against — a `-march=x86-64-v2` binary assumes every
    /// one of these and checks none of them. Not the [`Variant::X86_64`]
    /// default, so a machine that names that part keeps the baseline; a
    /// machine description selects this with `level = "v2"`.
    pub const X86_64_V2: Features = Features {
        sse3: true,
        ssse3: true,
        sse41: true,
        sse42: true,
        popcnt: true,
        cx16: true,
        lahf_lm: true,
        ..Features::X86_64
    };

    /// x86-64-v3: [`X86_64_V2`](Features::X86_64_V2) plus AVX, AVX2, BMI1,
    /// BMI2, F16C, FMA, `LZCNT`, `MOVBE` and the XSAVE feature set that AVX
    /// is enabled through (`OSXSAVE` in the ABI's list is the operating
    /// system's half: `CR4.OSXSAVE`, which the guest sets).
    ///
    /// The same *System V AMD64 ABI* table as v2 — a Haswell-class part, and
    /// what a `-march=x86-64-v3` binary assumes. A machine description
    /// selects it with `level = "v3"`.
    ///
    /// Beyond the ABI's list it also has what that part has and the level
    /// does not name: `RDTSCP`, `RDRAND` and the FSGSBASE instructions, each
    /// on every Haswell and every later v3 part from either vendor. `RDSEED`,
    /// `CLFLUSHOPT` and `CLWB` arrived later (Broadwell, then the Skylake
    /// generation), so a v3 part may lack them and they stay off; a machine
    /// description turns them on by name.
    pub const X86_64_V3: Features = Features {
        rdtscp: true,
        rdrand: true,
        fsgsbase: true,
        xsave: true,
        avx: true,
        avx2: true,
        bmi1: true,
        bmi2: true,
        f16c: true,
        fma: true,
        lzcnt: true,
        movbe: true,
        ..Features::X86_64_V2
    };

    /// Whether this combination describes a part that could exist.
    ///
    /// # Errors
    ///
    /// If an extension is selected whose prerequisite is not.
    pub fn validate(self) -> Result<()> {
        let missing = |need: &str, want: &str| {
            Err(Error::Property(alloc::format!(
                "an x86 with `{want}` must also have `{need}`"
            )))
        };
        if self.long && !self.pae {
            return missing("pae", "long");
        }
        if self.pae && !self.cr4 {
            return missing("cr4", "pae");
        }
        if (self.pse || self.pge) && !self.cr4 {
            return missing("cr4", "pse or pge");
        }
        if self.nx && !self.long {
            // `EFER.NXE` lives in the same MSR long mode is armed from, and no
            // part shipped one without the other.
            return missing("long", "nx");
        }
        if (self.msr || self.cr4) && !self.extras_486 {
            return missing("extras_486", "cr4 or msr");
        }
        if self.mtrr && !self.msr {
            // The ranges *are* model-specific registers; a part with them and
            // no `RDMSR` would have nowhere to read them from.
            return missing("msr", "mtrr");
        }
        if self.long && !self.mtrr {
            // Not an implementation limit either: `CPUID` leaf 1 has reported
            // the `MTRR` bit on every part since the Pentium Pro, and a
            // 64-bit operating system that finds it clear concludes its
            // firmware left the memory map undescribed.
            return missing("mtrr", "long");
        }
        if self.sse2 && !self.sse {
            return missing("sse", "sse2");
        }
        if self.sse3 && !self.sse2 {
            return missing("sse2", "sse3");
        }
        if self.ssse3 && !self.sse3 {
            return missing("sse3", "ssse3");
        }
        if self.sse41 && !self.ssse3 {
            return missing("ssse3", "sse41");
        }
        if self.sse42 && !self.sse41 {
            return missing("sse41", "sse42");
        }
        if self.popcnt && !self.sse2 {
            return missing("sse2", "popcnt");
        }
        if self.cx16 && !self.cx8 {
            return missing("cx8", "cx16");
        }
        if self.cx16 && !self.long {
            return missing("long", "cx16");
        }
        if self.lahf_lm && !self.long {
            return missing("long", "lahf_lm");
        }
        if self.lzcnt && !self.long {
            return missing("long", "lzcnt");
        }
        if self.movbe && !self.extras_486 {
            return missing("extras_486", "movbe");
        }
        if self.avx && !self.xsave {
            // `XCR0[2]` is how an operating system turns AVX on, and
            // `XSETBV` is the only way to write it.
            return missing("xsave", "avx");
        }
        if self.avx && !self.sse42 {
            // See `Features::avx`: the VEX.128 forms of SSE4.2 are AVX's.
            return missing("sse42", "avx");
        }
        if (self.bmi1 || self.bmi2) && !self.extras_486 {
            // Their bits are in `CPUID` leaf 7; see `Features::bmi1` for why
            // that is the whole of it.
            return missing("extras_486", "bmi1 or bmi2");
        }
        if (self.clflush || self.rdrand || self.rdseed) && !self.extras_486 {
            // Each is announced by `CPUID`, and a part without it could not
            // say so.
            return missing("extras_486", "clflush, rdrand or rdseed");
        }
        if (self.clflushopt || self.clwb) && !self.clflush {
            return missing("clflush", "clflushopt or clwb");
        }
        if self.fsgsbase && !self.long {
            // The instructions exist only in 64-bit mode.
            return missing("long", "fsgsbase");
        }
        if self.rdpid && !self.rdtscp {
            // `IA32_TSC_AUX` is `RDTSCP`'s register; see `Features::rdpid`.
            return missing("rdtscp", "rdpid");
        }
        if self.rdtscp && !(self.long && self.msr) {
            // `CPUID.80000001H` is answered only for a long-mode part, and
            // the counter and `IA32_TSC_AUX` are model-specific registers.
            return missing("long and msr", "rdtscp");
        }
        for (on, name) in [(self.avx2, "avx2"), (self.fma, "fma"), (self.f16c, "f16c")] {
            if on && !self.avx {
                // Each is VEX-encoded and works on `YMM` state AVX enables.
                return missing("avx", name);
            }
        }
        if self.sse && !self.fxsr {
            // `CR4.OSFXSR` is how an operating system says it has somewhere to
            // save the `XMM` registers; an `SSE` with no `FXSR` would be a
            // processor whose state no scheduler could preserve.
            return missing("fxsr", "sse");
        }
        if self.sse && !self.fpu {
            // The two share `CR0.EM` and `CR0.TS`, and `FXSAVE`'s image has
            // the x87 registers in it whether or not anything uses them.
            return missing("fpu", "sse");
        }
        if self.mmx && !self.fpu {
            // The `MM` registers *are* the x87 registers' significands; a
            // part with no x87 unit has nowhere to keep them.
            return missing("fpu", "mmx");
        }
        if self.sse && !self.mmx {
            // SSE's integer additions (`PAVGB`, `PSHUFW`, `MOVNTQ` and the
            // rest) operate on `MM` registers, and every part with SSE has
            // MMX.
            return missing("mmx", "sse");
        }
        if self.fxsr && !self.cr4 {
            return missing("cr4", "fxsr");
        }
        if self.xsave && !self.sse {
            // The XSAVE area's legacy region is `FXSAVE`'s image, and `XCR0`
            // bit 1 — which every operating system that turns on `OSXSAVE`
            // sets — names the `XMM` registers. (`cr4` follows through `sse`,
            // and `sse` brings `fxsr`.)
            return missing("sse", "xsave");
        }
        if self.long && !self.sse2 {
            // Not an implementation limit: every x86-64 part has SSE2, the
            // 64-bit ABI passes floating-point arguments in `XMM` registers,
            // and Linux refuses to boot without it. A long-mode part with it
            // switched off is not a processor anyone shipped.
            return missing("sse2", "long");
        }
        Ok(())
    }
}

impl Variant {
    /// How many bytes the prefetch queue holds.
    ///
    /// The 386 and 486 have deeper pipelines than a queue depth describes;
    /// sixteen bytes is the 386's prefetch queue and the number that bounds a
    /// legal instruction, which is what this is used for.
    #[must_use]
    pub const fn queue_bytes(self) -> u8 {
        match self {
            Variant::I8086 => 6,
            Variant::I8088 => 4,
            Variant::I80386 | Variant::I80486 | Variant::X86_64 => 16,
        }
    }

    /// How many bytes one bus cycle can transfer.
    #[must_use]
    pub const fn bus_bytes(self) -> u8 {
        match self {
            Variant::I8086 => 2,
            Variant::I8088 => 1,
            Variant::I80386 | Variant::I80486 => 4,
            // A 64-bit part moves eight bytes a cycle.
            Variant::X86_64 => 8,
        }
    }

    /// How many clocks one bus cycle costs with no wait states.
    ///
    /// Four T-states on an 8086, two on a 386 or 486.
    #[must_use]
    pub const fn bus_clocks(self) -> u32 {
        match self {
            Variant::I8086 | Variant::I8088 => 4,
            Variant::I80386 | Variant::I80486 | Variant::X86_64 => 2,
        }
    }

    /// Which opcode map this part decodes with.
    #[must_use]
    pub const fn map(self) -> isa::Gen {
        match self {
            Variant::I8086 | Variant::I8088 => isa::Gen::I8086,
            Variant::I80386 | Variant::I80486 | Variant::X86_64 => isa::Gen::I386,
        }
    }

    /// Whether this part has 32-bit registers, protected mode and paging.
    #[must_use]
    pub const fn is_32bit(self) -> bool {
        matches!(self, Variant::I80386 | Variant::I80486 | Variant::X86_64)
    }

    /// Whether `DAA` and `DAS` move their high-digit threshold with `AF` —
    /// `AL > 0x9f` with it set, `AL > 0x99` without — as the 8086 and 8088
    /// do, rather than testing `AL > 0x99` alone as the *Intel SDM*'s
    /// algorithm does.
    ///
    /// The first is measured: every one of `SingleStepTests/8088`'s `DAA`
    /// and `DAS` vectors turns on it. The second is the documented IA-32
    /// rule and what an x86-64 part does in a 32-bit process, measured over
    /// all 2048 inputs. The 386 and 486 get it too: there is no hardware
    /// corpus for either, and the documented rule is the one published for
    /// every part since — so the 386 run of the 8088 corpus lists `27` and
    /// `2F` among its documented differences.
    #[must_use]
    pub const fn bcd_threshold_follows_af(self) -> bool {
        matches!(self, Variant::I8086 | Variant::I8088)
    }

    /// How this part's translation-lookaside buffers are arranged.
    ///
    /// Here and not in [`Features`] on purpose: §6.1.1's lattice is what
    /// *software* can ask for by name, and a TLB geometry is not in any
    /// `CPUID` leaf this core implements — it is a microarchitectural fact
    /// about the part, like [`Variant::map`] and the clock table. See
    /// [`paging::Buffers`] for the manuals the two arrangements come from; the
    /// short version is that the split arrived with the **Pentium**, so a 386
    /// and a 486 have one buffer and everything this core calls `x86-64` has
    /// two.
    #[must_use]
    pub const fn buffers(self) -> paging::Buffers {
        match self {
            // The 16-bit parts cannot page at all, so this answer is never
            // consulted for them; saying `Unified` is the honest default
            // rather than a claim about an 8086's non-existent buffer.
            Variant::I8086 | Variant::I8088 | Variant::I80386 | Variant::I80486 => {
                paging::Buffers::Unified
            }
            Variant::X86_64 => paging::Buffers::Split,
        }
    }

    /// The extensions this part has when nothing overrides them.
    ///
    /// A *preset*, in `ROADMAP.md` §6.1.1's sense: the public surface is a
    /// name and the name expands to a point in the lattice. Nothing downstream
    /// branches on the variant to decide whether an instruction exists — it
    /// asks the [`Features`] the instance was built with, which a machine
    /// description may narrow.
    #[must_use]
    pub const fn features(self) -> Features {
        match self {
            Variant::I8086 | Variant::I8088 | Variant::I80386 => Features::NONE,
            Variant::I80486 => Features::I80486,
            Variant::X86_64 => Features::X86_64,
        }
    }

    /// The bits the flags register has storage for on the *generation*.
    ///
    /// [`Config::flag_mask`] is what a running core asks: one bit — `ID` —
    /// belongs to an extension rather than to a generation, and this does not
    /// know which extensions the instance was built with.
    #[must_use]
    pub const fn flag_mask(self) -> u32 {
        match self {
            Variant::I8086 | Variant::I8088 => flags::DEFINED,
            Variant::I80386 => flags::DEFINED_386,
            Variant::I80486 | Variant::X86_64 => flags::DEFINED_486,
        }
    }

    /// The bits the flags register always reads as one.
    #[must_use]
    pub const fn flag_fixed(self) -> u32 {
        match self {
            Variant::I8086 | Variant::I8088 => flags::RESERVED_SET,
            Variant::I80386 | Variant::I80486 | Variant::X86_64 => flags::ALWAYS_SET,
        }
    }

    /// The value `EDX` holds after a reset: the processor's signature.
    ///
    /// The 386 and 486 both leave the family, model and stepping there, which
    /// is how software identified the part before `CPUID` existed. The 8086
    /// specifies nothing.
    #[must_use]
    pub const fn reset_signature(self) -> u32 {
        match self {
            Variant::I8086 | Variant::I8088 => 0,
            // Family 3, model 0, stepping 8 — a late D-step 386DX.
            Variant::I80386 => 0x0000_0308,
            // Family 4, model 8 — a 486DX with CPUID.
            Variant::I80486 => 0x0000_0480,
            // Family 6, model 15, stepping 1 — what software that predates
            // `CPUID` reads out of `EDX`, and what leaf 1 reports below.
            Variant::X86_64 => 0x0000_06f1,
        }
    }

    /// The part's name, as a machine description writes it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Variant::I8086 => "8086",
            Variant::I8088 => "8088",
            Variant::I80386 => "80386",
            Variant::I80486 => "80486",
            Variant::X86_64 => "x86-64",
        }
    }

    /// Every name a machine description may write.
    pub const NAMES: &'static [&'static str] = &["8086", "8088", "80386", "80486", "x86-64"];

    /// Look one up by the name a machine description writes.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Variant> {
        match name {
            "8086" => Some(Variant::I8086),
            "8088" => Some(Variant::I8088),
            "80386" | "386" | "i386" => Some(Variant::I80386),
            "80486" | "486" | "i486" => Some(Variant::I80486),
            "x86-64" | "x86_64" | "amd64" | "x64" => Some(Variant::X86_64),
            _ => None,
        }
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How this particular part is configured.
///
/// `#[non_exhaustive]`, like [`Features`]: start from a part
/// ([`Config::X86_64`], [`Config::I80486`], …) and adjust it with the
/// `with_*` builders, so a new field is not a breaking change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// Which member of the family this is.
    pub variant: Variant,
    /// Which extensions this instance has.
    ///
    /// Defaults to [`Variant::features`] and may be narrowed from there: a
    /// part that has `CPUID` but no `CMOV` is a real configuration, and it is
    /// the one a guest probes for.
    pub features: Features,
    /// This core's identity in `MemAttrs::requester`, for an IOMMU or a
    /// per-master filter.
    pub requester: RequesterId,
    /// The rate the time-stamp counter advances at, in Hz — which is the
    /// rate of the clock domain this core is on, because `RDTSC` reads that
    /// domain's tick count one for one (`exec::State::tsc`). Zero, the
    /// default, is "nobody said": `CPUID` then reports no frequency at all.
    ///
    /// # Why a frequency and no divisor
    ///
    /// The AArch64 core's generic timer has `cntfrq` *and* `cntdiv`, because
    /// its counter is a separate oscillator the core's ticks are divided down
    /// to. The x86 counter is not: since the invariant TSC it is the
    /// crystal's count, and in this core the crystal *is* the clock domain —
    /// one tick, one count, with `WRMSR IA32_TIME_STAMP_COUNTER` and an engine
    /// hand-over moving it exactly (`State::set_tsc`). So the only number the
    /// board owes is the one it already declared for the domain, and the
    /// relationship is the exact integer one: a ratio of one. A divisor would
    /// make a write to the counter round, which nothing on the guest side
    /// expects.
    ///
    /// Non-zero, it is reported in `CPUID` leaf `15h` as a crystal and a
    /// ratio whose product is exactly this number, and in leaf `16h` in whole
    /// MHz (*Intel SDM* volume 1, `CPUID.15H` and `CPUID.16H`; volume 3B
    /// §22.7.3's equation). [`X86::from_props`] refuses a rate those two leaves
    /// cannot carry — see [`Config::tsc_ratio`]; one set through
    /// [`with_tsc_hz`](Config::with_tsc_hz) that leaf `15h` cannot express
    /// leaves that leaf reporting no ratio.
    pub tsc_hz: u64,
}

impl Config {
    /// An 8088: 8-bit bus, four-byte queue.
    pub const I8088: Config = Config {
        variant: Variant::I8088,
        features: Features::NONE,
        requester: RequesterId::ANONYMOUS,
        tsc_hz: 0,
    };

    /// An 8086: 16-bit bus, six-byte queue.
    pub const I8086: Config = Config {
        variant: Variant::I8086,
        ..Config::I8088
    };

    /// An 80386.
    pub const I80386: Config = Config {
        variant: Variant::I80386,
        ..Config::I8088
    };

    /// An 80486 — the variant a PC firmware image expects.
    pub const I80486: Config = Config {
        variant: Variant::I80486,
        features: Features::I80486,
        ..Config::I8088
    };

    /// A baseline x86-64 part, with long mode available but not entered:
    /// a processor still resets into real mode however wide it is.
    pub const X86_64: Config = Config {
        variant: Variant::X86_64,
        features: Features::X86_64,
        ..Config::I8088
    };

    /// Same configuration, with a different requester id.
    #[must_use]
    pub const fn with_requester(mut self, id: RequesterId) -> Self {
        self.requester = id;
        self
    }

    /// Same configuration, as a different part **with that part's features**.
    ///
    /// The features come along because a variant name is a preset, not a bus
    /// width: asking for an x86-64 and getting one that cannot enter long mode
    /// would be the silent downgrade §6.1.1 forbids. Narrow them afterwards
    /// with [`with_features`](Config::with_features) if that is what is meant.
    #[must_use]
    pub const fn with_variant(mut self, variant: Variant) -> Self {
        self.variant = variant;
        self.features = variant.features();
        self
    }

    /// Same configuration, with the extension set replaced.
    #[must_use]
    pub const fn with_features(mut self, features: Features) -> Self {
        self.features = features;
        self
    }

    /// Same configuration, with the time-stamp counter declared to run at
    /// `hz` — the core's clock-domain rate. Zero reports none. See
    /// [`Config::tsc_hz`].
    #[must_use]
    pub const fn with_tsc_hz(mut self, hz: u64) -> Self {
        self.tsc_hz = hz;
        self
    }

    /// The highest rate [`Config::tsc_hz`] may name: the largest whose whole
    /// MHz fit `CPUID` leaf `16h`'s sixteen-bit base-frequency field.
    pub const MAX_TSC_HZ: u64 = 65_536_000_000 - 1;

    /// `CPUID` leaf `15h`'s `(EBX, ECX)` for [`Config::tsc_hz`]: a numerator
    /// and a crystal frequency in Hz whose product is the rate exactly, with
    /// a denominator (`EAX`) of one.
    ///
    /// The crystal is the rate itself wherever that fits the thirty-two-bit
    /// `ECX` — a ratio of one — and otherwise the rate divided by the
    /// smallest whole number that both makes it fit and divides it, so that
    /// `ECX × EBX ÷ EAX` (*Intel SDM* volume 3B §22.7.3) gives the rate back
    /// with nothing lost. `None` when no frequency is declared, when it is
    /// above [`Config::MAX_TSC_HZ`], or when no such divisor exists below
    /// 4096 — a rate that is prime and above four gigahertz, say, which no
    /// pair of thirty-two-bit integers multiplies to.
    #[must_use]
    pub const fn tsc_ratio(self) -> Option<(u32, u32)> {
        let hz = self.tsc_hz;
        if hz == 0 || hz > Config::MAX_TSC_HZ {
            return None;
        }
        let mut k = hz.div_ceil(u32::MAX as u64);
        while k < 4096 {
            if hz.is_multiple_of(k) {
                return Some((k as u32, (hz / k) as u32));
            }
            k += 1;
        }
        None
    }

    /// The bits the flags register has storage for on **this instance**.
    ///
    /// [`Variant::flag_mask`] plus the one bit that is not a property of the
    /// generation: `ID` has storage exactly where `CPUID` exists, because the
    /// flag's only function is to detect that instruction (*Intel SDM* Vol 1
    /// §3.4.3.3). A machine file that writes `cpuid = false` to model an early
    /// 80486 therefore loses both together, which is the pair real silicon
    /// shipped — and the alternative, a flag that toggles in front of an
    /// instruction that raises `#UD`, is a part that never existed.
    #[must_use]
    pub const fn flag_mask(self) -> u32 {
        let id = if self.features.extras_486 {
            flags::ID
        } else {
            0
        };
        self.variant.flag_mask() | id
    }
}

impl Default for Config {
    /// An 8088, because that is the part the conformance corpus was captured
    /// from and therefore the one whose behaviour here is checked against
    /// silicon. A machine that wants protected mode asks for it by name.
    fn default() -> Self {
        Config::I8088
    }
}

/// The physical address a `segment:offset` pair names.
///
/// The 8086 has no address translation: the segment is shifted left four bits
/// and added to the offset in a 20-bit adder. The mask is the whole point —
/// `0xffff:0x0010` is `0x100000`, which wraps to `0x00000`, and DOS software
/// used that wrap deliberately. The IBM AT's A20 gate exists because the
/// 80286 stopped wrapping and broke those programs.
#[inline]
#[must_use]
pub const fn linear(segment: u16, offset: u16) -> u64 {
    // Computed in the guest's own twenty-bit width and *then* widened: the
    // wrap at 1 MiB is the whole point of the function, and summing in
    // sixty-four bits and masking afterwards would agree only by accident.
    ((((segment as u32) << 4).wrapping_add(offset as u32)) & 0xf_ffff) as u64
}

/// The architectural register file.
///
/// Public and `Copy` because a debugger, a tracer and a test all want to read
/// it out and put it back — this is the surface a future gdbstub serialises
/// (`ROADMAP.md` §9's debug story), and [`Reg`] enumerates it by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Regs {
    /// Accumulator. `EAX` is its low half, `AX` the low quarter, and `AL`/`AH`
    /// its low two bytes.
    pub rax: u64,
    /// Count — the implicit operand of `LOOP`, the string repeats, and the
    /// variable shifts.
    pub rcx: u64,
    /// Data — the implicit high half of a multiply or divide, and the I/O port
    /// register.
    pub rdx: u64,
    /// Base.
    pub rbx: u64,
    /// Stack pointer, in `SS`.
    pub rsp: u64,
    /// Base pointer; addressing modes that use it default to `SS`.
    pub rbp: u64,
    /// Source index, for the string instructions.
    pub rsi: u64,
    /// Destination index, for the string instructions.
    pub rdi: u64,
    /// The eight registers long mode added, `R8` through `R15`.
    ///
    /// An array rather than eight named fields because nothing names one of
    /// them implicitly: they exist only as ModRM numbers 8-15, reachable only
    /// behind a `REX` prefix, so indexing is the only access there is.
    pub r: [u64; 8],
    /// Instruction pointer, an offset within `CS`.
    pub rip: u64,
    /// The flags register. See [`flags`].
    ///
    /// Thirty-two bits even on a 64-bit part: `RFLAGS` bits 63-32 are reserved
    /// and read as zero (*Intel SDM* volume 1 §3.4.3), so a `u32` is the whole
    /// register rather than a truncation of one. `PUSHFQ` zero-extends.
    pub eflags: u32,
    /// Extra segment — always the destination of a string instruction.
    pub es: u16,
    /// Code segment.
    pub cs: u16,
    /// Stack segment.
    pub ss: u16,
    /// Data segment.
    pub ds: u16,
    /// The 80386's first extra segment. No instruction uses it implicitly.
    pub fs: u16,
    /// The 80386's second extra segment.
    pub gs: u16,
}

/// The 16-bit register order used by the ModRM `reg` and `rm` fields.
const WORD_ORDER: [Reg; 8] = [
    Reg::Ax,
    Reg::Cx,
    Reg::Dx,
    Reg::Bx,
    Reg::Sp,
    Reg::Bp,
    Reg::Si,
    Reg::Di,
];

/// The 32-bit register order used by the same fields.
const DWORD_ORDER: [Reg; 8] = [
    Reg::Eax,
    Reg::Ecx,
    Reg::Edx,
    Reg::Ebx,
    Reg::Esp,
    Reg::Ebp,
    Reg::Esi,
    Reg::Edi,
];

impl Regs {
    /// The state a power-on reset leaves an 8086 in.
    ///
    /// `CS:IP` is `ffff:0000`, sixteen bytes below the top of memory, which is
    /// why every PC has a far jump there. Every other segment register is
    /// zero, and the flags hold only their hard-wired bits.
    ///
    /// A 386 resets differently — `f000:fff0` with a `CS` *base* of
    /// `ffff0000`, which is not expressible in this struct alone — so
    /// [`Variant`]-aware reset lives in the interpreter, where the hidden
    /// descriptor caches it has to set are also in scope.
    #[must_use]
    pub const fn new() -> Regs {
        Regs {
            rax: 0,
            rcx: 0,
            rdx: 0,
            rbx: 0,
            rsp: 0,
            rbp: 0,
            rsi: 0,
            rdi: 0,
            r: [0; 8],
            rip: 0,
            eflags: flags::RESERVED_SET,
            es: 0,
            cs: 0xffff,
            ss: 0,
            ds: 0,
            fs: 0,
            gs: 0,
        }
    }

    /// Force the flags word's hard-wired bits into shape for a given part.
    ///
    /// Applied on every write to the flags register, not only on
    /// `POPF`/`IRET`: the bits have no storage, so a value that has been
    /// through this is the only value the register can ever hold. The part
    /// matters because bits 12-15 have storage on a 386 and none on an 8086 —
    /// and the whole [`Config`] rather than the [`Variant`] because bit 21
    /// answers to an extension instead ([`Config::flag_mask`]).
    #[inline]
    #[must_use]
    pub const fn normalise_flags(cfg: Config, value: u32) -> u32 {
        (value & cfg.flag_mask()) | cfg.variant.flag_fixed()
    }

    /// Whether a flag is set.
    #[inline]
    #[must_use]
    pub const fn flag(&self, mask: u32) -> bool {
        self.eflags & mask != 0
    }

    /// The current I/O privilege level, 0 to 3.
    #[inline]
    #[must_use]
    pub const fn iopl(&self) -> u8 {
        ((self.eflags & flags::IOPL) >> flags::IOPL_SHIFT) as u8
    }

    /// Read one of the sixteen 64-bit registers by ModRM number.
    ///
    /// Numbers 8-15 are `R8`-`R15`, which only a `REX` prefix can name; a
    /// decoder that never sets one never produces them.
    #[inline]
    #[must_use]
    pub const fn qword(&self, index: u8) -> u64 {
        match index & 15 {
            0 => self.rax,
            1 => self.rcx,
            2 => self.rdx,
            3 => self.rbx,
            4 => self.rsp,
            5 => self.rbp,
            6 => self.rsi,
            7 => self.rdi,
            n => self.r[(n - 8) as usize],
        }
    }

    /// Write one of the sixteen 64-bit registers by ModRM number.
    #[inline]
    pub const fn set_qword(&mut self, index: u8, value: u64) {
        match index & 15 {
            0 => self.rax = value,
            1 => self.rcx = value,
            2 => self.rdx = value,
            3 => self.rbx = value,
            4 => self.rsp = value,
            5 => self.rbp = value,
            6 => self.rsi = value,
            7 => self.rdi = value,
            n => self.r[(n - 8) as usize] = value,
        }
    }

    /// Read one of the sixteen 32-bit registers by ModRM number.
    #[inline]
    #[must_use]
    pub const fn dword(&self, index: u8) -> u32 {
        self.qword(index) as u32
    }

    /// Write one of the sixteen 32-bit registers by ModRM number.
    ///
    /// The upper half is **zeroed**, not preserved: a 32-bit result in 64-bit
    /// mode is zero-extended into the whole register (*Intel SDM* volume 1
    /// §3.4.1.1), which is the rule that makes `mov eax, eax` a truncation. On
    /// a part with no upper half there is nothing to zero, so this is one rule
    /// rather than two.
    #[inline]
    pub const fn set_dword(&mut self, index: u8, value: u32) {
        self.set_qword(index, value as u64);
    }

    /// Read one of the sixteen 16-bit registers by ModRM number.
    #[inline]
    #[must_use]
    pub const fn word(&self, index: u8) -> u16 {
        self.qword(index) as u16
    }

    /// Write one of the sixteen 16-bit registers by ModRM number.
    ///
    /// The high bits are **preserved**, which is the 386's rule and not an
    /// implementation convenience: `mov ax, 0` leaves the top of `EAX` alone,
    /// and code that switches between operand sizes depends on it. Note the
    /// asymmetry with [`set_dword`](Regs::set_dword) — it is the architecture's,
    /// not ours.
    #[inline]
    pub const fn set_word(&mut self, index: u8, value: u16) {
        let merged = (self.qword(index) & !0xffff) | value as u64;
        self.set_qword(index, merged);
    }

    /// Read one of the eight legacy 8-bit registers by ModRM number.
    ///
    /// Numbers 0-3 are the low halves of `AX`-`BX` and 4-7 the high halves, in
    /// the same register order — which is why `AH` is 4 and not 1. This is the
    /// encoding with **no** `REX` prefix; see [`byte_rex`](Regs::byte_rex) for
    /// the other one.
    #[inline]
    #[must_use]
    pub const fn byte(&self, index: u8) -> u8 {
        let word = self.word(index & 3);
        if index & 4 == 0 {
            word as u8
        } else {
            (word >> 8) as u8
        }
    }

    /// Write one of the eight legacy 8-bit registers by ModRM number.
    #[inline]
    pub const fn set_byte(&mut self, index: u8, value: u8) {
        let word = self.word(index & 3);
        let merged = if index & 4 == 0 {
            (word & 0xff00) | value as u16
        } else {
            (word & 0x00ff) | ((value as u16) << 8)
        };
        self.set_word(index & 3, merged);
    }

    /// Read the low byte of one of the sixteen registers.
    ///
    /// The presence of a `REX` prefix — *any* `REX` prefix, including `40`,
    /// which sets no bit at all — replaces `AH`, `CH`, `DH` and `BH` with
    /// `SPL`, `BPL`, `SIL` and `DIL` (*Intel SDM* volume 2 §2.2.1.2). That is
    /// why this is a second accessor rather than a wider index into the first:
    /// register number 4 means two different things depending on a prefix that
    /// carries no operand of its own.
    #[inline]
    #[must_use]
    pub const fn byte_rex(&self, index: u8) -> u8 {
        self.qword(index) as u8
    }

    /// Write the low byte of one of the sixteen registers.
    #[inline]
    pub const fn set_byte_rex(&mut self, index: u8, value: u8) {
        let merged = (self.qword(index) & !0xff) | value as u64;
        self.set_qword(index, merged);
    }

    /// Read a general register at a width of 1, 2, 4 or 8 bytes.
    ///
    /// `rex` says whether the instruction carried a `REX` prefix, which only
    /// changes what a byte-sized register number 4-7 names.
    #[inline]
    #[must_use]
    pub const fn read(&self, index: u8, size: u8, rex: bool) -> u64 {
        match size {
            1 if rex => self.byte_rex(index) as u64,
            1 => self.byte(index) as u64,
            2 => self.word(index) as u64,
            4 => self.dword(index) as u64,
            _ => self.qword(index),
        }
    }

    /// Write a general register at a width of 1, 2, 4 or 8 bytes.
    #[inline]
    pub const fn write(&mut self, index: u8, size: u8, rex: bool, value: u64) {
        match size {
            1 if rex => self.set_byte_rex(index, value as u8),
            1 => self.set_byte(index, value as u8),
            2 => self.set_word(index, value as u16),
            4 => self.set_dword(index, value as u32),
            _ => self.set_qword(index, value),
        }
    }

    /// Read a segment register by number: `ES`, `CS`, `SS`, `DS`, `FS`, `GS`.
    ///
    /// Numbers 6 and 7 have no register; they read as zero rather than
    /// aliasing, because a 386 rejects them and an 8086 never produces them
    /// (its decoder masks the field to two bits before it gets here).
    #[inline]
    #[must_use]
    pub const fn segment(&self, index: u8) -> u16 {
        match index {
            0 => self.es,
            1 => self.cs,
            2 => self.ss,
            3 => self.ds,
            4 => self.fs,
            5 => self.gs,
            _ => 0,
        }
    }

    /// Write a segment register by number.
    #[inline]
    pub const fn set_segment(&mut self, index: u8, value: u16) {
        match index {
            0 => self.es = value,
            1 => self.cs = value,
            2 => self.ss = value,
            3 => self.ds = value,
            4 => self.fs = value,
            5 => self.gs = value,
            _ => {}
        }
    }
}

impl Default for Regs {
    fn default() -> Self {
        Regs::new()
    }
}

impl fmt::Display for Regs {
    /// The two-line form a trace log wants.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RAX:{:016x} RBX:{:016x} RCX:{:016x} RDX:{:016x} RSP:{:016x} RBP:{:016x} \
             RSI:{:016x} RDI:{:016x} ES:{:04x} CS:{:04x} SS:{:04x} DS:{:04x} FS:{:04x} \
             GS:{:04x} RIP:{:016x} F:{:08x}",
            self.rax,
            self.rbx,
            self.rcx,
            self.rdx,
            self.rsp,
            self.rbp,
            self.rsi,
            self.rdi,
            self.es,
            self.cs,
            self.ss,
            self.ds,
            self.fs,
            self.gs,
            self.rip,
            self.eflags
        )
    }
}

/// One named register, for a debugger that works by name or index.
///
/// Both widths are here on purpose. The 32-bit names are the architectural
/// registers and are what [`Reg::ALL`] — and therefore the snapshot and the
/// gdb register map — walks; the 16-bit names are *views* into their low
/// halves, so a monitor, a test vector or a corpus that speaks 8086 can name
/// `ax` and get the sixteen bits it means without knowing about the other
/// sixteen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reg {
    /// Accumulator, 32 bits.
    Eax,
    /// Count, 32 bits.
    Ecx,
    /// Data, 32 bits.
    Edx,
    /// Base, 32 bits.
    Ebx,
    /// Stack pointer, 32 bits.
    Esp,
    /// Base pointer, 32 bits.
    Ebp,
    /// Source index, 32 bits.
    Esi,
    /// Destination index, 32 bits.
    Edi,
    /// Instruction pointer, 32 bits.
    Eip,
    /// Flags, 32 bits.
    Eflags,
    /// Extra segment.
    Es,
    /// Code segment.
    Cs,
    /// Stack segment.
    Ss,
    /// Data segment.
    Ds,
    /// First 386 extra segment.
    Fs,
    /// Second 386 extra segment.
    Gs,
    /// The low half of the accumulator.
    Ax,
    /// The low half of the count register.
    Cx,
    /// The low half of the data register.
    Dx,
    /// The low half of the base register.
    Bx,
    /// The low half of the stack pointer.
    Sp,
    /// The low half of the base pointer.
    Bp,
    /// The low half of the source index.
    Si,
    /// The low half of the destination index.
    Di,
    /// The low half of the instruction pointer.
    Ip,
    /// The low half of the flags register.
    Flags,
    /// Accumulator, 64 bits.
    Rax,
    /// Count, 64 bits.
    Rcx,
    /// Data, 64 bits.
    Rdx,
    /// Base, 64 bits.
    Rbx,
    /// Stack pointer, 64 bits.
    Rsp,
    /// Base pointer, 64 bits.
    Rbp,
    /// Source index, 64 bits.
    Rsi,
    /// Destination index, 64 bits.
    Rdi,
    /// The first of the eight registers long mode added.
    R8,
    /// `R9`.
    R9,
    /// `R10`.
    R10,
    /// `R11`.
    R11,
    /// `R12`.
    R12,
    /// `R13`.
    R13,
    /// `R14`.
    R14,
    /// `R15`.
    R15,
    /// Instruction pointer, 64 bits.
    Rip,
}

impl Reg {
    /// The architectural registers, in the order a debugger should list them
    /// and the order the snapshot writes them.
    ///
    /// This is gdb's i386 core ordering — the eight general registers, `EIP`,
    /// `EFLAGS`, then the six selectors — which is why the first sixty-four
    /// bytes of a saved core are directly usable as a `g` packet.
    pub const ALL: &'static [Reg] = &[
        Reg::Eax,
        Reg::Ecx,
        Reg::Edx,
        Reg::Ebx,
        Reg::Esp,
        Reg::Ebp,
        Reg::Esi,
        Reg::Edi,
        Reg::Eip,
        Reg::Eflags,
        Reg::Cs,
        Reg::Ss,
        Reg::Ds,
        Reg::Es,
        Reg::Fs,
        Reg::Gs,
    ];

    /// The 16-bit views, which [`Reg::ALL`] deliberately omits: they alias
    /// registers already in it, and a snapshot that wrote both would have two
    /// copies of the same state.
    pub const NARROW: &'static [Reg] = &[
        Reg::Ax,
        Reg::Cx,
        Reg::Dx,
        Reg::Bx,
        Reg::Sp,
        Reg::Bp,
        Reg::Si,
        Reg::Di,
        Reg::Ip,
        Reg::Flags,
    ];

    /// The sixteen 64-bit general registers and `RIP`, in ModRM number order.
    ///
    /// Deliberately *not* in [`Reg::ALL`]: the first eight alias registers
    /// already there, and the snapshot writes this block separately so that
    /// [`Reg::ALL`]'s prefix stays the gdb i386 core block it has always been.
    pub const WIDE: &'static [Reg] = &[
        Reg::Rax,
        Reg::Rcx,
        Reg::Rdx,
        Reg::Rbx,
        Reg::Rsp,
        Reg::Rbp,
        Reg::Rsi,
        Reg::Rdi,
        Reg::R8,
        Reg::R9,
        Reg::R10,
        Reg::R11,
        Reg::R12,
        Reg::R13,
        Reg::R14,
        Reg::R15,
        Reg::Rip,
    ];

    /// The register's name, lower case, as gdb and the monitor spell it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Reg::Eax => "eax",
            Reg::Ecx => "ecx",
            Reg::Edx => "edx",
            Reg::Ebx => "ebx",
            Reg::Esp => "esp",
            Reg::Ebp => "ebp",
            Reg::Esi => "esi",
            Reg::Edi => "edi",
            Reg::Eip => "eip",
            Reg::Eflags => "eflags",
            Reg::Es => "es",
            Reg::Cs => "cs",
            Reg::Ss => "ss",
            Reg::Ds => "ds",
            Reg::Fs => "fs",
            Reg::Gs => "gs",
            Reg::Ax => "ax",
            Reg::Cx => "cx",
            Reg::Dx => "dx",
            Reg::Bx => "bx",
            Reg::Sp => "sp",
            Reg::Bp => "bp",
            Reg::Si => "si",
            Reg::Di => "di",
            Reg::Ip => "ip",
            Reg::Flags => "flags",
            Reg::Rax => "rax",
            Reg::Rcx => "rcx",
            Reg::Rdx => "rdx",
            Reg::Rbx => "rbx",
            Reg::Rsp => "rsp",
            Reg::Rbp => "rbp",
            Reg::Rsi => "rsi",
            Reg::Rdi => "rdi",
            Reg::R8 => "r8",
            Reg::R9 => "r9",
            Reg::R10 => "r10",
            Reg::R11 => "r11",
            Reg::R12 => "r12",
            Reg::R13 => "r13",
            Reg::R14 => "r14",
            Reg::R15 => "r15",
            Reg::Rip => "rip",
        }
    }

    /// How wide the register is.
    #[must_use]
    pub const fn width(self) -> Width {
        match self {
            Reg::Eax
            | Reg::Ecx
            | Reg::Edx
            | Reg::Ebx
            | Reg::Esp
            | Reg::Ebp
            | Reg::Esi
            | Reg::Edi
            | Reg::Eip
            | Reg::Eflags => Width::U32,
            Reg::Rax
            | Reg::Rcx
            | Reg::Rdx
            | Reg::Rbx
            | Reg::Rsp
            | Reg::Rbp
            | Reg::Rsi
            | Reg::Rdi
            | Reg::R8
            | Reg::R9
            | Reg::R10
            | Reg::R11
            | Reg::R12
            | Reg::R13
            | Reg::R14
            | Reg::R15
            | Reg::Rip => Width::U64,
            _ => Width::U16,
        }
    }

    /// Read this register out of a register file.
    ///
    /// A 16-bit view returns its low half zero-extended, so a caller that
    /// asked for `ax` never sees the other sixteen bits by accident.
    #[must_use]
    pub const fn get(self, regs: &Regs) -> u64 {
        match self {
            Reg::Eax => regs.rax as u32 as u64,
            Reg::Ecx => regs.rcx as u32 as u64,
            Reg::Edx => regs.rdx as u32 as u64,
            Reg::Ebx => regs.rbx as u32 as u64,
            Reg::Esp => regs.rsp as u32 as u64,
            Reg::Ebp => regs.rbp as u32 as u64,
            Reg::Esi => regs.rsi as u32 as u64,
            Reg::Edi => regs.rdi as u32 as u64,
            Reg::Eip => regs.rip as u32 as u64,
            Reg::Eflags => regs.eflags as u64,
            Reg::Es => regs.es as u64,
            Reg::Cs => regs.cs as u64,
            Reg::Ss => regs.ss as u64,
            Reg::Ds => regs.ds as u64,
            Reg::Fs => regs.fs as u64,
            Reg::Gs => regs.gs as u64,
            Reg::Ax => regs.rax & 0xffff,
            Reg::Cx => regs.rcx & 0xffff,
            Reg::Dx => regs.rdx & 0xffff,
            Reg::Bx => regs.rbx & 0xffff,
            Reg::Sp => regs.rsp & 0xffff,
            Reg::Bp => regs.rbp & 0xffff,
            Reg::Si => regs.rsi & 0xffff,
            Reg::Di => regs.rdi & 0xffff,
            Reg::Ip => regs.rip & 0xffff,
            Reg::Flags => (regs.eflags & 0xffff) as u64,
            Reg::Rax => regs.rax,
            Reg::Rcx => regs.rcx,
            Reg::Rdx => regs.rdx,
            Reg::Rbx => regs.rbx,
            Reg::Rsp => regs.rsp,
            Reg::Rbp => regs.rbp,
            Reg::Rsi => regs.rsi,
            Reg::Rdi => regs.rdi,
            Reg::R8 => regs.r[0],
            Reg::R9 => regs.r[1],
            Reg::R10 => regs.r[2],
            Reg::R11 => regs.r[3],
            Reg::R12 => regs.r[4],
            Reg::R13 => regs.r[5],
            Reg::R14 => regs.r[6],
            Reg::R15 => regs.r[7],
            Reg::Rip => regs.rip,
        }
    }

    /// Write this register into a register file.
    ///
    /// A 16-bit view leaves the high half alone, exactly as a 16-bit
    /// instruction does. Nothing here normalises the flags: the hard-wired
    /// bits depend on the [`Variant`], which a bare register file does not
    /// know, so [`X86::set_reg`] does it where the part is in scope.
    pub const fn set(self, regs: &mut Regs, value: u64) {
        match self {
            // The 32-bit names write a 32-bit register, and a 32-bit write
            // zero-extends — the same rule [`Regs::set_dword`] states, applied
            // here so a debugger's `set eax` behaves as an instruction's would.
            Reg::Eax => regs.rax = value as u32 as u64,
            Reg::Ecx => regs.rcx = value as u32 as u64,
            Reg::Edx => regs.rdx = value as u32 as u64,
            Reg::Ebx => regs.rbx = value as u32 as u64,
            Reg::Esp => regs.rsp = value as u32 as u64,
            Reg::Ebp => regs.rbp = value as u32 as u64,
            Reg::Esi => regs.rsi = value as u32 as u64,
            Reg::Edi => regs.rdi = value as u32 as u64,
            Reg::Eip => regs.rip = value as u32 as u64,
            Reg::Eflags => regs.eflags = value as u32,
            Reg::Es => regs.es = value as u16,
            Reg::Cs => regs.cs = value as u16,
            Reg::Ss => regs.ss = value as u16,
            Reg::Ds => regs.ds = value as u16,
            Reg::Fs => regs.fs = value as u16,
            Reg::Gs => regs.gs = value as u16,
            Reg::Ax => regs.rax = (regs.rax & !0xffff) | (value & 0xffff),
            Reg::Cx => regs.rcx = (regs.rcx & !0xffff) | (value & 0xffff),
            Reg::Dx => regs.rdx = (regs.rdx & !0xffff) | (value & 0xffff),
            Reg::Bx => regs.rbx = (regs.rbx & !0xffff) | (value & 0xffff),
            Reg::Sp => regs.rsp = (regs.rsp & !0xffff) | (value & 0xffff),
            Reg::Bp => regs.rbp = (regs.rbp & !0xffff) | (value & 0xffff),
            Reg::Si => regs.rsi = (regs.rsi & !0xffff) | (value & 0xffff),
            Reg::Di => regs.rdi = (regs.rdi & !0xffff) | (value & 0xffff),
            Reg::Ip => regs.rip = (regs.rip & !0xffff) | (value & 0xffff),
            Reg::Flags => regs.eflags = (regs.eflags & 0xffff_0000) | (value as u32 & 0xffff),
            Reg::Rax => regs.rax = value,
            Reg::Rcx => regs.rcx = value,
            Reg::Rdx => regs.rdx = value,
            Reg::Rbx => regs.rbx = value,
            Reg::Rsp => regs.rsp = value,
            Reg::Rbp => regs.rbp = value,
            Reg::Rsi => regs.rsi = value,
            Reg::Rdi => regs.rdi = value,
            Reg::R8 => regs.r[0] = value,
            Reg::R9 => regs.r[1] = value,
            Reg::R10 => regs.r[2] = value,
            Reg::R11 => regs.r[3] = value,
            Reg::R12 => regs.r[4] = value,
            Reg::R13 => regs.r[5] = value,
            Reg::R14 => regs.r[6] = value,
            Reg::R15 => regs.r[7] = value,
            Reg::Rip => regs.rip = value,
        }
    }

    /// Look a register up by name, 16-bit views included.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Reg> {
        Reg::ALL
            .iter()
            .chain(Reg::NARROW.iter())
            .chain(Reg::WIDE.iter())
            .copied()
            .find(|r| r.name() == name)
    }

    /// The register the ModRM `reg`/`rm` field selects for a word operand.
    #[must_use]
    pub const fn from_word_index(index: u8) -> Reg {
        WORD_ORDER[(index & 7) as usize]
    }

    /// The register the ModRM `reg`/`rm` field selects for a dword operand.
    #[must_use]
    pub const fn from_dword_index(index: u8) -> Reg {
        DWORD_ORDER[(index & 7) as usize]
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Which interrupt a poll latched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Interrupt {
    /// Maskable, level-sensitive, and vectored by whatever answers the
    /// acknowledge cycle. Taken only while `IF` is set.
    Intr,
    /// Non-maskable, edge-sensitive, vectored through entry 2. `IF` does not
    /// gate it.
    Nmi,
}

/// The interrupt input pins, kept outside the execution lock.
///
/// Deliberately atomics rather than fields under the mutex: a device asserting
/// `INTR` from inside a write the CPU itself issued would otherwise re-enter
/// the CPU's own critical section, which is a deadlock under `native-std` and
/// a panic under `single`. The re-entrancy contract says mutate your own state
/// in a short critical section and act outward afterwards; a pin that is one
/// atomic store needs no critical section at all (`ROADMAP.md` §4.7).
#[derive(Debug)]
pub(crate) struct Lines {
    /// `INTR` is level-sensitive: it is taken whenever it is asserted and `IF`
    /// is set.
    intr: AtomicBool,
    /// The vector the acknowledge cycle would return.
    ///
    /// On a real PC the 8259A drives it onto the data bus during the second
    /// `INTA` cycle. Modelling it as a latched byte rather than a bus
    /// transaction keeps the interrupt controller out of the CPU's type
    /// signature (`ROADMAP.md` §15, invariant 1); a controller that wants the
    /// real handshake sets this from its own acknowledge path.
    intr_vector: AtomicU32,
    /// The last level seen on NMI, for edge detection.
    nmi_level: AtomicBool,
    /// NMI is edge-sensitive: a rising edge sets this latch, which stays set
    /// until the interrupt is serviced, however long that takes.
    nmi_latch: AtomicBool,
    /// A reset asked for by the `reset` pin, latched until the next step folds
    /// it into the execution state.
    ///
    /// A latch rather than a write into `State::reset_pending`, because a wire
    /// is driven from inside whatever device changed it — a `RESET` written to
    /// port `0x92` arrives from inside an `OUT` this very core issued — and
    /// reaching for the session lock there would re-enter the core's own
    /// critical section (`ROADMAP.md` §4.7).
    reset: AtomicBool,
    /// The mask a physical address is `AND`ed with on its way to the bus:
    /// either all ones, or all ones with bit 20 clear.
    ///
    /// The A20 gate is not a processor feature and this file says so in its
    /// module documentation: on a real PC the gate sits in the chipset, between
    /// the CPU and memory. rsemu has no device between an initiator and its
    /// address space to put it in, and the gate is *exactly* a suppression of
    /// the address wrap this core does for itself, so it is modelled here as an
    /// input pin (`a20`) and one mask.
    ///
    /// All ones until something drives that pin, so a machine that wires no
    /// gate behaves as it always did rather than losing its odd megabytes to a
    /// chip it does not have.
    a20_mask: AtomicU32,
    /// Whether an `a20` pin exists at all.
    ///
    /// The distinction the mask alone cannot make: a board with no gate has
    /// bit 20 permanently connected, while a board that wires one takes the
    /// level off its net. Between `connect` and the realize sweep there is no
    /// level to take, so the mask sits shut — a fresh net is low — and the
    /// sweep replaces it with what the chipset actually drives before anything
    /// executes. After that the pin is never invented again, reset included.
    a20_wired: AtomicBool,
    /// What answers the `INTR` acknowledge cycle, if a controller drives it.
    ///
    /// An AT has exactly one controller here — the slave 8259A hangs off the
    /// master's `IR2`, not off `INTR`, and the master delegates to it inside
    /// its own acknowledge — but the seam is a list all the same, so a board
    /// with two controllers wired to one `INTR` net is expressible rather than
    /// silently mis-served.
    ///
    /// Weak references, behind a leaf lock released before each outward call:
    /// the machine owns both devices, a CPU that kept its PIC alive would close
    /// a cycle nothing could drop (`ROADMAP.md` §4.3), and the controller is
    /// free to take its own locks.
    acks: IntAckHandlers,
    /// The `INIT` pin's level, as whatever drives that net says.
    ///
    /// Separate from [`init_peer`](Lines::init_peer) because they are two
    /// different drivers of one architectural condition and a single flag could
    /// not tell which of them dropped it — the wired-OR bug `ROADMAP.md` §4.3
    /// names, in miniature.
    init_pin: AtomicBool,
    /// The same condition as this core's own local controller reports it.
    init_peer: AtomicBool,
    /// A rising edge on either, latched until a step folds it into the
    /// execution state — exactly as [`reset`](Lines::reset) is, and for the
    /// same re-entrancy reason.
    init_latch: AtomicBool,
    /// The page a Start-Up named, or [`NO_STARTUP`] for none.
    ///
    /// A `u32` rather than an `Option<u8>` because it is written from inside a
    /// write this core issued — the bootstrap processor's store to its own
    /// interrupt command register — and reaching for a lock there would
    /// re-enter this core's critical section (§4.7).
    startup: AtomicU32,
    /// This core's own interrupt controller, if a machine wired one.
    ///
    /// Weak and behind a leaf lock, for the reason [`acks`](Lines::acks) is.
    /// Asked at an instruction boundary — every one if the controller makes
    /// no promise, and only when [`intc_notice`](Lines::intc_notice) is up if
    /// it does. See [`has_intc`](Lines::has_intc) for what keeps that free on
    /// a machine that has no such controller.
    intc: sync::Mutex<Option<Weak<dyn LocalController>>>,
    /// Whether [`intc`](Lines::intc) holds anything.
    ///
    /// The hot path's gate: one relaxed load per instruction on a machine with
    /// no local controller, rather than a lock acquisition per instruction.
    has_intc: AtomicBool,
    /// Raised by [`intc`](Lines::intc) whenever what it would answer
    /// [`LocalController::take_startup`] with may have changed — and so the
    /// whole of what lets a core with a local APIC run a budget under one
    /// lock: a clear notice is one load, where the ask it stands for is two
    /// locks and a reference count.
    ///
    /// Derived, never serialized: [`Lines::restore_startup`] raises it, so the
    /// first boundary after a load asks.
    intc_notice: Arc<Notice>,
    /// Whether the controller promised to raise it
    /// ([`LocalController::watch`]). One that did not is asked at every
    /// boundary, as every controller used to be.
    intc_watched: AtomicBool,
    /// Events delivered into the guest, for the `exc` trace channel
    /// ([`Lines::count_event`]).
    ///
    /// Here rather than on [`X86`] or in [`State`] because `Lines` is the one
    /// piece of wiring every execution borrow already holds — `Exec::lines`,
    /// under the interpreter and under both translated engines alike — so
    /// counting threads no new argument through any of them. And because it
    /// is outside `State` it is outside the snapshot and the state hash by
    /// construction, and survives a reset and a restore: it is a count of what
    /// the run did, not part of the machine. [`Lines::snapshot`] and
    /// [`Lines::restore`] name their fields and leave it alone.
    exceptions: rsemu_core::trace::Exceptions,
}

/// [`Lines::startup`] when no Start-Up is waiting. Not a page: a Start-Up's
/// vector is eight bits, so no real value can collide with it.
const NO_STARTUP: u32 = u32::MAX;

impl Default for Lines {
    fn default() -> Lines {
        Lines {
            intr: AtomicBool::new(false),
            intr_vector: AtomicU32::new(0),
            nmi_level: AtomicBool::new(false),
            nmi_latch: AtomicBool::new(false),
            reset: AtomicBool::new(false),
            a20_mask: AtomicU32::new(u32::MAX),
            a20_wired: AtomicBool::new(false),
            acks: IntAckHandlers::new(),
            init_pin: AtomicBool::new(false),
            init_peer: AtomicBool::new(false),
            init_latch: AtomicBool::new(false),
            startup: AtomicU32::new(NO_STARTUP),
            intc: sync::Mutex::new(None),
            has_intc: AtomicBool::new(false),
            intc_notice: Arc::new(Notice::new()),
            intc_watched: AtomicBool::new(false),
            exceptions: rsemu_core::trace::Exceptions::new(Lines::EVENT_CODES),
        }
    }
}

impl Lines {
    /// The `exc` code space: four ranges, because on x86 a vector number does
    /// not say what kind of event it was ([`exec::Origin`]).
    ///
    /// | codes      | origin                | row name               |
    /// |------------|-----------------------|------------------------|
    /// | `0..256`   | processor exception   | `page-fault`, …        |
    /// | `256..512` | `INT n`               | `int-0x80`             |
    /// | `512..768` | `INTR`, by vector     | `intr-0x20`            |
    /// | `768`      | the `NMI` pin         | `nmi`                  |
    ///
    /// The first two are `sync`, the last two `async`. A separate `INT n`
    /// range is what keeps a real-mode `INT 10h` off the `x87-fp` row and a
    /// PC's IRQ 0 — vector 8 under the BIOS's 8259A programming — off the
    /// `double-fault` one.
    const EVENT_CODES: u32 = 769;
    /// Where `INT n`'s range starts.
    const SOFTWARE_BASE: u32 = 256;
    /// Where the `INTR` range starts.
    const EXTERNAL_BASE: u32 = 512;
    /// The `NMI` pin's one code.
    const NMI_CODE: u32 = 768;

    /// The guest entered the handler for `vector`, raised as `origin`.
    #[inline]
    pub(crate) fn count_event(&self, vector: u8, origin: exec::Origin) {
        let vector = u32::from(vector);
        self.exceptions.count(match origin {
            exec::Origin::Exception => vector,
            exec::Origin::Software => Lines::SOFTWARE_BASE + vector,
            exec::Origin::External => Lines::EXTERNAL_BASE + vector,
            exec::Origin::Nmi => Lines::NMI_CODE,
        });
    }

    /// Every event delivered so far. Exceptions take the names of *Intel SDM*
    /// Vol 3A §6.3.1's Table 6-1 ("Protected-Mode Exceptions and
    /// Interrupts"), spelled out in lower case; everything else is named by
    /// its range and its vector in hex, the way x86 vectors are written.
    fn event_report(&self) -> Vec<rsemu_core::trace::ExceptionCount> {
        self.exceptions.report(|code| {
            let vector = code & 0xff;
            if code == Lines::NMI_CODE {
                return (String::from("nmi"), true);
            }
            if code >= Lines::EXTERNAL_BASE {
                return (alloc::format!("intr-{vector:#04x}"), true);
            }
            if code >= Lines::SOFTWARE_BASE {
                return (alloc::format!("int-{vector:#04x}"), false);
            }
            let name = match vector {
                0 => "divide-error",
                1 => "debug",
                3 => "breakpoint",
                4 => "overflow",
                5 => "bound-range",
                6 => "invalid-opcode",
                7 => "device-not-available",
                8 => "double-fault",
                9 => "coprocessor-segment-overrun",
                10 => "invalid-tss",
                11 => "segment-not-present",
                12 => "stack-fault",
                13 => "general-protection",
                14 => "page-fault",
                16 => "x87-fp",
                17 => "alignment-check",
                18 => "machine-check",
                19 => "simd-fp",
                20 => "virtualization",
                21 => "control-protection",
                // Vector 2 is the NMI's, which this range never holds — the pin
                // has its own code — and the rest are reserved: either would
                // be a bug worth seeing under its number.
                _ => return (alloc::format!("vector-{vector:#04x}"), false),
            };
            (String::from(name), false)
        })
    }

    fn set_intr(&self, asserted: bool) {
        self.intr.store(asserted, Ordering::Release);
    }

    fn intr_asserted(&self) -> bool {
        self.intr.load(Ordering::Acquire)
    }

    fn set_intr_vector(&self, vector: u8) {
        self.intr_vector.store(u32::from(vector), Ordering::Release);
    }

    pub(crate) fn intr_vector(&self) -> u8 {
        self.intr_vector.load(Ordering::Acquire) as u8
    }

    /// Drive the NMI pin, latching a rising edge.
    fn set_nmi(&self, asserted: bool) {
        let previous = self.nmi_level.swap(asserted, Ordering::AcqRel);
        if asserted && !previous {
            self.nmi_latch.store(true, Ordering::Release);
        }
    }

    pub(crate) fn nmi_pending(&self) -> bool {
        self.nmi_latch.load(Ordering::Acquire)
    }

    /// Consume the NMI latch, reporting whether it was set.
    ///
    /// Loaded before it is swapped. The swap alone was a locked exchange on
    /// every instruction boundary of every run, to clear a latch that is set a
    /// handful of times in a machine's life; a load that finds it clear is the
    /// same answer, and a latch set between the load and the next boundary is
    /// taken at that boundary, which is where a swap that had just missed it
    /// would have taken it too.
    #[inline]
    pub(crate) fn take_nmi_pending(&self) -> bool {
        if !self.nmi_latch.load(Ordering::Relaxed) {
            return false;
        }
        self.nmi_latch.swap(false, Ordering::AcqRel)
    }

    pub(crate) fn intr_pending(&self) -> bool {
        self.intr_asserted()
    }

    fn clear_nmi_latch(&self) {
        self.nmi_latch.store(false, Ordering::Release);
    }

    /// Latch a reset request. Cleared by whoever folds it into the state.
    fn request_reset(&self) {
        self.reset.store(true, Ordering::Release);
    }

    /// Consume the latch, reporting whether a reset was owed.
    ///
    /// Loaded before it is swapped, for the reason
    /// [`take_init_request`](Lines::take_init_request) gives — and this one is
    /// read before every instruction.
    #[inline]
    fn take_reset_request(&self) -> bool {
        if !self.reset.load(Ordering::Relaxed) {
            return false;
        }
        self.reset.swap(false, Ordering::AcqRel)
    }

    /// Whether a reset is owed, without consuming the latch.
    ///
    /// For a translated block, which cannot fold the latch into the state it
    /// is running on and has to leave so that its caller does.
    #[inline]
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    pub(crate) fn reset_latched(&self) -> bool {
        self.reset.load(Ordering::Relaxed)
    }

    /// Open or close the A20 gate. `open` is the logical level of the pin.
    fn set_a20(&self, open: bool) {
        let mask = if open { u32::MAX } else { !(1u32 << 20) };
        self.a20_mask.store(mask, Ordering::Release);
    }

    /// The mask a physical address is `AND`ed with on its way to the bus.
    pub(crate) fn a20_mask(&self) -> u32 {
        self.a20_mask.load(Ordering::Relaxed)
    }

    /// Note that a gate has been wired, and shut it: a fresh net sits low.
    fn wire_a20(&self) {
        self.a20_wired.store(true, Ordering::Release);
        self.set_a20(false);
    }

    /// Add a controller to those that answer the acknowledge cycle on `INTR`.
    fn attach_ack(&self, ack: Weak<dyn IntAck>) {
        self.acks.attach(ack);
    }

    /// Drive the `INIT` pin, latching a rising edge.
    fn set_init_pin(&self, asserted: bool) {
        let previous = self.init_pin.swap(asserted, Ordering::AcqRel);
        if asserted && !previous {
            self.init_latch.store(true, Ordering::Release);
        }
    }

    /// The same, for the level this core's own controller reports.
    fn set_init_peer(&self, asserted: bool) {
        self.init_peer.store(asserted, Ordering::Release);
    }

    /// Latch an INIT the core has not run the sequence for yet.
    fn request_init(&self) {
        self.init_latch.store(true, Ordering::Release);
    }

    /// Consume the latch, reporting whether an INIT sequence is owed.
    ///
    /// Loaded before it is swapped. It is read once per instruction by *every*
    /// processor on a multiprocessor board, and a read-modify-write takes the
    /// cache line exclusively every time — which is a line two cores would then
    /// trade back and forth for the whole of a run in which nothing happens.
    pub(crate) fn take_init_request(&self) -> bool {
        if !self.init_latch.load(Ordering::Relaxed) {
            return false;
        }
        self.init_latch.swap(false, Ordering::AcqRel)
    }

    /// Whether `INIT` is asserted from either driver, which holds the
    /// processor in reset rather than merely restarting it.
    pub(crate) fn init_held(&self) -> bool {
        self.init_pin.load(Ordering::Acquire) || self.init_peer.load(Ordering::Acquire)
    }

    /// Latch a Start-Up naming `page`.
    ///
    /// Last one wins, which is what the hardware does with a message it has
    /// already accepted and not yet acted on: there is one latch.
    fn request_startup(&self, page: u8) {
        self.startup.store(u32::from(page), Ordering::Release);
    }

    /// Consume the Start-Up latch, reporting the page it named.
    ///
    /// Loaded before it is swapped, for the reason
    /// [`take_init_request`](Lines::take_init_request) gives.
    pub(crate) fn take_startup(&self) -> Option<u8> {
        if self.startup.load(Ordering::Relaxed) == NO_STARTUP {
            return None;
        }
        match self.startup.swap(NO_STARTUP, Ordering::AcqRel) {
            NO_STARTUP => None,
            page => Some(page as u8),
        }
    }

    /// Whether a Start-Up is latched, without consuming it.
    fn startup_pending(&self) -> Option<u8> {
        match self.startup.load(Ordering::Acquire) {
            NO_STARTUP => None,
            page => Some(page as u8),
        }
    }

    /// Whether an INIT sequence is owed, without consuming the latch.
    fn init_latched(&self) -> bool {
        self.init_latch.load(Ordering::Acquire)
    }

    /// The `INIT` pin's level and the level this core's controller reports, as
    /// two separate facts — which is what a snapshot has to write, since
    /// restoring their disjunction could not tell them apart afterwards.
    fn init_levels(&self) -> (bool, bool) {
        (
            self.init_pin.load(Ordering::Acquire),
            self.init_peer.load(Ordering::Acquire),
        )
    }

    /// Put the INIT and Start-Up state back as a snapshot recorded it.
    fn restore_startup(&self, pin: bool, peer: bool, latch: bool, page: Option<u8>) {
        self.init_pin.store(pin, Ordering::Release);
        self.init_peer.store(peer, Ordering::Release);
        self.init_latch.store(latch, Ordering::Release);
        self.startup
            .store(page.map_or(NO_STARTUP, u32::from), Ordering::Release);
        // `init_peer` is now what a snapshot said, not what this core's
        // controller last answered, so the next boundary asks again.
        self.intc_notice.raise();
    }

    /// Whether a machine wired a local interrupt controller to this core.
    pub(crate) fn has_local_controller(&self) -> bool {
        self.has_intc.load(Ordering::Relaxed)
    }

    /// Adopt this core's own interrupt controller.
    fn attach_intc(&self, peer: Weak<dyn LocalController>) {
        // Unwatched until the new controller says otherwise, and that is
        // stored before the controller is: a boundary between the two asks,
        // which is the safe side to be wrong on.
        self.intc_watched.store(false, Ordering::Release);
        let watched = peer
            .upgrade()
            .is_some_and(|intc| intc.watch(&self.intc_notice));
        *self.intc.lock() = Some(peer);
        // Whatever the last controller answered was not this one's answer.
        self.intc_notice.raise();
        self.intc_watched.store(watched, Ordering::Release);
        self.has_intc.store(true, Ordering::Release);
    }

    /// Whether [`poll_intc`](Lines::poll_intc) has anything to do: there is a
    /// controller, and either it never promised to say when its answer moves
    /// or it has just said so.
    ///
    /// The question a run asks between two instructions to learn whether it
    /// may go on holding the execution lock. Two loads on a board with a
    /// local APIC, one on a board without.
    #[inline]
    pub(crate) fn intc_wants_poll(&self) -> bool {
        self.has_intc.load(Ordering::Relaxed)
            && (!self.intc_watched.load(Ordering::Relaxed) || self.intc_notice.is_raised())
    }

    /// This core's own interrupt controller, if a machine wired one.
    ///
    /// The lock is released before the caller uses what it holds, because
    /// everything the controller is asked runs its own critical section.
    fn intc(&self) -> Option<Arc<dyn LocalController>> {
        if !self.has_intc.load(Ordering::Relaxed) {
            return None;
        }
        // Upgraded under the lock rather than from a clone of the `Weak`: the
        // upgrade is a reference count and calls nothing, and this runs once
        // per guest instruction for a controller that does not watch.
        self.intc.lock().as_ref().and_then(Weak::upgrade)
    }

    /// Ask this core's controller what it has, and fold it into the latches.
    ///
    /// Called at an instruction boundary with **no execution lock held**:
    /// the controller takes its own, and it is free to drive this core's `INTR`
    /// pin back while it does (§4.7's re-entrancy contract).
    ///
    /// A controller that [watches](LocalController::watch) is asked only when
    /// its notice is up. The notice is taken **before** the ask, so a change
    /// that lands during the ask raises it again and the next boundary asks
    /// again ([`Notice`]); and skipping an ask the notice did not call for
    /// changes nothing, because all an unchanged answer does here is store
    /// `init_peer` the value it already holds.
    fn poll_intc(&self) {
        if !self.has_intc.load(Ordering::Relaxed) {
            return;
        }
        if self.intc_watched.load(Ordering::Relaxed) && !self.intc_notice.take() {
            return;
        }
        let Some(intc) = self.intc() else { return };
        let signal = intc.take_startup();
        if signal.init {
            self.request_init();
        }
        self.set_init_peer(signal.held);
        if let Some(page) = signal.page {
            self.request_startup(page);
        }
    }

    /// `IA32_APIC_BASE`, as this core's own controller reports it.
    pub(crate) fn base_register(&self) -> Option<u64> {
        self.intc().map(|intc| intc.base_register())
    }

    /// Write `IA32_APIC_BASE` through to the controller that owns it.
    ///
    /// Reports whether there was a controller to take it, so a `WRMSR` to a
    /// register no part of this machine implements raises `#GP` rather than
    /// being swallowed.
    pub(crate) fn set_base_register(&self, value: u64) -> bool {
        match self.intc() {
            Some(intc) => {
                intc.set_base_register(value);
                true
            }
            None => false,
        }
    }

    /// Run the acknowledge cycle and report the vector.
    ///
    /// A controller on the net answers it — and moves the request from pending
    /// to in service while it is there, which is the half of the handshake a
    /// latched vector byte cannot do. With nothing attached the latched byte is
    /// the answer, which is what a test driving the pin by hand sets.
    ///
    /// The cycle presents nothing — an 8086 puts no level on the bus, it just
    /// strobes `INTA` twice — so it is an [`IntAckCycle::vector_only`], and a
    /// controller that answers at all answers with a vector.
    ///
    /// No lock is held across the outward call: the re-entrancy contract
    /// forbids holding one across a call into another device (§4.7), and a PIC
    /// answering an acknowledge takes its own.
    pub(crate) fn acknowledge(&self) -> u8 {
        match self.acks.run(IntAckCycle::vector_only()) {
            IntAckResponse::Vector(vector) => vector as u8,
            // No autovector on an x86: a cycle nobody terminates reads the
            // floating bus, which is what the latched byte models.
            IntAckResponse::Autovector | IntAckResponse::Declined => self.intr_vector(),
        }
    }

    fn snapshot(&self) -> (bool, bool, bool, u8) {
        (
            self.intr_asserted(),
            self.nmi_level.load(Ordering::Acquire),
            self.nmi_pending(),
            self.intr_vector(),
        )
    }

    fn restore(&self, (intr, level, latch, vector): (bool, bool, bool, u8)) {
        self.intr.store(intr, Ordering::Release);
        self.nmi_level.store(level, Ordering::Release);
        self.nmi_latch.store(latch, Ordering::Release);
        self.intr_vector.store(u32::from(vector), Ordering::Release);
    }
}

/// Which execution engine a core runs on.
///
/// A **speed knob and never a semantic one**: all three run the same guest,
/// stop on the same instruction, charge the same clocks and hash to the same
/// machine (`ROADMAP.md` section 0). `tests/x86_engines.rs` is that claim on a
/// whole board; `cpu::x86::engine` is what it costs to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Engine {
    /// `Exec::step`, one guest instruction at a time. The oracle, and the
    /// default.
    #[default]
    Interp,
    /// Blocks lifted by [`lift`] and executed through `jit::Dispatcher`, with
    /// its block cache, its chained exits and its self-modifying-code
    /// invalidation, on the portable IR interpreter.
    ///
    /// **The variant only exists in a build with `cpu-x86-lift` and `jit`**, so
    /// a build that cannot run this engine cannot be asked to and quietly give
    /// something else: a machine file naming it is refused with a message
    /// naming the features, and the Rust API does not compile. An engine that
    /// is not the one you asked for is a measurement that quietly means
    /// nothing.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-x86-lift", feature = "jit"))))]
    Jit,
    /// [`Jit`](Engine::Jit), with the **host code generator** attached:
    /// `jit::x86`, which emits x86-64 machine code for a block.
    ///
    /// A separate value rather than what `jit` does where it can, for the
    /// reason `cpu::riscv::Engine` gives: a build with no `jit::host` backend
    /// for this target runs the same guest on the portable backend, and a
    /// benchmark that could not tell which it got would be measuring whichever
    /// it happened to have.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-x86-lift", feature = "jit"))))]
    JitHost,
}

#[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
impl Engine {
    /// Whether this engine runs blocks through the translation runtime.
    const fn translates(self) -> bool {
        matches!(self, Engine::Jit | Engine::JitHost)
    }
}

/// The values a machine file's `engine` property takes.
///
/// Named in every build, whatever the features, so that a description
/// validates identically everywhere and a build that cannot run one refuses it
/// by name rather than by "expected one of `interp`".
const ENGINES: &[&str] = &["interp", "jit", "jit-host"];

/// The values a machine file's `level` property takes: the x86-64
/// micro-architecture levels this core implements. `v1` is the baseline,
/// [`Features::X86_64`]; `v2` is [`Features::X86_64_V2`]; `v3` is
/// [`Features::X86_64_V3`].
const LEVELS: &[&str] = &["v1", "v2", "v3"];

/// Everything the interpreter needs to mutate, behind one lock.
#[derive(Debug)]
struct Session {
    state: State,
    memory: Option<Arc<AddressSpace>>,
    io: Option<Arc<AddressSpace>>,
    /// Where this core publishes how far into its round it has got, so that a
    /// lazily advanced device reached from an access sees the cycle the access
    /// happens on rather than the cycle the round began at — and the number it
    /// publishes from, which is the scheduler's rather than the TSC
    /// (`exec::Position` says why).
    ///
    /// Wiring rather than architectural state: not in the snapshot, because
    /// its origin is re-read from the scheduler at the top of every `run`
    /// call. Held *inside* the session rather than beside it so that reaching
    /// it costs no second lock on the step path — every route that builds an
    /// [`Exec`] already holds this one — and a field of its own because a reset
    /// replaces `state` and must not unplug the scheduler. See
    /// [`X86::attach_cursor`].
    position: Option<Position>,
    /// The translation state, built on the first block and thrown away by a
    /// reset or a restore. **Derived state in the strict sense**
    /// (`ROADMAP.md` section 4.5): it is not in the snapshot, which is what
    /// makes one interchangeable between engines and with `accel::state`.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    jit: Option<Box<engine::Jit>>,
    /// What the host has armed: the exit mask, the system-call vectors and
    /// the execution breakpoints (`core::exec`, [`ExitingCore`]).
    ///
    /// Configuration rather than state — not in the snapshot, untouched by a
    /// reset — and in the session rather than beside it so that the step,
    /// which holds this lock already, reads it for nothing.
    host: HostExits,
    /// The access watch a consumer attached (`core::exec::observe`), or
    /// `None` — which is also what attaching an empty set leaves.
    ///
    /// Configuration, as `host` is: not in the snapshot and untouched by a
    /// reset. Boxed so that a core nobody watches carries one word of it.
    observe: Option<Box<Observing>>,
    /// The [`ExitReason::WATCH`] exit a [`run_budget`](X86::run_budget) call
    /// ended on, until [`Device::take_access_stop`] takes it: where the exit
    /// goes when the scheduler is driving the core and `run` has only a tick
    /// count to return. Neither guest state nor configuration — not saved,
    /// and replaced by the next stop if nobody takes it.
    access_stop: Option<Exit>,
    /// Saved (NMI, INIT) edges to reinstate once the wires have settled.
    /// RESET is folded into State::reset_pending by save.
    restored_latches: Option<(bool, bool)>,
}

/// An Intel 8086 or 8088 core.
///
/// # Locking
///
/// Execution state sits behind one [`sync::Mutex`] at [`LockRank::BUS`]. That
/// rank, rather than `DEVICE`, because a CPU is a bus master: it holds this
/// lock while calling into device models, which take their own
/// `DEVICE`-ranked locks, which drive `WIRE`-ranked lines. The ladder runs in
/// the direction calls travel, so the debug order check passes for the real
/// call graph and fires on an inverted one.
///
/// The interrupt pins are *not* under that lock: they are atomics, so a device
/// asserting `INTR` from inside a write the CPU itself issued cannot re-enter
/// the CPU's own critical section.
#[derive(Debug)]
pub struct X86 {
    cfg: Config,
    /// Which of the two class names built this instance.
    ///
    /// The same core answers to `cpu.x86` and `cpu.i8086`, and a snapshot chunk
    /// is keyed by path but *carries* the class name (`ROADMAP.md` §4.5), so
    /// reporting the one the machine file actually named is the difference
    /// between a snapshot that describes the machine and one that describes a
    /// machine it could have been.
    class: &'static DeviceClass,
    lines: Arc<Lines>,
    /// This core's identity in `MemAttrs::requester`, assigned at bind time.
    ///
    /// Separate from [`Config::requester`] because a machine file names no
    /// requester: the machine layer allocates one per initiator and hands it
    /// over in [`Instance::bind`](rsemu_core::machine::Instance::bind), which is
    /// after `new` (§4.4).
    requester: AtomicU32,
    /// The name of the address space `IN` and `OUT` reach, from the `iospace`
    /// property. Resolved in `bind`, because spaces do not exist before then.
    iospace: String,
    /// Which execution engine this core runs on.
    ///
    /// Not in the snapshot, deliberately: the engines are indistinguishable to
    /// the guest, so a snapshot taken under one restores under the other and
    /// carries on identically (`tests/x86_engines.rs`).
    engine: Engine,
    session: sync::Mutex<Session>,
    /// The strong end of every pin this core has handed to a wire.
    ///
    /// A net holds its sinks weakly — the machine owns devices and a wire
    /// merely refers to them (§4.3) — so a pin nothing else kept alive would
    /// die on the way out of [`Device::sink`] and the wire would silently
    /// deliver to nothing.
    pins: sync::Mutex<Vec<(String, Arc<InputPin>)>>,
    /// The `seed` property, before realize mixes the instance path into it
    /// for the `RDRAND`/`RDSEED` stream ([`Features::rdrand`]).
    seed: u64,
}

impl X86 {
    /// A core in its power-on state, with no address space yet.
    ///
    /// Two-phase construction (`ROADMAP.md` §4.4): nothing observable happens
    /// until [`attach_space`](X86::attach_space) and [`Device::realize`].
    /// The first [`step`](X86::step) runs the reset sequence.
    #[must_use]
    pub fn new(cfg: Config) -> X86 {
        X86 {
            cfg,
            class: &CLASS,
            lines: Arc::new(Lines::default()),
            requester: AtomicU32::new(cfg.requester.0),
            iospace: String::new(),
            engine: Engine::Interp,
            session: sync::Mutex::with_rank(
                LockRank::BUS,
                Session {
                    state: State::new(cfg.variant),
                    memory: None,
                    io: None,
                    position: None,
                    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
                    jit: None,
                    host: HostExits::default(),
                    observe: None,
                    access_stop: None,
                    restored_latches: None,
                },
            ),
            pins: sync::Mutex::new(Vec::new()),
            seed: 0,
        }
    }

    /// Build one from machine-description properties.
    ///
    /// # Errors
    ///
    /// If a property has the wrong type, the variant is not one of the four
    /// this core knows, or a property nothing here accepts was given — a
    /// typo'd property that was silently ignored is an afternoon lost.
    pub fn from_props(props: &Props) -> Result<X86> {
        X86::from_props_defaulting(props, Variant::I8088)
    }

    /// The same, with a different default part.
    ///
    /// Two device classes share this constructor and disagree only about what
    /// "unspecified" means: `cpu.i8086` is an 8088 and `cpu.x86` is an 80486.
    ///
    /// # Errors
    ///
    /// As [`X86::from_props`].
    pub fn from_props_defaulting(props: &Props, default: Variant) -> Result<X86> {
        let mut r = props.reader();
        // `model` is accepted as a synonym for `variant` because the class was
        // called `cpu.i8086` and used that name before there was anything to
        // choose but the bus width.
        let named = r.optional_str("model")?;
        let variant = r.or_enum("variant", default.name(), Variant::NAMES)?;
        let variant = match named {
            Some(name) => Variant::from_name(name)
                .ok_or_else(|| Error::Property(alloc::format!("unknown x86 model `{name}`")))?,
            None => Variant::from_name(variant).expect("the enum listed above"),
        };
        // Named in every build, so a machine file validates the same
        // everywhere and a build that cannot run one says *why* rather than
        // "expected one of `interp`".
        let want = r.or_enum("engine", "interp", ENGINES)?;
        let want_jit = want != "interp";
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        let engine = match want {
            "jit-host" => Engine::JitHost,
            "jit" => Engine::Jit,
            _ => Engine::Interp,
        };
        #[cfg(not(all(feature = "cpu-x86-lift", feature = "jit")))]
        let engine = Engine::Interp;
        #[cfg(not(all(feature = "cpu-x86-lift", feature = "jit")))]
        if want_jit {
            return Err(Error::Property(String::from(
                "`engine = \"jit\"` needs a build with the `cpu-x86-lift` and `jit` \
                 features; this one has only the interpreter. Refused rather than \
                 interpreted silently, because an engine that is not the one you asked \
                 for is a measurement that quietly means nothing",
            )));
        }
        let _ = want_jit;
        // `space =` is structural and there is exactly one of it, so the
        // *second* address space is named by an ordinary string property and
        // looked up with `BindCtx::space_named`.
        let iospace = r.optional_str("iospace")?.unwrap_or("").to_string();
        let seed = r.or("seed", 0u64)?;
        let tsc_hz = r.or("tsc-hz", 0u64)?;
        // The lattice's per-instance half (`ROADMAP.md` §6.1.1): the variant
        // name expands to a preset, and a machine description may switch an
        // extension off to model a part that lacked it. Switching one *on*
        // that the preset does not have is refused by `validate` where it
        // would make an impossible part.
        let mut features = variant.features();
        // A micro-architecture level replaces the preset before the
        // per-extension overrides apply, so `level = "v2", sse42 = false`
        // means what it reads as. It names an x86-64 level and nothing else:
        // on a 486 it would describe a part that never existed.
        if let Some(level) = r.optional_str("level")? {
            let level = check_enum("level", level, LEVELS)?;
            if variant != Variant::X86_64 {
                return Err(Error::Property(alloc::format!(
                    "`level = \"{level}\"` names an x86-64 micro-architecture level, \
                     and this part is `{}`",
                    variant.name()
                )));
            }
            features = match level {
                "v2" => Features::X86_64_V2,
                "v3" => Features::X86_64_V3,
                _ => Features::X86_64,
            };
        }
        for name in [
            "cpuid",
            "cr4",
            "msr",
            "mtrr",
            "pae",
            "long",
            "nx",
            "syscall",
            "cmov",
            "pse",
            "pge",
            "fpu",
            "cx8",
            "fxsr",
            "sse",
            "sse2",
            "mmx",
            "sse3",
            "ssse3",
            "sse41",
            "sse42",
            "popcnt",
            "cx16",
            "lahf_lm",
            "xsave",
            "lzcnt",
            "movbe",
            "avx",
            "bmi1",
            "bmi2",
            "avx2",
            "fma",
            "f16c",
            "clflush",
            "clflushopt",
            "clwb",
            "fsgsbase",
            "rdtscp",
            "rdrand",
            "rdseed",
            "rdpid",
        ] {
            let Some(on) = r.optional::<bool>(name)? else {
                continue;
            };
            match name {
                "cpuid" => features.extras_486 = on,
                "cr4" => features.cr4 = on,
                "msr" => features.msr = on,
                "mtrr" => features.mtrr = on,
                "pae" => features.pae = on,
                "long" => features.long = on,
                "nx" => features.nx = on,
                "syscall" => features.syscall = on,
                "cmov" => features.cmov = on,
                "pse" => features.pse = on,
                "pge" => features.pge = on,
                "fpu" => features.fpu = on,
                "cx8" => features.cx8 = on,
                "fxsr" => features.fxsr = on,
                "sse" => features.sse = on,
                "mmx" => features.mmx = on,
                "sse2" => features.sse2 = on,
                "xsave" => features.xsave = on,
                "sse3" => features.sse3 = on,
                "ssse3" => features.ssse3 = on,
                "sse41" => features.sse41 = on,
                "sse42" => features.sse42 = on,
                "popcnt" => features.popcnt = on,
                "cx16" => features.cx16 = on,
                "avx" => features.avx = on,
                "avx2" => features.avx2 = on,
                "fma" => features.fma = on,
                "f16c" => features.f16c = on,
                "lahf_lm" => features.lahf_lm = on,
                "lzcnt" => features.lzcnt = on,
                "bmi1" => features.bmi1 = on,
                "bmi2" => features.bmi2 = on,
                "clflush" => features.clflush = on,
                "clflushopt" => features.clflushopt = on,
                "clwb" => features.clwb = on,
                "fsgsbase" => features.fsgsbase = on,
                "rdtscp" => features.rdtscp = on,
                "rdrand" => features.rdrand = on,
                "rdseed" => features.rdseed = on,
                "rdpid" => features.rdpid = on,
                _ => features.movbe = on,
            }
        }
        features.validate()?;
        r.finish()?;
        let config = Config {
            variant,
            features,
            requester: RequesterId::ANONYMOUS,
            tsc_hz,
        };
        if tsc_hz != 0 {
            // A frequency is reported through `CPUID` about the counter
            // `CPUID.01H:EDX.TSC` announces, so a part with neither has
            // nowhere to say it — and saying it nowhere while accepting it is
            // the silently ignored property `r.finish()` exists to prevent.
            if !features.extras_486 || !features.msr {
                return Err(Error::Property(alloc::format!(
                    "`tsc-hz` is reported through CPUID about the time-stamp counter, \
                     and this `{}` has {}",
                    variant.name(),
                    if features.extras_486 {
                        "no time-stamp counter (`msr = false`)"
                    } else {
                        "no CPUID"
                    }
                )));
            }
            if config.tsc_ratio().is_none() {
                return Err(Error::Property(alloc::format!(
                    "`tsc-hz = {tsc_hz}` cannot be reported exactly: CPUID leaf 16h holds \
                     at most {} Hz, and leaf 15h needs the rate to be a 32-bit crystal \
                     frequency times a whole ratio below 4096",
                    Config::MAX_TSC_HZ
                )));
            }
        }
        let mut cpu = X86::new(config);
        cpu.iospace = iospace;
        cpu.engine = engine;
        cpu.seed = seed;
        Ok(cpu)
    }

    /// The same core, running on `engine`.
    ///
    /// A consuming builder because an engine is chosen when a core is built,
    /// like every other construction property; a machine file says
    /// `engine = "jit"` and reaches the same place through
    /// [`from_props`](X86::from_props).
    #[must_use]
    pub fn with_engine(mut self, engine: Engine) -> X86 {
        self.engine = engine;
        self
    }

    /// Which execution engine this core runs on.
    #[must_use]
    pub fn engine(&self) -> Engine {
        self.engine
    }

    /// What the translation engine has done, on a core running one that has
    /// run at least once.
    ///
    /// See [`JitStats`]: the interesting number is how much of the guest ran
    /// as blocks rather than how fast it went.
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "cpu-x86-lift", feature = "jit"))))]
    #[must_use]
    pub fn jit_stats(&self) -> Option<JitStats> {
        self.session.lock().jit.as_ref().map(|jit| jit.stats())
    }

    /// The same core under the other class name.
    ///
    /// [`I8086_CLASS`]'s constructor calls this, so an instance a machine file
    /// declared as `cpu.i8086` reports that class rather than `cpu.x86` — which
    /// the realizer checks, and which a snapshot chunk carries. Public because
    /// anything assembling its own [`Bindings`](rsemu_core::machine::Bindings) has
    /// to be able to build the same thing the catalog does.
    #[must_use]
    pub fn as_i8086(mut self) -> X86 {
        self.class = &I8086_CLASS;
        self
    }

    /// Which address space `IN` and `OUT` reach, by name, or `""` for none.
    #[must_use]
    pub fn io_space_name(&self) -> &str {
        &self.iospace
    }

    /// This core's configuration, with the bind-time requester folded in.
    #[must_use]
    pub fn config(&self) -> Config {
        Config {
            requester: RequesterId(self.requester.load(Ordering::Relaxed)),
            ..self.cfg
        }
    }

    /// Give the core the identity its accesses travel under.
    ///
    /// The machine layer calls this from `bind`; a crate driving the core
    /// directly usually sets [`Config::requester`] at construction instead.
    pub fn set_requester(&self, id: RequesterId) {
        self.requester.store(id.0, Ordering::Relaxed);
    }

    /// Whether the A20 gate is open — that is, whether address bit 20 reaches
    /// memory.
    ///
    /// Open unless something drives the `a20` pin low. A board with no gate
    /// wired has bit 20 permanently connected; a board that wires one takes
    /// the level from its net, which the realize sweep announces before
    /// anything executes. On a PC/AT that level is **high** — the 8042's
    /// output port comes up all-ones, and a gate shut at power-on would mask
    /// bit 20 out of the reset vector itself.
    ///
    /// The gate is not a processor feature on real silicon — it sits in the
    /// chipset, between the CPU and the bus — but rsemu has no device between
    /// an initiator and its address space, and the gate is exactly a
    /// suppression of the address wrap this core does for itself.
    #[must_use]
    pub fn a20_open(&self) -> bool {
        self.lines.a20_mask() == u32::MAX
    }

    /// Drive the A20 gate directly, for a caller with no wire.
    pub fn set_a20(&self, open: bool) {
        self.lines.set_a20(open);
    }

    /// Give the core the memory space it executes from.
    ///
    /// Separate from construction because the space is built by the machine
    /// assembly layer; when `RealizeCtx` grows space accessors this moves into
    /// [`Device::realize`] and the method stays as the way a test wires one up.
    pub fn attach_space(&self, space: Arc<AddressSpace>) {
        let mut session = self.session.lock();
        session.memory = Some(space);
        // What the interpreter remembers of the old space is keyed on a
        // topology generation, and two spaces' counters are not comparable.
        session.state.forget_memory();
        // Every translation was lifted out of the space that is being
        // replaced, so none of them describes this one.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
    }

    /// Give the core the **separate** I/O address space `IN` and `OUT` reach.
    ///
    /// Not a window into memory: the 8086 drives a distinct status line for an
    /// I/O cycle, and a PC's chipset decodes it differently. A core with no
    /// I/O space reads ones and discards writes, which is what an unpopulated
    /// bus does.
    pub fn attach_io_space(&self, space: Arc<AddressSpace>) {
        self.session.lock().io = Some(space);
    }

    /// The memory space this core executes from, if one is attached.
    #[must_use]
    pub fn space(&self) -> Option<Arc<AddressSpace>> {
        self.session.lock().memory.clone()
    }

    /// The I/O space, if one is attached.
    #[must_use]
    pub fn io_space(&self) -> Option<Arc<AddressSpace>> {
        self.session.lock().io.clone()
    }

    /// The notice this core hands its local interrupt controller to watch.
    ///
    /// Not API: the PC family's tests count its references to show that a
    /// controller does not keep the core alive (`dev/pc/apic/cpu_tests.rs`).
    #[doc(hidden)]
    #[must_use]
    pub fn intc_notice(&self) -> &Arc<Notice> {
        &self.lines.intc_notice
    }

    /// The register file.
    #[must_use]
    pub fn regs(&self) -> Regs {
        self.session.lock().state.regs
    }

    /// Run the RESET sequence now, if one is still owed, and nothing else.
    ///
    /// A core is built with its power-on reset owed — the first
    /// [`step`](X86::step) runs it — and that sequence loads `CS:IP`, the
    /// flags, `EDX` and every system register. So a host that writes a state
    /// of its own with [`set_regs`](X86::set_regs) and
    /// [`set_sys`](X86::set_sys) *before* the first step has it silently
    /// replaced by the reset values the moment the core runs. A host that
    /// builds a processor's state itself rather than letting firmware do it —
    /// a level-3 consumer putting a core straight into 64-bit ring 3, a test
    /// vector — calls this first and writes afterwards.
    ///
    /// Returns the clocks the sequence charged: zero when none was owed, or
    /// when no address space is attached yet, in which case nothing ran and
    /// the reset is still owed — attach the space first.
    pub fn complete_reset(&self) -> u64 {
        if self.reset_pending() { self.step() } else { 0 }
    }

    /// Overwrite the register file — a debugger, a test vector, a snapshot.
    ///
    /// The prefetch queue is flushed, because the bytes in it belonged to the
    /// old `CS:EIP`. In real mode the segment registers' cached bases are
    /// recomputed to match the selectors written, so a caller that sets `CS`
    /// gets a core that fetches from where it asked; in protected mode they
    /// are **not**, because a selector alone does not say what descriptor was
    /// cached — use [`X86::set_sys`] for that.
    ///
    /// On a core whose reset is still owed — a new one — the RESET sequence
    /// will overwrite this on the first step; see
    /// [`complete_reset`](X86::complete_reset).
    pub fn set_regs(&self, regs: Regs) {
        let mut session = self.session.lock();
        session.state.regs = regs;
        session.state.regs.eflags = Regs::normalise_flags(self.cfg, regs.eflags);
        if !session.state.sys.protected() {
            for index in 0..isa::seg::COUNT as u8 {
                let selector = session.state.regs.segment(index);
                let entry = session.state.sys.seg_mut(index);
                entry.selector = selector;
                entry.base = u64::from(selector) << 4;
            }
        }
        session.state.queue.flush();
    }

    /// The system registers: the segment descriptor caches, the descriptor
    /// table registers, and `CR0`-`CR3`.
    #[must_use]
    pub fn sys(&self) -> prot::Sys {
        self.session.lock().state.sys
    }

    /// Overwrite the system registers.
    ///
    /// The translation-lookaside buffer is flushed with them: it is derived
    /// from `CR3` and the page tables, and keeping stale entries across a
    /// wholesale replacement of the system state is exactly the bug the buffer
    /// exists to hide.
    ///
    /// Like [`set_regs`](X86::set_regs), overwritten by a RESET sequence that
    /// is still owed; see [`complete_reset`](X86::complete_reset).
    pub fn set_sys(&self, sys: prot::Sys) {
        let mut session = self.session.lock();
        session.state.sys = sys;
        session.state.tlb.flush();
        session.state.queue.flush();
    }

    /// The x87 unit: the register stack, the three words, and the pointers.
    #[must_use]
    pub fn x87(&self) -> fpu::X87 {
        self.session.lock().state.x87
    }

    /// Overwrite the x87 unit.
    ///
    /// The tag word comes across as given rather than being recomputed from
    /// the registers: `FRSTOR` can legitimately leave the two disagreeing, and
    /// a setter that quietly agreed with itself would be unable to reproduce
    /// that.
    pub fn set_x87(&self, x87: fpu::X87) {
        self.session.lock().state.x87 = x87;
    }

    /// The SSE registers and `MXCSR`.
    #[must_use]
    pub fn sse(&self) -> fpu::Sse {
        self.session.lock().state.sse
    }

    /// Overwrite the SSE registers and `MXCSR`.
    pub fn set_sse(&self, sse: fpu::Sse) {
        self.session.lock().state.sse = sse;
    }

    /// Read one register by name. A 16-bit view returns its low half.
    #[must_use]
    pub fn reg(&self, reg: Reg) -> u64 {
        reg.get(&self.session.lock().state.regs)
    }

    /// Write one register by name.
    pub fn set_reg(&self, reg: Reg, value: u64) {
        let mut session = self.session.lock();
        reg.set(&mut session.state.regs, value);
        if matches!(reg, Reg::Eflags | Reg::Flags) {
            let value = session.state.regs.eflags;
            session.state.regs.eflags = Regs::normalise_flags(self.cfg, value);
        }
        if matches!(reg, Reg::Cs | Reg::Eip | Reg::Ip) {
            if reg == Reg::Cs && !session.state.sys.protected() {
                let selector = session.state.regs.cs;
                let entry = session.state.sys.seg_mut(isa::seg::CS);
                entry.selector = selector;
                entry.base = u64::from(selector) << 4;
            }
            session.state.queue.flush();
        }
    }

    /// Clock cycles elapsed since power-on — the charge side of the
    /// time-stamp counter, which [`tsc`](X86::tsc) is the guest's side of.
    ///
    /// Four per bus cycle plus the manual's internal execution figures. This
    /// is documented timing rather than measured timing: the bus interface
    /// unit's prefetching is not overlapped with execution here, so a count
    /// taken over a long run is an upper bound rather than the number a
    /// logic analyser would show. The module documentation says why that
    /// trade was made.
    ///
    /// *Elapsed*, not executed: a processor halted by `HLT`, waiting for a
    /// Start-Up or held in INIT is charged the rest of its budget by
    /// [`run_budget`](X86::run_budget), because the counter of the part this
    /// core reports itself as "increments at a constant rate" whatever state
    /// the processor is in (*Intel SDM* vol. 3B §17.17, and §17.17.1 for the
    /// invariant TSC this core answers `CPUID.80000007H:EDX[8]` with).
    #[must_use]
    pub fn cycles(&self) -> u64 {
        self.session.lock().state.cycles
    }

    /// The time-stamp counter as the guest reads it: where this processor
    /// stands in its clock domain.
    ///
    /// [`cycles`](X86::cycles) less the overrun the scheduler has not handed
    /// out yet ([`cycle_debt`](X86::cycle_debt)) — `exec::State::tsc` says why
    /// the two are different numbers and why a guest comparing two processors
    /// needs this one. They differ by at most one instruction, and never at a
    /// round boundary.
    ///
    /// With a counter source attached ([`attach_tsc`](X86::attach_tsc)) it
    /// is the source's count plus this core's offset instead.
    #[must_use]
    pub fn tsc(&self) -> u64 {
        let session = self.session.lock();
        if let Some(source) = &session.state.tsc_source {
            return source.ticks().wrapping_add(session.state.tsc_offset);
        }
        let bias = Self::counter_bias(&session);
        session.state.tsc(bias)
    }

    /// What this core's clock domain adds to its charge count to make the
    /// counter, between steps — [`Position::counter_bias`] with nothing
    /// charged since the last one.
    fn counter_bias(session: &Session) -> u64 {
        session
            .position
            .as_ref()
            .map_or(0, |at| at.counter_bias(0, session.state.debt))
    }

    /// Overwrite the counter — which is to say, overwrite `IA32_TSC`.
    ///
    /// **This is a time-stamp counter setter, not a performance counter's.**
    /// [`tsc`](X86::tsc) is what `RDTSC` reads on this core
    /// (`prot::Exec::rdmsr`, [`msr::TSC`](prot::msr::TSC)), so it is the one
    /// piece of architectural state that a second engine can hand over: what a
    /// hypervisor reports for `IA32_TSC` and what this core reports for it are
    /// the same *quantity* even though they advance at different *rates*.
    /// The `rsemu-accel` crate's `state` module is the caller, and its
    /// `restore_into_vcpu` is the other direction.
    ///
    /// Nothing else in this core reads the absolute value: [`step`](X86::step)
    /// and [`run`](X86::run) report the cycles they charged as a delta, so the
    /// scheduler's accounting is untouched by a jump here. A guest's own
    /// timekeeping is not — see the module documentation of the
    /// `rsemu-accel` crate's `state` module for what an engine switch does to
    /// a calibrated TSC.
    ///
    /// The value lands where [`tsc`](X86::tsc) will read it back, not on the
    /// raw charge count: a hand-over that arrived while this core carried an
    /// overrun would otherwise move the guest's counter by that overrun
    /// (`exec::State::set_tsc`).
    ///
    /// With a counter source attached ([`attach_tsc`](X86::attach_tsc)) this
    /// is a `WRMSR` to `IA32_TSC` made from outside: it sets this core's
    /// offset from the source, so the core reads `cycles` next and the
    /// source and its other cores do not move.
    pub fn set_cycles(&self, cycles: u64) {
        let mut session = self.session.lock();
        if let Some(source) = &session.state.tsc_source {
            let offset = cycles.wrapping_sub(source.ticks());
            session.state.tsc_offset = offset;
            return;
        }
        let bias = Self::counter_bias(&session);
        session.state.set_tsc(cycles, bias);
    }

    /// Have `RDTSC`, `RDTSCP` and `IA32_TIME_STAMP_COUNTER` read `source`
    /// instead of this core's own count — the same `source` on every core of
    /// a machine is one counter for all of them, advancing at whatever rate
    /// the embedder gave it.
    ///
    /// The [`tsc`] module has the contract: what a source is, what a write
    /// to the counter does once one is attached, what a reset and a snapshot
    /// do, and why none of it reaches a core that was not given one. In
    /// short: the core reads the source exactly from here on (any offset an
    /// earlier write left is dropped), under every engine; a write moves
    /// this core alone; and the source is wiring, which no snapshot carries.
    ///
    /// For an embedder that drives its cores itself. Under rsemu's scheduler
    /// the cores on one crystal already share a counter, deterministically,
    /// and attaching a source there replaces that with the source's.
    ///
    /// ```
    /// # #[cfg(target_has_atomic = "64")] {
    /// use rsemu_core::sched::HostClock;
    /// use rsemu_cpu_x86::{ClockTsc, Config, X86};
    /// use std::sync::Arc;
    /// use std::sync::atomic::{AtomicU64, Ordering};
    ///
    /// // The embedder's clock: here one it steps itself, so the run is
    /// // deterministic. A host that wants real time hands in
    /// // `rsemu_core::host::clock::MonotonicClock` instead.
    /// #[derive(Debug, Default)]
    /// struct Virtual(AtomicU64);
    /// impl HostClock for Virtual {
    ///     fn monotonic_nanos(&self) -> u64 {
    ///         self.0.load(Ordering::Relaxed)
    ///     }
    /// }
    ///
    /// let clock = Arc::new(Virtual::default());
    /// let tsc = Arc::new(ClockTsc::new(clock.clone(), 3_000_000_000));
    /// let (a, b) = (X86::new(Config::X86_64), X86::new(Config::X86_64));
    /// a.attach_tsc(tsc.clone());
    /// b.attach_tsc(tsc.clone());
    ///
    /// clock.0.store(1_000_000, Ordering::Relaxed); // one millisecond
    /// assert_eq!(a.tsc(), 3_000_000);
    /// assert_eq!(b.tsc(), 3_000_000);
    /// // What a clock page publishes as its base: one instant, not two.
    /// assert_eq!(tsc.ticks_at(1_000_000), 3_000_000);
    /// # }
    /// ```
    pub fn attach_tsc(&self, source: Arc<dyn TscSource>) {
        let mut session = self.session.lock();
        session.state.tsc_offset = 0;
        session.state.tsc_source = Some(source);
    }

    /// Take the counter source away again, and hand it back.
    ///
    /// The core counts for itself from here, starting at the value its
    /// guest could last have read — the source's count plus this core's
    /// offset — so the counter does not step at the change.
    pub fn detach_tsc(&self) -> Option<Arc<dyn TscSource>> {
        let mut session = self.session.lock();
        let source = session.state.tsc_source.take()?;
        let now = source.ticks().wrapping_add(session.state.tsc_offset);
        session.state.tsc_offset = 0;
        let bias = Self::counter_bias(&session);
        session.state.set_tsc(now, bias);
        Some(source)
    }

    /// Whether a `HLT` has stopped the core.
    ///
    /// A halted 8086 restarts on any interrupt, so this is not the terminal
    /// state a `JAM` is on a 6502 — but a scheduler still has to notice it
    /// rather than spin, because [`step`](X86::step) charges nothing while
    /// it holds.
    #[must_use]
    pub fn is_halted(&self) -> bool {
        self.session.lock().state.halted
    }

    /// Whether a reset sequence is still owed.
    #[must_use]
    pub fn reset_pending(&self) -> bool {
        self.session.lock().state.reset_pending
    }

    /// The prefetch queue's current contents, oldest byte first.
    ///
    /// Exposed because it is genuinely observable on an 8088 — the queue
    /// status lines are pins — and because the conformance corpus specifies
    /// it as part of a vector's initial state.
    #[must_use]
    pub fn prefetch_queue(&self) -> Vec<u8> {
        self.session.lock().state.queue.contents()
    }

    /// Install a prefetch queue, as if the bus interface unit had already
    /// fetched these bytes from `CS:IP` onwards.
    ///
    /// # Errors
    ///
    /// If more bytes are supplied than the part's queue holds.
    pub fn set_prefetch_queue(&self, bytes: &[u8]) -> Result<()> {
        let mut session = self.session.lock();
        session.state.queue.install(bytes).map_err(|()| {
            Error::Property(alloc::format!(
                "the {} prefetch queue holds {} bytes, not {}",
                self.cfg.variant,
                self.cfg.variant.queue_bytes(),
                bytes.len()
            ))
        })
    }

    /// How many accesses an address space refused, and where the last one was.
    ///
    /// The 8086 has no bus-error input, so a refused access cannot raise an
    /// exception: a read returns whatever was last on the data bus, which is
    /// what an unterminated bus does. This counter is how that becomes visible
    /// instead of silent — a machine whose memory map has a hole will show it
    /// climbing.
    #[must_use]
    pub fn bus_faults(&self) -> (u64, u64) {
        let s = self.session.lock();
        (s.state.faults, s.state.last_fault)
    }

    /// Drive the `INTR` pin. Level-sensitive: it is taken while asserted and
    /// `IF` is set.
    ///
    /// `asserted` is the logical level, not the pin's polarity; inverting a
    /// real signal belongs to whatever models the wire.
    pub fn set_intr(&self, asserted: bool) {
        self.lines.set_intr(asserted);
    }

    /// Whether `INTR` is currently asserted.
    #[must_use]
    pub fn intr_asserted(&self) -> bool {
        self.lines.intr_asserted()
    }

    /// Set the vector the next `INTR` acknowledge will read.
    ///
    /// A PC's 8259A drives this onto the data bus during the second `INTA`
    /// cycle. Setting it before asserting `INTR` is the whole handshake as far
    /// as the CPU is concerned.
    pub fn set_intr_vector(&self, vector: u8) {
        self.lines.set_intr_vector(vector);
    }

    /// The vector the next acknowledge would read.
    #[must_use]
    pub fn intr_vector(&self) -> u8 {
        self.lines.intr_vector()
    }

    /// Drive the NMI pin. Edge-sensitive: a rising edge latches, and the latch
    /// survives until the interrupt is taken.
    pub fn set_nmi(&self, asserted: bool) {
        self.lines.set_nmi(asserted);
    }

    /// A complete NMI pulse, for a caller that does not model the pin's level.
    pub fn pulse_nmi(&self) {
        self.lines.set_nmi(true);
        self.lines.set_nmi(false);
    }

    /// Whether an NMI edge is latched and not yet serviced.
    #[must_use]
    pub fn nmi_pending(&self) -> bool {
        self.lines.nmi_pending()
    }

    /// Whether the next instruction runs with interrupts inhibited.
    ///
    /// Set for exactly one instruction after `MOV SS,x` and `POP SS`, so that
    /// the `SS:SP` pair can be reloaded without an interrupt landing on the
    /// half-changed stack. On an 8086 the shadow covers NMI as well as
    /// `INTR`, which later parts changed.
    #[must_use]
    pub fn interrupt_shadow(&self) -> bool {
        self.session.lock().state.int_shadow
    }

    /// Put the core into — or out of — that shadow.
    ///
    /// **The setter exists for one caller and it is worth naming.** A
    /// hypervisor holds this bit too, in the VMCS's *interruptibility state*
    /// or the VMCB's `INT_STATE`, and `KVM_GET_VCPU_EVENTS` is the only
    /// request that reports it — no register does, because it is not a
    /// register. Without a way to write it back, a processor whose state
    /// crossed from silicon to the interpreter arrived with the shadow gone
    /// and took an interrupt one instruction early, on the half-loaded
    /// `SS:SP` the shadow exists to protect.
    /// The `rsemu-accel` crate's `state` module is that caller.
    ///
    /// Not something a guest instruction should reach: `STI`, `MOV SS` and
    /// `POP SS` set it for themselves, and `step` clears it.
    pub fn set_interrupt_shadow(&self, shadowed: bool) {
        self.session.lock().state.int_shadow = shadowed;
    }

    /// Request a reset sequence without changing any register.
    ///
    /// The sequence runs on the next [`step`](X86::step): a reset is a
    /// signal, not a method call.
    pub fn request_reset(&self) {
        self.session.lock().state.reset_pending = true;
    }

    /// Whether the `reset` pin has latched a request the core has not run yet.
    ///
    /// Distinct from [`reset_pending`](X86::reset_pending), which is the
    /// *execution state*: the pin's latch lives outside the execution lock and
    /// is folded into that state by the next [`step`](X86::step). A board test
    /// watching a `RESET` pulse arrive is watching this one.
    #[must_use]
    pub fn reset_requested(&self) -> bool {
        self.lines.reset.load(Ordering::Acquire)
    }

    /// Request an INIT, without changing any register.
    ///
    /// The lesser of the two restarts (SDM Vol 3A Table 9-1): the sequence runs
    /// on the next [`step`](X86::step), and what it leaves behind is a
    /// processor in the **wait-for-SIPI** state rather than one fetching from
    /// the reset vector. Nothing but a Start-Up leaves that state — see
    /// [`start_up`](X86::start_up) — which is exactly the difference between an
    /// INIT and a `RESET` and the reason a second processor needs both.
    pub fn request_init(&self) {
        self.lines.request_init();
    }

    /// Deliver a Start-Up naming `page`.
    ///
    /// The processor leaves wait-for-SIPI and begins executing at
    /// `CS:IP = page << 8 : 0` — a real-mode segment whose base is
    /// `page << 12`, so physical `000PP000H` (*MultiProcessor Specification*
    /// v1.4 §B.4, Intel SDM Vol 3A §8.4.3).
    ///
    /// Latched rather than applied: a Start-Up is a message that arrives from
    /// inside whatever device sent it — on a real board, from inside a store
    /// the *other* processor issued — so it lands in an atomic outside the
    /// execution lock and the next step folds it in (§4.7).
    ///
    /// A Start-Up to a processor that is not waiting for one is ignored, which
    /// is why the specification's algorithm sends two and does not care that
    /// the second is redundant.
    pub fn start_up(&self, page: u8) {
        self.lines.request_startup(page);
    }

    /// Whether the core is halted awaiting a Start-Up.
    ///
    /// Distinct from [`is_halted`](X86::is_halted): a `HLT` is left by any
    /// interrupt, and this is left by nothing but a Start-Up. An `INTR` or an
    /// `NMI` arriving here stays pending rather than being taken.
    #[must_use]
    pub fn is_waiting_for_startup(&self) -> bool {
        self.session.lock().state.wait_for_sipi
    }

    /// Whether an INIT sequence has been latched and not yet run.
    #[must_use]
    pub fn init_requested(&self) -> bool {
        self.lines.init_latched()
    }

    /// Whether the `INIT` line is asserted, from a pin or from this core's own
    /// interrupt controller.
    ///
    /// While it is, the processor is held in reset and charges no cycles.
    #[must_use]
    pub fn init_held(&self) -> bool {
        self.lines.init_held()
    }

    /// Run the `INTR` acknowledge cycle now and report the vector.
    ///
    /// This is exactly what the core does when it takes a maskable interrupt,
    /// exposed because it is the half of the handshake nothing else can
    /// observe: whatever drives `INTR` answers with a vector *and* moves the
    /// request from pending to in service. It has side effects on that
    /// controller, so it is for a monitor or a test standing in for the
    /// processor, not for polling.
    pub fn acknowledge(&self) -> u8 {
        self.lines.acknowledge()
    }

    /// Execute one reset sequence, interrupt sequence, or instruction.
    ///
    /// Returns the clock cycles charged: zero if the core is halted with no
    /// interrupt pending, or has no address space, which the caller must treat
    /// as "stop", not "retry".
    ///
    /// An [exit](ExitingCore) this step produced is dropped, with the core
    /// left at its resume point; [`step_to_exit`](X86::step_to_exit) is the
    /// same step that reports it.
    pub fn step(&self) -> u64 {
        self.step_to_exit().0
    }

    /// Execute one reset sequence, interrupt sequence, or instruction, and
    /// report the [`Exit`] it produced, if the host's mask asked for one.
    ///
    /// A host breakpoint stops *before* its instruction, so that step charges
    /// nothing: `(0, Some(exit))` is a stop, where `(0, None)` is a core with
    /// nothing to do.
    pub fn step_to_exit(&self) -> (u64, Option<Exit>) {
        let (used, exit, _) = self.interpret(0);
        (used, exit)
    }

    /// Interpret instructions until `remaining` clocks have been charged, and
    /// at least one — so `interpret(0)` is exactly one step.
    ///
    /// # What is held across the run, and why that is the same machine
    ///
    /// One acquisition of the session lock and one [`Exec`] serve every
    /// instruction of the run, where each used to take its own. Taking the
    /// lock, splitting the session, folding the bind-time requester into a
    /// [`Config`] and building an `Exec` — a copy of the register file and a
    /// cleared page list among its fields — came to about two hundred host
    /// instructions per guest instruction, on a core whose commonest
    /// instruction needs fewer than that to execute.
    ///
    /// Each thing the per-step path did between two instructions is still
    /// done between two instructions:
    ///
    /// * **The reset latch** is read before every step, as it was. It is an
    ///   atomic outside the lock, so reading it under the lock is the same
    ///   read; it is loaded before it is swapped, for the reason
    ///   [`Lines::take_init_request`] gives.
    /// * **The local controller** is asked with *no* lock held, which is what
    ///   [`LocalController::take_startup`] is promised, so it cannot be asked
    ///   from inside the run. What can be read from inside it is the
    ///   controller's [`Notice`]: one that is clear says an ask would repeat
    ///   the last answer, and the run goes on; one that is up ends the run
    ///   after the instruction that found it, and the caller's loop comes
    ///   straight back in through the ask at the top of this function. That
    ///   is the boundary the per-instruction ask was made at
    ///   ([`Lines::intc_wants_poll`]). A controller that made no such promise
    ///   ([`LocalController::watch`]) always wants asking, so its core still
    ///   runs one instruction per acquisition, as every such core used to.
    /// * **The published position** is [`Position::origin`] plus what this
    ///   `Exec` has charged ([`Exec::publish_position`]), and one `Exec` over
    ///   the run accumulates the charge the origin used to be advanced by
    ///   after every step — the same sum, the way `engine::advance` has always
    ///   carried it across a chain of blocks.
    /// * **Per-step bookkeeping** — the effective address, the page list, the
    ///   `CR2` a host-taken fault restores — is reset by [`Exec::rearm`].
    ///
    /// The run ends where the callers' loops would have ended it: at the
    /// first instruction that takes the charge to `remaining`, at an
    /// [`Exit`], and at a step that charged nothing — whose zero the *next*
    /// call reports, with nothing charged before it, so a caller reads *stop*
    /// exactly where it did.
    ///
    /// `remaining` can move in while the run is under way: an access that
    /// reached a lazily-advanced device which now has an event inside the
    /// budget lowers it to that event (`Exec::settle`), and the run then ends
    /// at the first instruction that takes the charge there. The third number
    /// returned is the allowance as it ended, counted from the start of this
    /// call, for the caller to lower its own to.
    ///
    /// What does change is who waits: a thread asking this core for its
    /// registers mid-run now waits for the run rather than for an instruction,
    /// as it already did under either translating engine.
    fn interpret(&self, remaining: u64) -> (u64, Option<Exit>, u64) {
        // Ask this core's own interrupt controller what it has, **before** the
        // execution lock is taken: it takes its own, and it may drive this
        // core's `INTR` pin back while it is answering (§4.7). One relaxed load
        // when no such controller is wired, which is every machine in the tree
        // but one with a local APIC.
        self.lines.poll_intc();
        // Read once, where it always was: a board with no local controller
        // then pays one register test per instruction for the question below
        // rather than a load.
        let has_intc = self.lines.has_local_controller();
        let cfg = self.config();
        let mut session = self.session.lock();
        let Session {
            state,
            memory,
            io,
            position,
            #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
            jit,
            host,
            observe,
            access_stop: _,
            restored_latches: _,
        } = &mut *session;
        // Before the space is asked for, so a pulse on a core with no address
        // space yet is still folded into its state rather than left latched.
        if self.lines.take_reset_request() {
            state.reset_pending = true;
        }
        // Borrowed out of the session, not cloned: the lock is held for the
        // whole run, so neither space can be detached underneath it, and a
        // clone here was two reference-count round trips -- four locked
        // read-modify-writes -- per guest instruction.
        let Some(memory) = memory.as_deref() else {
            return (0, None, remaining);
        };
        // A translation cache has to hear what each interpreted instruction
        // wrote before the next block runs, so a core that owns one is
        // stepped singly and drained after the step.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        let single = jit.is_some();
        #[cfg(not(all(feature = "cpu-x86-lift", feature = "jit")))]
        let single = false;
        // Keep the pure decode cache outside the mutable state for the
        // whole budget, so an instruction can borrow its decode in place.
        let mut decoded = ::core::mem::take(&mut state.decoded);
        let mut exec = Exec::new(state, memory, io.as_deref(), &cfg, &self.lines)
            .with_position(position.as_ref())
            .with_host(host)
            .with_watch(observe.as_deref_mut());
        exec.room = remaining;
        let exit = loop {
            // The `reset` pin latches outside the lock; this is where the
            // latch becomes execution state, and it happens before the step so
            // a pulse is honoured at the very next instruction boundary.
            if self.lines.take_reset_request() {
                exec.state.reset_pending = true;
            }
            let before = exec.used;
            exec.step(&mut decoded);
            let exit = exec.exit.take();
            if exit.is_some() || single || exec.used == before || exec.used >= exec.room {
                break exit;
            }
            // The controller has something, or cannot say that it has not:
            // leave, so the next instruction is preceded by an ask made with
            // this lock released. Read after the step and never before the
            // first, which the ask above has just covered -- so a notice that
            // went up during that ask costs one instruction's delay exactly
            // as an INIT that arrived during it always did.
            if has_intc && self.lines.intc_wants_poll() {
                break exit;
            }
            exec.rearm();
        };
        exec.state.decoded = decoded;
        // What was interpreted, handed to the block cache. A core whose blocks
        // were invalidated only by `advance` would serve a stale one to
        // anything that mixes this entry point with the run loop -- a monitor
        // stepping, a test driving the core by hand.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = jit.as_mut() {
            jit.note_writes(&mut exec);
        }
        let (used, room) = (exec.used, exec.room);
        if let Some(position) = position {
            position.origin = position.origin.wrapping_add(used);
        }
        (used, exit, room)
    }

    /// Advance the core by one *unit of the configured engine*: one
    /// instruction under [`Engine::Interp`], one chain of translated blocks --
    /// or one instruction, where a block would be wrong -- under either JIT
    /// engine.
    ///
    /// `remaining` is what is left of the caller's budget, and it is not
    /// advisory: a block that spends it leaves at its next guest instruction
    /// boundary, so the core stops where an interpreted core would stop and
    /// carries the same `State::debt`. See `engine`'s module documentation for
    /// why that matters as far as the machine's state hash.
    ///
    /// The third number is what is left of `remaining` once the unit's
    /// accesses have had their say, counted from the start of this call:
    /// lower than `remaining` when one moved the end of the budget in
    /// (`Exec::settle`).
    #[allow(unused_variables)]
    fn advance(&self, remaining: u64) -> (u64, Option<Exit>, u64) {
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if self.engine.translates() {
            self.lines.poll_intc();
            let reset = self.lines.take_reset_request();
            let cfg = self.config();
            let mut session = self.session.lock();
            session.state.reset_pending |= reset;
            if session.jit.is_none() {
                session.jit = Some(Box::new(engine::Jit::new(self.engine == Engine::JitHost)));
            }
            // The compiled fast path's shadow, attached to this core's *own*
            // translation buffer so the two evict together
            // (`paging::Tlb::attach_shadow`). It is asked for here rather than
            // at construction because it needs the address space, which
            // arrives with a bind, and only the engine that reads it asks for
            // it at all.
            if !session.state.tlb.has_shadow()
                && session.jit.as_ref().is_some_and(|jit| jit.wants_shadow())
                && let Some(space) = session.memory.clone()
            {
                session.state.tlb.attach_shadow(space);
            }
            let Session {
                state,
                memory,
                io,
                position,
                jit,
                host,
                observe,
                access_stop: _,
                restored_latches: _,
            } = &mut *session;
            let Some(memory) = memory.clone() else {
                return (0, None, remaining);
            };
            let io = io.clone();
            let jit = jit.as_mut().expect("just installed");
            let (used, exit, room) = engine::advance(
                jit,
                state,
                &memory,
                io.as_deref(),
                &cfg,
                &self.lines,
                position.as_ref(),
                host,
                observe.as_deref_mut(),
                remaining,
            );
            if let Some(position) = position {
                position.origin = position.origin.wrapping_add(used);
            }
            return (used, exit, room);
        }
        self.interpret(remaining)
    }

    /// Execute until at least `budget` cycles have been charged.
    ///
    /// Returns the cycles actually used, which overshoots by at most one
    /// instruction — an 8086 cannot be stopped mid-instruction, and pretending
    /// otherwise is how a scheduler ends up with a CPU in an impossible state.
    /// Stops early if the core halts.
    ///
    /// [`run_budget`](X86::run_budget) is the same loop with the overshoot
    /// carried forward instead, which is what the scheduler needs.
    pub fn run(&self, budget: u64) -> u64 {
        // No scheduler grant is in force here — this entry point carries no
        // overshoot into a next round and reports what it charged — so the
        // counter is read with no ceiling on it (`exec::Position::ceiling`).
        if let Some(position) = self.session.lock().position.as_mut() {
            position.ceiling = u64::MAX;
        }
        let mut used = 0;
        while used < budget {
            let n = self.advance(budget - used).0;
            if n == 0 {
                break;
            }
            used += n;
        }
        used
    }

    /// Execute for at most `ticks`, carrying any overshoot into the next call.
    ///
    /// The scheduler hands out a budget and refuses a report larger than it, so
    /// the instruction that ran past the end is paid for by the *following*
    /// budget through `State::debt` — which keeps the core's cycle count exact
    /// while never letting its clock domain run ahead of the timeline.
    ///
    /// A halted core, one waiting for a Start-Up, one that has shut down on a
    /// triple fault, or one with no address space consumes the whole budget —
    /// it has to, or the scheduler never reaches the timer that would wake it
    /// — and its **time-stamp counter is charged the part it did not execute**
    /// (*Intel SDM* vol. 3B §17.17.1): one addition per round, never a spin.
    ///
    /// The budget can end short of `ticks`, at an event a device took on while
    /// the core ran. A round's end is fixed before the core runs, from the
    /// events the board's lazily-advanced devices have then, and a write that
    /// arms a timer — an 8254 count, an HPET comparator, a local APIC initial
    /// count — gives a device an event the round was not bounded by, which
    /// used to be delivered where the round ended. Every bus access now asks
    /// the scheduler whether it moved the end of the budget in
    /// (`Exec::settle`, `core::sched::TickCursor::settle`): the core stops at
    /// the first instruction boundary at or past the event, a halted one waits
    /// only that far, the lowered allowance is reported as consumed and the
    /// overrun carried as debt, and the scheduler ends the round there.
    /// `tests/x86_counter_resolution.rs` has the reproduction, on every
    /// engine.
    pub fn run_budget(&self, ticks: u64) -> u64 {
        let owed = {
            let mut session = self.session.lock();
            let owed = session.state.debt;
            // Re-anchor the published position on the scheduler's count for
            // this core's domain, plus the cycles this core has already
            // executed beyond it. Every call, so neither a `HLT` that consumed
            // a budget charging nothing nor a guest's `WRMSR` to the TSC can
            // leave it anywhere but where the scheduler measures from
            // (`exec::Position`). The same lock the debt is read under: this is
            // once per round, not once per instruction.
            if let Some(position) = session.position.as_mut() {
                let anchor = position.cursor.anchor();
                position.origin = anchor.wrapping_add(owed);
                // And where the grant ends, which is what the guest's
                // time-stamp counter is read through for the length of it
                // (`exec::Position::ceiling`, `exec::State::tsc`): the
                // instruction that overruns the budget charges past it, and
                // the counter holds here while it does, because the scheduler
                // has told every other processor on the crystal that this one
                // stopped where the round did.
                position.ceiling = anchor.wrapping_add(ticks);
                // And what every access of this call asks whether it moved
                // the end of the budget in (`Exec::settle`): once a call, as
                // the anchor is taken.
                position.stops = position.cursor.stops();
            }
            owed
        };
        if owed >= ticks {
            // The last instruction was longer than this whole budget: charge
            // the budget against the debt and execute nothing.
            let mut session = self.session.lock();
            session.state.debt = owed - ticks;
            Self::drop_stops(&mut session);
            return ticks;
        }
        let mut allowance = ticks - owed;
        let mut used = 0u64;
        while used < allowance {
            let (n, exit, room) = self.advance(allowance - used);
            // A write that started a timer: the device's new event is where
            // this budget now ends, and from here on it is an end like any
            // other — the first instruction boundary at or past it stops the
            // loop, under every engine, and the overrun is carried as debt.
            allowance = allowance.min(used.saturating_add(room));
            // An access observer asked the core to stop
            // (`core::exec::observe`, "Stopping a core the machine runs"):
            // the instruction is complete, and this is where `run_to_exit`
            // would have returned the exit. Here it is kept for
            // `Device::take_access_stop`, the scheduling round is told to
            // end on this instruction, and nothing more is executed — the
            // budget ends here, short or with the overrun carried, exactly
            // as it ends at an event an access moved in. Every other exit
            // is dropped, as it always was: nothing asked this entry point
            // for it. With no watch attached there is no such exit, and
            // this is one test of a `None`.
            if let Some(exit) = exit
                && exit.reason == ExitReason::WATCH
            {
                used += n;
                allowance = allowance.min(used);
                self.access_stopped(exit);
                break;
            }
            if n == 0 {
                // Halted with nothing pending, waiting for a Start-Up, held in
                // INIT, shut down, or no address space. Either way retrying
                // would spin — but the budget is still consumed, or the
                // scheduler never advances past a `HLT` waiting for the timer
                // that would wake it.
                //
                // **And the time-stamp counter goes on counting through it.**
                // The counter is read off this charge count, and the processor
                // stands at the end of this budget whether it executed to it
                // or waited for it, so the rest of the allowance is charged to
                // the counter in one addition rather than one idle clock at a
                // time: *Intel SDM* Vol 3B §17.17 gives this part's family (06H,
                // model 0FH) a TSC that "increments at a constant rate", and
                // §17.17.1 a TSC that "will run at a constant rate in all ACPI
                // P-, C-. and T-states" — `HLT` is C1. Table 9-1 of Vol 3A has
                // INIT leave the counter "unchanged", which is a counter that
                // runs on through wait-for-SIPI rather than one frozen by it;
                // a processor started half a second into a boot would
                // otherwise read a TSC half a second behind its neighbour's.
                //
                // Nothing here is the *published* position in the sense that
                // could move a device: a guest's `WRMSR` or an accel hand-over
                // moves the counter and not the position, and the budget
                // reported is `ticks` as before. The position does move,
                // because the processor really is at the end of this budget,
                // and the two are kept in step so that
                // `exec::Position::counter_bias` measures the counter against
                // where this core stands rather than where it stopped
                // executing — the next call re-anchors it either way, but
                // `X86::tsc` and `X86::set_cycles` read it between rounds.
                let mut session = self.session.lock();
                // Never negative: the allowance moves in no further than
                // where the core stood when an access moved it.
                let idle = allowance - used;
                session.state.debt = 0;
                session.state.cycles = session.state.cycles.wrapping_add(idle);
                if let Some(position) = session.position.as_mut() {
                    position.origin = position.origin.wrapping_add(idle);
                }
                Self::drop_stops(&mut session);
                // `ticks`, unless an access moved the end of the budget in.
                return owed + allowance;
            }
            used += n;
        }
        let mut session = self.session.lock();
        session.state.debt = used - allowance;
        Self::drop_stops(&mut session);
        // `ticks`, unless an access moved the end of the budget in: then the
        // lowered allowance, which the scheduler ends the round on.
        owed + allowance
    }

    /// Keep the `WATCH` exit a scheduled run ended on, and end this core's
    /// turn at the instruction it names.
    ///
    /// The position is the one the core would publish now: `advance` has
    /// already moved it past the instruction. A core no scheduler wired a
    /// cursor into has no round to end, and just returns short.
    #[cold]
    #[inline(never)]
    fn access_stopped(&self, exit: Exit) {
        let mut session = self.session.lock();
        session.access_stop = Some(exit);
        if let Some(position) = session.position.as_ref() {
            // Whatever it answers, nothing more is executed in this call.
            let _ = position.cursor.end_turn(position.origin);
        }
    }

    /// Let go of the round's stop view as a `run_budget` call returns: it
    /// answers for that round alone (`core::sched::TickCursor::stops`).
    fn drop_stops(session: &mut Session) {
        if let Some(position) = session.position.as_mut() {
            position.stops = None;
        }
    }

    /// Clocks owed to the next budget — see [`run_budget`](X86::run_budget).
    #[must_use]
    pub fn cycle_debt(&self) -> u64 {
        self.session.lock().state.debt
    }

    /// Run until `ticks` are consumed or something in the
    /// [exit mask](ExitingCore::set_exit_mask) happens —
    /// [`ExitingCore::run_to_exit`] in this core's own currency.
    ///
    /// The same accounting as [`run_budget`](X86::run_budget): the
    /// instruction that overruns the budget carries its overshoot into the
    /// next call as debt, so a sequence of these calls charges exactly what
    /// one long one would. An exit returns at once with what was consumed up
    /// to and including the instruction that exited.
    ///
    /// A core with nothing to do — halted with no interrupt pending, held in
    /// INIT, shut down — returns early **without** consuming the rest, which
    /// [`ExitingCore::run_to_exit`] allows and a host stepping a thread wants:
    /// it is not waiting for a timer that only the scheduler would reach. With
    /// [`ExitReason::HALT`] in the mask a halted core is an exit instead, and
    /// with [`ExitReason::SHUTDOWN`] so is a triple-faulted one.
    pub fn run_to_exit_ticks(&self, ticks: u64) -> Run {
        let owed = {
            let mut session = self.session.lock();
            // No scheduler grant is in force here, for the reason `run` gives.
            if let Some(position) = session.position.as_mut() {
                position.ceiling = u64::MAX;
            }
            session.state.debt
        };
        if owed >= ticks {
            self.session.lock().state.debt = owed - ticks;
            return Run::completed(Consumed::new(ticks));
        }
        let allowance = ticks - owed;
        let mut used = 0u64;
        while used < allowance {
            let (n, exit, _) = self.advance(allowance - used);
            used += n;
            let exit = match exit {
                Some(exit) => Some(exit),
                None if n == 0 => self.idle_exit(),
                None => None,
            };
            if let Some(exit) = exit {
                let total = owed + used;
                self.session.lock().state.debt = total.saturating_sub(ticks);
                return Run::exited(Consumed::new(total.min(ticks)), exit);
            }
            if n == 0 {
                self.session.lock().state.debt = 0;
                return Run::completed(Consumed::new(owed + used));
            }
        }
        self.session.lock().state.debt = used - allowance;
        Run::completed(Consumed::new(ticks))
    }

    /// The exit a core with nothing to do reports, if the mask asks for one.
    ///
    /// A halt handed to the host is the host's to wait out, so reporting one
    /// takes the core out of it — exactly as a `HLT` executed under the mask
    /// never enters it — and resuming runs the instruction after the `HLT`.
    fn idle_exit(&self) -> Option<Exit> {
        let mut session = self.session.lock();
        let mask = session.host.mask;
        let state = &mut session.state;
        let rip = state.regs.rip;
        if state.shutdown {
            return mask
                .contains(ExitReason::SHUTDOWN)
                .then(|| Exit::new(ExitReason::SHUTDOWN, rip, 0));
        }
        if state.halted && !state.wait_for_sipi && mask.contains(ExitReason::HALT) {
            state.halted = false;
            return Some(Exit::new(ExitReason::HALT, rip, 0));
        }
        None
    }

    /// Which `INT n` vectors leave the core as [`ExitReason::SYSCALL`] when
    /// the mask has it.
    #[must_use]
    pub fn syscall_vectors(&self) -> VectorSet {
        self.session.lock().host.vectors
    }

    /// Choose which `INT n` vectors leave the core as
    /// [`ExitReason::SYSCALL`] — `0x80` for a Linux guest, `0x21` for DOS,
    /// `0x2E` for NT.
    ///
    /// A method rather than a [`Config`] field, because it is the same kind of
    /// thing as the exit mask: host configuration that a consumer changes
    /// while the core lives — a DOS extender's guest switches personalities —
    /// and that a snapshot does not carry. It does nothing until
    /// [`ExitReason::SYSCALL`] is in the mask; a vector outside the set goes
    /// through the guest's interrupt table as before. `SYSCALL` and `SYSENTER`
    /// need no entry here: with the reason in the mask they always exit.
    pub fn set_syscall_vectors(&self, vectors: VectorSet) {
        self.session.lock().host.vectors = vectors;
    }

    /// Whether a `SYSCALL` that exits still writes `RCX` and `R11`; see
    /// [`set_syscall_exit_writes`](X86::set_syscall_exit_writes).
    #[must_use]
    pub fn syscall_exit_writes(&self) -> bool {
        self.session.lock().host.syscall_writes
    }

    /// Have a `SYSCALL` that leaves the core as [`ExitReason::SYSCALL`] still
    /// make its two register writes: `RCX` the address of the next
    /// instruction and `R11` the flags, as the instruction does on its way to
    /// a kernel (*Intel SDM* volume 2, `SYSCALL`, "Operation").
    ///
    /// Off by default, which is the exit `docs/cpu/x86.md` describes: nothing
    /// architectural changes and the host sees the registers the guest had.
    /// A host standing in for a Linux kernel turns it on, because the kernel
    /// it replaces is entered with those two registers already written — they
    /// are the return address and flags its `SYSRET` and a `ptrace`
    /// reader rely on, and a guest's own code may read them back after the
    /// call. Nothing else of the instruction happens either way: no `LSTAR`,
    /// `CS`, `SS` or `RFLAGS` mask. `SYSENTER` and `INT n` have no such
    /// writes and are unaffected. Host configuration, like the mask: not in a
    /// snapshot and not cleared by a reset.
    pub fn set_syscall_exit_writes(&self, on: bool) {
        self.session.lock().host.syscall_writes = on;
    }

    /// What `CPUID` would answer for `leaf` and `subleaf` right now, as
    /// `[EAX, EBX, ECX, EDX]`, without executing it or touching the register
    /// file.
    ///
    /// The same words the instruction loads — assembled from this core's
    /// [`Features`], with the live parts (`OSXSAVE`, the XSAVE area sizes
    /// `XCR0` decides, `NX` under `IA32_MISC_ENABLE`) read from the current
    /// state — so a host computing `AT_HWCAP`, `/proc/cpuinfo` or a
    /// hypervisor's `CPUID` table describes exactly the core the guest runs
    /// on. All zeros on a part without `CPUID`.
    #[must_use]
    pub fn cpuid(&self, leaf: u32, subleaf: u32) -> [u32; 4] {
        if !self.cfg.features.extras_486 {
            return [0; 4];
        }
        let apic = self.lines.has_local_controller();
        let session = self.session.lock();
        exec::cpuid_leaf(&self.cfg, &session.state, apic, leaf, subleaf)
    }

    /// The core's processor state as a **standard-format XSAVE area**, for
    /// the components `rfbm` names — bit 0 the x87 unit, bit 1 the `XMM`
    /// registers, bit 2 the `YMM` upper halves.
    ///
    /// What a kernel's `XSAVE64` would write into a zeroed area, built from
    /// the same register reads the instruction makes: 512 bytes of the
    /// `FXSAVE` image, the 64-byte header with `XSTATE_BV` saying which
    /// components are not in their initial state, then the extended
    /// components at their `CPUID` leaf `0Dh` offsets. The returned buffer is
    /// as long as the largest area this part supports (`CPUID.(0Dh,0):ECX`),
    /// so a component outside `rfbm` is present as zeros with its
    /// `XSTATE_BV` bit clear.
    ///
    /// `rfbm` is masked with what the part supports and **not** with `XCR0`:
    /// a host building a signal frame passes the guest's `XCR0` itself. On a
    /// part with long mode the image is the 64-bit form — sixteen `XMM`
    /// registers, eight-byte x87 instruction and data pointers — and on one
    /// without it the 32-bit form with selectors. On a part without XSAVE
    /// only the legacy region is filled, which is `FXSAVE`'s image.
    #[must_use]
    pub fn xsave_area(&self, rfbm: u64) -> Vec<u8> {
        let features = self.xsave_features();
        let session = self.session.lock();
        xsave::image(features, &session.state, rfbm)
    }

    /// Load the components `rfbm` names from an XSAVE area — the converse of
    /// [`xsave_area`](X86::xsave_area), with `XRSTOR`'s rules.
    ///
    /// Either format, as `XCOMP_BV[63]` says: the standard one
    /// [`xsave_area`](X86::xsave_area) and `XSAVE` write, or the compacted
    /// one `XSAVEC` writes (*Intel SDM* volume 1 §13.8.1, §13.8.2). A
    /// component whose `XSTATE_BV` bit is clear goes to its initial
    /// configuration rather than being read, as does one a compacted area
    /// does not lay out; `MXCSR` is loaded whenever the SSE or AVX component
    /// is requested from a standard area, and with the SSE component's state
    /// alone from a compacted one; and the area is checked whole before
    /// anything changes, so a refused one leaves the core as it was. `rfbm`
    /// is masked as for `xsave_area`.
    ///
    /// # Errors
    ///
    /// [`Error::State`] if the area is shorter than the requested components
    /// need, names a component this part does not have, has a reserved header
    /// byte set, has a reserved bit set in an `MXCSR` it would load, or is
    /// compacted with an `XSTATE_BV` bit its `XCOMP_BV` lacks — each of which
    /// `XRSTOR` refuses with `#GP` — or is compacted on a part without XSAVE,
    /// which has no compacted form to read.
    pub fn xrstor_area(&self, area: &[u8], rfbm: u64) -> Result<()> {
        let features = self.xsave_features();
        let compaction = self.cfg.features.xsave;
        let mut session = self.session.lock();
        let mut state = session.state.clone();
        xsave::restore(features, &mut state, area, rfbm, compaction).map_err(|why| {
            Error::State(alloc::format!(
                "not an XSAVE area this core restores: {why:?}"
            ))
        })?;
        session.state.x87 = state.x87;
        session.state.sse = state.sse;
        Ok(())
    }

    /// The features the two XSAVE-area methods describe the state with: this
    /// part's, with the XSAVE feature set assumed for a part with `FXSR` and
    /// not XSAVE, whose area is then the legacy region alone.
    fn xsave_features(&self) -> Features {
        let mut features = self.cfg.features;
        if !features.xsave && features.fxsr {
            features.xsave = true;
            features.avx = false;
        }
        features
    }

    /// Seed the generator `RDRAND` and `RDSEED` draw from, and start it over.
    ///
    /// A core built from a machine description is seeded at realize from its
    /// `seed` property mixed with its instance path (`core::rand::derive_seed`),
    /// so two cores on one board draw different streams; one built with
    /// [`X86::new`] starts from zero. A host that builds its own core and
    /// wants a different stream says so here. The seed is configuration and
    /// is not in a snapshot; how far the stream has got is.
    pub fn set_random_seed(&self, seed: u64) {
        self.session.lock().state.seed_random(seed, 0);
    }

    /// Arm an execution breakpoint on one **linear** address (issue #36).
    ///
    /// An instruction that *starts* there stops the core before it executes,
    /// as [`ExitReason::BREAKPOINT`] with [`Exit::pc`] its `RIP`, `len` zero
    /// (nothing was decoded) and [`Exit::address`] the linear address — the
    /// one that differs from `RIP` when `CS` has a base, as a Win16 segment
    /// does. Nothing is written to guest memory and nothing about the guest
    /// changes: no fetch, no cycles, no `DR6`.
    ///
    /// A host breakpoint fires **whatever the exit mask says**: arming one is
    /// the request. The mask's [`ExitReason::BREAKPOINT`] governs the guest's
    /// own `INT3` and `ICEBP`, which are a different question — a debugger can
    /// leave those to the guest and still stop at its own addresses.
    ///
    /// Resuming executes the instruction once and stops on the next visit;
    /// `Exec::host_breakpoint` documents that rule. Under a translating engine
    /// the core still stops on exactly this instruction: arming flushes the
    /// translation cache, and no block is lifted across an armed address.
    ///
    /// Breakpoints are consulted by [`step_to_exit`](X86::step_to_exit),
    /// [`run_to_exit_ticks`](X86::run_to_exit_ticks) and
    /// [`ExitingCore::run_to_exit`]. Driven by the machine scheduler instead,
    /// a core standing on one simply makes no progress until it is disarmed.
    pub fn add_breakpoint(&self, linear: u64) {
        self.arm(|host| host.add((linear, linear)));
    }

    /// Arm every linear address in `range` — an instruction starting anywhere
    /// in it stops the core, which is how a host intercepts calls into a
    /// window of thunks. An empty range arms nothing.
    pub fn add_breakpoint_range(&self, range: Range<u64>) {
        if let Some(pair) = HostExits::pair(range) {
            self.arm(|host| host.add(pair));
        }
    }

    /// Disarm a breakpoint armed by [`add_breakpoint`](X86::add_breakpoint).
    /// Returns whether one was armed there.
    pub fn remove_breakpoint(&self, linear: u64) -> bool {
        self.arm(|host| host.remove((linear, linear)))
    }

    /// Disarm a range armed by [`add_breakpoint_range`](X86::add_breakpoint_range),
    /// named exactly as it was armed. Returns whether one was.
    pub fn remove_breakpoint_range(&self, range: Range<u64>) -> bool {
        match HostExits::pair(range) {
            Some(pair) => self.arm(|host| host.remove(pair)),
            None => false,
        }
    }

    /// Disarm every breakpoint.
    pub fn clear_breakpoints(&self) {
        self.arm(HostExits::clear);
    }

    /// The armed breakpoints, as ranges of linear addresses, in address order.
    #[must_use]
    pub fn breakpoints(&self) -> Vec<Range<u64>> {
        self.session.lock().host.list()
    }

    /// Change the breakpoint list, and throw away every translation that could
    /// run across the change.
    ///
    /// A block lifted before a breakpoint was armed may cover its address, and
    /// one lifted while it was armed stops short of it; both are wrong after
    /// the change, so the cache goes. Arming is rare beside executing, and a
    /// flush is the answer that cannot be subtly wrong.
    fn arm<T>(&self, change: impl FnOnce(&mut HostExits) -> T) -> T {
        let mut session = self.session.lock();
        let out = change(&mut session.host);
        if !session.host.has_breaks() {
            // Nothing left to resume through.
            session.state.break_resume = None;
        }
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        out
    }

    /// Publish this core's position into `cursor` as it runs.
    ///
    /// A runnable reports what it consumed only when its `run` call returns,
    /// so without this the clock forest stands where the round began for the
    /// whole of it — and every lazily advanced device on the board, the 8254,
    /// the HPET, the ACPI power-management timer and the local APIC's timer
    /// among them, is caught up to the round boundary and no further. A guest
    /// latching the 8254 twice a few dozen cycles apart read the same count,
    /// and then a jump of a whole millisecond. With a cursor, every access
    /// that reaches a device first says which cycle it is on
    /// (`Exec::publish_position`), and the device is read or caught up there.
    ///
    /// Called once, by the machine layer, for every runnable device. The
    /// exit flag the cursor also carries is not consulted: a stop reaches
    /// this core at the end of its budget, which is legitimate
    /// ([`SafePoint`](rsemu_core::sched::SafePoint)) and unchanged.
    pub fn attach_cursor(&self, cursor: &TickCursor) {
        // This core ends a budget at an event a device takes on while it runs
        // (`run_budget`, `Exec::settle`), so the scheduler builds it the means
        // to ask.
        cursor.stop_at_new_events();
        self.session.lock().position = Some(Position {
            cursor: cursor.clone(),
            origin: cursor.anchor(),
            ceiling: u64::MAX,
            stops: None,
        });
    }

    /// Where a **linear** address lives, as a debugger asks it.
    ///
    /// Linear, not virtual-with-a-segment: on this family the debugger's
    /// address has already had segmentation applied — gdb's i386 target works
    /// in the flat space its descriptors describe — and paging is the only
    /// translation left to do. A caller holding a `CS:EIP` pair adds the
    /// segment's cached base first, which is what
    /// [`disassemble`](X86::disassemble) does.
    ///
    /// Side-effect free by construction, not by care: the walk sets no
    /// accessed or dirty bit, does not consult or fill the TLB, does not latch
    /// `CR2`, charges no cycles, and reads both descriptors with
    /// [`MemAttrs::DEBUG`]. It is permission-free as well — it answers where
    /// the page is, not whether an access would be allowed — so a debugger can
    /// be shown a user page while the core is in ring 0.
    ///
    /// [`DebugTranslation::Identity`] when paging is off, which is a different
    /// fact from [`DebugTranslation::Unmapped`]: the first is a processor with
    /// nothing to translate, the second is a listing that has run off the end
    /// of a mapped page.
    #[must_use]
    pub fn translate_debug(&self, linear: u64) -> DebugTranslation {
        let Some(space) = self.space() else {
            return DebugTranslation::Identity;
        };
        let sys = self.session.lock().state.sys;
        paging::debug_translate(&sys, self.cfg.features, &space, linear)
    }

    /// Disassemble `count` instructions starting at the current `CS:EIP`,
    /// reading guest memory with debug attributes.
    ///
    /// Debug attributes are the point: a monitor listing the code around `EIP`
    /// must not pop a FIFO or clear a status bit on the way (`ROADMAP.md`
    /// §15, invariant 5).
    ///
    /// Reads go through the code segment's **cached base**, so a listing in
    /// protected mode shows the instructions the processor would fetch rather
    /// than the ones at `selector << 4`, and then through
    /// [`translate_debug`](X86::translate_debug), so a listing of a *paged*
    /// guest shows its code rather than whatever physical memory happens to
    /// sit at the same number. A byte the tables do not map reads as `None`
    /// and the decoder reports the instruction truncated, which is the honest
    /// answer for a listing that has run off the end of a page.
    #[must_use]
    pub fn disassemble(&self, cs: u16, eip: u64, count: usize) -> Vec<disasm::Disassembled> {
        let Some(space) = self.space() else {
            return Vec::new();
        };
        let (base, bits, legacy, sys) = {
            let session = self.session.lock();
            let seg = session.state.sys.seg(isa::seg::CS);
            let legacy = !self.cfg.variant.is_32bit();
            let base = if seg.selector == cs {
                seg.base
            } else {
                u64::from(cs) << 4
            };
            // The listing is decoded at the width the processor would
            // fetch at, which in long mode is the code segment's `L` bit
            // rather than its `D` bit.
            let bits = if legacy {
                isa::Bits::B16
            } else if self.cfg.features.long && session.state.sys.long_mode() && seg.long() {
                isa::Bits::B64
            } else if seg.big() {
                isa::Bits::B32
            } else {
                isa::Bits::B16
            };
            (base, bits, legacy, session.state.sys)
        };
        let map = self.cfg.variant.map();
        let features = self.cfg.features;
        disasm::disassemble_run_as(map, bits, cs, eip, count, |addr| {
            // Segmentation first, then paging: that is the order the address
            // unit works in, and doing only the first is what used to make a
            // listing of a paged guest show whatever physical memory sat at
            // the same number.
            let linear = if legacy {
                base.wrapping_add(addr) & 0xf_ffff
            } else if matches!(bits, isa::Bits::B64) {
                base.wrapping_add(addr)
            } else {
                // Where `Exec::fetch_at` would fetch from: thirty-two bits.
                prot::linear32(base, addr)
            };
            let addr = paging::debug_translate(&sys, features, &space, linear).phys(linear)?;
            space
                .read(addr, Width::U8, MemAttrs::DEBUG)
                .ok()
                .map(|v| v as u8)
        })
    }
}

/// The `cpu.x86` device class.
///
/// Defaults to an 80486 because that is the part a firmware image expects: a
/// machine that asks for "an x86" and gets an 8088 fails on the first `CPUID`.
/// The 8086 and 8088 are reachable by name, and [`I8086_CLASS`] keeps the
/// older class name working with its own default.
pub static CLASS: DeviceClass = DeviceClass {
    name: "cpu.x86",
    // 4: the register file widened to sixty-four bits and the chunk gained the
    //    long-mode block — `CR4`, `EFER`, the segment-base MSRs and `R8`-`R15`.
    // 5: the floating-point block — the eight x87 registers with the control,
    //    status and tag words and the environment pointers, then the sixteen
    //    `XMM` registers and `MXCSR`.
    // 6: the multiprocessor block — the wait-for-SIPI state, the two `INIT`
    //    levels, the INIT latch and the Start-Up page.
    // 7: `IA32_MISC_ENABLE`, whose execute-disable lock decides what `CPUID`
    //    reports about `NX` and is therefore guest-visible state.
    // 8: the memory-type range registers — `IA32_MTRR_DEF_TYPE`, the eight
    //    variable base/mask pairs and the eleven fixed ranges. Guest-visible
    //    because a guest reads back what it wrote, and appended, so every
    //    offset below it is unchanged.
    // 9: `XCR0`, appended. Guest-visible through `XGETBV` and through the
    //    size `CPUID` leaf `0Dh` reports.
    // 10: bits 255:128 of the sixteen `YMM` registers, appended.
    // 11: `IA32_TSC_AUX`, the debug-exception conditions held over an
    //     interrupt shadow, and how far the `RDRAND` stream has drawn,
    //     appended.
    version: 11,
    summary: "Intel x86 CPU core: 8086/8088 real mode, 80386/80486 protected mode, or x86-64",
    properties: &[
        PropertySpec {
            name: "variant",
            kind: ValueKind::Str,
            required: false,
            summary: "\"8086\", \"8088\", \"80386\", \"80486\" (the default) or \"x86-64\"",
        },
        PropertySpec {
            name: "level",
            kind: ValueKind::Str,
            required: false,
            summary: "with variant \"x86-64\": the micro-architecture level, \"v1\" (the \
                      baseline, the default) or \"v2\" (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, \
                      CMPXCHG16B and LAHF/SAHF in 64-bit mode) or \"v3\" (v2 plus XSAVE, AVX, AVX2, \
                      FMA, F16C, BMI1, BMI2, LZCNT and MOVBE); the overrides below apply on top",
        },
        PropertySpec {
            name: "cpuid",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CPUID, BSWAP, XADD, CMPXCHG, INVLPG and CR0.WP",
        },
        PropertySpec {
            name: "cr4",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CR4 exists, which every extension below needs a bit in",
        },
        PropertySpec {
            name: "msr",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDMSR, WRMSR, RDTSC and the model-specific registers",
        },
        PropertySpec {
            name: "mtrr",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the memory-type range registers and CPUID's MTRR bit",
        },
        PropertySpec {
            name: "pae",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: physical address extension and the three-level walk",
        },
        PropertySpec {
            name: "long",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: long mode, REX, and four-level paging",
        },
        PropertySpec {
            name: "nx",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: EFER.NXE and the no-execute page bit",
        },
        PropertySpec {
            name: "syscall",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: SYSCALL and SYSRET",
        },
        PropertySpec {
            name: "cmov",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the integer conditional moves",
        },
        PropertySpec {
            name: "pse",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CR4.PSE and 4 MiB pages in a two-level walk",
        },
        PropertySpec {
            name: "pge",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CR4.PGE and the global-page bit",
        },
        PropertySpec {
            name: "fpu",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the on-die x87 unit (a 486SX is a 486 with this off)",
        },
        PropertySpec {
            name: "cx8",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CMPXCHG8B (CMPXCHG16B is cx16)",
        },
        PropertySpec {
            name: "fxsr",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: FXSAVE/FXRSTOR and CR4.OSFXSR",
        },
        PropertySpec {
            name: "sse",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the XMM registers, MXCSR and the single-precision SIMD",
        },
        PropertySpec {
            name: "sse2",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the double-precision and packed-integer SIMD",
        },
        PropertySpec {
            name: "xsave",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: XSAVE/XRSTOR, XGETBV/XSETBV, XCR0 and CR4.OSXSAVE",
        },
        PropertySpec {
            name: "avx",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: AVX — the VEX encoding and the YMM registers \
                      (needs xsave and sse42)",
        },
        PropertySpec {
            name: "avx2",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: AVX2 — 256-bit integer SIMD, permutes, gathers (needs avx)",
        },
        PropertySpec {
            name: "fma",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: FMA — the fused multiply-adds (needs avx)",
        },
        PropertySpec {
            name: "f16c",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: F16C — half-precision conversions (needs avx)",
        },
        PropertySpec {
            name: "clflush",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CLFLUSH and CPUID's CLFSH bit and line size",
        },
        PropertySpec {
            name: "clflushopt",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CLFLUSHOPT (needs clflush)",
        },
        PropertySpec {
            name: "clwb",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CLWB (needs clflush)",
        },
        PropertySpec {
            name: "fsgsbase",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDFSBASE, RDGSBASE, WRFSBASE, WRGSBASE and \
                      CR4.FSGSBASE (needs long)",
        },
        PropertySpec {
            name: "rdtscp",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDTSCP and IA32_TSC_AUX (needs long and msr)",
        },
        PropertySpec {
            name: "rdrand",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDRAND, from a seeded deterministic generator",
        },
        PropertySpec {
            name: "rdseed",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDSEED, from the same generator as RDRAND",
        },
        PropertySpec {
            name: "rdpid",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: RDPID, IA32_TSC_AUX unprivileged (needs rdtscp)",
        },
        PropertySpec {
            name: "seed",
            kind: ValueKind::Uint,
            required: false,
            summary: "the RDRAND/RDSEED generator's seed, mixed with the instance path \
                      (default 0)",
        },
        PropertySpec {
            name: "tsc-hz",
            kind: ValueKind::Uint,
            required: false,
            summary: "the time-stamp counter's rate in Hz, which is the core's clock-domain \
                      rate; reported in CPUID leaves 15h and 16h (default 0: not reported)",
        },
        PropertySpec {
            name: "mmx",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: the MM registers, aliased onto the x87 unit",
        },
        PropertySpec {
            name: "sse3",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: SSE3's horizontal arithmetic, duplicating loads, \
                      LDDQU and FISTTP",
        },
        PropertySpec {
            name: "ssse3",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: supplemental SSE3, on MM and XMM registers",
        },
        PropertySpec {
            name: "sse41",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: SSE4.1",
        },
        PropertySpec {
            name: "sse42",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: SSE4.2, CRC32 included",
        },
        PropertySpec {
            name: "popcnt",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: POPCNT",
        },
        PropertySpec {
            name: "cx16",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: CMPXCHG16B",
        },
        PropertySpec {
            name: "lahf_lm",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: LAHF and SAHF in 64-bit mode",
        },
        PropertySpec {
            name: "lzcnt",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: LZCNT (without it, F3 0F BD is BSR)",
        },
        PropertySpec {
            name: "movbe",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: MOVBE",
        },
        PropertySpec {
            name: "bmi1",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: BMI1 — ANDN, BEXTR, BLSI, BLSMSK, BLSR, TZCNT \
                      (without it, F3 0F BC is BSF)",
        },
        PropertySpec {
            name: "bmi2",
            kind: ValueKind::Bool,
            required: false,
            summary: "override the preset: BMI2 — BZHI, MULX, PDEP, PEXT, RORX, SARX, SHLX, SHRX",
        },
        PropertySpec {
            name: "model",
            kind: ValueKind::Str,
            required: false,
            summary: "accepted as a synonym for \"variant\", which this class used to be called",
        },
        PropertySpec {
            name: "engine",
            kind: ValueKind::Str,
            required: false,
            summary: "which execution engine: `interp`, `jit` (the translation runtime), \
                      or `jit-host` (the same, with the host code generator). Both JIT \
                      values need `cpu-x86-lift` and `jit`",
        },
        PropertySpec {
            name: "iospace",
            kind: ValueKind::Str,
            required: false,
            summary: "the name of the separate address space IN and OUT reach",
        },
    ],
    construct: |props| {
        Ok(Box::new(X86::from_props_defaulting(
            props,
            Variant::I80486,
        )?))
    },
};

/// The `cpu.i8086` device class: the same core, defaulting to an 8088.
///
/// Kept as its own name so a machine description written against the 16-bit
/// core keeps meaning what it meant. A build links one core either way.
pub static I8086_CLASS: DeviceClass = DeviceClass {
    name: "cpu.i8086",
    version: 6,
    summary: "Intel 8086 / 8088 16-bit CPU core, real mode, hardware-checked interpreter",
    properties: CLASS.properties,
    construct: |props| {
        Ok(Box::new(
            X86::from_props_defaulting(props, Variant::I8088)?.as_i8086(),
        ))
    },
};

/// Register the x86 core with a
/// [`Catalog`](rsemu_core::machine::Catalog), under the family key `cpu-x86`: its
/// classes, bindings, schemas and snapshot migrations (`docs/split/design.md`
/// §2.1). A second call is a no-op.
///
/// # Errors
///
/// If another family already claimed one of the classes or migration steps.
pub fn register(c: &mut rsemu_core::machine::Catalog) -> rsemu_core::Result<()> {
    c.versioned_family("cpu-x86", crate::VERSION, |c| {
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        c.add_trace_hook(trace::HOOK);
        // The narrow view first: it is what a lookup with no instance to
        // look at answers with (`core::debug::for_class`).
        c.add_gdb_arch(&gdb::I386);
        c.add_gdb_arch(&gdb::AMD64);
        c.add_gdb_arch(&gdb::I8086);
        c.add_classes(register_classes, bind, schemas())?;
        migrations(c.migrations_mut())
    })
}

/// Add this core's classes to a registry.
///
/// Registration is explicit per feature rather than link-time magic
/// (`ROADMAP.md` §4.4), so the machine assembly layer calls this from its own
/// `#[cfg(feature = "cpu-x86")]` arm.
///
/// # Errors
///
/// If something already claimed either name.
pub fn register_classes(reg: &mut Registry) -> Result<()> {
    reg.add(&CLASS)?;
    reg.add(&I8086_CLASS)
}

/// The steps that carry an older `cpu.x86` chunk to this one.
///
/// Both hops so far only *appended*, which is why they can be written
/// faithfully rather than reconstructed: the old body is the new body's
/// prefix, byte for byte, and each step adds what the field it introduced
/// holds on a part that never touched it.
///
/// - **v8 → v9**, the XSAVE feature set: `XCR0`, at its reset value of 1
///   (x87 enabled, nothing else — *Intel SDM* volume 1 §13.3). A v8 snapshot
///   came from a build with no `XSETBV`, so nothing could have changed it.
/// - **v9 → v10**, AVX: the sixteen `YMM` upper halves, zero. A v9 build had
///   no VEX encoding, so no instruction could have written them.
/// - **v10 → v11**: `IA32_TSC_AUX`, zero (its reset value, and a v10 build
///   had no `WRMSR` of it); no debug trap held over a shadow, which a v10
///   build dropped rather than held; and no `RDRAND` draws, which a v10
///   build could not make.
///
/// `cpu.i8086` shares the encoding but is not bumped alongside, as it was
/// not for the `MTRR` appends before these; it has no step here.
///
/// # Errors
///
/// If a step is already registered for this class.
pub fn migrations(migrations: &mut rsemu_core::state::Migrations) -> Result<()> {
    migrations.register(CLASS.name, 8, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        out.write_u64(prot::xcr0::X87)
    })?;
    migrations.register(CLASS.name, 9, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        for _ in 0..32 {
            out.write_u64(0)?;
        }
        Ok(())
    })?;
    migrations.register(CLASS.name, 10, |r, out| {
        let body = r.take(r.remaining())?;
        out.extend_from_slice(body);
        out.write_u64(0)?;
        out.write_u32(0)?;
        out.write_u64(0)
    })
}

impl Device for X86 {
    fn diagnostics(&self) -> Vec<rsemu_core::Diagnostic> {
        use rsemu_core::Diagnostic;
        let session = self.session.lock();
        let state = &session.state;
        let mut fields = alloc::vec![
            Diagnostic::new("cycles", state.cycles),
            Diagnostic::new("cycle_debt", state.debt),
            Diagnostic::new("halted", state.halted),
            Diagnostic::new("shutdown", state.shutdown),
            Diagnostic::new("wait_for_sipi", state.wait_for_sipi),
            Diagnostic::new("bus_faults", state.faults),
        ];
        if state.faults != 0 {
            fields.push(Diagnostic::new(
                "last_bus_fault",
                format_args!("{:#x}", state.last_fault),
            ));
        }
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_ref() {
            let stats = jit.stats();
            fields.extend([
                Diagnostic::new("jit_blocks", stats.blocks),
                Diagnostic::new("jit_compiled", stats.compiled),
                Diagnostic::new("jit_chained", stats.chained),
                Diagnostic::new("jit_translated", stats.translated),
                Diagnostic::new("jit_invalidated", stats.invalidated),
                Diagnostic::new("jit_retired", stats.retired),
                Diagnostic::new("jit_interpreted", stats.interpreted),
                Diagnostic::new("jit_fast_loads", stats.fast_loads),
                Diagnostic::new("jit_fast_stores", stats.fast_stores),
            ]);
        }
        fields
    }

    fn class(&self) -> &'static DeviceClass {
        self.class
    }

    fn exceptions(&self) -> Option<Vec<rsemu_core::trace::ExceptionCount>> {
        Some(self.lines.event_report())
    }

    /// The debug surface's route to the page unit: how a gdb `m` packet
    /// naming an address in a paged guest reaches the right physical one.
    ///
    /// The address is taken as **linear** — segmentation has already been
    /// applied by whoever asked — so this is exactly
    /// [`translate_debug`](X86::translate_debug). It is no longer narrowed to
    /// 32 bits: a long-mode guest's linear address really is 48 significant
    /// bits sign-extended to 64, and truncating one would report `Unmapped`
    /// for every kernel address, which are all above the boundary.
    fn debug_translate(&self, va: u64) -> DebugTranslation {
        self.translate_debug(va)
    }

    fn realize(&self, ctx: &mut RealizeCtx<'_>) -> Result<()> {
        // Nothing outward. A CPU with no address space cannot fetch, but
        // realize runs *before* the machine binds one — that check belongs to
        // `Instance::bind`, which is where the space arrives.
        //
        // The one thing only realize knows is this core's path, which is what
        // makes its `RDRAND` stream its own rather than every sibling's
        // (`core::rand`'s contract, point 3).
        let seed = rsemu_core::rand::derive_seed(self.seed, ctx.path());
        self.session.lock().state.seed_random(seed, 0);
        Ok(())
    }

    fn sink(&self, port: &str, sources: &[WireId]) -> Option<SinkPin> {
        // The fan-in can only be built now: it is told its sources at
        // construction and no `WireId` existed when this core was made. It is
        // not decoration on this board — `A20` and `RESET` each have two
        // drivers on an AT, the keyboard controller and the chipset's fast
        // port, and a pin that only remembered "somebody said high" would drop
        // the line when either of them said low.
        let which = match port {
            "intr" => Input::Intr,
            "nmi" => Input::Nmi,
            "reset" => Input::Reset,
            // No `INIT` pin on a 16-bit part: it arrived with the parts that
            // could be a second processor. A machine file naming one on an 8088
            // is a wiring error and is told so, rather than being given a pin
            // that does nothing.
            "init" if self.cfg.variant.is_32bit() => Input::Init,
            "a20" => Input::A20,
            _ => return None,
        };
        if which == Input::A20 {
            self.lines.wire_a20();
        }
        // No `wire_init` beside that: `INIT` needs no such note. A fresh net
        // sits low and `INIT` is asserted high, so a pin nobody has driven yet
        // reads as de-asserted — which is what a processor nobody is holding in
        // reset wants, and it is the *net's* answer rather than this core's
        // guess. The A20 gate needed the opposite treatment for the opposite
        // reason, and `Device::reset` says why.
        let pin = Arc::new(InputPin::new(Arc::clone(&self.lines), which, sources));
        self.pins.lock().push((port.to_string(), Arc::clone(&pin)));
        Some(SinkPin { sink: pin, line: 0 })
    }

    fn attach_int_ack(&self, port: &str, ack: Weak<dyn IntAck>) {
        // Only `INTR` has an acknowledge cycle: `NMI` is vectored through entry
        // 2 by the architecture and nothing drives a vector for it.
        if port == "intr" {
            self.lines.attach_ack(ack);
        }
    }

    /// This core's *own* interrupt controller — a local APIC — offered on the
    /// pin it drives.
    ///
    /// `intr` and `nmi` both, because a local APIC drives both of them and the
    /// machine offers the peer on whichever net it was wired along; a board
    /// that wires only `nmi` should still be able to start this processor.
    /// Attaching the same controller twice is harmless: there is one slot.
    fn attach_local_controller(&self, port: &str, peer: Weak<dyn LocalController>) {
        if matches!(port, "intr" | "nmi") {
            self.lines.attach_intc(peer);
        }
    }

    fn is_runnable(&self) -> bool {
        true
    }

    fn run(&self, budget: Budget) -> Consumed {
        Consumed::new(self.run_budget(budget.ticks))
    }

    fn attach_cursor(&self, cursor: TickCursor) {
        X86::attach_cursor(self, &cursor);
    }

    fn access_watch_kinds(&self) -> AccessKinds {
        ExitingCore::observable_accesses(self)
    }

    fn attach_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        ExitingCore::set_access_watch(self, watch)
    }

    fn take_access_stop(&self) -> Option<Exit> {
        self.session.lock().access_stop.take()
    }

    fn reset(&self, kind: ResetKind) {
        let mut session = self.session.lock();
        // Derived state, and a reset is one of the two events that invalidates
        // all of it: RAM is about to be zeroed under a cold reset, and the
        // bytes every cached block was lifted from go with it.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        if kind.is_power_on() {
            // The generator's seed is configuration and survives; its
            // position goes back to the start, so that a reset-and-rerun
            // draws the same numbers (`core::rand`).
            let seed = session.state.rng.seed();
            let mut fresh = State::new(self.cfg.variant);
            fresh.rewire(&mut session.state);
            session.state = fresh;
            session.state.seed_random(seed, 0);
        } else {
            // A warm reset is a pulse on the RESET pin, and on an 8086 that is
            // not subtle: the sequence loads CS:IP itself, so what survives is
            // only the general registers.
            session.state.reset_pending = true;
            session.state.halted = false;
            session.state.int_shadow = false;
            session.state.queue.flush();
        }
        drop(session);
        if kind.is_power_on() {
            self.lines.restore((false, false, false, 0));
            // **The A20 mask is deliberately not touched here.** The gate is
            // not in the processor — it is a chipset AND gate on the address
            // bus, modelled here only because rsemu has nothing between an
            // initiator and its space — so a `RESET` on the processor does not
            // move it. Driving it shut from here was inventing a level for an
            // input pin, and the machine could not correct it: a driver
            // re-announcing the level it was already at is not a change, and
            // `Wire::set` delivers changes. The result was an AT whose 8042
            // held the gate open while the core masked bit 20 anyway, so the
            // reset vector at `0xfffffff0` was fetched from `0xffeffff0`,
            // which decodes to nothing. Whatever the net says, the pin says.
            //
            // A board with no gate wired keeps `u32::MAX` from construction,
            // which is bit 20 permanently connected — the right answer for a
            // machine that has no such chip.
        } else {
            // The input *levels* belong to whatever drives them, not to the
            // CPU — clearing them here would make a reset lie about the
            // machine. The edge latch is internal, so it goes.
            self.lines.clear_nmi_latch();
        }
        // The sequence the machine just asked for is the one the pin owed.
        self.lines.take_reset_request();
        // And it outranks an INIT, which is a *lesser* restart: a processor
        // that has just been reset is not owed the sequence that would have put
        // it back where reset already put it. The two latches are internal, so
        // they go; the `INIT` **level** does not, for exactly the reason the
        // A20 comment above gives — whatever drives that net still drives it,
        // and a core that cleared it here would start executing while the board
        // was still holding it in reset.
        self.lines.take_init_request();
        self.lines.take_startup();
    }

    /// The snapshot layout.
    ///
    /// The **first sixty-four bytes are gdb's i386 core register block**, in
    /// its order and at its widths: eight general registers, `EIP`, `EFLAGS`,
    /// then `CS`, `SS`, `DS`, `ES`, `FS`, `GS` as doublewords. That is not a
    /// coincidence — `cpu::x86::gdb` indexes straight into this prefix, and
    /// making the layouts agree removes a translation step that could drift.
    ///
    /// After the prefix come the hidden descriptor caches, which are
    /// architectural state and not derivable from the selectors
    /// ([`prot`]'s module documentation says why), the descriptor table
    /// registers, the control and debug registers, and the interrupt pins.
    /// The translation-lookaside buffer is **not** written: it is a cache of
    /// the page tables and is rebuilt on demand.
    ///
    /// The **long-mode block** comes last, and it comes last on purpose: the
    /// sixteen 64-bit general registers, `RIP`, `CR4`, `EFER` and the four
    /// segment-base and `SYSCALL` model-specific registers. Appending rather
    /// than widening the gdb prefix in place keeps `cpu::x86::gdb`'s
    /// indexing into the first sixty-four bytes valid, and the whole of the
    /// register file is still written exactly once — the prefix holds each
    /// register's low half and this block replaces it with the full width.
    fn save(&self, w: &mut ChunkWriter<'_>) -> Result<()> {
        // Fold the `reset` pin's latch in first. It is not a field of its own
        // in the chunk: `reset_pending` is where it was always going, and a
        // snapshot taken between an assertion and the next step would otherwise
        // lose the reset entirely.
        let reset = self.lines.take_reset_request();
        let state = {
            let mut session = self.session.lock();
            session.state.reset_pending |= reset;
            session.state.clone()
        };
        for reg in Reg::ALL {
            w.write_u32(reg.get(&state.regs) as u32)?;
        }
        w.write_u64(state.cycles)?;
        for index in 0..isa::seg::COUNT as u8 {
            let s = state.sys.seg(index);
            w.write_u16(s.selector)?;
            w.write_u64(s.base)?;
            w.write_u32(s.limit)?;
            w.write_u32(s.ar)?;
        }
        for s in [state.sys.ldtr, state.sys.task] {
            w.write_u16(s.selector)?;
            w.write_u64(s.base)?;
            w.write_u32(s.limit)?;
            w.write_u32(s.ar)?;
        }
        for t in [state.sys.gdtr, state.sys.idtr] {
            w.write_u64(t.base)?;
            w.write_u32(t.limit)?;
        }
        w.write_u32(state.sys.cr0)?;
        w.write_u64(state.sys.cr2)?;
        w.write_u64(state.sys.cr3)?;
        for value in state.sys.dr {
            w.write_u64(value)?;
        }
        for value in state.sys.test {
            w.write_u32(value)?;
        }
        w.write_bool(state.halted)?;
        w.write_bool(state.shutdown)?;
        w.write_bool(state.reset_pending)?;
        w.write_bool(state.int_shadow)?;
        w.write_u8(state.open_bus)?;
        w.write_u64(state.faults)?;
        w.write_u64(state.last_fault)?;
        let queue = state.queue.contents();
        w.write_u8(queue.len() as u8)?;
        for byte in queue {
            w.write_u8(byte)?;
        }
        w.write_u64(state.debt)?;
        let (intr, nmi_level, nmi_latch, vector) = self.lines.snapshot();
        w.write_bool(intr)?;
        w.write_bool(nmi_level)?;
        w.write_bool(nmi_latch)?;
        w.write_u8(vector)?;
        // The A20 gate is an input level, and a restored machine whose gate was
        // closed must still have it closed — the chipset that drives it is not
        // going to announce again until the next realize sweep.
        w.write_bool(self.a20_open())?;
        // The long-mode block. Written unconditionally rather than behind a
        // feature check: a chunk whose shape depended on the instance's
        // extensions could not be loaded into an instance configured
        // differently, and diagnosing *that* is worse than sixteen wasted
        // doublewords on an 8088.
        for reg in Reg::WIDE {
            w.write_u64(reg.get(&state.regs))?;
        }
        w.write_u64(state.sys.cr4)?;
        w.write_u64(state.sys.efer)?;
        w.write_u64(state.sys.fs_base)?;
        w.write_u64(state.sys.gs_base)?;
        w.write_u64(state.sys.kernel_gs_base)?;
        w.write_u64(state.sys.star)?;
        w.write_u64(state.sys.lstar)?;
        w.write_u64(state.sys.cstar)?;
        w.write_u64(state.sys.sfmask)?;
        // The floating-point block, appended for the same reason the
        // long-mode block was: everything before it keeps the offset it had,
        // so `cpu::x86::gdb`'s indexing into the first sixty-four bytes and
        // every chunk a previous version wrote stay where they were.
        //
        // Written unconditionally, on an 8088 as much as on an x86-64. A chunk
        // whose *shape* depended on the instance's features could not be
        // loaded into an instance configured differently, and a snapshot that
        // silently refuses to load is worse than a few hundred wasted bytes.
        for reg in state.x87.regs {
            w.write_u64(reg.sig)?;
            w.write_u16(reg.sign_exp)?;
        }
        w.write_u16(state.x87.control)?;
        w.write_u16(state.x87.status)?;
        w.write_u16(state.x87.tag)?;
        w.write_u16(state.x87.last_op)?;
        w.write_u64(state.x87.last_ip)?;
        w.write_u64(state.x87.last_dp)?;
        w.write_u16(state.x87.last_cs)?;
        w.write_u16(state.x87.last_ds)?;
        for reg in state.sse.xmm {
            w.write_u64(reg[0])?;
            w.write_u64(reg[1])?;
        }
        w.write_u32(state.sse.mxcsr)?;
        // The multiprocessor block, appended for the reason the two before it
        // were: everything ahead of it keeps the offset it had.
        //
        // The two `INIT` **levels** go in for the same reason the A20 gate's
        // does — they belong to whatever drives them, and nothing is going to
        // announce again until the next realize sweep, so a restored processor
        // that was being held in reset must still be held. The latch and the
        // Start-Up page are internal, and a snapshot taken between a Start-Up
        // arriving and the step that acts on it would otherwise lose the
        // processor entirely.
        w.write_bool(state.wait_for_sipi)?;
        let (init_pin, init_peer) = self.lines.init_levels();
        w.write_bool(init_pin)?;
        w.write_bool(init_peer)?;
        w.write_bool(self.lines.init_latched())?;
        let page = self.lines.startup_pending();
        w.write_bool(page.is_some())?;
        w.write_u8(page.unwrap_or(0))?;
        // `IA32_MISC_ENABLE`, appended for the reason the three blocks before
        // it were: everything ahead of it keeps the offset it had, so
        // `cpu::x86::gdb`'s indexing into the first sixty-four bytes is
        // untouched. It is one register rather than a block because it is the
        // only model-specific register this core has that is not already in
        // the long-mode block — and it is not in there because a part can have
        // it without having long mode.
        w.write_u64(state.sys.misc_enable)?;
        // The memory-type range registers, appended for the reason every block
        // above was: nothing ahead of them moves, so `cpu::x86::gdb`'s
        // indexing into the first sixty-four bytes still lands where it did.
        // They go in whatever `Features::mtrr` says, because a chunk whose
        // length depended on the feature set would be a second thing to get
        // right and a restore onto a differently-configured part would read
        // the wrong number of bytes rather than fail cleanly.
        w.write_u64(state.sys.mtrr_def_type)?;
        for value in state.sys.mtrr_var {
            w.write_u64(value)?;
        }
        for value in state.sys.mtrr_fix {
            w.write_u64(value)?;
        }
        // `XCR0`, appended for the same reason again, and written whatever
        // `Features::xsave` says: on a part without the feature it holds its
        // reset value and nothing can change it.
        w.write_u64(state.sys.xcr0)?;
        // The `YMM` upper halves, appended likewise and written whatever
        // `Features::avx` says: without AVX they are zero for good.
        for reg in state.sse.ymm_hi {
            w.write_u64(reg[0])?;
            w.write_u64(reg[1])?;
        }
        // `IA32_TSC_AUX`, the debug traps owed past an interrupt shadow, and
        // the `RDRAND` stream's position as a draw count — appended, and
        // written whatever the features say, for the reasons above.
        w.write_u64(state.sys.tsc_aux)?;
        w.write_u32(state.pending_db)?;
        w.write_u64(state.rng_draws)?;
        Ok(())
    }

    fn load(&self, r: &mut ChunkReader<'_>) -> Result<()> {
        // The other event that invalidates every translation: guest memory is
        // about to be replaced wholesale by the rest of the restore, and a
        // block cache filled from the *old* RAM describes a machine that no
        // longer exists. This is what makes a snapshot interchangeable between
        // the engines rather than merely loadable by them.
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = self.session.lock().jit.as_mut() {
            jit.flush();
        }
        let mut state = State::new(self.cfg.variant);
        for reg in Reg::ALL {
            let value = r.read_u32()?;
            reg.set(&mut state.regs, u64::from(value));
        }
        state.cycles = r.read_u64()?;
        for index in 0..isa::seg::COUNT as u8 {
            let s = state.sys.seg_mut(index);
            s.selector = r.read_u16()?;
            s.base = r.read_u64()?;
            s.limit = r.read_u32()?;
            s.ar = r.read_u32()?;
        }
        for slot in [0usize, 1] {
            let s = prot::SegReg {
                selector: r.read_u16()?,
                base: r.read_u64()?,
                limit: r.read_u32()?,
                ar: r.read_u32()?,
            };
            if slot == 0 {
                state.sys.ldtr = s;
            } else {
                state.sys.task = s;
            }
        }
        for slot in [0usize, 1] {
            let t = prot::TableReg {
                base: r.read_u64()?,
                limit: r.read_u32()?,
            };
            if slot == 0 {
                state.sys.gdtr = t;
            } else {
                state.sys.idtr = t;
            }
        }
        state.sys.cr0 = r.read_u32()?;
        state.sys.cr2 = r.read_u64()?;
        state.sys.cr3 = r.read_u64()?;
        for dr in &mut state.sys.dr[..8] {
            *dr = r.read_u64()?;
        }
        for test in &mut state.sys.test[..8] {
            *test = r.read_u32()?;
        }
        state.halted = r.read_bool()?;
        state.shutdown = r.read_bool()?;
        state.reset_pending = r.read_bool()?;
        state.int_shadow = r.read_bool()?;
        state.open_bus = r.read_u8()?;
        state.faults = r.read_u64()?;
        state.last_fault = r.read_u64()?;
        let len = r.read_u8()?;
        let mut queue = Vec::with_capacity(usize::from(len));
        for _ in 0..len {
            queue.push(r.read_u8()?);
        }
        state.queue.install(&queue).map_err(|()| {
            Error::State(alloc::format!(
                "snapshot has a {len}-byte prefetch queue; an {} holds {}",
                self.cfg.variant,
                self.cfg.variant.queue_bytes()
            ))
        })?;
        state.debt = r.read_u64()?;
        let intr = r.read_bool()?;
        let nmi_level = r.read_bool()?;
        let nmi_latch = r.read_bool()?;
        let vector = r.read_u8()?;
        let a20 = r.read_bool()?;
        // The long-mode block, in the order `save` wrote it. Every register
        // here was already written once, as a `u32`, in the prefix gdb's i386
        // layout reads — so this block contributes the **upper** half only and
        // takes its low half from what the prefix restored.
        //
        // Letting the full 64-bit value win instead would be correct for a
        // plain save/load round trip, where the two copies agree by
        // construction, and silently wrong for any editor of the prefix: a
        // debugger writing `ebx` through a `P` packet edits the `u32` copy,
        // and a wide block that overwrote it would discard the write and read
        // back the old value. That is exactly what
        // `a_real_gdb_debugs_a_guest_end_to_end` caught.
        for reg in Reg::WIDE {
            let wide = r.read_u64()?;
            let value = match reg {
                // `r8`-`r15` are long-mode-only and have no `u32` counterpart
                // in the prefix, so there is nothing there to preserve and
                // reading one would merge in whatever the prefix loop happened
                // to leave behind. The wide value is the whole story.
                Reg::R8
                | Reg::R9
                | Reg::R10
                | Reg::R11
                | Reg::R12
                | Reg::R13
                | Reg::R14
                | Reg::R15 => wide,
                _ => (wide & !0xffff_ffff) | (reg.get(&state.regs) & 0xffff_ffff),
            };
            reg.set(&mut state.regs, value);
        }
        state.sys.cr4 = r.read_u64()?;
        state.sys.efer = r.read_u64()?;
        state.sys.fs_base = r.read_u64()?;
        state.sys.gs_base = r.read_u64()?;
        state.sys.kernel_gs_base = r.read_u64()?;
        state.sys.star = r.read_u64()?;
        state.sys.lstar = r.read_u64()?;
        state.sys.cstar = r.read_u64()?;
        state.sys.sfmask = r.read_u64()?;
        // The floating-point block, in the order `save` wrote it. Nothing here
        // was written twice, so — unlike the wide register block above — the
        // values simply win.
        for reg in &mut state.x87.regs[..8] {
            let sig = r.read_u64()?;
            let sign_exp = r.read_u16()?;
            *reg = rsemu_float::x87::F80::new(sign_exp, sig);
        }
        state.x87.control = r.read_u16()?;
        state.x87.status = r.read_u16()?;
        // The tag word is architectural state and is restored as it was
        // written, **not** recomputed from the register contents: `FRSTOR` can
        // legitimately leave the two disagreeing, and a load that "fixed" it
        // would silently change what the guest sees.
        state.x87.tag = r.read_u16()?;
        state.x87.last_op = r.read_u16()?;
        state.x87.last_ip = r.read_u64()?;
        state.x87.last_dp = r.read_u64()?;
        state.x87.last_cs = r.read_u16()?;
        state.x87.last_ds = r.read_u16()?;
        for xmm in &mut state.sse.xmm[..16] {
            let lo = r.read_u64()?;
            let hi = r.read_u64()?;
            *xmm = [lo, hi];
        }
        state.sse.mxcsr = r.read_u32()?;
        // The multiprocessor block, in the order `save` wrote it.
        state.wait_for_sipi = r.read_bool()?;
        let init_pin = r.read_bool()?;
        let init_peer = r.read_bool()?;
        let init_latch = r.read_bool()?;
        let has_startup = r.read_bool()?;
        let startup_page = r.read_u8()?;
        let startup = has_startup.then_some(startup_page);
        state.sys.misc_enable = r.read_u64()?;
        state.sys.mtrr_def_type = r.read_u64()?;
        for i in 0..state.sys.mtrr_var.len() {
            state.sys.mtrr_var[i] = r.read_u64()?;
        }
        for i in 0..state.sys.mtrr_fix.len() {
            state.sys.mtrr_fix[i] = r.read_u64()?;
        }
        state.sys.xcr0 = r.read_u64()?;
        for ymm_hi in &mut state.sse.ymm_hi[..16] {
            let lo = r.read_u64()?;
            let hi = r.read_u64()?;
            *ymm_hi = [lo, hi];
        }
        state.sys.tsc_aux = r.read_u64()?;
        state.pending_db = r.read_u32()?;
        // The seed is this core's configuration, not the snapshot's: the
        // stream restarts from it and moves on by the draws the snapshot
        // says were made (`core::rand`'s contract, point 2).
        let draws = r.read_u64()?;
        let seed = self.session.lock().state.rng.seed();
        state.seed_random(seed, draws);
        // The translation-lookaside buffer is derived, so it is not in the
        // snapshot and starts empty — which is correct rather than merely
        // convenient, because the page tables it would cache have just been
        // restored underneath it.
        state.tlb.flush();
        let mut session = self.session.lock();
        // The counter source is wiring and stays plugged in (`crate::tsc`).
        state.rewire(&mut session.state);
        session.state = state;
        session.restored_latches = Some((nmi_latch, init_latch));
        drop(session);
        // Any reset pending when saved is already in the restored
        // processor state. A pin request from the discarded run is stale.
        self.lines.reset.store(false, Ordering::Release);
        self.lines.restore((intr, nmi_level, nmi_latch, vector));
        self.lines.set_a20(a20);
        self.lines
            .restore_startup(init_pin, init_peer, init_latch, startup);
        Ok(())
    }

    fn after_load(&self) {
        // Replaying multiple drivers one at a time can transiently
        // assert NMI or INIT. Even a steady high RESET requests a reset
        // when announced again. Retain the final pin levels and replace
        // just the pending pulses with those from the checkpoint.
        if let Some((nmi, init)) = self.session.lock().restored_latches.take() {
            self.lines.reset.store(false, Ordering::Release);
            self.lines.nmi_latch.store(nmi, Ordering::Release);
            self.lines.init_latch.store(init, Ordering::Release);
        }
    }
}

/// The level-3 seam (`ROADMAP.md` §2.1, issue #35): a core that hands
/// `SYSCALL`, `SYSENTER`, a selected `INT n`, a fault, a halt or a breakpoint
/// to its host rather than to the guest.
///
/// The program counter is `RIP` — the offset in `CS`, which is the linear
/// address wherever `CS` has no base, and the stack pointer is `RSP`.
/// `docs/cpu/x86.md` ("Exits to the host") lists where each reason leaves it.
/// With an empty mask, no syscall vectors and no breakpoints the core runs
/// exactly as it did before any of this existed.
impl ExitingCore for X86 {
    fn exit_mask(&self) -> ExitMask {
        self.session.lock().host.mask
    }

    fn set_exit_mask(&self, mask: ExitMask) {
        self.session.lock().host.mask = mask;
    }

    fn run_to_exit(&self, budget: Budget) -> Run {
        self.run_to_exit_ticks(budget.ticks)
    }

    fn pc(&self) -> u64 {
        self.session.lock().state.regs.rip
    }

    fn set_pc(&self, pc: u64) {
        let mut session = self.session.lock();
        session.state.regs.rip = pc;
        session.state.queue.flush();
    }

    fn sp(&self) -> u64 {
        self.session.lock().state.regs.rsp
    }

    fn set_sp(&self, sp: u64) {
        self.session.lock().state.regs.rsp = sp;
    }

    /// Loads and stores, on every part, in every mode and under every
    /// engine: the interpreter reports both, and a translating engine
    /// interprets for as long as a watch is attached. `docs/cpu/x86.md`
    /// ("Observing memory accesses") says exactly what a record is here.
    fn observable_accesses(&self) -> AccessKinds {
        AccessKinds::ALL
    }

    /// Attach `watch`, or detach. Always in force afterwards.
    ///
    /// A translating engine's cache is thrown away either way: blocks are
    /// built without the report in them, so none may run while a watch is
    /// attached (`engine::admit` declines), and none built under one answer
    /// is kept for the other.
    fn set_access_watch(&self, watch: Option<AccessWatch>) -> bool {
        let mut session = self.session.lock();
        session.observe = watch
            .filter(|watch| !watch.set().is_empty())
            .map(Observing::new);
        #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
        if let Some(jit) = session.jit.as_mut() {
            jit.flush();
        }
        true
    }

    fn access_watch(&self) -> Option<AccessWatch> {
        self.session
            .lock()
            .observe
            .as_deref()
            .map(|observe| observe.watch().clone())
    }
}

impl Initiator for X86 {
    fn requester(&self) -> RequesterId {
        RequesterId(self.requester.load(Ordering::Relaxed))
    }
}

/// The machine layer's half: a core needs its two address spaces, and this is
/// where the machine gives it them.
///
/// `space =` is structural and there is exactly one of it, so the **I/O** space
/// is named by the `iospace` string property and looked up by name. That is not
/// a workaround: a machine with two x86 cores sharing one port space and
/// separate memory is a real configuration, and naming the second space keeps
/// it expressible.
impl rsemu_core::machine::Instance for X86 {
    fn bind(&self, ctx: &rsemu_core::machine::BindCtx<'_>) -> Result<()> {
        let memory = ctx.space().ok_or_else(|| Error::Config {
            at: ctx.path().to_string(),
            message: String::from("an x86 needs an address space to fetch from (`space = mem`)"),
        })?;
        self.attach_space(Arc::clone(memory));
        if !self.iospace.is_empty() {
            let io = ctx
                .space_named(&self.iospace)
                .ok_or_else(|| Error::Config {
                    at: ctx.path().to_string(),
                    message: alloc::format!(
                        "`iospace = \"{}\"` names no address space in this machine",
                        self.iospace
                    ),
                })?;
            self.attach_io_space(Arc::clone(io));
        }
        self.set_requester(ctx.requester());
        Ok(())
    }
}

/// Bind [`CLASS`] and [`I8086_CLASS`] into the machine graph.
///
/// # Errors
///
/// If either class name is already bound.
pub fn bind(bindings: &mut rsemu_core::machine::Bindings) -> Result<()> {
    bindings.bind(CLASS.name, |props| {
        Ok(Arc::new(X86::from_props_defaulting(
            props,
            Variant::I80486,
        )?))
    })?;
    bindings.bind(I8086_CLASS.name, |props| {
        Ok(Arc::new(
            X86::from_props_defaulting(props, Variant::I8088)?.as_i8086(),
        ))
    })
}

/// What the validator should know about both class names.
#[must_use]
pub fn schemas() -> Vec<rsemu_core::machine::validate::ClassSchema> {
    alloc::vec![schema_for(CLASS.name), schema_for(I8086_CLASS.name)]
}

/// One class's schema. The two differ only in the name and in what
/// "unspecified" means for `variant`, which the validator does not police.
///
/// The property list is **read out of [`CLASS`]** rather than written a second
/// time. Two lists drifted apart exactly once and it cost a release: the
/// constructor accepted all fifteen extension overrides while the validator
/// knew about four properties, so `long = true` in a machine file was rejected
/// with "unknown property" before the core ever saw it — the lattice was
/// implemented and unreachable. One list cannot disagree with itself.
fn schema_for(name: &'static str) -> rsemu_core::machine::validate::ClassSchema {
    use rsemu_core::machine::validate::{ClassSchema, PortDir, PropSchema};
    let mut schema = ClassSchema::new(name);
    for spec in CLASS.properties {
        let prop = PropSchema::new(spec.name, spec.kind);
        // The only two whose *values* are constrained beyond their type. A
        // `values` list on a bool would be meaningless, and the extension
        // overrides are all bools.
        let prop = match spec.name {
            "variant" | "model" => prop.values(Variant::NAMES),
            "engine" => prop.values(ENGINES),
            "level" => prop.values(LEVELS),
            _ => prop,
        };
        schema = schema.prop(prop);
    }
    schema
        // Inputs only: the outputs a real part has — `M/IO`, `LOCK`, the
        // `INTA` strobes — are the address space's business or the acknowledge
        // cycle's, not a wire's.
        .port("intr", PortDir::In)
        .port("nmi", PortDir::In)
        .port("reset", PortDir::In)
        // The lesser restart. Offered on every class here even though a 16-bit
        // part has no such pin — the schema describes the class, and the class
        // covers five parts; `Device::sink` is where the part decides, and it
        // refuses this one on an 8086.
        .port("init", PortDir::In)
        // Not a processor pin on real silicon: the gate is in the chipset,
        // between the CPU and the bus. It is an input here because this core
        // does its own address wrapping and the gate is exactly a suppression
        // of that wrap — see [`Lines::a20_mask`].
        .port("a20", PortDir::In)
}

/// Which input a [`InputPin`] drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Input {
    /// `INTR`, level-sensitive and gated by `IF`.
    Intr,
    /// `NMI`, edge-sensitive.
    Nmi,
    /// `RESET`, latched on assertion.
    Reset,
    /// `INIT`, level-sensitive: the rising edge runs the INIT sequence and the
    /// level holds the processor there until it drops.
    Init,
    /// The A20 gate: high opens it, low masks address bit 20.
    A20,
}

/// One of the core's input pins, as something a [`Wire`] can drive.
///
/// The pin keeps a handle on the core's *input latches*, not on the core: the
/// core owns the pin — something must, since a net holds only a weak reference
/// to its sinks — and a pin that owned the core back would be a cycle the
/// machine could never drop.
///
/// Every pin wire-ORs its sources. On an AT that is load-bearing rather than
/// defensive: `A20` and `RESET` each have two drivers, the keyboard controller
/// and the chipset's fast port, and either releasing must not drop a line the
/// other is holding.
///
/// [`Wire`]: rsemu_core::wire::Wire
#[derive(Debug)]
pub struct InputPin {
    lines: Arc<Lines>,
    which: Input,
    inputs: FanIn,
    resolve: Resolve,
}

impl InputPin {
    fn new(lines: Arc<Lines>, which: Input, sources: &[WireId]) -> InputPin {
        InputPin {
            lines,
            which,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for InputPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        match self.which {
            Input::Intr => self.lines.set_intr(asserted),
            Input::Nmi => self.lines.set_nmi(asserted),
            // Latch on assertion rather than on release: a machine holding its
            // reset button down should still come up, instead of waiting for a
            // release nobody modelled.
            Input::Reset => {
                if asserted {
                    self.lines.request_reset();
                }
            }
            // Unlike `RESET`, the level is kept as well as the edge: `INIT` is
            // one half of a level-triggered pair (SDM Vol 3A §10.6.1), and a
            // processor whose `INIT` is still asserted is held in reset rather
            // than restarted.
            Input::Init => self.lines.set_init_pin(asserted),
            Input::A20 => self.lines.set_a20(asserted),
        }
    }
}

/// One of the CPU's two interrupt inputs, as something a [`Wire`] can drive.
///
/// A wire hands each sink the level of the *driver that changed*, not the
/// resolved level of the net, because a net with several drivers is resolved
/// by whoever cares. A PC's `INTR` line comes from one 8259A, but its NMI is
/// wire-ORed from the parity checker and the coprocessor, so this keeps a
/// [`FanIn`].
///
/// [`Wire`]: rsemu_core::wire::Wire
#[derive(Debug)]
pub struct InterruptPin {
    lines: Arc<Lines>,
    which: Interrupt,
    inputs: FanIn,
    resolve: Resolve,
}

impl InterruptPin {
    /// Connect `which` pin of `cpu` to a net driven by `sources`.
    ///
    /// Wire-OR by default: any source asserting asserts the pin, which is how
    /// an open-collector interrupt line behaves.
    ///
    /// The pin holds the core's input latches rather than the core, for the
    /// reason [`InputPin`] gives: the core owns the pin, and owning it back
    /// would close a cycle the machine could never drop.
    #[must_use]
    pub fn new(cpu: Arc<X86>, which: Interrupt, sources: &[WireId]) -> InterruptPin {
        InterruptPin {
            lines: Arc::clone(&cpu.lines),
            which,
            inputs: FanIn::new(sources),
            resolve: Resolve::Or,
        }
    }

    /// The same pin with an explicit resolution rule.
    #[must_use]
    pub fn with_resolve(mut self, resolve: Resolve) -> Self {
        self.resolve = resolve;
        self
    }

    /// Which pin this is.
    #[must_use]
    pub fn which(&self) -> Interrupt {
        self.which
    }

    /// The per-source levels currently seen.
    #[must_use]
    pub fn inputs(&self) -> &FanIn {
        &self.inputs
    }
}

impl WireSink for InterruptPin {
    fn set_level(&self, src: WireId, _line: u32, level: Level) {
        self.inputs.set(src, level);
        let asserted = self.inputs.resolve(self.resolve).is_high();
        match self.which {
            Interrupt::Intr => self.lines.set_intr(asserted),
            Interrupt::Nmi => self.lines.set_nmi(asserted),
        }
    }
}

/// A description of the 8086's opcode map, for `rsemu describe cpu.i8086`.
#[must_use]
pub fn describe_isa() -> String {
    describe_isa_for(Variant::I8088)
}

/// A description of one part's opcode map.
///
/// Built from [`isa::TABLE`] and its 386 delta, so it cannot drift from what
/// the interpreter implements. Group opcodes are expanded one extension per
/// line, because a map that hides `F7 /6` hides the divide, and the two-byte
/// page is listed after the primary one on the parts that have it.
#[must_use]
pub fn describe_isa_for(variant: Variant) -> String {
    use ::core::fmt::Write as _;
    let map = variant.map();
    let mut out = String::new();
    let mark = |class: isa::Class| match class {
        isa::Class::Documented => ' ',
        isa::Class::Alias => '=',
        isa::Class::Undocumented => '*',
        isa::Class::Undefined => '?',
        isa::Class::Prefix => ':',
        isa::Class::Escape => '~',
    };
    let row = |out: &mut String, prefix: &str, opcode: u8, insn: isa::Insn| {
        if insn.group == isa::Grp::None {
            let _ = writeln!(
                out,
                "{prefix}{opcode:02x}    {}{:<7} {}",
                mark(insn.class),
                insn.op.mnemonic(),
                insn.op.summary()
            );
        } else {
            for reg in 0..8u8 {
                let sub = isa::resolve_as(map, insn, reg);
                let _ = writeln!(
                    out,
                    "{prefix}{opcode:02x}/{reg} {}{:<7} {}",
                    mark(sub.class),
                    sub.op.mnemonic(),
                    sub.op.summary()
                );
            }
        }
    };
    for opcode in 0..=255u8 {
        row(&mut out, "", opcode, isa::decode_as(map, opcode));
    }
    if matches!(map, isa::Gen::I386) {
        for opcode in 0..=255u8 {
            if !isa::LISTED_0F[opcode as usize] {
                continue;
            }
            row(&mut out, "0f ", opcode, isa::decode_0f(opcode));
        }
    }
    // The 64-bit column, listed separately rather than folded in, because a
    // part that has long mode still decodes the legacy map above whenever it
    // is not in it. Generated from the same rows, so an encoding cannot be
    // reclaimed in the decoder and not here.
    if variant.features().long {
        let _ = writeln!(out, "\n-- 64-bit mode differs --");
        let long_row = |out: &mut String, prefix: &str, opcode: u8, insn: isa::Insn| {
            if matches!(insn.long, isa::L64::Same) {
                return;
            }
            let now = insn.in_long();
            let _ = writeln!(
                out,
                "{prefix}{opcode:02x}    {:<7} -> {}{:<7} {}",
                insn.op.mnemonic(),
                mark(now.class),
                now.op.mnemonic(),
                now.op.summary()
            );
        };
        for opcode in 0..=255u8 {
            long_row(&mut out, "", opcode, isa::decode_as(map, opcode));
        }
        for opcode in 0..=255u8 {
            long_row(&mut out, "0f ", opcode, isa::decode_0f(opcode));
        }
    }
    out
}
