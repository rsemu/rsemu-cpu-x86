//! Single instructions on the core and on the processor underneath, from the
//! same registers, x87 unit and memory, compared afterwards.
//!
//! **Opt-in, and x86-64 Linux only.** With `RSEMU_X86_NATIVE_DIFF` unset the
//! one test here returns at once, and on any other target the file is empty.
//! The reason is not cost: part of what it compares the manuals leave
//! undefined (the flags of a shift by more than one, a 16-bit `BSWAP`), and
//! the core follows one manufacturer's parts there, so a run on another
//! manufacturer's is a list to read rather than a gate.
//!
//! ```sh
//! RSEMU_X86_NATIVE_DIFF=40000 cargo test --test x86_native_diff -- --nocapture
//! ```
//!
//! The value is the number of cases; `RSEMU_X86_NATIVE_SEED` picks the
//! sequence (default 1), `RSEMU_X86_NATIVE_ONLY` narrows the generator to
//! one family (`int`, `stack`, `frame`, `strings` or `x87`). The `frame` selection
//! exercises only ENTER and LEAVE, concentrating on unaligned frames,
//! arena boundaries, nested displays and non-canonical frame pointers.
//! The `strings` selection checks MOVS, STOS, LODS, CMPS and SCAS with
//! and without repeat prefixes. It leaves ordinary seeded runs unchanged.
//! `RSEMU_X86_NATIVE_EXAMPLES` is how
//! many cases of each kind of mismatch are printed (default 1), and
//! `RSEMU_X86_NATIVE_REPORT=1` prints the list without failing.
//!
//! # What runs
//!
//! One generated instruction of the families in [`generate`]: the integer
//! instructions with a ModRM operand, the shifts and double shifts, the bit
//! tests, `CMPXCHG` and `XADD`, `ENTER`/`LEAVE` and the pushes and pops, and
//! the x87 escapes `D8`-`DF` without the transcendentals, whose low bits are
//! each implementation's own. No transfers of control, no system
//! instructions, no `FS`/`GS` (the host's thread pointer is there).
//!
//! # How the processor is asked
//!
//! No assembler, no C library and no child process: the test maps a page of
//! code at a fixed low address and writes a stub into it that loads every
//! register from a fixed page of state (so the stub needs no register of its
//! own to find it), runs the instruction, and stores every register back. A
//! fault arrives as a signal on an alternate stack — the stack pointer is
//! the guest's by then — and the handler copies the interrupted registers
//! out of the signal frame and resumes at the stub's way out. The guest's
//! memory is two pages at a fixed address with nothing mapped either side,
//! and the core is given the same two pages at the same address.
//!
//! That is `unsafe` from end to end: raw system calls, a signal handler and
//! a jump into bytes this file wrote. It is confined to [`native`], and it
//! is the reason the file opts out of the crate's `unsafe_code = "deny"`.
//!
//! # What is compared
//!
//! The kind of fault (`SIGILL` against `#UD`, `SIGSEGV` against `#GP` and
//! `#PF`, `SIGBUS` against `#SS`, `SIGFPE` against `#DE` and `#MF`), the
//! sixteen general registers, the arithmetic flags the instruction defines
//! and `DF`, the x87 control,
//! status and tag words and its eight registers, and the two pages of
//! memory. Not the x87 instruction and operand pointers: recent parts
//! record them only for an instruction that raised an unmasked exception.
//!
//! A host using five-level paging can take a page fault at a stack
//! address that is non-canonical on the four-level core. We count this
//! signal difference separately only when the Linux signal frame confirms
//! a page fault at such an address and the core raised #SS. All register,
//! flag and memory comparisons still apply.
//!
//! Two more things are left out, each where it is decided
//! ([`difference`], [`undefined_flags`]): memory after an `ENTER` that
//! faults, which a processor has torn and the core has not; and the value
//! of a partial remainder.
//!
//! An x87 exception that is unmasked is compared like anything else: the
//! state is read back with `FXSAVE`, which does not take the pending fault,
//! so what an unmasked overflow or underflow left in the register — the
//! result with its exponent moved by 24576 — is held to the processor's.
//! The run says how many cases got there.
//!
//! Every engine the build has is run on each case, so the lifter is held to
//! the same answer as the interpreter.

#![cfg(all(feature = "cpu-x86", target_arch = "x86_64", target_os = "linux"))]
#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use rsemu_core::exec::{ExitMask, ExitReason, ExitingCore};
use rsemu_core::space::{AddressSpace, RamStore, Region};
use rsemu_cpu_x86::isa::seg;
use rsemu_cpu_x86::paging::pte;
use rsemu_cpu_x86::prot::{SegReg, ar, cr0, cr4, efer};
use rsemu_cpu_x86::{Config, Engine, Features, X86};

/// The page the stub and the instruction under test are in.
const CODE: u64 = 0x1000_0000;
/// Where in it the instruction under test goes.
const TEST: u64 = CODE + 0x800;
/// The page of state the stub loads from and stores to.
const STATE: u64 = 0x1001_0000;
/// The guest's memory: two pages with nothing mapped on either side.
const ARENA: u64 = 0x6000_0000;
/// Its length.
const ARENA_LEN: usize = 0x2000;

/// The arithmetic flags and `DF`: everything an instruction here can change.
const FLAGS: u64 = 0xcd5;

/// What one run left behind.
#[derive(Clone, PartialEq, Eq)]
struct Outcome {
    /// The signal, or zero.
    signal: u8,
    /// Exception vector on a fault, zero otherwise.
    vector: u8,
    /// Host page-fault address, meaningful only for a native #PF.
    cr2: u64,
    /// `RAX`, `RCX`, `RDX`, `RBX`, `RSP`, `RBP`, `RSI`, `RDI`, `R8`-`R15`.
    gpr: [u64; 16],
    /// `RFLAGS`, masked to [`FLAGS`].
    flags: u64,
    /// The `FXSAVE` image.
    fx: [u8; 512],
    /// The full x87 tag word, where the run did not fault.
    tag: Option<u16>,
    /// The two pages.
    arena: Vec<u8>,
}

/// What one run started from.
#[derive(Clone)]
struct Input {
    code: Vec<u8>,
    gpr: [u64; 16],
    flags: u64,
    fx: [u8; 512],
}

/// The processor underneath.
mod native {
    use super::{ARENA, ARENA_LEN, CODE, FLAGS, Input, Outcome, STATE, TEST};
    use core::arch::asm;

    // Offsets into the state page.
    const IN_GPR: u64 = STATE;
    const IN_FLAGS: u64 = STATE + 0x80;
    const OUT_GPR: u64 = STATE + 0x100;
    const OUT_FLAGS: u64 = STATE + 0x180;
    const HOST_RSP: u64 = STATE + 0x188;
    const SIGNO: u64 = STATE + 0x190;
    const FAULT_RIP: u64 = STATE + 0x198;
    const ARMED: u64 = STATE + 0x1a0;
    const HOST_FLAGS: u64 = STATE + 0x1a8;
    const TRAPNO: u64 = STATE + 0x1b0;
    const CR2: u64 = STATE + 0x1b8;
    const IN_FX: u64 = STATE + 0x200;
    const OUT_FX: u64 = STATE + 0x400;
    const HOST_FX: u64 = STATE + 0x600;
    const OUT_ENV: u64 = STATE + 0x800;
    /// Where a fault resumes, set once the stub is written.
    const RECOVER_AT: u64 = STATE + 0x820;

    const SYS_MMAP: usize = 9;
    const SYS_MUNMAP: usize = 11;
    const SYS_RT_SIGACTION: usize = 13;
    const SYS_SIGALTSTACK: usize = 131;
    const SYS_EXIT_GROUP: usize = 231;

    const SIGNALS: [usize; 5] = [4, 5, 7, 8, 11];

    /// One Linux system call.
    ///
    /// # Safety
    ///
    /// The caller's: the arguments mean what the call's manual page says.
    unsafe fn syscall(n: usize, a: [usize; 6]) -> isize {
        let ret: isize;
        // SAFETY: the x86-64 Linux system-call convention — number in RAX,
        // arguments in RDI, RSI, RDX, R10, R8, R9, and RCX and R11 lost.
        unsafe {
            asm!(
                "syscall",
                inlateout("rax") n => ret,
                in("rdi") a[0],
                in("rsi") a[1],
                in("rdx") a[2],
                in("r10") a[3],
                in("r8") a[4],
                in("r9") a[5],
                lateout("rcx") _,
                lateout("r11") _,
                options(nostack),
            );
        }
        ret
    }

    /// Map `len` bytes at exactly `addr`, or fail if anything is there.
    fn map(addr: u64, len: usize, prot: usize) -> bool {
        // MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE
        const FLAGS: usize = 0x02 | 0x20 | 0x10_0000;
        // SAFETY: an anonymous mapping at an address nothing else holds; the
        // kernel refuses rather than replaces.
        let got = unsafe { syscall(SYS_MMAP, [addr as usize, len, prot, FLAGS, usize::MAX, 0]) };
        got as u64 == addr
    }

    /// The handler for every signal an instruction under test can raise.
    ///
    /// # Safety
    ///
    /// The kernel's to call, with the three arguments of an `SA_SIGINFO`
    /// handler.
    unsafe extern "C" fn on_signal(signo: i32, _info: *mut u8, context: *mut u8) {
        // SAFETY: the state page is mapped for as long as the handler is
        // installed, and `context` is the `ucontext_t` the kernel built:
        // `uc_mcontext.gregs` at byte 40, the `fpstate` pointer at 224.
        unsafe {
            if (ARMED as *const u64).read() == 0 {
                // Not the instruction under test: a real crash in the test.
                syscall(SYS_EXIT_GROUP, [128 + signo as usize, 0, 0, 0, 0, 0]);
            }
            (ARMED as *mut u64).write(0);
            let gregs = context.add(40).cast::<u64>();
            // R8-R15, RDI, RSI, RBP, RBX, RDX, RAX, RCX, RSP, RIP, EFLAGS.
            const ORDER: [usize; 16] = [13, 14, 12, 11, 15, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7];
            for (i, from) in ORDER.iter().enumerate() {
                (OUT_GPR as *mut u64).add(i).write(gregs.add(*from).read());
            }
            (OUT_FLAGS as *mut u64).write(gregs.add(17).read());
            (FAULT_RIP as *mut u64).write(gregs.add(16).read());
            (SIGNO as *mut u64).write(signo as u64);
            // Linux x86-64 ucontext_t, REG_TRAPNO and REG_CR2. Only
            // trust CR2 when this particular instruction raised #PF.
            (TRAPNO as *mut u64).write(gregs.add(20).read());
            (CR2 as *mut u64).write(gregs.add(22).read());
            let fp = context.add(224).cast::<*const u8>().read();
            core::ptr::copy_nonoverlapping(fp, OUT_FX as *mut u8, 512);
            gregs.add(16).write((RECOVER_AT as *const u64).read());
        }
    }

    /// The mapped pages, the stub and the signal handlers, for as long as it
    /// lives.
    pub(super) struct Native {
        old: [[u64; 4]; 5],
        old_stack: [u64; 3],
        stack: u64,
    }

    const ALT_LEN: usize = 0x1_0000;

    impl Native {
        /// Map the pages and install the handlers, or `None` where the
        /// addresses are taken.
        pub(super) fn new() -> Option<Native> {
            // PROT_READ | PROT_WRITE (| PROT_EXEC).
            if !map(CODE, 0x1000, 7) {
                return None;
            }
            if !map(STATE, 0x1000, 3) {
                return None;
            }
            // Nothing readable either side of the arena.
            if !map(ARENA - 0x2000, ARENA_LEN + 0x4000, 0) {
                return None;
            }
            // SAFETY: replacing the middle of the reservation just made.
            let got = unsafe {
                syscall(
                    SYS_MMAP,
                    [
                        ARENA as usize,
                        ARENA_LEN,
                        3,
                        0x02 | 0x20 | 0x10,
                        usize::MAX,
                        0,
                    ],
                )
            };
            if got as u64 != ARENA {
                return None;
            }
            // SAFETY: a fresh anonymous mapping for the alternate stack.
            let stack =
                unsafe { syscall(SYS_MMAP, [0, ALT_LEN, 3, 0x02 | 0x20, usize::MAX, 0]) } as u64;
            if stack >= u64::MAX - 4096 {
                return None;
            }
            let recover = write_stub();
            // SAFETY: the state page was mapped above.
            unsafe {
                (RECOVER_AT as *mut u64).write(recover.0);
                (ARMED as *mut u64).write(0);
            }
            let mut this = Native {
                old: [[0; 4]; 5],
                old_stack: [0; 3],
                stack,
            };
            let new_stack: [u64; 3] = [stack, 0, ALT_LEN as u64];
            // SAFETY: `stack_t` is three words — pointer, flags, size — and
            // both point at live arrays.
            unsafe {
                syscall(
                    SYS_SIGALTSTACK,
                    [
                        new_stack.as_ptr() as usize,
                        this.old_stack.as_mut_ptr() as usize,
                        0,
                        0,
                        0,
                        0,
                    ],
                );
            }
            // SA_SIGINFO | SA_ONSTACK | SA_RESTORER | SA_NODEFER.
            let action: [u64; 4] = [
                on_signal as unsafe extern "C" fn(i32, *mut u8, *mut u8) as usize as u64,
                0x4 | 0x0800_0000 | 0x0400_0000 | 0x4000_0000,
                recover.1,
                0,
            ];
            for (i, signal) in SIGNALS.iter().enumerate() {
                // SAFETY: the kernel's `struct sigaction` is four words —
                // handler, flags, restorer, mask — with an eight-byte mask.
                unsafe {
                    syscall(
                        SYS_RT_SIGACTION,
                        [
                            *signal,
                            action.as_ptr() as usize,
                            this.old[i].as_mut_ptr() as usize,
                            8,
                            0,
                            0,
                        ],
                    );
                }
            }
            this.reset_arena(&[]);
            Some(this)
        }

        /// Put `image` (or zeroes) in the arena.
        pub(super) fn reset_arena(&mut self, image: &[u8]) {
            // SAFETY: the arena is `ARENA_LEN` mapped, writable bytes that
            // nothing else in the process refers to.
            let arena = unsafe { core::slice::from_raw_parts_mut(ARENA as *mut u8, ARENA_LEN) };
            if image.is_empty() {
                arena.fill(0);
            } else {
                arena.copy_from_slice(image);
            }
        }

        /// Run one instruction on the processor.
        pub(super) fn run(&mut self, input: &Input) -> Outcome {
            let len = input.code.len();
            assert!(len <= 15, "an instruction is at most fifteen bytes");
            let after = TEST + len as u64;
            let epilogue = CODE + 0x900;
            // SAFETY: every address is inside the three mappings `new` made,
            // the stub was written by `write_stub`, and it keeps the System V
            // convention for a function of no arguments: it saves and puts
            // back the callee-saved registers, the stack pointer, the flags
            // and the whole of the `FXSAVE` state. A fault inside it comes
            // back through `on_signal` to the same way out.
            unsafe {
                let code = core::slice::from_raw_parts_mut(TEST as *mut u8, 32);
                code[..len].copy_from_slice(&input.code);
                // jmp epilogue
                code[len] = 0xe9;
                let rel = (epilogue as i64 - (after as i64 + 5)) as i32;
                code[len + 1..len + 5].copy_from_slice(&rel.to_le_bytes());
                core::ptr::copy_nonoverlapping(input.gpr.as_ptr(), IN_GPR as *mut u64, 16);
                (IN_FLAGS as *mut u64).write(input.flags | 0x202);
                core::ptr::copy_nonoverlapping(input.fx.as_ptr(), IN_FX as *mut u8, 512);
                (SIGNO as *mut u64).write(0);
                (FAULT_RIP as *mut u64).write(0);
                (ARMED as *mut u64).write(1);
                let stub: extern "C" fn() = core::mem::transmute(CODE as *const ());
                stub();
                (ARMED as *mut u64).write(0);
                let signal = (SIGNO as *const u64).read() as u8;
                if signal != 0 {
                    let rip = (FAULT_RIP as *const u64).read();
                    assert_eq!(
                        rip, TEST,
                        "signal {signal} outside the instruction under test"
                    );
                }
                let mut gpr = [0u64; 16];
                core::ptr::copy_nonoverlapping(OUT_GPR as *const u64, gpr.as_mut_ptr(), 16);
                let mut fx = [0u8; 512];
                core::ptr::copy_nonoverlapping(OUT_FX as *const u8, fx.as_mut_ptr(), 512);
                let tag = (signal == 0).then(|| ((OUT_ENV + 8) as *const u16).read());
                let arena = core::slice::from_raw_parts(ARENA as *const u8, ARENA_LEN).to_vec();
                Outcome {
                    signal,
                    vector: if signal == 0 {
                        0
                    } else {
                        (TRAPNO as *const u64).read() as u8
                    },
                    cr2: if signal == 0 {
                        0
                    } else {
                        (CR2 as *const u64).read()
                    },
                    gpr,
                    flags: (OUT_FLAGS as *const u64).read() & FLAGS,
                    fx,
                    tag,
                    arena,
                }
            }
        }
    }

    impl Drop for Native {
        fn drop(&mut self) {
            for (i, signal) in SIGNALS.iter().enumerate() {
                // SAFETY: putting back the dispositions `new` replaced.
                unsafe {
                    syscall(
                        SYS_RT_SIGACTION,
                        [*signal, self.old[i].as_ptr() as usize, 0, 8, 0, 0],
                    );
                }
            }
            // SAFETY: the old alternate stack back, then the mappings `new`
            // made, none of which anything else refers to.
            unsafe {
                syscall(
                    SYS_SIGALTSTACK,
                    [self.old_stack.as_ptr() as usize, 0, 0, 0, 0, 0],
                );
                syscall(SYS_MUNMAP, [self.stack as usize, ALT_LEN, 0, 0, 0, 0]);
                syscall(SYS_MUNMAP, [CODE as usize, 0x1000, 0, 0, 0, 0]);
                syscall(SYS_MUNMAP, [STATE as usize, 0x1000, 0, 0, 0, 0]);
                syscall(
                    SYS_MUNMAP,
                    [(ARENA - 0x2000) as usize, ARENA_LEN + 0x4000, 0, 0, 0, 0],
                );
            }
        }
    }

    /// `opcode` with a ModRM naming the absolute address `at` and the
    /// register field `reg`: `mod = 00, rm = 100`, a SIB byte of `25` (no
    /// base, no index) and a 32-bit displacement (*Intel SDM* volume 2
    /// §2.2.1.6).
    fn abs(out: &mut Vec<u8>, rex_w: bool, opcode: &[u8], reg: u8, at: u64) {
        let rex = 0x40 | (u8::from(rex_w) << 3) | ((reg >> 3) << 2);
        if rex != 0x40 {
            out.push(rex);
        }
        out.extend_from_slice(opcode);
        out.push(((reg & 7) << 3) | 4);
        out.push(0x25);
        out.extend_from_slice(&(at as u32).to_le_bytes());
    }

    /// Write the stub, and return where a fault resumes and the signal
    /// restorer.
    fn write_stub() -> (u64, u64) {
        let mut c: Vec<u8> = Vec::new();
        // push rbx, rbp, r12, r13, r14, r15
        c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
        // pushfq; pop [HOST_FLAGS]
        c.push(0x9c);
        abs(&mut c, false, &[0x8f], 0, HOST_FLAGS);
        abs(&mut c, true, &[0x89], 4, HOST_RSP); // mov [HOST_RSP], rsp
        abs(&mut c, true, &[0x0f, 0xae], 0, HOST_FX); // fxsave64
        abs(&mut c, true, &[0x0f, 0xae], 1, IN_FX); // fxrstor64
        abs(&mut c, false, &[0xff], 6, IN_FLAGS); // push [IN_FLAGS]
        c.push(0x9d); // popfq
        for r in (0..16u8).filter(|r| *r != 4) {
            abs(&mut c, true, &[0x8b], r, IN_GPR + 8 * u64::from(r));
        }
        abs(&mut c, true, &[0x8b], 4, IN_GPR + 32);
        // jmp TEST
        let at = CODE + c.len() as u64 + 5;
        c.push(0xe9);
        c.extend_from_slice(&((TEST as i64 - at as i64) as i32).to_le_bytes());
        assert!(c.len() < 0x800);

        // The way out, at CODE + 0x900.
        let mut e: Vec<u8> = Vec::new();
        for r in 0..16u8 {
            abs(&mut e, true, &[0x89], r, OUT_GPR + 8 * u64::from(r));
        }
        abs(&mut e, true, &[0x8b], 4, HOST_RSP);
        e.push(0x9c); // pushfq
        abs(&mut e, false, &[0x8f], 0, OUT_FLAGS); // pop [OUT_FLAGS]
        abs(&mut e, true, &[0x0f, 0xae], 0, OUT_FX); // fxsave64
        abs(&mut e, false, &[0xd9], 6, OUT_ENV); // fnstenv
        let recover = CODE + 0x900 + e.len() as u64;
        abs(&mut e, true, &[0x8b], 4, HOST_RSP);
        abs(&mut e, true, &[0x0f, 0xae], 1, HOST_FX); // fxrstor64
        abs(&mut e, false, &[0xff], 6, HOST_FLAGS); // push [HOST_FLAGS]
        e.push(0x9d); // popfq
        // pop r15, r14, r13, r12, rbp, rbx; ret
        e.extend_from_slice(&[
            0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0xc3,
        ]);
        let restorer = CODE + 0x900 + e.len() as u64;
        // mov eax, 15 (rt_sigreturn); syscall
        e.extend_from_slice(&[0xb8, 0x0f, 0, 0, 0, 0x0f, 0x05]);
        assert!(e.len() < 0x700);
        // SAFETY: the code page is mapped writable and both pieces fit.
        unsafe {
            core::ptr::copy_nonoverlapping(c.as_ptr(), CODE as *mut u8, c.len());
            core::ptr::copy_nonoverlapping(e.as_ptr(), (CODE + 0x900) as *mut u8, e.len());
        }
        (recover, restorer)
    }
}

/// The core, in the state a Linux kernel leaves a 64-bit process in.
struct Core {
    name: &'static str,
    cpu: Arc<X86>,
    code: Arc<RamStore>,
    arena: Arc<RamStore>,
}

/// Where the page tables are: physical memory no linear address reaches.
const TABLES: u64 = 0x80_0000_0000;

impl Core {
    fn new(name: &'static str, engine: Engine) -> Core {
        let code = Arc::new(RamStore::new(0x1000));
        let arena = Arc::new(RamStore::new(ARENA_LEN as u64));
        let tables = Arc::new(RamStore::new(0x2000));
        let space = AddressSpace::new("mem", 48);
        space
            .topology()
            .map(Region::ram("code", code.clone()), CODE)
            .expect("the code page maps");
        space
            .topology()
            .map(Region::ram("arena", arena.clone()), ARENA)
            .expect("the arena maps");
        space
            .topology()
            .map(Region::ram("tables", tables.clone()), TABLES)
            .expect("the tables map");
        // The first 512 GiB onto itself in 1 GiB pages: an address with
        // nothing behind it is refused by the address space, and one above
        // is not present.
        let link = pte::PRESENT | pte::WRITABLE | pte::USER;
        tables
            .write_at(0, &((TABLES + 0x1000) | link).to_le_bytes())
            .expect("in the table");
        for i in 0..512u64 {
            let entry = (i << 30) | link | pte::PAGE_SIZE;
            tables
                .write_at(0x1000 + 8 * i, &entry.to_le_bytes())
                .expect("in the table");
        }
        let cpu = Arc::new(
            X86::new(Config::X86_64.with_features(Features::X86_64_V3)).with_engine(engine),
        );
        cpu.attach_space(Arc::new(space));
        cpu.complete_reset();
        let mut sys = cpu.sys();
        sys.cr0 = cr0::PE | cr0::MP | cr0::ET | cr0::NE | cr0::WP | cr0::PG;
        sys.cr4 = cr4::PAE | cr4::OSFXSR | cr4::OSXMMEXCPT;
        sys.efer = efer::SCE | efer::LME | efer::LMA | efer::NXE;
        sys.cr3 = TABLES;
        let user = ar::PRESENT | ar::S | ar::RW | ar::ACCESSED | (3 << ar::DPL_SHIFT);
        *sys.seg_mut(seg::CS) = SegReg {
            selector: 0x33,
            base: 0,
            limit: 0xffff_ffff,
            ar: user | ar::CODE | ar::L | ar::GRANULAR,
        };
        *sys.seg_mut(seg::SS) = SegReg {
            selector: 0x2b,
            base: 0,
            limit: 0xffff_ffff,
            ar: user | ar::DB | ar::GRANULAR,
        };
        for s in [seg::DS, seg::ES, seg::FS, seg::GS] {
            *sys.seg_mut(s) = SegReg::null();
        }
        cpu.set_sys(sys);
        cpu.set_exit_mask(ExitMask::USER);
        Core {
            name,
            cpu,
            code,
            arena,
        }
    }

    /// Run one instruction on the core.
    fn run(&self, input: &Input, image: &[u8]) -> Outcome {
        let len = input.code.len();
        let mut code = [0u8; 32];
        code[..len].copy_from_slice(&input.code);
        // `syscall`, which leaves the core whatever the engine.
        code[len] = 0x0f;
        code[len + 1] = 0x05;
        let space = self.cpu.space().expect("attached");
        // The code changes behind the core's back, which no guest can do:
        // changing the armed breakpoints, to the none there already are,
        // throws the last case's translation away.
        self.cpu.clear_breakpoints();
        for (i, byte) in code.iter().enumerate() {
            space
                .write(
                    TEST + i as u64,
                    rsemu_core::value::Width::U8,
                    u64::from(*byte),
                    rsemu_core::space::MemAttrs::DEFAULT,
                )
                .expect("the code page is RAM");
        }
        self.arena.write_at(0, image).expect("the arena is RAM");
        let mut regs = self.cpu.regs();
        let g = &input.gpr;
        (regs.rax, regs.rcx, regs.rdx, regs.rbx) = (g[0], g[1], g[2], g[3]);
        (regs.rsp, regs.rbp, regs.rsi, regs.rdi) = (g[4], g[5], g[6], g[7]);
        regs.r.copy_from_slice(&g[8..]);
        regs.rip = TEST;
        regs.eflags = (input.flags | 0x202) as u32;
        (regs.cs, regs.ss) = (0x33, 0x2b);
        (regs.ds, regs.es, regs.fs, regs.gs) = (0, 0, 0, 0);
        self.cpu.set_regs(regs);
        let mut area = [0u8; 576];
        area[..512].copy_from_slice(&input.fx);
        area[512] = 3;
        self.cpu.xrstor_area(&area, 3).expect("a legal image");

        let run = self.cpu.run_to_exit_ticks(1 << 20);
        let mut vector = 0;
        let mut cr2 = 0;
        let signal = match run.exit {
            Some(exit) if exit.reason == ExitReason::SYSCALL && exit.pc == TEST + len as u64 => 0,
            Some(exit) if exit.reason == ExitReason::FAULT && exit.pc == TEST => {
                vector = exit.detail as u8;
                cr2 = exit.address;
                match vector {
                    6 => 4,
                    1 | 3 => 5,
                    12 | 17 => 7,
                    0 | 16 | 19 => 8,
                    13 | 14 => 11,
                    other => 100 + other,
                }
            }
            // Ran somewhere else, or stopped for another reason.
            _ => 99,
        };
        let regs = self.cpu.regs();
        let mut gpr = [0u64; 16];
        gpr[..8].copy_from_slice(&[
            regs.rax, regs.rcx, regs.rdx, regs.rbx, regs.rsp, regs.rbp, regs.rsi, regs.rdi,
        ]);
        gpr[8..].copy_from_slice(&regs.r);
        let area = self.cpu.xsave_area(3);
        let mut fx = [0u8; 512];
        fx.copy_from_slice(&area[..512]);
        let mut arena = vec![0u8; ARENA_LEN];
        self.arena.read_at(0, &mut arena).expect("the arena is RAM");
        let _ = &self.code;
        Outcome {
            signal,
            vector,
            cr2,
            gpr,
            flags: u64::from(regs.eflags) & FLAGS,
            fx,
            tag: (signal == 0).then(|| self.cpu.x87().tag),
            arena,
        }
    }
}

/// SplitMix64: small, seedable and the same everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

/// A value worth putting in a register.
fn interesting(rng: &mut Rng) -> u64 {
    match rng.below(10) {
        0 => 0,
        1 => 1,
        2 => u64::MAX,
        3 => 0x8000_0000_0000_0000,
        4 => 0x8000_0000 | (rng.next() << 32),
        5 => rng.below(70),
        6 => rng.next() & 0xffff_ffff,
        7 => rng.next() | 0xffff_ffff_0000_0000,
        _ => rng.next(),
    }
}

/// `value`, or one a bit away if a host with five-level paging would call
/// it canonical where the core, with four, does not: the fault such an
/// address takes is the host's configuration and not the instruction's.
fn settled(value: u64) -> u64 {
    let canonical = |bits: u32| {
        let top = (value as i64) >> (bits - 1);
        top == 0 || top == -1
    };
    if canonical(57) && !canonical(48) {
        value ^ (1 << 62)
    } else {
        value
    }
}

/// An address in the arena: usually well inside, sometimes at an edge.
fn pointer(rng: &mut Rng) -> u64 {
    match rng.below(20) {
        0 => ARENA + rng.below(16),
        1 => ARENA + ARENA_LEN as u64 - rng.below(16),
        _ => ARENA + 0x1000 - 0x100 + 8 * rng.below(0x40),
    }
}

/// An x87 register's ten bytes.
fn extended(rng: &mut Rng) -> [u8; 10] {
    let sign = (rng.next() & 1) << 15;
    let (exponent, significand) = match rng.below(20) {
        0 => (0, 0),
        1 => (0x7fff, 0x8000_0000_0000_0000),
        2 => (0x7fff, 0xc000_0000_0000_0000 | rng.next()),
        3 => (0x7fff, 0x8000_0000_0000_0001 | (rng.next() >> 2)),
        4 => (0, rng.next() >> 1),
        5 => (0x3fff + rng.below(64), rng.next() & !(1 << 63)),
        6 => (rng.below(0x7fff), rng.next() | (1 << 63)),
        7 => (1, 0x8000_0000_0000_0000),
        8 => (0x7ffe, u64::MAX),
        9 | 10 => {
            // A small integer.
            let n = rng.below(1 << 20) + 1;
            let shift = n.leading_zeros();
            (0x3fff + 63 - u64::from(shift), n << shift)
        }
        11 => (0x3fff, 0x8000_0000_0000_0000),
        // Either end of the range, where two operands leave it.
        16 => (1 + rng.below(70), rng.next() | (1 << 63)),
        17 => (0x7ffe - rng.below(70), rng.next() | (1 << 63)),
        // The ends of the two formats a store narrows to, with few enough
        // significant bits that a subnormal there is often exact.
        18 | 19 => {
            let (bias, digits) = if rng.chance(50) {
                (127, 24)
            } else {
                (1023, 53)
            };
            let exponent = if rng.chance(70) {
                0x3fff - bias - rng.below(digits + 3) + 2
            } else {
                0x3fff + bias + rng.below(3) - 1
            };
            let kept = match rng.below(3) {
                0 => 1,
                1 => 1 + rng.below(digits),
                _ => 64,
            };
            let significand = (rng.next() | (1 << 63)) & (u64::MAX << (64 - kept));
            (exponent, significand)
        }
        12 => (0x3fff + rng.below(80), rng.next() | (1 << 63)),
        _ => (0x3fff - 40 + rng.below(80), rng.next() | (1 << 63)),
    };
    let mut out = [0u8; 10];
    out[..8].copy_from_slice(&significand.to_le_bytes());
    out[8..].copy_from_slice(&((sign | exponent) as u16).to_le_bytes());
    out
}

/// The x87 unit and the vector registers, as an `FXSAVE` image.
fn fx_image(rng: &mut Rng) -> [u8; 512] {
    let mut fx = [0u8; 512];
    let control: u16 = match rng.below(10) {
        0..=3 => 0x037f,
        4..=6 => 0x003f | ((rng.below(16) as u16) << 8),
        _ => (rng.below(0x40) as u16) | ((rng.below(16) as u16) << 8),
    } | 0x40;
    let mut status = ((rng.below(8) as u16) << 11) | ((rng.below(16) as u16 & 0xf) << 8);
    // C3 is bit 14, not bit 11.
    status = (status & !0x0800 & 0x3fff) | ((rng.below(8) as u16) << 11);
    if rng.chance(50) {
        status |= 0x4000;
    }
    if rng.chance(25) {
        status |= rng.below(0x80) as u16;
    }
    if status & !control & 0x3f != 0 {
        status |= 0x8080;
    }
    let tags: u8 = match rng.below(10) {
        0..=2 => 0xff,
        3..=4 => 0,
        _ => rng.next() as u8,
    };
    fx[0..2].copy_from_slice(&control.to_le_bytes());
    fx[2..4].copy_from_slice(&status.to_le_bytes());
    fx[4] = tags;
    fx[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
    for i in 0..8 {
        fx[32 + 16 * i..42 + 16 * i].copy_from_slice(&extended(rng));
    }
    for byte in &mut fx[160..416] {
        *byte = rng.next() as u8;
    }
    fx
}

/// What the arena holds before every case: runs of random bytes, small
/// integers, zeroes and ordinary doubles.
fn arena_image(rng: &mut Rng) -> Vec<u8> {
    let mut image = vec![0u8; ARENA_LEN];
    for block in image.chunks_mut(64) {
        match rng.below(4) {
            0 => {}
            1 => {
                for word in block.chunks_mut(8) {
                    word.copy_from_slice(&rng.below(1000).to_le_bytes());
                }
            }
            2 => {
                for word in block.chunks_mut(8) {
                    let value = (rng.below(2_000_000) as f64 - 1_000_000.0) / 64.0;
                    word.copy_from_slice(&value.to_le_bytes());
                }
            }
            _ => {
                for byte in block {
                    *byte = rng.next() as u8;
                }
            }
        }
    }
    image
}

/// What follows the opcode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Imm {
    None,
    /// One byte.
    B,
    /// Two or four bytes by operand size.
    Z,
    /// Two, four or eight bytes by operand size (`MOV r, imm`).
    V,
    /// `ENTER`'s word and byte.
    Enter,
}

/// One opcode the generator draws.
#[derive(Clone, Copy)]
struct Form {
    /// Whether it is on the `0F` page.
    two: bool,
    opcode: u8,
    /// No ModRM, a ModRM with any `reg` field, or one of these digits.
    modrm: Option<&'static [u8]>,
    imm: Imm,
    family: u8,
}

const ANY: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7];
const INT: u8 = 0;
const STACK: u8 = 1;
const X87: u8 = 2;

/// Every opcode the generator draws from.
fn forms() -> Vec<Form> {
    let mut forms = Vec::new();
    let mut add = |two: bool, opcode: u8, modrm: Option<&'static [u8]>, imm: Imm, family: u8| {
        forms.push(Form {
            two,
            opcode,
            modrm,
            imm,
            family,
        });
    };
    // The eight ALU rows.
    for row in 0..8u8 {
        for column in 0..4u8 {
            add(false, (row << 3) | column, Some(ANY), Imm::None, INT);
        }
        add(false, (row << 3) | 4, None, Imm::B, INT);
        add(false, (row << 3) | 5, None, Imm::Z, INT);
    }
    for opcode in 0x50..=0x5f {
        add(false, opcode, None, Imm::None, STACK);
    }
    add(false, 0x63, Some(ANY), Imm::None, INT);
    add(false, 0x68, None, Imm::Z, STACK);
    add(false, 0x69, Some(ANY), Imm::Z, INT);
    add(false, 0x6a, None, Imm::B, STACK);
    add(false, 0x6b, Some(ANY), Imm::B, INT);
    add(false, 0x80, Some(ANY), Imm::B, INT);
    add(false, 0x81, Some(ANY), Imm::Z, INT);
    add(false, 0x83, Some(ANY), Imm::B, INT);
    for opcode in 0x84..=0x8b {
        add(false, opcode, Some(ANY), Imm::None, INT);
    }
    add(false, 0x8d, Some(ANY), Imm::None, INT);
    add(false, 0x8f, Some(&[0]), Imm::None, STACK);
    for opcode in 0x90..=0x99 {
        add(false, opcode, None, Imm::None, INT);
    }
    add(false, 0x9e, None, Imm::None, INT);
    add(false, 0x9f, None, Imm::None, INT);
    add(false, 0xa8, None, Imm::B, INT);
    add(false, 0xa9, None, Imm::Z, INT);
    for opcode in 0xb0..=0xb7 {
        add(false, opcode, None, Imm::B, INT);
    }
    for opcode in 0xb8..=0xbf {
        add(false, opcode, None, Imm::V, INT);
    }
    // The shifts and rotates, three times over: they are the family with
    // the most undefined corners.
    for _ in 0..3 {
        add(false, 0xc0, Some(ANY), Imm::B, INT);
        add(false, 0xc1, Some(ANY), Imm::B, INT);
        for opcode in 0xd0..=0xd3 {
            add(false, opcode, Some(ANY), Imm::None, INT);
        }
        add(true, 0xa4, Some(ANY), Imm::B, INT);
        add(true, 0xa5, Some(ANY), Imm::None, INT);
        add(true, 0xac, Some(ANY), Imm::B, INT);
        add(true, 0xad, Some(ANY), Imm::None, INT);
        add(true, 0xb0, Some(ANY), Imm::None, INT);
        add(true, 0xb1, Some(ANY), Imm::None, INT);
        add(true, 0xba, Some(&[4, 5, 6, 7]), Imm::B, INT);
        for opcode in [0xa3, 0xab, 0xb3, 0xbb] {
            add(true, opcode, Some(ANY), Imm::None, INT);
        }
    }
    add(false, 0xc6, Some(&[0]), Imm::B, INT);
    add(false, 0xc7, Some(&[0]), Imm::Z, INT);
    for _ in 0..12 {
        add(false, 0xc8, None, Imm::Enter, STACK);
        add(false, 0xc9, None, Imm::None, STACK);
    }
    for opcode in [0xf5, 0xf8, 0xf9, 0xfc, 0xfd] {
        add(false, opcode, None, Imm::None, INT);
    }
    add(false, 0xf6, Some(&[0, 1]), Imm::B, INT);
    add(false, 0xf7, Some(&[0, 1]), Imm::Z, INT);
    add(false, 0xf6, Some(&[2, 3, 4, 5, 6, 7]), Imm::None, INT);
    add(false, 0xf7, Some(&[2, 3, 4, 5, 6, 7]), Imm::None, INT);
    add(false, 0xfe, Some(&[0, 1]), Imm::None, INT);
    add(false, 0xff, Some(&[0, 1]), Imm::None, INT);
    add(false, 0xff, Some(&[6]), Imm::None, STACK);
    add(true, 0x1f, Some(ANY), Imm::None, INT);
    for opcode in (0x40..=0x4f).chain(0x90..=0x9f) {
        add(true, opcode, Some(ANY), Imm::None, INT);
    }
    for opcode in [0xaf, 0xb6, 0xb7, 0xb8, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0, 0xc1] {
        add(true, opcode, Some(ANY), Imm::None, INT);
    }
    add(true, 0xc7, Some(&[1]), Imm::None, INT);
    for opcode in 0xc8..=0xcf {
        add(true, opcode, None, Imm::None, INT);
    }
    // The x87 escapes, as often as everything above together.
    let integer = forms.len();
    let mut add = |opcode: u8| {
        forms.push(Form {
            two: false,
            opcode,
            modrm: Some(ANY),
            imm: Imm::None,
            family: X87,
        });
    };
    for _ in 0..integer / 8 {
        for opcode in 0xd8..=0xdf {
            add(opcode);
        }
    }
    forms.push(Form {
        two: false,
        opcode: 0x9b,
        modrm: None,
        imm: Imm::None,
        family: X87,
    });
    forms
}

/// Whether the x87 instruction `opcode modrm` is one whose result is the
/// implementation's own, or that is not this test's to run.
fn skipped_x87(opcode: u8, modrm: u8) -> bool {
    // F2XM1, FYL2X, FPTAN, FPATAN, FYL2XP1, FSINCOS, FSIN, FCOS.
    opcode == 0xd9 && matches!(modrm, 0xf0..=0xf3 | 0xf9 | 0xfb | 0xfe | 0xff)
}

/// One generated case: the instruction and the state it starts from.
fn generate(rng: &mut Rng, forms: &[Form], only: Option<u8>) -> Input {
    loop {
        let form = rng.pick(forms);
        if only.is_some_and(|family| family != form.family) {
            continue;
        }
        let mut code = Vec::new();
        // Prefixes: an operand-size override, an address-size override, a
        // segment override long mode ignores, LOCK, a repeat prefix.
        let mut opsize = 4usize;
        if rng.chance(4) {
            code.push(rng.pick(&[0x26, 0x2e, 0x36, 0x3e]));
        }
        let addr32 = rng.chance(4);
        if addr32 {
            code.push(0x67);
        }
        if rng.chance(3) {
            code.push(0xf0);
        }
        if rng.chance(3) || (form.two && form.opcode == 0xb8) {
            code.push(rng.pick(&[0xf2, 0xf3, 0xf3]));
        }
        if rng.chance(15) {
            code.push(0x66);
            opsize = 2;
        }
        let rex = if rng.chance(45) {
            0x40 | rng.below(16) as u8
        } else {
            0
        };
        if rex != 0 {
            code.push(rex);
            if rex & 8 != 0 {
                opsize = 8;
            }
        }
        if form.two {
            code.push(0x0f);
        }
        code.push(form.opcode);

        let mut gpr = [0u64; 16];
        for value in &mut gpr {
            *value = if rng.chance(40) {
                pointer(rng)
            } else {
                interesting(rng)
            };
        }
        // The stack and the frame are usually real ones.
        if rng.chance(85) {
            gpr[4] = ARENA + 0x1000 - 0x200 + 8 * rng.below(0x80);
        }
        if rng.chance(70) {
            gpr[5] = ARENA + 0x1000 - 0x200 + 8 * rng.below(0x80);
        }
        if rng.chance(50) {
            gpr[1] = (gpr[1] & !0xff) | rng.below(72);
        }

        for value in &mut gpr {
            *value = settled(*value);
        }

        let mut rip_relative = None;
        if let Some(digits) = form.modrm {
            let reg = rng.pick(digits);
            let modrm = if rng.chance(45) {
                0xc0 | (reg << 3) | rng.below(8) as u8
            } else {
                (rng.below(3) as u8) << 6 | (reg << 3) | rng.below(8) as u8
            };
            if form.family == X87 && skipped_x87(form.opcode, modrm) {
                continue;
            }
            code.push(modrm);
            let (mode, rm) = (modrm >> 6, modrm & 7);
            if mode != 3 {
                let mut base = Some(rm | ((rex & 1) << 3));
                let mut index = None;
                let mut displacement = mode;
                if rm == 4 {
                    let sib = rng.next() as u8;
                    code.push(sib);
                    let i = ((sib >> 3) & 7) | ((rex & 2) << 2);
                    if i != 4 {
                        index = Some((i, sib >> 6));
                    }
                    base = Some((sib & 7) | ((rex & 1) << 3));
                    if sib & 7 == 5 && mode == 0 {
                        base = None;
                        displacement = 4;
                    }
                } else if rm == 5 && mode == 0 {
                    base = None;
                    displacement = 5;
                }
                // Aim the address at the arena most of the time.
                let aimed = rng.chance(90);
                if aimed {
                    if let Some(base) = base {
                        gpr[usize::from(base)] = pointer(rng);
                    }
                    if let Some((index, scale)) = index
                        && Some(index) != base
                    {
                        gpr[usize::from(index)] = rng.below(16) >> scale;
                    }
                }
                match displacement {
                    1 => code.push(if aimed {
                        (rng.below(64) as i64 - 32) as u8
                    } else {
                        rng.next() as u8
                    }),
                    2 => {
                        let d = if aimed {
                            (rng.below(512) as i32) - 256
                        } else {
                            rng.next() as i32
                        };
                        code.extend_from_slice(&d.to_le_bytes());
                    }
                    4 => {
                        let d = if aimed {
                            pointer(rng) as u32
                        } else {
                            rng.next() as u32
                        };
                        code.extend_from_slice(&d.to_le_bytes());
                    }
                    5 => {
                        rip_relative = Some(code.len());
                        code.extend_from_slice(&[0; 4]);
                    }
                    _ => {}
                }
            }
        }
        match form.imm {
            Imm::None => {}
            Imm::B => code.push(match rng.below(4) {
                0 => rng.below(8) as u8,
                1 => 0x1f + rng.below(4) as u8,
                _ => rng.next() as u8,
            }),
            Imm::Z | Imm::V => {
                let n = if form.imm == Imm::V {
                    opsize
                } else {
                    opsize.min(4)
                };
                code.extend_from_slice(&rng.next().to_le_bytes()[..n]);
            }
            Imm::Enter => {
                let size = match rng.below(4) {
                    0 => 0,
                    1 => rng.below(0x100) as u16,
                    2 => rng.next() as u16,
                    _ => 8 * rng.below(32) as u16,
                };
                code.extend_from_slice(&size.to_le_bytes());
                code.push(match rng.below(8) {
                    0..=2 => 0,
                    3 => 1,
                    4 => 2,
                    5 => rng.below(8) as u8,
                    6 => rng.below(32) as u8,
                    _ => rng.next() as u8,
                });
            }
        }
        if code.len() > 15 {
            continue;
        }
        if let Some(at) = rip_relative {
            let next = TEST + code.len() as u64;
            let target = if rng.chance(90) {
                pointer(rng)
            } else {
                // Away from the stub's own pages, which only the processor
                // has.
                next.wrapping_add(0x100_0000 + (rng.next() & 0xffff))
            };
            let d = target.wrapping_sub(next) as u32;
            code[at..at + 4].copy_from_slice(&d.to_le_bytes());
        }
        let flags = rng.next() & FLAGS;
        return Input {
            code,
            gpr,
            flags,
            fx: fx_image(rng),
        };
    }
}

/// Keep the full source and destination spans in the two-page arena
/// even for 64 descending qwords. Include aliases and partial overlaps.
fn string_input(rng: &mut Rng) -> Input {
    let op = rng.pick(&[0xa4, 0xa6, 0xaa, 0xac, 0xae]);
    let width = rng.pick(&[1, 2, 4, 8]);
    let mut code = Vec::new();
    if rng.chance(85) {
        if matches!(op, 0xa6 | 0xae) && rng.chance(50) {
            code.push(0xf2);
        } else {
            code.push(0xf3);
        }
    }
    if rng.chance(50) {
        code.push(0x67);
    }
    match width {
        2 => code.push(0x66),
        8 => code.push(0x48),
        _ => {}
    }
    code.push(op + u8::from(width != 1));
    let mut gpr = [0; 16];
    gpr[0] = if rng.chance(40) { 0 } else { rng.next() };
    gpr[1] = if rng.chance(50) {
        rng.pick(&[0, 1, 2, 3, 16, 32, 64])
    } else {
        rng.below(65)
    };
    gpr[4] = ARENA + 0x1800;
    let address = |rng: &mut Rng| {
        if rng.chance(50) {
            ARENA + 0x1000 + rng.below(65) - 32
        } else {
            ARENA + 0x400 + rng.below(0x1800)
        }
    };
    gpr[6] = address(rng);
    gpr[7] = match rng.below(4) {
        0 => gpr[6],
        1 => gpr[6] + rng.below(33) - 16,
        _ => address(rng),
    };
    Input {
        code,
        gpr,
        flags: rng.next() & FLAGS,
        fx: fx_image(rng),
    }
}

/// Concentrate on accesses near both ends of the stack without
/// changing the sequence of an ordinary seeded run.
fn frame_addresses(rng: &mut Rng, input: &mut Input) {
    let edge = |rng: &mut Rng| {
        let boundary = rng.pick(&[ARENA, ARENA + ARENA_LEN as u64]);
        boundary + rng.below(49) - 24
    };
    let sp = match rng.below(4) {
        0 => edge(rng),
        1 => ARENA + rng.below(256),
        _ => ARENA + 0x1000 + rng.below(32),
    };
    input.gpr[4] = sp;
    input.gpr[5] = match rng.below(6) {
        0 => 0x8000_0000_0000_0000,
        1 => sp + rng.below(65) - 32,
        2 => pointer(rng),
        _ => edge(rng),
    };
}

/// Intel SDM vol. 3A, "4-Level Paging and 5-Level Paging". When
/// CR4.LA57 is set, bits 63:57 must equal bit 56. With four levels
/// bits 63:48 must equal bit 47. CPUID alone cannot say which mode
/// the host kernel enabled. An actual page fault supplies that evidence.
fn wider_host_stack_fault(host_vector: u8, cr2: u64, core_vector: u8) -> bool {
    host_vector == 14
        && core_vector == 12
        && matches!(cr2 >> 56, 0 | 0xff)
        && !rsemu_cpu_x86::prot::canonical(cr2)
}

#[test]
fn only_a_page_fault_outside_the_four_level_range_explains_a_stack_fault() {
    for addr in [0x0000_8000_0000_0000, 0xff63_d800_7000_103d] {
        assert!(wider_host_stack_fault(14, addr, 12));
        assert!(!wider_host_stack_fault(13, addr, 12));
        assert!(!wider_host_stack_fault(14, addr, 17));
    }
    for addr in [
        0x7fff_ffff_ffff,
        0xffff_8000_0000_0000,
        1 << 56,
        0xfe00_0000_0000_0000,
    ] {
        assert!(!wider_host_stack_fault(14, addr, 12));
    }
}

/// What differs between the processor's outcome and the core's, as a short
/// list of names and a longer description.
fn difference(
    native: &Outcome,
    core: &Outcome,
    input: &Input,
    image: &[u8],
    wider_faults: &mut u64,
) -> Option<(String, String)> {
    const NAMES: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    let mut what = Vec::new();
    let mut detail = String::new();
    if native.signal == 11
        && core.signal == 7
        && wider_host_stack_fault(native.vector, native.cr2, core.vector)
    {
        *wider_faults += 1;
    } else if native.signal != core.signal {
        what.push("signal");
        detail += &format!(
            " signal: core {} cpu {} (vectors {} vs {}, rsp {:#x} rbp {:#x});",
            core.signal, native.signal, core.vector, native.vector, input.gpr[4], input.gpr[5]
        );
    }
    let opcode = signature(&input.code);
    if matches!(opcode.as_str(), "c8" | "c9") {
        if native.signal == core.signal && native.vector != core.vector {
            what.push("vector");
            detail += &format!(" vector: core {} cpu {};", core.vector, native.vector);
        }
        if native.vector == 14 && core.vector == 14 && core.cr2 != native.cr2 {
            what.push("address");
            detail += &format!(
                " fault address: core {:#x} cpu {:#x} (rsp {:#x} rbp {:#x});",
                core.cr2, native.cr2, input.gpr[4], input.gpr[5]
            );
        }
    }
    let mut registers = false;
    for i in 0..16 {
        if native.gpr[i] != core.gpr[i] {
            registers = true;
            detail += &format!(
                " {}: core {:#x} cpu {:#x} was {:#x};",
                NAMES[i], core.gpr[i], native.gpr[i], input.gpr[i]
            );
        }
    }
    if registers {
        what.push("reg");
    }
    let compared = !undefined_flags(input);
    if (native.flags ^ core.flags) & compared != 0 {
        what.push("flags");
        detail += &format!(
            " flags: core {:#x} cpu {:#x} was {:#x};",
            core.flags, native.flags, input.flags
        );
    }
    let word = |fx: &[u8; 512], at: usize| u16::from_le_bytes([fx[at], fx[at + 1]]);
    if word(&native.fx, 0) != word(&core.fx, 0) {
        what.push("fcw");
        detail += &format!(
            " fcw: core {:04x} cpu {:04x};",
            word(&core.fx, 0),
            word(&native.fx, 0)
        );
    }
    // One thing the core does not reproduce, and which is left out of the
    // comparison rather than counted against it: a partial remainder. With
    // `C2` set, how far `FPREM` got is the implementation's own business,
    // and the two do not stop at the same place.
    let partial = matches!(input.code.as_slice(), [.., 0xd9, 0xf5 | 0xf8])
        && word(&native.fx, 2) & 0x0400 != 0
        && word(&core.fx, 2) & 0x0400 != 0;
    let patched = if partial {
        let mut same = core.clone();
        same.fx[32..42].copy_from_slice(&native.fx[32..42]);
        same.tag = native.tag;
        Some(same)
    } else {
        None
    };
    let core = patched.as_ref().unwrap_or(core);
    if word(&native.fx, 2) != word(&core.fx, 2) {
        what.push("fsw");
        detail += &format!(
            " fsw: core {:04x} cpu {:04x} was {:04x} (fcw {:04x} tags {:02x});",
            word(&core.fx, 2),
            word(&native.fx, 2),
            word(&input.fx, 2),
            word(&input.fx, 0),
            input.fx[4],
        );
    }
    if native.fx[4] != core.fx[4] || native.tag != core.tag {
        what.push("ftw");
        detail += &format!(
            " ftw: core {:02x}/{:04x?} cpu {:02x}/{:04x?} was {:02x};",
            core.fx[4], core.tag, native.fx[4], native.tag, input.fx[4]
        );
    }
    let mut stack = false;
    for i in 0..8 {
        let at = 32 + 16 * i;
        if native.fx[at..at + 10] != core.fx[at..at + 10] {
            stack = true;
            let hex = |b: &[u8]| {
                b.iter()
                    .rev()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            };
            detail += &format!(
                " r{i}: core {} cpu {} was {};",
                hex(&core.fx[at..at + 10]),
                hex(&native.fx[at..at + 10]),
                hex(&input.fx[at..at + 10])
            );
        }
    }
    if stack {
        what.push("st");
    }
    if stack || word(&native.fx, 2) != word(&core.fx, 2) {
        let hex = |at: usize| {
            input.fx[at..at + 10]
                .iter()
                .rev()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        detail += &format!(" (st0 {} st1 {})", hex(32), hex(48));
    }
    if native.fx[24..28] != core.fx[24..28] || native.fx[160..416] != core.fx[160..416] {
        what.push("sse");
    }
    // `ENTER` that faults: the processor has made its pushes by the time
    // the write at the new stack pointer faults, and the core makes none
    // (`Exec::enter`, and `docs/cpu/x86.md` on stores that tear).
    let torn_enter = opcode == "c8" && native.signal != 0;
    if native.arena != core.arena && !torn_enter {
        what.push("mem");
        let first = (0..ARENA_LEN)
            .find(|i| native.arena[*i] != core.arena[*i])
            .unwrap_or(0);
        let last = (0..ARENA_LEN)
            .rfind(|i| native.arena[*i] != core.arena[*i])
            .unwrap_or(0);
        let end = (last + 1).min(first + 32);
        detail += &format!(
            " mem {:#x}..{:#x}: core {:02x?} cpu {:02x?} was {:02x?} (rsp {:#x} rbp {:#x});",
            ARENA + first as u64,
            ARENA + last as u64 + 1,
            &core.arena[first..end],
            &native.arena[first..end],
            &image[first..end],
            input.gpr[4],
            input.gpr[5],
        );
    }
    (!what.is_empty()).then(|| (what.join("+"), detail))
}

/// The flags the manuals leave undefined after this instruction (*Intel SDM*
/// volume 2, each instruction's "Flags Affected"), which are not compared:
/// the core has its own answers for them, held to other parts by other
/// tests, and they are not this test's to reopen.
fn undefined_flags(input: &Input) -> u64 {
    const CF: u64 = 0x1;
    const PF: u64 = 0x4;
    const AF: u64 = 0x10;
    const ZF: u64 = 0x40;
    const SF: u64 = 0x80;
    const OF: u64 = 0x800;
    let code = &input.code;
    let mut at = 0;
    let mut wide = false;
    let mut repeat = false;
    while at < code.len()
        && matches!(
            code[at],
            0x26 | 0x2e | 0x36 | 0x3e | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x40..=0x4f
        )
    {
        wide = code[at] & 0xf8 == 0x48;
        repeat |= code[at] == 0xf3;
        at += 1;
    }
    let two = code.get(at) == Some(&0x0f);
    if two {
        at += 1;
    }
    let opcode = code.get(at).copied().unwrap_or(0);
    let digit = code.get(at + 1).map_or(0, |modrm| (modrm >> 3) & 7);
    let last = u64::from(*code.last().unwrap_or(&0));
    let cl = input.gpr[1] & 0xff;
    let masked = |count: u64| count & if wide { 0x3f } else { 0x1f };
    // A shift's overflow flag is defined for a count of one only.
    let overflow = |count: u64| if masked(count) == 1 { 0 } else { OF };
    match (two, opcode) {
        (false, 0xc0 | 0xc1 | 0xd0..=0xd3) => {
            let count = match opcode {
                0xc0 | 0xc1 => last,
                0xd0 | 0xd1 => 1,
                _ => cl,
            };
            overflow(count) | if digit >= 4 { AF } else { 0 }
        }
        (true, 0xa4 | 0xac) => AF | overflow(last),
        (true, 0xa5 | 0xad) => AF | overflow(cl),
        (true, 0xaf) | (false, 0x69 | 0x6b) => SF | ZF | AF | PF,
        (false, 0xf6 | 0xf7) => match digit {
            0 | 1 => AF,
            4 | 5 => SF | ZF | AF | PF,
            6 | 7 => CF | OF | SF | ZF | AF | PF,
            _ => 0,
        },
        (true, 0xbc | 0xbd) if repeat => OF | SF | PF | AF,
        (true, 0xbc | 0xbd) => CF | OF | SF | AF | PF,
        (true, 0xa3 | 0xab | 0xb3 | 0xbb | 0xba) => OF | SF | AF | PF,
        // AND, OR, XOR and TEST.
        (false, 0x08..=0x0d | 0x20..=0x25 | 0x30..=0x35 | 0x84 | 0x85 | 0xa8 | 0xa9) => AF,
        (false, 0x80 | 0x81 | 0x83) if matches!(digit, 1 | 4 | 6) => AF,
        _ => 0,
    }
}

/// The opcode a case is filed under: its bytes up to and including the
/// opcode, without the prefixes, and the ModRM byte's digit where there is
/// one.
fn signature(code: &[u8]) -> String {
    let mut at = 0;
    while at < code.len()
        && matches!(
            code[at],
            0x26 | 0x2e | 0x36 | 0x3e | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x40..=0x4f
        )
    {
        at += 1;
    }
    let mut out = String::new();
    if code.get(at) == Some(&0x0f) {
        out += "0f ";
        at += 1;
    }
    let opcode = code.get(at).copied().unwrap_or(0);
    out += &format!("{opcode:02x}");
    if let Some(modrm) = code.get(at + 1)
        && (0xd8..=0xdf).contains(&opcode)
        && out.len() == 2
    {
        if *modrm >= 0xc0 {
            out += &format!(" {modrm:02x}");
        } else {
            out += &format!(" /{}", (modrm >> 3) & 7);
        }
    }
    out
}

#[test]
fn the_core_and_the_processor_agree_on_single_instructions() {
    let Some(cases) = std::env::var("RSEMU_X86_NATIVE_DIFF")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
    else {
        eprintln!("RSEMU_X86_NATIVE_DIFF is not set to a case count: skipped");
        return;
    };
    let seed = std::env::var("RSEMU_X86_NATIVE_SEED")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1);
    let family = std::env::var("RSEMU_X86_NATIVE_ONLY");
    let only = match family.as_deref() {
        Ok("int") => Some(INT),
        Ok("stack") => Some(STACK),
        Ok("x87") => Some(X87),
        _ => None,
    };
    let report_only = std::env::var("RSEMU_X86_NATIVE_REPORT").is_ok();
    let examples = std::env::var("RSEMU_X86_NATIVE_EXAMPLES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1);
    let Some(mut native) = native::Native::new() else {
        eprintln!("the fixed addresses are taken in this process: skipped");
        return;
    };
    #[allow(unused_mut)]
    let mut cores = vec![Core::new("interp", Engine::Interp)];
    #[cfg(all(feature = "cpu-x86-lift", feature = "jit"))]
    {
        cores.push(Core::new("jit", Engine::Jit));
        cores.push(Core::new("jit-host", Engine::JitHost));
    }

    let mut rng = Rng(seed);
    let frames = family.as_deref() == Ok("frame");
    let strings = family.as_deref() == Ok("strings");
    let mut forms = forms();
    if frames {
        forms.retain(|f| !f.two && matches!(f.opcode, 0xc8 | 0xc9));
    }
    let image = arena_image(&mut rng);
    // signature and what differs -> (count, first example)
    let mut found: BTreeMap<String, (u64, Vec<String>)> = BTreeMap::new();
    let mut total = 0u64;
    // How many cases reached the one x87 response that is a different
    // *result*: an overflow or underflow the control word leaves unmasked.
    let mut trapped = 0u64;
    let mut wider_faults = 0;
    for case in 0..cases {
        let mut input = if strings {
            string_input(&mut rng)
        } else {
            generate(&mut rng, &forms, only)
        };
        if frames {
            frame_addresses(&mut rng, &mut input);
        }
        native.reset_arena(&image);
        let want = native.run(&input);
        if strings {
            assert_eq!(
                want.signal, 0,
                "string case {case} must stay inside the arena"
            );
        }
        let word = |fx: &[u8; 512], at: usize| u16::from_le_bytes([fx[at], fx[at + 1]]);
        if word(&want.fx, 2) & !word(&input.fx, 2) & !word(&input.fx, 0) & 0x18 != 0 {
            trapped += 1;
        }
        for core in &cores {
            let got = core.run(&input, &image);
            if let Some((what, detail)) = difference(&want, &got, &input, &image, &mut wider_faults)
            {
                total += 1;
                let key = format!("{} [{}] {}", signature(&input.code), core.name, what);
                let bytes: Vec<String> = input.code.iter().map(|b| format!("{b:02x}")).collect();
                let entry = found.entry(key).or_insert_with(|| (0, Vec::new()));
                entry.0 += 1;
                if entry.1.len() < examples {
                    entry
                        .1
                        .push(format!("case {case} {}:{}", bytes.join(" "), detail));
                }
            }
        }
    }
    drop(native);
    for (key, (count, shown)) in &found {
        eprintln!("{count:6}  {key}");
        for example in shown {
            eprintln!("        {example}");
        }
    }
    if wider_faults != 0 {
        eprintln!("{wider_faults} engine comparisons raised #SS where the 57-bit host raised #PF");
    }
    eprintln!("{total} mismatches in {cases} cases (seed {seed})");
    eprintln!("{trapped} cases raised an unmasked x87 overflow or underflow");
    assert!(
        report_only || total == 0,
        "the core and the processor disagree; the list is above"
    );
}
