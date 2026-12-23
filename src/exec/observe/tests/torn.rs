//! Instructions that store in more than one transfer, or that store and
//! move a register, at the edge of memory they may not write: whichever
//! way the store is refused, an instruction that faults has stored nothing
//! and moved nothing, and an observer has been shown no store.
//!
//! The edge is made three ways — a page the address space refuses as not
//! mapped, one it refuses as read-only (a level-3 host's pages), and, in
//! long mode, a page the guest's own tables do not map — and put on either
//! side of the operand: above it for an operand that is written upwards,
//! and below it for the stack, whose pushes descend into it.

use crate::testkit::descriptor;

use super::refused::{Refusal, refuse};
use super::*;
use crate::hostexit::FaultDetail;

/// What is at the edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hole {
    /// A page the address space refuses.
    Space(Refusal),
    /// Linear addresses the page tables do not map. Long mode only.
    Tables,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum World {
    Pm16,
    Pm32,
    Long,
}

use World::{Long, Pm16, Pm32};

const ALL: &[World] = &[Pm16, Pm32, Long];
const WIDE: &[World] = &[Pm32, Long];
const NARROW: &[World] = &[Pm16, Pm32];

/// Where the edge is: the linear address of the first byte past the memory
/// that may be written (`below` false) or of the first byte of it (`below`
/// true, the hole under the stack), and the same physically.
fn edge(world: World, hole: Hole, below: bool) -> (u64, u64) {
    match (world, hole, below) {
        (Pm16, ..) => (DATA16 + 0x5000, DATA16 + 0x5000),
        (Pm32, ..) => (0x30_1000, 0x30_1000),
        (Long, Hole::Space(_), _) => (ALIAS + 0x5000, ALIASED + 0x5000),
        // Nothing is mapped above the alias, and its first page table entry
        // is taken away to make a hole under it.
        (Long, Hole::Tables, false) => (ALIAS + 0x20_0000, ALIASED + 0x20_0000),
        (Long, Hole::Tables, true) => (ALIAS, ALIASED),
    }
}

/// A linear address as the world's data segment offsets it.
fn offset(world: World, linear: u64) -> u64 {
    if world == Pm16 {
        linear - DATA16
    } else {
        linear
    }
}

/// `opcode` and a ModRM byte with register field `reg` addressing linear
/// `target` absolutely, then `immediate`.
fn mem(world: World, opcode: &[u8], reg: u8, target: u64, immediate: &[u8]) -> Vec<u8> {
    let mut code = Vec::from(opcode);
    match world {
        Pm16 => {
            code.push(reg << 3 | 6);
            code.extend_from_slice(&(offset(world, target) as u16).to_le_bytes());
        }
        Pm32 => {
            code.push(reg << 3 | 5);
            code.extend_from_slice(&(target as u32).to_le_bytes());
        }
        Long => {
            code.extend_from_slice(&[reg << 3 | 4, 0x25]);
            code.extend_from_slice(&(target as u32).to_le_bytes());
        }
    }
    code.extend_from_slice(immediate);
    code
}

/// One instruction and where it stands relative to the edge.
struct Case {
    what: &'static str,
    worlds: &'static [World],
    /// Executed before the hole is made: something on the x87 stack.
    prelude: &'static [u8],
    /// The hole is below the operand, which is the stack: `at` bytes of it
    /// are above the edge. Otherwise the operand starts `at` bytes before
    /// an edge above it.
    stack: bool,
    at: fn(World) -> u64,
    /// The instruction, given the linear address `at` makes.
    code: fn(World, u64) -> Vec<u8>,
}

/// The bytes of an item on the stack.
fn item(world: World) -> u64 {
    match world {
        Pm16 => 2,
        Pm32 => 4,
        Long => 8,
    }
}

const CASES: &[Case] = &[
    Case {
        what: "cmpxchg8b [edge - 4]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0x0f, 0xc7], 1, t, &[]),
    },
    Case {
        what: "lock cmpxchg8b [edge - 4]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0xf0, 0x0f, 0xc7], 1, t, &[]),
    },
    Case {
        what: "cmpxchg8b [edge - 1]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0xc7], 1, t, &[]),
    },
    Case {
        what: "cmpxchg [edge - 1], cx/ecx",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0xb1], 1, t, &[]),
    },
    Case {
        what: "lock cmpxchg [edge - 1], cx/ecx",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0xf0, 0x0f, 0xb1], 1, t, &[]),
    },
    Case {
        what: "xchg [edge - 1], ax/eax",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x87], 0, t, &[]),
    },
    Case {
        what: "xadd [edge - 1], ax/eax",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0xc1], 0, t, &[]),
    },
    Case {
        what: "add [edge - 1], ax/eax",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x01], 0, t, &[]),
    },
    Case {
        what: "lock add [edge - 1], ax/eax",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0xf0, 0x01], 0, t, &[]),
    },
    Case {
        what: "bts [edge - 1], 3",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0xba], 5, t, &[3]),
    },
    Case {
        what: "lock btc [edge - 1], 3",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0xf0, 0x0f, 0xba], 7, t, &[3]),
    },
    Case {
        what: "shld [edge - 1], ax/eax, 4",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0xa4], 0, t, &[4]),
    },
    Case {
        what: "pop [edge - 1]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x8f], 0, t, &[]),
    },
    Case {
        what: "movs [edi = edge - 1]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |_, _| alloc::vec![0xa5],
    },
    Case {
        what: "stos [edi = edge - 1]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |_, _| alloc::vec![0xab],
    },
    Case {
        what: "sgdt [edge - 3]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 3,
        code: |w, t| mem(w, &[0x0f, 0x01], 0, t, &[]),
    },
    Case {
        what: "sidt [edge - 1]",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0x0f, 0x01], 1, t, &[]),
    },
    Case {
        what: "fbstp [edge - 5]",
        worlds: ALL,
        prelude: &[0xd9, 0xe8],
        stack: false,
        at: |_| 5,
        code: |w, t| mem(w, &[0xdf], 6, t, &[]),
    },
    Case {
        what: "fbstp [edge - 9]",
        worlds: ALL,
        prelude: &[0xd9, 0xe8],
        stack: false,
        at: |_| 9,
        code: |w, t| mem(w, &[0xdf], 6, t, &[]),
    },
    Case {
        what: "fistp qword [edge - 4]",
        worlds: ALL,
        prelude: &[0xd9, 0xe8],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0xdf], 7, t, &[]),
    },
    Case {
        what: "fstp qword [edge - 1]",
        worlds: ALL,
        prelude: &[0xd9, 0xe8],
        stack: false,
        at: |_| 1,
        code: |w, t| mem(w, &[0xdd], 3, t, &[]),
    },
    Case {
        what: "fisttp qword [edge - 4]",
        worlds: ALL,
        prelude: &[0xd9, 0xe8],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0xdd], 1, t, &[]),
    },
    Case {
        what: "movq [edge - 4], mm1",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0x0f, 0x7f], 1, t, &[]),
    },
    Case {
        what: "movhps [edge - 4], xmm1",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 4,
        code: |w, t| mem(w, &[0x0f, 0x17], 1, t, &[]),
    },
    Case {
        what: "movups [edge - 12], xmm1",
        worlds: ALL,
        prelude: &[],
        stack: false,
        at: |_| 12,
        code: |w, t| mem(w, &[0x0f, 0x11], 1, t, &[]),
    },
    Case {
        what: "vextractf128 [edge - 8], ymm1, 1",
        worlds: WIDE,
        prelude: &[],
        stack: false,
        at: |_| 8,
        code: |w, t| mem(w, &[0xc4, 0xe3, 0x7d, 0x19], 1, t, &[1]),
    },
    Case {
        what: "vmovups [edge - 20], ymm1",
        worlds: WIDE,
        prelude: &[],
        stack: false,
        at: |_| 20,
        code: |w, t| mem(w, &[0xc5, 0xfc, 0x11], 1, t, &[]),
    },
    Case {
        what: "pextrd [edge - 2], xmm1, 1",
        worlds: WIDE,
        prelude: &[],
        stack: false,
        at: |_| 2,
        code: |w, t| mem(w, &[0x66, 0x0f, 0x3a, 0x16], 1, t, &[1]),
    },
    // The stack, descending into the hole.
    Case {
        what: "push ax/eax/rax, one byte of it above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: |_| 1,
        code: |_, _| alloc::vec![0x50],
    },
    Case {
        what: "pusha, three registers above the hole",
        worlds: NARROW,
        prelude: &[],
        stack: true,
        at: |w| 3 * item(w),
        code: |_, _| alloc::vec![0x60],
    },
    Case {
        what: "pusha, half a register above the hole",
        worlds: NARROW,
        prelude: &[],
        stack: true,
        at: |w| 4 * item(w) + item(w) / 2,
        code: |_, _| alloc::vec![0x60],
    },
    Case {
        what: "enter 8, 2 with one item above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: item,
        code: |_, _| alloc::vec![0xc8, 0x08, 0x00, 0x02],
    },
    Case {
        what: "enter 8, 3 with two items above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: |w| 2 * item(w),
        code: |_, _| alloc::vec![0xc8, 0x08, 0x00, 0x03],
    },
    Case {
        what: "enter 0x40, 0 with the frame's item above the hole and its locals in it",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: item,
        code: |_, _| alloc::vec![0xc8, 0x40, 0x00, 0x00],
    },
    Case {
        what: "call far, the selector above the hole",
        worlds: NARROW,
        prelude: &[],
        stack: true,
        at: item,
        code: |w, _| match w {
            Pm16 => alloc::vec![0x9a, 0x00, 0x02, 0x18, 0x00],
            _ => {
                let mut code = alloc::vec![0x9a];
                code.extend_from_slice(&((at::CODE0 + 0x200) as u32).to_le_bytes());
                code.extend_from_slice(&[0x08, 0x00]);
                code
            }
        },
    },
    Case {
        what: "int 0x40, the flags above the hole",
        worlds: NARROW,
        prelude: &[],
        stack: true,
        at: item,
        code: |_, _| alloc::vec![0xcd, 0x40],
    },
    Case {
        what: "int 0x40, the flags and the selector above the hole",
        worlds: NARROW,
        prelude: &[],
        stack: true,
        at: |w| 2 * item(w),
        code: |_, _| alloc::vec![0xcd, 0x40],
    },
    Case {
        what: "int 0x40 in 64-bit mode, the stack segment and pointer above the hole",
        worlds: &[Long],
        prelude: &[],
        stack: true,
        // The frame is aligned down to sixteen bytes first.
        at: |_| 0x18,
        code: |_, _| alloc::vec![0xcd, 0x40],
    },
    Case {
        what: "call near, half the return address above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: |w| item(w) / 2,
        code: |w, _| match w {
            Pm16 => alloc::vec![0xe8, 0x00, 0x01],
            _ => alloc::vec![0xe8, 0x00, 0x01, 0x00, 0x00],
        },
    },
    Case {
        what: "push [mem], half of it above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: |w| item(w) / 2,
        code: |w, t| mem(w, &[0xff], 6, t + 0x200, &[]),
    },
    Case {
        what: "pushf, one byte above the hole",
        worlds: ALL,
        prelude: &[],
        stack: true,
        at: |_| 1,
        code: |_, _| alloc::vec![0x9c],
    },
];

/// Everything a guest could see change: the registers, the x87 unit, and
/// the page of memory beside the hole.
fn visible(pc: &Pc, beside: u64) -> (crate::Regs, crate::fpu::X87, Vec<u8>) {
    let ram = (0..0x1000)
        .map(|i| pc.ram.read_u8(beside + i).unwrap())
        .collect();
    (pc.regs(), pc.cpu.x87(), ram)
}

#[test]
fn an_instruction_that_faults_at_the_edge_has_stored_nothing_and_moved_nothing() {
    let mut failures = Vec::new();
    for case in CASES {
        for &world in case.worlds {
            let holes: &[Hole] = if world == Long {
                &[
                    Hole::Space(Refusal::Unmapped),
                    Hole::Space(Refusal::ReadOnly),
                    Hole::Tables,
                ]
            } else {
                &[
                    Hole::Space(Refusal::Unmapped),
                    Hole::Space(Refusal::ReadOnly),
                ]
            };
            for &hole in holes {
                let what = alloc::format!("{}, {world:?}, {hole:?}", case.what);
                let pc = match world {
                    Pm16 => pm16(),
                    Pm32 => pm32(),
                    Long => long(),
                };
                pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
                // Somewhere for a far call and an interrupt to go.
                pc.gdt(3, descriptor(CODE16, 0xffff, rights::CODE16));
                let (kind, handler) = if world == Pm16 {
                    (sys_type::INT_GATE16, (0x18, 0x200))
                } else {
                    (sys_type::INT_GATE32, (0x08, at::CODE0 as u32 + 0x200))
                };
                pc.idt(0x40, gate(handler.0, handler.1, kind, 0));
                if world == Long {
                    // A 64-bit code segment, and a gate of sixteen bytes to
                    // it where long mode looks for vector 0x40.
                    let code64 = ar::PRESENT | ar::S | ar::CODE | ar::RW | ar::L;
                    pc.gdt(4, descriptor(0, 0xffff_ffff, code64));
                    let (low, high) = gate(0x20, at::CODE0 as u32 + 0x200, kind, 0);
                    let mut entry = [0u8; 16];
                    entry[..4].copy_from_slice(&low.to_le_bytes());
                    entry[4..8].copy_from_slice(&high.to_le_bytes());
                    pc.write(at::IDT + 0x40 * 16, &entry);
                }
                let (origin, code_at) = match world {
                    Pm16 => (IP16, CODE16 + IP16),
                    _ => (at::CODE0, at::CODE0),
                };
                pc.write(code_at + 0x100, &[0xf4; 0x200]);

                let (linear, physical) = edge(world, hole, case.stack);
                let distance = (case.at)(world);
                // The memory beside the hole: below an edge above the
                // operand, and above one below the stack.
                let (target, beside) = if case.stack {
                    (linear + distance, physical)
                } else {
                    (linear - distance, physical - 0x1000)
                };
                pc.write(beside, &[0xee; 0x1000]);
                // And the refused page's own RAM, which is what is there
                // once the page is.
                if let Hole::Space(_) = hole {
                    let page = if case.stack {
                        physical - 0x1000
                    } else {
                        physical
                    };
                    pc.write(page, &[0xee; 0x1000]);
                }
                let code = (case.code)(world, target);
                let starts = load(&pc, code_at, &[case.prelude, &code]);
                let pc_of = origin + starts[1];

                let mut regs = pc.regs();
                // What `CMPXCHG` and `CMPXCHG8B` have to hold to match.
                regs.rax = 0xeeee_eeee_eeee_eeee;
                regs.rdx = 0xeeee_eeee_eeee_eeee;
                regs.rbx = 0x1111_1111;
                regs.rcx = 0x2222_2222;
                if case.stack {
                    regs.rsp = offset(world, target);
                    // A frame for `ENTER` to copy from, well above.
                    regs.rbp = offset(world, linear + 0x800);
                    regs.rsi = offset(world, linear + 0x400);
                } else {
                    regs.rdi = offset(world, target);
                    regs.rsi = offset(world, linear - 0x800);
                    // A stack for `POP` to take from.
                    regs.rsp = offset(world, linear - 0x400);
                }
                pc.cpu.set_regs(regs);
                {
                    let mut session = pc.cpu.session.lock();
                    session.state.sse.xmm[1] = [0x0102_0304_0506_0708, 0x1112_1314_1516_1718];
                    session.state.sse.ymm_hi[1] = [0x2122_2324_2526_2728, 0x3132_3334_3536_3738];
                }
                if !case.prelude.is_empty() {
                    assert_ne!(pc.cpu.step(), 0);
                }
                // `MM1` after the prelude, which would otherwise find the
                // register stack full.
                if case.prelude.is_empty() {
                    pc.cpu
                        .session
                        .lock()
                        .state
                        .x87
                        .set_mm(1, 0x4142_4344_4546_4748);
                }
                let mapping = match hole {
                    Hole::Space(how) => {
                        let page = if case.stack {
                            physical - 0x1000
                        } else {
                            physical
                        };
                        Some(refuse(&pc, page, how))
                    }
                    Hole::Tables => {
                        if case.stack {
                            pc.write(PDIR + 8, &[0; 8]);
                        }
                        None
                    }
                };
                let before = visible(&pc, beside);
                let log = watch_all(&pc);

                let (_, exit) = pc.cpu.step_to_exit();
                let Some(exit) = exit else {
                    failures.push(alloc::format!("{what}: no fault"));
                    continue;
                };
                let detail = (exit.reason == ExitReason::FAULT)
                    .then(|| FaultDetail::from_detail(exit.detail));
                // A page fault, and for a write unless the instruction
                // loads its operand first and the page cannot be read
                // either.
                let loads = hole != Hole::Space(Refusal::ReadOnly) && !case.stack;
                let expected =
                    exit.access == Access::Write || (loads && exit.access == Access::Read);
                if detail.map(|d| d.vector) != Some(14) || !expected {
                    failures.push(alloc::format!("{what}: not a page fault but {exit:?}"));
                    continue;
                }
                let refused = if case.stack {
                    linear - 0x1000..linear
                } else {
                    linear..linear + 0x1000
                };
                if !refused.contains(&exit.address) {
                    failures.push(alloc::format!(
                        "{what}: the fault names {:#x}, which is not in the hole",
                        exit.address
                    ));
                }
                if exit.pc != pc_of {
                    failures.push(alloc::format!("{what}: pc {:#x}", exit.pc));
                }
                let after = visible(&pc, beside);
                if after.2 != before.2 {
                    let first = after.2.iter().zip(&before.2).position(|(a, b)| a != b);
                    failures.push(alloc::format!("{what}: torn at byte {first:?} of the page"));
                }
                if after.0 != before.0 {
                    failures.push(alloc::format!(
                        "{what}: registers moved, {:x?} and not {:x?}",
                        after.0,
                        before.0
                    ));
                }
                if after.1 != before.1 {
                    failures.push(alloc::format!(
                        "{what}: the x87 unit moved, {:x?} and not {:x?}",
                        after.1,
                        before.1
                    ));
                }
                let stores: Vec<MemAccess> =
                    log.take().into_iter().filter(|a| a.is_store()).collect();
                if !stores.is_empty() {
                    failures.push(alloc::format!("{what}: reported {stores:?}"));
                }

                // With the page there the instruction is made, and stores.
                let Some(mapping) = mapping else { continue };
                pc.cpu
                    .space()
                    .unwrap()
                    .topology()
                    .unmap(mapping)
                    .expect("the mapping is there");
                let (_, exit) = pc.cpu.step_to_exit();
                if exit.is_some() {
                    failures.push(alloc::format!("{what}: with the page there, {exit:?}"));
                }
                if !log.take().iter().any(MemAccess::is_store) {
                    failures.push(alloc::format!("{what}: with the page there, no store"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_repeated_store_that_faults_has_stored_whole_elements_and_counted_them() {
    // A repeated string instruction is the one that may stop part-way: it
    // is restartable by its registers. What it has stored when it faults
    // is exactly the elements its count and pointer say, and no part of
    // the one that faulted.
    for world in [Pm16, Pm32, Long] {
        for hole in [Refusal::Unmapped, Refusal::ReadOnly] {
            for (what, code, bytes) in [
                ("rep stos", &[0xf3, 0xab][..], item(world).min(4)),
                ("rep movs", &[0xf3, 0xa5][..], item(world).min(4)),
                ("rep stosb", &[0xf3, 0xaa][..], 1),
            ] {
                let what = alloc::format!("{what}, {world:?}, {hole:?}");
                let pc = match world {
                    Pm16 => pm16(),
                    Pm32 => pm32(),
                    Long => long(),
                };
                pc.cpu.set_exit_mask(ExitMask::NONE.with(ExitReason::FAULT));
                let (linear, physical) = edge(world, Hole::Space(hole), false);
                let (origin, code_at) = match world {
                    Pm16 => (IP16, CODE16 + IP16),
                    _ => (at::CODE0, at::CODE0),
                };
                load(&pc, code_at, &[code]);
                pc.write(physical - 0x1000, &[0xee; 0x2000]);
                pc.write(physical - 0x800, &[0x5a; 0x40]);
                // Three whole elements and all but one byte of a fourth —
                // or, a byte at a time, three bytes — before the edge.
                let room = 3 * bytes + (bytes - 1);
                let mut regs = pc.regs();
                regs.rax = 0x5a5a_5a5a_5a5a_5a5a;
                regs.rcx = 8;
                regs.rdi = offset(world, linear - room);
                regs.rsi = offset(world, linear - 0x800);
                pc.cpu.set_regs(regs);
                refuse(&pc, physical, hole);
                let log = watch_all(&pc);
                let exit = step_to_exit(&pc).unwrap_or_else(|| panic!("{what}: no fault"));
                assert_eq!(exit.reason, ExitReason::FAULT, "{what}");
                assert_eq!(exit.access, Access::Write, "{what}");
                assert_eq!(exit.pc, origin, "{what}");
                let after = pc.regs();
                assert_eq!(after.rip, origin, "{what}: to be made again");
                assert_eq!(after.rcx, 5, "{what}: three elements done");
                assert_eq!(after.rdi, regs.rdi + 3 * bytes, "{what}");
                for i in 0..0x1000 - 0x800 - 0x40 {
                    let at = physical - 0x1000 + 0x840 + i;
                    let stored = (0x1000 - 0x840 - i) <= room && (0x1000 - 0x840 - i) > bytes - 1;
                    let wanted = if stored { 0x5a } else { 0xee };
                    assert_eq!(pc.ram.read_u8(at).unwrap(), wanted, "{what}: byte {i}");
                }
                let stores: Vec<MemAccess> =
                    log.take().into_iter().filter(|a| a.is_store()).collect();
                assert_eq!(stores.len(), 3, "{what}: {stores:?}");
            }
        }
    }
}
