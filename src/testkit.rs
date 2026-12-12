//! A bare 32-bit machine around the core, for tests: 4 MiB of RAM at zero,
//! a ROM window at the top of the address space, a port space, and the
//! descriptor tables at fixed addresses.
//!
//! Not API. The core's own tests (`tests.rs`) are written against it, and so
//! are the PC family's tests that put a real local APIC in front of the core
//! (`dev/pc/apic/cpu_tests.rs`); once the families are crates that second
//! user is another crate, so the harness is `pub` under `test-support`
//! (`docs/split/design.md` §4).
//!
//! Every number is a statement out of the *80386 Programmer's Reference
//! Manual* or the *Intel SDM*, as the tests that use it say.

#![allow(missing_docs)]

use alloc::sync::Arc;

use crate::core::space::{AddressSpace, RamStore, Region};

use super::isa;
use super::prot::{SegReg, Sys, ar, cr0};
use super::{Config, Features, Regs, Variant, X86, flags};

/// Where the test machine puts things, so the numbers in each test mean
/// something.
pub mod at {
    /// The global descriptor table.
    pub const GDT: u64 = 0x1000;
    /// The interrupt descriptor table.
    pub const IDT: u64 = 0x1800;
    /// The task state segment.
    pub const TSS: u64 = 0x2000;
    /// Ring-0 code.
    pub const CODE0: u64 = 0x3000;
    /// Ring-3 code.
    pub const CODE3: u64 = 0x4000;
    /// The page directory.
    pub const PDIR: u64 = 0x5000;
    /// The first page table.
    pub const PTAB: u64 = 0x6000;
    /// Scratch, for a test to write a marker into.
    pub const MARK: u64 = 0x7000;
    /// The top of the ring-0 stack.
    pub const STACK0: u64 = 0x9000;
    /// The top of the ring-3 stack.
    pub const STACK3: u64 = 0xa000;
}

/// Access-rights words for the descriptors these tests build.
pub mod rights {
    use crate::cpu::x86::prot::ar;
    /// An executable, readable 32-bit code segment at privilege 0.
    pub const CODE32: u32 = ar::PRESENT | ar::S | ar::CODE | ar::RW | ar::DB;
    /// A writable 32-bit data segment at privilege 0.
    pub const DATA32: u32 = ar::PRESENT | ar::S | ar::RW | ar::DB;
    /// An executable, readable 16-bit code segment — no `D` bit.
    pub const CODE16: u32 = ar::PRESENT | ar::S | ar::CODE | ar::RW;
    /// A writable 16-bit data segment — no `B` bit, so `SP` moves in sixteen.
    pub const DATA16: u32 = ar::PRESENT | ar::S | ar::RW;
    /// The same at privilege 3.
    pub const DPL3: u32 = ar::DPL;
}

/// The two doublewords of a descriptor, with the granularity bit chosen for
/// the limit given.
///
/// A limit above 1 MiB has to be expressed in pages, and the architecture
/// rounds *up* to the page containing it — which is why a limit of `0xffffffff`
/// and a limit of `0xfffff000` produce the same descriptor.
pub fn descriptor(base: u64, limit: u32, ar_bits: u32) -> (u32, u32) {
    let (limit, ar_bits) = if limit > 0xf_ffff {
        (limit >> 12, ar_bits | ar::GRANULAR)
    } else {
        (limit, ar_bits)
    };
    let base = base as u32;
    let low = (limit & 0xffff) | (base << 16);
    let high = ((base >> 16) & 0xff) | ar_bits | (limit & 0x000f_0000) | (base & 0xff00_0000);
    (low, high)
}

/// The two doublewords of a gate.
pub fn gate(selector: u16, offset: u32, kind: u8, dpl: u8) -> (u32, u32) {
    let low = (offset & 0xffff) | (u32::from(selector) << 16);
    let high = (offset & 0xffff_0000)
        | ar::PRESENT
        | (u32::from(dpl) << ar::DPL_SHIFT)
        | (u32::from(kind) << 8);
    (low, high)
}

/// A 32-bit core with 4 MiB of RAM at zero and the top 64 KiB of the address
/// space populated, so the reset vector is reachable.
pub struct Pc {
    pub cpu: Arc<X86>,
    pub ram: Arc<RamStore>,
    pub rom: Arc<RamStore>,
    pub ports: Arc<RamStore>,
}

impl Pc {
    pub fn new(variant: Variant) -> Pc {
        Pc::with_features(variant, variant.features())
    }

    /// The same core with a narrowed extension set — a 486 with no
    /// floating-point unit, say.
    pub fn with_features(variant: Variant, features: Features) -> Pc {
        Pc::with_config(
            Config::default()
                .with_variant(variant)
                .with_features(features),
        )
    }

    /// The same machine around a core built from `config` whole — for the
    /// settings that are not features, such as the counter's rate.
    pub fn with_config(config: Config) -> Pc {
        let ram = Arc::new(RamStore::new(0x40_0000));
        let rom = Arc::new(RamStore::new(0x1_0000));
        let mem = AddressSpace::new("mem", 32);
        mem.topology()
            .map(Region::ram("ram", ram.clone()), 0)
            .expect("4 MiB at zero");
        mem.topology()
            .map(Region::ram("rom", rom.clone()), 0xffff_0000)
            .expect("64 KiB at the top of the space");

        let ports = Arc::new(RamStore::new(0x1_0000));
        let io = AddressSpace::new("io", 16);
        io.topology()
            .map(Region::ram("ports", ports.clone()), 0)
            .expect("64 KiB fits in 16 bits");

        let cpu = Arc::new(X86::new(config));
        cpu.attach_space(Arc::new(mem));
        cpu.attach_io_space(Arc::new(io));
        Pc {
            cpu,
            ram,
            rom,
            ports,
        }
    }

    pub fn write(&self, addr: u64, bytes: &[u8]) {
        for (i, byte) in bytes.iter().enumerate() {
            self.ram.write_u8(addr + i as u64, *byte).unwrap();
        }
    }

    pub fn write32(&self, addr: u64, value: u64) {
        for i in 0..4u64 {
            self.ram
                .write_u8(addr + i, (value >> (8 * i)) as u8)
                .unwrap();
        }
    }

    pub fn read32(&self, addr: u64) -> u64 {
        let mut value = 0u64;
        for i in 0..4u64 {
            value |= u64::from(self.ram.read_u8(addr + i).unwrap()) << (8 * i);
        }
        value
    }

    /// Put bytes in the ROM window, whose base is `0xffff0000`.
    pub fn rom(&self, offset: u32, bytes: &[u8]) {
        for (i, byte) in bytes.iter().enumerate() {
            self.rom
                .write_u8(u64::from(offset) + i as u64, *byte)
                .unwrap();
        }
    }

    /// Write a descriptor into the global descriptor table.
    pub fn gdt(&self, index: u64, pair: (u32, u32)) {
        self.write32(at::GDT + index * 8, u64::from(pair.0));
        self.write32(at::GDT + index * 8 + 4, u64::from(pair.1));
    }

    /// Write a gate into the interrupt descriptor table.
    pub fn idt(&self, vector: u64, pair: (u32, u32)) {
        self.write32(at::IDT + vector * 8, u64::from(pair.0));
        self.write32(at::IDT + vector * 8 + 4, u64::from(pair.1));
    }

    /// Start executing in real mode at `cs:eip`, with the reset sequence
    /// already done.
    pub fn start_real(&self, cs: u16, eip: u32) {
        let mut regs = self.cpu.regs();
        regs.cs = cs;
        regs.rip = u64::from(eip);
        self.cpu.set_regs(regs);
        self.cpu.session.lock().state.reset_pending = false;
    }

    /// Put the core straight into 32-bit protected mode at `CODE0`, with a
    /// flat code and data segment and a ring-0 stack.
    ///
    /// The long way round — `LGDT`, `CR0.PE`, a far jump — is what
    /// `entering_protected_mode_reloads_the_cached_descriptor` tests. Every
    /// other test here starts from the far side of it, because a bring-up
    /// sequence in front of each one tests the same thing twenty times.
    pub fn start_protected(&self) {
        self.gdt(0, (0, 0));
        self.gdt(1, descriptor(0, 0xffff_ffff, rights::CODE32));
        self.gdt(2, descriptor(0, 0xffff_ffff, rights::DATA32));
        let mut sys = Sys::reset();
        sys.cr0 |= cr0::PE;
        sys.gdtr.base = at::GDT;
        sys.gdtr.limit = 0xff;
        sys.idtr.base = at::IDT;
        sys.idtr.limit = 0x7ff;
        sys.segs[usize::from(isa::seg::CS)] = SegReg {
            selector: 0x08,
            base: 0,
            limit: 0xffff_ffff,
            ar: rights::CODE32,
        };
        for index in [
            isa::seg::DS,
            isa::seg::ES,
            isa::seg::SS,
            isa::seg::FS,
            isa::seg::GS,
        ] {
            sys.segs[usize::from(index)] = SegReg {
                selector: 0x10,
                base: 0,
                limit: 0xffff_ffff,
                ar: rights::DATA32,
            };
        }
        self.cpu.set_sys(sys);
        let mut regs = Regs::new();
        regs.cs = 0x08;
        regs.ss = 0x10;
        regs.ds = 0x10;
        regs.es = 0x10;
        regs.fs = 0x10;
        regs.gs = 0x10;
        regs.rsp = at::STACK0;
        regs.rip = at::CODE0;
        regs.eflags = flags::ALWAYS_SET;
        self.cpu.set_regs(regs);
        self.cpu.session.lock().state.reset_pending = false;
    }

    /// Step until the core halts or `limit` instructions have run.
    ///
    /// Returns how many steps actually happened, so a test can assert that the
    /// program reached its `hlt` rather than wandering.
    pub fn run(&self, limit: usize) -> usize {
        for n in 0..limit {
            if self.cpu.step() == 0 {
                return n;
            }
        }
        limit
    }

    pub fn regs(&self) -> Regs {
        self.cpu.regs()
    }
}

pub fn pc386() -> Pc {
    Pc::new(Variant::I80486)
}
