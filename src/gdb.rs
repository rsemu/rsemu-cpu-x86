//! The register maps the gdb stub serves for the x86 core ([`I386`],
//! [`AMD64`], [`I8086`]).
//!
//! The types are [`core::debug`](rsemu_core::debug)'s; the maps live here,
//! beside the `save` whose chunk layout their offsets index, and this
//! family's `register` adds them to a catalog with
//! [`Catalog::add_gdb_arch`](rsemu_core::machine::Catalog::add_gdb_arch)
//! (`docs/split/design.md` §2.3). They moved here from `host::gdb::arch`,
//! which still re-exports them.

use alloc::vec::Vec;

use rsemu_core::debug::{Access, Arch, Computed, Feature, RegDesc, RegType, RetireCounter, field};

// -- Intel x86 --------------------------------------------------------------

/// Where `cpu.x86`'s chunk stops being a table of constants.
///
/// `src/cpu/x86/mod.rs`'s `save` opens with `Reg::ALL` — `eax ecx edx ebx esp
/// ebp esi edi eip eflags cs ss ds es fs gs`, every one a `u32` — and that is
/// **gdb's own i386 core ordering**, which the core's `save` was written to
/// match. The first sixty-four bytes of a saved core are therefore the 32-bit
/// `g` packet's register block, and [`I386_REGS`]'s offsets are the identity
/// map rather than a translation that could drift.
///
/// Everything a 64-bit debugger wants is behind a **variable-length field**.
/// The chunk continues with the segment descriptors, the tables, the control
/// and debug registers, some flags, and then the **prefetch queue**: a byte
/// saying how many bytes are queued, followed by exactly that many. The bus
/// interface unit's queue is architectural on this core (`src/cpu/x86/exec.rs`
/// says why), it is four bytes deep on an 8088 and sixteen on a 386, and how
/// full it is changes as the guest runs. So the long-mode block, and the
/// floating-point block behind it, move under the debugger between one stop and
/// the next, and no table of constants can name them.
///
/// That is what [`Computed`] is for, and it is the whole reason a 64-bit
/// register view took a mechanism rather than sixteen more lines: `RAX` is not
/// at an offset.
mod x86_layout {
    /// The byte saying how many bytes are in the prefetch queue.
    ///
    /// 16 registers * 4 + `cycles` + six segments * 18 + `ldtr`/`task` * 18 +
    /// `gdtr`/`idtr` * 12 + `cr0` + `cr2` + `cr3` + eight debug registers +
    /// eight test registers + four flags + `open_bus` + `faults` +
    /// `last_fault`.
    pub(super) const QUEUE_TAG: usize = 377;
    /// What follows the queue before the long-mode block: `debt`, the three
    /// interrupt-line flags, the pending vector and the A20 gate.
    pub(super) const AFTER_QUEUE: usize = 13;

    /// The sixteen 64-bit general registers, then `RIP`, relative to the start
    /// of the long-mode block. `Reg::WIDE`'s order, which is ModRM's.
    pub(super) const WIDE: usize = 0;
    /// The x87 register file: eight ten-byte values, significand first.
    pub(super) const ST: usize = 208;
    /// `FCW`, as a `u16`.
    pub(super) const FCTRL: usize = 288;
    /// `FSW`.
    pub(super) const FSTAT: usize = 290;
    /// `FTW`.
    pub(super) const FTAG: usize = 292;
    /// The last x87 opcode.
    pub(super) const FOP: usize = 294;
    /// The last x87 instruction pointer, as a `u64`; gdb sees its low half.
    pub(super) const FIOFF: usize = 296;
    /// The last x87 data pointer, as a `u64`.
    pub(super) const FOOFF: usize = 304;
    /// The code selector that went with `FIOFF`, as a `u16`.
    pub(super) const FISEG: usize = 312;
    /// The data selector that went with `FOOFF`.
    pub(super) const FOSEG: usize = 314;
    /// The first byte after the floating-point control block.
    pub(super) const FP_END: usize = 316;

    /// The shortest chunk either x86 map can decode: the whole prefix with an
    /// empty queue, out to the end of the floating-point control block.
    pub(super) const MIN_REACH: usize = QUEUE_TAG + 1 + AFTER_QUEUE + FP_END;

    /// Where the long-mode block starts, for this chunk.
    ///
    /// `None` when the chunk is too short to hold the byte that says.
    pub(super) fn base(chunk: &[u8]) -> Option<usize> {
        let queued = usize::from(*chunk.get(QUEUE_TAG)?);
        Some(QUEUE_TAG + 1 + queued + AFTER_QUEUE)
    }

    /// Where gdb's general register `n` lives in the long-mode block.
    ///
    /// gdb's AMD64 gdbarch numbers the integer file `rax rbx rcx rdx rsi rdi
    /// rbp rsp r8`-`r15` — the AMD64 DWARF numbering, which is *not* the ModRM
    /// order the chunk is written in. This is the one place the two are
    /// reconciled.
    pub(super) const GP_TO_CHUNK: [usize; 16] =
        [0, 3, 1, 2, 6, 7, 5, 4, 8, 9, 10, 11, 12, 13, 14, 15];
}

/// Read the eight x87 registers and the eight control words gdb's
/// `org.gnu.gdb.i386.core` requires after the integer file.
///
/// `first` is the register number `st0` has in this map — 24 for [`AMD64`], 16
/// for [`I386`], which is the only thing that differs between the two.
///
/// The mapping from gdb's names to the chunk is the x87 environment as the
/// SDM lays it out (Vol. 1 §8.1.8): `fioff`/`fiseg` are the last instruction's
/// pointer and selector, `fooff`/`foseg` the last data operand's. gdb declares
/// all eight as 32-bit integers whatever the mode, so the halfword fields are
/// zero-extended on the way out.
fn x87_read(chunk: &[u8], base: usize, index: usize, first: usize, out: &mut Vec<u8>) -> Access {
    use x86_layout as l;
    let Some(slot) = index.checked_sub(first) else {
        return Access::Slice;
    };
    if slot < 8 {
        let at = base + l::ST + slot * 10;
        return match chunk.get(at..at + 10) {
            Some(bytes) => {
                out.extend_from_slice(bytes);
                Access::Done
            }
            None => Access::Refused,
        };
    }
    let (offset, bytes) = match slot {
        8 => (l::FCTRL, 2),
        9 => (l::FSTAT, 2),
        10 => (l::FTAG, 2),
        11 => (l::FISEG, 2),
        12 => (l::FIOFF, 4),
        13 => (l::FOSEG, 2),
        14 => (l::FOOFF, 4),
        15 => (l::FOP, 2),
        _ => return Access::Slice,
    };
    match field(chunk, base + offset, bytes) {
        Some(value) => {
            out.extend_from_slice(&(value as u32).to_le_bytes());
            Access::Done
        }
        None => Access::Refused,
    }
}

/// The inverse of [`x87_read`].
///
/// A halfword field takes the low sixteen bits of what gdb sent, and
/// `fioff`/`fooff` take the low thirty-two of a field the core keeps as a
/// `u64` — leaving the high half alone rather than zeroing it, because gdb
/// never saw it and a whole-file write must not destroy state the client could
/// not read.
fn x87_write(chunk: &mut [u8], base: usize, index: usize, first: usize, data: &[u8]) -> Access {
    use x86_layout as l;
    let Some(slot) = index.checked_sub(first) else {
        return Access::Slice;
    };
    if slot < 8 {
        let at = base + l::ST + slot * 10;
        let (Some(dst), true) = (chunk.get_mut(at..at + 10), data.len() == 10) else {
            return Access::Refused;
        };
        dst.copy_from_slice(data);
        return Access::Done;
    }
    let (offset, bytes) = match slot {
        8 => (l::FCTRL, 2),
        9 => (l::FSTAT, 2),
        10 => (l::FTAG, 2),
        11 => (l::FISEG, 2),
        12 => (l::FIOFF, 4),
        13 => (l::FOSEG, 2),
        14 => (l::FOOFF, 4),
        15 => (l::FOP, 2),
        _ => return Access::Slice,
    };
    let Ok(word) = <[u8; 4]>::try_from(data) else {
        return Access::Refused;
    };
    match chunk.get_mut(base + offset..base + offset + bytes) {
        Some(dst) => {
            dst.copy_from_slice(&word[..bytes]);
            Access::Done
        }
        None => Access::Refused,
    }
}

/// The sixteen integer registers gdb's 32-bit i386 gdbarch numbers first.
///
/// The identity map into the chunk's first sixty-four bytes — see
/// [`x86_layout`]. Re-verified at chunk version 8: every block the core has
/// added since version 2 (long mode, floating point, the multiprocessor state,
/// `IA32_MISC_ENABLE`, the MTRRs) was **appended**, precisely so this prefix
/// keeps the layout it has always had.
static I386_REGS: [RegDesc; 32] = i386_regs();

const fn i386_regs() -> [RegDesc; 32] {
    const NAMES: [&str; 16] = [
        "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "eip", "eflags", "cs", "ss", "ds",
        "es", "fs", "gs",
    ];
    let mut out = [RegDesc::int("st0", 10, RegDesc::COMPUTED); 32];
    let mut i = 0;
    while i < 16 {
        out[i] = RegDesc {
            name: NAMES[i],
            bytes: 4,
            offset: i * 4,
            ty: match i {
                4 => RegType::DataPtr,
                8 => RegType::CodePtr,
                _ => RegType::Int,
            },
        };
        i += 1;
    }
    let mut i = 0;
    while i < 16 {
        out[16 + i] = x87_reg(i);
        i += 1;
    }
    out
}

/// One entry of the sixteen-register x87 block, in gdb's order.
///
/// Shared by both x86 maps, because gdb wants the same sixteen after the
/// integer file whether the integer file is thirty-two bits wide or sixty-four.
const fn x87_reg(slot: usize) -> RegDesc {
    const ST: [&str; 8] = ["st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7"];
    const CTRL: [&str; 8] = [
        "fctrl", "fstat", "ftag", "fiseg", "fioff", "foseg", "fooff", "fop",
    ];
    if slot < 8 {
        RegDesc {
            name: ST[slot],
            bytes: 10,
            offset: RegDesc::COMPUTED,
            ty: RegType::F80,
        }
    } else {
        RegDesc::int(CTRL[slot - 8], 4, RegDesc::COMPUTED)
    }
}

/// The x87 block, which sits behind the prefetch queue. See [`Computed`].
static I386_COMPUTED: Computed = Computed {
    read: i386_read,
    write: i386_write,
    reach: x86_layout::MIN_REACH,
    // Nothing in this map selects where anything else lives.
    selects: &[],
};

fn i386_read(chunk: &[u8], index: usize, out: &mut Vec<u8>) -> Access {
    if index < 16 {
        return Access::Slice;
    }
    match x86_layout::base(chunk) {
        Some(base) => x87_read(chunk, base, index, 16, out),
        None => Access::Refused,
    }
}

fn i386_write(chunk: &mut [u8], index: usize, data: &[u8]) -> Access {
    if index < 16 {
        return Access::Slice;
    }
    match x86_layout::base(chunk) {
        Some(base) => x87_write(chunk, base, index, 16, data),
        None => Access::Refused,
    }
}

/// The Intel x86 core on a bus of thirty-two bits or fewer: 8086 through 80486.
///
/// This is gdb's `org.gnu.gdb.i386.core` in full — the sixteen integer
/// registers, then `st0`-`st7`, `fctrl`, `fstat`, `ftag`, `fiseg`, `fioff`,
/// `foseg`, `fooff` and `fop` — so the description is **accepted** rather than
/// rejected, and `info float` works. It used to be the sixteen under an
/// `org.rsemu.i386` name, which gdb refused before falling back to a built-in
/// layout that happened to agree; agreeing by luck is not the same as being
/// right.
///
/// No `<architecture>`, deliberately, and this is the one map in the file that
/// leaves it out on purpose rather than for want of a gdbarch. The class covers
/// an 8088 in real mode and an 80486 in protected mode, gdb has a *different*
/// gdbarch for each (`i8086` and `i386`), and nothing reachable from here says
/// which this instance is — so the choice is left to the user's `set
/// architecture`, which the description then validates against either.
pub static I386: Arch = Arch {
    class: &super::CLASS,
    verified_version: 11,
    features: &[Feature::whole("org.gnu.gdb.i386.core")],
    architecture: None,
    regs: &I386_REGS,
    pc: 8,
    retire: Some(RetireCounter {
        offset: 64,
        bytes: 8,
    }),
    computed: Some(&I386_COMPUTED),
};

/// The same core under its older class name, which a machine file may still
/// use.
///
/// `cpu.i8086` and `cpu.x86` are one implementation — `X86::as_i8086` changes
/// the class an instance reports and nothing else — so this is [`I386`] with a
/// different `class` pointer, sharing the register table so the two cannot
/// drift.
///
/// **The version it is verified against is not [`I386`]'s, and that is a defect
/// in the core rather than here.** `cpu.i8086`'s `DeviceClass.version` is 6
/// where `cpu.x86`'s is 8, for byte-identical `save` code: two of the class's
/// appends (`IA32_MISC_ENABLE` and the MTRRs) bumped one name and not the
/// other. The chunk layout is version 8's whichever name wrote it, so this map
/// is correct; what is wrong is that a `cpu.i8086` snapshot claims a version
/// its bytes do not match, which is a migration hazard for anything that ever
/// reads one. Reuniting them belongs in `src/cpu/x86/mod.rs`, and when it
/// happens [`Arch::check`] fails here and says so.
pub static I8086: Arch = Arch {
    class: &super::I8086_CLASS,
    verified_version: 6,
    features: &[Feature::whole("org.gnu.gdb.i386.core")],
    architecture: None,
    regs: &I386_REGS,
    pc: 8,
    retire: Some(RetireCounter {
        offset: 64,
        bytes: 8,
    }),
    computed: Some(&I386_COMPUTED),
};

// -- x86-64 -----------------------------------------------------------------

/// gdb's AMD64 core register file: the integer sixteen, `rip`, `eflags`, the
/// six selectors, then the x87 block.
///
/// Forty registers, which is `AMD64_NUM_GREGS + I387_NUM_REGS` — the number
/// gdb's own AMD64 gdbarch validates `org.gnu.gdb.i386.core` against. Supplying
/// fewer means the description is rejected and gdb reads the `g` packet through
/// its built-in layout, which for x86-64 does *not* match this chunk.
///
/// Only seven of them are slices: `eflags` and the six selectors are in the
/// 32-bit prefix at their old offsets. Everything else is behind the prefetch
/// queue.
static AMD64_REGS: [RegDesc; 40] = amd64_regs();

const fn amd64_regs() -> [RegDesc; 40] {
    const GP: [&str; 16] = [
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    const SEG: [&str; 6] = ["cs", "ss", "ds", "es", "fs", "gs"];
    let mut out = [RegDesc::int("rax", 8, RegDesc::COMPUTED); 40];
    let mut i = 0;
    while i < 16 {
        out[i] = RegDesc {
            name: GP[i],
            bytes: 8,
            offset: RegDesc::COMPUTED,
            // `rsp` is register 7 in gdb's numbering, not 4.
            ty: if i == 7 {
                RegType::DataPtr
            } else {
                RegType::Int
            },
        };
        i += 1;
    }
    out[16] = RegDesc {
        name: "rip",
        bytes: 8,
        offset: RegDesc::COMPUTED,
        ty: RegType::CodePtr,
    };
    // `eflags` and the selectors keep the offsets the 32-bit prefix gives them.
    out[17] = RegDesc::int("eflags", 4, 36);
    let mut i = 0;
    while i < 6 {
        out[18 + i] = RegDesc::int(SEG[i], 4, 40 + i * 4);
        i += 1;
    }
    let mut i = 0;
    while i < 16 {
        out[24 + i] = x87_reg(i);
        i += 1;
    }
    out
}

/// The long-mode and floating-point blocks, both behind the prefetch queue.
static AMD64_COMPUTED: Computed = Computed {
    read: amd64_read,
    write: amd64_write,
    reach: x86_layout::MIN_REACH,
    selects: &[],
};

fn amd64_read(chunk: &[u8], index: usize, out: &mut Vec<u8>) -> Access {
    use x86_layout as l;
    if (17..24).contains(&index) {
        return Access::Slice;
    }
    let Some(base) = l::base(chunk) else {
        return Access::Refused;
    };
    if index < 17 {
        let slot = if index == 16 {
            16
        } else {
            l::GP_TO_CHUNK[index]
        };
        let at = base + l::WIDE + slot * 8;
        return match chunk.get(at..at + 8) {
            Some(bytes) => {
                out.extend_from_slice(bytes);
                Access::Done
            }
            None => Access::Refused,
        };
    }
    x87_read(chunk, base, index, 24, out)
}

fn amd64_write(chunk: &mut [u8], index: usize, data: &[u8]) -> Access {
    use x86_layout as l;
    if (17..24).contains(&index) {
        return Access::Slice;
    }
    let Some(base) = l::base(chunk) else {
        return Access::Refused;
    };
    if index < 17 {
        let slot = if index == 16 {
            16
        } else {
            l::GP_TO_CHUNK[index]
        };
        let at = base + l::WIDE + slot * 8;
        let (Some(dst), true) = (chunk.get_mut(at..at + 8), data.len() == 8) else {
            return Access::Refused;
        };
        dst.copy_from_slice(data);
        // **And the same register's low half, in the 32-bit prefix.**
        //
        // The register file is in the chunk twice, and `cpu.x86`'s `load` does
        // not simply let the second copy win: for everything but `R8`-`R15` it
        // takes the **upper** thirty-two bits from the wide block and the lower
        // thirty-two from the prefix. That is deliberate and it is right — a
        // 32-bit debugger writing `ebx` through a `P` packet edits the prefix,
        // and a wide block that overwrote it would discard the write — but it
        // means a 64-bit write that touched only the wide block would land its
        // high half and lose its low one, which is a debugger that silently
        // corrupts a register.
        //
        // `Reg::ALL`'s first eight are `Reg::WIDE`'s first eight in the same
        // order, so the prefix slot is the same index; `RIP` is prefix slot 8.
        // `R8`-`R15` have no prefix copy and `load` says so, so they are the
        // one case that is genuinely one write.
        if index < 8 || index == 16 {
            let low = if index == 16 { 32 } else { slot * 4 };
            let Some(dst) = chunk.get_mut(low..low + 4) else {
                return Access::Refused;
            };
            dst.copy_from_slice(&data[..4]);
        }
        return Access::Done;
    }
    x87_write(chunk, base, index, 24, data)
}

/// The Intel x86 core on a bus wider than thirty-two bits: an x86-64 part.
///
/// This is the map `q35-uefi`, `q35-linux` and `pc64` get, and it is the reason
/// [`Computed`] was worth generalising past AArch64: a 64-bit guest was being
/// debugged through a 32-bit window not because the state was missing — the
/// core has written `RAX`-`R15` and `RIP` at full width since chunk version 4 —
/// but because a length-prefixed prefetch queue sits in front of them and a
/// table of constants cannot see past it.
///
/// The **write** side has a second obstacle, and it is the one that was
/// suspected first: the register file appears in the chunk twice, and `load`
/// merges the two copies rather than letting the later one win — the upper half
/// from the wide block, the lower half from the 32-bit prefix. So a 64-bit
/// register write is genuinely two writes, and this map's hook does both. Both
/// obstacles are real; only the first one needed a mechanism.
///
/// `org.gnu.gdb.i386.core` with `<architecture>i386:x86-64</architecture>`, both
/// claimed on the same terms as `cpu::arm::gdb::A64`'s: the forty registers
/// gdb's AMD64 gdbarch asks for, in its numbering, at its widths. `org.gnu.gdb.i386.sse` is
/// optional and is not offered — the core's `XMM` file *is* in the chunk, but an
/// `xmm` register is a union of vector types in a description rather than an
/// integer, which is a description to get right rather than sixteen lines to
/// add. Same reason `cpu::arm::gdb::A64` leaves `org.gnu.gdb.aarch64.fpu` out.
pub static AMD64: Arch = Arch {
    class: &super::CLASS,
    verified_version: 11,
    features: &[Feature::whole("org.gnu.gdb.i386.core")],
    architecture: Some("i386:x86-64"),
    regs: &AMD64_REGS,
    pc: 16,
    retire: Some(RetireCounter {
        offset: 64,
        bytes: 8,
    }),
    computed: Some(&AMD64_COMPUTED),
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Each map's offsets were checked against one version of the chunk. A
    /// state change that bumps [`super::CLASS`] must re-read `save` and move
    /// this crate's maps in the same commit; rsemu's umbrella used to be the
    /// only place that noticed, after the release.
    #[test]
    fn every_map_matches_the_chunk_version_it_reads() {
        for arch in [&I386, &AMD64, &I8086] {
            assert!(
                arch.check(),
                "{}: written against version {}, the class is at {}",
                arch.class.name,
                arch.verified_version,
                arch.class.version
            );
        }
    }
}
