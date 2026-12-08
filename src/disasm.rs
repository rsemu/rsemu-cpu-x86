//! The disassembler, generated from the same table the interpreter decodes
//! with.
//!
//! Not a side project: gdb's `disassemble`, the monitor's single-step display
//! and any trace log need it, and CLAUDE.md forbids describing the instruction
//! set twice. Everything here reads [`isa::TABLE`] through
//! [`isa::decode_stream`] — the same function the
//! interpreter fetches with — so there is no second opcode list and no second
//! idea of where an instruction ends.
//!
//! # Syntax
//!
//! Intel order (destination first), lower case, `0x`-prefixed hex, and the
//! segment written inside the brackets it applies to:
//!
//! ```
//! use rsemu_cpu_x86::disasm::disassemble;
//!
//! let d = disassemble(0xf000, 0xfff0, &[0x26, 0x03, 0x46, 0xfe]);
//! assert_eq!(format!("{d}"), "add ax, [es:bp-0x2]");
//! assert_eq!(d.len, 4);
//! ```
//!
//! An operand size is printed only when nothing else in the instruction fixes
//! it — `inc word [bx]` needs it, `add ax, [bx]` does not.

use ::core::fmt;
use alloc::vec::Vec;

use super::isa::{self, Arg, Bits, Class, Fields, Gen, ModRm, Op, Rep, seg};

/// The 8-bit register names, in ModRM `reg` order, with **no** `REX`
/// prefix: numbers 4-7 are the high bytes.
pub const REG8: [&str; 8] = ["al", "cl", "dl", "bl", "ah", "ch", "dh", "bh"];

/// The 8-bit register names behind a `REX` prefix, sixteen of them.
///
/// `AH`, `CH`, `DH` and `BH` are unreachable here — the same numbers name
/// `SPL`, `BPL`, `SIL` and `DIL` — which is why this is a second table
/// rather than an extension of the first.
pub const REG8_REX: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b",
    "r13b", "r14b", "r15b",
];

/// The 16-bit register names, in ModRM `reg` order.
pub const REG16: [&str; 16] = [
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w",
    "r14w", "r15w",
];

/// The 32-bit register names, in the same order.
pub const REG32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
    "r13d", "r14d", "r15d",
];

/// The 64-bit register names, in the same order.
pub const REG64: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// The address expression each `rm` value selects, for `md != 3`, with a
/// 16-bit address size.
///
/// `rm == 6` is the odd one out: with `md == 0` it is a direct 16-bit address
/// instead, which is why the entry here is only reached for `md` of 1 or 2.
const RM_TERMS: [&str; 8] = ["bx+si", "bx+di", "bp+si", "bp+di", "si", "di", "bp", "bx"];

/// The register names at a width of 1, 2, 4 or 8 bytes.
///
/// `rex` only changes the byte names, and it changes them whether or not
/// the prefix set any bit — `40 88 e0` is `mov spl, al`, not `mov ah, al`.
const fn regs_for(size: u8, rex: bool) -> [&'static str; 16] {
    match size {
        1 if rex => REG8_REX,
        1 => {
            // Widen the eight legacy names so one signature serves both;
            // numbers 8-15 are unreachable without a `REX`, which is what
            // makes the padding safe rather than a lie.
            [
                REG8[0], REG8[1], REG8[2], REG8[3], REG8[4], REG8[5], REG8[6], REG8[7], REG8[0],
                REG8[1], REG8[2], REG8[3], REG8[4], REG8[5], REG8[6], REG8[7],
            ]
        }
        2 => REG16,
        4 => REG32,
        _ => REG64,
    }
}

/// How long an instruction this type keeps the raw bytes of.
///
/// Long enough for every encoding an assembler produces (up to seven bytes)
/// with room for a prefix run; a pathological run of prefixes is still decoded
/// correctly, it just is not echoed in full.
pub const MAX_KEPT_BYTES: usize = 16;

/// One decoded instruction at a known `CS:IP`.
///
/// Carries the raw bytes as well as the decoded fields so a monitor can print
/// `f000:fff0  ea 5b e0 00 f0   jmpf 0xf000:0xe05b` without decoding twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Disassembled {
    /// Code segment the instruction was decoded in.
    pub cs: u16,
    /// Offset the instruction starts at.
    pub ip: u64,
    /// Everything the decoder extracted, including the resolved table row.
    pub fields: Fields,
    /// The raw bytes, up to [`MAX_KEPT_BYTES`].
    pub bytes: [u8; MAX_KEPT_BYTES],
    /// How many bytes the instruction occupies, prefixes included.
    pub len: u8,
    /// Whether every byte the instruction needs was available.
    ///
    /// A monitor disassembling to the end of a buffer, or across an unmapped
    /// page, gets a best-effort decode with the missing bytes read as zero
    /// rather than a panic — but it is told.
    pub truncated: bool,
}

impl Disassembled {
    /// The offset of the instruction that follows this one.
    ///
    /// Guest arithmetic wraps, at the operand size: an instruction that ends
    /// at `0xffff` in a 16-bit code segment is followed by one at `0x0000`,
    /// which is what the instruction pointer does.
    #[must_use]
    pub const fn next_ip(&self) -> u64 {
        let next = self.ip.wrapping_add(self.len as u64);
        match self.fields.bits {
            Bits::B16 => (self.ip & !0xffff) | (next & 0xffff),
            Bits::B32 => (self.ip & !0xffff_ffff) | (next & 0xffff_ffff),
            Bits::B64 => next,
        }
    }

    /// The offset a relative jump or call would transfer to.
    ///
    /// `None` for every other instruction — an indirect transfer's target
    /// depends on state a static disassembler does not have.
    #[must_use]
    pub const fn branch_target(&self) -> Option<u64> {
        match (self.fields.insn.dst, self.fields.insn.src) {
            (Arg::Jb | Arg::Jv, _) => {
                let target = self.next_ip().wrapping_add(self.fields.imm);
                Some(match self.fields.bits {
                    Bits::B16 => target & 0xffff,
                    Bits::B32 => target & 0xffff_ffff,
                    Bits::B64 => target,
                })
            }
            _ => None,
        }
    }

    /// Whether the encoding is anything other than a documented one.
    #[must_use]
    pub const fn is_undocumented(&self) -> bool {
        !matches!(self.fields.insn.class, Class::Documented)
    }

    /// The operation, after opcode-extension resolution.
    #[must_use]
    pub const fn op(&self) -> Op {
        self.fields.insn.op
    }
}

/// Whether an operand names a register or an immediate, and therefore fixes
/// the operand size on its own.
const fn fixes_size(arg: Arg) -> bool {
    matches!(
        arg,
        Arg::Gb
            | Arg::Gv
            | Arg::Gw
            | Arg::Sw
            | Arg::Rb
            | Arg::Rv
            | Arg::Rd
            | Arg::Cd
            | Arg::Dd
            | Arg::Td
            | Arg::Sr
            | Arg::Al
            | Arg::Ax
            | Arg::Cl
            | Arg::Dx
            // The x87 and SSE operands all carry their own width, either in
            // the operand kind or in the register name, so nothing beside one
            // of them ever needs a `dword`/`qword` prefix printed for it.
            | Arg::St0
            | Arg::Sti
            | Arg::Vx
            | Arg::Ux
            | Arg::Wx
            | Arg::Wq
            | Arg::Wd
            | Arg::Gy
            | Arg::Ey
            | Arg::By
            | Arg::Mf32
            | Arg::Mf64
            | Arg::Mf80
            | Arg::Mi16
            | Arg::Mi32
            | Arg::Mi64
            | Arg::Mfenv
            | Arg::Mfsave
            | Arg::Mfx
            | Arg::Mq
            | Arg::Pq
            | Arg::Qq
            | Arg::Qd
            | Arg::Nq
            | Arg::Xmm0
            | Arg::Ww
            | Arg::RdMb
            | Arg::RdMw
            | Arg::Hx
            | Arg::Lx
            | Arg::Wh
            | Arg::Wqx
            | Arg::Vdq
            | Arg::Wdq
            | Arg::Wb
            | Arg::Wx4
            | Arg::Wx8
            | Arg::Mvsib
    )
}

impl fmt::Display for Disassembled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fields = &self.fields;
        let insn = fields.insn;

        if fields.lock {
            f.write_str("lock ")?;
        }
        // An `F2` or `F3` that selected an SSE row is part of the *opcode*,
        // not a repeat prefix, and printing `rep movss` would be a listing no
        // assembler takes back.
        let mandatory = !matches!(fields.mandatory, isa::Mandatory::None);
        match fields.rep {
            _ if mandatory => {}
            // The two repeat prefixes share an encoding with `REPE`/`REPNE`;
            // which name reads better depends on the instruction, so the
            // comparing forms get the conditional spelling.
            Some(Rep::While) if insn.op.repeat_tests_zf() => f.write_str("repe ")?,
            Some(Rep::While) => f.write_str("rep ")?,
            Some(Rep::WhileNot) => f.write_str("repne ")?,
            None => {}
        }
        // A segment override with no memory operand to attach to still has to
        // be shown: it is a byte of the instruction, and on a string
        // instruction it is load-bearing.
        if let Some(sr) = fields.seg_override
            && !self.has_memory_operand()
        {
            write!(f, "{}: ", seg::name(sr))?;
        }

        // A VEX encoding of a legacy instruction is spelt with a `v` in front
        // — `vaddps`, `vmovdqu` — which is the assembler's only way of telling
        // the two encodings apart. The operations that exist only VEX-encoded
        // carry the `v` in their own names, and so do the general-register
        // ones, BMI1's and BMI2's, which have no legacy encoding to tell
        // apart from.
        let own = matches!(
            insn.op.extension(),
            Some(
                isa::Extension::Avx
                    | isa::Extension::Avx2
                    | isa::Extension::Fma
                    | isa::Extension::F16c
            )
        );
        if fields.is_vex() && insn.op != Op::UD && !own && !insn.op.is_bmi() {
            f.write_str("v")?;
        }
        f.write_str(self.mnemonic())?;

        let show_size = self.needs_size_hint();
        let mut first = true;
        // The immediates are consumed in operand order, exactly as the decoder
        // filled them: `enter 0x10, 0x0` has two, and printing both from the
        // first slot is how a listing quietly lies about the second.
        let mut slot = 0u8;
        for arg in fields.operands() {
            if arg == Arg::None {
                continue;
            }
            let imm = if arg == Arg::Ap {
                slot = 2;
                fields.imm
            } else if arg.immediate_bytes(fields.opsize, fields.addrsize) > 0 {
                if slot == 0 {
                    slot = 1;
                    fields.imm
                } else {
                    slot = 2;
                    fields.imm2
                }
            } else {
                fields.imm
            };
            f.write_str(if first { " " } else { ", " })?;
            first = false;
            self.write_arg(f, arg, show_size, imm)?;
        }
        Ok(())
    }
}

impl Disassembled {
    /// The mnemonic to print, which is not always [`Op::mnemonic`].
    ///
    /// A handful of operations are spelled differently at a 32-bit operand
    /// size — `cwd` becomes `cdq`, `movsw` becomes `movsd`, `iret` becomes
    /// `iretd` — because Intel gave the wide forms their own names even though
    /// they share an opcode. Printing `movsw` for `66 a5` would be a listing
    /// that no assembler would accept back.
    fn mnemonic(&self) -> &'static str {
        let wide = self.fields.opsize == 4;
        match (self.fields.insn.op, wide) {
            (Op::CBW, true) => "cwde",
            (Op::CWD, true) => "cdq",
            (Op::IRET, true) => "iretd",
            (Op::PUSHA, true) => "pushad",
            (Op::POPA, true) => "popad",
            (Op::PUSHF, true) => "pushfd",
            (Op::POPF, true) => "popfd",
            (Op::MOVSW, true) => "movsd",
            (Op::CMPSW, true) => "cmpsd",
            (Op::STOSW, true) => "stosd",
            (Op::LODSW, true) => "lodsd",
            (Op::SCASW, true) => "scasd",
            (Op::INSW, true) => "insd",
            (Op::OUTSW, true) => "outsd",
            // `66 0F 6E`/`7E` move a doubleword and the same encodings with
            // `REX.W` move a quadword; Intel gave the wide forms the `MOVQ`
            // name rather than a new opcode.
            (Op::MOVD, _) if self.fields.rex_w() => "movq",
            // SSE4.1's doubleword extract and insert, likewise.
            (Op::PEXTRD, _) if self.fields.rex_w() => "pextrq",
            (Op::PINSRD, _) if self.fields.rex_w() => "pinsrq",
            // The two save/restore instructions likewise: `REX.W` selects the
            // 64-bit image, which has its own mnemonic.
            (Op::FXSAVE, _) if self.fields.rex_w() => "fxsave64",
            (Op::FXRSTOR, _) if self.fields.rex_w() => "fxrstor64",
            (Op::XSAVE, _) if self.fields.rex_w() => "xsave64",
            (Op::XRSTOR, _) if self.fields.rex_w() => "xrstor64",
            (Op::XSAVEOPT, _) if self.fields.rex_w() => "xsaveopt64",
            (Op::XSAVEC, _) if self.fields.rex_w() => "xsavec64",
            // `0F C7 /1` is `CMPXCHG8B` until `REX.W` doubles every field of
            // it.
            (Op::CMPXCHG8B, _) if self.fields.rex_w() => "cmpxchg16b",
            (op, _) => op.mnemonic(),
        }
    }

    /// Whether either operand reaches memory through a ModRM byte or a direct
    /// offset.
    fn has_memory_operand(&self) -> bool {
        let insn = self.fields.insn;
        let modrm_mem = matches!(self.fields.modrm, Some(m) if !m.is_register());
        for arg in [insn.dst, insn.src, insn.aux] {
            match arg {
                Arg::Eb | Arg::Ev | Arg::Ew | Arg::Ed if modrm_mem => return true,
                Arg::Wx
                | Arg::Wh
                | Arg::Wqx
                | Arg::Wdq
                | Arg::Wq
                | Arg::Wd
                | Arg::Ww
                | Arg::Wb
                | Arg::Wx4
                | Arg::Wx8
                | Arg::Mvsib
                | Arg::Ey
                | Arg::Qq
                | Arg::Qd
                | Arg::RdMb
                | Arg::RdMw
                    if modrm_mem =>
                {
                    return true;
                }
                Arg::M | Arg::Mp | Arg::Ms => return true,
                Arg::Ob | Arg::Ov | Arg::Xb | Arg::Xv | Arg::Yb | Arg::Yv => return true,
                Arg::Mf32
                | Arg::Mf64
                | Arg::Mf80
                | Arg::Mi16
                | Arg::Mi32
                | Arg::Mi64
                | Arg::Mfenv
                | Arg::Mfsave
                | Arg::Mfx
                | Arg::Mq => return true,
                _ => {}
            }
        }
        false
    }

    /// Whether `byte`/`word` has to be printed in front of a memory operand.
    ///
    /// Only when no other operand says how wide the access is: `mov [bx], 1`
    /// is ambiguous, `mov [bx], al` is not.
    fn needs_size_hint(&self) -> bool {
        let insn = self.fields.insn;
        if !self.has_memory_operand() {
            return false;
        }
        // A string instruction spells its width in the mnemonic.
        if insn.op.is_string() {
            return false;
        }
        // `CRC32`'s register is `Gy`, which fixes *its* width and says
        // nothing about the source's: `crc32 eax, [ebx]` could be any of
        // three instructions.
        if insn.op == Op::CRC32 {
            return true;
        }
        !fixes_size(insn.dst) && !fixes_size(insn.src)
    }

    fn write_arg(
        &self,
        f: &mut fmt::Formatter<'_>,
        arg: Arg,
        show_size: bool,
        imm: u64,
    ) -> fmt::Result {
        let fields = &self.fields;
        let osz = fields.opsize;
        let rex = fields.has_rex();
        match arg {
            Arg::None => Ok(()),
            Arg::Eb | Arg::Ev | Arg::Ew | Arg::Ed => {
                let size = match arg {
                    Arg::Eb => 1,
                    Arg::Ew => 2,
                    Arg::Ed => 4,
                    _ => osz,
                };
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    f.write_str(regs_for(size, rex)[fields.rm_num() as usize])
                } else {
                    self.write_mem(f, modrm, size, show_size)
                }
            }
            Arg::M | Arg::Mp | Arg::Ms => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    // `LEA reg, reg` and the register forms of `LES`/`LDS` are
                    // undefined encodings; printing the register is more use
                    // than refusing to print anything.
                    f.write_str(regs_for(osz, rex)[fields.rm_num() as usize])
                } else {
                    self.write_mem(f, modrm, 0, false)
                }
            }
            Arg::Gb => f.write_str(regs_for(1, rex)[fields.reg_num() as usize]),
            Arg::Gw => f.write_str(REG16[fields.reg_num() as usize]),
            Arg::Gv => f.write_str(regs_for(osz, rex)[fields.reg_num() as usize]),
            Arg::Rd => {
                let width = if fields.bits.is_64() { 8 } else { 4 };
                f.write_str(regs_for(width, rex)[fields.rm_num() as usize])
            }
            Arg::Cd => write!(f, "cr{}", fields.reg_num()),
            Arg::Dd => write!(f, "dr{}", fields.reg_num()),
            Arg::Td => write!(f, "tr{}", fields.modrm.map_or(0, |m| m.reg)),
            Arg::Sw => {
                let index = fields.modrm.map_or(0, |m| m.reg);
                let index = if matches!(fields.map, Gen::I8086) {
                    index & 3
                } else {
                    index
                };
                f.write_str(seg::name(index))
            }
            Arg::Ib => write!(f, "{:#x}", imm as u8),
            Arg::Iw => write!(f, "{:#x}", imm as u16),
            Arg::Iv | Arg::Iz | Arg::Ibs => {
                let shown = match osz {
                    2 => imm & 0xffff,
                    4 => imm & 0xffff_ffff,
                    _ => imm,
                };
                write!(f, "{shown:#x}")
            }
            Arg::Jb | Arg::Jv => {
                let target = self.branch_target().unwrap_or(0);
                write!(f, "{target:#x}")
            }
            Arg::Ap => write!(f, "{:#x}:{:#x}", fields.imm_seg(), imm),
            Arg::Ob | Arg::Ov => {
                if show_size {
                    f.write_str(size_hint(if arg == Arg::Ob { 1 } else { osz }))?;
                }
                write!(f, "[{}:{:#x}]", seg::name(fields.segment(seg::DS)), imm)
            }
            Arg::Rb => f.write_str(regs_for(1, rex)[fields.opcode_reg() as usize]),
            Arg::Rv => f.write_str(regs_for(osz, rex)[fields.opcode_reg() as usize]),
            Arg::Sr => f.write_str(seg::name((fields.opcode >> 3) & 7)),
            Arg::One => f.write_str("1"),
            Arg::Cl => f.write_str("cl"),
            Arg::Dx => f.write_str("dx"),
            Arg::Al => f.write_str("al"),
            Arg::Ax => f.write_str(regs_for(osz, rex)[0]),
            // The string operands are implicit, and their width is already in
            // the mnemonic; showing the pointer is what makes an override
            // visible.
            Arg::Xb | Arg::Xv => write!(
                f,
                "[{}:{}]",
                seg::name(fields.segment(seg::DS)),
                index_name(fields.addrsize, 6)
            ),
            Arg::Yb | Arg::Yv => write!(f, "[es:{}]", index_name(fields.addrsize, 7)),

            // The x87 operands. A stack register is `st(i)`, which is how
            // Intel's own manual and every assembler spell it.
            Arg::St0 => f.write_str("st(0)"),
            Arg::Sti => write!(f, "st({})", fields.modrm.map_or(0, |m| m.rm)),
            // A floating-point memory operand carries its own width, so the
            // hint is unconditional rather than decided by the other operand:
            // `fld dword [bx]` and `fld qword [bx]` are different
            // instructions with the same operand text.
            Arg::Mf32
            | Arg::Mf64
            | Arg::Mf80
            | Arg::Mi16
            | Arg::Mi32
            | Arg::Mi64
            | Arg::Mfenv
            | Arg::Mfsave
            | Arg::Mfx
            | Arg::Mq => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                let size = arg.fp_bytes(osz).unwrap_or(0);
                self.write_mem(f, modrm, size, true)
            }

            // The SSE operands, which are `YMM` registers in a `VEX.256`
            // encoding.
            Arg::Vx => write!(f, "{}{}", self.data_reg(), fields.reg_num()),
            Arg::Ux => write!(f, "{}{}", self.vector_reg(), fields.rm_num()),
            Arg::Hx => write!(f, "{}{}", self.data_reg(), fields.vvvv()),
            Arg::Lx => {
                // `imm8[7:4]`, of which only three bits reach a register
                // outside 64-bit mode (*Intel SDM* volume 2 §2.3.5).
                let n = (imm as u8) >> 4;
                let n = if fields.bits.is_64() { n } else { n & 7 };
                write!(f, "{}{n}", self.vector_reg())
            }
            Arg::Vdq => write!(f, "xmm{}", fields.reg_num()),
            // A gather's memory operand, whose index is a vector register.
            Arg::Mvsib => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                self.write_mem(f, modrm, 0, false)
            }
            Arg::Xmm0 => f.write_str("xmm0"),
            // A general register named whole, whatever width the memory form
            // would have: `pextrb eax, xmm1, 3`.
            Arg::RdMb | Arg::RdMw => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    f.write_str(regs_for(4, rex)[fields.rm_num() as usize])
                } else {
                    let size = arg.fp_bytes(osz).unwrap_or(0);
                    self.write_mem(f, modrm, size, true)
                }
            }
            Arg::Wx
            | Arg::Wqx
            | Arg::Wh
            | Arg::Wdq
            | Arg::Wq
            | Arg::Wd
            | Arg::Ww
            | Arg::Wb
            | Arg::Wx4
            | Arg::Wx8 => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    // Only the full-length kinds name a `YMM` register; the
                    // half and the scalar ones name an `XMM` one at any
                    // length.
                    let name = if matches!(arg, Arg::Wx | Arg::Wqx) {
                        self.vector_reg()
                    } else {
                        "xmm"
                    };
                    write!(f, "{name}{}", fields.rm_num())
                } else {
                    let size = fields.mem_bytes(arg).unwrap_or(0);
                    self.write_mem(f, modrm, size, true)
                }
            }
            // Intel's `Ey`/`Gy`: a general register at whichever width
            // `REX.W` selected, never at the effective operand size — a
            // mandatory `66` has already spoken for that field.
            Arg::Ey => {
                let width = if fields.rex_w() { 8 } else { 4 };
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    f.write_str(regs_for(width, rex)[fields.rm_num() as usize])
                } else {
                    self.write_mem(f, modrm, width, true)
                }
            }
            Arg::Gy => {
                let width = if fields.rex_w() { 8 } else { 4 };
                f.write_str(regs_for(width, rex)[fields.reg_num() as usize])
            }
            Arg::By => {
                let width = if fields.rex_w() { 8 } else { 4 };
                f.write_str(regs_for(width, rex)[fields.vvvv() as usize])
            }

            // The MMX operands. Three bits name an `MM` register whatever
            // `REX` says, so these read the ModRM fields raw rather than
            // through `reg_num`/`rm_num`.
            Arg::Pq => write!(f, "mm{}", fields.modrm.map_or(0, |m| m.reg & 7)),
            Arg::Nq => write!(f, "mm{}", fields.modrm.map_or(0, |m| m.rm & 7)),
            Arg::Qq | Arg::Qd => {
                let modrm = fields.modrm.unwrap_or(ModRm::new(0));
                if modrm.is_register() {
                    write!(f, "mm{}", modrm.rm & 7)
                } else {
                    let size = arg.fp_bytes(osz).unwrap_or(0);
                    self.write_mem(f, modrm, size, true)
                }
            }
        }
    }

    /// The register-file prefix for the `reg` and `vvvv` operands: the
    /// vector length's, except for the gathers of doublewords by quadword
    /// indices, whose data and mask are half the length of the index —
    /// `vpgatherqd xmm1, [rax+ymm2*4], xmm3`.
    fn data_reg(&self) -> &'static str {
        if matches!(self.fields.insn.op, Op::VPGATHERQD | Op::VGATHERQPS) {
            "xmm"
        } else {
            self.vector_reg()
        }
    }

    /// The register-file prefix of a VSIB index: the vector length's,
    /// except for the gathers of quadwords by doubleword indices, which
    /// need only half as many index bits as data.
    fn index_reg(&self) -> &'static str {
        if matches!(self.fields.insn.op, Op::VPGATHERDQ | Op::VGATHERDPD) {
            "xmm"
        } else {
            self.vector_reg()
        }
    }

    /// The register-file prefix for a full-length vector operand: `ymm` in a
    /// `VEX.256` encoding, `xmm` otherwise.
    fn vector_reg(&self) -> &'static str {
        if self.fields.vector_bytes() == 32 {
            "ymm"
        } else {
            "xmm"
        }
    }

    /// One memory operand, in the address size the prefixes selected.
    ///
    /// `size` is the *operand* width for the `byte`/`word`/`dword` hint, and
    /// zero where no hint is wanted.
    fn write_mem(
        &self,
        f: &mut fmt::Formatter<'_>,
        modrm: ModRm,
        size: u8,
        show_size: bool,
    ) -> fmt::Result {
        if show_size && size != 0 {
            f.write_str(size_hint(size))?;
        }
        let sr = self.fields.mem_segment();
        write!(f, "[{}:", seg::name(sr))?;
        let disp = self.fields.disp;
        if self.fields.rip_relative {
            // Printed as the register plus the displacement rather than
            // as a resolved address: the target depends on the length of
            // this very instruction, and a listing that hid that would be
            // unassemblable back.
            f.write_str("rip")?;
            write_disp(f, disp)?;
            return f.write_str("]");
        }
        let wide = regs_for(self.fields.addrsize, false);
        if self.fields.addrsize == 2 {
            if modrm.md == 0 && modrm.rm == 6 {
                return write!(f, "{:#x}]", disp as u16);
            }
            f.write_str(RM_TERMS[modrm.rm as usize])?;
            write_disp(f, disp)?;
            return f.write_str("]");
        }

        // The 32-bit forms: a base, an optional scaled index, and a
        // displacement, any of which may be absent.
        let mut wrote = false;
        if modrm.rm == 4 {
            let sib = self.fields.sib.unwrap_or(isa::Sib::new(0));
            if !(sib.base == 5 && modrm.md == 0) {
                f.write_str(wide[self.fields.base_num() as usize])?;
                wrote = true;
            }
            let vsib = self.fields.insn.src == Arg::Mvsib;
            if vsib {
                // Every index field names a vector register, `100b`
                // included: there is no "no index" in a VSIB.
                if wrote {
                    f.write_str("+")?;
                }
                write!(f, "{}{}", self.index_reg(), self.fields.index_num())?;
                if sib.scale != 0 {
                    write!(f, "*{}", 1u32 << sib.scale)?;
                }
                wrote = true;
            } else if self.fields.has_index() {
                if wrote {
                    f.write_str("+")?;
                }
                f.write_str(wide[self.fields.index_num() as usize])?;
                if sib.scale != 0 {
                    write!(f, "*{}", 1u32 << sib.scale)?;
                }
                wrote = true;
            }
        } else if !(modrm.rm == 5 && modrm.md == 0) {
            f.write_str(wide[self.fields.rm_num() as usize])?;
            wrote = true;
        }
        if wrote {
            write_disp(f, disp)?;
        } else {
            write!(f, "{:#x}", disp as u32)?;
        }
        f.write_str("]")
    }
}

/// The `byte`/`word`/`dword` prefix for an operand of a given width.
const fn size_hint(size: u8) -> &'static str {
    match size {
        1 => "byte ",
        2 => "word ",
        4 => "dword ",
        8 => "qword ",
        // The 80-bit x87 memory format. Intel's assembler spells it `tbyte`
        // — ten bytes, "ten byte" — and every other assembler followed.
        10 => "tbyte ",
        16 => "xmmword ",
        32 => "ymmword ",
        // The two x87 save areas, whose size follows the operand size. No
        // assembler names them, so the operand is printed bare.
        _ => "",
    }
}

/// The name of `SI` or `DI` at an address size, for a string operand.
const fn index_name(addrsize: u8, index: usize) -> &'static str {
    match addrsize {
        2 => REG16[index],
        4 => REG32[index],
        _ => REG64[index],
    }
}

/// A signed displacement, printed the way a listing reads.
///
/// `bp-0x2` rather than `bp+0xfffe` is the difference between a listing that
/// reads and one that has to be decoded again by eye.
fn write_disp(f: &mut fmt::Formatter<'_>, disp: i32) -> fmt::Result {
    if disp == 0 {
        return Ok(());
    }
    if disp < 0 {
        write!(f, "-{:#x}", disp.unsigned_abs())
    } else {
        write!(f, "+{disp:#x}")
    }
}

/// Disassemble one 8086 instruction from a byte slice.
///
/// `cs:ip` is where the instruction lives, which is what makes a relative
/// jump's target printable.
#[must_use]
pub fn disassemble(cs: u16, ip: u16, bytes: &[u8]) -> Disassembled {
    disassemble_as(Gen::I8086, Bits::B16, cs, u64::from(ip), bytes)
}

/// Disassemble one instruction from a byte slice, on a named opcode map.
///
/// `bits` is the code segment's width: it selects the default operand and
/// address sizes, exactly as it does for the interpreter, and it is why the
/// same bytes disassemble differently in a 16-, 32- and 64-bit segment.
#[must_use]
pub fn disassemble_as(map: Gen, bits: Bits, cs: u16, ip: u64, bytes: &[u8]) -> Disassembled {
    let mut at = 0usize;
    let mut kept = [0u8; MAX_KEPT_BYTES];
    let fields = isa::decode_stream_as(map, bits, &mut || {
        let b = bytes.get(at).copied();
        if let Some(b) = b
            && at < MAX_KEPT_BYTES
        {
            kept[at] = b;
        }
        at += 1;
        b
    });
    Disassembled {
        cs,
        ip,
        fields,
        bytes: kept,
        len: fields.len,
        truncated: fields.truncated,
    }
}

/// Disassemble one 8086 instruction by reading guest memory through `read`.
///
/// `read` takes a 20-bit physical address and returns `None` where nothing is
/// readable. Addresses are computed with the 8086's segment arithmetic,
/// wraparound at 1 MiB included, so a listing that runs off the top of memory
/// shows what the CPU would actually fetch.
#[must_use]
pub fn disassemble_at(cs: u16, ip: u16, mut read: impl FnMut(u64) -> Option<u8>) -> Disassembled {
    let mut offset = 0u16;
    let mut kept = [0u8; MAX_KEPT_BYTES];
    let fields = isa::decode_stream(&mut || {
        let addr = super::linear(cs, ip.wrapping_add(offset));
        let b = read(addr);
        if let Some(b) = b
            && (offset as usize) < MAX_KEPT_BYTES
        {
            kept[offset as usize] = b;
        }
        offset = offset.wrapping_add(1);
        b
    });
    Disassembled {
        cs,
        ip: u64::from(ip),
        fields,
        bytes: kept,
        len: fields.len,
        truncated: fields.truncated,
    }
}

/// Disassemble one instruction by reading through `read`, on a named map.
///
/// `read` is given the **offset within the code segment**, not a physical
/// address: on a 386 the base comes from the cached descriptor and only the
/// caller knows it.
#[must_use]
pub fn disassemble_at_as(
    map: Gen,
    bits: Bits,
    cs: u16,
    ip: u64,
    mut read: impl FnMut(u64) -> Option<u8>,
) -> Disassembled {
    let mut offset = 0u64;
    let mut kept = [0u8; MAX_KEPT_BYTES];
    let fields = isa::decode_stream_as(map, bits, &mut || {
        // The fetch pointer wraps in the code segment's own width, so a
        // listing that runs off the end of a 16-bit segment shows what
        // would actually be fetched rather than the bytes after it.
        let at = match bits {
            Bits::B16 => (ip & !0xffff) | u64::from((ip as u16).wrapping_add(offset as u16)),
            Bits::B32 => (ip & !0xffff_ffff) | u64::from((ip as u32).wrapping_add(offset as u32)),
            Bits::B64 => ip.wrapping_add(offset),
        };
        let b = read(at);
        if let Some(b) = b
            && (offset as usize) < MAX_KEPT_BYTES
        {
            kept[offset as usize] = b;
        }
        offset = offset.wrapping_add(1);
        b
    });
    Disassembled {
        cs,
        ip,
        fields,
        bytes: kept,
        len: fields.len,
        truncated: fields.truncated,
    }
}

/// Disassemble `count` consecutive 8086 instructions starting at `cs:ip`.
///
/// Stops early if an instruction cannot be read in full, because everything
/// after it would be decoded from the wrong offset.
#[must_use]
pub fn disassemble_run(
    cs: u16,
    ip: u16,
    count: usize,
    mut read: impl FnMut(u64) -> Option<u8>,
) -> Vec<Disassembled> {
    let mut out = Vec::with_capacity(count);
    let mut ip = ip;
    for _ in 0..count {
        let d = disassemble_at(cs, ip, &mut read);
        let truncated = d.truncated;
        ip = d.next_ip() as u16;
        out.push(d);
        if truncated {
            break;
        }
    }
    out
}

/// Disassemble `count` consecutive instructions on a named map.
#[must_use]
pub fn disassemble_run_as(
    map: Gen,
    bits: Bits,
    cs: u16,
    ip: u64,
    count: usize,
    mut read: impl FnMut(u64) -> Option<u8>,
) -> Vec<Disassembled> {
    let mut out = Vec::with_capacity(count);
    let mut ip = ip;
    for _ in 0..count {
        let d = disassemble_at_as(map, bits, cs, ip, &mut read);
        let truncated = d.truncated;
        ip = d.next_ip();
        out.push(d);
        if truncated {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests;
