//! Executing BMI1 and BMI2: the VEX-encoded general-register instructions.
//!
//! `ANDN`, `BEXTR`, `BLSI`, `BLSMSK` and `BLSR` (BMI1), and `BZHI`, `MULX`,
//! `PDEP`, `PEXT`, `RORX`, `SARX`, `SHLX` and `SHRX` (BMI2). `TZCNT` is
//! BMI1's too, but it is legacy-encoded and lives beside `LZCNT` in `simd`.
//!
//! # The gate
//!
//! They borrow VEX's encoding and none of AVX's state, so none of AVX's
//! gate: no `CR4.OSXSAVE`, no `XCR0`, no `#NM` for `CR0.TS`. What is left is
//! the type 13 exception class every one of their pages names (*Intel SDM*
//! volume 2 §2.5.1, table 2-29): `#UD` without the `CPUID` bit, with
//! `VEX.L = 1` — which the decoder has already turned into `Op::UD` — and in
//! real-address and virtual-8086 mode, where VEX is no prefix at all. A
//! `LOCK`, `66`, `F2`, `F3` or `REX` before the VEX prefix is the decoder's
//! `#UD` too.
//!
//! # Operand size
//!
//! Thirty-two bits, or sixty-four with `VEX.W` in 64-bit mode; outside it
//! `VEX.W` is ignored (each page's opcode table, "W1 ... 64-bit mode only",
//! and the note that `VEX.W1` is treated as `W0` in 32-bit modes). Not the
//! code segment's operand size: there is no `66` to change it, and a
//! 16-bit code segment still runs the 32-bit forms. The decoder folds
//! `VEX.W` into `Fields::rex` only in 64-bit mode, so [`Fields::rex_w`] is
//! the whole rule.
//!
//! # Undefined flags
//!
//! Where a page says a flag is undefined — `AF` and `PF` for most, `SF` for
//! `BEXTR` — it is left as it was, as `BSF`, `BSR`, `LZCNT` and `TZCNT`
//! leave theirs in this core: deterministic, and the cheapest answer. The
//! BMI2 instructions other than `BZHI` affect no flag at all.
//!
//! # Sources
//!
//! *Intel SDM* volume 2, each instruction's page (operation, flags affected,
//! exceptions) and table A-4/A-5/A-6 for the encodings; *AMD64 Architecture
//! Programmer's Manual* volume 3 for the same instructions. No copyleft
//! emulator was consulted (`CLAUDE.md`, provenance).

use super::exec::{Ex, Exec, Fault, VEC_UD};
use super::flags;
use super::isa::{Arg, Fields, Op};

impl Exec<'_> {
    /// Execute one VEX-encoded BMI1 or BMI2 instruction.
    pub(super) fn bmi(&mut self, f: &Fields) -> Ex<()> {
        if !self.has_extension(f.insn) || !self.protected() || self.v86() {
            return Err(Fault::bare(VEC_UD));
        }
        let size = if f.rex_w() { 8 } else { 4 };
        let bits = u32::from(size) * 8;
        let mask = Self::mask(size);
        let op = f.insn.op;
        // Every form reads ModRM r/m; read it first, so a faulting memory
        // operand leaves every register and flag as it was.
        let src = self.read_arg(f, Arg::Ey, size)?;
        match op {
            Op::BLSI | Op::BLSMSK | Op::BLSR => {
                let out = match op {
                    Op::BLSI => src & src.wrapping_neg(),
                    Op::BLSMSK => src ^ src.wrapping_sub(1),
                    _ => src & src.wrapping_sub(1),
                } & mask;
                self.write_arg(f, Arg::By, size, out)?;
                let sign = out & Self::msb(size) != 0;
                self.set_flag(flags::SF, sign);
                self.set_flag(flags::OF, false);
                // `BLSMSK`'s result is never zero, and its page says so by
                // clearing `ZF` outright; the other two report the result.
                self.set_flag(flags::ZF, op != Op::BLSMSK && out == 0);
                // `BLSI`: `CF` is "set if the source is not zero"; `BLSMSK`
                // and `BLSR`: "set if the source is zero".
                self.set_flag(flags::CF, (op == Op::BLSI) == (src != 0));
            }
            Op::ANDN => {
                let first = self.read_arg(f, Arg::By, size)?;
                let out = !first & src & mask;
                self.write_arg(f, Arg::Gy, size, out)?;
                self.set_flag(flags::SF, out & Self::msb(size) != 0);
                self.set_flag(flags::ZF, out == 0);
                self.set_flag(flags::CF | flags::OF, false);
            }
            Op::BEXTR => {
                let control = self.read_arg(f, Arg::By, size)?;
                let out = bextr(src, control, bits);
                self.write_arg(f, Arg::Gy, size, out)?;
                self.set_flag(flags::ZF, out == 0);
                self.set_flag(flags::CF | flags::OF, false);
            }
            Op::BZHI => {
                let index = self.read_arg(f, Arg::By, size)?;
                let (out, past) = bzhi(src, index, bits);
                self.write_arg(f, Arg::Gy, size, out)?;
                self.set_flag(flags::SF, out & Self::msb(size) != 0);
                self.set_flag(flags::ZF, out == 0);
                self.set_flag(flags::CF, past);
                self.set_flag(flags::OF, false);
            }
            Op::PDEP | Op::PEXT => {
                let first = self.read_arg(f, Arg::By, size)?;
                let out = if op == Op::PDEP {
                    pdep(first, src)
                } else {
                    pext(first, src)
                };
                self.write_arg(f, Arg::Gy, size, out & mask)?;
            }
            Op::MULX => {
                let factor = self.state.regs.read(2, size, false);
                let product = u128::from(factor) * u128::from(src);
                let low = product as u64 & mask;
                let high = (product >> bits) as u64 & mask;
                // The low half first, so that with both destinations the same
                // register the high half is what remains (*Intel SDM* volume
                // 2, `MULX`: "If the first and second operand are identical,
                // it will contain the high half of the multiplication
                // result").
                self.write_arg(f, Arg::By, size, low)?;
                self.write_arg(f, Arg::Gy, size, high)?;
            }
            Op::RORX => {
                let count = (f.imm as u32) & (bits - 1);
                self.write_arg(f, Arg::Gy, size, rotate_right(src, count, bits))?;
            }
            Op::SHLX | Op::SHRX | Op::SARX => {
                // The count is masked to five or six bits, as the legacy
                // shifts mask theirs, and nothing else about it is read.
                let count = (self.read_arg(f, Arg::By, size)? as u32) & (bits - 1);
                let out = match op {
                    Op::SHLX => src << count,
                    Op::SHRX => src >> count,
                    _ => (Self::sign_extend(src, size) as i64 >> count) as u64,
                };
                self.write_arg(f, Arg::Gy, size, out & mask)?;
            }
            _ => return Err(Fault::bare(VEC_UD)),
        }
        Ok(())
    }
}

/// `BEXTR`: `control[7:0]` is the start bit and `control[15:8]` the length,
/// over a source of `bits` bits zero-extended without limit — so a start at
/// or past the width, or a length of zero, extracts nothing, and a field
/// that runs off the top is cut there (*Intel SDM* volume 2, `BEXTR`,
/// "Operation": `TEMP := ZERO_EXTEND_TO_512(SRC1)`).
#[must_use]
pub(super) const fn bextr(src: u64, control: u64, bits: u32) -> u64 {
    let start = (control & 0xff) as u32;
    let len = ((control >> 8) & 0xff) as u32;
    if start >= bits {
        return 0;
    }
    let field = src >> start;
    if len >= 64 {
        field
    } else {
        field & ((1 << len) - 1)
    }
}

/// `BZHI`: the source with every bit from `index[7:0]` upward cleared, and
/// whether the index was past the operand — which is `CF`, and then leaves
/// the source whole (*Intel SDM* volume 2, `BZHI`).
#[must_use]
pub(super) const fn bzhi(src: u64, index: u64, bits: u32) -> (u64, bool) {
    let n = (index & 0xff) as u32;
    if n >= bits {
        (src, true)
    } else {
        (src & ((1 << n) - 1), false)
    }
}

/// `PDEP`: the low bits of `src`, in order, at the positions of `mask`'s
/// set bits, lowest first; every other bit zero.
#[must_use]
pub(super) const fn pdep(src: u64, mask: u64) -> u64 {
    let mut out = 0;
    let mut m = mask;
    let mut k = 0;
    while m != 0 {
        let lowest = m & m.wrapping_neg();
        if (src >> k) & 1 != 0 {
            out |= lowest;
        }
        m ^= lowest;
        k += 1;
    }
    out
}

/// `PEXT`: the bits of `src` at the positions of `mask`'s set bits, packed
/// into the low bits of the result in order, lowest first.
#[must_use]
pub(super) const fn pext(src: u64, mask: u64) -> u64 {
    let mut out = 0;
    let mut m = mask;
    let mut k = 0;
    while m != 0 {
        let lowest = m & m.wrapping_neg();
        if src & lowest != 0 {
            out |= 1 << k;
        }
        m ^= lowest;
        k += 1;
    }
    out
}

/// Rotate the low `bits` bits of `value` right by `count`, already reduced
/// below `bits`.
#[must_use]
const fn rotate_right(value: u64, count: u32, bits: u32) -> u64 {
    if bits == 64 {
        value.rotate_right(count)
    } else {
        (value as u32).rotate_right(count) as u64
    }
}

#[cfg(test)]
mod tests;
