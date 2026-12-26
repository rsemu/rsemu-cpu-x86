//! Executing the x87 escapes and the SSE instructions.
//!
//! The arithmetic is [`rsemu_float`]'s and the registers are [`super::fpu`]'s;
//! what is here is the *instruction* layer between them — operand plumbing,
//! the stack discipline, the condition codes, and the three exception gates.
//!
//! # The three gates, in the order hardware applies them
//!
//! | | x87 | SSE |
//! | --- | --- | --- |
//! | the feature is absent | `#UD` | `#UD` |
//! | `CR0.EM` set | `#NM` — software emulation is the point | `#UD` |
//! | `CR4.OSFXSR` clear | — | `#UD` |
//! | `CR0.TS` set | `#NM` | `#NM` |
//! | an exception is pending | `#MF` *before* the instruction | — |
//!
//! The asymmetry in the `CR0.EM` row is the one worth stating: `CR0.EM` exists
//! so an operating system can emulate an absent 387 in an `#NM` handler, and
//! there has never been a software-emulation protocol for SSE, so setting it
//! makes an SSE instruction invalid rather than trappable (*Intel SDM* volume 1
//! §11.5.1, and volume 3 table 2-2).
//!
//! # What an unmasked exception does
//!
//! On x87 it depends on where the exception was found.
//!
//! * **In the operands** — an invalid operation, a zero divide, a denormal
//!   operand: the instruction stops with the operands left for the handler
//!   (*Intel SDM* volume 1 §8.5.1 to §8.5.3), and nothing its result would
//!   have raised is recorded.
//! * **In the result, with a register to put it in** — precision, overflow,
//!   underflow: the result is delivered, `C1` says whether it was rounded
//!   up, and any pop or push is completed. For precision alone that is the
//!   ordinary rounded result (§8.5.6). For an overflow or underflow it is
//!   the exact result rounded to the precision in force **with an unbounded
//!   exponent**, and its exponent then moved 24576 binades back into range
//!   — down after an overflow, up after an underflow — so the handler has a
//!   number that has lost nothing but its scale (§8.5.4, §8.5.5). `PE` is
//!   set beside `OE` or `UE` only if that rounding was inexact. And an
//!   unmasked underflow needs only a *tiny* result, not an inexact one: the
//!   exact sum of two denormals raises it, as does the exact, denormal
//!   remainder `FPREM` leaves.
//! * **In the result of a store to memory** — `FST`/`FSTP` to `m32fp` or
//!   `m64fp`: nothing is stored, nothing is popped, and the flag is set
//!   without `PE`. Tiny is again enough for the underflow.
//!
//! `FSCALE` can leave the range by more than one adjustment covers. Then the
//! result is an infinity or a zero of the right sign (§8.5.4, §8.5.5), and —
//! which the manual does not say, and an AMD Zen 5 part does — in every
//! rounding direction, with `PE` set, and `C1` set for the infinity and
//! clear for the zero.
//!
//! The arithmetic that knows the unrounded result is [`rsemu_float`]'s:
//! [`trapped`] and [`elementary::trapped`] take the two masks and hand back
//! the adjusted result, and `Exec::x87_finish` writes it.
//!
//! Either way x87 defers the exception itself: `ES` and `B` go up and the
//! fault waits for the next floating-point instruction. SSE raises `#XM` on
//! the spot, leaving its destination alone whatever the exception (§11.5.3),
//! and only if `CR4.OSXMMEXCPT` says the operating system installed a
//! handler for it — otherwise it is `#UD`, which is Intel's way of making a
//! kernel that forgot to set the bit fail loudly rather than at random.
//!
//! # The transcendentals
//!
//! `F2XM1`, `FYL2X`, `FYL2XP1`, `FPTAN`, `FPATAN`, `FSIN`, `FCOS` and
//! `FSINCOS` deliver the **correctly rounded** result, from
//! [`rsemu_float::elementary`]: within the architectural accuracy bound on
//! every part, and the same bits on every host. Precision control does not
//! apply to them — it governs a closed list of instructions (*Intel SDM*
//! volume 1 §8.1.5.2) — so they always round to 64 bits, in the direction
//! `RC` names. Like the basic arithmetic they report an increase in
//! magnitude through `C1`, and like it they deliver their result under an
//! unmasked precision, overflow or underflow exception — adjusted, for the
//! last two — as a processor is seen to.
//!
//! Three choices the manual leaves open, made here and recorded:
//!
//! * `FPTAN` of a NaN or an infinity still pushes `1.0` over the (NaN or
//!   indefinite) result, as its pseudo-code reads for any operand under
//!   `2^63`; `FSINCOS` of one leaves the NaN or indefinite in both registers.
//! * A stack overflow on `FPTAN` or `FSINCOS` — `ST(7)` occupied — under a
//!   masked `IM` writes the indefinite to both result registers, each being a
//!   destination the masked response fills.
//! * `FSINCOS`'s `C1` is the cosine's rounding direction: the value left in
//!   `ST(0)`, the last one written.
//!
//! # What is deliberately not here
//!
//! * **The real-address-mode `FNSTENV` image.** The four layouts differ only
//!   in how the instruction and data pointers are packed; the control, status
//!   and tag words are at the same offsets in all four, and those are what
//!   software reads. The protected-mode packing is written in all cases.
//!
//! # Sources
//!
//! *Intel SDM* volume 1 chapters 8, 10 and 11; volume 2 for every instruction
//! reference and for `FXSAVE`'s memory image; volume 3 §2.5 and table 2-2 for
//! the control-register gating. No copyleft emulator or soft-float library was
//! consulted (`CLAUDE.md`, provenance).

use rsemu_core::sync;
use rsemu_float::elementary;
use rsemu_float::x87::{self as f80, F80, Precision, RoundedResult, rounded, trapped};
use rsemu_float::{B32, B64, Category, Env, Flags, Round, binary};

use super::exec::{Ex, Exec, Fault, VEC_GP, VEC_MF, VEC_NM, VEC_SS, VEC_UD, VEC_XM};
use super::flags;
use super::fpu::{Tag, X87, cw, mxcsr, sw};
use super::isa::{Arg, Fields, Op, seg};
use super::prot::{cr0, cr4};

/// The seven constants `FLD1` and its six siblings push.
///
/// These are the correctly-rounded 80-bit encodings of the values themselves,
/// which are facts about the numbers rather than anyone's table: `pi/2 * 2^63`
/// rounded to sixty-four bits is `0xc90f_daa2_2168_c235` however it is
/// computed. *Intel SDM* volume 1 §8.3.5 lists them.
///
/// One rounding subtlety is **not** modelled and is recorded here rather than
/// hidden: real hardware rounds these constants according to `RC`, because it
/// keeps them to more than 64 bits internally. This pushes the
/// round-to-nearest encoding whatever `RC` says.
mod konst {
    use rsemu_float::x87::F80;

    /// `+1.0`.
    pub(super) const ONE: F80 = F80::new(0x3fff, 0x8000_0000_0000_0000);
    /// `log2(10)`.
    pub(super) const L2T: F80 = F80::new(0x4000, 0xd49a_784b_cd1b_8afe);
    /// `log2(e)`.
    pub(super) const L2E: F80 = F80::new(0x3fff, 0xb8aa_3b29_5c17_f0bc);
    /// `pi`.
    pub(super) const PI: F80 = F80::new(0x4000, 0xc90f_daa2_2168_c235);
    /// `log10(2)`.
    pub(super) const LG2: F80 = F80::new(0x3ffd, 0x9a20_9a84_fbcf_f799);
    /// `ln(2)`.
    pub(super) const LN2: F80 = F80::new(0x3ffe, 0xb172_17f7_d1cf_79ac);
}

impl Exec<'_> {
    // -----------------------------------------------------------------
    // Gating
    // -----------------------------------------------------------------

    /// Whether this instance has an x87 unit at all.
    #[inline]
    fn has_x87(&self) -> bool {
        self.cfg.features.fpu
    }

    /// The three x87 gates, in hardware's order.
    ///
    /// `CR0.EM` and `CR0.TS` both divert to `#NM` and mean opposite things:
    /// the first says there is no unit and software will emulate it, the
    /// second says the unit's state belongs to another task and has to be
    /// swapped in first. The processor does not distinguish them and neither
    /// does this — the handler reads `CR0` and finds out.
    fn x87_gate(&mut self, op: Op) -> Ex<()> {
        // A part with no unit never reaches here: `Exec::execute` sends the
        // whole escape range down the coprocessor path before the operation
        // is consulted, because that is what an 80386 with no 80387 does.
        debug_assert!(self.has_x87());
        if self.state.sys.cr0 & (cr0::EM | cr0::TS) != 0 {
            return Err(Fault::bare(VEC_NM));
        }
        // The deferred `#MF`. The six "no-wait" forms skip it deliberately:
        // they are the instructions an `#MF` handler runs, and taking the
        // exception again inside its own handler is an infinite regress.
        if !op.x87_no_wait() && self.x87_pending_fault() {
            return Err(Fault::bare(VEC_MF));
        }
        Ok(())
    }

    /// Whether a pending unmasked x87 exception may be delivered as `#MF`.
    ///
    /// Only with `CR0.NE` set. With it clear the 387's `FERR#` pin is the
    /// route, and a PC's chipset turns that into IRQ 13 — no such pin is
    /// modelled here, so the exception simply stays pending rather than being
    /// delivered down a path that does not exist. Every guest that unmasks an
    /// exception sets `NE` first; a guest that does not has asked for the
    /// external route and gets nothing instead of getting it wrong.
    pub(super) fn x87_pending_fault(&self) -> bool {
        self.state.x87.pending() && self.state.sys.cr0 & cr0::NE != 0
    }

    /// The SSE gates. See this module's table.
    fn sse_gate(&mut self, op: Op) -> Ex<()> {
        let features = self.cfg.features;
        match op {
            // `FXSAVE` and `FXRSTOR` are gated by `FXSR` alone: they are how
            // an operating system saves the state, so they have to work
            // before it has committed to using SSE.
            Op::FXSAVE | Op::FXRSTOR => {
                if !features.fxsr {
                    return Err(Fault::bare(VEC_UD));
                }
                if self.state.sys.cr0 & cr0::TS != 0 {
                    return Err(Fault::bare(VEC_NM));
                }
                return Ok(());
            }
            // The fences are not floating-point instructions and are gated by
            // nothing: `SFENCE` came with SSE and the other two with SSE2, and
            // on a core with one bus each is already satisfied.
            Op::SFENCE | Op::LFENCE | Op::MFENCE => {
                if !features.sse {
                    return Err(Fault::bare(VEC_UD));
                }
                return Ok(());
            }
            _ => {}
        }
        let needs_sse2 = op.is_sse2_packed_int()
            || matches!(
                op,
                Op::ADDPD
                    | Op::ADDSD
                    | Op::ANDNPD
                    | Op::ANDPD
                    | Op::CMPPD
                    | Op::CMPSD
                    | Op::COMISD
                    | Op::CVTDQ2PD
                    | Op::CVTDQ2PS
                    | Op::CVTPD2DQ
                    | Op::CVTPD2PS
                    | Op::CVTPS2DQ
                    | Op::CVTPS2PD
                    | Op::CVTSD2SI
                    | Op::CVTSD2SS
                    | Op::CVTSI2SD
                    | Op::CVTSS2SD
                    | Op::CVTTPD2DQ
                    | Op::CVTTPS2DQ
                    | Op::CVTTSD2SI
                    | Op::DIVPD
                    | Op::DIVSD
                    | Op::MAXPD
                    | Op::MAXSD
                    | Op::MINPD
                    | Op::MINSD
                    | Op::MOVAPD
                    | Op::MOVD
                    | Op::MOVDQA
                    | Op::MOVDQU
                    | Op::MOVHPD
                    | Op::MOVLPD
                    | Op::MOVMSKPD
                    | Op::MOVNTPD
                    | Op::MOVQ
                    | Op::MOVSD
                    | Op::MOVUPD
                    | Op::MULPD
                    | Op::MULSD
                    | Op::ORPD
                    | Op::PAND
                    | Op::PANDN
                    | Op::POR
                    | Op::PXOR
                    | Op::SHUFPD
                    | Op::SQRTPD
                    | Op::SQRTSD
                    | Op::SUBPD
                    | Op::SUBSD
                    | Op::UCOMISD
                    | Op::UNPCKHPD
                    | Op::UNPCKLPD
                    | Op::XORPD
            );
        if !features.sse || (needs_sse2 && !features.sse2) {
            return Err(Fault::bare(VEC_UD));
        }
        // `CR0.EM` is `#UD` here rather than `#NM`: there is no
        // software-emulation protocol for SSE, so a kernel that set the bit
        // meant "no SIMD", not "call me".
        if self.state.sys.cr0 & cr0::EM != 0 || self.state.sys.cr4 & cr4::OSFXSR == 0 {
            return Err(Fault::bare(VEC_UD));
        }
        if self.state.sys.cr0 & cr0::TS != 0 {
            return Err(Fault::bare(VEC_NM));
        }
        Ok(())
    }

    /// Record the SIMD exceptions an operation raised, and fault if any of
    /// them is unmasked.
    ///
    /// Returns `Ok(())` when the instruction may go on to write its
    /// destination, and otherwise propagates — an unmasked exception leaves
    /// the destination exactly as the handler needs to see it, and the `?` at
    /// every call site is what implements that.
    pub(super) fn sse_raise(&mut self, flags: Flags) -> Ex<()> {
        if !self.state.sse.raise(flags) {
            return Ok(());
        }
        if self.state.sys.cr4 & cr4::OSXMMEXCPT == 0 {
            // The operating system unmasked an exception and gave the
            // processor nowhere to deliver it. `#UD` is what the architecture
            // says, and it is the loud failure a silent one would hide.
            return Err(Fault::bare(VEC_UD));
        }
        Err(Fault::bare(VEC_XM))
    }

    // -----------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------

    /// Read the ten bytes of an `m80fp`.
    fn read_f80(&mut self, sr: u8, off: u64) -> Ex<F80> {
        self.grouped(|this| {
            let lo = this.read_mem(sr, off, 8)?;
            let hi = this.read_mem(sr, off.wrapping_add(8), 2)? as u16;
            Ok(F80::new(hi, lo))
        })
    }

    /// Write the ten bytes of an `m80fp`.
    fn write_f80(&mut self, sr: u8, off: u64, value: F80) -> Ex<()> {
        self.require_store(sr, off, 10)?;
        self.grouped(|this| {
            this.write_mem(sr, off, 8, value.sig)?;
            this.write_mem(sr, off.wrapping_add(8), 2, u64::from(value.sign_exp))
        })
    }

    /// Read a 128-bit operand as `[low, high]`, two bus transfers.
    fn read_xmm_mem(&mut self, sr: u8, off: u64) -> Ex<[u64; 2]> {
        self.grouped(|this| {
            let lo = this.read_mem(sr, off, 8)?;
            let hi = this.read_mem(sr, off.wrapping_add(8), 8)?;
            Ok([lo, hi])
        })
    }

    /// Write a 128-bit operand.
    fn write_xmm_mem(&mut self, sr: u8, off: u64, value: [u64; 2]) -> Ex<()> {
        self.require_store(sr, off, 16)?;
        self.grouped(|this| {
            this.write_mem(sr, off, 8, value[0])?;
            this.write_mem(sr, off.wrapping_add(8), 8, value[1])
        })
    }

    /// Refuse a memory operand that is not sixteen-byte aligned.
    ///
    /// The `MOVAPS`/`MOVAPD`/`MOVDQA` family is defined to raise `#GP(0)` on a
    /// misaligned address rather than to do the access slowly, and software
    /// leans on it: the unaligned form exists precisely so that the aligned
    /// one can be a checked assertion (*Intel SDM* volume 2, `MOVAPS`).
    ///
    /// Called before the operand is touched, so the fault comes ahead of
    /// anything the access itself could raise. That is the order a processor
    /// takes them in: a misaligned operand on an unmapped page is `#GP(0)`
    /// and not `#PF`, and one at a non-canonical address through the stack
    /// segment is `#GP(0)` and not `#SS(0)` (observed on an AMD Zen 5 part;
    /// the manuals list the conditions without ranking them).
    fn require_aligned(&self, off: u64) -> Ex<()> {
        if off.is_multiple_of(16) {
            Ok(())
        } else {
            Err(Fault::gp(0))
        }
    }

    // -----------------------------------------------------------------
    // x87
    // -----------------------------------------------------------------

    /// Execute one x87 instruction.
    pub(super) fn x87_instruction(&mut self, f: &Fields) -> Ex<()> {
        let op = f.insn.op;
        // `FISTTP` is SSE3's, and an absent extension is `#UD` ahead of every
        // other gate — the same order the SSE instructions apply.
        if op == Op::FISTTP && !self.cfg.features.sse3 {
            return Err(Fault::bare(VEC_UD));
        }
        self.x87_gate(op)?;
        // The instruction pointer, data pointer and opcode the environment
        // reports. **All three** are frozen across the control instructions,
        // and it has to be all three: a handler's first act is `FNSTENV`, and
        // if that updated the data pointer to its own save area then the `FDP`
        // field the handler then reads would name the save area instead of the
        // operand that faulted — which is the entire purpose of the field.
        //
        // The list is the nine control instructions (*Intel SDM* volume 1
        // §8.1.8); everything else, `FDECSTP` and `FFREE` included, updates.
        if !op.x87_freezes_pointers() {
            let x = &mut self.state.x87;
            x.last_ip = self.start_ip;
            x.last_cs = self.entry.cs;
            // Eleven bits: the low three of the escape byte and all eight of
            // the ModRM byte.
            let modrm = f
                .modrm
                .map_or(0u16, |m| u16::from((m.md << 6) | (m.reg << 3) | m.rm));
            x.last_op = (u16::from(f.opcode & 7) << 8) | modrm;
            if let Some((sr, off)) = self.ea {
                x.last_dp = off;
                x.last_ds = self.entry.segment(sr);
            }
        }
        // `C1` is this instruction's own: clear unless it rounded a result
        // up or overflowed the stack, which is how the manual words it for
        // each instruction in turn ("set to 0 if stack underflow occurred",
        // "set if result was rounded up; cleared otherwise"). A processor
        // clears it for the instructions the manual leaves it undefined
        // after as well — `FFREE`, `FNOP`, a store of an extended value, an
        // instruction stopped by an unmasked exception — so it is cleared
        // here once and set below where it is earned. Not for the control
        // instructions, and not for the three kinds that part leaves it
        // alone after: `FNOP`, the conditional moves, and the compares that
        // write `EFLAGS` (a stack underflow in one of those still clears
        // it). Observed on an AMD Zen 5 part.
        if !op.x87_freezes_pointers() && !Self::x87_keeps_c1(op) {
            self.state.x87.status &= !sw::C1;
        }
        match op {
            Op::FLD => self.x87_load(f),
            Op::FILD => self.x87_load_int(f),
            Op::FLD1 => self.x87_push_checked(konst::ONE),
            Op::FLDZ => self.x87_push_checked(F80::ZERO),
            Op::FLDL2T => self.x87_push_constant(konst::L2T, true),
            Op::FLDL2E => self.x87_push_constant(konst::L2E, false),
            Op::FLDPI => self.x87_push_constant(konst::PI, false),
            Op::FLDLG2 => self.x87_push_constant(konst::LG2, false),
            Op::FLDLN2 => self.x87_push_constant(konst::LN2, false),
            Op::FST | Op::FSTP => self.x87_store(f, op == Op::FSTP),
            Op::FIST | Op::FISTP => self.x87_store_int(f, op == Op::FISTP, false),
            Op::FISTTP => self.x87_store_int(f, true, true),
            Op::FBLD => self.x87_load_bcd(),
            Op::FBSTP => self.x87_store_bcd(),
            Op::FSIN | Op::FCOS | Op::FPTAN | Op::FSINCOS => self.x87_trig(op),
            Op::F2XM1 => {
                let (env, _) = self.x87_env();
                let (a, may_write) = self.x87_st(0);
                let Some(a) = a else {
                    if may_write {
                        self.state.x87.set(0, F80::INDEFINITE);
                    }
                    return Ok(());
                };
                let unmasked = self.x87_trapped();
                let r = elementary::trapped::exp2m1(a, Precision::Extended, env, unmasked);
                self.x87_finish(0, r, false)
            }
            Op::FPATAN | Op::FYL2X | Op::FYL2XP1 => self.x87_dyadic(op),
            Op::FXCH => self.x87_exchange(f),
            Op::FFREE => {
                self.state.x87.free(Self::sti(f));
                Ok(())
            }
            // `DF C0+i`: `FFREE ST(i)` and then a pop, with no check of
            // either register. In no manual's instruction pages and in
            // every processor since the 8087; compilers have emitted it to
            // discard a result.
            Op::FFREEP => {
                self.state.x87.free(Self::sti(f));
                self.state.x87.pop();
                Ok(())
            }
            Op::FINCSTP => {
                self.state.x87.inc_top();
                self.state.x87.status &= !sw::C1;
                Ok(())
            }
            Op::FDECSTP => {
                self.state.x87.dec_top();
                self.state.x87.status &= !sw::C1;
                Ok(())
            }
            // `FENI`, `FDISI` and `FSETPM` switched things an 8087 and an
            // 80287 had and nothing later has; they are accepted and do
            // nothing (*Intel SDM* volume 3 §23.18.5.1 and §23.18.5.2).
            Op::FNOP | Op::FNENI | Op::FNDISI | Op::FNSETPM => Ok(()),
            // `D9 D8+i`: the store-and-pop that checks nothing. AMD's opcode
            // map names it `FSTPNCE`, "no check for empty".
            Op::FSTPNCE => {
                // An empty `ST(0)` is not stored, and is popped all the
                // same (observed on an AMD Zen 5 part).
                if self.state.x87.occupied(0) {
                    let value = self.state.x87.raw(0);
                    self.state.x87.set(Self::sti(f), value);
                }
                self.state.x87.pop();
                Ok(())
            }
            Op::FCHS | Op::FABS => self.x87_sign(op == Op::FABS),
            Op::FADD | Op::FSUB | Op::FSUBR | Op::FMUL | Op::FDIV | Op::FDIVR => {
                self.x87_arith(f, op, false)
            }
            Op::FADDP | Op::FSUBP | Op::FSUBRP | Op::FMULP | Op::FDIVP | Op::FDIVRP => {
                self.x87_arith(f, Self::unpopped(op), true)
            }
            Op::FIADD | Op::FISUB | Op::FISUBR | Op::FIMUL | Op::FIDIV | Op::FIDIVR => {
                self.x87_arith_int(f, op)
            }
            Op::FSQRT => self.x87_unary(|v, pc, env| rounded::sqrt_to(v, pc.spec(), env)),
            // `FRNDINT` discards the precision control, and `FSCALE` below
            // does too. That is not an omission: *Intel SDM* volume 1 §8.1.5.2
            // gives a **closed** list of the instructions `PC` affects — the
            // add, subtract, multiply and divide families and `FSQRT` — and
            // neither of these is on it. Rounding to an integer is not a
            // precision-control operation to begin with.
            Op::FRNDINT => self.x87_unary(|v, _pc, env| rounded::round_to_integral(v, env)),
            Op::FSCALE => self.x87_scale(),
            Op::FXTRACT => self.x87_extract(),
            Op::FPREM | Op::FPREM1 => self.x87_remainder(op == Op::FPREM1),
            Op::FCOM | Op::FCOMP => self.x87_compare(f, true, if op == Op::FCOMP { 1 } else { 0 }),
            Op::FCOMPP => self.x87_compare(f, true, 2),
            Op::FUCOM | Op::FUCOMP => {
                self.x87_compare(f, false, if op == Op::FUCOMP { 1 } else { 0 })
            }
            Op::FUCOMPP => self.x87_compare(f, false, 2),
            Op::FICOM | Op::FICOMP => self.x87_compare_int(f, op == Op::FICOMP),
            Op::FTST => self.x87_test(),
            Op::FXAM => {
                self.x87_examine();
                Ok(())
            }
            Op::FCOMI | Op::FCOMIP => self.x87_compare_flags(f, true, op == Op::FCOMIP),
            Op::FUCOMI | Op::FUCOMIP => self.x87_compare_flags(f, false, op == Op::FUCOMIP),
            Op::FCMOVB
            | Op::FCMOVE
            | Op::FCMOVBE
            | Op::FCMOVU
            | Op::FCMOVNB
            | Op::FCMOVNE
            | Op::FCMOVNBE
            | Op::FCMOVNU => self.x87_cmov(f, op),
            Op::FNINIT => {
                self.state.x87.init();
                Ok(())
            }
            Op::FNCLEX => {
                self.state.x87.clear_exceptions();
                Ok(())
            }
            Op::FLDCW => {
                let value = self.read_arg(f, Arg::Ew, 2)? as u16;
                self.state.x87.control = cw::loaded(value);
                // Loading a control word can unmask an exception that is
                // already flagged, and the summary bit has to catch up — this
                // is how an `FLDCW` becomes the instruction *after* which the
                // pending `#MF` fires.
                self.x87_resummarise();
                Ok(())
            }
            Op::FNSTCW => {
                let value = u64::from(self.state.x87.control);
                self.write_arg(f, Arg::Ew, 2, value)
            }
            Op::FNSTSW => {
                let value = u64::from(self.state.x87.status);
                if f.modrm.is_some_and(super::isa::ModRm::is_register) {
                    // `DF E0` is `FNSTSW AX` and nothing else: the `r/m` field
                    // is part of the opcode rather than an operand, so a `REX`
                    // prefix cannot redirect it to `R8W` the way it would for
                    // a real `Ew`.
                    self.state.regs.set_word(0, value as u16);
                    return Ok(());
                }
                self.write_arg(f, Arg::Ew, 2, value)
            }
            Op::FNSTENV => self.x87_store_env(f),
            Op::FLDENV => self.x87_load_env(f),
            Op::FNSAVE => self.x87_save(f),
            Op::FRSTOR => self.x87_restore(f),
            // Every operation `Op::is_x87` reports is handled above; a new one
            // reaching here is a table that grew without its implementation.
            _ => Err(Fault::bare(VEC_UD)),
        }
    }

    /// The instructions that leave `C1` as they found it.
    const fn x87_keeps_c1(op: Op) -> bool {
        matches!(
            op,
            Op::FNOP
                | Op::FNENI
                | Op::FNDISI
                | Op::FNSETPM
                | Op::FCMOVB
                | Op::FCMOVE
                | Op::FCMOVBE
                | Op::FCMOVU
                | Op::FCMOVNB
                | Op::FCMOVNE
                | Op::FCMOVNBE
                | Op::FCMOVNU
                | Op::FCOMI
                | Op::FCOMIP
                | Op::FUCOMI
                | Op::FUCOMIP
        )
    }

    /// The non-popping form of a popping arithmetic operation.
    const fn unpopped(op: Op) -> Op {
        match op {
            Op::FADDP => Op::FADD,
            Op::FSUBP => Op::FSUB,
            Op::FSUBRP => Op::FSUBR,
            Op::FMULP => Op::FMUL,
            Op::FDIVP => Op::FDIV,
            _ => Op::FDIVR,
        }
    }

    /// The stack index the ModRM `r/m` field names.
    fn sti(f: &Fields) -> u8 {
        f.modrm.map_or(0, |m| m.rm)
    }

    /// Recompute `ES` and `B` from the flags and the masks.
    ///
    /// `ES` is treated as a **combinational** function of the six flags and
    /// the six masks rather than as a latch — §8.1.3 defines it as "set when
    /// any unmasked exception bits are set", present tense — and that is what
    /// makes the rest of the model hang together. It is why `FNSTENV`, whose
    /// documented side effect is to mask everything, takes the unit out of the
    /// faulting state without a separate clear, so a handler can execute
    /// floating-point instructions without immediately re-faulting; and why an
    /// `FLDCW` that unmasks an already-flagged exception makes the *next*
    /// instruction take `#MF`. A latched `ES` would need both of those written
    /// as special cases, and would leave `FLDENV` able to restore a summary
    /// bit that disagrees with the flags beside it.
    pub(super) fn x87_resummarise(&mut self) {
        let x = &mut self.state.x87;
        let live = x.status & sw::EXCEPTIONS & x.unmasked();
        if live != 0 {
            x.status |= sw::ES | sw::B;
        } else {
            x.status &= !(sw::ES | sw::B);
        }
    }

    /// The environment and precision the control word selects.
    fn x87_env(&self) -> (Env, Precision) {
        (self.state.x87.env(), self.state.x87.precision())
    }

    /// Which of overflow and underflow the control word leaves unmasked: the
    /// two whose unmasked response is a different *result*, which the
    /// arithmetic therefore has to be told about ([`trapped`]).
    fn x87_trapped(&self) -> Flags {
        let unmasked = self.state.x87.unmasked();
        let mut flags = Flags::NONE;
        for flag in [Flags::OVERFLOW, Flags::UNDERFLOW] {
            if flag.to_x87_status() as u16 & unmasked != 0 {
                flags |= flag;
            }
        }
        flags
    }

    /// Push a value, taking a stack overflow if `ST(7)` is occupied.
    ///
    /// The register that becomes the new `ST(0)` is the current `ST(7)`, so
    /// that — not `ST(0)` — is the one whose tag decides.
    fn x87_push_checked(&mut self, value: F80) -> Ex<()> {
        if self.state.x87.occupied(7) {
            // §8.5.1.1: `IE` and `SF` with `C1` set, and the masked response
            // still moves `TOP` and writes the indefinite. That is why a
            // program that overflows once keeps producing indefinites.
            if self.state.x87.stack_fault(true) {
                return Ok(());
            }
            self.state.x87.dec_top();
            self.state.x87.set(0, F80::INDEFINITE);
            return Ok(());
        }
        self.state.x87.status &= !sw::C1;
        self.state.x87.dec_top();
        self.state.x87.set(0, value);
        Ok(())
    }

    /// Push one of the five irrational constants, rounded as `RC` says.
    ///
    /// "The internal value of the constant is rounded according to the RC
    /// field" (*Intel SDM* volume 2, `FLD1/FLDL2T/...`, and volume 1
    /// §8.3.2 on the 66-bit internal values). `nearest` is the constant
    /// rounded to nearest; `log2(10)` is the one of the five that rounds
    /// *down* to get there, so it is one unit larger rounding up and the
    /// other four are one unit smaller rounding down or toward zero. No
    /// precision exception: observed on an AMD Zen 5 part.
    fn x87_push_constant(&mut self, nearest: F80, rounded_down: bool) -> Ex<()> {
        let rc = (self.state.x87.control >> 10) & 3;
        let sig = match (rounded_down, rc) {
            (true, 2) => nearest.sig + 1,
            (false, 1 | 3) => nearest.sig - 1,
            _ => nearest.sig,
        };
        self.x87_push_checked(F80::new(nearest.sign_exp, sig))
    }

    /// Read `ST(i)`, or record a stack underflow and return `None`.
    ///
    /// The second element says whether the caller may still write a result:
    /// an unmasked `IE` leaves the destination alone.
    fn x87_st(&mut self, i: u8) -> (Option<F80>, bool) {
        if self.state.x87.occupied(i) {
            return (Some(self.state.x87.raw(i)), true);
        }
        let unmasked = self.state.x87.stack_fault(false);
        (None, !unmasked)
    }

    /// `FLD`: push a value from memory or from another stack register.
    fn x87_load(&mut self, f: &Fields) -> Ex<()> {
        let (env, _) = self.x87_env();
        // A full stack answers before the operand is looked at: a denormal
        // or a signaling NaN in memory raises nothing when the push has
        // nowhere to go.
        let full = self.state.x87.occupied(7);
        let (value, flags) = match f.insn.src {
            Arg::Sti => {
                let (v, may_write) = self.x87_st(Self::sti(f));
                let Some(v) = v else {
                    if may_write {
                        return self.x87_push_indefinite();
                    }
                    return Ok(());
                };
                (v, Flags::NONE)
            }
            Arg::Mf32 => {
                let (sr, off) = self.ea();
                let bits = self.read_mem(sr, off, 4)?;
                if full {
                    return self.x87_push_checked(F80::ZERO);
                }
                f80::from_binary::<B32>(bits, env)
            }
            Arg::Mf64 => {
                let (sr, off) = self.ea();
                let bits = self.read_mem(sr, off, 8)?;
                if full {
                    return self.x87_push_checked(F80::ZERO);
                }
                f80::from_binary::<B64>(bits, env)
            }
            _ => {
                // `m80fp` is the register format, so the ten bytes are moved
                // without conversion — an unsupported encoding is loaded as
                // it stands and only complained about when something tries to
                // compute with it.
                let (sr, off) = self.ea();
                let v = self.read_f80(sr, off)?;
                (v, Flags::NONE)
            }
        };
        // An unmasked invalid operation stops the load. An unmasked denormal
        // operand does not: the converted value is pushed and the exception
        // is left pending behind it (observed on an AMD Zen 5 part).
        if self.state.x87.raise(flags) && flags.contains(Flags::INVALID) {
            return Ok(());
        }
        self.x87_push_checked(value)
    }

    /// The masked response to reading an empty register on a push.
    fn x87_push_indefinite(&mut self) -> Ex<()> {
        // Onto a full stack too. That would be an overflow, but the
        // underflow has already been recorded and is the one reported: `C1`
        // stays clear (rsemu/rsemu#335, `D9 C4` with `ST(4)` empty and
        // `ST(7)` not).
        self.state.x87.dec_top();
        self.state.x87.set(0, F80::INDEFINITE);
        Ok(())
    }

    /// `FILD`: push an integer from memory, converted exactly.
    fn x87_load_int(&mut self, f: &Fields) -> Ex<()> {
        let (env, _) = self.x87_env();
        let bits = Self::int_bits(f.insn.src);
        let (sr, off) = self.ea();
        let raw = self.read_mem(sr, off, bits / 8)?;
        let (value, flags) = f80::from_signed(raw as i64, u32::from(bits), env);
        if self.state.x87.raise(flags) {
            return Ok(());
        }
        self.x87_push_checked(value)
    }

    /// How many bits an integer memory operand has.
    const fn int_bits(arg: Arg) -> u8 {
        match arg {
            Arg::Mi16 => 16,
            Arg::Mi64 => 64,
            _ => 32,
        }
    }

    /// `FST` and `FSTP`.
    fn x87_store(&mut self, f: &Fields, pop: bool) -> Ex<()> {
        let (env, _) = self.x87_env();
        // A stack underflow does not skip the store: §8.5.1.1's masked
        // response is to write the QNaN indefinite to the destination —
        // memory included — and carry on, which is what lets a program that
        // has lost track of the stack still produce a recognisable value
        // rather than leaving whatever was there.
        if !matches!(f.insn.dst, Arg::Sti) {
            self.x87_store_reachable(match f.insn.dst {
                Arg::Mf32 => 4,
                Arg::Mf64 => 8,
                _ => 10,
            })?;
        }
        let value = match self.x87_st(0) {
            (Some(value), _) => value,
            (None, false) => return Ok(()),
            (None, true) => F80::INDEFINITE,
        };
        match f.insn.dst {
            Arg::Sti => self.state.x87.set(Self::sti(f), value),
            Arg::Mf32 => {
                let (bits, fl) = trapped::to_binary::<B32>(value, env, self.x87_trapped());
                let (back, _) = f80::from_binary::<B32>(bits, env);
                let (sr, off) = self.ea();
                if !self.x87_store_rounded(sr, off, 4, fl, value, back)? {
                    return Ok(());
                }
                self.write_mem(sr, off, 4, bits)?;
            }
            Arg::Mf64 => {
                let (bits, fl) = trapped::to_binary::<B64>(value, env, self.x87_trapped());
                let (back, _) = f80::from_binary::<B64>(bits, env);
                let (sr, off) = self.ea();
                if !self.x87_store_rounded(sr, off, 8, fl, value, back)? {
                    return Ok(());
                }
                self.write_mem(sr, off, 8, bits)?;
            }
            _ => {
                // `m80fp` again: ten bytes out, unchanged.
                let (sr, off) = self.ea();
                self.write_f80(sr, off, value)?;
            }
        }
        if pop {
            self.state.x87.pop();
        }
        Ok(())
    }

    /// Fault now if a store from an **empty** `ST(0)` could not be written.
    ///
    /// A stack underflow is recorded in the status word, and a store that
    /// faults has not happened: the destination is asked before the unit
    /// is touched, where the unit is about to be. With `ST(0)` occupied the
    /// store's own write, or [`Exec::x87_store_rounded`], does the asking.
    fn x87_store_reachable(&mut self, size: u64) -> Ex<()> {
        if self.state.x87.occupied(0) {
            return Ok(());
        }
        let (sr, off) = self.ea();
        self.require_writable(sr, off, size)
    }

    /// What a store that converts does between computing its result and
    /// writing it: fault if the destination cannot be written, record the
    /// conversion's exceptions, and set `C1` if the value was rounded away
    /// from zero. Returns whether the store goes ahead.
    ///
    /// The destination is asked first, so a store that would both fault and
    /// raise a floating-point exception faults with the unit untouched. An
    /// unmasked exception stops the store, except the precision exception
    /// alone, which delivers its result like the arithmetic does (*Intel
    /// SDM* volume 1 §8.5.6). `C1` is "set if result was rounded up; cleared
    /// otherwise" on the `FST` and `FIST` pages, and what a processor means
    /// by up is larger in magnitude: `stored` is the result converted back,
    /// and it is compared with the value it came from.
    fn x87_store_rounded(
        &mut self,
        sr: u8,
        off: u64,
        size: u64,
        fl: Flags,
        value: F80,
        stored: F80,
    ) -> Ex<bool> {
        if fl.is_empty() {
            // Exact: nothing to record, and the store itself will fault if
            // it is going to.
            return Ok(true);
        }
        self.require_writable(sr, off, size)?;
        let unmasked = fl.to_x87_status() as u16 & self.state.x87.unmasked();
        if unmasked & !sw::PE != 0 {
            // Stopped before the result is rounded into place, so it is not
            // inexact yet.
            let mut early = Flags::NONE;
            for flag in [
                Flags::INVALID,
                Flags::DENORMAL,
                Flags::OVERFLOW,
                Flags::UNDERFLOW,
            ] {
                if fl.contains(flag) {
                    early |= flag;
                }
            }
            self.state.x87.raise(early);
            return Ok(false);
        }
        self.state.x87.raise(fl);
        let magnitude = |v: F80| F80::new(v.sign_exp & 0x7fff, v.sig);
        let grew = fl.contains(Flags::INEXACT)
            && f80::compare(magnitude(stored), magnitude(value))
                == Some(::core::cmp::Ordering::Greater);
        self.set_c1(grew);
        Ok(true)
    }

    /// `FIST`, `FISTP`, and with `truncate` `FISTTP`, which rounds toward
    /// zero whatever `RC` says — the conversion C's casts need, without the
    /// `FLDCW` pair around every one (*Intel SDM* volume 2, `FISTTP`).
    fn x87_store_int(&mut self, f: &Fields, pop: bool, truncate: bool) -> Ex<()> {
        let (env, _) = self.x87_env();
        let env = if truncate {
            env.round(Round::TowardZero)
        } else {
            env
        };
        let bits = Self::int_bits(f.insn.dst);
        self.x87_store_reachable(u64::from(bits / 8))?;
        let value = match self.x87_st(0) {
            (Some(value), _) => value,
            (None, false) => return Ok(()),
            // The indefinite converts to the *integer* indefinite, which is
            // the masked response the manual gives for both faults at once.
            (None, true) => F80::INDEFINITE,
        };
        let (int, fl) = f80::to_signed(value, u32::from(bits), env);
        let (back, _) = f80::from_signed(int, u32::from(bits), env);
        let (sr, off) = self.ea();
        if !self.x87_store_rounded(sr, off, u64::from(bits / 8), fl, value, back)? {
            return Ok(());
        }
        self.write_mem(sr, off, bits / 8, int as u64)?;
        if pop {
            self.state.x87.pop();
        }
        Ok(())
    }

    /// `FBLD`: push an 18-digit packed decimal integer, converted exactly.
    fn x87_load_bcd(&mut self) -> Ex<()> {
        let (sr, off) = self.ea();
        let bytes = self.read_f80(sr, off)?.to_bytes();
        self.x87_push_checked(f80::from_packed_bcd(bytes))
    }

    /// `FBSTP`: round `ST(0)` to an integer under `RC`, store it as 18 packed
    /// decimal digits, and pop. Out of range, a NaN or an infinity stores the
    /// packed-decimal indefinite under a masked `IM`.
    fn x87_store_bcd(&mut self) -> Ex<()> {
        let (env, _) = self.x87_env();
        self.x87_store_reachable(10)?;
        let value = match self.x87_st(0) {
            (Some(value), _) => value,
            (None, false) => return Ok(()),
            // The masked underflow response, converted: the indefinite is a
            // NaN, so what reaches memory is the decimal indefinite.
            (None, true) => F80::INDEFINITE,
        };
        let (bytes, fl) = f80::to_packed_bcd(value, env);
        let back = f80::from_packed_bcd(bytes);
        let (sr, off) = self.ea();
        if !self.x87_store_rounded(sr, off, 10, fl, value, back)? {
            return Ok(());
        }
        self.write_f80(sr, off, F80::from_bytes(bytes))?;
        self.state.x87.pop();
        Ok(())
    }

    /// `FSIN`, `FCOS`, `FPTAN` and `FSINCOS`.
    ///
    /// The four share the range check: an operand of magnitude `2^63` or more
    /// sets `C2` and is left exactly as it was, and nothing is pushed — the
    /// instruction expects software to reduce the argument (with `FPREM1`
    /// and a full-precision `pi`) and try again (*Intel SDM* volume 2, each
    /// instruction's page). `C2` is cleared otherwise.
    fn x87_trig(&mut self, op: Op) -> Ex<()> {
        let (env, _) = self.x87_env();
        let pushes = matches!(op, Op::FPTAN | Op::FSINCOS);
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            if may_write {
                self.state.x87.set(0, F80::INDEFINITE);
                if pushes {
                    return self.x87_push_indefinite();
                }
            }
            return Ok(());
        };
        // A finite, supported encoding whose exponent puts it at or above
        // 2^63; NaNs, infinities and unsupported forms go on to the
        // invalid-operand paths instead.
        let field = a.exp_field();
        if field >= 0x3fff + 63 && field != 0x7fff && a.sig & (1 << 63) != 0 {
            // Nothing was rounded, so `C1`'s "rounded up" is clear.
            self.state.x87.status |= sw::C2;
            self.state.x87.status &= !sw::C1;
            return Ok(());
        }
        self.state.x87.status &= !sw::C2;
        if pushes && self.state.x87.occupied(7) {
            if self.state.x87.stack_fault(true) {
                return Ok(());
            }
            self.state.x87.set(0, F80::INDEFINITE);
            self.state.x87.dec_top();
            self.state.x87.set(0, F80::INDEFINITE);
            return Ok(());
        }
        let pc = Precision::Extended;
        let unmasked = self.x87_trapped();
        match op {
            Op::FSIN => {
                let r = elementary::trapped::sin(a, pc, env, unmasked);
                self.x87_finish(0, r, false)
            }
            Op::FCOS => {
                let r = elementary::trapped::cos(a, pc, env, unmasked);
                self.x87_finish(0, r, false)
            }
            Op::FPTAN => {
                let t = elementary::trapped::tan(a, pc, env, unmasked);
                if self.x87_raise_result(t.flags) {
                    return Ok(());
                }
                self.set_c1(t.rounded_up);
                self.state.x87.set(0, t.value);
                self.state.x87.dec_top();
                self.state.x87.set(0, konst::ONE);
                Ok(())
            }
            _ => {
                // Both results are computed before either is written, so an
                // unmasked exception found in the operand leaves it in place.
                let s = elementary::trapped::sin(a, pc, env, unmasked);
                let c = elementary::trapped::cos(a, pc, env, unmasked);
                if self.x87_raise_result(s.flags | c.flags) {
                    return Ok(());
                }
                self.set_c1(c.rounded_up);
                self.state.x87.set(0, s.value);
                self.state.x87.dec_top();
                self.state.x87.set(0, c.value);
                Ok(())
            }
        }
    }

    /// `FPATAN`, `FYL2X` and `FYL2XP1`: `ST(1) <- f(ST(1), ST(0))`, then pop.
    fn x87_dyadic(&mut self, op: Op) -> Ex<()> {
        let (env, _) = self.x87_env();
        let (x, xw) = self.x87_st(0);
        let (y, yw) = self.x87_st(1);
        let (Some(x), Some(y)) = (x, y) else {
            if xw && yw {
                self.state.x87.set(1, F80::INDEFINITE);
                self.state.x87.pop();
            }
            return Ok(());
        };
        let pc = Precision::Extended;
        let unmasked = self.x87_trapped();
        let r = match op {
            Op::FPATAN => elementary::trapped::atan2(y, x, pc, env, unmasked),
            Op::FYL2X => elementary::trapped::y_log2_x(y, x, pc, env, unmasked),
            _ => elementary::trapped::y_log2_1p_x(y, x, pc, env, unmasked),
        };
        self.x87_finish(1, r, true)
    }

    /// Set or clear `C1`.
    fn set_c1(&mut self, on: bool) {
        if on {
            self.state.x87.status |= sw::C1;
        } else {
            self.state.x87.status &= !sw::C1;
        }
    }

    /// Complete an operation whose result goes to a register.
    ///
    /// An unmasked exception of the *result* still delivers one before the
    /// pending fault. For precision it is the rounded result (*Intel SDM*
    /// volume 1 §8.5.6). For overflow and underflow it is the result rounded
    /// with an unbounded exponent and then moved 24576 binades back into
    /// range, with `C1` saying whether the rounding increased the magnitude
    /// and `PE` set only if it was inexact (§8.5.4 and §8.5.5) — which is what
    /// [`trapped`] computed, given the control word's masks. Any pop is
    /// completed.
    fn x87_finish(&mut self, dest: u8, r: RoundedResult, pop: bool) -> Ex<()> {
        if self.x87_raise_result(r.flags) {
            return Ok(());
        }
        self.x87_write_rounded(dest, r, pop)
    }

    /// Record what computing a result raised, and report whether the
    /// instruction stops there with nothing written.
    ///
    /// An unmasked exception that is found in the operands — invalid, zero
    /// divide, denormal — stops the instruction before there is a result, so
    /// nothing a result would have raised is recorded with it: no overflow,
    /// underflow or precision flag beside an unmasked denormal operand, and
    /// no denormal beside an unmasked zero divide, which outranks it (*Intel
    /// SDM* volume 1 §8.5, the precedence list). One that is of the result —
    /// overflow, underflow, precision — is recorded and does not stop it.
    fn x87_raise_result(&mut self, flags: Flags) -> bool {
        /// The exceptions found in the operands.
        const EARLY: u16 = sw::IE | sw::DE | sw::ZE;
        let unmasked = self.state.x87.unmasked();
        let mut flags = flags;
        let mut keep = Flags::NONE;
        for early in [Flags::INVALID, Flags::DIV_BY_ZERO, Flags::DENORMAL] {
            // A zero divide is reported alone: the dividend being a
            // denormal is not mentioned beside it, masked or not.
            if early == Flags::DENORMAL && flags.contains(Flags::DIV_BY_ZERO) {
                flags = Flags(flags.0 & !Flags::DENORMAL.0);
                break;
            }
            if flags.contains(early) {
                keep |= early;
                if early.to_x87_status() as u16 & unmasked != 0 {
                    flags = keep;
                    break;
                }
            }
        }
        self.state.x87.raise(flags) && flags.to_x87_status() as u16 & unmasked & EARLY != 0
    }

    /// C1 belongs to this rounding decision, even if PE was already set.
    /// For negative results it also indicates an increase in magnitude.
    fn x87_write_rounded(&mut self, dest: u8, r: RoundedResult, pop: bool) -> Ex<()> {
        self.set_c1(r.rounded_up);
        self.state.x87.set(dest, r.value);
        if pop {
            self.state.x87.pop();
        }
        Ok(())
    }

    /// `FXCH`: swap `ST(0)` with `ST(i)`, tags and all.
    fn x87_exchange(&mut self, f: &Fields) -> Ex<()> {
        let i = Self::sti(f);
        if !self.state.x87.occupied(0) || !self.state.x87.occupied(i) {
            // §8.5.1.1's masked response: fill whichever registers are empty
            // with the indefinite and exchange them anyway.
            if self.state.x87.stack_fault(false) {
                return Ok(());
            }
            if !self.state.x87.occupied(0) {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            if !self.state.x87.occupied(i) {
                self.state.x87.set(i, F80::INDEFINITE);
            }
        } else {
            self.state.x87.status &= !sw::C1;
        }
        let a = self.state.x87.raw(0);
        let b = self.state.x87.raw(i);
        self.state.x87.set(0, b);
        self.state.x87.set(i, a);
        Ok(())
    }

    /// `FCHS` and `FABS`, which move one bit and nothing else.
    fn x87_sign(&mut self, absolute: bool) -> Ex<()> {
        let (value, may_write) = self.x87_st(0);
        let Some(value) = value else {
            if may_write {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        };
        // One bit moves and nothing is looked at: an unsupported encoding
        // has its sign changed like any other and raises nothing (observed
        // on an AMD Zen 5 part; *Intel SDM* volume 2, `FCHS`, lists no
        // invalid-operation case but the stack underflow).
        let sign_exp = if absolute {
            value.sign_exp & 0x7fff
        } else {
            value.sign_exp ^ 0x8000
        };
        self.state.x87.status &= !sw::C1;
        self.state.x87.set(0, F80::new(sign_exp, value.sig));
        Ok(())
    }

    /// The two-operand arithmetic, in all four of its operand shapes.
    fn x87_arith(&mut self, f: &Fields, op: Op, pop: bool) -> Ex<()> {
        let (env, pc) = self.x87_env();
        // `dst` names where the result goes and `src` where the other operand
        // comes from; `DC` and `DE` swap the two round, which is the whole
        // difference between `FSUB` and its reversed form at those opcodes.
        let dst_index = match f.insn.dst {
            Arg::Sti => Self::sti(f),
            _ => 0,
        };
        // The memory operand is fetched first, because a fault there comes
        // before anything the unit does, and looked at last: an empty
        // destination is a stack underflow and nothing else, whatever the
        // operand holds — no denormal-operand exception rides along with it.
        let raw = match f.insn.src {
            Arg::Mf32 => {
                let (sr, off) = self.ea();
                Some((self.read_mem(sr, off, 4)?, false))
            }
            Arg::Mf64 => {
                let (sr, off) = self.ea();
                Some((self.read_mem(sr, off, 8)?, true))
            }
            _ => None,
        };
        let (a, may_write) = self.x87_st(dst_index);
        let mut memory_denormal = false;
        let b = match raw {
            None if f.insn.src == Arg::St0 => self.x87_st(0),
            None => self.x87_st(Self::sti(f)),
            Some(_) if a.is_none() => (Some(F80::ZERO), true),
            Some((bits, wide)) => {
                let (v, fl) = if wide {
                    f80::from_binary::<B64>(bits, env)
                } else {
                    f80::from_binary::<B32>(bits, env)
                };
                // A signaling NaN is invalid here and now. A denormal is
                // reported with the operation's own exceptions, below,
                // because an invalid operation or a NaN in the other operand
                // takes its place.
                if fl.contains(Flags::INVALID) && self.state.x87.raise(Flags::INVALID) {
                    return Ok(());
                }
                memory_denormal = fl.contains(Flags::DENORMAL);
                // Widening made a signaling NaN quiet, and which NaN an
                // operation returns is decided on the operands as they
                // were: a quiet NaN beside a signaling one, and between two
                // signaling ones the larger significand *before* either is
                // made quiet (*Intel SDM* volume 1 table 4-7). So the
                // arithmetic is given it signaling again.
                let v = if fl.contains(Flags::INVALID) {
                    F80::new(v.sign_exp, v.sig & !(1 << 62))
                } else {
                    v
                };
                (Some(v), true)
            }
        };
        let (Some(a), Some(b)) = (a, b.0) else {
            // A stack underflow: the masked response writes the indefinite.
            if may_write && b.1 {
                self.state.x87.set(dst_index, F80::INDEFINITE);
                if pop {
                    self.state.x87.pop();
                }
            }
            return Ok(());
        };
        let mut r = Self::x87_binary(op, a, b, pc, env, self.x87_trapped());
        if memory_denormal
            && !r.flags.contains(Flags::INVALID)
            && !r.flags.contains(Flags::DIV_BY_ZERO)
            && !Self::x87_not_a_number(a)
        {
            r.flags |= Flags::DENORMAL;
        }
        self.x87_finish(dst_index, r, pop)
    }

    /// Whether `v` is a NaN or an encoding the unit does not support: the
    /// operands that make an operation's answer a NaN whatever the other is,
    /// and that keep a denormal beside them from being reported.
    fn x87_not_a_number(v: F80) -> bool {
        matches!(
            f80::classify(v),
            f80::X87Class::Unsupported
                | f80::X87Class::Ieee(Category::SignalingNan | Category::QuietNan)
        )
    }

    /// Integer operands have already been widened exactly. Every form
    /// takes the same precision and reports the same rounding decision.
    ///
    /// `unmasked` is [`Exec::x87_trapped`]: with overflow or underflow in it,
    /// a result out of range comes back with its exponent adjusted.
    fn x87_binary(
        op: Op,
        a: F80,
        b: F80,
        pc: Precision,
        env: Env,
        unmasked: Flags,
    ) -> RoundedResult {
        let spec = pc.spec();
        match op {
            Op::FADD | Op::FIADD => trapped::add_to(a, b, spec, env, unmasked),
            Op::FSUB | Op::FISUB => trapped::sub_to(a, b, spec, env, unmasked),
            Op::FSUBR | Op::FISUBR => trapped::sub_to(b, a, spec, env, unmasked),
            Op::FMUL | Op::FIMUL => trapped::mul_to(a, b, spec, env, unmasked),
            Op::FDIV | Op::FIDIV => trapped::div_to(a, b, spec, env, unmasked),
            _ => trapped::div_to(b, a, spec, env, unmasked),
        }
    }

    /// The integer-source arithmetic: `FIADD` and its five siblings.
    fn x87_arith_int(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let (env, pc) = self.x87_env();
        let bits = Self::int_bits(f.insn.src);
        let (sr, off) = self.ea();
        let raw = self.read_mem(sr, off, bits / 8)?;
        let (b, fl) = f80::from_signed(raw as i64, u32::from(bits), env);
        if self.state.x87.raise(fl) {
            return Ok(());
        }
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            if may_write {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        };
        let r = Self::x87_binary(op, a, b, pc, env, self.x87_trapped());
        self.x87_finish(0, r, false)
    }

    /// A one-operand operation on `ST(0)`.
    fn x87_unary(&mut self, op: fn(F80, Precision, Env) -> RoundedResult) -> Ex<()> {
        let (env, pc) = self.x87_env();
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            if may_write {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        };
        self.x87_finish(0, op(a, pc, env), false)
    }

    /// `FSCALE`: `ST(0) * 2^trunc(ST(1))`.
    fn x87_scale(&mut self) -> Ex<()> {
        let env = self.state.x87.env();
        let (a, aw) = self.x87_st(0);
        let (b, bw) = self.x87_st(1);
        let (Some(a), Some(b)) = (a, b) else {
            if aw && bw {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        };
        // An infinite exponent gives an exact multiplier of +∞ or +0.
        // The product handles 0 × ∞ and propagates NaNs per the FSCALE
        // results table (Intel SDM vol. 2). A huge *finite* exponent
        // instead goes through scaling, so overflow can raise PE and C1.
        let multiplier = match f80::classify(b) {
            f80::X87Class::Unsupported
            | f80::X87Class::Ieee(
                Category::SignalingNan | Category::QuietNan | Category::PositiveInfinity,
            ) => Some(b),
            f80::X87Class::Ieee(Category::NegativeInfinity) => Some(F80::ZERO),
            _ => None,
        };
        if let Some(m) = multiplier {
            return self.x87_finish(0, rounded::mul_to(a, m, F80::SPEC, env), false);
        }
        // The scale factor is *truncated*, whatever `RC` says: `FSCALE`'s
        // definition names the integer part rather than the rounded value.
        let trunc = env.round(Round::TowardZero);
        let (by, fl) = f80::to_signed(b, 64, trunc);
        // An out-of-range finite factor saturates far outside the
        // exponent range, so `scale` delivers the right infinity or zero
        // rather than a wrapped exponent. `to_signed`'s out-of-range answer is
        // the integer indefinite, whose sign says nothing about the operand's,
        // so the sign is read off the encoding instead.
        let by = if fl.contains(Flags::INVALID) {
            if b.sign() {
                i64::from(i32::MIN)
            } else {
                i64::from(i32::MAX)
            }
        } else {
            by
        };
        let mut r = trapped::scale(a, by, env, self.x87_trapped());
        // Truncation loses the operand exception for a denormal (including
        // a pseudo-denormal). As with other arithmetic, NaNs suppress DE.
        if b.exp_field() == 0
            && b.sig != 0
            && !matches!(
                f80::classify(r.value),
                f80::X87Class::Ieee(Category::QuietNan)
            )
        {
            r.flags |= Flags::DENORMAL;
        }
        self.x87_finish(0, r, false)
    }

    /// `FXTRACT`: the exponent replaces `ST(0)`, and the significand is pushed
    /// on top of it.
    fn x87_extract(&mut self) -> Ex<()> {
        let (env, _) = self.x87_env();
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            if may_write {
                self.state.x87.set(0, F80::INDEFINITE);
                return self.x87_push_indefinite();
            }
            return Ok(());
        };
        // The push is checked before anything is written: with no room for
        // the significand an unmasked fault leaves `ST(0)` as it was, and
        // the masked response is the indefinite in **both** registers
        // (rsemu/rsemu#335; observed on an AMD Zen 5 part).
        if self.state.x87.occupied(7) {
            if self.state.x87.stack_fault(true) {
                return Ok(());
            }
            self.state.x87.set(0, F80::INDEFINITE);
            self.state.x87.dec_top();
            self.state.x87.set(0, F80::INDEFINITE);
            return Ok(());
        }
        let (exp, sig, fl) = f80::extract(a, env);
        if self.state.x87.raise(fl) {
            return Ok(());
        }
        self.state.x87.set(0, exp);
        self.x87_push_checked(sig)
    }

    /// `FPREM` and `FPREM1`.
    fn x87_remainder(&mut self, ieee: bool) -> Ex<()> {
        let (env, _) = self.x87_env();
        // `C2` is cleared before anything else, so an instruction that an
        // exception or an empty register stops still says "not
        // incomplete"; and the quotient bits are written only where there
        // is a quotient. A NaN in either operand, or an invalid operation —
        // an infinite dividend, a zero divisor — leaves `C0` and `C3` as
        // they were. Observed on an AMD Zen 5 part.
        self.state.x87.status &= !sw::C2;
        let (a, aw) = self.x87_st(0);
        let (b, bw) = self.x87_st(1);
        let (Some(a), Some(b)) = (a, b) else {
            if aw && bw {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        };
        let mut r = f80::remainder(a, b, ieee, env);
        if self.state.x87.raise(r.flags) {
            return Ok(());
        }
        if r.flags.contains(Flags::INVALID)
            || Self::x87_not_a_number(a)
            || Self::x87_not_a_number(b)
        {
            self.state.x87.set(0, r.value);
            return Ok(());
        }
        // A remainder is exact, so it is never a masked underflow; but a
        // denormal one is tiny, which is all an unmasked underflow asks.
        // It is delivered with its exponent adjusted like any other, the
        // condition codes with it (observed on an AMD Zen 5 part: `FPREM` of
        // `0000:23172DEC1D71EE2C` by a larger divisor leaves
        // `5FFF:8C5CB7B075C7B8B0` and sets `UE`).
        let tiny = trapped::exact(r.value, env, self.x87_trapped());
        self.state.x87.raise(tiny.flags);
        r.value = tiny.value;
        // The quotient's low three bits land in three condition codes that are
        // not adjacent and are not in order: `Q0` in `C1`, `Q1` in `C3` and
        // `Q2` in `C0` (*Intel SDM* volume 2, `FPREM`). `C2` says the
        // reduction is only partial, and then the other three mean nothing.
        let q = r.quotient;
        self.state.x87.set_condition(
            !r.incomplete && q & 4 != 0,
            !r.incomplete && q & 1 != 0,
            r.incomplete,
            !r.incomplete && q & 2 != 0,
        );
        self.state.x87.set(0, r.value);
        Ok(())
    }

    /// The condition-code compares: `FCOM`, `FUCOM` and their popping forms.
    ///
    /// `signalling` distinguishes `FCOM`, which raises invalid for **any**
    /// NaN, from `FUCOM`, which raises it only for a signaling one — the
    /// distinction IEEE 754-2019 §5.11 draws between the two comparison
    /// families, and the reason a language that wants `x != x` to work uses
    /// the unordered form.
    fn x87_compare(&mut self, f: &Fields, signalling: bool, pops: u8) -> Ex<()> {
        let (env, _) = self.x87_env();
        // Three operand shapes share these opcodes, and the row says which:
        // a memory source (`FCOM m32fp`), a named register (`FCOM ST(i)`,
        // whose row carries it in the *destination* slot because Intel writes
        // it as the only operand), and no operand at all — `FCOMPP` and
        // `FUCOMPP`, which always compare against `ST(1)`.
        //
        // A memory operand is fetched first and looked at last, as in
        // `x87_arith`: an empty `ST(0)` is a stack underflow whatever the
        // operand holds.
        let raw = match f.insn.src {
            Arg::Mf32 => {
                let (sr, off) = self.ea();
                Some((self.read_mem(sr, off, 4)?, false))
            }
            Arg::Mf64 => {
                let (sr, off) = self.ea();
                Some((self.read_mem(sr, off, 8)?, true))
            }
            _ => None,
        };
        let (a, aw) = self.x87_st(0);
        let mut memory = Flags::NONE;
        let (b, bw) = match raw {
            None => {
                let which = if f.insn.dst == Arg::Sti {
                    Self::sti(f)
                } else {
                    1
                };
                self.x87_st(which)
            }
            Some(_) if a.is_none() => (Some(F80::ZERO), true),
            Some((bits, wide)) => {
                let (v, fl) = if wide {
                    f80::from_binary::<B64>(bits, env)
                } else {
                    f80::from_binary::<B32>(bits, env)
                };
                // The conversion's exceptions are the comparison's: an
                // invalid one outranks a denormal operand, and
                // `x87_compare_values` is where that is decided.
                memory = fl;
                (Some(v), true)
            }
        };
        let (Some(a), Some(b)) = (a, b) else {
            self.x87_compare_underflow(aw && bw, pops, false);
            return Ok(());
        };
        if !memory.is_empty() {
            return self.x87_compare_converted(a, b, memory, signalling, pops);
        }
        self.x87_compare_values(a, b, signalling, pops, false)
    }

    /// A comparison against a memory operand whose conversion raised
    /// `memory`: invalid for a signaling NaN, which the conversion has
    /// already quieted, or denormal, which it has already normalised.
    fn x87_compare_converted(
        &mut self,
        a: F80,
        b: F80,
        memory: Flags,
        signalling: bool,
        pops: u8,
    ) -> Ex<()> {
        if memory.contains(Flags::INVALID) {
            if !self.state.x87.raise(Flags::INVALID) {
                self.x87_pop_n(pops);
            }
            self.state.x87.set_condition(true, false, true, true);
            return Ok(());
        }
        self.x87_compare_operands(a, b, signalling, pops, false, true)
    }

    /// `FICOM`/`FICOMP`: the same, against an integer in memory.
    fn x87_compare_int(&mut self, f: &Fields, pop: bool) -> Ex<()> {
        let (env, _) = self.x87_env();
        let bits = Self::int_bits(f.insn.src);
        let (sr, off) = self.ea();
        let raw = self.read_mem(sr, off, bits / 8)?;
        let (b, fl) = f80::from_signed(raw as i64, u32::from(bits), env);
        if self.state.x87.raise(fl) {
            return Ok(());
        }
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            self.x87_compare_underflow(may_write, u8::from(pop), false);
            return Ok(());
        };
        self.x87_compare_values(a, b, true, u8::from(pop), false)
    }

    /// `FTST`: compare `ST(0)` with `+0.0`.
    fn x87_test(&mut self) -> Ex<()> {
        let (a, may_write) = self.x87_st(0);
        let Some(a) = a else {
            self.x87_compare_underflow(may_write, 0, false);
            return Ok(());
        };
        self.x87_compare_values(a, F80::ZERO, true, 0, false)
    }

    /// `FCOMI` and friends: the compare that writes `EFLAGS` instead.
    fn x87_compare_flags(&mut self, f: &Fields, signalling: bool, pop: bool) -> Ex<()> {
        let (a, aw) = self.x87_st(0);
        let (b, bw) = self.x87_st(Self::sti(f));
        let (Some(a), Some(b)) = (a, b) else {
            self.x87_compare_underflow(aw && bw, u8::from(pop), true);
            return Ok(());
        };
        self.x87_compare_values(a, b, signalling, u8::from(pop), true)
    }

    /// A comparison that found a register empty.
    ///
    /// The answer is "unordered" and it is given whether or not the invalid
    /// operation is masked — the condition codes, or `ZF`, `PF` and `CF`,
    /// all set — where the pops are the masked response alone. Observed on
    /// an AMD Zen 5 part; the manual gives the unordered result for the
    /// masked case and is silent on the other.
    fn x87_compare_underflow(&mut self, masked: bool, pops: u8, to_flags: bool) {
        if to_flags {
            self.set_unordered_flags();
        } else {
            self.state.x87.set_condition(true, false, true, true);
        }
        if masked {
            self.x87_pop_n(pops);
        }
    }

    /// The shared body of every x87 comparison.
    fn x87_compare_values(
        &mut self,
        a: F80,
        b: F80,
        signalling: bool,
        pops: u8,
        to_flags: bool,
    ) -> Ex<()> {
        self.x87_compare_operands(a, b, signalling, pops, to_flags, false)
    }

    /// [`Exec::x87_compare_values`], told whether a memory operand was a
    /// denormal before its conversion normalised it.
    fn x87_compare_operands(
        &mut self,
        a: F80,
        b: F80,
        signalling: bool,
        mut pops: u8,
        to_flags: bool,
        converted_denormal: bool,
    ) -> Ex<()> {
        use ::core::cmp::Ordering;
        let kind = |v: F80| match f80::classify(v) {
            f80::X87Class::Ieee(Category::SignalingNan) => Some(true),
            f80::X87Class::Ieee(Category::QuietNan) => Some(false),
            // An unsupported encoding is not a value; every comparison against
            // one is invalid and unordered.
            f80::X87Class::Unsupported => Some(true),
            _ => None,
        };
        let (ka, kb) = (kind(a), kind(b));
        let any_nan = ka.is_some() || kb.is_some();
        let signalling_nan = ka == Some(true) || kb == Some(true);
        if (signalling_nan || (signalling && any_nan)) && self.state.x87.raise(Flags::INVALID) {
            // Unordered all the same, as for an empty register; nothing is
            // popped.
            self.x87_compare_underflow(false, 0, to_flags);
            return Ok(());
        }
        // A denormal operand is reported by a comparison as by arithmetic
        // (*Intel SDM* volume 2, `FCOM`: "#D One or both operands are
        // denormal values"), where no NaN has made the comparison invalid.
        // Unmasked, it leaves the answer behind it all the same — the
        // comparison has no result to withhold — and only the pops are not
        // made (observed on an AMD Zen 5 part).
        let denormal = |v: F80| v.exp_field() == 0 && v.sig != 0;
        if !any_nan
            && (converted_denormal || denormal(a) || denormal(b))
            && self.state.x87.raise(Flags::DENORMAL)
        {
            pops = 0;
        }
        let order = if any_nan { None } else { f80::compare(a, b) };
        if to_flags {
            match order {
                Some(Ordering::Equal) => self.set_compare_flags(true, false, false),
                Some(Ordering::Greater) => self.set_compare_flags(false, false, false),
                Some(Ordering::Less) => self.set_compare_flags(false, false, true),
                None => self.set_unordered_flags(),
            }
        } else {
            // C3 is "equal", C0 is "less than", and both are set together with
            // C2 for unordered (*Intel SDM* volume 1 §8.3.4, table 8-3).
            match order {
                Some(Ordering::Equal) => self.state.x87.set_condition(false, false, false, true),
                Some(Ordering::Greater) => self.state.x87.set_condition(false, false, false, false),
                Some(Ordering::Less) => self.state.x87.set_condition(true, false, false, false),
                None => self.state.x87.set_condition(true, false, true, true),
            }
        }
        self.x87_pop_n(pops);
        Ok(())
    }

    /// `ZF`, `PF` and `CF` as `FCOMI` sets them; `OF`, `SF` and `AF` cleared.
    fn set_compare_flags(&mut self, zf: bool, pf: bool, cf: bool) {
        let mut value = self.state.regs.eflags & !(flags::ZF | flags::PF | flags::CF);
        value &= !(flags::OF | flags::SF | flags::AF);
        if zf {
            value |= flags::ZF;
        }
        if pf {
            value |= flags::PF;
        }
        if cf {
            value |= flags::CF;
        }
        self.set_flags(value);
    }

    /// The unordered answer: all three set.
    fn set_unordered_flags(&mut self) {
        self.set_compare_flags(true, true, true);
    }

    /// Pop zero, one or two registers.
    fn x87_pop_n(&mut self, n: u8) {
        for _ in 0..n {
            self.state.x87.pop();
        }
    }

    /// `FXAM`: classify `ST(0)` into the condition codes.
    ///
    /// The one instruction that can look at an empty register without
    /// faulting — telling empty from zero is what it is for (*Intel SDM*
    /// volume 2, `FXAM`, table 8-4's encoding).
    fn x87_examine(&mut self) {
        let sign = self.state.x87.raw(0).sign();
        let (c3, c2, c0) = if !self.state.x87.occupied(0) {
            (true, false, true)
        } else {
            match f80::classify(self.state.x87.raw(0)) {
                f80::X87Class::Unsupported => (false, false, false),
                f80::X87Class::Ieee(c) => match c {
                    Category::SignalingNan | Category::QuietNan => (false, false, true),
                    Category::PositiveInfinity | Category::NegativeInfinity => (false, true, true),
                    Category::PositiveZero | Category::NegativeZero => (true, false, false),
                    Category::PositiveSubnormal | Category::NegativeSubnormal => {
                        (true, true, false)
                    }
                    Category::PositiveNormal | Category::NegativeNormal => (false, true, false),
                },
            }
        };
        // `C1` is the sign bit here rather than a rounding indicator, and it
        // is read off the encoding even for an empty register.
        self.state.x87.set_condition(c0, sign, c2, c3);
    }

    /// `FCMOVcc`: the conditional moves, which read the *integer* flags.
    fn x87_cmov(&mut self, f: &Fields, op: Op) -> Ex<()> {
        if !self.cfg.features.cmov {
            return Err(Fault::bare(VEC_UD));
        }
        let take = match op {
            Op::FCMOVB => self.flag(flags::CF),
            Op::FCMOVE => self.flag(flags::ZF),
            Op::FCMOVBE => self.flag(flags::CF) || self.flag(flags::ZF),
            Op::FCMOVU => self.flag(flags::PF),
            Op::FCMOVNB => !self.flag(flags::CF),
            Op::FCMOVNE => !self.flag(flags::ZF),
            Op::FCMOVNBE => !self.flag(flags::CF) && !self.flag(flags::ZF),
            _ => !self.flag(flags::PF),
        };
        // Both registers are checked whether or not the move is made: an
        // empty source or an empty `ST(0)` is a stack underflow, and the
        // masked response puts the indefinite in `ST(0)` (rsemu/rsemu#335:
        // `DA C7` with `ST(7)` empty; observed on an AMD Zen 5 part with
        // the condition true and false).
        let i = Self::sti(f);
        if !self.state.x87.occupied(0) || !self.state.x87.occupied(i) {
            if !self.state.x87.stack_fault(false) {
                self.state.x87.set(0, F80::INDEFINITE);
            }
            return Ok(());
        }
        if take {
            let value = self.state.x87.raw(i);
            self.state.x87.set(0, value);
        }
        Ok(())
    }

    // -- The environment and the save areas -----------------------------

    /// How wide the `FNSTENV` fields are: two bytes or four.
    fn env_wide(f: &Fields) -> bool {
        f.opsize != 2
    }

    /// `FNSTENV`: write the control, status and tag words and the pointers,
    /// then mask every exception.
    fn x87_store_env(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        let wide = Self::env_wide(f);
        self.write_env(sr, off, wide)?;
        // The documented side effect, and the reason `FNSTENV` is what an
        // exception handler runs first: it takes the unit out of the state
        // that would immediately fault again (*Intel SDM* volume 2,
        // `FSTENV`).
        self.state.x87.control |= cw::MASKS;
        self.x87_resummarise();
        Ok(())
    }

    /// The seven fields of the environment, at either width: one operand of
    /// fourteen or twenty-eight bytes.
    fn write_env(&mut self, sr: u8, off: u64, wide: bool) -> Ex<()> {
        self.require_store(sr, off, if wide { 28 } else { 14 })?;
        self.grouped(|this| this.write_env_fields(sr, off, wide))
    }

    /// [`Exec::write_env`], a field at a time.
    fn write_env_fields(&mut self, sr: u8, off: u64, wide: bool) -> Ex<()> {
        let x = self.state.x87;
        let step = if wide { 4 } else { 2 };
        let at = |n: u64| off.wrapping_add(n * step);
        // The 32-bit image keeps each 16-bit word in a doubleword, and the
        // half the manual's figure marks reserved is written as ones for
        // the control, status and tag words and the operand selector
        // (rsemu/rsemu#335: `D9 36` begins `7f 03 ff ff`). Observed on an
        // AMD Zen 5 part, and what a 387 writes too; the selector-and-opcode
        // doubleword has its top five bits clear.
        let fill = if wide { 0xffff_0000u64 } else { 0 };
        self.write_mem(sr, at(0), step as u8, u64::from(x.control) | fill)?;
        self.write_mem(sr, at(1), step as u8, u64::from(x.status) | fill)?;
        self.write_mem(sr, at(2), step as u8, u64::from(x.tag) | fill)?;
        if wide {
            self.write_mem(sr, at(3), 4, x.last_ip & 0xffff_ffff)?;
            // The selector and the eleven opcode bits share a doubleword.
            let sel = u64::from(x.last_cs) | (u64::from(x.last_op & 0x7ff) << 16);
            self.write_mem(sr, at(4), 4, sel)?;
            self.write_mem(sr, at(5), 4, x.last_dp & 0xffff_ffff)?;
            self.write_mem(sr, at(6), 4, u64::from(x.last_ds) | fill)?;
        } else {
            self.write_mem(sr, at(3), 2, x.last_ip & 0xffff)?;
            self.write_mem(sr, at(4), 2, u64::from(x.last_cs))?;
            self.write_mem(sr, at(5), 2, x.last_dp & 0xffff)?;
            self.write_mem(sr, at(6), 2, u64::from(x.last_ds))?;
        }
        Ok(())
    }

    /// `FLDENV`.
    fn x87_load_env(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        let wide = Self::env_wide(f);
        self.read_env(sr, off, wide)?;
        self.x87_retag();
        self.x87_resummarise();
        Ok(())
    }

    /// After `FLDENV` or `FRSTOR` on a part that keeps one bit of tag a
    /// register: every register the image did not mark empty is tagged by
    /// what it holds.
    ///
    /// A part with `FXSAVE` keeps the abridged tag word and derives the
    /// two-bit tags whenever it stores them (*Intel SDM* volume 1 §10.5.1.1
    /// and table 10-2), so a "valid" tag loaded over a NaN comes back out of
    /// `FNSTENV` as "special". An earlier part holds the two bits it was
    /// given, and is left to.
    fn x87_retag(&mut self) {
        if !self.cfg.features.fxsr {
            return;
        }
        let x = &mut self.state.x87;
        for p in 0..8u8 {
            if !matches!(x.tag_at(p), Tag::Empty) {
                let tag = Tag::of(x.regs[usize::from(p)]);
                x.set_tag_at(p, tag);
            }
        }
    }

    /// The reading half of [`Exec::write_env`].
    fn read_env(&mut self, sr: u8, off: u64, wide: bool) -> Ex<()> {
        self.grouped(|this| this.read_env_fields(sr, off, wide))
    }

    /// [`Exec::read_env`], a field at a time.
    fn read_env_fields(&mut self, sr: u8, off: u64, wide: bool) -> Ex<()> {
        let step = if wide { 4u64 } else { 2 };
        let at = |n: u64| off.wrapping_add(n * step);
        let control = self.read_mem(sr, at(0), step as u8)? as u16;
        let status = self.read_mem(sr, at(1), step as u8)? as u16;
        let tag = self.read_mem(sr, at(2), step as u8)? as u16;
        let (ip, cs, op, dp, ds) = if wide {
            let ip = self.read_mem(sr, at(3), 4)?;
            let sel = self.read_mem(sr, at(4), 4)?;
            let dp = self.read_mem(sr, at(5), 4)?;
            let ds = self.read_mem(sr, at(6), 4)?;
            (ip, sel as u16, ((sel >> 16) & 0x7ff) as u16, dp, ds as u16)
        } else {
            let ip = self.read_mem(sr, at(3), 2)?;
            let cs = self.read_mem(sr, at(4), 2)?;
            let dp = self.read_mem(sr, at(5), 2)?;
            let ds = self.read_mem(sr, at(6), 2)?;
            (ip, cs as u16, 0, dp, ds as u16)
        };
        let x = &mut self.state.x87;
        x.control = cw::loaded(control);
        x.status = status;
        x.tag = tag;
        x.last_ip = ip;
        x.last_cs = cs;
        x.last_op = op;
        x.last_dp = dp;
        x.last_ds = ds;
        Ok(())
    }

    /// `FNSAVE`: the environment followed by the eight registers, then a
    /// re-initialisation.
    fn x87_save(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        let wide = Self::env_wide(f);
        // One image of 94 or 108 bytes, refused whole if it cannot all be
        // written, which an access observer is shown in consecutive pieces
        // (`Exec::grouped`).
        self.require_store(sr, off, if wide { 108 } else { 94 })?;
        self.grouped(|this| {
            this.write_env(sr, off, wide)?;
            let base = off.wrapping_add(if wide { 28 } else { 14 });
            // Stack order, not physical order: the image begins with `ST(0)`,
            // which is what the manual's diagram shows and what makes the
            // image meaningful without also knowing `TOP`.
            for i in 0..8u8 {
                let value = this.state.x87.raw(i);
                this.write_f80(sr, base.wrapping_add(u64::from(i) * 10), value)?;
            }
            Ok(())
        })?;
        self.state.x87.init();
        Ok(())
    }

    /// `FRSTOR`.
    fn x87_restore(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        let wide = Self::env_wide(f);
        self.grouped(|this| {
            this.read_env(sr, off, wide)?;
            let base = off.wrapping_add(if wide { 28 } else { 14 });
            for i in 0..8u8 {
                let value = this.read_f80(sr, base.wrapping_add(u64::from(i) * 10))?;
                // The register file is written directly rather than through
                // `set`, because the tag word came out of the image and must
                // not be recomputed: `FRSTOR` can legitimately restore a tag
                // that disagrees with the bits beside it, and software has
                // used that.
                let p = this.state.x87.phys(i);
                this.state.x87.regs[p as usize] = value;
            }
            Ok(())
        })?;
        self.x87_retag();
        self.x87_resummarise();
        Ok(())
    }

    // -----------------------------------------------------------------
    // SSE
    // -----------------------------------------------------------------

    /// Execute one SSE, `FXSAVE`-family or fence instruction.
    pub(super) fn sse_instruction(&mut self, f: &Fields) -> Ex<()> {
        let op = f.insn.op;
        // SSE3 and later answer to one `CPUID` bit each on top of SSE's own
        // gates, and a part without the bit has no such instruction: `#UD`,
        // like the other three `#UD` gates, so the order among them is
        // invisible.
        if !self.has_extension(f.insn) {
            return Err(Fault::bare(VEC_UD));
        }
        self.sse_gate(op)?;
        self.sse_dispatch(f)
    }

    /// Execute one SSE-family instruction whose gates have been passed —
    /// the legacy encoding's, or for a VEX encoding `avx`'s.
    pub(super) fn sse_dispatch(&mut self, f: &Fields) -> Ex<()> {
        let op = f.insn.op;
        match op {
            // One host fence per guest barrier. `MFENCE` is the one that
            // matters on an x86-64 *host*: store-then-load is the single
            // reordering x86-TSO permits, the emulator's own accesses are
            // relaxed host atomics and so get it, and the guest executed
            // `MFENCE` precisely to forbid it (*Intel SDM* volume 3 §9.2.3,
            // §9.3). `LFENCE` and `SFENCE` are here too even though a TSO host
            // already orders load-load and store-store for us, because which
            // host this is is not something `cpu/` is entitled to assume: on
            // an AArch64 host both of those reorderings are real, and a rule
            // of "a barrier emits a fence" is one a reader can check, where
            // "these two are redundant on the host I had" is the reasoning
            // that left every barrier a no-op in the first place.
            //
            // The frequencies say the same thing from the other side. Booting
            // Linux 6.6 here, the guest executes `MFENCE` **once** and
            // `LFENCE` tens of thousands of times: `smp_mb()` on x86-64 is
            // `lock addl $0,-4(%rsp)`, so the full barrier an x86 guest really
            // leans on is the `LOCK` prefix and not anything in this arm. An
            // arm that covered only `MFENCE` would have covered almost nothing
            // a real guest does.
            Op::LFENCE | Op::MFENCE | Op::SFENCE => {
                sync::fence(sync::Ordering::SeqCst);
                Ok(())
            }
            Op::FXSAVE => self.fxsave(f),
            Op::FXRSTOR => self.fxrstor(f),
            Op::LDMXCSR => {
                let value = self.read_arg(f, Arg::Ed, 4)? as u32;
                if value & !mxcsr::WRITABLE != 0 {
                    // A reserved bit is how a guest probes for a feature this
                    // core does not have; accepting one would answer yes.
                    return Err(Fault::gp(0));
                }
                self.state.sse.mxcsr = value;
                Ok(())
            }
            Op::STMXCSR => {
                let value = u64::from(self.state.sse.mxcsr);
                self.write_arg(f, Arg::Ed, 4, value)
            }
            _ if f.insn.extension().is_some() => self.simd_extension(f),
            _ => self.sse_data(f),
        }
    }

    /// The first source of a two-source SSE instruction: the destination's
    /// own value in the legacy encoding, `VEX.vvvv` where a VEX form names
    /// one ([`Fields::vvvv_is_source`]).
    ///
    /// Read wherever an instruction keeps part of its first operand — a
    /// scalar conversion keeps the lanes above the one it writes, an insert
    /// the lanes it does not replace — which is the whole of what the third
    /// operand changes about those instructions (*Intel SDM* volume 2, the
    /// `VEX.128` lines of each instruction's "Operation").
    pub(super) fn xmm_src1(&self, f: &Fields) -> [u64; 2] {
        let index = if f.vvvv_is_source() {
            f.vvvv()
        } else {
            f.reg_num()
        };
        self.state.sse.get(index)
    }

    /// Read the r/m operand of an SSE instruction as a 128-bit pair.
    ///
    /// A narrower memory operand is zero-extended, which is right for every
    /// instruction that reads one: the lanes above the operand are either
    /// unused or explicitly zeroed.
    ///
    /// # Alignment
    ///
    /// A **sixteen-byte** memory operand of a legacy (non-VEX) encoding must
    /// be sixteen-byte aligned, and `#GP(0)` is raised when it is not —
    /// before the access, and so before anything the access could raise
    /// ([`Exec::require_aligned`]). This is the rule of the exception classes
    /// the instructions here fall in (*Intel SDM* volume 2 §2.4, "AVX and
    /// SSE Instruction Exception Specification": types 1, 2 and 4 list
    /// "Legacy SSE: Memory operand is not 16-byte aligned"; *AMD APM* volume
    /// 4 says the same on each instruction's page), and it is why the test
    /// is on the operand's width and not on a list of mnemonics: a narrower
    /// operand — a scalar's `m32`/`m64`, `MOVLPS`, the `m64` of `CVTPS2PD`,
    /// `MOVDDUP` or a widening move — is type 3 or 5, which have no such
    /// line. [`unaligned_m128`] names the instructions that take sixteen
    /// bytes and are excused. A VEX encoding is never checked here: the
    /// aligned VEX moves check for themselves (`avx`).
    ///
    /// AMD's misaligned-SSE mode (`MXCSR.MM`, *AMD APM* volume 1 §4.3.2)
    /// would lift the requirement; this core has no such `MXCSR` bit —
    /// `LDMXCSR` refuses it as reserved — so the rule is unconditional.
    pub(super) fn sse_read_rm(&mut self, f: &Fields, arg: Arg) -> Ex<[u64; 2]> {
        let register = f.modrm.is_some_and(super::isa::ModRm::is_register);
        if register || matches!(arg, Arg::Ux) {
            return Ok(self.state.sse.get(f.rm_num()));
        }
        let (sr, off) = self.ea();
        match arg {
            // `Wx4` and `Wx8` are four and two bytes at 128 bits, like `Wh`.
            Arg::Ww | Arg::Wx8 => Ok([self.read_mem(sr, off, 2)?, 0]),
            Arg::Wd | Arg::Wx4 => Ok([self.read_mem(sr, off, 4)?, 0]),
            // `Wh` and `Wqx` are a quadword at the only length a legacy
            // encoding has.
            Arg::Wq | Arg::Mq | Arg::Wh | Arg::Wqx => Ok([self.read_mem(sr, off, 8)?, 0]),
            _ => {
                if !f.is_vex() && !unaligned_m128(f.insn.op) {
                    self.require_aligned(off)?;
                }
                self.read_xmm_mem(sr, off)
            }
        }
    }

    /// Write the r/m operand of an SSE instruction.
    ///
    /// A sixteen-byte store is held to the alignment rule
    /// [`Exec::sse_read_rm`] gives for a load.
    fn sse_write_rm(&mut self, f: &Fields, arg: Arg, value: [u64; 2]) -> Ex<()> {
        let register = f.modrm.is_some_and(super::isa::ModRm::is_register);
        if register {
            let index = f.rm_num();
            match arg {
                // A register-to-register scalar move touches only the lanes
                // it names; a memory store writes exactly those bytes. Both
                // are "leave the rest alone", which is why one arm serves.
                Arg::Wd => {
                    let low = self.state.sse.low(index);
                    self.state
                        .sse
                        .set_low(index, (low & !0xffff_ffff) | (value[0] & 0xffff_ffff));
                }
                Arg::Wq | Arg::Mq => self.state.sse.set_low(index, value[0]),
                _ => self.state.sse.set(index, value),
            }
            return Ok(());
        }
        let (sr, off) = self.ea();
        match arg {
            Arg::Wd => self.write_mem(sr, off, 4, value[0] & 0xffff_ffff),
            Arg::Wq | Arg::Mq => self.write_mem(sr, off, 8, value[0]),
            _ => {
                if !f.is_vex() && !unaligned_m128(f.insn.op) {
                    self.require_aligned(off)?;
                }
                self.write_xmm_mem(sr, off, value)
            }
        }
    }

    /// The data-movement, logic and arithmetic instructions.
    #[allow(clippy::too_many_lines)]
    fn sse_data(&mut self, f: &Fields) -> Ex<()> {
        let op = f.insn.op;
        let reg = f.reg_num();
        let env = self.state.sse.env();
        let from_memory = f.modrm.is_some_and(|m| !m.is_register());
        match op {
            // -- Moves ---------------------------------------------------
            Op::MOVUPS | Op::MOVUPD | Op::MOVDQU | Op::MOVAPS | Op::MOVAPD | Op::MOVDQA => {
                if f.insn.dst == Arg::Vx {
                    let v = self.sse_read_rm(f, f.insn.src)?;
                    self.state.sse.set(reg, v);
                } else {
                    let v = self.state.sse.get(reg);
                    self.sse_write_rm(f, f.insn.dst, v)?;
                }
                Ok(())
            }
            // A non-temporal store is an aligned store here (see `66 0F E7`
            // in `isa`), and like `MOVNTDQ` it has no register form.
            Op::MOVNTPS | Op::MOVNTPD => {
                if !from_memory {
                    return Err(Fault::bare(VEC_UD));
                }
                let v = self.state.sse.get(reg);
                self.sse_write_rm(f, Arg::Wx, v)
            }
            Op::MOVSS | Op::MOVSD => {
                let wide = op == Op::MOVSD;
                if f.insn.dst == Arg::Vx {
                    let v = self.sse_read_rm(f, f.insn.src)?;
                    if from_memory {
                        // A load zeroes everything above the scalar; a
                        // register-to-register move does not. That asymmetry
                        // is the whole difference between the two encodings
                        // of one mnemonic (*Intel SDM* volume 2, `MOVSS`).
                        let low = if wide { v[0] } else { v[0] & 0xffff_ffff };
                        self.state.sse.set(reg, [low, 0]);
                    } else if wide {
                        self.state.sse.set_low(reg, v[0]);
                    } else {
                        let keep = self.state.sse.low(reg) & !0xffff_ffff;
                        self.state.sse.set_low(reg, keep | (v[0] & 0xffff_ffff));
                    }
                } else {
                    let v = self.state.sse.get(reg);
                    self.sse_write_rm(f, f.insn.dst, v)?;
                }
                Ok(())
            }
            Op::MOVQ => {
                if f.insn.dst == Arg::Vx {
                    // `F3 0F 7E` always zeroes the upper quadword, register
                    // source included.
                    let v = self.sse_read_rm(f, f.insn.src)?;
                    self.state.sse.set(reg, [v[0], 0]);
                } else if from_memory {
                    let v = self.state.sse.low(reg);
                    let (sr, off) = self.ea();
                    self.write_mem(sr, off, 8, v)?;
                } else {
                    let v = self.state.sse.low(reg);
                    self.state.sse.set(f.rm_num(), [v, 0]);
                }
                Ok(())
            }
            Op::MOVD => {
                let wide = f.rex_w();
                if f.insn.dst == Arg::Vx {
                    let value = self.read_arg(f, Arg::Ey, if wide { 8 } else { 4 })?;
                    let value = if wide { value } else { value & 0xffff_ffff };
                    self.state.sse.set(reg, [value, 0]);
                } else {
                    let value = self.state.sse.low(reg);
                    let value = if wide { value } else { value & 0xffff_ffff };
                    self.write_arg(f, Arg::Ey, if wide { 8 } else { 4 }, value)?;
                }
                Ok(())
            }
            Op::MOVLPS | Op::MOVLPD => {
                if f.insn.dst == Arg::Vx {
                    let v = self.sse_read_rm(f, Arg::Mq)?;
                    self.state.sse.set_low(reg, v[0]);
                } else {
                    let v = self.state.sse.low(reg);
                    self.sse_write_rm(f, Arg::Mq, [v, 0])?;
                }
                Ok(())
            }
            Op::MOVHPS | Op::MOVHPD => {
                if f.insn.dst == Arg::Vx {
                    let v = self.sse_read_rm(f, Arg::Mq)?;
                    self.state.sse.set_high(reg, v[0]);
                } else {
                    let v = self.state.sse.high(reg);
                    self.sse_write_rm(f, Arg::Mq, [v, 0])?;
                }
                Ok(())
            }
            Op::MOVHLPS => {
                let v = self.state.sse.high(f.rm_num());
                self.state.sse.set_low(reg, v);
                Ok(())
            }
            Op::MOVLHPS => {
                let v = self.state.sse.low(f.rm_num());
                self.state.sse.set_high(reg, v);
                Ok(())
            }
            Op::MOVMSKPS | Op::MOVMSKPD => {
                if from_memory {
                    // There is no memory form: the source is a register and
                    // the destination is a general register, so `mod != 11` is
                    // not an encoding at all.
                    return Err(Fault::bare(VEC_UD));
                }
                let v = self.state.sse.get(f.rm_num());
                let mask = if op == Op::MOVMSKPD {
                    (v[0] >> 63) | ((v[1] >> 63) << 1)
                } else {
                    let lane = |w: u64, half: u32| (w >> (31 + 32 * half)) & 1;
                    lane(v[0], 0)
                        | (lane(v[0], 1) << 1)
                        | (lane(v[1], 0) << 2)
                        | (lane(v[1], 1) << 3)
                };
                // The destination is a general register, and a 32-bit write
                // zero-extends as any other does.
                self.write_arg(f, Arg::Gy, if f.rex_w() { 8 } else { 4 }, mask)
            }

            // -- Bitwise -------------------------------------------------
            _ if is_bitwise(op) => self.sse_bitwise(f, op),

            // -- Shuffles ------------------------------------------------
            Op::UNPCKLPS | Op::UNPCKHPS | Op::UNPCKLPD | Op::UNPCKHPD | Op::SHUFPS | Op::SHUFPD => {
                self.sse_shuffle(f, op)
            }

            // -- Comparisons that write the flags ------------------------
            Op::UCOMISS | Op::COMISS | Op::UCOMISD | Op::COMISD => self.sse_ordered(f, op),

            // -- Comparisons that write a mask ---------------------------
            Op::CMPPS | Op::CMPSS | Op::CMPPD | Op::CMPSD => self.sse_mask_compare(f, op),

            // -- Conversions ---------------------------------------------
            Op::CVTSI2SS | Op::CVTSI2SD => {
                let wide = f.rex_w();
                let raw = self.read_arg(f, Arg::Ey, if wide { 8 } else { 4 })? as i64;
                let bits = if wide { 64 } else { 32 };
                let (value, fl) = if op == Op::CVTSI2SS {
                    binary::from_signed::<B32>(raw, bits, env)
                } else {
                    binary::from_signed::<B64>(raw, bits, env)
                };
                self.sse_raise(fl)?;
                // Everything above the converted lane comes from the first
                // source: the destination itself, or `VEX.vvvv`.
                let mut out = self.xmm_src1(f);
                if op == Op::CVTSI2SS {
                    out[0] = (out[0] & !0xffff_ffff) | value;
                } else {
                    out[0] = value;
                }
                self.state.sse.set(reg, out);
                Ok(())
            }
            Op::CVTSS2SI | Op::CVTTSS2SI | Op::CVTSD2SI | Op::CVTTSD2SI => {
                let single = matches!(op, Op::CVTSS2SI | Op::CVTTSS2SI);
                let truncating = matches!(op, Op::CVTTSS2SI | Op::CVTTSD2SI);
                let src = self.sse_read_rm(f, f.insn.src)?;
                let env = if truncating {
                    env.round(Round::TowardZero)
                } else {
                    env
                };
                let wide = f.rex_w();
                let bits = if wide { 64 } else { 32 };
                let (value, fl) = if single {
                    binary::to_signed::<B32>(src[0] & 0xffff_ffff, bits, env)
                } else {
                    binary::to_signed::<B64>(src[0], bits, env)
                };
                self.sse_raise(fl)?;
                self.write_arg(f, Arg::Gy, if wide { 8 } else { 4 }, value as u64)
            }
            Op::CVTSS2SD => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                let (value, fl) = binary::convert::<B32, B64>(src[0] & 0xffff_ffff, env);
                self.sse_raise(fl)?;
                let mut out = self.xmm_src1(f);
                out[0] = value;
                self.state.sse.set(reg, out);
                Ok(())
            }
            Op::CVTSD2SS => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                let (value, fl) = binary::convert::<B64, B32>(src[0], env);
                self.sse_raise(fl)?;
                let mut out = self.xmm_src1(f);
                out[0] = (out[0] & !0xffff_ffff) | value;
                self.state.sse.set(reg, out);
                Ok(())
            }
            Op::CVTPS2PD | Op::CVTDQ2PD => {
                // Two lanes in, the low quadword's; a memory source is that
                // quadword alone and so has no alignment requirement.
                let src = self.sse_read_rm(f, f.insn.src)?;
                let (out, flags) = widen_to_doubles(op, src, 2, env);
                self.sse_raise(flags)?;
                self.state.sse.set(reg, [out[0], out[1]]);
                Ok(())
            }
            Op::CVTPD2PS => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                let (out, flags) = narrow_doubles(op, [src[0], src[1], 0, 0], 2, env);
                self.sse_raise(flags)?;
                self.state.sse.set(reg, out);
                Ok(())
            }

            // The packed conversions between the integer and floating-point
            // lanes. Each lane is the scalar conversion above, through the
            // same `float` routine and the same environment, so `MXCSR.RC`,
            // the truncating forms, the integer indefinite `0x8000_0000` for
            // a NaN or an out-of-range value, and `#XM` on an unmasked `IE` or
            // `PE` all come with it. The flags of every lane are gathered
            // before any is raised, so an unmasked exception in one lane
            // leaves the whole destination untouched (*Intel SDM* volume 1
            // §11.5.1). A 128-bit memory source must be aligned, as every
            // legacy-SSE packed operand must; `CVTDQ2PD` reads only 64 bits
            // and so has no alignment requirement (volume 2, each page's
            // exception table).
            Op::CVTDQ2PS | Op::CVTPS2DQ | Op::CVTTPS2DQ => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                let (out, flags) = convert_dwords(op, src, env);
                self.sse_raise(flags)?;
                self.state.sse.set(reg, out);
                Ok(())
            }
            Op::CVTPD2DQ | Op::CVTTPD2DQ => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                // Two results, in the low quadword; the high one is zeroed.
                let (out, flags) = narrow_doubles(op, [src[0], src[1], 0, 0], 2, env);
                self.sse_raise(flags)?;
                self.state.sse.set(reg, out);
                Ok(())
            }

            // -- The reciprocal approximations ---------------------------
            Op::RCPPS | Op::RCPSS | Op::RSQRTPS | Op::RSQRTSS => {
                let src = self.sse_read_rm(f, f.insn.src)?;
                let out = approximate(op, self.state.sse.get(reg), src);
                self.state.sse.set(reg, out);
                Ok(())
            }

            // -- SSE2's packed-integer half ------------------------------
            _ if op.is_sse2_packed_int() => self.sse_packed(f, op),

            // -- Arithmetic ----------------------------------------------
            _ => self.sse_arith(f, op),
        }
    }

    /// SSE2's packed-integer instructions.
    ///
    /// Everything here is exact integer arithmetic on lanes of a 128-bit
    /// register, so none of it touches `MXCSR`'s exception flags and none of it
    /// can raise `#XM` — which is why this path never calls
    /// [`Exec::sse_raise`] and why the lane arithmetic lives in the free
    /// function [`packed`] where it can be tested without a machine.
    ///
    /// *Intel SDM* volume 2 for every instruction reference, and volume 1
    /// §11.6 for the lane numbering.
    fn sse_packed(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let reg = f.reg_num();
        let register_form = f.modrm.is_some_and(super::isa::ModRm::is_register);
        match op {
            // A non-temporal store has no register form at all: bypassing a
            // cache into a register is not a thing to ask for.
            Op::MOVNTDQ => {
                if register_form {
                    return Err(Fault::bare(VEC_UD));
                }
                let v = self.state.sse.get(reg);
                return self.sse_write_rm(f, Arg::Wx, v);
            }
            // A byte-masked store to an implicit address
            // ([`Exec::masked_byte_store`]). Register form only, and no
            // alignment requirement.
            Op::MASKMOVDQU => {
                if !register_form {
                    return Err(Fault::bare(VEC_UD));
                }
                let data = self.state.sse.get(reg);
                let mask = self.state.sse.get(f.rm_num());
                let mut bytes = [0u8; 16];
                let mut selected = 0u16;
                for (i, byte) in bytes.iter_mut().enumerate() {
                    *byte = byte_lane(data, i);
                    selected |= u16::from(byte_lane(mask, i) >> 7) << i;
                }
                return self.masked_byte_store(f, &bytes, selected);
            }
            // The two that cross between an `XMM` register and a general one.
            Op::PMOVMSKB => {
                if !register_form {
                    return Err(Fault::bare(VEC_UD));
                }
                let v = self.state.sse.get(f.rm_num());
                let mut mask = 0u64;
                for i in 0..16 {
                    mask |= u64::from((byte_lane(v, i) >> 7) & 1) << i;
                }
                return self.write_arg(f, Arg::Gy, if f.rex_w() { 8 } else { 4 }, mask);
            }
            Op::PEXTRW => {
                if !register_form {
                    return Err(Fault::bare(VEC_UD));
                }
                let v = self.state.sse.get(f.rm_num());
                let word = u64::from(word_lane(v, (f.imm as usize) & 7));
                return self.write_arg(f, Arg::Gy, if f.rex_w() { 8 } else { 4 }, word);
            }
            // The one that reads a *general* register or sixteen bits of
            // memory rather than an `XMM` operand.
            Op::PINSRW => {
                let value = self.read_arg(f, Arg::Ew, 2)? as u16;
                let mut out = self.xmm_src1(f);
                let lane = (f.imm as usize) & 7;
                let shift = 16 * (lane % 4);
                out[lane / 4] =
                    (out[lane / 4] & !(0xffffu64 << shift)) | (u64::from(value) << shift);
                self.state.sse.set(reg, out);
                return Ok(());
            }
            _ => {}
        }

        // The shift-by-immediate group forms name their operand in ModRM's
        // `r/m` field, because the `reg` field is the opcode extension. The
        // shift-by-`XMM` forms name it in `reg` as every other instruction
        // does, and take the count from the source's **low quadword** —
        // a 128-bit count would be a count no shift could use.
        if matches!(f.insn.dst, Arg::Ux) {
            let index = f.rm_num();
            let value = self.state.sse.get(index);
            self.state
                .sse
                .set(index, shift_lanes(op, value, u64::from(f.imm as u8)));
            return Ok(());
        }
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(reg);
        let out = if is_shift(op) {
            shift_lanes(op, dst, src[0])
        } else {
            packed(op, dst, src, f.imm as u8)
        };
        self.state.sse.set(reg, out);
        Ok(())
    }

    /// `MASKMOVDQU` and `MASKMOVQ`: store the bytes of `data` whose bit in
    /// `selected` is set to the operand at `[DS:rDI]` — `DI`, `EDI` or `RDI`
    /// by the address size, the segment overridable — and leave the others
    /// alone (*Intel SDM* volume 2, `MASKMOVDQU` and `MASKMOVQ`; *AMD APM*
    /// volume 4, the same pages).
    ///
    /// # The operand is the whole window
    ///
    /// The destination is a memory operand of `data.len()` bytes whatever
    /// the mask selects, and the segment's checks are an operand's: both
    /// manuals list `#GP(0)` — `#SS(0)` through the stack segment — for an
    /// illegal effective address, a segment that may not be written and a
    /// null selector, Intel adding "(even if mask is all 0s)". So a window
    /// that runs past the segment limit is refused before anything is
    /// stored, and so is one that runs off the top of the offsets: with a
    /// 16-bit address size `DI = 0xFFF8` names sixteen bytes of which eight
    /// are past offset `0xFFFF`, which is "any part of the operand lies
    /// outside the effective address space from 0 to FFFFH" where the limit
    /// is `0xFFFF`, and with a 32-bit one a window that would carry out of
    /// bit 31 is past every limit. The offset does **not** wrap back to
    /// zero within the window, as no operand's does: where a segment's
    /// limit admits offsets above `0xFFFF`, a 16-bit `DI` near the top
    /// names bytes that continue above it.
    ///
    /// In 64-bit mode there are no limits and the check is the canonical
    /// one, made of the window's first byte and of its last. A window at
    /// the very top of the address space continues at zero, where linear
    /// addresses wrap, and both ends are canonical.
    ///
    /// # Faults in the pages, and no torn store
    ///
    /// Only a selected byte is accessed, so only a page a selected byte
    /// lies on can fault — the manuals leave a page fault for an unselected
    /// byte to the implementation ("Exceptions associated with addressing
    /// memory and page faults may still be signaled (implementation
    /// dependent)"), and not faulting is what lets the instruction be used
    /// at the edge of a mapping. Every such page is checked for a store
    /// before the first byte is stored, so a fault, or an address space's
    /// refusal, leaves memory as it was.
    pub(super) fn masked_byte_store(&mut self, f: &Fields, data: &[u8], selected: u16) -> Ex<()> {
        let sr = f.segment(seg::DS);
        let regs = &self.state.regs;
        let base = match f.addrsize {
            2 => u64::from(regs.word(7)),
            4 => u64::from(regs.dword(7)),
            _ => regs.rdi,
        };
        let len = data.len() as u64;
        let first = self.seg_linear(sr, base, len, true)?;
        if self.sixty_four() && !super::prot::canonical(first.wrapping_add(len - 1)) {
            let vector = if sr == seg::SS { VEC_SS } else { VEC_GP };
            return Err(Fault::coded(vector, 0));
        }
        let wanted =
            |i: usize| (selected >> i) & 1 != 0 && i < data.len() && i < u16::BITS as usize;
        // One check a page: the first selected byte on it.
        let mut checked = None;
        for i in (0..data.len()).filter(|&i| wanted(i)) {
            let off = base.wrapping_add(i as u64);
            let page = self.seg_linear(sr, off, 1, true)? >> 12;
            if checked != Some(page) {
                self.require_writable(sr, off, 1)?;
                checked = Some(page);
            }
        }
        for i in (0..data.len()).filter(|&i| wanted(i)) {
            self.write_mem(sr, base.wrapping_add(i as u64), 1, u64::from(data[i]))?;
        }
        Ok(())
    }

    /// The four bitwise operations, which are the same 128 bits whatever the
    /// lane width in the mnemonic says.
    fn sse_bitwise(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let reg = f.reg_num();
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(reg);
        self.state.sse.set(reg, bitwise(op, dst, src));
        Ok(())
    }

    /// `UNPCK*` and `SHUFP*`: lane selection with no arithmetic.
    fn sse_shuffle(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let reg = f.reg_num();
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(reg);
        self.state.sse.set(reg, shuffle(op, dst, src, f.imm as u8));
        Ok(())
    }

    /// `UCOMISS`, `COMISS` and their double-precision counterparts.
    fn sse_ordered(&mut self, f: &Fields, op: Op) -> Ex<()> {
        use ::core::cmp::Ordering;
        let single = matches!(op, Op::UCOMISS | Op::COMISS);
        let signalling = matches!(op, Op::COMISS | Op::COMISD);
        let env = self.state.sse.env();
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(f.reg_num());
        let (a, b) = if single {
            (dst[0] & 0xffff_ffff, src[0] & 0xffff_ffff)
        } else {
            (dst[0], src[0])
        };
        let (order, fl) = if single {
            ordered_pair::<B32>(a, b, signalling, env)
        } else {
            ordered_pair::<B64>(a, b, signalling, env)
        };
        self.sse_raise(fl)?;
        match order {
            Some(Ordering::Equal) => self.set_compare_flags(true, false, false),
            Some(Ordering::Greater) => self.set_compare_flags(false, false, false),
            Some(Ordering::Less) => self.set_compare_flags(false, false, true),
            None => self.set_unordered_flags(),
        }
        Ok(())
    }

    /// `CMPPS`/`CMPSS`/`CMPPD`/`CMPSD`: a lane-wise mask of all ones or all
    /// zeros, under one of eight immediate predicates — the legacy encoding
    /// reads three bits of the immediate, where VEX reads five.
    fn sse_mask_compare(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let env = self.state.sse.env();
        let reg = f.reg_num();
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(reg);
        let (out, flags) = compare(op, dst, src, (f.imm as u8) & 7, env);
        self.sse_raise(flags)?;
        self.state.sse.set(reg, out);
        Ok(())
    }

    /// The packed and scalar arithmetic: one kernel over four lane shapes.
    fn sse_arith(&mut self, f: &Fields, op: Op) -> Ex<()> {
        let env = self.state.sse.env();
        let reg = f.reg_num();
        let src = self.sse_read_rm(f, f.insn.src)?;
        let dst = self.state.sse.get(reg);
        let (out, flags) = arith(op, dst, src, env);
        self.sse_raise(flags)?;
        self.state.sse.set(reg, out);
        Ok(())
    }

    // -----------------------------------------------------------------
    // FXSAVE and FXRSTOR
    // -----------------------------------------------------------------

    /// `FXSAVE`: the whole floating-point and SIMD state in 512 bytes.
    ///
    /// The layout is *Intel SDM* volume 2's `FXSAVE` table. Two details that
    /// a reader of the diagram alone gets wrong are called out where they
    /// happen: the tag word is **abridged** to one bit per register, and the
    /// instruction and data pointers are eight bytes each with `REX.W` and
    /// four bytes plus a selector without it.
    ///
    /// The image is written in three pieces because the XSAVE feature set
    /// writes the same 512 bytes as two separately requested state components
    /// plus `MXCSR`, whose rule is neither's (*Intel SDM* volume 1 §13.5.1,
    /// §13.5.2); `xsave.rs` calls the pieces one at a time and this calls all
    /// three, so the two images cannot disagree about a byte.
    fn fxsave(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        // The area must be sixteen-byte aligned, for the same reason
        // `MOVAPS`'s operand must be.
        self.require_aligned(off)?;
        let wide = f.rex_w();
        // One image of 512 bytes, refused whole if it cannot all be written,
        // which an access observer is shown in consecutive pieces
        // (`Exec::grouped`).
        self.require_store(sr, off, 512)?;
        self.grouped(|this| {
            this.store_x87_image(sr, off, wide)?;
            this.store_mxcsr_image(sr, off)?;
            // All sixteen `XMM` registers, even outside 64-bit mode, where
            // the top eight are inaccessible: the area is 512 bytes either
            // way, and a partial write would leave a restore reading whatever
            // was there.
            this.store_xmm_image(sr, off, 16)
        })
    }

    /// `FXRSTOR`.
    ///
    /// Every byte is read before anything is committed, so a fault part-way
    /// through the area — a page boundary, a reserved `MXCSR` bit — leaves the
    /// unit exactly as it was and the instruction restartable.
    fn fxrstor(&mut self, f: &Fields) -> Ex<()> {
        let (sr, off) = self.ea();
        self.require_aligned(off)?;
        let wide = f.rex_w();
        let (x87, mxcsr_value, xmm) = self.grouped(|this| {
            let x87 = this.load_x87_image(sr, off, wide)?;
            let mxcsr_value = this.load_mxcsr_image(sr, off)?;
            let xmm = this.load_xmm_image(sr, off, 16)?;
            Ok((x87, mxcsr_value, xmm))
        })?;
        self.state.x87 = x87;
        self.state.sse.mxcsr = mxcsr_value;
        self.state.sse.xmm = xmm;
        self.x87_resummarise();
        Ok(())
    }

    /// Write the x87 part of an `FXSAVE` image: bytes 0-23 and the eight
    /// registers at 32-159. Bytes 24-31 (`MXCSR` and its mask) belong to
    /// [`store_mxcsr_image`](Exec::store_mxcsr_image).
    ///
    /// `wide` is `REX.W`: the instruction and data pointers as eight bytes
    /// each rather than four plus a selector.
    pub(super) fn store_x87_image(&mut self, sr: u8, off: u64, wide: bool) -> Ex<()> {
        let x = self.state.x87;
        self.write_mem(sr, off, 2, u64::from(x.control))?;
        self.write_mem(sr, off.wrapping_add(2), 2, u64::from(x.status))?;
        self.write_mem(sr, off.wrapping_add(4), 1, u64::from(x.abridged_tag()))?;
        self.write_mem(sr, off.wrapping_add(5), 1, 0)?;
        self.write_mem(sr, off.wrapping_add(6), 2, u64::from(x.last_op))?;
        if wide {
            self.write_mem(sr, off.wrapping_add(8), 8, x.last_ip)?;
            self.write_mem(sr, off.wrapping_add(16), 8, x.last_dp)?;
        } else {
            self.write_mem(sr, off.wrapping_add(8), 4, x.last_ip & 0xffff_ffff)?;
            self.write_mem(sr, off.wrapping_add(12), 2, u64::from(x.last_cs))?;
            self.write_mem(sr, off.wrapping_add(14), 2, 0)?;
            self.write_mem(sr, off.wrapping_add(16), 4, x.last_dp & 0xffff_ffff)?;
            self.write_mem(sr, off.wrapping_add(20), 2, u64::from(x.last_ds))?;
            self.write_mem(sr, off.wrapping_add(22), 2, 0)?;
        }
        // The eight registers, in stack order, each padded from ten bytes to
        // sixteen.
        for i in 0..8u8 {
            let at = off.wrapping_add(32 + u64::from(i) * 16);
            let value = x.raw(i);
            self.write_f80(sr, at, value)?;
            self.write_mem(sr, at.wrapping_add(10), 2, 0)?;
            self.write_mem(sr, at.wrapping_add(12), 4, 0)?;
        }
        Ok(())
    }

    /// Write `MXCSR` and `MXCSR_MASK`, bytes 24-31 of the image.
    pub(super) fn store_mxcsr_image(&mut self, sr: u8, off: u64) -> Ex<()> {
        let value = u64::from(self.state.sse.mxcsr);
        self.write_mem(sr, off.wrapping_add(24), 4, value)?;
        self.write_mem(sr, off.wrapping_add(28), 4, u64::from(mxcsr::SUPPORTED))
    }

    /// Write `XMM0` through `XMM(count - 1)` from byte 160.
    pub(super) fn store_xmm_image(&mut self, sr: u8, off: u64, count: u8) -> Ex<()> {
        for i in 0..count {
            let at = off.wrapping_add(160 + u64::from(i) * 16);
            let v = self.state.sse.get(i);
            self.write_xmm_mem(sr, at, v)?;
        }
        Ok(())
    }

    /// Read the x87 part of an image back into a unit, **without** installing
    /// it — the caller commits once every other read has succeeded.
    pub(super) fn load_x87_image(&mut self, sr: u8, off: u64, wide: bool) -> Ex<X87> {
        let control = self.read_mem(sr, off, 2)? as u16;
        let status = self.read_mem(sr, off.wrapping_add(2), 2)? as u16;
        let tag = self.read_mem(sr, off.wrapping_add(4), 1)? as u8;
        let last_op = self.read_mem(sr, off.wrapping_add(6), 2)? as u16;
        let (ip, cs, dp, ds) = if wide {
            let ip = self.read_mem(sr, off.wrapping_add(8), 8)?;
            let dp = self.read_mem(sr, off.wrapping_add(16), 8)?;
            (ip, 0u16, dp, 0u16)
        } else {
            let ip = self.read_mem(sr, off.wrapping_add(8), 4)?;
            let cs = self.read_mem(sr, off.wrapping_add(12), 2)? as u16;
            let dp = self.read_mem(sr, off.wrapping_add(16), 4)?;
            let ds = self.read_mem(sr, off.wrapping_add(20), 2)? as u16;
            (ip, cs, dp, ds)
        };
        let mut regs = [F80::ZERO; 8];
        for (i, slot) in regs.iter_mut().enumerate() {
            *slot = self.read_f80(sr, off.wrapping_add(32 + (i as u64) * 16))?;
        }
        // Every field is overwritten below; the starting value is only a
        // well-formed unit to write into.
        let mut x = X87::new();
        x.control = cw::loaded(control);
        x.status = status;
        x.last_op = last_op;
        x.last_ip = ip;
        x.last_cs = cs;
        x.last_dp = dp;
        x.last_ds = ds;
        // The registers were saved in stack order and `TOP` came back with the
        // status word, so they go back through the same rotation.
        for (i, value) in regs.into_iter().enumerate() {
            let p = x.phys(i as u8);
            x.regs[p as usize] = value;
        }
        // The abridged tag word says only which registers are occupied; the
        // four-state tag is recomputed from what is in them, which is what
        // makes the abridgement lossless. It has to happen *after* both the
        // status word and the register images are back, because bit `i`
        // describes `ST(i)` and `TOP` decides which register that is.
        x.set_abridged_tag(tag);
        Ok(x)
    }

    /// Read `MXCSR` from byte 24, refusing a reserved bit.
    pub(super) fn load_mxcsr_image(&mut self, sr: u8, off: u64) -> Ex<u32> {
        let value = self.read_mem(sr, off.wrapping_add(24), 4)? as u32;
        if value & !mxcsr::WRITABLE != 0 {
            // The same rule `LDMXCSR` follows: a reserved bit is a `#GP`,
            // because a restore that quietly dropped it would hide the bug in
            // whatever wrote the area.
            return Err(Fault::gp(0));
        }
        Ok(value)
    }

    /// Read `XMM0` through `XMM(count - 1)` from byte 160 into a copy of the
    /// register file, leaving the rest as they are.
    pub(super) fn load_xmm_image(&mut self, sr: u8, off: u64, count: u8) -> Ex<[[u64; 2]; 16]> {
        let mut xmm = self.state.sse.xmm;
        for (i, slot) in xmm.iter_mut().enumerate().take(usize::from(count)) {
            *slot = self.read_xmm_mem(sr, off.wrapping_add(160 + (i as u64) * 16))?;
        }
        Ok(xmm)
    }

    // -----------------------------------------------------------------
    // The two integer instructions that came with this family
    // -----------------------------------------------------------------

    /// `CMPXCHG8B`, and `CMPXCHG16B` with `REX.W`.
    ///
    /// `EDX:EAX` against a memory operand of twice the register width: equal
    /// means `ECX:EBX` is stored and `ZF` set, unequal means the memory value
    /// is loaded into `EDX:EAX` and `ZF` cleared. The two halves are separate
    /// bus transfers here — one core with one bus has nothing to interleave
    /// with them, so the `LOCK` prefix this instruction almost always carries
    /// is decoded and ignored exactly as it is everywhere else.
    ///
    /// *Intel SDM* volume 2, `CMPXCHG8B/CMPXCHG16B`.
    pub(super) fn cmpxchg8b(&mut self, f: &Fields) -> Ex<()> {
        if !self.cfg.features.cx8 {
            return Err(Fault::bare(VEC_UD));
        }
        let wide = f.rex_w();
        if wide && !self.sixty_four() {
            // `CMPXCHG16B` exists only in 64-bit mode; there is no `REX` to
            // ask for it anywhere else.
            return Err(Fault::bare(VEC_UD));
        }
        if wide && !self.cfg.features.cx16 {
            // And only on a part with `CPUID.01H:ECX.CMPXCHG16B`, which the
            // first long-mode processors did not have (*Intel SDM* volume 2,
            // `CMPXCHG8B/CMPXCHG16B`, "64-Bit Mode Exceptions").
            return Err(Fault::bare(VEC_UD));
        }
        let half = if wide { 8u8 } else { 4 };
        let (sr, off) = self.ea();
        if wide {
            // The 128-bit form requires a sixteen-byte-aligned operand, and
            // says so with `#GP(0)` rather than by splitting the access.
            self.require_aligned(off)?;
        }
        // Two reads and then, on a match, two writes — four accesses where the
        // architecture promises one indivisible operation. The same gap the
        // other three read-modify-writes have and from the same cause; see
        // `cpu::x86`'s "What is not modelled", under `LOCK`.
        //
        // What *is* promised here is that the instruction either completes or
        // leaves memory alone. The operand is two accesses wide, so the
        // second store could fault — the far side of a page boundary — after
        // the first had landed, and the restarted instruction would then
        // compare against a half-exchanged operand, fail, and load `EDX:EAX`
        // with a value no program ever stored. So the whole operand is
        // checked for write access before anything is read: a fault is taken
        // here or not at all.
        //
        // Unconditionally, because the store is unconditional (*Intel SDM*
        // volume 2, `CMPXCHG8B/CMPXCHG16B`): "the destination operand
        // receives a write cycle without regard to the result of the
        // comparison. The destination operand is written back if the
        // comparison fails; otherwise, the source operand is written into the
        // destination."
        self.require_writable(sr, off, u64::from(half) * 2)?;
        // One operand of eight or sixteen bytes, in two transfers each way.
        let (lo, hi) = self.grouped(|this| {
            let lo = this.read_mem(sr, off, half)?;
            let hi = this.read_mem(sr, off.wrapping_add(u64::from(half)), half)?;
            Ok((lo, hi))
        })?;
        let width = u32::from(half) * 8;
        let mask = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let want_lo = self.state.regs.read(0, half, false) & mask;
        let want_hi = self.state.regs.read(2, half, false) & mask;
        if lo == want_lo && hi == want_hi {
            let new_lo = self.state.regs.read(3, half, false) & mask;
            let new_hi = self.state.regs.read(1, half, false) & mask;
            self.grouped(|this| {
                this.write_mem(sr, off, half, new_lo)?;
                this.write_mem(sr, off.wrapping_add(u64::from(half)), half, new_hi)
            })?;
            self.set_flag(flags::ZF, true);
        } else {
            // The comparison failed, so the *memory* value is loaded — which
            // is what makes a compare-and-exchange loop terminate.
            self.state.regs.write(0, half, false, lo);
            self.state.regs.write(2, half, false, hi);
            // And the write cycle the manual says happens either way, as
            // `CMPXCHG` beside it in `Exec::execute` already does — and, as
            // there, an access observer is not shown it.
            self.observe_mute(true);
            let written = self
                .write_mem(sr, off, half, lo)
                .and_then(|()| self.write_mem(sr, off.wrapping_add(u64::from(half)), half, hi));
            self.observe_mute(false);
            written?;
            self.set_flag(flags::ZF, false);
        }
        Ok(())
    }

    /// `WAIT`/`FWAIT`: take a pending unmasked exception now.
    ///
    /// The instruction exists for exactly this: an 8087 signalled its
    /// exceptions asynchronously, so a program that wanted to see them at a
    /// known point put an `FWAIT` there. On a 486 and later the same
    /// instruction is the synchronisation point for `#MF`.
    pub(super) fn fwait(&mut self) -> Ex<()> {
        // `CR0.MP` says a coprocessor is present, and with `CR0.TS` set that
        // pair is what makes `WAIT` participate in lazy state switching
        // (*Intel SDM* volume 3 §2.5).
        if self.state.sys.cr0 & (cr0::MP | cr0::TS) == (cr0::MP | cr0::TS) {
            return Err(Fault::bare(VEC_NM));
        }
        if self.x87_pending_fault() {
            return Err(Fault::bare(VEC_MF));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// SSE2's packed-integer lane arithmetic
// ---------------------------------------------------------------------------
//
// Free functions rather than methods, because none of this touches the machine:
// a 128-bit value in, a 128-bit value out, no memory, no flags and no
// exception. That makes every one of them directly testable, which is what the
// tests at the bottom of `super::tests` do.

// ---------------------------------------------------------------------------
// The floating-point lane kernels
// ---------------------------------------------------------------------------
//
// Each takes the two 128-bit operands an instruction combines and returns the
// 128-bit result with the exceptions it raised, touching nothing else — so the
// legacy executor above calls each once and the VEX executor (`avx`) calls the
// same one once per 128-bit lane, and the two encodings cannot disagree about
// an answer. `dst` is the first source: the old destination for a legacy
// encoding, `VEX.vvvv` for a VEX one, and in both cases what a scalar
// operation keeps above the lane it replaces.

/// The four bitwise operations, in any of their spellings.
pub(super) fn bitwise(op: Op, a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    let f = match op {
        Op::ANDPS | Op::ANDPD | Op::PAND => |a: u64, b: u64| a & b,
        Op::ANDNPS | Op::ANDNPD | Op::PANDN => |a: u64, b: u64| !a & b,
        Op::ORPS | Op::ORPD | Op::POR => |a: u64, b: u64| a | b,
        _ => |a: u64, b: u64| a ^ b,
    };
    [f(a[0], b[0]), f(a[1], b[1])]
}

/// The legacy instructions whose sixteen-byte memory operand may sit at any
/// address ([`Exec::sse_read_rm`] has the rule they are excused from).
///
/// The three unaligned moves and `LDDQU` exist to be that (*Intel SDM*
/// volume 2, `MOVUPS`: "the memory operand need not be aligned"). The four
/// SSE4.2 string compares are exception type 4 like the rest of the packed
/// integer set, with that table's own footnote taking them back out:
/// "`PCMPESTRI`, `PCMPESTRM`, `PCMPISTRI`, and `PCMPISTRM` instructions do
/// not cause `#GP` if the memory operand is not aligned to 16-Byte boundary"
/// (§2.4.4, table 2-21) — a string is where it is.
const fn unaligned_m128(op: Op) -> bool {
    matches!(
        op,
        Op::MOVUPS
            | Op::MOVUPD
            | Op::MOVDQU
            | Op::LDDQU
            | Op::PCMPESTRI
            | Op::PCMPESTRM
            | Op::PCMPISTRI
            | Op::PCMPISTRM
    )
}

/// Whether `op` is one of the bitwise operations [`bitwise`] answers.
pub(super) const fn is_bitwise(op: Op) -> bool {
    matches!(
        op,
        Op::ANDPS
            | Op::ANDPD
            | Op::PAND
            | Op::ANDNPS
            | Op::ANDNPD
            | Op::PANDN
            | Op::ORPS
            | Op::ORPD
            | Op::POR
            | Op::XORPS
            | Op::XORPD
            | Op::PXOR
    )
}

/// `UNPCK*` and `SHUFP*`, on one 128-bit lane.
pub(super) fn shuffle(op: Op, dst: [u64; 2], src: [u64; 2], imm: u8) -> [u64; 2] {
    // The four singles of a register, low to high.
    let s = |v: [u64; 2], i: u32| (v[(i / 2) as usize] >> (32 * (i % 2))) & 0xffff_ffff;
    let imm = u32::from(imm);
    match op {
        Op::UNPCKLPS => [s(dst, 0) | (s(src, 0) << 32), s(dst, 1) | (s(src, 1) << 32)],
        Op::UNPCKHPS => [s(dst, 2) | (s(src, 2) << 32), s(dst, 3) | (s(src, 3) << 32)],
        Op::UNPCKLPD => [dst[0], src[0]],
        Op::UNPCKHPD => [dst[1], src[1]],
        Op::SHUFPD => [
            if imm & 1 == 0 { dst[0] } else { dst[1] },
            if imm & 2 == 0 { src[0] } else { src[1] },
        ],
        // `SHUFPS`: the low two lanes come from the destination and the
        // high two from the source, each selected by two bits of the
        // immediate.
        _ => [
            s(dst, imm & 3) | (s(dst, (imm >> 2) & 3) << 32),
            s(src, (imm >> 4) & 3) | (s(src, (imm >> 6) & 3) << 32),
        ],
    }
}

/// Apply the environment's subnormal rule to a comparison operand.
///
/// The arithmetic paths get this from `float`'s own decode, but a
/// comparison never reaches the kernel — `binary::compare` reads bit
/// patterns and takes no [`Env`] — so `#D` and `MXCSR.DAZ` have to be
/// applied here or they are silently missing. Both matter: the SDM lists
/// the denormal exception for every one of `COMISS`, `UCOMISS`, `CMPPS`
/// and their double-precision counterparts, and with `DAZ` set a
/// subnormal must compare **equal** to zero rather than merely close to
/// it.
fn compare_operand<F: rsemu_float::Format>(v: u64, env: Env) -> (u64, Flags) {
    if !matches!(
        binary::classify::<F>(v),
        Category::PositiveSubnormal | Category::NegativeSubnormal
    ) {
        return (v, Flags::NONE);
    }
    let flags = if env.subnormal_inputs.reports() {
        Flags::DENORMAL
    } else {
        Flags::NONE
    };
    if env.subnormal_inputs.flushes() {
        // A zero of the same sign, which is all `DAZ` ever substitutes.
        (v & F::SIGN, flags)
    } else {
        (v, flags)
    }
}

/// The denormal-operand report of a comparison, given whether either
/// operand is a NaN. `operands` is what [`compare_operand`] returned for the
/// two of them.
///
/// `#D` is not "an operand was subnormal": it sits below the invalid
/// operation and the QNaN operand in the SDM's priority list (volume 1,
/// §4.9.2, "Floating-Point Exception Priority": "1. Invalid-operation
/// exception ... 2. QNaN operand. Though this is not an exception, the
/// handling of a QNaN operand has precedence over lower-priority exceptions
/// ... 4. Denormal-operand exception"), and the lower entry is not reported
/// when a higher one applies. A comparison with a NaN operand is one of the
/// first two whichever kind of NaN it is and whichever predicate asked.
/// Read back from `MXCSR` on an x86 host (AMD Zen 5) after the one
/// instruction, every exception masked:
///
/// | operation | flags |
/// | --- | --- |
/// | `UCOMISD` QNaN, subnormal (either order) | none |
/// | `UCOMISD` SNaN, subnormal | `IE` |
/// | `COMISD` QNaN, subnormal | `IE` |
/// | `CMPEQSD`, `CMPUNORDSD` QNaN, subnormal | none |
/// | `CMPLTSD` QNaN or SNaN, subnormal | `IE` |
/// | `UCOMISD`, `COMISD`, `CMPEQSD` 1.0, subnormal | `DE` |
///
/// and `UCOMISS`/`CMPEQSS` the same. This is the rule `float`'s arithmetic
/// applies in `kernel::with_operand_flags`; a comparison never reaches it.
fn operand_flags(operands: Flags, unordered: bool) -> Flags {
    if unordered { Flags::NONE } else { operands }
}

/// The comparison behind `COMISS`/`UCOMISS`, at one format.
fn ordered_pair<F: rsemu_float::Format>(
    a: u64,
    b: u64,
    signalling: bool,
    env: Env,
) -> (Option<::core::cmp::Ordering>, Flags) {
    let (a, fa) = compare_operand::<F>(a, env);
    let (b, fb) = compare_operand::<F>(b, env);
    let kind = |v: u64| match binary::classify::<F>(v) {
        Category::SignalingNan => Some(true),
        Category::QuietNan => Some(false),
        _ => None,
    };
    let (ka, kb) = (kind(a), kind(b));
    let any = ka.is_some() || kb.is_some();
    let snan = ka == Some(true) || kb == Some(true);
    let mut flags = operand_flags(fa | fb, any);
    if snan || (signalling && any) {
        flags |= Flags::INVALID;
    }
    let order = if any {
        None
    } else {
        binary::compare::<F>(a, b)
    };
    (order, flags)
}

/// One of the thirty-two compare predicates (*Intel SDM* volume 2, `CMPPD`,
/// table 3-1). The legacy encodings reach the first eight.
///
/// Each is three things: a relation on an ordered pair, the answer for an
/// unordered one, and whether a *quiet* NaN raises `#I` (a signalling NaN
/// always does). Predicates 8-15 are the same relations as 0-7 with the
/// unordered answer and the relation turned around — `EQ_UQ`, `NGE_US`,
/// `NGT_US`, `FALSE_OQ`, `NEQ_OQ`, `GE_OS`, `GT_OS`, `TRUE_UQ` — and 16-31
/// repeat 0-15 with the signalling column flipped. So one table of sixteen
/// and one bit.
pub(super) fn predicate<F: rsemu_float::Format>(
    a: u64,
    b: u64,
    which: u8,
    env: Env,
) -> (bool, Flags) {
    use ::core::cmp::Ordering::{Equal, Greater, Less};
    let (a, fa) = compare_operand::<F>(a, env);
    let (b, fb) = compare_operand::<F>(b, env);
    let is_nan = |v: u64| {
        matches!(
            binary::classify::<F>(v),
            Category::QuietNan | Category::SignalingNan
        )
    };
    let snan = |v: u64| binary::classify::<F>(v) == Category::SignalingNan;
    let unordered = is_nan(a) || is_nan(b);
    let order = binary::compare::<F>(a, b);
    let (eq, lt, gt) = (
        order == Some(Equal),
        order == Some(Less),
        order == Some(Greater),
    );
    // (the answer for an ordered pair, the answer for an unordered one,
    //  whether a quiet NaN signals)
    let (ordered, if_unordered, signals) = match which & 15 {
        0 => (eq, false, false),        // EQ_OQ
        1 => (lt, false, true),         // LT_OS
        2 => (lt || eq, false, true),   // LE_OS
        3 => (false, true, false),      // UNORD_Q
        4 => (!eq, true, false),        // NEQ_UQ
        5 => (!lt, true, true),         // NLT_US
        6 => (!(lt || eq), true, true), // NLE_US
        7 => (true, false, false),      // ORD_Q
        8 => (eq, true, false),         // EQ_UQ
        9 => (lt, true, true),          // NGE_US: not greater-or-equal
        10 => (lt || eq, true, true),   // NGT_US: not greater
        11 => (false, false, false),    // FALSE_OQ
        12 => (!eq, false, false),      // NEQ_OQ
        13 => (gt || eq, false, true),  // GE_OS
        14 => (gt, false, true),        // GT_OS
        _ => (true, true, false),       // TRUE_UQ
    };
    let signals = signals != (which & 16 != 0);
    let mut flags = operand_flags(fa | fb, unordered);
    if snan(a) || snan(b) || (signals && unordered) {
        flags |= Flags::INVALID;
    }
    let result = if unordered { if_unordered } else { ordered };
    (result, flags)
}

/// `CMPPS`/`CMPSS`/`CMPPD`/`CMPSD` on one 128-bit lane under predicate
/// `which` (0-31).
pub(super) fn compare(
    op: Op,
    dst: [u64; 2],
    src: [u64; 2],
    which: u8,
    env: Env,
) -> ([u64; 2], Flags) {
    let single = matches!(op, Op::CMPPS | Op::CMPSS);
    let scalar = matches!(op, Op::CMPSS | Op::CMPSD);
    let mut flags = Flags::NONE;
    let mut out = dst;
    if single {
        let lanes = if scalar { 1 } else { 4 };
        for i in 0..lanes {
            let shift = 32 * (i % 2);
            let a = (dst[i / 2] >> shift) & 0xffff_ffff;
            let b = (src[i / 2] >> shift) & 0xffff_ffff;
            let (r, fl) = predicate::<B32>(a, b, which, env);
            flags |= fl;
            let mask = if r { 0xffff_ffffu64 } else { 0 };
            out[i / 2] = (out[i / 2] & !(0xffff_ffffu64 << shift)) | (mask << shift);
        }
    } else {
        let lanes = if scalar { 1 } else { 2 };
        for i in 0..lanes {
            let (r, fl) = predicate::<B64>(dst[i], src[i], which, env);
            flags |= fl;
            out[i] = if r { u64::MAX } else { 0 };
        }
    }
    (out, flags)
}

/// Whether `op` is one of the arithmetic operations [`arith`] answers.
pub(super) const fn is_arith(op: Op) -> bool {
    matches!(
        op,
        Op::ADDPS
            | Op::ADDSS
            | Op::ADDPD
            | Op::ADDSD
            | Op::SUBPS
            | Op::SUBSS
            | Op::SUBPD
            | Op::SUBSD
            | Op::MULPS
            | Op::MULSS
            | Op::MULPD
            | Op::MULSD
            | Op::DIVPS
            | Op::DIVSS
            | Op::DIVPD
            | Op::DIVSD
            | Op::MINPS
            | Op::MINSS
            | Op::MINPD
            | Op::MINSD
            | Op::MAXPS
            | Op::MAXSS
            | Op::MAXPD
            | Op::MAXSD
            | Op::SQRTPS
            | Op::SQRTSS
            | Op::SQRTPD
            | Op::SQRTSD
    )
}

/// The packed and scalar arithmetic on one 128-bit lane: one kernel over
/// four lane shapes. A scalar operation replaces the low element of `dst`
/// and keeps the rest.
pub(super) fn arith(op: Op, dst: [u64; 2], src: [u64; 2], env: Env) -> ([u64; 2], Flags) {
    let single = matches!(
        op,
        Op::ADDPS
            | Op::ADDSS
            | Op::SUBPS
            | Op::SUBSS
            | Op::MULPS
            | Op::MULSS
            | Op::DIVPS
            | Op::DIVSS
            | Op::MINPS
            | Op::MINSS
            | Op::MAXPS
            | Op::MAXSS
            | Op::SQRTPS
            | Op::SQRTSS
    );
    let scalar = matches!(
        op,
        Op::ADDSS
            | Op::ADDSD
            | Op::SUBSS
            | Op::SUBSD
            | Op::MULSS
            | Op::MULSD
            | Op::DIVSS
            | Op::DIVSD
            | Op::MINSS
            | Op::MINSD
            | Op::MAXSS
            | Op::MAXSD
            | Op::SQRTSS
            | Op::SQRTSD
    );
    let mut flags = Flags::NONE;
    let mut out = dst;
    if single {
        let lanes = if scalar { 1 } else { 4 };
        for i in 0..lanes {
            let shift = 32 * (i % 2);
            let a = (dst[i / 2] >> shift) & 0xffff_ffff;
            let b = (src[i / 2] >> shift) & 0xffff_ffff;
            let (v, fl) = arith_lane::<B32>(op, a, b, env);
            flags |= fl;
            out[i / 2] = (out[i / 2] & !(0xffff_ffffu64 << shift)) | (v << shift);
        }
    } else {
        let lanes = if scalar { 1 } else { 2 };
        for i in 0..lanes {
            let (v, fl) = arith_lane::<B64>(op, dst[i], src[i], env);
            flags |= fl;
            out[i] = v;
        }
    }
    (out, flags)
}

/// One element of an SSE arithmetic operation.
fn arith_lane<F: rsemu_float::Format>(op: Op, a: u64, b: u64, env: Env) -> (u64, Flags) {
    match op {
        Op::ADDPS | Op::ADDSS | Op::ADDPD | Op::ADDSD => binary::add::<F>(a, b, env),
        Op::SUBPS | Op::SUBSS | Op::SUBPD | Op::SUBSD => binary::sub::<F>(a, b, env),
        Op::MULPS | Op::MULSS | Op::MULPD | Op::MULSD => binary::mul::<F>(a, b, env),
        Op::DIVPS | Op::DIVSS | Op::DIVPD | Op::DIVSD => binary::div::<F>(a, b, env),
        Op::MINPS | Op::MINSS | Op::MINPD | Op::MINSD => binary::min::<F>(a, b, env),
        Op::MAXPS | Op::MAXSS | Op::MAXPD | Op::MAXSD => binary::max::<F>(a, b, env),
        // The square root is unary: the *source* is the operand and the
        // destination lane is overwritten, which is why `a` goes unused.
        _ => binary::sqrt::<F>(b, env),
    }
}

/// What one FMA operation computes, decoded from its position in the
/// declaration (see `isa`'s `define_ops!`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FmaForm {
    /// The operand order, as the mnemonic spells it: 132, 213 or 231.
    pub(super) order: u16,
    /// `-(x*y)`: the `VFNM*` forms.
    pub(super) negate_product: bool,
    /// Which elements subtract the addend: none, all, or (for the
    /// alternating forms) the even ones or the odd ones.
    pub(super) subtract: Subtract,
    /// Doubles rather than singles.
    pub(super) double: bool,
    /// The low element only, the rest of the destination kept.
    pub(super) scalar: bool,
}

/// Which elements of an FMA subtract the addend rather than add it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Subtract {
    /// `VFMADD`, `VFNMADD`.
    None,
    /// `VFMSUB`, `VFNMSUB`.
    All,
    /// `VFMADDSUB`: elements 0, 2, 4, … subtract.
    Even,
    /// `VFMSUBADD`: elements 1, 3, 5, … subtract.
    Odd,
}

/// The FMA operation `op` is, or `None` for anything else.
///
/// The sixty are declared four kinds by three orders by four element
/// types, then two alternating kinds by three orders by two, so the
/// position decides everything; `fma_form_matches_every_mnemonic` checks the
/// arithmetic against the names.
pub(super) fn fma_form(op: Op) -> Option<FmaForm> {
    let first = Op::VFMADD132PS as usize;
    let i = (op as usize).checked_sub(first)?;
    let orders = [132, 213, 231];
    if i < 48 {
        let kind = i / 12;
        Some(FmaForm {
            order: orders[(i / 4) % 3],
            negate_product: kind >= 2,
            subtract: if kind % 2 == 1 {
                Subtract::All
            } else {
                Subtract::None
            },
            double: i % 2 == 1,
            scalar: i % 4 >= 2,
        })
    } else if i < 60 {
        let j = i - 48;
        Some(FmaForm {
            order: orders[(j / 2) % 3],
            negate_product: false,
            subtract: if j < 6 { Subtract::Even } else { Subtract::Odd },
            double: j % 2 == 1,
            scalar: false,
        })
    } else {
        None
    }
}

/// An FMA on one 128-bit lane: `dst` the destination's old value, `src2`
/// `VEX.vvvv` and `src3` ModRM r/m.
///
/// The three orders name which operands multiply and which adds, each
/// instruction page's "Operation" (*Intel SDM* volume 2, `VFMADD132PS`):
/// 132 is `dst * src3 + src2`, 213 `src2 * dst + src3`, 231
/// `src2 * src3 + dst`. Every element is rounded **once**, under `MXCSR`
/// ([`fma_element`]). A scalar form computes the low element and keeps the
/// rest of `dst`.
pub(super) fn fused(
    op: Op,
    dst: [u64; 2],
    src2: [u64; 2],
    src3: [u64; 2],
    env: Env,
) -> Option<([u64; 2], Flags)> {
    let form = fma_form(op)?;
    let (x, y, z) = match form.order {
        132 => (dst, src3, src2),
        213 => (src2, dst, src3),
        _ => (src2, src3, dst),
    };
    let subtracts = |i: usize| match form.subtract {
        Subtract::None => false,
        Subtract::All => true,
        Subtract::Even => i.is_multiple_of(2),
        Subtract::Odd => i % 2 == 1,
    };
    let mut out = dst;
    let mut flags = Flags::NONE;
    if form.double {
        for i in 0..if form.scalar { 1 } else { 2 } {
            let (v, fl) =
                fma_element::<B64>(x[i], y[i], z[i], form.negate_product, subtracts(i), env);
            out[i] = v;
            flags |= fl;
        }
    } else {
        for i in 0..if form.scalar { 1 } else { 4 } {
            let (v, fl) = fma_element::<B32>(
                u64::from(dword_lane(x, i)),
                u64::from(dword_lane(y, i)),
                u64::from(dword_lane(z, i)),
                form.negate_product,
                subtracts(i),
                env,
            );
            let shift = 32 * (i % 2);
            out[i / 2] = (out[i / 2] & !(0xffff_ffffu64 << shift)) | (v << shift);
            flags |= fl;
        }
    }
    Some((out, flags))
}

/// One element of an FMA: `±(x * y) ± z`, rounded once.
///
/// The arithmetic is [`binary::fma`]'s; what is x86's is the NaN rule. The
/// *Intel SDM* volume 1 table 14-17 ("FMA Numeric Behavior") names the
/// operands `x * y + z` in the order of the multiplication, not of the
/// encoding, and returns the first NaN of `x`, `y`, `z`, quieted — with
/// invalid raised for any signaling one. Two consequences need care:
///
/// - A negation is applied only to an operand that is not a NaN, so
///   `VFNMADD` of a NaN returns that NaN and not its sign-flipped twin.
/// - `inf * 0 + z` with `z` a quiet NaN is `Q(z)` with **no** invalid: the
///   table's NaN rows precede its `inf * 0` rows, and its comment for a NaN
///   `z` raises invalid only for a signaling one. IEEE 754-2019 §7.2 leaves
///   that case to the implementation; `float`'s own `fma` raises invalid,
///   which is the RISC-V and ARM answer and not this one.
fn fma_element<F: rsemu_float::Format>(
    x: u64,
    y: u64,
    z: u64,
    negate_product: bool,
    negate_addend: bool,
    env: Env,
) -> (u64, Flags) {
    let is_nan = |v: u64| v & F::INF == F::INF && v & F::SIG_MASK != 0;
    let is_inf = |v: u64| v & !F::SIGN == F::INF;
    let is_zero = |v: u64| {
        let magnitude = v & !F::SIGN;
        magnitude == 0 || (magnitude < 1 << F::SIG_BITS && env.subnormal_inputs.flushes())
    };
    let zero_times_inf = (is_inf(x) && is_zero(y)) || (is_zero(x) && is_inf(y));
    if zero_times_inf && is_nan(z) && !is_nan(x) && !is_nan(y) {
        let flags = if z & F::QUIET == 0 {
            Flags::INVALID
        } else {
            Flags::NONE
        };
        return (z | F::QUIET, flags);
    }
    let x = if negate_product && !is_nan(x) {
        x ^ F::SIGN
    } else {
        x
    };
    let z = if negate_addend && !is_nan(z) {
        z ^ F::SIGN
    } else {
        z
    };
    binary::fma::<F>(x, y, z, env)
}

/// `RCPPS`, `RCPSS`, `RSQRTPS` and `RSQRTSS` on one 128-bit lane.
///
/// The scalar forms replace the low lane and keep the other three, as
/// every `SS` operation does. No `MXCSR` flag and no `#XM`: these raise no
/// SIMD floating-point exception at all, a signalling NaN included.
pub(super) fn approximate(op: Op, dst: [u64; 2], src: [u64; 2]) -> [u64; 2] {
    let kernel = if matches!(op, Op::RCPPS | Op::RCPSS) {
        approx_reciprocal
    } else {
        approx_reciprocal_sqrt
    };
    let scalar = matches!(op, Op::RCPSS | Op::RSQRTSS);
    let mut out = dst;
    for i in 0..if scalar { 1 } else { 4 } {
        let shift = 32 * (i % 2);
        let v = u64::from(kernel(dword_lane(src, i)));
        out[i / 2] = (out[i / 2] & !(0xffff_ffffu64 << shift)) | (v << shift);
    }
    out
}

/// The same-width packed conversions between integer and floating-point
/// lanes — `CVTDQ2PS`, `CVTPS2DQ` and `CVTTPS2DQ` — on one 128-bit lane.
///
/// Each lane is the scalar conversion, through the same `float` routine
/// and the same environment, so `MXCSR.RC`, the truncating form, the
/// integer indefinite `0x8000_0000` for a NaN or an out-of-range value, and
/// the exception flags all come with it.
pub(super) fn convert_dwords(op: Op, src: [u64; 2], env: Env) -> ([u64; 2], Flags) {
    let mut flags = Flags::NONE;
    let mut out = [0u32; 4];
    let env = if op == Op::CVTTPS2DQ {
        env.round(Round::TowardZero)
    } else {
        env
    };
    for (i, o) in out.iter_mut().enumerate() {
        let (v, fl) = if op == Op::CVTDQ2PS {
            let lane = i64::from(dword_lane(src, i) as i32);
            binary::from_signed::<B32>(lane, 32, env)
        } else {
            let (v, fl) = binary::to_signed::<B32>(u64::from(dword_lane(src, i)), 32, env);
            (v as u64, fl)
        };
        flags |= fl;
        *o = v as u32;
    }
    (of_dwords(out), flags)
}

/// The widening conversions, `CVTPS2PD` and `CVTDQ2PD`: `n` singles or
/// doublewords from the low end of `src`, as doubles. Two from a legacy or
/// `VEX.128` encoding, four from a `VEX.256` one. Every 32-bit integer and
/// every single is exact as a double, so only a NaN or a subnormal input
/// raises anything.
pub(super) fn widen_to_doubles(op: Op, src: [u64; 2], n: usize, env: Env) -> ([u64; 4], Flags) {
    let mut out = [0u64; 4];
    let mut flags = Flags::NONE;
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let lane = dword_lane(src, i);
        let (v, fl) = if op == Op::CVTDQ2PD {
            binary::from_signed::<B64>(i64::from(lane as i32), 32, env)
        } else {
            binary::convert::<B32, B64>(u64::from(lane), env)
        };
        flags |= fl;
        *o = v;
    }
    (out, flags)
}

/// The narrowing conversions, `CVTPD2PS`, `CVTPD2DQ` and `CVTTPD2DQ`: `n`
/// doubles as singles or doublewords, packed into the low end of the result
/// with the rest zero.
pub(super) fn narrow_doubles(op: Op, src: [u64; 4], n: usize, env: Env) -> ([u64; 2], Flags) {
    let env = if op == Op::CVTTPD2DQ {
        env.round(Round::TowardZero)
    } else {
        env
    };
    let mut out = [0u32; 4];
    let mut flags = Flags::NONE;
    for (i, o) in out.iter_mut().enumerate().take(n) {
        let (v, fl) = if op == Op::CVTPD2PS {
            binary::convert::<B64, B32>(src[i], env)
        } else {
            let (v, fl) = binary::to_signed::<B64>(src[i], 32, env);
            (v as u64, fl)
        };
        flags |= fl;
        *o = v as u32;
    }
    (of_dwords(out), flags)
}

/// `RCPPS`/`RCPSS` on one single-precision lane.
///
/// The architecture specifies only a bound — a relative error of at most
/// `1.5 × 2^-12` (*Intel SDM* volume 2, `RCPPS`) — and real parts differ in
/// the low bits, so there is no one answer to reproduce. This returns the
/// **correctly rounded** reciprocal, to nearest: it is inside the bound on
/// every input (its error is at most `2^-24`), it is bit-reproducible on
/// every host because it is [`binary::div`] and not host arithmetic, and it
/// is the answer a part with a better table would converge on. A guest that
/// compares an approximation against one recorded on particular silicon
/// will see different low bits; one that refines with a Newton step, which is
/// what the instruction is for, will not notice.
///
/// The special cases are the manual's, not the IEEE quotient's where the two
/// differ: `MXCSR.RC` is ignored, a denormal operand is a zero of its sign
/// whatever `DAZ` says (so the result is an infinity), a tiny result is a
/// zero of the operand's sign whatever `FTZ` says, `±inf` gives `±0`, a NaN
/// comes back quieted, and nothing is raised — the flags `div` reports are
/// discarded, which is what "no SIMD floating-point exceptions" means.
pub(super) fn approx_reciprocal(x: u32) -> u32 {
    let env = Env::X86_SSE.daz(true).ftz(true);
    let (v, _) = binary::div::<B32>(0x3f80_0000, u64::from(x), env);
    v as u32
}

/// `RSQRTPS`/`RSQRTSS` on one single-precision lane: the correctly rounded
/// `1 / sqrt(x)`, for the reasons [`approx_reciprocal`] gives.
///
/// Computed in exact integer arithmetic rather than as a square root followed
/// by a division, because two roundings are not one: the quotient of a
/// rounded root can land on the wrong side of a midpoint. Here `x = m · 2^e`
/// with an even `e`, so `1/sqrt(x) = 2^(-e/2) · sqrt(2^80 / m) · 2^-40`, and
/// `floor(sqrt(floor(2^80 / m)))` is `floor(sqrt(2^80 / m))` exactly — a 28-
/// or 29-bit integer with a sticky bit for whatever either step discarded,
/// rounded once to 24 bits. The result is always a normal number: the
/// smallest positive normal gives `2^63` and the largest about `2^-64`, so
/// there is no overflow and no underflow to handle.
///
/// Special cases, from the instruction's page: `±0` and a denormal of either
/// sign (treated as a zero whatever `DAZ` says) give an infinity of the same
/// sign, `+inf` gives `+0`, anything else negative gives the QNaN
/// floating-point indefinite `0xffc0_0000`, a NaN comes back quieted, and
/// nothing is raised.
pub(super) fn approx_reciprocal_sqrt(x: u32) -> u32 {
    const SIGN: u32 = 0x8000_0000;
    const INF: u32 = 0x7f80_0000;
    const QUIET: u32 = 0x0040_0000;
    const INDEFINITE: u32 = 0xffc0_0000;
    let sign = x & SIGN;
    let field = (x >> 23) & 0xff;
    let frac = x & 0x007f_ffff;
    if field == 0xff && frac != 0 {
        return x | QUIET;
    }
    if field == 0 {
        return sign | INF;
    }
    if sign != 0 {
        return INDEFINITE;
    }
    if field == 0xff {
        return 0;
    }
    let mut m = u128::from(frac | 0x0080_0000);
    let mut e = field as i32 - 150;
    if e & 1 != 0 {
        m <<= 1;
        e -= 1;
    }
    let n = (1u128 << 80) / m;
    let q = n.isqrt();
    let sticky = !(1u128 << 80).is_multiple_of(m) || q * q != n;
    // `q` is in `(2^27.5, 2^28.5]`, so four or five bits are rounded away.
    let shift = 128 - q.leading_zeros() - 24;
    let mut keep = (q >> shift) as u32;
    let rest = q & ((1u128 << shift) - 1);
    let half = 1u128 << (shift - 1);
    if rest > half || (rest == half && (sticky || keep & 1 != 0)) {
        keep += 1;
    }
    let mut shift = shift as i32;
    if keep == 1 << 24 {
        keep >>= 1;
        shift += 1;
    }
    // `keep · 2^(shift - 40 - e/2)`, whose leading bit is 23 places up.
    let field = (shift - 40 - e / 2 + 23 + 127) as u32;
    (field << 23) | (keep & 0x007f_ffff)
}

/// Byte lane `i` of a 128-bit value, numbered from the least significant.
#[inline]
fn byte_lane(v: [u64; 2], i: usize) -> u8 {
    (v[i / 8] >> (8 * (i % 8))) as u8
}

/// Word lane `i`.
#[inline]
fn word_lane(v: [u64; 2], i: usize) -> u16 {
    (v[i / 4] >> (16 * (i % 4))) as u16
}

/// Doubleword lane `i`.
#[inline]
fn dword_lane(v: [u64; 2], i: usize) -> u32 {
    (v[i / 2] >> (32 * (i % 2))) as u32
}

/// Build a value from sixteen byte lanes.
fn of_bytes(l: [u8; 16]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, b) in l.into_iter().enumerate() {
        out[i / 8] |= u64::from(b) << (8 * (i % 8));
    }
    out
}

/// Build a value from eight word lanes.
fn of_words(l: [u16; 8]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, w) in l.into_iter().enumerate() {
        out[i / 4] |= u64::from(w) << (16 * (i % 4));
    }
    out
}

/// Build a value from four doubleword lanes.
fn of_dwords(l: [u32; 4]) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (i, d) in l.into_iter().enumerate() {
        out[i / 2] |= u64::from(d) << (32 * (i % 2));
    }
    out
}

/// Apply `f` to each of the sixteen byte lanes of two operands.
fn map_bytes(a: [u64; 2], b: [u64; 2], f: impl Fn(u8, u8) -> u8) -> [u64; 2] {
    let mut out = [0u8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(byte_lane(a, i), byte_lane(b, i));
    }
    of_bytes(out)
}

/// Apply `f` to each of the eight word lanes.
fn map_words(a: [u64; 2], b: [u64; 2], f: impl Fn(u16, u16) -> u16) -> [u64; 2] {
    let mut out = [0u16; 8];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(word_lane(a, i), word_lane(b, i));
    }
    of_words(out)
}

/// Apply `f` to each of the four doubleword lanes.
fn map_dwords(a: [u64; 2], b: [u64; 2], f: impl Fn(u32, u32) -> u32) -> [u64; 2] {
    let mut out = [0u32; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(dword_lane(a, i), dword_lane(b, i));
    }
    of_dwords(out)
}

/// Apply `f` to each of the two quadword lanes.
fn map_qwords(a: [u64; 2], b: [u64; 2], f: impl Fn(u64, u64) -> u64) -> [u64; 2] {
    [f(a[0], b[0]), f(a[1], b[1])]
}

/// Whether this operation takes a shift **count** rather than a second vector.
///
/// The distinction matters twice over: the count comes from the source's low
/// quadword rather than lane by lane, and a count at or past the lane's width
/// is defined — zero for a logical shift, the sign for an arithmetic one —
/// rather than being the host's undefined behaviour.
pub(super) fn is_shift(op: Op) -> bool {
    matches!(
        op,
        Op::PSRLW
            | Op::PSRLD
            | Op::PSRLQ
            | Op::PSRAW
            | Op::PSRAD
            | Op::PSLLW
            | Op::PSLLD
            | Op::PSLLQ
            | Op::PSRLDQ
            | Op::PSLLDQ
    )
}

/// The packed shifts, by a count taken from an immediate or from a register.
///
/// `count` is the whole 64-bit quantity the architecture defines it as, which
/// is why it is a `u64` and not the five bits a host shift would take: *Intel
/// SDM* volume 2 says a count greater than the operand width produces zero
/// (or, for `PSRAW`/`PSRAD`, a lane of sign bits), and a count of 300 has to
/// reach that rule rather than wrap into a shift of 44.
pub(super) fn shift_lanes(op: Op, v: [u64; 2], count: u64) -> [u64; 2] {
    // A logical shift by the width or more clears the lane. Named once so the
    // four widths cannot disagree about it.
    let zero = [0u64; 2];
    match op {
        Op::PSRLW => {
            if count >= 16 {
                zero
            } else {
                map_words(v, v, |a, _| a >> count)
            }
        }
        Op::PSLLW => {
            if count >= 16 {
                zero
            } else {
                map_words(v, v, |a, _| a << count)
            }
        }
        // An arithmetic shift saturates its count instead: shifting a signed
        // lane right by more than its width leaves a lane of sign bits, which
        // is the same answer a shift by width-1 gives.
        Op::PSRAW => {
            let c = if count > 15 { 15 } else { count as u32 };
            map_words(v, v, |a, _| ((a as i16) >> c) as u16)
        }
        Op::PSRLD => {
            if count >= 32 {
                zero
            } else {
                map_dwords(v, v, |a, _| a >> count)
            }
        }
        Op::PSLLD => {
            if count >= 32 {
                zero
            } else {
                map_dwords(v, v, |a, _| a << count)
            }
        }
        Op::PSRAD => {
            let c = if count > 31 { 31 } else { count as u32 };
            map_dwords(v, v, |a, _| ((a as i32) >> c) as u32)
        }
        Op::PSRLQ => {
            if count >= 64 {
                zero
            } else {
                map_qwords(v, v, |a, _| a >> count)
            }
        }
        Op::PSLLQ => {
            if count >= 64 {
                zero
            } else {
                map_qwords(v, v, |a, _| a << count)
            }
        }
        // The two that shift the whole register by whole **bytes**. Neither
        // has an MMX form, because there is no 64-bit register for a shift to
        // cross a quadword boundary in.
        Op::PSRLDQ => {
            let n = count as usize;
            let mut out = [0u8; 16];
            for (i, o) in out.iter_mut().enumerate() {
                if i + n < 16 {
                    *o = byte_lane(v, i + n);
                }
            }
            of_bytes(out)
        }
        _ => {
            debug_assert_eq!(op, Op::PSLLDQ, "is_shift admitted something with no arm");
            let n = count as usize;
            let mut out = [0u8; 16];
            for (i, o) in out.iter_mut().enumerate() {
                if i >= n {
                    *o = byte_lane(v, i - n);
                }
            }
            of_bytes(out)
        }
    }
}

/// Every packed-integer operation that combines two 128-bit values.
///
/// `imm` is the third operand where there is one and is ignored otherwise. The
/// saturating forms are written with Rust's `saturating_*`, which is exactly
/// the architecture's rule at each width — clamp to the lane type's range —
/// and the wrapping forms with `wrapping_*`, because guest arithmetic wraps by
/// definition (CLAUDE.md, "Arithmetic").
#[allow(clippy::too_many_lines)]
pub(super) fn packed(op: Op, dst: [u64; 2], src: [u64; 2], imm: u8) -> [u64; 2] {
    match op {
        // -- Addition and subtraction ------------------------------------
        Op::PADDB => map_bytes(dst, src, u8::wrapping_add),
        Op::PADDW => map_words(dst, src, u16::wrapping_add),
        Op::PADDD => map_dwords(dst, src, u32::wrapping_add),
        Op::PADDQ => map_qwords(dst, src, u64::wrapping_add),
        Op::PSUBB => map_bytes(dst, src, u8::wrapping_sub),
        Op::PSUBW => map_words(dst, src, u16::wrapping_sub),
        Op::PSUBD => map_dwords(dst, src, u32::wrapping_sub),
        Op::PSUBQ => map_qwords(dst, src, u64::wrapping_sub),
        Op::PADDSB => map_bytes(dst, src, |a, b| (a as i8).saturating_add(b as i8) as u8),
        Op::PADDSW => map_words(dst, src, |a, b| (a as i16).saturating_add(b as i16) as u16),
        Op::PADDUSB => map_bytes(dst, src, u8::saturating_add),
        Op::PADDUSW => map_words(dst, src, u16::saturating_add),
        Op::PSUBSB => map_bytes(dst, src, |a, b| (a as i8).saturating_sub(b as i8) as u8),
        Op::PSUBSW => map_words(dst, src, |a, b| (a as i16).saturating_sub(b as i16) as u16),
        Op::PSUBUSB => map_bytes(dst, src, u8::saturating_sub),
        Op::PSUBUSW => map_words(dst, src, u16::saturating_sub),

        // -- Comparison: a lane of ones or a lane of zeros ---------------
        Op::PCMPEQB => map_bytes(dst, src, |a, b| if a == b { 0xff } else { 0 }),
        Op::PCMPEQW => map_words(dst, src, |a, b| if a == b { 0xffff } else { 0 }),
        Op::PCMPEQD => map_dwords(dst, src, |a, b| if a == b { 0xffff_ffff } else { 0 }),
        Op::PCMPGTB => map_bytes(
            dst,
            src,
            |a, b| {
                if (a as i8) > (b as i8) { 0xff } else { 0 }
            },
        ),
        Op::PCMPGTW => map_words(
            dst,
            src,
            |a, b| {
                if (a as i16) > (b as i16) { 0xffff } else { 0 }
            },
        ),
        Op::PCMPGTD => map_dwords(dst, src, |a, b| {
            if (a as i32) > (b as i32) {
                0xffff_ffff
            } else {
                0
            }
        }),

        // -- Minimum, maximum and average --------------------------------
        //
        // SSE2 has exactly these four: unsigned bytes and signed words. The
        // other six combinations arrived with SSE4.1 and are deliberately
        // absent, because a part that answers them without setting the
        // `CPUID` bit is lying about what it is.
        Op::PMINUB => map_bytes(dst, src, ::core::cmp::min),
        Op::PMAXUB => map_bytes(dst, src, ::core::cmp::max),
        Op::PMINSW => map_words(dst, src, |a, b| (a as i16).min(b as i16) as u16),
        Op::PMAXSW => map_words(dst, src, |a, b| (a as i16).max(b as i16) as u16),
        // Rounded **up**, which is why the sum is computed one bit wider: the
        // `+1` is what distinguishes an average from a shifted sum.
        Op::PAVGB => map_bytes(dst, src, |a, b| {
            ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
        }),
        Op::PAVGW => map_words(dst, src, |a, b| {
            ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
        }),

        // -- Multiplication ----------------------------------------------
        Op::PMULLW => map_words(dst, src, u16::wrapping_mul),
        Op::PMULHW => map_words(dst, src, |a, b| {
            ((i32::from(a as i16) * i32::from(b as i16)) >> 16) as u16
        }),
        Op::PMULHUW => map_words(dst, src, |a, b| {
            ((u32::from(a) * u32::from(b)) >> 16) as u16
        }),
        // The *even* doublewords only, widened into the quadword lanes. The
        // odd ones are not read at all, which is what makes this the
        // instruction a wide multiply is built out of.
        Op::PMULUDQ => [
            u64::from(dword_lane(dst, 0)) * u64::from(dword_lane(src, 0)),
            u64::from(dword_lane(dst, 2)) * u64::from(dword_lane(src, 2)),
        ],
        // Signed 16x16 products summed in adjacent pairs into a doubleword.
        // The sum wraps rather than saturating, and the one case that reaches
        // the wrap — two products of `0x8000 * 0x8000` — is defined to give
        // `0x8000_0000`, which is what a wrapping `i32` add produces.
        Op::PMADDWD => {
            let mut out = [0u32; 4];
            for (i, o) in out.iter_mut().enumerate() {
                let lo = i32::from(word_lane(dst, 2 * i) as i16)
                    * i32::from(word_lane(src, 2 * i) as i16);
                let hi = i32::from(word_lane(dst, 2 * i + 1) as i16)
                    * i32::from(word_lane(src, 2 * i + 1) as i16);
                *o = lo.wrapping_add(hi) as u32;
            }
            of_dwords(out)
        }
        // The sum of eight absolute byte differences, one per quadword half,
        // landing in that half's low word with the rest cleared.
        Op::PSADBW => {
            let mut out = [0u64; 2];
            for (half, o) in out.iter_mut().enumerate() {
                let mut sum = 0u64;
                for i in 0..8 {
                    let a = byte_lane(dst, half * 8 + i);
                    let b = byte_lane(src, half * 8 + i);
                    sum += u64::from(a.abs_diff(b));
                }
                *o = sum;
            }
            out
        }

        // -- Packing, with saturation ------------------------------------
        //
        // The destination supplies the low half of the result and the source
        // the high half, in all three. Getting that order backwards is the
        // classic mistake, and it is why each is written as one pass over the
        // concatenation rather than as two loops.
        Op::PACKSSWB => {
            let mut out = [0u8; 16];
            for (i, o) in out.iter_mut().enumerate() {
                let w = if i < 8 {
                    word_lane(dst, i)
                } else {
                    word_lane(src, i - 8)
                };
                *o = (w as i16).clamp(-128, 127) as i8 as u8;
            }
            of_bytes(out)
        }
        Op::PACKUSWB => {
            let mut out = [0u8; 16];
            for (i, o) in out.iter_mut().enumerate() {
                let w = if i < 8 {
                    word_lane(dst, i)
                } else {
                    word_lane(src, i - 8)
                };
                // A *signed* source saturated to an unsigned byte: negative
                // becomes zero, and anything past 255 becomes 255.
                *o = (w as i16).clamp(0, 255) as u8;
            }
            of_bytes(out)
        }
        Op::PACKSSDW => {
            let mut out = [0u16; 8];
            for (i, o) in out.iter_mut().enumerate() {
                let d = if i < 4 {
                    dword_lane(dst, i)
                } else {
                    dword_lane(src, i - 4)
                };
                *o = (d as i32).clamp(-32768, 32767) as i16 as u16;
            }
            of_words(out)
        }

        // -- Interleaving -------------------------------------------------
        Op::PUNPCKLBW | Op::PUNPCKHBW => {
            let base = if op == Op::PUNPCKLBW { 0 } else { 8 };
            let mut out = [0u8; 16];
            for (i, o) in out.iter_mut().enumerate() {
                let lane = base + i / 2;
                *o = if i % 2 == 0 {
                    byte_lane(dst, lane)
                } else {
                    byte_lane(src, lane)
                };
            }
            of_bytes(out)
        }
        Op::PUNPCKLWD | Op::PUNPCKHWD => {
            let base = if op == Op::PUNPCKLWD { 0 } else { 4 };
            let mut out = [0u16; 8];
            for (i, o) in out.iter_mut().enumerate() {
                let lane = base + i / 2;
                *o = if i % 2 == 0 {
                    word_lane(dst, lane)
                } else {
                    word_lane(src, lane)
                };
            }
            of_words(out)
        }
        Op::PUNPCKLDQ | Op::PUNPCKHDQ => {
            let base = if op == Op::PUNPCKLDQ { 0 } else { 2 };
            let mut out = [0u32; 4];
            for (i, o) in out.iter_mut().enumerate() {
                let lane = base + i / 2;
                *o = if i % 2 == 0 {
                    dword_lane(dst, lane)
                } else {
                    dword_lane(src, lane)
                };
            }
            of_dwords(out)
        }
        Op::PUNPCKLQDQ => [dst[0], src[0]],
        Op::PUNPCKHQDQ => [dst[1], src[1]],

        // -- Permutation under an immediate --------------------------------
        Op::PSHUFD => {
            let mut out = [0u32; 4];
            for (i, o) in out.iter_mut().enumerate() {
                *o = dword_lane(src, ((imm >> (2 * i)) & 3) as usize);
            }
            of_dwords(out)
        }
        // The half not named is *copied*, not zeroed — which is the whole
        // reason two instructions exist where one shuffle of eight words
        // would have done.
        Op::PSHUFLW => {
            let mut out = [0u16; 8];
            for (i, o) in out.iter_mut().enumerate() {
                *o = if i < 4 {
                    word_lane(src, ((imm >> (2 * i)) & 3) as usize)
                } else {
                    word_lane(src, i)
                };
            }
            of_words(out)
        }
        // The wildcard is `PSHUFHW` and nothing else, which a debug build
        // asserts: a packed-integer operation added to `is_sse2_packed_int`
        // and forgotten here would otherwise become a word shuffle silently.
        _ => {
            debug_assert_eq!(op, Op::PSHUFHW, "a packed-integer operation has no arm");
            let mut out = [0u16; 8];
            for (i, o) in out.iter_mut().enumerate() {
                *o = if i < 4 {
                    word_lane(src, i)
                } else {
                    word_lane(src, 4 + ((imm >> (2 * (i - 4))) & 3) as usize)
                };
            }
            of_words(out)
        }
    }
}

#[cfg(test)]
mod tests;
