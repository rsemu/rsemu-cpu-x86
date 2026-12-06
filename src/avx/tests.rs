use super::*;
use crate::cpu::x86::isa::{self, Grp, Insn};

/// Every row with a VEX form, from every table that has one — the
/// group members rather than the group's primary row, which only says
/// which table to look in.
fn vex_rows() -> impl Iterator<Item = Insn> {
    let tables: [&[Insn]; 10] = [
        &isa::TABLE_0F,
        &isa::TABLE_0F_66,
        &isa::TABLE_0F_F3,
        &isa::TABLE_0F_F2,
        &isa::TABLE_0F38_66,
        &isa::TABLE_0F3A_66,
        &isa::GROUP12,
        &isa::GROUP13,
        &isa::GROUP14,
        &isa::GROUP15,
    ];
    tables
        .into_iter()
        .flat_map(|t| t.iter().copied())
        .filter(|i| i.vex.exists() && !matches!(i.vex.form, VexForm::Alt(_)))
        .filter(|i| matches!(i.group, Grp::None | Grp::ModAlt))
        // BMI2's `SHLX` shares the `66 0F38` column and is `bmi`'s.
        .filter(|i| !i.op.is_bmi())
}

#[test]
fn every_vex_row_reaches_an_executor() {
    // `Exec::vex_instruction` dispatches the rows below by name and sends
    // everything else to `lane_op`; a row that is neither would execute
    // as `#UD` on a part that has it. This is the list the dispatcher's
    // named arms cover, and the test fails for a row in neither.
    let named = [
        Op::MOVUPS,
        Op::MOVUPD,
        Op::MOVDQU,
        Op::MOVAPS,
        Op::MOVAPD,
        Op::MOVDQA,
        Op::LDDQU,
        Op::MOVNTPS,
        Op::MOVNTPD,
        Op::MOVNTDQ,
        Op::MOVNTDQA,
        Op::MOVSS,
        Op::MOVSD,
        Op::MOVLPS,
        Op::MOVLPD,
        Op::MOVHPS,
        Op::MOVHPD,
        Op::MOVMSKPS,
        Op::MOVMSKPD,
        Op::PTEST,
        Op::VTESTPS,
        Op::VTESTPD,
        Op::CVTPS2PD,
        Op::CVTDQ2PD,
        Op::CVTPD2PS,
        Op::CVTPD2DQ,
        Op::CVTTPD2DQ,
        Op::VBROADCASTSS,
        Op::VBROADCASTSD,
        Op::VBROADCASTF128,
        Op::VINSERTF128,
        Op::VEXTRACTF128,
        Op::VPERM2F128,
        Op::VPERMILPS,
        Op::VPERMILPD,
        Op::VMASKMOVPS,
        Op::VMASKMOVPD,
        Op::MOVD,
        Op::MOVQ,
        Op::UCOMISS,
        Op::COMISS,
        Op::UCOMISD,
        Op::COMISD,
        Op::CVTSI2SS,
        Op::CVTSI2SD,
        Op::CVTSS2SI,
        Op::CVTTSS2SI,
        Op::CVTSD2SI,
        Op::CVTTSD2SI,
        Op::CVTSS2SD,
        Op::CVTSD2SS,
        Op::PEXTRB,
        Op::PEXTRW,
        Op::PEXTRD,
        Op::EXTRACTPS,
        Op::PINSRB,
        Op::PINSRW,
        Op::PINSRD,
        Op::INSERTPS,
        Op::PMOVMSKB,
        Op::MASKMOVDQU,
        Op::PCMPESTRI,
        Op::PCMPESTRM,
        Op::PCMPISTRI,
        Op::PCMPISTRM,
        Op::LDMXCSR,
        Op::STMXCSR,
        Op::VBROADCASTI128,
        Op::VPBROADCASTB,
        Op::VPBROADCASTW,
        Op::VPBROADCASTD,
        Op::VPBROADCASTQ,
        Op::VINSERTI128,
        Op::VEXTRACTI128,
        Op::VPERM2I128,
        Op::VPERMD,
        Op::VPERMPS,
        Op::VPERMQ,
        Op::VPERMPD,
        Op::VPMASKMOVD,
        Op::VPGATHERDD,
        Op::VPGATHERQD,
        Op::VGATHERDPS,
        Op::VGATHERQPS,
        Op::VCVTPH2PS,
        Op::VCVTPS2PH,
    ];
    let zero = [0u64; 2];
    let mut lane_wise = 0;
    for row in vex_rows() {
        if named.contains(&row.op) || row.vex.form == VexForm::Ndd {
            continue;
        }
        assert!(
            lane_op(row.op, zero, zero, 0, zero, Env::X86_SSE).is_some(),
            "{:?} has a VEX form and no executor",
            row.op
        );
        lane_wise += 1;
    }
    assert!(
        lane_wise > 150,
        "the lane-wise path is most of AVX: {lane_wise}"
    );
}

#[test]
fn fma_form_matches_every_mnemonic() {
    use crate::cpu::x86::fpexec::{Subtract, fma_form};
    // The position arithmetic in `fma_form` against the names it decodes.
    let mut seen = 0;
    for &op in Op::ALL {
        let form = fma_form(op);
        if op.extension() != Some(Extension::Fma) {
            assert_eq!(form, None, "{op:?}");
            continue;
        }
        seen += 1;
        let form = form.unwrap();
        let name = op.mnemonic();
        let (kind, rest) = [
            "vfmaddsub",
            "vfmsubadd",
            "vfnmadd",
            "vfnmsub",
            "vfmadd",
            "vfmsub",
        ]
        .iter()
        .find_map(|k| name.strip_prefix(k).map(|r| (*k, r)))
        .unwrap();
        assert_eq!(rest[..3].parse::<u16>().unwrap(), form.order, "{name}");
        assert_eq!(&rest[3..4] == "s", form.scalar, "{name}");
        assert_eq!(&rest[4..] == "d", form.double, "{name}");
        assert_eq!(kind.starts_with("vfn"), form.negate_product, "{name}");
        let subtract = match kind {
            "vfmaddsub" => Subtract::Even,
            "vfmsubadd" => Subtract::Odd,
            "vfmsub" | "vfnmsub" => Subtract::All,
            _ => Subtract::None,
        };
        assert_eq!(subtract, form.subtract, "{name}");
    }
    assert_eq!(seen, 60);
}

#[test]
fn the_lane_immediate_steps_through_the_byte_only_where_it_must() {
    assert_eq!(lane_imm(Op::SHUFPD, 0b1110, 1), 0b11);
    assert_eq!(lane_imm(Op::BLENDPD, 0b1110, 1), 0b11);
    assert_eq!(lane_imm(Op::BLENDPS, 0xa5, 1), 0x0a);
    assert_eq!(lane_imm(Op::SHUFPS, 0xa5, 1), 0xa5);
    assert_eq!(lane_imm(Op::CMPPS, 0x1f, 1), 0x1f);
    assert_eq!(lane_imm(Op::VPBLENDD, 0xa5, 1), 0x0a);
    assert_eq!(lane_imm(Op::MPSADBW, 0b101_011, 1), 0b101);
}

#[test]
fn a_vex_128_lane_is_the_legacy_kernel() {
    // The same kernel answers both encodings: `lane_op` on one lane is
    // the legacy arithmetic, bit for bit.
    let env = Env::X86_SSE;
    let a = [0x4000_0000_3f80_0000, 0x4080_0000_4040_0000];
    let b = [0x3f80_0000_3f80_0000, 0x3f80_0000_3f80_0000];
    assert_eq!(
        lane_op(Op::ADDPS, a, b, 0, [0; 2], env),
        Some(arith(Op::ADDPS, a, b, env))
    );
    // Except that a VEX compare reads five bits of predicate where the
    // legacy one reads three: 13 is GE_OS, where 5 would be NLT_US.
    // 1 >= 1 and 1 >= 2 in the low quadword; 1 >= 3, 1 >= 4 above.
    let (out, _) = lane_op(Op::CMPPS, b, a, 13, [0; 2], env).unwrap();
    assert_eq!(out, [0xffff_ffff, 0]);
}
