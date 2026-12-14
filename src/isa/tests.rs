use super::*;
use alloc::vec::Vec;

/// Decode from a slice, the way the disassembler does.
fn decode_bytes(bytes: &[u8]) -> Fields {
    let mut at = 0usize;
    decode_stream(&mut || {
        let b = bytes.get(at).copied();
        at += 1;
        b
    })
}

#[test]
fn every_opcode_is_described_exactly_once() {
    // The table initialiser fills with NOP; an omission would decode as
    // something harmless-looking rather than fail, which is the worst kind
    // of silence.
    let missing: Vec<usize> = (0..256).filter(|i| !LISTED[*i]).collect();
    assert!(missing.is_empty(), "opcodes not described: {missing:02x?}");
}

#[test]
fn mnemonics_are_all_known() {
    // `lower` panics at compile time on an unknown name, so reaching this
    // point already proves the mapping is total; what is checked here is
    // that it is also correct and that nothing is empty.
    assert_eq!(Op::MOV.mnemonic(), "mov");
    assert_eq!(Op::CALLF.mnemonic(), "callf");
    assert_eq!(Op::SETMO.mnemonic(), "setmo");
    for op in Op::ALL {
        assert!(!op.mnemonic().is_empty(), "{op:?} has no mnemonic");
        assert!(!op.summary().is_empty(), "{op:?} has no summary");
    }
}

#[test]
fn every_declared_operation_is_reachable() {
    // An operation nothing decodes to is dead code pretending to be a
    // feature. The group tables count as reachable, and so does the
    // 64-bit column — `MOVSXD`, `REX`, `SYSCALL` and `SYSRET` exist
    // *only* there, which is exactly what makes checking it worth doing.
    let reachable = |op: Op| {
        TABLE.iter().any(|i| i.op == op || i.in_long().op == op)
                || TABLE_386.iter().any(|i| i.op == op || i.in_long().op == op)
                || TABLE_0F.iter().any(|i| i.op == op || i.in_long().op == op)
                || GROUP_ALU.contains(&op)
                || GROUP_SHIFT.contains(&op)
                || GROUP_UNARY8.iter().any(|i| i.op == op)
                || GROUP_MISC.iter().any(|i| i.op == op)
                || GROUP6.iter().any(|i| i.op == op)
                || GROUP7.iter().any(|i| i.op == op)
                || GROUP8.iter().any(|i| i.op == op)
                || GROUP9.iter().any(|i| i.op == op)
                || GROUP15.iter().any(|i| i.op == op)
                || GROUP15_REG.iter().any(|i| i.op == op)
                || GROUP7_XCR.iter().any(|i| i.op == op)
                || GROUP7_RM7.iter().any(|i| i.op == op)
                || GROUP9_REG.iter().any(|i| i.op == op)
                || GROUP9_RDPID.op == op
                || GROUP15_66.iter().any(|i| i.op == op)
                || GROUP15_F3_REG.iter().any(|i| i.op == op)
                || GROUP12.iter().any(|i| i.op == op)
                || GROUP13.iter().any(|i| i.op == op)
                || GROUP14.iter().any(|i| i.op == op)
                || TABLE_0F_66.iter().any(|i| i.op == op)
                || TABLE_0F_F3.iter().any(|i| i.op == op)
                || TABLE_0F_F2.iter().any(|i| i.op == op)
                || TABLE_0F38.iter().any(|i| i.op == op)
                || TABLE_0F38_66
                    .iter()
                    .any(|i| i.op == op || i.vex.w1_op == Some(op))
                || TABLE_0F38_F2.iter().any(|i| i.op == op)
                || TABLE_0F38_F3.iter().any(|i| i.op == op)
                || TABLE_0F3A.iter().any(|i| i.op == op)
                || TABLE_0F3A_66.iter().any(|i| i.op == op)
                || TABLE_0F3A_F2.iter().any(|i| i.op == op)
                || GROUP17.iter().any(|i| i.op == op)
                || X87_MEM.iter().flatten().any(|i| i.op == op)
                || X87_REG.iter().flatten().any(|i| i.op == op)
                // `MOVHLPS` and `MOVLHPS` have no row of their own: they are
                // what `0F 12` and `0F 16` mean when the ModRM *mode* field
                // says a register, and [`resolve_modrm`] is where that is
                // decided.
                || matches!(op, Op::MOVHLPS | Op::MOVLHPS)
                // `VZEROUPPER` and `VZEROALL` are `0F 77`'s VEX encoding,
                // which `VEX.L` divides between them.
                || (matches!(op, Op::VZEROUPPER | Op::VZEROALL)
                    && TABLE_0F[0x77].vex.form == VexForm::Alt(Op::VZEROUPPER))
    };
    for op in Op::ALL {
        assert!(reachable(*op), "{op:?} is declared but unreachable");
    }
}

#[test]
fn groups_resolve_to_the_right_operation() {
    assert_eq!(resolve(decode(0x80), 5).op, Op::SUB);
    assert_eq!(resolve(decode(0x81), 7).op, Op::CMP);
    assert_eq!(resolve(decode(0xd1), 4).op, Op::SHL);
    assert_eq!(resolve(decode(0xd3), 6).op, Op::SETMO);
    assert_eq!(resolve(decode(0xf6), 6).op, Op::DIV);
    assert_eq!(resolve(decode(0xf7), 5).op, Op::IMUL);
    assert_eq!(resolve(decode(0xff), 3).op, Op::CALLF);
    // POP and MOV-immediate ignore the extension entirely.
    assert_eq!(resolve(decode(0x8f), 5).op, Op::POP);
    assert_eq!(resolve(decode(0xc7), 3).op, Op::MOV);
}

#[test]
fn the_unary_group_keeps_its_operand_width() {
    assert_eq!(resolve(decode(0xf6), 0).src, Arg::Ib);
    assert_eq!(resolve(decode(0xf7), 0).src, Arg::Iz);
    assert_eq!(resolve(decode(0xf6), 4).dst, Arg::Eb);
    assert_eq!(resolve(decode(0xf7), 4).dst, Arg::Ev);
}

#[test]
fn prefixes_are_marked_as_such() {
    for op in [0x26, 0x2e, 0x36, 0x3e, 0xf0, 0xf1, 0xf2, 0xf3] {
        assert!(decode(op).is_prefix(), "{op:02x} should be a prefix");
    }
    assert!(!decode(0x90).is_prefix());
}

#[test]
fn modrm_is_required_exactly_where_the_encoding_needs_one() {
    assert!(decode(0x00).needs_modrm()); // ADD Eb,Gb
    assert!(decode(0x8d).needs_modrm()); // LEA Gv,M
    assert!(decode(0xff).needs_modrm()); // group
    assert!(!decode(0x40).needs_modrm()); // INC AX
    assert!(!decode(0xb8).needs_modrm()); // MOV AX,imm16
    assert!(!decode(0xa0).needs_modrm()); // MOV AL,moffs8
}

#[test]
fn operand_widths_follow_the_encoding() {
    assert_eq!(decode(0x00).width_bytes(2), Some(1));
    assert_eq!(decode(0x01).width_bytes(2), Some(2));
    assert_eq!(decode(0xa4).width_bytes(2), Some(1)); // movsb
    assert_eq!(decode(0xa5).width_bytes(2), Some(2)); // movsw
    assert_eq!(decode(0x83).width_bytes(2), Some(2)); // Ev,Ibs
    assert_eq!(decode(0xf4).width_bytes(2), None); // hlt
    // The same rows with a 32-bit operand size.
    assert_eq!(decode(0x01).width_bytes(4), Some(4));
    assert_eq!(decode(0xa5).width_bytes(4), Some(4));
    assert_eq!(decode(0x00).width_bytes(4), Some(1));
}

#[test]
fn the_alias_encodings_are_the_ones_the_hardware_corpus_names() {
    let aliases: Vec<u8> = (0..=255u8)
        .filter(|o| decode(*o).class == Class::Alias)
        .collect();
    let mut want: Vec<u8> = (0x60..=0x6f).collect();
    want.extend([0x82, 0xc0, 0xc1, 0xc8, 0xc9]);
    want.sort_unstable();
    assert_eq!(aliases, want);
}

#[test]
fn ea_clocks_match_the_manual() {
    assert_eq!(ea_clocks(0, 6, false), 6); // disp16
    assert_eq!(ea_clocks(0, 4, false), 5); // [SI]
    assert_eq!(ea_clocks(0, 0, false), 7); // [BX+SI]
    assert_eq!(ea_clocks(0, 1, false), 8); // [BX+DI]
    assert_eq!(ea_clocks(1, 7, false), 9); // [BX+disp8]
    assert_eq!(ea_clocks(2, 3, false), 11); // [BP+DI+disp16]
    assert_eq!(ea_clocks(2, 2, false), 12); // [BP+SI+disp16]
    assert_eq!(ea_clocks(3, 0, false), 0); // register
    assert_eq!(ea_clocks(0, 4, true), 7); // override costs two more
}

#[test]
fn the_decoder_measures_instruction_length() {
    assert_eq!(decode_bytes(&[0x90]).len, 1); // nop
    assert_eq!(decode_bytes(&[0xb8, 0x34, 0x12]).len, 3); // mov ax,1234h
    assert_eq!(decode_bytes(&[0x00, 0x00]).len, 2); // add [bx+si],al
    assert_eq!(decode_bytes(&[0x00, 0x06, 0x34, 0x12]).len, 4); // add [1234h],al
    assert_eq!(decode_bytes(&[0x83, 0x46, 0x10, 0x05]).len, 4); // add [bp+10h],5
    assert_eq!(decode_bytes(&[0xea, 0x00, 0x10, 0x00, 0xf0]).len, 5); // jmpf
    // One segment override, a ModRM with a word displacement, and a word
    // immediate: the longest ordinary 8086 encoding.
    assert_eq!(
        decode_bytes(&[0x26, 0x81, 0x86, 0x34, 0x12, 0x78, 0x56]).len,
        7
    );
}

#[test]
fn prefixes_accumulate_and_the_last_override_wins() {
    let f = decode_bytes(&[0xf3, 0x26, 0x2e, 0xf0, 0xa4]);
    assert_eq!(f.rep, Some(Rep::While));
    assert_eq!(f.seg_override, Some(seg::CS));
    assert!(f.lock);
    assert_eq!(f.insn.op, Op::MOVSB);
    assert_eq!(f.len, 5);
}

#[test]
fn a_truncated_stream_is_reported_rather_than_guessed() {
    let f = decode_bytes(&[0xb8, 0x34]);
    assert!(f.truncated);
    assert_eq!(f.insn.op, Op::MOV);
}

#[test]
fn displacements_are_sign_extended_at_decode_time() {
    // add [bp-1], al — the 8-bit displacement is signed.
    let f = decode_bytes(&[0x00, 0x46, 0xff]);
    assert_eq!(f.disp, -1);
    // 83 /0 ib likewise sign-extends its immediate to a word.
    let f = decode_bytes(&[0x83, 0xc0, 0xfe]);
    assert_eq!(f.imm16(), 0xfffe);
}

#[test]
fn the_direct_address_encoding_is_not_bp_relative() {
    // md=0 rm=6 is a 16-bit direct address in DS, not [BP].
    let rm = ModRm::new(0b00_000_110);
    assert_eq!(rm.disp_bytes(), 2);
    assert_eq!(rm.default_segment(), seg::DS);
    // Every other BP-based form defaults to SS.
    assert_eq!(ModRm::new(0b01_000_110).default_segment(), seg::SS);
    assert_eq!(ModRm::new(0b00_000_010).default_segment(), seg::SS);
    assert_eq!(ModRm::new(0b00_000_011).default_segment(), seg::SS);
    assert_eq!(ModRm::new(0b00_000_000).default_segment(), seg::DS);
}

/// Decode from a slice as a 32-bit protected-mode part does.
fn decode32(bytes: &[u8]) -> Fields {
    let mut at = 0usize;
    decode_stream_as(Gen::I386, Bits::B32, &mut || {
        let b = bytes.get(at).copied();
        at += 1;
        b
    })
}

#[test]
fn the_three_byte_escapes_consume_the_opcode_byte_after_them() {
    // An unassigned row has no ModRM byte, so the length is the escape
    // plus the opcode and nothing more — what matters is that the third
    // byte is read as the opcode and not as the next instruction.
    let f = decode32(&[0x0f, 0x38, 0xff, 0x90]);
    assert_eq!(f.escape, Some(OpMap::M0F38));
    assert!(f.two_byte, "an escape map, not the primary one");
    assert_eq!(f.opcode, 0xff);
    assert_eq!(f.insn.op, Op::UD);
    assert_eq!(f.len, 3);
    let f = decode32(&[0x0f, 0x3a, 0xff, 0x90]);
    assert_eq!(f.escape, Some(OpMap::M0F3A));
    assert_eq!(f.len, 3);
    // The two-byte map is still the two-byte map.
    let f = decode32(&[0x0f, 0xa2]);
    assert_eq!(f.escape, Some(OpMap::M0F));
    assert_eq!(f.insn.op, Op::CPUID);
    assert_eq!(decode32(&[0x90]).escape, None);
    // A stream that ends inside the escape says so.
    assert!(decode32(&[0x0f, 0x38]).truncated);
}

#[test]
fn the_map_lookup_is_the_two_byte_lookup_for_0f() {
    for prefix in [
        Mandatory::None,
        Mandatory::P66,
        Mandatory::PF3,
        Mandatory::PF2,
    ] {
        for opcode in 0..=255u8 {
            assert_eq!(
                decode_map(OpMap::M0F, prefix, opcode),
                decode_0f_as(prefix, opcode)
            );
        }
    }
    // VEX's `mmmmm` names the same three maps, and nothing else.
    assert_eq!(OpMap::from_vex(1), Some(OpMap::M0F));
    assert_eq!(OpMap::from_vex(2), Some(OpMap::M0F38));
    assert_eq!(OpMap::from_vex(3), Some(OpMap::M0F3A));
    assert_eq!(OpMap::from_vex(0), None);
    assert_eq!(OpMap::from_vex(4), None);
}

#[test]
fn every_0f3a_row_takes_an_immediate_byte() {
    // The escape byte is a promise to a length decoder, so a row that
    // broke it would desynchronise every instruction after it.
    for table in [&TABLE_0F3A, &TABLE_0F3A_66, &TABLE_0F3A_F2] {
        for (opcode, insn) in table.iter().enumerate() {
            if insn.op == Op::UD {
                continue;
            }
            let imm: u8 = [insn.dst, insn.src, insn.aux]
                .iter()
                .map(|a| a.immediate_bytes(4, 4))
                .sum();
            assert_eq!(imm, 1, "0F 3A {opcode:02x} ({:?})", insn.op);
        }
    }
    // And no `0F 38` row takes one.
    for table in [&TABLE_0F38, &TABLE_0F38_66, &TABLE_0F38_F2, &TABLE_0F38_F3] {
        for (opcode, insn) in table.iter().enumerate() {
            let imm: u8 = [insn.dst, insn.src, insn.aux]
                .iter()
                .map(|a| a.immediate_bytes(4, 4))
                .sum();
            assert_eq!(imm, 0, "0F 38 {opcode:02x} ({:?})", insn.op);
        }
    }
}

/// Decode from a slice in 64-bit mode.
fn decode64(bytes: &[u8]) -> Fields {
    let mut at = 0usize;
    decode_stream_as(Gen::I386, Bits::B64, &mut || {
        let b = bytes.get(at).copied();
        at += 1;
        b
    })
}

#[test]
fn lock_requires_a_memory_destination_on_a_lockable_instruction() {
    for bytes in [
        &[0xf0, 0x11, 0x08][..],      // adc [rax], ecx
        &[0xf0, 0x83, 0x00, 1],       // add dword [rax], 1
        &[0xf0, 0xf7, 0x18],          // neg dword [rax]
        &[0xf0, 0x0f, 0xba, 0x38, 4], // btc dword [rax], 4
        &[0xf0, 0x0f, 0xc7, 0x08],    // cmpxchg8b [rax]
        &[0xf0, 0x87, 0x08],          // xchg [rax], ecx
    ] {
        assert_ne!(decode64(bytes).insn.op, Op::UD, "{bytes:02x?}");
        assert_ne!(decode32(bytes).insn.op, Op::UD, "{bytes:02x?}");
    }
    for bytes in [
        &[0xf0, 0x13, 0x08][..],      // adc ecx, [rax]
        &[0xf0, 0x83, 0x38, 1],       // cmp dword [rax], 1
        &[0xf0, 0x0f, 0xba, 0x20, 4], // bt dword [rax], 4
        &[0xf0, 0x87, 0xc8],          // xchg eax, ecx
    ] {
        assert_eq!(decode64(bytes).insn.op, Op::UD, "{bytes:02x?}");
        assert_eq!(decode32(bytes).insn.op, Op::UD, "{bytes:02x?}");
    }
}

#[test]
fn unassigned_simd_prefixes_do_not_inherit_the_packed_single_row() {
    for op in [
        0x14, 0x15, 0x28, 0x29, 0x2e, 0x2f, 0x50, 0x54, 0x55, 0x56, 0x57, 0xc6,
    ] {
        for prefix in [Mandatory::PF2, Mandatory::PF3] {
            assert_eq!(decode_0f_as(prefix, op).op, Op::UD, "{prefix:?} {op:02x}");
        }
        for prefix in [Mandatory::None, Mandatory::P66] {
            assert_ne!(decode_0f_as(prefix, op).op, Op::UD, "{prefix:?} {op:02x}");
        }
    }
    assert_eq!(decode64(&[0xf3, 0x0f, 0x16, 0xc1]).insn.op, Op::MOVSHDUP);
    assert_eq!(decode64(&[0xf2, 0x0f, 0x16, 0xc1]).insn.op, Op::UD);
    assert_eq!(decode64(&[0xf2, 0x0f, 0x58, 0xc1]).insn.op, Op::ADDSD);
    assert_eq!(decode64(&[0xf3, 0x0f, 0x58, 0xc1]).insn.op, Op::ADDSS);
}

#[test]
fn the_bmi_rows_share_their_cells_with_the_legacy_ones_by_encoding() {
    // `0F 38 F0`/`F1` are `MOVBE` and, with `F2`, `CRC32`; the cells
    // beside them are BMI's, VEX-only — and neither kind is reachable
    // through the other encoding.
    assert_eq!(decode32(&[0x0f, 0x38, 0xf0, 0x00]).insn.op, Op::MOVBE);
    assert_eq!(decode32(&[0xf2, 0x0f, 0x38, 0xf0, 0xc1]).insn.op, Op::CRC32);
    assert_eq!(decode32(&[0x0f, 0x38, 0xf2, 0xc1]).insn.op, Op::UD);
    assert_eq!(decode32(&[0xf2, 0x0f, 0x38, 0xf6, 0xc1]).insn.op, Op::UD);
    // VEX.NP.0F38 F0 and VEX.F2.0F38 F0: no VEX form.
    assert_eq!(decode32(&[0xc4, 0xe2, 0x78, 0xf0, 0x00]).insn.op, Op::UD);
    assert_eq!(decode32(&[0xc4, 0xe2, 0x7b, 0xf0, 0xc1]).insn.op, Op::UD);
    // The columns, by `pp`: `F7` is four instructions.
    for (pp, op) in [(0, Op::BEXTR), (1, Op::SHLX), (2, Op::SARX), (3, Op::SHRX)] {
        let f = decode32(&[0xc4, 0xe2, 0x70 | pp, 0xf7, 0xc3]);
        assert_eq!((f.insn.op, f.len), (op, 5));
        assert_eq!(f.operands(), [Arg::Gy, Arg::Ey, Arg::By, Arg::None]);
    }
    let f = decode32(&[0xc4, 0xe2, 0x73, 0xf6, 0xc3]);
    assert_eq!(f.insn.op, Op::MULX);
    assert_eq!(f.operands(), [Arg::Gy, Arg::By, Arg::Ey, Arg::None]);
    // Group 17 resolves through `reg`, its destination `vvvv`, and a
    // memory form takes its displacement.
    let f = decode32(&[0xc4, 0xe2, 0x78, 0xf3, 0x1d, 0, 0x10, 0, 0]);
    assert_eq!((f.insn.op, f.len), (Op::BLSI, 9));
    assert_eq!(f.operands(), [Arg::By, Arg::Ey, Arg::None, Arg::None]);
    assert_eq!(decode32(&[0xc4, 0xe2, 0x78, 0xf3, 0xc3]).insn.op, Op::UD);
    // `RORX` takes its immediate; `F3 0F 3A` is nothing.
    let f = decode32(&[0xc4, 0xe3, 0x7b, 0xf0, 0xc3, 0x05]);
    assert_eq!((f.insn.op, f.len, f.imm), (Op::RORX, 6, 5));
    assert_eq!(
        decode32(&[0xc4, 0xe3, 0x7a, 0xf0, 0xc3, 0x05]).insn.op,
        Op::UD
    );
    // `TZCNT` is the `F3` column of `BSF`.
    assert_eq!(decode32(&[0xf3, 0x0f, 0xbc, 0xc1]).insn.op, Op::TZCNT);
    assert_eq!(decode32(&[0x0f, 0xbc, 0xc1]).insn.op, Op::BSF);
}

#[test]
fn c4_and_c5_are_les_and_lds_unless_the_next_byte_has_mode_11() {
    // les eax, [esi] and lds eax, [eax]: a ModRM byte with a memory mode.
    for (bytes, op) in [([0xc4, 0x06], Op::LES), ([0xc5, 0x00], Op::LDS)] {
        let f = decode32(&bytes);
        assert_eq!(f.insn.op, op);
        assert!(f.vex.is_none());
        assert_eq!(f.len, 2, "the deciding byte is the ModRM byte, read once");
        assert_eq!(f.modrm, Some(ModRm::new(bytes[1])));
    }
    // les with a displacement still finds it after the reused ModRM byte.
    let f = decode32(&[0xc4, 0x46, 0x10]);
    assert_eq!((f.insn.op, f.disp, f.len), (Op::LES, 0x10, 3));
    // Mode 11: VEX. `vaddps xmm1, xmm2, xmm3`.
    let f = decode32(&[0xc5, 0xe8, 0x58, 0xcb]);
    assert_eq!(f.insn.op, Op::ADDPS);
    let v = f.vex.expect("a VEX prefix");
    assert_eq!((v.vvvv, v.l, v.w, v.three_byte), (2, false, false, false));
    assert_eq!((f.reg_num(), f.rm_num(), f.len), (1, 3, 4));
    // The same in a 16-bit code segment, which protected mode allows.
    let mut at = 0usize;
    let bytes = [0xc5, 0xe8, 0x58, 0xcb];
    let f = decode_stream_as(Gen::I386, Bits::B16, &mut || {
        let b = bytes.get(at).copied();
        at += 1;
        b
    });
    assert_eq!(f.insn.op, Op::ADDPS);
    // An 8086 has no VEX: `C5 E8` is an `LDS` with a register operand.
    assert_eq!(decode_bytes(&[0xc5, 0xe8]).insn.op, Op::LDS);
}

#[test]
fn in_64_bit_mode_c4_and_c5_are_always_vex() {
    // `C5 78 58 08`: the byte after `C5` has mode `01`, which would be an
    // `LDS` anywhere else. Here it is `vaddps xmm9, xmm0, [rax]`: `R̄`
    // clear names register 9.
    let f = decode64(&[0xc5, 0x78, 0x58, 0x08]);
    assert_eq!(f.insn.op, Op::ADDPS);
    assert_eq!((f.reg_num(), f.vvvv(), f.len), (9, 0, 4));
    // The three-byte form's `R̄X̄B̄` reach the register numbers through the
    // same `REX` bits a `REX` prefix sets: `vaddps ymm9, ymm10, ymm11`.
    let f = decode64(&[0xc4, 0x41, 0x2c, 0x58, 0xcb]);
    assert_eq!((f.reg_num(), f.vvvv(), f.rm_num()), (9, 10, 11));
    assert_eq!(f.vector_bytes(), 32);
    assert!(!f.rex_w());
    // `VEX.W` is `REX.W` in 64-bit mode: `vmovq xmm0, rax`.
    let f = decode64(&[0xc4, 0xe1, 0xf9, 0x6e, 0xc0]);
    assert_eq!(f.insn.op, Op::MOVD);
    assert!(f.rex_w());
    // And it is ignored for the operand outside 64-bit mode, where the
    // same bytes are `vmovd xmm0, eax`.
    assert!(!decode32(&[0xc4, 0xe1, 0xf9, 0x6e, 0xc0]).rex_w());
}

#[test]
fn a_vex_prefix_after_a_legacy_prefix_is_invalid() {
    // *Intel SDM* volume 2 §2.3.2: `66`, `F2`, `F3`, `LOCK` or `REX` in
    // front of a VEX prefix is `#UD`.
    for prefix in [0x66, 0xf2, 0xf3, 0xf0] {
        let f = decode32(&[prefix, 0xc5, 0xe8, 0x58, 0xcb]);
        assert_eq!(f.insn.op, Op::UD, "{prefix:02x}");
        assert!(f.vex.is_some());
    }
    assert_eq!(decode64(&[0x40, 0xc5, 0xe8, 0x58, 0xcb]).insn.op, Op::UD);
    assert_eq!(
        decode64(&[0x48, 0xc4, 0xe1, 0x78, 0x58, 0xcb]).insn.op,
        Op::UD
    );
    // A segment override or an address-size prefix is not one of them.
    assert_eq!(decode32(&[0x2e, 0xc5, 0xe8, 0x58, 0xcb]).insn.op, Op::ADDPS);
    assert_eq!(decode32(&[0x67, 0xc5, 0xe8, 0x58, 0xcb]).insn.op, Op::ADDPS);
}

#[test]
fn the_rows_vex_constraints_decide_validity() {
    // `mmmmm` 0 is reserved.
    assert_eq!(decode32(&[0xc4, 0xe0, 0x78, 0x58, 0xcb]).insn.op, Op::UD);
    // A row with no VEX form: `0F A2` is `CPUID`.
    assert_eq!(decode32(&[0xc5, 0xf8, 0xa2]).insn.op, Op::UD);
    // `vvvv` must be `1111b` where nothing reads it: `vmovups` is a
    // two-operand move.
    assert_eq!(decode32(&[0xc5, 0xfc, 0x10, 0x00]).insn.op, Op::MOVUPS);
    assert_eq!(decode32(&[0xc5, 0xf4, 0x10, 0x00]).insn.op, Op::UD);
    // `VEX.L = 1` on a 128-bit-only row: `vpextrw`. (`vpaddb` at 256
    // decodes — the length is AVX2's, which the executor asks about.)
    assert_eq!(
        decode32(&[0xc5, 0xf9, 0xc5, 0xc1, 0x00]).insn.op,
        Op::PEXTRW
    );
    assert_eq!(decode32(&[0xc5, 0xfd, 0xc5, 0xc1, 0x00]).insn.op, Op::UD);
    assert_eq!(decode32(&[0xc5, 0xed, 0xfc, 0xcb]).insn.op, Op::PADDB);
    // `VEX.W` selecting the element width: `vfmadd132ps`/`pd`, and the
    // scalar double's memory operand is a quadword.
    assert_eq!(
        decode32(&[0xc4, 0xe2, 0x69, 0x98, 0xcb]).insn.op,
        Op::VFMADD132PS
    );
    assert_eq!(
        decode32(&[0xc4, 0xe2, 0xe9, 0x98, 0xcb]).insn.op,
        Op::VFMADD132PD
    );
    let f = decode32(&[0xc4, 0xe2, 0xe9, 0x99, 0x08]);
    assert_eq!(
        (f.insn.op, f.mem_bytes(f.insn.src)),
        (Op::VFMADD132SD, Some(8))
    );
    // `VEX.W0` on a `W1` row: `vpermq`.
    assert_eq!(
        decode32(&[0xc4, 0xe3, 0xfd, 0x00, 0xc1, 0x1b]).insn.op,
        Op::VPERMQ
    );
    assert_eq!(
        decode32(&[0xc4, 0xe3, 0x7d, 0x00, 0xc1, 0x1b]).insn.op,
        Op::UD
    );
    // `VEX.L = 0` on a 256-bit-only row: `vbroadcastsd`.
    assert_eq!(
        decode32(&[0xc4, 0xe2, 0x7d, 0x19, 0x00]).insn.op,
        Op::VBROADCASTSD
    );
    assert_eq!(decode32(&[0xc4, 0xe2, 0x79, 0x19, 0x00]).insn.op, Op::UD);
    // `VEX.W1` on a `W0` row.
    assert_eq!(decode32(&[0xc4, 0xe2, 0xfd, 0x18, 0x00]).insn.op, Op::UD);
    // `VMOVSS`: `vvvv` is a source in the register form and must be
    // `1111b` in the memory one.
    assert_eq!(decode32(&[0xc5, 0xea, 0x10, 0xcb]).insn.op, Op::MOVSS);
    assert_eq!(decode32(&[0xc5, 0xfa, 0x10, 0x08]).insn.op, Op::MOVSS);
    assert_eq!(decode32(&[0xc5, 0xea, 0x10, 0x08]).insn.op, Op::UD);
    // A scalar row ignores `VEX.L`, and so does its vector length.
    let f = decode32(&[0xc5, 0xee, 0x58, 0xcb]);
    assert_eq!((f.insn.op, f.vector_bytes()), (Op::ADDSS, 16));
    // The groups are checked after resolution: `66 0F 71 /2` has a VEX
    // form, `/1` does not, and the `MM` row has none at all.
    assert_eq!(decode32(&[0xc5, 0xe9, 0x71, 0xd3, 0x04]).insn.op, Op::PSRLW);
    assert_eq!(decode32(&[0xc5, 0xe9, 0x71, 0xcb, 0x04]).insn.op, Op::UD);
    assert_eq!(decode32(&[0xc5, 0xe8, 0x71, 0xd3, 0x04]).insn.op, Op::UD);
    // Group 15: `vldmxcsr` yes, `fxsave` no.
    assert_eq!(decode32(&[0xc5, 0xf8, 0xae, 0x10]).insn.op, Op::LDMXCSR);
    assert_eq!(decode32(&[0xc5, 0xf8, 0xae, 0x00]).insn.op, Op::UD);
    // `0F 77` is `VZEROUPPER`, or `VZEROALL` with `VEX.L`.
    assert_eq!(decode32(&[0xc5, 0xf8, 0x77]).insn.op, Op::VZEROUPPER);
    assert_eq!(decode32(&[0xc5, 0xfc, 0x77]).insn.op, Op::VZEROALL);
    assert_eq!(decode32(&[0xc5, 0xf8, 0x77]).len, 3);
    assert_eq!(decode32(&[0xc5, 0xf0, 0x77]).insn.op, Op::UD, "vvvv");
    // The rows that exist only VEX-encoded are nothing without it.
    assert_eq!(decode32(&[0x66, 0x0f, 0x38, 0x18, 0x00]).insn.op, Op::UD);
    assert_eq!(
        decode32(&[0x66, 0x0f, 0x3a, 0x4a, 0xcb, 0x40]).insn.op,
        Op::UD
    );
    // And the legacy rows that have no VEX form keep their legacy one.
    assert_eq!(
        decode32(&[0x66, 0x0f, 0x38, 0x14, 0xc1]).insn.op,
        Op::BLENDVPS
    );
}

#[test]
fn vex_lengths_count_the_prefix_the_modrm_and_the_immediate() {
    // vblendvps xmm1, xmm2, xmm3, xmm4: the register is the immediate.
    let f = decode32(&[0xc4, 0xe3, 0x69, 0x4a, 0xcb, 0x40]);
    assert_eq!((f.insn.op, f.len, f.imm), (Op::BLENDVPS, 6, 0x40));
    // vinsertf128 ymm1, ymm2, [eax+0x10], 1.
    let f = decode32(&[0xc4, 0xe3, 0x6d, 0x18, 0x48, 0x10, 0x01]);
    assert_eq!(
        (f.insn.op, f.len, f.disp, f.imm),
        (Op::VINSERTF128, 7, 0x10, 1)
    );
    // A stream that ends inside the prefix says so.
    assert!(decode32(&[0xc4, 0xe2]).truncated);
    assert!(decode32(&[0xc5]).truncated);
}

#[test]
fn a_far_pointer_immediate_carries_both_halves() {
    let f = decode_bytes(&[0x9a, 0x00, 0x10, 0x00, 0xf0]);
    assert_eq!(f.insn.op, Op::CALLF);
    assert_eq!(f.imm16(), 0x1000);
    assert_eq!(f.imm_seg(), 0xf000);
}
