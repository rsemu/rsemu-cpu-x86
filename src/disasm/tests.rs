use super::*;
use alloc::format;
use alloc::string::String;

fn text(bytes: &[u8]) -> String {
    format!("{}", disassemble(0, 0x100, bytes))
}

/// The same, as a 32-bit protected-mode part decodes it.
fn text32(bytes: &[u8]) -> String {
    format!("{}", disassemble_as(Gen::I386, Bits::B32, 0, 0x100, bytes))
}

#[test]
fn the_three_byte_maps_list_with_their_immediates() {
    assert_eq!(text32(&[0x66, 0x0f, 0x38, 0x00, 0xc1]), "pshufb xmm0, xmm1");
    // Without the `66` it is the `MM` form, which `REX` cannot widen.
    assert_eq!(text32(&[0x0f, 0x38, 0x00, 0xc1]), "pshufb mm0, mm1");
    assert_eq!(
        text32(&[0x66, 0x0f, 0x38, 0x1d, 0x43, 0x10]),
        "pabsw xmm0, xmmword [ds:ebx+0x10]"
    );
    assert_eq!(
        text32(&[0x66, 0x0f, 0x3a, 0x0f, 0xca, 0x08]),
        "palignr xmm1, xmm2, 0x8"
    );
    assert_eq!(
        text32(&[0x0f, 0x3a, 0x0f, 0x03, 0x05]),
        "palignr mm0, qword [ds:ebx], 0x5"
    );
    // The length counts the escape, the ModRM, the displacement and the
    // immediate.
    let d = disassemble_as(
        Gen::I386,
        Bits::B32,
        0,
        0x100,
        &[0x66, 0x0f, 0x3a, 0x0f, 0x43, 0x10, 0x08, 0x90],
    );
    assert_eq!(d.fields.len, 7);
}

#[test]
fn sse4_1_lists_its_implicit_and_narrow_operands() {
    // XMM0 is named by no field and listed all the same.
    assert_eq!(
        text32(&[0x66, 0x0f, 0x38, 0x10, 0xca]),
        "pblendvb xmm1, xmm2, xmm0"
    );
    // The widening moves read exactly the bytes they widen.
    assert_eq!(
        text32(&[0x66, 0x0f, 0x38, 0x22, 0x03]),
        "pmovsxbq xmm0, word [ds:ebx]"
    );
    assert_eq!(
        text32(&[0x66, 0x0f, 0x38, 0x31, 0x03]),
        "pmovzxbd xmm0, dword [ds:ebx]"
    );
    // A whole general register, or one byte of memory.
    assert_eq!(
        text32(&[0x66, 0x0f, 0x3a, 0x14, 0xc8, 0x0d]),
        "pextrb eax, xmm1, 0xd"
    );
    assert_eq!(
        text32(&[0x66, 0x0f, 0x3a, 0x20, 0x0b, 0x02]),
        "pinsrb xmm1, byte [ds:ebx], 0x2"
    );
    assert_eq!(
        text32(&[0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x09]),
        "roundss xmm0, xmm1, 0x9"
    );
    // `REX.W` renames the doubleword forms, as it renames `MOVD`.
    let text64 = |b: &[u8]| format!("{}", disassemble_as(Gen::I386, Bits::B64, 0, 0x100, b));
    assert_eq!(
        text64(&[0x66, 0x48, 0x0f, 0x3a, 0x16, 0xcb, 0x01]),
        "pextrq rbx, xmm1, 0x1"
    );
    assert_eq!(
        text64(&[0x66, 0x49, 0x0f, 0x3a, 0x22, 0xc8, 0x01]),
        "pinsrq xmm1, r8, 0x1"
    );
    assert_eq!(
        text64(&[0x66, 0x0f, 0x3a, 0x16, 0xc9, 0x03]),
        "pextrd ecx, xmm1, 0x3"
    );
}

#[test]
fn vex_encodings_list_with_a_v_three_operands_and_their_length() {
    // The three maps, both lengths, and every place `vvvv` can go.
    assert_eq!(text32(&[0xc5, 0xe8, 0x58, 0xcb]), "vaddps xmm1, xmm2, xmm3");
    assert_eq!(text32(&[0xc5, 0xec, 0x58, 0xcb]), "vaddps ymm1, ymm2, ymm3");
    assert_eq!(
        text32(&[0xc5, 0xfc, 0x10, 0x00]),
        "vmovups ymm0, ymmword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc5, 0xec, 0xc2, 0xcb, 0x1f]),
        "vcmpps ymm1, ymm2, ymm3, 0x1f"
    );
    // `VMOVSS`: three operands in the register form, two in the load.
    assert_eq!(text32(&[0xc5, 0xea, 0x10, 0xcb]), "vmovss xmm1, xmm2, xmm3");
    assert_eq!(
        text32(&[0xc5, 0xfa, 0x10, 0x08]),
        "vmovss xmm1, dword [ds:eax]"
    );
    // A scalar row is an `XMM` row whatever `VEX.L` says.
    assert_eq!(text32(&[0xc5, 0xee, 0x58, 0xcb]), "vaddss xmm1, xmm2, xmm3");
    // `NDD`: the shift-by-immediate groups write `vvvv`.
    assert_eq!(
        text32(&[0xc5, 0xe9, 0x71, 0xd3, 0x04]),
        "vpsrlw xmm2, xmm3, 0x4"
    );
    // The conversions whose two sides differ in length.
    assert_eq!(
        text32(&[0xc5, 0xfd, 0x5a, 0x00]),
        "vcvtpd2ps xmm0, ymmword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc5, 0xfc, 0x5a, 0x00]),
        "vcvtps2pd ymm0, xmmword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc5, 0xf8, 0x5a, 0x00]),
        "vcvtps2pd xmm0, qword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc5, 0xff, 0x12, 0x00]),
        "vmovddup ymm0, ymmword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc5, 0xfb, 0x12, 0x00]),
        "vmovddup xmm0, qword [ds:eax]"
    );
    // The `0F 38` and `0F 3A` maps, reached through `mmmmm`.
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x6d, 0x0c, 0xcb]),
        "vpermilps ymm1, ymm2, ymm3"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x7d, 0x18, 0x00]),
        "vbroadcastss ymm0, dword [ds:eax]"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x75, 0x2e, 0x10]),
        "vmaskmovps ymmword [ds:eax], ymm1, ymm2"
    );
    assert_eq!(
        text32(&[0xc4, 0xe3, 0x69, 0x4a, 0xcb, 0x40]),
        "vblendvps xmm1, xmm2, xmm3, xmm4"
    );
    assert_eq!(
        text32(&[0xc4, 0xe3, 0x6d, 0x18, 0xcb, 0x01]),
        "vinsertf128 ymm1, ymm2, xmm3, 0x1"
    );
    assert_eq!(
        text32(&[0xc4, 0xe3, 0x7d, 0x19, 0xcb, 0x01]),
        "vextractf128 xmm3, ymm1, 0x1"
    );
    assert_eq!(
        text32(&[0xc4, 0xe3, 0x79, 0x14, 0xc8, 0x0d]),
        "vpextrb eax, xmm1, 0xd"
    );
    assert_eq!(
        text32(&[0xc5, 0xf9, 0xc5, 0xc1, 0x03]),
        "vpextrw eax, xmm1, 0x3"
    );
    assert_eq!(text32(&[0xc5, 0xf8, 0x77]), "vzeroupper");
    assert_eq!(text32(&[0xc5, 0xfc, 0x77]), "vzeroall");
    assert_eq!(text32(&[0xc5, 0xf8, 0xae, 0x10]), "vldmxcsr dword [ds:eax]");
    assert_eq!(text32(&[0xc5, 0xf9, 0x6e, 0xc0]), "vmovd xmm0, eax");
    // In 64-bit mode `VEX.W` renames as `REX.W` does, and `R̄X̄B̄` reach
    // the upper eight registers.
    let text64 = |b: &[u8]| format!("{}", disassemble_as(Gen::I386, Bits::B64, 0, 0x100, b));
    assert_eq!(text64(&[0xc4, 0xe1, 0xf9, 0x6e, 0xc0]), "vmovq xmm0, rax");
    assert_eq!(
        text64(&[0xc4, 0x41, 0x2c, 0x58, 0xcb]),
        "vaddps ymm9, ymm10, ymm11"
    );
    assert_eq!(
        text64(&[0xc5, 0x78, 0x58, 0x08]),
        "vaddps xmm9, xmm0, xmmword [ds:rax]"
    );
    // Outside 64-bit mode a memory-mode byte after `C4` is `LES`.
    assert_eq!(text32(&[0xc4, 0x06]), "les eax, [ds:esi]");
    let d = disassemble_as(Gen::I386, Bits::B32, 0, 0x100, &[0xc4, 0x06, 0x90]);
    assert_eq!(d.len, 2);
}

#[test]
fn crc32_lists_its_source_width_and_no_repne() {
    assert_eq!(
        text32(&[0xf2, 0x0f, 0x38, 0xf0, 0x03]),
        "crc32 eax, byte [ds:ebx]"
    );
    assert_eq!(
        text32(&[0xf2, 0x0f, 0x38, 0xf1, 0x03]),
        "crc32 eax, dword [ds:ebx]"
    );
    // A `66` beside the mandatory `F2` is an operand-size prefix again.
    assert_eq!(
        text32(&[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1]),
        "crc32 eax, cx"
    );
    assert_eq!(
        format!(
            "{}",
            disassemble_as(
                Gen::I386,
                Bits::B64,
                0,
                0x100,
                &[0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x03]
            )
        ),
        "crc32 rax, qword [ds:rbx]"
    );
    assert_eq!(
        text32(&[0x66, 0x0f, 0x3a, 0x63, 0xca, 0x0c]),
        "pcmpistri xmm1, xmm2, 0xc"
    );
}

#[test]
fn popcnt_lists_without_a_repeat_prefix() {
    assert_eq!(text32(&[0xf3, 0x0f, 0xb8, 0xc1]), "popcnt eax, ecx");
    assert_eq!(
        text32(&[0x66, 0xf3, 0x0f, 0xb8, 0x03]),
        "popcnt ax, [ds:ebx]"
    );
}

#[test]
fn bmi_lists_without_a_v_and_with_general_registers() {
    // The operand orders are each page's operand-encoding table: `vvvv`
    // second for `ANDN`, `PDEP`, `PEXT` and `MULX`, last for the ones it
    // controls, first (the destination) for group 17.
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x70, 0xf2, 0xc2]),
        "andn eax, ecx, edx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x70, 0xf7, 0xc3]),
        "bextr eax, ebx, ecx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x70, 0xf5, 0xc3]),
        "bzhi eax, ebx, ecx"
    );
    assert_eq!(text32(&[0xc4, 0xe2, 0x78, 0xf3, 0xcb]), "blsr eax, ebx");
    assert_eq!(text32(&[0xc4, 0xe2, 0x78, 0xf3, 0xd3]), "blsmsk eax, ebx");
    assert_eq!(text32(&[0xc4, 0xe2, 0x78, 0xf3, 0xdb]), "blsi eax, ebx");
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x73, 0xf5, 0xc2]),
        "pdep eax, ecx, edx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x72, 0xf5, 0xc2]),
        "pext eax, ecx, edx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x73, 0xf6, 0xc3]),
        "mulx eax, ecx, ebx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x71, 0xf7, 0xc3]),
        "shlx eax, ebx, ecx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x73, 0xf7, 0xc3]),
        "shrx eax, ebx, ecx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x72, 0xf7, 0xc3]),
        "sarx eax, ebx, ecx"
    );
    assert_eq!(
        text32(&[0xc4, 0xe3, 0x7b, 0xf0, 0xc3, 0x05]),
        "rorx eax, ebx, 0x5"
    );
    assert_eq!(
        text32(&[0xc4, 0xe2, 0x78, 0xf3, 0x1d, 0x00, 0x10, 0, 0]),
        "blsi eax, dword [ds:0x1000]"
    );
    assert_eq!(text32(&[0xf3, 0x0f, 0xbc, 0xc1]), "tzcnt eax, ecx");
    // `VEX.W1` in 64-bit mode, and every register reachable.
    let text64 = |b: &[u8]| format!("{}", disassemble_as(Gen::I386, Bits::B64, 0, 0x100, b));
    assert_eq!(text64(&[0xc4, 0x42, 0x80, 0xf2, 0xca]), "andn r9, r15, r10");
    assert_eq!(text64(&[0xc4, 0xc2, 0x38, 0xf3, 0xcb]), "blsr r8d, r11d");
    // An encoding the row refuses, `VEX.L = 1`, is no instruction.
    assert_eq!(text32(&[0xc4, 0xe2, 0x74, 0xf2, 0xc2]), "ud");
}

#[test]
fn lzcnt_lists_as_lzcnt_whatever_the_part() {
    // The listing cannot know the features: on a part without `LZCNT`
    // these bytes execute as `BSR`, and the listing still says `lzcnt`,
    // which is what they were assembled from.
    assert_eq!(text32(&[0xf3, 0x0f, 0xbd, 0xc1]), "lzcnt eax, ecx");
    assert_eq!(
        text32(&[0x66, 0xf3, 0x0f, 0xbd, 0x03]),
        "lzcnt ax, [ds:ebx]"
    );
    assert_eq!(text32(&[0x0f, 0xbd, 0xc1]), "bsr eax, ecx");
}

#[test]
fn movbe_lists_its_memory_forms_and_not_its_register_ones() {
    assert_eq!(text32(&[0x0f, 0x38, 0xf0, 0x03]), "movbe eax, [ds:ebx]");
    assert_eq!(
        text32(&[0x66, 0x0f, 0x38, 0xf1, 0x03]),
        "movbe [ds:ebx], ax"
    );
    assert!(!text32(&[0x0f, 0x38, 0xf0, 0xc1]).starts_with("movbe"));
    // The same bytes behind an `F2` are `CRC32`, which outranks the `66`.
    assert_eq!(
        text32(&[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1]),
        "crc32 eax, cx"
    );
}

#[test]
fn sse3_lists_without_a_repeat_prefix() {
    // The `F2`/`F3` are mandatory prefixes, part of the opcode.
    assert_eq!(text32(&[0xf2, 0x0f, 0x7c, 0xc1]), "haddps xmm0, xmm1");
    assert_eq!(text32(&[0x66, 0x0f, 0x7d, 0xd3]), "hsubpd xmm2, xmm3");
    assert_eq!(text32(&[0x66, 0x0f, 0xd0, 0xc1]), "addsubpd xmm0, xmm1");
    assert_eq!(
        text32(&[0xf2, 0x0f, 0x12, 0x03]),
        "movddup xmm0, qword [ds:ebx]"
    );
    assert_eq!(text32(&[0xf3, 0x0f, 0x16, 0xc1]), "movshdup xmm0, xmm1");
    assert_eq!(
        text32(&[0xf2, 0x0f, 0xf0, 0x06]),
        "lddqu xmm0, xmmword [ds:esi]"
    );
}

#[test]
fn the_alu_group_prints_in_intel_order() {
    assert_eq!(text(&[0x00, 0xc1]), "add cl, al");
    assert_eq!(text(&[0x03, 0x06, 0x34, 0x12]), "add ax, [ds:0x1234]");
    assert_eq!(text(&[0x83, 0xc0, 0xfe]), "add ax, 0xfffe");
    assert_eq!(
        text(&[0x80, 0x36, 0x34, 0x12, 0x0f]),
        "xor byte [ds:0x1234], 0xf"
    );
}

#[test]
fn addressing_modes_read_the_way_the_manual_writes_them() {
    assert_eq!(text(&[0x8b, 0x00]), "mov ax, [ds:bx+si]");
    assert_eq!(text(&[0x8b, 0x46, 0x00]), "mov ax, [ss:bp]");
    assert_eq!(text(&[0x8b, 0x46, 0xfe]), "mov ax, [ss:bp-0x2]");
    assert_eq!(text(&[0x8b, 0x86, 0x00, 0x01]), "mov ax, [ss:bp+0x100]");
    assert_eq!(text(&[0x8b, 0x06, 0x00, 0x01]), "mov ax, [ds:0x100]");
    assert_eq!(text(&[0x26, 0x8b, 0x07]), "mov ax, [es:bx]");
}

#[test]
fn a_size_hint_appears_only_when_nothing_else_gives_the_width() {
    assert_eq!(text(&[0xff, 0x06, 0x34, 0x12]), "inc word [ds:0x1234]");
    assert_eq!(text(&[0xfe, 0x06, 0x34, 0x12]), "inc byte [ds:0x1234]");
    assert_eq!(text(&[0x8b, 0x07]), "mov ax, [ds:bx]");
    assert_eq!(text(&[0xc6, 0x07, 0x42]), "mov byte [ds:bx], 0x42");
}

#[test]
fn relative_transfers_print_their_target() {
    // The displacement counts from the end of the instruction.
    let d = disassemble(0, 0x100, &[0xeb, 0xfe]);
    assert_eq!(format!("{d}"), "jmp 0x100");
    assert_eq!(d.branch_target(), Some(0x100));
    assert_eq!(text(&[0x74, 0x10]), "jz 0x112");
    assert_eq!(text(&[0xe8, 0x00, 0x01]), "call 0x203");
}

#[test]
fn far_transfers_print_segment_and_offset() {
    assert_eq!(text(&[0xea, 0x5b, 0xe0, 0x00, 0xf0]), "jmpf 0xf000:0xe05b");
    assert_eq!(text(&[0xff, 0x1e, 0x00, 0x20]), "callf [ds:0x2000]");
}

#[test]
fn prefixes_are_printed_before_the_mnemonic() {
    assert_eq!(text(&[0xf3, 0xa4]), "rep movsb [es:di], [ds:si]");
    assert_eq!(text(&[0xf2, 0xae]), "repne scasb al, [es:di]");
    assert_eq!(text(&[0xf3, 0xa6]), "repe cmpsb [ds:si], [es:di]");
    assert_eq!(text(&[0x26, 0xa4]), "movsb [es:di], [es:si]");
    assert_eq!(text(&[0xf0, 0x00, 0x07]), "lock add [ds:bx], al");
}

#[test]
fn a_segment_override_with_nothing_to_override_is_still_shown() {
    // It is a byte of the instruction; hiding it would make the listing
    // disagree with the length.
    assert_eq!(text(&[0x2e, 0x90]), "cs: nop");
}

#[test]
fn the_shift_group_names_its_count() {
    assert_eq!(text(&[0xd0, 0xe0]), "shl al, 1");
    assert_eq!(text(&[0xd3, 0xe8]), "shr ax, cl");
    assert_eq!(text(&[0xd1, 0x26, 0x00, 0x20]), "shl word [ds:0x2000], 1");
    assert_eq!(text(&[0xd0, 0xf0]), "setmo al, 1");
}

#[test]
fn segment_and_accumulator_forms_name_their_registers() {
    assert_eq!(text(&[0x06]), "push es");
    assert_eq!(text(&[0x1f]), "pop ds");
    assert_eq!(text(&[0x8e, 0xd8]), "mov ds, ax");
    assert_eq!(text(&[0x8c, 0xc8]), "mov ax, cs");
    assert_eq!(text(&[0xa0, 0x34, 0x12]), "mov al, [ds:0x1234]");
    assert_eq!(text(&[0xa3, 0x34, 0x12]), "mov [ds:0x1234], ax");
    assert_eq!(text(&[0xe4, 0x60]), "in al, 0x60");
    assert_eq!(text(&[0xee]), "out dx, al");
}

#[test]
fn a_run_walks_forward_by_the_decoded_length() {
    let code = [0xb8u8, 0x34, 0x12, 0x40, 0x90];
    let run = disassemble_run(0, 0, 3, |addr| code.get(addr as usize).copied());
    assert_eq!(run.len(), 3);
    assert_eq!(format!("{}", run[0]), "mov ax, 0x1234");
    assert_eq!(run[1].ip, 3);
    assert_eq!(format!("{}", run[1]), "inc ax");
    assert_eq!(format!("{}", run[2]), "nop");
}

#[test]
fn undocumented_encodings_are_flagged() {
    assert!(disassemble(0, 0, &[0xd6]).is_undocumented()); // salc
    assert!(disassemble(0, 0, &[0x62, 0x00]).is_undocumented()); // alias of jb
    assert!(!disassemble(0, 0, &[0x72, 0x00]).is_undocumented()); // jb itself
}
