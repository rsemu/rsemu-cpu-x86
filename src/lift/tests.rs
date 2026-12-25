use super::*;
use crate::prot::{SegReg, ar, cr0};
use alloc::vec;
use rsemu_ir::{Liveness, bitfield_parts, verify};

/// Where the test programs live: page-aligned, and far enough from zero
/// that a small negative displacement does not wrap into nothing.
const AT: u64 = 0x0010_0000;

fn flat_world() -> World {
    World {
        variant: Variant::I80386,
        bits: Bits::B32,
        cs_base: 0,
        seg_base: [0; seg::COUNT],
        cmov: true,
        generation: 0,
        origin: Origin::Flat,
    }
}

/// The same world with `CR0.PG` set, on the one part whose translation
/// buffers are split.
fn paged_world(phys: u64) -> World {
    World {
        variant: Variant::X86_64,
        origin: Origin::Paged { phys },
        ..flat_world()
    }
}

/// A program in memory, as the lifter reads it. Nothing outside it is
/// readable, which is what ends a block cleanly at the end of a test case.
struct Bytes<'a>(&'a [u8], u64);

impl InsnSource for Bytes<'_> {
    fn byte(&mut self, addr: u64) -> Option<u8> {
        let off = addr.checked_sub(self.1)?;
        self.0.get(usize::try_from(off).ok()?).copied()
    }
}

/// Lift a program, asserting that the verifier accepts what came out.
///
/// Every test goes through here, which is how "the verifier accepts every
/// block this frontend produces" is asserted everywhere rather than once.
fn lift_at(world: &World, at: u64, bytes: &[u8], shape: Shape, smc: Smc, fl: Flags) -> Lifted {
    // The source reads **linear** addresses, which is where `CS.base` goes.
    let mut src = Bytes(bytes, world.linear(at));
    let lifted = lift(world, at, &mut src, MAX_INSNS, shape, smc, fl).expect("lifts");
    verify(&lifted.block).unwrap_or_else(|e| panic!("{e}\n{}", lifted.block));
    lifted
}

fn plain(bytes: &[u8]) -> Lifted {
    lift_at(
        &flat_world(),
        AT,
        bytes,
        Shape::default(),
        Smc::default(),
        Flags::default(),
    )
}

fn count(block: &Block, op: Opcode) -> usize {
    block.insts().iter().filter(|i| i.op == op).count()
}

fn ops(block: &Block) -> Vec<&'static str> {
    block.insts().iter().map(|i| i.op.name()).collect()
}

/// How many computed-near-transfer target checks a block carries.
fn checks(block: &Block) -> usize {
    block
        .insts()
        .iter()
        .filter(|i| i.mem.is_some_and(|m| m.space == TRANSFER))
        .count()
}

// -- the world -------------------------------------------------------

/// A `Sys` in the world this frontend lifts: protected, flat `CS`, no
/// paging, 32-bit everything.
fn liftable_sys() -> Sys {
    let mut sys = Sys::reset();
    sys.cr0 |= cr0::PE;
    sys.segs[usize::from(seg::CS)] = SegReg {
        selector: 8,
        base: 0,
        limit: 0xffff_ffff,
        ar: ar::PRESENT | ar::S | ar::CODE | ar::RW | ar::ACCESSED | ar::DB,
    };
    for index in [seg::DS, seg::ES, seg::SS, seg::FS, seg::GS] {
        sys.segs[usize::from(index)] = SegReg {
            selector: 0x10,
            base: 0x4000,
            limit: 0xffff,
            ar: ar::PRESENT | ar::S | ar::RW | ar::ACCESSED | ar::DB,
        };
    }
    sys
}

#[test]
fn a_liftable_world_is_recognised_and_carries_the_segment_bases() {
    let sys = liftable_sys();
    let regs = Regs::new();
    let cfg = Config::I8088.with_variant(Variant::I80386);
    let world = World::of(&regs, &sys, &cfg, true, 7, Origin::Flat)
        .expect("this is a world the frontend lifts");
    assert_eq!(world.cs_base, 0);
    assert_eq!(world.seg_base[usize::from(seg::DS)], 0x4000);
    // `CMOVcc` is a property of the instance rather than of the part
    // number, and a 386's preset does not have it.
    assert!(!world.cmov);
    assert_eq!(world.generation, 7);
}

#[test]
fn every_world_this_frontend_cannot_lift_is_refused() {
    let regs = Regs::new();
    let cfg = Config::I8088.with_variant(Variant::I80386);
    // Each of these is a *correctness* condition rather than a missing
    // feature, so each is checked one at a time from a world that is
    // otherwise fine.
    type Break = fn(&mut Sys);
    let cases: [(&str, Break); 4] = [
        ("real mode", |s| s.cr0 &= !cr0::PE),
        // Paging while the caller claims `Origin::Flat`: the origin has
        // to say what the control registers say, or a block gets keyed as
        // though a linear address were a physical one.
        ("paging claimed as flat", |s| s.cr0 |= cr0::PG),
        ("a 16-bit code segment", |s| {
            s.segs[usize::from(seg::CS)].ar &= !ar::DB;
        }),
        ("a limited code segment", |s| {
            s.segs[usize::from(seg::CS)].limit = 0xffff;
        }),
    ];
    for (what, break_it) in cases {
        let mut sys = liftable_sys();
        break_it(&mut sys);
        assert!(
            World::of(&regs, &sys, &cfg, true, 0, Origin::Flat).is_none(),
            "{what} must not be liftable"
        );
    }
    // A 16-bit stack would make every push a deposit and every pop a
    // partial write.
    let mut sys = liftable_sys();
    sys.segs[usize::from(seg::SS)].ar &= !ar::DB;
    assert!(World::of(&regs, &sys, &cfg, true, 0, Origin::Flat).is_none());
    // And a part with 16-bit registers has a different address path
    // entirely.
    let old = Config::I8088;
    assert!(World::of(&regs, &liftable_sys(), &old, true, 0, Origin::Flat).is_none());
    // And a machine with the A20 gate shut aliases two linear pages onto
    // one physical one, which the self-modifying-code guard compares
    // linearly and would therefore miss.
    assert!(World::of(&regs, &liftable_sys(), &cfg, false, 0, Origin::Flat).is_none());
}

/// Paging is in the subset on a part whose instruction and data
/// translations are separate arrays, and out of it on one where they share
/// an array — because there a data operand evicts the code page's own
/// translation and the *next instruction fetch* pays for a walk no static
/// analysis of the block can place.
///
/// The condition is asked of the buffer arrangement rather than of the
/// part number, which is the fact it is actually about.
#[test]
fn paging_is_liftable_exactly_where_the_translation_buffers_are_split() {
    let regs = Regs::new();
    let mut sys = liftable_sys();
    sys.cr0 |= cr0::PG;
    let origin = Origin::Paged { phys: 0x0020_0000 };
    for variant in [Variant::I80386, Variant::I80486] {
        let cfg = Config::I8088.with_variant(variant);
        assert_eq!(cfg.variant.buffers(), Buffers::Unified);
        assert!(
            World::of(&regs, &sys, &cfg, true, 0, origin).is_none(),
            "{variant:?} has one buffer, so a paged block cannot charge its fetches"
        );
    }
    let cfg = Config::I8088.with_variant(Variant::X86_64);
    assert_eq!(cfg.variant.buffers(), Buffers::Split);
    let world = World::of(&regs, &sys, &cfg, true, 0, origin)
        .expect("a split-buffer part pages inside the subset");
    assert_eq!(world.origin, origin);
    // And the claim has to match the control registers in both
    // directions: an unpaged core described as paged is refused too.
    let flat = liftable_sys();
    assert!(World::of(&regs, &flat, &cfg, true, 0, origin).is_none());
}

/// The in-block store guard compares **linear** pages, and under paging
/// two of them may name one physical page — so a store through the other
/// mapping walks past a guard that cannot see it. [`lift`] refuses the
/// combination rather than emitting a check with a hole in it.
#[test]
fn the_in_block_store_guard_is_refused_under_paging() {
    let world = paged_world(0x0020_0000);
    let mut src = Bytes(&[0x90], world.linear(AT));
    assert!(
        lift(
            &world,
            AT,
            &mut src,
            MAX_INSNS,
            Shape::Trace,
            Smc::Guard,
            Flags::Elide
        )
        .is_err()
    );
    // `Smc::EndBlock` is the policy that holds there, and it lifts.
    let mut src = Bytes(&[0x90], world.linear(AT));
    assert!(
        lift(
            &world,
            AT,
            &mut src,
            MAX_INSNS,
            Shape::Trace,
            Smc::EndBlock,
            Flags::Elide
        )
        .is_ok()
    );
}

/// A paged block reports the **physical** page its bytes came from, and
/// the linear page it was bounded by, and they are different numbers.
///
/// Both ends of the invalidation have to be physical: `jit::cache` matches
/// a guest store against `Translation::page`, and a host notes the
/// physical address its store reached.
#[test]
fn a_paged_block_is_named_by_a_physical_page_and_bounded_by_a_linear_one() {
    let phys = 0x0020_0000;
    let world = paged_world(phys);
    let mut src = Bytes(&[0x90, 0x90, 0xf4], world.linear(AT));
    let lifted = lift(
        &world,
        AT,
        &mut src,
        MAX_INSNS,
        Shape::Trace,
        Smc::EndBlock,
        Flags::Elide,
    )
    .expect("a paged world lifts");
    verify(&lifted.block).expect("and verifies");
    assert_eq!(lifted.page, phys);
    assert_eq!(lifted.linear_page, AT);
    assert_ne!(lifted.page, lifted.linear_page);
    // With paging off the two are the same number, which is exactly why
    // the distinction was invisible before.
    let flat = plain(&[0x90, 0x90, 0xf4]);
    assert_eq!(flat.page, flat.linear_page);
}

/// Two blocks at the same `EIP` under two different mappings are two
/// different keys, and a paged key is never a flat one.
///
/// This is the whole of what stops a `CR3` reload serving a translation of
/// bytes that are no longer there. A translation *generation* would say
/// the same thing far more often than it needs to — `cpu::riscv::engine`
/// measured that being unusable on Linux — so the key carries the physical
/// address the entry resolved to instead.
///
/// The **address**, not the page, and that is not tidiness: with a
/// page-granular key a `CS` base moved by a page maps the same `EIP` to a
/// different offset in the same frame, which is different bytes and a
/// different distance to the end of the page, under one key.
#[test]
fn a_paged_key_names_the_entry_address_and_never_collides_with_a_flat_one() {
    let a = paged_world(0x0020_0000);
    let b = paged_world(0x0030_0000);
    let flat = flat_world();
    let of = |w: &World| key(w, Shape::Trace, Smc::EndBlock, Flags::Elide);
    assert_ne!(of(&a), of(&b), "a different mapping is a different block");
    assert_ne!(of(&a), of(&flat));
    // The same frame at a different offset is a different block too.
    assert_ne!(of(&a), of(&paged_world(0x0020_0040)));
    // A world generation moves a flat key and is deliberately *not* in a
    // paged one: under `Smc::EndBlock` no segment base reaches the emitted
    // IR, and which bytes the entry names is what the physical address
    // says.
    let mut moved = flat;
    moved.generation = 1;
    assert_ne!(of(&flat), of(&moved));
    let mut same_entry = a;
    same_entry.generation = 99;
    assert_eq!(of(&a), of(&same_entry));
}

#[test]
fn the_cache_key_separates_every_policy_and_every_world() {
    let w = flat_world();
    let mut keys = alloc::collections::BTreeSet::new();
    for shape in [Shape::BasicBlock, Shape::Extended, Shape::Trace] {
        for smc in [Smc::EndBlock, Smc::Guard] {
            for fl in [Flags::Eager, Flags::Elide] {
                assert!(
                    keys.insert(key(&w, shape, smc, fl)),
                    "{shape:?}/{smc:?}/{fl:?}"
                );
            }
        }
    }
    // A world change is a different key, which is what stops a cache
    // handing back a block lifted through a mapping that no longer exists.
    let mut moved = w;
    moved.generation = 1;
    assert!(keys.insert(key(&moved, Shape::Trace, Smc::Guard, Flags::Elide)));
    // and `CMOVcc` decides whether an encoding is in the subset at all.
    // And a part is its own world: three of them reach here and each has
    // its own number, so a block lifted for one is never served to
    // another. A 386 and an x86-64 shared a number until paging landed.
    let mut parts = alloc::collections::BTreeSet::new();
    for variant in [Variant::I80386, Variant::I80486, Variant::X86_64] {
        let mut part = w;
        part.variant = variant;
        assert!(
            parts.insert(key(&part, Shape::Trace, Smc::Guard, Flags::Elide)),
            "{variant:?}"
        );
    }
    let mut no_cmov = w.without_cmov();
    no_cmov.generation = 0;
    assert_ne!(
        key(&w, Shape::Trace, Smc::Guard, Flags::Elide),
        key(&no_cmov, Shape::Trace, Smc::Guard, Flags::Elide)
    );
}

// -- the subset ------------------------------------------------------

// -- long mode -------------------------------------------------------

/// A `Sys` in long mode: `EFER.LME` with `LMA`, `CR4.PAE`, `CR0.PG` and a
/// code segment with its `L` bit set.
fn long_sys() -> Sys {
    let mut sys = liftable_sys();
    sys.cr0 |= cr0::PG;
    sys.cr4 |= crate::prot::cr4::PAE;
    sys.efer |= crate::prot::efer::LME | crate::prot::efer::LMA;
    let cs = &mut sys.segs[usize::from(seg::CS)];
    // `L` set and `D` clear, which is the one combination that means
    // 64-bit mode; `L` with `D` is reserved.
    cs.ar = (cs.ar & !ar::DB) | ar::L;
    cs.base = 0x1000;
    cs.limit = 0xffff;
    sys.fs_base = 0x4444_0000_0000;
    sys.gs_base = 0x5555_0000_0000;
    sys
}

/// The world long mode puts a core in, and the four checks it discharges
/// rather than passes.
///
/// `CS` here has a base and a limit that a 32-bit world would be refused
/// for, and neither matters: 64-bit mode gives `CS`, `DS`, `ES` and `SS` a
/// base of zero and no limit whatever their descriptors hold (*Intel SDM*
/// volume 3 §3.4.4). `FS` and `GS` keep a base, and it comes from an MSR.
#[test]
fn long_mode_is_a_world_the_frontend_lifts_and_segmentation_is_not_in_it() {
    let regs = Regs::new();
    let cfg = Config::I8088.with_variant(Variant::X86_64);
    let origin = Origin::Paged { phys: 0x0020_0000 };
    let world = World::of(&regs, &long_sys(), &cfg, true, 0, origin)
        .expect("long mode is a world this frontend lifts");
    assert_eq!(world.bits, Bits::B64);
    assert!(world.long());
    assert_eq!(world.addr_mask(), u64::MAX);
    // The `CS` base is *not* carried, because 64-bit mode does not have
    // one — a lifter that read the descriptor cache would put a stale
    // 0x1000 in front of every fetch.
    assert_eq!(world.cs_base, 0);
    assert_eq!(world.linear(0x1234), 0x1234);
    for sr in [seg::CS, seg::DS, seg::ES, seg::SS] {
        assert_eq!(world.seg_base[usize::from(sr)], 0);
    }
    // `FS` and `GS` survive, with a base from an MSR rather than from a
    // descriptor — which is why every 64-bit ABI puts thread-local storage
    // behind them.
    assert_eq!(world.seg_base[usize::from(seg::FS)], 0x4444_0000_0000);
    assert_eq!(world.seg_base[usize::from(seg::GS)], 0x5555_0000_0000);
}

/// Long mode is refused on a part that does not have it, and outside it,
/// and — like every other paged world — when the origin disagrees with the
/// control registers.
#[test]
fn a_long_mode_world_needs_the_feature_the_mode_and_the_origin() {
    let regs = Regs::new();
    let paged = Origin::Paged { phys: 0x0020_0000 };
    // A 386 has no long mode, and `Exec` decodes `Bits::B64` only when the
    // *instance* says it has one — so a `Sys` claiming `LMA` on a part
    // without the feature is a 32-bit world, and one whose code segment
    // has neither `L` nor `D` is no world at all.
    let old = Config::I8088.with_variant(Variant::I80386);
    assert!(World::of(&regs, &long_sys(), &old, true, 0, paged).is_none());
    // And in long mode the origin still has to say what `CR0.PG` says.
    let cfg = Config::I8088.with_variant(Variant::X86_64);
    assert!(World::of(&regs, &long_sys(), &cfg, true, 0, Origin::Flat).is_none());
    // Compatibility mode — long mode active, `CS.L` clear — is the 32-bit
    // world, not this one.
    let mut compat = long_sys();
    let cs = &mut compat.segs[usize::from(seg::CS)];
    cs.ar = (cs.ar & !ar::L) | ar::DB;
    cs.base = 0;
    cs.limit = 0xffff_ffff;
    let world = World::of(&regs, &compat, &cfg, true, 0, paged).expect("compatibility mode lifts");
    assert_eq!(world.bits, Bits::B32);
}

/// The same bytes at the same address are two different blocks in the two
/// worlds, so the code segment's width has to be in the key.
#[test]
fn the_cache_key_separates_the_two_code_segment_widths() {
    let flat = flat_world();
    let mut long = paged_world(0x0020_0000);
    long.bits = Bits::B64;
    let mut paged = paged_world(0x0020_0000);
    paged.bits = Bits::B32;
    let k = |w: &World| key(w, Shape::Trace, Smc::EndBlock, Flags::Elide);
    assert_ne!(k(&long), k(&paged));
    assert_ne!(k(&long), k(&flat));
}

/// A 64-bit lift, end to end: `REX.W`, a register only `REX.B` can name,
/// and the whole sixty-four bits of an address.
#[test]
fn a_rex_prefixed_instruction_lifts_at_sixty_four_bits() {
    // add r8, [r9+0x10]  — 4d 03 41 10
    let world = paged_world(0x0020_0000);
    let mut world = world;
    world.bits = Bits::B64;
    let l = lift_at(
        &world,
        AT,
        &[0x4d, 0x03, 0x41, 0x10],
        Shape::default(),
        Smc::EndBlock,
        Flags::default(),
    );
    assert_eq!(l.insns, 1);
    // The slots the boundary names are the extended registers', which a
    // 32-bit encoding cannot reach at all.
    let live: Vec<RegSlot> = l
        .block
        .marks()
        .last()
        .expect("an exit boundary")
        .live
        .iter()
        .map(|(slot, _)| *slot)
        .collect();
    assert!(live.contains(&r_slot(8)), "{live:?}");
    assert!(live.contains(&r_slot(9)), "{live:?}");
    // And no thirty-two-bit mask was emitted for the address or the sum:
    // at sixty-four bits every mask this frontend would apply is the
    // identity, and `Lifter::mask_to` leaves it out.
    assert!(
        !l.block
            .insts()
            .iter()
            .any(|i| i.imm == Some(Const::Int(0xffff_ffff))),
        "a 64-bit lift masked something to thirty-two bits\n{}",
        l.block
    );
}

/// A 64-bit `MUL` lowers to the widening multiply, which is the opcode a
/// 32-bit subset never reaches.
#[test]
fn a_sixty_four_bit_multiply_uses_the_widening_opcode() {
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    for (bytes, op) in [
        (&[0x48u8, 0xf7, 0xe3], Opcode::MULU2),
        (&[0x48, 0xf7, 0xeb], Opcode::MULS2),
    ] {
        let l = lift_at(
            &world,
            AT,
            bytes,
            Shape::default(),
            Smc::EndBlock,
            Flags::default(),
        );
        assert_eq!(l.insns, 1);
        assert_eq!(count(&l.block, op), 1, "{:?}\n{}", op.name(), l.block);
        // Both halves are results of the one instruction, which is what
        // `dst2` is for.
        let inst = l
            .block
            .insts()
            .iter()
            .find(|i| i.op == op)
            .expect("the multiply");
        assert!(inst.dst.is_some() && inst.dst2.is_some());
    }
    // A 32-bit multiply still does not, because its product fits.
    let l = plain(&[0xf7, 0xe3]);
    assert_eq!(count(&l.block, Opcode::MULU2), 0);
}

/// A computed near transfer carries its canonical check in long mode, and
/// carries nothing below it.
///
/// `Exec::jump_near` raises `#GP(0)` on a non-canonical target — an
/// exception *at* the transfer, with the pre-instruction state restored.
/// [`TRANSFER`] is how a block says that, and this asserts the shape:
/// exactly one check per transfer, in the world that has one, emitted
/// **after** the operand read that may itself fault and after `CALL`'s
/// push. Below long mode a flat 4 GiB `CS` leaves no target to reject and
/// there is nothing to emit, which is the half a differential comparison
/// cannot see — an omitted check diverges only on a target no generated
/// case produces.
#[test]
fn a_computed_near_transfer_checks_its_target_in_long_mode_only() {
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    for bytes in [
        &[0xc3u8][..],     // ret
        &[0xff, 0xe0][..], // jmp rax
        &[0xff, 0xd0][..], // call rax
    ] {
        let l = lift_at(
            &world,
            AT,
            bytes,
            Shape::default(),
            Smc::EndBlock,
            Flags::default(),
        );
        assert_eq!(l.insns, 1, "{bytes:02x?} lifts in long mode");
        assert_eq!(
            checks(&l.block),
            1,
            "{bytes:02x?} must check its target exactly once"
        );
        // The same encoding in the 32-bit world is lifted, and checks
        // nothing.
        let flat = plain(bytes);
        assert_eq!(flat.insns, 1, "{bytes:02x?} lifts below long mode");
        assert_eq!(
            checks(&flat.block),
            0,
            "{bytes:02x?} has nothing to reject below long mode"
        );
    }
}

/// A `CALL r/m` pushes before it checks, because `Exec::call_near` does.
///
/// A fault does not unwrite a store: the register file rolls back and the
/// return address stays on the stack, on hardware and here. A check
/// emitted before the push would leave the stack untouched on a
/// non-canonical target, which is a divergence a corpus reaches only when
/// it draws one.
#[test]
fn a_computed_call_pushes_before_it_checks() {
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    let l = lift_at(
        &world,
        AT,
        &[0xff, 0xd0],
        Shape::default(),
        Smc::EndBlock,
        Flags::default(),
    );
    let store = l
        .block
        .insts()
        .iter()
        .position(|i| i.op == Opcode::ST)
        .expect("the pushed return address");
    let check = l
        .block
        .insts()
        .iter()
        .position(|i| i.mem.is_some_and(|m| m.space == TRANSFER))
        .expect("the check");
    assert!(
        store < check,
        "the return address must be pushed before the target is judged"
    );
}

/// A rotate by `CL` at sixty-four bits reduces its complement, so no shift
/// the block emits is ever out of range for its type.
///
/// Asserted by shape rather than differentially, and the reason is the one
/// [`Lifter::shr`]'s mask carries: an out-of-range shift is *undefined* in
/// the IR, both backends in the tree happen to reduce the amount modulo
/// the width, and a value one of them throws away is not observable
/// through either. The mask is what makes the block say what it means.
#[test]
fn a_sixty_four_bit_rotate_by_cl_keeps_every_shift_inside_its_type() {
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    // rol rax, cl — 48 d3 c0
    let l = lift_at(
        &world,
        AT,
        &[0x48, 0xd3, 0xc0],
        Shape::default(),
        Smc::EndBlock,
        Flags::Eager,
    );
    assert_eq!(l.insns, 1);
    // Two reductions modulo sixty-four: the count itself, and `64 - n`.
    let sixty_three = l
        .block
        .insts()
        .iter()
        .filter(|i| i.imm == Some(Const::Int(63)))
        .count();
    assert!(
        sixty_three >= 2,
        "a 64-bit rotate by CL emitted {sixty_three} reductions\n{}",
        l.block
    );
}

#[test]
fn a_register_add_lifts_to_the_arithmetic_and_its_six_flags() {
    // add eax, ecx
    let l = plain(&[0x01, 0xc8]);
    assert_eq!(l.insns, 1);
    // The block covers the add and stops where the bytes run out.
    assert_eq!(l.stop, Stop::Unreadable);
    let names = ops(&l.block);
    assert!(names.contains(&"insn_start"));
    assert!(names.contains(&"charge"));
    assert!(names.contains(&"add"));
    // The parity flag is a popcount, on nearly every ALU instruction —
    // decision 1's whole cost, and the thing elision and dead-code
    // elimination exist to pay for.
    assert_eq!(count(&l.block, Opcode::POPCOUNT), 1, "{}", l.block);
    assert_eq!(l.page, AT);
}

#[test]
fn a_sub_register_operand_is_a_bitfield_and_ah_is_register_four() {
    // mov ah, al — register four written from register zero, both inside
    // `EAX`. A lifter that treated `AH` as register one would produce the
    // same op count and the wrong answer, which is why this asserts the
    // positions rather than the shape.
    let l = plain(&[0x88, 0xc4]);
    let extract = l
        .block
        .insts()
        .iter()
        .find(|i| i.op == Opcode::EXTRACT)
        .expect("a byte read is an extract");
    assert_eq!(bitfield_parts(extract.aux), (0, 8), "AL is bits 0..8");
    let deposit = l
        .block
        .insts()
        .iter()
        .find(|i| i.op == Opcode::DEPOSIT)
        .expect("a byte write is a deposit");
    assert_eq!(bitfield_parts(deposit.aux), (8, 8), "AH is bits 8..16");
}

#[test]
fn an_encoding_outside_the_subset_ends_the_block_without_debris() {
    // inc eax ; div ecx ; inc eax — the divide is out of the subset, so the
    // block covers one instruction and its exit `EIP` is the divide's.
    let l = plain(&[0x40, 0xf7, 0xf1, 0x40]);
    assert_eq!(l.insns, 1);
    assert_eq!(l.stop, Stop::Unsupported);
    let exit = l.block.marks().last().expect("a block has boundaries");
    assert_eq!(exit.pc, AT + 1, "the interpreter takes over at the divide");
}

#[test]
fn the_three_byte_maps_and_their_general_instructions_end_the_block() {
    // inc eax ; <one of these> ; inc eax. Each is out of the subset — the
    // SIMD ones and the two general-purpose ones alike — so the block
    // ends at its address and the interpreter, which has the feature
    // gates, executes it. Their lengths are `isa`'s tests.
    for (bytes, name) in [
        (&[0x66u8, 0x0f, 0x38, 0x00, 0xc1][..], "pshufb"),
        (&[0x66, 0x0f, 0x3a, 0x0f, 0xc1, 0x04], "palignr"),
        (&[0xf2, 0x0f, 0x38, 0xf1, 0xc1], "crc32"),
        (&[0xf3, 0x0f, 0xb8, 0xc1], "popcnt"),
        // `LZCNT` is `BSR` on a part without it, and the lifter's world
        // does not know which part it is — so the `F3` form is never
        // lifted as the `BSR` that is.
        (&[0xf3, 0x0f, 0xbd, 0xc1], "lzcnt"),
        // `TZCNT` likewise is `BSF` without BMI1.
        (&[0xf3, 0x0f, 0xbc, 0xc1], "tzcnt"),
        (&[0x0f, 0x38, 0xf0, 0x01], "movbe"),
    ] {
        let mut code = alloc::vec![0x40];
        code.extend_from_slice(bytes);
        code.push(0x40);
        let l = plain(&code);
        assert_eq!(l.insns, 1, "{name}");
        assert_eq!(l.stop, Stop::Unsupported, "{name}");
        let exit = l.block.marks().last().expect("a block has boundaries");
        assert_eq!(exit.pc, AT + 1, "{name}: the interpreter takes over");
    }
}

#[test]
fn a_lock_prefix_and_a_repeat_prefix_are_both_refused() {
    // `lock inc [eax]` needs an atomic the IR cannot type at eight bits,
    // and `rep` is a loop.
    assert_eq!(plain(&[0xf0, 0xff, 0x00]).insns, 0);
    assert_eq!(plain(&[0xf3, 0x01, 0xc8]).insns, 0);
    // A repeat prefix in front of a **string** instruction is the loop the
    // rule is about, and it stays refused now that the prefix in front of
    // a no-operation does not.
    assert_eq!(plain(&[0xf3, 0xa4]).insns, 0, "rep movsb");
    assert_eq!(plain(&[0xf3, 0xab]).insns, 0, "rep stosd");
    assert_eq!(plain(&[0xf2, 0xa6]).insns, 0, "repne cmpsb");
    // And so is a string instruction with no prefix at all: it moves two
    // pointers and a counter, none of which this frontend lifts.
    assert_eq!(plain(&[0xa4]).insns, 0, "movsb");
    assert_eq!(plain(&[0xab]).insns, 0, "stosd");
}

/// `PAUSE` and `ENDBR64` carry a repeat prefix and are lifted anyway.
///
/// The exception the rule above has, and the one worth stating by shape as
/// well as differentially: `Exec` reaches `Fields::rep` only from
/// `Exec::string` and from the 8088's `DIV` sign inversion, so in front of
/// a no-operation the prefix is decoded for its length and means nothing.
#[test]
fn a_repeat_prefix_in_front_of_a_no_operation_is_lifted() {
    assert_eq!(plain(&[0xf3, 0x90]).insns, 1, "pause");
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    for (what, bytes) in [
        ("pause", &[0xf3u8, 0x90][..]),
        ("endbr64", &[0xf3, 0x0f, 0x1e, 0xfa][..]),
        ("nop dword [rax]", &[0x0f, 0x1f, 0x40, 0x00][..]),
        ("prefetch [rax]", &[0x0f, 0x18, 0x08][..]),
    ] {
        let l = lift_at(
            &world,
            AT,
            bytes,
            Shape::default(),
            Smc::EndBlock,
            Flags::default(),
        );
        assert_eq!(l.insns, 1, "{what} lifts");
    }
    // `90` with `REX.B` is `XCHG R8, RAX` and is not one of them.
    let l = lift_at(
        &world,
        AT,
        &[0x49, 0x90],
        Shape::default(),
        Smc::EndBlock,
        Flags::default(),
    );
    assert_eq!(l.insns, 0, "49 90 is an exchange, not a no-operation");
}

// -- the inlined memory path -----------------------------------------

/// A long-mode block in the shape the inlined path is asked about.
fn long_lift(bytes: &[u8]) -> Lifted {
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    lift_at(
        &world,
        AT,
        bytes,
        Shape::default(),
        Smc::HostGuard,
        Flags::default(),
    )
}

/// Every ordinary memory descriptor a block carries, load and store alike.
fn data_ops(block: &Block) -> Vec<MemOp> {
    block
        .insts()
        .iter()
        .filter_map(|i| i.mem)
        .filter(|m| m.space == MemSpace::MEM)
        .collect()
}

/// The whole of what `jit::x86`'s `Compiler::inlinable` looks at.
fn inlinable(m: &MemOp) -> bool {
    m.space == MemSpace::MEM && m.seg.is_none()
}

/// In long mode the fold is the identity through the four segments that
/// have no base, so the frontend hands the backend the linear address it
/// already computed and clears the register.
#[test]
fn a_long_mode_data_access_is_handed_to_the_backend_as_a_linear_address() {
    for (what, bytes) in [
        ("mov rax, [rbx]", &[0x48u8, 0x8b, 0x03][..]),
        ("mov [rbx], rax", &[0x48, 0x89, 0x03][..]),
        ("mov eax, [rbx+8]", &[0x8b, 0x43, 0x08][..]),
        ("cmp rax, [rbx]", &[0x48, 0x3b, 0x03][..]),
        ("movzx eax, byte [rbx]", &[0x0f, 0xb6, 0x03][..]),
        ("push rax", &[0x50][..]),
        ("pop rax", &[0x58][..]),
        ("mov rax, [rsp+8]", &[0x48, 0x8b, 0x44, 0x24, 0x08][..]),
    ] {
        let l = long_lift(bytes);
        assert_eq!(l.insns, 1, "{what} lifts");
        let ops = data_ops(&l.block);
        assert_eq!(ops.len(), 1, "{what} makes one ordinary access");
        assert!(inlinable(&ops[0]), "{what} must reach the backend inlined");
    }
}

/// And below long mode it never does, because a segment there has a base
/// and a limit that live in the descriptor cache.
#[test]
fn nothing_below_long_mode_is_handed_over_as_a_linear_address() {
    for world in [flat_world(), paged_world(0x0020_0000)] {
        let l = lift_at(
            &world,
            AT,
            &[0x8b, 0x03],
            Shape::default(),
            Smc::HostGuard,
            Flags::default(),
        );
        assert_eq!(l.insns, 1);
        let ops = data_ops(&l.block);
        assert_eq!(ops.len(), 1);
        assert!(
            !inlinable(&ops[0]),
            "a segmented world must keep the segment register"
        );
    }
}

/// `FS` and `GS` keep the call whatever their bases hold.
///
/// Their bases are an MSR's and therefore live state, and a paged block is
/// keyed by the physical page of its bytes rather than by
/// [`World::generation`] — so a block that folded one in would be reused
/// under a different one. Linux puts its per-CPU area behind `GS`, so this
/// is a real refusal and not a hypothetical one.
#[test]
fn the_two_segments_that_still_have_a_base_in_long_mode_keep_the_call() {
    for (what, prefix) in [("fs", 0x64u8), ("gs", 0x65)] {
        let l = long_lift(&[prefix, 0x48, 0x8b, 0x03]);
        assert_eq!(l.insns, 1, "{what}-relative load lifts");
        let ops = data_ops(&l.block);
        assert_eq!(ops.len(), 1);
        assert!(
            !inlinable(&ops[0]),
            "{what} has a base an MSR can change, so it keeps the call"
        );
    }
    // Even with the base at zero, which is what this world's `GS` holds:
    // the refusal is about the register, not about the number in it.
    let mut world = paged_world(0x0020_0000);
    world.bits = Bits::B64;
    assert_eq!(world.seg_base[usize::from(seg::GS)], 0);
    let l = lift_at(
        &world,
        AT,
        &[0x65, 0x48, 0x8b, 0x03],
        Shape::default(),
        Smc::HostGuard,
        Flags::default(),
    );
    assert!(!inlinable(&data_ops(&l.block)[0]));
}

/// An instruction that touches memory twice keeps the call for both halves,
/// and so does one that can fault after its access.
///
/// The reason is [`OPEN_BUS`] and is written out on
/// `Plan::one_last_access`: the byte an inlined access leaves on the data
/// bus rides in a slot published at a *boundary*, and a fault publishes the
/// boundary the instruction started at.
#[test]
fn an_instruction_that_can_fault_after_its_access_keeps_the_call() {
    for (what, bytes, ops) in [
        // Read-modify-write: the store can take a `#PF` the load did not,
        // which is a copy-on-write page exactly.
        ("add [rbx], rax", &[0x48u8, 0x01, 0x03][..], 2),
        ("inc qword [rbx]", &[0x48, 0xff, 0x03][..], 2),
        ("shl qword [rbx], 1", &[0x48, 0xd1, 0x23][..], 2),
        ("not qword [rbx]", &[0x48, 0xf7, 0x13][..], 2),
        // `RET` checks its target after popping it.
        ("ret", &[0xc3][..], 1),
        // `PUSH [m]` is a load and a store.
        ("push qword [rbx]", &[0xff, 0x33][..], 2),
    ] {
        let l = long_lift(bytes);
        assert_eq!(l.insns, 1, "{what} lifts");
        let found = data_ops(&l.block);
        assert_eq!(found.len(), ops, "{what} makes {ops} ordinary accesses");
        for m in &found {
            assert!(!inlinable(m), "{what} must keep the call");
        }
    }
}

/// A stack access on the inlined path carries its own canonical guard.
///
/// The linear path drops the segment register, and `#SS(0)` rather than
/// `#GP(0)` is the one thing `Exec::seg_linear` reads out of it in long
/// mode. A data access needs nothing, because the host's own canonical test
/// answers `#GP(0)`.
#[test]
fn a_stack_access_on_the_inlined_path_carries_its_own_canonical_guard() {
    let guards = |l: &Lifted| {
        l.block
            .insts()
            .iter()
            .filter(|i| i.mem.is_some_and(|m| m.space == STACK))
            .count()
    };
    assert_eq!(guards(&long_lift(&[0x50])), 1, "push rax");
    assert_eq!(guards(&long_lift(&[0x58])), 1, "pop rax");
    assert_eq!(
        guards(&long_lift(&[0x48, 0x8b, 0x44, 0x24, 0x08])),
        1,
        "mov rax, [rsp+8] is an SS-relative operand"
    );
    assert_eq!(
        guards(&long_lift(&[0x48, 0x8b, 0x03])),
        0,
        "a DS-relative load needs no guard"
    );
    // And an access that keeps the call needs none either, because the
    // segment register is still there to name the vector.
    assert_eq!(guards(&long_lift(&[0xff, 0x33])), 0, "push qword [rbx]");
}

/// Every inlined access publishes the byte it leaves on the data bus, and
/// an access that keeps the call publishes nothing — because
/// `IrHost::load` latches it in `Exec` and a stale temporary over the top
/// of that is a state-hash divergence.
#[test]
fn the_open_bus_is_named_at_a_boundary_exactly_where_the_block_owns_it() {
    // The block's **last** boundary, which is the exit: whether the byte
    // left there is the block's to publish depends on what the last access
    // before it was, and nothing else.
    let names_open_bus = |l: &Lifted| {
        l.block
            .marks()
            .last()
            .is_some_and(|m| m.live.iter().any(|&(s, _)| s == OPEN_BUS))
    };
    // `mov rax, [rbx]` then `nop`: the load was inlined, so the byte is the
    // block's.
    assert!(names_open_bus(&long_lift(&[0x48, 0x8b, 0x03, 0x90])));
    // `add [rbx], rax` keeps the call for both halves, so the block is not
    // the authority and no boundary names it.
    assert!(!names_open_bus(&long_lift(&[0x48, 0x01, 0x03, 0x90])));
    // And an access that keeps the call *clears* an earlier inlined one.
    assert!(!names_open_bus(&long_lift(&[
        0x48, 0x8b, 0x03, // mov rax, [rbx]
        0x48, 0x01, 0x0b, // add [rbx], rcx
        0x90, // nop
    ])));
}

// -- ticks and the page bound ----------------------------------------

#[test]
fn the_static_charge_is_the_fetch_plus_the_operations_own_clocks() {
    // add eax, ecx: two bytes fetched at two clocks each, plus the ALU's
    // own three. Exactly what `Exec::instruction` charges before it
    // executes anything.
    let l = plain(&[0x01, 0xc8]);
    let charge = l
        .block
        .insts()
        .iter()
        .find(|i| i.op == Opcode::CHARGE)
        .and_then(|i| i.imm)
        .expect("a charge");
    assert_eq!(charge.bits(), u128::from(2 * 2 + Op::ADD.clocks()));
}

#[test]
fn the_tick_column_is_monotonic_and_sums_the_charges() {
    let l = plain(&[0x40, 0x41, 0x42, 0x43]);
    assert_eq!(l.insns, 4);
    let mut running = 0u64;
    for (n, mark) in l.block.marks().iter().enumerate() {
        assert_eq!(mark.ticks, running, "boundary {n}");
        running += 2 + u64::from(Op::INC.clocks());
    }
}

#[test]
fn a_block_never_leaves_the_page_it_started_on() {
    // Twelve `inc eax` starting eight bytes below a page boundary: the
    // block covers the eight inside the page and stops.
    let at = AT + PAGE_SIZE - 8;
    let l = lift_at(
        &flat_world(),
        at,
        &[0x40; 12],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    assert_eq!(l.insns, 8);
    assert_eq!(l.stop, Stop::Page);
    assert_eq!(l.page, AT);
}

#[test]
fn a_page_straddling_instruction_is_left_to_the_interpreter() {
    // `mov eax, imm32` is five bytes, started three below the page end, so
    // its last two bytes are on the next page — where the fetch could fault
    // *mid-instruction*. The block ends before it rather than lifting a
    // fetch it would have to be able to fault on.
    let at = AT + PAGE_SIZE - 3;
    let l = lift_at(
        &flat_world(),
        at,
        &[0xb8, 0x11, 0x22, 0x33, 0x44],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    assert_eq!(l.insns, 0, "nothing may be lifted:\n{}", l.block);
    assert_eq!(l.stop, Stop::Page);
    // The block is still well formed, and its exit `EIP` is the straddling
    // instruction's own address — which is what a dispatcher hands back.
    let exit = l.block.marks().last().expect("a boundary");
    assert_eq!(exit.pc, at);
}

#[test]
fn a_segment_base_moves_the_page_bound_without_moving_the_program_counter() {
    // The block is bounded by the *linear* page, not the `EIP` page: `CS`
    // need not be page-aligned, and it is the linear page a guest store is
    // matched against.
    let mut world = flat_world();
    world.cs_base = 0x800;
    let l = lift_at(
        &world,
        AT,
        &[0x40; 8],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    assert_eq!(l.page, (AT + 0x800) & !PAGE_MASK);
    assert_eq!(l.page, AT);
    // Eight bytes from `AT + 0x800` is still inside the page.
    assert_eq!(l.insns, 8);
}

// -- flags -----------------------------------------------------------

/// The number of popcounts a program lifts to under each flag policy.
///
/// The measurement decision 1 promised: `PF` is computed on nearly every
/// ALU instruction and read almost never, and this is what removing it is
/// worth.
fn parities(bytes: &[u8], policy: Flags) -> usize {
    let l = lift_at(&flat_world(), AT, bytes, Shape::Trace, Smc::Guard, policy);
    count(&l.block, Opcode::POPCOUNT)
}

#[test]
fn eliding_a_dead_flag_removes_the_arithmetic_behind_it() {
    // Eight adds in a row: each one's flags are overwritten by the next,
    // none of them can fault, and only the last one's survive to the exit.
    let program = [0x01, 0xc8].repeat(8);
    assert_eq!(parities(&program, Flags::Eager), 8);
    assert_eq!(
        parities(&program, Flags::Elide),
        1,
        "only the flags that reach the exit are live"
    );
}

#[test]
fn a_flag_an_instruction_can_fault_at_is_never_elided() {
    // The same eight adds, with a memory operand on the last but one. An
    // instruction with a memory operand can fault *before* it writes any
    // flag, so the boundary must leave the previous instruction's flags
    // recoverable — and the arithmetic behind them therefore stays.
    let mut program = [0x01, 0xc8].repeat(6);
    program.extend_from_slice(&[0x03, 0x03]); // add eax, [ebx]
    program.extend_from_slice(&[0x01, 0xc8]);
    assert_eq!(parities(&program, Flags::Eager), 8);
    // Six adds ahead of the faulting one, and the one before it keeps its
    // flags; the last add's reach the exit.
    // The add before the faulting one keeps its flags, and the last add's
    // reach the exit. Everything between is dead.
    assert_eq!(parities(&program, Flags::Elide), 2, "{program:02x?}");
}

#[test]
fn inc_elides_five_flags_and_never_the_carry() {
    // `INC` preserves `CF`, so it is not a flag the boundary before it may
    // drop — and a lifter that dropped all six would revert the carry to
    // whatever the host last held.
    let l = lift_at(
        &flat_world(),
        AT,
        &[0x01, 0xc8, 0x40],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    let second = &l.block.marks()[1];
    let named: Vec<u16> = second.live.iter().map(|(s, _)| s.0).collect();
    assert!(
        named.contains(&CF.0),
        "the carry survives an inc: {named:?}"
    );
    assert!(!named.contains(&ZF.0), "the zero flag does not: {named:?}");
}

#[test]
fn a_shift_by_cl_elides_nothing_because_it_may_write_nothing() {
    // The one instruction in the subset whose whole effect is conditional.
    // A count of zero leaves every flag alone, so none of them is a flag
    // the boundary may drop — the write is not unconditional, which is
    // half of what the elision rule asks.
    //
    // Nothing *observable* depends on this today, because a `CL` shift with
    // a memory destination is not lifted and so the shift cannot fault; the
    // rule is asserted here rather than differentially for exactly that
    // reason, and it becomes load-bearing the moment that form is lifted.
    let l = lift_at(
        &flat_world(),
        AT,
        &[0x01, 0xc8, 0xd3, 0xe0],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    let second = &l.block.marks()[1];
    let named: Vec<u16> = second.live.iter().map(|(s, _)| s.0).collect();
    for slot in FLAG_SLOTS {
        assert!(
            named.contains(&slot.0),
            "slot {} must survive into the shift: {named:?}",
            slot.0
        );
    }
}

#[test]
fn every_temporary_a_boundary_names_is_assigned_and_live() {
    // The invariant `ir::pass` seeds its liveness from, and the one a
    // frontend can break without any test that does not fault noticing.
    let l = plain(&[0x01, 0xc8, 0x29, 0xd9, 0x83, 0xc0, 0x07, 0x40]);
    let live = Liveness::compute(&l.block);
    for (n, mark) in l.block.marks().iter().enumerate() {
        for (slot, temp) in &mark.live {
            assert!(
                live.is_live(*temp),
                "boundary {n} names {temp} for slot {} and nothing keeps it",
                slot.0
            );
            assert!(
                l.block.type_of(*temp).is_some(),
                "boundary {n} names an unallocated {temp}"
            );
        }
    }
}

#[test]
fn a_slot_a_boundary_shadows_stays_shadowed_at_every_later_boundary() {
    // The register half of `InsnStart::live`'s invariant, which the flag
    // half deliberately spends (see the module docs) and the register half
    // does not: a register the block has bound must be named everywhere
    // after it, or a fault reverts it to whatever the host last held.
    let l = plain(&[0x01, 0xc8, 0x29, 0xd9, 0x8b, 0x1a, 0x40]);
    let mut seen: Vec<u16> = Vec::new();
    for (n, mark) in l.block.marks().iter().enumerate() {
        let named: Vec<u16> = mark.live.iter().map(|(s, _)| s.0).collect();
        for slot in &seen {
            if *slot < 8 {
                assert!(
                    named.contains(slot),
                    "boundary {n} dropped register slot {slot}"
                );
            }
        }
        seen = named;
    }
}

// -- self-modifying code ---------------------------------------------

#[test]
fn a_store_ends_the_block_under_one_policy_and_is_guarded_under_the_other() {
    let bytes = [0x89, 0x03, 0x40]; // mov [ebx], eax ; inc eax
    let ends = lift_at(
        &flat_world(),
        AT,
        &bytes,
        Shape::Trace,
        Smc::EndBlock,
        Flags::Elide,
    );
    assert_eq!(ends.insns, 1);
    assert_eq!(ends.stop, Stop::Access);
    assert_eq!(count(&ends.block, Opcode::BRCOND), 0);

    let guarded = lift_at(
        &flat_world(),
        AT,
        &bytes,
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    assert_eq!(guarded.insns, 2, "the block goes on past the store");
    // One forward branch over one inline exit: the whole cost of making
    // x86's coherent instruction cache architectural.
    assert_eq!(count(&guarded.block, Opcode::BRCOND), 1);
    assert_eq!(count(&guarded.block, Opcode::EXIT_TB), 2);
}

#[test]
fn the_guard_compares_the_stores_linear_page_against_the_blocks_own() {
    // A data segment with a base of its own: the store's address is a
    // segment offset and the block's page is linear, so the comparison is
    // only right if the base is folded in. That is what puts the segment
    // bases in `World` and the world's generation in the key.
    let mut world = flat_world();
    world.seg_base[usize::from(seg::DS)] = 0x2_0000;
    let l = lift_at(
        &world,
        AT,
        &[0x89, 0x03, 0x40],
        Shape::Trace,
        Smc::Guard,
        Flags::Elide,
    );
    let constants: Vec<u128> = l
        .block
        .insts()
        .iter()
        .filter(|i| i.op == Opcode::MOV)
        .filter_map(|i| i.imm)
        .map(|c| c.bits())
        .collect();
    assert!(
        constants.contains(&u128::from(0x2_0000u64)),
        "the data segment's base is folded in: {constants:x?}"
    );
    assert!(
        constants.contains(&u128::from(AT)),
        "and compared against this block's own page: {constants:x?}"
    );
}

// -- control flow ------------------------------------------------------

#[test]
fn a_backward_branch_inlines_the_taken_side_and_a_forward_one_the_fall_through() {
    // jnz -3 after a dec: the back edge of a loop, so the taken side is the
    // trace and the fall-through is the side exit.
    let back = plain(&[0x49, 0x75, 0xfd]);
    assert!(
        back.insns > 2,
        "the loop unrolled: {} guest instructions",
        back.insns
    );
    assert!(count(&back.block, Opcode::BRCOND) > 1);

    // jz +2 over two bytes: an `if`, so the fall-through is the trace.
    let forward = plain(&[0x74, 0x02, 0x40, 0x41, 0x42]);
    assert_eq!(forward.insns, 4);
    assert_eq!(count(&forward.block, Opcode::BRCOND), 1);
}

#[test]
fn a_branch_becomes_a_select_where_the_shape_does_not_merge() {
    let l = lift_at(
        &flat_world(),
        AT,
        &[0x74, 0x02, 0x40, 0x41],
        Shape::BasicBlock,
        Smc::Guard,
        Flags::Elide,
    );
    assert_eq!(l.insns, 1);
    assert_eq!(l.stop, Stop::Transfer);
    assert_eq!(count(&l.block, Opcode::BRCOND), 0);
    assert_eq!(count(&l.block, Opcode::MOVCOND), 1);
}

#[test]
fn a_computed_transfer_always_ends_the_block() {
    for bytes in [
        vec![0xff, 0xe0, 0x40], // jmp eax
        vec![0xc3, 0x40],       // ret
        vec![0xff, 0xd0, 0x40], // call eax
    ] {
        let l = plain(&bytes);
        assert_eq!(l.insns, 1, "{bytes:02x?}");
        assert_eq!(l.stop, Stop::Transfer, "{bytes:02x?}");
    }
}

#[test]
fn dead_code_elimination_has_already_run_and_the_block_still_verifies() {
    // `lift` runs the pass itself, because decision 1's cost is incurred
    // here and settling it anywhere else would leave every consumer to
    // remember. Running it again must therefore change nothing.
    let l = plain(&[0x01, 0xc8, 0x29, 0xd9, 0x83, 0xc0, 0x07]);
    let again = rsemu_ir::eliminate_dead_code(&l.block);
    verify(&again).expect("still well formed");
    assert_eq!(again.insts(), l.block.insts());
}

#[test]
fn a_shift_by_an_immediate_zero_is_out_of_the_subset() {
    // A zero count changes no flag and still writes the destination back:
    // a store to memory, and at a 32-bit operand in long mode a write that
    // clears the register's upper half (rsemu/rsemu#335). The interpreter
    // does both, and an encoding no compiler emits has no plan here.
    assert_eq!(plain(&[0xc1, 0x20, 0x00]).insns, 0, "shl [eax], 0");
    assert_eq!(plain(&[0xc1, 0xe0, 0x20]).insns, 0, "shl eax, 32");
    assert_eq!(plain(&[0xc1, 0xe0, 0x01]).insns, 1, "shl eax, 1 is fine");
}

#[test]
fn lea_of_a_register_is_out_of_the_subset() {
    // `8D` with a mode field of three is `#UD`, which a block cannot raise.
    assert_eq!(plain(&[0x8d, 0xc0]).insns, 0, "lea eax, eax");
    assert_eq!(plain(&[0x8d, 0x00]).insns, 1, "lea eax, [eax] is fine");
}

#[test]
fn a_rotate_through_carry_by_more_than_one_is_out_of_the_subset() {
    // An N-bit rotate through the carry is a loop, and `Opcode::ROTLC`
    // rotates at the temporary's type width rather than at the operand's —
    // so the IR cannot say it at eight or sixteen bits at all. By one it is
    // a shift, an or and a bit test.
    assert_eq!(plain(&[0xd1, 0xd0]).insns, 1, "rcl eax, 1 is lifted");
    assert_eq!(plain(&[0xc1, 0xd0, 0x03]).insns, 0, "rcl eax, 3 is not");
    assert_eq!(plain(&[0xd3, 0xd0]).insns, 0, "rcl eax, cl is not");
}

#[test]
fn a_shift_by_cl_reaching_memory_is_out_of_the_subset() {
    // The subset has only ever carried a shift by `CL` of a register.
    assert_eq!(plain(&[0xd3, 0x20]).insns, 0, "shl [eax], cl");
    assert_eq!(plain(&[0xd3, 0xe0]).insns, 1, "shl eax, cl is fine");
}
