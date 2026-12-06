use super::*;

#[test]
fn a_vector_set_holds_what_was_put_in_it() {
    let set = VectorSet::NONE.with(0x21).with(0x80).with(0xff).with(0);
    for v in [0u8, 0x21, 0x80, 0xff] {
        assert!(set.contains(v), "vector {v:#x}");
    }
    assert!(!set.contains(0x2e));
    assert!(!set.without(0x80).contains(0x80));
    assert!(VectorSet::NONE.is_empty());
    assert!(!set.is_empty());
    assert_eq!(VectorSet::from_bits(set.bits()), set);
    assert!(VectorSet::ALL.contains(0x2e));
}

#[test]
fn a_fault_detail_round_trips_with_and_without_an_error_code() {
    for detail in [
        FaultDetail {
            vector: 6,
            error: None,
        },
        FaultDetail {
            vector: 13,
            error: Some(0),
        },
        FaultDetail {
            vector: 14,
            error: Some(0xffff_ffff),
        },
    ] {
        let packed = detail.to_detail();
        assert_eq!(packed & 0xff, u64::from(detail.vector));
        assert_eq!(FaultDetail::from_detail(packed), detail);
    }
    // `#UD` packs to its bare vector, so a consumer comparing against the
    // number gets the answer it expects.
    assert_eq!(
        FaultDetail {
            vector: 6,
            error: None
        }
        .to_detail(),
        6
    );
}

#[test]
fn breakpoints_are_inclusive_overlapping_and_removed_one_at_a_time() {
    let mut host = HostExits::default();
    assert!(!host.active());
    host.add((0x1000, 0x1000));
    host.add(HostExits::pair(0xfffe_0000..0xffff_0000).unwrap());
    host.add((0xfffe_8000, 0xfffe_8000));
    host.add((u64::MAX, u64::MAX));
    assert_eq!(HostExits::pair(5..5), None, "an empty range arms nothing");
    assert!(host.active());
    assert!(host.breaks_at(0x1000));
    assert!(!host.breaks_at(0x1001));
    assert!(!host.breaks_at(0xfff));
    assert!(host.breaks_at(0xfffe_0010));
    assert!(host.breaks_at(0xfffe_ffff));
    assert!(!host.breaks_at(0xffff_0000));
    assert!(host.breaks_at(u64::MAX));
    assert!(!host.breaks_at(u64::MAX - 1));

    // Removing the window leaves the single address inside it armed.
    let window = HostExits::pair(0xfffe_0000..0xffff_0000).unwrap();
    assert!(host.remove(window));
    assert!(!host.breaks_at(0xfffe_0010));
    assert!(host.breaks_at(0xfffe_8000));
    assert!(!host.remove(window), "already gone");
    assert_eq!(host.list().len(), 3);
    host.clear();
    assert!(!host.has_breaks());
}
