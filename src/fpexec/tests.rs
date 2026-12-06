use super::*;

/// Every row was read back from `MXCSR` on an x86 host after the one
/// instruction named, all exceptions masked — see [`operand_flags`].
#[test]
fn a_comparison_with_a_nan_does_not_report_a_denormal_operand() {
    let env = Env::X86_SSE;
    let den = 1u64;
    let one = 0x3ff0_0000_0000_0000u64;
    let qnan = 0x7ff8_0000_0000_0000u64;
    let snan = 0x7ff0_0000_0000_0001u64;
    let (none, ie, de) = (Flags::NONE, Flags::INVALID, Flags::DENORMAL);
    // UCOMISD
    assert_eq!(ordered_pair::<B64>(qnan, den, false, env).1, none);
    assert_eq!(ordered_pair::<B64>(den, qnan, false, env).1, none);
    assert_eq!(ordered_pair::<B64>(snan, den, false, env).1, ie);
    assert_eq!(ordered_pair::<B64>(one, den, false, env).1, de);
    // COMISD
    assert_eq!(ordered_pair::<B64>(qnan, den, true, env).1, ie);
    assert_eq!(ordered_pair::<B64>(one, den, true, env).1, de);
    // CMPEQSD, CMPLTSD, CMPUNORDSD
    assert_eq!(predicate::<B64>(qnan, den, 0, env), (false, none));
    assert_eq!(predicate::<B64>(qnan, den, 1, env), (false, ie));
    assert_eq!(predicate::<B64>(snan, den, 1, env), (false, ie));
    assert_eq!(predicate::<B64>(den, qnan, 3, env), (true, none));
    assert_eq!(predicate::<B64>(one, den, 0, env), (false, de));
    // UCOMISS, CMPEQSS
    assert_eq!(ordered_pair::<B32>(0x7fc0_0000, 1, false, env).1, none);
    assert_eq!(predicate::<B32>(0x7fc0_0000, 1, 0, env), (false, none));
}
