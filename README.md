# rsemu-cpu-x86

[![CI](https://github.com/rsemu/rsemu-cpu-x86/actions/workflows/ci.yml/badge.svg)](https://github.com/rsemu/rsemu-cpu-x86/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/rsemu-cpu-x86.svg)](https://crates.io/crates/rsemu-cpu-x86)
[![docs.rs](https://img.shields.io/docsrs/rsemu-cpu-x86)](https://docs.rs/rsemu-cpu-x86)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

x86 (16/32/64-bit) CPU core for the rsemu emulator.

Part of [rsemu](https://github.com/rsemu/rsemu), a multiplatform emulator in
pure Rust built bottom-up on a generic framework. rsemu is split into one
crate per family (CPU cores, device families, buses, host frontends), each in
its own repository under [github.com/rsemu](https://github.com/rsemu), so a
program can depend on exactly the parts it runs. `rsemu` itself is the CLI and
browser frontend over all of them.

## Using it

```toml
[dependencies]
rsemu-core = { version = "0.1", features = ["std"] }
rsemu-cpu-x86 = { version = "0.1", features = ["std"] }
```

A device family is used through `rsemu_core::machine::Catalog`:

```rust,ignore
let mut catalog = rsemu_core::machine::Catalog::new();
rsemu_cpu_x86::register(&mut catalog)?;
```

Every component is a Cargo feature, with the same name as in `rsemu`. This
crate's own: `cpu-x86`, `cpu-x86-lift`. A feature that names a component of another rsemu
crate turns that crate on with it. `std` is a default feature;
`--no-default-features` is the `no_std + alloc` build.

Depends on: `rsemu-float`, `rsemu-core`, `rsemu-ir`, `rsemu-jit`.

## Developing

The rsemu crates are developed side by side, without a Cargo workspace. Clone
[rsemu-dev](https://github.com/rsemu/rsemu-dev) and run its `clone-all.sh` and
`gen-patch.py`: they check out every crate next to each other and write a
`.cargo/config.toml` in the parent directory whose `[patch.crates-io]` points
each `rsemu-*` dependency at its local checkout.

Design rules, provenance rules and commit conventions are rsemu's:
[CLAUDE.md](https://github.com/rsemu/rsemu/blob/master/CLAUDE.md).

## License

MIT. See [LICENSE](LICENSE).
