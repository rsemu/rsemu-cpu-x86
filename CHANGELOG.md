# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`rsemu-cpu-x86` was split out of [`rsemu`](https://github.com/rsemu/rsemu) after
rsemu 0.0.29. For the history of this code before 0.1.0, see
[rsemu's changelog](https://github.com/rsemu/rsemu/blob/master/CHANGELOG.md).

## [Unreleased]
## [0.4.20](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.19...v0.4.20) - 2027-01-01

### Other

- streamline common x86 integer, stack and conditional instructions
## [0.4.19](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.18...v0.4.19) - 2027-01-01

### Added

- measure x86 REP byte throughput across paged 32-bit and long mode engines

### Fixed

- restore entry EFLAGS on faulting repeated CMPS and SCAS

### Other

- compare x86 string operations with native hardware across widths and directions
- dispatch x86 string operations once and defer comparison flags across repeats
## [0.4.18](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.17...v0.4.18) - 2027-01-01

### Added

- compare x86 execution engines at exact clock budgets across three CPU modes

### Other

- inline flat DS accesses for paged 32-bit x86 and compatibility mode
## [0.4.17](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.16...v0.4.17) - 2027-01-01

### Added

- expose x86 execution, fault and translation counters to monitors

### Fixed

- check ENTER stack operands in order and report the first fault address

### Other

- predecode base-register memory operands in 32- and 64-bit address modes
- borrow x86 execution plans and combine in-page cycle accounting
## [0.4.16](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.15...v0.4.16) - 2026-12-31

### Fixed

- *(x86)* discard stale reset and interrupt edges when rewinding

### Other

- *(x86)* inline decoded setup in both restart paths
## [0.4.15](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.14...v0.4.15) - 2026-12-31

### Fixed

- *(x86)* key cached decodes on the bytes actually fetched
## [0.4.14](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.13...v0.4.14) - 2026-12-31

### Other

- *(cpu-x86)* defer integer restart snapshots until a fault
## [0.4.13](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.12...v0.4.13) - 2026-12-30

### Other

- *(x86)* inline operand reads and share the integer width mask
- *(x86)* distinguish five-level host page faults in native comparisons
## [0.4.12](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.11...v0.4.12) - 2026-12-30

### Other

- *(cpu-x86)* cache integer operand selection and shorten decode hits
## [0.4.11](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.10...v0.4.11) - 2026-12-26

### Fixed

- *(cpu-x86)* rank a signaling NaN in an x87 memory operand before it is quiet
- *(cpu-x86)* deliver the x87 result of an unmasked overflow or underflow
## [0.4.10](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.9...v0.4.10) - 2026-12-25

### Fixed

- *(cpu-x86)* bring the x87 unit's corner cases to what a processor does
- *(cpu-x86)* take the fault of a non-canonical address from the base register alone
- *(cpu-x86)* reach ENTER's faults in the order a processor does
- *(cpu-x86)* write the destination back when a shift's count masks to zero
- *(cpu-x86)* leave a destination register whole when CMPXCHG does not match
- *(cpu-x86)* raise #UD for LEA with a register operand

### Other

- *(cpu-x86)* compare single instructions with the processor underneath
## [0.4.9](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.8...v0.4.9) - 2026-12-23

### Added

- *(cpu-x86)* let the embedder supply the time-stamp counter and share it between cores

### Fixed

- *(cpu-x86)* shift a 16-bit SHLD or SHRD by sixteen and more as a processor does
- *(cpu-x86)* clear the word on a 16-bit BSWAP and leave the rest of the register
- *(cpu-x86)* keep no reserved bit of a loaded x87 control word
- *(cpu-x86)* refuse a misaligned sixteen-byte operand of every legacy SSE instruction
- *(cpu-x86)* push every item of a multiple push or none, and leave the x87 unit alone on a fault
- *(cpu-x86)* treat the MASKMOVDQU and MASKMOVQ window as one operand, and store none of it on a fault
- *(cpu-x86)* check a wide locked store against its load where it is not one host exchange
- *(cpu-x86)* refuse an XSAVE area whole before any of it is written

### Other

- *(cpu-x86)* keep the x87 unit for an MMX instruction only where it can fault
- *(cpu-x86)* hold instruction fetch to the observer contract and to a refusing address space
## [0.4.8](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.7...v0.4.8) - 2026-12-23

### Added

- *(cpu-x86)* stop on an access observer's request under the scheduler

### Fixed

- *(cpu-x86)* write nothing and name the refused byte when an access runs onto a refused page
- *(cpu-x86)* check a locked store against its load when a page walk comes between
- *(cpu-x86)* refuse a store past a limit or a mapping before any of it is written
## [0.4.7](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.6...v0.4.7) - 2026-12-21

### Added

- *(cpu-x86)* report guest memory accesses to an observer

### Other

- require rsemu-core 0.2.10 for the access observer
## [0.4.6](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.5...v0.4.6) - 2026-12-14

### Fixed

- *(cpu-x86)* report x87 arithmetic rounding in C1
- *(cpu-x86)* fault on invalid LOCK operands and reserved SIMD prefixes
## [0.4.5](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.4...v0.4.5) - 2026-12-14

### Fixed

- *(cpu-x86)* propagate AL carry and borrow into AH for AAA and AAS
## [0.4.4](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.3...v0.4.4) - 2026-12-13

### Other

- *(x86)* require intact aligned reads with wide RAM
## [0.4.3](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.2...v0.4.3) - 2026-12-13

### Other

- build sibling crates only for components that need them
- publish releases using crates.io trusted publishing
- import APIs directly from their owning crates
- align contributor guidance with the split repositories
- show a runnable catalog example and the local checkout layout
## [0.4.2](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.1...v0.4.2) - 2026-12-13

### Added

- *(machine)* register the family version with the catalog
- expose the crate version for snapshot metadata

### Other

- require rsemu-core 0.2.3 for versioned registration
## [0.4.1](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.4.0...v0.4.1) - 2026-12-13

### Fixed

- *(cpu-x86)* move the gdb register maps to state version 11
## [0.4.0](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.3.0...v0.4.0) - 2026-12-12

### Added

- *(cpu-x86)* general detect, RF in fault frames, I/O breakpoints, and task-switch local enables
- *(cpu-x86)* restore compacted XSAVE areas through xrstor_area
- *(cpu-x86)* RDPID
- *(cpu-x86)* declare the time-stamp counter's rate and report it in CPUID

### Other

- *(cpu-x86)* expect RDPID where the decode tests said it was absent
- *(cpu-x86)* fix the rustdoc links that broke the -D warnings build
## [0.3.0](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.2.1...v0.3.0) - 2026-12-12

### Added

- *(cpu-x86)* debug registers that fire, #DB exits, and host-side seams
- *(cpu-x86)* CLFLUSH, CLFLUSHOPT, CLWB, FSGSBASE, RDTSCP, RDRAND and RDSEED

### Fixed

- *(cpu-x86)* decode group 15's prefixed forms as other instructions
- *(cpu-x86)* DAA and DAS follow the SDM on the 32-bit parts
## [0.2.1](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.2.0...v0.2.1) - 2026-12-12

### Other

- run the bus-lock and single-copy suites on wasm32-wasip1-threads
- point links that left with the split at their homes
- move the x86 engine, lift, bus-lock and memory-model tests from rsemu
- run the translated engine's tests on a native aarch64 runner
- point x86_dispatch's --apic note at rsemu-dev-pc's x86_apic_dispatch
- point the usage snippet at the 0.2 series
- move the x86_dispatch bench here from rsemu
## [0.2.0](https://github.com/rsemu/rsemu-cpu-x86/compare/v0.1.0...v0.2.0) - 2026-12-11

### Fixed

- *(cpu-x86)* report what the address space refuses as a #PF exit
- *(cpu-x86)* let a host settle the owed reset before writing its own state

### Other

- start the 0.2 series with rsemu-core 0.2
- ask for every rsemu crate at 0.2
## [0.1.0](https://github.com/rsemu/rsemu-cpu-x86/releases/tag/v0.1.0) - 2026-12-09

### Added

- First release as a crate of its own, split out of [rsemu](https://github.com/rsemu/rsemu) (`docs/split/design.md`, Phase B). The code's history is rsemu's: see its changelog.
