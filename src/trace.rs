//! The x86 core's part of the trace's `cpu` channel: its translation
//! statistics, per instance (`core::trace::cpu` has the seam; this moved here
//! from `host::trace`).

use alloc::format;

use rsemu_core::error::Result;
use rsemu_core::hosts::HostObjects;
use rsemu_core::machine::{BuildOptions, Machine};
use rsemu_core::trace::Table;
use rsemu_core::trace::cpu::{TraceHook, capture, captured, emit, kebab, label, paths_of};

use super::{CLASS, Variant, X86};

/// The hook this core's `register` adds to a catalog.
pub const HOOK: TraceHook = TraceHook::new("cpu-x86", install, collect);

fn install(options: &mut BuildOptions) -> Result<()> {
    // `Variant::I80486` is what `cpu::x86::bind` defaults to; the state-hash
    // test is what keeps the two in step.
    capture(options, CLASS.name, |props| {
        X86::from_props_defaulting(props, Variant::I80486)
    })
}

fn collect(machine: &Machine, hosts: &HostObjects, table: &mut Table) {
    let paths = paths_of(machine, CLASS.name);
    for (index, cpu) in captured::<X86>(hosts, CLASS.name).iter().enumerate() {
        let name = label(&paths, index);
        table.note(
            &name,
            &format!("engine={}", kebab(&format!("{:?}", cpu.engine()))),
        );
        let Some(stats) = cpu.jit_stats() else {
            continue;
        };
        let rows = [
            ("blocks", stats.blocks),
            ("compiled", stats.compiled),
            ("chained", stats.chained),
            ("translated", stats.translated),
            ("invalidated", stats.invalidated),
            ("retired", stats.retired),
            ("interpreted", stats.interpreted),
        ];
        emit(table, &name, &rows);
    }
}
