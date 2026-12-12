//! What the integration tests share: the catalog they build their boards
//! from, under the names the rsemu umbrella crate gives it.
//!
//! These files came from rsemu's `tests/`, where `rsemu::machine::catalog`
//! composed every family in the build. Here the catalog is this crate alone,
//! because the boards these tests build are a clock, RAM and an x86 core.
//! `machine` below is rsemu-core's module with that catalog added, so a
//! moved file changes its `rsemu::` prefix and nothing else.

// Every test binary includes this module and each uses a different part.
#![allow(dead_code, unused_imports, unreachable_pub)]

/// rsemu-core's `machine` module, plus [`catalog`](machine::catalog).
pub mod machine {
    pub use rsemu_core::machine::*;

    /// The composed catalog: the free functions rsemu's
    /// `machine::catalog` has, over the families this crate's tests need.
    pub mod catalog {
        use rsemu_core::Registry;
        use rsemu_core::Result;
        use rsemu_core::machine::{Bindings, BuildOptions, Catalog, CatalogEntry, ClassTable};

        /// Every family the tests' boards name.
        ///
        /// # Errors
        ///
        /// If two families claim the same class.
        pub fn compose() -> Result<Catalog> {
            let mut c = Catalog::new();
            rsemu_cpu_x86::register(&mut c)?;
            Ok(c)
        }

        fn composed() -> Catalog {
            compose().expect("this build's families compose")
        }

        /// The device classes the families register.
        pub fn registry() -> Result<Registry> {
            Ok(compose()?.registry().clone())
        }

        /// The families' bindings.
        pub fn bindings() -> Result<Bindings> {
            Ok(compose()?.bindings().clone())
        }

        /// The validator's class table.
        pub fn classes() -> ClassTable {
            composed().classes().clone()
        }

        /// Build options wired to the families' classes, bindings, shipped
        /// descriptions and snapshot migrations.
        pub fn build_options() -> Result<BuildOptions> {
            Ok(compose()?.build_options())
        }

        /// One shipped board by name, with or without its `.machine` suffix.
        pub fn machine(name: &str) -> Option<&'static CatalogEntry> {
            compose().ok()?.machine(name)
        }
    }
}
