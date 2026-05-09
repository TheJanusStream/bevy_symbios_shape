//! # bevy_symbios_shape
//!
//! Bevy integration for [`symbios-shape`](https://crates.io/crates/symbios-shape) —
//! a CGA Shape Grammar engine for procedural architecture.
//!
//! ## Quick start
//!
//! ```ignore
//! use bevy::prelude::*;
//! use bevy_symbios_shape::prelude::*;
//! use symbios_shape::{Interpreter, Scope, grammar::parse_ops};
//!
//! fn main() {
//!     App::new()
//!         .add_plugins((DefaultPlugins, BevySymbiosShapePlugin))
//!         .add_systems(Startup, setup)
//!         .run();
//! }
//!
//! fn setup(
//!     mut commands: Commands,
//!     registry: Res<ShapeRegistry>,
//!     mut meshes: ResMut<Assets<Mesh>>,
//!     mut materials: ResMut<Assets<StandardMaterial>>,
//!     mut cache: ResMut<ShapeMeshCache>,
//! ) {
//!     let mut interp = Interpreter::new();
//!     interp.add_rule("Lot",    parse_ops("Extrude(12) Split(Y) { 3: Ground | ~1: Upper | 2: Roof }").unwrap());
//!     interp.add_rule("Ground", parse_ops(r#"I("GroundFloor")"#).unwrap());
//!     interp.add_rule("Upper",  parse_ops(r#"I("Floor")"#).unwrap());
//!     interp.add_rule("Roof",   parse_ops(r#"Taper(0.8) I("Roof")"#).unwrap());
//!
//!     let footprint = Scope::new(
//!         symbios_shape::Vec3::ZERO,
//!         symbios_shape::Quat::IDENTITY,
//!         symbios_shape::Vec3::new(10.0, 0.0, 10.0),
//!     );
//!
//!     commands
//!         .spawn_shape(&interp, footprint, "Lot", &registry, &mut meshes, &mut materials, &mut cache)
//!         .unwrap();
//! }
//! ```
//!
//! ## Modules
//!
//! | Module | Purpose |
//! |---|---|
//! | [`transform`] | `scope_to_transform` — Sim-to-Real coordinate translation |
//! | [`mesh`] | `build_profiled_mesh` / `build_tapered_cuboid` — procedural mesh generation |
//! | [`registry`] | [`ShapeRegistry`] — asset routing table |
//! | [`spawner`] | [`SpawnShapeExt`] — `Commands` extension trait |

pub mod cache;
pub mod events;
pub mod mass;
pub mod mesh;
#[cfg(feature = "mutation")]
pub mod mutation;
pub mod query;
pub mod registry;
pub mod snap;
pub mod spawner;
pub mod transform;

pub use cache::ShapeMeshCache;
pub use events::{
    SpawnShapeFailed, SpawnShapeRequest, SpawnShapeSpawned, SpawnShapeSystems, handle_spawn_request,
};
pub use mass::TerminalMass;
#[cfg(feature = "mutation")]
pub use mutation::{
    MaterialMutationPlugin, MaterialTextureMutated, MutateMaterialsRequest, TextureConfigStore,
    handle_mutate_request, mutate_texture_config,
};
pub use query::LastDerivedModel;
pub use registry::ShapeRegistry;
pub use snap::{SnapPlane, SnapPlanes};
pub use spawner::SpawnShapeExt;
pub use transform::scope_to_transform;

pub use symbios_shape::{Material, TerminalQuery, obb_overlap};

/// Convenience re-exports for the most common types.
pub mod prelude {
    pub use crate::BevySymbiosShapePlugin;
    pub use crate::cache::ShapeMeshCache;
    pub use crate::events::{
        SpawnShapeFailed, SpawnShapeRequest, SpawnShapeSpawned, SpawnShapeSystems,
    };
    pub use crate::mass::TerminalMass;
    pub use crate::query::LastDerivedModel;
    pub use crate::registry::ShapeRegistry;
    pub use crate::snap::{SnapPlane, SnapPlanes};
    pub use crate::spawner::SpawnShapeExt;
    pub use crate::transform::scope_to_transform;
    pub use symbios_shape::{TerminalQuery, obb_overlap};

    #[cfg(feature = "mutation")]
    pub use crate::mutation::{
        MaterialMutationPlugin, MaterialTextureMutated, MutateMaterialsRequest, TextureConfigStore,
    };
}

/// Bevy plugin that registers [`ShapeRegistry`] as a default resource.
///
/// Add this plugin to your [`App`] alongside [`DefaultPlugins`]:
///
/// ```ignore
/// App::new()
///     .add_plugins((DefaultPlugins, BevySymbiosShapePlugin))
///     // ...
/// ```
///
/// After the plugin is added, [`ShapeRegistry`] is available as a [`Resource`].
/// Populate it in a startup system before calling [`SpawnShapeExt::spawn_shape`].
///
/// [`App`]: bevy::prelude::App
/// [`DefaultPlugins`]: bevy::prelude::DefaultPlugins
/// [`Resource`]: bevy::prelude::Resource
pub struct BevySymbiosShapePlugin;

impl bevy::prelude::Plugin for BevySymbiosShapePlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.init_resource::<ShapeRegistry>()
            .init_resource::<SnapPlanes>()
            .init_resource::<LastDerivedModel>()
            .init_resource::<ShapeMeshCache>()
            .add_observer(handle_spawn_request);
    }
}
