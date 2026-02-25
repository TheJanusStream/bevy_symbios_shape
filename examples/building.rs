//! Basic building example for `bevy_symbios_shape`.
//!
//! Demonstrates the full pipeline:
//!   1. Build a shape grammar with `Interpreter` rules.
//!   2. Call `commands.spawn_shape(...)` to derive and spawn the entity hierarchy.
//!   3. All geometry falls back to procedural tapered cuboids (no assets required).
//!
//! Run with:
//!   cargo run --example building

use bevy::prelude::*;
use bevy_symbios_shape::prelude::*;
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3, grammar::parse_ops};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, BevySymbiosShapePlugin))
        .add_systems(Startup, (setup_scene, spawn_building))
        .run();
}

fn setup_scene(mut commands: Commands) {
    // Camera
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(20.0, 20.0, 30.0).looking_at(Vec3::new(5.0, 6.0, 5.0), Vec3::Y),
    ));

    // Directional light
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(10.0, 20.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

fn spawn_building(
    mut commands: Commands,
    registry: Res<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // ── Grammar definition ──────────────────────────────────────────────────
    //
    // Lot (10m × 10m footprint):
    //   Extrude to 12m → Split Y into Ground (3m) | Upper (floating) | Roof (2m)
    // Ground: stamped as "GroundFloor" mesh
    // Upper:  Split X into Wall | Window | Wall pattern
    // Roof:   Tapered 80% → "Roof" mesh (a frustum)

    let mut interp = Interpreter::new();

    interp.add_rule(
        "Lot",
        parse_ops("Extrude(12) Split(Y) { 3: Ground | ~1: Upper | 2: Roof }").unwrap(),
    );
    interp.add_rule("Ground", parse_ops(r#"I("GroundFloor")"#).unwrap());
    // Repeat tiles the facade at 2.5m intervals; floating slots fill each bay proportionally.
    interp.add_rule("Upper", parse_ops("Repeat(X, 2.5) { Bay }").unwrap());
    interp.add_rule(
        "Bay",
        parse_ops("Split(X) { ~1: Wall | ~2: Window | ~1: Wall }").unwrap(),
    );
    interp.add_rule("Roof", parse_ops(r#"Taper(0.8) I("Roof")"#).unwrap());

    // ── Root scope: 10m × 0m × 10m footprint at world origin ───────────────
    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, DVec3::new(10.0, 0.0, 10.0));

    match commands.spawn_shape(
        &interp,
        footprint,
        "Lot",
        &registry,
        &mut meshes,
        &mut materials,
    ) {
        Ok(entity) => info!("Spawned building as entity {:?}", entity),
        Err(e) => error!("Shape grammar derivation failed: {e}"),
    }
}
