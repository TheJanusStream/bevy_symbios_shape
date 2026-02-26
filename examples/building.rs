//! Basic building example for `bevy_symbios_shape`.
//!
//! Demonstrates the full pipeline:
//!   1. Build a shape grammar with `Interpreter` rules.
//!   2. Register `StandardMaterial` handles in `ShapeRegistry` — initial placeholder colors.
//!   3. Spawn async `PendingTexture` tasks (brick, plank, window, shingle).
//!   4. Call `commands.spawn_shape(...)` to derive and spawn the entity hierarchy.
//!   5. `apply_textures` swaps in albedo + normal maps as each task completes.
//!
//! Run with:
//!   cargo run --example building

use bevy::prelude::*;
use bevy_symbios_shape::prelude::*;
use bevy_symbios_texture::{
    SymbiosTexturePlugin,
    async_gen::{PendingTexture, TextureReady},
    brick::BrickConfig,
    plank::PlankConfig,
    shingle::ShingleConfig,
    window::WindowConfig,
};
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3, grammar::parse_ops};

/// Tags an async texture task entity with the `StandardMaterial` it should update.
#[derive(Component)]
struct PendingMaterialTexture(Handle<StandardMaterial>);

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, BevySymbiosShapePlugin, SymbiosTexturePlugin))
        .add_systems(Startup, setup_scene)
        .add_systems(Startup, (setup_materials, spawn_building).chain())
        .add_systems(Update, apply_textures)
        .run();
}

fn setup_scene(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(20.0, 20.0, 30.0).looking_at(Vec3::new(5.0, 6.0, 5.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(10.0, 20.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

/// Creates placeholder materials, registers them in `ShapeRegistry`, and spawns async
/// texture generation tasks. Each task entity carries a `PendingMaterialTexture` so
/// `apply_textures` knows which handle to update when generation finishes.
fn setup_materials(
    mut commands: Commands,
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Ground-floor facade — brick
    let brick = materials.add(StandardMaterial {
        base_color: Color::srgb(0.6, 0.3, 0.2),
        perceptual_roughness: 0.8,
        ..default()
    });
    registry.register_material("Brick", brick.clone());
    commands.spawn((
        PendingTexture::brick(BrickConfig::default(), 512, 512),
        PendingMaterialTexture(brick),
    ));

    // Upper-floor wall panels — wood plank siding
    let plank = materials.add(StandardMaterial {
        base_color: Color::srgb(0.55, 0.45, 0.35),
        perceptual_roughness: 0.7,
        ..default()
    });
    registry.register_material("Plank", plank.clone());
    commands.spawn((
        PendingTexture::plank(PlankConfig::default(), 512, 512),
        PendingMaterialTexture(plank),
    ));

    // Window bays — alpha-masked window panes
    let window = materials.add(StandardMaterial {
        base_color: Color::srgb(0.6, 0.8, 0.9),
        perceptual_roughness: 0.1,
        alpha_mode: AlphaMode::Mask(0.5),
        ..default()
    });
    registry.register_material("Window", window.clone());
    commands.spawn((
        PendingTexture::window(WindowConfig::default(), 512, 512),
        PendingMaterialTexture(window),
    ));

    // Roof — overlapping shingles
    let shingle = materials.add(StandardMaterial {
        base_color: Color::srgb(0.3, 0.3, 0.35),
        perceptual_roughness: 0.9,
        ..default()
    });
    registry.register_material("Shingle", shingle.clone());
    commands.spawn((
        PendingTexture::shingle(ShingleConfig::default(), 512, 512),
        PendingMaterialTexture(shingle),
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
    // Ground:  brick facade
    // Upper:   tiled bays with plank walls and window panes
    // Roof:    tapered shingle frustum

    let mut interp = Interpreter::new();

    interp.add_rule(
        "Lot",
        parse_ops("Extrude(12) Split(Y) { 3: Ground | ~1: Upper | 2: Roof }").unwrap(),
    );
    interp.add_rule(
        "Ground",
        parse_ops(r#"Mat("Brick") I("GroundFloor")"#).unwrap(),
    );
    // Repeat tiles the facade at 2.5 m intervals; floating slots fill each bay proportionally.
    interp.add_rule("Upper", parse_ops("Repeat(X, 2.5) { Bay }").unwrap());
    interp.add_rule(
        "Bay",
        parse_ops("Split(X) { ~1: Wall | ~2: WindowPane | ~1: Wall }").unwrap(),
    );
    interp.add_rule("Wall", parse_ops(r#"Mat("Plank") I("WallMesh")"#).unwrap());
    interp.add_rule(
        "WindowPane",
        parse_ops(r#"Mat("Window") I("WindowMesh")"#).unwrap(),
    );
    interp.add_rule(
        "Roof",
        parse_ops(r#"Taper(0.8) Mat("Shingle") I("RoofMesh")"#).unwrap(),
    );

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

/// Applies generated albedo + normal textures to their target material once ready.
fn apply_textures(
    mut commands: Commands,
    ready_q: Query<(Entity, &TextureReady, &PendingMaterialTexture)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for (entity, ready, PendingMaterialTexture(mat_handle)) in &ready_q {
        if let Some(mat) = materials.get_mut(mat_handle) {
            mat.base_color_texture = Some(ready.0.albedo.clone());
            mat.normal_map_texture = Some(ready.0.normal.clone());
        }
        commands.entity(entity).despawn();
    }
}
