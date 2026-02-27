//! Basic building example for `bevy_symbios_shape`.
//!
//! Demonstrates the full pipeline:
//!   1. Build a shape grammar with `Interpreter` rules.
//!   2. Register `StandardMaterial` handles in `ShapeRegistry`.
//!   3. Spawn async `PendingTexture` tasks (concrete, stucco, metal, window, shingle).
//!   4. Call `commands.spawn_shape(...)` to derive and spawn the entity hierarchy.
//!   5. `apply_textures` swaps in albedo + normal + ORM maps as each task completes.
//!
//! Grammar features showcased:
//!   - Extrude, Split(Y) for vertical massing
//!   - Comp(Faces) to extract face scopes from a volume
//!   - Repeat(X) for horizontal bay tiling on face scopes
//!   - Offset(-r) for inset window frames on face scopes
//!   - Roof(Hip, angle, overhang) for a proper sloped roof
//!
//! Run with:
//!   cargo run --example building

use bevy::prelude::*;
use bevy_symbios_shape::prelude::*;
use bevy_symbios_texture::{
    SymbiosTexturePlugin,
    async_gen::{PendingTexture, TextureReady},
    concrete::ConcreteConfig,
    metal::{MetalConfig, MetalStyle},
    pavers::PaversConfig,
    shingle::ShingleConfig,
    stucco::StuccoConfig,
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

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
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

    // Paved ground plane.
    let pavers = materials.add(StandardMaterial {
        base_color: Color::srgb(0.5, 0.48, 0.45),
        perceptual_roughness: 0.85,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(60.0, 60.0))),
        MeshMaterial3d(pavers),
        Transform::from_xyz(5.0, 0.0, 5.0),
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
    // Ground-floor facade — board-formed concrete
    let concrete = materials.add(StandardMaterial {
        base_color: Color::srgb(0.55, 0.54, 0.52),
        perceptual_roughness: 0.85,
        ..default()
    });
    registry.register_material("Concrete", concrete.clone());
    commands.spawn((
        PendingTexture::concrete(
            ConcreteConfig {
                formwork_lines: 4.0,
                pit_density: 0.05,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(concrete),
    ));

    // Upper-floor wall panels — smooth stucco render
    let stucco = materials.add(StandardMaterial {
        base_color: Color::srgb(0.88, 0.85, 0.80),
        perceptual_roughness: 0.7,
        ..default()
    });
    registry.register_material("Stucco", stucco.clone());
    commands.spawn((
        PendingTexture::stucco(StuccoConfig::default(), 512, 512),
        PendingMaterialTexture(stucco),
    ));

    // Window frame trim — brushed metal
    let metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.3, 0.3, 0.32),
        metallic: 0.8,
        perceptual_roughness: 0.35,
        ..default()
    });
    registry.register_material("Metal", metal.clone());
    commands.spawn((
        PendingTexture::metal(
            MetalConfig {
                style: MetalStyle::Brushed,
                roughness: 0.35,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(metal),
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

    // Paved ground — square pavers
    let pavers = materials.add(StandardMaterial {
        base_color: Color::srgb(0.5, 0.48, 0.45),
        perceptual_roughness: 0.85,
        ..default()
    });
    registry.register_material("Pavers", pavers.clone());
    commands.spawn((
        PendingTexture::pavers(PaversConfig::default(), 512, 512),
        PendingMaterialTexture(pavers),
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
    //   Extrude to 12m → Split Y into Ground (3m) | Upper (floating) | Roof (2.5m)
    //
    // Ground:  solid concrete block
    // Upper:   Comp(Faces) → side faces → Repeat(X) bays → Offset window frames
    // Roof:    Hip roof with 0.4 m overhang, shingle slopes

    let mut interp = Interpreter::new();

    interp.add_rule(
        "Lot",
        parse_ops("Extrude(12) Split(Y) { 3: Ground | ~1: Upper | 2.5: Roof }").unwrap(),
    );

    // Ground floor: solid concrete volume.
    interp.add_rule(
        "Ground",
        parse_ops(r#"Mat("Concrete") I("GroundFloor")"#).unwrap(),
    );

    // Upper floor: decompose into side faces, tile into bays, inset windows.
    // The `_` selector catches the Top/Bottom faces and drops them (no mesh).
    interp.add_rule(
        "Upper",
        parse_ops("Comp(Faces) { Side: UpperFacade }").unwrap(),
    );

    // Repeat tiles each facade face at 2.5 m intervals.
    interp.add_rule(
        "UpperFacade",
        parse_ops("Repeat(X, 2.5) { Bay }").unwrap(),
    );

    // Offset(-0.18) insets 18 cm on every edge of each bay:
    //   Border → stucco wall surround
    //   Inside → recessed window pane
    interp.add_rule(
        "Bay",
        parse_ops("Offset(-0.18) { Inside: WindowPane | Border: Wall }").unwrap(),
    );
    interp.add_rule("Wall", parse_ops(r#"Mat("Stucco") I("WallMesh")"#).unwrap());
    interp.add_rule(
        "WindowPane",
        parse_ops(r#"Mat("Window") I("WindowMesh")"#).unwrap(),
    );

    // Hip roof with 0.4 m eave overhang — four trapezoidal shingle slopes.
    interp.add_rule(
        "Roof",
        parse_ops("Roof(Hip, 35, 0.4) { Slope: RoofSlope }").unwrap(),
    );
    interp.add_rule(
        "RoofSlope",
        parse_ops(r#"Mat("Shingle") I("RoofMesh")"#).unwrap(),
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

/// Applies generated albedo + normal + ORM textures to their target material once ready.
fn apply_textures(
    mut commands: Commands,
    ready_q: Query<(Entity, &TextureReady, &PendingMaterialTexture)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for (entity, ready, PendingMaterialTexture(mat_handle)) in &ready_q {
        if let Some(mat) = materials.get_mut(mat_handle) {
            mat.base_color_texture = Some(ready.0.albedo.clone());
            mat.normal_map_texture = Some(ready.0.normal.clone());
            mat.metallic_roughness_texture = Some(ready.0.roughness.clone());
            mat.occlusion_texture = Some(ready.0.roughness.clone());
        }
        commands.entity(entity).despawn();
    }
}
