//! A comprehensive showcase of `bevy_symbios_shape`.
//!
//! Features demonstrated:
//! - Extrude, Scale, Translate, Taper
//! - Comp(Faces) with Top/Side selectors
//! - Split (Absolute, Relative `'`, and Floating `~` modes)
//! - Repeat (X and Y tiling on face scopes)
//! - Offset — window inset frames on face scopes
//! - Stochastic rules (weight%)
//! - Material propagation (`Mat`)
//! - Procedural textures via `bevy_symbios_texture`
//!   (rock/concrete, brick, stucco, metal, window, plank)
//!
//! Run with:
//!   cargo run --example complex_architecture

use bevy::{color::palettes::css::WHITE, prelude::*};
use bevy_symbios_shape::prelude::*;
use bevy_symbios_texture::{
    SymbiosTexturePlugin,
    async_gen::{PendingTexture, TextureReady},
    brick::BrickConfig,
    concrete::ConcreteConfig,
    metal::{MetalConfig, MetalStyle},
    plank::PlankConfig,
    stucco::StuccoConfig,
    window::WindowConfig,
};
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3, grammar::parse_ops};

/// Tags an async texture task entity with the `StandardMaterial` it should update.
#[derive(Component)]
struct PendingMaterialTexture(Handle<StandardMaterial>);

/// Marker component so the orbit system can find the directional light.
#[derive(Component)]
struct SunLight;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, BevySymbiosShapePlugin, SymbiosTexturePlugin))
        .add_systems(
            Startup,
            (setup_scene, (setup_materials, spawn_skyscraper).chain()),
        )
        .add_systems(Update, (orbit_sun, apply_textures))
        .run();
}

/// Slowly orbits the directional light around the building at a fixed elevation.
fn orbit_sun(time: Res<Time>, mut query: Query<&mut Transform, With<SunLight>>) {
    let angle = time.elapsed_secs() * std::f32::consts::TAU / 20.0;
    let radius = 60.0_f32;
    let height = 50.0_f32;
    let target = Vec3::new(6.0, 15.0, 6.0);

    for mut transform in &mut query {
        let x = target.x + radius * angle.cos();
        let z = target.z + radius * angle.sin();
        *transform = Transform::from_xyz(x, height, z).looking_at(target, Vec3::Y);
    }
}

fn setup_scene(mut commands: Commands) {
    commands.insert_resource(GlobalAmbientLight {
        color: WHITE.into(),
        brightness: 300.0,
        ..default()
    });

    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(40.0, 60.0, 70.0).looking_at(Vec3::new(6.0, 30.0, 6.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(10.0, 50.0, 20.0).looking_at(Vec3::ZERO, Vec3::Y),
        SunLight,
    ));
}

/// Creates placeholder materials with flat colors, registers them in `ShapeRegistry`,
/// and spawns async texture generation tasks. `apply_textures` swaps in the full
/// PBR maps (albedo + normal + roughness/ORM) as each task completes.
fn setup_materials(
    mut commands: Commands,
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // Concrete columns — rock / stone surface
    let concrete = materials.add(StandardMaterial {
        base_color: Color::srgb(0.55, 0.55, 0.55),
        perceptual_roughness: 0.85,
        ..default()
    });
    registry.register_material("Concrete", concrete.clone());
    commands.spawn((
        PendingTexture::concrete(
            ConcreteConfig {
                formwork_lines: 5.0,
                formwork_depth: 0.15,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(concrete),
    ));

    // Brick facade panels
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

    // Stucco render on podium base
    let stucco = materials.add(StandardMaterial {
        base_color: Color::srgb(0.85, 0.82, 0.78),
        perceptual_roughness: 0.75,
        ..default()
    });
    registry.register_material("Stucco", stucco.clone());
    commands.spawn((
        PendingTexture::stucco(
            StuccoConfig {
                roughness: 0.4,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(stucco),
    ));

    // Wood entrance doors — plank siding
    let wood = materials.add(StandardMaterial {
        base_color: Color::srgb(0.4, 0.2, 0.1),
        perceptual_roughness: 0.7,
        ..default()
    });
    registry.register_material("Wood", wood.clone());
    commands.spawn((
        PendingTexture::plank(PlankConfig::default(), 512, 512),
        PendingMaterialTexture(wood),
    ));

    // Tower windows — light glass with window-frame pattern
    let glass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.6, 0.8, 0.9),
        metallic: 0.1,
        perceptual_roughness: 0.1,
        alpha_mode: AlphaMode::Mask(0.5),
        ..default()
    });
    registry.register_material("Glass", glass.clone());
    commands.spawn((
        PendingTexture::window(WindowConfig::default(), 512, 512),
        PendingMaterialTexture(glass),
    ));

    // Tower windows — dark reflective glass variant
    let dark_glass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.15, 0.2),
        metallic: 0.3,
        perceptual_roughness: 0.05,
        alpha_mode: AlphaMode::Mask(0.5),
        ..default()
    });
    registry.register_material("DarkGlass", dark_glass.clone());
    commands.spawn((
        PendingTexture::window(
            WindowConfig {
                grime_level: 0.3,
                glass_opacity: 0.6,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(dark_glass),
    ));

    // Gold spire — brushed metal sheen
    let gold = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.8, 0.1),
        metallic: 0.8,
        perceptual_roughness: 0.25,
        ..default()
    });
    registry.register_material("Gold", gold.clone());
    commands.spawn((
        PendingTexture::metal(
            MetalConfig {
                style: MetalStyle::Brushed,
                color_metal: [1.0, 0.78, 0.1],
                rust_level: 0.0,
                roughness: 0.25,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(gold),
    ));
}

fn spawn_skyscraper(
    mut commands: Commands,
    registry: Res<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut interp = Interpreter::new();
    interp.seed = 101; // Deterministic random generation

    // ── 1. Massing & Setbacks ─────────────────────────────────────────────────
    interp.add_rule(
        "Lot",
        // Increase total extrusion to 48 to accommodate the 8m Spire inside the massing split
        parse_ops("Extrude(48) Split(Y) { 6: Podium | ~1: TowerMass }").unwrap(),
    );

    interp.add_rule(
        "Podium",
        parse_ops("Comp(Faces) { Top: FlatRoof | Side: PodiumFacade }").unwrap(),
    );

    interp.add_rule(
        "TowerMass",
        // Translate/Scale the bounding box first, then split it vertically into the Tower and Spire volumes
        parse_ops(
            "Translate(1.2, 0.0, 1.2) Scale(0.8, 1.0, 0.8) Split(Y) { ~1: Tower | 8: Spire }",
        )
        .unwrap(),
    );

    interp.add_rule(
        "Tower",
        parse_ops("Comp(Faces) { Top: FlatRoof | Side: TowerFacade }").unwrap(),
    );

    // ── 2. The Podium (Ground Level) ─────────────────────────────────────────
    interp.add_rule(
        "PodiumFacade",
        parse_ops("Repeat(X, 4.0) { RetailBay }").unwrap(),
    );

    // STOCHASTIC RULE: 80% shop window, 20% wooden entrance.
    interp
        .add_weighted_rules(
            "RetailBay",
            vec![
                (
                    80.0,
                    parse_ops("Split(X) { 0.5: Pillar | ~1: ShopWindow | 0.5: Pillar }").unwrap(),
                ),
                (
                    20.0,
                    parse_ops("Split(X) { 1.0: Pillar | ~1: Entrance | 1.0: Pillar }").unwrap(),
                ),
            ],
        )
        .unwrap();

    interp.add_rule(
        "Pillar",
        parse_ops("Mat(\"Concrete\") I(\"PillarMesh\")").unwrap(),
    );
    interp.add_rule(
        "ShopWindow",
        parse_ops("Mat(\"Glass\") I(\"GlassMesh\")").unwrap(),
    );
    interp.add_rule(
        "Entrance",
        parse_ops("Mat(\"Wood\") I(\"DoorMesh\")").unwrap(),
    );

    // ── 3. The Tower (Upper Floors) ──────────────────────────────────────────
    // Face scopes from Comp(Faces) have size.z = 0 (outward normal direction).
    // Use Y for vertical tiling/splitting, X for horizontal.
    interp.add_rule(
        "TowerFacade",
        parse_ops("Repeat(Y, 3.5) { TowerFloor }").unwrap(),
    );

    // Tile horizontally every 2.5 meters to create window bays.
    interp.add_rule(
        "TowerFloor",
        parse_ops("Repeat(X, 2.5) { OfficeBay }").unwrap(),
    );

    // Use Offset to create inset window frames — cleaner than manual Split chains.
    // The Offset(-0.28) insets 28 cm on all four edges of each bay.
    interp.add_rule(
        "OfficeBay",
        parse_ops("Offset(-0.28) { Inside: GlassPane | Border: BrickWall }").unwrap(),
    );

    interp.add_rule(
        "BrickWall",
        parse_ops("Mat(\"Brick\") I(\"WallMesh\")").unwrap(),
    );

    // STOCHASTIC RULE: Mix light and dark glass across the tower.
    interp
        .add_weighted_rules(
            "GlassPane",
            vec![
                (70.0, parse_ops("Mat(\"Glass\") I(\"WindowMesh\")").unwrap()),
                (
                    30.0,
                    parse_ops("Mat(\"DarkGlass\") I(\"WindowMesh\")").unwrap(),
                ),
            ],
        )
        .unwrap();

    // ── 4. Roof & Accents ────────────────────────────────────────────────────
    interp.add_rule(
        "FlatRoof",
        parse_ops("Mat(\"Concrete\") I(\"RoofMesh\")").unwrap(),
    );

    interp.add_rule(
        "Spire",
        // No Extrude needed! It inherits a perfectly aligned Y-up volume from the split.
        parse_ops("Taper(1.0) Mat(\"Gold\") I(\"SpireMesh\")").unwrap(),
    );
    // ── Root scope: 12m × 0m × 12m footprint at world origin ───────────────
    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, DVec3::new(12.0, 0.0, 12.0));

    info!("Deriving Skyscraper Grammar...");
    match commands.spawn_shape(
        &interp,
        footprint,
        "Lot",
        &registry,
        &mut meshes,
        &mut materials,
    ) {
        Ok(entity) => info!("Successfully spawned skyscraper (Entity {:?})", entity),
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
