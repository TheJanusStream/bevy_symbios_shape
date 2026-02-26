//! A comprehensive showcase of `bevy_symbios_shape`.
//!
//! Features demonstrated:
//! - Extrude, Scale, Translate, Taper
//! - Comp(Faces) with Top/Side selectors
//! - Split (Absolute, Relative `'`, and Floating `~` modes)
//! - Repeat (X and Y tiling)
//! - Stochastic rules (weight%)
//! - Material propagation (`Mat`)
//!
//! Run with:
//!   cargo run --example complex_architecture

use bevy::{color::palettes::css::WHITE, prelude::*};
use bevy_symbios_shape::prelude::*;
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3, grammar::parse_ops};

/// Marker component so the orbit system can find the directional light.
#[derive(Component)]
struct SunLight;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, BevySymbiosShapePlugin))
        .add_systems(Startup, (setup_scene, setup_materials, spawn_skyscraper))
        .add_systems(Update, orbit_sun)
        .run();
}

/// Slowly orbits the directional light around the building at a fixed elevation.
fn orbit_sun(time: Res<Time>, mut query: Query<&mut Transform, With<SunLight>>) {
    // One full orbit every 20 seconds.
    let angle = time.elapsed_secs() * std::f32::consts::TAU / 20.0;
    let radius = 60.0_f32;
    let height = 50.0_f32;
    let target = Vec3::new(6.0, 15.0, 6.0); // centre of the building

    for mut transform in &mut query {
        let x = target.x + radius * angle.cos();
        let z = target.z + radius * angle.sin();
        *transform = Transform::from_xyz(x, height, z).looking_at(target, Vec3::Y);
    }
}

fn setup_scene(mut commands: Commands) {
    // ── Environment ──────────────────────────────────────────────────────────

    // ambient light
    commands.insert_resource(GlobalAmbientLight {
        color: WHITE.into(),
        brightness: 300.0,
        ..default()
    });

    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(60.0, 50.0, 80.0).looking_at(Vec3::new(6.0, 15.0, 6.0), Vec3::Y),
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

    // A simple ground plane to anchor the building
    commands.spawn((
        Mesh3d(Handle::default()), // We don't strictly need a mesh for this demo, but just in case
        Transform::from_xyz(0.0, -0.1, 0.0),
    ));
}

/// Populates the ShapeRegistry with specific materials so the `Mat("...")` ops
/// resolve to real Bevy StandardMaterials rather than the fallback color.
fn setup_materials(
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    registry.register_material("Concrete", materials.add(Color::srgb(0.5, 0.5, 0.5)));
    registry.register_material("Brick", materials.add(Color::srgb(0.6, 0.3, 0.2)));
    registry.register_material("Wood", materials.add(Color::srgb(0.4, 0.2, 0.1)));

    // Windows
    registry.register_material(
        "Glass",
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.6, 0.8, 0.9),
            metallic: 0.3, // Reduced from 0.8 to show diffuse color
            perceptual_roughness: 0.1,
            ..default()
        }),
    );
    registry.register_material(
        "DarkGlass",
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.1, 0.15, 0.2),
            metallic: 0.5, // Reduced from 0.9
            perceptual_roughness: 0.05,
            ..default()
        }),
    );

    // The Spire
    registry.register_material(
        "Gold",
        materials.add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.8, 0.1),
            metallic: 0.6, // Reduced from 1.0 to reflect Ambient Light
            perceptual_roughness: 0.2,
            ..default()
        }),
    );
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
    // We start with a 12x12 footprint.
    // Extrude it 40m high, then split vertically into a Podium (bottom 6m) and a Tower.
    interp.add_rule(
        "Lot",
        parse_ops("Extrude(40) Split(Y) { 6: Podium | ~1: Tower }").unwrap(),
    );

    // The Podium extracts its faces. The Top becomes a FlatRoof, the Sides become the facade.
    interp.add_rule(
        "Podium",
        parse_ops("Comp(Faces) { Top: FlatRoof | Side: PodiumFacade }").unwrap(),
    );

    // The Tower steps inward. If the parent is 12x12, scaling X and Z by 0.8 makes it 9.6x9.6.
    // To center it, we translate by 1.2 on X and Z. Then we extract its faces.
    interp.add_rule(
        "Tower", 
        parse_ops("Translate(1.2, 0.0, 1.2) Scale(0.8, 1.0, 0.8) Comp(Faces) { Top: Spire | Side: TowerFacade }").unwrap()
    );

    // ── 2. The Podium (Ground Level) ─────────────────────────────────────────
    // Tile the podium facade every 4 meters along the local X axis.
    interp.add_rule(
        "PodiumFacade",
        parse_ops("Repeat(X, 4.0) { RetailBay }").unwrap(),
    );

    // STOCHASTIC RULE: 80% chance of a shop window, 20% chance of a wooden entrance.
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
                    parse_ops("Split(X) { 1.0: Pillar | ~1: Entrance   | 1.0: Pillar }").unwrap(),
                ),
            ],
        )
        .unwrap();

    // Leaf nodes assigning materials and implicit mesh instances.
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
    // Tile vertically every 3.5 meters to create floors.
    interp.add_rule(
        "TowerFacade",
        parse_ops("Repeat(Y, 3.5) { TowerFloor }").unwrap(),
    );

    // Tile horizontally every 2.5 meters to create window bays.
    interp.add_rule(
        "TowerFloor",
        parse_ops("Repeat(X, 2.5) { OfficeBay }").unwrap(),
    );

    // Use RELATIVE splitting (') for the bay layout. 10% wall on edges, 80% window in center.
    interp.add_rule(
        "OfficeBay",
        parse_ops("Split(X) { '0.1: BrickWall | '0.8: OfficeWindow | '0.1: BrickWall }").unwrap(),
    );

    // Use ABSOLUTE/FLOATING split for the window vertical layout.
    // 0.8m brick sill at the bottom, 0.4m lintel at top, glass fills the rest.
    interp.add_rule(
        "OfficeWindow",
        parse_ops("Split(Y) { 0.8: BrickWall | ~1: GlassPane | 0.4: BrickWall }").unwrap(),
    );

    interp.add_rule(
        "BrickWall",
        parse_ops("Mat(\"Brick\") I(\"WallMesh\")").unwrap(),
    );

    // STOCHASTIC RULE: Mix light and dark glass.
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

    // TAPER operation: Extrude up 8 meters, then collapse the top points to form a pyramid.
    interp.add_rule(
        "Spire",
        parse_ops("Extrude(8) Taper(1.0) Mat(\"Gold\") I(\"SpireMesh\")").unwrap(),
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
