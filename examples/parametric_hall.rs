//! A civic hall that shows off the `symbios-shape` 0.3 language.
//!
//! One grammar, driven entirely from outside by attributes and styles — no
//! rule text changes between the variants you can toggle at runtime.
//!
//! Language features demonstrated:
//! - `attr` / `const` declarations and `style … extends …` registers,
//!   selected live with [`Interpreter::set_style`]
//! - Expressions in arguments (`Extrude(Floors * FloorH)`,
//!   `Size(scope.x, …)`) and `rand(..)` for per-shape variation
//! - Guarded variants (`when(scope.x < 3): … | else: …`) so narrow faces
//!   degrade to plain wall instead of cramming a colonnade in
//! - Rhythm groups (`{ 0.6: Column | ~1: Opening }*`) tiling between fixed
//!   bookend piers
//! - `Pick("winStyle")` — every window in the building agrees on one variant
//! - `ShapeL` footprint carving, `Scatter` planting, `Label` classing,
//!   `Roof(Hip, height=…)`, and `NIL`
//!
//! Plugin features demonstrated:
//! - [`ShapeRegistry::register_round_mesh`] — the colonnade's `Column`
//!   terminals render as tapered cylinders while the grammar keeps working
//!   in plain axis-aligned boxes
//! - [`TerminalLabel`] — the roof class is mirrored into the ECS and counted
//!
//! Controls:
//! - `1` / `2` / `3` — Modest / default / Grand prosperity register
//! - `R` — re-roll the seed
//! - `C` — toggle round columns
//!
//! Run with:
//!   cargo run --example parametric_hall

#[path = "support/common.rs"]
mod common;

use bevy::prelude::*;
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use bevy_symbios_shape::prelude::*;
use common::setup_lighting;
use symbios_shape::grammar::parse_statement;
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3};

/// The grammar. Every line is a statement: declarations first, then rules.
const GRAMMAR: &[&str] = &[
    // ── Declarations: the knobs a host can turn ──────────────────────────
    "const FloorH = 3.4",
    "attr Floors = 4",
    "style Modest { Floors = 2 }",
    "style Grand extends Modest { Floors = 6 }",
    // ── Massing: an L-plan wing around a planted court ───────────────────
    "Lot     --> ShapeL(7, 6) { Shape: Wing | Remainder: Court }",
    "Wing    --> Extrude(Floors * FloorH) Massing",
    "Massing --> Split(Y) { FloorH: Ground | ~1: Upper | 2.2: Cap }",
    // The court gets a scatter of shrubs; its ground plane stays bare.
    "Court   --> Scatter(Top, 7) { Shrub }",
    "Shrub   --> Size(rand(0.5, 0.9), rand(0.7, 1.3), rand(0.5, 0.9)) Mat(\"Foliage\") I(\"Shrub\")",
    // ── Ground storey: a colonnade that stands down on narrow faces ──────
    "Ground  --> Comp(Faces) { Side: Portico | Bottom: NIL | Top: NIL }",
    "Portico --> when(scope.x < 3): StoneWall \
                 | else: Split(X) { 0.5: StoneWall | { 0.6: Column | ~1: Opening }* | 0.5: StoneWall }",
    // Extruding a face scope pushes it out along the normal, so the column
    // stands proud of the wall; `register_round_mesh` makes it cylindrical.
    "Column  --> Extrude(0.6) Taper(0.14) Mat(\"Marble\") I(\"Column\")",
    "Opening --> Extrude(0.08) Mat(\"Shade\") I(\"Shade\")",
    // ── Upper storeys: bays with one coherent window style ───────────────
    "Upper   --> Comp(Faces) { Side: FloorBands | Top: NIL | Bottom: NIL }",
    // Bands before bays: without the vertical tile, extra storeys would
    // stretch a single window row over the whole elevation.
    "FloorBands --> Repeat(Y, FloorH) { Facade }",
    "Facade  --> when(scope.x < 2.5): StoneWall | else: Repeat(X, 2.4) { Bay }",
    "Bay     --> Split(X) { ~1: StoneWall | 1.3: WinSlot | ~1: StoneWall }",
    "WinSlot --> Split(Y) { 0.9: StoneWall | 1.9: Win | ~1: StoneWall }",
    // Same key everywhere → the whole building agrees on one window style.
    "Win     --> Pick(\"winStyle\") { 55% WinPlain | 45% WinMullioned }",
    "WinPlain     --> Extrude(0.12) Mat(\"Glass\") I(\"Pane\")",
    "WinMullioned --> Split(Y) { ~1: Pane | 0.12: Mullion | ~1: Pane }",
    "Pane    --> Extrude(0.12) Mat(\"Glass\") I(\"Pane\")",
    "Mullion --> Extrude(0.16) Mat(\"Marble\") I(\"Mullion\")",
    // ── Roof: one target rise, whatever the wing's width ─────────────────
    "Cap     --> Roof(Hip, height=2.2, overhang=0.4) { Slope: Tiles | _: StoneWall }",
    "Tiles   --> Label(\"roof\") Mat(\"Tile\") I(\"Tile\")",
    // ── Shared terminals ─────────────────────────────────────────────────
    "StoneWall --> Extrude(0.35) Mat(\"Stone\") I(\"Wall\")",
];

/// Which prosperity register is active, plus the current seed and whether
/// columns render round. Changing any of these rebuilds the hall.
#[derive(Resource)]
struct HallSettings {
    style: Option<&'static str>,
    seed: u64,
    round_columns: bool,
    dirty: bool,
}

impl Default for HallSettings {
    fn default() -> Self {
        Self {
            style: None,
            seed: 7,
            round_columns: true,
            dirty: true,
        }
    }
}

/// The spawned hall root, so it can be despawned on rebuild.
#[derive(Resource, Default)]
struct HallRoot(Option<Entity>);

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_plugins(PanOrbitCameraPlugin)
        .add_plugins(BevySymbiosShapePlugin)
        .init_resource::<HallSettings>()
        .init_resource::<HallRoot>()
        .add_systems(Startup, (setup_scene, setup_lighting, setup_materials))
        .add_systems(Update, (handle_input, rebuild_hall, report_labels).chain())
        .run();
}

fn setup_scene(mut commands: Commands) {
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(26.0, 20.0, 26.0).looking_at(Vec3::new(0.0, 6.0, 0.0), Vec3::Y),
        PanOrbitCamera::default(),
    ));
}

/// Registers the palette and opts the colonnade into round rendering.
fn setup_materials(
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut solid = |r: f32, g: f32, b: f32, rough: f32| -> Handle<StandardMaterial> {
        materials.add(StandardMaterial {
            base_color: Color::srgb(r, g, b),
            perceptual_roughness: rough,
            ..default()
        })
    };

    registry.register_material("Stone", solid(0.72, 0.69, 0.62, 0.9));
    registry.register_material("Marble", solid(0.90, 0.89, 0.85, 0.35));
    registry.register_material("Tile", solid(0.45, 0.24, 0.18, 0.8));
    registry.register_material("Foliage", solid(0.24, 0.42, 0.20, 0.95));
    registry.register_material("Shade", solid(0.06, 0.06, 0.08, 1.0));
    registry.register_material(
        "Glass",
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.55, 0.72, 0.85),
            perceptual_roughness: 0.15,
            metallic: 0.2,
            ..default()
        }),
    );
    registry.default_material = Some(materials.add(StandardMaterial::default()));

    // Round rendering is a per-asset-ID rendering choice; the grammar is
    // unchanged and still reasons in boxes.
    registry.register_round_mesh("Column");
    registry.register_round_mesh("Shrub");
    registry.set_round_segments(20);
}

fn handle_input(keys: Res<ButtonInput<KeyCode>>, mut settings: ResMut<HallSettings>) {
    let set = |s: &mut HallSettings, style: Option<&'static str>| {
        s.style = style;
        s.dirty = true;
    };
    if keys.just_pressed(KeyCode::Digit1) {
        set(&mut settings, Some("Modest"));
    } else if keys.just_pressed(KeyCode::Digit2) {
        set(&mut settings, None);
    } else if keys.just_pressed(KeyCode::Digit3) {
        set(&mut settings, Some("Grand"));
    }
    if keys.just_pressed(KeyCode::KeyR) {
        settings.seed = settings.seed.wrapping_add(1);
        settings.dirty = true;
    }
    if keys.just_pressed(KeyCode::KeyC) {
        settings.round_columns = !settings.round_columns;
        settings.dirty = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn rebuild_hall(
    mut commands: Commands,
    mut settings: ResMut<HallSettings>,
    mut root: ResMut<HallRoot>,
    mut registry: ResMut<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut cache: ResMut<ShapeMeshCache>,
) {
    if !settings.dirty {
        return;
    }
    settings.dirty = false;

    // Round-column toggle: re-register (or clear) before deriving. A fresh
    // registry keeps the demo honest about what the opt-in controls.
    let round_segments = registry.round_segments();
    let mut fresh = ShapeRegistry::new();
    fresh.default_material = registry.default_material.clone();
    for id in ["Stone", "Marble", "Tile", "Foliage", "Shade", "Glass"] {
        if let Some(h) = registry.resolve_material(Some(id)) {
            fresh.register_material(id, h);
        }
    }
    fresh.set_round_segments(round_segments);
    if settings.round_columns {
        fresh.register_round_mesh("Column");
        fresh.register_round_mesh("Shrub");
    }
    *registry = fresh;

    let mut interp = Interpreter::new();
    for line in GRAMMAR {
        match parse_statement(line) {
            Ok(stmt) => {
                if let Err(e) = interp.add_statement(stmt) {
                    error!("rule rejected: {e}\n  {line}");
                    return;
                }
            }
            Err(e) => {
                error!("parse error: {e}\n  {line}");
                return;
            }
        }
    }
    if let Some(style) = settings.style
        && let Err(e) = interp.set_style(style)
    {
        error!("{e}");
        return;
    }
    interp.seed = settings.seed;

    if let Some(old) = root.0.take() {
        commands.entity(old).despawn();
    }

    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, DVec3::new(18.0, 0.0, 16.0));
    match commands.spawn_shape(
        &interp,
        footprint,
        "Lot",
        &registry,
        &mut meshes,
        &mut materials,
        &mut cache,
    ) {
        Ok(entity) => {
            // Centre the L-plan on the origin (grammars build corner-out).
            commands
                .entity(entity)
                .insert(Transform::from_xyz(-9.0, 0.0, -8.0));
            root.0 = Some(entity);
            info!(
                "hall rebuilt — style {:?}, seed {}, round columns {} | mesh cache {}/{:?} \
                 (hits {}, misses {}, evictions {})",
                settings.style.unwrap_or("default"),
                settings.seed,
                settings.round_columns,
                cache.len(),
                cache.capacity(),
                cache.hits(),
                cache.misses(),
                cache.evictions(),
            );
        }
        Err(e) => error!("derivation failed: {e}"),
    }
}

/// Counts the terminals the grammar classed as roof, proving the label
/// survived the trip into the ECS.
fn report_labels(
    settings: Res<HallSettings>,
    labels: Query<&TerminalLabel>,
    mut last: Local<usize>,
) {
    if settings.dirty {
        return;
    }
    let roof = labels.iter().filter(|l| l.is("roof")).count();
    if roof != *last {
        *last = roof;
        info!("Label(\"roof\") terminals in the ECS: {roof}");
    }
}
