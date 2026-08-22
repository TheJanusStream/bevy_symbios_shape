//! End-to-end coverage for the `symbios-shape` 0.3 language flowing through
//! the plugin's spawn path: statements and styles steer the derivation,
//! occlusion labels reach the ECS, and round registration changes the baked
//! geometry without touching the grammar.

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy_symbios_shape::prelude::*;
use symbios_shape::grammar::parse_statement;
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3};

/// A grammar leaning on most of the 0.3 additions at once.
const GRAMMAR: &[&str] = &[
    "const FloorH = 3.0",
    "attr Floors = 3",
    "style Tall { Floors = 6 }",
    "Lot     --> ShapeL(6, 5) { Shape: Wing | Remainder: Court }",
    "Court   --> Scatter(Top, 4) { Shrub }",
    "Shrub   --> Size(0.6, 0.8, 0.6) I(\"Shrub\")",
    "Wing    --> Extrude(Floors * FloorH) Massing",
    "Massing --> Split(Y) { FloorH: Ground | ~1: Upper | 2: Cap }",
    "Ground  --> Comp(Faces) { Side: Portico | Top: NIL | Bottom: NIL }",
    "Portico --> when(scope.x < 3): Wall \
                 | else: Split(X) { 0.5: Wall | { 0.6: Column | ~1: Gap }* | 0.5: Wall }",
    "Column  --> Extrude(0.5) Taper(0.15) I(\"Column\")",
    "Gap     --> Extrude(0.05) I(\"Gap\")",
    "Upper   --> Comp(Faces) { Side: FloorBands | Top: NIL | Bottom: NIL }",
    // Bands first, then bays: storey count is visible in the terminal count.
    "FloorBands --> Repeat(Y, FloorH) { Facade }",
    "Facade  --> when(scope.x < 2.5): Wall | else: Repeat(X, 2.2) { Bay }",
    "Bay     --> Pick(\"win\") { 50% WinA | 50% WinB }",
    "WinA    --> Extrude(0.1) I(\"WinA\")",
    "WinB    --> Extrude(0.1) I(\"WinB\")",
    "Cap     --> Roof(Hip, height=2, overhang=0.3) { Slope: Tiles | _: Wall }",
    "Tiles   --> Label(\"roof\") I(\"Tile\")",
    "Wall    --> Extrude(0.3) I(\"Wall\")",
];

fn make_app() -> App {
    let mut app = App::new();
    app.add_plugins(bevy::asset::AssetPlugin::default())
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<WorldAsset>>()
        .init_resource::<ShapeRegistry>()
        .init_resource::<ShapeMeshCache>();
    app
}

fn build_interpreter(style: Option<&str>, seed: u64) -> Interpreter {
    let mut interp = Interpreter::new();
    for line in GRAMMAR {
        interp
            .add_statement(parse_statement(line).unwrap_or_else(|e| panic!("{line}: {e}")))
            .unwrap_or_else(|e| panic!("{line}: {e}"));
    }
    if let Some(s) = style {
        interp.set_style(s).unwrap();
    }
    interp.seed = seed;
    interp
}

fn spawn(app: &mut App, interp: Interpreter) {
    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, DVec3::new(16.0, 0.0, 14.0));
    app.world_mut()
        .run_system_once(
            move |mut commands: Commands,
                  registry: Res<ShapeRegistry>,
                  mut meshes: ResMut<Assets<Mesh>>,
                  mut materials: ResMut<Assets<StandardMaterial>>,
                  mut cache: ResMut<ShapeMeshCache>| {
                commands
                    .spawn_shape(
                        &interp,
                        footprint,
                        "Lot",
                        &registry,
                        &mut meshes,
                        &mut materials,
                        &mut cache,
                    )
                    .expect("derivation must succeed");
            },
        )
        .unwrap();
}

fn terminal_count(app: &mut App) -> usize {
    app.world_mut().query::<&Mesh3d>().iter(app.world()).count()
}

#[test]
fn feature_soup_grammar_spawns_through_the_plugin() {
    let mut app = make_app();
    spawn(&mut app, build_interpreter(None, 3));
    assert!(
        terminal_count(&mut app) > 20,
        "expected a populated building, got {} terminals",
        terminal_count(&mut app)
    );
}

#[test]
fn styles_change_the_massing_without_touching_the_grammar() {
    let mut plain = make_app();
    spawn(&mut plain, build_interpreter(None, 3));
    let plain_n = terminal_count(&mut plain);

    let mut tall = make_app();
    spawn(&mut tall, build_interpreter(Some("Tall"), 3));
    let tall_n = terminal_count(&mut tall);

    assert!(
        tall_n > plain_n,
        "the Tall register should add storeys ({tall_n} vs {plain_n})"
    );
}

#[test]
fn host_attribute_override_beats_the_declared_default() {
    let mut app = make_app();
    let mut interp = build_interpreter(None, 3);
    interp.set_attr("Floors", 8.0);
    spawn(&mut app, interp);
    let overridden = terminal_count(&mut app);

    let mut base = make_app();
    spawn(&mut base, build_interpreter(None, 3));
    assert!(
        overridden > terminal_count(&mut base),
        "set_attr must win over the attr default"
    );
}

#[test]
fn occlusion_labels_reach_the_ecs() {
    let mut app = make_app();
    spawn(&mut app, build_interpreter(None, 3));
    let roofs = app
        .world_mut()
        .query::<&TerminalLabel>()
        .iter(app.world())
        .filter(|l| l.is("roof"))
        .count();
    assert!(roofs > 0, "Label(\"roof\") should mark the roof slopes");

    // Unlabelled branches carry no component at all.
    let labelled = app
        .world_mut()
        .query::<&TerminalLabel>()
        .iter(app.world())
        .count();
    assert_eq!(labelled, roofs, "only roof terminals should be labelled");
}

#[test]
fn pick_keeps_one_window_variant_per_derivation() {
    for seed in 0..6 {
        let mut app = make_app();
        spawn(&mut app, build_interpreter(None, seed));
        // The two window rules emit distinct mesh ids; exactly one should
        // appear in any single derivation.
        let interp = build_interpreter(None, seed);
        let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, DVec3::new(16.0, 0.0, 14.0));
        let model = interp.derive(footprint, "Lot").unwrap();
        let a = model
            .terminals
            .iter()
            .filter(|t| t.mesh_id == "WinA")
            .count();
        let b = model
            .terminals
            .iter()
            .filter(|t| t.mesh_id == "WinB")
            .count();
        assert!(a > 0 || b > 0, "seed {seed}: no windows at all");
        assert_eq!(a * b, 0, "seed {seed}: Pick produced mixed window variants");
    }
}

#[test]
fn round_registration_swaps_geometry_not_grammar() {
    let mut boxed = make_app();
    spawn(&mut boxed, build_interpreter(None, 3));

    let mut round = make_app();
    round
        .world_mut()
        .resource_mut::<ShapeRegistry>()
        .register_round_mesh("Column");
    spawn(&mut round, build_interpreter(None, 3));

    // Same terminal count — roundness is purely a rendering choice.
    assert_eq!(
        terminal_count(&mut boxed),
        terminal_count(&mut round),
        "round rendering must not change the derivation"
    );

    let max_verts = |app: &mut App| -> usize {
        let handles: Vec<Handle<Mesh>> = app
            .world_mut()
            .query::<&Mesh3d>()
            .iter(app.world())
            .map(|m| m.0.clone())
            .collect();
        let meshes = app.world().resource::<Assets<Mesh>>();
        handles
            .iter()
            .filter_map(|h| meshes.get(h))
            .filter_map(|m| m.attribute(Mesh::ATTRIBUTE_POSITION))
            .map(|p| p.len())
            .max()
            .unwrap_or(0)
    };
    assert!(
        max_verts(&mut round) > max_verts(&mut boxed),
        "columns should bake as tessellated prisms once registered round"
    );
}

#[test]
fn mesh_cache_stays_bounded_across_reseeds() {
    let mut app = make_app();
    app.world_mut()
        .resource_mut::<ShapeMeshCache>()
        .set_capacity(Some(8));

    // Every reseed produces fresh scatter sizes and split geometry, so the
    // key space grows without limit — the cache must not.
    for seed in 0..12 {
        spawn(&mut app, build_interpreter(None, seed));
        let cache = app.world().resource::<ShapeMeshCache>();
        assert!(
            cache.len() <= 8,
            "seed {seed}: cache exceeded its ceiling ({})",
            cache.len()
        );
    }
    let cache = app.world().resource::<ShapeMeshCache>();
    assert!(
        cache.evictions() > 0,
        "the bounded cache should have evicted under this churn"
    );
}
