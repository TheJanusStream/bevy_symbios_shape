//! A massive, highly detailed procedural medieval castle.
//!
//! Grammar features demonstrated:
//! - Complex nested splits for a courtyard-based layout.
//! - Heavy stochastic variations (randomised tower heights, arrow slits, spires vs battlements).
//! - Volumetric "ruin" generation that exposes the interior of the Keep.
//! - Deep recursion with `Repeat` for dense architectural details.
//! - Procedural materials (Stone, Wood, Slate Shingles, Grass, Dark voids).
//!
//! **Left-click** anywhere to mutate the castle — the grammar parameters
//! are evolved via[`symbios_shape::genetics::ShapeGenotype`] on every click,
//! alongside the procedural textures.
//!
//! Run with:
//!   cargo run --example medieval_castle

#[path = "support/common.rs"]
mod common;

use bevy::prelude::*;
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use bevy_symbios_shape::prelude::*;
use bevy_symbios_texture::{
    SymbiosTexturePlugin, async_gen::PendingTexture, ground::GroundConfig, plank::PlankConfig,
    rock::RockConfig, shingle::ShingleConfig, stucco::StuccoConfig, window::WindowConfig,
};
use common::{
    BuildingState, InterpreterFactory, MutationConfig, PendingMaterialTexture, ScopeComputer,
    apply_textures, mutate_on_click, setup_lighting, spawn_building,
};
use rand::{SeedableRng, rngs::StdRng};
use symbios_genetics::Genotype;
use symbios_shape::{Interpreter, Vec3 as DVec3, genetics::ShapeGenotype};

/// Stores handles to the prominent materials so they can be re-tinted on mutation.
#[derive(Resource)]
struct CastleMaterials {
    stone: Handle<StandardMaterial>,
    shingle: Handle<StandardMaterial>,
    wood: Handle<StandardMaterial>,
}

/// Tracks the generation to detect when a mutation has occurred.
#[derive(Resource, Default)]
struct TextureMutationTracker {
    last_generation: u64,
}

/// Stores mutable texture configs.
#[derive(Resource)]
struct CastleTextureConfigs {
    stone: RockConfig,
    shingle: ShingleConfig,
    wood: PlankConfig,
}

/// A fixed massive footprint to give the castle a sweeping courtyard layout.
fn scope_from_genotype(_genotype: &ShapeGenotype) -> DVec3 {
    DVec3::new(75.0, 0.0, 75.0)
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins,
            BevySymbiosShapePlugin,
            SymbiosTexturePlugin::default(),
            PanOrbitCameraPlugin,
        ))
        .init_resource::<BuildingState>()
        .init_resource::<TextureMutationTracker>()
        .insert_resource(MutationConfig {
            grammar_strength: 0.5, // Slightly higher mutation for drastic castle changes
            root_rule: "Lot".into(),
            trigger_button: MouseButton::Left,
        })
        .insert_resource(InterpreterFactory(Box::new(build_interpreter)))
        .insert_resource(ScopeComputer(Box::new(scope_from_genotype)))
        .add_systems(
            Startup,
            (
                setup_lighting,
                setup_scene,
                (setup_materials, spawn_building).chain(),
            ),
        )
        .add_systems(
            Update,
            (apply_textures, mutate_on_click, handle_texture_mutation),
        )
        .run();
}

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        PanOrbitCamera {
            focus: Vec3::ZERO,
            radius: Some(50.0),
            pitch: Some(std::f32::consts::FRAC_PI_6),
            yaw: Some(std::f32::consts::FRAC_PI_4),
            button_orbit: MouseButton::Right,
            button_pan: MouseButton::Middle,
            ..default()
        },
        Camera3d::default(),
    ));

    // Vast grassy landscape
    let grass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.18, 0.30, 0.12),
        perceptual_roughness: 0.95,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(300.0, 300.0))),
        MeshMaterial3d(grass),
        Transform::from_xyz(37.5, 0.0, 37.5),
    ));
}

fn setup_materials(
    mut commands: Commands,
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // ── Stone (Main walls, keeps, towers)
    let stone_cfg = RockConfig {
        color_light: [0.45, 0.44, 0.42],
        color_dark: [0.25, 0.24, 0.22],
        scale: 6.0,
        ..default()
    };
    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.4, 0.4, 0.4),
        perceptual_roughness: 0.9,
        ..default()
    });
    registry.register_material("Stone", stone.clone());
    commands.spawn((
        PendingTexture::rock(stone_cfg.clone(), 1024, 1024),
        PendingMaterialTexture(stone.clone()),
    ));

    // ── Shingle (Spire and wing roofs)
    let shingle_cfg = ShingleConfig {
        color_tile: [0.15, 0.18, 0.22], // Slate blue
        scale: 12.0,
        ..default()
    };
    let shingle = materials.add(StandardMaterial {
        base_color: Color::srgb(0.15, 0.18, 0.22),
        perceptual_roughness: 0.8,
        ..default()
    });
    registry.register_material("Shingle", shingle.clone());
    commands.spawn((
        PendingTexture::shingle(shingle_cfg.clone(), 512, 512),
        PendingMaterialTexture(shingle.clone()),
    ));

    // ── Wood (Doors, portcullis, structural elements)
    let wood_cfg = PlankConfig {
        color_wood_light: [0.25, 0.18, 0.12],
        color_wood_dark: [0.12, 0.08, 0.05],
        joint_width: 0.05,
        ..default()
    };
    let wood = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.15, 0.1),
        perceptual_roughness: 0.7,
        ..default()
    });
    registry.register_material("Wood", wood.clone());
    commands.spawn((
        PendingTexture::plank(wood_cfg.clone(), 512, 512),
        PendingMaterialTexture(wood.clone()),
    ));

    // ── Glass (Keep windows)
    let glass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.15, 0.2),
        metallic: 0.8,
        perceptual_roughness: 0.1,
        ..default()
    });
    registry.register_material("Glass", glass.clone());
    commands.spawn((
        PendingTexture::window(
            WindowConfig {
                panes_x: 2,
                panes_y: 4,
                color_frame: [0.1, 0.1, 0.1],
                glass_opacity: 0.9,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(glass),
    ));

    // ── Dark (Arrow slits, open archways, empty space)
    let dark_cfg = StuccoConfig {
        color_base: [0.05, 0.05, 0.05],
        color_shadow: [0.02, 0.02, 0.02],
        roughness: 0.8,
        ..default()
    };
    let dark = materials.add(StandardMaterial {
        base_color: Color::srgb(0.05, 0.05, 0.05),
        perceptual_roughness: 1.0,
        ..default()
    });
    registry.register_material("Dark", dark.clone());
    commands.spawn((
        PendingTexture::stucco(dark_cfg.clone(), 256, 256),
        PendingMaterialTexture(dark.clone()),
    ));

    // ── Grass (Courtyard interior)
    let grass_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.35, 0.15),
        perceptual_roughness: 0.95,
        ..default()
    });
    registry.register_material("Grass", grass_mat.clone());
    commands.spawn((
        PendingTexture::ground(GroundConfig::default(), 512, 512),
        PendingMaterialTexture(grass_mat),
    ));

    // Ensure structural textures map to individual panels properly
    registry.register_stretch_mesh("Door");
    registry.register_stretch_mesh("Gate");
    registry.register_stretch_mesh("Pane");

    commands.insert_resource(CastleMaterials {
        stone,
        shingle,
        wood,
    });
    commands.insert_resource(CastleTextureConfigs {
        stone: stone_cfg,
        shingle: shingle_cfg,
        wood: wood_cfg,
    });
}

/// Builds the heavily stochastic medieval castle grammar.
fn build_interpreter() -> Interpreter {
    use symbios_shape::grammar::parse_ops;

    let mut interp = Interpreter::new();
    interp.seed = 42; // Seeded for reproducibility

    // ── 1. Macro Layout (Concentric Wards)
    interp.add_rule(
        "Lot",
        parse_ops("Split(X) { 8: LeftWall | ~1: CastleCore | 8: RightWall }").unwrap(),
    );
    interp.add_rule(
        "CastleCore",
        parse_ops("Split(Z) { 8: FrontWall | ~1: InnerWard | 22: KeepMass }").unwrap(),
    );
    interp.add_rule(
        "InnerWard",
        parse_ops("Split(X) { 8: WestWing | ~1: Courtyard | 8: EastWing }").unwrap(),
    );

    // ── 2. Courtyard & Cloisters
    interp.add_rule(
        "Courtyard",
        parse_ops("Split(Z) { 4: CloisterZ | ~1: YardZ | 4: CloisterZ }").unwrap(),
    );
    interp.add_rule(
        "YardZ",
        parse_ops("Split(X) { 4: CloisterX | ~1: YardCenter | 4: CloisterX }").unwrap(),
    );
    interp.add_rule(
        "YardCenter",
        parse_ops("Mat(\"Grass\") I(\"Grass\")").unwrap(),
    );

    // Break the long cloisters into a ring of small ~4x4m vaulted blocks
    interp.add_rule(
        "CloisterZ",
        parse_ops("Repeat(X, 4) { CloisterBlock }").unwrap(),
    );
    interp.add_rule(
        "CloisterX",
        parse_ops("Repeat(Z, 4) { CloisterBlock }").unwrap(),
    );
    interp.add_rule(
        "CloisterBlock",
        parse_ops("Extrude(4.5) Split(Y) { ~1: CloisterBody | 1.5: CloisterVault }").unwrap(),
    );
    interp.add_rule(
        "CloisterBody",
        parse_ops("Comp(Faces) { Side: CloisterFacade }").unwrap(),
    );
    interp.add_rule(
        "CloisterFacade",
        parse_ops("Split(X) { 0.5: SolidWall | ~1: OpenArch | 0.5: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "OpenArch",
        parse_ops("Extrude(0.2) Mat(\"Dark\") I(\"Hole\")").unwrap(),
    );
    interp.add_rule(
        "CloisterVault",
        parse_ops("Roof(Pyramid, 35, 0.2) { Slope: ShingleRoof }").unwrap(),
    );

    // ── 3. Barracks / Wings (Stochastic Heights)
    interp
        .add_weighted_rules(
            "WestWing",
            vec![
                (50.0, parse_ops("Extrude(14) WingSub").unwrap()),
                (50.0, parse_ops("Extrude(10) WingSub").unwrap()),
            ],
        )
        .unwrap();
    interp
        .add_weighted_rules(
            "EastWing",
            vec![
                (50.0, parse_ops("Extrude(14) WingSub").unwrap()),
                (50.0, parse_ops("Extrude(18) WingSub").unwrap()),
            ],
        )
        .unwrap();
    interp.add_rule(
        "WingSub",
        // Break the long 45m wing into distinct ~15m gabled pavilions
        parse_ops("Repeat(Z, 15) { WingPavilion }").unwrap(),
    );
    interp.add_rule(
        "WingPavilion",
        parse_ops("Split(Y) { ~1: WingBody | 5: WingRoof }").unwrap(),
    );
    interp.add_rule(
        "WingBody",
        parse_ops("Comp(Faces) { Side: KeepFacade }").unwrap(),
    );
    interp.add_weighted_rules(
        "WingRoof",
        vec![
            (40.0, parse_ops("Roof(Gable, 40, 0.3) { Slope: ShingleRoof | GableEnd: SolidWall }").unwrap()),
            (30.0, parse_ops("Roof(Jerkinhead, 45, overhang=0.3, tier=0.3) { Slope: ShingleRoof | GableEnd: SolidWall | HipEnd: ShingleRoof }").unwrap()),
            (20.0, parse_ops("Roof(DutchGable, 40, overhang=0.4, tier=0.5) { Slope: ShingleRoof | GableEnd: SolidWall }").unwrap()),
            (10.0, parse_ops("Roof(Gambrel, 55, 20, overhang=0.3, tier=0.6) { LowerSlope: ShingleRoof | UpperSlope: ShingleRoof | GableEnd: SolidWall }").unwrap()),
        ],
    )
    .unwrap();
    interp.add_rule(
        "ShingleRoof",
        parse_ops("Mat(\"Shingle\") I(\"Roof\")").unwrap(),
    );

    // ── 4. Outer Walls & Gatehouse
    interp.add_rule(
        "LeftWall",
        parse_ops(
            "Split(Z) { 10: Tower | ~1: WallSegment | 10: Tower | ~1: WallSegment | 10: Tower }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "RightWall",
        parse_ops(
            "Split(Z) { 10: Tower | ~1: WallSegment | 10: Tower | ~1: WallSegment | 10: Tower }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "FrontWall",
        parse_ops("Split(X) { ~1: WallSegment | 14: Gatehouse | ~1: WallSegment }").unwrap(),
    );

    interp.add_rule(
        "WallSegment",
        parse_ops("Extrude(12) Split(Y) { ~1: WallBody | 1.5: Battlements }").unwrap(),
    );
    interp.add_rule(
        "WallBody",
        parse_ops("Comp(Faces) { Side: WallFacade | Top: WallWalkway }").unwrap(),
    );
    interp.add_rule(
        "WallWalkway",
        parse_ops("Mat(\"Stone\") I(\"Walkway\")").unwrap(),
    );
    interp.add_rule("WallFacade", parse_ops("Repeat(X, 4) { WallBay }").unwrap());
    interp
        .add_weighted_rules(
            "WallBay",
            vec![
                (70.0, parse_ops("SolidWall").unwrap()),
                (30.0, parse_ops("ArrowSlitBay").unwrap()),
            ],
        )
        .unwrap();

    interp.add_rule(
        "Gatehouse",
        parse_ops("Extrude(22) Split(Y) { 8: GatePassage | ~1: GateUpper | 2: Battlements }")
            .unwrap(),
    );
    interp.add_rule(
        "GatePassage",
        parse_ops("Comp(Faces) { Front: GateArch | Back: GateArch | Side: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "GateArch",
        parse_ops("Split(X) { ~1: SolidWall | 6: Portcullis | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "Portcullis",
        parse_ops("Split(Y) { ~1: GateHole | 4: WoodGate }").unwrap(),
    );
    interp.add_rule(
        "GateHole",
        parse_ops("Extrude(0.1) Mat(\"Dark\") I(\"Hole\")").unwrap(),
    );
    interp.add_rule(
        "WoodGate",
        parse_ops("Extrude(0.4) Mat(\"Wood\") I(\"Gate\")").unwrap(),
    );
    interp.add_rule(
        "GateUpper",
        parse_ops("Comp(Faces) { Side: KeepFacade }").unwrap(),
    );

    // ── 5. Towers (Highly Stochastic)
    interp
        .add_weighted_rules(
            "Tower",
            vec![
                (30.0, parse_ops("Extrude(18) TowerSub").unwrap()),
                (40.0, parse_ops("Extrude(26) TowerSub").unwrap()),
                (30.0, parse_ops("Extrude(34) TowerSub").unwrap()),
            ],
        )
        .unwrap();
    interp.add_rule(
        "TowerSub",
        parse_ops("Split(Y) { ~1: TowerBody | 3: TowerUpper }").unwrap(),
    );
    interp.add_rule(
        "TowerBody",
        parse_ops("Comp(Faces) { Side: TowerFacade }").unwrap(),
    );

    // Kept upper sections flush (no scaling) so they sit perfectly on the towers
    interp.add_rule(
        "TowerUpper",
        parse_ops("Split(Y) { 0.5: CorbelBand | ~1: TowerTop }").unwrap(),
    );
    interp.add_rule(
        "CorbelBand",
        parse_ops("Comp(Faces) { Side: CorbelFace }").unwrap(),
    );
    interp.add_rule(
        "CorbelFace",
        parse_ops("Extrude(0.2) Mat(\"Stone\") I(\"Wall\")").unwrap(),
    );

    interp
        .add_weighted_rules(
            "TowerTop",
            vec![
                (50.0, parse_ops("Battlements").unwrap()),
                (50.0, parse_ops("TowerSpire").unwrap()),
            ],
        )
        .unwrap();
    interp.add_weighted_rules(
        "TowerSpire",
        vec![
            (40.0, parse_ops("Roof(Pyramid, 70, 0.2) { Slope: ShingleRoof }").unwrap()),
            (30.0, parse_ops("Roof(Mansard, 75, 20, overhang=0.2, tier=0.6) { LowerSlope: ShingleRoof | UpperSlope: ShingleRoof }").unwrap()),
            (30.0, parse_ops("Roof(PyramidHip, 65, 0.2) { Slope: ShingleRoof }").unwrap()),
        ],
    )
    .unwrap();

    interp.add_rule(
        "TowerFacade",
        parse_ops("Repeat(Y, 4) { TowerFloor }").unwrap(),
    );
    interp.add_rule(
        "TowerFloor",
        parse_ops("Repeat(X, 3) { TowerBay }").unwrap(),
    );
    interp
        .add_weighted_rules(
            "TowerBay",
            vec![
                (60.0, parse_ops("SolidWall").unwrap()),
                (40.0, parse_ops("ArrowSlitBay").unwrap()),
            ],
        )
        .unwrap();

    // ── 6. Battlements & Details
    interp.add_rule(
        "Battlements",
        parse_ops("Comp(Faces) { Side: BattlementSide }").unwrap(),
    );
    interp.add_rule(
        "BattlementSide",
        parse_ops("Repeat(X, 1.5) { Crenellation }").unwrap(),
    );
    interp.add_rule(
        "Crenellation",
        parse_ops("Split(X) { 0.8: Merlon | ~1: Crenel }").unwrap(),
    );
    // Made the battlements flush with a slight 0.2m overhang
    interp.add_rule(
        "Merlon",
        parse_ops("Extrude(0.2) Mat(\"Stone\") I(\"Wall\")").unwrap(),
    );
    interp.add_rule(
        "Crenel",
        parse_ops("Extrude(0.05) Mat(\"Dark\") I(\"Wall\")").unwrap(),
    );

    // ── 7. The Great Keep (With Volumetric Ruin Variation)
    interp
        .add_weighted_rules(
            "KeepMass",
            vec![
                (70.0, parse_ops("GreatKeep").unwrap()),
                (30.0, parse_ops("RuinedKeep").unwrap()),
            ],
        )
        .unwrap();

    interp.add_rule(
        "GreatKeep",
        parse_ops("Extrude(45) Split(Y) { 37: KeepLower | 8: KeepUpper }").unwrap(),
    );
    interp.add_rule(
        "KeepLower",
        parse_ops("Comp(Faces) { Side: KeepFacade | Top: WallWalkway }").unwrap(),
    );
    interp.add_rule(
        "KeepUpper",
        parse_ops("Split(Y) { 1: CorbelBand | ~1: KeepTopBody | 1.5: Battlements }").unwrap(),
    );
    interp.add_rule(
        "KeepTopBody",
        parse_ops("Comp(Faces) { Side: TowerFacade }").unwrap(),
    );

    // The ruined keep splits off the front to reveal an empty courtyard surrounded by inner walls
    interp.add_rule(
        "RuinedKeep",
        parse_ops("Split(Z) { ~1: GreatKeep | 16: RuinedSection }").unwrap(),
    );
    interp.add_rule("RuinedSection", parse_ops("Extrude(18) Comp(Faces) { Bottom: RuinFloor | Back: KeepFacade | Left: KeepFacade | Right: KeepFacade }").unwrap());
    interp.add_rule(
        "RuinFloor",
        parse_ops("Mat(\"Stone\") I(\"Rubble\")").unwrap(),
    );

    interp.add_rule(
        "KeepFacade",
        parse_ops("Repeat(Y, 6) { KeepFloor }").unwrap(),
    );
    interp.add_rule("KeepFloor", parse_ops("Repeat(X, 4) { KeepBay }").unwrap());
    interp
        .add_weighted_rules(
            "KeepBay",
            vec![
                (50.0, parse_ops("SolidWall").unwrap()),
                (30.0, parse_ops("LargeWindowBay").unwrap()),
                (20.0, parse_ops("BalconyBay").unwrap()),
            ],
        )
        .unwrap();

    interp.add_rule(
        "LargeWindowBay",
        parse_ops("Split(X) { ~1: SolidWall | 2.5: WindowVert | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "WindowVert",
        parse_ops("Split(Y) { 1.5: SolidWall | 3.5: GlassWindow | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "GlassWindow",
        parse_ops("Extrude(0.4) Mat(\"Glass\") I(\"Pane\")").unwrap(),
    );

    interp.add_rule(
        "BalconyBay",
        parse_ops("Split(Y) { 1.5: BalconySupport | 3.5: BalconyDoor | ~1: SolidWall }").unwrap(),
    );
    // Extrude outward locally instead of scaling to avoid off-center floating
    interp.add_rule(
        "BalconySupport",
        parse_ops("Extrude(1.0) Mat(\"Stone\") I(\"Balcony\")").unwrap(),
    );
    interp.add_rule(
        "BalconyDoor",
        parse_ops("Split(X) { ~1: SolidWall | 1.8: WoodDoor | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "WoodDoor",
        parse_ops("Extrude(0.3) Mat(\"Wood\") I(\"Door\")").unwrap(),
    );

    // ── 8. Core Terminal Geometry
    interp.add_rule(
        "SolidWall",
        parse_ops("Extrude(0.5) Mat(\"Stone\") I(\"Wall\")").unwrap(),
    );
    interp.add_rule(
        "ArrowSlitBay",
        parse_ops("Split(X) { ~1: SolidWall | 0.4: ArrowSlit | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "ArrowSlit",
        parse_ops("Split(Y) { 1.5: SolidWall | 2.5: SlitHole | ~1: SolidWall }").unwrap(),
    );
    interp.add_rule(
        "SlitHole",
        parse_ops("Extrude(0.1) Mat(\"Dark\") I(\"Hole\")").unwrap(),
    );

    interp
}

/// Evolves texture configs along with the grammar architecture.
fn handle_texture_mutation(
    building: Res<BuildingState>,
    mut tracker: ResMut<TextureMutationTracker>,
    mut commands: Commands,
    mut tex_configs: ResMut<CastleTextureConfigs>,
    mats: Res<CastleMaterials>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if building.generation == tracker.last_generation {
        return;
    }
    tracker.last_generation = building.generation;

    let mut rng = StdRng::seed_from_u64(building.generation);

    tex_configs.stone.mutate(&mut rng, 0.7);
    tex_configs.shingle.mutate(&mut rng, 0.7);
    tex_configs.wood.mutate(&mut rng, 0.7);

    let [sr, sg, sb] = tex_configs.stone.color_light;
    let [hr, hg, hb] = tex_configs.shingle.color_tile;

    // Instantly apply the tint to materials while heavy ORM generation happens async
    if let Some(mut mat) = materials.get_mut(&mats.stone) {
        mat.base_color = Color::srgb(sr, sg, sb);
        mat.base_color_texture = None;
    }
    if let Some(mut mat) = materials.get_mut(&mats.shingle) {
        mat.base_color = Color::srgb(hr, hg, hb);
        mat.base_color_texture = None;
    }

    commands.spawn((
        PendingTexture::rock(tex_configs.stone.clone(), 1024, 1024),
        PendingMaterialTexture(mats.stone.clone()),
    ));
    commands.spawn((
        PendingTexture::shingle(tex_configs.shingle.clone(), 512, 512),
        PendingMaterialTexture(mats.shingle.clone()),
    ));
    commands.spawn((
        PendingTexture::plank(tex_configs.wood.clone(), 512, 512),
        PendingMaterialTexture(mats.wood.clone()),
    ));
}
