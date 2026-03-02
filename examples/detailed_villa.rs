//! A highly detailed modern villa.
//!
//! Grammar features demonstrated:
//! - Extrude, Scale, Translate, Taper
//! - Comp(Faces) with explicit Front/Back/Left/Right/Side selectors
//! - Roof(Hip) and Roof(Shed) for realistic sloped roofs with overhang
//! - Split (Absolute and Floating `~` modes) on face scopes — use Y for
//!   vertical axis (Z = 0 on face scopes; it is the outward normal)
//! - Repeat (X-axis tiling on face scopes)
//! - Procedural textures via `bevy_symbios_texture`
//!
//! **Left-click** anywhere to mutate the villa — the grammar parameters
//! (split sizes, extrude heights, roof angles, etc.) are evolved via
//! [`symbios_shape::genetics::ShapeGenotype`] using Gaussian jitter on every
//! click.  Material textures are simultaneously mutated via
//! [`symbios_genetics::Genotype`].
//!
//! Run with:
//!   cargo run --example detailed_villa

#[path = "support/common.rs"]
mod common;

use bevy::prelude::*;
use bevy_panorbit_camera::{PanOrbitCamera, PanOrbitCameraPlugin};
use bevy_symbios_shape::prelude::*;
use bevy_symbios_texture::{
    SymbiosTexturePlugin,
    async_gen::PendingTexture,
    bark::BarkConfig,
    brick::BrickConfig,
    concrete::ConcreteConfig,
    ground::GroundConfig,
    metal::{MetalConfig, MetalStyle},
    pavers::PaversConfig,
    shingle::ShingleConfig,
    stucco::StuccoConfig,
    window::WindowConfig,
};
use common::{
    BuildingState, InterpreterFactory, MutationConfig, PendingMaterialTexture, ScopeComputer,
    apply_textures, mutate_on_click, setup_lighting, spawn_building, sum_absolute_splits,
};
use rand::{SeedableRng, rngs::StdRng};
use symbios_genetics::Genotype;
use symbios_shape::{Interpreter, Vec3 as DVec3, genetics::ShapeGenotype};

/// Stores handles to the most visually prominent materials so they can be
/// re-tinted on each mutation without regenerating async textures.
#[derive(Resource)]
struct VillaMaterials {
    brick: Handle<StandardMaterial>,
    stucco: Handle<StandardMaterial>,
    concrete: Handle<StandardMaterial>,
    shingle: Handle<StandardMaterial>,
}

/// Tracks which [`BuildingState::generation`] the texture mutation last ran for,
/// so [`handle_texture_mutation`] can detect when a new mutation has occurred.
#[derive(Resource, Default)]
struct TextureMutationTracker {
    last_generation: u64,
}

/// Stores mutable texture configs so they can be evolved on each mutation.
#[derive(Resource)]
struct VillaTextureConfigs {
    brick: BrickConfig,
    stucco: StuccoConfig,
    concrete: ConcreteConfig,
    shingle: ShingleConfig,
}

/// Computes a bounding scope whose X and Z exactly cover the grammar's
/// top-level absolute splits, so mutated split sizes never exceed the scope.
fn scope_from_genotype(genotype: &ShapeGenotype) -> DVec3 {
    let lot_x = sum_absolute_splits(genotype, "Lot").max(1.0);
    let house_z = sum_absolute_splits(genotype, "HouseMass").max(1.0);
    let garage_z = sum_absolute_splits(genotype, "GarageMass").max(1.0);
    DVec3::new(lot_x, 0.0, house_z.max(garage_z))
}

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins,
            BevySymbiosShapePlugin,
            SymbiosTexturePlugin,
            PanOrbitCameraPlugin,
        ))
        .init_resource::<BuildingState>()
        .init_resource::<TextureMutationTracker>()
        .insert_resource(MutationConfig {
            grammar_strength: 0.4,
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

    // Grass lawn centred on the lot footprint (20 × 16 at origin → centre ≈ 8, 0, 7)
    let grass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.35, 0.15),
        perceptual_roughness: 0.9,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(100.0, 100.0))),
        MeshMaterial3d(grass),
        Transform::from_xyz(8.0, 0.0, 7.0),
    ));
}

fn setup_materials(
    mut commands: Commands,
    mut registry: ResMut<ShapeRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // ── Brick (main house facade) ─────────────────────────────────────────────
    let brick_cfg = BrickConfig {
        aspect_ratio: 3.0,
        color_brick: [0.45, 0.22, 0.15],
        scale: 8.0,
        ..default()
    };
    let aspect = brick_cfg.aspect_ratio as f32;
    let brick = materials.add(StandardMaterial {
        base_color: Color::srgb(0.5, 0.25, 0.15),
        perceptual_roughness: 0.9,
        uv_transform: bevy::math::Affine2::from_scale(Vec2::new(1.0 / (aspect * aspect), 1.0)),
        ..default()
    });
    registry.register_material("Brick", brick.clone());
    commands.spawn((
        PendingTexture::brick(brick_cfg.clone(), 1024, 1024),
        PendingMaterialTexture(brick.clone()),
    ));

    // ── Stucco (upper floor cladding) ─────────────────────────────────────────
    let stucco_cfg = StuccoConfig {
        roughness: 0.35,
        color_base: [0.87, 0.83, 0.77],
        ..default()
    };
    let stucco = materials.add(StandardMaterial {
        base_color: Color::srgb(0.88, 0.84, 0.78),
        perceptual_roughness: 0.8,
        ..default()
    });
    registry.register_material("Stucco", stucco.clone());
    commands.spawn((
        PendingTexture::stucco(stucco_cfg.clone(), 1024, 1024),
        PendingMaterialTexture(stucco.clone()),
    ));

    // ── Concrete (belt course, frames, coping) ────────────────────────────────
    let concrete_cfg = ConcreteConfig {
        formwork_lines: 3.0,
        formwork_depth: 0.1,
        ..default()
    };
    let concrete = materials.add(StandardMaterial {
        base_color: Color::srgb(0.6, 0.6, 0.6),
        perceptual_roughness: 0.85,
        ..default()
    });
    registry.register_material("Concrete", concrete.clone());
    commands.spawn((
        PendingTexture::concrete(concrete_cfg.clone(), 512, 512),
        PendingMaterialTexture(concrete.clone()),
    ));

    // ── Shingle (hip roof) ────────────────────────────────────────────────────
    let shingle_cfg = ShingleConfig::default();
    let shingle = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.2, 0.25),
        perceptual_roughness: 0.8,
        ..default()
    });
    registry.register_material("Shingle", shingle.clone());
    commands.spawn((
        PendingTexture::shingle(shingle_cfg.clone(), 1024, 1024),
        PendingMaterialTexture(shingle.clone()),
    ));

    // ── Metal (fascia, gutters, garage roof) ──────────────────────────────────
    let metal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.18, 0.18, 0.2),
        metallic: 0.85,
        perceptual_roughness: 0.3,
        ..default()
    });
    registry.register_material("Metal", metal.clone());
    commands.spawn((
        PendingTexture::metal(
            MetalConfig {
                style: MetalStyle::StandingSeam,
                seam_count: 6.0,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(metal),
    ));

    // ── Glass (windows) ───────────────────────────────────────────────────────
    let glass = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.2, 0.3),
        metallic: 0.9,
        perceptual_roughness: 0.05,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    registry.register_material("Glass", glass.clone());
    commands.spawn((
        PendingTexture::window(
            WindowConfig {
                panes_x: 2,
                panes_y: 2,
                frame_width: 0.1,
                glass_opacity: 0.3,
                mullion_thickness: 0.12,
                corner_radius: 0.18,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(glass),
    ));

    // ── Wood (entry door, deck) ───────────────────────────────────────────────
    let wood = materials.add(StandardMaterial {
        base_color: Color::srgb(0.38, 0.22, 0.12),
        perceptual_roughness: 0.6,
        ..default()
    });
    registry.register_material("Wood", wood.clone());
    commands.spawn((
        PendingTexture::bark(
            BarkConfig {
                color_light: [0.4, 0.24, 0.14],
                color_dark: [0.22, 0.12, 0.06],
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(wood),
    ));

    // ── Pavers (driveway) ─────────────────────────────────────────────────────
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

    // ── Grass / ground (deck area) ────────────────────────────────────────────
    let grass_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.35, 0.15),
        perceptual_roughness: 0.9,
        ..default()
    });
    registry.register_material("Grass", grass_mat.clone());
    commands.spawn((
        PendingTexture::ground(
            GroundConfig {
                color_dry: [0.3, 0.4, 0.2],
                color_moist: [0.15, 0.25, 0.1],
                macro_scale: 4.0,
                ..default()
            },
            512,
            512,
        ),
        PendingMaterialTexture(grass_mat),
    ));

    // ── Register stretch behavior for specific mesh IDs ───────────────────────
    registry.register_stretch_mesh("Pane"); // Glass panes
    registry.register_stretch_mesh("Door"); // Front wood door
    registry.register_stretch_mesh("GDoor"); // Garage door panel

    commands.insert_resource(VillaMaterials {
        brick,
        stucco,
        concrete,
        shingle,
    });
    commands.insert_resource(VillaTextureConfigs {
        brick: brick_cfg,
        stucco: stucco_cfg,
        concrete: concrete_cfg,
        shingle: shingle_cfg,
    });
}

/// Builds the canonical villa grammar with fixed initial parameters.
fn build_interpreter() -> Interpreter {
    let mut interp = Interpreter::new();
    interp.seed = 99;

    // ── 1. Massing ───────────────────────────────────────────────────────────
    interp.add_rule(
        "Lot",
        // house_x=14, garage_x=6
        symbios_shape::grammar::parse_ops("Split(X) { 14: HouseMass | 6: GarageMass }").unwrap(),
    );
    interp.add_rule(
        "HouseMass",
        // deck_z=3, house_z=13
        symbios_shape::grammar::parse_ops("Split(Z) { 3: DeckArea | 13: MainHouse }").unwrap(),
    );
    interp.add_rule(
        "GarageMass",
        // driveway_z=4, garage_z=12
        symbios_shape::grammar::parse_ops("Split(Z) { 4: Driveway | 12: GarageStruct }").unwrap(),
    );

    // ── 2. Platforms & Ground ────────────────────────────────────────────────
    interp.add_rule(
        "DeckArea",
        symbios_shape::grammar::parse_ops("Extrude(0.3) Mat(\"Wood\") I(\"Deck\")").unwrap(),
    );
    interp.add_rule(
        "Driveway",
        symbios_shape::grammar::parse_ops("Extrude(0.1) Mat(\"Pavers\") I(\"Drive\")").unwrap(),
    );

    // ── 3. Main House Volume ─────────────────────────────────────────────────
    interp.add_rule(
        "MainHouse",
        symbios_shape::grammar::parse_ops("Extrude(9.5) Split(Y) { 3.5: GroundFloor | 0.3: BeltCourse | 3.2: UpperFloor | 0.3: RoofFascia | 2.2: MainRoof }").unwrap(),
    );

    // ── 4. Garage Volume ─────────────────────────────────────────────────────
    interp.add_rule(
        "GarageStruct",
        symbios_shape::grammar::parse_ops(
            "Extrude(4.0) Split(Y) { 3.5: GarageBody | 0.5: GarageRoof }",
        )
        .unwrap(),
    );

    // ── 5. Roofs ─────────────────────────────────────────────────────────────
    interp.add_rule(
        "MainRoof",
        symbios_shape::grammar::parse_ops(
            "Roof(DutchGable, 35, overhang=0.6, tier=0.6) { Slope: ShingleSlope | GableEnd: GableWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "ShingleSlope",
        symbios_shape::grammar::parse_ops("Mat(\"Shingle\") I(\"RoofTile\")").unwrap(),
    );
    interp.add_rule(
        "GableWall",
        symbios_shape::grammar::parse_ops("Mat(\"Stucco\") I(\"Wall\")").unwrap(),
    );
    interp.add_rule(
        "GarageRoof",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Top: FlatRoof | Side: GarageFascia }")
            .unwrap(),
    );
    interp.add_rule(
        "GarageFascia",
        symbios_shape::grammar::parse_ops("Extrude(0.1) Mat(\"Metal\") I(\"Fascia\")").unwrap(),
    );
    interp.add_rule(
        "FlatRoof",
        symbios_shape::grammar::parse_ops("Mat(\"Metal\") I(\"GarageRoofTile\")").unwrap(),
    );
    interp.add_rule(
        "BeltCourse",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Side: BeltFace }").unwrap(),
    );
    interp.add_rule(
        "BeltFace",
        symbios_shape::grammar::parse_ops("Extrude(0.25) Mat(\"Concrete\") I(\"Trim\")").unwrap(),
    );
    interp.add_rule(
        "RoofFascia",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Side: FasciaFace }").unwrap(),
    );
    interp.add_rule(
        "FasciaFace",
        symbios_shape::grammar::parse_ops("Extrude(0.05) Mat(\"Metal\") I(\"Fascia\")").unwrap(),
    );

    // ── 6. Facades ───────────────────────────────────────────────────────────
    interp.add_rule(
        "GroundFloor",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Front: FrontEntryFacade | Back: SideFacade | Left: SideFacade | Right: SideFacade }").unwrap(),
    );
    interp.add_rule(
        "FrontEntryFacade",
        symbios_shape::grammar::parse_ops("Split(X) { 1.5: BrickWall | 2.5: EntryDoor | 1.0: BrickWall | 4.0: PictureWindow | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "SideFacade",
        symbios_shape::grammar::parse_ops("Repeat(X, 4.0) { SideBay }").unwrap(),
    );
    interp.add_rule(
        "SideBay",
        symbios_shape::grammar::parse_ops(
            "Split(X) { ~1: BrickWall | 2.0: StandardWindowBrick | ~1: BrickWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "UpperFloor",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Side: UpperFacade }").unwrap(),
    );
    interp.add_rule(
        "UpperFacade",
        symbios_shape::grammar::parse_ops("Repeat(X, 3.5) { UpperBay }").unwrap(),
    );
    interp.add_rule(
        "UpperBay",
        symbios_shape::grammar::parse_ops(
            "Split(X) { ~1: StuccoWall | 1.5: StandardWindowStucco | ~1: StuccoWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "GarageBody",
        symbios_shape::grammar::parse_ops("Comp(Faces) { Front: GarageFront | Back: BrickWall | Left: BrickWall | Right: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "GarageFront",
        symbios_shape::grammar::parse_ops(
            "Split(X) { ~1: BrickWall | 5.0: GarageDoor | ~1: BrickWall }",
        )
        .unwrap(),
    );

    // ── 7. Windows & Walls ───────────────────────────────────────────────────
    interp.add_rule(
        "StandardWindowBrick",
        symbios_shape::grammar::parse_ops(
            "Split(Y) { 0.9: BrickWall | 1.6: WinAssembly | ~1: BrickWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "StandardWindowStucco",
        symbios_shape::grammar::parse_ops(
            "Split(Y) { 0.9: StuccoWall | 1.6: WinAssembly | ~1: StuccoWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "PictureWindow",
        symbios_shape::grammar::parse_ops(
            "Split(Y) { 0.8: BrickWall | 2.2: WinAssembly | ~1: BrickWall }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "WinAssembly",
        symbios_shape::grammar::parse_ops(
            "Split(X) { 0.15: ConcreteFrame | ~1: WinCenter | 0.15: ConcreteFrame }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "WinCenter",
        symbios_shape::grammar::parse_ops(
            "Split(Y) { 0.15: ConcreteFrame | ~1: GlassPane | 0.15: ConcreteFrame }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "ConcreteFrame",
        symbios_shape::grammar::parse_ops("Extrude(0.25) Mat(\"Concrete\") I(\"Frame\")").unwrap(),
    );
    interp.add_rule(
        "GlassPane",
        symbios_shape::grammar::parse_ops("Extrude(0.05) Mat(\"Glass\") I(\"Pane\")").unwrap(),
    );
    interp.add_rule(
        "EntryDoor",
        symbios_shape::grammar::parse_ops("Split(Y) { 2.4: DoorAssembly | ~1: BrickWall }")
            .unwrap(),
    );
    interp.add_rule(
        "DoorAssembly",
        symbios_shape::grammar::parse_ops(
            "Split(X) { 0.15: ConcreteFrame | ~1: DoorPanel | 0.15: ConcreteFrame }",
        )
        .unwrap(),
    );
    interp.add_rule(
        "DoorPanel",
        symbios_shape::grammar::parse_ops("Split(Y) { ~1: WoodPanel | 0.15: ConcreteFrame }")
            .unwrap(),
    );
    interp.add_rule(
        "WoodPanel",
        symbios_shape::grammar::parse_ops("Extrude(0.1) Mat(\"Wood\") I(\"Door\")").unwrap(),
    );
    interp.add_rule(
        "GarageDoor",
        symbios_shape::grammar::parse_ops("Split(Y) { 2.5: GaragePanel | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "GaragePanel",
        symbios_shape::grammar::parse_ops("Extrude(0.1) Mat(\"Metal\") I(\"GDoor\")").unwrap(),
    );
    interp.add_rule(
        "BrickWall",
        symbios_shape::grammar::parse_ops("Extrude(0.2) Mat(\"Brick\") I(\"Wall\")").unwrap(),
    );
    interp.add_rule(
        "StuccoWall",
        symbios_shape::grammar::parse_ops("Extrude(0.2) Mat(\"Stucco\") I(\"Wall\")").unwrap(),
    );

    interp
}

/// Evolves the four procedural texture configs and spawns new async generation
/// tasks whenever the grammar mutates.
///
/// Detects mutations by comparing [`BuildingState::generation`] to the last
/// processed generation stored in [`TextureMutationTracker`]. Uses the
/// generation as an RNG seed so texture evolution is reproducible.
fn handle_texture_mutation(
    building: Res<BuildingState>,
    mut tracker: ResMut<TextureMutationTracker>,
    mut commands: Commands,
    mut tex_configs: ResMut<VillaTextureConfigs>,
    villa_mats: Res<VillaMaterials>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if building.generation == tracker.last_generation {
        return;
    }
    tracker.last_generation = building.generation;

    let mut rng = StdRng::seed_from_u64(building.generation);

    tex_configs.brick.mutate(&mut rng, 0.7);
    tex_configs.stucco.mutate(&mut rng, 0.7);
    tex_configs.concrete.mutate(&mut rng, 0.7);
    tex_configs.shingle.mutate(&mut rng, 0.7);

    // Apply the mutated primary color immediately while async textures regenerate.
    let [br, bg, bb] = tex_configs.brick.color_brick;
    let [sr, sg, sb] = tex_configs.stucco.color_base;
    let [cr, cg, cb] = tex_configs.concrete.color_base;
    let [hr, hg, hb] = tex_configs.shingle.color_tile;

    for (handle, color) in [
        (&villa_mats.stucco, Color::srgb(sr, sg, sb)),
        (&villa_mats.concrete, Color::srgb(cr, cg, cb)),
        (&villa_mats.shingle, Color::srgb(hr, hg, hb)),
    ] {
        if let Some(mat) = materials.get_mut(handle) {
            mat.base_color = color;
            mat.base_color_texture = None;
        }
    }

    if let Some(mat) = materials.get_mut(&villa_mats.brick) {
        mat.base_color = Color::srgb(br, bg, bb);
        mat.base_color_texture = None;
        let aspect = tex_configs.brick.aspect_ratio as f32;
        mat.uv_transform = bevy::math::Affine2::from_scale(Vec2::new(1.0 / (aspect * aspect), 1.0));
    }

    commands.spawn((
        PendingTexture::brick(tex_configs.brick.clone(), 1024, 1024),
        PendingMaterialTexture(villa_mats.brick.clone()),
    ));
    commands.spawn((
        PendingTexture::stucco(tex_configs.stucco.clone(), 1024, 1024),
        PendingMaterialTexture(villa_mats.stucco.clone()),
    ));
    commands.spawn((
        PendingTexture::concrete(tex_configs.concrete.clone(), 512, 512),
        PendingMaterialTexture(villa_mats.concrete.clone()),
    ));
    commands.spawn((
        PendingTexture::shingle(tex_configs.shingle.clone(), 1024, 1024),
        PendingMaterialTexture(villa_mats.shingle.clone()),
    ));
}
