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
//! **Left-click** anywhere to mutate the villa — each click randomises the
//! footprint dimensions and material palette independently.
//!
//! Run with:
//!   cargo run --example detailed_villa

use bevy::{color::palettes::css::WHITE, prelude::*};
use bevy_symbios_shape::prelude::*;
use rand::{SeedableRng, rngs::StdRng};
use symbios_genetics::Genotype;
use bevy_symbios_texture::{
    SymbiosTexturePlugin,
    async_gen::{PendingTexture, TextureReady},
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
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3, grammar::parse_ops};

#[derive(Component)]
struct PendingMaterialTexture(Handle<StandardMaterial>);

#[derive(Component)]
struct MainCamera;

/// Stores handles to the most visually prominent materials so they can be
/// re-tinted on each mutation without regenerating async textures.
#[derive(Resource)]
struct VillaMaterials {
    brick: Handle<StandardMaterial>,
    stucco: Handle<StandardMaterial>,
    concrete: Handle<StandardMaterial>,
    shingle: Handle<StandardMaterial>,
}

/// Tracks the current villa root entity and the RNG seed advanced on each click.
#[derive(Resource)]
struct VillaState {
    root: Option<Entity>,
    generation: u64,
    rng_seed: u64,
}

impl Default for VillaState {
    fn default() -> Self {
        Self {
            root: None,
            generation: 0,
            rng_seed: 42,
        }
    }
}

/// Stores mutable texture configs so they can be evolved on each left-click
/// using [`Genotype::mutate`].
#[derive(Resource)]
struct VillaTextureConfigs {
    brick: BrickConfig,
    stucco: StuccoConfig,
    concrete: ConcreteConfig,
    shingle: ShingleConfig,
}

/// Parameterises the top-level grammar splits so the footprint can vary each
/// generation.  All values are in metres.  Derived quantities:
///   house_z  = lot_z - deck_z
///   garage_z = lot_z - driveway_z
struct FootprintConfig {
    lot_x: f64,
    lot_z: f64,
    house_x: f64,
    garage_x: f64,
    deck_z: f64,
    driveway_z: f64,
}

// ── Pseudo-random helpers ────────────────────────────────────────────────────

/// splitmix64 — advances `state` and returns a well-distributed 64-bit value.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_f64(rng: &mut u64, lo: f64, hi: f64) -> f64 {
    let bits = splitmix64(rng);
    lo + (bits as f64 / u64::MAX as f64) * (hi - lo)
}


/// Generates a random footprint that satisfies all grammar split constraints.
///
/// Hard lower bounds come from the fixed absolute splits in the grammar rules
/// (e.g. `FrontEntryFacade` needs house_x > 9 m; `GarageFront` needs
/// garage_x > 5 m; main-house extrude is 9.5 m so house_z > 3 m is enough).
fn random_footprint(rng: &mut u64) -> FootprintConfig {
    // Minimum 16 m so that clamp(10.0, lot_x - 5.5) is always valid
    // (lot_x - 5.5 ≥ 10.5 when lot_x ≥ 16.0).
    let lot_x = (rand_f64(rng, 16.0, 50.0) * 2.0).round() / 2.0; // 0.5 m steps
    // house takes 60–72 % of lot width; clamped so house ≥ 10, garage ≥ 5.5
    let house_x = (lot_x * rand_f64(rng, 0.60, 0.92))
        .round()
        .clamp(10.0, lot_x - 5.5);
    let garage_x = lot_x - house_x;

    let lot_z = (rand_f64(rng, 12.0, 30.0) * 2.0).round() / 2.0;
    // deck takes 2–5 m; house mass must be ≥ 8 m deep for the grammar to work
    let deck_z = rand_f64(rng, 2.0, (lot_z - 8.0).min(5.0)).round().max(2.0);
    // driveway 3–7 m; garage mass must be ≥ 3 m deep
    let driveway_z = rand_f64(rng, 3.0, (lot_z - 3.0).min(7.0)).round().max(3.0);

    FootprintConfig {
        lot_x,
        lot_z,
        house_x,
        garage_x,
        deck_z,
        driveway_z,
    }
}


fn main() {
    App::new()
        .add_plugins((DefaultPlugins, BevySymbiosShapePlugin, SymbiosTexturePlugin))
        .init_resource::<VillaState>()
        .add_systems(
            Startup,
            (setup_scene, (setup_materials, spawn_villa).chain()),
        )
        .add_systems(Update, (orbit_camera, apply_textures, mutate_on_click))
        .run();
}

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.insert_resource(GlobalAmbientLight {
        color: WHITE.into(),
        brightness: 800.0,
        ..default()
    });

    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(25.0, 15.0, 28.0).looking_at(Vec3::new(8.0, 4.0, 7.0), Vec3::Y),
        MainCamera,
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(20.0, 35.0, -15.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // Grass lawn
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

fn orbit_camera(time: Res<Time>, mut query: Query<&mut Transform, With<MainCamera>>) {
    let angle = time.elapsed_secs() * std::f32::consts::TAU / 40.0;
    let radius = 35.0_f32;
    let height = 12.0_f32;
    let target = Vec3::new(8.0, 5.0, 7.0);
    for mut transform in &mut query {
        let x = target.x + radius * angle.cos();
        let z = target.z + radius * angle.sin();
        *transform = Transform::from_xyz(x, height, z).looking_at(target, Vec3::Y);
    }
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
        ..default()
    };
    let brick = materials.add(StandardMaterial {
        base_color: Color::srgb(0.5, 0.25, 0.15),
        perceptual_roughness: 0.9,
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
                panes_x: 1,
                panes_y: 2,
                frame_width: 0.02,
                glass_opacity: 0.3,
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

/// Builds a fully-specified grammar interpreter for the given footprint.
/// The top-level `Lot`, `HouseMass`, and `GarageMass` split values are derived
/// from `fp` so the entire volume is always filled exactly.
fn build_interpreter(fp: &FootprintConfig) -> Interpreter {
    let mut interp = Interpreter::new();
    interp.seed = 99;

    let house_z = fp.lot_z - fp.deck_z;
    let garage_z = fp.lot_z - fp.driveway_z;

    // ── 1. Massing ───────────────────────────────────────────────────────────
    interp.add_rule(
        "Lot",
        parse_ops(&format!(
            "Split(X) {{ {}: HouseMass | {}: GarageMass }}",
            fp.house_x, fp.garage_x
        ))
        .unwrap(),
    );
    interp.add_rule(
        "HouseMass",
        parse_ops(&format!(
            "Split(Z) {{ {}: DeckArea | {}: MainHouse }}",
            fp.deck_z, house_z
        ))
        .unwrap(),
    );
    interp.add_rule(
        "GarageMass",
        parse_ops(&format!(
            "Split(Z) {{ {}: Driveway | {}: GarageStruct }}",
            fp.driveway_z, garage_z
        ))
        .unwrap(),
    );

    // ── 2. Platforms & Ground ────────────────────────────────────────────────
    interp.add_rule(
        "DeckArea",
        parse_ops("Extrude(0.3) Mat(\"Wood\") I(\"Deck\")").unwrap(),
    );
    interp.add_rule(
        "Driveway",
        parse_ops("Extrude(0.1) Mat(\"Pavers\") I(\"Drive\")").unwrap(),
    );

    // ── 3. Main House Volume ─────────────────────────────────────────────────
    interp.add_rule(
        "MainHouse",
        parse_ops("Extrude(9.5) Split(Y) { 3.5: GroundFloor | 0.3: BeltCourse | 3.2: UpperFloor | 0.3: RoofFascia | 2.2: MainRoof }").unwrap(),
    );

    // ── 4. Garage Volume ─────────────────────────────────────────────────────
    interp.add_rule(
        "GarageStruct",
        parse_ops("Extrude(4.0) Split(Y) { 3.5: GarageBody | 0.5: GarageRoof }").unwrap(),
    );

    // ── 5. Roofs ─────────────────────────────────────────────────────────────
    interp.add_rule(
        "MainRoof",
        // Switched from Hip to Gable. Mapped the new GableEnd selector.
        parse_ops("Roof(Gable, 35, 0.6) { Slope: ShingleSlope | GableEnd: GableWall }").unwrap(),
    );
    interp.add_rule(
        "ShingleSlope",
        parse_ops("Mat(\"Shingle\") I(\"RoofTile\")").unwrap(),
    );
    interp.add_rule(
        "GableWall",
        // A 2D plane (Z=0) with taper=1.0 forms a perfect triangle for the gable end.
        parse_ops("Mat(\"Stucco\") I(\"Wall\")").unwrap(),
    );

    interp.add_rule(
        "GarageRoof",
        // Modern flat roof extracted from the top face
        parse_ops("Comp(Faces) { Top: FlatRoof }").unwrap(),
    );
    interp.add_rule(
        "FlatRoof",
        parse_ops("Mat(\"Metal\") I(\"GarageRoofTile\")").unwrap(),
    );

    interp.add_rule(
        "BeltCourse",
        parse_ops("Comp(Faces) { Side: BeltFace }").unwrap(),
    );
    interp.add_rule(
        "BeltFace",
        parse_ops("Extrude(0.25) Mat(\"Concrete\") I(\"Trim\")").unwrap(),
    );

    interp.add_rule(
        "RoofFascia",
        // Removed hardcoded Translate/Scale. Extract faces first.
        parse_ops("Comp(Faces) { Side: FasciaFace }").unwrap(),
    );
    interp.add_rule(
        "FasciaFace",
        // Extruding a side-face pushes it outward along its normal, creating a perfect flush rim!
        parse_ops("Extrude(0.2) Mat(\"Metal\") I(\"Fascia\")").unwrap(),
    );

    // ── 6. Facades ───────────────────────────────────────────────────────────
    interp.add_rule(
        "GroundFloor",
        parse_ops("Comp(Faces) { Front: FrontEntryFacade | Back: SideFacade | Left: SideFacade | Right: SideFacade }").unwrap(),
    );
    interp.add_rule(
        "FrontEntryFacade",
        parse_ops("Split(X) { 1.5: BrickWall | 2.5: EntryDoor | 1.0: BrickWall | 4.0: PictureWindow | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "SideFacade",
        parse_ops("Repeat(X, 4.0) { SideBay }").unwrap(),
    );
    interp.add_rule(
        "SideBay",
        parse_ops("Split(X) { ~1: BrickWall | 2.0: StandardWindowBrick | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "UpperFloor",
        parse_ops("Comp(Faces) { Side: UpperFacade }").unwrap(),
    );
    interp.add_rule(
        "UpperFacade",
        parse_ops("Repeat(X, 3.5) { UpperBay }").unwrap(),
    );
    interp.add_rule(
        "UpperBay",
        parse_ops("Split(X) { ~1: StuccoWall | 1.5: StandardWindowStucco | ~1: StuccoWall }")
            .unwrap(),
    );
    interp.add_rule(
        "GarageBody",
        parse_ops("Comp(Faces) { Front: GarageFront | Back: BrickWall | Left: BrickWall | Right: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "GarageFront",
        parse_ops("Split(X) { ~1: BrickWall | 5.0: GarageDoor | ~1: BrickWall }").unwrap(),
    );

    // ── 7. Windows & Walls ───────────────────────────────────────────────────
    interp.add_rule(
        "StandardWindowBrick",
        parse_ops("Split(Y) { 0.9: BrickWall | 1.6: WinAssembly | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "StandardWindowStucco",
        parse_ops("Split(Y) { 0.9: StuccoWall | 1.6: WinAssembly | ~1: StuccoWall }").unwrap(),
    );
    interp.add_rule(
        "PictureWindow",
        parse_ops("Split(Y) { 0.8: BrickWall | 2.2: WinAssembly | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "WinAssembly",
        parse_ops("Split(X) { 0.15: ConcreteFrame | ~1: WinCenter | 0.15: ConcreteFrame }")
            .unwrap(),
    );
    interp.add_rule(
        "WinCenter",
        parse_ops("Split(Y) { 0.15: ConcreteFrame | ~1: GlassPane | 0.15: ConcreteFrame }")
            .unwrap(),
    );
    interp.add_rule(
        "ConcreteFrame",
        parse_ops("Extrude(0.25) Mat(\"Concrete\") I(\"Frame\")").unwrap(),
    );
    interp.add_rule(
        "GlassPane",
        parse_ops("Extrude(0.05) Mat(\"Glass\") I(\"Pane\")").unwrap(),
    );
    interp.add_rule(
        "EntryDoor",
        parse_ops("Split(Y) { 2.4: DoorAssembly | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "DoorAssembly",
        parse_ops("Split(X) { 0.15: ConcreteFrame | ~1: DoorPanel | 0.15: ConcreteFrame }")
            .unwrap(),
    );
    interp.add_rule(
        "DoorPanel",
        parse_ops("Split(Y) { ~1: WoodPanel | 0.15: ConcreteFrame }").unwrap(),
    );
    interp.add_rule(
        "WoodPanel",
        parse_ops("Extrude(0.1) Mat(\"Wood\") I(\"Door\")").unwrap(),
    );
    interp.add_rule(
        "GarageDoor",
        parse_ops("Split(Y) { 2.5: GaragePanel | ~1: BrickWall }").unwrap(),
    );
    interp.add_rule(
        "GaragePanel",
        parse_ops("Extrude(0.1) Mat(\"Metal\") I(\"GDoor\")").unwrap(),
    );
    interp.add_rule(
        "BrickWall",
        parse_ops("Extrude(0.2) Mat(\"Brick\") I(\"Wall\")").unwrap(),
    );
    interp.add_rule(
        "StuccoWall",
        parse_ops("Extrude(0.2) Mat(\"Stucco\") I(\"Wall\")").unwrap(),
    );

    interp
}

fn spawn_villa(
    mut commands: Commands,
    registry: Res<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut villa_state: ResMut<VillaState>,
) {
    let mut seed = villa_state.rng_seed;
    let fp = random_footprint(&mut seed);
    villa_state.rng_seed = seed;

    let interp = build_interpreter(&fp);
    let footprint = Scope::new(
        DVec3::ZERO,
        DQuat::IDENTITY,
        DVec3::new(fp.lot_x, 0.0, fp.lot_z),
    );

    match commands.spawn_shape(
        &interp,
        footprint,
        "Lot",
        &registry,
        &mut meshes,
        &mut materials,
    ) {
        Ok(entity) => {
            info!("Spawned Detailed Villa (Entity {:?})", entity);
            villa_state.root = Some(entity);
        }
        Err(e) => error!("Derivation failed: {e}"),
    }
}

/// Despawns the current villa, mutates the four main texture configs via
/// [`Genotype::mutate`], spawns fresh async texture tasks, then re-derives the
/// grammar with a new random footprint.
fn mutate_on_click(
    mouse_input: Res<ButtonInput<MouseButton>>,
    mut commands: Commands,
    mut villa_state: ResMut<VillaState>,
    mut tex_configs: ResMut<VillaTextureConfigs>,
    villa_mats: Res<VillaMaterials>,
    registry: Res<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !mouse_input.just_pressed(MouseButton::Left) {
        return;
    }

    // Despawn the old hierarchy (entity + all children).
    if let Some(root) = villa_state.root.take() {
        commands.entity(root).despawn();
    }

    villa_state.generation += 1;
    let generation = villa_state.generation;

    // Seed a rand RNG from the current state and mutate each texture config.
    let mut std_rng = StdRng::seed_from_u64(villa_state.rng_seed);
    tex_configs.brick.mutate(&mut std_rng, 0.7);
    tex_configs.stucco.mutate(&mut std_rng, 0.7);
    tex_configs.concrete.mutate(&mut std_rng, 0.7);
    tex_configs.shingle.mutate(&mut std_rng, 0.7);

    // Apply the mutated primary color immediately and clear the old texture so
    // the tint is visible while new async texture tasks complete.
    let [br, bg, bb] = tex_configs.brick.color_brick;
    let [sr, sg, sb] = tex_configs.stucco.color_base;
    let [cr, cg, cb] = tex_configs.concrete.color_base;
    let [hr, hg, hb] = tex_configs.shingle.color_tile;
    for (handle, color) in [
        (&villa_mats.brick, Color::srgb(br, bg, bb)),
        (&villa_mats.stucco, Color::srgb(sr, sg, sb)),
        (&villa_mats.concrete, Color::srgb(cr, cg, cb)),
        (&villa_mats.shingle, Color::srgb(hr, hg, hb)),
    ] {
        if let Some(mat) = materials.get_mut(handle) {
            mat.base_color = color;
            mat.base_color_texture = None;
        }
    }

    // Spawn new async texture generation tasks with the mutated configs.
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

    // Advance splitmix64 to get a fresh footprint seed independent of std_rng.
    let mut seed = villa_state.rng_seed;
    splitmix64(&mut seed);
    let fp = random_footprint(&mut seed);
    villa_state.rng_seed = seed;

    let interp = build_interpreter(&fp);
    let footprint = Scope::new(
        DVec3::ZERO,
        DQuat::IDENTITY,
        DVec3::new(fp.lot_x, 0.0, fp.lot_z),
    );

    match commands.spawn_shape(
        &interp,
        footprint,
        "Lot",
        &registry,
        &mut meshes,
        &mut materials,
    ) {
        Ok(entity) => {
            info!(
                "Mutated villa to generation {} (Entity {:?})",
                generation, entity
            );
            villa_state.root = Some(entity);
        }
        Err(e) => error!("Derivation failed on mutation: {e}"),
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
