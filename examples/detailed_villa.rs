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

use bevy::{color::palettes::css::WHITE, prelude::*};
use bevy_symbios_shape::prelude::*;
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
use rand::{SeedableRng, rngs::StdRng};
use symbios_genetics::Genotype;
use symbios_shape::genetics::ShapeGenotype;
use symbios_shape::{Interpreter, Quat as DQuat, Scope, Vec3 as DVec3};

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

/// Tracks the current villa root entity, the current grammar genotype, and
/// the mutation generation counter.
#[derive(Resource, Default)]
struct VillaState {
    root: Option<Entity>,
    generation: u64,
    genotype: Option<ShapeGenotype>,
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

/// Initial bounding scope — used for the first derivation only.
///
/// On each mutation the scope is recomputed from the grammar's own absolute
/// split sums so that mutated split sizes never exceed the scope dimension.
const INITIAL_LOT_SCOPE: DVec3 = DVec3::new(20.0, 0.0, 16.0);

/// Computes a bounding scope that is exactly large enough to contain the
/// top-level absolute splits of the (potentially mutated) grammar.
///
/// Reads the first `Split` op in each of `Lot` (X axis), `HouseMass` (Z),
/// and `GarageMass` (Z), sums their `Absolute` slot sizes, and uses those
/// sums as the scope dimensions.  This means the scope always tracks the
/// grammar rather than being a fixed constant that drifted splits can exceed.
fn scope_from_genotype(genotype: &ShapeGenotype) -> DVec3 {
    use symbios_shape::{ShapeOp, SplitSize};

    fn abs_sum(genotype: &ShapeGenotype, rule: &str) -> f64 {
        genotype
            .rules
            .get(rule)
            .and_then(|vs| vs.first())
            .and_then(|v| {
                v.ops.iter().find_map(|op| {
                    if let ShapeOp::Split { slots, .. } = op {
                        let s: f64 = slots
                            .iter()
                            .map(|sl| match sl.size {
                                SplitSize::Absolute(v) => v,
                                _ => 0.0,
                            })
                            .sum();
                        (s > 0.0).then_some(s)
                    } else {
                        None
                    }
                })
            })
            .unwrap_or(0.0)
    }

    let lot_x = abs_sum(genotype, "Lot").max(1.0);
    let house_z = abs_sum(genotype, "HouseMass").max(1.0);
    let garage_z = abs_sum(genotype, "GarageMass").max(1.0);
    DVec3::new(lot_x, 0.0, house_z.max(garage_z))
}

/// Propagates the bounding scope from the grammar root down to every reachable
/// rule, normalising any `Split` whose `Absolute` slot sum would exceed the
/// available dimension.
///
/// Unlike a simple same-rule `Extrude+Split` check, this function tracks how
/// the scope evolves *across* rule boundaries — through [`ShapeOp::Extrude`],
/// [`ShapeOp::Split`] child rules, [`ShapeOp::Comp`] face scopes, and
/// [`ShapeOp::Repeat`] tile scopes — so that interior rules like
/// `PictureWindow` or `StandardWindowBrick` are normalised against the *actual*
/// parent scope they will receive at derivation time.
///
/// The BFS re-visits a rule whenever a tighter scope is encountered, ensuring
/// that cascading constraints (e.g., a shrunken extrude height shrinks a slot
/// which shrinks a face scope which shrinks a window split) propagate fully.
fn propagate_normalize(genotype: &mut ShapeGenotype, lot: DVec3) {
    use std::collections::{HashMap, VecDeque};
    use symbios_shape::ops::{CompTarget, FaceSelector};
    use symbios_shape::{Axis, ShapeOp, SplitSize};

    // (rule_name, avail_x, avail_y, avail_z)
    let mut queue: VecDeque<(String, f64, f64, f64)> = VecDeque::new();
    // Track the minimum (tightest) scope seen per rule to avoid redundant work.
    let mut min_scope: HashMap<String, (f64, f64, f64)> = HashMap::new();

    // The Lot rule receives a flat 2-D footprint (Y = 0) whose X and Z are
    // determined by the grammar's own top-level splits.
    queue.push_back(("Lot".to_string(), lot.x, 0.0, lot.z));

    while let Some((rule_name, avail_x, avail_y, avail_z)) = queue.pop_front() {
        // Skip if we've already processed this rule with an equally-tight or
        // tighter scope in every dimension.
        let new_or_tighter = match min_scope.get(&rule_name) {
            None => true,
            Some(&(mx, my, mz)) => avail_x < mx || avail_y < my || avail_z < mz,
        };
        if !new_or_tighter {
            continue;
        }
        let entry = min_scope
            .entry(rule_name.clone())
            .or_insert((avail_x, avail_y, avail_z));
        entry.0 = entry.0.min(avail_x);
        entry.1 = entry.1.min(avail_y);
        entry.2 = entry.2.min(avail_z);

        // Clone the ops so we can mutably borrow the genotype for normalisation
        // inside the loop without fighting the borrow checker.
        let ops = genotype
            .rules
            .get(&rule_name)
            .and_then(|vs| vs.first())
            .map(|v| v.ops.clone())
            .unwrap_or_default();

        // Local scope evolves as we walk the op sequence (Extrude updates Y).
        let sx = avail_x;
        let mut sy = avail_y;
        let sz = avail_z;

        for (i, op) in ops.iter().enumerate() {
            match op {
                ShapeOp::Extrude(h) => sy = *h,

                ShapeOp::Split { axis, .. } => {
                    let dim = match axis {
                        Axis::X => sx,
                        Axis::Y => sy,
                        Axis::Z => sz,
                    };

                    // Scale absolute slots down if their sum exceeds the dimension.
                    if let Some(variants) = genotype.rules.get_mut(&rule_name) {
                        if let Some(variant) = variants.first_mut() {
                            if let ShapeOp::Split { ref mut slots, .. } = variant.ops[i] {
                                let abs_sum: f64 = slots
                                    .iter()
                                    .map(|s| match s.size {
                                        SplitSize::Absolute(v) => v,
                                        _ => 0.0,
                                    })
                                    .sum();
                                if abs_sum > dim {
                                    let scale = dim / abs_sum * 0.95;
                                    for slot in slots.iter_mut() {
                                        if let SplitSize::Absolute(ref mut v) = slot.size {
                                            *v = (*v * scale).max(0.1);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Re-read the (possibly updated) slots to compute child scopes.
                    let slots = genotype
                        .rules
                        .get(&rule_name)
                        .and_then(|vs| vs.first())
                        .and_then(|v| {
                            if let ShapeOp::Split { slots, .. } = &v.ops[i] {
                                Some(slots.clone())
                            } else {
                                None
                            }
                        })
                        .unwrap_or_default();

                    let abs_total: f64 = slots
                        .iter()
                        .map(|s| match s.size {
                            SplitSize::Absolute(v) => v,
                            _ => 0.0,
                        })
                        .sum();
                    let float_weight: f64 = slots
                        .iter()
                        .map(|s| match s.size {
                            SplitSize::Floating(v) => v,
                            _ => 0.0,
                        })
                        .sum();
                    let float_space = (dim - abs_total).max(0.0);

                    for slot in &slots {
                        let child_dim = match slot.size {
                            SplitSize::Absolute(v) => v,
                            SplitSize::Floating(v) => {
                                if float_weight > 0.0 {
                                    v / float_weight * float_space
                                } else {
                                    0.0
                                }
                            }
                            SplitSize::Relative(v) => v * dim,
                        };
                        if child_dim <= 0.0 {
                            continue;
                        }
                        let (cx, cy, cz) = match axis {
                            Axis::X => (child_dim, sy, sz),
                            Axis::Y => (sx, child_dim, sz),
                            Axis::Z => (sx, sy, child_dim),
                        };
                        queue.push_back((slot.rule.clone(), cx, cy, cz));
                    }
                }

                ShapeOp::Comp(CompTarget::Faces(cases)) => {
                    for case in cases {
                        // Map each face selector to its 2-D face scope dimensions.
                        // Front/Back faces: width = scope X, height = scope Y.
                        // Left/Right faces: width = scope Z (depth), height = scope Y.
                        // Top/Bottom faces: width = scope X, height = scope Z.
                        // Side (all vertical): conservative minimum of X and Z.
                        let (fx, fy) = match case.selector {
                            FaceSelector::Front | FaceSelector::Back => (sx, sy),
                            FaceSelector::Left | FaceSelector::Right => (sz, sy),
                            FaceSelector::Top | FaceSelector::Bottom => (sx, sz),
                            FaceSelector::Side | FaceSelector::All => (sx.min(sz), sy),
                        };
                        queue.push_back((case.rule.clone(), fx, fy, 0.0));
                    }
                }

                ShapeOp::Repeat {
                    axis,
                    tile_size,
                    rule,
                } => {
                    let (rx, ry, rz) = match axis {
                        Axis::X => (*tile_size, sy, sz),
                        Axis::Y => (sx, *tile_size, sz),
                        Axis::Z => (sx, sy, *tile_size),
                    };
                    queue.push_back((rule.clone(), rx, ry, rz));
                }

                ShapeOp::Rule(name) => {
                    queue.push_back((name.clone(), sx, sy, sz));
                }

                // Roof and Offset face scopes are complex to derive exactly;
                // pass the current scope as a conservative upper bound.
                ShapeOp::Roof { cases, .. } => {
                    for case in cases {
                        queue.push_back((case.rule.clone(), sx, sy, sz));
                    }
                }
                ShapeOp::Offset { cases, .. } => {
                    for case in cases {
                        queue.push_back((case.rule.clone(), sx, sy, sz));
                    }
                }

                _ => {}
            }
        }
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

    // ── Register stretch behavior for specific mesh IDs:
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
///
/// The returned interpreter is immediately snapshotted into a [`ShapeGenotype`]
/// so that subsequent left-clicks can evolve it in-place without rebuilding
/// the rule set from scratch.
fn build_interpreter() -> Interpreter {
    let mut interp = Interpreter::new();
    interp.seed = 99;

    // ── 1. Massing ───────────────────────────────────────────────────────────
    interp.add_rule(
        "Lot",
        // house_x=14, garage_x=6 sum to LOT_SCOPE.x=20
        symbios_shape::grammar::parse_ops("Split(X) { 14: HouseMass | 6: GarageMass }").unwrap(),
    );
    interp.add_rule(
        "HouseMass",
        // deck_z=3, house_z=13; sum to LOT_SCOPE.z=16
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
            "Roof(Gable, 35, 0.6) { Slope: ShingleSlope | GableEnd: GableWall }",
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

fn spawn_villa(
    mut commands: Commands,
    registry: Res<ShapeRegistry>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut villa_state: ResMut<VillaState>,
) {
    let interp = build_interpreter();
    let genotype = ShapeGenotype::from_interpreter(&interp);
    villa_state.genotype = Some(genotype);

    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, INITIAL_LOT_SCOPE);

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

/// Despawns the current villa, mutates the grammar genotype and the four main
/// texture configs, then re-derives a new villa from the evolved grammar.
///
/// Grammar mutation uses [`ShapeGenotype::mutate`] which applies Gaussian
/// jitter to every parametric float (extrude heights, split sizes, roof
/// angles, etc.) keeping the grammar structurally valid.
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

    let mut rng = StdRng::seed_from_u64(generation);

    // ── Mutate the grammar genotype ───────────────────────────────────────────
    let Some(ref mut genotype) = villa_state.genotype else {
        error!("VillaState genotype not initialised — skipping mutation");
        return;
    };
    genotype.mutate(&mut rng, 0.4);
    // Compute the lot scope from the grammar's own top-level split sums, then
    // propagate scope constraints downward so every interior Split is valid.
    let scope = scope_from_genotype(genotype);
    propagate_normalize(genotype, scope);
    let interp = genotype.to_interpreter();

    // ── Mutate texture configs ────────────────────────────────────────────────
    tex_configs.brick.mutate(&mut rng, 0.7);
    tex_configs.stucco.mutate(&mut rng, 0.7);
    tex_configs.concrete.mutate(&mut rng, 0.7);
    tex_configs.shingle.mutate(&mut rng, 0.7);

    // Apply the mutated primary color immediately while new async textures generate.
    let [br, bg, bb] = tex_configs.brick.color_brick;
    let [sr, sg, sb] = tex_configs.stucco.color_base;
    let [cr, cg, cb] = tex_configs.concrete.color_base;
    let [hr, hg, hb] = tex_configs.shingle.color_tile;

    // Separate brick from the standard loop to update its specific UV stretch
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

    let footprint = Scope::new(DVec3::ZERO, DQuat::IDENTITY, scope);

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
                "Mutated villa to generation {} scope={:?} (Entity {:?})",
                generation, scope, entity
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
