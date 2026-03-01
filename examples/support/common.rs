//! Shared utilities for bevy_symbios_shape examples.
//!
//! Include in each example with:
//! ```rust
//! #[path = "common.rs"]
//! mod common;
//! ```
#![allow(dead_code)]

use bevy::{color::palettes::css::WHITE, prelude::*};
use bevy_symbios_texture::async_gen::TextureReady;
use symbios_shape::{
    Axis, ShapeOp, SplitSize,
    genetics::ShapeGenotype,
    ops::{CompTarget, FaceSelector},
};

/// Links a pending async texture task to the material it should update.
#[derive(Component)]
pub struct PendingMaterialTexture(pub Handle<StandardMaterial>);

/// Marker for the orbiting camera entity.
#[derive(Component)]
pub struct MainCamera;

/// Controls the parameters of [`orbit_camera`].
///
/// Insert this resource in your startup system with the values appropriate
/// for your scene before [`orbit_camera`] runs.
#[derive(Resource)]
pub struct OrbitConfig {
    /// World-space point the camera looks at and orbits around.
    pub target: Vec3,
    /// Horizontal distance from target.
    pub radius: f32,
    /// Fixed camera height.
    pub height: f32,
    /// Seconds for one full revolution.
    pub period_secs: f32,
}

impl Default for OrbitConfig {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            radius: 35.0,
            height: 12.0,
            period_secs: 40.0,
        }
    }
}

/// Spawns ambient and directional lighting suitable for architectural previews.
pub fn setup_lighting(mut commands: Commands) {
    commands.insert_resource(GlobalAmbientLight {
        color: WHITE.into(),
        brightness: 800.0,
        ..default()
    });

    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            shadows_enabled: true,
            ..default()
        },
        Transform::from_xyz(20.0, 35.0, -15.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
}

/// Continuously orbits the [`MainCamera`] around [`OrbitConfig::target`].
pub fn orbit_camera(
    config: Res<OrbitConfig>,
    time: Res<Time>,
    mut query: Query<&mut Transform, With<MainCamera>>,
) {
    let angle = time.elapsed_secs() * std::f32::consts::TAU / config.period_secs;
    for mut transform in &mut query {
        let x = config.target.x + config.radius * angle.cos();
        let z = config.target.z + config.radius * angle.sin();
        *transform =
            Transform::from_xyz(x, config.height, z).looking_at(config.target, Vec3::Y);
    }
}

/// Applies generated albedo / normal / ORM textures to their target material
/// once the async generation task completes, then despawns the task entity.
pub fn apply_textures(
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

/// Sums the `Absolute` slot sizes in the first variant of `rule`.
///
/// Returns `0.0` if the rule is absent or has no `Split` op.
/// Use this to compute a bounding scope dimension from top-level grammar splits.
pub fn sum_absolute_splits(genotype: &ShapeGenotype, rule: &str) -> f64 {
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

/// Propagates a bounding scope from the grammar root down through every
/// reachable rule via BFS, normalising any `Split` whose `Absolute` slot sum
/// would exceed the available dimension.
///
/// Tracks scope evolution across rule boundaries through `Extrude`, `Split`,
/// `Comp(Faces)`, and `Repeat` ops. Re-visits a rule whenever a tighter scope
/// is seen so cascading constraints propagate fully.
pub fn propagate_normalize(genotype: &mut ShapeGenotype, lot: symbios_shape::Vec3) {
    use std::collections::{HashMap, VecDeque};

    let mut queue: VecDeque<(String, f64, f64, f64)> = VecDeque::new();
    let mut min_scope: HashMap<String, (f64, f64, f64)> = HashMap::new();

    queue.push_back(("Lot".to_string(), lot.x, 0.0, lot.z));

    while let Some((rule_name, avail_x, avail_y, avail_z)) = queue.pop_front() {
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

        let ops = genotype
            .rules
            .get(&rule_name)
            .and_then(|vs| vs.first())
            .map(|v| v.ops.clone())
            .unwrap_or_default();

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
                        let (fx, fy) = match case.selector {
                            FaceSelector::Front | FaceSelector::Back => (sx, sy),
                            FaceSelector::Left | FaceSelector::Right => (sz, sy),
                            FaceSelector::Top | FaceSelector::Bottom => (sx, sz),
                            FaceSelector::Side | FaceSelector::All => (sx.min(sz), sy),
                        };
                        queue.push_back((case.rule.clone(), fx, fy, 0.0));
                    }
                }

                ShapeOp::Repeat { axis, tile_size, rule } => {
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
