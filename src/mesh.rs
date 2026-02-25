//! Procedural mesh generation for CGA shape terminals.
//!
//! Provides [`build_tapered_cuboid`], which generates a tapered prism mesh from
//! a size and taper factor. This is the fallback geometry used when a [`Terminal`]'s
//! `mesh_id` is not registered in the [`ShapeRegistry`].
//!
//! [`ShapeRegistry`]: crate::registry::ShapeRegistry
//! [`Terminal`]: symbios_shape::Terminal

use bevy::asset::RenderAssetUsages;
use bevy::math::Vec3;
use bevy::mesh::{Indices, Mesh, PrimitiveTopology};

/// Builds a tapered prism mesh from a unit cube that fits in a `(1, 1, 1)` bounding box.
///
/// The mesh is centered at the origin so that it can be placed via [`scope_to_transform`].
/// The caller's `Transform::scale` (from `scope_to_transform`) stretches the unit
/// geometry to fill the actual scope extents.
///
/// `taper` ∈ `[0.0, 1.0]`:
/// - `0.0`: box (all 4 top vertices at full width).
/// - `1.0`: pyramid (top 4 vertices collapse to a single apex).
/// - Intermediate: a frustum / tapered prism.
///
/// Uses 24 vertices (4 per face) to allow per-face flat normals, with 36 indices.
///
/// [`scope_to_transform`]: crate::transform::scope_to_transform
pub fn build_tapered_cuboid(taper: f32) -> Mesh {
    let taper = taper.clamp(0.0, 1.0);

    // Unit box corners: X ∈ [-0.5, 0.5], Y ∈ [-0.5, 0.5], Z ∈ [-0.5, 0.5].
    // Taper shrinks the top four corners toward the Y-axis center (x=0, z=0).
    let shrink = taper * 0.5; // how much each top corner moves inward on X and Z

    // Bottom corners (y = -0.5), full width
    let b0 = Vec3::new(-0.5, -0.5, -0.5); // front-left
    let b1 = Vec3::new(0.5, -0.5, -0.5); // front-right
    let b2 = Vec3::new(0.5, -0.5, 0.5); // back-right
    let b3 = Vec3::new(-0.5, -0.5, 0.5); // back-left

    // Top corners (y = 0.5), tapered inward
    let t0 = Vec3::new(-0.5 + shrink, 0.5, -0.5 + shrink); // front-left
    let t1 = Vec3::new(0.5 - shrink, 0.5, -0.5 + shrink); // front-right
    let t2 = Vec3::new(0.5 - shrink, 0.5, 0.5 - shrink); // back-right
    let t3 = Vec3::new(-0.5 + shrink, 0.5, 0.5 - shrink); // back-left

    // Face normals (computed from face geometry, approximated as flat directions).
    // For a tapered prism the side normals tilt inward at the top; we compute them
    // from the actual face geometry using the cross product of two edge vectors.
    let normal_bottom = Vec3::NEG_Y;
    let normal_top = Vec3::Y;

    // Side face normals: computed from CCW vertex order (first triangle of each face).
    // face_normal(a, b, c, _) = (b-a) × (c-a), which points outward for CCW winding.
    let front_n = face_normal(b1, b0, t0, t1); // −Z (face at z = −0.5)
    let back_n = face_normal(b3, b2, t2, t3); // +Z (face at z = +0.5)
    let left_n = face_normal(b0, b3, t3, t0); // −X (face at x = −0.5)
    let right_n = face_normal(b2, b1, t1, t2); // +X (face at x = +0.5)

    // 24 vertices: 4 per face, 6 faces, CCW winding from outside.
    // Indices always use pattern [b, b+1, b+2, b, b+2, b+3] (two CCW triangles per quad).
    // Vertex order verified via cross product: (v1−v0) × (v2−v0) points outward for all faces.
    //   Bottom: (b1−b0)×(b2−b0) = (1,0,0)×(1,0,1) = (0,−1,0) = −Y ✓
    //   Top:    (t3−t0)×(t2−t0) = (0,0,1)×(1,0,1) = (0,+1,0) = +Y ✓
    //   Front:  (b0−b1)×(t0−b1) = (−1,0,0)×(−1,1,0) = (0,0,−1) = −Z ✓
    //   Back:   (b2−b3)×(t2−b3) = (1,0,0)×(1,1,0) = (0,0,+1) = +Z ✓
    //   Left:   (b3−b0)×(t3−b0) = (0,0,1)×(0,1,1) = (−1,0,0) = −X ✓
    //   Right:  (b1−b2)×(t1−b2) = (0,0,−1)×(0,1,−1) = (+1,0,0) = +X ✓
    #[rustfmt::skip]
    let positions: Vec<[f32; 3]> = vec![
        // Bottom (normal = −Y): CCW from below
        b0.to_array(), b1.to_array(), b2.to_array(), b3.to_array(),
        // Top (normal = +Y): CCW from above
        t0.to_array(), t3.to_array(), t2.to_array(), t1.to_array(),
        // Front (normal = −Z): CCW from outside (−Z side)
        b1.to_array(), b0.to_array(), t0.to_array(), t1.to_array(),
        // Back (normal = +Z): CCW from outside (+Z side)
        b3.to_array(), b2.to_array(), t2.to_array(), t3.to_array(),
        // Left (normal = −X): CCW from outside (−X side)
        b0.to_array(), b3.to_array(), t3.to_array(), t0.to_array(),
        // Right (normal = +X): CCW from outside (+X side)
        b2.to_array(), b1.to_array(), t1.to_array(), t2.to_array(),
    ];

    #[rustfmt::skip]
    let normals: Vec<[f32; 3]> = vec![
        // Bottom
        normal_bottom.to_array(), normal_bottom.to_array(),
        normal_bottom.to_array(), normal_bottom.to_array(),
        // Top
        normal_top.to_array(), normal_top.to_array(),
        normal_top.to_array(), normal_top.to_array(),
        // Front
        front_n.to_array(), front_n.to_array(), front_n.to_array(), front_n.to_array(),
        // Back
        back_n.to_array(), back_n.to_array(), back_n.to_array(), back_n.to_array(),
        // Left
        left_n.to_array(), left_n.to_array(), left_n.to_array(), left_n.to_array(),
        // Right
        right_n.to_array(), right_n.to_array(), right_n.to_array(), right_n.to_array(),
    ];

    // UV mapping: each face is a simple [0,1]×[0,1] quad.
    let face_uvs: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let uvs: Vec<[f32; 2]> = face_uvs.iter().cloned().cycle().take(24).collect();

    // Each face quad is two CCW triangles: (0,1,2) and (0,2,3) in face-local indices.
    // With base index `b` for each face of 4 verts:
    let indices: Vec<u32> = (0..6u32)
        .flat_map(|face| {
            let b = face * 4;
            [b, b + 1, b + 2, b, b + 2, b + 3]
        })
        .collect();

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    let _ = mesh.generate_tangents();
    mesh
}

/// Computes the outward-facing normal for a quad with vertices in CCW order
/// (when viewed from outside). Uses the cross product of two diagonals.
fn face_normal(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec3 {
    let _ = d; // fourth vertex unused; normal from first triangle suffices
    (b - a).cross(c - a).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_has_correct_vertex_count() {
        let mesh = build_tapered_cuboid(0.0);
        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
        assert_eq!(positions.len(), 24);
    }

    #[test]
    fn box_has_correct_index_count() {
        let mesh = build_tapered_cuboid(0.0);
        if let Some(Indices::U32(idx)) = mesh.indices() {
            assert_eq!(idx.len(), 36);
        } else {
            panic!("expected U32 indices");
        }
    }

    #[test]
    fn pyramid_has_same_structure() {
        let mesh = build_tapered_cuboid(1.0);
        let positions = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
        assert_eq!(positions.len(), 24);
    }

    /// Verify every triangle's winding produces an outward-facing normal by checking
    /// the sign of its dot product with the stored per-face normal attribute.
    #[test]
    fn winding_is_ccw_from_outside() {
        for taper in [0.0f32, 0.5, 1.0] {
            let mesh = build_tapered_cuboid(taper);

            let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
                Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p,
                _ => panic!("expected Float32x3 positions"),
            };
            let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
                Some(bevy::mesh::VertexAttributeValues::Float32x3(n)) => n,
                _ => panic!("expected Float32x3 normals"),
            };
            let indices = match mesh.indices() {
                Some(Indices::U32(idx)) => idx.clone(),
                _ => panic!("expected U32 indices"),
            };

            for tri in indices.chunks(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let p0 = Vec3::from(positions[i0]);
                let p1 = Vec3::from(positions[i1]);
                let p2 = Vec3::from(positions[i2]);
                let face_n = Vec3::from(normals[i0]); // all 4 verts of a face share the same normal
                let computed = (p1 - p0).cross(p2 - p0);
                // Skip degenerate triangles (e.g. taper=1 collapses the top face to a point).
                if computed.length_squared() < 1e-10 {
                    continue;
                }
                assert!(
                    computed.dot(face_n) > 0.0,
                    "CW winding at taper={taper}: tri ({i0},{i1},{i2}), \
                     computed={computed:?}, stored={face_n:?}"
                );
            }
        }
    }

    #[test]
    fn normals_are_unit_length() {
        let mesh = build_tapered_cuboid(0.5);
        if let Some(bevy::mesh::VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        {
            for n in normals {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-5, "non-unit normal: {:?}", n);
            }
        } else {
            panic!("expected Float32x3 normals");
        }
    }
}
