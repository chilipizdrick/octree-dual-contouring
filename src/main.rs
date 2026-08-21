use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use glam::{Mat3A, Vec3A, vec3a};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

const EDGES: [(u8, u8); 12] = [
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
];

const HOMOGENEOUS_OFFSETS: [Vec3A; 26] = [
    vec3a(-1.0, 0.0, 0.0),
    vec3a(1.0, 0.0, 0.0),
    vec3a(0.0, -1.0, 0.0),
    vec3a(0.0, 1.0, 0.0),
    vec3a(0.0, 0.0, -1.0),
    vec3a(0.0, 0.0, 1.0),
    vec3a(-1.0, 1.0, 0.0),
    vec3a(-1.0, -1.0, 0.0),
    vec3a(-1.0, 0.0, 1.0),
    vec3a(-1.0, 0.0, -1.0),
    vec3a(1.0, 1.0, 0.0),
    vec3a(1.0, -1.0, 0.0),
    vec3a(1.0, 0.0, -1.0),
    vec3a(1.0, 0.0, 1.0),
    vec3a(0.0, -1.0, -1.0),
    vec3a(0.0, -1.0, 1.0),
    vec3a(0.0, 1.0, -1.0),
    vec3a(0.0, 1.0, 1.0),
    vec3a(-1.0, -1.0, -1.0),
    vec3a(-1.0, -1.0, 1.0),
    vec3a(-1.0, 1.0, -1.0),
    vec3a(-1.0, 1.0, 1.0),
    vec3a(1.0, -1.0, -1.0),
    vec3a(1.0, -1.0, 1.0),
    vec3a(1.0, 1.0, -1.0),
    vec3a(1.0, 1.0, 1.0),
];

#[derive(Default)]
struct MortonHasher(u64);

impl Hasher for MortonHasher {
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut arr = [0u8; 8];
        let len = bytes.len().min(8);
        arr[..len].copy_from_slice(&bytes[..len]);
        self.0 = u64::from_ne_bytes(arr);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i; // Bypass hashing completely
    }

    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
}
type MortonBuildHasher = BuildHasherDefault<MortonHasher>;
type MortonMap<V> = HashMap<MortonCode, V, MortonBuildHasher>;

#[derive(Debug)]
struct DualContouring<F> {
    sdf: F,
    root_pos: Vec3A,
    root_half_size: f32,
    max_depth: u8,
    nodes: Vec<OctreeNode>,
    spatial_hash: MortonMap<VertexData>,
    vertex_count: u32,
}

impl<F> DualContouring<F>
where
    F: Fn(Vec3A) -> f32 + Sync,
{
    pub fn new(
        sdf: F,
        root_cell_center_pos: Vec3A,
        root_cell_half_size: f32,
        max_depth: u8,
    ) -> Self {
        // Pre-allocate memory to prevent the allocator from thrashing during deep recursion
        let expected_nodes = 100_000.min(1 << (max_depth.min(6) * 3));

        Self {
            sdf,
            root_pos: root_cell_center_pos,
            root_half_size: root_cell_half_size,
            max_depth,
            nodes: Vec::with_capacity(expected_nodes),
            spatial_hash: MortonMap::with_capacity_and_hasher(
                expected_nodes,
                MortonBuildHasher::default(),
            ),
            vertex_count: 0,
        }
    }

    pub fn generate_mesh(&mut self) -> Mesh {
        // Ensure root node exists
        if self.nodes.is_empty() {
            self.nodes.push(OctreeNode::default());
        }

        self.calculate_vertices();

        let mut vertices = vec![[0.0; 3]; self.spatial_hash.len()];
        let mut normals = vec![[0.0; 3]; self.spatial_hash.len()];
        for vertex in self.spatial_hash.values() {
            let idx = vertex.index as usize;
            vertices[idx] = vertex.position.to_array();
            normals[idx] = vertex.normal.to_array();
        }

        let max_grid = 1 << self.max_depth;
        let root_min = self.root_pos - Vec3A::splat(self.root_half_size);
        let cell_size = (self.root_half_size * 2.0) / max_grid as f32;

        let indices: Vec<u32> = self
            .spatial_hash
            .par_iter()
            .flat_map(|(&code, &vertex)| {
                // Pre-allocate for max 3 quads (18 indices) to avoid reallocations
                let mut local_indices = Vec::with_capacity(18);

                let grid_to_world = |x: u32, y: u32, z: u32| -> Vec3A {
                    root_min + vec3a(x as f32, y as f32, z as f32) * cell_size
                };

                let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
                    if flip {
                        local_indices.extend_from_slice(&[v0, v3, v2, v0, v2, v1]);
                    } else {
                        local_indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
                    }
                };

                let (gx, gy, gz) = MortonCode::decode(code);
                let w = vertex.width;

                if let (Some(n1), Some(n2), Some(n3)) = (
                    self.find_neighbor(gx as i32, gy as i32 - 1, gz as i32, w, max_grid),
                    self.find_neighbor(gx as i32, gy as i32, gz as i32 - 1, w, max_grid),
                    self.find_neighbor(gx as i32, gy as i32 - 1, gz as i32 - 1, w, max_grid),
                ) {
                    let v1 = (self.sdf)(grid_to_world(gx, gy, gz));
                    let v2 = (self.sdf)(grid_to_world(gx + w, gy, gz));
                    if v1 * v2 < 0.0 {
                        emit_quad(vertex.index, n1.index, n3.index, n2.index, v1 > v2);
                    }
                }

                if let (Some(n1), Some(n2), Some(n3)) = (
                    self.find_neighbor(gx as i32 - 1, gy as i32, gz as i32, w, max_grid),
                    self.find_neighbor(gx as i32, gy as i32, gz as i32 - 1, w, max_grid),
                    self.find_neighbor(gx as i32 - 1, gy as i32, gz as i32 - 1, w, max_grid),
                ) {
                    let v1 = (self.sdf)(grid_to_world(gx, gy, gz));
                    let v2 = (self.sdf)(grid_to_world(gx, gy + w, gz));
                    if v1 * v2 < 0.0 {
                        emit_quad(vertex.index, n2.index, n3.index, n1.index, v1 > v2);
                    }
                }

                if let (Some(n1), Some(n2), Some(n3)) = (
                    self.find_neighbor(gx as i32 - 1, gy as i32, gz as i32, w, max_grid),
                    self.find_neighbor(gx as i32, gy as i32 - 1, gz as i32, w, max_grid),
                    self.find_neighbor(gx as i32 - 1, gy as i32 - 1, gz as i32, w, max_grid),
                ) {
                    let v1 = (self.sdf)(grid_to_world(gx, gy, gz));
                    let v2 = (self.sdf)(grid_to_world(gx, gy, gz + w));
                    if v1 * v2 < 0.0 {
                        emit_quad(vertex.index, n1.index, n3.index, n2.index, v1 > v2);
                    }
                }

                local_indices
            })
            .collect();

        Mesh {
            vertices,
            normals,
            indices,
        }
    }

    fn calculate_vertices(&mut self) {
        self.calculate_vertices_recursive(0, self.root_pos, self.root_half_size, 0);
    }

    fn calculate_vertices_recursive(
        &mut self,
        node_idx: usize,
        pos: Vec3A,
        half_size: f32,
        depth: u8,
    ) {
        if self.cell_is_homogeneous(pos, half_size) {
            return;
        }

        if depth < self.max_depth {
            self.subdivide(node_idx);

            let child_half_size = half_size * 0.5;
            for octant in 0..8 {
                let child_idx = self.nodes[node_idx].get_child_index(octant);
                let offset = Self::calculate_offset(child_half_size, octant);
                let child_pos = pos + offset;

                self.calculate_vertices_recursive(
                    child_idx as usize,
                    child_pos,
                    child_half_size,
                    depth + 1,
                );
            }
        } else if let Some(vertex_pos) = self.calculate_vertex_pos(pos, half_size) {
            let voxel_width = 1 << (self.max_depth - depth);
            let vertex_normal = self.calculate_normal(pos);
            let location_code = self.calculate_morton_code(pos, half_size);

            let vertex_data = VertexData {
                position: vertex_pos,
                normal: vertex_normal,
                index: self.vertex_count,
                width: voxel_width,
            };

            assert!(
                self.spatial_hash
                    .insert(location_code, vertex_data)
                    .is_none()
            );
            self.vertex_count += 1;
        }
    }

    fn calculate_morton_code(&self, pos: Vec3A, half_size: f32) -> MortonCode {
        let max_grid_size = 1 << self.max_depth;
        let max_grid_size_vec = Vec3A::splat(max_grid_size as f32);
        let min_corner = pos - half_size;

        let grid_coords = (min_corner - self.root_pos + self.root_half_size)
            / (self.root_half_size * 2.0)
            * max_grid_size_vec;

        let [x, y, z] = grid_coords.round().to_array();
        MortonCode::encode(x as u32, y as u32, z as u32)
    }

    fn calculate_vertex_pos(&self, pos: Vec3A, half_size: f32) -> Option<Vec3A> {
        let sdf = &self.sdf;
        let cell_vertices = Self::calculate_cell_vertices(pos, half_size);

        let mut corner_sdfs = [0.0; 8];
        for i in 0..8 {
            corner_sdfs[i] = sdf(cell_vertices[i]);
        }

        let mut points = [(Vec3A::ZERO, Vec3A::ZERO); 12];
        let mut k = 0;
        let mut mass_point = Vec3A::ZERO;

        for edge in EDGES {
            let idx1 = edge.0 as usize;
            let idx2 = edge.1 as usize;
            let v1 = corner_sdfs[idx1];
            let v2 = corner_sdfs[idx2];

            if v1 * v2 <= 0.0 {
                let p1 = cell_vertices[idx1];
                let p2 = cell_vertices[idx2];

                let intersection_pos = lerp_point(p1, p2, v1, v2);
                let n = self.calculate_normal(intersection_pos);

                points[k] = (intersection_pos, n);
                mass_point += intersection_pos;
                k += 1;
            }
        }

        if k == 0 {
            return None;
        }

        mass_point /= k as f32;

        let mut ata = Mat3A::ZERO;
        let mut atb = Vec3A::ZERO;

        for i in 0..k {
            let (p, n) = points[i];
            let p_local = p - mass_point; // Localize the coordinate

            let col0 = n * n.x;
            let col1 = n * n.y;
            let col2 = n * n.z;
            ata += Mat3A::from_cols(col0, col1, col2);

            atb += n * n.dot(p_local);
        }

        let weight = 0.05_f32;
        let weight_sq = weight * weight;

        // Apply Tikhonov regularization
        ata.x_axis.x += weight_sq;
        ata.y_axis.y += weight_sq;
        ata.z_axis.z += weight_sq;
        // We no longer add (mass_point * weight_sq) to atb because local M is (0,0,0)

        let det = ata.determinant();
        let local_vertex = if det.abs() > 1e-10 {
            ata.inverse() * atb
        } else {
            Vec3A::ZERO // Fall back to the origin (which is the mass point in global space)
        };

        let vertex = mass_point + local_vertex;

        Some(vertex.clamp(pos - half_size, pos + half_size))
    }

    const fn calculate_cell_vertices(pos: Vec3A, half_size: f32) -> [Vec3A; 8] {
        let [x, y, z] = pos.to_array();
        [
            vec3a(x - half_size, y - half_size, z - half_size),
            vec3a(x - half_size, y - half_size, z + half_size),
            vec3a(x - half_size, y + half_size, z - half_size),
            vec3a(x - half_size, y + half_size, z + half_size),
            vec3a(x + half_size, y - half_size, z - half_size),
            vec3a(x + half_size, y - half_size, z + half_size),
            vec3a(x + half_size, y + half_size, z - half_size),
            vec3a(x + half_size, y + half_size, z + half_size),
        ]
    }

    const fn calculate_offset(half_size: f32, octant: u32) -> Vec3A {
        let x = if (octant & 1) == 0 {
            -half_size
        } else {
            half_size
        };
        let y = if (octant & 2) == 0 {
            -half_size
        } else {
            half_size
        };
        let z = if (octant & 4) == 0 {
            -half_size
        } else {
            half_size
        };
        vec3a(x, y, z)
    }

    fn cell_is_homogeneous(&self, pos: Vec3A, half_size: f32) -> bool {
        let sdf = &self.sdf;
        let center_val = sdf(pos);

        for offset in HOMOGENEOUS_OFFSETS.iter() {
            if sdf(pos + half_size * *offset) * center_val < 0.0 {
                return false;
            }
        }
        true
    }

    fn subdivide(&mut self, node_idx: usize) {
        let first_child_idx = self.nodes.len() as u32;
        self.nodes.extend((0..8).map(|_| OctreeNode::default()));
        self.nodes[node_idx].set_as_branch(first_child_idx);
    }

    /// Optimized normal derivation using 4 tetrahedral samples instead of 6 central differences
    #[inline]
    fn calculate_normal(&self, pos: Vec3A) -> Vec3A {
        let eps = 1e-4;
        let k0 = vec3a(1.0, -1.0, -1.0);
        let k1 = vec3a(-1.0, -1.0, 1.0);
        let k2 = vec3a(-1.0, 1.0, -1.0);
        let k3 = vec3a(1.0, 1.0, 1.0);

        let n = k0 * (self.sdf)(pos + k0 * eps)
            + k1 * (self.sdf)(pos + k1 * eps)
            + k2 * (self.sdf)(pos + k2 * eps)
            + k3 * (self.sdf)(pos + k3 * eps);

        n.normalize()
    }

    fn find_neighbor(
        &self,
        x: i32,
        y: i32,
        z: i32,
        min_width: u32,
        max_grid: u32,
    ) -> Option<VertexData> {
        let max_grid = max_grid as i32;
        if x < 0 || y < 0 || z < 0 || x >= max_grid || y >= max_grid || z >= max_grid {
            return None;
        }

        let mut current_width = min_width;
        let max_width = 1 << self.max_depth;

        while current_width <= max_width {
            let sx = snap_to_grid(x as u32, current_width);
            let sy = snap_to_grid(y as u32, current_width);
            let sz = snap_to_grid(z as u32, current_width);

            let code = MortonCode::encode(sx, sy, sz);
            if let Some(v) = self.spatial_hash.get(&code) {
                return Some(*v);
            }
            current_width *= 2;
        }
        None
    }
}

#[inline(always)]
const fn snap_to_grid(val: u32, width: u32) -> u32 {
    val & !(width - 1)
}

#[derive(Debug, Default)]
struct OctreeNode(u32);

impl OctreeNode {
    const LEAF_MASK: u32 = 1 << 31;
    const INDEX_MASK: u32 = !Self::LEAF_MASK;

    #[inline]
    const fn is_leaf(&self) -> bool {
        (self.0 & Self::LEAF_MASK) != 0
    }

    #[inline]
    const fn child_base_index(&self) -> u32 {
        debug_assert!(!self.is_leaf());
        self.0 & Self::INDEX_MASK
    }

    #[inline]
    const fn get_child_index(&self, octant: u32) -> u32 {
        debug_assert!(octant < 8);
        self.child_base_index() + octant
    }

    #[inline]
    fn set_as_branch(&mut self, child_idx: u32) {
        self.0 = child_idx;
    }
}

#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq)]
struct MortonCode(u64);

impl MortonCode {
    #[inline]
    const fn expand_bits(mut v: u64) -> u64 {
        v &= 0x00000000001fffff;
        v = (v | (v << 32)) & 0x001f00000000ffff;
        v = (v | (v << 16)) & 0x001f0000ff0000ff;
        v = (v | (v << 8)) & 0x100f00f00f00f00f;
        v = (v | (v << 4)) & 0x10c30c30c30c30c3;
        v = (v | (v << 2)) & 0x1249249249249249;
        v
    }

    #[inline]
    const fn compact_bits(mut v: u64) -> u64 {
        v &= 0x1249249249249249;
        v = (v ^ (v >> 2)) & 0x10c30c30c30c30c3;
        v = (v ^ (v >> 4)) & 0x100f00f00f00f00f;
        v = (v ^ (v >> 8)) & 0x001f0000ff0000ff;
        v = (v ^ (v >> 16)) & 0x001f00000000ffff;
        v = (v ^ (v >> 32)) & 0x00000000001fffff;
        v
    }

    const fn encode(x: u32, y: u32, z: u32) -> Self {
        let val = (Self::expand_bits(x as u64) << 2)
            | (Self::expand_bits(y as u64) << 1)
            | Self::expand_bits(z as u64);
        Self(val)
    }

    const fn decode(code: Self) -> (u32, u32, u32) {
        let x = Self::compact_bits(code.0 >> 2) as u32;
        let y = Self::compact_bits(code.0 >> 1) as u32;
        let z = Self::compact_bits(code.0) as u32;
        (x, y, z)
    }
}

#[derive(Debug, Clone, Copy)]
struct VertexData {
    position: Vec3A,
    normal: Vec3A,
    index: u32,
    width: u32,
}

#[derive(Debug, Clone)]
struct Mesh {
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

#[inline]
fn lerp_point(p1: Vec3A, p2: Vec3A, v1: f32, v2: f32) -> Vec3A {
    let diff = v2 - v1;
    // Prevent divide-by-zero or NaN if the surface perfectly aligns with the edge
    if diff.abs() < 1e-7 {
        return (p1 + p2) * 0.5;
    }
    let s = -v1 / diff;
    p1.lerp(p2, s)
}

#[inline]
fn sphere(p: Vec3A) -> f32 {
    p.dot(p) - 1.0
}

fn frozen_ripple_disk(p: Vec3A) -> f32 {
    let r = (p.x * p.x + p.z * p.z).sqrt();
    let ripple_height = 0.3 * f32::exp(-2.0 * r) * f32::cos(20.0 * r);
    let d_top = p.y - ripple_height;
    let d_bottom = -0.8 - p.y;
    let d_y = d_top.max(d_bottom);
    let d_cyl = r - 1.8;
    d_y.max(d_cyl)
}

fn export_obj(mesh: &Mesh, path: &str) -> std::io::Result<()> {
    use std::fs::File;
    use std::io::{BufWriter, Write};

    let mut file = BufWriter::new(File::create(path)?);

    for v in &mesh.vertices {
        writeln!(file, "v {} {} {}", v[0], v[1], v[2])?;
    }

    for n in &mesh.normals {
        writeln!(file, "vn {} {} {}", n[0], n[1], n[2])?;
    }

    for chunk in mesh.indices.chunks_exact(3) {
        let i0 = chunk[0] + 1;
        let i1 = chunk[1] + 1;
        let i2 = chunk[2] + 1;

        writeln!(file, "f {}//{} {}//{} {}//{}", i0, i0, i1, i1, i2, i2)?;
    }

    Ok(())
}

fn main() {
    let mut algo = DualContouring::new(frozen_ripple_disk, Vec3A::splat(0.0), 3.0, 10);
    let mesh = algo.generate_mesh();
    println!(
        "Generated mesh: vertices: {}, indices: {}",
        mesh.vertices.len(),
        mesh.indices.len()
    );
    export_obj(&mesh, "test.obj").unwrap();
}
