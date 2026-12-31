use crate::rng::Rng;
use crate::{Error, Result};
use crate::types::Vec3;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceKind {
    Internal = 0,
    Processor = 1,
    Boundary = 2,
    Unused = 3,
}

impl FaceKind {
    pub fn from_i32(value: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::Internal),
            1 => Ok(Self::Processor),
            2 => Ok(Self::Boundary),
            3 => Ok(Self::Unused),
            _ => Err(Error::argument(format!("unknown face kind {value}"))),
        }
    }
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleAction {
    Escape = 0,
    Specular = 1,
    Diffuse = 2,
    Periodic = 3,
}

impl ParticleAction {
    pub fn from_i32(value: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::Escape),
            1 => Ok(Self::Specular),
            2 => Ok(Self::Diffuse),
            3 => Ok(Self::Periodic),
            _ => Err(Error::argument(format!(
                "unknown particle action {value}"
            ))),
        }
    }
}

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfluxLaw {
    None = 0,
    HalfMaxwellAtRest = 1,
    OneWayDrifting = 2,
}

impl InfluxLaw {
    pub fn from_i32(value: i32) -> Result<Self> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::HalfMaxwellAtRest),
            2 => Ok(Self::OneWayDrifting),
            _ => Err(Error::argument(format!("unknown influx law {value}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PatchKernel {
    pub action: ParticleAction,
    pub influx_law: InfluxLaw,
    pub rho: f64,
    pub u: Vec3,
    pub temperature: f64,
    pub wall_temperature: f64,
    pub accommodation: f64,
}

impl PatchKernel {
    pub fn validate(&self, index: usize) -> Result<()> {
        if !self.rho.is_finite()
            || !self.temperature.is_finite()
            || !self.wall_temperature.is_finite()
            || !self.accommodation.is_finite()
            || !self.u.x.is_finite()
            || !self.u.y.is_finite()
            || !self.u.z.is_finite()
        {
            return Err(Error::argument(format!(
                "patch {index} has non-finite state"
            )));
        }
        // Negative accommodation/wallT are the established sentinel meaning
        // "fall back to the global config" (PatchSpec defaults to -1).
        if self.accommodation > 1.0 {
            return Err(Error::argument(format!(
                "patch {index} accommodation {} must be <= 1 (negative = global)",
                self.accommodation
            )));
        }
        if self.wall_temperature == 0.0 {
            return Err(Error::argument(format!(
                "patch {index} wallT must be non-zero (negative = global)"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct MeshSampling {
    pub offsets: Vec<i32>,        // n_cells + 1 (empty when no sampling data)
    pub a: Vec<Vec3>,
    pub b: Vec<Vec3>,
    pub c: Vec<Vec3>,
    pub d: Vec<Vec3>,
    pub cum_weight: Vec<f64>,
    pub cell_direct_triangle: Vec<u8>, // n_cells, 1 for 2-D direct triangle
}

/// Immutable per-rank mesh kernel copied from C++ at system creation.
/// No raw C++ pointer is retained.
#[derive(Debug, Clone)]
pub struct MeshKernel {
    pub dim: i32,
    pub n_cells: usize,
    pub n_faces: usize,

    pub cell_center: Vec<Vec3>,
    pub cell_volume: Vec<f64>,
    pub cell_length: Vec<f64>,
    pub cell_remote_rank: Vec<i32>,
    pub cell_is_ghost: Vec<u8>,

    pub cell_face_offsets: Vec<i32>,
    pub cell_faces: Vec<i32>,

    pub face_owner: Vec<i32>,
    pub face_neighbor: Vec<i32>,
    pub face_kind: Vec<FaceKind>,
    pub face_center: Vec<Vec3>,
    pub face_normal: Vec<Vec3>,
    pub face_area: Vec<f64>,
    pub face_patch: Vec<i32>,
    pub face_identity: Vec<u64>,

    pub sampling: MeshSampling,
}

impl MeshKernel {
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        dim: i32,
        n_cells: i32,
        n_faces: i32,
        cell_center: Vec<Vec3>,
        cell_volume: Vec<f64>,
        cell_length: Vec<f64>,
        cell_remote_rank: Vec<i32>,
        cell_is_ghost: Vec<u8>,
        cell_face_offsets: Vec<i32>,
        cell_faces: Vec<i32>,
        face_owner: Vec<i32>,
        face_neighbor: Vec<i32>,
        face_kind: Vec<FaceKind>,
        face_center: Vec<Vec3>,
        face_normal: Vec<Vec3>,
        face_area: Vec<f64>,
        face_patch: Vec<i32>,
        face_identity: Vec<u64>,
        sampling: MeshSampling,
    ) -> Result<Self> {
        if dim != 2 && dim != 3 {
            return Err(Error::argument(format!(
                "mesh dimension must be 2 or 3, got {dim}"
            )));
        }
        if n_cells < 0 || n_faces < 0 {
            return Err(Error::argument(format!(
                "negative mesh size: n_cells={n_cells}, n_faces={n_faces}"
            )));
        }
        let nc = n_cells as usize;
        let nf = n_faces as usize;

        let mesh = Self {
            dim,
            n_cells: nc,
            n_faces: nf,
            cell_center,
            cell_volume,
            cell_length,
            cell_remote_rank,
            cell_is_ghost,
            cell_face_offsets,
            cell_faces,
            face_owner,
            face_neighbor,
            face_kind,
            face_center,
            face_normal,
            face_area,
            face_patch,
            face_identity,
            sampling,
        };
        mesh.validate()?;
        Ok(mesh)
    }

    pub fn validate(&self) -> Result<()> {
        let nc = self.n_cells;
        let nf = self.n_faces;
        let expect = |name: &str, actual: usize, wanted: usize| -> Result<()> {
            if actual != wanted {
                Err(Error::argument(format!(
                    "mesh array '{name}' length {actual} != expected {wanted}"
                )))
            } else {
                Ok(())
            }
        };
        expect("cell_center", self.cell_center.len(), nc)?;
        expect("cell_volume", self.cell_volume.len(), nc)?;
        expect("cell_length", self.cell_length.len(), nc)?;
        expect("cell_remote_rank", self.cell_remote_rank.len(), nc)?;
        expect("cell_is_ghost", self.cell_is_ghost.len(), nc)?;
        expect("cell_face_offsets", self.cell_face_offsets.len(), nc + 1)?;
        expect("face_owner", self.face_owner.len(), nf)?;
        expect("face_neighbor", self.face_neighbor.len(), nf)?;
        expect("face_kind", self.face_kind.len(), nf)?;
        expect("face_center", self.face_center.len(), nf)?;
        expect("face_normal", self.face_normal.len(), nf)?;
        expect("face_area", self.face_area.len(), nf)?;
        expect("face_patch", self.face_patch.len(), nf)?;
        expect("face_identity", self.face_identity.len(), nf)?;

        if nc > 0 && self.cell_face_offsets.first().copied() != Some(0) {
            return Err(Error::argument(
                "mesh cell_face_offsets[0] must be 0".to_string(),
            ));
        }
        for c in 0..nc {
            if !self.cell_volume[c].is_finite() || self.cell_volume[c] <= 0.0 {
                return Err(Error::argument(format!(
                    "cell {c} has invalid volume {}",
                    self.cell_volume[c]
                )));
            }
            if !self.cell_length[c].is_finite() || self.cell_length[c] <= 0.0 {
                return Err(Error::argument(format!(
                    "cell {c} has invalid length {}",
                    self.cell_length[c]
                )));
            }
            if self.cell_is_ghost[c] > 1 {
                return Err(Error::argument(format!(
                    "cell {c} has invalid ghost flag {}",
                    self.cell_is_ghost[c]
                )));
            }
            let cc = self.cell_center[c];
            if !cc.x.is_finite() || !cc.y.is_finite() || !cc.z.is_finite() {
                return Err(Error::argument(format!(
                    "cell {c} has non-finite center"
                )));
            }
        }
        let mut last = 0i32;
        for c in 0..nc {
            let begin = self.cell_face_offsets[c];
            let end = self.cell_face_offsets[c + 1];
            if begin < 0 || end < begin || (end as usize) > self.cell_faces.len() {
                return Err(Error::argument(format!(
                    "cell {c} has invalid face offsets [{begin},{end}) with {} faces",
                    self.cell_faces.len()
                )));
            }
            last = end;
            for k in begin..end {
                let f = self.cell_faces[k as usize];
                if f < 0 || (f as usize) >= nf {
                    return Err(Error::argument(format!(
                        "cell {c} references invalid face {f}"
                    )));
                }
            }
        }
        if nc > 0 {
            let total = self.cell_face_offsets[nc];
            if total != last || (total as usize) > self.cell_faces.len() {
                return Err(Error::argument(
                    "mesh cell_face_offsets inconsistent".to_string(),
                ));
            }
        }
        {
            let s = &self.sampling;
            if !s.offsets.is_empty() {
                expect("sampling.offsets", s.offsets.len(), nc + 1)?;
                if nc > 0 && s.offsets[0] != 0 {
                    return Err(Error::argument(
                        "mesh sampling offsets[0] must be 0".to_string(),
                    ));
                }
                let ns = s.offsets.last().copied().unwrap_or(0).max(0) as usize;
                expect("sampling.a", s.a.len(), ns)?;
                expect("sampling.b", s.b.len(), ns)?;
                expect("sampling.c", s.c.len(), ns)?;
                expect("sampling.d", s.d.len(), ns)?;
                expect("sampling.cum_weight", s.cum_weight.len(), ns)?;
                expect("sampling.cell_direct_triangle", s.cell_direct_triangle.len(), nc)?;
                for c in 0..nc {
                    let b = s.offsets[c];
                    let e = s.offsets[c + 1];
                    if b < 0 || e < b || (e as usize) > ns {
                        return Err(Error::argument(format!(
                            "cell {c} has invalid sampling offsets [{b},{e}) with {ns} simplices"
                        )));
                    }
                }
            }
        }
        for f in 0..nf {
            let o = self.face_owner[f];
            let n = self.face_neighbor[f];
            if o < 0 || (o as usize) >= nc {
                return Err(Error::argument(format!(
                    "face {f} has invalid owner {o}"
                )));
            }
            if n != -1 && (n < 0 || (n as usize) >= nc) {
                return Err(Error::argument(format!(
                    "face {f} has invalid neighbor {n}"
                )));
            }
            match self.face_kind[f] {
                FaceKind::Internal | FaceKind::Processor => {
                    if n < 0 {
                        return Err(Error::argument(format!(
                            "face {f} kind {:?} has no neighbor",
                            self.face_kind[f]
                        )));
                    }
                }
                FaceKind::Boundary => {
                    if n != -1 {
                        return Err(Error::argument(format!(
                            "boundary face {f} has neighbor {n}"
                        )));
                    }
                }
                FaceKind::Unused => {}
            }
            if !self.face_area[f].is_finite() || self.face_area[f] <= 0.0 {
                return Err(Error::argument(format!(
                    "face {f} has invalid area {}",
                    self.face_area[f]
                )));
            }
            let fnorm = self.face_normal[f];
            let fcenter = self.face_center[f];
            if !fnorm.x.is_finite()
                || !fnorm.y.is_finite()
                || !fnorm.z.is_finite()
                || !fcenter.x.is_finite()
                || !fcenter.y.is_finite()
                || !fcenter.z.is_finite()
            {
                return Err(Error::argument(format!(
                    "face {f} has non-finite geometry"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn cell_faces_of(&self, cell: usize) -> Result<&[i32]> {
        if cell >= self.n_cells {
            return Err(Error::argument(format!(
                "cell index {cell} out of range 0..{}",
                self.n_cells
            )));
        }
        let begin = self.cell_face_offsets[cell] as usize;
        let end = self.cell_face_offsets[cell + 1] as usize;
        Ok(&self.cell_faces[begin..end])
    }

    pub fn validate_patches(&self, n_patches: usize) -> Result<()> {
        for (f, &p) in self.face_patch.iter().enumerate() {
            if p < -1 || (p >= 0 && (p as usize) >= n_patches) {
                return Err(Error::argument(format!(
                    "face {f} references invalid patch {p} (n_patches={n_patches})"
                )));
            }
            if self.face_kind[f] == FaceKind::Boundary && p < 0 {
                return Err(Error::argument(format!(
                    "boundary face {f} has no patch"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn outward_normal(&self, cell: usize, face: usize) -> Vec3 {
        if self.face_owner[face] == cell as i32 {
            self.face_normal[face]
        } else {
            -self.face_normal[face]
        }
    }

    #[inline]
    pub fn other_cell(&self, cell: usize, face: usize) -> i32 {
        if self.face_owner[face] == cell as i32 {
            self.face_neighbor[face]
        } else {
            self.face_owner[face]
        }
    }

    pub fn inside_cell(&self, cell: usize, position: Vec3, tol: f64) -> Result<bool> {
        for &f in self.cell_faces_of(cell)? {
            let fi = f as usize;
            let n = self.outward_normal(cell, fi);
            if (position - self.face_center[fi]).dot(n) > tol {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Deterministic convex half-space projection onto the segment between
    /// `position` and the cell centre (strictly inside `tol` bounds, no RNG).
    pub fn project_into_cell(&self, cell: usize, position: Vec3, tol: f64) -> Vec3 {
        let center = self.cell_center[cell];
        let delta = center - position;
        let begin = self.cell_face_offsets[cell] as usize;
        let end = self.cell_face_offsets[cell + 1] as usize;
        let mut s_enter = 0.0_f64;
        for &f in &self.cell_faces[begin..end] {
            let fi = f as usize;
            let n = self.outward_normal(cell, fi);
            let d0 = (position - self.face_center[fi]).dot(n);
            let dc = (center - self.face_center[fi]).dot(n);
            if d0 > tol {
                if d0 > dc {
                    let s_req = (d0 - tol) / (d0 - dc);
                    if s_req > s_enter {
                        s_enter = s_req;
                    }
                } else {
                    s_enter = 1.0;
                }
            }
        }
        if s_enter <= 0.0 {
            return position;
        }
        let s = (s_enter + 1.0e-2 * (1.0 - s_enter)).min(1.0);
        position + delta * s
    }

    #[inline]
    pub fn is_owned(&self, cell: usize) -> bool {
        self.cell_is_ghost[cell] == 0
    }

    /// Uniform point inside a convex cell. Mirrors `Mesh::sampleCellPoint`.
    pub fn sample_cell_point(&self, cell: usize, rng: &mut Rng) -> Result<Vec3> {
        if cell >= self.n_cells {
            return Err(Error::argument(format!(
                "sampleCellPoint: cell {cell} out of range {}",
                self.n_cells
            )));
        }
        let s = &self.sampling;
        if s.offsets.is_empty() {
            return Err(Error::state(
                "sampleCellPoint: sampling data is not attached to MeshKernel",
            ));
        }
        let begin = s.offsets[cell] as usize;
        let end = s.offsets[cell + 1] as usize;
        if begin >= end {
            return Err(Error::state(format!(
                "sampleCellPoint: empty sampling simplex list at cell {cell}"
            )));
        }
        if self.dim == 2 && s.cell_direct_triangle.get(cell).copied().unwrap_or(0) != 0 {
            let xi = rng.uniform01();
            let eta = rng.uniform01().sqrt();
            let a = s.a[begin];
            let b = s.b[begin];
            let c = s.c[begin];
            return Ok(a * (1.0 - eta) + b * ((1.0 - xi) * eta) + c * (xi * eta));
        }
        let total = s.cum_weight[end - 1];
        if !(total > 1.0e-300) {
            return Err(Error::state(format!(
                "sampleCellPoint: non-positive sampling weight at cell {cell}"
            )));
        }
        let target = rng.uniform01() * total;
        let mut k = begin;
        while k + 1 < end && target > s.cum_weight[k] {
            k += 1;
        }
        let a = s.a[k];
        let b = s.b[k];
        let c = s.c[k];
        if self.dim == 2 {
            let xi = rng.uniform01();
            let eta = rng.uniform01().sqrt();
            return Ok(a * (1.0 - eta) + b * ((1.0 - xi) * eta) + c * (xi * eta));
        }
        let d = s.d[k];
        let mut r = [rng.uniform01(), rng.uniform01(), rng.uniform01()];
        r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let l0 = r[0];
        let l1 = r[1] - r[0];
        let l2 = r[2] - r[1];
        let l3 = 1.0 - r[2];
        Ok(a * l0 + b * l1 + c * l2 + d * l3)
    }
}
