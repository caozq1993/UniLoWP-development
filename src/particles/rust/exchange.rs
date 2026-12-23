use std::collections::HashMap;

use crate::mesh::{FaceKind, MeshKernel, PatchKernel};
use crate::rng::step_stream_seed;
use crate::store::ParticleStore;
use crate::system::Config;
use crate::transport::{fly, ParticleStepWorkspace};
use crate::types::Vec3;
use crate::{Error, Result};

pub const MIGRANT_BYTES: usize = 9 * 8 + 2 * 8 + 8;

/// Wire record for one parcel crossing a rank boundary.
/// Layout: 9 f64 + rngKey u64 + faceIdentifier u64 + destinationRank i64.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Migrant {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub internal_energy: f64,
    pub mass: f64,
    pub remaining_time: f64,
    pub rng_key: u64,
    pub face_identifier: u64,
    pub destination_rank: i64,
}

impl Migrant {
    pub fn pack_into(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() < MIGRANT_BYTES {
            return Err(Error::argument(format!(
                "migrant pack buffer has {} bytes, need {MIGRANT_BYTES}",
                dst.len()
            )));
        }
        let values = [
            self.x,
            self.y,
            self.z,
            self.vx,
            self.vy,
            self.vz,
            self.internal_energy,
            self.mass,
            self.remaining_time,
        ];
        for (i, value) in values.iter().enumerate() {
            dst[8 * i..8 * i + 8].copy_from_slice(&value.to_ne_bytes());
        }
        dst[72..80].copy_from_slice(&self.rng_key.to_ne_bytes());
        dst[80..88].copy_from_slice(&self.face_identifier.to_ne_bytes());
        dst[88..96].copy_from_slice(&self.destination_rank.to_ne_bytes());
        Ok(())
    }

    pub fn unpack(src: &[u8]) -> Result<Self> {
        if src.len() < MIGRANT_BYTES {
            return Err(Error::argument(format!(
                "migrant record has {} bytes, need {MIGRANT_BYTES}",
                src.len()
            )));
        }
        let mut vals = [0.0f64; 9];
        for (i, value) in vals.iter_mut().enumerate() {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&src[8 * i..8 * i + 8]);
            *value = f64::from_ne_bytes(raw);
        }
        let read_u64 = |off: usize| -> u64 {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(&src[off..off + 8]);
            u64::from_ne_bytes(raw)
        };
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&src[88..96]);
        Ok(Self {
            x: vals[0],
            y: vals[1],
            z: vals[2],
            vx: vals[3],
            vy: vals[4],
            vz: vals[5],
            internal_energy: vals[6],
            mass: vals[7],
            remaining_time: vals[8],
            rng_key: read_u64(72),
            face_identifier: read_u64(80),
            destination_rank: i64::from_ne_bytes(raw),
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MigrationBin {
    pub dest_rank: i32,
    pub offset_bytes: i64,
    pub count: i64,
}

#[derive(Debug, Clone, Default)]
pub struct MigrationBatch {
    pub bins: Vec<MigrationBin>,
    pub bytes: Vec<u8>,
    pub total_count: i64,
}

/// Processor-face lookup table, mirroring the lazy map in C++
/// `ParticleOperator::exchangeParticles`.
pub struct ProcessorFaceMap {
    by_id: HashMap<u64, usize>,
    pub neighbors: Vec<i32>,
}

impl ProcessorFaceMap {
    pub fn build(mesh: &MeshKernel, local_rank: i32) -> Result<Self> {
        let mut by_id = HashMap::new();
        for f in 0..mesh.n_faces {
            if mesh.face_kind[f] != FaceKind::Processor {
                continue;
            }
            let id = mesh.face_identity[f];
            if let Some(prev) = by_id.insert(id, f) {
                return Err(Error::state(format!(
                    "duplicate processor face identity {id} at faces {prev} and {f}"
                )));
            }
        }
        let mut neighbors = Vec::new();
        for r in &mesh.cell_remote_rank {
            if *r >= 0 && *r != local_rank {
                neighbors.push(*r);
            }
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        Ok(Self { by_id, neighbors })
    }

    pub fn face(&self, id: u64) -> Option<usize> {
        self.by_id.get(&id).copied()
    }
}

/// Pack current outbox into per-destination contiguous byte bins and clear it.
/// Mirrors the packing half of `ParticleOperator::exchangeParticles`; MPI is
/// intentionally left to the C++ caller.
pub fn build_migration_batch(
    outbox: &mut Vec<Migrant>,
    n_ranks: i32,
    local_rank: i32,
) -> Result<MigrationBatch> {
    if n_ranks < 1 {
        return Err(Error::argument(format!(
            "n_ranks must be >= 1, got {n_ranks}"
        )));
    }
    let n = n_ranks as usize;
    let mut counts = vec![0usize; n];
    for m in outbox.iter() {
        let r = m.destination_rank;
        if r < 0 || r >= n_ranks as i64 || r == local_rank as i64 {
            return Err(Error::state(format!(
                "migrant parcel has invalid destination rank {r} (local {local_rank}, nRanks {n_ranks})"
            )));
        }
        counts[r as usize] += 1;
    }
    let mut bins = Vec::with_capacity(n);
    let mut offset = 0usize;
    for (r, count) in counts.iter().enumerate() {
        bins.push(MigrationBin {
            dest_rank: r as i32,
            offset_bytes: offset as i64,
            count: *count as i64,
        });
        offset += *count * MIGRANT_BYTES;
    }
    let mut bytes = vec![0u8; offset];
    let mut cursor = vec![0usize; n];
    for m in outbox.iter() {
        let r = m.destination_rank as usize;
        let pos = bins[r].offset_bytes as usize + cursor[r] * MIGRANT_BYTES;
        m.pack_into(&mut bytes[pos..pos + MIGRANT_BYTES])?;
        cursor[r] += 1;
    }
    let total_count = outbox.len() as i64;
    outbox.clear();
    Ok(MigrationBatch {
        bins,
        bytes,
        total_count,
    })
}

/// Unpack received migrant bytes into the particle store and finish each
/// interrupted flight. Mirrors the receive half of `exchangeParticles`.
pub fn apply_migrants(
    recv_bytes: &[u8],
    step: i32,
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    patches: &[PatchKernel],
    config: &Config,
    workspace: &mut ParticleStepWorkspace,
    face_map: &ProcessorFaceMap,
) -> Result<()> {
    if recv_bytes.len() % MIGRANT_BYTES != 0 {
        return Err(Error::state(format!(
            "received {} bytes, not a multiple of parcel record size {MIGRANT_BYTES}",
            recv_bytes.len()
        )));
    }
    let n_rec = recv_bytes.len() / MIGRANT_BYTES;
    let stream_base = step_stream_seed(config.seed as i32, step, 1);
    for k in 0..n_rec {
        let m = Migrant::unpack(&recv_bytes[k * MIGRANT_BYTES..(k + 1) * MIGRANT_BYTES])?;
        let f = face_map.face(m.face_identifier).ok_or_else(|| {
            Error::state(format!(
                "received parcel crosses face {}, which is not a local processor face",
                m.face_identifier
            ))
        })?;
        let c = mesh.face_owner[f];
        if c < 0 || (c as usize) >= mesh.n_cells {
            return Err(Error::state(format!(
                "received parcel face {f} has invalid owner cell {c}"
            )));
        }
        let c = c as usize;
        if !mesh.is_owned(c) {
            return Err(Error::state(format!(
                "received parcel lands in ghost cell {c}"
            )));
        }
        let n = mesh.outward_normal(c, f);
        let x_scale = m.x.abs() + m.y.abs() + m.z.abs();
        let eps_dist = (1.0e-10 * mesh.cell_length[c])
            .max(64.0 * f64::EPSILON * x_scale);
        let v = Vec3::new(m.vx, m.vy, m.vz);
        let mut pos = Vec3::new(m.x, m.y, m.z);
        let vm = v.magnitude();
        if vm > 1.0e-300 {
            pos += v * (eps_dist / vm);
        } else {
            pos -= n * eps_dist;
        }
        let tol = (1.0e-8 * mesh.cell_length[c]).max(
            4.0 * f64::EPSILON * (pos.x.abs() + pos.y.abs() + pos.z.abs()),
        );
        if !mesh.inside_cell(c, pos, tol)? {
            pos = mesh.cell_center[c];
        }

        store.add_particle(
            mesh.n_cells as i32,
            c as i32,
            pos,
            v,
            m.internal_energy,
            m.mass,
            m.rng_key,
        )?;
        let ip_new = store.len() - 1;
        let e = 0.5 * v.magnitude_squared() + m.internal_energy;
        workspace.crossed_mass[f] -= m.mass;
        workspace.crossed_momentum[f] -= v.active(mesh.dim) * m.mass;
        workspace.crossed_energy[f] -= m.mass * e;
        workspace.counters.n_migrated_in += 1;

        if m.remaining_time > 1.0e-300 {
            fly(
                store,
                ip_new,
                m.remaining_time,
                stream_base,
                mesh,
                patches,
                config,
                workspace,
            )?;
        }
    }
    Ok(())
}
