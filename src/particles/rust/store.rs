use crate::{Error, Result};
use crate::types::Vec3;

/// Structure-of-arrays persistent parcel store.
///
/// The field order and dead-slot/compaction semantics mirror
/// `src/state/particlePopulation.H`.
#[derive(Debug, Clone, Default)]
pub struct ParticleStore {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub internal_energy: Vec<f64>,
    pub mass: Vec<f64>,
    pub cell: Vec<i32>,
    pub rng_key: Vec<u64>,
    pub alive: Vec<u8>,

    pub alive_count: usize,
}

impl ParticleStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.alive.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.alive.is_empty()
    }

    pub fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.vx.clear();
        self.vy.clear();
        self.vz.clear();
        self.internal_energy.clear();
        self.mass.clear();
        self.cell.clear();
        self.rng_key.clear();
        self.alive.clear();
        self.alive_count = 0;
    }

    pub fn reserve(&mut self, additional: usize) {
        self.x.reserve(additional);
        self.y.reserve(additional);
        self.z.reserve(additional);
        self.vx.reserve(additional);
        self.vy.reserve(additional);
        self.vz.reserve(additional);
        self.internal_energy.reserve(additional);
        self.mass.reserve(additional);
        self.cell.reserve(additional);
        self.rng_key.reserve(additional);
        self.alive.reserve(additional);
    }

    pub fn shrink_to_fit(&mut self) {
        self.x.shrink_to_fit();
        self.y.shrink_to_fit();
        self.z.shrink_to_fit();
        self.vx.shrink_to_fit();
        self.vy.shrink_to_fit();
        self.vz.shrink_to_fit();
        self.internal_energy.shrink_to_fit();
        self.mass.shrink_to_fit();
        self.cell.shrink_to_fit();
        self.rng_key.shrink_to_fit();
        self.alive.shrink_to_fit();
    }

    pub fn field_lengths(&self) -> [usize; 11] {
        [
            self.x.len(),
            self.y.len(),
            self.z.len(),
            self.vx.len(),
            self.vy.len(),
            self.vz.len(),
            self.internal_energy.len(),
            self.mass.len(),
            self.cell.len(),
            self.rng_key.len(),
            self.alive.len(),
        ]
    }

    /// Append one live parcel. Mirrors `ParticlePopulation::addParticle`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_particle(
        &mut self,
        n_cells: i32,
        cell: i32,
        position: Vec3,
        velocity: Vec3,
        internal_energy: f64,
        mass: f64,
        rng_key: u64,
    ) -> Result<()> {
        if cell < 0 || cell >= n_cells {
            return Err(Error::argument(format!(
                "addParticle: invalid cell {cell} (nCells={n_cells})"
            )));
        }
        if !(mass > 0.0 && mass.is_finite()) {
            return Err(Error::argument(format!(
                "addParticle: invalid parcel mass {mass:.6e}"
            )));
        }

        self.x.push(position.x);
        self.y.push(position.y);
        self.z.push(position.z);
        self.vx.push(velocity.x);
        self.vy.push(velocity.y);
        self.vz.push(velocity.z);
        self.internal_energy.push(internal_energy);
        self.mass.push(mass);
        self.cell.push(cell);
        self.rng_key.push(rng_key);
        self.alive.push(1);
        self.alive_count += 1;
        Ok(())
    }

    /// Stable left-compaction of alive parcels. Mirrors `ParticlePopulation::compact`.
    pub fn compact(&mut self) -> usize {
        let n = self.alive.len();
        let mut write = 0usize;
        for i in 0..n {
            if self.alive[i] == 0 {
                continue;
            }
            if write != i {
                self.x[write] = self.x[i];
                self.y[write] = self.y[i];
                self.z[write] = self.z[i];
                self.vx[write] = self.vx[i];
                self.vy[write] = self.vy[i];
                self.vz[write] = self.vz[i];
                self.internal_energy[write] = self.internal_energy[i];
                self.mass[write] = self.mass[i];
                self.cell[write] = self.cell[i];
                self.rng_key[write] = self.rng_key[i];
            }
            write += 1;
        }

        self.x.truncate(write);
        self.y.truncate(write);
        self.z.truncate(write);
        self.vx.truncate(write);
        self.vy.truncate(write);
        self.vz.truncate(write);
        self.internal_energy.truncate(write);
        self.mass.truncate(write);
        self.cell.truncate(write);
        self.rng_key.truncate(write);
        self.alive.clear();
        self.alive.resize(write, 1);
        self.alive_count = write;
        write
    }

    /// Same threshold rule as `ParticlePopulation::needsCompact`.
    pub fn needs_compact(&self, frac: f64) -> bool {
        let n = self.alive.len();
        if n == 0 {
            return false;
        }
        let dead = n.saturating_sub(self.alive_count);
        dead > (frac * n as f64) as usize
    }

    /// Validate all parallel array lengths, alive flags, cell ids and masses.
    pub fn validate(&self, n_cells: i32) -> Result<()> {
        let n = self.alive.len();
        for (idx, len) in self.field_lengths().into_iter().enumerate() {
            if len != n {
                return Err(Error::state(format!(
                    "particle store field {idx} length {len} != alive length {n}"
                )));
            }
        }
        if self.alive_count > n {
            return Err(Error::state(format!(
                "alive_count {} exceeds slot count {n}",
                self.alive_count
            )));
        }
        let mut live = 0usize;
        for i in 0..n {
            if self.alive[i] == 0 {
                continue;
            }
            if self.alive[i] != 1 {
                return Err(Error::state(format!(
                    "particle {i} has invalid alive flag {}",
                    self.alive[i]
                )));
            }
            live += 1;
            let c = self.cell[i];
            if c < 0 || c >= n_cells {
                return Err(Error::state(format!(
                    "particle {i} sits in invalid cell {c}"
                )));
            }
            if !(self.mass[i] > 0.0 && self.mass[i].is_finite()) {
                return Err(Error::state(format!(
                    "particle {i} has invalid mass {:.6e}",
                    self.mass[i]
                )));
            }
            for (name, value) in [
                ("x", self.x[i]),
                ("y", self.y[i]),
                ("z", self.z[i]),
                ("vx", self.vx[i]),
                ("vy", self.vy[i]),
                ("vz", self.vz[i]),
                ("internalEnergy", self.internal_energy[i]),
            ] {
                if !value.is_finite() {
                    return Err(Error::numeric(format!(
                        "particle {i} has non-finite {name}={value}"
                    )));
                }
            }
        }
        if live != self.alive_count {
            return Err(Error::state(format!(
                "alive_count {} does not match live flags {live}",
                self.alive_count
            )));
        }
        Ok(())
    }
}
