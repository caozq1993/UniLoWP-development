use std::ffi::CString;

use crate::exchange::{MigrationBatch, ProcessorFaceMap};
use crate::mesh::{MeshKernel, PatchKernel};
use crate::store::ParticleStore;
use crate::transport::ParticleStepWorkspace;
use crate::types::Conserved;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct Config {
    pub gas_r: f64,
    pub gas_n_dof: i32,
    pub gas_gamma_override: f64,
    pub gas_prandtl: f64,
    pub seed: u64,
    pub ref_parcels_per_cell: i32,
    pub max_migration_rounds: i32,
    pub wall_temperature: f64,
    pub wall_accommodation: f64,
    pub reference_temperature: f64,
    pub shakhov_q_max: f64,
    pub parcel_cap_factor: f64,
    pub identity_quantum: f64,
    pub local_rank: i32,
    pub n_ranks: i32,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if !self.gas_r.is_finite() || self.gas_r <= 0.0 {
            return Err(Error::argument(format!(
                "gas_R must be positive, got {}",
                self.gas_r
            )));
        }
        if self.gas_n_dof < 3 || self.gas_n_dof > 6 {
            return Err(Error::argument(format!(
                "gas nDOF must be in [3,6], got {}",
                self.gas_n_dof
            )));
        }
        if !self.gas_gamma_override.is_finite()
            || (self.gas_gamma_override != 0.0 && self.gas_gamma_override <= 1.0)
        {
            return Err(Error::argument(format!(
                "gas_gamma_override must be 0 or > 1, got {}",
                self.gas_gamma_override
            )));
        }
        if !self.gas_prandtl.is_finite() || self.gas_prandtl <= 0.0 {
            return Err(Error::argument(format!(
                "gas_prandtl must be positive, got {}",
                self.gas_prandtl
            )));
        }
        if self.ref_parcels_per_cell <= 0 {
            return Err(Error::argument(format!(
                "ref_parcels_per_cell must be positive, got {}",
                self.ref_parcels_per_cell
            )));
        }
        if !self.reference_temperature.is_finite() || self.reference_temperature <= 0.0 {
            return Err(Error::argument(format!(
                "reference_temperature must be positive, got {}",
                self.reference_temperature
            )));
        }
        if !self.identity_quantum.is_finite() || self.identity_quantum <= 0.0 {
            return Err(Error::argument(format!(
                "identity_quantum must be positive, got {}",
                self.identity_quantum
            )));
        }
        if !self.wall_temperature.is_finite() {
            return Err(Error::argument(format!(
                "wall_temperature must be finite, got {}",
                self.wall_temperature
            )));
        }
        if !self.wall_accommodation.is_finite()
            || self.wall_accommodation < 0.0
            || self.wall_accommodation > 1.0
        {
            return Err(Error::argument(format!(
                "wall_accommodation must be in [0,1], got {}",
                self.wall_accommodation
            )));
        }
        if self.local_rank < 0 || self.n_ranks < 1 || self.local_rank >= self.n_ranks {
            return Err(Error::argument(format!(
                "invalid rank config: local_rank={}, n_ranks={}",
                self.local_rank, self.n_ranks
            )));
        }
        if self.max_migration_rounds < 0 {
            return Err(Error::argument(format!(
                "max_migration_rounds must be >= 0, got {}",
                self.max_migration_rounds
            )));
        }
        if !self.shakhov_q_max.is_finite() || self.shakhov_q_max <= 0.0 {
            return Err(Error::argument(format!(
                "shakhov_q_max must be finite and positive, got {}",
                self.shakhov_q_max
            )));
        }
        if !self.parcel_cap_factor.is_finite() || self.parcel_cap_factor <= 0.0 {
            return Err(Error::argument(format!(
                "parcel_cap_factor must be finite and positive, got {}",
                self.parcel_cap_factor
            )));
        }
        Ok(())
    }

    /// Effective thermal degrees of freedom, mirroring `GasModel::dof()`.
    pub fn gas_dof(&self) -> f64 {
        let gamma = if self.gas_gamma_override > 1.0 {
            self.gas_gamma_override
        } else {
            1.0 + 2.0 / self.gas_n_dof as f64
        };
        2.0 / (gamma - 1.0)
    }
}

/// Opaque Rust-owned particle system state.
pub struct ParticleSystem {
    pub mesh: MeshKernel,
    pub patches: Vec<PatchKernel>,
    pub config: Config,
    pub store: ParticleStore,
    pub workspace: ParticleStepWorkspace,
    pub face_map: Option<ProcessorFaceMap>,
    pub cached_migration_batch: Option<MigrationBatch>,
    pub cell_mass: Vec<f64>,
    pub mass_scale: Vec<f64>,
    pub moments: Vec<Conserved>,
    pub n_scale: i32,
    pub moments_fresh: bool,
    pub initial_pending: bool,
    last_error: CString,
}

impl ParticleSystem {
    pub fn new(
        mesh: MeshKernel,
        patches: Vec<PatchKernel>,
        config: Config,
        store: ParticleStore,
    ) -> Result<Self> {
        config.validate()?;
        mesh.validate()?;
        mesh.validate_patches(patches.len())?;
        for (i, p) in patches.iter().enumerate() {
            p.validate(i)?;
        }
        store.validate(mesh.n_cells as i32)?;

        let last_error = CString::new("").expect("empty CString");
        let workspace = ParticleStepWorkspace::new(mesh.n_faces);
        let face_map = Some(ProcessorFaceMap::build(&mesh, config.local_rank)?);
        let nc = mesh.n_cells;
        Ok(Self {
            mesh,
            patches,
            config,
            store,
            workspace,
            face_map,
            cached_migration_batch: None,
            cell_mass: vec![0.0; nc],
            mass_scale: vec![1.0; nc],
            moments: vec![Conserved::default(); nc],
            n_scale: 0,
            moments_fresh: false,
            initial_pending: true,
            last_error,
        })
    }

    pub fn set_last_error(&mut self, err: &Error) {
        let text = err.to_string().replace('\0', " ");
        self.last_error = CString::new(text).unwrap_or_else(|_| CString::new("error").unwrap());
    }

    pub fn clear_error(&mut self) {
        if !self.last_error.as_bytes().is_empty() {
            self.last_error = CString::new("").expect("empty CString");
        }
    }

    pub fn last_error_ptr(&self) -> *const std::ffi::c_char {
        self.last_error.as_ptr()
    }

    pub fn skip_initial_sample(&mut self) {
        self.initial_pending = false;
    }
}
