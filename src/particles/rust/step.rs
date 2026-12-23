use crate::mesh::MeshKernel;
use crate::moments::compute_live_mass;
use crate::reweight::reweight;
use crate::rng::step_stream_seed;
use crate::source::{
    inject_inflow, reconcile_particle_mass, sample_wpd, SampleStats, SampleWpdInputs,
};
use crate::store::ParticleStore;
use crate::survival::apply_survival;
use crate::system::ParticleSystem;
use crate::transport::{fly, ParticleStepWorkspace};
use crate::types::{CellGradient, Conserved, RelaxTarget, Vec3};
use crate::{Error, Result};

pub struct StepView<'a> {
    pub step: i32,
    pub dt: f64,
    pub cell_mode: &'a [u8],
    pub beta_cell: &'a [f64],
    pub horizon_time: &'a [f64],
    pub nu: &'a [f64],
    pub alpha_src: &'a [f64],
    pub horizon_time_rate: &'a [f64],
    pub horizon_time_grad: &'a [Vec3],
    pub total: &'a [Conserved],
    pub target: &'a [RelaxTarget],
    pub gradient: &'a [CellGradient],
    pub parcel_mass_cell: &'a [f64],
    pub parcel_mass_target: &'a [f64],
    pub parcel_count_target: &'a [f64],
}

pub struct StepBuffers<'a> {
    pub crossed_mass: &'a mut [f64],
    pub crossed_energy: &'a mut [f64],
    pub crossed_momentum: &'a mut [Vec3],
    pub cell_mass: &'a mut [f64],
    pub mass_scale: &'a mut [f64],
    pub moments: &'a mut [Conserved],
    pub sample_eff: &'a mut [f64],
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BeginStatus {
    pub alive_count: i64,
    pub n_scale: i64,
    pub moments_fresh: i32,
    pub outbox_count: i64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EndStatus {
    pub alive_count: i64,
    pub n_scale: i64,
    pub moments_fresh: i32,
    pub n_relaxation_sink: i64,
    pub n_symmetry_hits: i64,
    pub n_diffuse_wall_hits: i64,
    pub n_vacuum_escapes: i64,
    pub n_migrated_out: i64,
    pub n_migrated_in: i64,
    pub n_injected: i64,
    pub p_symmetry_impulse: f64,
}

impl StepView<'_> {
    fn validate(&self, mesh: &MeshKernel) -> Result<()> {
        let nc = mesh.n_cells;
        let nf = mesh.n_faces;
        if !(self.dt > 0.0) || !self.dt.is_finite() {
            return Err(Error::argument(format!("invalid step dt={}", self.dt)));
        }
        for (name, len) in [
            ("cell_mode", self.cell_mode.len()),
            ("beta_cell", self.beta_cell.len()),
            ("horizon_time", self.horizon_time.len()),
            ("nu", self.nu.len()),
            ("alpha_src", self.alpha_src.len()),
            ("horizon_time_rate", self.horizon_time_rate.len()),
            ("horizon_time_grad", self.horizon_time_grad.len()),
            ("total", self.total.len()),
            ("target", self.target.len()),
            ("gradient", self.gradient.len()),
            ("parcel_mass_cell", self.parcel_mass_cell.len()),
            ("parcel_mass_target", self.parcel_mass_target.len()),
            ("parcel_count_target", self.parcel_count_target.len()),
        ] {
            if len < nc {
                return Err(Error::argument(format!(
                    "step view '{name}' has {len} entries for {nc} cells"
                )));
            }
        }
        let _ = nf;
        Ok(())
    }
}

fn validate_buffers(buffers: &StepBuffers<'_>, mesh: &MeshKernel) -> Result<()> {
    let nc = mesh.n_cells;
    let nf = mesh.n_faces;
    for (name, len) in [
        ("crossed_mass", buffers.crossed_mass.len()),
        ("crossed_energy", buffers.crossed_energy.len()),
        ("crossed_momentum", buffers.crossed_momentum.len()),
    ] {
        if len < nf {
            return Err(Error::argument(format!(
                "step buffers '{name}' has {len} entries for {nf} faces"
            )));
        }
    }
    for (name, len) in [
        ("cell_mass", buffers.cell_mass.len()),
        ("mass_scale", buffers.mass_scale.len()),
        ("moments", buffers.moments.len()),
        ("sample_eff", buffers.sample_eff.len()),
    ] {
        if len < nc {
            return Err(Error::argument(format!(
                "step buffers '{name}' has {len} entries for {nc} cells"
            )));
        }
    }
    Ok(())
}

/// One full-dt transport sweep; mirrors `ParticleOperator::evolve`.
#[allow(clippy::too_many_arguments)]
fn evolve_transport(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    patches: &[crate::mesh::PatchKernel],
    config: &crate::system::Config,
    workspace: &mut ParticleStepWorkspace,
    dt: f64,
    step: i32,
    n_scale: i32,
    mass_scale: &[f64],
) -> Result<()> {
    workspace.counters.n_symmetry_hits = 0;
    workspace.counters.n_diffuse_wall_hits = 0;
    workspace.counters.n_vacuum_escapes = 0;
    workspace.counters.p_symmetry_impulse = 0.0;
    workspace.counters.n_migrated_out = 0;
    workspace.counters.n_migrated_in = 0;
    workspace.outbox.clear();

    let n0 = store.len();
    let stream_base = step_stream_seed(config.seed as i32, step, 1);
    let n_scale = n_scale.max(0) as usize;
    for ip in 0..n0 {
        if store.alive[ip] == 0 {
            continue;
        }
        let c = store.cell[ip];
        if c < 0 || (c as usize) >= mesh.n_cells {
            return Err(Error::state(format!(
                "evolve: particle {ip} sits in invalid cell {c}"
            )));
        }
        let ci = c as usize;
        if ip < n_scale {
            store.mass[ip] *= mass_scale[ci];
        }
        if !(store.mass[ip] > 0.0) || !store.mass[ip].is_finite() {
            store.alive[ip] = 0;
            if store.alive_count == 0 {
                return Err(Error::state("evolve: alive_count underflow"));
            }
            store.alive_count -= 1;
            continue;
        }
        fly(
            store, ip, dt, stream_base, mesh, patches, config, workspace,
        )?;
    }
    Ok(())
}

/// Begin one particle pass: initial source seed (if pending), mass reconcile,
/// ledger reset and full-dt transport. Sets outbox for the C++ MPI migration
/// phase between begin_step and end_step.
pub fn begin_step(
    sys: &mut ParticleSystem,
    view: &StepView<'_>,
    buffers: &mut StepBuffers<'_>,
    out: &mut BeginStatus,
) -> Result<()> {
    view.validate(&sys.mesh)?;
    validate_buffers(buffers, &sys.mesh)?;

    let ParticleSystem {
        mesh,
        patches,
        config,
        store,
        workspace,
        cell_mass,
        mass_scale,
        n_scale,
        initial_pending,
        moments_fresh,
        ..
    } = sys;

    *moments_fresh = false;

    if *initial_pending {
        let input = SampleWpdInputs {
            dt: view.dt,
            step: view.step,
            initial: true,
            beta_cell: &view.beta_cell[..mesh.n_cells],
            horizon_time: &view.horizon_time[..mesh.n_cells],
            nu: &view.nu[..mesh.n_cells],
            alpha: &view.alpha_src[..mesh.n_cells],
            horizon_time_rate: &view.horizon_time_rate[..mesh.n_cells],
            horizon_time_grad: &view.horizon_time_grad[..mesh.n_cells],
            total: &view.total[..mesh.n_cells],
            target: &view.target[..mesh.n_cells],
            gradient: &view.gradient[..mesh.n_cells],
            parcel_mass: &view.parcel_mass_cell[..mesh.n_cells],
            cell_mode: Some(&view.cell_mode[..mesh.n_cells]),
        };
        let mut stats = SampleStats::default();
        sample_wpd(store, mesh, cell_mass, config, &input, &mut stats)?;
        *initial_pending = false;
        compute_live_mass(store, mesh, cell_mass)?;
    }

    *n_scale = reconcile_particle_mass(
        store,
        mesh,
        &view.parcel_mass_target[..mesh.n_cells],
        cell_mass,
        mass_scale,
    )?;

    workspace.reset_ledger();
    workspace.counters.n_injected = 0;
    evolve_transport(
        store,
        mesh,
        patches,
        config,
        workspace,
        view.dt,
        view.step,
        *n_scale,
        mass_scale,
    )?;

    *out = BeginStatus {
        alive_count: store.alive_count as i64,
        n_scale: *n_scale as i64,
        moments_fresh: 0,
        outbox_count: workspace.outbox.len() as i64,
    };
    Ok(())
}

/// Finish one particle pass: inflow injection, survival, compaction, source
/// sampling, reweight and copying outputs into the C++-owned step buffers.
pub fn end_step(
    sys: &mut ParticleSystem,
    view: &StepView<'_>,
    buffers: &mut StepBuffers<'_>,
    out: &mut EndStatus,
) -> Result<()> {
    view.validate(&sys.mesh)?;
    validate_buffers(buffers, &sys.mesh)?;

    let ParticleSystem {
        mesh,
        patches,
        config,
        store,
        workspace,
        cell_mass,
        mass_scale,
        moments,
        n_scale,
        moments_fresh,
        ..
    } = sys;

    inject_inflow(
        store,
        mesh,
        patches,
        config,
        workspace,
        view.dt,
        view.step,
        &view.beta_cell[..mesh.n_cells],
        &view.parcel_mass_cell[..mesh.n_cells],
    )?;

    apply_survival(
        store,
        mesh,
        config,
        workspace,
        cell_mass,
        view.dt,
        view.step,
        &view.nu[..mesh.n_cells],
    )?;

    if store.needs_compact(0.2) {
        store.compact();
    }

    let input = SampleWpdInputs {
        dt: view.dt,
        step: view.step,
        initial: false,
        beta_cell: &view.beta_cell[..mesh.n_cells],
        horizon_time: &view.horizon_time[..mesh.n_cells],
        nu: &view.nu[..mesh.n_cells],
        alpha: &view.alpha_src[..mesh.n_cells],
        horizon_time_rate: &view.horizon_time_rate[..mesh.n_cells],
        horizon_time_grad: &view.horizon_time_grad[..mesh.n_cells],
        total: &view.total[..mesh.n_cells],
        target: &view.target[..mesh.n_cells],
        gradient: &view.gradient[..mesh.n_cells],
        parcel_mass: &view.parcel_mass_cell[..mesh.n_cells],
        cell_mode: Some(&view.cell_mode[..mesh.n_cells]),
    };
    let mut stats = SampleStats::default();
    sample_wpd(store, mesh, cell_mass, config, &input, &mut stats)?;

    reweight(
        store,
        mesh,
        config,
        view.step,
        &view.parcel_count_target[..mesh.n_cells],
        Some(&view.cell_mode[..mesh.n_cells]),
        moments,
        cell_mass,
        &mut buffers.sample_eff[..mesh.n_cells],
    )?;
    *moments_fresh = true;

    // Copy particle workspace results into C++-owned buffers at the end of
    // the pass. These copies are O(nFaces/nCells) once per step.
    let nf = mesh.n_faces;
    let nc = mesh.n_cells;
    buffers.crossed_mass[..nf].copy_from_slice(&workspace.crossed_mass[..nf]);
    buffers.crossed_energy[..nf].copy_from_slice(&workspace.crossed_energy[..nf]);
    buffers.crossed_momentum[..nf].copy_from_slice(&workspace.crossed_momentum[..nf]);
    buffers.cell_mass[..nc].copy_from_slice(&cell_mass[..nc]);
    buffers.mass_scale[..nc].copy_from_slice(&mass_scale[..nc]);
    buffers.moments[..nc].copy_from_slice(&moments[..nc]);

    *out = EndStatus {
        alive_count: store.alive_count as i64,
        n_scale: *n_scale as i64,
        moments_fresh: 1,
        n_relaxation_sink: workspace.counters.n_relaxation_sink,
        n_symmetry_hits: workspace.counters.n_symmetry_hits,
        n_diffuse_wall_hits: workspace.counters.n_diffuse_wall_hits,
        n_vacuum_escapes: workspace.counters.n_vacuum_escapes,
        n_migrated_out: workspace.counters.n_migrated_out,
        n_migrated_in: workspace.counters.n_migrated_in,
        n_injected: workspace.counters.n_injected,
        p_symmetry_impulse: workspace.counters.p_symmetry_impulse,
    };
    Ok(())
}
