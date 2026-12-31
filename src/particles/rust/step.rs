use crate::mesh::MeshKernel;
use crate::moments::compute_live_mass;
use crate::reweight::reweight;
use crate::rng::step_stream_seed;
use crate::source::{
    inject_inflow, cap_particle_mass, sample_source_parcels, SourceSampleInputs,
};
use crate::store::ParticleStore;
use crate::survival::apply_survival;
use crate::system::ParticleSystem;
use crate::transport::{transport_particle, ParticleStepWorkspace};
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
    pub parcel_mass_cap: &'a [f64],
    pub parcel_count_target: &'a [f64],
}

//- Trigger store compaction when dead slots exceed this fraction of capacity.
const COMPACT_DEAD_FRACTION: f64 = 0.2;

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
    pub n_q_cap_batches: i64,
    pub n_wgt_zeroed: i64,
    pub n_inflow_capped: i64,
}

impl StepView<'_> {
    fn validate(&self) -> Result<()> {
        if !(self.dt > 0.0) || !self.dt.is_finite() {
            return Err(Error::argument(format!("invalid step dt={}", self.dt)));
        }
        Ok(())
    }
}

/// One full-dt transport sweep over all live parcels.
#[allow(clippy::too_many_arguments)]
fn evolve_transport(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    patches: &[crate::mesh::PatchKernel],
    config: &crate::system::Config,
    workspace: &mut ParticleStepWorkspace,
    dt: f64,
    step: i32,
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
    let stream_base = step_stream_seed(config.seed, step, 1);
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
        store.mass[ip] *= mass_scale[ci];
        if !(store.mass[ip] > 0.0) || !store.mass[ip].is_finite() {
            store.alive[ip] = 0;
            if store.alive_count == 0 {
                return Err(Error::state("evolve: alive_count underflow"));
            }
            store.alive_count -= 1;
            continue;
        }
        transport_particle(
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
    out: &mut BeginStatus,
) -> Result<()> {
    view.validate()?;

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
    workspace.counters.n_q_cap_batches = 0;
    workspace.counters.n_wgt_zeroed = 0;
    workspace.counters.n_inflow_capped = 0;

    if *initial_pending {
        let input = SourceSampleInputs {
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
        sample_source_parcels(store, mesh, cell_mass, config, &input, workspace)?;
        *initial_pending = false;
        compute_live_mass(store, mesh, cell_mass)?;
    }

    *n_scale = cap_particle_mass(
        store,
        mesh,
        &view.parcel_mass_cap[..mesh.n_cells],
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
/// sampling and reweight.  The crossed ledger and cell moments stay owned by
/// the Rust system and are borrowed read-only by C++ through capi::FluxViews.
pub fn end_step(
    sys: &mut ParticleSystem,
    view: &StepView<'_>,
    out: &mut EndStatus,
) -> Result<()> {
    view.validate()?;

    let ParticleSystem {
        mesh,
        patches,
        config,
        store,
        workspace,
        cell_mass,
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

    if store.needs_compact(COMPACT_DEAD_FRACTION) {
        store.compact();
    }

    let input = SourceSampleInputs {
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
    sample_source_parcels(store, mesh, cell_mass, config, &input, workspace)?;

    reweight(
        store,
        mesh,
        config,
        view.step,
        &view.parcel_count_target[..mesh.n_cells],
        Some(&view.cell_mode[..mesh.n_cells]),
        moments,
        cell_mass,
        workspace,
    )?;
    *moments_fresh = true;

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
        n_q_cap_batches: workspace.counters.n_q_cap_batches,
        n_wgt_zeroed: workspace.counters.n_wgt_zeroed,
        n_inflow_capped: workspace.counters.n_inflow_capped,
    };
    Ok(())
}
