use crate::mesh::MeshKernel;
use crate::rng::{cell_stream_seed, step_stream_seed, Rng};
use crate::store::ParticleStore;
use crate::system::Config;
use crate::transport::ParticleStepWorkspace;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, Default)]
pub struct SurvivalStats {
    pub candidates: i64,
    pub survived: i64,
    pub relaxation_sink: i64,
    pub mass_survived: f64,
    pub mass_absorbed: f64,
}

/// Port of `ParticleOperator::applySurvival` (Eq.74 relaxation sink).
pub fn apply_survival(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    config: &Config,
    workspace: &mut ParticleStepWorkspace,
    cell_mass: &mut [f64],
    dt: f64,
    step: i32,
    nu: &[f64],
) -> Result<SurvivalStats> {
    let nc = mesh.n_cells;
    if nu.len() < nc {
        return Err(Error::argument(format!(
            "applySurvival: nu has {} entries for {nc} cells",
            nu.len()
        )));
    }
    if cell_mass.len() < nc {
        return Err(Error::argument(format!(
            "applySurvival: cell_mass has {} entries for {nc} cells",
            cell_mass.len()
        )));
    }
    if !(dt > 0.0) || !dt.is_finite() {
        return Err(Error::argument(format!(
            "applySurvival: invalid dt={dt}"
        )));
    }

    workspace.counters.n_relaxation_sink = 0;
    cell_mass[..nc].fill(0.0);
    let mut survive = vec![1.0f64; nc];
    for (c, value) in survive.iter_mut().enumerate() {
        if mesh.is_owned(c) {
            if !nu[c].is_finite() || nu[c] < 0.0 {
                return Err(Error::numeric(format!(
                    "applySurvival: invalid collision rate {:.6e} in cell {c}",
                    nu[c]
                )));
            }
            *value = (-dt * nu[c]).exp();
        }
    }
    let stream_base = step_stream_seed(config.seed as i32, step, 2);
    let n = store.len();
    let mut stats = SurvivalStats::default();
    for ip in 0..n {
        if store.alive[ip] == 0 {
            continue;
        }
        let c = store.cell[ip];
        if c < 0 || (c as usize) >= nc || !mesh.is_owned(c as usize) {
            return Err(Error::state(format!(
                "applySurvival: particle {ip} terminal cell {c} is invalid or unowned"
            )));
        }
        let ci = c as usize;
        let rate = nu[ci];
        if !(rate >= 0.0) || !rate.is_finite() {
            return Err(Error::numeric(format!(
                "applySurvival: invalid collision rate {rate:.6e} in cell {c}"
            )));
        }
        let r = survive[ci];
        stats.candidates += 1;
        if r >= 1.0 {
            stats.survived += 1;
            stats.mass_survived += store.mass[ip];
            cell_mass[ci] += store.mass[ip];
            continue;
        }
        let mut rng = Rng::new(cell_stream_seed(stream_base, store.rng_key[ip]));
        if rng.uniform01() < r {
            stats.survived += 1;
            stats.mass_survived += store.mass[ip];
            cell_mass[ci] += store.mass[ip];
        } else {
            store.alive[ip] = 0;
            if store.alive_count == 0 {
                return Err(Error::state(
                    "applySurvival: alive_count underflow",
                ));
            }
            store.alive_count -= 1;
            workspace.counters.n_relaxation_sink += 1;
            stats.relaxation_sink += 1;
            stats.mass_absorbed += store.mass[ip];
        }
    }
    Ok(stats)
}
