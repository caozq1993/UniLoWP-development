use crate::{Error, Result};
use crate::mesh::MeshKernel;
use crate::store::ParticleStore;
use crate::types::{Conserved, SymTensor, Vec3};

/// Compute per-cell particle moments U_P and optionally per-cell live mass.
pub fn compute_particle_moments(
    store: &ParticleStore,
    mesh: &MeshKernel,
    moments: &mut [Conserved],
    mut cell_mass: Option<&mut [f64]>,
) -> Result<()> {
    let nc = mesh.n_cells;
    if moments.len() != nc {
        return Err(Error::argument(format!(
            "moments output length {} != n_cells {nc}",
            moments.len()
        )));
    }
    if let Some(cmass) = cell_mass.as_deref_mut() {
        if cmass.len() != nc {
            return Err(Error::argument(format!(
                "cell_mass output length {} != n_cells {nc}",
                cmass.len()
            )));
        }
        cmass.fill(0.0);
    }
    moments.fill(Conserved::default());

    let n = store.len();
    for i in 0..n {
        if store.alive[i] == 0 {
            continue;
        }
        let c = store.cell[i];
        if c < 0 || (c as usize) >= nc {
            return Err(Error::state(format!(
                "moment: particle {i} sits in invalid cell {c}"
            )));
        }
        let ci = c as usize;
        let rho_contribution = store.mass[i] / mesh.cell_volume[ci];
        let v = Vec3::new(store.vx[i], store.vy[i], store.vz[i]);
        let va = v.active(mesh.dim);

        let m = &mut moments[ci];
        m.rho += rho_contribution;
        m.mx += rho_contribution * va.x;
        m.my += rho_contribution * va.y;
        m.mz += rho_contribution * va.z;
        m.rho_e += rho_contribution * (0.5 * v.magnitude_squared() + store.internal_energy[i]);

        if let Some(cmass) = cell_mass.as_deref_mut() {
            cmass[ci] += store.mass[i];
        }
    }
    Ok(())
}

/// Compute per-cell live particle mass only.
pub fn compute_live_mass(
    store: &ParticleStore,
    mesh: &MeshKernel,
    cell_mass: &mut [f64],
) -> Result<()> {
    let nc = mesh.n_cells;
    if cell_mass.len() != nc {
        return Err(Error::argument(format!(
            "live_mass output length {} != n_cells {nc}",
            cell_mass.len()
        )));
    }
    cell_mass.fill(0.0);
    for i in 0..store.len() {
        if store.alive[i] == 0 {
            continue;
        }
        let c = store.cell[i];
        if c < 0 || (c as usize) >= nc {
            return Err(Error::state(format!(
                "refreshLiveMass: particle {i} sits in invalid cell {c}"
            )));
        }
        cell_mass[c as usize] += store.mass[i];
    }
    Ok(())
}

/// Particle heat flux and optional pressure tensor against the start-of-step
/// macroscopic state. Mirrors `wpd::particleHeatFlux`.
pub fn compute_particle_heat_flux(
    store: &ParticleStore,
    mesh: &MeshKernel,
    total: &[Conserved],
    q: &mut [Vec3],
    mut pi: Option<&mut [SymTensor]>,
    u_scratch: &mut Vec<Vec3>,
) -> Result<()> {
    let nc = mesh.n_cells;
    if total.len() < nc {
        return Err(Error::argument(format!(
            "heatFlux: total has {} entries for {nc} cells",
            total.len()
        )));
    }
    if q.len() != nc {
        return Err(Error::argument(format!(
            "heatFlux: q output length {} != n_cells {nc}",
            q.len()
        )));
    }
    if let Some(pi_slice) = pi.as_deref_mut() {
        if pi_slice.len() != nc {
            return Err(Error::argument(format!(
                "heatFlux: pi output length {} != n_cells {nc}",
                pi_slice.len()
            )));
        }
        pi_slice.fill(SymTensor::default());
    }
    q.fill(Vec3::default());

    u_scratch.resize(nc, Vec3::default());
    let u = &mut u_scratch[..nc];
    for c in 0..nc {
        u[c] = if total[c].rho > 0.0 {
            Vec3::new(total[c].mx, total[c].my, total[c].mz)
                .active(mesh.dim)
                * (1.0 / total[c].rho)
        } else {
            Vec3::default()
        };
    }

    for i in 0..store.len() {
        if store.alive[i] == 0 {
            continue;
        }
        let c = store.cell[i];
        if c < 0 || (c as usize) >= nc {
            return Err(Error::state(format!(
                "heatFlux: particle {i} sits in invalid cell {c}"
            )));
        }
        let ci = c as usize;
        let v = Vec3::new(store.vx[i], store.vy[i], store.vz[i]);
        let cc = v - u[ci];
        let w0 = store.mass[i] / mesh.cell_volume[ci];
        let cca = cc.active(mesh.dim);
        q[ci] += cca * (w0 * (0.5 * cc.magnitude_squared()));

        if let Some(pi_slice) = pi.as_deref_mut() {
            let s = &mut pi_slice[ci];
            s.xx += w0 * cc.x * cc.x;
            s.yy += w0 * cc.y * cc.y;
            s.zz += w0 * cc.z * cc.z;
            s.xy += w0 * cc.x * cc.y;
            s.xz += w0 * cc.x * cc.z;
            s.yz += w0 * cc.y * cc.z;
        }
    }
    Ok(())
}
