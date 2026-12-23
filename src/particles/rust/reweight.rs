use crate::mesh::MeshKernel;
use crate::rng::{cell_stream_seed, split_parcel_key, step_stream_seed, Rng};
use crate::store::ParticleStore;
use crate::system::Config;
use crate::types::{Conserved, Vec3};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, Default)]
pub struct ReweightStats {
    pub n_split: i64,
    pub n_merge: i64,
    pub n_cells: i64,
    pub checked_mass: f64,
}

/// Port of `ParticleOperator::reweight`: split/merge parcels to match the
/// per-cell live-count target while conserving per-cell mass, momentum and
/// total energy.
#[allow(clippy::too_many_arguments)]
pub fn reweight(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    config: &Config,
    step: i32,
    count_target: &[f64],
    cell_mode: Option<&[u8]>,
    moments: &mut [Conserved],
    cell_mass: &mut [f64],
    sample_eff: &mut [f64],
) -> Result<ReweightStats> {
    let nc = mesh.n_cells;
    if count_target.len() < nc {
        return Err(Error::argument(format!(
            "reweight: countTarget has {} entries for {nc} cells",
            count_target.len()
        )));
    }
    if moments.len() < nc || cell_mass.len() < nc || sample_eff.len() < nc {
        return Err(Error::argument(
            "reweight: moments/cellMass/sampleEff output too short",
        ));
    }
    moments[..nc].fill(Conserved::default());
    cell_mass[..nc].fill(0.0);
    sample_eff[..nc].fill(0.0);

    let n0 = store.len();
    let mut head = vec![-1i32; nc];
    let mut next = vec![-1i32; n0];
    let mut sum_m = vec![0.0f64; nc];
    let mut sum_m2 = vec![0.0f64; nc];

    for ip in 0..n0 {
        if store.alive[ip] == 0 {
            continue;
        }
        let c = store.cell[ip];
        if c < 0 || (c as usize) >= nc {
            return Err(Error::state(format!(
                "reweight: particle {ip} sits in invalid cell {c}"
            )));
        }
        let ci = c as usize;
        let mass = store.mass[ip];
        let rho_contribution = mass / mesh.cell_volume[ci];
        let v = Vec3::new(store.vx[ip], store.vy[ip], store.vz[ip]);
        let va = v.active(mesh.dim);
        moments[ci].rho += rho_contribution;
        moments[ci].mx += rho_contribution * va.x;
        moments[ci].my += rho_contribution * va.y;
        moments[ci].mz += rho_contribution * va.z;
        moments[ci].rho_e +=
            rho_contribution * (0.5 * v.magnitude_squared() + store.internal_energy[ip]);
        cell_mass[ci] += mass;
        sum_m[ci] += mass;
        sum_m2[ci] += mass * mass;

        next[ip] = head[ci];
        head[ci] = ip as i32;
    }

    let mut stats = ReweightStats::default();
    for c in 0..nc {
        if !mesh.is_owned(c) {
            continue;
        }
        if let Some(mode) = cell_mode {
            if c < mode.len() && mode[c] == 1 {
                continue;
            }
        }
        let t = count_target[c];
        if !(t > 0.0) || !t.is_finite() {
            continue;
        }
        let mut n: i64 = 0;
        let mut m_total = 0.0;
        let mut ip = head[c];
        while ip >= 0 {
            let idx = ip as usize;
            if store.alive[idx] != 0 {
                n += 1;
                m_total += store.mass[idx];
            }
            ip = next[idx];
        }
        if n == 0 || !(m_total > 0.0) {
            continue;
        }
        let n_want = (t + 0.5).floor() as i64;
        if n_want <= 0 {
            continue;
        }

        if (n as f64) < 0.5 * t {
            for _pass in 0..4 {
                let mut nc2: i64 = 0;
                let mut m2 = 0.0;
                let mut ip = head[c];
                while ip >= 0 {
                    let idx = ip as usize;
                    if store.alive[idx] != 0 {
                        nc2 += 1;
                        m2 += store.mass[idx];
                    }
                    ip = next[idx];
                }
                if nc2 >= n_want {
                    break;
                }
                let need = n_want - nc2;
                let mut done: i64 = 0;
                let mut ip = head[c];
                while ip >= 0 && done < need {
                    let idx = ip as usize;
                    let k = (need - done).min(
                        (((need as f64) * store.mass[idx] / m2) + 0.5)
                            .floor()
                            .max(1.0) as i64,
                    );
                    let m_new = store.mass[idx] / (k + 1) as f64;
                    if !(m_new > 0.0) || !m_new.is_finite() {
                        break;
                    }
                    let vel_p = Vec3::new(store.vx[idx], store.vy[idx], store.vz[idx]);
                    let ei_p = store.internal_energy[idx];
                    let key_p = store.rng_key[idx];
                    let m_old = store.mass[idx];
                    store.mass[idx] = m_new;
                    for q in 0..k {
                        let key_c = split_parcel_key(key_p, q as i32);
                        let mut rng = Rng::new(cell_stream_seed(
                            step_stream_seed(config.seed as i32, step, 6),
                            key_c,
                        ));
                        let pos_c = mesh.sample_cell_point(c, &mut rng)?;
                        store.add_particle(
                            mesh.n_cells as i32,
                            c as i32,
                            pos_c,
                            vel_p,
                            ei_p,
                            m_new,
                            key_c,
                        )?;
                        let nid = (store.len() - 1) as i32;
                        next.push(head[c]);
                        head[c] = nid;
                    }
                    let parts = (k + 1) as f64;
                    sum_m[c] += parts * m_new - m_old;
                    sum_m2[c] += parts * m_new * m_new - m_old * m_old;
                    done += k;
                    stats.n_split += k;
                    ip = next[idx];
                }
                if done == 0 {
                    break;
                }
            }
        } else if (n as f64) > 2.0 * t {
            let need = n - n_want;
            let mut done: i64 = 0;
            let mut ip = head[c];
            while ip >= 0 && done < need {
                let mut iq = next[ip as usize];
                while iq >= 0 && store.alive[iq as usize] == 0 {
                    iq = next[iq as usize];
                }
                if iq < 0 {
                    break;
                }
                let i0 = ip as usize;
                let i1 = iq as usize;
                let m0 = store.mass[i0];
                let m1 = store.mass[i1];
                let mt = m0 + m1;
                if !(mt > 0.0) || !mt.is_finite() {
                    store.alive[i0] = 0;
                    store.alive[i1] = 0;
                    store.alive_count = store.alive_count.saturating_sub(2);
                    done += 1;
                    ip = next[i1];
                    continue;
                }
                let w0 = m0 / mt;
                let w1 = m1 / mt;
                let u0 = Vec3::new(store.vx[i0], store.vy[i0], store.vz[i0]);
                let u1 = Vec3::new(store.vx[i1], store.vy[i1], store.vz[i1]);
                let ut = u0 * w0 + u1 * w1;
                let e0 = store.internal_energy[i0];
                let e1 = store.internal_energy[i1];
                let du2 = (u0 - u1).magnitude_squared();

                store.x[i0] = w0 * store.x[i0] + w1 * store.x[i1];
                store.y[i0] = w0 * store.y[i0] + w1 * store.y[i1];
                store.z[i0] = w0 * store.z[i0] + w1 * store.z[i1];
                store.vx[i0] = ut.x;
                store.vy[i0] = ut.y;
                store.vz[i0] = ut.z;
                store.internal_energy[i0] = w0 * e0 + w1 * e1 + 0.5 * w0 * w1 * du2;
                store.mass[i0] = mt;
                sum_m[c] += mt - m0 - m1;
                sum_m2[c] += mt * mt - m0 * m0 - m1 * m1;

                if !(mt > 0.0)
                    || !mt.is_finite()
                    || !store.internal_energy[i0].is_finite()
                    || store.internal_energy[i0] < 0.0
                {
                    return Err(Error::numeric(format!(
                        "reweight: invalid merged parcel in cell {c} (m={mt:.6e} e={:.6e})",
                        store.internal_energy[i0]
                    )));
                }
                store.alive[i1] = 0;
                if store.alive_count == 0 {
                    return Err(Error::state(
                        "reweight: alive_count underflow on merge",
                    ));
                }
                store.alive_count -= 1;
                done += 1;
                stats.n_merge += 1;
                ip = next[i1];
            }
        }
        stats.n_cells += 1;
        stats.checked_mass += m_total;
    }

    //- Effective sample count N_eff = (sum m)^2 / sum m^2 of the final
    //- post-split/merge population, computed in the same pass as the moments
    //- so no second full particle sweep is needed.
    for c in 0..nc {
        let sm = sum_m[c];
        let sm2 = sum_m2[c];
        if sm2 > 0.0 && sm2.is_finite() && sm > 0.0 && sm.is_finite() {
            sample_eff[c] = (sm * sm) / sm2;
        } else {
            sample_eff[c] = 0.0;
        }
    }
    Ok(stats)
}
