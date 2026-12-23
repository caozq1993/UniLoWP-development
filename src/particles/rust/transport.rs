use crate::collision::collide_wall;
use crate::exchange::Migrant;
use crate::mesh::{FaceKind, MeshKernel, ParticleAction, PatchKernel};
use crate::rng::{cell_stream_seed, Rng};
use crate::store::ParticleStore;
use crate::system::Config;
use crate::types::Vec3;
use crate::{Error, Result};

pub const VSMALL: f64 = 1.0e-300;
pub const GREAT: f64 = 1.0e300;

#[derive(Debug, Clone, Default)]
pub struct ParticleCounters {
    pub n_symmetry_hits: i64,
    pub n_diffuse_wall_hits: i64,
    pub n_vacuum_escapes: i64,
    pub n_relaxation_sink: i64,
    pub p_symmetry_impulse: f64,
    pub n_migrated_out: i64,
    pub n_migrated_in: i64,
    pub n_injected: i64,
}

#[derive(Debug, Clone)]
pub struct ParticleStepWorkspace {
    pub crossed_mass: Vec<f64>,
    pub crossed_energy: Vec<f64>,
    pub crossed_momentum: Vec<Vec3>,
    pub outbox: Vec<Migrant>,
    pub counters: ParticleCounters,
}

impl ParticleStepWorkspace {
    pub fn new(n_faces: usize) -> Self {
        Self {
            crossed_mass: vec![0.0; n_faces],
            crossed_energy: vec![0.0; n_faces],
            crossed_momentum: vec![Vec3::default(); n_faces],
            outbox: Vec::new(),
            counters: ParticleCounters::default(),
        }
    }

    pub fn reset_ledger(&mut self) {
        self.crossed_mass.fill(0.0);
        self.crossed_energy.fill(0.0);
        self.crossed_momentum.fill(Vec3::default());
    }

    pub fn reset_step_counters(&mut self) {
        self.counters = ParticleCounters::default();
        self.outbox.clear();
    }
}

/// Free flight over `travel` with exact face-crossing bookkeeping.
/// Mirrors `ParticleOperator::fly` in `particleTransport.C`.
#[allow(clippy::too_many_arguments)]
pub fn fly(
    store: &mut ParticleStore,
    ip: usize,
    travel: f64,
    stream_base: u64,
    mesh: &MeshKernel,
    patches: &[PatchKernel],
    config: &Config,
    workspace: &mut ParticleStepWorkspace,
) -> Result<()> {
    if ip >= store.len() {
        return Err(Error::argument(format!(
            "fly: particle index {ip} out of range {}",
            store.len()
        )));
    }
    if store.alive[ip] == 0 {
        return Err(Error::state(format!("fly: particle {ip} is not alive")));
    }
    if !(travel >= 0.0) || !travel.is_finite() {
        return Err(Error::argument(format!("fly: invalid travel time {travel}")));
    }
    let cell0 = store.cell[ip];
    if cell0 < 0 || (cell0 as usize) >= mesh.n_cells {
        return Err(Error::state(format!(
            "fly: particle {ip} sits in invalid cell {cell0}"
        )));
    }

    let mut c = cell0 as usize;
    let mut xp = Vec3::new(store.x[ip], store.y[ip], store.z[ip]);
    let mut vp = Vec3::new(store.vx[ip], store.vy[ip], store.vz[ip]);
    let eip_initial = store.internal_energy[ip];
    let parcel_mass = store.mass[ip];
    let rng_key = store.rng_key[ip];

    let max_sub = 1000usize;
    let mut remaining_time = travel;
    let mut n_zeros = 0i32;
    let mut rng: Option<Rng> = None;

    for _ in 0..max_sub {
        if remaining_time <= VSMALL {
            break;
        }

        let mut best_t = GREAT;
        let mut best_f: i32 = -1;
        let mut best_n = Vec3::default();

        let faces = mesh.cell_faces_of(c)?;
        for &fk in faces {
            let f = fk as usize;
            let n = mesh.outward_normal(c, f);
            let vn = vp.dot(n);
            if vn <= 0.0 {
                continue;
            }
            let s = (xp - mesh.face_center[f]).dot(n);
            let mut t = -s / vn;
            if t < 0.0 {
                t = 0.0;
            }
            if t < best_t {
                best_t = t;
                best_f = fk;
                best_n = n;
            }
        }

        if best_f < 0 || best_t >= remaining_time {
            xp += vp.active(mesh.dim) * remaining_time;
            remaining_time = 0.0;
            break;
        }
        let f = best_f as usize;

        if best_t <= 0.0 {
            n_zeros += 1;
            if n_zeros > 64 {
                remaining_time = 0.0;
                break;
            }
        } else {
            n_zeros = 0;
        }

        xp += vp.active(mesh.dim) * best_t;
        remaining_time -= best_t;

        let nb = mesh.other_cell(c, f);
        let x_scale = xp.x.abs() + xp.y.abs() + xp.z.abs();
        let eps_dist = (1.0e-10 * mesh.cell_length[c])
            .max(64.0 * f64::EPSILON * x_scale);

        if mesh.face_kind[f] == FaceKind::Processor {
            let sgn = if mesh.face_owner[f] == c as i32 { 1.0 } else { -1.0 };
            workspace.crossed_mass[f] += sgn * parcel_mass;
            workspace.crossed_momentum[f] += vp.active(mesh.dim) * (sgn * parcel_mass);
            workspace.crossed_energy[f] += sgn * parcel_mass
                * (0.5 * vp.magnitude_squared() + eip_initial);

            if nb < 0 || (nb as usize) >= mesh.n_cells {
                return Err(Error::state(format!(
                    "fly: processor face {f} has invalid neighbor {nb}"
                )));
            }
            let destination_rank = mesh.cell_remote_rank[nb as usize];
            let migrant = Migrant {
                x: xp.x,
                y: xp.y,
                z: xp.z,
                vx: vp.x,
                vy: vp.y,
                vz: vp.z,
                internal_energy: eip_initial,
                mass: parcel_mass,
                remaining_time,
                rng_key,
                face_identifier: mesh.face_identity[f],
                destination_rank: destination_rank as i64,
            };
            workspace.outbox.push(migrant);
            store.alive[ip] = 0;
            if store.alive_count == 0 {
                return Err(Error::state("fly: alive_count underflow on migration"));
            }
            store.alive_count -= 1;
            workspace.counters.n_migrated_out += 1;
            return Ok(());
        }

        if nb >= 0 {
            let sgn = if mesh.face_owner[f] == c as i32 { 1.0 } else { -1.0 };
            workspace.crossed_mass[f] += sgn * parcel_mass;
            workspace.crossed_momentum[f] += vp.active(mesh.dim) * (sgn * parcel_mass);
            workspace.crossed_energy[f] += sgn * parcel_mass
                * (0.5 * vp.magnitude_squared() + eip_initial);
            c = nb as usize;
            xp += best_n * eps_dist;
            continue;
        }

        let patch_idx = mesh.face_patch[f];
        if patch_idx < 0 {
            return Err(Error::state(format!(
                "fly: boundary face {f} has no patch (cell {c})"
            )));
        }
        let pi = patch_idx as usize;
        if pi >= patches.len() {
            return Err(Error::state(format!(
                "fly: boundary face {f} references missing patch {patch_idx}"
            )));
        }
        let action = patches[pi].action;

        match action {
            ParticleAction::Specular => {
                let vn = vp.dot(best_n);
                vp = vp - best_n * (2.0 * vn);
                workspace.crossed_momentum[f] += best_n * (2.0 * parcel_mass * vn);
                workspace.counters.p_symmetry_impulse += 2.0 * parcel_mass * vn;
                workspace.counters.n_symmetry_hits += 1;
                xp -= best_n * eps_dist;
                continue;
            }

            ParticleAction::Diffuse => {
                let v_before = vp;
                let e_before = eip_initial;
                if rng.is_none() {
                    rng = Some(Rng::new(cell_stream_seed(stream_base, rng_key)));
                }
                collide_wall(
                    store,
                    ip,
                    rng.as_mut().expect("rng initialized"),
                    f,
                    mesh,
                    patches,
                    config,
                )?;
                workspace.counters.n_diffuse_wall_hits += 1;
                vp = Vec3::new(store.vx[ip], store.vy[ip], store.vz[ip]);
                let dp = (vp - v_before).active(mesh.dim) * parcel_mass;
                let de = parcel_mass
                    * ((0.5 * vp.magnitude_squared() + store.internal_energy[ip])
                        - (0.5 * v_before.magnitude_squared() + e_before));
                workspace.crossed_momentum[f] -= dp;
                workspace.crossed_energy[f] -= de;
                xp -= best_n * eps_dist;
                continue;
            }

            ParticleAction::Periodic => {
                let mut opp: i32 = -1;
                let mut best_dot = GREAT;
                for &fk in mesh.cell_faces_of(c)? {
                    if fk == best_f {
                        continue;
                    }
                    let nfk = mesh.outward_normal(c, fk as usize);
                    let dot = nfk.dot(best_n);
                    if dot < best_dot {
                        best_dot = dot;
                        opp = fk;
                    }
                }
                if opp < 0 {
                    return Err(Error::state(format!(
                        "periodic face {f} has no opposite face in cell {c}"
                    )));
                }
                let n_opp = mesh.outward_normal(c, opp as usize);
                xp = mesh.face_center[opp as usize] - n_opp * eps_dist;
                continue;
            }

            ParticleAction::Escape => {
                let sgn = if mesh.face_owner[f] == c as i32 { 1.0 } else { -1.0 };
                workspace.crossed_mass[f] += sgn * parcel_mass;
                workspace.crossed_momentum[f] += vp.active(mesh.dim) * (sgn * parcel_mass);
                workspace.crossed_energy[f] += sgn * parcel_mass
                    * (0.5 * vp.magnitude_squared() + eip_initial);
                store.alive[ip] = 0;
                if store.alive_count == 0 {
                    return Err(Error::state("fly: alive_count underflow on escape"));
                }
                store.alive_count -= 1;
                workspace.counters.n_vacuum_escapes += 1;
                return Ok(());
            }
        }
    }

    if remaining_time > VSMALL {
        remaining_time = 0.0;
    }
    let _ = remaining_time;

    store.x[ip] = xp.x;
    store.y[ip] = xp.y;
    store.z[ip] = xp.z;
    store.vx[ip] = vp.x;
    store.vy[ip] = vp.y;
    store.vz[ip] = vp.z;
    store.cell[ip] = c as i32;

    let tol = (1.0e-8 * mesh.cell_length[c]).max(
        4.0 * f64::EPSILON * (xp.x.abs() + xp.y.abs() + xp.z.abs()),
    );
    if !mesh.inside_cell(c, xp, tol)? {
        return Err(Error::state(format!(
            "particle {ip} outside its cell {c} after transport: \
             x=({:.17e},{:.17e},{:.17e}) v=({:.6e},{:.6e},{:.6e}) tol={:.3e}",
            xp.x, xp.y, xp.z, vp.x, vp.y, vp.z, tol
        )));
    }

    Ok(())
}
