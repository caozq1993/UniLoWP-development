use crate::geometry::face_frame;
use crate::math::{erfc, normal_cdf, phi};
use crate::mesh::{InfluxLaw, MeshKernel, PatchKernel};
use crate::moments::compute_live_mass;
use crate::rng::{cell_identity, cell_stream_seed, parcel_key, step_stream_seed, Rng};
use crate::store::ParticleStore;
use crate::system::Config;
use crate::transport::{ParticleStepWorkspace, VSMALL};
use crate::types::{CellGradient, Conserved, RelaxTarget, Vec3};
use crate::{Error, Result};

const SAMPLING_MASS_FLOOR: f64 = 0.0;
const Q_REALIZE_MAX: f64 = 0.2;
const M_PI: f64 = std::f64::consts::PI;

#[derive(Debug, Clone, Copy, Default)]
pub struct SourceMoments {
    pub m: f64,
    pub m_u: Vec3,
    pub m_e: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SampleStats {
    pub n_new: i64,
    pub n_request_cells: i64,
    pub n_source_cells: i64,
    pub n_rho_clamp: i64,
    pub n_t_clamp: i64,
    pub n_single: i64,
    pub n_weight_drop: i64,
    pub n_alpha_zero: i64,
    pub n_alpha_starved: i64,
    pub n_mass_cap: i64,
    pub mass_capped: f64,
}

#[inline]
fn internal_energy_density(rho: f64, mom: Vec3, rho_e: f64) -> f64 {
    if !(rho > 0.0)
        || !rho.is_finite()
        || !rho_e.is_finite()
        || !mom.x.is_finite()
        || !mom.y.is_finite()
        || !mom.z.is_finite()
    {
        return -1.0;
    }
    //- Form 2*rho*rhoE - |rhoU|^2 before division to reduce the
    //- near-vacuum cancellation between rhoE and |rhoU|^2/(2*rho).
    let m2 = mom.x * mom.x + mom.y * mom.y + mom.z * mom.z;
    let num = 2.0 * rho * rho_e - m2;
    if !num.is_finite() {
        return -1.0;
    }
    let e = num / (2.0 * rho);
    if e.is_finite() {
        e
    } else {
        -1.0
    }
}

#[inline]
pub fn temperature_resolvable(w: Conserved) -> bool {
    if !(w.rho > 0.0) || !w.rho.is_finite() {
        return false;
    }
    let e_int = internal_energy_density(w.rho, w.momentum(), w.rho_e);
    e_int > 0.0 && e_int.is_finite()
}

#[inline]
fn relax_p(target: &RelaxTarget, config: &Config) -> f64 {
    target.rho * config.gas_r * target.temperature
}

#[inline]
fn relax_limited_q(target: &RelaxTarget, config: &Config) -> Vec3 {
    let p = relax_p(target, config);
    let sigma = (config.gas_r * target.temperature).max(VSMALL).sqrt();
    let scale = 5.0 * p * sigma;
    let q = target.heat_flux();
    let qm = q.magnitude();
    if !(scale > 0.0) || !(qm > 0.0) {
        return Vec3::default();
    }
    let beta = (1.0 - config.gas_prandtl) * qm / scale;
    if !(beta > Q_REALIZE_MAX) {
        q
    } else {
        q * (Q_REALIZE_MAX / beta)
    }
}

#[inline]
fn relax_g_heat_flux(target: &RelaxTarget, config: &Config) -> Vec3 {
    relax_limited_q(target, config) * (1.0 - config.gas_prandtl)
}

/// Analytic moments of the positive part alpha^+ = max(0, alpha), Eq.(66).
pub fn source_moments(alpha_c: f64, u: Vec3, g: Vec3, rt: f64) -> SourceMoments {
    let thermal_speed = rt.sqrt() * g.magnitude();
    if !(thermal_speed > VSMALL) {
        return SourceMoments {
            m: alpha_c,
            m_u: u * alpha_c,
            m_e: 0.5 * alpha_c * (u.magnitude_squared() + 3.0 * rt),
        };
    }
    let mu = u.dot(g);
    let z = (alpha_c - mu) / thermal_speed;
    let cdf = 0.5 * erfc(-z / 2.0_f64.sqrt());
    let pdf = (-0.5 * z * z).exp() / (2.0 * M_PI).sqrt();
    let m = thermal_speed * (z * cdf + pdf);
    let m_u = u * m - g * (rt * cdf);
    let m_e = 0.5
        * (m * u.magnitude_squared() - 2.0 * mu * rt * cdf
            + rt * thermal_speed * (z * cdf + 2.0 * pdf)
            + 2.0 * rt * m);
    SourceMoments { m, m_u, m_e }
}

pub struct SampleWpdInputs<'a> {
    pub dt: f64,
    pub step: i32,
    pub initial: bool,
    pub beta_cell: &'a [f64],
    pub horizon_time: &'a [f64],
    pub nu: &'a [f64],
    pub alpha: &'a [f64],
    pub horizon_time_rate: &'a [f64],
    pub horizon_time_grad: &'a [Vec3],
    pub total: &'a [Conserved],
    pub target: &'a [RelaxTarget],
    pub gradient: &'a [CellGradient],
    pub parcel_mass: &'a [f64],
    pub cell_mode: Option<&'a [u8]>,
}

/// Port of `ParticleOperator::sampleWPD`. The particle-store additions,
/// moment matching, antithetic/Shakhov source sampling and RNG draw order
/// follow the C++ implementation.
pub fn sample_wpd(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    cell_mass: &mut [f64],
    config: &Config,
    input: &SampleWpdInputs<'_>,
    stats: &mut SampleStats,
) -> Result<()> {
    let nc = mesh.n_cells;
    if !(input.dt > 0.0 && input.dt.is_finite()) {
        return Err(Error::argument(format!(
            "sampleWPD: invalid dt={}",
            input.dt
        )));
    }
    for (name, len) in [
        ("betaCell", input.beta_cell.len()),
        ("horizonTime", input.horizon_time.len()),
        ("nu", input.nu.len()),
        ("alpha", input.alpha.len()),
        ("horizonTimeRate", input.horizon_time_rate.len()),
        ("horizonTimeGrad", input.horizon_time_grad.len()),
        ("total", input.total.len()),
        ("target", input.target.len()),
        ("gradient", input.gradient.len()),
        ("parcelMass", input.parcel_mass.len()),
        ("cellMass", cell_mass.len()),
    ] {
        if len < nc {
            return Err(Error::argument(format!(
                "sampleWPD: {name} has {len} entries for {nc} cells"
            )));
        }
    }

    let r_gas = config.gas_r;
    let dof = config.gas_dof();
    let n_rot = (dof - 3.0).max(0.0);
    let reference_temperature = config.reference_temperature.max(1.0);

    if input.initial {
        compute_live_mass(store, mesh, cell_mass)?;
    }

    let zero_gradient = CellGradient::default();

    for c in 0..nc {
        if !mesh.is_owned(c) {
            continue;
        }
        if let Some(mode) = input.cell_mode {
            if c < mode.len() && mode[c] == 1 {
                continue;
            }
        }
        let w = input.total[c];
        if !(w.rho > 0.0) {
            continue;
        }
        let v_cell = mesh.cell_volume[c];
        let beta_c = input.beta_cell[c];
        let nu_c = input.nu[c];
        if !(beta_c >= 0.0 && beta_c <= 1.0 && beta_c.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid beta[{c}]={beta_c:.6e}"
            )));
        }
        if !(nu_c >= 0.0 && nu_c.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid nu[{c}]={nu_c:.6e}"
            )));
        }

        let share = beta_c;
        let empty = !temperature_resolvable(w);
        let alpha_c = if input.initial || empty { 1.0 } else { input.alpha[c] };
        if !(alpha_c >= 0.0 && alpha_c.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid alpha[{c}]={alpha_c:.6e}"
            )));
        }
        let momentum = w.momentum();
        let e_int = internal_energy_density(w.rho, momentum, w.rho_e);
        let relax_target = input.target[c];
        let have_t = !empty && relax_target.valid();
        let resolvable = temperature_resolvable(w);
        let u_cell = if have_t {
            relax_target.velocity()
        } else if !empty && resolvable {
            momentum * (1.0 / w.rho)
        } else {
            Vec3::default()
        };
        let t_cell = if have_t {
            relax_target.temperature
        } else if empty {
            let fallback = if e_int > 0.0 && e_int.is_finite() {
                2.0 * e_int / (dof * w.rho * r_gas)
            } else {
                reference_temperature
            };
            if !(fallback > 0.0) || !fallback.is_finite() {
                reference_temperature
            } else {
                fallback
            }
        } else {
            reference_temperature
        };
        if !(t_cell > 0.0) || !t_cell.is_finite() {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid Maxwellian temperature T={t_cell:.6e} at cell {c}"
            )));
        }
        let q_cell = if have_t {
            relax_g_heat_flux(&relax_target, config)
        } else {
            Vec3::default()
        };
        let gcell = if empty {
            zero_gradient
        } else {
            input.gradient[c]
        };
        let rt_src = r_gas * t_cell;
        let mut s = if !input.initial && !empty && resolvable {
            source_moments(alpha_c, u_cell, input.horizon_time_grad[c], rt_src)
        } else {
            SourceMoments {
                m: alpha_c,
                m_u: u_cell * alpha_c,
                m_e: 0.5 * alpha_c * (u_cell.magnitude_squared() + 3.0 * rt_src),
            }
        };
        if !(s.m > VSMALL) || !s.m.is_finite() {
            s = SourceMoments {
                m: 1.0,
                m_u: u_cell,
                m_e: 0.5 * (u_cell.magnitude_squared() + 3.0 * rt_src),
            };
        }

        let p_live = if input.initial { 0.0 } else { cell_mass[c] };
        let d_m_step = (share * w.rho * v_cell - p_live).max(0.0);
        if !(d_m_step >= 0.0) || !d_m_step.is_finite() {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid source mass dM={d_m_step:.6e} at cell {c}"
            )));
        }
        let d_m_total = d_m_step;
        if !(d_m_total > SAMPLING_MASS_FLOOR) {
            continue;
        }
        stats.n_request_cells += 1;
        let mut d_m = d_m_total;
        if !empty && (!(e_int > 0.0) || !e_int.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: positive source mass but invalid internal energy at cell {c}"
            )));
        }
        let m_r = input.parcel_mass[c];
        if !(m_r > VSMALL && m_r.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid parcel mass m_p={m_r:.6e} at cell {c}"
            )));
        }
        let max_ns = (1000.0_f64).max(100.0 * w.rho * v_cell / m_r) as i32;

        let d_m_limit = (w.rho * v_cell).max(0.0);
        if d_m > d_m_limit {
            stats.mass_capped += d_m - d_m_limit;
            stats.n_mass_cap += 1;
            d_m = d_m_limit;
        }

        let gcid = cell_identity(
            [mesh.cell_center[c].x, mesh.cell_center[c].y, mesh.cell_center[c].z],
            config.identity_quantum,
        );
        let stream_domain = if input.initial { 3u64 } else { 0u64 };
        let seed = step_stream_seed(config.seed as i32, input.step, stream_domain);
        let mut rng = Rng::new(cell_stream_seed(seed, gcid));

        let y_expect = d_m / m_r;
        let n_draw = (y_expect + rng.uniform01()).floor();
        if !(n_draw >= 0.0) || n_draw > max_ns as f64 {
            return Err(Error::argument(format!(
                "sampleWPD: requested {n_draw} parcels at cell {c} exceeds safety guard {max_ns} \
                 (dM={d_m:.6e} m_p={m_r:.6e})"
            )));
        }
        let n_draw_n = n_draw as i32;
        if n_draw_n == 0 {
            continue;
        }
        stats.n_source_cells += 1;

        let mut v_new = vec![Vec3::default(); n_draw_n as usize];
        let mut pos_new = vec![Vec3::default(); n_draw_n as usize];
        let mut mass_new = vec![0.0; n_draw_n as usize];
        let mut ei_new = vec![0.0; n_draw_n as usize];

        let one_minus_pr = if have_t { 1.0 - config.gas_prandtl } else { 0.0 };
        let q_phys = if have_t {
            relax_limited_q(&relax_target, config)
        } else {
            Vec3::default()
        };
        let pt = if have_t {
            relax_p(&relax_target, config)
        } else {
            0.0
        };
        let rt = r_gas * t_cell;
        let use_psi = n_draw_n > 1
            && one_minus_pr != 0.0
            && pt > VSMALL
            && q_phys.magnitude_squared() > 0.0;
        let t_h = input.horizon_time[c];

        let mut n_kept = 0usize;
        let mut w_sum = 0.0;
        let mut n_positive = 0i32;
        let mut n_alpha_pos = 0i32;
        let mut z_pair = Vec3::default();
        for i in 0..n_draw_n {
            let z = if i % 2 == 0 {
                // Match ParticleOperator::sampleWPD's explicit z, y, x draw
                // order (frozen from GCC right-to-left Vec3 evaluation).
                let gz = rng.gauss_normal();
                let gy = rng.gauss_normal();
                let gx = rng.gauss_normal();
                let z = Vec3::new(gx, gy, gz);
                z_pair = z;
                z
            } else {
                -z_pair
            };
            let xi = u_cell
                + Vec3::new(
                    rt.sqrt() * z.x,
                    rt.sqrt() * z.y,
                    rt.sqrt() * z.z,
                );
            let pos = mesh.sample_cell_point(c, &mut rng)?;
            let dx_h = xi * (-t_h);

            let mut rho_loc = w.rho + gcell.rho.dot(dx_h);
            if !(rho_loc > 0.0) || !rho_loc.is_finite() {
                rho_loc = w.rho;
                stats.n_rho_clamp += 1;
            }
            let mut t_loc = t_cell + gcell.t.dot(dx_h);
            if !(t_loc > 0.0) || !t_loc.is_finite() {
                t_loc = t_cell;
                stats.n_t_clamp += 1;
            }
            let u_loc = u_cell
                + Vec3::new(
                    gcell.u0.dot(dx_h),
                    gcell.u1.dot(dx_h),
                    gcell.u2.dot(dx_h),
                );

            let ln_ratio = (rho_loc / w.rho).ln()
                + 1.5 * (t_cell / t_loc).ln()
                + 0.5
                    * ((xi - u_cell).magnitude_squared() / rt
                        - (xi - u_loc).magnitude_squared() / (r_gas * t_loc));
            let ratio = ln_ratio.min(700.0).exp();

            let mut wgt = 1.0;
            if ratio < 1.0 {
                if rng.uniform01() >= ratio {
                    continue;
                }
            } else {
                wgt = ratio;
            }

            v_new[n_kept] = xi;
            pos_new[n_kept] = pos;
            ei_new[n_kept] = 0.5 * n_rot * r_gas * t_loc;
            if use_psi {
                let rt_loc = r_gas * t_loc;
                let pt_loc = rho_loc * rt_loc;
                if pt_loc > VSMALL {
                    let cc = xi - u_loc;
                    let cq = cc.dot(q_phys);
                    let s_val = cc.magnitude_squared() / rt_loc;
                    wgt *= 1.0
                        + one_minus_pr * cq * (s_val - 5.0)
                            / (5.0 * pt_loc * rt_loc);
                }
            }
            if !(wgt > 0.0) || !wgt.is_finite() {
                wgt = 0.0;
                stats.n_weight_drop += 1;
            }
            let mut alpha_node = 1.0;
            if !input.initial && !empty {
                alpha_node = 1.0
                    - input.horizon_time_rate[c]
                    - input.horizon_time_grad[c].dot(xi);
                if !(alpha_node > 0.0) || !alpha_node.is_finite() {
                    alpha_node = 0.0;
                    stats.n_alpha_zero += 1;
                }
            }
            if wgt > 0.0 && alpha_node > 0.0 {
                n_positive += 1;
                n_alpha_pos += 1;
            }
            let mass_val = w.rho * wgt * alpha_node;
            mass_new[n_kept] = mass_val;
            w_sum += mass_val;
            n_kept += 1;
        }

        v_new.truncate(n_kept);
        pos_new.truncate(n_kept);
        mass_new.truncate(n_kept);
        ei_new.truncate(n_kept);
        let ns = n_kept;
        if ns == 0 {
            continue;
        }
        if !(w_sum > VSMALL) && n_alpha_pos == 0 {
            stats.n_alpha_starved += 1;
            continue;
        }
        if !(w_sum > VSMALL) || !w_sum.is_finite() {
            stats.n_weight_drop += 1;
            continue;
        }
        let m_scale = d_m / w_sum;
        for value in mass_new.iter_mut() {
            *value *= m_scale;
        }

        let e_rot_target = 0.5 * n_rot * r_gas * t_cell * d_m;
        if n_rot > 0.0 {
            let mut e_rot_actual = 0.0;
            for i in 0..ns {
                e_rot_actual += mass_new[i] * ei_new[i];
            }
            if e_rot_actual > VSMALL {
                let s_rot = e_rot_target / e_rot_actual;
                for value in ei_new.iter_mut() {
                    *value *= s_rot;
                }
            }
        }

        let u_src = s.m_u * (1.0 / s.m);
        let e_trans = s.m_e / s.m;
        let mom_target = u_src.active(mesh.dim) * d_m;
        let q_trans_target = 2.0 * d_m * (e_trans - 0.5 * u_src.magnitude_squared());
        let e_target = d_m * e_trans + e_rot_target;
        let energy_target_ok = q_trans_target > VSMALL && q_trans_target.is_finite();

        if ns > 1 && energy_target_ok {
            let mut m_b = 0.0;
            let mut mv_b = Vec3::default();
            let mut m2_b = 0.0;
            for i in 0..ns {
                m_b += mass_new[i];
                mv_b += v_new[i] * mass_new[i];
                m2_b += mass_new[i] * v_new[i].magnitude_squared();
            }
            let u_b = if m_b > VSMALL {
                mv_b * (1.0 / m_b)
            } else {
                Vec3::default()
            };
            let c_b = m2_b - m_b * u_b.magnitude_squared();
            if c_b > VSMALL && q_trans_target > VSMALL {
                let s_t = (q_trans_target / c_b).sqrt();
                for i in 0..ns {
                    v_new[i] = u_src + (v_new[i] - u_b) * s_t;
                }
            } else {
                let shift = u_src - u_b;
                for v in v_new.iter_mut() {
                    *v += shift;
                }
            }
        }

        let mut batch_mom = Vec3::default();
        let mut batch_energy = 0.0;
        let mut mass_actual = 0.0;
        let _ = (n_positive, &q_cell, &mom_target, e_target);
        for i in 0..ns {
            batch_mom += v_new[i].active(mesh.dim) * mass_new[i];
            batch_energy += mass_new[i]
                * (0.5 * v_new[i].magnitude_squared() + ei_new[i]);
            mass_actual += mass_new[i];
        }
        let _ = (batch_mom, batch_energy, mass_actual);

        let key_step = if input.initial { -1 } else { input.step };
        for i in 0..ns {
            if !(mass_new[i] > 0.0) || !mass_new[i].is_finite() {
                continue;
            }
            store.add_particle(
                mesh.n_cells as i32,
                c as i32,
                pos_new[i],
                v_new[i],
                ei_new[i],
                mass_new[i],
                parcel_key(gcid, key_step, i as i32),
            )?;
            stats.n_new += 1;
        }
        if ns == 1 {
            stats.n_single += 1;
        }
    }

    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
struct InflowState {
    rho: f64,
    temperature: f64,
    normal_velocity: f64,
}

fn compute_inflow_state(patch: &PatchKernel, normal: Vec3) -> InflowState {
    let normal_velocity = match patch.influx_law {
        InfluxLaw::OneWayDrifting => patch.u.dot(normal),
        _ => 0.0,
    };
    InflowState {
        rho: patch.rho,
        temperature: patch.temperature,
        normal_velocity,
    }
}

fn influx_mass_law(
    law: InfluxLaw,
    rho: f64,
    normal_velocity: f64,
    thermal_speed: f64,
) -> f64 {
    match law {
        InfluxLaw::None => 0.0,
        InfluxLaw::HalfMaxwellAtRest => rho * thermal_speed * 0.3989422804014327,
        InfluxLaw::OneWayDrifting => {
            let a = normal_velocity / thermal_speed;
            let f = rho * (thermal_speed * phi(a) - normal_velocity * normal_cdf(-a));
            f.max(0.0)
        }
    }
}

fn sample_normal_law(
    law: InfluxLaw,
    normal_velocity: f64,
    thermal_speed: f64,
    rng: &mut Rng,
) -> Result<f64> {
    match law {
        InfluxLaw::HalfMaxwellAtRest => {
            let r = 1.0 - rng.uniform01();
            Ok(-thermal_speed
                * (-2.0 * r.max(VSMALL).ln()).max(0.0).sqrt())
        }
        InfluxLaw::OneWayDrifting => {
            let u = -normal_velocity;
            let u_max = u.max(0.0) + 6.0 * thermal_speed;
            let sig2 = thermal_speed * thermal_speed;
            if u <= 0.5 * thermal_speed {
                let lam = (-u / sig2).max(1.0 / thermal_speed);
                let u_star = u + lam * sig2;
                let g_max = if u_star > 0.0 {
                    -0.5 * u_star * u_star / sig2
                        + (u / sig2 + lam) * u_star
                } else {
                    0.0
                };
                for _ in 0..10000 {
                    let r1 = (1.0 - rng.uniform01()).max(VSMALL);
                    let r2 = (1.0 - rng.uniform01()).max(VSMALL);
                    let uu = -(r1.ln() + r2.ln()) / lam;
                    let g = -0.5 * uu * uu / sig2 + (u / sig2 + lam) * uu;
                    if rng.uniform01().max(VSMALL).ln() < g - g_max {
                        return Ok(-uu);
                    }
                }
                let r1 = (1.0 - rng.uniform01()).max(VSMALL);
                let r2 = (1.0 - rng.uniform01()).max(VSMALL);
                return Ok((r1.ln() + r2.ln()) / lam);
            }
            for _ in 0..10000 {
                let uu = u + thermal_speed * rng.gauss_normal();
                if !(uu > 0.0) || uu > u_max {
                    continue;
                }
                if rng.uniform01() * u_max > uu {
                    continue;
                }
                return Ok(-uu);
            }
            Ok(-u.max(0.0))
        }
        InfluxLaw::None => Ok(0.0),
    }
}

/// Port of `ParticleOperator::injectInflow`.
pub fn inject_inflow(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    patches: &[PatchKernel],
    config: &Config,
    workspace: &mut ParticleStepWorkspace,
    dt: f64,
    step: i32,
    beta_cell: &[f64],
    parcel_mass_cell: &[f64],
) -> Result<()> {
    let n_rot = (config.gas_dof() - 3.0).max(0.0);
    let mut v_ref = 0.0f64;
    for volume in &mesh.cell_volume {
        if *volume > v_ref {
            v_ref = *volume;
        }
    }
    let mut injected = 0i64;

    for (patch_idx, patch) in patches.iter().enumerate() {
        if patch.influx_law == InfluxLaw::None {
            continue;
        }
        if !(patch.rho > 0.0 && patch.temperature > 0.0) {
            continue;
        }
        for f in 0..mesh.n_faces {
            if mesh.face_patch[f] != patch_idx as i32 {
                continue;
            }
            let c = mesh.face_owner[f];
            if c < 0 || (c as usize) >= mesh.n_cells {
                return Err(Error::state(format!(
                    "injectInflow: face {f} has invalid owner {c}"
                )));
            }
            let c = c as usize;
            let n = mesh.face_normal[f];
            let cf = mesh.face_center[f];
            let area = mesh.face_area[f];
            let m_cell = parcel_mass_cell
                .get(c)
                .copied()
                .ok_or_else(|| Error::argument("injectInflow: parcel_mass_cell too short"))?;
            let n_cap = (1000.0_f64).max(
                100.0 * patch.rho * v_ref / m_cell.max(VSMALL),
            ) as i64;
            let parcel_share = beta_cell
                .get(c)
                .copied()
                .ok_or_else(|| Error::argument("injectInflow: beta_cell too short"))?;
            let inflow = compute_inflow_state(patch, n);
            let thermal_speed = (config.gas_r * inflow.temperature).max(VSMALL).sqrt();
            let mass_in = parcel_share
                * influx_mass_law(
                    patch.influx_law,
                    inflow.rho,
                    inflow.normal_velocity,
                    thermal_speed,
                )
                * area
                * dt;
            if !(mass_in > VSMALL) {
                continue;
            }
            let mut mpp = m_cell;
            if !(mpp > VSMALL) {
                mpp = patch.rho * mesh.cell_volume[c] / config.ref_parcels_per_cell as f64;
            }
            if !(mpp > VSMALL) {
                continue;
            }
            let stream_base = step_stream_seed(config.seed as i32, step, 4);
            let mut rng = Rng::new(cell_stream_seed(stream_base, mesh.face_identity[f]));
            let n_expect = mass_in / mpp + rng.uniform01();
            let mut n_inject = n_expect.floor() as i64;
            if n_inject <= 0 {
                continue;
            }
            let mut m_parcel = mpp;
            if n_inject > n_cap {
                n_inject = n_cap;
                m_parcel = mass_in / n_inject as f64;
            }
            let frame = face_frame(n, mesh.dim, Vec3::new(0.0, 0.0, 1.0));
            for k in 0..n_inject {
                let mut pos = mesh.sample_cell_point(c, &mut rng)?;
                let mut vt = frame[1] * patch.u.dot(frame[1]);
                if mesh.dim >= 3 {
                    vt += frame[2] * patch.u.dot(frame[2]);
                }
                let un = sample_normal_law(
                    patch.influx_law,
                    inflow.normal_velocity,
                    thermal_speed,
                    &mut rng,
                )?;
                let e3 = if mesh.dim >= 3 {
                    frame[2]
                } else {
                    Vec3::new(0.0, 0.0, 1.0)
                };
                vt += frame[1] * (thermal_speed * rng.gauss_normal());
                vt += e3 * (thermal_speed * rng.gauss_normal());
                let ei_in = 0.5 * n_rot * config.gas_r * inflow.temperature;
                let v = n * un + vt;
                let d0 = (pos - cf).dot(n);
                let d_target = (-un).max(0.0) * dt * rng.uniform01();
                pos += n * (-d_target - d0);
                let tol = 1.0e-8 * mesh.cell_volume[c].max(VSMALL).sqrt();
                if !mesh.inside_cell(c, pos, tol)? {
                    pos = mesh.cell_center[c];
                }
                let key = parcel_key(
                    mesh.face_identity[f] ^ 0xd6e8feb86659fd93u64,
                    step,
                    k as i32,
                );
                store.add_particle(
                    mesh.n_cells as i32,
                    c as i32,
                    pos,
                    v,
                    ei_in,
                    m_parcel,
                    key,
                )?;
                let e = 0.5 * v.magnitude_squared() + ei_in;
                workspace.crossed_mass[f] -= m_parcel;
                workspace.crossed_momentum[f] -= v.active(mesh.dim) * m_parcel;
                workspace.crossed_energy[f] -= m_parcel * e;
                injected += 1;
            }
        }
    }
    workspace.counters.n_injected += injected;
    Ok(())
}

/// Port of `ParticleOperator::reconcileParticleMass`.
pub fn reconcile_particle_mass(
    store: &ParticleStore,
    mesh: &MeshKernel,
    mass_cap: &[f64],
    cell_mass: &[f64],
    mass_scale: &mut [f64],
) -> Result<i32> {
    let nc = mesh.n_cells;
    if mass_cap.len() < nc || cell_mass.len() < nc || mass_scale.len() < nc {
        return Err(Error::argument(format!(
            "reconcileParticleMass: input sizes massCap={} cellMass={} massScale={} for {nc} cells",
            mass_cap.len(),
            cell_mass.len(),
            mass_scale.len()
        )));
    }
    mass_scale[..nc].fill(1.0);
    for c in 0..nc {
        if !mesh.is_owned(c) {
            continue;
        }
        let cap = mass_cap[c];
        let m = cell_mass[c];
        if !(cap > 0.0) {
            if m > 0.0 {
                mass_scale[c] = 0.0;
            }
            continue;
        }
        if m > cap {
            mass_scale[c] = cap / m;
        }
    }
    Ok(store.len() as i32)
}
