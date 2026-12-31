use crate::geometry::face_frame;
use crate::math::{erfc, normal_cdf, phi};
use crate::mesh::{InfluxLaw, MeshKernel, PatchKernel};
use crate::moments::compute_live_mass;
use crate::rng::{cell_identity, cell_stream_seed, parcel_key, step_stream_seed, Rng};
use crate::store::ParticleStore;
use crate::system::Config;
use crate::transport::{ParticleStepWorkspace, GREAT, VSMALL};
use crate::types::{CellGradient, Conserved, RelaxTarget, Vec3};
use crate::{Error, Result};

//- Minimum per-face inflow parcel count allowed before n_cap rate limit applies.
const PARCEL_CAP_MIN: f64 = 1000.0;

#[derive(Debug, Clone, Copy, Default)]
pub struct SourceMoments {
    pub m: f64,
    pub m_u: Vec3,
    pub m_e: f64,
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
pub fn is_temperature_resolvable(w: Conserved) -> bool {
    if !(w.rho > 0.0) || !w.rho.is_finite() {
        return false;
    }
    let e_int = internal_energy_density(w.rho, w.momentum(), w.rho_e);
    e_int > 0.0 && e_int.is_finite()
}

#[inline]
fn target_pressure(target: &RelaxTarget, config: &Config) -> f64 {
    target.rho * config.gas_r * target.temperature
}

/// Non-paper guard (traceable): cap Shakhov source heat-flux parameter scaled_q.
/// Kernel bracket is 1 + kappa*(s - 5) with pointwise positivity factor 1/5 = 0.2
/// at s = 0; here scaled_q = (1-Pr)*|q|/(5*p*sqrt(R*T)) is bounded by shakhov_q_max
/// (default 0.2, config key shakhovQMax). Only magnitude shrinks; bool flags a cap.
#[inline]
fn cap_shakhov_target_q(target: &RelaxTarget, p: f64, rt: f64, config: &Config) -> (Vec3, bool) {
    let sigma = rt.max(VSMALL).sqrt();
    let scale = 5.0 * p * sigma;
    let q = target.heat_flux();
    let qm = q.magnitude();
    if !(scale > 0.0) || !(qm > 0.0) {
        return (Vec3::default(), false);
    }
    let scaled_q = (1.0 - config.gas_prandtl) * qm / scale;
    if !(scaled_q > config.shakhov_q_max) {
        (q, false)
    } else {
        (q * (config.shakhov_q_max / scaled_q), true)
    }
}

/// Analytic moments of the positive part alpha^+ = max(0, alpha), Eq.(66).
pub fn source_moments(alpha_c: f64, u: Vec3, g: Vec3, rt: f64) -> SourceMoments {
    // Dimensionless standard deviation sigma_alpha (legacy name thermal_speed).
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
    let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let m = thermal_speed * (z * cdf + pdf);
    let m_u = u * m - g * (rt * cdf);
    let m_e = 0.5
        * (m * u.magnitude_squared() - 2.0 * mu * rt * cdf
            + rt * thermal_speed * (z * cdf + 2.0 * pdf)
            + 2.0 * rt * m);
    SourceMoments { m, m_u, m_e }
}

pub struct SourceSampleInputs<'a> {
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

/// Sample WPD source parcels with moment matching, antithetic/Shakhov source
/// sampling and a fixed per-parcel RNG draw order.
pub fn sample_source_parcels(
    store: &mut ParticleStore,
    mesh: &MeshKernel,
    cell_mass: &mut [f64],
    config: &Config,
    input: &SourceSampleInputs<'_>,
    workspace: &mut ParticleStepWorkspace,
) -> Result<()> {
    let nc = mesh.n_cells;
    let mut n_q_cap_batches: i64 = 0;
    let mut n_wgt_zeroed: i64 = 0;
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
    let reference_temperature = config.reference_temperature;
    let ln_great = GREAT.ln();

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
        let wave_unresolvable = !is_temperature_resolvable(w);
        let alpha_c = if input.initial || wave_unresolvable { 1.0 } else { input.alpha[c] };
        if !(alpha_c >= 0.0 && alpha_c.is_finite()) {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid alpha[{c}]={alpha_c:.6e}"
            )));
        }
        let momentum = w.momentum();
        let e_int = internal_energy_density(w.rho, momentum, w.rho_e);
        let relax_target = input.target[c];
        let has_relax_target = !wave_unresolvable && relax_target.is_valid();
        let u_cell = if has_relax_target {
            relax_target.velocity()
        } else if !wave_unresolvable {
            momentum * (1.0 / w.rho)
        } else {
            Vec3::default()
        };
        let t_cell = if has_relax_target {
            relax_target.temperature
        } else {
            reference_temperature
        };
        if !(t_cell > 0.0) || !t_cell.is_finite() {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid Maxwellian temperature T={t_cell:.6e} at cell {c}"
            )));
        }
        let gcell = if wave_unresolvable {
            zero_gradient
        } else {
            input.gradient[c]
        };
        let rt_src = r_gas * t_cell;
        let mut s = if !input.initial && !wave_unresolvable {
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

        //- Closed-loop relaxation source: compensates mass absorbed by survival
        //- to bring particle inventory back toward the local wave-particle share
        //- beta_c*rho*V. Complements cap_particle_mass (upper budget bound) and
        //- was verified load-bearing in baseline tests; do not remove casually.
        let p_live = if input.initial { 0.0 } else { cell_mass[c] };
        let d_m_step = (share * w.rho * v_cell - p_live).max(0.0);
        if !d_m_step.is_finite() {
            return Err(Error::numeric(format!(
                "sampleWPD: invalid source mass dM={d_m_step:.6e} at cell {c}"
            )));
        }
        if !(d_m_step > 0.0) {
            continue;
        }
        let mut d_m = d_m_step;
        if !wave_unresolvable && (!(e_int > 0.0) || !e_int.is_finite()) {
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
        let d_m_limit = (w.rho * v_cell).max(0.0);
        if d_m > d_m_limit {
            d_m = d_m_limit;
        }

        let gcid = cell_identity(
            [mesh.cell_center[c].x, mesh.cell_center[c].y, mesh.cell_center[c].z],
            config.identity_quantum,
        );
        let stream_domain = if input.initial { 3u64 } else { 0u64 };
        let seed = step_stream_seed(config.seed, input.step, stream_domain);
        let mut rng = Rng::new(cell_stream_seed(seed, gcid));

        //- Draw count is already bounded by the physical inventory cap d_m <= rho*V
        //- above (y_expect <= rho*V/m_p); no redundant max_ns parcel-count layer.
        let y_expect = d_m / m_r;
        let n_draw_n = ((y_expect + rng.uniform01()).floor()) as i32;
        if n_draw_n == 0 {
            continue;
        }
        let ParticleStepWorkspace {
            src_v: v_new,
            src_pos: pos_new,
            src_mass: mass_new,
            src_ei: ei_new,
            ..
        } = workspace;
        v_new.clear();
        pos_new.clear();
        mass_new.clear();
        ei_new.clear();

        let one_minus_pr = if has_relax_target { 1.0 - config.gas_prandtl } else { 0.0 };
        let pt = if has_relax_target {
            target_pressure(&relax_target, config)
        } else {
            0.0
        };
        let rt = r_gas * t_cell;
        let (q_phys, q_capped) = if has_relax_target {
            cap_shakhov_target_q(&relax_target, pt, rt, config)
        } else {
            (Vec3::default(), false)
        };
        if q_capped {
            n_q_cap_batches += 1;
        }
        let use_psi = n_draw_n > 1
            && one_minus_pr != 0.0
            && pt > VSMALL
            && q_phys.magnitude_squared() > 0.0;
        let t_h = input.horizon_time[c];

        let mut w_sum = 0.0;
        let mut z_pair = Vec3::default();
        for i in 0..n_draw_n {
            let z = if i % 2 == 0 {
                // Fixed z, y, x draw order inside each antithetic pair.
                let gz = rng.gauss_normal();
                let gy = rng.gauss_normal();
                let gx = rng.gauss_normal();
                let z = Vec3::new(gx, gy, gz);
                z_pair = z;
                z
            } else {
                -z_pair
            };
            let sigma_t = rt.sqrt();
            let xi = u_cell
                + Vec3::new(
                    sigma_t * z.x,
                    sigma_t * z.y,
                    sigma_t * z.z,
                );
            let pos = mesh.sample_cell_point(c, &mut rng)?;
            let dx_h = xi * (-t_h);

            let mut rho_loc = w.rho + gcell.rho.dot(dx_h);
            if !(rho_loc > 0.0) || !rho_loc.is_finite() {
                rho_loc = w.rho;
            }
            let mut t_loc = t_cell + gcell.t.dot(dx_h);
            if !(t_loc > 0.0) || !t_loc.is_finite() {
                t_loc = t_cell;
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
            //- Cap exponent argument by the standard finite great value GREAT
            //- rather than a hardcoded log cutoff (avoids exp() overflow).
            let ratio = if ln_ratio < ln_great {
                ln_ratio.exp()
            } else {
                GREAT
            };

            let mut wgt = 1.0;
            if ratio < 1.0 {
                if rng.uniform01() >= ratio {
                    continue;
                }
            } else {
                wgt = ratio;
            }

            v_new.push(xi);
            pos_new.push(pos);
            ei_new.push(0.5 * n_rot * r_gas * t_loc);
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
                n_wgt_zeroed += 1;
                wgt = 0.0;
            }
            let mut alpha_node = 1.0;
            if !input.initial && !wave_unresolvable {
                alpha_node = 1.0
                    - input.horizon_time_rate[c]
                    - input.horizon_time_grad[c].dot(xi);
                if !(alpha_node > 0.0) || !alpha_node.is_finite() {
                    alpha_node = 0.0;
                }
            }
            let mass_val = w.rho * wgt * alpha_node;
            mass_new.push(mass_val);
            w_sum += mass_val;
        }

        let ns = v_new.len();
        if ns == 0 {
            continue;
        }
        if !(w_sum > VSMALL) || !w_sum.is_finite() {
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
        let q_trans_target = 2.0 * d_m * (e_trans - 0.5 * u_src.magnitude_squared());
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
        }
    }

    workspace.counters.n_q_cap_batches += n_q_cap_batches;
    workspace.counters.n_wgt_zeroed += n_wgt_zeroed;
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
                * (-2.0 * r.ln()).max(0.0).sqrt())
        }
        InfluxLaw::OneWayDrifting => {
            //- Exact flux-weighted half-normal sampling x > 0 with target density
            //- proportional to x*exp(-(x-u)^2/(2*sig^2)). A Gamma(2, rate=lam)
            //- proposal q(x) = lam^2*x*exp(-lam*x) cancels the flux factor x, leaving
            //- log(q*h^-1) with a downward parabola that is globally bounded on
            //- (0, inf): one envelope for all drifts, with no branch threshold and
            //- no upper tail truncation. The rate lam* = (sqrt(u^2+8*sig^2)-u)/(2*sig^2)
            //- analytically minimizes the envelope constant; written in conjugate
            //- form for u >= 0 to avoid floating-point cancellation.
            let u = -normal_velocity;
            let sig2 = thermal_speed * thermal_speed;
            if !(thermal_speed.is_finite() && thermal_speed > VSMALL)
                || !(sig2.is_finite() && sig2 > 0.0)
                || !u.is_finite()
            {
                return Err(Error::numeric(format!(
                    "sample_normal_law: invalid inflow scale (u={u:.6e}, thermal_speed={thermal_speed:.6e})"
                )));
            }
            let s = (u * u + 8.0 * sig2).sqrt();
            let lam = if u >= 0.0 {
                4.0 / (s + u)
            } else {
                (s - u) / (2.0 * sig2)
            };
            let b = u / sig2 + lam;
            let x_star = b * sig2;
            let g_max = -0.5 * x_star * x_star / sig2 + b * x_star;
            if !(lam.is_finite() && lam > 0.0)
                || !x_star.is_finite()
                || !g_max.is_finite()
            {
                return Err(Error::numeric(format!(
                    "sample_normal_law: invalid optimal envelope (u={u:.6e}, lam={lam:.6e})"
                )));
            }
            loop {
                let r1 = 1.0 - rng.uniform01();
                let r2 = 1.0 - rng.uniform01();
                let uu = -(r1.ln() + r2.ln()) / lam;
                let g = -0.5 * uu * uu / sig2 + b * uu;
                if rng.uniform01().max(VSMALL).ln() < g - g_max {
                    break Ok(-uu);
                }
            }
        }
        InfluxLaw::None => Ok(0.0),
    }
}

/// Inject incoming boundary parcels from the patch inflow distribution.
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
    let mut n_cap_events: i64 = 0;
    let stream_base = step_stream_seed(config.seed, step, 4);
    let mut inflow_faces: Vec<(usize, usize)> = Vec::new();
    for (patch_idx, patch) in patches.iter().enumerate() {
        if patch.influx_law == InfluxLaw::None {
            continue;
        }
        if !(patch.rho > 0.0 && patch.temperature > 0.0) {
            continue;
        }
        for f in 0..mesh.n_faces {
            if mesh.face_patch[f] == patch_idx as i32 {
                inflow_faces.push((patch_idx, f));
            }
        }
    }

    for (patch_idx, f) in inflow_faces {
        let patch = &patches[patch_idx];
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
        let n_cap = PARCEL_CAP_MIN.max(
            config.parcel_cap_factor * patch.rho * v_ref / m_cell.max(VSMALL),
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
        let mut rng = Rng::new(cell_stream_seed(stream_base, mesh.face_identity[f]));
        let n_expect = mass_in / mpp + rng.uniform01();
        let mut n_inject = n_expect.floor() as i64;
        if n_inject <= 0 {
            continue;
        }
        let mut m_parcel = mpp;
        if n_inject > n_cap {
            n_cap_events += 1;
            n_inject = n_cap;
            m_parcel = mass_in / n_inject as f64;
        }
        let frame = face_frame(n, mesh.dim, Vec3::new(0.0, 0.0, 1.0));
        let e3 = if mesh.dim >= 3 {
            frame[2]
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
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
            vt += frame[1] * (thermal_speed * rng.gauss_normal());
            vt += e3 * (thermal_speed * rng.gauss_normal());
            let ei_in = 0.5 * n_rot * config.gas_r * inflow.temperature;
            let v = n * un + vt;
            let d0 = (pos - cf).dot(n);
            let d_target = (-un).max(0.0) * dt * rng.uniform01();
            pos += n * (-d_target - d0);
            let tol = 1.0e-8 * mesh.cell_volume[c].max(VSMALL).sqrt();
            if !mesh.inside_cell(c, pos, tol)? {
                pos = mesh.project_into_cell(c, pos, tol);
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
    workspace.counters.n_injected += injected;
    workspace.counters.n_inflow_capped += n_cap_events;
    Ok(())
}

/// Cap per-cell live particle mass at mass_cap (zero where cap <= 0).
/// Writes per-cell mass_scale factors and returns the pre-step slot count.
///
/// Upper inventory guard complementing the closed-loop source refill in
/// sample_source_parcels: the source replenishes relaxation loss toward the target share,
/// while this bound prevents particle inventory U_P from overdrafting U
/// (and clears passive parcels in quiet-background cells). Verified necessary
/// protection; do not delete as a redundant controller.
pub fn cap_particle_mass(
    store: &ParticleStore,
    mesh: &MeshKernel,
    mass_cap: &[f64],
    cell_mass: &[f64],
    mass_scale: &mut [f64],
) -> Result<i32> {
    let nc = mesh.n_cells;
    if mass_cap.len() < nc || cell_mass.len() < nc || mass_scale.len() < nc {
        return Err(Error::argument(format!(
            "cap_particle_mass: input sizes massCap={} cellMass={} massScale={} for {nc} cells",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_way_drifting_degenerate_scale_errors_instead_of_fallback_sample() {
        let mut rng = Rng::new(12345);
        for &nv in &[-0.2, -5.0] {
            let v = sample_normal_law(InfluxLaw::OneWayDrifting, nv, 1.0, &mut rng)
                .expect("valid inflow parameters must sample");
            assert!(v.is_finite() && v < 0.0);
        }
        for &bad_t in &[1.0e-200, f64::NAN, f64::INFINITY, 0.0] {
            let r = sample_normal_law(InfluxLaw::OneWayDrifting, -5.0, bad_t, &mut rng);
            assert!(r.is_err(), "degenerate thermal_speed must return Err");
        }
    }

    #[test]
    fn one_way_drifting_matches_flux_weighted_normal_moments_all_drifts() {
        //- Exact moments of p(x) = x*N(x;u,sig^2)/Z0 on (0, inf).
        let sig = 1.0;
        for &u_over_sig in &[0.2_f64, 1.5, 5.0] {
            let u = u_over_sig * sig;
            let h = |x: f64| x * (-0.5 * (x - u) * (x - u) / (sig * sig)).exp();
            //- Simpson quadrature of the exact target moments on [0, u + 16*sig].
            let ns = 4000usize;
            let dx = (u + 16.0 * sig) / ns as f64;
            let (mut z0, mut m1_num, mut m2_num) = (0.0, 0.0, 0.0);
            for i in 0..=ns {
                let x = i as f64 * dx;
                let w = if i == 0 || i == ns {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                z0 += w * h(x);
                m1_num += w * x * h(x);
                m2_num += w * x * x * h(x);
            }
            let m1 = m1_num / z0;
            let var = m2_num / z0 - m1 * m1;

            let n = 200_000usize;
            let mut rng = Rng::new(20261229 + (u_over_sig * 100.0) as u64);
            let mut sum = 0.0;
            let mut sum2 = 0.0;
            for _ in 0..n {
                let nv = sample_normal_law(InfluxLaw::OneWayDrifting, -u, sig, &mut rng)
                    .expect("valid drifting inflow must sample");
                let x = -nv;
                assert!(x.is_finite() && x > 0.0);
                sum += x;
                sum2 += x * x;
            }
            let mean_hat = sum / n as f64;
            let var_hat = sum2 / n as f64 - mean_hat * mean_hat;
            let se_mean = (var / n as f64).sqrt();
            assert!(
                (mean_hat - m1).abs() < 6.0 * se_mean,
                "u/sig={u_over_sig}: mean {mean_hat} vs exact {m1} (se={se_mean})"
            );
            assert!(
                (var_hat - var).abs() < 0.05 * var,
                "u/sig={u_over_sig}: var {var_hat} vs exact {var}"
            );
        }
    }
}
