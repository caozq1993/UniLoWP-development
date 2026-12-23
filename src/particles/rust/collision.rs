use crate::geometry::face_frame;
use crate::mesh::{MeshKernel, PatchKernel};
use crate::rng::Rng;
use crate::store::ParticleStore;
use crate::system::Config;
use crate::types::Vec3;
use crate::{Error, Result};

const VSMALL: f64 = 1.0e-300;

/// Wall collision for one parcel. Mirrors `ParticleOperator::collideWall`:
/// specular reflection or diffuse Maxwellian emission at the wall temperature.
pub fn collide_wall(
    store: &mut ParticleStore,
    ip: usize,
    rng: &mut Rng,
    face: usize,
    mesh: &MeshKernel,
    patches: &[PatchKernel],
    config: &Config,
) -> Result<()> {
    if ip >= store.len() {
        return Err(Error::argument(format!(
            "collideWall: particle index {ip} out of range {}",
            store.len()
        )));
    }
    if face >= mesh.n_faces {
        return Err(Error::argument(format!(
            "collideWall: face index {face} out of range {}",
            mesh.n_faces
        )));
    }

    let normal = mesh.face_normal[face];
    let mut velocity = Vec3::new(store.vx[ip], store.vy[ip], store.vz[ip]);
    let mut internal_energy = store.internal_energy[ip];

    let patch_idx = mesh.face_patch[face];
    let patch = if patch_idx >= 0 {
        let pi = patch_idx as usize;
        if pi >= patches.len() {
            return Err(Error::state(format!(
                "collideWall: face {face} references missing patch {patch_idx}"
            )));
        }
        Some(&patches[pi])
    } else {
        None
    };

    let wall_velocity = patch.map(|p| p.u).unwrap_or_default();
    let mut v_rel = velocity - wall_velocity;

    let alpha = match patch {
        Some(p) if p.accommodation >= 0.0 => p.accommodation,
        _ => config.wall_accommodation,
    };

    if rng.uniform01() > alpha {
        // Specular reflection in the wall frame.
        let vn = v_rel.dot(normal);
        v_rel = v_rel - normal * (2.0 * vn);
    } else {
        let mut tw = if config.wall_temperature > 0.0 {
            config.wall_temperature
        } else {
            config.reference_temperature
        };
        if let Some(p) = patch {
            if p.wall_temperature > 0.0 {
                tw = p.wall_temperature;
            }
        }
        let sigma = (config.gas_r * tw).max(VSMALL).sqrt();
        let r1 = (1.0 - rng.uniform01()).max(VSMALL);
        let normal_speed = sigma * (-2.0 * r1.ln()).max(0.0).sqrt();

        let frame = face_frame(normal, mesh.dim, Vec3::new(0.0, 0.0, 1.0));
        let e1 = frame[1];
        let e3 = if mesh.dim >= 3 {
            frame[2]
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let mut vt = Vec3::default();
        if mesh.dim >= 2 {
            vt += e1 * (sigma * rng.gauss_normal());
        }
        vt += e3 * (sigma * rng.gauss_normal());

        v_rel = -normal * normal_speed + vt;
        internal_energy = 0.5 * (config.gas_dof() - 3.0).max(0.0) * config.gas_r * tw;
    }

    velocity = wall_velocity + v_rel;
    store.vx[ip] = velocity.x;
    store.vy[ip] = velocity.y;
    store.vz[ip] = velocity.z;
    store.internal_energy[ip] = internal_energy;
    Ok(())
}
