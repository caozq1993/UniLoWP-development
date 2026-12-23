use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use crate::error::Error;
use crate::exchange::{
    apply_migrants, build_migration_batch, MigrationBin,
};
use crate::mesh::{InfluxLaw, MeshKernel, ParticleAction, PatchKernel};
use crate::moments::{
    compute_live_mass, compute_particle_heat_flux, compute_particle_moments,
};
use crate::step::{
    begin_step, end_step, BeginStatus, EndStatus, StepBuffers, StepView,
};
use crate::store::ParticleStore;
use crate::system::{Config, ParticleSystem};
use crate::types::{CellGradient, Conserved, RelaxTarget, SymTensor, Vec3};

pub const WPD_PARTICLES_ABI_VERSION: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WpdStatus {
    Ok = 0,
    Argument = 1,
    State = 2,
    Numeric = 3,
    Alloc = 4,
    Panic = 5,
    Unimplemented = 6,
}

impl From<&Error> for WpdStatus {
    fn from(err: &Error) -> Self {
        match err {
            Error::Argument(_) => Self::Argument,
            Error::State(_) => Self::State,
            Error::Numeric(_) => Self::Numeric,
            Error::Alloc(_) => Self::Alloc,
            Error::Panic(_) => Self::Panic,
            Error::Unimplemented(_) => Self::Unimplemented,
        }
    }
}

pub type WpdVec3 = Vec3;
pub type WpdConserved = Conserved;
pub type WpdSymTensor = SymTensor;
pub type WpdMigrationBin = MigrationBin;
pub type WpdRelaxTarget = RelaxTarget;
pub type WpdCellGradient = CellGradient;

#[repr(C)]
pub struct WpdStepView {
    pub step: i32,
    pub dt: f64,
    pub n_cells: i64,
    pub n_faces: i64,

    pub cell_mode: *const u8,
    pub beta_cell: *const f64,
    pub horizon_time: *const f64,
    pub nu: *const f64,
    pub alpha_src: *const f64,
    pub horizon_time_rate: *const f64,
    pub horizon_time_grad: *const f64,
    pub total: *const WpdConserved,
    pub target: *const WpdRelaxTarget,
    pub cell_gradient: *const WpdCellGradient,
    pub parcel_mass_cell: *const f64,
    pub parcel_mass_target: *const f64,
    pub parcel_count_target: *const f64,
}

#[repr(C)]
pub struct WpdStepBuffers {
    pub n_cells: i64,
    pub n_faces: i64,
    pub crossed_mass: *mut f64,
    pub crossed_energy: *mut f64,
    pub crossed_momentum: *mut WpdVec3,
    pub cell_mass: *mut f64,
    pub mass_scale: *mut f64,
    pub moments: *mut WpdConserved,
    pub sample_eff: *mut f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WpdBeginStatus {
    pub alive_count: i64,
    pub n_scale: i64,
    pub moments_fresh: i32,
    pub outbox_count: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WpdEndStatus {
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

#[repr(C)]
pub struct WpdMigrationBatch {
    pub bins: *const WpdMigrationBin,
    pub n_bins: i32,
    pub bytes: *const u8,
    pub n_bytes: i64,
    pub total_count: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct WpdMigrationStatus {
    pub has_more: i32,
    pub migrated_in: i64,
    pub migrated_out: i64,
    pub outbox_count: i64,
}

#[repr(C)]
pub struct WpdMeshDesc {
    pub dim: i32,
    pub n_cells: i64,
    pub n_faces: i64,

    pub cell_center: *const f64,
    pub cell_volume: *const f64,
    pub cell_length: *const f64,
    pub cell_remote_rank: *const i32,
    pub cell_is_ghost: *const u8,

    pub cell_face_offsets: *const i32,
    pub cell_faces: *const i32,

    pub face_owner: *const i32,
    pub face_neighbor: *const i32,
    pub face_kind: *const i32,
    pub face_center: *const f64,
    pub face_normal: *const f64,
    pub face_area: *const f64,
    pub face_patch: *const i32,
    pub face_identity: *const u64,

    pub sample_offsets: *const i32,
    pub sample_a: *const f64,
    pub sample_b: *const f64,
    pub sample_c: *const f64,
    pub sample_d: *const f64,
    pub sample_cum_weight: *const f64,
    pub cell_direct_triangle: *const u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WpdPatchKernel {
    pub action: i32,
    pub influx_law: i32,
    pub rho: f64,
    pub ux: f64,
    pub uy: f64,
    pub uz: f64,
    pub temperature: f64,
    pub wall_temperature: f64,
    pub accommodation: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WpdConfig {
    pub gas_r: f64,
    pub gas_n_dof: i32,
    pub gas_gamma_override: f64,
    pub gas_prandtl: f64,
    pub seed: u64,
    pub ref_parcels_per_cell: i32,
    pub max_migration_rounds: i32,
    pub num_threads: i32,
    pub wall_temperature: f64,
    pub wall_accommodation: f64,
    pub reference_temperature: f64,
    pub identity_quantum: f64,
    pub local_rank: i32,
    pub n_ranks: i32,
}

/// Opaque C handle. Internally this is the Rust-owned system state.
pub type WpdParticleSystem = ParticleSystem;

#[repr(C)]
pub struct WpdSoaImportView {
    pub n: i64,
    pub x: *const f64,
    pub y: *const f64,
    pub z: *const f64,
    pub vx: *const f64,
    pub vy: *const f64,
    pub vz: *const f64,
    pub internal_energy: *const f64,
    pub mass: *const f64,
    pub cell: *const i32,
    pub rng_key: *const u64,
    pub alive: *const u8,
}

#[repr(C)]
pub struct WpdSoaExportView {
    pub n: i64,
    pub capacity: i64,
    pub alive_count: i64,

    pub x: *const f64,
    pub y: *const f64,
    pub z: *const f64,
    pub vx: *const f64,
    pub vy: *const f64,
    pub vz: *const f64,
    pub internal_energy: *const f64,
    pub mass: *const f64,
    pub cell: *const i32,
    pub rng_key: *const u64,
    pub alive: *const u8,
}

unsafe fn copy_slice<T: Copy>(ptr: *const T, len: usize, name: &str) -> crate::Result<Vec<T>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(Error::argument(format!(
            "null pointer for mesh array '{name}' with length {len}"
        )));
    }
    let slice = unsafe { slice::from_raw_parts(ptr, len) };
    Ok(slice.to_vec())
}

unsafe fn copy_vec3_array(
    ptr: *const f64,
    len: usize,
    name: &str,
) -> crate::Result<Vec<Vec3>> {
    let flat = unsafe { copy_slice(ptr, len * 3, name)? };
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(Vec3::new(flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]));
    }
    Ok(out)
}

unsafe fn copy_patch_array(
    ptr: *const WpdPatchKernel,
    n_patches: usize,
) -> crate::Result<Vec<PatchKernel>> {
    if n_patches == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(Error::argument(
            "null patch pointer with non-zero n_patches",
        ));
    }
    let raw = unsafe { slice::from_raw_parts(ptr, n_patches) };
    let mut out = Vec::with_capacity(n_patches);
    for (i, p) in raw.iter().enumerate() {
        let action = ParticleAction::from_i32(p.action)?;
        let influx_law = InfluxLaw::from_i32(p.influx_law)?;
        let patch = PatchKernel {
            action,
            influx_law,
            rho: p.rho,
            u: Vec3::new(p.ux, p.uy, p.uz),
            temperature: p.temperature,
            wall_temperature: p.wall_temperature,
            accommodation: p.accommodation,
        };
        patch.validate(i)?;
        out.push(patch);
    }
    Ok(out)
}

unsafe fn mesh_from_desc(desc: &WpdMeshDesc) -> crate::Result<MeshKernel> {
    if desc.n_cells < 0 || desc.n_faces < 0 {
        return Err(Error::argument(format!(
            "negative mesh size: n_cells={}, n_faces={}",
            desc.n_cells, desc.n_faces
        )));
    }
    let nc = desc.n_cells as usize;
    let nf = desc.n_faces as usize;
    let offsets = unsafe { copy_slice(desc.cell_face_offsets, nc + 1, "cell_face_offsets")? };
    let total_cell_faces = offsets.last().copied().unwrap_or(0).max(0) as usize;
    let cell_faces = unsafe { copy_slice(desc.cell_faces, total_cell_faces, "cell_faces")? };
    let face_kind_i32 = unsafe { copy_slice(desc.face_kind, nf, "face_kind")? };
    let mut face_kind = Vec::with_capacity(nf);
    for value in face_kind_i32 {
        face_kind.push(crate::mesh::FaceKind::from_i32(value)?);
    }
    let sampling = if desc.sample_offsets.is_null() {
        crate::mesh::MeshSampling::default()
    } else {
        let sample_offsets =
            unsafe { copy_slice(desc.sample_offsets, nc + 1, "sample_offsets")? };
        let ns = sample_offsets.last().copied().unwrap_or(0).max(0) as usize;
        let direct = if desc.cell_direct_triangle.is_null() {
            vec![0u8; nc]
        } else {
            unsafe { copy_slice(desc.cell_direct_triangle, nc, "cell_direct_triangle")? }
        };
        crate::mesh::MeshSampling {
            offsets: sample_offsets,
            a: unsafe { copy_vec3_array(desc.sample_a, ns, "sample_a")? },
            b: unsafe { copy_vec3_array(desc.sample_b, ns, "sample_b")? },
            c: unsafe { copy_vec3_array(desc.sample_c, ns, "sample_c")? },
            d: unsafe { copy_vec3_array(desc.sample_d, ns, "sample_d")? },
            cum_weight: unsafe {
                copy_slice(desc.sample_cum_weight, ns, "sample_cum_weight")?
            },
            cell_direct_triangle: direct,
        }
    };
    MeshKernel::from_parts(
        desc.dim,
        desc.n_cells as i32,
        desc.n_faces as i32,
        unsafe { copy_vec3_array(desc.cell_center, nc, "cell_center")? },
        unsafe { copy_slice(desc.cell_volume, nc, "cell_volume")? },
        unsafe { copy_slice(desc.cell_length, nc, "cell_length")? },
        unsafe { copy_slice(desc.cell_remote_rank, nc, "cell_remote_rank")? },
        unsafe { copy_slice(desc.cell_is_ghost, nc, "cell_is_ghost")? },
        offsets,
        cell_faces,
        unsafe { copy_slice(desc.face_owner, nf, "face_owner")? },
        unsafe { copy_slice(desc.face_neighbor, nf, "face_neighbor")? },
        face_kind,
        unsafe { copy_vec3_array(desc.face_center, nf, "face_center")? },
        unsafe { copy_vec3_array(desc.face_normal, nf, "face_normal")? },
        unsafe { copy_slice(desc.face_area, nf, "face_area")? },
        unsafe { copy_slice(desc.face_patch, nf, "face_patch")? },
        unsafe { copy_slice(desc.face_identity, nf, "face_identity")? },
        sampling,
    )
}

fn ffi_error_status(sys: *mut WpdParticleSystem, err: &Error) -> WpdStatus {
    if !sys.is_null() {
        let system = unsafe { &mut *sys };
        system.set_last_error(err);
    }
    WpdStatus::from(err)
}

fn ffi_ok_or_error<F>(sys: *mut WpdParticleSystem, f: F) -> WpdStatus
where
    F: FnOnce() -> crate::Result<()>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            if !sys.is_null() {
                unsafe { (*sys).clear_error() };
            }
            WpdStatus::Ok
        }
        Ok(Err(err)) => ffi_error_status(sys, &err),
        Err(_) => ffi_error_status(
            sys,
            &Error::Panic("panic crossed the FFI boundary".to_string()),
        ),
    }
}

#[no_mangle]
pub extern "C" fn wpd_particles_abi_version() -> u32 {
    WPD_PARTICLES_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn wpd_particles_create(
    mesh_desc: *const WpdMeshDesc,
    patches: *const WpdPatchKernel,
    n_patches: i32,
    config: *const WpdConfig,
    status: *mut WpdStatus,
) -> *mut WpdParticleSystem {
    let result = catch_unwind(AssertUnwindSafe(|| -> crate::Result<ParticleSystem> {
        if mesh_desc.is_null() {
            return Err(Error::argument("mesh_desc is null"));
        }
        if config.is_null() {
            return Err(Error::argument("config is null"));
        }
        if n_patches < 0 {
            return Err(Error::argument(format!("n_patches is negative: {n_patches}")));
        }
        let desc = unsafe { &*mesh_desc };
        let cfg_raw = unsafe { &*config };
        let cfg = Config {
            gas_r: cfg_raw.gas_r,
            gas_n_dof: cfg_raw.gas_n_dof,
            gas_gamma_override: cfg_raw.gas_gamma_override,
            gas_prandtl: cfg_raw.gas_prandtl,
            seed: cfg_raw.seed,
            ref_parcels_per_cell: cfg_raw.ref_parcels_per_cell,
            max_migration_rounds: cfg_raw.max_migration_rounds,
            num_threads: cfg_raw.num_threads,
            wall_temperature: cfg_raw.wall_temperature,
            wall_accommodation: cfg_raw.wall_accommodation,
            reference_temperature: cfg_raw.reference_temperature,
            identity_quantum: cfg_raw.identity_quantum,
            local_rank: cfg_raw.local_rank,
            n_ranks: cfg_raw.n_ranks,
        };
        let mesh = unsafe { mesh_from_desc(desc)? };
        let patch_vec = unsafe { copy_patch_array(patches, n_patches as usize)? };
        ParticleSystem::new(mesh, patch_vec, cfg, ParticleStore::new())
    }));

    match result {
        Ok(Ok(sys)) => {
            if !status.is_null() {
                unsafe { *status = WpdStatus::Ok };
            }
            Box::into_raw(Box::new(sys))
        }
        Ok(Err(err)) => {
            if !status.is_null() {
                unsafe { *status = WpdStatus::from(&err) };
            }
            ptr::null_mut()
        }
        Err(_) => {
            if !status.is_null() {
                unsafe { *status = WpdStatus::Panic };
            }
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn wpd_particles_destroy(sys: *mut WpdParticleSystem) {
    if !sys.is_null() {
        unsafe {
            drop(Box::from_raw(sys));
        }
    }
}

#[no_mangle]
pub extern "C" fn wpd_particles_skip_initial_sample(
    sys: *mut WpdParticleSystem,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    unsafe {
        (*sys).skip_initial_sample();
        (*sys).clear_error();
    }
    WpdStatus::Ok
}

#[no_mangle]
pub extern "C" fn wpd_particles_particle_count(sys: *const WpdParticleSystem) -> i64 {
    if sys.is_null() {
        return 0;
    }
    unsafe { (*sys).store.alive_count as i64 }
}

#[no_mangle]
pub extern "C" fn wpd_particles_import_soa(
    sys: *mut WpdParticleSystem,
    view: *const WpdSoaImportView,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        if view.is_null() {
            return Err(Error::argument("import view is null"));
        }
        let v = unsafe { &*view };
        if v.n < 0 {
            return Err(Error::argument(format!(
                "import view has negative length {}",
                v.n
            )));
        }
        let n = v.n as usize;
        let system = unsafe { &mut *sys };
        let mut store = ParticleStore::new();
        store.reserve(n);
        store.x = unsafe { copy_slice(v.x, n, "x")? };
        store.y = unsafe { copy_slice(v.y, n, "y")? };
        store.z = unsafe { copy_slice(v.z, n, "z")? };
        store.vx = unsafe { copy_slice(v.vx, n, "vx")? };
        store.vy = unsafe { copy_slice(v.vy, n, "vy")? };
        store.vz = unsafe { copy_slice(v.vz, n, "vz")? };
        store.internal_energy = unsafe { copy_slice(v.internal_energy, n, "internal_energy")? };
        store.mass = unsafe { copy_slice(v.mass, n, "mass")? };
        store.cell = unsafe { copy_slice(v.cell, n, "cell")? };
        store.rng_key = unsafe { copy_slice(v.rng_key, n, "rng_key")? };
        store.alive = unsafe { copy_slice(v.alive, n, "alive")? };
        store.alive_count = store.alive.iter().filter(|&&a| a != 0).count();
        store.validate(system.mesh.n_cells as i32)?;
        system.store = store;
        system.moments_fresh = false;
        system.n_scale = 0;
        system.cell_mass.fill(0.0);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_export_soa(
    sys: *const WpdParticleSystem,
    out: *mut WpdSoaExportView,
) -> WpdStatus {
    if sys.is_null() || out.is_null() {
        return WpdStatus::Argument;
    }
    let sys = unsafe { &*sys };
    let out = unsafe { &mut *out };
    let store = &sys.store;
    *out = WpdSoaExportView {
        n: store.len() as i64,
        capacity: store.alive.capacity() as i64,
        alive_count: store.alive_count as i64,
        x: store.x.as_ptr(),
        y: store.y.as_ptr(),
        z: store.z.as_ptr(),
        vx: store.vx.as_ptr(),
        vy: store.vy.as_ptr(),
        vz: store.vz.as_ptr(),
        internal_energy: store.internal_energy.as_ptr(),
        mass: store.mass.as_ptr(),
        cell: store.cell.as_ptr(),
        rng_key: store.rng_key.as_ptr(),
        alive: store.alive.as_ptr(),
    };
    WpdStatus::Ok
}

#[no_mangle]
pub extern "C" fn wpd_particles_moments(
    sys: *mut WpdParticleSystem,
    moments: *mut WpdConserved,
    cell_mass: *mut f64,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let nc = system.mesh.n_cells;
        if nc > 0 && moments.is_null() {
            return Err(Error::argument("moments output is null"));
        }
        if !system.moments_fresh {
            let ParticleSystem {
                store,
                mesh,
                moments: cached,
                cell_mass: cached_mass,
                moments_fresh,
                ..
            } = system;
            compute_particle_moments(store, mesh, cached, Some(cached_mass))?;
            *moments_fresh = true;
        }
        let out_slice = if nc == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(moments, nc) }
        };
        out_slice.copy_from_slice(&system.moments[..nc]);
        if !cell_mass.is_null() {
            let cmass_slice = if nc == 0 {
                &mut []
            } else {
                unsafe { slice::from_raw_parts_mut(cell_mass, nc) }
            };
            cmass_slice.copy_from_slice(&system.cell_mass[..nc]);
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_refresh_live_mass(
    sys: *mut WpdParticleSystem,
    cell_mass: *mut f64,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let nc = system.mesh.n_cells;
        if nc > 0 && cell_mass.is_null() {
            return Err(Error::argument("cell_mass output is null"));
        }
        let slice = if nc == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(cell_mass, nc) }
        };
        compute_live_mass(&system.store, &system.mesh, &mut system.cell_mass)?;
        slice.copy_from_slice(&system.cell_mass[..nc]);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_heat_flux(
    sys: *mut WpdParticleSystem,
    total: *const WpdConserved,
    q: *mut WpdVec3,
    pi: *mut WpdSymTensor,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let nc = system.mesh.n_cells;
        if nc > 0 && total.is_null() {
            return Err(Error::argument("total state pointer is null"));
        }
        if nc > 0 && q.is_null() {
            return Err(Error::argument("q output is null"));
        }
        let total_slice = if nc == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(total, nc) }
        };
        let q_slice = if nc == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(q, nc) }
        };
        let pi_slice = if pi.is_null() {
            None
        } else if nc == 0 {
            Some(&mut [][..])
        } else {
            Some(unsafe { slice::from_raw_parts_mut(pi, nc) })
        };
        compute_particle_heat_flux(
            &system.store,
            &system.mesh,
            total_slice,
            q_slice,
            pi_slice,
        )
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_last_error(
    sys: *const WpdParticleSystem,
) -> *const c_char {
    if sys.is_null() {
        return b"\0".as_ptr() as *const c_char;
    }
    unsafe { (*sys).last_error_ptr() }
}

#[no_mangle]
pub extern "C" fn wpd_particles_build_migration_batch(
    sys: *mut WpdParticleSystem,
    out: *mut WpdMigrationBatch,
) -> WpdStatus {
    if sys.is_null() || out.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let batch = build_migration_batch(
            &mut system.workspace.outbox,
            system.config.n_ranks,
            system.config.local_rank,
        )?;
        let n_bins = batch.bins.len();
        let n_bytes = batch.bytes.len();
        let total_count = batch.total_count;
        system.cached_migration_batch = Some(batch);
        let cached = system
            .cached_migration_batch
            .as_ref()
            .expect("migration batch cached");
        unsafe {
            *out = WpdMigrationBatch {
                bins: cached.bins.as_ptr(),
                n_bins: n_bins as i32,
                bytes: cached.bytes.as_ptr(),
                n_bytes: n_bytes as i64,
                total_count,
            };
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_apply_migrants(
    sys: *mut WpdParticleSystem,
    step: i32,
    bytes: *const u8,
    n_bytes: i64,
    status: *mut WpdMigrationStatus,
) -> WpdStatus {
    if sys.is_null() {
        return WpdStatus::Argument;
    }
    let result = ffi_ok_or_error(sys, || {
        if n_bytes < 0 {
            return Err(Error::argument(format!(
                "apply_migrants: negative byte count {n_bytes}"
            )));
        }
        if n_bytes > 0 && bytes.is_null() {
            return Err(Error::argument("apply_migrants: bytes pointer is null"));
        }
        let system = unsafe { &mut *sys };
        let slice = if n_bytes == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(bytes, n_bytes as usize) }
        };
        let face_map = system
            .face_map
            .as_ref()
            .ok_or_else(|| Error::state("apply_migrants: processor face map missing"))?;
        apply_migrants(
            slice,
            step,
            &mut system.store,
            &system.mesh,
            &system.patches,
            &system.config,
            &mut system.workspace,
            face_map,
        )?;
        if !status.is_null() {
            let out = unsafe { &mut *status };
            let counters = &system.workspace.counters;
            *out = WpdMigrationStatus {
                has_more: if system.workspace.outbox.is_empty() { 0 } else { 1 },
                migrated_in: counters.n_migrated_in,
                migrated_out: counters.n_migrated_out,
                outbox_count: system.workspace.outbox.len() as i64,
            };
        }
        Ok(())
    });
    result
}

unsafe fn borrow_slice<'a, T>(
    ptr: *const T,
    len: usize,
    name: &str,
) -> crate::Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(Error::argument(format!(
            "null pointer for '{name}' with length {len}"
        )));
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn borrow_slice_mut<'a, T>(
    ptr: *mut T,
    len: usize,
    name: &str,
) -> crate::Result<&'a mut [T]> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err(Error::argument(format!(
            "null pointer for '{name}' with length {len}"
        )));
    }
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

unsafe fn step_view_from_abi<'a>(
    view: &WpdStepView,
    mesh: &crate::mesh::MeshKernel,
) -> crate::Result<StepView<'a>> {
    let nc = mesh.n_cells;
    let nf = mesh.n_faces;
    if view.n_cells != nc as i64 || view.n_faces != nf as i64 {
        return Err(Error::argument(format!(
            "step view sizes ({},{}) do not match mesh ({nc},{nf})",
            view.n_cells, view.n_faces
        )));
    }
    Ok(StepView {
        step: view.step,
        dt: view.dt,
        cell_mode: unsafe { borrow_slice(view.cell_mode, nc, "cell_mode")? },
        beta_cell: unsafe { borrow_slice(view.beta_cell, nc, "beta_cell")? },
        horizon_time: unsafe { borrow_slice(view.horizon_time, nc, "horizon_time")? },
        nu: unsafe { borrow_slice(view.nu, nc, "nu")? },
        alpha_src: unsafe { borrow_slice(view.alpha_src, nc, "alpha_src")? },
        horizon_time_rate: unsafe {
            borrow_slice(view.horizon_time_rate, nc, "horizon_time_rate")?
        },
        horizon_time_grad: unsafe {
            borrow_slice(view.horizon_time_grad as *const Vec3, nc, "horizon_time_grad")?
        },
        total: unsafe { borrow_slice(view.total, nc, "total")? },
        target: unsafe { borrow_slice(view.target, nc, "target")? },
        gradient: unsafe { borrow_slice(view.cell_gradient, nc, "cell_gradient")? },
        parcel_mass_cell: unsafe {
            borrow_slice(view.parcel_mass_cell, nc, "parcel_mass_cell")?
        },
        parcel_mass_target: unsafe {
            borrow_slice(view.parcel_mass_target, nc, "parcel_mass_target")?
        },
        parcel_count_target: unsafe {
            borrow_slice(view.parcel_count_target, nc, "parcel_count_target")?
        },
    })
}

unsafe fn step_buffers_from_abi<'a>(
    buffers: &'a mut WpdStepBuffers,
    mesh: &crate::mesh::MeshKernel,
) -> crate::Result<StepBuffers<'a>> {
    let nc = mesh.n_cells;
    let nf = mesh.n_faces;
    if buffers.n_cells != nc as i64 || buffers.n_faces != nf as i64 {
        return Err(Error::argument(format!(
            "step buffer sizes ({},{}) do not match mesh ({nc},{nf})",
            buffers.n_cells, buffers.n_faces
        )));
    }
    let crossed_mass = unsafe {
        borrow_slice_mut(buffers.crossed_mass, nf, "crossed_mass")?
    };
    let crossed_energy = unsafe {
        borrow_slice_mut(buffers.crossed_energy, nf, "crossed_energy")?
    };
    let crossed_momentum = unsafe {
        borrow_slice_mut(
            buffers.crossed_momentum as *mut Vec3,
            nf,
            "crossed_momentum",
        )?
    };
    let cell_mass = unsafe { borrow_slice_mut(buffers.cell_mass, nc, "cell_mass")? };
    let mass_scale = unsafe { borrow_slice_mut(buffers.mass_scale, nc, "mass_scale")? };
    let moments = unsafe { borrow_slice_mut(buffers.moments, nc, "moments")? };
    let sample_eff = unsafe { borrow_slice_mut(buffers.sample_eff, nc, "sample_eff")? };
    Ok(StepBuffers {
        crossed_mass,
        crossed_energy,
        crossed_momentum,
        cell_mass,
        mass_scale,
        moments,
        sample_eff,
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_begin_step(
    sys: *mut WpdParticleSystem,
    view: *const WpdStepView,
    buffers: *mut WpdStepBuffers,
    out: *mut WpdBeginStatus,
) -> WpdStatus {
    if sys.is_null() || view.is_null() || buffers.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let raw_view = unsafe { &*view };
        let view_borrowed = unsafe { step_view_from_abi(raw_view, &system.mesh)? };
        let mut buffers_borrowed =
            unsafe { step_buffers_from_abi(&mut *buffers, &system.mesh)? };
        let mut status = BeginStatus::default();
        begin_step(system, &view_borrowed, &mut buffers_borrowed, &mut status)?;
        if !out.is_null() {
            unsafe {
                *out = WpdBeginStatus {
                    alive_count: status.alive_count,
                    n_scale: status.n_scale,
                    moments_fresh: status.moments_fresh,
                    outbox_count: status.outbox_count,
                };
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn wpd_particles_end_step(
    sys: *mut WpdParticleSystem,
    view: *const WpdStepView,
    buffers: *mut WpdStepBuffers,
    out: *mut WpdEndStatus,
) -> WpdStatus {
    if sys.is_null() || view.is_null() || buffers.is_null() {
        return WpdStatus::Argument;
    }
    ffi_ok_or_error(sys, || {
        let system = unsafe { &mut *sys };
        let raw_view = unsafe { &*view };
        let view_borrowed = unsafe { step_view_from_abi(raw_view, &system.mesh)? };
        let mut buffers_borrowed =
            unsafe { step_buffers_from_abi(&mut *buffers, &system.mesh)? };
        let mut status = EndStatus::default();
        end_step(system, &view_borrowed, &mut buffers_borrowed, &mut status)?;
        if !out.is_null() {
            unsafe {
                *out = WpdEndStatus {
                    alive_count: status.alive_count,
                    n_scale: status.n_scale,
                    moments_fresh: status.moments_fresh,
                    n_relaxation_sink: status.n_relaxation_sink,
                    n_symmetry_hits: status.n_symmetry_hits,
                    n_diffuse_wall_hits: status.n_diffuse_wall_hits,
                    n_vacuum_escapes: status.n_vacuum_escapes,
                    n_migrated_out: status.n_migrated_out,
                    n_migrated_in: status.n_migrated_in,
                    n_injected: status.n_injected,
                    p_symmetry_impulse: status.p_symmetry_impulse,
                };
            }
        }
        Ok(())
    })
}

// Keep the ABI layout assertions close to the exported types.
const _: () = {
    assert!(std::mem::size_of::<Vec3>() == 24);
    assert!(std::mem::size_of::<Conserved>() == 40);
    assert!(std::mem::size_of::<SymTensor>() == 48);
    assert!(std::mem::size_of::<WpdPatchKernel>() == 64);
    assert!(std::mem::size_of::<RelaxTarget>() == 64);
    assert!(std::mem::size_of::<CellGradient>() == 120);
};
