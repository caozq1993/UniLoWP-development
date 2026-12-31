#ifndef UNILOWP_PARTICLE_API_H
#define UNILOWP_PARTICLE_API_H

#include <stddef.h>
#include <stdint.h>

namespace unilowp
{
namespace capi
{

enum Status {
    UNILOWP_OK = 0,
    UNILOWP_ERR_ARGUMENT = 1,
    UNILOWP_ERR_STATE = 2,
    UNILOWP_ERR_NUMERIC = 3,
    UNILOWP_ERR_ALLOC = 4,
    UNILOWP_ERR_PANIC = 5,
    UNILOWP_ERR_UNIMPLEMENTED = 6
};

enum ParticleAction {
    UNILOWP_ACTION_ESCAPE = 0,
    UNILOWP_ACTION_SPECULAR = 1,
    UNILOWP_ACTION_DIFFUSE = 2,
    UNILOWP_ACTION_PERIODIC = 3
};

enum InfluxLaw {
    UNILOWP_INFLUX_NONE = 0,
    UNILOWP_INFLUX_HALF_MAXWELL_AT_REST = 1,
    UNILOWP_INFLUX_ONE_WAY_DRIFTING = 2
};

struct Vec3 {
    double x, y, z;
};

struct Conserved {
    double rho;
    double mx, my, mz; /* rho * U */
    double rhoE;
};

struct SymTensor {
    double xx, yy, zz, xy, xz, yz;
};

struct MeshDesc {
    int32_t dim;
    int64_t n_cells;
    int64_t n_faces;

    const double*  cell_center;          /* 3*n_cells */
    const double*  cell_volume;          /* n_cells */
    const double*  cell_length;          /* n_cells, sqrt(volume) */
    const int32_t* cell_remote_rank;     /* n_cells, ghost owner rank or -1 */
    const uint8_t* cell_is_ghost;        /* n_cells */

    const int32_t* cell_face_offsets;    /* n_cells+1 */
    const int32_t* cell_faces;           /* last offset entries */

    const int32_t* face_owner;           /* n_faces */
    const int32_t* face_neighbor;        /* n_faces, -1 boundary */
    const int32_t* face_kind;            /* n_faces: 0 internal,1 processor,2 boundary,3 unused */
    const double*  face_center;          /* 3*n_faces */
    const double*  face_normal;          /* 3*n_faces, owner-outward */
    const double*  face_area;            /* n_faces */
    const int32_t* face_patch;           /* n_faces, -1 internal */
    const uint64_t* face_identity;       /* n_faces */

    /* Optional cell sampling simplexes (NULL = not attached). */
    const int32_t* sample_offsets;       /* n_cells+1 */
    const double*  sample_a;             /* 3*n_simplices */
    const double*  sample_b;             /* 3*n_simplices */
    const double*  sample_c;             /* 3*n_simplices */
    const double*  sample_d;             /* 3*n_simplices */
    const double*  sample_cum_weight;    /* n_simplices */
    const uint8_t* cell_direct_triangle; /* n_cells */
};

struct PatchKernel {
    int32_t action;          /* ParticleAction */
    int32_t influx_law;      /* InfluxLaw */
    double  rho;
    double  ux, uy, uz;
    double  temperature;
    double  wall_temperature;
    double  accommodation;
};

struct Config {
    double  gas_r;
    int32_t gas_n_dof;
    double  gas_gamma_override;
    double  gas_prandtl;
    uint64_t seed;
    int32_t ref_parcels_per_cell;
    int32_t max_migration_rounds;
    double  wall_temperature;
    double  wall_accommodation;
    double  reference_temperature;
    double  identity_quantum;          /* cell/face identity quantum (mesh-scaled) */
    int32_t local_rank;
    int32_t n_ranks;
    double  shakhov_q_max;
    double  parcel_cap_factor;
};

struct RelaxTarget {
    double rho;
    double ux, uy, uz;
    double temperature;
    double qx, qy, qz;
};

struct CellGradient {
    Vec3 rho;
    Vec3 t;
    Vec3 u0;
    Vec3 u1;
    Vec3 u2;
};

struct StepView {
    int32_t step;
    double  dt;
    int64_t n_cells;
    int64_t n_faces;

    const uint8_t*  cell_mode;           /* CellMode (0/1) */
    const double*   beta_cell;           /* n_cells */
    const double*   horizon_time;        /* n_cells */
    const double*   nu;                  /* n_cells */
    const double*   alpha_src;           /* n_cells */
    const double*   horizon_time_rate;   /* n_cells */
    const double*   horizon_time_grad;   /* 3*n_cells */
    const Conserved*   total;         /* n_cells */
    const RelaxTarget* target;        /* n_cells */
    const CellGradient* cell_gradient;/* n_cells */
    const double*   parcel_mass_cell;    /* n_cells */
    const double*   parcel_mass_target;  /* n_cells */
    const double*   parcel_count_target; /* n_cells */
};

struct FluxViews {
    const double* crossed_mass;      /* n_faces, borrowed from Rust */
    const double* crossed_energy;    /* n_faces, borrowed from Rust */
    const Vec3* crossed_momentum; /* n_faces, borrowed from Rust */
    int64_t n_faces;
};

struct BeginStatus {
    int64_t alive_count;
    int64_t n_scale;
    int32_t moments_fresh;
    int64_t outbox_count;
};

struct EndStatus {
    int64_t alive_count;
    int64_t n_scale;
    int32_t moments_fresh;
    int64_t n_relaxation_sink;
    int64_t n_symmetry_hits;
    int64_t n_diffuse_wall_hits;
    int64_t n_vacuum_escapes;
    int64_t n_migrated_out;
    int64_t n_migrated_in;
    int64_t n_injected;
    double  p_symmetry_impulse;
    int64_t n_q_cap_batches;
    int64_t n_wgt_zeroed;
    int64_t n_inflow_capped;
};

struct MigrationBin {
    int32_t dest_rank;
    int64_t offset_bytes;
    int64_t count;
};

struct MigrationBatch {
    const MigrationBin* bins;
    int32_t n_bins;
    const uint8_t* bytes;
    int64_t n_bytes;
    int64_t total_count;
};

struct MigrationStatus {
    int32_t has_more;
    int64_t migrated_in;
    int64_t migrated_out;
    int64_t outbox_count;
};

struct ParticleSystem;

struct SoaImportView {
    int64_t n;
    const double* x;
    const double* y;
    const double* z;
    const double* vx;
    const double* vy;
    const double* vz;
    const double* internal_energy;
    const double* mass;
    const int32_t* cell;
    const uint64_t* rng_key;
    const uint8_t* alive;
};

struct SoaExportView {
    int64_t n;
    int64_t capacity;
    int64_t alive_count;

    const double* x;
    const double* y;
    const double* z;
    const double* vx;
    const double* vy;
    const double* vz;
    const double* internal_energy;
    const double* mass;
    const int32_t* cell;
    const uint64_t* rng_key;
    const uint8_t* alive;
};

} // namespace capi
} // namespace unilowp

extern "C"
{

unilowp::capi::ParticleSystem* unilowp_particles_create(
    const unilowp::capi::MeshDesc*    mesh,
    const unilowp::capi::PatchKernel* patches,
    int32_t               n_patches,
    const unilowp::capi::Config*      config,
    unilowp::capi::Status*            status
);

void unilowp_particles_destroy(unilowp::capi::ParticleSystem* sys);

unilowp::capi::Status unilowp_particles_skip_initial_sample(unilowp::capi::ParticleSystem* sys);

int64_t unilowp_particles_particle_count(const unilowp::capi::ParticleSystem* sys);

unilowp::capi::Status unilowp_particles_import_soa(
    unilowp::capi::ParticleSystem* sys,
    const unilowp::capi::SoaImportView* view
);

unilowp::capi::Status unilowp_particles_export_soa(
    const unilowp::capi::ParticleSystem* sys,
    unilowp::capi::SoaExportView* out
);

unilowp::capi::Status unilowp_particles_moments(
    unilowp::capi::ParticleSystem* sys,
    unilowp::capi::Conserved* moments,       /* n_cells */
    double* cell_mass            /* n_cells, optional */
);

unilowp::capi::Status unilowp_particles_refresh_live_mass(
    unilowp::capi::ParticleSystem* sys,
    double* cell_mass            /* n_cells, optional */
);

unilowp::capi::Status unilowp_particles_flux_views(
    unilowp::capi::ParticleSystem* sys,
    unilowp::capi::FluxViews* out
);

unilowp::capi::Status unilowp_particles_heat_flux(
    unilowp::capi::ParticleSystem* sys,
    const unilowp::capi::Conserved* total,   /* n_cells, start-of-step total state */
    unilowp::capi::Vec3* q,                  /* n_cells */
    unilowp::capi::SymTensor* pi             /* n_cells, optional */
);

const char* unilowp_particles_last_error(const unilowp::capi::ParticleSystem* sys);

unilowp::capi::Status unilowp_particles_begin_step(
    unilowp::capi::ParticleSystem* sys,
    const unilowp::capi::StepView* view,
    unilowp::capi::BeginStatus* out_status
);

unilowp::capi::Status unilowp_particles_end_step(
    unilowp::capi::ParticleSystem* sys,
    const unilowp::capi::StepView* view,
    unilowp::capi::EndStatus* out_status
);

unilowp::capi::Status unilowp_particles_build_migration_batch(
    unilowp::capi::ParticleSystem* sys,
    unilowp::capi::MigrationBatch* out
);

unilowp::capi::Status unilowp_particles_apply_migrants(
    unilowp::capi::ParticleSystem* sys,
    int32_t step,
    const uint8_t* bytes,
    int64_t n_bytes,
    unilowp::capi::MigrationStatus* out_status
);

}

#endif
