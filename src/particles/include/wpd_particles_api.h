#ifndef WPD_PARTICLES_API_H
#define WPD_PARTICLES_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WPD_PARTICLES_ABI_VERSION 2u

typedef enum WpdStatus {
    WPD_OK = 0,
    WPD_ERR_ARGUMENT = 1,
    WPD_ERR_STATE = 2,
    WPD_ERR_NUMERIC = 3,
    WPD_ERR_ALLOC = 4,
    WPD_ERR_PANIC = 5,
    WPD_ERR_UNIMPLEMENTED = 6
} WpdStatus;

typedef enum WpdParticleAction {
    WPD_ACTION_ESCAPE = 0,
    WPD_ACTION_SPECULAR = 1,
    WPD_ACTION_DIFFUSE = 2,
    WPD_ACTION_PERIODIC = 3
} WpdParticleAction;

typedef enum WpdInfluxLaw {
    WPD_INFLUX_NONE = 0,
    WPD_INFLUX_HALF_MAXWELL_AT_REST = 1,
    WPD_INFLUX_ONE_WAY_DRIFTING = 2
} WpdInfluxLaw;

typedef struct WpdVec3 {
    double x, y, z;
} WpdVec3;

typedef struct WpdConserved {
    double rho;
    double mx, my, mz; /* rho * U */
    double rhoE;
} WpdConserved;

typedef struct WpdSymTensor {
    double xx, yy, zz, xy, xz, yz;
} WpdSymTensor;

typedef struct WpdMeshDesc {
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
} WpdMeshDesc;

typedef struct WpdPatchKernel {
    int32_t action;          /* WpdParticleAction */
    int32_t influx_law;      /* WpdInfluxLaw */
    double  rho;
    double  ux, uy, uz;
    double  temperature;
    double  wall_temperature;
    double  accommodation;
} WpdPatchKernel;

typedef struct WpdConfig {
    double  gas_r;
    int32_t gas_n_dof;
    double  gas_gamma_override;
    double  gas_prandtl;
    uint64_t seed;
    int32_t ref_parcels_per_cell;
    int32_t max_migration_rounds;
    int32_t num_threads;
    double  wall_temperature;
    double  wall_accommodation;
    double  reference_temperature;
    double  identity_quantum;          /* cell/face identity quantum (mesh-scaled) */
    int32_t local_rank;
    int32_t n_ranks;
} WpdConfig;

typedef struct WpdRelaxTarget {
    double rho;
    double ux, uy, uz;
    double temperature;
    double qx, qy, qz;
} WpdRelaxTarget;

typedef struct WpdCellGradient {
    WpdVec3 rho;
    WpdVec3 t;
    WpdVec3 u0;
    WpdVec3 u1;
    WpdVec3 u2;
} WpdCellGradient;

typedef struct WpdStepView {
    int32_t step;
    double  dt;
    int64_t n_cells;
    int64_t n_faces;

    const uint8_t*  cell_mode;           /* WpdCellMode (0/1) */
    const double*   beta_cell;           /* n_cells */
    const double*   horizon_time;        /* n_cells */
    const double*   nu;                  /* n_cells */
    const double*   alpha_src;           /* n_cells */
    const double*   horizon_time_rate;   /* n_cells */
    const double*   horizon_time_grad;   /* 3*n_cells */
    const WpdConserved*   total;         /* n_cells */
    const WpdRelaxTarget* target;        /* n_cells */
    const WpdCellGradient* cell_gradient;/* n_cells */
    const double*   parcel_mass_cell;    /* n_cells */
    const double*   parcel_mass_target;  /* n_cells */
    const double*   parcel_count_target; /* n_cells */
} WpdStepView;

typedef struct WpdStepBuffers {
    int64_t n_cells;
    int64_t n_faces;
    double* crossed_mass;        /* n_faces */
    double* crossed_energy;      /* n_faces */
    WpdVec3* crossed_momentum;   /* n_faces */
    double* cell_mass;           /* n_cells */
    double* mass_scale;          /* n_cells */
    WpdConserved* moments;       /* n_cells */
    double* sample_eff;          /* n_cells: (sum m)^2 / sum m^2 */
} WpdStepBuffers;

typedef struct WpdBeginStatus {
    int64_t alive_count;
    int64_t n_scale;
    int32_t moments_fresh;
    int64_t outbox_count;
} WpdBeginStatus;

typedef struct WpdEndStatus {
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
} WpdEndStatus;

typedef struct WpdMigrationBin {
    int32_t dest_rank;
    int64_t offset_bytes;
    int64_t count;
} WpdMigrationBin;

typedef struct WpdMigrationBatch {
    const WpdMigrationBin* bins;
    int32_t n_bins;
    const uint8_t* bytes;
    int64_t n_bytes;
    int64_t total_count;
} WpdMigrationBatch;

typedef struct WpdMigrationStatus {
    int32_t has_more;
    int64_t migrated_in;
    int64_t migrated_out;
    int64_t outbox_count;
} WpdMigrationStatus;

typedef struct WpdParticleSystem WpdParticleSystem;

typedef struct WpdSoaImportView {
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
} WpdSoaImportView;

typedef struct WpdSoaExportView {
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
} WpdSoaExportView;

uint32_t wpd_particles_abi_version(void);

WpdParticleSystem* wpd_particles_create(
    const WpdMeshDesc*    mesh,
    const WpdPatchKernel* patches,
    int32_t               n_patches,
    const WpdConfig*      config,
    WpdStatus*            status
);

void wpd_particles_destroy(WpdParticleSystem* sys);

WpdStatus wpd_particles_skip_initial_sample(WpdParticleSystem* sys);

int64_t wpd_particles_particle_count(const WpdParticleSystem* sys);

WpdStatus wpd_particles_import_soa(
    WpdParticleSystem* sys,
    const WpdSoaImportView* view
);

WpdStatus wpd_particles_export_soa(
    const WpdParticleSystem* sys,
    WpdSoaExportView* out
);

WpdStatus wpd_particles_moments(
    WpdParticleSystem* sys,
    WpdConserved* moments,       /* n_cells */
    double* cell_mass            /* n_cells, optional */
);

WpdStatus wpd_particles_refresh_live_mass(
    WpdParticleSystem* sys,
    double* cell_mass            /* n_cells */
);

WpdStatus wpd_particles_heat_flux(
    WpdParticleSystem* sys,
    const WpdConserved* total,   /* n_cells, start-of-step total state */
    WpdVec3* q,                  /* n_cells */
    WpdSymTensor* pi             /* n_cells, optional */
);

const char* wpd_particles_last_error(const WpdParticleSystem* sys);

WpdStatus wpd_particles_begin_step(
    WpdParticleSystem* sys,
    const WpdStepView* view,
    WpdStepBuffers* buffers,
    WpdBeginStatus* out_status
);

WpdStatus wpd_particles_end_step(
    WpdParticleSystem* sys,
    const WpdStepView* view,
    WpdStepBuffers* buffers,
    WpdEndStatus* out_status
);

WpdStatus wpd_particles_build_migration_batch(
    WpdParticleSystem* sys,
    WpdMigrationBatch* out
);

WpdStatus wpd_particles_apply_migrants(
    WpdParticleSystem* sys,
    int32_t step,
    const uint8_t* bytes,
    int64_t n_bytes,
    WpdMigrationStatus* out_status
);

#ifdef __cplusplus
}
#endif

#endif
