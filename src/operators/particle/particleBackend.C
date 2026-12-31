#include "operators/particle/particleBackend.H"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>

#include "core/logging.H"
#include "core/meshTools.H"
#include "numerics/boundaryClosure.H"

namespace unilowp
{

namespace
{

static_assert(sizeof(CellMode) == 1, "CellMode must be byte-sized");
static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 layout");
static_assert(sizeof(ConservedState) == sizeof(capi::Conserved), "ConservedState layout");
static_assert(sizeof(SymTensor) == sizeof(capi::SymTensor), "SymTensor layout");
static_assert(sizeof(CellGradient) == sizeof(capi::CellGradient), "CellGradient layout");
static_assert(sizeof(Vec3) == sizeof(capi::Vec3) && alignof(Vec3) == alignof(capi::Vec3), "Vec3 ABI layout");
static_assert(offsetof(Vec3, x) == offsetof(capi::Vec3, x)
    && offsetof(Vec3, y) == offsetof(capi::Vec3, y)
    && offsetof(Vec3, z) == offsetof(capi::Vec3, z), "Vec3 field offsets");
static_assert(alignof(ConservedState) == alignof(capi::Conserved), "ConservedState alignment");
static_assert(offsetof(ConservedState, rho) == offsetof(capi::Conserved, rho)
    && offsetof(ConservedState, rhoU) == offsetof(capi::Conserved, mx)
    && offsetof(ConservedState, rhoE) == offsetof(capi::Conserved, rhoE), "ConservedState field offsets");

inline void pushVec3(std::vector<double>& out, const Vec3& v)
{
    out.push_back(static_cast<double>(v.x));
    out.push_back(static_cast<double>(v.y));
    out.push_back(static_cast<double>(v.z));
}

inline int32_t actionCode(const ParticleAction action)
{
    switch (action)
    {
    case ParticleAction::escape:   return capi::UNILOWP_ACTION_ESCAPE;
    case ParticleAction::specular: return capi::UNILOWP_ACTION_SPECULAR;
    case ParticleAction::diffuse:  return capi::UNILOWP_ACTION_DIFFUSE;
    case ParticleAction::periodic: return capi::UNILOWP_ACTION_PERIODIC;
    }
    return capi::UNILOWP_ACTION_ESCAPE;
}

inline int32_t influxCode(const InfluxLaw law)
{
    switch (law)
    {
    case InfluxLaw::none:             return capi::UNILOWP_INFLUX_NONE;
    case InfluxLaw::halfMaxwellAtRest:return capi::UNILOWP_INFLUX_HALF_MAXWELL_AT_REST;
    case InfluxLaw::oneWayDrifting:    return capi::UNILOWP_INFLUX_ONE_WAY_DRIFTING;
    }
    return capi::UNILOWP_INFLUX_NONE;
}

constexpr std::size_t MIGRATION_CHUNK_BYTES = 64u * 1024u * 1024u;
//- Watchdog floor for auto migration rounds (max(AUTO_MIGRATION_ROUNDS_MIN, nRanks));
//- loop exits normally only when global outbox is exactly empty.
constexpr int AUTO_MIGRATION_ROUNDS_MIN = 50;
//- MPI point-to-point tags for cross-rank parcel byte counts and payloads.
constexpr int MIGRATION_BYTES_TAG = 7401;
constexpr int MIGRATION_DATA_TAG = 7402;

} // namespace

ParticleBackend::ParticleBackend
(
    Mesh&                       meshIn,
    const CaseConfig&                propsIn,
    const GasModel&             gasIn,
    ParticlePopulation&         particlePopulationIn,
    ParticleWorkspace&          particleWorkspaceIn
)
    : mesh(meshIn),
      props(propsIn),
      gas(gasIn),
      pop(particlePopulationIn),
      workspace(particleWorkspaceIn)
{
    initStatus = createSystem();
    if (initStatus == PETSC_SUCCESS)
    {
        initStatus = bindFluxViews();
    }
    if (initStatus == PETSC_SUCCESS)
    {
        buildMigrationNeighbors();
        if (pop.aliveCount > 0 || !pop.alive.empty())
        {
            const PetscErrorCode ierr = importPopulation();
            if (ierr != PETSC_SUCCESS)
            {
                initStatus = ierr;
            }
            else
            {
                skipInitialSample();
            }
        }
        LOG
        (
            1,
            "[particle-backend] Rust particle subsystem ready (local population=%lld)",
            static_cast<long long>(particleCount())
        );
    }
}

ParticleBackend::~ParticleBackend()
{
    if (sys != nullptr)
    {
        unilowp_particles_destroy(sys);
        sys = nullptr;
    }
}

PetscErrorCode ParticleBackend::checkStatus
(
    const capi::Status status,
    const char*     where
) const
{
    if (status == capi::UNILOWP_OK)
    {
        return PETSC_SUCCESS;
    }
    const char* message = "unknown error";
    if (sys != nullptr)
    {
        const char* text = unilowp_particles_last_error(sys);
        if (text != nullptr && *text != '\0')
        {
            message = text;
        }
    }
    SETERRQ
    (
        mesh.comm,
        PETSC_ERR_LIB,
        "ParticleBackend::%s failed (status=%d): %s",
        where,
        static_cast<int>(status),
        message
    );
}

PetscErrorCode ParticleBackend::bindFluxViews()
{
    capi::FluxViews views{};
    PetscCall(checkStatus(unilowp_particles_flux_views(sys, &views), "flux_views"));
    if (views.n_faces != static_cast<int64_t>(mesh.nFaces)
        || (views.n_faces > 0
            && (views.crossed_mass == nullptr
                || views.crossed_energy == nullptr
                || views.crossed_momentum == nullptr)))
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "bindFluxViews: invalid Rust flux view");
    }
    workspace.crossedMass = views.crossed_mass;
    workspace.crossedEnergy = views.crossed_energy;
    workspace.crossedMomentum = reinterpret_cast<const Vec3*>(views.crossed_momentum);
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleBackend::createSystem()
{
    const PetscInt nc = mesh.nCells;
    const PetscInt nf = mesh.nFaces;

    std::vector<double> cellCenter;
    cellCenter.reserve(3 * static_cast<std::size_t>(nc));
    std::vector<double> cellVolume(static_cast<std::size_t>(nc));
    std::vector<double> cellLength(static_cast<std::size_t>(nc));
    std::vector<double> faceCenter;
    faceCenter.reserve(3 * static_cast<std::size_t>(nf));
    std::vector<double> faceNormal;
    faceNormal.reserve(3 * static_cast<std::size_t>(nf));
    std::vector<double> faceArea(static_cast<std::size_t>(nf));
    std::vector<int32_t> cellRemoteRank(static_cast<std::size_t>(nc));
    std::vector<uint8_t> cellIsGhost(static_cast<std::size_t>(nc));
    std::vector<int32_t> cellFaceOffsets(static_cast<std::size_t>(nc) + 1);
    std::vector<int32_t> cellFaces(mesh.cellFaceList.size());
    std::vector<int32_t> faceOwner(static_cast<std::size_t>(nf));
    std::vector<int32_t> faceNeighbor(static_cast<std::size_t>(nf));
    std::vector<int32_t> faceKind(static_cast<std::size_t>(nf));
    std::vector<int32_t> facePatch(static_cast<std::size_t>(nf));
    std::vector<uint64_t> faceIdentity(static_cast<std::size_t>(nf));

    for (PetscInt c = 0; c < nc; ++c)
    {
        const std::size_t ci = static_cast<std::size_t>(c);
        pushVec3(cellCenter, mesh.cellCenter[c]);
        cellVolume[ci] = static_cast<double>(mesh.cellVolume[c]);
        cellLength[ci] = static_cast<double>(mesh.cellLength[c]);
        cellRemoteRank[ci] = static_cast<int32_t>(mesh.cellRemoteRank[c]);
        cellIsGhost[ci] = static_cast<uint8_t>(mesh.cellIsGhost[c] ? 1 : 0);
        cellFaceOffsets[ci] = static_cast<int32_t>(mesh.cellFaceOffsets[c]);
    }
    cellFaceOffsets[nc] = static_cast<int32_t>(mesh.cellFaceList.size());
    for (std::size_t i = 0; i < mesh.cellFaceList.size(); ++i)
    {
        cellFaces[i] = static_cast<int32_t>(mesh.cellFaceList[i]);
    }
    for (PetscInt f = 0; f < nf; ++f)
    {
        const std::size_t fi = static_cast<std::size_t>(f);
        pushVec3(faceCenter, mesh.faceCenter[f]);
        pushVec3(faceNormal, mesh.faceNormal[f]);
        faceArea[fi] = static_cast<double>(mesh.faceArea[f]);
        faceOwner[fi] = static_cast<int32_t>(mesh.faceOwner[f]);
        faceNeighbor[fi] = static_cast<int32_t>(mesh.faceNeighbor[f]);
        faceKind[fi] = static_cast<int32_t>(mesh.faceKind[f]);
        facePatch[fi] = static_cast<int32_t>(mesh.facePatch[f]);
        faceIdentity[fi] = faceIdentity64(mesh.faceCenter[f]);
    }

    // Cell sampling simplex decomposition for the Rust sampleCellPoint.
    std::vector<int32_t> sampleOffsets(static_cast<std::size_t>(nc) + 1);
    std::vector<double> sampleA, sampleB, sampleC, sampleD, sampleCum;
    std::vector<uint8_t> directTriangle(static_cast<std::size_t>(nc), 0);
    const auto& simplexes = mesh.particleSampleSimplexes();
    for (PetscInt c = 0; c < nc; ++c)
    {
        const std::size_t ci = static_cast<std::size_t>(c);
        sampleOffsets[ci] = static_cast<int32_t>(sampleCum.size());
        const auto& cellVerts = mesh.cellVertexCache[ci];
        if (mesh.dim == 2 && cellVerts.size() == 3)
        {
            directTriangle[ci] = 1;
            pushVec3(sampleA, mesh.vertices[cellVerts[0]]);
            pushVec3(sampleB, mesh.vertices[cellVerts[1]]);
            pushVec3(sampleC, mesh.vertices[cellVerts[2]]);
            pushVec3(sampleD, Vec3(0, 0, 0));
            sampleCum.push_back(1.0);
            continue;
        }
        for (const CellSampleSimplex& s : simplexes[ci])
        {
            pushVec3(sampleA, mesh.cellCenter[c]);
            pushVec3(sampleB, mesh.vertices[s.v0]);
            pushVec3(sampleC, mesh.vertices[s.v1]);
            pushVec3(sampleD, mesh.dim >= 3 ? mesh.vertices[s.v2] : Vec3(0, 0, 0));
            sampleCum.push_back(static_cast<double>(s.cumWeight));
        }
    }
    sampleOffsets[nc] = static_cast<int32_t>(sampleCum.size());

    // Patch kernel table.
    std::vector<capi::PatchKernel> patches(mesh.patches.size());
    for (std::size_t p = 0; p < mesh.patches.size(); ++p)
    {
        const MeshPatch& mp = mesh.patches[p];
        //- RunLoop constructs the backend before BoundaryConditionSet is
        //- initialized; the per-patch BC derives purely from MeshPatch.
        const BoundaryCondition bc(mp);
        capi::PatchKernel& out = patches[p];
        std::memset(&out, 0, sizeof(out));
        out.action = actionCode(bc.particleAction());
        out.influx_law = influxCode(bc.influxLaw());
        out.rho = static_cast<double>(mp.rho);
        out.ux = static_cast<double>(mp.U.x);
        out.uy = static_cast<double>(mp.U.y);
        out.uz = static_cast<double>(mp.U.z);
        out.temperature = static_cast<double>(mp.T);
        out.wall_temperature = static_cast<double>(mp.wallT);
        out.accommodation = static_cast<double>(mp.accommodation);
    }

    //- Periodic transport re-enters the opposite face of the same cell, which
    //- is physically equivalent only for a one-cell-thick periodic direction.
    const int32_t periodicAction = actionCode(ParticleAction::periodic);
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt p = mesh.facePatch[f];
        if (p < 0 || static_cast<std::size_t>(p) >= patches.size()) continue;
        if (patches[p].action != periodicAction) continue;

        const PetscInt o = mesh.faceOwner[f];
        const Vec3 nF = mesh.outwardNormal(o, f);
        PetscInt opp = -1;
        Real bestDot = std::numeric_limits<Real>::max();
        for (PetscInt j = 0; j < mesh.faceCount(o); ++j)
        {
            const PetscInt fk = mesh.faceAt(o, j);
            if (fk == f) continue;
            const Real dot = mesh.outwardNormal(o, fk) & nF;
            if (dot < bestDot)
            {
                bestDot = dot;
                opp = fk;
            }
        }

        const PetscInt oppPatch = (opp >= 0) ? mesh.facePatch[opp] : -1;
        const bool validPair =
            opp >= 0
            && mesh.faceKind[opp] == FaceKind::boundary
            && mesh.faceNeighbor[opp] < 0
            && mesh.faceOwner[opp] == o
            && oppPatch >= 0
            && static_cast<std::size_t>(oppPatch) < patches.size()
            && patches[oppPatch].action == periodicAction
            && bestDot < -0.99;
        PetscCheck
        (
            validPair,
            mesh.comm,
            PETSC_ERR_ARG_WRONG,
            "periodic boundary contract violated at cell %d face %d (patch '%s'): "
            "the periodic direction must be one cell layer thick and the "
            "opposite face must be an anti-parallel periodic boundary face",
            static_cast<int>(o),
            static_cast<int>(f),
            mesh.patches[p].name.c_str()
        );
    }

    int r = 0;
    int nRanks = 1;
    PetscCallMPI(MPI_Comm_rank(mesh.comm, &r));
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nRanks));
    capi::Config cfg{};
    cfg.gas_r = static_cast<double>(gas.R);
    cfg.gas_n_dof = static_cast<int32_t>(gas.nDOF);
    cfg.gas_gamma_override = static_cast<double>(gas.gammaOverride);
    cfg.gas_prandtl = static_cast<double>(gas.prandtl);
    cfg.seed = static_cast<uint64_t>(props.seed);
    cfg.ref_parcels_per_cell = static_cast<int32_t>(props.refParcelsPerCell);
    cfg.max_migration_rounds = static_cast<int32_t>(props.maxMigrationRounds);
    cfg.wall_temperature = static_cast<double>(props.wallT);
    cfg.wall_accommodation = static_cast<double>(props.wallAccommodation);
    cfg.reference_temperature = static_cast<double>(props.referenceTemperature);
    cfg.identity_quantum = static_cast<double>(identityQuantum());
    cfg.local_rank = static_cast<int32_t>(r);
    cfg.n_ranks = static_cast<int32_t>(nRanks);
    cfg.shakhov_q_max = static_cast<double>(props.shakhovQMax);
    cfg.parcel_cap_factor = static_cast<double>(props.parcelCapFactor);

    capi::MeshDesc desc{};
    desc.dim = static_cast<int32_t>(mesh.dim);
    desc.n_cells = nc;
    desc.n_faces = nf;
    desc.cell_center = cellCenter.empty() ? nullptr : cellCenter.data();
    desc.cell_volume = cellVolume.empty() ? nullptr : cellVolume.data();
    desc.cell_length = cellLength.empty() ? nullptr : cellLength.data();
    desc.cell_remote_rank = cellRemoteRank.empty() ? nullptr : cellRemoteRank.data();
    desc.cell_is_ghost = cellIsGhost.empty() ? nullptr : cellIsGhost.data();
    desc.cell_face_offsets = cellFaceOffsets.empty() ? nullptr : cellFaceOffsets.data();
    desc.cell_faces = cellFaces.empty() ? nullptr : cellFaces.data();
    desc.face_owner = faceOwner.empty() ? nullptr : faceOwner.data();
    desc.face_neighbor = faceNeighbor.empty() ? nullptr : faceNeighbor.data();
    desc.face_kind = faceKind.empty() ? nullptr : faceKind.data();
    desc.face_center = faceCenter.empty() ? nullptr : faceCenter.data();
    desc.face_normal = faceNormal.empty() ? nullptr : faceNormal.data();
    desc.face_area = faceArea.empty() ? nullptr : faceArea.data();
    desc.face_patch = facePatch.empty() ? nullptr : facePatch.data();
    desc.face_identity = faceIdentity.empty() ? nullptr : faceIdentity.data();
    desc.sample_offsets = sampleOffsets.empty() ? nullptr : sampleOffsets.data();
    desc.sample_a = sampleA.empty() ? nullptr : sampleA.data();
    desc.sample_b = sampleB.empty() ? nullptr : sampleB.data();
    desc.sample_c = sampleC.empty() ? nullptr : sampleC.data();
    desc.sample_d = sampleD.empty() ? nullptr : sampleD.data();
    desc.sample_cum_weight = sampleCum.empty() ? nullptr : sampleCum.data();
    desc.cell_direct_triangle = directTriangle.empty() ? nullptr : directTriangle.data();

    capi::Status status = capi::UNILOWP_OK;
    sys = unilowp_particles_create
    (
        &desc,
        patches.empty() ? nullptr : patches.data(),
        static_cast<int32_t>(patches.size()),
        &cfg,
        &status
    );
    if (sys == nullptr || status != capi::UNILOWP_OK)
    {
        LOG
        (
            1,
            "[particle-backend] create failed: status=%d",
            static_cast<int>(status)
        );
        if (status == capi::UNILOWP_OK)
        {
            status = capi::UNILOWP_ERR_ARGUMENT;
        }
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "unilowp_particles_create failed (status=%d)", static_cast<int>(status));
    }
    targetAbi.assign(static_cast<std::size_t>(nc), capi::RelaxTarget{});
    return PETSC_SUCCESS;
}

void ParticleBackend::buildMigrationNeighbors()
{
    migrationNeighbors.clear();
    int rank = 0;
    if (MPI_Comm_rank(mesh.comm, &rank) != MPI_SUCCESS)
    {
        rank = 0;
    }
    std::set<int> unique;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const int remote = static_cast<int>(mesh.cellRemoteRank[c]);
        if (remote >= 0 && remote != rank)
        {
            unique.insert(remote);
        }
    }
    migrationNeighbors.assign(unique.begin(), unique.end());
    const std::size_t n = migrationNeighbors.size();
    migrationSendBytes.assign(n, 0);
    migrationReceiveBytes.assign(n, 0);
    migrationSendOffsets.assign(n, 0);
    migrationReceiveOffsets.assign(n, 0);
}

PetscErrorCode ParticleBackend::importPopulation()
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    const std::size_t n = pop.alive.size();
    std::vector<int32_t> cell32(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        cell32[i] = static_cast<int32_t>(pop.cell[i]);
    }
    capi::SoaImportView view{};
    view.n = static_cast<int64_t>(n);
    view.x = pop.x.empty() ? nullptr : pop.x.data();
    view.y = pop.y.empty() ? nullptr : pop.y.data();
    view.z = pop.z.empty() ? nullptr : pop.z.data();
    view.vx = pop.vx.empty() ? nullptr : pop.vx.data();
    view.vy = pop.vy.empty() ? nullptr : pop.vy.data();
    view.vz = pop.vz.empty() ? nullptr : pop.vz.data();
    view.internal_energy = pop.internalEnergy.empty() ? nullptr : pop.internalEnergy.data();
    view.mass = pop.mass.empty() ? nullptr : pop.mass.data();
    view.cell = cell32.empty() ? nullptr : cell32.data();
    view.rng_key = pop.rngKey.empty() ? nullptr : pop.rngKey.data();
    view.alive = pop.alive.empty() ? nullptr : pop.alive.data();
    const capi::Status status = unilowp_particles_import_soa(sys, &view);
    return checkStatus(status, "import_soa");
}

PetscErrorCode ParticleBackend::exportPopulation()
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    capi::SoaExportView view{};
    const capi::Status status = unilowp_particles_export_soa(sys, &view);
    if (status != capi::UNILOWP_OK)
    {
        return checkStatus(status, "export_soa");
    }
    const std::size_t n = static_cast<std::size_t>(view.n);
    if (n == 0)
    {
        pop.x.clear();
        pop.y.clear();
        pop.z.clear();
        pop.vx.clear();
        pop.vy.clear();
        pop.vz.clear();
        pop.internalEnergy.clear();
        pop.mass.clear();
        pop.cell.clear();
        pop.rngKey.clear();
        pop.alive.clear();
        pop.aliveCount = 0;
        return PETSC_SUCCESS;
    }
    pop.x.assign(view.x, view.x + n);
    pop.y.assign(view.y, view.y + n);
    pop.z.assign(view.z, view.z + n);
    pop.vx.assign(view.vx, view.vx + n);
    pop.vy.assign(view.vy, view.vy + n);
    pop.vz.assign(view.vz, view.vz + n);
    pop.internalEnergy.assign(view.internal_energy, view.internal_energy + n);
    pop.mass.assign(view.mass, view.mass + n);
    pop.cell.resize(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        pop.cell[i] = static_cast<PetscInt>(view.cell[i]);
    }
    pop.rngKey.assign(view.rng_key, view.rng_key + n);
    pop.alive.assign(view.alive, view.alive + n);
    pop.aliveCount = static_cast<PetscInt>(view.alive_count);
    return PETSC_SUCCESS;
}

PetscInt ParticleBackend::particleCount() const
{
    if (sys == nullptr)
    {
        return 0;
    }
    return static_cast<PetscInt>(unilowp_particles_particle_count(sys));
}

void ParticleBackend::skipInitialSample()
{
    if (sys == nullptr)
    {
        return;
    }
    const capi::Status status = unilowp_particles_skip_initial_sample(sys);
    if (status != capi::UNILOWP_OK)
    {
        LOG
        (
            1,
            "[particle-backend] skip_initial_sample failed (status=%d): %s",
            static_cast<int>(status),
            unilowp_particles_last_error(sys)
        );
    }
}

PetscErrorCode ParticleBackend::particleMoments
(
    std::vector<ConservedState>& wp
)
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    const std::size_t nc = static_cast<std::size_t>(mesh.nCells);
    if (wp.size() < nc)
    {
        wp.resize(nc);
    }
    const capi::Status status = unilowp_particles_moments
    (
        sys,
        reinterpret_cast<capi::Conserved*>(wp.data()),
        nullptr
    );
    return checkStatus(status, "particle_moments");
}

PetscErrorCode ParticleBackend::particleHeatFlux
(
    const std::vector<ConservedState>& total,
    std::vector<Vec3>&                 q,
    std::vector<SymTensor>*            pi
)
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    const std::size_t nc = static_cast<std::size_t>(mesh.nCells);
    if (total.size() < nc)
    {
        SETERRQ(mesh.comm, PETSC_ERR_ARG_WRONGSTATE, "particleHeatFlux: total too short");
    }
    if (q.size() < nc)
    {
        q.resize(nc);
    }
    capi::SymTensor* piPtr = nullptr;
    if (pi != nullptr)
    {
        if (pi->size() < nc)
        {
            pi->resize(nc);
        }
        piPtr = reinterpret_cast<capi::SymTensor*>(pi->data());
    }
    const capi::Status status = unilowp_particles_heat_flux
    (
        sys,
        reinterpret_cast<const capi::Conserved*>(total.data()),
        reinterpret_cast<capi::Vec3*>(q.data()),
        piPtr
    );
    return checkStatus(status, "particle_heat_flux");
}

void ParticleBackend::fillStepView
(
    const Real dt,
    const PetscInt step,
    const StepFrame& stepFrame,
    capi::StepView& view
)
{
    const std::size_t nc = static_cast<std::size_t>(mesh.nCells);
    const std::size_t nf = static_cast<std::size_t>(mesh.nFaces);
    targetAbi.resize(nc);
    for (std::size_t c = 0; c < nc; ++c)
    {
        const RelaxTarget& src = (*stepFrame.target)[c];
        capi::RelaxTarget& dst = targetAbi[c];
        dst.rho = static_cast<double>(src.rho);
        dst.ux = static_cast<double>(src.U.x);
        dst.uy = static_cast<double>(src.U.y);
        dst.uz = static_cast<double>(src.U.z);
        dst.temperature = static_cast<double>(src.T);
        dst.qx = static_cast<double>(src.q.x);
        dst.qy = static_cast<double>(src.q.y);
        dst.qz = static_cast<double>(src.q.z);
    }

    const KineticHorizon& horizon = stepFrame.kinetic->horizon;
    view = capi::StepView{};
    view.step = static_cast<int32_t>(step);
    view.dt = static_cast<double>(dt);
    view.n_cells = static_cast<int64_t>(nc);
    view.n_faces = static_cast<int64_t>(nf);
    view.cell_mode = reinterpret_cast<const uint8_t*>(stepFrame.cellMode->data());
    view.beta_cell = reinterpret_cast<const double*>(horizon.betaCellField().data());
    view.horizon_time = reinterpret_cast<const double*>(horizon.horizonTimeField().data());
    view.nu = reinterpret_cast<const double*>(stepFrame.kinetic->nu.data());
    view.alpha_src = reinterpret_cast<const double*>(stepFrame.alphaSrc->data());
    view.horizon_time_rate =
        reinterpret_cast<const double*>(stepFrame.horizonTimeRate->data());
    view.horizon_time_grad =
        reinterpret_cast<const double*>(stepFrame.horizonTimeGrad->data());
    view.total = reinterpret_cast<const capi::Conserved*>(stepFrame.total->data());
    view.target = targetAbi.data();
    view.cell_gradient =
        reinterpret_cast<const capi::CellGradient*>(stepFrame.cellGradients->data());
    view.parcel_mass_cell =
        reinterpret_cast<const double*>(stepFrame.parcelMassCell->data());
    view.parcel_mass_target =
        reinterpret_cast<const double*>(stepFrame.parcelMassCap->data());
    view.parcel_count_target =
        reinterpret_cast<const double*>(stepFrame.parcelCountTarget->data());

}

PetscErrorCode ParticleBackend::migrateParticles(const PetscInt step)
{
    int nRanks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nRanks));
    if (nRanks == 1)
    {
        // No rank boundary can exist; drain any impossible outbox defensively.
        capi::MigrationBatch batch{};
        const capi::Status st = unilowp_particles_build_migration_batch(sys, &batch);
        PetscCall(checkStatus(st, "build_migration_batch"));
        if (batch.total_count != 0)
        {
            SETERRQ(mesh.comm, PETSC_ERR_PLIB,
                    "single-rank outbox is non-empty (%lld)",
                    static_cast<long long>(batch.total_count));
        }
        return PETSC_SUCCESS;
    }

    const int autoRounds = std::max(AUTO_MIGRATION_ROUNDS_MIN, nRanks);
    const int maxRounds = (props.maxMigrationRounds > 0)
        ? static_cast<int>(props.maxMigrationRounds) : autoRounds;
    for (int round = 0; round < maxRounds; ++round)
    {
        capi::MigrationBatch batch{};
        capi::Status st = unilowp_particles_build_migration_batch(sys, &batch);
        PetscCall(checkStatus(st, "build_migration_batch"));

        const int nNeighbors = static_cast<int>(migrationNeighbors.size());
        migrationSendBytes.assign(nNeighbors, 0);
        migrationSendOffsets.assign(nNeighbors, 0);
        if (batch.total_count > 0)
        {
            if (batch.bins == nullptr || batch.n_bins <= 0)
            {
                SETERRQ(mesh.comm, PETSC_ERR_PLIB,
                        "migration batch has parcels but no bins");
            }
            const int64_t kRecordBytes = static_cast<int64_t>(9 * sizeof(double)
                + 2 * sizeof(uint64_t) + sizeof(int64_t));
            for (int b = 0; b < batch.n_bins; ++b)
            {
                const capi::MigrationBin& bin = batch.bins[b];
                const int dest = bin.dest_rank;
                if (dest == static_cast<int>(PetscGlobalRank) && bin.count == 0)
                {
                    continue;
                }
                auto it = std::lower_bound
                (
                    migrationNeighbors.begin(),
                    migrationNeighbors.end(),
                    dest
                );
                if (it == migrationNeighbors.end() || *it != dest)
                {
                    if (bin.count != 0)
                    {
                        SETERRQ(mesh.comm, PETSC_ERR_PLIB,
                                "migration dest rank %d is not a neighbor",
                                dest);
                    }
                    continue;
                }
                const int idx = static_cast<int>(it - migrationNeighbors.begin());
                migrationSendBytes[idx] = bin.count * kRecordBytes;
                migrationSendOffsets[idx] = static_cast<std::size_t>(bin.offset_bytes);
            }
        }

        // Global convergence check: no rank may have remaining parcels.
        long long localOut = static_cast<long long>(batch.total_count);
        long long globalOut = 0;
        PetscCallMPI(MPI_Allreduce(&localOut, &globalOut, 1, MPI_LONG_LONG,
                                   MPI_SUM, mesh.comm));
        if (globalOut == 0)
        {
            return PETSC_SUCCESS;
        }

        // Exchange receive byte counts with persistent neighbor lists.
        std::vector<MPI_Request> requests(2 * nNeighbors);
        migrationReceiveBytes.assign(nNeighbors, 0);
        for (int i = 0; i < nNeighbors; ++i)
        {
            PetscCallMPI(MPI_Irecv(&migrationReceiveBytes[i], 1, MPI_INT64_T,
                                   migrationNeighbors[i], MIGRATION_BYTES_TAG, mesh.comm,
                                   &requests[2 * i]));
            PetscCallMPI(MPI_Isend(&migrationSendBytes[i], 1, MPI_INT64_T,
                                   migrationNeighbors[i], MIGRATION_BYTES_TAG, mesh.comm,
                                   &requests[2 * i + 1]));
        }
        PetscCallMPI(MPI_Waitall(2 * nNeighbors, requests.data(), MPI_STATUSES_IGNORE));

        std::size_t totalRecv = 0;
        migrationReceiveOffsets.assign(nNeighbors, 0);
        for (int i = 0; i < nNeighbors; ++i)
        {
            migrationReceiveOffsets[i] = totalRecv;
            totalRecv += static_cast<std::size_t>(migrationReceiveBytes[i]);
        }
        migrationRecv.resize(totalRecv);

        std::vector<MPI_Request> dataRequests;
        dataRequests.reserve(2 * nNeighbors);
        std::vector<MPI_Request> active;
        active.reserve(2 * nNeighbors);
        const auto post = [&](const std::int64_t bytes,
                              const int neighborIndex,
                              int& reqIndex,
                              const bool send)
        {
            std::size_t remaining = static_cast<std::size_t>(bytes);
            std::size_t offset = 0;
            const int neighbor = migrationNeighbors[neighborIndex];
            const int tag = MIGRATION_DATA_TAG;
            while (remaining > 0)
            {
                const int chunk = static_cast<int>
                (
                    std::min<std::size_t>(remaining, MIGRATION_CHUNK_BYTES)
                );
                const char* ptr = nullptr;
                if (send)
                {
                    if (batch.bytes != nullptr)
                    {
                        ptr = reinterpret_cast<const char*>(batch.bytes)
                            + migrationSendOffsets[neighborIndex] + offset;
                    }
                }
                else if (!migrationRecv.empty())
                {
                    ptr = migrationRecv.data()
                        + migrationReceiveOffsets[neighborIndex] + offset;
                }
                if (ptr == nullptr)
                {
                    SETERRQ(mesh.comm, PETSC_ERR_PLIB,
                            "null migration buffer for %s to %d",
                            send ? "send" : "recv", neighbor);
                }
                const char* buf = ptr;
                PetscErrorCode ierr = PETSC_SUCCESS;
                if (reqIndex >= static_cast<int>(dataRequests.size()))
                {
                    dataRequests.resize(static_cast<std::size_t>(reqIndex) + 1);
                }
                if (send)
                {
                    ierr = MPI_Isend(buf, chunk, MPI_BYTE, neighbor, tag,
                                     mesh.comm, &dataRequests[reqIndex]);
                }
                else
                {
                    ierr = MPI_Irecv(const_cast<char*>(buf), chunk, MPI_BYTE,
                                     neighbor, tag, mesh.comm,
                                     &dataRequests[reqIndex]);
                }
                if (ierr != PETSC_SUCCESS)
                {
                    return ierr;
                }
                active.push_back(dataRequests[reqIndex]);
                ++reqIndex;
                remaining -= static_cast<std::size_t>(chunk);
                offset += static_cast<std::size_t>(chunk);
            }
            return PETSC_SUCCESS;
        };

        int reqIndex = 0;
        for (int i = 0; i < nNeighbors; ++i)
        {
            PetscCall(post(migrationReceiveBytes[i], i, reqIndex, false));
            PetscCall(post(migrationSendBytes[i], i, reqIndex, true));
        }
        if (!active.empty())
        {
            PetscCallMPI(MPI_Waitall(static_cast<int>(active.size()),
                                     active.data(), MPI_STATUSES_IGNORE));
        }

        capi::MigrationStatus mstat{};
        st = unilowp_particles_apply_migrants
        (
            sys,
            static_cast<int32_t>(step),
            totalRecv == 0 ? nullptr
                : reinterpret_cast<const uint8_t*>(migrationRecv.data()),
            static_cast<int64_t>(totalRecv),
            &mstat
        );
        PetscCall(checkStatus(st, "apply_migrants"));

        localOut = static_cast<long long>(mstat.outbox_count);
        globalOut = 0;
        PetscCallMPI(MPI_Allreduce(&localOut, &globalOut, 1, MPI_LONG_LONG,
                                   MPI_SUM, mesh.comm));
        if (globalOut == 0)
        {
            return PETSC_SUCCESS;
        }
    }

    SETERRQ(mesh.comm, PETSC_ERR_PLIB,
            "particle migration did not converge in %d rounds", maxRounds);
}

ParticlePassResult ParticleBackend::advance
(
    const Real dt,
    const PetscInt step,
    const StepFrame& stepFrame
)
{
    ParticlePassResult result{};
    if (initStatus != PETSC_SUCCESS || sys == nullptr)
    {
        PetscCallAbort(mesh.comm, PETSC_ERR_LIB);
        return result;
    }
    capi::StepView view{};
    fillStepView(dt, step, stepFrame, view);

    capi::Status status = unilowp_particles_begin_step(sys, &view, nullptr);
    PetscCallAbort(mesh.comm, checkStatus(status, "begin_step"));
    PetscCallAbort(mesh.comm, migrateParticles(step));

    capi::EndStatus end{};
    status = unilowp_particles_end_step(sys, &view, &end);
    PetscCallAbort(mesh.comm, checkStatus(status, "end_step"));

    result.relaxationSink = static_cast<PetscInt>(end.n_relaxation_sink);
    result.symmetryHits = static_cast<PetscInt>(end.n_symmetry_hits);
    result.parcelCount = static_cast<PetscInt>(end.alive_count);
    qCapBatchesTotal += end.n_q_cap_batches;
    wgtZeroedTotal += end.n_wgt_zeroed;
    inflowCappedTotal += end.n_inflow_capped;
    return result;
}

} // namespace unilowp
