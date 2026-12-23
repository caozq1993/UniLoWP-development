#include "operators/particle/particleBackend.H"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>

#include "core/logging.H"
#include "core/meshTools.H"
#include "numerics/boundaryClosure.H"

namespace wpd
{

namespace
{

static_assert(sizeof(CellMode) == 1, "CellMode must be byte-sized");
static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 layout");
static_assert(sizeof(ConservedState) == sizeof(WpdConserved), "ConservedState layout");
static_assert(sizeof(SymTensor) == sizeof(WpdSymTensor), "SymTensor layout");
static_assert(sizeof(CellGradient) == sizeof(WpdCellGradient), "CellGradient layout");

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
    case ParticleAction::escape:   return WPD_ACTION_ESCAPE;
    case ParticleAction::specular: return WPD_ACTION_SPECULAR;
    case ParticleAction::diffuse:  return WPD_ACTION_DIFFUSE;
    case ParticleAction::periodic: return WPD_ACTION_PERIODIC;
    }
    return WPD_ACTION_ESCAPE;
}

inline int32_t influxCode(const InfluxLaw law)
{
    switch (law)
    {
    case InfluxLaw::none:             return WPD_INFLUX_NONE;
    case InfluxLaw::halfMaxwellAtRest:return WPD_INFLUX_HALF_MAXWELL_AT_REST;
    case InfluxLaw::oneWayDrifting:    return WPD_INFLUX_ONE_WAY_DRIFTING;
    }
    return WPD_INFLUX_NONE;
}

constexpr std::size_t kMigrationChunk = 64u * 1024u * 1024u;

} // namespace

ParticleBackend::ParticleBackend
(
    Mesh&                       meshIn,
    const Props&                propsIn,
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
        wpd_particles_destroy(sys);
        sys = nullptr;
    }
}

PetscErrorCode ParticleBackend::checkStatus
(
    const WpdStatus status,
    const char*     where
) const
{
    if (status == WPD_OK)
    {
        return PETSC_SUCCESS;
    }
    const char* message = "unknown error";
    if (sys != nullptr)
    {
        const char* text = wpd_particles_last_error(sys);
        if (text != nullptr && *text != '\0')
        {
            message = text;
        }
    }
    SETERRQ
    (
        mesh.comm,
        PETSC_ERR_LIB,
        "ParticleBackend::%s failed (WpdStatus=%d): %s",
        where,
        static_cast<int>(status),
        message
    );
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
    std::vector<WpdPatchKernel> patches(mesh.patches.size());
    for (std::size_t p = 0; p < mesh.patches.size(); ++p)
    {
        const MeshPatch& mp = mesh.patches[p];
        //- RunLoop constructs the backend before BoundaryConditionSet is
        //- initialized; the per-patch BC derives purely from MeshPatch.
        const BoundaryCondition bc(mp);
        WpdPatchKernel& out = patches[p];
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

    int r = 0;
    int nRanks = 1;
    PetscCallMPI(MPI_Comm_rank(mesh.comm, &r));
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nRanks));
    int nThreads = 1;
    if (const char* env = std::getenv("WPD_PARTICLE_THREADS"))
    {
        const int parsed = std::atoi(env);
        if (parsed > 0)
        {
            nThreads = parsed;
        }
    }

    WpdConfig cfg{};
    cfg.gas_r = static_cast<double>(gas.R);
    cfg.gas_n_dof = static_cast<int32_t>(gas.nDOF);
    cfg.gas_gamma_override = static_cast<double>(gas.gammaOverride);
    cfg.gas_prandtl = static_cast<double>(gas.prandtl);
    cfg.seed = static_cast<uint64_t>(props.seed);
    cfg.ref_parcels_per_cell = static_cast<int32_t>(props.refParcelsPerCell);
    cfg.max_migration_rounds = static_cast<int32_t>(props.maxMigrationRounds);
    cfg.num_threads = static_cast<int32_t>(nThreads);
    cfg.wall_temperature = static_cast<double>(props.wallT);
    cfg.wall_accommodation = static_cast<double>(props.wallAccommodation);
    cfg.reference_temperature = static_cast<double>(props.referenceTemperature);
    cfg.identity_quantum = static_cast<double>(identityQuantum());
    cfg.local_rank = static_cast<int32_t>(r);
    cfg.n_ranks = static_cast<int32_t>(nRanks);

    WpdMeshDesc desc{};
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

    WpdStatus status = WPD_OK;
    sys = wpd_particles_create
    (
        &desc,
        patches.empty() ? nullptr : patches.data(),
        static_cast<int32_t>(patches.size()),
        &cfg,
        &status
    );
    if (sys == nullptr || status != WPD_OK)
    {
        LOG
        (
            1,
            "[particle-backend] create failed: status=%d",
            static_cast<int>(status)
        );
        if (status == WPD_OK)
        {
            status = WPD_ERR_ARGUMENT;
        }
        return PETSC_ERR_LIB;
    }
    targetAbi.assign(static_cast<std::size_t>(nc), WpdRelaxTarget{});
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
    WpdSoaImportView view{};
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
    const WpdStatus status = wpd_particles_import_soa(sys, &view);
    return checkStatus(status, "import_soa");
}

PetscErrorCode ParticleBackend::exportPopulation()
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    WpdSoaExportView view{};
    const WpdStatus status = wpd_particles_export_soa(sys, &view);
    if (status != WPD_OK)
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
    return static_cast<PetscInt>(wpd_particles_particle_count(sys));
}

void ParticleBackend::skipInitialSample()
{
    if (sys == nullptr)
    {
        return;
    }
    const WpdStatus status = wpd_particles_skip_initial_sample(sys);
    if (status != WPD_OK)
    {
        LOG
        (
            1,
            "[particle-backend] skip_initial_sample failed (status=%d): %s",
            static_cast<int>(status),
            wpd_particles_last_error(sys)
        );
    }
}

PetscErrorCode ParticleBackend::refreshLiveMass()
{
    if (sys == nullptr)
    {
        SETERRQ(mesh.comm, PETSC_ERR_LIB, "ParticleBackend not initialized");
    }
    if (workspace.cellMass.size() < static_cast<std::size_t>(mesh.nCells))
    {
        workspace.allocate(mesh.nCells, mesh.nFaces);
    }
    const WpdStatus status = wpd_particles_refresh_live_mass
    (
        sys,
        workspace.cellMass.data()
    );
    return checkStatus(status, "refresh_live_mass");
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
    if (workspace.cellMass.size() < nc)
    {
        workspace.cellMass.assign(nc, Real(0));
    }
    double* massPtr = workspace.cellMass.data();
    const WpdStatus status = wpd_particles_moments
    (
        sys,
        reinterpret_cast<WpdConserved*>(wp.data()),
        massPtr
    );
    if (status != WPD_OK)
    {
        return checkStatus(status, "particle_moments");
    }
    if (workspace.moments.size() < nc)
    {
        workspace.moments.resize(nc);
    }
    std::copy(wp.begin(), wp.begin() + static_cast<std::ptrdiff_t>(nc),
              workspace.moments.begin());
    workspace.momentsFresh = true;
    return PETSC_SUCCESS;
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
    WpdSymTensor* piPtr = nullptr;
    if (pi != nullptr)
    {
        if (pi->size() < nc)
        {
            pi->resize(nc);
        }
        piPtr = reinterpret_cast<WpdSymTensor*>(pi->data());
    }
    const WpdStatus status = wpd_particles_heat_flux
    (
        sys,
        reinterpret_cast<const WpdConserved*>(total.data()),
        reinterpret_cast<WpdVec3*>(q.data()),
        piPtr
    );
    return checkStatus(status, "particle_heat_flux");
}

void ParticleBackend::fillStepView
(
    const Real dt,
    const PetscInt step,
    const StepFrame& stepFrame,
    WpdStepView& view,
    WpdStepBuffers& buffers
)
{
    const std::size_t nc = static_cast<std::size_t>(mesh.nCells);
    const std::size_t nf = static_cast<std::size_t>(mesh.nFaces);
    targetAbi.resize(nc);
    for (std::size_t c = 0; c < nc; ++c)
    {
        const RelaxTarget& src = (*stepFrame.target)[c];
        WpdRelaxTarget& dst = targetAbi[c];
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
    view = WpdStepView{};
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
    view.total = reinterpret_cast<const WpdConserved*>(stepFrame.total->data());
    view.target = targetAbi.data();
    view.cell_gradient =
        reinterpret_cast<const WpdCellGradient*>(stepFrame.cellGradients->data());
    view.parcel_mass_cell =
        reinterpret_cast<const double*>(stepFrame.parcelMassCell->data());
    view.parcel_mass_target =
        reinterpret_cast<const double*>(stepFrame.parcelMassTarget->data());
    view.parcel_count_target =
        reinterpret_cast<const double*>(stepFrame.parcelCountTarget->data());

    buffers = WpdStepBuffers{};
    buffers.n_cells = static_cast<int64_t>(nc);
    buffers.n_faces = static_cast<int64_t>(nf);
    buffers.crossed_mass = reinterpret_cast<double*>(workspace.crossedMass.data());
    buffers.crossed_energy = reinterpret_cast<double*>(workspace.crossedEnergy.data());
    buffers.crossed_momentum =
        reinterpret_cast<WpdVec3*>(workspace.crossedMomentum.data());
    buffers.cell_mass = reinterpret_cast<double*>(workspace.cellMass.data());
    buffers.mass_scale = reinterpret_cast<double*>(workspace.massScale.data());
    buffers.moments = reinterpret_cast<WpdConserved*>(workspace.moments.data());
    buffers.sample_eff = reinterpret_cast<double*>(workspace.sampleEff.data());
}

PetscErrorCode ParticleBackend::migrateParticles(const PetscInt step)
{
    int nRanks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nRanks));
    if (nRanks == 1)
    {
        // No rank boundary can exist; drain any impossible outbox defensively.
        WpdMigrationBatch batch{};
        const WpdStatus st = wpd_particles_build_migration_batch(sys, &batch);
        PetscCall(checkStatus(st, "build_migration_batch"));
        if (batch.total_count != 0)
        {
            SETERRQ(mesh.comm, PETSC_ERR_PLIB,
                    "single-rank outbox is non-empty (%lld)",
                    static_cast<long long>(batch.total_count));
        }
        return PETSC_SUCCESS;
    }

    const int autoRounds = std::max(50, nRanks);
    const int maxRounds = (props.maxMigrationRounds > 0)
        ? static_cast<int>(props.maxMigrationRounds) : autoRounds;
    for (int round = 0; round < maxRounds; ++round)
    {
        WpdMigrationBatch batch{};
        WpdStatus st = wpd_particles_build_migration_batch(sys, &batch);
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
                const WpdMigrationBin& bin = batch.bins[b];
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
                                   migrationNeighbors[i], 7401, mesh.comm,
                                   &requests[2 * i]));
            PetscCallMPI(MPI_Isend(&migrationSendBytes[i], 1, MPI_INT64_T,
                                   migrationNeighbors[i], 7401, mesh.comm,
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
            const int tag = 7402;
            while (remaining > 0)
            {
                const int chunk = static_cast<int>
                (
                    std::min<std::size_t>(remaining, kMigrationChunk)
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

        WpdMigrationStatus mstat{};
        st = wpd_particles_apply_migrants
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
    const std::vector<PetscInt>& processorRankIn,
    const StepFrame& stepFrame
)
{
    (void)processorRankIn;
    ParticlePassResult result{};
    if (initStatus != PETSC_SUCCESS || sys == nullptr)
    {
        PetscCallAbort(mesh.comm, PETSC_ERR_LIB);
        return result;
    }
    if (workspace.crossedMass.size() < static_cast<std::size_t>(mesh.nFaces)
        || workspace.crossedEnergy.size() < static_cast<std::size_t>(mesh.nFaces)
        || workspace.crossedMomentum.size() < static_cast<std::size_t>(mesh.nFaces)
        || workspace.cellMass.size() < static_cast<std::size_t>(mesh.nCells)
        || workspace.massScale.size() < static_cast<std::size_t>(mesh.nCells)
        || workspace.moments.size() < static_cast<std::size_t>(mesh.nCells)
        || workspace.sampleEff.size() < static_cast<std::size_t>(mesh.nCells))
    {
        workspace.allocate(mesh.nCells, mesh.nFaces);
    }

    WpdStepView view{};
    WpdStepBuffers buffers{};
    fillStepView(dt, step, stepFrame, view, buffers);

    WpdStatus status = wpd_particles_begin_step(sys, &view, &buffers, nullptr);
    PetscCallAbort(mesh.comm, checkStatus(status, "begin_step"));
    PetscCallAbort(mesh.comm, migrateParticles(step));

    WpdEndStatus end{};
    status = wpd_particles_end_step(sys, &view, &buffers, &end);
    PetscCallAbort(mesh.comm, checkStatus(status, "end_step"));

    workspace.nScale = static_cast<PetscInt>(end.n_scale);
    workspace.momentsFresh = end.moments_fresh != 0;
    workspace.nRelaxationSink = static_cast<PetscInt>(end.n_relaxation_sink);
    workspace.nSymmetryHits = static_cast<PetscInt>(end.n_symmetry_hits);
    workspace.nDiffuseWallHits = static_cast<PetscInt>(end.n_diffuse_wall_hits);
    workspace.nVacuumEscapes = static_cast<PetscInt>(end.n_vacuum_escapes);
    workspace.pSymmetryImpulse = static_cast<Real>(end.p_symmetry_impulse);
    workspace.nMigratedOut = static_cast<PetscInt>(end.n_migrated_out);
    workspace.nMigratedIn = static_cast<PetscInt>(end.n_migrated_in);

    result.relaxationSink = static_cast<PetscInt>(end.n_relaxation_sink);
    result.symmetryHits = static_cast<PetscInt>(end.n_symmetry_hits);
    result.parcelCount = static_cast<PetscInt>(end.alive_count);
    return result;
}

} // namespace wpd
