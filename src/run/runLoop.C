#include "run/runLoop.H"

#include "config/initFields.H"
#include "core/logging.H"
#include "state/conservedTotals.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <unordered_map>

namespace wpd
{

namespace
{

struct CentroidBucket
{
    long long x, y, z;
    bool operator==(const CentroidBucket& o) const
    {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct CentroidBucketHash
{
    std::size_t operator()(const CentroidBucket& k) const
    {
        std::size_t h = std::hash<long long>()(k.x);
        h ^= std::hash<long long>()(k.y) + 0x9e3779b97f4a7c15ULL
           + (h << 6) + (h >> 2);
        h ^= std::hash<long long>()(k.z) + 0x9e3779b97f4a7c15ULL
           + (h << 6) + (h >> 2);
        return h;
    }
};

}

RunLoop::RunLoop(Mesh& meshIn, const Props& propsIn)
:
    mesh(meshIn),
    props(propsIn),
    gas(makeGasModel(propsIn)),
    boundaryConditions(),
    boundary(),
    ghost(),
    state(),
    particleWorkspace(),
    stepWorkspace(),
    envelope(),
    reconstruction(meshIn, meshIn.dim, gas),
    kinetics(meshIn, propsIn, gas),
    timeControl(),
    particles(meshIn, propsIn, gas, state.particles, particleWorkspace),
    wave(meshIn, propsIn, gas, boundaryConditions, reconstruction, state, stepWorkspace, particleWorkspace, boundary),
    committer(meshIn, gas),
    stepper(meshIn, propsIn, gas, boundaryConditions, boundary, reconstruction, ghost,
            particles, wave, committer, stepWorkspace),
    writer(meshIn, gas, propsIn.outputDoublePrecision, propsIn.outputCompression),
    restart(meshIn, state),
    output(propsIn),
    nComponents(meshIn.dim + 2),
    wallStartTime(MPI_Wtime())
{
    //- Kinetics consumes the particle heat flux through the Rust backend.
    kinetics.setParticleBackend(&particles);
}

PetscErrorCode RunLoop::initialize()
{
    PetscCall(kinetics.initialize());
    PetscCall(boundaryConditions.initialize(mesh.patches));

    reconstruction.limiter = props.limiter;
    LOG
    (
        1, "[solver] reconstruction=vanleer (limiter=%s)",
        limiterName(reconstruction.limiter)
    );

    particleWorkspace.allocate(mesh.nCells, mesh.nFaces);
    PetscCall(ghost.create(mesh, nComponents));

    state.resize(mesh.nCells);
    stepWorkspace.resize(mesh.nCells);
    PetscCall(makeEnvelope(mesh, props, gas, envelope));
    PetscCall(kinetics.setEnvelope(envelope));
    LOG
    (
        1, "[regime] envelope enthalpyTotalMax=%.6e J/kg uMax=%.6e m/s",
        static_cast<double>(envelope.enthalpyTotalMax),
        static_cast<double>(envelope.uMax)
    );
    wave.initializeWallDiagnostics();

    //- One online statistics window for BOTH cell states and wall faces.
    //- Weights are the actual overlap of each time step with the window.
    meanAccum.assign(mesh.nCells, ConservedState());
    wallMeanAccum.assign(mesh.nFaces, WallProps::Data());
    wallMeanWeight.assign(mesh.nFaces, Real(0));
    meanWeight = 0;
    meanSampleCount = 0;
    meanComplete = false;
    if (props.onlineAverage)
    {
        LOG
        (
            1, "[onlineAverage] cells and walls over [%.6e, %.6e] s "
            "(dt-weighted; written once as <stem>_mean.h5/.xdmf)",
            static_cast<double>(props.averageStartTime),
            static_cast<double>(props.averageEndTime)
        );
    }

    PetscCall(setInitialState());

    bool referenceFromInlet = false;
    Real rhoRef = 0, TRef = 0, lambdaRef = 0;
    {
        Real localRho = 0, localT = 0;
        bool localHas = false;
        for (const MeshPatch& patch : mesh.patches)
        {
            if ((patch.kind == PatchKind::inlet
                 || patch.kind == PatchKind::subsonicInlet)
                && patch.rho > localRho)
            {
                localHas = true;
                localRho = patch.rho;
                localT = patch.T;
            }
        }
        struct RefCandidate { double rho; int rank; };
        RefCandidate in
        {
            localHas ? static_cast<double>(localRho) : -1.0,
            localHas ? static_cast<int>(PetscGlobalRank)
                     : std::numeric_limits<int>::max()
        };
        RefCandidate out{-1.0, 0};
        PetscCallMPI(MPI_Allreduce
        (
            &in, &out, 1, MPI_DOUBLE_INT, MPI_MAXLOC, mesh.comm
        ));
        referenceFromInlet = out.rho > 0.0;
        if (referenceFromInlet)
        {
            rhoRef = static_cast<Real>(out.rho);
            TRef = (static_cast<int>(PetscGlobalRank) == out.rank)
                ? localT : Real(0);
            PetscCallMPI(MPI_Bcast
            (
                &TRef, 1, MPIU_REAL, out.rank, mesh.comm
            ));
        }
        else
        {
            Real rhoMax = 0;
            for (PetscInt c = 0; c < mesh.nCells; ++c)
            {
                rhoMax = std::max(rhoMax, state.total[c].rho);
            }
            PetscCallMPI(MPI_Allreduce
            (
                MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
            ));
            Real Tmax = 0;
            for (PetscInt c = 0; c < mesh.nCells; ++c)
            {
                const ConservedState& w = state.total[c];
                if (!(w.rho >= rhoMax) || !(w.rho > 0)) continue;
                const Real eInt = internalEnergyDensity(w);
                if (eInt > 0)
                {
                    Tmax = std::max
                    (
                        Tmax, 2.0*eInt
                        /(gas.dof()*w.rho*gas.R)
                    );
                }
            }
            PetscCallMPI(MPI_Allreduce
            (
                MPI_IN_PLACE, &Tmax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
            ));
            rhoRef = rhoMax;
            TRef   = Tmax;
        }
        PetscCall(kinetics.setReference(rhoRef));
        lambdaRef = props.meanFreePath(rhoRef);
    }

    PetscCall(initializeQuietBackground(rhoRef, TRef));

    PetscCall(particles.particleMoments(stepWorkspace.particleMoments));

    //- Prime the kinetic context and frozen step arrays on the initial state
    //- before the first wave/particle exchange.
    PetscCall(kinetics.build(stepWorkspace.kinetic, state.total, state.step, state.time));
    PetscCall(kinetics.prepare(stepWorkspace, stepWorkspace.kinetic, state, reconstruction, 0.0));
    committer.updateWaveMoments(state, stepWorkspace.particleMoments);
    PetscCall(ghost.commit(state.total));
    PetscCall(ghost.refresh(state.total));

    Real rhoMinLocal = GREAT_, rhoMaxLocal = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        rhoMinLocal = std::min(rhoMinLocal, state.total[c].rho);
        rhoMaxLocal = std::max(rhoMaxLocal, state.total[c].rho);
    }
    Real rhoMin = 0, rhoMax = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &rhoMinLocal, &rhoMin, 1, MPIU_REAL, MPI_MIN, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        &rhoMaxLocal, &rhoMax, 1, MPIU_REAL, MPI_MAX, mesh.comm
    ));
    RAW("");
    RAW("[ INITIAL STATE ]");
    RAW("  reference       = %s",
        referenceFromInlet ? "the inlet" : "the densest initial cell");
    RAW("  rhoRef          = %.6e kg/m^3", static_cast<double>(rhoRef));
    RAW("  TRef            = %.6e K", static_cast<double>(TRef));
    RAW("  lambdaRef       = %.6e m", static_cast<double>(lambdaRef));
    RAW("  rhoRange        = [%.6e, %.6e] kg/m^3",
        static_cast<double>(rhoMin), static_cast<double>(rhoMax));

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::initializeQuietBackground(const Real rhoRef, const Real TRef)
{
    const char* quietEnv = std::getenv("WPD_QUIET_BACKGROUND");
    bool quietEnabled = true;
    if (quietEnv != nullptr && *quietEnv != '\0')
    {
        const char c = quietEnv[0];
        quietEnabled = !(c == '0' || c == 'f' || c == 'F'
                      || c == 'n' || c == 'N' || c == 'o' || c == 'O');
    }
    if (!quietEnabled)
    {
        for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
        {
            state.cellMode[cell] = CellMode::Active;
            state.backgroundState[cell] = ConservedState();
            state.backgroundMassScale[cell] = 0;
            state.backgroundEnergyScale[cell] = 0;
            state.backgroundMomentumScale[cell] = 0;
        }
        LOG(0, "[regime] quiet background disabled (WPD_QUIET_BACKGROUND=%s)",
            quietEnv != nullptr ? quietEnv : "0");
        return PETSC_SUCCESS;
    }

    //- Automatic quiet ambient background derived from the initial field
    //- regions.  The ambient region is the lowest-pressure quiescent region
    //- that (a) has a higher-pressure source either in another initial region
    //- or in an inlet/reservoir boundary patch and (b) meets an initial state
    //- on an open outlet boundary (outlet or zeroGradientOutlet).  This
    //- selects a nozzle-to-vacuum ambient without a pressure-ratio threshold,
    //- while rejecting a closed Sod shock tube (no open boundary) and a
    //- uniform moving freestream.
    const Real velocityScale = std::sqrt(std::max(gas.R*TRef, VSMALL_));
    auto closeRelative = [](const Real lhs, const Real rhs, const Real scale) -> bool
    {
        const Real difference = std::fabs(lhs - rhs);
        const Real magnitude = std::max
        (
            {std::fabs(lhs), std::fabs(rhs), std::fabs(scale),
             Real(1.0e-300)}
        );
        return difference <= Real(1.0e-9)*magnitude;
    };
    auto matchesBackground = [&](const ConservedState& cellState,
                                 const ConservedState& backgroundState,
                                 const bool zeroBackground) -> bool
    {
        if (zeroBackground)
        {
            return isExactVacuum(cellState)
                || (std::fabs(cellState.rho) <= Real(1.0e-300)
                    && std::fabs(cellState.rhoE) <= Real(1.0e-300)
                    && std::fabs(cellState.rhoU.x) <= Real(1.0e-300)
                    && std::fabs(cellState.rhoU.y) <= Real(1.0e-300)
                    && std::fabs(cellState.rhoU.z) <= Real(1.0e-300));
        }
        const Real energyScale = std::max
        (
            std::fabs(backgroundState.rhoE),
            backgroundState.rho*std::max
            (
                gas.R*TRef,
                magSqr(backgroundState.rhoU
                    /std::max(backgroundState.rho, VSMALL_))
            )
        );
        return closeRelative(cellState.rho, backgroundState.rho,
                   backgroundState.rho)
            && closeRelative(cellState.rhoE, backgroundState.rhoE, energyScale)
            && closeRelative(cellState.rhoU.x, backgroundState.rhoU.x,
                   backgroundState.rho*velocityScale)
            && closeRelative(cellState.rhoU.y, backgroundState.rhoU.y,
                   backgroundState.rho*velocityScale)
            && closeRelative(cellState.rhoU.z, backgroundState.rhoU.z,
                   backgroundState.rho*velocityScale);
    };

    bool hasBackground = false;
    ConservedState background;
    std::string backgroundRegionName;
    if (props.initFieldsHdf5.empty())
    {
        std::vector<InitRegion> regions;
        PetscCall(readInitFields(mesh.comm, props.initFieldsFile, regions));
        PetscInt ambientRegionIndex = -1;
        Real ambientPressure = GREAT_;
        Real sourcePressureMax = 0;
        for (PetscInt regionIndex = 0;
             regionIndex < static_cast<PetscInt>(regions.size());
             ++regionIndex)
        {
            const InitRegion& region = regions[regionIndex];
            const Vec3 velocity = region.hasU ? region.U : Vec3(0, 0, 0);
            const Real thermalSpeedSquared =
                std::max(gas.R*region.T, Real(0));
            const Real velocitySquared = magSqr(velocity);
            const bool quiescent = (thermalSpeedSquared > 0)
                ? (velocitySquared <= Real(1.0e-12)*thermalSpeedSquared)
                : (velocitySquared == 0);
            const Real pressure =
                region.rho*gas.R*std::max(region.T, Real(0));
            sourcePressureMax = std::max(sourcePressureMax, pressure);
            if (quiescent && pressure < ambientPressure)
            {
                ambientRegionIndex = regionIndex;
                ambientPressure = pressure;
            }
        }
        //- The high-pressure source may be another initFields region or a
        //- high-pressure inlet/reservoir boundary patch.  This covers the
        //- common case where the initial field is a single uniform ambient
        //- region and the chamber state is supplied only by the inlet BC.
        Real localInletPressureMax = 0;
        for (const MeshPatch& patch : mesh.patches)
        {
            const bool isHighPressureSource = (patch.kind == PatchKind::inlet
                || patch.kind == PatchKind::subsonicInlet
                || patch.kind == PatchKind::reservoir);
            if (isHighPressureSource && patch.rho > 0 && patch.T > 0)
            {
                localInletPressureMax = std::max
                (
                    localInletPressureMax,
                    patch.rho*gas.R*patch.T
                );
            }
        }
        Real inletPressureMax = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &localInletPressureMax, &inletPressureMax, 1,
            MPIU_REAL, MPI_MAX, mesh.comm
        ));
        sourcePressureMax = std::max(sourcePressureMax, inletPressureMax);
        if (ambientRegionIndex >= 0 && sourcePressureMax > ambientPressure)
        {
            const InitRegion& ambientRegion = regions[ambientRegionIndex];
            const Vec3 ambientVelocity =
                ambientRegion.hasU ? ambientRegion.U : Vec3(0, 0, 0);
            ConservedState ambientConserved;
            ambientConserved.rho  = ambientRegion.rho;
            ambientConserved.rhoU = ambientRegion.rho*ambientVelocity;
            ambientConserved.rhoE = 0.5*ambientRegion.rho
                *(magSqr(ambientVelocity)
                  + gas.dof()*gas.R*ambientRegion.T);
            const bool zeroBackground = (ambientConserved.rho == 0.0
                && ambientConserved.rhoE == 0.0);

            bool matchesOpenBoundaryLocally = false;
            for (PetscInt face = 0; face < mesh.nFaces; ++face)
            {
                if (mesh.faceKind[face] != FaceKind::boundary) continue;
                const PetscInt patchIndex = mesh.facePatch[face];
                if (patchIndex < 0) continue;
                const PatchKind patchKind = mesh.patches[patchIndex].kind;
                if (patchKind != PatchKind::outlet
                    && patchKind != PatchKind::zeroGradientOutlet)
                {
                    continue;
                }
                const PetscInt owner = mesh.faceOwner[face];
                if (!mesh.isOwned(owner)) continue;
                if (matchesBackground(state.total[owner], ambientConserved,
                        zeroBackground))
                {
                    matchesOpenBoundaryLocally = true;
                    break;
                }
            }
            const int localOpenFlag = matchesOpenBoundaryLocally ? 1 : 0;
            int openBoundaryMatches = 0;
            PetscCallMPI(MPI_Allreduce
            (
                &localOpenFlag, &openBoundaryMatches, 1,
                MPI_INT, MPI_MAX, mesh.comm
            ));
            if (openBoundaryMatches)
            {
                hasBackground = true;
                backgroundRegionName = ambientRegion.name;
                background = ambientConserved;
            }
        }
    }

    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        state.cellMode[cell] = CellMode::Active;
        state.backgroundState[cell] =
            hasBackground ? background : ConservedState();
    }
    if (!hasBackground)
    {
        LOG(0, "[regime] quiet background: none (no quiescent low-pressure "
               "region meeting an open outlet boundary in initFields)");
        return PETSC_SUCCESS;
    }

    const bool zeroBackground = (background.rho == 0.0
        && background.rhoE == 0.0);
    PetscInt localQuietCellCount = 0, localOwnedCellCount = 0;
    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        if (!mesh.isOwned(cell)) continue;
        ++localOwnedCellCount;
        if (matchesBackground(state.total[cell], background, zeroBackground))
        {
            state.cellMode[cell] = CellMode::QuietBackground;
            state.backgroundState[cell] = background;
            ++localQuietCellCount;
        }
    }
    PetscInt quietCellCount = 0, ownedCellCount = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &localQuietCellCount, &quietCellCount, 1,
        MPIU_INT, MPI_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        &localOwnedCellCount, &ownedCellCount, 1,
        MPIU_INT, MPI_SUM, mesh.comm
    ));
    if (quietCellCount == 0)
    {
        for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
        {
            state.cellMode[cell] = CellMode::Active;
            state.backgroundState[cell] = ConservedState();
            state.backgroundMassScale[cell] = 0;
            state.backgroundEnergyScale[cell] = 0;
            state.backgroundMomentumScale[cell] = 0;
        }
        LOG(0, "[regime] quiet background: none (ambient region '%s' matches "
               "no initial cells)", backgroundRegionName.c_str());
        return PETSC_SUCCESS;
    }

    const Real referenceDensity = std::max(rhoRef, VSMALL_);
    const Real tScale = std::max(TRef, Real(1.0e-300));
    const Real eScale = zeroBackground
        ? Real(0.5)*gas.dof()*gas.R*tScale
        : std::max
          (
              std::fabs(background.rhoE)/std::max(background.rho, VSMALL_),
              Real(0.5)*gas.dof()*gas.R*tScale
          );
    const Real uScale = zeroBackground
        ? std::sqrt(gas.R*tScale)
        : std::max
          (
              std::sqrt(gas.R*tScale),
              mag(background.rhoU)/std::max(background.rho, VSMALL_)
          );
    const Real nRef = static_cast<Real>(
        std::max<PetscInt>(props.refParcelsPerCell, 1));
    for (PetscInt cell = 0; cell < mesh.nCells; ++cell)
    {
        const Real rhoScale = zeroBackground ? referenceDensity : background.rho;
        const Real massScale = std::max(
            rhoScale*mesh.cellVolume[cell]/nRef, VSMALL_);
        state.backgroundMassScale[cell] = massScale;
        state.backgroundEnergyScale[cell] = massScale*eScale;
        state.backgroundMomentumScale[cell] = massScale*uScale;
    }

    LOG
    (
        0, "[regime] quiet background: rho=%.6e T=%.3f U=(%.3e,%.3e,%.3e) "
        "quietCells=%d/%d exactZero=%d region='%s'",
        static_cast<double>(background.rho),
        static_cast<double>(background.rho > 0
            ? 2.0*(background.rhoE
                   - 0.5*magSqr(background.rhoU)/background.rho)
              /(gas.dof()*background.rho*gas.R) : Real(0)),
        static_cast<double>(background.rhoU.x
            /std::max(background.rho, VSMALL_)),
        static_cast<double>(background.rhoU.y
            /std::max(background.rho, VSMALL_)),
        static_cast<double>(background.rhoU.z
            /std::max(background.rho, VSMALL_)),
        static_cast<int>(quietCellCount), static_cast<int>(ownedCellCount),
        static_cast<int>(zeroBackground), backgroundRegionName.c_str()
    );
    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::setInitialState()
{
    //- Hot start from an h5 snapshot: the region file path is skipped.
    if (!props.initFieldsHdf5.empty())
    {
        PetscCall(setInitialStateH5());
        PetscCall(ghost.commit(state.total));
        return PETSC_SUCCESS;
    }

    const Real Rgas = gas.R;
    const Real nDOF = gas.dof();

    std::vector<InitRegion> regions;
    PetscCall(readInitFields(mesh.comm, props.initFieldsFile, regions));

    std::vector<unsigned char> covered(mesh.nCells, 0);
    for (const InitRegion& region : regions)
    {
        PetscInt ownedCellCount = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            const Vec3 xc = mesh.cellCenter[c];

            //- A blended region fades in over `blend` metres across its face
            //- instead of overwriting the previous state in one cell; a hard
            //- region keeps the inclusive containment test.
            Real weight = 1.0;
            if (region.blend > 0.0)
            {
                const Real d = regionBlendDistance(region, xc, mesh.dim);
                const Real wTanh = 0.5*(1.0 + std::tanh(d/region.blend));
                if (!covered[c])
                {
                    //- Nothing to blend into yet: this cell is the base state.
                    if (wTanh <= 0.5) continue;
                }
                else
                {
                    weight = wTanh;
                    if (weight <= 1.0e-6) continue;
                }
            }
            else if (!regionContains(region, xc, mesh.dim))
            {
                continue;
            }

            const Vec3 U = region.hasU ? region.U : Vec3(0, 0, 0);

            ConservedState wNew;
            wNew.rho  = region.rho;
            wNew.rhoU = region.rho*U;
            wNew.rhoE = 0.5*region.rho*(magSqr(U) + nDOF*Rgas*region.T);

            ConservedState& wc = state.total[c];
            if (weight < 1.0)
            {
                const Real o = 1.0 - weight;
                wc.rho    = weight*wNew.rho    + o*wc.rho;
                wc.rhoU.x = weight*wNew.rhoU.x + o*wc.rhoU.x;
                wc.rhoU.y = weight*wNew.rhoU.y + o*wc.rhoU.y;
                wc.rhoU.z = weight*wNew.rhoU.z + o*wc.rhoU.z;
                wc.rhoE   = weight*wNew.rhoE   + o*wc.rhoE;
            }
            else
            {
                wc = wNew;
            }
            state.waveMoments[c] = wc;
            if (weight > 0.5)
            {
                covered[c] = 1;
                if (mesh.isOwned(c)) ++ownedCellCount;
            }
        }

        PetscInt nGlobal = 0;
        PetscCall(MPI_Allreduce
        (
            &ownedCellCount, &nGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        LOG
        (
            0, "[solver] initFields region '%s' (%s): %d cells",
            region.name.c_str(), regionShapeName(region.shape),
            static_cast<int>(nGlobal)
        );
        if (nGlobal == 0)
        {
            WARN
            (
                "initFields region '%s' (%s) selected no cells; "
                "check its shape and bounds",
                region.name.c_str(), regionShapeName(region.shape)
            );
        }
    }

    PetscInt nUncovered = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!covered[c] && mesh.isOwned(c)) ++nUncovered;
    }
    PetscInt nUncoveredGlobal = 0;
    PetscCall(MPI_Allreduce
    (
        &nUncovered, &nUncoveredGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    PetscCheck
    (
        nUncoveredGlobal == 0, mesh.comm, PETSC_ERR_ARG_WRONG,
        "initFields regions in '%s' leave %d owned cells uncovered; the "
        "regions must initialize the whole domain",
        props.initFieldsFile.c_str(), static_cast<int>(nUncoveredGlobal)
    );

    PetscCall(ghost.commit(state.total));

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::setInitialStateH5()
{
    std::vector<H5SnapshotCell> snap;
    PetscCall(readInitFieldsH5(mesh.comm, props.initFieldsHdf5, snap));

    //- Cells are matched by centroid: HdfWriter stores float64 centroids
    //- (bit-identical to mesh.cellCenter for the same mesh), so the match is
    //- exact and independent of the MPI partitioning of either run.
    const Real matchTol2 = 1.0e-12;               // (1e-6 m)^2
    const Real nDOF = gas.dof();
    const double bucketWidth = 1.0e-6;
    auto bucketOf = [bucketWidth](const Vec3& x)
    {
        return CentroidBucket
        {
            static_cast<long long>(std::floor(x.x/bucketWidth)),
            static_cast<long long>(std::floor(x.y/bucketWidth)),
            static_cast<long long>(std::floor(x.z/bucketWidth))
        };
    };

    std::unordered_map<CentroidBucket, std::vector<std::size_t>, CentroidBucketHash>
        buckets;
    buckets.reserve(snap.size()*2 + 1);
    for (std::size_t k = 0; k < snap.size(); ++k)
    {
        buckets[bucketOf(snap[k].center)].push_back(k);
    }

    PetscInt ownedCellCount = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Vec3& xc = mesh.cellCenter[c];
        PetscInt best = -1;
        Real bestD2 = std::numeric_limits<Real>::max();
        const CentroidBucket b = bucketOf(xc);
        for (long long dx = -1; dx <= 1; ++dx)
        {
            for (long long dy = -1; dy <= 1; ++dy)
            {
                for (long long dz = -1; dz <= 1; ++dz)
                {
                    const auto it = buckets.find(CentroidBucket{b.x + dx, b.y + dy, b.z + dz});
                    if (it == buckets.end()) continue;
                    for (const std::size_t k : it->second)
                    {
                        const Real d2 = magSqr(xc - snap[k].center);
                        if (d2 < bestD2)
                        {
                            bestD2 = d2;
                            best = static_cast<PetscInt>(k);
                        }
                    }
                }
            }
        }
        PetscCheck
        (
            best >= 0 && bestD2 < matchTol2, mesh.comm,
            PETSC_ERR_ARG_WRONG,
            "h5 hot start: local cell %d centroid (%g, %g, %g) has no "
            "snapshot match within 1e-6 m (closest %g m); the snapshot must "
            "come from the same mesh",
            static_cast<int>(c), static_cast<double>(xc.x),
            static_cast<double>(xc.y), static_cast<double>(xc.z),
            static_cast<double>(std::sqrt(bestD2))
        );

        const H5SnapshotCell& s = snap[static_cast<std::size_t>(best)];
        ConservedState& wc = state.total[c];
        wc.rho  = s.rho;
        wc.rhoU = s.rho*s.U;
        wc.rhoE = 0.5*s.rho*(magSqr(s.U) + nDOF*gas.R*s.T);
        state.waveMoments[c] = wc;
        if (mesh.isOwned(c)) ++ownedCellCount;
    }

    PetscInt globalOwnedCellCount = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &ownedCellCount, &globalOwnedCellCount, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    LOG
    (
        0, "[solver] h5 hot start from '%s': %d cells matched (%d in the "
        "snapshot); the particle cloud is reseeded from the rebuilt field",
        props.initFieldsHdf5.c_str(), static_cast<int>(globalOwnedCellCount),
        static_cast<int>(snap.size())
    );
    PetscCheck
    (
        globalOwnedCellCount == static_cast<PetscInt>(snap.size()), mesh.comm,
        PETSC_ERR_ARG_WRONG,
        "h5 hot start: %d snapshot cells were not referenced by an owned "
        "cell; the snapshot must come from the same mesh",
        static_cast<int>(snap.size()) - static_cast<int>(globalOwnedCellCount)
    );

    PetscCall(ghost.commit(state.total));

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::checkSteady()
{
    if (!props.steadyCheck) return PETSC_SUCCESS;

    if (totRef.empty())
    {
        totRef = state.total;
        steadyReferenceStep = state.step;
        return PETSC_SUCCESS;
    }
    if (state.step - steadyReferenceStep < props.steadyWindow)
    {
        return PETSC_SUCCESS;
    }

    Real num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        const ConservedState& a = state.total[c];
        const ConservedState& b = totRef[c];
        const Real dr = a.rho - b.rho;
        const Vec3 dm = a.rhoU - b.rhoU;
        const Real de = a.rhoE - b.rhoE;
        num[0] += dr*dr;
        num[1] += magSqr(dm);
        num[2] += de*de;
        den[0] += b.rho*b.rho;
        den[1] += magSqr(b.rhoU);
        den[2] += b.rhoE*b.rhoE;
    }

    Real v[6] = {num[0], den[0], num[1], den[1], num[2], den[2]};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, v, 6, MPIU_REAL, MPIU_SUM, mesh.comm
    ));

    Real rel = 0;
    for (int k = 0; k < 3; ++k)
    {
        rel = std::max(rel, std::sqrt(v[2*k]/std::max(v[2*k + 1], VSMALL_)));
    }

    LOG
    (
        2, "[solver] steady residual: step=%d t=%.6e rel=%.3e",
        static_cast<int>(state.step), static_cast<double>(state.time),
        static_cast<double>(rel)
    );
    if (rel < props.steadyTol) ++steadyConsecutiveCount;
    else steadyConsecutiveCount = 0;

    if (state.step >= props.steadyMinSteps
        && steadyConsecutiveCount >= props.steadyConsecutive)
    {
        steadyReachedFlag = PETSC_TRUE;
        LOG
        (
            0, "[solver] steady state reached at step=%d t=%.6e rel=%.3e "
            "consecutive=%d/%d",
            static_cast<int>(state.step), static_cast<double>(state.time),
            static_cast<double>(rel),
            static_cast<int>(steadyConsecutiveCount),
            static_cast<int>(props.steadyConsecutive)
        );
    }
    else if (steadyConsecutiveCount < props.steadyConsecutive)
    {
        steadyReachedFlag = PETSC_FALSE;
    }

    totRef = state.total;
    steadyReferenceStep = state.step;
    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::accumulateOnlineAverage(const Real dt)
{
    if (!props.onlineAverage) return PETSC_SUCCESS;

    //- stepOnce() advances state.time before calling this function.  The state
    //- being averaged is therefore the step-end state over [t-dt,t].  Only
    //- the intersection with [averageStartTime,averageEndTime] is counted.
    const Real t1 = state.time;
    const Real t0 = t1 - dt;
    const Real w = std::min(t1, props.averageEndTime)
                 - std::max(t0, props.averageStartTime);
    if (w <= 0) return PETSC_SUCCESS;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        meanAccum[c].rho    += w*state.total[c].rho;
        meanAccum[c].rhoU.x += w*state.total[c].rhoU.x;
        meanAccum[c].rhoU.y += w*state.total[c].rhoU.y;
        meanAccum[c].rhoU.z += w*state.total[c].rhoU.z;
        meanAccum[c].rhoE   += w*state.total[c].rhoE;
    }
    meanWeight += w;
    ++meanSampleCount;

    for (std::size_t k = 0; k < wave.wallDiag.size(); ++k)
    {
        const PetscInt f = wave.wallDiagFace[k];
        if (f < 0 || f >= mesh.nFaces) continue;
        WallProps::accumulate(wallMeanAccum[f], wave.wallDiag[k], w);
        wallMeanWeight[f] += w;
    }

    if (state.time >= props.averageEndTime*(1.0 - 1.0e-12))
    {
        meanComplete = true;
    }
    return PETSC_SUCCESS;
}

//- One time step: sync, build, select, prepare, advance, steady checks.
PetscErrorCode RunLoop::stepOnce()
{
    //- Publish W -> total and refresh ghosts.
    PetscCall(ghost.refresh(state.total));

    //- Stage 1 (unified): the start-of-step kinetic context of THIS state.
    //- Replaces the computeDeltaT/prepareStep valid() cache handshake.
    PetscCall(kinetics.build(stepWorkspace.kinetic, state.total, state.step, state.time));

    //- Time-step selection from the fresh context.
    Real dt = 0;
    PetscCall
    (
        timeControl.selectTimeStep(stepWorkspace.kinetic, state, mesh, props, gas, envelope, dt)
    );
    const Real remaining = props.endTime - state.time;
    if (dt > remaining) dt = remaining;
    PetscCheck
    (
        dt > 1.0e-14 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
        "invalid time step %.6e at t=%.6e",
        static_cast<double>(dt), static_cast<double>(state.time)
    );
    lastDt = dt;

    //- Frozen per-step arrays + frame view.
    PetscCall(kinetics.prepare(stepWorkspace, stepWorkspace.kinetic, state, reconstruction, dt));
    const StepFrame stepFrame = stepWorkspace.frame
    (
        state.step, state.time, dt, state.total, state.cellMode
    );

    //- Stages 2-4 in StepOperator::advance.
    StepResult result;
    PetscCall(stepper.advance(state, stepFrame, result));
    diag.accumulate(result);

    PetscCall(checkSteady());

    state.time += dt;
    ++state.step;

    PetscCall(accumulateOnlineAverage(dt));

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::run()
{
    ConservedTotals initialTotals;
    PetscCall(sumConservedTotals(mesh, state.total, initialTotals));
    initialMass   = initialTotals.mass;
    initialEnergy = initialTotals.energy;

    RAW("================================================================");
    RAW("Starting time loop...");
    RAW("================================================================");

    PetscCall(report("initial"));

    //- Initial-moment snapshot (t = 0) so the transient record has a frame
    //- before the first step; only in the step-based output mode.
    if (props.writeEverySteps > 0)
    {
        PetscCall(writeState(output.stampedFilename(props.outputFile, 0)));
    }

    PetscInt stepGuard = 0;
    const PetscInt stepGuardLimit = 20000000;

    while (state.time < props.endTime - 1.0e-14)
    {
        ++stepGuard;
        if (stepGuard > stepGuardLimit)
        {
            char msg[256];
            std::snprintf
            (
                msg, sizeof(msg),
                "time-step loop exceeded the internal safety guard of %d steps "
                "at t=%.6e (endTime=%.6e); check deltaT/adjustTimeStep",
                static_cast<int>(stepGuardLimit),
                static_cast<double>(state.time),
                static_cast<double>(props.endTime)
            );
            PetscCall(wpd::fatal
            (
                mesh.comm, __LINE__, __FILE__, PETSC_ERR_CONV_FAILED, msg
            ));
        }

        PetscCall(stepOnce());

        if (state.step % props.reportInterval == 0)
        {
            PetscCall(report("step"));
        }

        if (output.isDue(state.step, state.time))
        {
            PetscCall
            (
                writeState(output.stampedFilename(props.outputFile, state.step))
            );
            //- Keep the restart in step with the snapshots: a crash between
            //- two snapshots then loses at most one write interval.
            if (props.restartWrite && !props.restartFile.empty())
            {
                PetscCall(writeRestart(props.restartFile));
            }
        }

        //- A requested online-average window is a run completion contract:
        //- steady detection may be satisfied earlier, but do not stop before
        //- the requested samples have been collected.  With averaging off,
        //- steady detection stops immediately as before.
        const bool averagePending = props.onlineAverage
            && state.time < props.averageEndTime - 1.0e-14;
        if (steadyReached() && !averagePending) break;
    }

    if (output.finalSnapshotDue())
    {
        PetscCall(writeState(props.outputFile));
    }

    if (props.onlineAverage)
    {
        if (meanComplete && meanWeight > 0 && !meanRestartWarning)
        {
            PetscCall(writeMeanState(props.outputFile));
        }
        else if (meanRestartWarning)
        {
            LOG
            (
                0, "[onlineAverage] complete-window mean not written: this "
                "restart began after averageStartTime and saved average "
                "accumulators are not particleTotals of the restart format"
            );
        }
        else
        {
            LOG
            (
                0, "[onlineAverage] mean not written: run ended before "
                "averageEndTime=%.6e (t=%.6e, accumulated weight=%.6e)",
                static_cast<double>(props.averageEndTime),
                static_cast<double>(state.time), static_cast<double>(meanWeight)
            );
        }
    }

    if (props.restartWrite && !props.restartFile.empty())
    {
        PetscCall(writeRestart(props.restartFile));
    }

    PetscCall(report("final"));

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::report(const char* tag)
{
    ConservedTotals stateTotals, waveTotals, particleTotals;
    Real rhoMin = 0, rhoMax = 0, Tmax = 0, umax = 0;

    //- The ledgers, the extrema and the bc budget only feed debug-level-2
    //- lines, so their reductions are skipped when those cannot print.
    if (debugLevel() >= 2)
    {
        PetscCall(sumConservedTotals(mesh, state.total, stateTotals));
        PetscCall(sumConservedTotals(mesh, state.waveMoments, waveTotals));
        PetscCall(sumConservedTotals(mesh, stepWorkspace.particleMoments, particleTotals));

        rhoMin = GREAT_;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.isOwned(c)) continue;
            const ConservedState& w = state.total[c];
            rhoMin = std::min(rhoMin, w.rho);
            rhoMax = std::max(rhoMax, w.rho);
            if (isResolvable(w))
            {
                const Real eInt = internalEnergyDensity(w);
                const Real T = (eInt > 0)
                    ? 2.0*eInt/(gas.dof()*w.rho*gas.R)
                    : Real(0);
                Tmax = std::max(Tmax, T);
                umax = std::max(umax, mag(w.rhoU)/w.rho);
            }
        }

        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &Tmax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &umax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
    }

    PetscInt particleCount  = particles.particleCount();
    PetscInt relaxationSinkCount = diag.lastParticle.relaxationSink;
    PetscInt symmetryHitCount  = diag.lastParticle.symmetryHits;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &particleCount, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &relaxationSinkCount, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &symmetryHitCount, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));

    //- Global boundary mass budget (cumulative since t=0).  A rank only books
    //- the boundary faces it owns, so the ledger reduces the ranks itself.
    if (std::strcmp(tag, "final") == 0 && debugLevel() >= 2)
    {
        PetscCall(boundary.ledger.report(mesh.comm));
    }

    if (PetscGlobalRank != 0) return PETSC_SUCCESS;

    //- Full audit line (ledgers, extrema, counters) at debug level 2 only.
    LOG
    (
        2,
        "[report] %-10s step=%d t=%.6e particles=%d | "
        "stateTotals m=%.12e e=%.12e | Wc m=%.6e e=%.6e | Wp m=%.6e "
        "|P|=%.3e |Pp|=%.3e | "
        "rho[%.3e,%.3e] Tmax=%.6e |u|max=%.6e | relaxationSink=%d symmetryHits=%d",
        tag,
        static_cast<int>(state.step), static_cast<double>(state.time),
        static_cast<int>(particleCount),
        static_cast<double>(stateTotals.mass), static_cast<double>(stateTotals.energy),
        static_cast<double>(waveTotals.mass), static_cast<double>(waveTotals.energy),
        static_cast<double>(particleTotals.mass),
        static_cast<double>(mag(stateTotals.mom)),
        static_cast<double>(mag(particleTotals.mom)),
        static_cast<double>(rhoMin), static_cast<double>(rhoMax),
        static_cast<double>(Tmax), static_cast<double>(umax),
        static_cast<int>(relaxationSinkCount), static_cast<int>(symmetryHitCount)
    );

    const double wallSec = MPI_Wtime() - wallStartTime;

    char etaStr[32];
    if (props.endTime > 0 && state.time > 0 && std::isfinite(wallSec))
    {
        double rem = static_cast<double>(props.endTime - state.time)
                   / static_cast<double>(state.time)*wallSec;
        if (!(rem >= 0) || !std::isfinite(rem)) rem = 0;
        const long sec = static_cast<long>(rem + 0.5);
        std::snprintf
        (
            etaStr, sizeof(etaStr), "%ld:%02ld:%02ld",
            sec/3600, (sec/60)%60, sec%60
        );
    }
    else
    {
        std::snprintf(etaStr, sizeof(etaStr), "%s", "--:--:--");
    }

    //- Header widths are taken from the data format string itself, so the
    //- two can never drift apart.
    if (reportRowCount % 50 == 0)
    {
        std::printf
        (
            "%8s  %10s  %10s  %8s  %10s  %8s  %9s  %9s  %9s  %9s  %6s  %6s\n",
            "step", "t[s]", "dt[s]", "wall[s]", "parcels", "ETA",
            "|drho|", "|drhoU|", "|drhoE|", "minRho", "hits", "abs"
        );
        std::printf
        (
            "%8s  %10s  %10s  %8s  %10s  %8s  %9s  %9s  %9s  %9s  %6s  %6s\n",
            "------", "----------", "----------", "--------", "----------",
            "--------", "---------", "---------", "---------", "---------",
            "------", "------"
        );
        std::fflush(stdout);
    }
    std::printf
    (
        "%8d  %10.4e  %10.4e  %8.1f  %10.4e  %8s  %9.3e  %9.3e  %9.3e  %9.3e  %6d  %6d\n",
        static_cast<int>(state.step),
        static_cast<double>(state.time),
        static_cast<double>(lastDt),
        wallSec,
        static_cast<double>(particleCount),
        etaStr,
        static_cast<double>(diag.lastDrho),
        static_cast<double>(diag.lastDrhoU),
        static_cast<double>(diag.lastDrhoE),
        static_cast<double>(diag.lastMinRho),
        static_cast<int>(symmetryHitCount),
        static_cast<int>(relaxationSinkCount)
    );
    std::fflush(stdout);
    ++reportRowCount;

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::writeState(const std::string& filename)
{
    const std::string base = output.collectionStem(props.outputFile);
    PetscCall
    (
        writer.writeSnapshot
        (
            filename, state.total, wave.wallDiag, state.time, &base
        )
    );

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::writeMeanState(const std::string& filename)
{
    std::vector<ConservedState> mean(mesh.nCells, ConservedState());
    const Real inv = 1.0/meanWeight;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        mean[c].rho    = meanAccum[c].rho*inv;
        mean[c].rhoU.x = meanAccum[c].rhoU.x*inv;
        mean[c].rhoU.y = meanAccum[c].rhoU.y*inv;
        mean[c].rhoU.z = meanAccum[c].rhoU.z*inv;
        mean[c].rhoE   = meanAccum[c].rhoE*inv;
    }

    std::vector<WallProps::Data> wallMean;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (o < 0 || !mesh.isOwned(o)) continue;
        if (wallMeanWeight[f] <= VSMALL_) continue;
        WallProps::Data d = wallMeanAccum[f];
        WallProps::mean(d, wallMeanAccum[f], wallMeanWeight[f]);
        wallMean.push_back(d);
    }

    namespace fs = std::filesystem;
    const fs::path inPath(filename);
    fs::path meanPath = inPath;
    if (inPath.has_extension())
    {
        meanPath = inPath.parent_path()
                 / (inPath.stem().string() + "_mean" + inPath.extension().string());
    }
    else
    {
        meanPath = inPath.parent_path()
                 / (inPath.filename().string() + "_mean");
    }
    const std::string meanFile = meanPath.string();
    const std::string meanBase = output.collectionStem(meanFile);
    PetscCall(writer.writeSnapshot
    (
        meanFile, mean, wallMean,
        static_cast<double>(props.averageEndTime), &meanBase
    ));
    LOG
    (
        0, "[onlineAverage] wrote complete mean over [%.6e, %.6e] s "
        "(%d step samples, cell weight %.6e s, %zu local wall faces)",
        static_cast<double>(props.averageStartTime),
        static_cast<double>(props.averageEndTime), meanSampleCount,
        static_cast<double>(meanWeight), wallMean.size()
    );
    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::writeRestart(const std::string& filename)
{
    //- The Rust backend owns the live cloud; refresh the C++ restart mirror.
    PetscCall(particles.exportPopulation());
    return restart.write(filename, state.step, state.time);
}

PetscErrorCode RunLoop::readRestart(const std::string& filename)
{
    PetscCall(restart.read(filename, state.step, state.time));

    //- Online mean accumulators are deliberately not in the v4 restart.  Do
    //- not label a post-start fragment as a complete requested-window mean.
    meanRestartWarning = props.onlineAverage
        && state.time > props.averageStartTime + 1.0e-14;

    //- The restart carries the parcel population of the saved step, so the
    //- channel must not seed P^0 from a fresh Maxwellian.  Hand the restored
    //- SoA mirror to the Rust backend before any moments/heat-flux query.
    PetscCall(particles.importPopulation());
    particles.skipInitialSample();

    //- Rebuild the kinetic context and frozen step arrays on the restored
    //- state; the stored wave stateTotals is superseded by Eq.(80).
    PetscCall(particles.particleMoments(stepWorkspace.particleMoments));
    PetscCall(kinetics.build(stepWorkspace.kinetic, state.total, state.step, state.time));
    PetscCall(kinetics.prepare(stepWorkspace, stepWorkspace.kinetic, state, reconstruction, 0.0));
    committer.updateWaveMoments(state, stepWorkspace.particleMoments);
    PetscCall(ghost.commit(state.total));

    LOG
    (
        0, "[io] read restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(state.step),
        static_cast<double>(state.time),
        static_cast<int>(state.particles.count())
    );

    return PETSC_SUCCESS;
}

PetscErrorCode RunLoop::finalAudit()
{
    ConservedTotals stateTotals, particleTotals;
    PetscCall(sumConservedTotals(mesh, state.total, stateTotals));
    PetscCall(sumConservedTotals(mesh, stepWorkspace.particleMoments, particleTotals));

    const double seconds = MPI_Wtime() - wallStartTime;

    //- count() is the RANK-LOCAL population; the summary must not quote it
    //- as the global parcel count.
    PetscInt nParG = particles.particleCount();
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nParG, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0,
        "[main] done: steps=%d t=%.6e particles=%d wall=%.3f s",
        static_cast<int>(state.step),
        static_cast<double>(state.time),
        static_cast<int>(nParG),
        seconds
    );
    LOG
    (
        0,
        "[main] drift: mass=%.12e energy=%.12e (initial m=%.12e e=%.12e)",
        static_cast<double>(stateTotals.mass - initialMass),
        static_cast<double>(stateTotals.energy - initialEnergy),
        static_cast<double>(initialMass), static_cast<double>(initialEnergy)
    );
    //- The particle channel against the macroscopic ledger: the wave
    //- channel is stateTotals - particle, so this line is the split audit.
    LOG
    (
        0,
        "[main] particle channel: m=%.12e e=%.12e (stateTotals m=%.12e "
        "e=%.12e)",
        static_cast<double>(particleTotals.mass),
        static_cast<double>(particleTotals.energy),
        static_cast<double>(stateTotals.mass),
        static_cast<double>(stateTotals.energy)
    );
    //- B3 vacuum projection ledger (an event is one cell-step).
    PetscInt nProj = diag.vacuumProjections;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nProj, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    Real vac[2] = {diag.vacuumLedgerMass, diag.vacuumLedgerEnergy};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, vac, 2, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0,
        "[main] vacuum projection: events=%d ledger(m,E)=(%.12e,%.12e)",
        static_cast<int>(nProj),
        static_cast<double>(vac[0]), static_cast<double>(vac[1])
    );
    //- B4 wave-limiter activity.
    PetscInt lim[5] =
    {
        diag.thetaLimitedCells, diag.thetaLimitedFaces, diag.backtrackedCells,
        diag.positivityLimitedCells, diag.positivityLimitedFaces
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, lim, 5, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] wave limiter: thetaLimitedCells=%d thetaLimitedFaces=%d "
        "backtrack=%d positivityLimitedCells=%d positivityLimitedFaces=%d",
        static_cast<int>(lim[0]), static_cast<int>(lim[1]),
        static_cast<int>(lim[2]), static_cast<int>(lim[3]),
        static_cast<int>(lim[4])
    );
    PetscInt nPosFb = diag.positivityFallbacks;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nPosFb, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] positivity fallback: events=%d",
        static_cast<int>(nPosFb)
    );
    //- interfaceState fallbacks (must be zero in healthy runs) and B4
    //- base states the factor cannot repair.
    PetscInt ifb[2] = {diag.interfaceFallbacks, diag.invalidBaseCells};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, ifb, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] interface fallback: events=%d invalidBaseCells=%d",
        static_cast<int>(ifb[0]), static_cast<int>(ifb[1])
    );
    //- Envelope activity (cell visits) of the unified admissible primitive
    //- used by the kinetic context (CFL, nu, horizon, relaxation target and
    //- source sampling).  The conserved total update itself is not clamped.
    PetscInt cl[2] =
    {
        kinetics.clampedTemperature(), kinetics.clampedVelocity()
    };
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, cl, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
        )
    );
    LOG
    (
        0, "[main] envelope clamps: T=%d |U|=%d (cell visits)",
        static_cast<int>(cl[0]), static_cast<int>(cl[1])
    );

    //- B4 conservation audit.  Both channels are metered at the
    //- boundary (wave + parcel mass and energy) as is the vacuum
    //- projection, so the residual is a genuine defect of the discrete
    //- update in BOTH budgets.
    Real boundOut = boundary.ledger.waveTotal()
                  + boundary.ledger.particleTotal();
    Real boundEnergyOut = boundary.ledger.waveEnergyTotal()
                        + boundary.ledger.particleEnergyTotal();
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, &boundOut, 1, MPIU_REAL, MPI_SUM,
            PETSC_COMM_WORLD
        )
    );
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, &boundEnergyOut, 1, MPIU_REAL, MPI_SUM,
            PETSC_COMM_WORLD
        )
    );
    const Real defectM = (stateTotals.mass - initialMass) + vac[0] + boundOut;

    //- No model term is subtracted here: the total state is advanced by the
    //- metered wave and parcel fluxes only, so both residuals are genuine
    //- defects of the discrete update.
    const Real defectE = (stateTotals.energy - initialEnergy) + vac[1] + boundEnergyOut;
    const Real scaleM = std::max(Real(1.0), std::fabs(initialMass));
    const Real scaleE = std::max(Real(1.0), std::fabs(initialEnergy));
    const bool massOk = std::fabs(defectM) <= props.defectTol*scaleM;
    const bool energyOk = std::fabs(defectE) <= props.defectTol*scaleE;
    LOG
    (
        0, "[main] defect audit: mass=%.6e (rel %.3e) energy=%.6e "
        "(rel %.3e) tol=%.1e -> %s",
        static_cast<double>(defectM),
        static_cast<double>(defectM/scaleM),
        static_cast<double>(defectE),
        static_cast<double>(defectE/scaleE),
        static_cast<double>(props.defectTol),
        (massOk && energyOk) ? "PASS" : "FAIL"
    );
    if (!massOk)
    {
        WARN
        (
            "mass defect %.6e exceeds defectTol=%.1e x initial mass; "
            "boundary out=%.6e vacuum ledger=%.6e",
            static_cast<double>(defectM),
            static_cast<double>(props.defectTol),
            static_cast<double>(boundOut), static_cast<double>(vac[0])
        );
    }
    if (!energyOk)
    {
        WARN
        (
            "energy defect %.6e exceeds defectTol=%.1e x initial "
            "energy; boundary out=%.6e vacuum ledger=%.6e",
            static_cast<double>(defectE),
            static_cast<double>(props.defectTol),
            static_cast<double>(boundEnergyOut),
            static_cast<double>(vac[1])
        );
    }

    return PETSC_SUCCESS;
}

}
