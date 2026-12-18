#include "operators/particle/particleOperator.H"
#include "numerics/reconstruction.H"
#include "numerics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- The particle cloud itself: construction, per-cell budget, the step
//- driver and the survival (relaxation sink) of each parcel.
namespace wpd
{

ParticleOperator::ParticleOperator
(
    Mesh&                 meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BoundaryConditionSet&          boundaryConditionsIn,
    BoundaryRuntime&      boundaryIn,
    ParticlePopulation&   particlePopulationIn,
    ParticleWorkspace&    particleWorkspaceIn
)
:
    mesh(&meshIn),
    props(&propsIn),
    gas(gasIn),
    boundaryConditions(&boundaryConditionsIn),
    boundary(&boundaryIn),
    pop(particlePopulationIn),
    particleWorkspace(particleWorkspaceIn),
    x(particlePopulationIn.x),
    y(particlePopulationIn.y),
    z(particlePopulationIn.z),
    vx(particlePopulationIn.vx),
    vy(particlePopulationIn.vy),
    vz(particlePopulationIn.vz),
    internalEnergy(particlePopulationIn.internalEnergy),
    mass(particlePopulationIn.mass),
    cell(particlePopulationIn.cell),
    rngKey(particlePopulationIn.rngKey),
    alive(particlePopulationIn.alive),
    aliveCount(particlePopulationIn.aliveCount),
    crossedMass(particleWorkspaceIn.crossedMass),
    crossedEnergy(particleWorkspaceIn.crossedEnergy),
    crossedMomentum(particleWorkspaceIn.crossedMomentum),
    cellMass(particleWorkspaceIn.cellMass),
    massScale(particleWorkspaceIn.massScale),
    nScale(particleWorkspaceIn.nScale),
    cachedMoments(particleWorkspaceIn.moments),
    momentsCacheValid(particleWorkspaceIn.momentsFresh),
    reweightCellHead(particleWorkspaceIn.reweightCellHead),
    reweightCellNext(particleWorkspaceIn.reweightCellNext),
    outbox(particleWorkspaceIn.outbox),
    processorRank(particleWorkspaceIn.processorRank),
    processorFaceById(particleWorkspaceIn.processorFaceById),
    processorFaceMapReady(particleWorkspaceIn.processorFaceMapReady),
    nRelaxationSink(particleWorkspaceIn.nRelaxationSink),
    nSymmetryHits(particleWorkspaceIn.nSymmetryHits),
    nDiffuseWallHits(particleWorkspaceIn.nDiffuseWallHits),
    nVacuumEscapes(particleWorkspaceIn.nVacuumEscapes),
    pSymmetryImpulse(particleWorkspaceIn.pSymmetryImpulse),
    nMigratedOut(particleWorkspaceIn.nMigratedOut),
    nMigratedIn(particleWorkspaceIn.nMigratedIn)
{
    const PetscInt nf = mesh->nFaces;
    LOG(0, "[particles] cloud initialised on %d cells, %d faces",
              static_cast<int>(mesh->nCells), static_cast<int>(nf));

    int nRanks = 1;
    MPI_Comm_size(mesh->comm, &nRanks);
    const PetscInt autoRounds =
        std::max<PetscInt>(50, static_cast<PetscInt>(nRanks));
    migrationRoundLimit = (props->maxMigrationRounds > 0)
        ? props->maxMigrationRounds
        : autoRounds;
    LOG
    (
        0, "[particles] migration round limit: %d (%s)",
        static_cast<int>(migrationRoundLimit),
        (props->maxMigrationRounds > 0)
            ? "configured" : "auto=max(50,nRanks)"
    );
}

PetscErrorCode ParticleOperator::sampleSource
(
    const Real     dt,
    const PetscInt step,
    const bool     initial
)
{
    //- Eq.(67),(75): the source is sampled from the START-of-step state, so
    //- it neither flies nor undergoes survival until the next step.
    PetscCall(sampleWPD
    (
        dt, step,
        stepFrame->kinetic->horizon.betaCellField(),
        stepFrame->kinetic->horizon.horizonTimeField(),
        stepFrame->kinetic->nu, *stepFrame->alphaSrc,
        *stepFrame->horizonTimeRate, *stepFrame->horizonTimeGrad, *stepFrame->total,
        *stepFrame->target, *stepFrame->cellGradients, *stepFrame->parcelMassCell,
        initial
    ));

    return PETSC_SUCCESS;
}

ParticlePassResult ParticleOperator::advance
(
    const Real                   dt,
    const PetscInt               step,
    const std::vector<PetscInt>& processorRankIn,
    const StepFrame&             stepFrame
)
{
    //- The frozen step context, needed by sampleSource below.
    this->stepFrame = &stepFrame;

    //- Every operation below may change the population or the parcel
    //- state, so the moments cached by the previous reweight are stale.
    particleWorkspace.momentsFresh = false;

    if (initialPending)
    {
        //- P^0 = e^{-eta} G from the initial Maxwellian (alpha = 1).
        sampleSource(dt, step, true);
        initialPending = PETSC_FALSE;
        //- moments() has only seen the empty cloud so far; refresh the
        //- per-cell mass before the reconcile below reads it.
        refreshLiveMass();
    }

    //- Keep the particle mass inside its only admissible bound, P <= U.  The
    //- e^{-eta} target itself is anchored in sampleSource against the live
    //- parcel mass; this reconcile only enforces the global mass bound.
    reconcileParticleMass(*stepFrame.parcelMassTarget);

    particleWorkspace.resetLedger();

    //- Eq.(73): every persistent parcel flies for the full dt; all face
    //- crossings along that trajectory contribute to the MC flux F_P.
    processorRank = processorRankIn;
    evolve(dt, step);

    exchangeParticles(step);

    //- Inlet parcels enter during the step and are placed at their end-of-step
    //- penetration depth, so they must be injected after evolve() instead of
    //- being advected for another full dt in the same step.
    injectInflow
    (
        dt, step, stepFrame.kinetic->horizon.betaCellField(),
        *stepFrame.parcelMassCell
    );

    //- Eq.(74): survival uses the frozen collision rate nu_i of the terminal
    //- owned cell of the trajectory flown above.
    applySurvival(dt, step, stepFrame.kinetic->nu);

    if (pop.needsCompact()) pop.compact();

    //- Eq.(67),(75): sample the new source from the start-of-step state.
    sampleSource(dt, step, false);

    reweight(*stepFrame.parcelCountTarget, step);

    //- Counters of the completed pass, reported by StepResult.
    ParticlePassResult result;
    result.relaxationSink     = nRelaxationSink;
    result.symmetryHits      = nSymmetryHits;
    result.diffuseWallHits  = nDiffuseWallHits;
    result.vacuumEscapes = nVacuumEscapes;
    result.migratedOut  = nMigratedOut;
    result.migratedIn   = nMigratedIn;
    result.symmetryImpulse   = pSymmetryImpulse;
    result.parcelCount     = aliveCount;
    return result;
}

PetscErrorCode ParticleOperator::evolve
(
    const Real dt,
    const PetscInt step
)
{
    LOG(2, "[particles] evolve Eq.(73): step=%d dt=%.6e aliveCount=%d",
              static_cast<int>(step), static_cast<double>(dt),
              static_cast<int>(aliveCount));

    nSymmetryHits = 0;
    nDiffuseWallHits = 0;
    nVacuumEscapes = 0;
    pSymmetryImpulse = 0;
    outbox.clear();
    nMigratedOut = 0;
    nMigratedIn = 0;

    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    const std::uint64_t streamBase = stepStreamSeed(props->seed, step, 1);
    for (PetscInt ip = 0; ip < n0; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells, mesh->comm, PETSC_ERR_PLIB,
            "particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );

        //- Deferred reconcile surplus: only parcels that existed before the
        //- inflow injection (ip < nScale) are rescaled.
        if (ip < nScale) mass[ip] *= massScale[c];

        PetscCall(fly(ip, dt, streamBase));
    }

    LOG
    (
        2,
        "[particles] full-dt transport done: alive=%d specHits=%d "
        "diffHits=%d vacuumEscapes=%d symmetryImpulse=%.6e",
        static_cast<int>(aliveCount), static_cast<int>(nSymmetryHits),
        static_cast<int>(nDiffuseWallHits),
        static_cast<int>(nVacuumEscapes), static_cast<double>(pSymmetryImpulse)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleOperator::applySurvival
(
    const Real dt,
    const PetscInt step,
    const std::vector<Real>& nu
)
{
    PetscCheck
    (
        nu.size() >= static_cast<std::size_t>(mesh->nCells), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE, "applySurvival: nu has %d entries for %d cells",
        static_cast<int>(nu.size()), static_cast<int>(mesh->nCells)
    );

    nRelaxationSink = 0;
    PetscInt candidates = 0, survived = 0;
    Real absorbedMass = 0, survivedMass = 0, rMin = 1, rMax = 0;

    //- sampleWPD needs the post-survival live mass.  Accumulate it in this
    //- same ip-ascending sweep, exactly as refreshLiveMass did after compact;
    //- skipping dead entries preserves each cell's addition order and values.
    cellMass.assign(static_cast<std::size_t>(mesh->nCells), Real(0));

    //- nu is frozen within the step, so the survival probability depends on
    //- the terminal cell only: one exp per cell instead of one per parcel.
    const std::uint64_t streamBase = stepStreamSeed(props->seed, step, 2);
    std::vector<Real> survive(static_cast<std::size_t>(mesh->nCells), Real(1));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (mesh->isOwned(c)) survive[c] = std::exp(-dt*nu[c]);
    }

    for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells && mesh->isOwned(c), mesh->comm,
            PETSC_ERR_PLIB,
            "applySurvival: particle %d terminal cell %d is invalid or unowned",
            static_cast<int>(ip), static_cast<int>(c)
        );
        const Real rate = nu[c];
        PetscCheck
        (
            rate >= 0 && std::isfinite(rate), mesh->comm, PETSC_ERR_FP,
            "applySurvival: invalid collision rate %.6e in cell %d",
            static_cast<double>(rate), static_cast<int>(c)
        );
        const Real r = survive[c];
        rMin = std::min(rMin, r);
        rMax = std::max(rMax, r);
        ++candidates;

        if (r >= 1.0)
        {
            ++survived;
            survivedMass += mass[ip];
            cellMass[c] += mass[ip];
            continue;
        }

        Rng rng(cellStreamSeed(streamBase, rngKey[ip]));
        if (rng.uniform01() < r)
        {
            ++survived;
            survivedMass += mass[ip];
            cellMass[c] += mass[ip];
        }
        else
        {
            alive[ip] = 0;
            --aliveCount;
            ++nRelaxationSink;
            absorbedMass += mass[ip];
        }
    }

    if (debugLevel() >= 2)
    {
        PetscInt counts[3] = {candidates, survived, nRelaxationSink};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, mesh->comm
        ));
        Real masses[2] = {survivedMass, absorbedMass};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, masses, 2, MPIU_REAL, MPI_SUM, mesh->comm
        ));
        Real rBounds[2] = {rMin, rMax};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, rBounds, 1, MPIU_REAL, MPI_MIN, mesh->comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, rBounds + 1, 1, MPIU_REAL, MPI_MAX, mesh->comm
        ));
        LOG
        (
            2, "[particles] survival Eq.(74): step=%d candidates=%d survived=%d "
            "relaxationSink=%d massSurvived=%.6e massAbsorbed=%.6e r=[%.4e,%.4e]",
            static_cast<int>(step), static_cast<int>(counts[0]),
            static_cast<int>(counts[1]), static_cast<int>(counts[2]),
            static_cast<double>(masses[0]), static_cast<double>(masses[1]),
            static_cast<double>(rBounds[0]), static_cast<double>(rBounds[1])
        );
    }
    return PETSC_SUCCESS;
}

}
