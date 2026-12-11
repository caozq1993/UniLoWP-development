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
    const BcSet&          bcsIn,
    BoundaryRuntime&      boundaryIn,
    ParticlePopulation&   popIn,
    ParticleWorkspace&    wsIn
)
:
    mesh(&meshIn),
    props(&propsIn),
    gas(gasIn),
    bcs(&bcsIn),
    boundary(&boundaryIn),
    pop(popIn),
    ws(wsIn),
    x(popIn.x),
    y(popIn.y),
    z(popIn.z),
    vx(popIn.vx),
    vy(popIn.vy),
    vz(popIn.vz),
    ei(popIn.ei),
    mass(popIn.mass),
    cell(popIn.cell),
    RNGKey(popIn.RNGKey),
    alive(popIn.alive),
    nAlive(popIn.nAlive),
    crossedMass(wsIn.crossedMass),
    crossedEnergy(wsIn.crossedEnergy),
    crossedMomentum(wsIn.crossedMomentum),
    cellMass(wsIn.cellMass),
    massScale(wsIn.massScale),
    nScale(wsIn.nScale),
    momentsCache(wsIn.moments),
    momentsValid(wsIn.momentsFresh),
    reweightHead(wsIn.reweightHead),
    reweightNext(wsIn.reweightNext),
    outbox(wsIn.outbox),
    procRank(wsIn.procRank),
    procFaceById(wsIn.procFaceById),
    procFaceMapReady(wsIn.procFaceMapReady),
    nAbsorbed(wsIn.nAbsorbed),
    nSymHits(wsIn.nSymHits),
    nDiffuseHits(wsIn.nDiffuseHits),
    nVacuumEscape(wsIn.nVacuumEscape),
    pSymImpulse(wsIn.pSymImpulse),
    nMigratedOut(wsIn.nMigratedOut),
    nMigratedIn(wsIn.nMigratedIn)
{
    const PetscInt nf = mesh->nFaces;
    LOG(0, "[particles] cloud initialised on %d cells, %d faces",
              static_cast<int>(mesh->nCells), static_cast<int>(nf));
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
        fr->kinetic->horizon.betaCellField(),
        fr->kinetic->horizon.horizonTimeField(),
        fr->kinetic->nu, *fr->alphaSrc,
        *fr->horizonTimeRate, *fr->horizonTimeGrad, *fr->total,
        *fr->target, *fr->cgrad, *fr->parcelMassCell,
        initial
    ));

    return PETSC_SUCCESS;
}

ParticlePassResult ParticleOperator::advance
(
    const Real                   dt,
    const PetscInt               step,
    const std::vector<PetscInt>& procRankIn,
    const StepFrame&             fr
)
{
    //- The frozen step context, needed by sampleSource below.
    this->fr = &fr;

    //- Every operation below may change the population or the parcel
    //- state, so the moments cached by the previous reweight are stale.
    ws.momentsFresh = false;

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
    reconcileParticleMass(*fr.parcelMassTarget);

    ws.resetLedger();
    injectInflow
    (
        dt, step, *fr.total, fr.kinetic->horizon.betaCellField(),
        *fr.parcelMassCell
    );

    //- Eq.(73): every persistent parcel flies for the full dt; all face
    //- crossings along that trajectory contribute to the MC flux F_P.
    procRank = procRankIn;
    evolve(dt, step);

    exchangeParticles(step);

    //- Eq.(74): survival uses the frozen collision rate nu_i of the terminal
    //- owned cell of the trajectory flown above.
    applySurvival(dt, step, fr.kinetic->nu);

    if (pop.needsCompact()) pop.compact();

    //- Eq.(67),(75): sample the new source from the start-of-step state.
    sampleSource(dt, step, false);

    reweight(*fr.parcelCountTarget, step);

    //- Counters of the completed pass, reported by StepResult.
    ParticlePassResult res;
    res.absorbed     = nAbsorbed;
    res.symHits      = nSymHits;
    res.diffuseHits  = nDiffuseHits;
    res.vacuumEscape = nVacuumEscape;
    res.migratedOut  = nMigratedOut;
    res.migratedIn   = nMigratedIn;
    res.symImpulse   = pSymImpulse;
    res.nParcels     = nAlive;
    return res;
}

PetscErrorCode ParticleOperator::evolve
(
    const Real dt,
    const PetscInt step
)
{
    LOG(2, "[particles] evolve Eq.(73): step=%d dt=%.6e nAlive=%d",
              static_cast<int>(step), static_cast<double>(dt),
              static_cast<int>(nAlive));

    nSymHits = 0;
    nDiffuseHits = 0;
    nVacuumEscape = 0;
    pSymImpulse = 0;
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
        "diffHits=%d vacuumEscapes=%d symImpulse=%.6e",
        static_cast<int>(nAlive), static_cast<int>(nSymHits),
        static_cast<int>(nDiffuseHits),
        static_cast<int>(nVacuumEscape), static_cast<double>(pSymImpulse)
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

    nAbsorbed = 0;
    PetscInt candidates = 0, survived = 0;
    Real absorbedMass = 0, survivedMass = 0, rMin = 1, rMax = 0;

    //- nu is frozen within the step, so the survival probability depends on
    //- the terminal cell only: one exp per cell instead of one per parcel.
    const std::uint64_t streamBase = stepStreamSeed(props->seed, step, 2);
    std::vector<Real> survive(static_cast<std::size_t>(mesh->nCells), Real(1));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (mesh->owned(c)) survive[c] = std::exp(-dt*nu[c]);
    }

    for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < mesh->nCells && mesh->owned(c), mesh->comm,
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
            continue;
        }

        Rng rng(cellStreamSeed(streamBase, RNGKey[ip]));
        if (rng.uniform01() < r)
        {
            ++survived;
            survivedMass += mass[ip];
        }
        else
        {
            alive[ip] = 0;
            --nAlive;
            ++nAbsorbed;
            absorbedMass += mass[ip];
        }
    }

    if (debugLevel() >= 2)
    {
        PetscInt counts[3] = {candidates, survived, nAbsorbed};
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
            "absorbed=%d massSurvived=%.6e massAbsorbed=%.6e r=[%.4e,%.4e]",
            static_cast<int>(step), static_cast<int>(counts[0]),
            static_cast<int>(counts[1]), static_cast<int>(counts[2]),
            static_cast<double>(masses[0]), static_cast<double>(masses[1]),
            static_cast<double>(rBounds[0]), static_cast<double>(rBounds[1])
        );
    }
    return PETSC_SUCCESS;
}

}
