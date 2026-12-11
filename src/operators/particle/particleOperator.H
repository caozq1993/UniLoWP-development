#ifndef WPD_PARTICLE_OPERATOR_H
#define WPD_PARTICLE_OPERATOR_H

#include <petsc.h>

#include <vector>

#include "config/caseConfig.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "numerics/boundaryClosure.H"
#include "state/boundaryRuntime.H"
#include "state/particlePopulation.H"
#include "step/stepFrame.H"
#include "operators/particle/particleWorkspace.H"

// WPD Part I particle component (arXiv:2606.26915 Sec. 2-3)
namespace wpd
{

//- Counters of one completed particle pass, reported by StepResult.
struct ParticlePassResult
{
    PetscInt absorbed     = 0;
    PetscInt symHits      = 0;
    PetscInt diffuseHits  = 0;
    PetscInt vacuumEscape = 0;
    PetscInt migratedOut  = 0;
    PetscInt migratedIn   = 0;
    Real     symImpulse   = 0;
    PetscInt nParcels     = 0;
};

//- The particle half of Eq.(51): inlet metering, Eq.(73)-(75) transport,
//- survival, source sampling and the live-count control.  Fixed internal
//- sequence (sampleSource -> reconcile -> inject -> evolve -> exchange ->
//- survival -> compact -> source -> reweight); the ordering is part of the
//- algorithm, not a configurable pipeline.
//-
//- The operator owns no particle data: it references ParticlePopulation
//- (persistent) and ParticleWorkspace (step-local).  The alias references
//- below keep the ORIGINAL member names of the former ParticleCloud, so the
//- ported algorithm bodies stay verbatim.
class ParticleOperator
{
public:

    ParticleOperator
    (
        Mesh&                 meshIn,
        const Props&          propsIn,
        const GasModel&       gasIn,
        const BcSet&          bcsIn,
        BoundaryRuntime&      boundaryIn,
        ParticlePopulation&   popIn,
        ParticleWorkspace&    wsIn
    );

    //- One full particle pass of the step.  `procRankIn` is the cell -> rank
    //- map the parcels need across processor faces.
    ParticlePassResult advance
    (
        const Real                   dt,
        const PetscInt               step,
        const std::vector<PetscInt>& procRankIn,
        const StepFrame&             fr
    );

    //- Restart carries the parcel population, so P^0 must not be reseeded
    //- from a fresh Maxwellian.
    void skipInitialSample() { initialPending = PETSC_FALSE; }

    //- U_P of the current population: the reweight cache when fresh, else a
    //- full sweep (initialize and restart, where no reweight has run yet).
    PetscErrorCode particleMoments(std::vector<Cons>& wp);

    //- Recompute cellMass alone, for the step-1 refresh after the initial
    //- particle seeding (moments() has only seen the empty cloud by then).
    PetscErrorCode refreshLiveMass();

    //- ---- aliases with the ORIGINAL ParticleCloud member names ----------
    //- Bodies of the ported algorithm functions use these names verbatim.
    Mesh* mesh;
    const Props* props;
    GasModel gas;
    const BcSet* bcs;
    BoundaryRuntime* boundary;

    ParticlePopulation& pop;
    ParticleWorkspace&  ws;

    std::vector<Real>& x;
    std::vector<Real>& y;
    std::vector<Real>& z;
    std::vector<Real>& vx;
    std::vector<Real>& vy;
    std::vector<Real>& vz;
    std::vector<Real>& ei;
    std::vector<Real>& mass;
    std::vector<PetscInt>& cell;
    std::vector<PetscInt>& RNGKey;
    std::vector<unsigned char>& alive;
    PetscInt& nAlive;

    std::vector<Real>& crossedMass;
    std::vector<Real>& crossedEnergy;
    std::vector<Vec3>& crossedMomentum;

    std::vector<Real>& cellMass;
    std::vector<Real>& massScale;
    PetscInt& nScale;

    std::vector<Cons>& momentsCache;      // -> ws.moments (name preserved)
    bool& momentsValid;                   // -> ws.momentsFresh (name preserved)

    std::vector<PetscInt>& reweightHead;
    std::vector<PetscInt>& reweightNext;

    std::vector<Migrant>& outbox;
    std::vector<PetscInt>& procRank;
    std::unordered_map<std::uint64_t, PetscInt>& procFaceById;
    bool& procFaceMapReady;

    PetscInt& nAbsorbed;
    PetscInt& nSymHits;
    PetscInt& nDiffuseHits;
    PetscInt& nVacuumEscape;
    Real& pSymImpulse;
    PetscInt& nMigratedOut;
    PetscInt& nMigratedIn;

private:

    PetscErrorCode sampleSource
    (
        const Real     dt,
        const PetscInt step,
        const bool     initial
    );

    PetscErrorCode fly
    (
        PetscInt&          ip,
        const Real         travel,
        const std::uint64_t streamBase
    );

    PetscErrorCode collideWall(PetscInt ip, Rng& rng, const PetscInt face);

    //- Ported algorithm bodies (bodies live in the per-topic .C files).
    PetscErrorCode evolve(const Real dt, const PetscInt step);
    PetscErrorCode applySurvival
    (
        const Real     dt,
        const PetscInt step,
        const std::vector<Real>& nu
    );
    PetscErrorCode sampleWPD
    (
        const Real                   dt,
        const PetscInt               step,
        const std::vector<Real>&     betaCell,
        const std::vector<Real>&     horizonTime,
        const std::vector<Real>&     nu,
        const std::vector<Real>&     alpha,
        const std::vector<Real>&     horizonTimeRate,
        const std::vector<Vec3>&     horizonTimeGrad,
        const std::vector<Cons>&     tot,
        const std::vector<RelaxTarget>& target,
        const std::vector<CellGrad>& grad,
        const std::vector<Real>&     mParcel,
        const bool                   initial
    );
    PetscErrorCode reconcileParticleMass(const std::vector<Real>& massCap);
    PetscErrorCode exchangeParticles(const PetscInt step);
    PetscErrorCode injectInflow
    (
        const Real               dt,
        const PetscInt           step,
        const std::vector<Cons>& tot,
        const std::vector<Real>& betaCell,
        const std::vector<Real>& mParcel
    );
    PetscErrorCode reweight
    (
        const std::vector<Real>& countTarget,
        const PetscInt           step
    );

    PetscBool initialPending = PETSC_TRUE;
    const StepFrame* fr = nullptr;
};

//- Heat flux (and optional pressure tensor) of the particle ensemble
//- against the given macroscopic state.  Free function: Kinetics::prepare
//- consumes it BEFORE the particle pass of the same step, from the
//- start-of-step population.  (Was ParticleCloud::heatFlux.)
PetscErrorCode particleHeatFlux
(
    const ParticlePopulation& pop,
    const Mesh&               mesh,
    const std::vector<Cons>&  tot,
    std::vector<Vec3>&        q,
    std::vector<SymTensor>*   pi = nullptr
);

}

#endif
