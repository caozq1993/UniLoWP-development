#ifndef WPD_PARTICLE_OPERATOR_H
#define WPD_PARTICLE_OPERATOR_H

#include <petsc.h>

#include <cstdint>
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
    PetscInt relaxationSink     = 0;
    PetscInt symmetryHits      = 0;
    PetscInt diffuseWallHits  = 0;
    PetscInt vacuumEscapes = 0;
    PetscInt migratedOut  = 0;
    PetscInt migratedIn   = 0;
    Real     symmetryImpulse   = 0;
    PetscInt parcelCount     = 0;
};

//- The particle half of Eq.(51): inlet metering, Eq.(73)-(75) transport,
//- survival, source sampling and the live-count control.  Fixed internal
//- sequence (sampleSource -> reconcile -> inject -> evolve -> exchange ->
//- survival -> compact -> source -> reweight); the ordering is part of the
//- algorithm, not a configurable pipeline.
//-
//- It references ParticlePopulation (persistent) and ParticleWorkspace
//- (step-local) without owning particle data.
class ParticleOperator
{
public:

    ParticleOperator
    (
        Mesh&                 meshIn,
        const Props&          propsIn,
        const GasModel&       gasIn,
        const BoundaryConditionSet&          boundaryConditionsIn,
        BoundaryRuntime&      boundaryIn,
        ParticlePopulation&   particlePopulationIn,
        ParticleWorkspace&    particleWorkspaceIn
    );

    //- One full particle pass of the step.  `processorRankIn` is the cell -> rank
    //- map the parcels need across processor faces.
    ParticlePassResult advance
    (
        const Real                   dt,
        const PetscInt               step,
        const std::vector<PetscInt>& processorRankIn,
        const StepFrame&             stepFrame
    );

    //- Restart carries the parcel population, so P^0 must not be reseeded
    //- from a fresh Maxwellian.
    void skipInitialSample() { initialPending = PETSC_FALSE; }

    //- U_P of the current population: the reweight cache when fresh, else a
    //- full sweep (initialize and restart, where no reweight has run yet).
    PetscErrorCode particleMoments(std::vector<ConservedState>& wp);

    //- Recompute cellMass alone, for the step-1 refresh after the initial
    //- particle seeding (moments() has only seen the empty cloud by then).
    PetscErrorCode refreshLiveMass();

    //- ---- particle-cloud member aliases ---------------------------------
    //- Bodies of the ported algorithm functions use these names verbatim.
    Mesh* mesh;
    const Props* props;
    GasModel gas;
    const BoundaryConditionSet* boundaryConditions;
    BoundaryRuntime* boundary;

    ParticlePopulation& pop;
    ParticleWorkspace&  particleWorkspace;

    std::vector<Real>& x;
    std::vector<Real>& y;
    std::vector<Real>& z;
    std::vector<Real>& vx;
    std::vector<Real>& vy;
    std::vector<Real>& vz;
    std::vector<Real>& internalEnergy;
    std::vector<Real>& mass;
    std::vector<PetscInt>& cell;
    std::vector<std::uint64_t>& rngKey;
    std::vector<unsigned char>& alive;
    PetscInt& aliveCount;

    std::vector<Real>& crossedMass;
    std::vector<Real>& crossedEnergy;
    std::vector<Vec3>& crossedMomentum;

    std::vector<Real>& cellMass;
    std::vector<Real>& massScale;
    PetscInt& nScale;

    std::vector<ConservedState>& cachedMoments;      // -> particleWorkspace.moments (name preserved)
    bool& momentsCacheValid;                   // -> particleWorkspace.momentsFresh (name preserved)

    std::vector<PetscInt>& reweightCellHead;
    std::vector<PetscInt>& reweightCellNext;

    std::vector<Migrant>& outbox;
    std::vector<PetscInt>& processorRank;
    std::unordered_map<std::uint64_t, PetscInt>& processorFaceById;
    bool& processorFaceMapReady;

    PetscInt& nRelaxationSink;
    PetscInt& nSymmetryHits;
    PetscInt& nDiffuseWallHits;
    PetscInt& nVacuumEscapes;
    Real& pSymmetryImpulse;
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

    //- Algorithm bodies live in the per-topic .C files.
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
        const std::vector<ConservedState>&     tot,
        const std::vector<RelaxTarget>& target,
        const std::vector<CellGradient>& grad,
        const std::vector<Real>&     mParcel,
        const bool                   initial
    );
    PetscErrorCode reconcileParticleMass(const std::vector<Real>& massCap);
    PetscErrorCode exchangeParticles(const PetscInt step);
    PetscErrorCode injectInflow
    (
        const Real               dt,
        const PetscInt           step,
        const std::vector<Real>& betaCell,
        const std::vector<Real>& mParcel
    );
    PetscErrorCode reweight
    (
        const std::vector<Real>& countTarget,
        const PetscInt           step
    );

    PetscBool initialPending = PETSC_TRUE;
    const StepFrame* stepFrame = nullptr;
    PetscInt migrationRoundLimit = 50;
};

//- Heat flux (and optional pressure tensor) of the particle ensemble
//- against the given macroscopic state.  Free function: Kinetics::prepare
//- consumes it BEFORE the particle pass of the same step, from the
//- start-of-step population.
PetscErrorCode particleHeatFlux
(
    const ParticlePopulation& pop,
    const Mesh&               mesh,
    const std::vector<ConservedState>&  tot,
    std::vector<Vec3>&        q,
    std::vector<SymTensor>*   pi = nullptr
);

}

#endif
