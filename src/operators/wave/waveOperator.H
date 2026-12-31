#ifndef UNILOWP_WAVE_OPERATOR_H
#define UNILOWP_WAVE_OPERATOR_H

#include <petsc.h>

#include <vector>

#include "numerics/boundaryClosure.H"
#include "config/gasModel.H"
#include "core/mesh.H"
#include "numerics/wallSolve.H"
#include "operators/particle/particleWorkspace.H"
#include "state/quietRegime.H"
#include "config/caseConfig.H"
#include "numerics/reconstruction.H"
#include "state/runState.H"
#include "step/stepWorkspace.H"
#include "state/boundaryRuntime.H"
#include "step/stepDiagnostics.H"
#include "operators/wave/wallProps.H"
#include "operators/wave/fluxPositivityLimiter.H"
#include "operators/wave/waveOutflowLimiter.H"

namespace unilowp
{

class WaveOperator
{
public:

    WaveOperator
    (
        Mesh&                 meshIn,
        const CaseConfig&          propsIn,
        const GasModel&       gasIn,
        const BoundaryConditionSet&          boundaryConditionsIn,
        Reconstruction&       reconstructionIn,
        const RunState&       runStateIn,
        StepWorkspace&        stepWorkspaceIn,
        ParticleWorkspace&    particleWorkspaceIn,
        BoundaryRuntime&      boundaryRuntimeIn
    );

    //- Eq.(51): accumulate -(dt/V) sum_f A_f (F_W + F_P) into increment.
    PetscErrorCode computeFlux(const Real dt, const PetscInt step);

    //- Prepare the per-step wall diagnostic storage.
    void initializeWallDiagnostics();

    //- Per-wall-face diagnostics for the current time step and their mesh
    //- face indices.  Online time accumulation is owned by RunLoop.
    std::vector<WallProps::Data> wallDiag;
    std::vector<PetscInt>        wallDiagFace;

    //- Per-step wave mass/positivity limiter activity of the last computeFlux() call.
    WaveStepDiagnostics diagnostics() const
    {
        WaveStepDiagnostics d;
        d.thetaLimitedCells  = nThetaLimited;
        d.thetaLimitedFaces  = nThetaFaces;
        d.energyLimitedCells = nEnergyLimited;
        d.positivityLimitedCells    = nPosLimited;
        d.positivityLimitedFaces    = nPosFaces;
        d.interfaceFallbacks  = nInterfaceFallbacks;
        d.invalidBaseCells     = nInvalidBaseCells;
        return d;
    }

private:

    Real computeCellNu(const int c) const;

    //- Per-face wave pass helpers operate on the shared scratch arrays in buf.
    PetscErrorCode computeInternalWaveFaces
    (
        const Real dt,
        const PetscInt nf,
        const Vec3& planeNormal
    );
    PetscErrorCode computeProcessorWaveFaces
    (
        const Real dt,
        const PetscInt nf,
        const Vec3& planeNormal
    );
    PetscErrorCode computeBoundaryWaveFaces
    (
        const Real dt,
        const PetscInt nf,
        const Vec3& planeNormal
    );
    PetscErrorCode applyWaveDonorBudget
    (
        const Real dt,
        const PetscInt nf
    );
    PetscErrorCode applyPositivityAndAccumulate
    (
        const Real dt,
        const PetscInt nf
    );
    PetscErrorCode computeWallAndBoundaryLedger
    (
        const Real dt,
        const PetscInt step,
        const PetscInt nf
    );

    Mesh&                        mesh;
    const CaseConfig&                 props;
    const GasModel&              gas;
    Reconstruction&              reconstruction;
    //- Owned conserved book U.
    const std::vector<ConservedState>&     total;
    //- Quiet-background reference layer (quiescent face test and state).
    const QuietRegime&                     quiet;
    //- Eq.(51) per-step increment accumulator (StepWorkspace).
    std::vector<ConservedState>&           increment;
    //- Frozen start-of-step kinetic context (StepWorkspace::kinetic).
    const KineticHorizon&        horizon;
    const std::vector<Real>&     nu;
    //- Per-face parcel crossings of the current step.
    const ParticleWorkspace&     particleWorkspace;
    //- Per-step mutable boundary state: the solved wall temperatures and the
    //- cumulative per-patch mass leaving the domain, both channels
    //- (boundary.ledger).
    BoundaryRuntime&             boundary;
    PetscInt                     nd;

    //- Ghost closure and one-sided particle correction of every boundary
    //- face (numerics/wallSolve.H).
    WallSolve             wallSolve;
    FluxPositivityLimiter positivityLimiter;
    WaveOutflowLimiter    outflowLimiter;

    //- Per-face scratch of the wave pass, sized to mesh.nFaces.
    struct Buffers
    {
        std::vector<Real> faceMassFlux;
        std::vector<Real> faceEnergyFlux;
        std::vector<Vec3> faceMom;
        std::vector<Vec3> wallCorrMom;
        std::vector<Real> wallCorrEnergy;
        std::vector<Real> wallRhoF;
        std::vector<Real> wallTF;
        std::vector<Vec3> wallUF;
        //- Flux bookkeeping of the wave pass (applied per-face step fluxes).
        std::vector<Real> faceStepMass;
        std::vector<Real> faceStepEnergy;
        std::vector<Vec3> faceStepMomentum;

        //- Donor-limited wave-only step flux; positivity-scaled values (p*wave) are booked
        //- into the wave boundary ledger so both ledger channels share the
        //- exact positivity factor p applied to the face increment.
        std::vector<Real> wavePreFm;
        std::vector<Real> wavePreFe;
        //- Wave mass limiter: outflow budget of every cell and the factor it
        //- implies (per cell, then per face after the ghost exchange).
        std::vector<Real> outWaveMass;
        std::vector<Real> outWaveEnergy;
        std::vector<Vec3> outWaveMom;
        std::vector<Real> outParticleMass;
        std::vector<Real> outParticleEnergy;
        std::vector<Vec3> outParticleMomentum;
        std::vector<Real> cellTheta;
        //- Symmetric positivity limiter: per-face factor (one factor per face).
        std::vector<Real> facePos;
    };
    Buffers buf;

    //- Diagnostics of the last wave mass/positivity limiter pass.
    PetscInt nThetaLimited = 0;   // cells whose theta < 1 (mass or energy)
    PetscInt nEnergyLimited = 0;  // cells whose theta fell below mass budget for eInt
    PetscInt nThetaFaces = 0;     // faces whose flux was scaled
    PetscInt nPosLimited = 0;     // cells whose positivity factor < 1
    PetscInt nPosFaces = 0;       // faces scaled by the positivity factor
    PetscInt nInterfaceFallbacks = 0;         // interfaceState fallbacks this step
    PetscInt nInvalidBaseCells = 0;        // non-realizable positivity base states this step
    PetscInt nWallMassResidual = 0;    // wall faces with nonzero wave mass flux

    void reserve(const PetscInt nFaces);
};

}

#endif
