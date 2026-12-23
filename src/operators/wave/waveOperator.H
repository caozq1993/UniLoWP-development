#ifndef WPD_WAVE_OPERATOR_H
#define WPD_WAVE_OPERATOR_H

#include <petsc.h>

#include <vector>

#include "numerics/boundaryClosure.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "numerics/wallSolve.H"
#include "operators/particle/particleWorkspace.H"
#include "config/caseConfig.H"
#include "numerics/reconstruction.H"
#include "state/runState.H"
#include "step/stepWorkspace.H"
#include "state/boundaryRuntime.H"
#include "step/stepDiagnostics.H"
#include "operators/wave/wallProps.H"

namespace wpd
{

class WaveOperator
{
public:

    WaveOperator
    (
        Mesh&                 meshIn,
        const Props&          propsIn,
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

    //- Per-step mass-limiter activity of the last computeFlux() call (B4).
    WaveStepDiagnostics diagnostics() const
    {
        WaveStepDiagnostics d;
        d.thetaLimitedCells  = nThetaLimited;
        d.thetaLimitedFaces  = nThetaFaces;
        d.backtrackedCells   = nEnergyBacktrack;
        d.positivityLimitedCells    = nPosLimited;
        d.positivityLimitedFaces    = nPosFaces;
        d.interfaceFallbacks  = nInterfaceFallbacks;
        d.invalidBaseCells     = nInvalidBaseCells;
        return d;
    }

private:

    Mesh&                        mesh;
    const Props&                 props;
    const GasModel&              gas;
    const BoundaryConditionSet&                 boundaryConditions;
    Reconstruction&              reconstruction;
    //- Owned conserved book U.
    const std::vector<ConservedState>&     total;
    //- Analytic background-component mask and equilibrium state.
    const std::vector<CellMode>&           cellMode;
    const std::vector<ConservedState>&     backgroundState;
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
        //- Flux bookkeeping of the wave pass.
        std::vector<Real> fm;
        std::vector<Real> fe;
        std::vector<Vec3> fpv;
        //- Total (wave + particle) step flux after the B3 donor theta,
        //- before the symmetric B4 realizability factor.
        std::vector<Real> preFm;
        std::vector<Real> preFe;
        std::vector<Vec3> preFpv;
        //- B3 mass limiter: outflow budget of every cell and the factor it
        //- implies (per cell, then per face after the ghost exchange).
        std::vector<Real> outWaveMass;
        std::vector<Real> outWaveEnergy;
        std::vector<Vec3> outWaveMom;
        std::vector<Real> outParticleMass;
        std::vector<Real> outParticleEnergy;
        std::vector<Vec3> outParticleMomentum;
        std::vector<Real> cellTheta;
        std::vector<Real> faceTheta;
        //- B4 symmetric positivity limiter: per-cell factor and the per-face
        //- minimum of the two sides (conservative, one factor per face).
        std::vector<Real> cellPos;
        std::vector<Real> facePos;
    };
    Buffers buf;

    //- Diagnostics of the last mass-limiter pass (B4).
    PetscInt nThetaLimited = 0;   // cells whose theta < 1 (mass or energy)
    PetscInt nEnergyBacktrack = 0;// cells whose theta was halved for eInt
    PetscInt nThetaFaces = 0;     // faces whose flux was scaled
    PetscInt nPosLimited = 0;     // cells whose positivity factor < 1
    PetscInt nPosFaces = 0;       // faces scaled by the positivity factor
    PetscInt nInterfaceFallbacks = 0;         // interfaceState fallbacks this step
    PetscInt nInvalidBaseCells = 0;        // non-realizable B4 base states this step
    PetscInt nWallMassResidual = 0;    // wall faces with nonzero wave mass flux

    void reserve(const PetscInt nFaces);
};

}

#endif
