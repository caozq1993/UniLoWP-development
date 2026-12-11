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
        const BcSet&          bcsIn,
        Reconstruction&       reconIn,
        const RunState&       stIn,
        StepWorkspace&        wsIn,
        ParticleWorkspace&    pwsIn,
        BoundaryRuntime&      brIn
    );

    //- Eq.(51): accumulate -(dt/V) sum_f A_f (F_W + F_P) into
    //- increment.  `step`/`time` are diagnostic context only.
    PetscErrorCode computeFlux
    (
        const Real     dt,
        const PetscInt step,
        const Real     time
    );

    //- Size the wall-face diagnostics and fix the averaging window.
    void initializeWallDiagnostics();

    //- Per-wall-face instantaneous snapshot and its time accumulator.
    std::vector<WallProps::Data> wallDiag;
    std::vector<WallProps::Data> wallAccum;
    std::vector<Real>            wallAccumW;
    Real                         wallAvgFrom = 0;

    //- Per-step mass-limiter activity of the last computeFlux() call (B4).
    WaveStepDiagnostics diagnostics() const
    {
        WaveStepDiagnostics d;
        d.thetaCells  = nThetaLimited;
        d.thetaFaces  = nThetaFaces;
        d.backtrack   = nEnergyBacktrack;
        d.posCells    = nPosLimited;
        d.posFaces    = nPosFaces;
        d.ifFallback  = nIfStep;
        d.baseBad     = nBaseBad;
        d.wallMassRes = nWallMassRes;
        return d;
    }

private:

    Mesh&                        mesh;
    const Props&                 props;
    const GasModel&              gas;
    const BcSet&                 bcs;
    Reconstruction&              recon;
    //- Owned conserved book U and the particle moments U_P of this step.
    const std::vector<Cons>&     total;
    const std::vector<Cons>&     particleBook;
    //- Eq.(51) per-step increment accumulator (StepWorkspace).
    std::vector<Cons>&           increment;
    //- Frozen start-of-step kinetic context (StepWorkspace::kinetic).
    const KineticHorizon&        horizon;
    const std::vector<Real>&     nu;
    const std::vector<CellGrad>& cgrad;
    //- Per-face parcel crossings of the current step.
    const ParticleWorkspace&     pws;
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
        std::vector<Real> faceMass;
        std::vector<Real> faceEnergy;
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
        //- B3 mass limiter: outflow budget of every cell and the factor it
        //- implies (per cell, then per face after the ghost exchange).
        std::vector<Real> outWaveMass;
        std::vector<Real> outWaveEnergy;
        std::vector<Vec3> outWaveMom;
        std::vector<Real> outPartMass;
        std::vector<Real> outPartEnergy;
        std::vector<Vec3> outPartMom;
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
    PetscInt nIfStep = 0;         // interfaceState fallbacks this step
    PetscInt nBaseBad = 0;        // non-realizable B4 base states this step
    PetscInt nWallMassRes = 0;    // wall faces with nonzero wave mass flux

    void reserve(const PetscInt nFaces);
};

}

#endif
