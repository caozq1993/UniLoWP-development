#ifndef WPD_WAVE_CHANNEL_H
#define WPD_WAVE_CHANNEL_H

#include <petsc.h>

#include <vector>

#include "physics/boundary.H"
#include "channels/boundaryLedger.H"
#include "config/gasModel.H"
#include "mesh/mesh.H"
#include "numerics/wallSolve.H"
#include "channels/particleCloud.H"
#include "config/properties.H"
#include "physics/reconstruction.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"
#include "physics/wallProps.H"

namespace wpd
{

class WaveChannel
{
public:

    WaveChannel
    (
        Mesh&                 meshIn,
        const Props&          propsIn,
        const GasModel&       gasIn,
        const BcSet&          bcsIn,
        Reconstruction&       reconIn,
        const StepDerived&    derivedIn,
        ConservedState&       stateIn,
        ParticleCloud&        cloudIn,
        BoundaryLedger&       ledgerIn
    );

    //- Eq.(51): accumulate -(dt/V) sum_f A_f (F_W + F_P) into
    //- state.increment.  `step`/`time` are diagnostic context only.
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

    //- Cumulative mass-limiter activity, reduced by the driver (B4).
    PetscInt thetaCellSteps() const { return totThetaCells; }
    PetscInt thetaFaceSteps() const { return totThetaFaces; }
    PetscInt backtrackSteps() const { return totBacktrack; }
    PetscInt posCellSteps() const { return totPosCells; }
    PetscInt posFaceSteps() const { return totPosFaces; }
    //- interfaceState fallbacks (single-side or convex combination): must
    //- stay zero in healthy runs.
    PetscInt interfaceFallbackSteps() const { return totIfFallback; }
    //- B4 base states (after parcels) with positive mass but non-realizable
    //- energy/momentum: a defect the factor cannot repair.
    PetscInt baseBadSteps() const { return totBaseBad; }

    //- Bad-cell audit ledgers (auditBadCells): cumulative per-cell one-step
    //- increments of Eq.(51) split by channel, same sign convention as
    //- state.increment (dU per step).  Wave = the A0/A1 face flux; Wall = the
    //- wall one-sided particle correction (momentum/energy only); Part = the
    //- parcel face crossing (cloud.crossed*).  Printed by Solver when a cell
    //- first crosses the audit thresholds.
    std::vector<Cons> auditWaveSum;
    std::vector<Cons> auditWallSum;
    std::vector<Cons> auditPartSum;

private:

    Mesh&                 mesh;
    const Props&          props;
    const GasModel&       gas;
    const BcSet&          bcs;
    Reconstruction&       recon;
    const StepDerived&    derived;
    ConservedState&       state;
    ParticleCloud&        cloud;
    //- Cumulative per-patch mass leaving the domain, both channels.
    BoundaryLedger&       ledger;
    PetscInt              nd;
    //- Bad-cell audit switch (auditBadCells).
    bool                  auditEnabled = false;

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
        //- Tier 0 wall diagnostics: tangential-velocity and temperature
        //- normal derivatives built from the imposed ghost and from the
        //- one-sided gas-side face state.
        std::vector<Real> wallDutDnGhost;
        std::vector<Real> wallDutDnGas;
        std::vector<Real> wallDTdnGhost;
        std::vector<Real> wallDTdnGas;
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

    //- Cumulative equivalents, reduced by the driver.
    PetscInt totThetaCells = 0;
    PetscInt totThetaFaces = 0;
    PetscInt totBacktrack = 0;
    PetscInt totPosCells = 0;
    PetscInt totPosFaces = 0;
    PetscInt totIfFallback = 0;
    PetscInt totBaseBad = 0;

    void reserve(const PetscInt nFaces);
};

}

#endif
