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

//=====================================================================
//  Wave channel: Eq.(51),(57)-(59) face flux F_W and its ledger,
//  channels/waveChannel.H
//
//  The wave channel owns everything that is a function of ONE face state
//  reconstructed from U^n: the GKS half-space fluxes, the NS (A1) group,
//  the wall treatment, the positivity factor theta and the per-patch
//  wave/particle outflow ledger.  Its ONLY output is `state.increment`,
//  the Eq.(51) accumulator; `state.total` is never touched here.
//
//  All per-face scratch lives in Buffers, allocated once per mesh and
//  reused, so a step performs no face-sized allocation.
//=====================================================================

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
        const Reconstruction& reconIn,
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

private:

    Mesh&                 mesh;
    const Props&          props;
    const GasModel&       gas;
    const BcSet&          bcs;
    const Reconstruction& recon;
    const StepDerived&    derived;
    ConservedState&       state;
    ParticleCloud&        cloud;
    //- Cumulative per-patch mass leaving the domain, both channels.
    BoundaryLedger&       ledger;
    PetscInt              nd;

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
        std::vector<Real> thetaF;
        //- Positivity-factor pass.
        std::vector<Real> fm;
        std::vector<Real> fe;
        std::vector<Vec3> fpv;
        std::vector<Real> cap;
    };
    Buffers buf;

    void reserve(const PetscInt nFaces);
};

}

#endif
