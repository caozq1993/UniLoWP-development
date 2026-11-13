#ifndef WPD_SOLVER_H
#define WPD_SOLVER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "physics/boundary.H"
#include "channels/boundaryLedger.H"
#include "channels/particleChannel.H"
#include "channels/waveChannel.H"
#include "mesh/fields.H"
#include "io/fieldWriter.H"
#include "io/restartIO.H"
#include "physics/kineticModel.H"
#include "mesh/mesh.H"
#include "core/meshTools.H"
#include "channels/particleCloud.H"
#include "config/properties.H"
#include "physics/reconstruction.H"
#include "physics/relaxTarget.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"

//=====================================================================
//  WPD+MC solver, solver.H
//  Reference: Liu & Xu, arXiv:2606.26915, Sec. 3 and Fig. 3.
//
//  One time step (Fig. 3):
//
//    U^n, U_P^n, U_W^n = U^n - U_P^n                       (79)
//    recover primitives -> tau, G, local horizon T, A0, A1  (50),(60)
//    wave flux F_W,ij (Eq.57-59)  +  MC particles -> F_P,ij, U_P^{n+1}
//    U^{n+1} = U^n - dt/V sum_f A_f (F_W,ij + F_P,ij)        (51)
//    U_W^{n+1} = U^{n+1} - U_P^{n+1}                         (80)
//
//  The split is at the PDE level: T_c is the local mesh-scale evolution
//  time (Eq.50), NOT the global time step, so the particle fraction is
//  e^{-T_c/tau_c} and is independent of the smallest cell in the mesh.
//=====================================================================

namespace wpd
{

//- Per-wall-face properties live in wallProps.H (WallProps::Data + the
//- paper-consistent p_w/tau_w/q_w extraction and CSV writer).

class Solver
{
public:

    Solver(Mesh& meshIn, const Props& propsIn);
    ~Solver();

    PetscErrorCode initialize();

    PetscErrorCode evolution(const Real dt);

    //- CFL step from the macroscopic state (Eq.50).
    PetscErrorCode computeDeltaT(Real& dt);

    PetscErrorCode checkSteady();

    //- Steady monitor verdict, set by checkSteady().
    PetscBool steadyReached() const { return steadyFlag; }

    //- Read-only progress of the time loop.
    Real currentTime() const { return time; }
    PetscInt currentStep() const { return step; }

    //- Release the field vectors.  The mesh is owned by the caller, so it is
    //- not touched here.
    PetscErrorCode finalize();

    PetscErrorCode report(const char* tag);
    //- Cell CSV + wall CSV + VTK snapshot of the current state, plus the
    //- steady-window mean once the window has closed.
    PetscErrorCode writeState(const std::string& filename);
    PetscErrorCode writeRestart(const std::string& filename);
    PetscErrorCode readRestart(const std::string& filename);

    PetscErrorCode totalsBook(Totals& t) const;
    PetscErrorCode totalsWave(Totals& t) const;
    PetscErrorCode totalsParticle(Totals& t) const;

    PetscInt particleCount() const { return cloud.count(); }

    //- The one vacuum test of the solver.  rho <= vacRho means the cell is
    //- numerically dead: its T and |u| carry no physics.  Every pass asks this
    //- question, so they can never disagree about which cells are alive.
    bool isVacuumRho(const Real rho) const
    {
        return derived.isVacuumRho(rho);
    }
    bool isVacuum(const PetscInt c) const
    {
        return derived.isVacuum(state, c);
    }

private:

    //- ---- owned data ------------------------------------------------------
    Mesh&     mesh;
    const Props&    props;
    GasModel        gas;

    Fields          fields;
    ParticleCloud   cloud;
    Reconstruction  recon;

    //- All boundary conditions, one per MeshPatch, shared by the wave and
    //- parcel channels.
    BcSet           bcs;

    //- The four conservative ledgers U, U_W, U_P, dU (Eq.51,72,80).
    ConservedState  state;

    //- Everything that is a function of the start-of-step total state:
    //- primitives, nu, horizon, eta, A0/A1, alpha, particle resolution.
    StepDerived     derived;

    //- Cumulative boundary mass ledger (positive = out of the fluid domain),
    //- indexed by PatchKind and split into the wave and particle channels.
    BoundaryLedger  ledger;

    //- The wave half of Eq.(51): F_W on every face, the wall treatment,
    //- the positivity factor and the per-patch outflow ledger.
    WaveChannel     wave;

    //- The particle half of Eq.(51): inlet metering, Eq.(73)-(75) transport,
    //- survival, source sampling and the live-count control.
    ParticleChannel particles;

    //- Field output and binary restart.  Both are handed the data they
    //- write, so neither reaches back into the solver.
    FieldWriter     writer;
    RestartIO       restart;

    PetscInt        nd;
    PetscInt        ncomp;

    //- Steady-window average of the cell state (props.steadyAverage).  One
    //- sample per time step inside [start, end], weighted by its dt, so the
    //- variance falls as the window length rather than as the snapshot count.
    //- The mean is written as the companion '<stem>_mean.csv'.
    std::vector<Cons> meanAccum;
    Real              meanW = 0;
    PetscInt          meanSteps = 0;

    PetscInt step;
    Real     time;

    Real     lastDt = 0;
    Real     lastDrho = 0;
    Real     lastDrhoU = 0;
    Real     lastDrhoE = 0;
    Real     lastMinRho = 0;

    double   wallStart = 0;
    PetscInt nReportRows = 0;

    //- Realizability envelope (upper side): no state of this gas exceeds the
    //- stagnation temperature T_cap or the stagnation-enthalpy speed u_cap.
    Real tCap = 0;
    Real uCap = 0;
    Real energySink = 0;
    PetscInt nEnergyCapped = 0;

    //- Optional steady monitor (not a time average): it compares the owned
    //- conserved state with the state `steadyWindow` steps earlier.
    PetscBool steadyFlag = PETSC_FALSE;
    std::vector<Cons> totRef;
    PetscInt steadyRefStep = -1;

    //- ---- private stages --------------------------------------------------
    //- Stage 1: every quantity that is a function of the start-of-step U^n.
    PetscErrorCode prepareStep(const Real dt);
    //- Stage 4: end-of-step minimum density for the progress row.
    PetscErrorCode recordStepMinimum();
    //- Stage 6: dt-weighted steady-window average of the new state.
    PetscErrorCode accumulateSteadyWindow(const Real dt);

    PetscErrorCode updateWaveState();
    PetscErrorCode finishStep();
    PetscErrorCode writeFields();

    PetscErrorCode updateParticleMoments();
    PetscErrorCode updateTotalState();
    PetscErrorCode updateSourceFactor(const Real dt);
    PetscErrorCode computeRelaxationTarget();

    PetscErrorCode applyIncrement();

    //- Conservative repopulation of a genuinely empty cell: split a parcel of
    //- an owned neighbour and move half of it (with the same velocity and
    //- internal energy) into the empty cell, transferring the matching
    //- moments from the neighbour's total book.  No density floor and no
    //- mass creation: the split halves sum to the original parcel.
    PetscErrorCode repopulateVacuumCells();

    PetscErrorCode setInitialState();
};

}

#endif
