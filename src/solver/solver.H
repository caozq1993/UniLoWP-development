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
#include "state/regime.H"
#include "state/stepDerived.H"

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

    //- Empty/non-realizable state projection ledger: such cells are replaced
    //- by their particle moments, and the discarded mass/energy is booked.
    //- No density threshold participates in this classification.
    PetscInt vacuumProjections() const { return nVacuumProjection; }
    Real vacuumMassLedger() const { return vacLedgerMass; }
    Real vacuumEnergyLedger() const { return vacLedgerEnergy; }

    //- Cumulative net boundary outflow (wave + parcel channels, rank-local;
    //- positive = leaving the fluid), used by the B4 conservation audit.
    Real boundaryMassOut() const
    {
        return ledger.waveTotal() + ledger.particleTotal();
    }

    //- Same, for the total-energy channel.  With both channels metered the
    //- discrete conservation identity sum(rhoE V) + boundary outflow = const
    //- is an exact statement, so the B4 energy audit becomes a real test.
    Real boundaryEnergyOut() const
    {
        return ledger.waveEnergyTotal() + ledger.particleEnergyTotal();
    }

    //- B4: envelope-clamp activity of the primitive context (rank-local).
    PetscInt clampedTemperature() const { return derived.clampedTemperature(); }
    PetscInt clampedVelocity() const { return derived.clampedVelocity(); }

    //- B4: cumulative wave-limiter activity (local rank).
    PetscInt thetaLimitedCells() const { return wave.thetaCellSteps(); }
    PetscInt thetaLimitedFaces() const { return wave.thetaFaceSteps(); }
    PetscInt energyBacktracks() const { return wave.backtrackSteps(); }
    PetscInt posLimitedCells() const { return wave.posCellSteps(); }
    PetscInt posLimitedFaces() const { return wave.posFaceSteps(); }
    PetscInt positivityFallbacks() const { return nPosFallback; }
    //- interfaceState fallbacks (must stay zero in healthy runs) and B4
    //- base states the factor cannot repair.
    PetscInt interfaceFallbacks() const { return wave.interfaceFallbackSteps(); }
    PetscInt baseNonRealizable() const { return wave.baseBadSteps(); }

    //- B4: diagnostic count of cell visits whose specific total energy
    //- exceeds the shock-free vacuum-expansion envelope, and the largest
    //- ratio seen.  Not an admissibility test: a moving shock does work and
    //- is allowed to exceed it.
    PetscInt envelopeExceeded() const { return nEnvelopeOver; }
    Real envelopeMaxRatio() const { return envRatioMax; }

    bool isResolvable(const PetscInt c) const
    {
        return derived.isResolvable(state, c);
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

    //- Physical envelope implied by the boundary data.
    Envelope        envelope;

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

    std::vector<Cons> meanAccum;
    Real              meanW = 0;
    PetscInt          meanSteps = 0;

    PetscInt step;
    Real     time;

    Real     lastDt = 0;
    //- dt at which the CFL limiter was last reported (level 1 log).
    Real     lastCflLogDt = 0;
    Real     lastDrho = 0;
    Real     lastDrhoU = 0;
    Real     lastDrhoE = 0;
    Real     lastMinRho = 0;

    double   wallStart = 0;
    PetscInt nReportRows = 0;

    PetscInt nVacuumProjection = 0;
    //- Cells whose Eq.(51) update stayed non-realizable even after the B4
    //- positivity limiter and were replaced by their particle moments.
    PetscInt nPosFallback = 0;
    PetscInt nEnvelopeOver = 0;
    Real     envRatioMax = 0;
    Real     vacLedgerMass = 0;
    Real     vacLedgerEnergy = 0;

    //- Bad-cell audit (auditBadCells): first-crossing flag per cell and the
    //- count of ledger reports printed so far.
    std::vector<unsigned char> auditReported;
    PetscInt nAuditReports = 0;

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

    PetscErrorCode setInitialState();
};

}

#endif
