#ifndef WPD_RUN_LOOP_H
#define WPD_RUN_LOOP_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/caseConfig.H"
#include "config/envelope.H"
#include "config/gasModel.H"
#include "infra/ghostExchange.H"
#include "infra/mesh.H"
#include "infra/restartSerializer.H"
#include "infra/snapshotWriter.H"
#include "numerics/boundaryClosure.H"
#include "numerics/reconstruction.H"
#include "operators/particle/particleOperator.H"
#include "operators/particle/particleWorkspace.H"
#include "operators/wave/waveOperator.H"
#include "run/outputScheduler.H"
#include "run/reporting.H"
#include "run/timeControl.H"
#include "state/boundaryRuntime.H"
#include "state/runState.H"
#include "step/committer.H"
#include "step/kinetics.H"
#include "step/stepOperator.H"
#include "step/stepWorkspace.H"

namespace wpd
{

//- Multi-step orchestration: initialization, the time loop, the steady
//- monitor, the steady-window average, reporting and output scheduling.
//- It contains NO numerics: every physical/numerical decision belongs to the
//- operators and to Kinetics; this layer only decides WHEN things run.
class RunLoop
{
public:

    RunLoop(Mesh& meshIn, const Props& propsIn);

    //- One-time setup: BCs, mesh fields, state/workspace sizing, envelope,
    //- initial fields, reference state and the priming pass on t = 0.
    PetscErrorCode initialize();

    //- The time loop (including the step guard, reporting cadence, snapshot
    //- scheduling and the final writes).  Returns when endTime or the steady
    //- monitor is reached.
    PetscErrorCode run();

    //- End-of-run audit: mass/energy drift, split audit, vacuum ledger,
    //- limiter activity and the B4 defect audit (ported from main.C).
    PetscErrorCode finalAudit();

    PetscBool steadyReached() const { return steadyFlag; }
    PetscInt  currentStep()  const { return st.step; }
    Real      currentTime()  const { return st.time; }

    PetscErrorCode report(const char* tag);
    PetscErrorCode writeState(const std::string& filename);
    PetscErrorCode writeRestart(const std::string& filename);
    PetscErrorCode readRestart(const std::string& filename);

    PetscErrorCode finalize() { return ghost.destroy(); }

private:

    PetscErrorCode stepOnce();
    PetscErrorCode setInitialState();
    PetscErrorCode setInitialStateH5();
    PetscErrorCode checkSteady();
    PetscErrorCode accumulateSteadyWindow(const Real dt);

    Mesh&           mesh;
    const Props&    props;
    GasModel        gas;

    BcSet            bcs;
    BoundaryRuntime  boundary;
    GhostExchange    ghost;

    RunState         st;
    ParticleWorkspace pws;
    StepWorkspace    ws;

    Envelope         env;

    Reconstruction   recon;
    Kinetics         kinetics;
    TimeControl      timeCtl;

    ParticleOperator particles;
    WaveOperator     wave;
    Committer        committer;
    StepOperator     stepper;

    SnapshotWriter   writer;
    RestartSerializer restart;
    OutputScheduler  output;
    RunDiagnostics   diag;

    PetscInt ncomp;

    //- Steady-window average of the cell state (dt weighted).
    std::vector<Cons> meanAccum;
    Real              meanW = 0;
    PetscInt          meanSteps = 0;

    Real lastDt = 0;

    double   wallStart = 0;
    PetscInt nReportRows = 0;

    Real mass0 = 0;
    Real energy0 = 0;

    //- Optional steady monitor (not a time average): it compares the owned
    //- conserved state with the state `steadyWindow` steps earlier.
    PetscBool steadyFlag = PETSC_FALSE;
    std::vector<Cons> totRef;
    PetscInt steadyRefStep = -1;
};

}

#endif
