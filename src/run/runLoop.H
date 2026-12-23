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
#include "operators/particle/particleBackend.H"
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
    //- limiter activity and the B4 defect audit.
    PetscErrorCode finalAudit();

    PetscBool steadyReached() const { return steadyReachedFlag; }

    PetscErrorCode report(const char* tag);
    PetscErrorCode writeState(const std::string& filename);
    PetscErrorCode writeRestart(const std::string& filename);
    PetscErrorCode readRestart(const std::string& filename);

    PetscErrorCode finalize() { return ghost.destroy(); }

private:

    PetscErrorCode stepOnce();
    PetscErrorCode setInitialState();
    PetscErrorCode setInitialStateH5();
    PetscErrorCode initializeQuietBackground(const Real rhoRef, const Real TRef);
    PetscErrorCode checkSteady();
    PetscErrorCode accumulateOnlineAverage(const Real dt);

    Mesh&           mesh;
    const Props&    props;
    GasModel        gas;

    BoundaryConditionSet            boundaryConditions;
    BoundaryRuntime  boundary;
    GhostExchange    ghost;

    RunState         state;
    ParticleWorkspace particleWorkspace;
    StepWorkspace    stepWorkspace;

    Envelope         envelope;

    Reconstruction   reconstruction;
    Kinetics         kinetics;
    TimeControl      timeControl;

    ParticleBackend  particles;
    WaveOperator     wave;
    Committer        committer;
    StepOperator     stepper;

    SnapshotWriter   writer;
    RestartSerializer restart;
    OutputScheduler  output;
    RunDiagnostics   diag;

    PetscInt nComponents;

    //- One shared dt-weighted window for cell conserved states and wall
    //- diagnostics.  The accumulated wall array is indexed by mesh face.
    std::vector<ConservedState>           meanAccum;
    std::vector<WallProps::Data> wallMeanAccum;
    std::vector<Real>           wallMeanWeight;
    Real                        meanWeight = 0;
    PetscInt                    meanSampleCount = 0;
    bool                        meanComplete = false;
    bool                        meanRestartWarning = false;

    PetscErrorCode writeMeanState(const std::string& filename);

    Real lastDt = 0;

    double   wallStartTime = 0;
    PetscInt reportRowCount = 0;

    Real initialMass = 0;
    Real initialEnergy = 0;

    //- Optional steady monitor (not a time average): it compares the owned
    //- conserved state with the state `steadyWindow` steps earlier.
    PetscBool steadyReachedFlag = PETSC_FALSE;
    PetscInt  steadyConsecutiveCount = 0;
    std::vector<ConservedState> totRef;
    PetscInt steadyReferenceStep = -1;
};

}

#endif
