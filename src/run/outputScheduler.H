#ifndef WPD_OUTPUT_SCHEDULER_H
#define WPD_OUTPUT_SCHEDULER_H

#include <petsc.h>

#include <string>

#include "config/caseConfig.H"

namespace wpd
{

//- Snapshot/restart timing decision.  Extracted from the old main.C loop:
//- step-indexed snapshots (writeEverySteps > 0) or time-interval snapshots,
//- plus the '<stem>_%06d' stamping and the restart-in-step-with-snapshots
//- rule.  Pure scheduling; the writing itself is SnapshotWriter's job.
class OutputScheduler
{
public:

    explicit OutputScheduler(const Props& propsIn)
    :
        props(propsIn),
        nextWrite
        (
            (propsIn.writeInterval > 0) ? propsIn.writeInterval : GREAT_
        ),
        lastWritten(-1)
    {}

    //- '<stem>_%06d<ext>' snapshot name (interval snapshots carry the step).
    std::string stamped(const std::string& f, const PetscInt step) const;

    //- True when a snapshot is due at (step, time); the time-based branch
    //- advances its internal schedule as a side effect.
    bool due(const PetscInt step, const Real time);

    //- A final plain-name snapshot is still missing at endTime.
    bool finalSnapshotDue() const
    {
        return lastWritten < props.endTime - 1.0e-14;
    }

private:

    const Props& props;
    Real nextWrite;
    Real lastWritten;
};

}

#endif
