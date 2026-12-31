#ifndef UNILOWP_OUTPUT_SCHEDULER_H
#define UNILOWP_OUTPUT_SCHEDULER_H

#include <petsc.h>

#include <string>

#include "config/caseConfig.H"

namespace unilowp
{

//- Snapshot/restart timing: step-indexed or time-interval snapshots,
//- filename stamping and restart scheduling.  Writing is SnapshotWriter's job.
class OutputScheduler
{
public:

    explicit OutputScheduler(const CaseConfig& propsIn)
    :
        props(propsIn),
        nextWrite
        (
            (propsIn.writeInterval > 0) ? propsIn.writeInterval : GREAT
        ),
        lastWritten(-1)
    {}

    //- '<stem>_%06d<ext>' snapshot name (interval snapshots carry the step).
    std::string stampedFilename(const std::string& f, const PetscInt step) const;

    //- Collection base (path without the final extension), independent of
    //- any trailing digits in the configured output stem.
    std::string collectionStem(const std::string& f) const;

    //- True when a snapshot is due at (step, time); the time-based branch
    //- advances its internal schedule as a side effect.
    bool isDue(const PetscInt step, const Real time);

    //- A final plain-name snapshot is still missing at endTime.
    bool finalSnapshotDue() const
    {
        return lastWritten < props.endTime - TIME_ROUND_EPS;
    }

private:

    const CaseConfig& props;
    Real nextWrite;
    Real lastWritten;
};

}

#endif
