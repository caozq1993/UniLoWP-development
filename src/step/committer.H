#ifndef WPD_COMMITTER_H
#define WPD_COMMITTER_H

#include <petsc.h>

#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "infra/mesh.H"
#include "state/runState.H"
#include "step/stepDiagnostics.H"

namespace wpd
{

//- Result of one Eq.(51) update: extrema, vacuum-projection counts and the
//- mass/energy booked as discarded by the empty/non-realizable projection.
struct CommitResult
{
    UpdateStepDiagnostics update;
    Real vacuumLedgerMass   = 0;
    Real vacuumLedgerEnergy = 0;
};

//- Stage 4 of the step: Eq.(51) conservative update of U with F_W + F_P.
//- Also owns the end-of-step bookkeeping of the books:
//-   * apply         : U += dU, with the no-threshold vacuum projection
//-                     (empty / non-realizable cells fall back to their
//-                     particle moments; the discarded mass/energy is booked);
//-   * updateWaveMoments: U_W = U - U_P (Eq.80) on owned cells, zero on ghosts.
class Committer
{
public:

    Committer(const Mesh& meshIn, const GasModel& gasIn)
    :
        mesh(meshIn),
        gas(gasIn)
    {}

    PetscErrorCode apply
    (
        RunState&                  state,
        const std::vector<ConservedState>&   increment,
        const std::vector<ConservedState>&   particleMoments,
        const PetscInt             step,
        CommitResult&              result
    );

    void updateWaveMoments
    (
        RunState&                  state,
        const std::vector<ConservedState>&   particleMoments
    );

private:

    const Mesh&     mesh;
    const GasModel& gas;
};

}

#endif
