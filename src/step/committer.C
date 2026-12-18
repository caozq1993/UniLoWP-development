#include "step/committer.H"

#include "core/logging.H"
#include "numerics/relaxTarget.H"

#include <algorithm>
#include <cmath>

namespace wpd
{

PetscErrorCode Committer::apply
(
    RunState&                state,
    const std::vector<ConservedState>& increment,
    const std::vector<ConservedState>& particleMoments,
    const PetscInt           step,
    CommitResult&            result
)
{
    result = CommitResult();
    Real& maxDrho   = result.update.maxDrho;
    Real& maxDrhoU  = result.update.maxDrhoU;
    Real& maxDrhoE  = result.update.maxDrhoE;
    Real& minRho    = result.update.minRho;
    PetscInt& nEmptiedCells      = result.update.emptiedCells;
    PetscInt& nVacuumProjectedCells      = result.update.vacuumProjectedCells;
    PetscInt& nPositivityFallback  = result.update.positivityFallback;

    //- Empty or non-realizable cells are replaced by their particle moments
    //- and the discarded mass/energy is booked.  No density threshold is used.
    nEmptiedCells = 0;
    nVacuumProjectedCells = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;

        ConservedState& w = state.total[c];
        const ConservedState& inc = increment[c];
        w.rho  += inc.rho;
        w.rhoU += inc.rhoU;
        w.rhoE += inc.rhoE;

        maxDrho  = std::max(maxDrho,  std::fabs(inc.rho));
        maxDrhoU = std::max(maxDrhoU, mag(inc.rhoU));
        maxDrhoE = std::max(maxDrhoE, std::fabs(inc.rhoE));

        //- A strictly empty state carries no primitive moments.  Keep the
        //- particle representation when it is realizable and book the
        //- difference.  There is no density threshold: every positive,
        //- realizable state proceeds to the ordinary positivity check.
        if (!(w.rho > 0))
        {
            PetscCheck
            (
                w.rho >= 0, mesh.comm, PETSC_ERR_FP,
                "applyIncrement: step %d cell %d centre (%.4e,%.4e,%.4e): "
                "negative density rho=%.6e after the Eq.(51) update",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(mesh.cellCenter[c].x),
                static_cast<double>(mesh.cellCenter[c].y),
                static_cast<double>(mesh.cellCenter[c].z),
                static_cast<double>(w.rho)
            );
            const Real V = mesh.cellVolume[c];
            ++nEmptiedCells;
            const ConservedState& P = particleMoments[c];
            const bool okP = (P.rho > 0) && temperatureResolvable(P);
            result.vacuumLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            result.vacuumLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : ConservedState();
            ++nVacuumProjectedCells;
            continue;
        }

        //- B4: the symmetric positivity limiter keeps the wave update inside
        //- the realizable set, so this branch should stay empty.  If the
        //- limiter could not restore positivity the wave content of the cell
        //- is not representable; keep the particle moments and book the
        //- discarded part, exactly as for a vacuum cell.
        if (!temperatureResolvable(w))
        {
            const Real V = mesh.cellVolume[c];
            const ConservedState& P = particleMoments[c];
            const bool okP = (P.rho > 0) && temperatureResolvable(P);
            WARN
            (
                "applyIncrement: step %d cell %d centre (%.4e,%.4e,%.4e) "
                "left eInt=%.6e after Eq.(51) despite the B4 limiter; "
                "projecting to the particle moments "
                "(P.rho=%.6e P.rhoE=%.6e resolvable=%d)",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(mesh.cellCenter[c].x),
                static_cast<double>(mesh.cellCenter[c].y),
                static_cast<double>(mesh.cellCenter[c].z),
                static_cast<double>(w.rhoE - 0.5*magSqr(w.rhoU)/w.rho),
                static_cast<double>(P.rho),
                static_cast<double>(P.rhoE),
                static_cast<int>(temperatureResolvable(P))
            );
            result.vacuumLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            result.vacuumLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : ConservedState();
            ++nVacuumProjectedCells;
            ++nPositivityFallback;
            continue;
        }
    }

    minRho = GREAT_;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.isOwned(c)) minRho = std::min(minRho, state.total[c].rho);
    }

    //- max/min are exact selection operations, so packing all four into one
    //- MPI_MAX (with -minRho) preserves the reported values and removes
    //- three collectives from every step.
    Real lo[4] = {maxDrho, maxDrhoU, maxDrhoE, -minRho};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, lo, 4, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    maxDrho  = lo[0];
    maxDrhoU = lo[1];
    maxDrhoE = lo[2];
    minRho   = -lo[3];

    if (debugLevel() >= 2)
    {
        PetscInt nEmptiedAll = nEmptiedCells;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &nEmptiedAll, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        nEmptiedCells = nEmptiedAll;
    }

    LOG
    (
        2, "[solver] applyIncrement Eq.(51): max|drho|=%.3e "
        "max|drhoU|=%.3e max|drhoE|=%.3e minRho=%.3e "
        "emptied=%d vacuumProj(local)=%d positivityFallback(total)=%d",
        static_cast<double>(maxDrho), static_cast<double>(maxDrhoU),
        static_cast<double>(maxDrhoE),
        static_cast<double>(minRho), static_cast<int>(nEmptiedCells),
        static_cast<int>(nVacuumProjectedCells), static_cast<int>(nPositivityFallback)
    );

    return PETSC_SUCCESS;
}

void Committer::updateWaveMoments
(
    RunState&                state,
    const std::vector<ConservedState>& particleMoments
)
{
    //- Eq.(80): U_W = U - U_P on owned cells, zero on ghosts.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c))
        {
            state.waveMoments[c] = ConservedState();
            continue;
        }
        state.waveMoments[c].rho  = state.total[c].rho  - particleMoments[c].rho;
        state.waveMoments[c].rhoU = state.total[c].rhoU - particleMoments[c].rhoU;
        state.waveMoments[c].rhoE = state.total[c].rhoE - particleMoments[c].rhoE;
    }
}

}
