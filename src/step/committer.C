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
    result.update.positivityFallback = 0;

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

        //- A quiet cell in its exact zero background is an algebraic zero
        //- state, not a failed update.  Keep it untouched without booking a
        //- vacuum projection; a real incoming flux will make w non-zero and
        //- follow the ordinary activation/update path below.
        if (state.cellMode[c] == CellMode::QuietBackground
            && isExactVacuum(w)
            && isExactVacuum(state.backgroundState[c]))
        {
            continue;
        }

        //- A strictly empty state carries no primitive moments.  The new
        //- face-symmetric realizability limiter (wave + parcel flux) must
        //- keep every positive-density update resolvable; no particle-moment
        //- projection (U:=P) is allowed because it is non-conservative.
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
            PetscCheck
            (
                isExactVacuum(w), mesh.comm, PETSC_ERR_FP,
                "applyIncrement: step %d cell %d rho=0 but non-zero "
                "momentum/energy after Eq.(51): rhoU=(%.6e,%.6e,%.6e) rhoE=%.6e",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(w.rhoU.x), static_cast<double>(w.rhoU.y),
                static_cast<double>(w.rhoU.z), static_cast<double>(w.rhoE)
            );
            ++nEmptiedCells;
            continue;
        }

        //- B4 must leave a strictly positive internal energy in every
        //- resolved cell; a failure is a limiter defect, not an invitation
        //- to discard mass/energy into a projection ledger.
        PetscCheck
        (
            temperatureResolvable(w), mesh.comm, PETSC_ERR_FP,
            "applyIncrement: step %d cell %d centre (%.4e,%.4e,%.4e) "
            "left eInt=%.6e after Eq.(51) despite the face-symmetric "
            "realizability limiter (rho=%.6e rhoE=%.6e)",
            static_cast<int>(step), static_cast<int>(c),
            static_cast<double>(mesh.cellCenter[c].x),
            static_cast<double>(mesh.cellCenter[c].y),
            static_cast<double>(mesh.cellCenter[c].z),
            static_cast<double>(internalEnergyDensity(w)),
            static_cast<double>(w.rho), static_cast<double>(w.rhoE)
        );
    }

    //- Automatic quiet-background activation: a quiet cell leaves its exact
    //- background only when a net active-neighbour flux changes its conserved
    //- state above the internal roundoff floor, or when a parcel crosses into
    //- it.  Activation does not modify the conserved state, so it is exactly
    //- conservative; the next source pass seeds particles from this state.
    PetscInt nActivated = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        if (state.cellMode[c] != CellMode::QuietBackground) continue;
        const ConservedState& w  = state.total[c];
        const ConservedState& bg = state.backgroundState[c];
        const ConservedState& P  = particleMoments[c];
        const Real V = mesh.cellVolume[c];
        Real measure = 0;
        if (state.backgroundMassScale[c] > VSMALL_)
        {
            const Real M = state.backgroundMassScale[c];
            measure = std::max(measure, std::fabs(w.rho - bg.rho)*V/M);
            measure = std::max(measure, P.rho*V/M);
        }
        if (state.backgroundMomentumScale[c] > VSMALL_)
        {
            const Real Pscale = state.backgroundMomentumScale[c];
            measure = std::max(measure, mag(w.rhoU - bg.rhoU)*V/Pscale);
            measure = std::max(measure, mag(P.rhoU)*V/Pscale);
        }
        if (state.backgroundEnergyScale[c] > VSMALL_)
        {
            const Real Escale = state.backgroundEnergyScale[c];
            measure = std::max(measure, std::fabs(w.rhoE - bg.rhoE)*V/Escale);
            measure = std::max(measure, std::fabs(P.rhoE)*V/Escale);
        }
        if (measure >= Real(1))
        {
            state.cellMode[c] = CellMode::Active;
            ++nActivated;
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
        "emptied=%d vacuumProj(local)=%d positivityFallback(total)=%d "
        "activated=%d",
        static_cast<double>(maxDrho), static_cast<double>(maxDrhoU),
        static_cast<double>(maxDrhoE),
        static_cast<double>(minRho), static_cast<int>(nEmptiedCells),
        static_cast<int>(nVacuumProjectedCells),
        static_cast<int>(result.update.positivityFallback),
        static_cast<int>(nActivated)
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
