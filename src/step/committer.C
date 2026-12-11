#include "step/committer.H"

#include "core/logging.H"
#include "numerics/relaxTarget.H"

#include <algorithm>
#include <cmath>

namespace wpd
{

PetscErrorCode Committer::apply
(
    RunState&                st,
    const std::vector<Cons>& increment,
    const std::vector<Cons>& particleMoments,
    const PetscInt           step,
    CommitResult&            res
)
{
    res = CommitResult();
    Real& maxDrho   = res.update.maxDrho;
    Real& maxDrhoU  = res.update.maxDrhoU;
    Real& maxDrhoE  = res.update.maxDrhoE;
    Real& minRho    = res.update.minRho;
    PetscInt& nEmptied      = res.update.emptied;
    PetscInt& nVacStep      = res.update.vacStep;
    PetscInt& nPosFallback  = res.update.posFallback;

    //- Empty or non-realizable cells are replaced by their particle moments
    //- and the discarded mass/energy is booked.  No density threshold is used.
    nEmptied = 0;
    nVacStep = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        Cons& w = st.total[c];
        const Cons& inc = increment[c];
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
            ++nEmptied;
            const Cons& P = particleMoments[c];
            const bool okP = (P.rho > 0) && temperatureResolvable(P);
            res.vacLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            res.vacLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : Cons();
            ++nVacStep;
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
            const Cons& P = particleMoments[c];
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
            res.vacLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            res.vacLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : Cons();
            ++nVacStep;
            ++nPosFallback;
            continue;
        }
    }

    minRho = GREAT_;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.owned(c)) minRho = std::min(minRho, st.total[c].rho);
    }

    Real lo[4] = {maxDrho, maxDrhoU, maxDrhoE, minRho};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lo[0], 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lo[1], 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lo[2], 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lo[3], 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));
    PetscInt nEmptiedAll = nEmptied;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nEmptiedAll, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    nEmptied = nEmptiedAll;

    maxDrho  = lo[0];
    maxDrhoU = lo[1];
    maxDrhoE = lo[2];
    minRho   = lo[3];

    LOG
    (
        2, "[solver] applyIncrement Eq.(51): max|drho|=%.3e "
        "max|drhoU|=%.3e max|drhoE|=%.3e minRho=%.3e "
        "emptied=%d vacuumProj(local)=%d posFallback(total)=%d",
        static_cast<double>(maxDrho), static_cast<double>(maxDrhoU),
        static_cast<double>(maxDrhoE),
        static_cast<double>(minRho), static_cast<int>(nEmptied),
        static_cast<int>(nVacStep), static_cast<int>(nPosFallback)
    );

    return PETSC_SUCCESS;
}

void Committer::updateWaveBooks
(
    RunState&                st,
    const std::vector<Cons>& particleMoments
)
{
    //- Eq.(80): U_W = U - U_P on owned cells, zero on ghosts.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c))
        {
            st.waveMoments[c] = Cons();
            continue;
        }
        st.waveMoments[c].rho  = st.total[c].rho  - particleMoments[c].rho;
        st.waveMoments[c].rhoU = st.total[c].rhoU - particleMoments[c].rhoU;
        st.waveMoments[c].rhoE = st.total[c].rhoE - particleMoments[c].rhoE;
    }
}

}
