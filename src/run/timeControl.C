#include "run/timeControl.H"

#include "core/logging.H"

#include <cmath>

namespace unilowp
{

//- Select dt from a KineticFrame already built on the current state.
PetscErrorCode TimeControl::selectTimeStep
(
    const KineticFrame& kineticFrame,
    const RunState&     state,
    const Mesh&         mesh,
    const CaseConfig&        props,
    const GasModel&     gas,
    const Envelope&     envelope,
    Real&               dt
)
{
    if (!props.adjustTimeStep)
    {
        dt = props.deltaT;
        PetscCheck
        (
            dt > 0 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
            "fixed deltaT=%.6e is invalid", static_cast<double>(dt)
        );
        LOG(2, "[time] fixed deltaT=%.6e", static_cast<double>(dt));
        return PETSC_SUCCESS;
    }

    const PetscInt nc = mesh.nCells;

    PetscInt nActive = 0;
    Real rateInvMax = 0;
    Real lenHorizonMin = GREAT;
    PetscInt worstCell = -1;
    Vec3 worstX(0, 0, 0);
    Real worstSpeed = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.isOwned(c)) continue;
        //- Every cell that receives a wave flux increment must constrain the
        //- global step; the vacuum face mask is applied in the same face loop
        //- that assembles the increment, so there is no skipped-cell class.
        const CellPrimitive& p = kineticFrame.prim[c];
        const Real soundSpeed = p.soundSpeed;
        const Vec3 U = p.U;
        if (!std::isfinite(soundSpeed) || !std::isfinite(mag(U))) continue;
        ++nActive;

        const Real V = mesh.cellVolume[c];
        const Real rate = kineticFrame.cellRate[c];
        if (!(rate > VSMALL) || !(V > VSMALL)) continue;

        const Real rateInv = rate/V;
        lenHorizonMin = std::min(lenHorizonMin, V/rate);
        if (rateInv > rateInvMax)
        {
            rateInvMax = rateInv;
            worstCell  = c;
            worstX     = mesh.cellCenter[c];
            worstSpeed = mag(U) + soundSpeed;
        }
    }

    Real gRateInv = rateInvMax;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gRateInv, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    //- Eq.(50) free-transport step of the wave channel.  No speed clip is
    //- applied: a resolvable cell with an out-of-envelope temperature is a
    //- defect and is reported (with dump) in updateTotalState.
    //- The particle channel does NOT constrain the step: fly() books every
    //- face crossed by the remaining flight time, so a parcel may traverse
    //- more than one cell per step without losing a collision or a crossing.
    Real lenHorizonMinGlobal = lenHorizonMin;
    if (debugLevel() >= 2)
    {
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &lenHorizonMinGlobal, 1, MPIU_REAL, MPIU_MIN,
            mesh.comm
        ));
    }
    const bool hasWave = gRateInv > 0 && std::isfinite(gRateInv);

    dt = hasWave ? props.maxCo/gRateInv : Real(0);

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
        "computeDeltaT produced dt=%.6e (active cells=%d, "
        "gRateInv=%.6e)",
        static_cast<double>(dt), static_cast<int>(nActive),
        static_cast<double>(gRateInv)
    );

    if (PetscGlobalRank == 0)
    {
        LOG
        (
            2, "[cfl] dt=%.6e Co=%.3f rateInv=%.6e lenHorizonMin=%.6e "
            "active=%d",
            static_cast<double>(dt), static_cast<double>(props.maxCo),
            static_cast<double>(gRateInv),
            static_cast<double>(lenHorizonMinGlobal),
            static_cast<int>(nActive)
        );
    }

    //- Level 1: report the step and the cell that sets it whenever the step
    //- changes materially.  The limiting cell is logged by its owner, so only
    //- the rank holding the global maximum reports it.
    if (std::fabs(dt - lastCflLogTimeStep) > 1.0e-2*dt)
    {
        if (rateInvMax >= gRateInv*(1.0 - TIME_ROUND_EPS))
        {
            const ConservedState& w = state.total[worstCell];
            const Real eInt = internalEnergyDensity(w);
            const Real enthalpyTotal =
                (w.rhoE + (gas.gamma() - 1.0)*eInt)/w.rho;
            LOG_ANY
            (
                2, "[cfl] step=%d dt=%.6e limited by cell %d (rank %d) "
                "centre=(%.4e,%.4e,%.4e) |u|+a=%.4e T=%.4e A0=%.4e "
                "enthalpyTotal/enthalpyTotalMax=%.3f",
                static_cast<int>(state.step), static_cast<double>(dt),
                static_cast<int>(worstCell),
                static_cast<int>(PetscGlobalRank),
                static_cast<double>(worstX.x), static_cast<double>(worstX.y),
                static_cast<double>(worstX.z),
                static_cast<double>(worstSpeed),
                static_cast<double>(kineticFrame.prim[worstCell].T),
                static_cast<double>
                (
                    kineticFrame.horizon.A0Cell(static_cast<int>(worstCell))
                ),
                static_cast<double>(enthalpyTotal/envelope.enthalpyTotalMax)
            );
        }
        lastCflLogTimeStep = dt;
    }

    return PETSC_SUCCESS;
}

}
