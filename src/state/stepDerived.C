#include "state/stepDerived.H"

#include "physics/kineticModel.H"
#include "core/logging.H"
#include "state/conservedState.H"

#include <algorithm>
#include <cmath>
#include <set>

namespace wpd
{

StepDerived::StepDerived
(
    const Mesh&     meshIn,
    const Props&    propsIn,
    const GasModel& gasIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn)
{}

void StepDerived::resize(const PetscInt nCells)
{
    const std::size_t n = static_cast<std::size_t>(nCells);

    nu.assign(n, Real(0));
    prim.assign(n, CellPrim());
    cellRate.assign(n, Real(0));
    horizon.resize(static_cast<int>(nCells));
    nuEta.assign(n, Real(0));

    alphaSrc.assign(n, Real(1));
    horizonTimePrev.assign(n, Real(0));
    horizonTimeGrad.assign(n, Vec3(0, 0, 0));
    horizonTimeRate.assign(n, Real(0));
    prevDt = 0;

    target.assign(n, RelaxTarget());
    cgrad.assign(n, CellGrad());

    parcelMassCell.assign(n, Real(0));
    parcelCountTarget.assign(n, Real(0));
    parcelMassTarget.assign(n, Real(0));

    primRateValid = PETSC_FALSE;
}

void StepDerived::computeHomogeneousAxes()
{
    //- A direction is homogeneous when no interior face (cell-cell or
    //- processor) separates two cell layers along it.  The count must be
    //- global: in a one-cell-thick slab a rank may own a single layer, so a
    //- local bounding-box test flags every direction homogeneous and
    //- silently empties the wave channel (eta=0).
    PetscInt local[3] = {0, 0, 0};
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::boundary
            || mesh.faceKind[f] == FaceKind::unused)
        {
            continue;
        }
        for (int d = 0; d < 3; ++d)
        {
            if (std::fabs(mesh.faceNormal[f][d]) > 0.5) ++local[d];
        }
    }
    PetscInt global[3] = {0, 0, 0};
    MPI_Allreduce
    (
        local, global, 3, MPIU_INT, MPI_SUM, mesh.comm
    );
    for (int d = 0; d < 3; ++d)
    {
        homogeneous[d] = static_cast<PetscBool>(global[d] == 0);
    }

    LOG
    (
        1, "[wpd] homogeneous directions: x=%d y=%d z=%d",
        static_cast<int>(homogeneous[0]), static_cast<int>(homogeneous[1]),
        static_cast<int>(homogeneous[2])
    );
}

PetscBool StepDerived::homogeneousFace(const PetscInt face) const
{
    const Vec3& n = mesh.faceNormal[face];
    for (int d = 0; d < 3; ++d)
    {
        if (homogeneous[d] && std::fabs(n[d]) > 0.999) return PETSC_TRUE;
    }
    return PETSC_FALSE;
}

bool StepDerived::isResolvable(const Cons& w)
{
    if (!(w.rho > 0) || !std::isfinite(w.rho)) return false;
    if (!std::isfinite(w.rhoE)) return false;
    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
    return (eInt > 0) && std::isfinite(eInt);
}

PetscErrorCode StepDerived::updateStepContext
(
    const ConservedState& state,
    const PetscInt        step,
    const Real            time
)
{
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Cons& w = state.total[c];
        PetscCheck
        (
            finiteConserved(w), mesh.comm, PETSC_ERR_FP,
            "[solver] updateStepContext: non-finite state at step %d "
            "time %.6e cell %d centre (%.6e,%.6e,%.6e): "
            "rho=%.6e rhoU=(%.6e,%.6e,%.6e) rhoE=%.6e",
            static_cast<int>(step), static_cast<double>(time),
            static_cast<int>(c),
            static_cast<double>(mesh.cellCenter[c].x),
            static_cast<double>(mesh.cellCenter[c].y),
            static_cast<double>(mesh.cellCenter[c].z),
            static_cast<double>(w.rho), static_cast<double>(w.rhoU.x),
            static_cast<double>(w.rhoU.y), static_cast<double>(w.rhoU.z),
            static_cast<double>(w.rhoE)
        );
    }

    LOG
    (
        2, "[solver] step context: rhoRef=%.6e",
        static_cast<double>(refRho)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode StepDerived::computeKineticContext
(
    const ConservedState& state
)
{
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;
    const Real ndof   = static_cast<Real>(gas.nDOF);

    //- Reference acoustic speed of under-resolved cells: it keeps the horizon
    //- and eta non-zero (A0 > 0) without any density floor.
    const Real aRef = std::sqrt(gammaC*Rgas*std::max(props.Tref, Real(1)));

    if (static_cast<PetscInt>(prim.size()) != mesh.nCells)
    {
        prim.resize(mesh.nCells);
        cellRate.resize(mesh.nCells);
    }

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Cons& w = state.total[c];
        CellPrim p;
        if (w.rho > VSMALL_)
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            p.rho = w.rho;
            p.U   = w.rhoU/w.rho;
            p.T   = (eInt > 0) ? 2.0*eInt/(ndof*w.rho*Rgas) : Real(0);
            //- The primitives below feed CFL, nu, horizon, the relaxation
            //- target and the source sampling.  A near-vacuum cell can carry
            //- a noisy T ~ 1/rho; bounding it here prevents a single cell
            //- from collapsing dt or injecting a high-energy source.  The
            //- conserved state is not modified.
            if (p.T > temperatureMaxEnv) ++nClampT;
            p.T = std::min(p.T, temperatureMaxEnv);
            const Real um = mag(p.U);
            if (um > uMaxEnv && um > VSMALL_)
            {
                p.U = p.U*(uMaxEnv/um);
                ++nClampU;
            }
            p.a   = std::sqrt(gammaC*Rgas*std::max(p.T, Real(0)));
        }
        prim[c] = p;

        const bool live = w.rho > vacRho;
        const Vec3 Uc   = live ? p.U : Vec3(0, 0, 0);
        const Real ac   = live ? p.a : aRef;

        Real rate = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (homogeneousFace(fk)) continue;
            rate += (std::fabs(Uc & mesh.outwardNormal(c, fk)) + ac)
                  *mesh.faceArea[fk];
        }
        cellRate[c] = rate;
    }

    primRateValid = PETSC_TRUE;
    return PETSC_SUCCESS;
}

PetscErrorCode StepDerived::updateNu(const ConservedState& state)
{
    const Real muRef = props.muRef;
    const Real Tref  = props.Tref;
    const Real omega = props.omega;

    if (!primRateValid) PetscCall(computeKineticContext(state));

    PetscInt nEmpty = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) { nu[c] = 0; continue; }
        const Cons& w = state.total[c];
        const Real T = prim[c].T;

        if (!isResolvable(state, c) || !(T > SMALL_) || !(muRef > 0))
        {
            nu[c] = 0;
            ++nEmpty;
        }
        else
        {
            const Real mu = muRef*std::pow(T/Tref, omega);
            nu[c] = w.rho*gas.R*T/mu;
        }

        PetscCheck
        (
            std::isfinite(nu[c]) && nu[c] >= 0, mesh.comm, PETSC_ERR_FP,
            "non-finite collision frequency at cell %d",
            static_cast<int>(c)
        );
    }

    LOG
    (
        2, "[solver] updateNu: EMPTY/T<=0 cells=%d", static_cast<int>(nEmpty)
    );

    if (debugLevel() >= 2)
    {
        Real lo = GREAT_, hi = 0;
        for (const Real v : nu)
        {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        LOG(2, "[solver] nu range [%.6e, %.6e]",
                  static_cast<double>(lo), static_cast<double>(hi));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode StepDerived::computeHorizon(const ConservedState& state)
{
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;
    const Real aRef   = std::sqrt(gammaC*Rgas*std::max(props.Tref, Real(1)));

    if (!primRateValid) PetscCall(computeKineticContext(state));

    Real etaLo = GREAT_, etaHi = 0;
    Real horLo = GREAT_, horHi = 0;
    PetscInt nActive = 0;

    //- updateNu() leaves nu = 0 on ghost cells, but their horizon is still
    //- needed by the wall diagnostics.  The fallback is applied here, once,
    //- and nowhere else.
    const std::size_t n = static_cast<std::size_t>(mesh.nCells);
    PetscCheck
    (
        nuEta.size() == n && cellRate.size() == n,
        mesh.comm, PETSC_ERR_PLIB,
        "computeHorizon: scratch not sized (%d/%d vs %d)",
        static_cast<int>(nuEta.size()), static_cast<int>(cellRate.size()),
        static_cast<int>(mesh.nCells)
    );
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        nuEta[static_cast<std::size_t>(c)] =
            mesh.owned(c) ? nu[c] : nuOfState(state.total[c]);
    }

    //- Eq.(50),(60),(81): the single production point of T_c, eta_c and the
    //- cell weights A0/A1.
    horizon.update(cellRate, mesh.cellVolume, nuEta, props.CFL_l);

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const CellPrim& p = prim[c];
        Real speed = 0;
        if (p.rho > rhoFloorFlux)
        {
            speed = mag(p.U) + p.a;
            if (std::isfinite(speed) && speed > VSMALL_) ++nActive;
        }
        else
        {
            speed = aRef;
        }

        if (isResolvable(state, c) && speed > 0)
        {
            const int ci = static_cast<int>(c);
            etaLo = std::min(etaLo, horizon.etaCell(ci));
            etaHi = std::max(etaHi, horizon.etaCell(ci));
            horLo = std::min(horLo, horizon.horizonTime(ci));
            horHi = std::max(horHi, horizon.horizonTime(ci));
        }
    }

    if (debugLevel() >= 2)
    {
        Real etaMin = etaLo, etaMax = (etaHi > 0) ? etaHi : etaLo;
        Real horizonTimeMin = horLo;
        Real horizonTimeMax = (horHi > 0) ? horHi : horLo;
        if (!(etaLo < GREAT_)) { etaMin = etaMax = 0; }
        if (!(horLo < GREAT_)) { horizonTimeMin = horizonTimeMax = 0; }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &etaMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &etaMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &horizonTimeMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &horizonTimeMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));

        LOG
        (
            2, "[wpd] horizon Eq.(50),(60): T=[%.6e, %.6e] s "
            "eta=[%.6e, %.6e] active=%d CFL_l=%.3f",
            static_cast<double>(horizonTimeMin),
            static_cast<double>(horizonTimeMax),
            static_cast<double>(etaMin), static_cast<double>(etaMax),
            static_cast<int>(nActive), static_cast<double>(props.CFL_l)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode StepDerived::computeParcelResolution
(
    const ConservedState& state
)
{
    if (static_cast<PetscInt>(parcelMassCell.size()) != mesh.nCells)
    {
        parcelMassCell.assign(mesh.nCells, Real(0));
    }
    if (static_cast<PetscInt>(parcelCountTarget.size()) != mesh.nCells)
    {
        parcelCountTarget.assign(mesh.nCells, Real(0));
    }

    const PetscInt nRef = props.refParcelsPerCell;

    Real mMin = GREAT_, mMax = 0, nMin = GREAT_, nMax = 0, nSum = 0;
    PetscInt nOwned = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        parcelMassCell[c] = state.total[c].rho
                          *mesh.cellVolume[c]/static_cast<Real>(nRef);

        //- Parcel-count cap of the reweighting pass: a memory bound only, the
        //- mass itself is carried by the parcels (P is not re-anchored).
        //- The particle share beta_c = exp(-eta_c) is produced by the horizon.
        parcelCountTarget[c] =
            horizon.betaCell(static_cast<int>(c))*static_cast<Real>(nRef);

        //- Hard bound P <= U for the particle-mass projection.  P is defined
        //- by the particle equation, not by an e^{-eta} share of U, so no
        //- e^{-eta} anchor is imposed here.
        parcelMassTarget[c] = state.total[c].rho*mesh.cellVolume[c];

        if (!mesh.owned(c) || !(state.total[c].rho > 0)) continue;
        mMin = std::min(mMin, parcelMassCell[c]);
        mMax = std::max(mMax, parcelMassCell[c]);
        nMin = std::min(nMin, parcelCountTarget[c]);
        nMax = std::max(nMax, parcelCountTarget[c]);
        nSum += parcelCountTarget[c];
        ++nOwned;
    }

    PetscCheck
    (
        mMax > 0 && std::isfinite(mMax) && mMin > 0,
        mesh.comm, PETSC_ERR_FP,
        "computeParcelResolution: invalid per-cell parcel mass "
        "min=%.6e max=%.6e",
        static_cast<double>(mMin), static_cast<double>(mMax)
    );

    if (debugLevel() >= 2)
    {
        Real g[4] = {mMin, mMax, nMin, nMax};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, g, 2, MPIU_REAL, MPI_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, g + 2, 2, MPIU_REAL, MPI_MAX, mesh.comm
        ));
        Real sum[2] = {nSum, static_cast<Real>(nOwned)};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, sum, 2, MPIU_REAL, MPI_SUM, mesh.comm
        ));

        LOG
        (
            2, "[particles] resolution N_r=%d/cell: "
            "live target min=%.2f mean=%.2f max=%.2f, m_p in [%.3e, %.3e] kg",
            static_cast<int>(nRef),
            static_cast<double>(g[2]),
            static_cast<double>(sum[0]/std::max(sum[1], Real(1))),
            static_cast<double>(g[3]),
            static_cast<double>(g[0]), static_cast<double>(g[1])
        );
    }
    return PETSC_SUCCESS;
}

Real StepDerived::nuOfState(const Cons& w) const
{
    //- Eq.(62): mu = muRef (T/Tref)^omega.  With tau = mu/p the collision
    //- rate is nu = p/mu.
    const Real rho = w.rho;
    if (!(rho > VSMALL_)) return Real(0);
    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rho;
    if (!(eInt > 0)) return Real(0);
    const Real T = 2.0*eInt/(static_cast<Real>(gas.nDOF)*rho*gas.R);
    if (!(T > 0)) return Real(0);
    const Real mu = props.muRef*std::pow(T/props.Tref, props.omega);
    if (!(mu > VSMALL_)) return Real(0);
    const Real p = rho*gas.R*T;
    return p/mu;
}

}
