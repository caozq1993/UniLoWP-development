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
    horizon.assign(n, Real(0));
    eta.assign(n, Real(0));
    A0.assign(n, Real(1));
    A1.assign(n, Real(1));
    prim.assign(n, CellPrim());
    cellRate.assign(n, Real(0));

    alphaSrc.assign(n, Real(1));
    Tprev.assign(n, Real(0));
    horizonGrad.assign(n, Vec3(0, 0, 0));
    dHdtCell.assign(n, Real(0));
    prevDt = 0;

    target.assign(n, RelaxTarget());
    cgrad.assign(n, CellGrad());

    parcelMassCell.assign(n, Real(0));
    parcelCountTarget.assign(n, Real(0));

    vacRho = 0;
    primRateValid = PETSC_FALSE;
}

void StepDerived::computeHomogeneousAxes()
{
    //- A direction with a single cell layer is homogeneous (the Sod strip,
    //- a 1-D nozzle pipe).  Symmetry faces normal to such a direction are
    //- mesh artefacts and must not enter the local evolution time of Eq.(50),
    //- otherwise the 1-D strip would receive half the paper's horizon.
    const PetscInt nc = mesh.nCells;
    Real lo[3] = {GREAT_, GREAT_, GREAT_};
    Real hi[3] = {-GREAT_, -GREAT_, -GREAT_};
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        for (int d = 0; d < 3; ++d)
        {
            lo[d] = std::min(lo[d], mesh.cellCenter[c][d]);
            hi[d] = std::max(hi[d], mesh.cellCenter[c][d]);
        }
    }

    for (int d = 0; d < 3; ++d)
    {
        const Real span = std::max(hi[d] - lo[d], Real(0));
        const Real tol = std::max(1.0e-12, 1.0e-9*span);
        std::set<long long> layers;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real v = mesh.cellCenter[c][d] - lo[d];
            layers.insert(std::llround(static_cast<double>(v)
                                       /static_cast<double>(tol)));
        }
        homogeneous[d] = static_cast<PetscBool>(layers.size() <= 1);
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

bool StepDerived::isVacuum
(
    const ConservedState& state,
    const PetscInt        c
) const
{
    return isVacuumRho(state.total[c].rho);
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

    //- The EMPTY/GAS threshold is built from the FIXED reference density, not
    //- from the instantaneous maximum.  A transient density spike (a start-up
    //- shock, a bad energy floor) would otherwise raise vacRho by the same
    //- factor and declare every physical cell of the domain EMPTY.
    vacRho = std::max(props.vacuumFloor, props.vacuumRatio*refRho);

    LOG
    (
        2, "[solver] step context: rhoRef=%.6e vacRho=%.6e",
        static_cast<double>(refRho), static_cast<double>(vacRho)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode StepDerived::computeKineticContext
(
    const ConservedState& state
)
{
    //- One recovery of (rho, U, T, a) and of the Eq.(50) face-rate sum
    //-   rate[c] = sum_f (|u.n_f| + a) A_f,
    //- with the homogeneous (mesh-artefact) faces skipped, exactly as in the
    //- local time scale of Eq.(50).  The CFL step and the horizon are the SAME
    //- sum on the same state, and the collision rate, the source factor and
    //- the relaxation target need the same primitives, so both are built here
    //- once per step and reused until the total state changes.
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
            p.a   = std::sqrt(gammaC*Rgas*std::max(p.T, Real(0)));
        }
        prim[c] = p;

        const bool live = w.rho > rhoFloorFlux;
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

    //- GAS cells carry the true collision frequency nu = p/mu.  An EMPTY cell
    //- has no pressure signal: it uses nu = 0, so eta = 0, A0 = A1 = 0, the
    //- wave flux vanishes and the cell is carried by free-molecular parcels
    //- only (paper Sec. 4.2, Proposition 2).  No reference rate regularises
    //- it: keeping A0 > 0 there would let a numerically dead cell radiate a
    //- fictitious Maxwellian into its live neighbours.
    PetscInt nEmpty = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) { nu[c] = 0; continue; }
        const Cons& w = state.total[c];
        const Real T = prim[c].T;

        if (isVacuum(state, c) || !(T > SMALL_) || !(muRef > 0))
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
    //- Eq.(50):  T_i = CFL_l V_i / sum_j (|u_i.n_ij| + a_i) A_ij, i.e.
    //- CFL_l V_i / cellRate[i].  Eq.(60): eta_i = T_i/tau_i, A0 = 1-e^{-eta},
    //- A1 = 1-(1+eta)e^{-eta}.  Rate and primitives come from
    //- computeKineticContext().
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;
    const Real aRef   = std::sqrt(gammaC*Rgas*std::max(props.Tref, Real(1)));

    if (!primRateValid) PetscCall(computeKineticContext(state));

    Real etaLo = GREAT_, etaHi = 0;
    Real horLo = GREAT_, horHi = 0;
    PetscInt nActive = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const CellPrim& p = prim[c];
        Real speed = 0;
        Real nuC = 0;
        if (p.rho > rhoFloorFlux)
        {
            speed = mag(p.U) + p.a;
            nuC = mesh.owned(c) ? nu[c] : nuOfState(state.total[c]);
            if (std::isfinite(speed) && speed > VSMALL_) ++nActive;
        }
        else
        {
            //- EMPTY cell: the rate sum still needs a finite acoustic scale
            //- (function evaluation only), but nu is exactly zero, hence
            //- eta = 0 and A0 = A1 = 0.
            speed = aRef;
            nuC   = 0;
        }

        const Real rate = cellRate[c];
        horizon[c] = (rate > VSMALL_)
                   ? props.CFL_l*mesh.cellVolume[c]/rate : Real(0);
        eta[c] = horizon[c]*std::max(nuC, Real(0));

        horizonWeights(eta[c], A0[c], A1[c]);

        if (!isVacuum(state, c) && speed > 0)
        {
            etaLo = std::min(etaLo, eta[c]);
            etaHi = std::max(etaHi, eta[c]);
            horLo = std::min(horLo, horizon[c]);
            horHi = std::max(horHi, horizon[c]);
        }
    }

    PetscCheck
    (
        A0.size() == static_cast<std::size_t>(mesh.nCells)
        && A1.size() == static_cast<std::size_t>(mesh.nCells),
        mesh.comm, PETSC_ERR_PLIB,
        "computeHorizon: weight arrays not sized (%d/%d vs %d)",
        static_cast<int>(A0.size()), static_cast<int>(A1.size()),
        static_cast<int>(mesh.nCells)
    );

    Real etaMin = etaLo, etaMax = (etaHi > 0) ? etaHi : etaLo;
    Real tMin = horLo, tMax = (horHi > 0) ? horHi : horLo;
    if (!(etaLo < GREAT_)) { etaMin = etaMax = 0; }
    if (!(horLo < GREAT_)) { tMin = tMax = 0; }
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
        MPI_IN_PLACE, &tMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &tMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));

    LOG
    (
        2, "[wpd] horizon Eq.(50),(60): T=[%.6e, %.6e] s "
        "eta=[%.6e, %.6e] active=%d CFL_l=%.3f",
        static_cast<double>(tMin), static_cast<double>(tMax),
        static_cast<double>(etaMin), static_cast<double>(etaMax),
        static_cast<int>(nActive), static_cast<double>(props.CFL_l)
    );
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
        //- The parcel mass is the cell's own mass per reference parcel.  It is
        //- NOT floored at vacRho: a floored mass would turn the W -> P
        //- conversion of an EMPTY cell into a mass injection.
        parcelMassCell[c] = state.total[c].rho
                          *mesh.cellVolume[c]/static_cast<Real>(nRef);

        //- e^{-eta} is the WPD particle share, so the live count of a cell is
        //- that share of the N_r reference parcels.  An EMPTY cell has
        //- eta = 0, hence the free-molecular count N_r: the W -> P conversion
        //- and the inflow sampler both work with this scale, and the exact
        //- split/merge keeps the count bounded as parcels drift away.
        const Real em = (eta[c] >= 0 && eta[c] < 40.0)
            ? std::exp(-eta[c]) : Real(0);
        parcelCountTarget[c] = em*static_cast<Real>(nRef);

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
