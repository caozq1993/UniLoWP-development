#include "step/kinetics.H"

#include "numerics/kineticModel.H"
#include "operators/particle/particleBackend.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>

namespace unilowp
{

namespace
{

//- Safety margin on the velocity envelope used ONLY for the CFL/horizon signal
//- rate (dt and horizon ceiling); it never alters physical cell temperature.
constexpr Real U_ENV_SAFETY_MARGIN = 1.5;

//- Envelope-bounded CFL/horizon signal rate loop.  Kept verbatim from the
//- original cellRate loop so its floating-point operation order and compiler
//- vectorization remain identical; outputs feed only dt and horizon signal rate.
//- Both consumers intentionally share one rate: the envelope ceiling stays
//- out of physical T (nu/G/source T) while T_h and dt remain mutually consistent.
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void computeCflCellRate
(
    const Mesh& mesh,
    const GasModel& gas,
    const Real referenceTemperature,
    const Real temperatureMaxEnv,
    const Real uMaxEnv,
    const PetscBool* homogeneous,
    const std::vector<ConservedState>& total,
    const std::vector<CellPrimitive>& prim,
    std::vector<Real>& outRate,
    PetscInt& nClampT,
    PetscInt& nClampU
)
{
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;

    const Real aRef = std::sqrt(gammaC*Rgas*referenceTemperature);

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const ConservedState& w = total[c];
        CellPrimitive p = prim[c];
        if (w.rho > 0)
        {
            if (p.T > temperatureMaxEnv) ++nClampT;
            p.T = std::min(p.T, temperatureMaxEnv);
            const Real um = mag(p.U);
            if (um > uMaxEnv && um > VSMALL)
            {
                p.U = p.U*(uMaxEnv/um);
                ++nClampU;
            }
            p.soundSpeed   = std::sqrt(gammaC*Rgas*std::max(p.T, Real(0)));
        }

        const bool live = isResolvable(w);
        const Vec3 Uc   = live ? p.U : Vec3(0, 0, 0);
        const Real ac   = live ? p.soundSpeed : aRef;

        Real rate = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            bool isHomogeneous = false;
            const Vec3& n = mesh.faceNormal[fk];
            for (int d = 0; d < 3; ++d)
            {
                if (homogeneous[d] && std::fabs(n[d]) > 0.999)
                {
                    isHomogeneous = true;
                    break;
                }
            }
            if (isHomogeneous) continue;
            rate += (std::fabs(Uc & mesh.outwardNormal(c, fk)) + ac)
                  *mesh.faceArea[fk];
        }
        outRate[c] = rate;
    }
}

}

PetscErrorCode Kinetics::setEnvelope(const Envelope& envelope)
{
    //- An unsteady rarefaction into vacuum converts internal energy into
    //- directed motion up to u_vac = 2 c0/(gamma-1), so the admissible
    //- total enthalpy is bounded by
    //- 2 enthalpyTotalMax/(gamma-1), not by 2 enthalpyTotalMax.
    //- The factor 2 margin is therefore applied to that physical bound.
    const Real gm1 = gas.gamma() - 1.0;
    const Real enthalpyTotalVacuum = (gm1 > 0)
        ? Real(2.0)*envelope.enthalpyTotalMax/gm1 : Real(2.0)*envelope.enthalpyTotalMax;
    const Real enthalpyTotalBound = std::max
    (
        Real(2.0)*envelope.enthalpyTotalMax, enthalpyTotalVacuum
    );
    temperatureMaxEnv =
        (enthalpyTotalBound > 0 && std::isfinite(enthalpyTotalBound))
        ? enthalpyTotalBound/gas.cp() : GREAT;
    uMaxEnv = (enthalpyTotalVacuum > 0
               && std::isfinite(enthalpyTotalVacuum))
        ? std::max(U_ENV_SAFETY_MARGIN*envelope.uMax,
                   std::sqrt(2.0*enthalpyTotalVacuum)) : GREAT;

    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::initialize()
{
    PetscCall(computeHomogeneousAxes());
    horizonTimePrev.assign(static_cast<std::size_t>(mesh.nCells), Real(0));
    prevDt = 0;
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::computeHomogeneousAxes()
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
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::updateStepContext
(
    const std::vector<ConservedState>& total,
    const PetscInt           step,
    const Real               time
)
{
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const ConservedState& w = total[c];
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

//- Build the kinetic context unconditionally.
PetscErrorCode Kinetics::computeKineticContext
(
    KineticFrame&            kineticFrame,
    const std::vector<ConservedState>& total
)
{
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;
    const Real ndof   = gas.dof();

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const ConservedState& w = total[c];
        CellPrimitive p;
        if (w.rho > 0)
        {
            const Real eInt = internalEnergyDensity(w);
            p.rho = w.rho;
            p.U   = w.rhoU/w.rho;
            p.T   = (eInt > 0) ? 2.0*eInt/(ndof*w.rho*Rgas) : Real(0);
            p.soundSpeed = std::sqrt(gammaC*Rgas*std::max(p.T, Real(0)));
        }
        kineticFrame.prim[c] = p;
    }

    //- Envelope-bounded signal rate used only for dt selection and horizon
    //- signal scale; reuses the physical prim above without recomputing T.
    computeCflCellRate
    (
        mesh, gas, props.referenceTemperature, temperatureMaxEnv, uMaxEnv,
        homogeneous, total, kineticFrame.prim, kineticFrame.cellRate, nClampT, nClampU
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::updateNu
(
    KineticFrame&            kineticFrame,
    const std::vector<ConservedState>& total
)
{
    const Real referenceViscosity = props.referenceViscosity;
    const Real referenceTemperature  = props.referenceTemperature;
    const Real omega = props.omega;

    PetscInt nEmpty = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        //- Ghost cells receive the same nu as their owner image: processor
        //- faces must see one consistent horizon/weight on both ranks.
        const ConservedState& w = total[c];
        const Real T = kineticFrame.prim[c].T;

        if (!isResolvable(w) || !(T > SMALL) || !(referenceViscosity > 0))
        {
            kineticFrame.nu[c] = 0;
            ++nEmpty;
        }
        else
        {
            const Real mu = referenceViscosity*std::pow(T/referenceTemperature, omega);
            kineticFrame.nu[c] = w.rho*gas.R*T/mu;
        }

        PetscCheck
        (
            std::isfinite(kineticFrame.nu[c]) && kineticFrame.nu[c] >= 0, mesh.comm, PETSC_ERR_FP,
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
        Real lo = GREAT, hi = 0;
        for (const Real v : kineticFrame.nu)
        {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        LOG(2, "[solver] nu range [%.6e, %.6e]",
                  static_cast<double>(lo), static_cast<double>(hi));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::computeHorizon
(
    KineticFrame&            kineticFrame,
    const std::vector<ConservedState>& total
)
{
    //- Every cell (owned and ghost) uses the same admissible nu computed by
    //- updateNu(); no raw-state recomputation is mixed into the horizon.
    const std::size_t n = static_cast<std::size_t>(mesh.nCells);
    PetscCheck
    (
        kineticFrame.nu.size() == n && kineticFrame.cellRate.size() == n,
        mesh.comm, PETSC_ERR_PLIB,
        "computeHorizon: arrays not sized (%d/%d vs %d)",
        static_cast<int>(kineticFrame.nu.size()), static_cast<int>(kineticFrame.cellRate.size()),
        static_cast<int>(mesh.nCells)
    );

    //- Eq.(50),(60),(81): the single production point of T_c, eta_c and the
    //- cell weights A0/A1.
    kineticFrame.horizon.update(kineticFrame.cellRate, mesh.cellVolume, kineticFrame.nu, props.CFL_l);

    if (debugLevel() >= 2)
    {
        const Real gammaC = gas.gamma();
        const Real Rgas   = gas.R;
        const Real aRef   = std::sqrt(gammaC*Rgas*std::max(props.referenceTemperature, Real(1)));

        Real etaLo = GREAT, etaHi = 0;
        Real horLo = GREAT, horHi = 0;
        PetscInt nActive = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            const CellPrimitive& p = kineticFrame.prim[c];
            Real speed = 0;
            if (p.rho > 0)
            {
                speed = mag(p.U) + p.soundSpeed;
                if (std::isfinite(speed) && speed > VSMALL) ++nActive;
            }
            else
            {
                speed = aRef;
            }

            if (isResolvable(total[c]) && speed > 0)
            {
                const int ci = static_cast<int>(c);
                etaLo = std::min(etaLo, kineticFrame.horizon.cellEta(ci));
                etaHi = std::max(etaHi, kineticFrame.horizon.cellEta(ci));
                horLo = std::min(horLo, kineticFrame.horizon.horizonTime(ci));
                horHi = std::max(horHi, kineticFrame.horizon.horizonTime(ci));
            }
        }

        Real etaMin = etaLo, etaMax = (etaHi > 0) ? etaHi : etaLo;
        Real horizonTimeMin = horLo;
        Real horizonTimeMax = (horHi > 0) ? horHi : horLo;
        if (!(etaLo < GREAT)) { etaMin = etaMax = 0; }
        if (!(horLo < GREAT)) { horizonTimeMin = horizonTimeMax = 0; }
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

//- Realizability audit of the state the kinetic context was built on.
PetscErrorCode Kinetics::updateTotalState
(
    const std::vector<ConservedState>& total,
    const PetscInt           step,
    const Real               time
)
{
    PetscInt nZero = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const ConservedState& w = total[c];

        PetscCheck
        (
            finiteConserved(w), mesh.comm, PETSC_ERR_FP,
            "[solver] updateTotalState: non-finite state at step %d cell %d: "
            "rho=%.6e rhoU=(%.6e,%.6e,%.6e) rhoE=%.6e",
            static_cast<int>(step), static_cast<int>(c),
            static_cast<double>(w.rho), static_cast<double>(w.rhoU.x),
            static_cast<double>(w.rhoU.y), static_cast<double>(w.rhoU.z),
            static_cast<double>(w.rhoE)
        );
        if (!mesh.isOwned(c)) continue;

        PetscCheck
        (
            w.rho >= 0, mesh.comm, PETSC_ERR_FP,
            "[solver] updateTotalState: negative density at step %d time %.6e "
            "cell %d centre (%.6e,%.6e,%.6e): rho=%.6e "
            "rhoU=(%.6e,%.6e,%.6e) rhoE=%.6e",
            static_cast<int>(step), static_cast<double>(time),
            static_cast<int>(c),
            static_cast<double>(mesh.cellCenter[c].x),
            static_cast<double>(mesh.cellCenter[c].y),
            static_cast<double>(mesh.cellCenter[c].z),
            static_cast<double>(w.rho), static_cast<double>(w.rhoU.x),
            static_cast<double>(w.rhoU.y), static_cast<double>(w.rhoU.z),
            static_cast<double>(w.rhoE)
        );

        if (!(w.rho > 0))
        {
            //- A strictly empty cell has no primitive temperature to check.
            //- Positive but non-realizable states are defects, not vacuum.
            ++nZero;
            continue;
        }

        //- Eq.(51) must leave a realizable temperature in every finite
        //- density cell.  A failure here is a defect of the wave update,
        //- not a near-vacuum signal, so it is reported instead of repaired.
        if (!temperatureResolvable(w))
        {
            PetscCheck
            (
                false, mesh.comm, PETSC_ERR_FP,
                "[solver] updateTotalState: step %d cell %d is resolvable but "
                "rho=%.6e rhoE=%.6e eInt=%.6e leaves no resolvable temperature",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(w.rho),
                static_cast<double>(w.rhoE),
                static_cast<double>(internalEnergyDensity(w))
            );
        }
    }

    if (debugLevel() >= 2)
    {
        PetscInt red = nZero;
        PetscCallMPI
        (
            MPI_Allreduce(MPI_IN_PLACE, &red, 1, MPIU_INT, MPI_SUM, mesh.comm)
        );
        if (red > 0)
        {
            LOG
            (
                2, "[state] step=%d vacuumOrZeroRho=%d",
                static_cast<int>(step), static_cast<int>(red)
            );
        }
    }

    return PETSC_SUCCESS;
}

//- Validate, then build kinetic context, nu, horizon and realizability audit.
PetscErrorCode Kinetics::build
(
    KineticFrame&            kineticFrame,
    const std::vector<ConservedState>& total,
    const PetscInt           step,
    const Real               time
)
{
    PetscCall(updateStepContext(total, step, time));
    //- The cell-level wave share A0 = 1 - exp(-eta) used by the envelope
    //- check must belong to the state being checked.  Build primitives,
    //- nu and eta/A0 on the current total state BEFORE the admissibility
    //- test, so the test cannot run on the previous step's A0.
    PetscCall(computeKineticContext(kineticFrame, total));
    PetscCall(updateNu(kineticFrame, total));
    PetscCall(computeHorizon(kineticFrame, total));
    PetscCall(updateTotalState(total, step, time));
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::computeParcelResolution
(
    StepWorkspace&           stepWorkspace,
    const KineticFrame&      kineticFrame,
    const std::vector<ConservedState>& total,
    const QuietRegime& quietRegime
)
{
    const PetscInt nRef = props.refParcelsPerCell;
    const PetscInt nc = mesh.nCells;
    const Real nRefReal = static_cast<Real>(nRef);

    //- Uniform reference allocation (WPD-I anchored contract):
    //-   parcelMass = rho*V / N_r,  targetCount = beta * N_r.
    //- No extra near-vacuum factor and no importance-driven global
    //- redistribution: every active cell keeps its reference statistical
    //- resolution N_r, and the total budget tracks the WPD particle share
    //- without concentrating parcels on individual ranks.
    Real parcelMassMin = GREAT, parcelMassMax = 0;
    Real parcelCountMin = GREAT, parcelCountMax = 0, parcelCountSum = 0;
    PetscInt ownedCellCount = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        const Real betaC = kineticFrame.horizon.betaCell(static_cast<int>(c));
        const bool quiet = quietRegime.sourceSuppressed(c);
        const Real rhoV = total[c].rho*mesh.cellVolume[c];

        //- targetCount * parcelMass = beta*rho*V keeps the particle share
        //- beta*rho*V anchored while parcelMass = rho*V/N_r fixes the
        //- reference statistical resolution of every active cell.
        stepWorkspace.parcelMassCell[c] =
            rhoV/std::max(nRefReal, VSMALL);
        stepWorkspace.parcelCountTarget[c] =
            quiet ? Real(0) : betaC*nRefReal;
        stepWorkspace.parcelMassCap[c] =
            quiet ? Real(0) : rhoV;

        if (!mesh.isOwned(c) || !(total[c].rho > 0)) continue;
        parcelMassMin = std::min
        (
            parcelMassMin, stepWorkspace.parcelMassCell[c]
        );
        parcelMassMax = std::max
        (
            parcelMassMax, stepWorkspace.parcelMassCell[c]
        );
        parcelCountMin = std::min
        (
            parcelCountMin, stepWorkspace.parcelCountTarget[c]
        );
        parcelCountMax = std::max
        (
            parcelCountMax, stepWorkspace.parcelCountTarget[c]
        );
        parcelCountSum += stepWorkspace.parcelCountTarget[c];
        ++ownedCellCount;
    }

    //- A rank whose owned cells are all exact-zero vacuum has no positive
    //- density cell; reduce the parcel-mass bounds globally before checking
    //- so such a rank does not fail locally.  One MPI_MIN on {min, -max}
    //- yields both bounds bit-identically (negation is exact).
    Real massStatistics[2] = {parcelMassMin, -parcelMassMax};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, massStatistics, 2, MPIU_REAL, MPI_MIN, mesh.comm
    ));
    const Real parcelMassMinGlobal = massStatistics[0];
    const Real parcelMassMaxGlobal = -massStatistics[1];

    PetscCheck
    (
        parcelMassMaxGlobal > 0
        && std::isfinite(parcelMassMaxGlobal)
        && parcelMassMinGlobal > 0,
        mesh.comm, PETSC_ERR_FP,
        "computeParcelResolution: invalid per-cell parcel mass "
        "min=%.6e max=%.6e",
        static_cast<double>(parcelMassMinGlobal),
        static_cast<double>(parcelMassMaxGlobal)
    );

    if (debugLevel() >= 2)
    {
        Real countMin = parcelCountMin, countMax = parcelCountMax;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &countMin, 1, MPIU_REAL, MPI_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &countMax, 1, MPIU_REAL, MPI_MAX, mesh.comm
        ));
        Real sumStatistics[2] =
        {
            parcelCountSum, static_cast<Real>(ownedCellCount)
        };
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, sumStatistics, 2, MPIU_REAL, MPI_SUM, mesh.comm
        ));
        LOG
        (
            2, "[particles] resolution N_r=%d/cell: "
            "live target min=%.2f mean=%.2f max=%.2f, m_p in [%.3e, %.3e] kg",
            static_cast<int>(nRef),
            static_cast<double>(countMin),
            static_cast<double>(sumStatistics[0]
                /std::max(sumStatistics[1], Real(1))),
            static_cast<double>(countMax),
            static_cast<double>(parcelMassMinGlobal),
            static_cast<double>(parcelMassMaxGlobal)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::updateSourceFactor
(
    StepWorkspace&           stepWorkspace,
    const KineticFrame&      kineticFrame,
    const std::vector<ConservedState>& total,
    Reconstruction&          reconstruction,
    const Real               dt
)
{
    const PetscInt nc = mesh.nCells;

    Real aLo = GREAT, aHi = -GREAT;
    PetscInt nLive = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        Real alpha = 0;
        const Real horizonTime = kineticFrame.horizon.horizonTime(c);

        if (mesh.isOwned(c) && isResolvable(total[c])
            && horizonTime > VSMALL)
        {
            const Vec3 u = kineticFrame.prim[c].U;
            const Real um = mag(u);
            const Real horizonTimeRate = (prevDt > VSMALL)
                ? (horizonTime - horizonTimePrev[c])/prevDt
                : Real(0);
            const std::vector<Real>& horizonField =
                kineticFrame.horizon.horizonTimeField();
            const Vec3 gOverV = reconstruction.fieldDivergence(horizonField, c);
            const Real advect = (um > VSMALL)
                ? ((gOverV & (u/um)) * um) : Real(0);
            Real a = 1.0 - horizonTimeRate - advect;
            if (!(a > 0) || !std::isfinite(a)) a = 0;
            alpha = a;
            //- grad T_i from the same Green-Gauss slopes (Eq.64), one direction
            //- per active coordinate.
            Vec3 horizonTimeGrad(0, 0, 0);
            horizonTimeGrad.x = (gOverV & Vec3(1, 0, 0));
            if (mesh.dim > 1)
            {
                horizonTimeGrad.y = (gOverV & Vec3(0, 1, 0));
            }
            if (mesh.dim > 2)
            {
                horizonTimeGrad.z = (gOverV & Vec3(0, 0, 1));
            }
            stepWorkspace.horizonTimeGrad[c] = horizonTimeGrad;
            stepWorkspace.horizonTimeRate[c] = horizonTimeRate;
            ++nLive;
        }
        else
        {
            stepWorkspace.horizonTimeGrad[c] = Vec3(0, 0, 0);
            stepWorkspace.horizonTimeRate[c] = 0;
        }
        stepWorkspace.alphaSrc[c] = alpha;
        aLo = std::min(aLo, alpha);
        aHi = std::max(aHi, alpha);
        horizonTimePrev[c] = horizonTime;
    }
    prevDt = dt;

    if (debugLevel() >= 2)
    {
        if (!(aLo < GREAT)) { aLo = aHi = 0; }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &aLo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &aHi, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));

        LOG
        (
            2, "[wpd] particle source alpha Eq.(66): range [%.6e, %.6e] "
            "live cells=%d", static_cast<double>(aLo), static_cast<double>(aHi),
            static_cast<int>(nLive)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::computeRelaxationTarget
(
    StepWorkspace&           stepWorkspace,
    const KineticFrame&      kineticFrame,
    const std::vector<ConservedState>& total,
    Reconstruction&          reconstruction
)
{
    const PetscInt nc = mesh.nCells;

    PetscCheck
    (
        particleBackend != nullptr, mesh.comm, PETSC_ERR_PLIB,
        "computeRelaxationTarget requires the Rust ParticleBackend"
    );
    std::vector<Vec3>& qP = heatFluxParticle;//- heat flux from particle, Eq.(6)
    PetscCall(particleBackend->particleHeatFlux(total, qP));

    PetscInt nWithQ = 0;
    Real qLo = GREAT, qHi = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        stepWorkspace.cellGradients[c] = reconstruction.cellGradient(c);

        RelaxTarget t = makeRelaxTarget
        (
            kineticFrame.prim[c].rho, kineticFrame.prim[c].U, kineticFrame.prim[c].T,
            gas, Vec3(0, 0, 0)
        );
        if (t.isValid() && mesh.isOwned(c) && kineticFrame.nu[c] > VSMALL)
        {
            const Real mu = t.p()/kineticFrame.nu[c];
            const Real kappa = gas.thermalConductivity(mu);
            const Vec3 qNS = -(kappa)*stepWorkspace.cellGradients[c].T;

            t.q = kineticFrame.horizon.A1Cell(static_cast<int>(c))*qNS + qP[c];

            const Real qm = mag(t.q);
            if (std::isfinite(qm) && qm > VSMALL)
            {
                ++nWithQ;
                qLo = std::min(qLo, qm);
                qHi = std::max(qHi, qm);
            }
            else
            {
                t.q = Vec3(0, 0, 0);
            }
        }

        stepWorkspace.target[c] = t;
    }

    if (debugLevel() >= 2)
    {
        if (!(qLo < GREAT)) qLo = qHi = 0;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &qLo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &qHi, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscInt nQGlobal = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &nWithQ, &nQGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));

        LOG
        (
            2, "[wpd] relaxation target G Eq.(4): cells with q=%d, "
            "|q| range [%.3e, %.3e], Pr=%.3f",
            static_cast<int>(nQGlobal), static_cast<double>(qLo),
            static_cast<double>(qHi), static_cast<double>(gas.prandtl)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::prepare
(
    StepWorkspace&      stepWorkspace,
    const KineticFrame& kineticFrame,
    RunState&           state,
    Reconstruction&     reconstruction,
    const Real          dt
)
{
    PetscCall(computeParcelResolution
    (
        stepWorkspace, kineticFrame, state.total, state.quiet
    ));

    //- Green-Gauss + Barth-Jespersen limited primitive slopes.
    PetscCall
    (
        reconstruction.update
        (
            state.total, &kineticFrame.horizon.cellEtaField(), &kineticFrame.nu,
            &kineticFrame.horizon.horizonTimeField(), &state.quiet.modes(),
            &state.quiet.backgrounds()
        )
    );

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(stepWorkspace, kineticFrame, state.total, reconstruction, dt));

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    PetscCall(computeRelaxationTarget
    (
        stepWorkspace, kineticFrame, state.total, reconstruction
    ));

    //- Analytic-level background component: a quiescent equilibrium cell has
    //- a known deterministic Maxwellian target G = G_bg (zero heat flux), so
    //- its source target does not inherit any roundoff-level noise from the
    //- perturbations that may have entered below activation.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!state.quiet.sourceSuppressed(c))
        {
            continue;
        }
        RelaxTarget t;
        const ConservedState& bg = state.quiet.background(c);
        if (isResolvable(bg))
        {
            const Real eInt = internalEnergyDensity(bg);
            const Real T = 2.0*eInt/(gas.dof()*bg.rho*gas.R);
            if (T > 0 && std::isfinite(T))
            {
                t = makeRelaxTarget
                (
                    bg.rho, bg.rhoU/bg.rho, T, gas, Vec3(0, 0, 0)
                );
            }
        }
        stepWorkspace.target[c] = t;
    }

    return PETSC_SUCCESS;
}

}
