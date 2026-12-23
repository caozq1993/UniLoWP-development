#include "step/kinetics.H"

#include "numerics/kineticModel.H"
#include "operators/particle/particleBackend.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>

namespace wpd
{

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
        ? enthalpyTotalBound/gas.cp() : Real(1.0e300);
    uMaxEnv = (enthalpyTotalVacuum > 0
               && std::isfinite(enthalpyTotalVacuum))
        ? std::max(Real(1.5)*envelope.uMax,
                   std::sqrt(2.0*enthalpyTotalVacuum)) : Real(1.0e300);

    return PETSC_SUCCESS;
}

PetscErrorCode Kinetics::initialize()
{
    PetscCall(computeHomogeneousAxes());
    horizonTimePrev.assign(static_cast<std::size_t>(mesh.nCells), Real(0));
    nuEta.assign(static_cast<std::size_t>(mesh.nCells), Real(0));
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

PetscBool Kinetics::homogeneousFace(const PetscInt face) const
{
    const Vec3& n = mesh.faceNormal[face];
    for (int d = 0; d < 3; ++d)
    {
        if (homogeneous[d] && std::fabs(n[d]) > 0.999) return PETSC_TRUE;
    }
    return PETSC_FALSE;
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

    //- Reference acoustic speed of under-resolved cells: it keeps the horizon
    //- and eta non-zero (A0 > 0) without any density floor.
    const Real aRef = std::sqrt(gammaC*Rgas*std::max(props.referenceTemperature, Real(1)));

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
            //- Unified admissible primitive for the kinetic context (CFL,
            //- nu, horizon, relaxation target and source sampling).  A
            //- near-vacuum conserved state has T ~ 1/rho and can carry a
            //- spurious hot primitive; bounding it here prevents the source
            //- and time scale from amplifying that noise.  The wave flux
            //- itself uses the projected conserved states, so this bound does
            //- not silently alter the total update.
            if (p.T > temperatureMaxEnv) ++nClampT;
            p.T = std::min(p.T, temperatureMaxEnv);
            const Real um = mag(p.U);
            if (um > uMaxEnv && um > VSMALL_)
            {
                p.U = p.U*(uMaxEnv/um);
                ++nClampU;
            }
            p.soundSpeed   = std::sqrt(gammaC*Rgas*std::max(p.T, Real(0)));
        }
        kineticFrame.prim[c] = p;

        const bool live = isResolvable(w);
        const Vec3 Uc   = live ? p.U : Vec3(0, 0, 0);
        const Real ac   = live ? p.soundSpeed : aRef;

        Real rate = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (homogeneousFace(fk)) continue;
            rate += (std::fabs(Uc & mesh.outwardNormal(c, fk)) + ac)
                  *mesh.faceArea[fk];
        }
        kineticFrame.cellRate[c] = rate;
    }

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

        if (!isResolvable(w) || !(T > SMALL_) || !(referenceViscosity > 0))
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
        Real lo = GREAT_, hi = 0;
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
    const Real gammaC = gas.gamma();
    const Real Rgas   = gas.R;
    const Real aRef   = std::sqrt(gammaC*Rgas*std::max(props.referenceTemperature, Real(1)));

    Real etaLo = GREAT_, etaHi = 0;
    Real horLo = GREAT_, horHi = 0;
    PetscInt nActive = 0;

    //- Every cell (owned and ghost) uses the same admissible nu computed by
    //- updateNu(); no raw-state recomputation is mixed into the horizon.
    const std::size_t n = static_cast<std::size_t>(mesh.nCells);
    PetscCheck
    (
        nuEta.size() == n && kineticFrame.cellRate.size() == n,
        mesh.comm, PETSC_ERR_PLIB,
        "computeHorizon: scratch not sized (%d/%d vs %d)",
        static_cast<int>(nuEta.size()), static_cast<int>(kineticFrame.cellRate.size()),
        static_cast<int>(mesh.nCells)
    );
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        nuEta[static_cast<std::size_t>(c)] = kineticFrame.nu[c];
    }

    //- Eq.(50),(60),(81): the single production point of T_c, eta_c and the
    //- cell weights A0/A1.
    kineticFrame.horizon.update(kineticFrame.cellRate, mesh.cellVolume, nuEta, props.CFL_l);

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const CellPrimitive& p = kineticFrame.prim[c];
        Real speed = 0;
        if (p.rho > 0)
        {
            speed = mag(p.U) + p.soundSpeed;
            if (std::isfinite(speed) && speed > VSMALL_) ++nActive;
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
    const std::vector<CellMode>& cellMode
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
    Real parcelMassMin = GREAT_, parcelMassMax = 0;
    Real parcelCountMin = GREAT_, parcelCountMax = 0, parcelCountSum = 0;
    PetscInt ownedCellCount = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        const Real betaC = kineticFrame.horizon.betaCell(static_cast<int>(c));
        const bool quiet = (c < static_cast<PetscInt>(cellMode.size())
            && cellMode[c] == CellMode::QuietBackground);
        const Real rhoV = total[c].rho*mesh.cellVolume[c];

        //- targetCount * parcelMass = beta*rho*V keeps the particle share
        //- beta*rho*V anchored while parcelMass = rho*V/N_r fixes the
        //- reference statistical resolution of every active cell.
        stepWorkspace.parcelMassCell[c] =
            rhoV/std::max(nRefReal, VSMALL_);
        stepWorkspace.parcelCountTarget[c] =
            quiet ? Real(0) : betaC*nRefReal;
        stepWorkspace.parcelMassTarget[c] =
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
    //- density cell; reduce the resolution statistics globally before
    //- checking so such a rank does not fail locally.
    Real minimumStatistics[2] = {parcelMassMin, parcelCountMin};
    Real maximumStatistics[2] = {parcelMassMax, parcelCountMax};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, minimumStatistics, 2, MPIU_REAL, MPI_MIN, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, maximumStatistics, 2, MPIU_REAL, MPI_MAX, mesh.comm
    ));
    Real sumStatistics[2] =
    {
        parcelCountSum, static_cast<Real>(ownedCellCount)
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, sumStatistics, 2, MPIU_REAL, MPI_SUM, mesh.comm
    ));

    PetscCheck
    (
        maximumStatistics[0] > 0
        && std::isfinite(maximumStatistics[0])
        && minimumStatistics[0] > 0,
        mesh.comm, PETSC_ERR_FP,
        "computeParcelResolution: invalid per-cell parcel mass "
        "min=%.6e max=%.6e",
        static_cast<double>(minimumStatistics[0]),
        static_cast<double>(maximumStatistics[0])
    );

    if (debugLevel() >= 2)
    {
        LOG
        (
            2, "[particles] resolution N_r=%d/cell: "
            "live target min=%.2f mean=%.2f max=%.2f, m_p in [%.3e, %.3e] kg",
            static_cast<int>(nRef),
            static_cast<double>(minimumStatistics[1]),
            static_cast<double>(sumStatistics[0]
                /std::max(sumStatistics[1], Real(1))),
            static_cast<double>(maximumStatistics[1]),
            static_cast<double>(minimumStatistics[0]),
            static_cast<double>(maximumStatistics[0])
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

    Real aLo = GREAT_, aHi = -GREAT_;
    PetscInt nLive = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        Real alpha = 0;
        const Real horizonTime = kineticFrame.horizon.horizonTime(c);

        if (mesh.isOwned(c) && isResolvable(total[c])
            && horizonTime > VSMALL_)
        {
            const Vec3 u = kineticFrame.prim[c].U;
            const Real um = mag(u);
            const Real horizonTimeRate = (prevDt > VSMALL_)
                ? (horizonTime - horizonTimePrev[c])/prevDt
                : Real(0);
            const Real advect = (um > VSMALL_)
                ? reconstruction.directionalSlope
                  (
                      kineticFrame.horizon.horizonTimeField(), c, u/um
                  )*um : Real(0);
            Real a = 1.0 - horizonTimeRate - advect;
            if (!(a > 0) || !std::isfinite(a)) a = 0;
            alpha = a;
            //- grad T_i from the same limited slopes (Eq.64), one direction
            //- per active coordinate.
            const std::vector<Real>& horizonField =
                kineticFrame.horizon.horizonTimeField();
            Vec3 horizonTimeGrad(0, 0, 0);
            horizonTimeGrad.x =
                reconstruction.directionalSlope(horizonField, c, Vec3(1, 0, 0));
            if (mesh.dim > 1)
            {
                horizonTimeGrad.y =
                    reconstruction.directionalSlope(horizonField, c, Vec3(0, 1, 0));
            }
            if (mesh.dim > 2)
            {
                horizonTimeGrad.z =
                    reconstruction.directionalSlope(horizonField, c, Vec3(0, 0, 1));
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
        if (!(aLo < GREAT_)) { aLo = aHi = 0; }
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
    Reconstruction&          reconstruction,
    const std::vector<Real>* sampleEff
)
{
    const PetscInt nc = mesh.nCells;

    PetscCheck
    (
        particleBackend != nullptr, mesh.comm, PETSC_ERR_PLIB,
        "computeRelaxationTarget requires the Rust ParticleBackend"
    );
    std::vector<Vec3> qP;//- heat flux from particle, Eq.(6)
    PetscCall(particleBackend->particleHeatFlux(total, qP));

    PetscInt nWithQ = 0;
    PetscInt nRegularized = 0;
    Real confLo = 1;
    Real qLo = GREAT_, qHi = 0;
    //- Statistical confidence scale of the previous particle sample:
    //- c = N_eff/(N_eff + N_crit), with N_crit = 64 corresponding to a
    //- ~12.5% relative moment error.  Only cells with truly under-sampled
    //- particle moments are regularized toward the previous stable target;
    //- as N_eff grows the correction vanishes and the original WPD target G
    //- is recovered.
    constexpr Real nCrit = 64;
    for (PetscInt c = 0; c < nc; ++c)
    {
        stepWorkspace.cellGradients[c] = reconstruction.cellGradient(c);
        const RelaxTarget prior = stepWorkspace.target[c];

        RelaxTarget t = makeRelaxTarget
        (
            kineticFrame.prim[c].rho, kineticFrame.prim[c].U, kineticFrame.prim[c].T,
            gas, Vec3(0, 0, 0)
        );
        if (t.valid() && mesh.isOwned(c) && kineticFrame.nu[c] > VSMALL_)
        {
            const Real mu = t.p()/kineticFrame.nu[c];
            const Real kappa = gas.thermalConductivity(mu);
            const Vec3 qNS = -(kappa)*stepWorkspace.cellGradients[c].T;

            t.q = kineticFrame.horizon.A1Cell(static_cast<int>(c))*qNS + qP[c];

            const Real qm = mag(t.q);
            if (std::isfinite(qm) && qm > VSMALL_)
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

        if (t.valid() && prior.valid() && sampleEff != nullptr
            && static_cast<std::size_t>(c) < sampleEff->size())
        {
            const Real nEff = (*sampleEff)[static_cast<std::size_t>(c)];
            if (std::isfinite(nEff) && nEff >= 0)
            {
                const Real conf = nEff/(nEff + nCrit);
                if (conf < 1)
                {
                    t.U = conf*t.U + (1 - conf)*prior.U;
                    t.T = conf*t.T + (1 - conf)*prior.T;
                    t.q = conf*t.q;
                    if (!(t.T > 0) || !std::isfinite(t.T)
                        || !std::isfinite(t.U.x) || !std::isfinite(t.U.y)
                        || !std::isfinite(t.U.z))
                    {
                        t = prior;
                    }
                    ++nRegularized;
                    confLo = std::min(confLo, conf);
                }
            }
        }
        stepWorkspace.target[c] = t;
    }

    if (debugLevel() >= 2)
    {
        if (nRegularized > 0)
        {
            LOG
            (
                2, "[wpd] relaxation target G regularized on %d cells "
                "(min confidence %.3e)",
                static_cast<int>(nRegularized),
                static_cast<double>(confLo)
            );
        }
        if (!(qLo < GREAT_)) qLo = qHi = 0;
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
        stepWorkspace, kineticFrame, state.total, state.cellMode
    ));

    //- Scheme B: Green-Gauss + Barth-Jespersen limited primitive slopes.
    PetscCall
    (
        reconstruction.update
        (
            state.total, &kineticFrame.horizon.cellEtaField(), &kineticFrame.nu,
            &kineticFrame.horizon.horizonTimeField(), &state.cellMode,
            &state.backgroundState
        )
    );

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(stepWorkspace, kineticFrame, state.total, reconstruction, dt));

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    const std::vector<Real>* sampleEff = nullptr;
    if (particleBackend != nullptr)
    {
        const std::vector<Real>& se = particleBackend->sampleEffective();
        if (se.size() >= static_cast<std::size_t>(mesh.nCells))
        {
            sampleEff = &se;
        }
    }
    PetscCall(computeRelaxationTarget
    (
        stepWorkspace, kineticFrame, state.total, reconstruction, sampleEff
    ));

    //- Analytic-level background component: a quiescent equilibrium cell has
    //- a known deterministic Maxwellian target G = G_bg (zero heat flux), so
    //- its source target does not inherit any roundoff-level noise from the
    //- perturbations that may have entered below activation.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (c >= static_cast<PetscInt>(state.cellMode.size())
            || state.cellMode[c] != CellMode::QuietBackground)
        {
            continue;
        }
        RelaxTarget t;
        const ConservedState& bg = state.backgroundState[c];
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

//- VHS collision frequency from a conserved state (Eq.(62)).
Real Kinetics::nuOfState(const ConservedState& w) const
{
    const Real rho = w.rho;
    if (!(rho > 0)) return Real(0);
    const Real eInt = internalEnergyDensity(w);
    if (!(eInt > 0)) return Real(0);
    const Real T = 2.0*eInt/(gas.dof()*rho*gas.R);
    if (!(T > 0)) return Real(0);
    const Real mu = props.referenceViscosity*std::pow(T/props.referenceTemperature, props.omega);
    if (!(mu > VSMALL_)) return Real(0);
    const Real p = rho*gas.R*T;
    return p/mu;
}

}
