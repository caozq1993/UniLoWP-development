#include "solver/solver.H"

#include "config/initFields.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace wpd
{

Solver::Solver(Mesh& meshIn, const Props& propsIn)
:
    mesh(meshIn),
    props(propsIn),
    gas(makeGasModel(propsIn)),
    fields(),
    cloud(),
    recon(meshIn, meshIn.dim, gas),
    derived(meshIn, propsIn, gas),
    ledger(),
    wave(meshIn, propsIn, gas, bcs, recon, derived, state, cloud, ledger),
    particles(derived, state, cloud),
    writer(meshIn, gas, propsIn.outputDouble, propsIn.outputCompression),
    restart(meshIn, state, cloud),
    nd(meshIn.dim),
    ncomp(meshIn.dim + 2),
    step(0),
    time(0),
    lastDt(0),
    wallStart(MPI_Wtime()),
    nReportRows(0)
{
}

Solver::~Solver()
{
    //- PETSc objects are released in the explicit finalisation below.
}

PetscErrorCode Solver::finalize()
{
    PetscCall(fields.destroy());
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::initialize()
{
    derived.computeHomogeneousAxes();
    PetscCall(bcs.initialize(mesh.patches));

    recon.limiter = props.limiter;
    LOG
    (
        0, "[solver] reconstruction=vanleer (limiter=%s)",
        limiterName(recon.limiter)
    );

    PetscCall(cloud.init(mesh, props, gas));
    cloud.bcs = &bcs;          // parcel channel reads the same BC objects
    PetscCall(fields.create(mesh, ncomp));

    state.resize(mesh.nCells);
    derived.resize(mesh.nCells);
    PetscCall(makeEnvelope(mesh, props, gas, envelope));
    derived.setEnvelope(envelope.enthalpyTotalMax, envelope.uMax);
    LOG
    (
        1, "[regime] envelope enthalpyTotalMax=%.6e J/kg uMax=%.6e m/s",
        static_cast<double>(envelope.enthalpyTotalMax),
        static_cast<double>(envelope.uMax)
    );
    wave.initializeWallDiagnostics();

    //- Steady-window average of the cell state: the two user times bound the
    //- window, and every step inside it is one sample (dt weighted).
    meanAccum.assign(mesh.nCells, Cons());
    meanW = 0;
    meanSteps = 0;
    if (props.steadyAverage)
    {
        LOG
        (
            0, "[steadyAvg] cell-state averaging over [%.4e, %.4e] s "
            "(one sample per time step, written as <stem>_mean.xdmf)",
            static_cast<double>(props.steadyAverageStart),
            static_cast<double>(props.steadyAverageEnd)
        );
    }

    PetscCall(setInitialState());

    {
        Real ref[3] = {0, 0, 0};      // {has inlet, rho, T}
        for (const MeshPatch& mp : mesh.patches)
        {
            if (mp.kind == PatchKind::inlet && mp.rho > ref[1])
            {
                ref[0] = 1;
                ref[1] = mp.rho;
                ref[2] = mp.T;
            }
        }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, ref, 3, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        const bool fromInlet = ref[0] > 0.5;
        Real rhoRef = ref[1], TRef = ref[2];
        if (!fromInlet)
        {
            Real rhoMax = 0;
            for (PetscInt c = 0; c < mesh.nCells; ++c)
            {
                rhoMax = std::max(rhoMax, state.total[c].rho);
            }
            PetscCallMPI(MPI_Allreduce
            (
                MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
            ));
            Real Tmax = 0;
            for (PetscInt c = 0; c < mesh.nCells; ++c)
            {
                const Cons& w = state.total[c];
                if (!(w.rho >= rhoMax) || !(w.rho > 0)) continue;
                const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
                if (eInt > 0)
                {
                    Tmax = std::max
                    (
                        Tmax, 2.0*eInt
                        /(static_cast<Real>(gas.nDOF)*w.rho*gas.R)
                    );
                }
            }
            PetscCallMPI(MPI_Allreduce
            (
                MPI_IN_PLACE, &Tmax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
            ));
            rhoRef = rhoMax;
            TRef   = Tmax;
        }
        derived.setReference(rhoRef, TRef);

        const Real lambdaRef = props.meanFreePath(rhoRef);
        LOG
        (
            0, "[solver] reference state (from %s): rho=%.6e T=%.6e -> "
            "lambda_ref=%.6e m",
            fromInlet ? "the inlet" : "the densest initial cell",
            static_cast<double>(rhoRef), static_cast<double>(TRef),
            static_cast<double>(lambdaRef)
        );
    }

    PetscCall(cloud.moments(state.particle));

    //- Prime the per-step caches on the initial state before the first
    //- wave/particle exchange; no threshold is derived here.
    PetscCall(derived.updateStepContext(state, step, time));
    PetscCall(derived.updateNu(state));
    PetscCall(derived.computeHorizon(state));
    PetscCall(derived.computeParcelResolution(state));
    PetscCall(updateWaveState());
    PetscCall
    (
        recon.update
        (
            state.total, &derived.horizon.etaCellField(), &derived.nu,
            &derived.horizon.horizonTimeField(), &derived.horizon.a0CellField()
        )
    );
    PetscCall(writeFields());
    PetscCall(fields.refresh(state.total));

    LOG
    (
        0, "[solver] initial state: rho in [%.6e, %.6e]",
        static_cast<double>((*std::min_element(
            state.total.begin(), state.total.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho),
        static_cast<double>((*std::max_element(
            state.total.begin(), state.total.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::setInitialState()
{
    const Real Rgas = gas.R;
    const Real nDOF = static_cast<Real>(gas.nDOF);

    std::vector<InitRegion> regions;
    PetscCall(readInitFields(mesh.comm, props.initFieldsFile, regions));

    std::vector<unsigned char> covered(mesh.nCells, 0);
    for (const InitRegion& region : regions)
    {
        PetscInt nOwned = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            const Vec3 xc = mesh.cellCenter[c];

            //- A blended region fades in over `blend` metres across its face
            //- instead of overwriting the previous state in one cell; a hard
            //- region keeps the inclusive containment test.
            Real weight = 1.0;
            if (region.blend > 0.0)
            {
                const Real d = regionBlendDistance(region, xc, nd);
                const Real wTanh = 0.5*(1.0 + std::tanh(d/region.blend));
                if (!covered[c])
                {
                    //- Nothing to blend into yet: this cell is the base state.
                    if (wTanh <= 0.5) continue;
                }
                else
                {
                    weight = wTanh;
                    if (weight <= 1.0e-6) continue;
                }
            }
            else if (!regionContains(region, xc, nd))
            {
                continue;
            }

            const Vec3 U = region.hasU ? region.U : Vec3(0, 0, 0);

            Cons wNew;
            wNew.rho  = region.rho;
            wNew.rhoU = region.rho*U;
            wNew.rhoE = 0.5*region.rho*(magSqr(U) + nDOF*Rgas*region.T);

            Cons& wc = state.total[c];
            if (weight < 1.0)
            {
                const Real o = 1.0 - weight;
                wc.rho    = weight*wNew.rho    + o*wc.rho;
                wc.rhoU.x = weight*wNew.rhoU.x + o*wc.rhoU.x;
                wc.rhoU.y = weight*wNew.rhoU.y + o*wc.rhoU.y;
                wc.rhoU.z = weight*wNew.rhoU.z + o*wc.rhoU.z;
                wc.rhoE   = weight*wNew.rhoE   + o*wc.rhoE;
            }
            else
            {
                wc = wNew;
            }
            state.wave[c] = wc;
            if (weight > 0.5)
            {
                covered[c] = 1;
                if (mesh.owned(c)) ++nOwned;
            }
        }

        PetscInt nGlobal = 0;
        PetscCall(MPI_Allreduce
        (
            &nOwned, &nGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        LOG
        (
            0, "[solver] initFields region '%s' (%s): %d cells",
            region.name.c_str(), regionShapeName(region.shape),
            static_cast<int>(nGlobal)
        );
        if (nGlobal == 0)
        {
            WARN
            (
                "initFields region '%s' (%s) selected no cells; "
                "check its shape and bounds",
                region.name.c_str(), regionShapeName(region.shape)
            );
        }
    }

    PetscInt nUncovered = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!covered[c] && mesh.owned(c)) ++nUncovered;
    }
    PetscInt nUncoveredGlobal = 0;
    PetscCall(MPI_Allreduce
    (
        &nUncovered, &nUncoveredGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    PetscCheck
    (
        nUncoveredGlobal == 0, mesh.comm, PETSC_ERR_ARG_WRONG,
        "initFields regions in '%s' leave %d owned cells uncovered; the "
        "regions must initialize the whole domain",
        props.initFieldsFile.c_str(), static_cast<int>(nUncoveredGlobal)
    );

    PetscCall(writeFields());

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateParticleMoments()
{
    //- Eq.(72): U_P is read off the transported parcel book.  It feeds the
    //- particle channel of the update and the wave residual U_W = U - U_P of
    //- Eq.(80).  It never overwrites the total state: Eq.(51) advances U by
    //- the wave and parcel fluxes only, and the identity U_P = U_W = U holds
    //- only for a uniform equilibrium where P = (1-A0) M.  Off equilibrium the
    //- two books differ by the genuine first-order moment -A1 tau D_t G_0 of
    //- Eq.(60), so any per-step projection of U onto U_P removes physics.
    PetscCall(cloud.moments(state.particle));

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateTotalState()
{
    PetscInt nZero = 0;

    //- Physical total-enthalpy bound of an admissible state of this case:
    //- 2 enthalpyTotalMax for a shock, and
    //- 2 enthalpyTotalMax/(gamma-1) for a rarefaction into vacuum
    //- (u_vac = 2 c0/(gamma-1)).
    const Real enthalpyTotalStateBound = derived.enthalpyBound();

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        Cons& w = state.total[c];

        if (!finiteConserved(w))
        {
            std::fprintf
            (
                stderr,
                "[us-fail] rank=%d step=%d cell=%d tag=finite rho=%.9e "
                "rhoU=(%.9e,%.9e,%.9e) rhoE=%.9e\n",
                static_cast<int>(PetscGlobalRank), static_cast<int>(step),
                static_cast<int>(c), static_cast<double>(w.rho),
                static_cast<double>(w.rhoU.x), static_cast<double>(w.rhoU.y),
                static_cast<double>(w.rhoU.z), static_cast<double>(w.rhoE)
            );
            std::fflush(stderr);
        }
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
        if (!mesh.owned(c)) continue;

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
                static_cast<double>(w.rhoE - 0.5*magSqr(w.rhoU)/w.rho)
            );
        }

        //- Shock-free vacuum-expansion envelope, energyTotal = rhoE/rho.
        //- A rarefaction into vacuum converts internal energy into directed
        //- motion up to u_vac = 2 c0/(gamma-1), so the specific total energy
        //- of a gas that started at the boundary stagnation enthalpy is at
        //- most 2/(gamma-1) h_t,max.
        //
        //- This is NOT an admissibility condition.  The bound assumes the gas
        //- is only ever expanded isentropically from the boundary data.  A
        //- shock that MOVES into the ambient does work on it, so the total
        //- enthalpy behind it is not bounded by the reservoir value: for this
        //- case's initial jump (6700 Pa against 0.96 Pa) the exact Riemann
        //- solution reaches 3.9 h_t,max, above the 3 h_t,max envelope.  The
        //- startup of any case initialised with a pressure discontinuity is
        //- therefore a moving blast, and a hard cap on it rejects admissible
        //- states.  Real, runaway energy creation is caught exactly by the
        //- B4 conservation audit (boundary-metered), so this is kept as a
        //- diagnostic counter only.
        {
            const Real energyTotal = w.rhoE/w.rho;
            if (derived.continuumResolved(c))
            {
                const Real ratio = energyTotal/enthalpyTotalStateBound;
                if (ratio > 1.0) ++nEnvelopeOver;
                envRatioMax = std::max(envRatioMax, ratio);
            }
        }
    }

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

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateSourceFactor(const Real dt)
{
    const PetscInt nc = mesh.nCells;

    Real aLo = GREAT_, aHi = -GREAT_;
    PetscInt nLive = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        Real alpha = 0;
        const Real horizonTime = derived.horizon.horizonTime(c);

        if (mesh.owned(c) && derived.isResolvable(state, c)
            && horizonTime > VSMALL_)
        {
            const Vec3 u = derived.prim[c].U;
            const Real um = mag(u);
            const Real horizonTimeRate = (derived.prevDt > VSMALL_)
                ? (horizonTime - derived.horizonTimePrev[c])/derived.prevDt
                : Real(0);
            const Real advect = (um > VSMALL_)
                ? recon.directionalSlope
                  (
                      derived.horizon.horizonTimeField(), c, u/um
                  )*um : Real(0);
            Real a = 1.0 - horizonTimeRate - advect;
            if (!(a > 0) || !std::isfinite(a)) a = 0;
            alpha = a;
            //- grad T_i from the same limited slopes (Eq.64), one direction
            //- per active coordinate.
            const std::vector<Real>& horizonField =
                derived.horizon.horizonTimeField();
            Vec3 horizonTimeGrad(0, 0, 0);
            horizonTimeGrad.x =
                recon.directionalSlope(horizonField, c, Vec3(1, 0, 0));
            if (mesh.dim > 1)
            {
                horizonTimeGrad.y =
                    recon.directionalSlope(horizonField, c, Vec3(0, 1, 0));
            }
            if (mesh.dim > 2)
            {
                horizonTimeGrad.z =
                    recon.directionalSlope(horizonField, c, Vec3(0, 0, 1));
            }
            derived.horizonTimeGrad[c] = horizonTimeGrad;
            derived.horizonTimeRate[c] = horizonTimeRate;
            ++nLive;
        }
        else
        {
            derived.horizonTimeGrad[c] = Vec3(0, 0, 0);
            derived.horizonTimeRate[c] = 0;
        }
        derived.alphaSrc[c] = alpha;
        aLo = std::min(aLo, alpha);
        aHi = std::max(aHi, alpha);
        derived.horizonTimePrev[c] = horizonTime;
    }
    derived.prevDt = dt;

    if (debugLevel() >= 2)
    {
        if (!(aLo < GREAT_)) { aLo = aHi = 0; }
        Real lo = aLo, hi = (aHi > -GREAT_) ? aHi : aLo;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &lo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &hi, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));

        LOG
        (
            2, "[wpd] particle source alpha Eq.(66): range [%.6e, %.6e] "
            "live cells=%d", static_cast<double>(lo), static_cast<double>(hi),
            static_cast<int>(nLive)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::computeRelaxationTarget()
{
    const PetscInt nc = mesh.nCells;
    const Real cp = gas.cp();
    const Real Pr = std::max(gas.Pr, SMALL_);

    std::vector<Vec3> qP;//- heat flux from particle, Eq.(6)
    PetscCall(cloud.heatFlux(state.total, qP));

    PetscInt nWithQ = 0;
    Real qLo = GREAT_, qHi = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        derived.cgrad[c] = recon.cellGradient(c);

        RelaxTarget t = makeRelaxTarget(derived.prim[c].rho, derived.prim[c].U, derived.prim[c].T,
                                        gas, Vec3(0, 0, 0));
        if (t.valid() && mesh.owned(c) && derived.nu[c] > VSMALL_)
        {
            const Real mu = t.p()/derived.nu[c];
            const Real kappa = cp*mu/Pr;
            const Vec3 qNS = -(kappa)*derived.cgrad[c].T;

            t.q = derived.horizon.A1Cell(static_cast<int>(c))*qNS + qP[c];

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
        derived.target[c] = t;
    }

    if (debugLevel() >= 2)
    {
        if (!(qLo < GREAT_)) qLo = qHi = 0;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &qLo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &qHi, 1, MPIU_REAL, MPI_MAX, mesh.comm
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
            static_cast<double>(qHi), static_cast<double>(gas.Pr)
        );
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::computeDeltaT(Real& dt)
{
    if (!props.adjustTimeStep)
    {
        dt = props.deltaT;
        PetscCheck
        (
            dt > 0 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
            "fixed deltaT=%.6e is invalid", static_cast<double>(dt)
        );
        lastDt = dt;
        LOG(2, "[time] fixed deltaT=%.6e", static_cast<double>(dt));
        return PETSC_SUCCESS;
    }

    const PetscInt nc = mesh.nCells;

    PetscCall(derived.updateStepContext(state, step, time));
    //- The cell-level wave share A0 = 1 - exp(-eta) used by the envelope
    //- check must belong to the state being checked.  Build primitives,
    //- nu and eta/A0 on the current total state BEFORE the admissibility
    //- test, so the test cannot run on the previous step's A0.
    PetscCall(derived.computeKineticContext(state));
    PetscCall(derived.updateNu(state));
    PetscCall(derived.computeHorizon(state));
    PetscCall(updateTotalState());
    PetscCall(writeFields());

    PetscInt nActive = 0;
    Real rateInvMax = 0;
    Real lenHorizonMin = GREAT_;
    PetscInt worstCell = -1;
    Vec3 worstX(0, 0, 0);
    Real worstSpeed = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        //- Every cell that receives a wave flux increment must constrain the
        //- global step; the vacuum face mask is applied in the same face loop
        //- that assembles the increment, so there is no skipped-cell class.
        const CellPrim& p = derived.prim[c];
        const Real a = p.a;
        const Vec3 U = p.U;
        if (!std::isfinite(a) || !std::isfinite(mag(U))) continue;
        ++nActive;

        const Real V = mesh.cellVolume[c];
        const Real rate = derived.cellRate[c];
        if (!(rate > VSMALL_) || !(V > VSMALL_)) continue;

        const Real rateInv = rate/V;
        lenHorizonMin = std::min(lenHorizonMin, V/rate);
        if (rateInv > rateInvMax)
        {
            rateInvMax = rateInv;
            worstCell  = c;
            worstX     = mesh.cellCenter[c];
            worstSpeed = mag(U) + a;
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
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lenHorizonMinGlobal, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));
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

    lastDt = dt;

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
    if (std::abs(dt - lastCflLogDt) > 1.0e-2*dt)
    {
        if (rateInvMax >= gRateInv*(1.0 - 1.0e-14))
        {
            const Cons& w = state.total[worstCell];
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real enthalpyTotal = (w.rhoE + (gas.gamma() - 1.0)*eInt)/w.rho;
            LOG_ANY
            (
                2, "[cfl] step=%d dt=%.6e limited by cell %d (rank %d) "
                "centre=(%.4e,%.4e,%.4e) |u|+a=%.4e T=%.4e A0=%.4e "
                "enthalpyTotal/enthalpyTotalMax=%.3f",
                static_cast<int>(step), static_cast<double>(dt),
                static_cast<int>(worstCell),
                static_cast<int>(PetscGlobalRank),
                static_cast<double>(worstX.x), static_cast<double>(worstX.y),
                static_cast<double>(worstX.z),
                static_cast<double>(worstSpeed),
                static_cast<double>(derived.prim[worstCell].T),
                static_cast<double>
                (
                    derived.horizon.A0Cell(static_cast<int>(worstCell))
                ),
                static_cast<double>(enthalpyTotal/envelope.enthalpyTotalMax)
            );
        }
        lastCflLogDt = dt;
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::checkSteady()
{
    if (!props.steadyCheck) return PETSC_SUCCESS;

    if (totRef.empty())
    {
        totRef = state.total;
        steadyRefStep = step;
        return PETSC_SUCCESS;
    }
    if (step - steadyRefStep < props.steadyWindow)
    {
        return PETSC_SUCCESS;
    }

    Real num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& a = state.total[c];
        const Cons& b = totRef[c];
        const Real dr = a.rho - b.rho;
        const Vec3 dm = a.rhoU - b.rhoU;
        const Real de = a.rhoE - b.rhoE;
        num[0] += dr*dr;
        num[1] += magSqr(dm);
        num[2] += de*de;
        den[0] += b.rho*b.rho;
        den[1] += magSqr(b.rhoU);
        den[2] += b.rhoE*b.rhoE;
    }

    Real v[6] = {num[0], den[0], num[1], den[1], num[2], den[2]};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, v, 6, MPIU_REAL, MPIU_SUM, mesh.comm
    ));

    Real rel = 0;
    for (int k = 0; k < 3; ++k)
    {
        rel = std::max(rel, std::sqrt(v[2*k]/std::max(v[2*k + 1], VSMALL_)));
    }

    LOG
    (
        2, "[solver] steady residual: step=%d t=%.6e rel=%.3e",
        static_cast<int>(step), static_cast<double>(time),
        static_cast<double>(rel)
    );
    const bool windowOpen =
        (props.steadyAverage
         && time < props.steadyAverageEnd*(1.0 - 1.0e-12));
    if (!windowOpen && step >= props.steadyMinSteps && rel < props.steadyTol)
    {
        steadyFlag = PETSC_TRUE;
        LOG
        (
            0, "[solver] steady state reached at step=%d t=%.6e rel=%.3e",
            static_cast<int>(step), static_cast<double>(time),
            static_cast<double>(rel)
        );
    }

    totRef = state.total;
    steadyRefStep = step;
    return PETSC_SUCCESS;
}


PetscErrorCode Solver::evolution(const Real dt)
{
    LOG
    (
        2, "[solver] evolution: step=%d t=%.6e dt=%.6e",
        static_cast<int>(step), static_cast<double>(time),
        static_cast<double>(dt)
    );

    PetscCall(prepareStep(dt));

    PetscCall(particles.advance(dt, step, recon.procRank));

    //- Stage 3: Eq.(57)-(59) wave flux; Eq.(51) conservative update with
    //- F_W + F_P.
    PetscCall(wave.computeFlux(dt, step, time));

    PetscCall(applyIncrement());

    PetscCall(recordStepMinimum());

    //- Stage 5: Eq.(72),(80): U_P from the particle moments, U_W = U - U_P.
    PetscCall(finishStep());

    time += dt;
    ++step;

    //- Stage 6: steady-window average of the new state.
    PetscCall(accumulateSteadyWindow(dt));

    LOG
    (
        2, "[solver] evolution done: step=%d t=%.6e particles=%d",
        static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(cloud.count())
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::prepareStep(const Real dt)
{
    //- Fig. 3, entry: the start-of-step total state supplies the relaxation
    //- target, the collision rate and the local horizon for BOTH channels.
    PetscCall(fields.refresh(state.total));

    if (!props.adjustTimeStep)
    {
        PetscCall(derived.updateStepContext(state, step, time));
    }

    PetscCall(updateTotalState());
    //- Primitives, collision rate and horizon: computeDeltaT built all three
    //- for this exact total state (updateTotalState only checks it), so they
    //- are reused; with a fixed step (no computeDeltaT call) build them here.
    const PetscBool fresh = derived.valid();
    if (!fresh) PetscCall(derived.computeKineticContext(state));
    if (!fresh)
    {
        PetscCall(derived.updateNu(state));//- collision frequency per cell

        //- Eq.(50),(60): local horizon T_c, eta_c, A0/A1 from the start
        //- state.
        PetscCall(derived.computeHorizon(state));
    }
    //- Per-cell parcel mass and live-count target need eta, so they follow.
    PetscCall(derived.computeParcelResolution(state));

    //- Eq.(64): the van Leer face increments and the tangential slopes that
    //- feed the NS part of the wave flux.
    PetscCall
    (
        recon.update
        (
            state.total, &derived.horizon.etaCellField(), &derived.nu,
            &derived.horizon.horizonTimeField(), &derived.horizon.a0CellField()
        )
    );

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(dt));

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    PetscCall(computeRelaxationTarget());

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::recordStepMinimum()
{
    Real rhoMin = GREAT_;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.owned(c)) rhoMin = std::min(rhoMin, state.total[c].rho);
    }
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &rhoMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));
    lastMinRho = rhoMin;

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::accumulateSteadyWindow(const Real dt)
{
    if (props.steadyAverage
        && time > props.steadyAverageStart - 1.0e-14
        && time <= props.steadyAverageEnd + 1.0e-14)
    {
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            meanAccum[c].rho    += dt*state.total[c].rho;
            meanAccum[c].rhoU.x += dt*state.total[c].rhoU.x;
            meanAccum[c].rhoU.y += dt*state.total[c].rhoU.y;
            meanAccum[c].rhoU.z += dt*state.total[c].rhoU.z;
            meanAccum[c].rhoE   += dt*state.total[c].rhoE;
        }
        meanW += dt;
        ++meanSteps;
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::applyIncrement()
{
    Real maxDrho = 0, maxDrhoU = 0, maxDrhoE = 0, minRho = GREAT_;
    //- Empty or non-realizable cells are replaced by their particle moments
    //- and the discarded mass/energy is booked.  No density threshold is used.
    PetscInt nEmptied = 0;
    PetscInt nVacStep = 0;

    //- P^{n+1}: the parcel estimate after this step's transport, survival
    //- and source.  Refreshed here so that diagnostics and any empty-state
    //- projection see the same particle state that finishStep will store.
    PetscCall(updateParticleMoments());

    //- Bad-cell audit (auditBadCells): when a cell first crosses the audit
    //- thresholds or a projection fires, print its cumulative per-channel
    //- ledger (wave face flux / wall correction / parcel crossing / source
    //- refill), so the origin of an anomalous rho or p can be attributed.
    const bool auditOn = (props.auditBadCells != PETSC_FALSE);
    if (auditOn
        && auditReported.size() != static_cast<std::size_t>(mesh.nCells))
    {
        auditReported.assign(static_cast<std::size_t>(mesh.nCells), 0);
    }
    PetscInt nAuditPrinted = 0;
    auto auditCell = [&](const PetscInt c, const Cons& w, const char* event)
    {
        if (!auditOn) return;
        bool bad = (event[0] != '\0') || (w.rho > props.auditRhoMax);
        Real pV = 0, TV = 0;
        Prim pr;
        if (consToPrim(w, gas, pr))
        {
            TV = pr.T;
            pV = pr.rho*gas.R*pr.T;
            bad = bad || (pV > props.auditPMax);
        }
        if (!bad || auditReported[static_cast<std::size_t>(c)]) return;
        auditReported[static_cast<std::size_t>(c)] = 1;
        ++nAuditReports;
        if (++nAuditPrinted > 40) return;   //- per-step print cap per rank
        const Vec3& x = mesh.cellCenter[c];
        const Cons& aw = wave.auditWaveSum[c];
        const Cons& ac = wave.auditWallSum[c];
        const Cons& ap = wave.auditPartSum[c];
        //- LOG_ANY: the owning rank reports its own bad cells (LOG would
        //- silence every rank but 0, where few wall-layer cells live).
        LOG_ANY
        (
            0,
            "[audit] step=%d t=%.4e rank=%d cell=%d xyz=(%.3e,%.3e,%.3e) "
            "event=%s rho=%.4e p=%.4e T=%.3e | dRho wave=%.3e part=%.3e | "
            "dE wave=%.3e wall=%.3e part=%.3e | srcMass=%.3e",
            static_cast<int>(step), static_cast<double>(time),
            static_cast<int>(PetscGlobalRank), static_cast<int>(c),
            static_cast<double>(x.x), static_cast<double>(x.y),
            static_cast<double>(x.z), event,
            static_cast<double>(w.rho), static_cast<double>(pV),
            static_cast<double>(TV),
            static_cast<double>(aw.rho), static_cast<double>(ap.rho),
            static_cast<double>(aw.rhoE), static_cast<double>(ac.rhoE),
            static_cast<double>(ap.rhoE),
            (cloud.auditSourceMass.size()
             == static_cast<std::size_t>(mesh.nCells))
                ? static_cast<double>(cloud.auditSourceMass[c]) : 0.0
        );
    };

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        Cons& w = state.total[c];
        const Cons& inc = state.increment[c];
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
            const Cons& P = state.particle[c];
            const bool okP = (P.rho > 0) && temperatureResolvable(P);
            vacLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            vacLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : Cons();
            auditCell(c, w, "vacProj");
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
            const Cons& P = state.particle[c];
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
            vacLedgerMass   += (w.rho  - (okP ? P.rho  : Real(0)))*V;
            vacLedgerEnergy += (w.rhoE - (okP ? P.rhoE : Real(0)))*V;
            w = okP ? P : Cons();
            auditCell(c, w, "posFallback");
            ++nVacStep;
            ++nPosFallback;
            continue;
        }

        auditCell(c, w, "");
    }
    nVacuumProjection += nVacStep;

    Real lo[4] = {maxDrho, maxDrhoU, maxDrhoE, GREAT_};
    minRho = GREAT_;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.owned(c)) minRho = std::min(minRho, state.total[c].rho);
    }
    lo[3] = minRho;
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
        MPI_IN_PLACE, &lo[2], 1, MPIU_REAL, MPI_MAX, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &lo[3], 1, MPIU_REAL, MPI_MIN, mesh.comm
    ));
    PetscInt nEmptiedAll = nEmptied;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nEmptiedAll, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));

    lastDrho   = lo[0];
    lastDrhoU  = lo[1];
    lastDrhoE  = lo[2];
    lastMinRho = lo[3];

    //- tot changed: the cached primitives / face rates of this step are stale.
    derived.invalidate();

    LOG
    (
        2, "[solver] applyIncrement Eq.(51): max|drho|=%.3e "
        "max|drhoU|=%.3e max|drhoE|=%.3e minRho=%.3e "
        "emptied=%d vacuumProj(local)=%d posFallback(total)=%d",
        static_cast<double>(lastDrho), static_cast<double>(lastDrhoU),
        static_cast<double>(lastDrhoE),
        static_cast<double>(lastMinRho), static_cast<int>(nEmptiedAll),
        static_cast<int>(nVacStep), static_cast<int>(nPosFallback)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateWaveState()
{
    //- Eq.(80): U_W = U - U_P.
    state.updateWave(mesh);
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeFields()
{
    PetscCall(fields.commit(state.total));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::finishStep()
{
    //- P was refreshed by applyIncrement; U_W = U - U_P follows from the
    //- final total state (Eq.80).
    PetscCall(updateWaveState());
    PetscCall(writeFields());
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::totalsBook(Totals& t) const
{
    return state.bookTotals(mesh, t);
}

PetscErrorCode Solver::totalsWave(Totals& t) const
{
    return state.waveTotals(mesh, t);
}

PetscErrorCode Solver::totalsParticle(Totals& t) const
{
    return state.particleTotals(mesh, t);
}

PetscErrorCode Solver::report(const char* tag)
{
    Totals book, waveT, part;
    Real rhoMin = 0, rhoMax = 0, Tmax = 0, umax = 0;

    //- The ledgers, the extrema and the bc budget only feed debug-level-2
    //- lines, so their reductions are skipped when those cannot print.
    if (debugLevel() >= 2)
    {
        PetscCall(totalsBook(book));
        PetscCall(totalsWave(waveT));
        PetscCall(totalsParticle(part));

        rhoMin = GREAT_;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Cons& w = state.total[c];
            rhoMin = std::min(rhoMin, w.rho);
            rhoMax = std::max(rhoMax, w.rho);
            if (isResolvable(c))
            {
                const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
                const Real T = (eInt > 0)
                    ? 2.0*eInt/(static_cast<Real>(gas.nDOF)*w.rho*gas.R)
                    : Real(0);
                Tmax = std::max(Tmax, T);
                umax = std::max(umax, mag(w.rhoU)/w.rho);
            }
        }

        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &Tmax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &umax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
    }

    PetscInt nPar = cloud.count();
    PetscInt nColl = cloud.nAbsorbed, nEsc = cloud.nSymHits;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nPar, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nColl, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nEsc, 1, MPIU_INT, MPIU_SUM, mesh.comm
    ));

    //- Global boundary mass budget (cumulative since t=0).  A rank only books
    //- the boundary faces it owns, so the ledger reduces the ranks itself.
    if (std::strcmp(tag, "final") == 0 && debugLevel() >= 2)
    {
        PetscCall(ledger.report(mesh.comm));
    }

    if (PetscGlobalRank != 0) return PETSC_SUCCESS;

    //- Full audit line (ledgers, extrema, counters) at debug level 2 only.
    LOG
    (
        2,
        "[report] %-10s step=%d t=%.6e particles=%d | "
        "book m=%.12e e=%.12e | Wc m=%.6e e=%.6e | Wp m=%.6e "
        "|P|=%.3e |Pp|=%.3e | "
        "rho[%.3e,%.3e] Tmax=%.6e |u|max=%.6e | absorbed=%d symHits=%d",
        tag,
        static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(nPar),
        static_cast<double>(book.mass), static_cast<double>(book.energy),
        static_cast<double>(waveT.mass), static_cast<double>(waveT.energy),
        static_cast<double>(part.mass),
        static_cast<double>(mag(book.mom)),
        static_cast<double>(mag(part.mom)),
        static_cast<double>(rhoMin), static_cast<double>(rhoMax),
        static_cast<double>(Tmax), static_cast<double>(umax),
        static_cast<int>(nColl), static_cast<int>(nEsc)
    );

    const double wallSec = MPI_Wtime() - wallStart;

    char etaStr[32];
    if (props.endTime > 0 && time > 0 && std::isfinite(wallSec))
    {
        double rem = static_cast<double>(props.endTime - time)
                   / static_cast<double>(time)*wallSec;
        if (!(rem >= 0) || !std::isfinite(rem)) rem = 0;
        const long sec = static_cast<long>(rem + 0.5);
        std::snprintf
        (
            etaStr, sizeof(etaStr), "%ld:%02ld:%02ld",
            sec/3600, (sec/60)%60, sec%60
        );
    }
    else
    {
        std::snprintf(etaStr, sizeof(etaStr), "%s", "--:--:--");
    }

    //- Header widths are taken from the data format string itself, so the
    //- two can never drift apart.
    if (nReportRows % 50 == 0)
    {
        std::printf
        (
            "%7s %11s %10s %8s %10s %9s %9s %9s %9s %9s %9s %9s\n",
            "step", "t [s]", "dt [s]", "wall[s]", "parcels", "ETA",
            "|drho|", "|drhoU|", "|drhoE|", "minRho", "hits/stp", "abs/stp"
        );
        std::fflush(stdout);
    }
    std::printf
    (
        "%7d %11.4e %10.3e %8.1f %10.2e %9s %9.2e %9.2e %9.2e %9.2e %9d %9d\n",
        static_cast<int>(step),
        static_cast<double>(time),
        static_cast<double>(lastDt),
        wallSec,
        static_cast<double>(nPar),
        etaStr,
        static_cast<double>(lastDrho),
        static_cast<double>(lastDrhoU),
        static_cast<double>(lastDrhoE),
        static_cast<double>(lastMinRho),
        static_cast<int>(nEsc),
        static_cast<int>(nColl)
    );
    std::fflush(stdout);
    ++nReportRows;

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeState(const std::string& filename)
{
    //- Audit fields: the decomposition U = U_W + U_P of the snapshot and the
    //- owning rank of every cell (ghost cells carry -1).
    std::vector<PetscInt> cellRank(mesh.nCells, -1);
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.owned(c))
        {
            cellRank[c] = static_cast<PetscInt>(PetscGlobalRank);
        }
    }
    PetscCall
    (
        writer.writeSnapshot
        (
            filename, state.total, wave.wallDiag, time,
            &state.wave, &state.particle, &cellRank
        )
    );

    if (props.steadyAverage && meanW > 0
        && time >= props.steadyAverageEnd*(1.0 - 1.0e-12))
    {
        std::vector<Cons> mean(mesh.nCells, Cons());
        const Real inv = 1.0/meanW;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            mean[c].rho    = meanAccum[c].rho*inv;
            mean[c].rhoU.x = meanAccum[c].rhoU.x*inv;
            mean[c].rhoU.y = meanAccum[c].rhoU.y*inv;
            mean[c].rhoU.z = meanAccum[c].rhoU.z*inv;
            mean[c].rhoE   = meanAccum[c].rhoE*inv;
        }
        std::string meanFile = filename;
        const std::size_t dot = meanFile.rfind('.');
        if (dot != std::string::npos) meanFile.insert(dot, "_mean");
        PetscCall(writer.writeState(meanFile, mean));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeRestart(const std::string& filename)
{
    return restart.write(filename, step, time);
}

PetscErrorCode Solver::readRestart(const std::string& filename)
{
    PetscCall(restart.read(filename, step, time));

    //- The restart carries the parcel population of the saved step, so the
    //- channel must not seed P^0 from a fresh Maxwellian.
    particles.skipInitialSample();
    //- The restored state differs from the cached context of initialize().
    derived.invalidate();

    //- WPD: rebuild the horizon weights from the restored state.  The stored
    //- wave book is superseded by the residual wave = tot - wp of Eq.(80).
    //- The restart bypasses addParticle(), so the empty-cloud cache from
    //- initialize() must be dropped before the moments are recomputed.
    cloud.invalidateMoments();
    PetscCall(updateParticleMoments());
    PetscCall(derived.updateStepContext(state, step, time));
    PetscCall(derived.updateNu(state));
    PetscCall(derived.computeHorizon(state));
    PetscCall(derived.computeParcelResolution(state));
    PetscCall(updateWaveState());
    PetscCall
    (
        recon.update
        (
            state.total, &derived.horizon.etaCellField(), &derived.nu,
            &derived.horizon.horizonTimeField(), &derived.horizon.a0CellField()
        )
    );
    PetscCall(writeFields());

    LOG
    (
        0, "[io] read restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(cloud.count())
    );

    return PETSC_SUCCESS;
}

}
