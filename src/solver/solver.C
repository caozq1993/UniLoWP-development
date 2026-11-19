#include "solver/solver.H"

#include "config/initFields.H"
#include "core/logging.H"
#include "core/trace.H"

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
    writer(meshIn, gas),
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
    regimes.resize(mesh.nCells);
    LOG
    (
        1, "[regime] envelope hMax=%.6e J/kg uMax=%.6e m/s",
        static_cast<double>(envelope.hMax),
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
            "(one sample per time step, written as <stem>_mean.csv)",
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
    PetscCall(recon.update(state.total));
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
            if (!regionContains(region, mesh.cellCenter[c], nd)) continue;
            if (mesh.owned(c)) ++nOwned;

            const Vec3 U = region.hasU ? region.U : Vec3(0, 0, 0);

            Cons w;
            w.rho  = region.rho;
            w.rhoU = region.rho*U;
            w.rhoE = 0.5*region.rho*(magSqr(U) + nDOF*Rgas*region.T);

            state.total[c]     = w;
            state.wave[c]    = w;
            covered[c] = 1;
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
    PetscCall(cloud.moments(state.particle));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateTotalState()
{
    PetscInt nZero = 0, nParticleOnly = 0;
    WPD_TRACE(step, "updateTotalState:enter");

    auto dumpCell = [&](const PetscInt c, const char* tag)
    {
        auto tempOf = [&](const Cons& s)
        {
            return (s.rho > 0)
                ? 2.0*std::max(s.rhoE - 0.5*magSqr(s.rhoU)/s.rho, Real(0))
                  /(static_cast<Real>(gas.nDOF)*s.rho*gas.R)
                : Real(0);
        };
        auto speedOf = [&](const Cons& s)
        {
            return (s.rho > VSMALL_)
                ? std::sqrt(magSqr(s.rhoU))/s.rho : Real(0);
        };
        const Cons& w  = state.total[c];
        const Cons& wp = state.particle[c];
        const Cons& ww = state.wave[c];
        std::vector<PetscInt> nParcel;
        cloud.countPerCell(nParcel);
        std::fprintf
        (
            stderr,
            "[fatal-cell] rank=%d step=%d cell=%d tag=%s "
            "U: rho=%.9e T=%.6e |u|=%.6e rhoE=%.9e rhoU=(%.9e,%.9e,%.9e) | "
            "P: rho=%.9e T=%.6e |u|=%.6e rhoE=%.9e rhoU=(%.9e,%.9e,%.9e) | "
            "W: rho=%.9e T=%.6e |u|=%.6e rhoE=%.9e | "
            "eta=%.3e nu=%.3e horizon=%.3e nPar=%d V=%.6e\n",
            static_cast<int>(PetscGlobalRank), static_cast<int>(step),
            static_cast<int>(c), tag,
            static_cast<double>(w.rho), static_cast<double>(tempOf(w)),
            static_cast<double>(speedOf(w)), static_cast<double>(w.rhoE),
            static_cast<double>(w.rhoU.x), static_cast<double>(w.rhoU.y),
            static_cast<double>(w.rhoU.z),
            static_cast<double>(wp.rho), static_cast<double>(tempOf(wp)),
            static_cast<double>(speedOf(wp)), static_cast<double>(wp.rhoE),
            static_cast<double>(wp.rhoU.x), static_cast<double>(wp.rhoU.y),
            static_cast<double>(wp.rhoU.z),
            static_cast<double>(ww.rho), static_cast<double>(tempOf(ww)),
            static_cast<double>(speedOf(ww)), static_cast<double>(ww.rhoE),
            static_cast<double>(derived.eta[c]),
            static_cast<double>(derived.nu[c]),
            static_cast<double>(derived.horizon[c]),
            static_cast<int>(nParcel[c]),
            static_cast<double>(mesh.cellVolume[c])
        );
        std::fflush(stderr);
        const Cons& inc = state.increment[c];
        std::fprintf
        (
            stderr,
            "   [cell-inc] rank=%d cell=%d dRho=%.9e dRhoU=(%.9e,%.9e,%.9e) "
            "dRhoE=%.9e\n",
            static_cast<int>(PetscGlobalRank), static_cast<int>(c),
            static_cast<double>(inc.rho), static_cast<double>(inc.rhoU.x),
            static_cast<double>(inc.rhoU.y), static_cast<double>(inc.rhoU.z),
            static_cast<double>(inc.rhoE)
        );
        std::fflush(stderr);
        wave.dumpCellFlux(c);
    };

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        Cons& w = state.total[c];

        if (!finiteConserved(w) && wpd::traceEnabled())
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

        if (w.rho < 0)
        {
            dumpCell(c, "negRho");
        }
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
            ++nZero;
            continue;
        }

        if (regimes[c] == CellRegime::particleOnly)
        {
            //- Near vacuum: U^{n+1} = P^{n+1} was applied by applyIncrement,
            //- so no wave-side realizability is required of this cell.
            ++nParticleOnly;
            continue;
        }

        //- waveActive: Eq.(51) must leave a realizable temperature.  A
        //- failure here is a defect of the wave update, not a near-vacuum
        //- signal, so it is reported instead of being repaired.
        if (!temperatureResolvable(w))
        {
            dumpCell(c, "eIntLe0");
            PetscCheck
            (
                false, mesh.comm, PETSC_ERR_FP,
                "[solver] updateTotalState: step %d cell %d is waveActive but "
                "rho=%.6e rhoE=%.6e eInt=%.6e leaves no resolvable temperature",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(w.rho),
                static_cast<double>(w.rhoE),
                static_cast<double>(w.rhoE - 0.5*magSqr(w.rhoU)/w.rho)
            );
        }

        //- A waveActive cell must stay inside the total-enthalpy envelope set
        //- by the boundary data, H = (rhoE + p)/rho.  No boundary of this
        //- solver can create enthalpy (adiabatic walls, isothermal walls,
        //- fixed inlets/outlets), so H > hMax is already impossible for an
        //- admissible state.  The factor 2 is a defect margin, not a physical
        //- clip: it absorbs the O(1/sqrt(N_parcel)) noise of U (~2.5 %) and
        //- the first-order splitting error, while still catching the runaway
        //- states (T ~ 1e6 K) that would otherwise collapse dt.
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real p = (gas.gamma() - 1.0)*eInt;
            const Real H = (w.rhoE + p)/w.rho;
            if (H > 2.0*envelope.hMax)
            {
                dumpCell(c, "Hover");
                PetscCheck
                (
                    false, mesh.comm, PETSC_ERR_FP,
                    "[solver] updateTotalState: step %d cell %d is waveActive "
                    "but H=%.6e exceeds twice the boundary enthalpy envelope "
                    "hMax=%.6e (T=%.6e, |u|=%.6e)",
                    static_cast<int>(step), static_cast<int>(c),
                    static_cast<double>(H),
                    static_cast<double>(envelope.hMax),
                    static_cast<double>(2.0*eInt
                        /(static_cast<Real>(gas.nDOF)*w.rho*gas.R)),
                    static_cast<double>(std::sqrt(magSqr(w.rhoU))/w.rho)
                );
            }
        }
    }

    PetscInt red[2] = {nZero, nParticleOnly};
    WPD_TRACE(step, "updateTotalState:loop");
    PetscCallMPI
    (
        MPI_Allreduce(MPI_IN_PLACE, red, 2, MPIU_INT, MPI_SUM, mesh.comm)
    );
    WPD_TRACE(step, "updateTotalState:reduceInt");
    if (red[1] > 0)
    {
        LOG
        (
            2, "[state] step=%d particleOnly=%d zeroRho=%d",
            static_cast<int>(step), static_cast<int>(red[1]),
            static_cast<int>(red[0])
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
        const Cons& w = state.total[c];
        const Real H = derived.horizon[c];

        if (mesh.owned(c) && w.rho > rhoFloorFlux && H > VSMALL_)
        {
            const Vec3 u = derived.prim[c].U;
            const Real um = mag(u);
            const Real dHdt = (derived.prevDt > VSMALL_)
                            ? (H - derived.Tprev[c])/derived.prevDt : Real(0);
            const Real advect = (um > VSMALL_)
                ? recon.directionalSlope(derived.horizon, c, u/um)*um : Real(0);
            Real a = 1.0 - dHdt - advect;
            if (!(a > 0) || !std::isfinite(a)) a = 0;
            alpha = a;
            //- grad T_i from the same limited slopes (Eq.64), one direction
            //- per active coordinate.
            Vec3 gH(0, 0, 0);
            gH.x = recon.directionalSlope(derived.horizon, c, Vec3(1, 0, 0));
            if (mesh.dim > 1)
            {
                gH.y = recon.directionalSlope(derived.horizon, c, Vec3(0, 1, 0));
            }
            if (mesh.dim > 2)
            {
                gH.z = recon.directionalSlope(derived.horizon, c, Vec3(0, 0, 1));
            }
            derived.horizonGrad[c] = gH;
            derived.dHdtCell[c] = dHdt;
            ++nLive;
        }
        else
        {
            derived.horizonGrad[c] = Vec3(0, 0, 0);
            derived.dHdtCell[c] = 0;
        }
        derived.alphaSrc[c] = alpha;
        aLo = std::min(aLo, alpha);
        aHi = std::max(aHi, alpha);
        derived.Tprev[c] = H;
    }
    derived.prevDt = dt;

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

            t.q = derived.A1[c]*qNS + qP[c];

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

    if (!(qLo < GREAT_)) qLo = qHi = 0;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &qLo, 1, MPIU_REAL, MPI_MIN, mesh.comm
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
    WPD_TRACE(step, "computeDeltaT:updateStepContext");
    PetscCall(updateTotalState());
    WPD_TRACE(step, "computeDeltaT:updateTotalState");
    PetscCall(writeFields());
    WPD_TRACE(step, "computeDeltaT:writeFields");
    //- Primitives and the Eq.(50) face-rate sum, built once here and reused
    //- by evolution (updateNu + computeHorizon) on the same state.
    PetscCall(derived.computeKineticContext(state));
    WPD_TRACE(step, "computeDeltaT:computeKineticContext");

    PetscInt nActive = 0;
    Real rateInvMax = 0;
    Real hMinEff = GREAT_;
    PetscInt worstCell = -1;
    Vec3 worstX(0, 0, 0);
    Real worstSpeed = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        //- Only waveActive cells are advanced by the wave flux.  A
        //- particleOnly cell has its increment replaced by U := P and its
        //- wave weight is A0 < etaNum, so it must not shrink the global step.
        if (regimes[c] == CellRegime::particleOnly) continue;

        const CellPrim& p = derived.prim[c];
        const Real a = p.a;
        const Vec3 U = p.U;
        if (!std::isfinite(a) || !std::isfinite(mag(U))) continue;
        ++nActive;

        const Real V = mesh.cellVolume[c];
        const Real rate = derived.cellRate[c];
        if (!(rate > VSMALL_) || !(V > VSMALL_)) continue;

        const Real rateInv = rate/V;
        hMinEff = std::min(hMinEff, V/rate);
        if (rateInv > rateInvMax)
        {
            rateInvMax = rateInv;
            worstCell  = c;
            worstX     = mesh.cellCenter[c];
            worstSpeed = mag(U) + a;
        }
    }

    Real gRateInv = rateInvMax;
    WPD_TRACE(step, "computeDeltaT:cflLoop");
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gRateInv, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    //- Parcel CFL data: the smallest cell length scale V/Sum(A_f).  With
    //- cflParticle <= 1 a parcel cannot cross more than that fraction of its
    //- host cell in one step, so the frozen-host and frozen-collision
    //- assumptions of the particle channel hold.
    Real hCellMin = GREAT_;
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        Real area = 0;
        const PetscInt nfc = mesh.faceCount(c);
        for (PetscInt k = 0; k < nfc; ++k)
        {
            const PetscInt f = mesh.faceAt(c, k);
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            area += mesh.faceArea[f];
        }
        const Real V = mesh.cellVolume[c];
        if (area > VSMALL_ && V > VSMALL_)
        {
            hCellMin = std::min(hCellMin, V/area);
        }
    }
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &hCellMin, 1, MPIU_REAL, MPI_MIN, mesh.comm
    ));

    Real gh = hMinEff;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gh, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));

    //- Eq.(50) free-transport step of the wave channel.  No speed clip is
    //- applied: a waveActive cell with an out-of-envelope temperature is a
    //- defect and is reported (with dump) in updateTotalState.
    const bool hasWave = gRateInv > 0 && std::isfinite(gRateInv);

    dt = hasWave ? props.maxCo/gRateInv : Real(0);
    bool parcelLimited = false;
    if (props.cflParticle > 0 && envelope.uMax > VSMALL_
        && hCellMin < GREAT_)
    {
        //- envelope.uMax is the fastest speed the boundary data can inject;
        //- a sampled parcel tail can exceed it, so the crossing bound is
        //- approximate (it is not needed for correctness: fly() books every
        //- face crossed by the remaining flight time).
        const Real dtParcel = props.cflParticle*hCellMin/envelope.uMax;
        if (!hasWave || dtParcel < dt)
        {
            dt = dtParcel;
            parcelLimited = true;
        }
    }
    WPD_TRACE(step, "computeDeltaT:done");

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
        "computeDeltaT produced dt=%.6e (waveActive cells=%d, "
        "gRateInv=%.6e, hCellMin=%.6e)",
        static_cast<double>(dt), static_cast<int>(nActive),
        static_cast<double>(gRateInv), static_cast<double>(hCellMin)
    );

    lastDt = dt;

    if (PetscGlobalRank == 0)
    {
        LOG
        (
            2, "[cfl] dt=%.6e Co=%.3f rateInv=%.6e hEff=%.6e active=%d "
            "hCellMin=%.6e uEnv=%.6e parcelLimited=%d",
            static_cast<double>(dt), static_cast<double>(props.maxCo),
            static_cast<double>(gRateInv), static_cast<double>(gh),
            static_cast<int>(nActive), static_cast<double>(hCellMin),
            static_cast<double>(envelope.uMax),
            static_cast<int>(parcelLimited)
        );
    }

    //- Level 1: report the step and the cell that sets it whenever the step
    //- changes materially.  The limiting cell is logged by its owner, so only
    //- the rank holding the global maximum reports it.
    if (std::abs(dt - lastCflLogDt) > 1.0e-2*dt)
    {
        if (parcelLimited)
        {
            if (PetscGlobalRank == 0)
            {
                LOG
                (
                    1, "[cfl] step=%d dt=%.6e limited by the parcel CFL "
                    "(hCellMin=%.4e uEnv=%.4e)",
                    static_cast<int>(step), static_cast<double>(dt),
                    static_cast<double>(hCellMin),
                    static_cast<double>(envelope.uMax)
                );
            }
        }
        else if (rateInvMax >= gRateInv*(1.0 - 1.0e-14))
        {
            const Cons& w = state.total[worstCell];
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real enthalpy = (w.rhoE + (gas.gamma() - 1.0)*eInt)/w.rho;
            LOG_ANY
            (
                1, "[cfl] step=%d dt=%.6e limited by cell %d (rank %d) "
                "centre=(%.4e,%.4e,%.4e) |u|+a=%.4e T=%.4e A0=%.4e "
                "H/hMax=%.3f",
                static_cast<int>(step), static_cast<double>(dt),
                static_cast<int>(worstCell),
                static_cast<int>(PetscGlobalRank),
                static_cast<double>(worstX.x), static_cast<double>(worstX.y),
                static_cast<double>(worstX.z),
                static_cast<double>(worstSpeed),
                static_cast<double>(derived.prim[worstCell].T),
                static_cast<double>(derived.A0[worstCell]),
                static_cast<double>(enthalpy/envelope.hMax)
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
    WPD_TRACE(step, "evolution:prepareStep");

    PetscCall(particles.advance(dt, step, recon.procRank));
    WPD_TRACE(step, "evolution:particles.advance");

    //- Stage 3: Eq.(57)-(59) wave flux; Eq.(51) conservative update with
    //- F_W + F_P.
    PetscCall(wave.computeFlux(dt, step, time));
    WPD_TRACE(step, "evolution:wave.computeFlux");
    PetscCall(applyIncrement());
    WPD_TRACE(step, "evolution:applyIncrement");

    PetscCall(recordStepMinimum());
    WPD_TRACE(step, "evolution:recordStepMinimum");

    //- Stage 5: Eq.(72),(80): U_P from the particle moments, U_W = U - U_P.
    PetscCall(finishStep());
    WPD_TRACE(step, "evolution:finishStep");

    time += dt;
    ++step;

    //- Stage 6: steady-window average of the new state.
    PetscCall(accumulateSteadyWindow(dt));
    WPD_TRACE(step, "evolution:accumulateSteadyWindow");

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
    WPD_TRACE(step, "prepareStep:fields.refresh");

    if (!props.adjustTimeStep)
    {
        PetscCall(derived.updateStepContext(state, step, time));
        WPD_TRACE(step, "prepareStep:updateStepContext");
    }

    PetscCall(updateTotalState());
    WPD_TRACE(step, "prepareStep:updateTotalState");
    //- Primitives and rate sums: computeDeltaT already built them for this
    //- exact state, so reuse them; otherwise (fixed step) build them here.
    if (!derived.valid()) PetscCall(derived.computeKineticContext(state));
    PetscCall(derived.updateNu(state));//- collision frequency per cell
    WPD_TRACE(step, "prepareStep:updateNu");

    //- Eq.(50),(60): local horizon T_c, eta_c, A0/A1 from the start state.
    PetscCall(derived.computeHorizon(state));
    WPD_TRACE(step, "prepareStep:computeHorizon");
    PetscCall(regimes.update(mesh, state, derived, props));
    WPD_TRACE(step, "prepareStep:regimes.update");
    //- Per-cell parcel mass and live-count target need eta, so they follow.
    PetscCall(derived.computeParcelResolution(state));
    WPD_TRACE(step, "prepareStep:computeParcelResolution");

    //- Eq.(64): the van Leer face increments and the tangential slopes that
    //- feed the NS part of the wave flux.
    PetscCall(recon.update(state.total));
    WPD_TRACE(step, "prepareStep:recon.update");

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(dt));
    WPD_TRACE(step, "prepareStep:updateSourceFactor");

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    PetscCall(computeRelaxationTarget());
    WPD_TRACE(step, "prepareStep:computeRelaxationTarget");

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
    //- Cells emptied to rho = 0 up to roundoff (see the snap below).  Their
    //- discarded mass/energy is accumulated so the cleanup is auditable.
    PetscInt nEmptied = 0;
    PetscInt nSwitch = 0;
    Real emptiedMass = 0, emptiedEnergy = 0;
    Real defectM = 0, defectP = 0, defectE = 0;
    WPD_TRACE(step, "applyIncrement:enter");

    //- P^{n+1}: the parcel estimate after this step's transport, survival
    //- and source.  It is the state of every particleOnly cell, so it must be
    //- refreshed here and not only in finishStep.
    PetscCall(updateParticleMoments());
    WPD_TRACE(step, "applyIncrement:moments");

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

        if (regimes[c] == CellRegime::particleOnly)
        {
            //- The cell is carried by its parcels alone: Eq.(51) is replaced
            //- by U^{n+1} := P^{n+1}.  The discarded balance is ledgered as a
            //- representation defect; it never flows back into the solver.
            const Cons& wp = state.particle[c];
            const Real V = mesh.cellVolume[c];
            defectM += (w.rho  - wp.rho )*V;
            defectP += mag(w.rhoU - wp.rhoU)*V;
            defectE += (w.rhoE - wp.rhoE)*V;
            w = wp;
            ++nSwitch;
            continue;
        }

        if (w.rho < 0)
        {
            const Real rhoScale = std::fabs(w.rho) + std::fabs(inc.rho);
            if (w.rho >= -1.0e-11*rhoScale)
            {
                emptiedMass += std::max(w.rho, Real(0))*mesh.cellVolume[c];
                emptiedEnergy += std::max(w.rhoE, Real(0))*mesh.cellVolume[c];
                w = Cons();
                ++nEmptied;
                continue;
            }
            PetscCheck
            (
                false, mesh.comm, PETSC_ERR_FP,
                "applyIncrement: step %d cell %d centre (%.4e,%.4e,%.4e): "
                "negative density rho=%.6e after the Eq.(51) update in a "
                "waveActive cell",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(mesh.cellCenter[c].x),
                static_cast<double>(mesh.cellCenter[c].y),
                static_cast<double>(mesh.cellCenter[c].z),
                static_cast<double>(w.rho)
            );
        }

        PetscCheck
        (
            !(w.rho > 0) || temperatureResolvable(w),
            mesh.comm, PETSC_ERR_FP,
            "applyIncrement: step %d cell %d is waveActive but rho=%.6e "
            "rhoE=%.6e leaves no resolvable temperature after the Eq.(51) "
            "update",
            static_cast<int>(step), static_cast<int>(c),
            static_cast<double>(w.rho), static_cast<double>(w.rhoE)
        );
    }

    Real lo[4] = {maxDrho, maxDrhoU, maxDrhoE, GREAT_};
    WPD_TRACE(step, "applyIncrement:cells");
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
    PetscInt red[2] = {nSwitch, nEmptied};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, red, 2, MPIU_INT, MPI_SUM, mesh.comm
    ));
    Real emptied[2] = {emptiedMass, emptiedEnergy};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, emptied, 2, MPIU_REAL, MPI_SUM, mesh.comm
    ));
    Real defect[3] = {defectM, defectP, defectE};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, defect, 3, MPIU_REAL, MPI_SUM, mesh.comm
    ));
    WPD_TRACE(step, "applyIncrement:reduce");

    lastDrho   = lo[0];
    lastDrhoU  = lo[1];
    lastDrhoE  = lo[2];
    lastMinRho = lo[3];

    //- Cumulative ledger of the U := P representation switches.  Reported,
    //- never corrected.
    defectMass   += defect[0];
    defectMomMag += defect[1];
    defectEnergy += defect[2];

    //- tot changed: the cached primitives / face rates of this step are stale.
    derived.invalidate();

    LOG
    (
        2, "[solver] applyIncrement Eq.(51): max|drho|=%.3e "
        "max|drhoU|=%.3e max|drhoE|=%.3e minRho=%.3e "
        "particleOnly=%d emptied=%d lost(m,E)=(%.3e,%.3e)",
        static_cast<double>(lastDrho), static_cast<double>(lastDrhoU),
        static_cast<double>(lastDrhoE),
        static_cast<double>(lastMinRho), static_cast<int>(red[0]),
        static_cast<int>(red[1]),
        static_cast<double>(emptied[0]), static_cast<double>(emptied[1])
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
    WPD_TRACE(step, "writeFields:commit");
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::finishStep()
{
    //- P was refreshed by applyIncrement, which needs it for the U := P
    //- switch; U_W = U - U_P follows from the final U.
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
    WPD_TRACE(step, "report:enter");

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
    WPD_TRACE(step, "report:counts");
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
    WPD_TRACE(step, "writeState:enter");
    PetscCall(writer.writeSnapshot(filename, state.total, wave.wallDiag));
    WPD_TRACE(step, "writeState:snapshot");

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
    PetscCall(updateParticleMoments());
    PetscCall(derived.updateStepContext(state, step, time));
    PetscCall(derived.updateNu(state));
    PetscCall(derived.computeHorizon(state));
    PetscCall(derived.computeParcelResolution(state));
    PetscCall(updateWaveState());
    PetscCall(recon.update(state.total));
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
