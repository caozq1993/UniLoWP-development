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
    LOG
    (
        0, "[solver] conservation: strictConservation=%d%s",
        static_cast<int>(props.strictConservation),
        props.strictConservation
            ? " (any cell-level repair outside Eq.(51) is fatal)"
            : " (repairs are logged, not fatal)"
    );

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

    //- Reference state of the flow.  It is not an input: the density of a case
    //- is fixed by its initial field and its boundary conditions, so the state
    //- is read back from them -- the inflow state when the case has an inlet,
    //- otherwise the densest cell of the initial field.  It never enters the
    //- conservation laws; it only scales the collision-rate floor of
    //- under-resolved cells (nuReference).  Its mean free path is printed once
    //- at start-up as lambda_ref.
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
        //- mesh.patches holds only the patches this rank owns faces of, so a
        //- rank may see no inlet at all.  Every inlet face carries the same
        //- imposed state, so one MAX reduction gives every rank the same
        //- reference.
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
            //- T comes with the density: it is read only on the cells that
            //- carry the maximum, and a second MAX makes the pick
            //- deterministic when several cells tie.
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

    //- Realizability envelope: no state of this gas exceeds the stagnation
    //- temperature T_cap = margin*T_stag nor the stagnation-enthalpy speed
    //- u_cap.  Frozen once at start-up (a restart keeps the same envelope).
    {
        const Real cp = gas.cp();
        Real T0max = 0, U2max = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            const Cons& w = state.total[c];
            const Real u2 = (w.rho > rhoFloorFlux)
                ? magSqr(w.rhoU)/w.rho/w.rho : Real(0);
            U2max = std::max(U2max, u2);
            if (w.rho > rhoFloorFlux)
            {
                const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
                T0max = std::max(T0max,
                    2.0*std::max(eInt, Real(0))
                    /(static_cast<Real>(gas.nDOF)*w.rho*gas.R));
            }
        }
        //- The envelope must be identical on every rank: reduce the raw
        //- maxima, not the derived caps, so a rank that owns only cold gas
        //- cannot freeze a tighter cap than the rank that owns the chamber.
        Real gT0 = T0max, gU2 = U2max;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &gT0, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &gU2, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        const Real Tstag = gT0 + gU2/(2.0*cp);
        tCap = props.tCapMargin*std::max(Tstag, Real(1));
        uCap = std::sqrt(2.0*cp*tCap);
        LOG
        (
            1, "[solver] realizability envelope: Tstag=%.4e -> Tcap=%.4e K, "
            "Ucap=%.4e m/s", static_cast<double>(Tstag),
            static_cast<double>(tCap), static_cast<double>(uCap)
        );
    }

    PetscCall(cloud.moments(state.particle));

    //- Establish vacRho from the initial state before any pass asks isVacuum().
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

    //- Live-count target e^{-eta_i}/eps^2 that the particle channel keeps.
    //- The parcel mass itself is derived per cell as eps^2 rho_i V_i.
    //- Its min/mean/max are reported once by computeParcelResolution.

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::setInitialState()
{
    const Real Rgas = gas.R;
    const Real nDOF = static_cast<Real>(gas.nDOF);

    std::vector<InitRegion> regions;
    PetscCall(readInitFields(mesh.comm, props.initFieldsFile, regions));

    //- No base state: every cell must be claimed by a region.  Regions are
    //- applied in file order, so a later region wins on overlap.  Both owned
    //- and ghost cells are filled so the initial state is consistent on every
    //- rank without an extra exchange.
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
    PetscInt nClipEnergy = 0, nZero = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        Cons& w = state.total[c];

        //- Finite-value checking precedes every comparison: NaN makes both
        //- rho<0 and isVacuum() false and must never be mistaken for vacuum.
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

        if (w.rho > 0)
        {
            if (uCap > 0)//- uCap is the maximum allowed speed of sound
            {
                const Real umag2 = magSqr(w.rhoU)/(w.rho*w.rho);
                if (umag2 > uCap*uCap)
                {
                    //- P0-2 (H3): this clip changes momentum outside Eq.(51).
                    PetscCheck
                    (
                        !props.strictConservation, mesh.comm, PETSC_ERR_FP,
                        "[strictConservation] step %d cell %d centre "
                        "(%.4e,%.4e,%.4e): |u|=%.6e exceeds uCap=%.6e "
                        "(T=%.4e). The envelope clip is outside Eq.(51); "
                        "refine the mesh / reduce dt, or set "
                        "'strictConservation 0' and declare it in the report.",
                        static_cast<int>(step), static_cast<int>(c),
                        static_cast<double>(mesh.cellCenter[c].x),
                        static_cast<double>(mesh.cellCenter[c].y),
                        static_cast<double>(mesh.cellCenter[c].z),
                        static_cast<double>(std::sqrt(umag2)),
                        static_cast<double>(uCap),
                        static_cast<double>(2.0*std::max(
                            w.rhoE - 0.5*magSqr(w.rhoU)/w.rho, Real(0))
                            /(static_cast<Real>(gas.nDOF)*w.rho*gas.R))
                    );
                    const Real f = uCap/std::sqrt(umag2);
                    energySink += 0.5*w.rho*umag2*(1.0 - f*f)
                                *mesh.cellVolume[c];
                    w.rhoU = f*w.rhoU;
                    ++nEnergyCapped;
                }
            }
            if (tCap > 0)
            {
                const Real eKin = 0.5*magSqr(w.rhoU)/w.rho;
                const Real eInt = w.rhoE - eKin;
                const Real T = 2.0*std::max(eInt, Real(0))
                    /(static_cast<Real>(gas.nDOF)*w.rho*gas.R);
                if (T > tCap)
                {
                    //- P0-2 (H3): the temperature clip discards energy.
                    PetscCheck
                    (
                        !props.strictConservation, mesh.comm, PETSC_ERR_FP,
                        "[strictConservation] step %d cell %d centre "
                        "(%.4e,%.4e,%.4e): T=%.6e exceeds Tcap=%.6e. The "
                        "temperature clip is outside Eq.(51); refine the "
                        "mesh / reduce dt, or set 'strictConservation 0' "
                        "and declare it in the report.",
                        static_cast<int>(step), static_cast<int>(c),
                        static_cast<double>(mesh.cellCenter[c].x),
                        static_cast<double>(mesh.cellCenter[c].y),
                        static_cast<double>(mesh.cellCenter[c].z),
                        static_cast<double>(T), static_cast<double>(tCap)
                    );
                    const Real eCap = 0.5*static_cast<Real>(gas.nDOF)
                        *gas.R*tCap;
                    energySink += (eInt - w.rho*eCap)*mesh.cellVolume[c];
                    w.rhoE = eKin + w.rho*eCap;
                    ++nEnergyCapped;
                }
            }

            //- Internal-energy floor runs after the caps: using the pre-cap
            //- |rhoU| here would turn a transient spike into an injection.
            //- The floor must exceed one ULP of rhoE, otherwise it is invisible
            //- at dimensional scales (~1e6 J/m^3) and leaves eInt exactly zero --
            //- a zero-temperature cell that the source sampler rejects on the
            //- next step -- so add a temperature-relative floor.
            const Real eKinF = 0.5*magSqr(w.rhoU)/w.rho;
            const Real eFloorRel = w.rho*0.5*static_cast<Real>(gas.nDOF)*gas.R
                *std::max(1.0e-4*props.Tref, Real(0));
            const Real eFloor = eKinF + std::max(eIntFloor, eFloorRel);
            if (w.rhoE < eFloor)
            {
                //- P0-2 (H3): the floor injects energy and is NOT booked in
                //- energySink, so it silently breaks Eq.(51).
                PetscCheck
                (
                    !props.strictConservation, mesh.comm, PETSC_ERR_FP,
                    "[strictConservation] step %d cell %d centre "
                    "(%.4e,%.4e,%.4e): rhoE=%.6e is below the internal-energy "
                    "floor %.6e (T=%.4e). The floor injects energy outside "
                    "Eq.(51); refine the mesh / reduce dt, or set "
                    "'strictConservation 0' and declare it in the report.",
                    static_cast<int>(step), static_cast<int>(c),
                    static_cast<double>(mesh.cellCenter[c].x),
                    static_cast<double>(mesh.cellCenter[c].y),
                    static_cast<double>(mesh.cellCenter[c].z),
                    static_cast<double>(w.rhoE), static_cast<double>(eFloor),
                    static_cast<double>(2.0*std::max(w.rhoE - eKinF, Real(0))
                        /(static_cast<Real>(gas.nDOF)*w.rho*gas.R))
                );
                w.rhoE = eFloor;
                ++nClipEnergy;
            }
        }
        else
        {
            //- An exactly zero cell keeps its zero state: zeroing is not a
            //- projection of a physical state, it is what the face limiter
            //- already guarantees (rho >= 0).  Nothing is written here; the
            //- refill pass gives the cell a fresh source from a live neighbour.
            ++nZero;
        }
    }

    //- P1-2 (M2): a repair is an event, not a debug detail -- it changes the
    //- state outside Eq.(51), so it is reported whenever it happens and the
    //- run stays silent when nothing fired.
    if (nClipEnergy > 0 || nZero > 0 || nEnergyCapped > 0)
    {
        //- A repair changed tot, so any cached primitive/rate is stale.
        derived.invalidate();
        LOG
        (
            1, "[repair] step=%d updateTotalState: energyClip=%d zeroRho=%d "
            "envelopeClamps=%d sink=%.6e vacRho=%.3e",
            static_cast<int>(step), static_cast<int>(nClipEnergy),
            static_cast<int>(nZero), static_cast<int>(nEnergyCapped),
            static_cast<double>(energySink), static_cast<double>(derived.vacRho)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateSourceFactor(const Real dt)
{
    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i), where T = T(x,t,xi) is the
    //- LOCAL KINETIC HORIZON (a time, Eq.50), NOT the gas temperature:
    //-   D_t T = d_t T + xi . grad T .
    //- Here alpha is evaluated ONCE PER CELL with the cell-mean velocity,
    //-   alpha_i = max(0, 1 - d_t T_i - u_i . grad T_i),
    //- and the xi_k dependence of Eq.(66) is applied per parcel inside
    //- sampleWPD.  d_t T is the previous-step finite difference (zero on the
    //- first step); the advective part is the limited horizon slope (the van
    //- Leer identity of Eq.64) projected on the flow direction, so no cell
    //- Green-Gauss gradient is involved.
    //- Only the LOWER clamp is applied: Eq.(66) has no upper cap, so a
    //- compression (1 - D_t T > 1) is kept.  alpha enters the positive
    //- injection part of Eq.(66)-(67); the remaining signed exchange stays
    //- in W (Sec. 3.2).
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
            //- Eq.(66) at the cell mean velocity:
            //-   alpha_i = max(0, 1 - dHdt - u_i . grad T_i), lower clamp only
            //- (compression gives alpha > 1, as in the paper).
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
    //- Eq.(4): the Shakhov form of the relaxation target G.
    //- Eq.(6): q = <1/2 |c|^2 c f>; with Eq.(34) f = W + P this splits as
    //-         q = q_W + q_P,  q_P = <1/2 |c|^2 c P>.
    //- Eq.(41)+(42): the wave part W = A0 G0 - A1 tau0 Dt G0, whose leading
    //-         heat-flux moment is A1 q_NS (the heat-flux part of Eq.43).
    //- Eq.(61) (monatomic): mu = p tau, kappa = 5 R p tau/(2 Pr); the code
    //-         evaluates kappa = cp mu/Pr, identical when nDOF = 3.
    //- The Shakhov target of Eq.(4) carries the FULL q; here q is replaced by
    //- A1 q_NS + q_P because the particle channel already carries q_P, so
    //- inserting q again would count the heat flux twice.
    //-   A1 -> 1: q -> q_NS (continuum); eta -> 0: q -> q_P (free molecular).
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

            //- A1 of Eq.(60) at eta_cell = horizon*nu, already built for this
            //- cell by computeHorizon (derived.eta[c] = horizon*max(nu,0) = horizon*nu
            //- on this branch), so it is not rebuilt here.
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
    //- OpenFOAM-style time control.  A fixed global deltaT needs no
    //- directional bookkeeping at all; the CFL estimate below is only the
    //- adaptive branch (adjustTimeStep 1), where maxCo is the limiter and is
    //- validated to be positive in Props::load().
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

    //- Paper Eq.(50): Delta t_i,loc = V_i / sum_f |Gamma_f| (|u_i.n_f| + a_i)
    //- and the global step Delta t = CFL min_i Delta t_i,loc.  The sum runs
    //- over the physical faces; a symmetry face normal to a homogeneous
    //- direction is a mesh artefact (Sod strip, 1-D pipe) and is skipped,
    //- which reproduces the paper's 1-D step exactly.
    const PetscInt nc = mesh.nCells;

    PetscCall(derived.updateStepContext(state, step, time));
    //- The CFL must see the REALIZABLE state.  A transient energy floor at
    //- a tiny density can leave a very large rhoE; if the envelope caps were
    //- only applied at the start of evolution(), computeDeltaT would already
    //- have collapsed dt on that uncapped value.  Apply the caps here.
    PetscCall(updateTotalState());
    //- Primitives and the Eq.(50) face-rate sum, built once here and reused
    //- by evolution (updateNu + computeHorizon) on the same state.
    PetscCall(derived.computeKineticContext(state));

    PetscInt nActive = 0;
    Real rateInvMax = 0;
    Real hMinEff = GREAT_;
    PetscInt worstCell = -1;
    Vec3 worstX(0, 0, 0);
    Real worstSpeed = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        if (isVacuum(c)) continue;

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
            worstCell = c;
            worstX    = mesh.cellCenter[c];
            worstSpeed = mag(U) + a;
        }
    }

    Real gRateInv = rateInvMax;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gRateInv, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    Real gh = hMinEff;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gh, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));

    PetscCheck
    (
        gRateInv > 0 && std::isfinite(gRateInv), mesh.comm, PETSC_ERR_FP,
        "computeDeltaT: no active free-transport face (rate=%.6e, "
        "active cells=%d)",
        static_cast<double>(gRateInv), static_cast<int>(nActive)
    );

    dt = props.maxCo/gRateInv;

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
        "computeDeltaT produced dt=%.6e", static_cast<double>(dt)
    );

    lastDt = dt;

    if (PetscGlobalRank == 0)
    {
        LOG
        (
            2, "[cfl] dt=%.6e Co=%.3f rateInv=%.6e hEff=%.6e active=%d",
            static_cast<double>(dt), static_cast<double>(props.maxCo),
            static_cast<double>(gRateInv), static_cast<double>(gh),
            static_cast<int>(nActive)
        );
    }

    if (debugLevel() >= 2 && rateInvMax >= gRateInv*(1.0 - 1.0e-14))
    {
        LOG_ANY
        (
            2, "[cfl] limiting cell %d centre=(%.6e,%.6e,%.6e) "
            "|u|+a=%.6e V=%.6e rateInv=%.6e",
            static_cast<int>(worstCell),
            static_cast<double>(worstX.x), static_cast<double>(worstX.y),
            static_cast<double>(worstX.z),
            static_cast<double>(worstSpeed),
            static_cast<double>(mesh.cellVolume[worstCell]),
            static_cast<double>(rateInvMax)
        );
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
    //- With a steady-average window, a steady flag before steadyAverageEnd
    //- would cut the averaging short (possibly to nothing), so the run keeps
    //- going until the window closes.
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

PetscErrorCode Solver::repopulateVacuumCells()
{
    //- Sweep cadence is a solver constant (every step): the donor limiter
    //- leaves 1e-4 of the mass behind per step in a cell whose parcels all
    //- leave, so a coarser cadence would let such a cell reach denormal
    //- densities between two sweeps.  The scan is O(N_particle).
    constexpr PetscInt every = std::max<PetscInt>(1, vacRefillEvery);
    if (step % every != 0) return PETSC_SUCCESS;

    const PetscInt nc = mesh.nCells;

    //- Cheap gate before any allocation or BFS: a refill requires
    //-   rho_c < vacRefillFrac * sourceRho_c,  sourceRho_c <= rhoMax,
    //- so when no owned cell is below vacRefillFrac*rhoMax there is nothing
    //- to refill and the parcel histogram + two BFS passes are skipped.
    {
        Real rhoMaxLocal = 0;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.owned(c)) rhoMaxLocal = std::max(rhoMaxLocal, state.total[c].rho);
        }
        Real rhoMax = rhoMaxLocal;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPI_MAX, mesh.comm
        ));
        const Real gate = vacRefillFrac*rhoMax;
        bool any = false;
        for (PetscInt c = 0; c < nc && !any; ++c)
        {
            if (mesh.owned(c) && state.total[c].rho < gate) any = true;
        }
        if (!any) return PETSC_SUCCESS;
    }

    const std::size_t np = cloud.alive.size();
    std::vector<PetscInt> head(nc, -1), nxt(np, -1);
    //- Parcel mass actually held by each cell.  A cell can have a healthy
    //- TOTAL density while its particle book is nearly empty (all mass in the
    //- wave book); splitting its last tiny parcel then moves nothing.  The
    //- donor must be chosen by what the parcel ledger can really give.
    std::vector<Real> parcelMass(nc, 0);
    for (std::size_t i = 0; i < np; ++i)
    {
        if (!cloud.alive[i]) continue;
        const PetscInt c = cloud.cell[i];
        if (c < 0 || c >= nc) continue;
        nxt[i] = head[c];
        head[c] = static_cast<PetscInt>(i);
        parcelMass[c] += cloud.mass[i];
    }

    //- A cell is numerically dead when its density cannot carry a pressure
    //- signal.  isVacuum() is a detection threshold only: no state is clipped
    //- to it, it just selects which cells may serve as a refill source.

    auto pressure = [this](const Cons& w) -> Real
    {
        if (!(w.rho > rhoFloorFlux)) return 0;
        const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
        if (!(eInt > 0)) return 0;
        const Real T = 2.0*eInt
            /(static_cast<Real>(gas.nDOF)*w.rho*gas.R);
        return w.rho*gas.R*T;
    };

    //- Nearest live cell for every dead cell: a multi-source BFS on the cell
    //- adjacency graph.  A fixed 1- or 2-layer ring leaves a dead cluster of
    //- radius larger than the ring with no source at all, which is how a cell
    //- could still settle at 1e-35.  The BFS gives every dead cell the density
    //- of its nearest live cell in O(nCells + nFaces), so the target of a
    //- refill is always a physical level and never a fraction of another
    //- dead cell.
    std::vector<Real> sourceRho(nc, Real(0));
    std::vector<PetscInt> queue;
    queue.reserve(static_cast<std::size_t>(nc));
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!isVacuum(c))
        {
            sourceRho[c] = state.total[c].rho;
            queue.push_back(c);
        }
    }
    for (std::size_t q = 0; q < queue.size(); ++q)
    {
        const PetscInt c = queue[q];
        const Real r = sourceRho[c];
        const PetscInt nfc = mesh.faceCount(c);
        for (PetscInt k = 0; k < nfc; ++k)
        {
            const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, k));
            if (nb < 0 || sourceRho[nb] > 0) continue;
            sourceRho[nb] = r;
            queue.push_back(nb);
        }
    }

    //- Second BFS seeded ONLY from owned live cells: a corner cell can be
    //- surrounded by ghosts, so its nearest live cell is often a ghost that
    //- this rank cannot split a parcel from.  ownerCell records the nearest
    //- OWNED live cell, whose parcel can actually be split here.
    std::vector<PetscInt> ownerCell(nc, -1);
    std::vector<PetscInt> ownerQueue;
    ownerQueue.reserve(static_cast<std::size_t>(nc));
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (mesh.owned(c) && !isVacuum(c) && head[c] >= 0)
        {
            ownerCell[c] = c;
            ownerQueue.push_back(c);
        }
    }
    for (std::size_t q = 0; q < ownerQueue.size(); ++q)
    {
        const PetscInt c = ownerQueue[q];
        const PetscInt src = ownerCell[c];
        const PetscInt nfc = mesh.faceCount(c);
        for (PetscInt k = 0; k < nfc; ++k)
        {
            const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, k));
            if (nb < 0 || ownerCell[nb] >= 0) continue;
            ownerCell[nb] = src;
            ownerQueue.push_back(nb);
        }
    }

    PetscInt nRefilled = 0, nSplits = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real Vc = mesh.cellVolume[c];
        if (!(Vc > VSMALL_)) continue;

        //- Target = a small fraction of the pressure-implied density of the
        //- nearest live cell, not a fraction of an already-decayed neighbour.
        const Real target = vacRefillFrac*sourceRho[c];
        if (!(target > 0) || state.total[c].rho >= target) continue;

        //- Donor: the owned face neighbour with the largest parcel mass that
        //- still sits at a physical density.  Pressure alone selects a cell
        //- whose wave book is full but whose parcels have all flown out.
        PetscInt best = -1;
        Real bestM = 0;
        const PetscInt nfc = mesh.faceCount(c);
        for (PetscInt k = 0; k < nfc; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (mesh.faceKind[fk] != FaceKind::internal) continue;
            const PetscInt o  = mesh.faceOwner[fk];
            const PetscInt nb = mesh.faceNeighbor[fk];
            const PetscInt dn = (o == c) ? nb : o;
            if (!mesh.owned(dn) || head[dn] < 0) continue;
            if (isVacuum(dn)) continue;
            //- Pressure is the physical driver; parcel mass is the resource.
            //- Requiring both keeps the split conservative AND able to move
            //- a meaningful amount of mass.
            const Real score = std::min(parcelMass[dn],
                                        pressure(state.total[dn])*mesh.cellVolume[dn]);
            if (score > bestM) { bestM = score; best = dn; }
        }
        if (best < 0)
        {
            //- A domain-corner cell can have ONLY processor faces, so no local
            //- face neighbour is a parcel holder.  ownerCell[] is the nearest
            //- OWNED live cell (possibly one ghost layer away) and can supply
            //- the split: the transfer stays conservative, it just crosses a
            //- ghost layer instead of a face.
            const PetscInt src = ownerCell[c];
            if (src >= 0 && src != c && mesh.owned(src)
                && head[src] >= 0 && !isVacuum(src)
                && parcelMass[src] > VSMALL_)
            {
                best = src;
            }
        }
        if (best < 0) continue;

        const Real Vn = mesh.cellVolume[best];
        Real needMass = (target - state.total[c].rho)*Vc;
        if (!(needMass > VSMALL_)) continue;
        ++nRefilled;

        //- The largest donor parcel supplies the velocity/energy template.
        //- A donor whose parcels have all flown out keeps only a micro-parcel,
        //- so it is still the physical sample to duplicate.
        PetscInt ip = -1;
        Real mOld = 0;
        for (PetscInt j = head[best]; j >= 0;
             j = nxt[static_cast<std::size_t>(j)])
        {
            if (cloud.mass[j] > mOld) { mOld = cloud.mass[j]; ip = j; }
        }
        if (ip < 0) continue;

        //- Move at most a quarter of the donor's total content per sweep, and
        //- never more than the deficit.  Demanding the whole deficit at once
        //- asks a donor sitting just above the live threshold for ~100% of its
        //- mass, which the previous "donor above target" guard rejected, and
        //- the dead cell then stayed dead forever.  A partial transfer always
        //- makes progress, converges to the target over a few sweeps, and can
        //- never drain the donor (which would only move the dead cell one face
        //- over).  The transfer is conservative either way.
        const Real avail = std::max(state.total[best].rho, Real(0))*Vn;
        const Real dm = std::min(needMass, 0.25*avail);
        if (!(dm > VSMALL_)) continue;

        const Vec3 v(cloud.vx[ip], cloud.vy[ip], cloud.vz[ip]);
        const Real eiP = cloud.ei[ip];
        const Real eP  = 0.5*magSqr(v) + eiP;

        //- The donor's PARTICLE ledger supplies up to half of its largest
        //- parcel; the remainder is converted from its equilibrium remainder
        //- and U_W = U - U_P absorbs it at finishStep.  Halving a micro-parcel
        //- every step could never move the target (the parcel mass decays
        //- geometrically), which is why the old fixed rule stalled; taking a
        //- partial amount that shrinks with the parcel keeps both books exact.
        const Real takeP = std::min(dm, 0.5*mOld);
        cloud.mass[ip] = mOld - takeP;
        parcelMass[best] -= takeP;

        const Vec3 pos = mesh.cellCenter[c];
        PetscCall(cloud.addParticle
        (
            c, pos, v, eiP, dm, cloud.RNGKey[ip]
        ));

        state.total[best].rho  -= dm/Vn;
        state.total[best].rhoU -= dm*activeVector(v, mesh.dim)/Vn;
        state.total[best].rhoE -= dm*eP/Vn;
        state.total[c].rho     += dm/Vc;
        state.total[c].rhoU    += dm*activeVector(v, mesh.dim)/Vc;
        state.total[c].rhoE    += dm*eP/Vc;
        ++nSplits;
    }

    if (nRefilled > 0)
    {
        //- P0-2 (H3): the refill is conservative (mass is taken from a
        //- donor cell), but it moves that mass WITHOUT a face flux, so the
        //- update is no longer Eq.(51).  A cell that emptied out is an
        //- under-resolution signal.
        PetscCheck
        (
            !props.strictConservation, mesh.comm, PETSC_ERR_FP,
            "[strictConservation] step %d: %d vacuum cell(s) were refilled "
            "from a donor (frac=%.3e, vacRho=%.3e); that mass transfer has "
            "no face flux and is outside Eq.(51). Refine the mesh / reduce "
            "dt, or set 'strictConservation 0' and declare it in the report.",
            static_cast<int>(step), static_cast<int>(nRefilled),
            static_cast<double>(vacRefillFrac), static_cast<double>(derived.vacRho)
        );
        LOG
        (
            1, "[repair] step=%d vacuum refill: dead cells=%d splits=%d "
            "frac=%.3e vacRho=%.3e",
            static_cast<int>(step), static_cast<int>(nRefilled),
            static_cast<int>(nSplits),
            static_cast<double>(vacRefillFrac),
            static_cast<double>(derived.vacRho)
        );
    }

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

    //- Stage 1: everything that is a function of the start-of-step state U^n
    //- (primitives, nu, horizon/eta/A0/A1, parcel resolution, reconstruction,
    //- alpha and the relaxation target G).
    PetscCall(prepareStep(dt));

    //- Stage 2: Eq.(67),(73)-(75): one full particle pass -- first-step
    //- source, inlet metering, transport, rank exchange, survival,
    //- compaction, the new source and the live-count control.  Its only
    //- output is the parcel pool and the per-face crossing ledger the wave
    //- pass adds to F_P.
    PetscCall(particles.advance(dt, step, recon.procRank));

    //- Stage 3: Eq.(57)-(59) wave flux; Eq.(51) conservative update with
    //- F_W + F_P.
    PetscCall(wave.computeFlux(dt, step, time));
    PetscCall(applyIncrement());

    //- Stage 4: give a cell the limiter emptied a conservative source, then
    //- record the end-of-step minimum density.
    PetscCall(repopulateVacuumCells());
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

    //- vacRho must describe THIS state every step.  With an adaptive step
    //- computeDeltaT has just rebuilt it from the same state; with a fixed
    //- step nothing else does, so it is rebuilt here (it used to stay frozen
    //- at the value of the initial field).
    if (!props.adjustTimeStep)
    {
        PetscCall(derived.updateStepContext(state, step, time));
    }

    PetscCall(updateTotalState());
    //- Primitives and rate sums: computeDeltaT already built them for this
    //- exact state, so reuse them; otherwise (fixed step) build them here.
    if (!derived.valid()) PetscCall(derived.computeKineticContext(state));
    PetscCall(derived.updateNu(state));//- collision frequency per cell

    //- Eq.(50),(60): local horizon T_c, eta_c, A0/A1 from the start state.
    PetscCall(derived.computeHorizon(state));
    //- Per-cell parcel mass and live-count target need eta, so they follow.
    PetscCall(derived.computeParcelResolution(state));

    //- Eq.(64): the van Leer face increments and the tangential slopes that
    //- feed the NS part of the wave flux.
    PetscCall(recon.update(state.total));

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(dt));

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    PetscCall(computeRelaxationTarget());

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::recordStepMinimum()
{
    //- The progress row quotes the END-OF-STEP minimum.  applyIncrement
    //- reports its transient (post-flux, pre-refill) minimum, which is the
    //- 1e-4-of-a-parcel residual the limiter leaves in an emptied cell and
    //- says nothing about the state that is actually carried forward.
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
    //- Steady-window average: every step inside [start, end] is one dt-weighted
    //- sample of the cell state.  Consecutive steps are correlated (the cell
    //- turnover time is h/c), so the effective count is the window divided by
    //- that time -- still 1e2-1e3 for the cavity, i.e. far more than the few
    //- snapshots a postprocessing average could use.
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

namespace
{

//- A face flux may chain through several faces before it starves a cell;
//- four sweeps of the donor cap is the measured convergence point.
constexpr PetscInt kMaxLimiterSweeps = 4;

}

PetscErrorCode Solver::applyIncrement()
{
    //- Eq.(51): U^{n+1} = U^n + dw.  dw already contains the conservative
    //- face limiter, so no cell may be clipped or projected here.  The
    //- previous 0.9*rhoOld/(-d) clip scaled only the offending cell and
    //- therefore destroyed mass; it is removed completely.
    Real maxDrho = 0, maxDrhoU = 0, maxDrhoE = 0, minRho = GREAT_;
    PetscInt nNeg = 0, nRepair = 0, nRealizable = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        state.total[c].rho  += state.increment[c].rho;
        state.total[c].rhoU += state.increment[c].rhoU;
        state.total[c].rhoE += state.increment[c].rhoE;

        maxDrho  = std::max(maxDrho,  std::fabs(state.increment[c].rho));
        //- Momentum is a vector, so the increment is measured by its
        //- magnitude: a cell whose rhoU reverses sign has a large |d rhoU|
        //- even though either component could cancel.
        maxDrhoU = std::max(maxDrhoU, mag(state.increment[c].rhoU));
        maxDrhoE = std::max(maxDrhoE, std::fabs(state.increment[c].rhoE));
        if (state.total[c].rho < 0) ++nNeg;

        if (state.total[c].rho > 0)
        {
            //- Keep the updated cell inside the realizable ball without
            //- creating a zero-temperature state: raising rhoE to eKin (the
            //- previous repair) makes eInt exactly zero, which the source
            //- sampler rejects on the next step.  Absorb the kinetic excess by
            //- rescaling |rhoU| instead: mass and energy stay exact, momentum
            //- is reduced by a negligible factor, and the internal energy keeps
            //- a positive, scale-aware floor.
            const Real eKin = 0.5*magSqr(state.total[c].rhoU)/state.total[c].rho;
            const Real eIntGuard = state.total[c].rho
                *0.5*static_cast<Real>(gas.nDOF)*gas.R
                *std::max(1.0e-4*props.Tref, Real(0));
            if (!(state.total[c].rhoE > eKin + eIntGuard))
            {
                const Real um2 = magSqr(state.total[c].rhoU);
                const Real eKinMax = state.total[c].rhoE - eIntGuard;
                Real s = 0;
                if (eKinMax > 0 && um2 > VSMALL_)
                {
                    s = std::sqrt(2.0*state.total[c].rho*eKinMax/um2);
                }
                //- P0-2 (H3): rescaling |rhoU| changes momentum outside Eq.(51).
                PetscCheck
                (
                    !props.strictConservation, mesh.comm, PETSC_ERR_FP,
                    "[strictConservation] step %d cell %d centre "
                    "(%.4e,%.4e,%.4e): the updated state is outside the "
                    "realizable ball (rhoE=%.6e, eKin=%.6e, eIntGuard=%.6e), "
                    "so rhoU would be rescaled by s=%.6e. That repair is "
                    "outside Eq.(51); refine the mesh / reduce dt, or set "
                    "'strictConservation 0' and declare it in the report.",
                    static_cast<int>(step), static_cast<int>(c),
                    static_cast<double>(mesh.cellCenter[c].x),
                    static_cast<double>(mesh.cellCenter[c].y),
                    static_cast<double>(mesh.cellCenter[c].z),
                    static_cast<double>(state.total[c].rhoE),
                    static_cast<double>(eKin),
                    static_cast<double>(eIntGuard), static_cast<double>(s)
                );
                state.total[c].rhoU = s*state.total[c].rhoU;
                ++nRealizable;
            }
        }
    }

    //- Last-resort CONSERVATIVE repair.  It is only reachable if a
    //- processor/boundary face was not limited (the internal donor limiter
    //- is provably non-negative).  The negative mass, momentum and energy are
    //- collected and redistributed over the owned state, so all three ledgers
    //- are exactly preserved instead of being truncated.
    Real deficitM = 0, deficitE = 0, ownedMass = 0;
    Vec3 deficitP(0, 0, 0);
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real V = mesh.cellVolume[c];
        if (state.total[c].rho < 0)
        {
            //- Every ledger of the offending cell is carried over: zeroing
            //- rhoU/rhoE without accounting for them would lose momentum and
            //- energy while claiming the mass repair was conservative.
            deficitM += -state.total[c].rho*V;
            deficitP += -state.total[c].rhoU*V;
            deficitE += -state.total[c].rhoE*V;
            //- P0-2 (H3): negative density survived the face limiter, so the
            //- CONSERVATIVE deficit redistribution below is an update that
            //- Eq.(51) never produced.
            PetscCheck
            (
                !props.strictConservation, mesh.comm, PETSC_ERR_FP,
                "[strictConservation] step %d cell %d centre "
                "(%.4e,%.4e,%.4e): negative density rho=%.6e after the face "
                "update; the deficit would be redistributed over all owned "
                "cells. That repair is outside Eq.(51); refine the mesh / "
                "reduce dt, or set 'strictConservation 0' and declare it.",
                static_cast<int>(step), static_cast<int>(c),
                static_cast<double>(mesh.cellCenter[c].x),
                static_cast<double>(mesh.cellCenter[c].y),
                static_cast<double>(mesh.cellCenter[c].z),
                static_cast<double>(state.total[c].rho)
            );
            state.total[c] = Cons();
            ++nRepair;
        }
        ownedMass += std::max(state.total[c].rho, Real(0))*V;
    }
    Real red1[6] = {deficitM, deficitP.x, deficitP.y, deficitP.z,
                    deficitE, ownedMass};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, red1, 6, MPIU_REAL, MPI_SUM, mesh.comm
    ));
    deficitM = red1[0];
    deficitP = Vec3(red1[1], red1[2], red1[3]);
    deficitE = red1[4];
    ownedMass = red1[5];
    if (deficitM > 0 && ownedMass > 0)
    {
        //- The negative cell's deficit is already represented in the
        //- neighbour's gain.  Setting the cell to zero and adding the deficit
        //- back would create mass; subtract the same deficit from the owned
        //- state instead, apportioned by each cell's share of the mass ledger.
        //- This is a conservative redistribution, not a floor.
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real V = mesh.cellVolume[c];
            const Real share = std::max(state.total[c].rho, Real(0))*V/ownedMass;
            const Real f = share/V;
            state.total[c].rho  -= deficitM*f;
            state.total[c].rhoU -= deficitP*f;
            state.total[c].rhoE -= deficitE*f;
            if (state.total[c].rho < 0) state.total[c].rho = Real(0);
            if (!(state.total[c].rho > 0))
            {
                state.total[c] = Cons();
                continue;
            }
            //- The momentum share is subtracted unconditionally, so the
            //- residual state can leave the realizable ball.  Reducing |rhoU|
            //- (rather than raising rhoE) keeps mass and energy exact.
            const Real eKin = 0.5*magSqr(state.total[c].rhoU)/state.total[c].rho;
            if (state.total[c].rhoE < eKin)
            {
                const Real um2 = magSqr(state.total[c].rhoU);
                const Real s = (um2 > VSMALL_)
                    ? std::sqrt(std::max(2.0*state.total[c].rho*state.total[c].rhoE, Real(0))
                                /um2) : Real(1);
                state.total[c].rhoU = s*state.total[c].rhoU;
            }
        }
    }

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
    PetscInt red[3] = {nNeg, nRepair, nRealizable};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, red, 3, MPIU_INT, MPI_SUM, mesh.comm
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
        "max|drhoU|=%.3e max|drhoE|=%.3e minRho=%.3e neg=%d repaired=%d "
        "realizable=%d deficit(m,p,E)=(%.3e,%.3e,%.3e)",
        static_cast<double>(lastDrho), static_cast<double>(lastDrhoU),
        static_cast<double>(lastDrhoE),
        static_cast<double>(lastMinRho), static_cast<int>(red[0]),
        static_cast<int>(red[1]), static_cast<int>(red[2]),
        static_cast<double>(deficitM),
        static_cast<double>(mag(deficitP)), static_cast<double>(deficitE)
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
    //- Publish the owned total state, the only book whose ghost values are
    //- read next step (wave and particle books are never read off-cell, so
    //- they are not copied anywhere).
    PetscCall(fields.commit(state.total));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::finishStep()
{
    //- End-of-step book keeping, Fig. 3: the particle moments come from the
    //- cloud the transport/relaxation just updated, and the wave book is the
    //- residual U_W = U - U_P, Eq.(80).
    //-
    //- No numerical invariant is imposed on the split here: the particle
    //- book is whatever transport/sampling produced, and the wave is the
    //- exact complement.  The paper defines U_W as the residual, so W is
    //- allowed to be negative; re-weighting the cloud to force
    //- m_P <= e^{-eta} rho V would rewrite particle mass as wave mass and
    //- systematically weaken the next step's particle flux F_P.  The split
    //- conserves total mass/energy by construction (tot is untouched here).
    PetscCall(updateParticleMoments());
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
        //- T and |u| are quotients of the conserved state, so a numerical-
        //- vacuum cell (isVacuum) reports T ~ 1e6-1e8 K and |u| ~ 1e5 m/s
        //- that carry no physics.  Those cells are excluded from the extrema
        //- exactly as the CFL gate excludes them.
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Cons& w = state.total[c];
            rhoMin = std::min(rhoMin, w.rho);
            rhoMax = std::max(rhoMax, w.rho);
            if (!isVacuum(c))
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

    //- Progress table: ONE aligned row per reportInterval steps.  Per-step
    //- detail (totals, wave flux, increments, sampling, migration) is at L2;
    //- this row carries the three numbers that say whether a step was benign
    //- (max|drho|, max|drhoE|, min rho) plus wall hits and absorptions.
    //- std::printf instead of LOG so the log prefix cannot break the
    //- column alignment; rank 0 only (gated above), so rows never interleave.
    const double wallSec = MPI_Wtime() - wallStart;

    char etaStr[32];
    if (props.endTime > 0 && time > 0 && std::isfinite(wallSec))
    {
        //- Linear extrapolation of the remaining physical time at the mean
        //- rate achieved so far.  A completed run extrapolates to 0:00:00,
        //- the step-0 report has no history and prints --:--:--.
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
    PetscCall(writer.writeSnapshot(filename, state.total, wave.wallDiag));

    //- The steady-window mean is written once the window has closed: a partial
    //- average is a diagnostic, not a result, and repeating it at every
    //- snapshot only fills output/ with partial means.  Only the cell CSV is
    //- written (no wall/VTK companions).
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
