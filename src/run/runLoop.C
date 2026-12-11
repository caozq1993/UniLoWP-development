#include "run/runLoop.H"

#include "config/initFields.H"
#include "core/logging.H"
#include "state/conservedBook.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace wpd
{

RunLoop::RunLoop(Mesh& meshIn, const Props& propsIn)
:
    mesh(meshIn),
    props(propsIn),
    gas(makeGasModel(propsIn)),
    bcs(),
    boundary(),
    ghost(),
    st(),
    pws(),
    ws(),
    env(),
    recon(meshIn, meshIn.dim, gas),
    kinetics(meshIn, propsIn, gas),
    timeCtl(),
    particles(meshIn, propsIn, gas, bcs, boundary, st.particles, pws),
    wave(meshIn, propsIn, gas, bcs, recon, st, ws, pws, boundary),
    committer(meshIn, gas),
    stepper(meshIn, propsIn, gas, bcs, boundary, recon, ghost,
            particles, wave, committer, ws),
    writer(meshIn, gas, propsIn.outputDouble, propsIn.outputCompression),
    restart(meshIn, st),
    output(propsIn),
    ncomp(meshIn.dim + 2),
    wallStart(MPI_Wtime())
{}

PetscErrorCode RunLoop::initialize()
{
    PetscCall(kinetics.initialize());
    PetscCall(bcs.initialize(mesh.patches));

    recon.limiter = props.limiter;
    LOG
    (
        0, "[solver] reconstruction=vanleer (limiter=%s)",
        limiterName(recon.limiter)
    );

    pws.allocate(mesh.nCells, mesh.nFaces);
    PetscCall(ghost.create(mesh, ncomp));

    st.resize(mesh.nCells);
    ws.resize(mesh.nCells);
    boundary.resize(static_cast<PetscInt>(mesh.patches.size()));
    PetscCall(makeEnvelope(mesh, props, gas, env));
    PetscCall(kinetics.setEnvelope(env));
    LOG
    (
        1, "[regime] envelope enthalpyTotalMax=%.6e J/kg uMax=%.6e m/s",
        static_cast<double>(env.enthalpyTotalMax),
        static_cast<double>(env.uMax)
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
                rhoMax = std::max(rhoMax, st.total[c].rho);
            }
            PetscCallMPI(MPI_Allreduce
            (
                MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
            ));
            Real Tmax = 0;
            for (PetscInt c = 0; c < mesh.nCells; ++c)
            {
                const Cons& w = st.total[c];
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
        PetscCall(kinetics.setReference(rhoRef));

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

    PetscCall(particles.particleMoments(ws.particleMoments));

    //- Prime the kinetic context and the frozen step arrays on the initial
    //- state before the first wave/particle exchange; no threshold is derived
    //- here.  (Was the updateNu/computeHorizon/parcelResolution/recon.update
    //- priming sequence of Solver::initialize.)
    PetscCall(kinetics.build(ws.kinetic, st.total, st.step, st.time));
    PetscCall(kinetics.prepare(ws, ws.kinetic, st, st.particles, recon, 0.0));
    committer.updateWaveBooks(st, ws.particleMoments);
    PetscCall(ghost.commit(st.total));
    PetscCall(ghost.refresh(st.total));

    LOG
    (
        0, "[solver] initial state: rho in [%.6e, %.6e]",
        static_cast<double>((*std::min_element(
            st.total.begin(), st.total.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho),
        static_cast<double>((*std::max_element(
            st.total.begin(), st.total.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho)
    );

    return PETSC_SUCCESS;
}

//- Ported from Solver::setInitialState.
PetscErrorCode RunLoop::setInitialState()
{
    //- Hot start from an h5 snapshot: the region file path is skipped.
    if (!props.initFieldsH5.empty())
    {
        PetscCall(setInitialStateH5());
        PetscCall(ghost.commit(st.total));
        return PETSC_SUCCESS;
    }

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
                const Real d = regionBlendDistance(region, xc, mesh.dim);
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
            else if (!regionContains(region, xc, mesh.dim))
            {
                continue;
            }

            const Vec3 U = region.hasU ? region.U : Vec3(0, 0, 0);

            Cons wNew;
            wNew.rho  = region.rho;
            wNew.rhoU = region.rho*U;
            wNew.rhoE = 0.5*region.rho*(magSqr(U) + nDOF*Rgas*region.T);

            Cons& wc = st.total[c];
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
            st.waveMoments[c] = wc;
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

    PetscCall(ghost.commit(st.total));

    return PETSC_SUCCESS;
}

//- Ported from Solver::setInitialStateH5.
PetscErrorCode RunLoop::setInitialStateH5()
{
    std::vector<H5SnapshotCell> snap;
    PetscCall(readInitFieldsH5(mesh.comm, props.initFieldsH5, snap));

    //- Cells are matched by centroid: HdfWriter stores float64 centroids
    //- (bit-identical to mesh.cellCenter for the same mesh), so the match is
    //- exact and independent of the MPI partitioning of either run.
    const Real matchTol2 = 1.0e-12;               // (1e-6 m)^2
    const Real nDOF = static_cast<Real>(gas.nDOF);

    PetscInt nOwned = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Vec3& xc = mesh.cellCenter[c];
        PetscInt best = -1;
        Real bestD2 = std::numeric_limits<Real>::max();
        for (std::size_t k = 0; k < snap.size(); ++k)
        {
            const Real d2 = magSqr(xc - snap[k].center);
            if (d2 < bestD2)
            {
                bestD2 = d2;
                best = static_cast<PetscInt>(k);
            }
        }
        PetscCheck
        (
            best >= 0 && bestD2 < matchTol2, mesh.comm,
            PETSC_ERR_ARG_WRONG,
            "h5 hot start: local cell %d centroid (%g, %g, %g) has no "
            "snapshot match within 1e-6 m (closest %g m); the snapshot must "
            "come from the same mesh",
            static_cast<int>(c), static_cast<double>(xc.x),
            static_cast<double>(xc.y), static_cast<double>(xc.z),
            static_cast<double>(std::sqrt(bestD2))
        );

        const H5SnapshotCell& s = snap[static_cast<std::size_t>(best)];
        Cons& wc = st.total[c];
        wc.rho  = s.rho;
        wc.rhoU = s.rho*s.U;
        wc.rhoE = 0.5*s.rho*(magSqr(s.U) + nDOF*gas.R*s.T);
        st.waveMoments[c] = wc;
        if (mesh.owned(c)) ++nOwned;
    }

    PetscInt nOwnedGlobal = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &nOwned, &nOwnedGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    LOG
    (
        0, "[solver] h5 hot start from '%s': %d cells matched (%d in the "
        "snapshot); the particle cloud is reseeded from the rebuilt field",
        props.initFieldsH5.c_str(), static_cast<int>(nOwnedGlobal),
        static_cast<int>(snap.size())
    );
    PetscCheck
    (
        nOwnedGlobal == static_cast<PetscInt>(snap.size()), mesh.comm,
        PETSC_ERR_ARG_WRONG,
        "h5 hot start: %d snapshot cells were not referenced by an owned "
        "cell; the snapshot must come from the same mesh",
        static_cast<int>(snap.size()) - static_cast<int>(nOwnedGlobal)
    );

    PetscCall(ghost.commit(st.total));

    return PETSC_SUCCESS;
}

//- Ported from Solver::checkSteady.
PetscErrorCode RunLoop::checkSteady()
{
    if (!props.steadyCheck) return PETSC_SUCCESS;

    if (totRef.empty())
    {
        totRef = st.total;
        steadyRefStep = st.step;
        return PETSC_SUCCESS;
    }
    if (st.step - steadyRefStep < props.steadyWindow)
    {
        return PETSC_SUCCESS;
    }

    Real num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& a = st.total[c];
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
        static_cast<int>(st.step), static_cast<double>(st.time),
        static_cast<double>(rel)
    );
    const bool windowOpen =
        (props.steadyAverage
         && st.time < props.steadyAverageEnd*(1.0 - 1.0e-12));
    if (!windowOpen && st.step >= props.steadyMinSteps
        && rel < props.steadyTol)
    {
        steadyFlag = PETSC_TRUE;
        LOG
        (
            0, "[solver] steady state reached at step=%d t=%.6e rel=%.3e",
            static_cast<int>(st.step), static_cast<double>(st.time),
            static_cast<double>(rel)
        );
    }

    totRef = st.total;
    steadyRefStep = st.step;
    return PETSC_SUCCESS;
}

//- Ported from Solver::accumulateSteadyWindow.
PetscErrorCode RunLoop::accumulateSteadyWindow(const Real dt)
{
    if (props.steadyAverage
        && st.time > props.steadyAverageStart - 1.0e-14
        && st.time <= props.steadyAverageEnd + 1.0e-14)
    {
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            meanAccum[c].rho    += dt*st.total[c].rho;
            meanAccum[c].rhoU.x += dt*st.total[c].rhoU.x;
            meanAccum[c].rhoU.y += dt*st.total[c].rhoU.y;
            meanAccum[c].rhoU.z += dt*st.total[c].rhoU.z;
            meanAccum[c].rhoE   += dt*st.total[c].rhoE;
        }
        meanW += dt;
        ++meanSteps;
    }

    return PETSC_SUCCESS;
}

//- One time step: sync, build, select, prepare, advance, steady checks.
PetscErrorCode RunLoop::stepOnce()
{
    //- Publish W -> total (owned identical, ghosts refreshed).  Was the
    //- Fields::refresh at the top of Solver::prepareStep.
    PetscCall(ghost.refresh(st.total));

    //- Stage 1 (unified): the start-of-step kinetic context of THIS state.
    //- Replaces the computeDeltaT/prepareStep valid() cache handshake.
    PetscCall(kinetics.build(ws.kinetic, st.total, st.step, st.time));

    //- Time-step selection from the fresh context.
    Real dt = 0;
    PetscCall
    (
        timeCtl.select(ws.kinetic, st, mesh, props, gas, env, dt)
    );
    const Real remaining = props.endTime - st.time;
    if (dt > remaining) dt = remaining;
    PetscCheck
    (
        dt > 1.0e-14 && std::isfinite(dt), mesh.comm, PETSC_ERR_FP,
        "invalid time step %.6e at t=%.6e",
        static_cast<double>(dt), static_cast<double>(st.time)
    );
    lastDt = dt;

    //- Frozen per-step arrays + frame view.
    PetscCall(kinetics.prepare(ws, ws.kinetic, st, st.particles, recon, dt));
    const StepFrame fr = ws.frame(st.step, st.time, dt, st.total);

    //- Stages 2-4 in StepOperator::advance.
    StepResult res;
    PetscCall(stepper.advance(st, fr, res));
    diag.accumulate(res);

    PetscCall(checkSteady());

    st.time += dt;
    ++st.step;

    PetscCall(accumulateSteadyWindow(dt));

    return PETSC_SUCCESS;
}

//- Ported from the main.C time loop.
PetscErrorCode RunLoop::run()
{
    Totals book0;
    PetscCall(bookTotals(mesh, st.total, book0));
    mass0   = book0.mass;
    energy0 = book0.energy;

    PetscCall(report("initial"));

    //- Initial-moment snapshot (t = 0) so the transient record has a frame
    //- before the first step; only in the step-based output mode.
    if (props.writeEverySteps > 0)
    {
        PetscCall(writeState(output.stamped(props.outputFile, 0)));
    }

    PetscInt stepGuard = 0;
    const PetscInt stepGuardLimit = 20000000;

    while (st.time < props.endTime - 1.0e-14)
    {
        ++stepGuard;
        if (stepGuard > stepGuardLimit)
        {
            char msg[256];
            std::snprintf
            (
                msg, sizeof(msg),
                "time-step loop exceeded the internal safety guard of %d steps "
                "at t=%.6e (endTime=%.6e); check deltaT/adjustTimeStep",
                static_cast<int>(stepGuardLimit),
                static_cast<double>(st.time),
                static_cast<double>(props.endTime)
            );
            PetscCall(wpd::fatal
            (
                mesh.comm, __LINE__, __FILE__, PETSC_ERR_CONV_FAILED, msg
            ));
        }

        PetscCall(stepOnce());

        if (st.step % props.reportInterval == 0)
        {
            PetscCall(report("step"));
        }

        if (output.due(st.step, st.time))
        {
            PetscCall
            (
                writeState(output.stamped(props.outputFile, st.step))
            );
            //- Keep the restart in step with the snapshots: a crash between
            //- two snapshots then loses at most one write interval.
            if (props.restartWrite && !props.restartFile.empty())
            {
                PetscCall(writeRestart(props.restartFile));
            }
        }

        if (steadyReached()) break;
    }

    if (output.finalSnapshotDue())
    {
        PetscCall(writeState(props.outputFile));
    }

    if (props.restartWrite && !props.restartFile.empty())
    {
        PetscCall(writeRestart(props.restartFile));
    }

    PetscCall(report("final"));

    return PETSC_SUCCESS;
}

//- Ported from Solver::report.
PetscErrorCode RunLoop::report(const char* tag)
{
    Totals book, waveT, part;
    Real rhoMin = 0, rhoMax = 0, Tmax = 0, umax = 0;

    //- The ledgers, the extrema and the bc budget only feed debug-level-2
    //- lines, so their reductions are skipped when those cannot print.
    if (debugLevel() >= 2)
    {
        PetscCall(bookTotals(mesh, st.total, book));
        PetscCall(bookTotals(mesh, st.waveMoments, waveT));
        PetscCall(bookTotals(mesh, ws.particleMoments, part));

        rhoMin = GREAT_;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Cons& w = st.total[c];
            rhoMin = std::min(rhoMin, w.rho);
            rhoMax = std::max(rhoMax, w.rho);
            if (isResolvable(w))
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

    PetscInt nPar  = st.particles.count();
    PetscInt nColl = diag.lastParticle.absorbed;
    PetscInt nEsc  = diag.lastParticle.symHits;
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
        PetscCall(boundary.ledger.report(mesh.comm));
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
        static_cast<int>(st.step), static_cast<double>(st.time),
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
    if (props.endTime > 0 && st.time > 0 && std::isfinite(wallSec))
    {
        double rem = static_cast<double>(props.endTime - st.time)
                   / static_cast<double>(st.time)*wallSec;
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
        static_cast<int>(st.step),
        static_cast<double>(st.time),
        static_cast<double>(lastDt),
        wallSec,
        static_cast<double>(nPar),
        etaStr,
        static_cast<double>(diag.lastDrho),
        static_cast<double>(diag.lastDrhoU),
        static_cast<double>(diag.lastDrhoE),
        static_cast<double>(diag.lastMinRho),
        static_cast<int>(nEsc),
        static_cast<int>(nColl)
    );
    std::fflush(stdout);
    ++nReportRows;

    return PETSC_SUCCESS;
}

//- Ported from Solver::writeState.
PetscErrorCode RunLoop::writeState(const std::string& filename)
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
            filename, st.total, wave.wallDiag, st.time,
            &st.waveMoments, &ws.particleMoments, &cellRank
        )
    );

    if (props.steadyAverage && meanW > 0
        && st.time >= props.steadyAverageEnd*(1.0 - 1.0e-12))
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

PetscErrorCode RunLoop::writeRestart(const std::string& filename)
{
    return restart.write(filename, st.step, st.time);
}

//- Ported from Solver::readRestart.
PetscErrorCode RunLoop::readRestart(const std::string& filename)
{
    PetscCall(restart.read(filename, st.step, st.time));

    //- The restart carries the parcel population of the saved step, so the
    //- channel must not seed P^0 from a fresh Maxwellian.
    particles.skipInitialSample();

    //- Rebuild the kinetic context and the frozen step arrays on the restored
    //- state (was derived.invalidate() + the priming sequence).  The stored
    //- wave book is superseded by the residual wave = tot - wp of Eq.(80).
    PetscCall(particles.particleMoments(ws.particleMoments));
    PetscCall(kinetics.build(ws.kinetic, st.total, st.step, st.time));
    PetscCall(kinetics.prepare(ws, ws.kinetic, st, st.particles, recon, 0.0));
    committer.updateWaveBooks(st, ws.particleMoments);
    PetscCall(ghost.commit(st.total));

    LOG
    (
        0, "[io] read restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(st.step),
        static_cast<double>(st.time),
        static_cast<int>(st.particles.count())
    );

    return PETSC_SUCCESS;
}

//- Ported from the end-of-run audit of main.C.
PetscErrorCode RunLoop::finalAudit()
{
    Totals book, part;
    PetscCall(bookTotals(mesh, st.total, book));
    PetscCall(bookTotals(mesh, ws.particleMoments, part));

    const double seconds = MPI_Wtime() - wallStart;

    //- count() is the RANK-LOCAL population; the summary must not quote it
    //- as the global parcel count.
    PetscInt nParG = st.particles.count();
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nParG, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0,
        "[main] done: steps=%d t=%.6e particles=%d wall=%.3f s",
        static_cast<int>(st.step),
        static_cast<double>(st.time),
        static_cast<int>(nParG),
        seconds
    );
    LOG
    (
        0,
        "[main] drift: mass=%.12e energy=%.12e (initial m=%.12e e=%.12e)",
        static_cast<double>(book.mass - mass0),
        static_cast<double>(book.energy - energy0),
        static_cast<double>(mass0), static_cast<double>(energy0)
    );
    //- The particle channel against the macroscopic ledger: the wave
    //- channel is book - particle, so this line is the split audit.
    LOG
    (
        0,
        "[main] particle channel: m=%.12e e=%.12e (book m=%.12e "
        "e=%.12e)",
        static_cast<double>(part.mass),
        static_cast<double>(part.energy),
        static_cast<double>(book.mass),
        static_cast<double>(book.energy)
    );
    //- B3 vacuum projection ledger (an event is one cell-step).
    PetscInt nProj = diag.vacuumProjections;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nProj, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    Real vac[2] = {diag.vacLedgerMass, diag.vacLedgerEnergy};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, vac, 2, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0,
        "[main] vacuum projection: events=%d ledger(m,E)=(%.12e,%.12e)",
        static_cast<int>(nProj),
        static_cast<double>(vac[0]), static_cast<double>(vac[1])
    );
    //- B4 wave-limiter activity.
    PetscInt lim[5] =
    {
        diag.thetaCells, diag.thetaFaces, diag.backtracks,
        diag.posCells, diag.posFaces
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, lim, 5, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] wave limiter: thetaCells=%d thetaFaces=%d "
        "backtrack=%d posCells=%d posFaces=%d",
        static_cast<int>(lim[0]), static_cast<int>(lim[1]),
        static_cast<int>(lim[2]), static_cast<int>(lim[3]),
        static_cast<int>(lim[4])
    );
    PetscInt nPosFb = diag.positivityFallbacks;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &nPosFb, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] positivity fallback: events=%d",
        static_cast<int>(nPosFb)
    );
    //- interfaceState fallbacks (must be zero in healthy runs) and B4
    //- base states the factor cannot repair.
    PetscInt ifb[2] = {diag.ifFallbacks, diag.baseBad};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, ifb, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
    ));
    LOG
    (
        0, "[main] interface fallback: events=%d baseBad=%d",
        static_cast<int>(ifb[0]), static_cast<int>(ifb[1])
    );
    //- B4 envelope-clamp activity (cell visits).
    PetscInt cl[2] =
    {
        kinetics.clampedTemperature(), kinetics.clampedVelocity()
    };
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, cl, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
        )
    );
    LOG
    (
        0, "[main] envelope clamps: T=%d |U|=%d (cell visits)",
        static_cast<int>(cl[0]), static_cast<int>(cl[1])
    );
    //- B4 conservation audit.  Both channels are metered at the
    //- boundary (wave + parcel mass and energy) as is the vacuum
    //- projection, so the residual is a genuine defect of the discrete
    //- update in BOTH budgets.
    Real boundOut = boundary.ledger.waveTotal()
                  + boundary.ledger.particleTotal();
    Real boundEnergyOut = boundary.ledger.waveEnergyTotal()
                        + boundary.ledger.particleEnergyTotal();
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, &boundOut, 1, MPIU_REAL, MPI_SUM,
            PETSC_COMM_WORLD
        )
    );
    PetscCallMPI
    (
        MPI_Allreduce
        (
            MPI_IN_PLACE, &boundEnergyOut, 1, MPIU_REAL, MPI_SUM,
            PETSC_COMM_WORLD
        )
    );
    const Real defectM = (book.mass - mass0) + vac[0] + boundOut;

    //- No model term is subtracted here: the total state is advanced by the
    //- metered wave and parcel fluxes only, so both residuals are genuine
    //- defects of the discrete update.
    const Real defectE = (book.energy - energy0) + vac[1] + boundEnergyOut;
    const Real scaleM = std::max(Real(1.0), std::fabs(mass0));
    const Real scaleE = std::max(Real(1.0), std::fabs(energy0));
    const bool massOk = std::fabs(defectM) <= props.defectTol*scaleM;
    const bool energyOk = std::fabs(defectE) <= props.defectTol*scaleE;
    LOG
    (
        0, "[main] defect audit: mass=%.6e (rel %.3e) energy=%.6e "
        "(rel %.3e) tol=%.1e -> %s",
        static_cast<double>(defectM),
        static_cast<double>(defectM/scaleM),
        static_cast<double>(defectE),
        static_cast<double>(defectE/scaleE),
        static_cast<double>(props.defectTol),
        (massOk && energyOk) ? "PASS" : "FAIL"
    );
    if (!massOk)
    {
        WARN
        (
            "mass defect %.6e exceeds defectTol=%.1e x initial mass; "
            "boundary out=%.6e vacuum ledger=%.6e",
            static_cast<double>(defectM),
            static_cast<double>(props.defectTol),
            static_cast<double>(boundOut), static_cast<double>(vac[0])
        );
    }
    if (!energyOk)
    {
        WARN
        (
            "energy defect %.6e exceeds defectTol=%.1e x initial "
            "energy; boundary out=%.6e vacuum ledger=%.6e",
            static_cast<double>(defectE),
            static_cast<double>(props.defectTol),
            static_cast<double>(boundEnergyOut),
            static_cast<double>(vac[1])
        );
    }

    return PETSC_SUCCESS;
}

}
