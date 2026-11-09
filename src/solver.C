#include "solver.H"

#include "flux.H"
#include "initFields.H"
#include "logging.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>

namespace wpd
{

Solver::Solver(Mesh& meshIn, const Props& propsIn)
:
    mesh(meshIn),
    props(propsIn),
    gas{propsIn.R, propsIn.nDOF,
        (propsIn.collisionModel == "shakhov") ? propsIn.prandtl : Real(1)},
    fields(),
    cloud(),
    recon(meshIn, meshIn.dim, gas, &propsIn),
    nd(meshIn.dim),
    ncomp(meshIn.dim + 2),
    step(0),
    time(0),
    firstStep(PETSC_TRUE),
    lastDt(0),
    wallStart(MPI_Wtime()),
    nReportRows(0)
{
}

Solver::~Solver()
{
    //- PETSc objects are released in the explicit finalisation below.
}

PetscErrorCode Solver::initialize()
{
    LOG
    (
        0, "[solver] initialize: nd=%d ncomp=%d nDOF=%d Pr=%.3f CFL_l=%.3f",
        static_cast<int>(nd), static_cast<int>(ncomp),
        static_cast<int>(gas.nDOF), static_cast<double>(gas.Pr),
        static_cast<double>(props.CFL_l)
    );
    LOG
    (
        0, "[solver] conservation: strictConservation=%d%s",
        static_cast<int>(props.strictConservation),
        props.strictConservation
            ? " (any cell-level repair outside Eq.(51) is fatal)"
            : " (repairs are logged, not fatal)"
    );

    PetscCall(computeHomogeneousAxes());
    PetscCall(bcs.initialize(mesh.patches));

    //- CP/CF/CQ normalization: the inlet patch (when present) is the
    //- freestream state; rhoRef/Tref are the fallback.  qRef uses 1/2 rho U^3.
    fsRho = props.rhoRef;
    fsT   = props.Tref;
    fsU   = 0;
    for (const MeshPatch& mp : mesh.patches)
    {
        if (mp.kind == PatchKind::inlet)
        {
            fsRho = mp.rho;
            fsT   = mp.T;
            fsU   = mag(mp.U);
            break;
        }
    }
    //- mesh.patches contains only the patches this rank owns faces of, so
    //- rank 0 may have no inlet patch at all.  Every inlet face carries the
    //- same imposed state, so a MAX reduction gives one consistent
    //- freestream reference on every rank (and keeps the fallback when the
    //- case has no inlet).
    {
        Real ref[3] = {fsRho, fsT, fsU};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, ref, 3, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        fsRho = ref[0];
        fsT   = ref[1];
        fsU   = ref[2];
    }
    fsP    = fsRho*gas.R*fsT;
    fsQ    = 0.5*fsRho*fsU*fsU;
    fsQref = fsQ*fsU;
    LOG
    (
        0, "[solver] wall normalization (freestream inlet): rho=%.4e "
        "U=%.4e T=%.4e qRef=%.4e",
        static_cast<double>(fsRho), static_cast<double>(fsU),
        static_cast<double>(fsT), static_cast<double>(fsQref)
    );

    PetscCall(cloud.init(mesh, props));
    cloud.bcs = &bcs;          // parcel channel reads the same BC objects
    recon.bcs = &bcs;          // wall values W_w for the cell gradients
    PetscCall(fields.create(mesh, ncomp));

    tot.assign(mesh.nCells, Cons());
    wave.assign(mesh.nCells, Cons());
    wp.assign(mesh.nCells, Cons());
    dw.assign(mesh.nCells, Cons());

    nu.assign(mesh.nCells, Real(0));
    cellWidth.assign(mesh.nCells, Real(0));
    horizon.assign(mesh.nCells, Real(0));
    eta.assign(mesh.nCells, Real(0));
    A0.assign(mesh.nCells, Real(1));
    A1.assign(mesh.nCells, Real(1));
    alphaSrc.assign(mesh.nCells, Real(1));
    Tprev.assign(mesh.nCells, Real(0));
    horizonGrad.assign(mesh.nCells, Vec3(0, 0, 0));
    dHdtCell.assign(mesh.nCells, Real(0));
    target.assign(mesh.nCells, RelaxTarget());
    cgrad.assign(mesh.nCells, CellGrad());
    PetscCall(buildWallStencils());

    //- Wall-flux time averaging: skip the start-up transient.  With
    //- props.wallAverage off the accumulators are never used and every wall
    //- snapshot carries the instantaneous value of that step.
    wallAccum.assign(mesh.nFaces, WallDiag());
    wallAccumW.assign(mesh.nFaces, Real(0));
    //- thetaF defaults to 1 because a face that never reaches the limiter is
    //- unreduced; the ACCUMULATOR must start from zero, otherwise the mean
    //- carries the initial 1 and reports 1/window (~126) instead of ~1.
    for (WallDiag& a : wallAccum) a.thetaF = 0;
    wallAvgFrom = props.wallAvgStart*props.endTime;
    if (props.wallAverage)
    {
        LOG
        (
            0, "[wall] wall quantities are time averaged over [%.4e, %.4e] s "
            "(%g%% start-up excluded)", static_cast<double>(wallAvgFrom),
            static_cast<double>(props.endTime),
            100.0*static_cast<double>(props.wallAvgStart)
        );
    }
    else
    {
        LOG
        (
            0, "[wall] wall quantities are INSTANTANEOUS (wallAverage 0): "
            "no time averaging, final-step values are written"
        );
    }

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

    //- Realizability envelope: no state of this gas exceeds the stagnation
    //- temperature T_cap = margin*T_stag nor the stagnation-enthalpy speed
    //- u_cap.  Frozen once at start-up (a restart keeps the same envelope).
    {
        const Real cp = gas.cp();
        Real T0max = 0, U2max = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            const Cons& w = tot[c];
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
            0, "[solver] realizability envelope: Tstag=%.4e -> Tcap=%.4e K, "
            "Ucap=%.4e m/s", static_cast<double>(Tstag),
            static_cast<double>(tCap), static_cast<double>(uCap)
        );
    }

    PetscCall(cloud.moments(wp));

    //- Establish vacRho from the initial state before any pass asks isVacuum().
    PetscCall(updateStepContext());
    PetscCall(updateNu());
    PetscCall(computeCellWidths());
    PetscCall(computeHorizon());
    PetscCall(computeParcelResolution());
    PetscCall(updateWaveState());
    PetscCall(recon.update(tot));
    PetscCall(writeFields());
    PetscCall(fields.refresh(tot, wave, wp));

    LOG
    (
        0, "[solver] initial state: rho in [%.6e, %.6e], muRef=%.6e",
        static_cast<double>((*std::min_element(
            tot.begin(), tot.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho),
        static_cast<double>((*std::max_element(
            tot.begin(), tot.end(),
            [](const Cons& a, const Cons& b) { return a.rho < b.rho; })).rho),
        static_cast<double>(props.muRef)
    );

    //- Live-count target e^{-eta_i}/eps^2 that the particle channel keeps.
    //- The parcel mass itself is derived per cell as eps^2 rho_i V_i.
    {
        Real lo = GREAT_, hi = 0, sum = 0;
        PetscInt n = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real np = parcelCountTarget[c];
            lo  = std::min(lo, np);
            hi  = std::max(hi, np);
            sum += np;
            ++n;
        }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &lo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &hi, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &sum, 1, MPIU_REAL, MPI_SUM, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &n, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        LOG
        (
            0, "[solver] parcels/cell target: min=%.2f mean=%.2f max=%.2f",
            static_cast<double>(lo),
            static_cast<double>(sum/std::max<PetscInt>(n, 1)),
            static_cast<double>(hi)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::setInitialState()
{
    LOG
    (
        0, "[solver] setInitialState: regions from '%s'",
        props.initFieldsFile.c_str()
    );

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

            tot[c]     = w;
            wave[c]    = w;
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
    PetscCall(cloud.moments(wp));
    return PETSC_SUCCESS;
}

namespace
{

bool finiteConserved(const Cons& w)
{
    return std::isfinite(w.rho) && std::isfinite(w.rhoU.x)
        && std::isfinite(w.rhoU.y) && std::isfinite(w.rhoU.z)
        && std::isfinite(w.rhoE);
}

}

PetscErrorCode Solver::computeHomogeneousAxes()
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
        0, "[wpd] homogeneous directions: x=%d y=%d z=%d",
        static_cast<int>(homogeneous[0]), static_cast<int>(homogeneous[1]),
        static_cast<int>(homogeneous[2])
    );
    return PETSC_SUCCESS;
}

PetscBool Solver::homogeneousFace(const PetscInt face) const
{
    const Vec3& n = mesh.faceNormal[face];
    for (int d = 0; d < 3; ++d)
    {
        if (homogeneous[d] && std::fabs(n[d]) > 0.999) return PETSC_TRUE;
    }
    return PETSC_FALSE;
}

PetscErrorCode Solver::updateStepContext()
{
    Real rhoMax = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Cons& w = tot[c];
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
        if (mesh.owned(c)) rhoMax = std::max(rhoMax, w.rho);
    }

    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &rhoMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));

    vacRho = std::max(props.vacuumFloor, props.vacuumRatio*rhoMax);

    LOG
    (
        2, "[solver] step context: rhoMax=%.6e vacRho=%.6e",
        static_cast<double>(rhoMax), static_cast<double>(vacRho)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateTotalState()
{
    PetscInt nClipEnergy = 0, nZero = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        Cons& w = tot[c];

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
        LOG
        (
            1, "[repair] step=%d updateTotalState: energyClip=%d zeroRho=%d "
            "envelopeClamps=%d sink=%.6e vacRho=%.3e",
            static_cast<int>(step), static_cast<int>(nClipEnergy),
            static_cast<int>(nZero), static_cast<int>(nEnergyCapped),
            static_cast<double>(energySink), static_cast<double>(vacRho)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::updateNu()
{
    const Real muRef = props.muRef;
    const Real Tref  = props.Tref;
    const Real omega = props.omega;

    //- Reference collision rate for under-resolved (near-vacuum) cells.
    //- It is a regularization of the collision model, not a density floor:
    //- it keeps eta = horizon*nu and A0 = 1-e^{-eta} non-zero, so a cell can
    //- still exchange mass with its neighbours and refill.
    const Real nuRef = (muRef > 0 && props.rhoRef > 0 && Tref > 0)
        ? props.rhoRef*gas.R*Tref/muRef : Real(0);

    PetscInt nVac = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) { nu[c] = 0; continue; }
        const Cons& w = tot[c];
        const Real rt = w.rho;

        if (!isVacuum(c))
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rt;
            const Real T = (eInt > 0)
                ? 2.0*eInt/(static_cast<Real>(gas.nDOF)*rt*gas.R) : Real(0);

            if (T > SMALL_ && muRef > 0)
            {
                const Real mu = muRef*std::pow(T/Tref, omega);
                nu[c] = rt*gas.R*T/mu;
            }
            else
            {
                nu[c] = nuRef;
                ++nVac;
            }
        }
        else
        {
            nu[c] = nuRef;
            ++nVac;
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
        2, "[solver] updateNu: vac/T<=0 cells=%d", static_cast<int>(nVac)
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

PetscErrorCode Solver::computeCellWidths()
{
    //- Meridional cell width Delta_c = V_c / A_max,c, excluding the mesh
    //- artefact faces.  Used for reporting only; the CFL step of Eq.(50)
    //- uses the face-area sum directly, not this width.
    Real lo = GREAT_, hi = 0;
    PetscInt nFallback = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        Real maxA = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (homogeneousFace(fk)) continue;
            maxA = std::max(maxA, mesh.faceArea[fk]);
        }

        const Real V = mesh.cellVolume[c];
        Real width = (maxA > VSMALL_) ? V/maxA : Real(0);
        if (!(width > VSMALL_))
        {
            width = std::sqrt(std::sqrt(std::max(V*V, VSMALL_)));
            ++nFallback;
        }
        cellWidth[c] = width;
        lo = std::min(lo, width);
        hi = std::max(hi, width);
    }

    Real wLo = lo, wHi = hi;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &wLo, 1, MPIU_REAL, MPIU_MIN, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &wHi, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));
    LOG
    (
        1, "[wpd] computeCellWidths: Delta in [%.6e, %.6e] m "
        "(fallback cells=%d)", static_cast<double>(wLo),
        static_cast<double>(wHi), static_cast<int>(nFallback)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::buildWallStencils()
{
    wallNormal.assign(mesh.nCells, Vec3(0, 0, 0));
    wallInward.assign(mesh.nCells, -1);
    cellStress.assign(mesh.nCells, SymTensor());
    cellHeat.assign(mesh.nCells, Vec3(0, 0, 0));

    //- Area-weighted outward normal of every wall face on its owner cell.
    std::vector<Vec3> nsum(mesh.nCells, Vec3(0, 0, 0));
    std::vector<Real> asum(mesh.nCells, 0);
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt pk = mesh.facePatch[f];
        if (pk < 0) continue;
        const PatchKind k = mesh.patches[pk].kind;
        if (k != PatchKind::isothermalWall && k != PatchKind::adiabaticWall)
        {
            continue;
        }
        const PetscInt o = mesh.faceOwner[f];
        nsum[o] += mesh.faceArea[f]*mesh.faceNormal[f];
        asum[o] += mesh.faceArea[f];
    }
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Real m = mag(nsum[c]);
        if (asum[c] > 0 && m > VSMALL_) wallNormal[c] = nsum[c]/m;
    }

    //- First interior face whose outward normal points most strongly into
    //- the cell, i.e. the direct continuation of the wall normal.  That
    //- neighbour supplies the second sample of the one-sided difference.
    std::vector<Real> best(mesh.nCells, 0);
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::internal) continue;
        const PetscInt o = mesh.faceOwner[f];
        const PetscInt g = mesh.faceNeighbor[f];
        if (g < 0) continue;
        if (asum[o] > 0)
        {
            //- OUTWARD from o, not the raw owner normal: o may be the
            //- neighbour of this face, in which case faceNormal points
            //- the other way and the wall's inward face would be rejected.
            const Real d = mesh.outwardNormal(o, f) & wallNormal[o];
            if (wallInward[o] < 0 || d < best[o])
            {
                best[o] = d;
                wallInward[o] = g;
            }
        }
        if (asum[g] > 0)
        {
            const Real d = mesh.outwardNormal(g, f) & wallNormal[g];
            if (wallInward[g] < 0 || d < best[g])
            {
                best[g] = d;
                wallInward[g] = o;
            }
        }
    }

    //- The inward neighbours are sampled with the SAME normal, so that the
    //- two values forming the difference refer to the same half-space.
    PetscInt nWall = 0, nStencil = 0;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (asum[c] <= 0) continue;
        ++nWall;
        ++nStencil;
        const PetscInt g = wallInward[c];
        if (g >= 0 && asum[g] <= 0) wallNormal[g] = wallNormal[c];
        if (g >= 0) ++nStencil;
    }
    LOG
    (
        1, "[wall] half-space stencil: %d wall cells, %d sampled cells",
        static_cast<int>(nWall), static_cast<int>(nStencil)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::computeHorizon()
{
    //- Eq.(50):  Delta t_i,loc = V_i / sum_j |Gamma_ij| (|u_i.n_ij| + a_i),
    //- and the local kinetic horizon T_i = CFL_l * Delta t_i,loc.
    //- Eq.(60):  eta_i = T_i/tau_i, A0 = 1-e^{-eta}, A1 = 1-(1+eta)e^{-eta}.
    //- The sum runs over the physical faces of the cell; a symmetry face
    //- normal to a homogeneous direction is a mesh artefact and is skipped.
    const Real gamma = gas.gamma();
    const Real Rgas  = gas.R;

    //- Reference acoustic speed / collision rate for under-resolved cells.
    //- They keep the local horizon and eta non-zero (A0 > 0) without any
    //- density floor, so a near-vacuum cell remains coupled to its
    //- neighbours and can be refilled by the wave flux.
    const Real aRef   = std::sqrt(gamma*Rgas*std::max(props.Tref, Real(1)));
    const Real nuRef  = (props.muRef > 0 && props.rhoRef > 0
                         && props.Tref > 0)
        ? props.rhoRef*Rgas*props.Tref/props.muRef : Real(0);

    Real etaLo = GREAT_, etaHi = 0;
    Real horLo = GREAT_, horHi = 0;
    PetscInt nActive = 0;

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const Cons& w = tot[c];//- conservative properties: rho rhoU rhoE
        Real speed = 0;
        Real nuC = 0;
        Real ac = 0;
        Vec3 Uc(0, 0, 0);
        if (w.rho > rhoFloorFlux)
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real T = (eInt > 0)
                ? 2.0*eInt/(static_cast<Real>(gas.nDOF)*w.rho*Rgas)
                : Real(0);
            ac = std::sqrt(gamma*Rgas*std::max(T, Real(0)));
            Uc = w.rhoU/w.rho;
            speed = mag(Uc) + ac;
            nuC = mesh.owned(c) ? nu[c] : nuOfState(w);
            if (std::isfinite(speed) && speed > VSMALL_) ++nActive;
        }
        else
        {
            ac    = aRef;
            speed = aRef;
            nuC   = nuRef;
        }
        if (!(nuC > 0)) nuC = nuRef;

        Real rate = 0;
        const PetscInt nfc = mesh.faceCount(c);
        for (PetscInt k = 0; k < nfc; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (homogeneousFace(fk)) continue;
            rate += (std::fabs(Uc & mesh.outwardNormal(c, fk)) + ac)
                  *mesh.faceArea[fk];
        }

        horizon[c] = (rate > VSMALL_)
                   ? props.CFL_l*mesh.cellVolume[c]/rate : Real(0);
        eta[c] = horizon[c]*std::max(nuC, Real(0));

        horizonWeights(eta[c], A0[c], A1[c]);

        if (!isVacuum(c) && speed > 0)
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

PetscErrorCode Solver::computeParcelResolution()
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
        //- A cell at or below vacRho still needs a finite weight: the inflow
        //- sampler and the refill pass read it before the cell has any state.
        const Real rhoEff = std::max(tot[c].rho, vacRho);
        parcelMassCell[c] = rhoEff*mesh.cellVolume[c]/static_cast<Real>(nRef);

        //- e^{-eta} is the WPD particle share, so the live count of a cell is
        //- that share of the N_r reference parcels.
        const Real em = (eta[c] >= 0 && eta[c] < 40.0)
            ? std::exp(-eta[c]) : Real(0);
        parcelCountTarget[c] = em*static_cast<Real>(nRef);

        if (!mesh.owned(c)) continue;
        mMin = std::min(mMin, parcelMassCell[c]);
        mMax = std::max(mMax, parcelMassCell[c]);
        nMin = std::min(nMin, parcelCountTarget[c]);
        nMax = std::max(nMax, parcelCountTarget[c]);
        nSum += parcelCountTarget[c];
        ++nOwned;
    }

    PetscCheck
    (
        mMin > 0 && std::isfinite(mMin), mesh.comm, PETSC_ERR_FP,
        "computeParcelResolution: invalid per-cell parcel mass min=%.6e",
        static_cast<double>(mMin)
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
        const Cons& w = tot[c];
        const Real H = horizon[c];

        if (mesh.owned(c) && w.rho > rhoFloorFlux && H > VSMALL_)
        {
            const Vec3 u = w.rhoU/w.rho;
            const Real um = mag(u);
            const Real dHdt = (prevDt > VSMALL_)
                            ? (H - Tprev[c])/prevDt : Real(0);
            const Real advect = (um > VSMALL_)
                ? recon.directionalSlope(horizon, c, u/um)*um : Real(0);
            //- Eq.(66) at the cell mean velocity:
            //-   alpha_i = max(0, 1 - dHdt - u_i . grad T_i), lower clamp only
            //- (compression gives alpha > 1, as in the paper).
            Real a = 1.0 - dHdt - advect;
            if (!(a > 0) || !std::isfinite(a)) a = 0;
            alpha = a;
            //- grad T_i from the same limited slopes (Eq.64), one direction
            //- per active coordinate.
            Vec3 gH(0, 0, 0);
            gH.x = recon.directionalSlope(horizon, c, Vec3(1, 0, 0));
            if (mesh.dim > 1)
            {
                gH.y = recon.directionalSlope(horizon, c, Vec3(0, 1, 0));
            }
            if (mesh.dim > 2)
            {
                gH.z = recon.directionalSlope(horizon, c, Vec3(0, 0, 1));
            }
            horizonGrad[c] = gH;
            dHdtCell[c] = dHdt;
            ++nLive;
        }
        else
        {
            horizonGrad[c] = Vec3(0, 0, 0);
            dHdtCell[c] = 0;
        }
        alphaSrc[c] = alpha;
        aLo = std::min(aLo, alpha);
        aHi = std::max(aHi, alpha);
        Tprev[c] = H;
    }
    prevDt = dt;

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
    PetscCall(cloud.heatFlux
    (
        tot, qP, props.wallNeqFlux ? &cellStress : nullptr
    ));
    //- The parcel heat flux is itself the kinetic residual: the Maxwellian
    //- q vanishes in the cell frame, so the wall extrapolation uses qP directly.
    if (props.wallNeqFlux) cellHeat = qP;

    PetscInt nWithQ = 0;
    Real qLo = GREAT_, qHi = 0;
    for (PetscInt c = 0; c < nc; ++c)
    {
        cgrad[c] = recon.cellGradient(c);

        RelaxTarget t = makeRelaxTarget(tot[c], gas, Vec3(0, 0, 0));
        if (t.valid() && mesh.owned(c) && nu[c] > VSMALL_)
        {
            const Real mu = t.p()/nu[c];
            const Real kappa = cp*mu/Pr;
            const Vec3 qNS = -(kappa)*cgrad[c].T;

            //- Eq.(60): eta_cell = T_cell/tau_cell = horizon*nu.
            const Real etaCell = horizon[c]*nu[c];
            Real A0c, A1c;
            horizonWeights(etaCell, A0c, A1c);
            t.q = A1c*qNS + qP[c];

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
        target[c] = t;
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

PetscErrorCode Solver::updateGradients()
{
    //- Kept as a thin alias: the primitive gradients now live in the
    //- reconstruction module, which also owns the limited face increments.
    PetscCall(recon.update(tot));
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
    const Real gamma = gas.gamma();

    PetscCall(updateStepContext());
    //- The CFL must see the REALIZABLE state.  A transient energy floor at
    //- a tiny density can leave a very large rhoE; if the envelope caps were
    //- only applied at the start of evolution(), computeDeltaT would already
    //- have collapsed dt on that uncapped value.  Apply the caps here.
    PetscCall(updateTotalState());

    PetscInt nActive = 0, nSkip = 0;
    Real rateInvMax = 0;
    Real hMinEff = GREAT_;
    PetscInt worstCell = -1;
    Vec3 worstX(0, 0, 0);
    Real worstSpeed = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& w = tot[c];
        if (isVacuum(c)) continue;

        const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
        const Real T = (eInt > 0)
            ? 2.0*eInt/(static_cast<Real>(gas.nDOF)*w.rho*gas.R)
            : Real(0);
        const Real a = std::sqrt(gamma*gas.R*std::max(T, Real(0)));
        const Vec3 U = w.rhoU/w.rho;
        if (!std::isfinite(a) || !std::isfinite(mag(U))) continue;
        ++nActive;

        const Real V = mesh.cellVolume[c];
        Real rate = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt fk = mesh.faceAt(c, k);
            if (homogeneousFace(fk)) { ++nSkip; continue; }
            const Vec3 n = mesh.outwardNormal(c, fk);
            const Real un = std::fabs(U & n);
            rate += (un + a)*mesh.faceArea[fk];
        }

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
    PetscInt gSkip = nSkip;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gSkip, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));

    PetscCheck
    (
        gRateInv > 0 && std::isfinite(gRateInv), mesh.comm, PETSC_ERR_FP,
        "computeDeltaT: no active free-transport face (rate=%.6e, "
        "active cells=%d, skipped homogeneous faces=%d)",
        static_cast<double>(gRateInv), static_cast<int>(nActive),
        static_cast<int>(gSkip)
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
            2, "[cfl] dt=%.6e Co=%.3f rateInv=%.6e hEff=%.6e active=%d "
            "skipped=%d",
            static_cast<double>(dt), static_cast<double>(props.maxCo),
            static_cast<double>(gRateInv), static_cast<double>(gh),
            static_cast<int>(nActive), static_cast<int>(gSkip)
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

Real Solver::nuOfState(const Cons& w) const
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

PetscErrorCode Solver::checkSteady()
{
    if (!props.steadyCheck) return PETSC_SUCCESS;

    if (totRef.empty())
    {
        totRef = tot;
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
        const Cons& a = tot[c];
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

    totRef = tot;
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
            sourceRho[c] = tot[c].rho;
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
        if (!(target > 0) || tot[c].rho >= target) continue;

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
                                        pressure(tot[dn])*mesh.cellVolume[dn]);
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
        Real needMass = (target - tot[c].rho)*Vc;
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
        const Real avail = std::max(tot[best].rho, Real(0))*Vn;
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

        tot[best].rho  -= dm/Vn;
        tot[best].rhoU -= dm*activeVector(v, mesh.dim)/Vn;
        tot[best].rhoE -= dm*eP/Vn;
        tot[c].rho     += dm/Vc;
        tot[c].rhoU    += dm*activeVector(v, mesh.dim)/Vc;
        tot[c].rhoE    += dm*eP/Vc;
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
            static_cast<double>(vacRefillFrac), static_cast<double>(vacRho)
        );
        LOG
        (
            1, "[repair] step=%d vacuum refill: dead cells=%d splits=%d "
            "frac=%.3e vacRho=%.3e",
            static_cast<int>(step), static_cast<int>(nRefilled),
            static_cast<int>(nSplits),
            static_cast<double>(vacRefillFrac),
            static_cast<double>(vacRho)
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

    //- Fig. 3, entry: the start-of-step total state supplies the relaxation
    //- target, the collision rate and the local horizon for BOTH channels.
    PetscCall(fields.refresh(tot, wave, wp));

    PetscCall(updateTotalState());
    PetscCall(updateNu());//- calculate the collision frequency of each cell

    //- Eq.(50),(60): local horizon T_c, eta_c, A0/A1 from the start state.
    PetscCall(computeHorizon());
    //- Per-cell parcel mass and live-count target need eta, so they follow.
    PetscCall(computeParcelResolution());

    //- Eq.(64): the van Leer face increments and the tangential slopes that
    //- feed the NS part of the wave flux.
    PetscCall(recon.update(tot));

    //- Eq.(66): alpha_i = max(0, 1 - D_t T_i) for the source state.
    PetscCall(updateSourceFactor(dt));

    //- Eq.(4): the single relaxation target G (rho, U, T, q) of every cell.
    PetscCall(computeRelaxationTarget());

    if (firstStep)
    {
        //- P^0 = e^{-eta} G from the initial Maxwellian (alpha = 1).
        PetscCall(cloud.sampleWPD
        (
            dt, step, eta, nu, alphaSrc, dHdtCell, horizonGrad,
            tot, target, cgrad, parcelMassCell,
            true
        ));
        firstStep = PETSC_FALSE;
    }

    //- P1-7 (O5): the boundary influx is taken at t^n and the parcels fly with
    //- THIS step, so they contribute to the same step's F_P and the face sees
    //- the one-way split A0 + e^{-eta} = 1 exactly (previously they were
    //- injected after transport and only flew during the NEXT step).
    //- The per-step face ledger must start empty and be cleared BEFORE the
    //- inlet is metered: injectInflow books the injected parcels into
    //- crossedMass/Energy/Momentum, and the flight below books the crossings
    //- of the same step.  computeWaveFlux sums wave + particle on each face,
    //- so clearing the ledger inside evolve() (after the injection) would
    //- silently discard the whole inflow and drain an open domain.
    cloud.resetLedger();
    PetscCall(cloud.injectInflow(dt, step, tot, eta, parcelMassCell));

    //- Eq.(73): every persistent parcel flies for the full dt; all face
    //- crossings along that trajectory contribute to the MC flux F_P.
    cloud.setProcRank(recon.procRank);
    PetscCall(cloud.evolve(dt, step));
    PetscCall(cloud.exchangeParticles(step));

    //- Eq.(74): survival uses the frozen collision rate nu_i of the terminal
    //- owned cell of the trajectory flown above.
    PetscCall(cloud.applySurvival(dt, step, nu));

    if (cloud.needsCompact()) PetscCall(cloud.compact());

    //- Eq.(67),(75): sample the new source from the start-of-step state.
    //- These parcels neither fly nor undergo survival until the next step.
    PetscCall(cloud.sampleWPD
    (
        dt, step, eta, nu, alphaSrc, dHdtCell, horizonGrad,
        tot, target, cgrad, parcelMassCell, false
    ));

    //- Repair the live count of cells that migration has drifted away from
    //- e^{-eta} N_r.  Splits and merges are exactly conservative,
    //- so this changes only the statistical resolution, never the state.
    PetscCall(cloud.reweight(parcelCountTarget, step));

    //- Eq.(57)-(59): wave flux; Eq.(51): total conservative update with
    //- F_W + F_P.
    PetscCall(computeWaveFlux(dt));
    PetscCall(applyIncrement());

    //- A cell emptied by the conservative face limiter can only restart if
    //- the parcel channel has something to put there.  A split of an owned
    //- neighbour parcel (with the matching total-book transfer) is exactly
    //- conservative and gives the cell a physical Maxwellian sample to
    //- continue from.  This replaces the old irreversible vacuum trap.
    PetscCall(repopulateVacuumCells());

    //- The progress row quotes the END-OF-STEP minimum.  applyIncrement
    //- reports its transient (post-flux, pre-refill) minimum, which is the
    //- 1e-4-of-a-parcel residual the limiter leaves in an emptied cell and
    //- says nothing about the state that is actually carried forward.
    {
        Real rhoMin = GREAT_;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (mesh.owned(c)) rhoMin = std::min(rhoMin, tot[c].rho);
        }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rhoMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        lastMinRho = rhoMin;
    }

    //- Eq.(72),(80): U_P from the particle moments, U_W = U - U_P.
    PetscCall(finishStep());

    time += dt;
    ++step;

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
            meanAccum[c].rho    += dt*tot[c].rho;
            meanAccum[c].rhoU.x += dt*tot[c].rhoU.x;
            meanAccum[c].rhoU.y += dt*tot[c].rhoU.y;
            meanAccum[c].rhoU.z += dt*tot[c].rhoU.z;
            meanAccum[c].rhoE   += dt*tot[c].rhoE;
        }
        meanW += dt;
        ++meanSteps;
    }

    LOG
    (
        2, "[solver] evolution done: step=%d t=%.6e particles=%d",
        static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(cloud.count())
    );

    return PETSC_SUCCESS;
}

namespace
{

//- A face flux may chain through several faces before it starves a cell;
//- four sweeps of the donor cap is the measured convergence point.
constexpr PetscInt kMaxLimiterSweeps = 4;

}

PetscErrorCode Solver::computeWaveFlux(const Real dt)
{
    const PetscInt nf = mesh.nFaces;

    const Vec3 planeNormal(0, 0, 1);
      //- Tangential derivatives come from the RECONSTRUCTED slopes
      //- (Eq.53-54), not from a cell Green-Gauss gradient; see reconstruction.C.

    for (Cons& w : dw) w = Cons();

    //- F_W of every face, kept for the positivity factor below.
    std::vector<Real> faceMass(nf, 0), faceEnergy(nf, 0);
    std::vector<Vec3> faceMom(nf, Vec3(0, 0, 0));
    //- Ghost (imposed) wall state, recorded for the wall diagnostics.
    wallRhoF.assign(nf, 0);
    wallTF.assign(nf, 0);

    auto clean = [&](Cons& W) { sanitiseFace(W, gas); };

    //--------------------------------------------------- internal faces
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::internal) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real A = mesh.faceArea[f];
        PetscCheck(A > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                   "zero-area internal face %d", static_cast<int>(f));

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        Cons totL = recon.faceState(tot, true,  o, f, e);
        Cons totR = recon.faceState(tot, false, nb, f, e);
        clean(totL); clean(totR);

        const Real hN = mag(mesh.cellCenter[nb] - mesh.cellCenter[o]);
        PetscCheck(hN > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                   "degenerate cell-centre distance at face %d",
                   static_cast<int>(f));
        const Real invH = 1.0/hN;

        //- A1 group (paper Eq.54, 59, 61-63): the interface normal derivative
        //- is an equivalent DISCRETE form of d_x U0 in Eq.(54) -- the average
        //- of the two RECONSTRUCTED, limited slopes of Eq.(64), not the raw
        //- cell-centre difference.  With
        //-   totL = cellO + h/2 s_o ,   totR = cellN - h/2 s_n ,
        //- the average slope is ((totL - cellO) + (cellN - totR))/h.
        Cons cellO = tot[o];
        cellO.rhoU = localise(tot[o].rhoU, e, nd);
        Cons cellN = tot[nb];
        cellN.rhoU = localise(tot[nb].rhoU, e, nd);

        FaceGradCons gc;
        gc.drho  = ((totL.rho  - cellO.rho)  + (cellN.rho  - totR.rho ))*invH;
        gc.drhoE = ((totL.rhoE - cellO.rhoE) + (cellN.rhoE - totR.rhoE))*invH;
        for (PetscInt a = 0; a < nd; ++a)
        {
            gc.drhoU[a] = ((totL.rhoU[a] - cellO.rhoU[a])
                         + (cellN.rhoU[a] - totR.rhoU[a]))*invH;
        }

        const GksState ifs = interfaceState(0, nd, gas, totL, totR);
        FaceGrad fgrad;
        consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
        const FaceTanGrad& tg = recon.faceTangentialGrad(f);
        fillTangentialGrad(fgrad, tg, e, nd);

        //- Only a live cell may set the interface relaxation time.  A
        //- numerical-vacuum neighbour carries nuRef, which has nothing to do
        //- with the active side; averaging it in would corrupt tau_face and
        //- the b_t term on the interface.
        const bool liveO  = !isVacuum(o);
        const bool liveNb = !isVacuum(nb);
        const Real nuFace = (liveO && liveNb) ? 0.5*(nu[o] + nu[nb])
                          : (liveO ? nu[o] : (liveNb ? nu[nb] : Real(0)));
        //- Eq.(60): eta_ij = T_ij/tau_ij; T_ij = (TL+TR)/2 is the discrete
        //- interface horizon (the paper leaves T_ij to the discretisation).
        //- A vacuum side must not contribute its own local horizon.
        const Real TL = liveO ? horizon[o] : horizon[nb];
        const Real TR = liveNb ? horizon[nb] : horizon[o];

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            TL, TR, nuFace, dt, fluxFace
        );
        faceMass[f]   = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = fluxFace[1 + nd];
    }

    //-------------------------------------------------- processor faces
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::processor) continue;
        if (!recon.hasNbr[f]) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt ghost = mesh.faceNeighbor[f];

        //- CANONICAL ORIENTATION.  Each rank calls itself the owner, so the
        //- local outward normal points in opposite directions.  Both ranks
        //- order the two states and build the face frame with the SAME
        //- canonical normal (the one of the lower rank), so they evaluate the
        //- flux with identical inputs and get bit-identical F.  The local
        //- contribution is then F for the lower rank and -F for the higher one,
        //- which is what makes the parallel Eulerian update conservative.
        const PetscInt otherRank = recon.procRank[f];
        const bool flip = (static_cast<PetscInt>(PetscGlobalRank) > otherRank);
        const Vec3 nCan = flip ? (-mesh.faceNormal[f]) : mesh.faceNormal[f];

        Vec3 e[3];
        faceFrame(nCan, nd, planeNormal, e);

        Cons totLocal = recon.faceState(tot, true, o, f, e);
        clean(totLocal);

        const FacePack& pk = recon.nbrPacks[f];
        Cons totOther;
        totOther.rho  = pk.tot.rho;
        totOther.rhoU = localise(pk.tot.rhoU, e, nd);  // pack is global momentum
        totOther.rhoE = pk.tot.rhoE;
        clean(totOther);

        const Cons totL = flip ? totOther : totLocal;
        const Cons totR = flip ? totLocal : totOther;

        const Real hN = mag(mesh.cellCenter[ghost] - mesh.cellCenter[o]);
        PetscCheck(hN > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                   "degenerate processor-face distance at face %d",
                   static_cast<int>(f));
        const Real invH = 1.0/hN;

        //- A1 group: average of the two reconstructed limited slopes (see the
        //- internal-face note).  The neighbour rank ships its cell-centre state
        //- in the face pack in the global momentum frame.
        Cons cellGhost;
        cellGhost.rho  = pk.cell.rho;
        cellGhost.rhoU = localise(pk.cell.rhoU, e, nd);
        cellGhost.rhoE = pk.cell.rhoE;
        clean(cellGhost);

        Cons cellO = tot[o];
        cellO.rhoU = localise(tot[o].rhoU, e, nd);
        const Cons cellL = flip ? cellGhost : cellO;
        const Cons cellR = flip ? cellO : cellGhost;

        FaceGradCons gc;
        gc.drho  = ((totL.rho  - cellL.rho)  + (cellR.rho  - totR.rho ))*invH;
        gc.drhoE = ((totL.rhoE - cellL.rhoE) + (cellR.rhoE - totR.rhoE))*invH;
        for (PetscInt a = 0; a < nd; ++a)
        {
            gc.drhoU[a] = ((totL.rhoU[a] - cellL.rhoU[a])
                         + (cellR.rhoU[a] - totR.rhoU[a]))*invH;
        }

        const GksState ifs = interfaceState(0, nd, gas, totL, totR);
        FaceGrad fgrad;
        consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
        //- faceTangentialGrad already contains the average of this side with
        //- the exchanged neighbour side, so both ranks build the same flux.
        const FaceTanGrad& tg = recon.faceTangentialGrad(f);
        fillTangentialGrad(fgrad, tg, e, nd);

        const Real nuGhost = nuOfState(tot[ghost]);
        //- Same rule as the interior faces: a vacuum side must not contribute
        //- its nuRef.  pk.tot is what the neighbour rank reconstructs, so both
        //- ranks take the same decision and stay bit-identical.
        const bool liveO = !isVacuum(o);
        const bool liveG = !isVacuumRho(pk.tot.rho);
        const Real nuFace = (liveO && liveG) ? 0.5*(nu[o] + nuGhost)
                          : (liveO ? nu[o] : (liveG ? nuGhost : Real(0)));
        const Real TO = horizon[o];
        const Real TG = horizon[ghost];
        const Real TL = flip ? TG : TO;
        const Real TR = flip ? TO : TG;

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            TL, TR, nuFace, dt, fluxFace
        );

        //- Canonical F points from the lower-rank cell to the higher one; the
        //- local outward flux is +F on the lower rank and -F on the higher one.
        const Real sgn = flip ? Real(-1) : Real(1);
        faceMass[f]   = sgn*fluxFace[0];
        faceMom[f]    = sgn*globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = sgn*fluxFace[1 + nd];
    }

    //- Wall faces carry the interface-evaluated flux of wallInterfaceFlux
    //- instead of the cell-averaged parcel ledger.  The stored values are
    //- raw face fluxes (per unit area, outward positive) and are consumed by
    //- the Eq.(51) ledger below.
    std::vector<Real> wallFm(nf, 0), wallFe(nf, 0);
    std::vector<Vec3> wallFpv(nf, Vec3(0, 0, 0));
    std::vector<char> wallHasFlux(nf, 0);

    //- Scalar components of the kinetic residual, built once per step for the
    //- limited directional slope of the wall correction: tau_ij = Pi_ij - p*I
    //- (global frame) and the particle heat flux q_P.  The limiter (van Leer
    //- along the mesh axes) is what keeps the one-sided wall extrapolation from
    //- overshooting when the residual jumps across the first cell.
    std::vector<Real> fTau[6];
    std::vector<Real> fQ[3];
    if (props.wallNeqFlux)
    {
        for (int k = 0; k < 6; ++k) fTau[k].assign(mesh.nCells, 0);
        for (int j = 0; j < nd;  ++j) fQ[j].assign(mesh.nCells, 0);
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            Prim pc;
            consToPrim(tot[c], gas, pc);
            const Real pk = pc.rho*gas.R*pc.T;
            const SymTensor& s = cellStress[c];
            fTau[0][c] = s.xx - pk;
            fTau[1][c] = s.yy - pk;
            fTau[2][c] = s.zz - pk;
            fTau[3][c] = s.xy;
            fTau[4][c] = s.xz;
            fTau[5][c] = s.yz;
            for (int j = 0; j < nd; ++j) fQ[j][c] = cellHeat[c][j];
        }
    }

    //---------------------------------------------------- boundary faces
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;

        //- Symmetry/wedge/slip faces are specular mirrors: only the A0
        //- equilibrium flux acts (no mass, no tangential momentum, pressure
        //- normal to the face), and the A1/b_t gradient group must not.  A0
        //- must stay: on a one-cell-thick wedge its radial component balances
        //- the area difference of the radial faces, and dropping the whole
        //- wave flux leaves a spurious force ~p/r that empties the axis.
        //- Parcels still mirror at these faces.

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        Cons totL = recon.faceState(tot, true, o, f, e);
        clean(totL);
        Prim primTL;
        consToPrim(totL, gas, primTL);

        const PetscInt pk = mesh.facePatch[f];
        PetscCheck(pk >= 0, mesh.comm, PETSC_ERR_PLIB,
                   "boundary face %d has no patch", static_cast<int>(f));
        const MeshPatch& mp = mesh.patches[pk];
        const BoundaryCondition& bc = bcs[pk];

        //- The ghost is imposed AT the face, so the face-normal derivative
        //- spans the cell-centre to face distance; a wall doubles it so the
        //- one-sided difference covers the half cell exactly.
        const Real hFace = mag(mesh.faceCenter[f] - mesh.cellCenter[o]);
        PetscCheck(hFace > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                   "degenerate boundary face distance at face %d",
                   static_cast<int>(f));
        const Real invDn = 1.0/hFace;
        const bool isWall = (mp.kind == PatchKind::isothermalWall
                             || mp.kind == PatchKind::adiabaticWall);
        const bool mirror = (mp.kind == PatchKind::symmetry
                             || mp.kind == PatchKind::wedge
                             || mp.kind == PatchKind::slipWall);
        const Real gf = isWall ? 2.0 : 1.0;

        GhostIn gi;
        gi.mp    = &mp;
        gi.rg    = primTL.rho;
        gi.Ug    = delocalise(primTL.U, e, nd);  // GLOBAL velocity
        gi.Tg    = primTL.T;
        gi.n     = e[0];
        for (int k = 0; k < 3; ++k) gi.e[k] = e[k];
        gi.nd    = nd;
        gi.nDOF  = gas.nDOF;
        gi.Rgas  = gas.R;
        gi.wallT = props.wallT;
        gi.wallAcc = props.wallAccommodation;

        GhostOut go;
        bc.ghost(gi, go);
        Cons consR = go.state;
        clean(consR);

        Prim primTR;
        consToPrim(consR, gas, primTR);

        if (isWall)
        {
            wallRhoF[f] = primTR.rho;
            wallTF[f]   = primTR.T;
        }

        //- A1 group: conservative difference between the ghost (imposed at
        //- the face) and the cell centre, mapped to primitive gradients about
        //- the interface state.  A wall doubles the span so the one-sided
        //- difference covers the half cell exactly.
        Cons cellO = tot[o];
        cellO.rhoU = localise(tot[o].rhoU, e, nd);

        FaceGradCons gc;
        gc.drho  = gf*(consR.rho  - cellO.rho )*invDn;
        gc.drhoE = gf*(consR.rhoE - cellO.rhoE)*invDn;
        for (PetscInt a = 0; a < nd; ++a)
        {
            gc.drhoU[a] = gf*(consR.rhoU[a] - cellO.rhoU[a])*invDn;
        }

        const GksState ifs = interfaceState(0, nd, gas, totL, consR);
        FaceGrad fgrad;
        consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
        const FaceTanGrad& tg = recon.faceTangentialGrad(f);
        fillTangentialGrad(fgrad, tg, e, nd);

        const Real nuFace = nu[o];
        //- Ghost side: the wave/particle split belongs to the CELL population
        //- (U = U_W + U_P), so the ghost face uses the cell horizon as well;
        //- the ghost's own horizon would break A0 + exp(-eta_cell) = 1 at the
        //- inlet.
        const Real TL = horizon[o];
        const Real TR = TL;
        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, consR, fgrad, go.isWall,
            TL, TR, nuFace, dt, fluxFace, mirror
        );
        faceMass[f]   = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = fluxFace[1 + nd];

        if (isWall)
        {
            //- The parcel ledger is a CELL AVERAGE, i.e. the flux at the
            //- cell centroid.  The wall needs the value at the face; the
            //- increment of the Maxwellian wall flux between the centroid
            //- and the face is exactly that missing one-sided O(h) term.
            //- Only the increment is added, so the kinetic (non-equilibrium)
            //- part stays with the parcels and its net mass stays zero.
            Real wallF[NQMAX] = {};
            wallInterfaceFlux(nd, gas, totL, consR, wallF);

            Prim primC;
            consToPrim(cellO, gas, primC);
            GhostIn gc0 = gi;
            gc0.rg = primC.rho;
            gc0.Ug = primC.U;   // cellO is global, so primC.U already is
            gc0.Tg = primC.T;
            GhostOut go0;
            bc.ghost(gc0, go0);
            Cons consC = go0.state;
            clean(consC);

            Cons cellL = cellO;
            const Vec3 momGlob(cellO.rhoU[0], cellO.rhoU[1], cellO.rhoU[2]);
            const Vec3 momLoc = localise(momGlob, e, nd);
            for (int a = 0; a < nd; ++a) cellL.rhoU[a] = momLoc[a];

            Real wallFc[NQMAX] = {};
            wallInterfaceFlux(nd, gas, cellL, consC, wallFc);

            wallHasFlux[f] = 1;
            wallFm[f]  = wallF[0] - wallFc[0];
            wallFpv[f] = globalMomentumFlux(wallF, e, nd)
                       - globalMomentumFlux(wallFc, e, nd);
            wallFe[f]  = wallF[1 + nd] - wallFc[1 + nd];

            if (props.wallNeqFlux)
            {
                //- The parcel ledger books the cell-averaged kinetic residual
                //-   tau_ij = Pi_ij - p delta_ij,   q_res = q_P,
                //- at the CELL CENTROID, while the wall face needs it at the
                //- face, half a cell outward.  Add h_face * dR/dn, where dR/dn
                //- is the LIMITED reconstructed slope (van Leer) of the residual
                //- along the outward wall normal.  The limiter is essential:
                //- the residual jumps across the first cell and an unlimited
                //- difference overshoots by ~50x.
                const Vec3 nrm = e[0];
                const int comp[6][2] =
                    {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
                Real dT[3][3] = {};
                for (int k = 0; k < 6; ++k)
                {
                    Real s = 0;
                    for (int d = 0; d < nd; ++d)
                    {
                        Vec3 ax(0, 0, 0);
                        ax[d] = 1;
                        s += recon.directionalSlope(fTau[k], o, ax)*nrm[d];
                    }
                    dT[comp[k][0]][comp[k][1]] = hFace*s;
                    dT[comp[k][1]][comp[k][0]] = hFace*s;
                }

                Vec3 dQ(0, 0, 0);
                for (int j = 0; j < nd; ++j)
                {
                    Real s = 0;
                    for (int d = 0; d < nd; ++d)
                    {
                        Vec3 ax(0, 0, 0);
                        ax[d] = 1;
                        s += recon.directionalSlope(fQ[j], o, ax)*nrm[d];
                    }
                    dQ[j] = hFace*s;
                }

                const Vec3 uFace = delocalise(primTL.U, e, nd);
                Real dE = 0;
                for (int j = 0; j < nd; ++j) dE += nrm[j]*dQ[j];
                for (int i = 0; i < nd; ++i)
                {
                    for (int j = 0; j < nd; ++j)
                    {
                        wallFpv[f][i] += nrm[j]*dT[i][j];
                        dE += uFace[i]*dT[i][j]*nrm[j];
                    }
                }
                wallFe[f] += dE;
            }
        }
    }

    //- Eq.(51) face ledger: wave and particle contributions are summed on
    //- each face BEFORE the update, so the positivity limiter scales the
    //- total face flux exactly once.  A face factor is used identically by
    //- both sides, which keeps the finite-volume update conservative.
    std::vector<Real> fm(nf, 0), fe(nf, 0);
    std::vector<Vec3> fpv(nf, Vec3(0, 0, 0));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const Real s = dt*mesh.faceArea[f];
        if (wallHasFlux[f])
        {
            //- Wall faces add the one-sided face-value correction to the
            //- parcel ledger (see the boundary loop above).
            fm[f]  = s*(faceMass[f]   + wallFm[f])  + cloud.crossedMass[f];
            fpv[f] = s*(faceMom[f]    + wallFpv[f]) + cloud.crossedMomentum[f];
            fe[f]  = s*(faceEnergy[f] + wallFe[f])  + cloud.crossedEnergy[f];
            continue;
        }
        fm[f]  = s*faceMass[f]   + cloud.crossedMass[f];
        fpv[f] = s*faceMom[f]    + cloud.crossedMomentum[f];
        fe[f]  = s*faceEnergy[f] + cloud.crossedEnergy[f];
    }

    auto rebuildDw = [&](const std::vector<Real>& thetaF)
    {
        for (Cons& w : dw) w = Cons();
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const PetscInt o  = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            const Real s = thetaF[f];
            const Real Vo = mesh.cellVolume[o];

            dw[o].rho  -= s*fm[f]/Vo;
            dw[o].rhoU -= s*fpv[f]/Vo;
            dw[o].rhoE -= s*fe[f]/Vo;

            if (mesh.faceKind[f] == FaceKind::internal)
            {
                const Real Vn = mesh.cellVolume[nb];
                dw[nb].rho  += s*fm[f]/Vn;
                dw[nb].rhoU += s*fpv[f]/Vn;
                dw[nb].rhoE += s*fe[f]/Vn;
            }
        }
    };

    //- Conservative positivity limiter.  cap[c] is the largest fraction of
    //- cell c's unlimited negative increment that still keeps rho >= 0.
    //- Internal faces use min(cap[o], cap[nb]); the same factor multiplies
    //- both sides, so no mass is truncated or created.  Boundary and
    //- processor faces are handled separately: processor faces stay at 1
    //- until the cap is exchanged across ranks (a one-sided scaling would
    //- violate conservation).
    std::vector<Real> cap(mesh.nCells, 1.0);
    std::vector<Real> thetaF(nf, 1.0);
    PetscInt nBadCells = 0;
    PetscInt nSweepUsed = 0;
    for (PetscInt it = 0; it < kMaxLimiterSweeps; ++it)
    {
        nSweepUsed = it + 1;
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) { thetaF[f] = 1.0; continue; }
            const PetscInt o  = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                //- Scale the flux at its DONOR only.  The receiver's gain is
                //- scaled by the same face factor (conservation), while its
                //- other inflows stay untouched (no artificial evacuation).
                thetaF[f] = (fm[f] > 0) ? cap[o]
                          : (fm[f] < 0) ? cap[nb] : Real(1);
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                thetaF[f] = 1.0;
            }
            else
            {
                thetaF[f] = (fm[f] > 0) ? cap[o] : Real(1);
            }
        }

        rebuildDw(thetaF);

        PetscInt nBad = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real rhoNew = tot[c].rho + dw[c].rho;
            if (rhoNew < 0 && dw[c].rho < 0)
            {
                //- rho == 0 must give cap == 0: the cell has no mass to
                //- send out, but it may still receive (the donor factor on
                //- the receiving face is the neighbour's cap, not this one).
                const Real need = (tot[c].rho > 0)
                    ? (1.0 - 1.0e-4)*tot[c].rho/(-dw[c].rho) : Real(0);
                if (need < cap[c]) cap[c] = need;
                ++nBad;
            }
        }
        nBadCells = nBad;
        if (nBad == 0) break;
    }

    //- P0-2 (H3): if the donor sweep ran out of iterations, Eq.(51) is no
    //- longer the update that was applied -- the face flux was scaled by
    //- theta_F.  This is an under-resolution signal, not something to hide.
    PetscCheck
    (
        !props.strictConservation || nBadCells == 0,
        mesh.comm, PETSC_ERR_FP,
        "[strictConservation] step %d: the donor limiter still has %d "
        "cell(s) with an unlimited negative increment after %d sweeps, so "
        "the face flux was scaled (theta_F < 1) and Eq.(51) was not applied "
        "verbatim. Refine the mesh / reduce dt, or set "
        "'strictConservation 0' and declare it in the report.",
        static_cast<int>(step), static_cast<int>(nBadCells),
        static_cast<int>(kMaxLimiterSweeps)
    );

    //- P1-2 (M2): the limiter is an observable.  theta_F is the fraction the
    //- face flux actually received, so theta_F < 1 means Eq.(51) was clipped
    //- at that face.  Report the worst factor and the sweep count only when
    //- the limiter fired.  Processor faces are still at 1 here (their donor
    //- cap is exchanged below), so they are not counted.
    Real thetaMin = 1.0;
    PetscInt nClipped = 0;
    for (PetscInt f = 0; f < nf; ++f)
    {
        thetaMin = std::min(thetaMin, thetaF[f]);
        if (thetaF[f] < 1.0 - 1.0e-12) ++nClipped;
    }
    Real gThetaMin = thetaMin;
    PetscInt gClipped = nClipped;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gThetaMin, 1, MPIU_REAL, MPI_MIN, mesh.comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &gClipped, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    if (gClipped > 0)
    {
        LOG
        (
            1, "[limiter] step=%d clippedFaces=%d theta_min=%.6e sweeps=%d/%d",
            static_cast<int>(step), static_cast<int>(gClipped),
            static_cast<double>(gThetaMin), static_cast<int>(nSweepUsed),
            static_cast<int>(kMaxLimiterSweeps)
        );
    }

    //- Processor faces need the donor cap of the OTHER rank.  A sparse
    //- PetscSF broadcast moves only the ghost cells (O(#ghost)), instead of
    //- the old all-gather of every owned cell every step.  Both ranks then
    //- use the same donor factor on the shared face, so the processor-face
    //- update stays conservative.
    std::vector<Real> capBcast(cap);
    if (PetscGlobalSize > 1)
    {
        PetscSF sf = nullptr;
        PetscCall(DMGetPointSF(mesh.dm, &sf));
        PetscCheck(sf, mesh.comm, PETSC_ERR_PLIB,
                   "processor cap exchange needs the DMPlex point SF");
        PetscInt pStart = 0, pEnd = 0;
        PetscCall(DMPlexGetChart(mesh.dm, &pStart, &pEnd));
        const PetscInt npt = pEnd - pStart;
        //- Default 1 (no limiting) so a ghost point that the SF does not
        //- touch can never silently switch a processor face to zero flux.
        std::vector<Real> rootVal(static_cast<std::size_t>(npt), 1.0);
        std::vector<Real> leafVal(static_cast<std::size_t>(npt), 1.0);
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            rootVal[static_cast<std::size_t>(mesh.cellPoint(c) - pStart)] = cap[c];
        }
        PetscCall(PetscSFBcastBegin
        (
            sf, MPIU_REAL, rootVal.data(), leafVal.data(), MPI_REPLACE
        ));
        PetscCall(PetscSFBcastEnd
        (
            sf, MPIU_REAL, rootVal.data(), leafVal.data(), MPI_REPLACE
        ));
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (mesh.owned(c)) continue;
            const Real v = leafVal[static_cast<std::size_t>(mesh.cellPoint(c) - pStart)];
            capBcast[c] = (std::isfinite(v) && v >= 0) ? v : Real(1);
        }
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) { thetaF[f] = 1.0; continue; }
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        if (mesh.faceKind[f] == FaceKind::internal)
        {
            thetaF[f] = (fm[f] > 0) ? cap[o]
                      : (fm[f] < 0) ? cap[nb] : Real(1);
        }
        else if (mesh.faceKind[f] == FaceKind::processor)
        {
            const Real capGhost = (nb >= 0) ? capBcast[nb] : Real(1);
            thetaF[f] = (fm[f] > 0) ? cap[o]
                      : (fm[f] < 0) ? capGhost : Real(1);
        }
        else
        {
            thetaF[f] = (fm[f] > 0) ? cap[o] : Real(1);
        }
    }
    rebuildDw(thetaF);

    //- P3 wall diagnostics.  They use the flux the update actually sees
    //- (thetaF included), summed over the wave and particle channels:
    //-   p_w  = normal momentum flux out of the gas into the wall,
    //-   tau  = tangential momentum flux vector (global frame),
    //-   q_w  = energy flux toward the wall.
    //- A diffuse wall's particle ledger stores -dp and -de (the gas change),
    //- so the sign of Fm/Fe is already "out of the gas", like the wave flux.
    wallDiag.clear();
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt pk = mesh.facePatch[f];
        if (pk < 0) continue;
        const PatchKind kind = mesh.patches[pk].kind;
        if (kind != PatchKind::isothermalWall
            && kind != PatchKind::adiabaticWall) continue;

        const Real s = thetaF[f]*dt*mesh.faceArea[f];
        if (!(s > VSMALL_)) continue;

        const Vec3 Fm = fpv[f]/s;
        const Real Fe = fe[f]/s;
        const Vec3 n  = mesh.faceNormal[f];
        //- Moving wall: q_w is the heat flux in the wall frame, so the work
        //- done by the wall on the gas, U_w.F_m, is removed.
        const Vec3 Uw = mesh.patches[pk].U;

        //- Channel split: the wave part is the A0 share of the interface
        //- flux; at a wall the total is the interface-evaluated flux, so the
        //- particle part is its residual.  Wave + particle = the reported
        //- total by construction.
        const Vec3 FmWave = faceMom[f];
        const Vec3 FmPart = Fm - FmWave;
        const Real FeWave = faceEnergy[f];
        const Real FePart = Fe - FeWave;

        WallDiag d;
        d.centre = mesh.faceCenter[f];
        d.normal = n;
        d.theta  = std::atan2(d.centre.y, d.centre.x)*180.0/3.14159265358979;
        if (d.theta < 0) d.theta += 360.0;
        d.area   = mesh.faceArea[f];
        d.p      = Fm & n;
        d.tau    = Fm - d.p*n;
        d.q      = Fe - (Uw & Fm);
        d.pWave  = FmWave & n;
        d.pPart  = FmPart & n;
        d.tauWave = FmWave - d.pWave*n;
        d.tauPart = FmPart - d.pPart*n;
        d.qWave  = FeWave - (Uw & FmWave);
        d.qPart  = FePart - (Uw & FmPart);
        //- Tw is the IMPOSED wall temperature; the ghost state the face sees
        //- is reported separately as Tghost/rhoGhost.
        d.Tghost   = wallTF[f];
        d.rhoGhost = wallRhoF[f];
        if (kind == PatchKind::isothermalWall)
        {
            d.Tw = props.wallT;
        }
        else
        {
            const Real TwSolved = mesh.patches[pk].TwSolved;
            d.Tw = (TwSolved > 0) ? TwSolved : d.Tghost;
        }
        d.thetaF = thetaF[f];
        d.CP = (fsQ > VSMALL_) ? (d.p - fsP)/fsQ : Real(0);
        d.CF = (fsQ > VSMALL_) ? mag(d.tau)/fsQ : Real(0);
        d.CQ = (fsQref > VSMALL_) ? d.q/fsQref : Real(0);

        //- Time average of the wall fluxes.  One step is a poor sample of a
        //- diffuse wall (a few parcels per face), so the reported values are
        //- the time mean over the sampling window [wallAvgFrom, endTime].
        //- With wallAverage off this block is skipped and d keeps the
        //- instantaneous value of the current step.
        if (props.wallAverage)
        {
            if (time >= wallAvgFrom)
            {
                const Real w = dt;
                WallDiag& a = wallAccum[f];
                a.theta = d.theta;
                a.area = d.area;
                a.centre = d.centre;
                a.normal = d.normal;
                a.p += w*d.p;          a.pWave += w*d.pWave;
                a.pPart += w*d.pPart;
                a.tau += w*d.tau;      a.tauWave += w*d.tauWave;
                a.tauPart += w*d.tauPart;
                a.q += w*d.q;          a.qWave += w*d.qWave;
                a.qPart += w*d.qPart;
                a.Tw += w*d.Tw;
                a.Tghost += w*d.Tghost;    a.rhoGhost += w*d.rhoGhost;
                a.thetaF += w*d.thetaF;
                a.CP += w*d.CP;        a.CF += w*d.CF;   a.CQ += w*d.CQ;
                wallAccumW[f] += w;
            }
            const Real wAcc = wallAccumW[f];
            if (wAcc > VSMALL_)
            {
                const WallDiag& a = wallAccum[f];
                d.p = a.p/wAcc;       d.pWave = a.pWave/wAcc;
                d.pPart = a.pPart/wAcc;
                d.tau = a.tau/wAcc;   d.tauWave = a.tauWave/wAcc;
                d.tauPart = a.tauPart/wAcc;
                d.q = a.q/wAcc;       d.qWave = a.qWave/wAcc;
                d.qPart = a.qPart/wAcc;
                d.Tw = a.Tw/wAcc;
                d.Tghost = a.Tghost/wAcc;  d.rhoGhost = a.rhoGhost/wAcc;
                d.thetaF = a.thetaF/wAcc;
                d.CP = a.CP/wAcc;     d.CF = a.CF/wAcc;   d.CQ = a.CQ/wAcc;
            }
        }
        wallDiag.push_back(d);
    }

    //- Cumulative boundary mass ledger, per PatchKind.  Positive = out of
    //- the fluid domain; the wave and particle channels are kept separate
    //- so a mass imbalance can be attributed to one of them.
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt pk = mesh.facePatch[f];
        if (pk < 0) continue;
        const PetscInt k = static_cast<PetscInt>(mesh.patches[pk].kind);
        if (k < 0 || k >= nPatchKinds) continue;
        const Real s = thetaF[f]*dt*mesh.faceArea[f];
        bcWaveOut[k] += s*faceMass[f];
        //- The one-sided wall correction belongs to the particle channel: it
        //- fixes the spatial sampling of the parcel ledger, not the wave.
        bcPartOut[k] += thetaF[f]*cloud.crossedMass[f]
            + (wallHasFlux[f] ? s*wallFm[f] : Real(0));
    }

    LOG
    (
        2, "[wpd] computeWaveFlux Eq.(57): dt=%.6e faces=%d",
        static_cast<double>(dt), static_cast<int>(nf)
    );
    return PETSC_SUCCESS;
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

        tot[c].rho  += dw[c].rho;
        tot[c].rhoU += dw[c].rhoU;
        tot[c].rhoE += dw[c].rhoE;

        maxDrho  = std::max(maxDrho,  std::fabs(dw[c].rho));
        //- Momentum is a vector, so the increment is measured by its
        //- magnitude: a cell whose rhoU reverses sign has a large |d rhoU|
        //- even though either component could cancel.
        maxDrhoU = std::max(maxDrhoU, mag(dw[c].rhoU));
        maxDrhoE = std::max(maxDrhoE, std::fabs(dw[c].rhoE));
        if (tot[c].rho < 0) ++nNeg;

        if (tot[c].rho > 0)
        {
            //- Keep the updated cell inside the realizable ball without
            //- creating a zero-temperature state: raising rhoE to eKin (the
            //- previous repair) makes eInt exactly zero, which the source
            //- sampler rejects on the next step.  Absorb the kinetic excess by
            //- rescaling |rhoU| instead: mass and energy stay exact, momentum
            //- is reduced by a negligible factor, and the internal energy keeps
            //- a positive, scale-aware floor.
            const Real eKin = 0.5*magSqr(tot[c].rhoU)/tot[c].rho;
            const Real eIntGuard = tot[c].rho
                *0.5*static_cast<Real>(gas.nDOF)*gas.R
                *std::max(1.0e-4*props.Tref, Real(0));
            if (!(tot[c].rhoE > eKin + eIntGuard))
            {
                const Real um2 = magSqr(tot[c].rhoU);
                const Real eKinMax = tot[c].rhoE - eIntGuard;
                Real s = 0;
                if (eKinMax > 0 && um2 > VSMALL_)
                {
                    s = std::sqrt(2.0*tot[c].rho*eKinMax/um2);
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
                    static_cast<double>(tot[c].rhoE),
                    static_cast<double>(eKin),
                    static_cast<double>(eIntGuard), static_cast<double>(s)
                );
                tot[c].rhoU = s*tot[c].rhoU;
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
        if (tot[c].rho < 0)
        {
            //- Every ledger of the offending cell is carried over: zeroing
            //- rhoU/rhoE without accounting for them would lose momentum and
            //- energy while claiming the mass repair was conservative.
            deficitM += -tot[c].rho*V;
            deficitP += -tot[c].rhoU*V;
            deficitE += -tot[c].rhoE*V;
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
                static_cast<double>(tot[c].rho)
            );
            tot[c] = Cons();
            ++nRepair;
        }
        ownedMass += std::max(tot[c].rho, Real(0))*V;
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
            const Real share = std::max(tot[c].rho, Real(0))*V/ownedMass;
            const Real f = share/V;
            tot[c].rho  -= deficitM*f;
            tot[c].rhoU -= deficitP*f;
            tot[c].rhoE -= deficitE*f;
            if (tot[c].rho < 0) tot[c].rho = Real(0);
            if (!(tot[c].rho > 0))
            {
                tot[c] = Cons();
                continue;
            }
            //- The momentum share is subtracted unconditionally, so the
            //- residual state can leave the realizable ball.  Reducing |rhoU|
            //- (rather than raising rhoE) keeps mass and energy exact.
            const Real eKin = 0.5*magSqr(tot[c].rhoU)/tot[c].rho;
            if (tot[c].rhoE < eKin)
            {
                const Real um2 = magSqr(tot[c].rhoU);
                const Real s = (um2 > VSMALL_)
                    ? std::sqrt(std::max(2.0*tot[c].rho*tot[c].rhoE, Real(0))
                                /um2) : Real(1);
                tot[c].rhoU = s*tot[c].rhoU;
            }
        }
    }

    Real lo[4] = {maxDrho, maxDrhoU, maxDrhoE, GREAT_};
    minRho = GREAT_;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (mesh.owned(c)) minRho = std::min(minRho, tot[c].rho);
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

namespace
{

//- One collective reduction for mass + momentum + energy of a book.
PetscErrorCode reduceBook(MPI_Comm comm, Totals& t)
{
    Real v[5] = {t.mass, t.mom.x, t.mom.y, t.mom.z, t.energy};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, v, 5, MPIU_REAL, MPIU_SUM, comm
    ));
    t.mass = v[0];
    t.mom = Vec3(v[1], v[2], v[3]);
    t.energy = v[4];
    return PETSC_SUCCESS;
}

}

PetscErrorCode Solver::updateWaveState()
{
    //- Wave book U_W = U - U_P, Eq.(80).  It is the residual of the particle
    //- moments, not an independently evolved state, so the cell-wise identity
    //- U = U_W + U_P holds by construction.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c))
        {
            wave[c] = Cons();
            continue;
        }
        wave[c].rho  = tot[c].rho  - wp[c].rho;
        wave[c].rhoU = tot[c].rhoU - wp[c].rhoU;
        wave[c].rhoE = tot[c].rhoE - wp[c].rhoE;
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeFields()
{
    //- Push the three books into the distributed field vectors (IO/VTK).
    //- commit() is the WRITE direction; refresh() reads them back (restart).
    PetscCall(fields.commit(tot, wave, wp));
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
    t = Totals();
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real V = mesh.cellVolume[c];
        t.mass   += tot[c].rho*V;
        t.mom    += tot[c].rhoU*V;
        t.energy += tot[c].rhoE*V;
    }
    PetscCall(reduceBook(mesh.comm, t));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::totalsWave(Totals& t) const
{
    t = Totals();
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real V = mesh.cellVolume[c];
        t.mass   += wave[c].rho*V;
        t.mom    += wave[c].rhoU*V;
        t.energy += wave[c].rhoE*V;
    }
    PetscCall(reduceBook(mesh.comm, t));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::totalsParticle(Totals& t) const
{
    t = Totals();
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Real V = mesh.cellVolume[c];
        t.mass   += wp[c].rho*V;
        t.mom    += wp[c].rhoU*V;
        t.energy += wp[c].rhoE*V;
    }
    PetscCall(reduceBook(mesh.comm, t));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::report(const char* tag)
{
    Totals book, waveT, part;
    PetscCall(totalsBook(book));
    PetscCall(totalsWave(waveT));
    PetscCall(totalsParticle(part));

    Real rhoMin = GREAT_, rhoMax = 0, Tmax = 0, umax = 0;
    //- T and |u| are quotients of the conserved state, so a numerical-vacuum
    //- cell (isVacuum) reports T ~ 1e6-1e8 K and |u| ~ 1e5 m/s that carry no
    //- physics.  Those cells are excluded from the extrema exactly as the
    //- CFL gate excludes them.
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& w = tot[c];
        rhoMin = std::min(rhoMin, w.rho);
        rhoMax = std::max(rhoMax, w.rho);
        if (!isVacuum(c))
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real T = (eInt > 0)
                ? 2.0*eInt/(static_cast<Real>(props.nDOF)*w.rho*props.R)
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

    //- [split-audit] the particle book against its horizon share.  Channel
    //- agnostic (it reads wp and tot), so MC and DVM are compared on the same
    //- ledger: if both sit at the same ratio, a deficit is NORMAL for a
    //- non-equilibrium state and cannot explain a profile difference.
    {
        Real pM = 0, pE = 0, eM = 0, eE = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real V = mesh.cellVolume[c];
            const Real s = std::exp(-eta[c]);
            pM += wp[c].rho*V;
            pE += wp[c].rhoE*V;
            eM += s*tot[c].rho*V;
            eE += s*tot[c].rhoE*V;
        }
        Real red[4] = {pM, pE, eM, eE};
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, red, 4, MPIU_REAL, MPIU_SUM, mesh.comm
        ));
        LOG
        (
            2, "[split-audit] U_P/(exp(-eta)U): mass=%.4f energy=%.4f "
               "(P m=%.6e E=%.6e)",
            static_cast<double>((red[2] > VSMALL_) ? red[0]/red[2] : 0.0),
            static_cast<double>((red[3] > VSMALL_) ? red[1]/red[3] : 0.0),
            static_cast<double>(red[0]), static_cast<double>(red[1])
        );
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

    //- [population-audit] Each cell has a live-count target
    //- e^{-eta_i} N_r, so a continuum cell (eta >> 1) holds almost
    //- nothing while a rarefied cell holds the full N_r.  The ratio should
    //- be ~1 everywhere the particle channel is resolved.
    if (debugLevel() >= 2)
    {
        std::vector<PetscInt> nCell;
        PetscCall(cloud.countPerCell(nCell));
        PetscInt nEmpty = 0, nRef = 0;
        Real sumRatio = 0, sumTarget = 0, rMin = GREAT_, rMax = 0;
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real target = parcelCountTarget[c];
            const PetscInt nc = nCell[static_cast<std::size_t>(c)];
            if (nc == 0) ++nEmpty;
            sumTarget += target;
            if (target < 0.5) continue;           // empty by design
            ++nRef;
            const Real ratio = static_cast<Real>(nc)/target;
            sumRatio += ratio;
            rMin = std::min(rMin, ratio);
            rMax = std::max(rMax, ratio);
        }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &sumRatio, 1, MPIU_REAL, MPIU_SUM, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &sumTarget, 1, MPIU_REAL, MPIU_SUM, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rMin, 1, MPIU_REAL, MPIU_MIN, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &rMax, 1, MPIU_REAL, MPIU_MAX, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &nEmpty, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &nRef, 1, MPIU_INT, MPI_SUM, mesh.comm
        ));
        LOG
        (
            2, "[population-audit] parcels=%d sum(rho*V/m_p e^-eta)=%.4e "
            "N/target mean=%.3f min=%.3f max=%.3f active=%d empty=%d",
            static_cast<int>(nPar), static_cast<double>(sumTarget),
            static_cast<double>((nRef > 0) ? sumRatio/nRef : 0.0),
            static_cast<double>(rMin), static_cast<double>(rMax),
            static_cast<int>(nRef), static_cast<int>(nEmpty)
        );
    }

    //- Global boundary mass budget (cumulative since t=0).  The per-rank
    //- BcSet ledger below only covers the patches a rank owns, so this is
    //- the only place a full inlet/outlet balance can be read.
    if (std::strcmp(tag, "final") == 0)
    {
        Real v[2*nPatchKinds];
        for (PetscInt k = 0; k < nPatchKinds; ++k)
        {
            v[k] = bcWaveOut[k];
            v[nPatchKinds + k] = bcPartOut[k];
        }
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, v, 2*nPatchKinds, MPIU_REAL, MPIU_SUM, mesh.comm
        ));
        Real tw = 0, tp = 0;
        for (PetscInt k = 0; k < nPatchKinds; ++k)
        {
            const Real w = v[k], p = v[nPatchKinds + k];
            tw += w;
            tp += p;
            if (w != 0 || p != 0)
            {
                LOG
                (
                    2, "[bc-mass] kind=%-14s waveOut=%.6e partOut=%.6e "
                    "netOut=%.6e",
                    patchKindName(static_cast<PatchKind>(k)),
                    static_cast<double>(w), static_cast<double>(p),
                    static_cast<double>(w + p)
                );
            }
        }
        LOG
        (
            2, "[bc-mass] total waveOut=%.6e partOut=%.6e netOut=%.6e",
            static_cast<double>(tw), static_cast<double>(tp),
            static_cast<double>(tw + tp)
        );
    }

    if (PetscGlobalRank != 0) return PETSC_SUCCESS;

    PetscCall(bcs.printLedger(mesh.comm));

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

    char eta[32];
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
            eta, sizeof(eta), "%ld:%02ld:%02ld",
            sec/3600, (sec/60)%60, sec%60
        );
    }
    else
    {
        std::snprintf(eta, sizeof(eta), "%s", "--:--:--");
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
        eta,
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

PetscErrorCode Solver::writeStateImpl
(
    const std::string&         filename,
    const std::vector<Cons>&   src,
    const PetscBool            companions
)
{
    namespace fs = std::filesystem;

    const Real nDOF = static_cast<Real>(props.nDOF);

    std::vector<double> local;
    local.reserve(static_cast<std::size_t>(7*mesh.nOwnedCells));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        const Cons& w = src[c];
        Real rho = w.rho;
        Real u = 0, v = 0, wVel = 0, T = 0;
        if (rho > rhoFloorFlux)
        {
            u = w.rhoU.x/rho;
            v = w.rhoU.y/rho;
            wVel = w.rhoU.z/rho;
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rho;
            T = (eInt > 0) ? 2.0*eInt/(nDOF*rho*props.R) : Real(0);
        }
        else
        {
            rho = 0;
        }
        const Real p = rho*props.R*T;

        local.push_back(mesh.cellCenter[c].x);
        local.push_back(mesh.cellCenter[c].y);
        if (mesh.dim == 3) local.push_back(mesh.cellCenter[c].z);
        local.push_back(rho);
        local.push_back(u);
        local.push_back(v);
        if (mesh.dim == 3) local.push_back(wVel);
        local.push_back(T);
        local.push_back(p);
    }

    const int nLocal = static_cast<int>(local.size());
    std::vector<int> counts(PetscGlobalSize, 0);
    PetscCallMPI(MPI_Gather
    (
        &nLocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, mesh.comm
    ));

    std::vector<int> displs(PetscGlobalSize, 0);
    int total = 0;
    for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
    {
        displs[r] = total;
        total += counts[r];
    }

    std::vector<double> all;
    if (PetscGlobalRank == 0) all.resize(static_cast<std::size_t>(total));

    PetscCallMPI(MPI_Gatherv
    (
        local.data(), nLocal, MPI_DOUBLE,
        all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, mesh.comm
    ));

    if (PetscGlobalRank == 0)
    {
        const fs::path path(filename);
        if (path.has_parent_path())
        {
            std::error_code ec;
            fs::create_directories(path.parent_path(), ec);
            PetscCheck
            (
                !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
                "cannot create output directory"
            );
        }

        const PetscInt nCols = (mesh.dim == 3) ? 9 : 7;
        const PetscInt nRows = total/nCols;
        std::vector<PetscInt> order(static_cast<std::size_t>(nRows));
        for (PetscInt i = 0; i < nRows; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](const PetscInt a, const PetscInt b)
        {
            return all[nCols*a] < all[nCols*b];
        });

        std::ofstream out(filename);
        PetscCheck
        (
            out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot open output file '%s'", filename.c_str()
        );

        if (mesh.dim == 3)
        {
            out << "x,y,z,rho,u,v,w,T,p\n";
        }
        else
        {
            out << "x,y,rho,u,v,T,p\n";
        }
        out << std::setprecision(17);
        for (const PetscInt i : order)
        {
            for (PetscInt k = 0; k < nCols; ++k)
            {
                out << all[nCols*i + k];
                out << ((k == nCols - 1) ? '\n' : ',');
            }
        }

        LOG(0, "[io] wrote '%s' (%d cells)", filename.c_str(),
                  static_cast<int>(nRows));
    }

    //- Wall diagnostics use the same snapshot cadence (companion CSV).
    if (companions)
    {
        std::string wallFile = filename;
        const std::size_t dotW = wallFile.rfind('.');
        if (dotW != std::string::npos) wallFile.insert(dotW, "_wall");
        PetscCall(writeWallDiag(wallFile));

        std::string vtkStem = filename;
        const std::size_t dot = vtkStem.rfind('.');
        if (dot != std::string::npos) vtkStem.erase(dot);
        PetscCall(writeVTK(vtkStem));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeState(const std::string& filename)
{
    PetscCall(writeStateImpl(filename, tot, PETSC_TRUE));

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
        PetscCall(writeStateImpl(meanFile, mean, PETSC_FALSE));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeWallDiag(const std::string& filename)
{
    namespace fs = std::filesystem;

    //- Full wall surface record.  The first block is geometry + total fluxes;
    //- the wave/particle split and the imposed wall state follow, so a wall
    //- plot never needs to re-derive anything from the volume solution.
    //-   x,y,z,nx,ny,nz,thetaDeg,area,
    //-   p_w,p_w_wave,p_w_part,
    //-   tau_x,tau_y,tau_z,tau,tau_wave,tau_part,
    //-   q_w,q_w_wave,q_w_part,Tw,Tghost,rhoGhost,thetaF,CP,CF,CQ
    constexpr PetscInt nCols = 27;
    std::vector<double> local;
    local.reserve(static_cast<std::size_t>(wallDiag.size()*nCols));
    for (const WallDiag& d : wallDiag)
    {
        local.push_back(d.centre.x);
        local.push_back(d.centre.y);
        local.push_back(d.centre.z);
        local.push_back(d.normal.x);
        local.push_back(d.normal.y);
        local.push_back(d.normal.z);
        local.push_back(d.theta);
        local.push_back(d.area);
        local.push_back(d.p);
        local.push_back(d.pWave);
        local.push_back(d.pPart);
        local.push_back(d.tau.x);
        local.push_back(d.tau.y);
        local.push_back(d.tau.z);
        local.push_back(mag(d.tau));
        local.push_back(mag(d.tauWave));
        local.push_back(mag(d.tauPart));
        local.push_back(d.q);
        local.push_back(d.qWave);
        local.push_back(d.qPart);
        local.push_back(d.Tw);
        local.push_back(d.Tghost);
        local.push_back(d.rhoGhost);
        local.push_back(d.thetaF);
        local.push_back(d.CP);
        local.push_back(d.CF);
        local.push_back(d.CQ);
    }

    const int nLocal = static_cast<int>(local.size());
    std::vector<int> counts(PetscGlobalSize, 0);
    PetscCallMPI(MPI_Gather
    (
        &nLocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, mesh.comm
    ));
    std::vector<int> displs(PetscGlobalSize, 0);
    int total = 0;
    for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
    {
        displs[r] = total;
        total += counts[r];
    }

    std::vector<double> all;
    if (PetscGlobalRank == 0) all.resize(static_cast<std::size_t>(total));
    PetscCallMPI(MPI_Gatherv
    (
        local.data(), nLocal, MPI_DOUBLE,
        all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, mesh.comm
    ));

    if (total == 0)
    {
        LOG(1, "[io] no wall faces, wall diagnostics skipped");
        return PETSC_SUCCESS;
    }
    if (PetscGlobalRank != 0) return PETSC_SUCCESS;

    const PetscInt nRows = total/nCols;
    std::vector<PetscInt> order(static_cast<std::size_t>(nRows));
    for (PetscInt i = 0; i < nRows; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](PetscInt a, PetscInt b)
    {
        if (all[nCols*a] != all[nCols*b]) return all[nCols*a] < all[nCols*b];
        if (all[nCols*a + 1] != all[nCols*b + 1])
            return all[nCols*a + 1] < all[nCols*b + 1];
        return all[nCols*a + 2] < all[nCols*b + 2];
    });

    const fs::path path(filename);
    if (path.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        PetscCheck(!ec, mesh.comm, PETSC_ERR_FILE_OPEN,
                   "cannot create wall output directory");
    }

    std::ofstream out(filename);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open wall output file '%s'", filename.c_str()
    );
    out << "x,y,z,nx,ny,nz,theta_deg,area,"
           "p_w,p_w_wave,p_w_part,"
           "tau_x,tau_y,tau_z,tau,tau_wave,tau_part,"
           "q_w,q_w_wave,q_w_part,Tw,Tghost,rhoGhost,thetaF,CP,CF,CQ\n";
    out << std::setprecision(17);
    for (const PetscInt i : order)
    {
        for (PetscInt k = 0; k < nCols; ++k)
        {
            out << all[nCols*i + k];
            out << ((k == nCols - 1) ? '\n' : ',');
        }
    }
    LOG(0, "[io] wrote '%s' (%d wall faces)", filename.c_str(),
              static_cast<int>(nRows));
    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeVTK(const std::string& stem)
{
    namespace fs = std::filesystem;

    const fs::path stemPath(stem);
    if (stemPath.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(stemPath.parent_path(), ec);
        PetscCheck
        (
            !ec, mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot create VTK output directory"
        );
    }

    //- Owned cells only, with points duplicated per cell: this keeps every
    //- rank's piece self-contained (no ghost vertices or shared numbering).
    std::vector<std::vector<PetscInt>> conn;
    PetscInt nOwned = 0, nPoints = 0;
    conn.reserve(static_cast<std::size_t>(mesh.nOwnedCells));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        std::vector<PetscInt> v;
        PetscCall(mesh.orderedCellVertices(c, v));
        PetscCheck
        (
            v.size() >= 3, mesh.comm, PETSC_ERR_PLIB,
            "VTK cell %d has %d vertices",
            static_cast<int>(c), static_cast<int>(v.size())
        );

        nPoints += static_cast<PetscInt>(v.size());
        conn.push_back(std::move(v));
        ++nOwned;
    }

    const Real nDOF = static_cast<Real>(props.nDOF);
    const Real gamma = 1.0 + 2.0/nDOF;

    const std::string rankFile =
        stem + "_rank" + std::to_string(PetscGlobalRank) + ".vtu";

    std::ofstream out(rankFile);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open VTK piece '%s'", rankFile.c_str()
    );
    out << std::setprecision(10);

    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
           "byte_order=\"LittleEndian\">\n";
    out << "<UnstructuredGrid>\n";
    out << "<Piece NumberOfPoints=\"" << nPoints
        << "\" NumberOfCells=\"" << nOwned << "\">\n";

    out << "<Points>\n<DataArray type=\"Float64\" NumberOfComponents=\"3\" "
           "format=\"ascii\">\n";
    for (const auto& cellVerts : conn)
    {
        for (const PetscInt v : cellVerts)
        {
            const Vec3& p = mesh.vertices[v];
            out << p.x << ' ' << p.y << ' ' << p.z << '\n';
        }
    }
    out << "</DataArray>\n</Points>\n";

    out << "<Cells>\n";
    out << "<DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    PetscInt p0 = 0;
    for (const auto& cellVerts : conn)
    {
        for (std::size_t k = 0; k < cellVerts.size(); ++k)
        {
            out << (p0 + static_cast<PetscInt>(k)) << ' ';
        }
        out << '\n';
        p0 += static_cast<PetscInt>(cellVerts.size());
    }
    out << "</DataArray>\n";
    out << "<DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    PetscInt off = 0;
    for (const auto& cellVerts : conn)
    {
        off += static_cast<PetscInt>(cellVerts.size());
        out << off << '\n';
    }
    out << "</DataArray>\n";
    out << "<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
    for (const auto& cellVerts : conn)
    {
        const int nv = static_cast<int>(cellVerts.size());
        int type = 7;                       // VTK_POLYGON
        if (mesh.dim == 3)
        {
            //- VTK ordering for wedge/pyramid is fixed by the DMPlex cone
            //- order only for the hex path used by the current wedge meshes;
            //- the prism/pyramid types are tagged so ParaView no longer sees
            //- them as generic polygons.
            switch (nv)
            {
                case 4:  type = 10; break;   // VTK_TETRA
                case 5:  type = 14; break;   // VTK_PYRAMID
                case 6:  type = 13; break;   // VTK_WEDGE
                case 8:  type = 12; break;   // VTK_HEXAHEDRON
                default: type = 7;  break;   // VTK_POLYGON
            }
        }
        else
        {
            type = (nv == 3) ? 5 : 9;        // VTK_TRIANGLE / VTK_QUAD
        }
        out << type << '\n';
    }
    out << "</DataArray>\n</Cells>\n";

    const char* names2[] = {"rho", "u", "v", "T", "p", "Ma"};
    const char* names3[] = {"rho", "u", "v", "w", "T", "p", "Ma"};
    const char* const* names = (mesh.dim == 3) ? names3 : names2;
    const int nField = (mesh.dim == 3) ? 7 : 6;

    //- Evaluate the primitive state ONCE per owned cell, then emit one pass
    //- per field.  Previously every field repeated the same density /
    //- momentum / energy conversion, i.e. 6-7x redundant work per write.
    std::vector<Real> fields[7];
    for (int k = 0; k < nField; ++k)
    {
        fields[k].reserve(static_cast<std::size_t>(nOwned));
    }
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;
        const Cons& w = tot[c];
        Real rho = w.rho, u = 0, v = 0, wVel = 0, T = 0;
        if (rho > rhoFloorFlux)
        {
            u = w.rhoU.x/rho;
            v = w.rhoU.y/rho;
            wVel = (mesh.dim == 3) ? w.rhoU.z/rho : Real(0);
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/rho;
            T = (eInt > 0) ? 2.0*eInt/(nDOF*rho*props.R) : Real(0);
        }
        else
        {
            rho = 0;
        }
        const Real speed = (mesh.dim == 3)
            ? std::sqrt(u*u + v*v + wVel*wVel) : std::sqrt(u*u + v*v);
        const Real mach = speed
            /std::sqrt(gamma*props.R*std::max(T, Real(1e-30)));

        fields[0].push_back(rho);
        fields[1].push_back(u);
        fields[2].push_back(v);
        if (mesh.dim == 3)
        {
            fields[3].push_back(wVel);
            fields[4].push_back(T);
            fields[5].push_back(rho*props.R*T);
            fields[6].push_back(mach);
        }
        else
        {
            fields[3].push_back(T);
            fields[4].push_back(rho*props.R*T);
            fields[5].push_back(mach);
        }
    }

    out << "<CellData Scalars=\"rho\">\n";
    for (int k = 0; k < nField; ++k)
    {
        out << "<DataArray type=\"Float64\" Name=\"" << names[k]
            << "\" format=\"ascii\">\n";
        for (const Real value : fields[k]) out << value << '\n';
        out << "</DataArray>\n";
    }
    out << "</CellData>\n";
    out << "</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";

    if (PetscGlobalRank == 0)
    {
        const std::string pvtuFile = stem + ".pvtu";
        std::ofstream pv(pvtuFile);
        PetscCheck
        (
            pv.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
            "cannot open PVTU file '%s'", pvtuFile.c_str()
        );

        const std::string base = fs::path(stem).filename().string();
        pv << "<?xml version=\"1.0\"?>\n";
        pv << "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" "
              "byte_order=\"LittleEndian\">\n";
        pv << "<PUnstructuredGrid GhostLevel=\"0\">\n";
        pv << "<PPoints>\n<PDataArray type=\"Float64\" "
              "NumberOfComponents=\"3\"/>\n</PPoints>\n";
        pv << "<PCellData>\n";
        for (int k = 0; k < nField; ++k)
        {
            pv << "<PDataArray type=\"Float64\" Name=\"" << names[k]
               << "\"/>\n";
        }
        pv << "</PCellData>\n";
        for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
        {
            pv << "<Piece Source=\"" << base << "_rank" << r
               << ".vtu\"/>\n";
        }
        pv << "</PUnstructuredGrid>\n</VTKFile>\n";

        LOG
        (
            0, "[io] wrote '%s' (%d pieces, open the .pvtu in ParaView)",
            pvtuFile.c_str(), static_cast<int>(PetscGlobalSize)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::writeRestart(const std::string& filename)
{
    namespace fs = std::filesystem;

    //- PETSc binary restart is serial-only.  A multi-rank run that has already
    //- reached endTime must not abort while writing an optional file: skip it
    //- with a loud message instead (the snapshots carry the full state).
    if (PetscGlobalSize > 1)
    {
        LOG
        (
            0, "[io] restart.write skipped: PETSc binary restart is "
            "serial-only (run with -np 1 to produce '%s')",
            filename.c_str()
        );
        return PETSC_SUCCESS;
    }

    const fs::path path(filename);
    if (path.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
    }

    std::ofstream out(filename, std::ios::binary);
    PetscCheck
    (
        out.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open restart file '%s'", filename.c_str()
    );

    //- Format v3: magic guards against reading an older layout.  Particles are
    //- plain Eq.(73)-(75) parcels (no emission-state byte since v3).
    const std::int32_t magic = 0x55474b59;
    const std::int64_t  nc = mesh.nCells;
    const std::int64_t  np = cloud.count();
    const std::int64_t  st = step;
    const double t = time;

    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&nc), sizeof(nc));
    out.write(reinterpret_cast<const char*>(&np), sizeof(np));
    out.write(reinterpret_cast<const char*>(&st), sizeof(st));
    out.write(reinterpret_cast<const char*>(&t), sizeof(t));

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        const double a[5] = {tot[c].rho, tot[c].rhoU.x, tot[c].rhoU.y,
                             tot[c].rhoU.z, tot[c].rhoE};
        const double b[5] = {wave[c].rho, wave[c].rhoU.x, wave[c].rhoU.y,
                             wave[c].rhoU.z, wave[c].rhoE};
        out.write(reinterpret_cast<const char*>(a), sizeof(a));
        out.write(reinterpret_cast<const char*>(b), sizeof(b));
    }

    for (std::size_t i = 0; i < cloud.alive.size(); ++i)
    {
        if (!cloud.alive[i]) continue;
        const double a[8] = {cloud.x[i], cloud.y[i], cloud.z[i],
                             cloud.vx[i], cloud.vy[i], cloud.vz[i],
                             cloud.ei[i], cloud.mass[i]};
        const std::int64_t ci = cloud.cell[i];
        const std::int64_t key = cloud.RNGKey[i];
        out.write(reinterpret_cast<const char*>(a), sizeof(a));
        out.write(reinterpret_cast<const char*>(&ci), sizeof(ci));
        out.write(reinterpret_cast<const char*>(&key), sizeof(key));
    }

    LOG
    (
        0, "[io] wrote restart '%s' (step %d, t=%.6e, %d parcels)",
        filename.c_str(), static_cast<int>(step), static_cast<double>(time),
        static_cast<int>(cloud.count())
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Solver::readRestart(const std::string& filename)
{
    PetscCheck
    (
        PetscGlobalSize == 1, mesh.comm, PETSC_ERR_SUP,
        "binary restart is serial-only"
    );

    std::ifstream in(filename, std::ios::binary);
    PetscCheck
    (
        in.good(), mesh.comm, PETSC_ERR_FILE_OPEN,
        "cannot open restart file '%s'", filename.c_str()
    );

    std::int32_t magic = 0;
    std::int64_t nc = 0, np = 0, st = 0;
    double t = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&nc), sizeof(nc));
    in.read(reinterpret_cast<char*>(&np), sizeof(np));
    in.read(reinterpret_cast<char*>(&st), sizeof(st));
    in.read(reinterpret_cast<char*>(&t), sizeof(t));

    PetscCheck
    (
        magic == 0x55474b59, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "'%s' is not a format-v3 WPD restart (older particle layouts are "
        "incompatible with Eq.(73)-(75))", filename.c_str()
    );
    PetscCheck
    (
        nc == mesh.nCells, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "restart cell count %d does not match the mesh %d",
        static_cast<int>(nc), static_cast<int>(mesh.nCells)
    );
    PetscCheck
    (
        np >= 0 && np <= 1000000000LL, mesh.comm, PETSC_ERR_FILE_UNEXPECTED,
        "invalid restart particle count %d", static_cast<int>(np)
    );

    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        double a[5], b[5];
        in.read(reinterpret_cast<char*>(a), sizeof(a));
        in.read(reinterpret_cast<char*>(b), sizeof(b));
        tot[c] = Cons(a[0], Vec3(a[1], a[2], a[3]), a[4]);
        wave[c] = Cons(b[0], Vec3(b[1], b[2], b[3]), b[4]);
    }

    const std::size_t n = static_cast<std::size_t>(np);
    cloud.x.resize(n);      cloud.y.resize(n);     cloud.z.resize(n);
    cloud.vx.resize(n);     cloud.vy.resize(n);    cloud.vz.resize(n);
    cloud.ei.resize(n);     cloud.mass.resize(n);
    cloud.cell.resize(n);   cloud.RNGKey.resize(n);
    cloud.alive.assign(n, 1);

    for (std::size_t i = 0; i < n; ++i)
    {
        double a[8];
        std::int64_t ci = 0, key = 0;
        in.read(reinterpret_cast<char*>(a), sizeof(a));
        in.read(reinterpret_cast<char*>(&ci), sizeof(ci));
        in.read(reinterpret_cast<char*>(&key), sizeof(key));

        cloud.x[i] = a[0]; cloud.y[i] = a[1]; cloud.z[i] = a[2];
        cloud.vx[i] = a[3]; cloud.vy[i] = a[4]; cloud.vz[i] = a[5];
        cloud.ei[i] = a[6]; cloud.mass[i] = a[7];
        cloud.cell[i] = static_cast<PetscInt>(ci);
        cloud.RNGKey[i] = static_cast<PetscInt>(key);
    }
    cloud.nAlive = static_cast<PetscInt>(n);

    step = static_cast<PetscInt>(st);
    time = static_cast<Real>(t);
    firstStep = PETSC_FALSE;

    //- WPD: rebuild the horizon weights from the restored state.  The stored
    //- wave book is superseded by the residual wave = tot - wp of Eq.(80).
    PetscCall(updateParticleMoments());
    PetscCall(updateStepContext());
    PetscCall(updateNu());
    PetscCall(computeCellWidths());
    PetscCall(computeHorizon());
    PetscCall(computeParcelResolution());
    PetscCall(updateWaveState());
    PetscCall(updateGradients());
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
