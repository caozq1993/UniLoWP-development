#include "channels/waveChannel.H"

#include "physics/flux.H"
#include "physics/kineticModel.H"
#include "core/logging.H"
#include "numerics/faceState.H"
#include "physics/wallProps.H"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace wpd
{

namespace
{

//- A face flux may chain through several faces before it starves a cell;
//- four sweeps of the donor cap is the measured convergence point.
constexpr PetscInt kMaxLimiterSweeps = 4;

}

WaveChannel::WaveChannel
(
    Mesh&                 meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BcSet&          bcsIn,
    const Reconstruction& reconIn,
    const StepDerived&    derivedIn,
    ConservedState&       stateIn,
    ParticleCloud&        cloudIn,
    BoundaryLedger&       ledgerIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn),
    bcs(bcsIn),
    recon(reconIn),
    derived(derivedIn),
    state(stateIn),
    cloud(cloudIn),
    ledger(ledgerIn),
    nd(meshIn.dim),
    wallSolve(meshIn, propsIn, gasIn, bcsIn, derivedIn, stateIn)
{}

void WaveChannel::reserve(const PetscInt nFaces)
{
    if (static_cast<PetscInt>(buf.faceMass.size()) == nFaces) return;
    buf.faceMass.assign(nFaces, Real(0));
    buf.faceEnergy.assign(nFaces, Real(0));
    buf.faceMom.assign(nFaces, Vec3(0, 0, 0));
    buf.wallCorrMom.assign(nFaces, Vec3(0, 0, 0));
    buf.wallCorrEnergy.assign(nFaces, Real(0));
    buf.wallRhoF.assign(nFaces, Real(0));
    buf.wallTF.assign(nFaces, Real(0));
    buf.thetaF.assign(nFaces, Real(1));
    buf.fm.assign(nFaces, Real(0));
    buf.fe.assign(nFaces, Real(0));
    buf.fpv.assign(nFaces, Vec3(0, 0, 0));
    buf.cap.assign(mesh.nCells, Real(1));
}

void WaveChannel::initializeWallDiagnostics()
{
    //- Wall-flux time averaging: skip the start-up transient.  With
    //- props.wallAverage off the accumulators are never used and every wall
    //- snapshot carries the instantaneous value of that step.
    //- wallDiag holds wall faces only and is rebuilt by every computeFlux(),
    //- so it starts empty: sizing it to nFaces here wrote a zero-filled
    //- "wall" snapshot at step 0.
    wallDiag.clear();
    wallAccum.assign(mesh.nFaces, WallProps::Data());
    wallAccumW.assign(mesh.nFaces, Real(0));
    //- thetaF defaults to 1 because a face that never reaches the limiter is
    //- unreduced; the ACCUMULATOR must start from zero, otherwise the mean
    //- carries the initial 1 and reports 1/window (~126) instead of ~1.
    for (WallProps::Data& a : wallAccum) a.thetaF = 0;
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
}

PetscErrorCode WaveChannel::computeFlux
(
    const Real     dt,
    const PetscInt step,
    const Real     time
)
{
    const PetscInt nf = mesh.nFaces;

    const Vec3 planeNormal(0, 0, 1);
      //- Tangential derivatives come from the RECONSTRUCTED slopes
      //- (Eq.53-54), not from a cell Green-Gauss gradient; see reconstruction.C.

    for (Cons& w : state.increment) w = Cons();

    reserve(nf);

    //- F_W of every face, kept for the positivity factor below.
    std::vector<Real>& faceMass   = buf.faceMass;
    std::vector<Real>& faceEnergy = buf.faceEnergy;
    std::vector<Vec3>& faceMom    = buf.faceMom;
    //- One-sided face-value correction of the particle channel, wall faces
    //- only (docs/WALL_PARTICLE_ONESIDED_CORRECTION.md).  It is part of the
    //- particle half of the wall flux, so it enters the ledger with F_P.
    std::vector<Vec3>& wallCorrMom    = buf.wallCorrMom;
    std::vector<Real>& wallCorrEnergy = buf.wallCorrEnergy;
    //- Ghost (imposed) wall state, recorded for the wall diagnostics.
    std::vector<Real>& wallRhoF = buf.wallRhoF;
    std::vector<Real>& wallTF   = buf.wallTF;

    std::fill(faceMass.begin(), faceMass.end(), Real(0));
    std::fill(faceEnergy.begin(), faceEnergy.end(), Real(0));
    std::fill(faceMom.begin(), faceMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrMom.begin(), wallCorrMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrEnergy.begin(), wallCorrEnergy.end(), Real(0));
    std::fill(wallRhoF.begin(), wallRhoF.end(), Real(0));
    std::fill(wallTF.begin(), wallTF.end(), Real(0));

    auto clean = [&](Cons& W) { sanitiseFace(W, gas); };

    //- Primitive temperature window of the flux evaluation.  A face state
    //- outside [Tlo,Thi] is not a resolved reconstruction of a live cell: it
    //- is a quotient of numerically dead numbers or a transient energy spike.
    //- The window is wide enough for the strongest validated shock
    //- (Tstag/Tref ~ 7 at Ma = 5) and caps only the flux, never the update.
    const Real TrefFlux = std::max(props.Tref, Real(1));
    const Real Tlo = 1.0e-2*TrefFlux;
    const Real Thi = 1.0e2*TrefFlux;
    auto clampT = [&](Cons& W)
    {
        if (!(W.rho > rhoFloorFlux)) return;
        const Real eKin = 0.5*magSqr(W.rhoU)/W.rho;
        const Real T = (gas.gamma() - 1.0)*(W.rhoE - eKin)/(W.rho*gas.R);
        if (!std::isfinite(T) || (T >= Tlo && T <= Thi)) return;
        const Real Tc = std::min(std::max(T, Tlo), Thi);
        W.rhoE = eKin + W.rho*0.5*gas.nDOF*gas.R*Tc;
    };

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

        const bool liveO  = !derived.isVacuum(state, o);
        const bool liveNb = !derived.isVacuum(state, nb);

        Cons totL = recon.faceState(state.total, true,  o, f, e);
        Cons totR = recon.faceState(state.total, false, nb, f, e);
        clean(totL); clean(totR);

        //- An EMPTY side must not contribute to the interface at all: its
        //- reconstructed state is a quotient of dead numbers.  Zeroing it
        //- makes interfaceState() see a one-sided half-space, and the A1
        //- group below is switched off, so F = A0 F(G0) + F_P only.
        if (!liveO)  totL = Cons();
        if (!liveNb) totR = Cons();
        if (liveO)  clampT(totL);
        if (liveNb) clampT(totR);

        //- A1 group (paper Eq.54, 59, 61-63): the interface normal derivative
        //- is an equivalent DISCRETE form of d_x U0 in Eq.(54), built from the
        //- average of the two reconstructed limited Eq.(64) slopes: with
        //- totL = cellO + h/2 s_o and totR = cellN - h/2 s_n the average slope
        //- is ((totL - cellO) + (cellN - totR))/h.  A GAS-EMPTY interface has
        //- no two-sided derivative: the one-sided formula would divide the
        //- live state by the EMPTY one, so the A1 group is left at zero.
        FaceGrad fgrad;
        if (liveO && liveNb)
        {
            const Real hN = mag(mesh.cellCenter[nb] - mesh.cellCenter[o]);
            PetscCheck(hN > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate cell-centre distance at face %d",
                       static_cast<int>(f));
            const Real invH = 1.0/hN;

            Cons cellO = state.total[o];
            cellO.rhoU = localise(state.total[o].rhoU, e, nd);
            Cons cellN = state.total[nb];
            cellN.rhoU = localise(state.total[nb].rhoU, e, nd);

            FaceGradCons gc;
            gc.drho  = ((totL.rho  - cellO.rho)  + (cellN.rho  - totR.rho ))*invH;
            gc.drhoE = ((totL.rhoE - cellO.rhoE) + (cellN.rhoE - totR.rhoE))*invH;
            for (PetscInt a = 0; a < nd; ++a)
            {
                gc.drhoU[a] = ((totL.rhoU[a] - cellO.rhoU[a])
                             + (cellN.rhoU[a] - totR.rhoU[a]))*invH;
            }

            const GksState ifs = interfaceState(0, nd, gas, totL, totR);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
        }

        //- Only a live cell may set the interface relaxation time.  An EMPTY
        //- side has nu = 0 by construction, and averaging it in would halve
        //- tau_face and corrupt the b_t term of the live side.
        const Real nuFace = (liveO && liveNb) ? 0.5*(derived.nu[o] + derived.nu[nb])
                          : (liveO ? derived.nu[o] : (liveNb ? derived.nu[nb] : Real(0)));
        //- Eq.(60): eta_ij = T_ij/tau_ij; T_ij = (TL+TR)/2 is the discrete
        //- interface horizon (the paper leaves T_ij to the discretisation).
        //- A vacuum side must not contribute its own local horizon.
        const Real TL = liveO ? derived.horizon[o] : derived.horizon[nb];
        const Real TR = liveNb ? derived.horizon[nb] : derived.horizon[o];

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

        const FacePack& pk = recon.nbrPacks[f];

        //- Same rule as the interior faces: an EMPTY side contributes
        //- neither a state nor a relaxation time.  pk.cell is what the
        //- neighbour rank classifies, so both ranks take the same decision
        //- and stay bit-identical.
        const bool liveO = !derived.isVacuum(state, o);
        const bool liveG = !derived.isVacuumRho(pk.cell.rho);

        Cons totLocal = recon.faceState(state.total, true, o, f, e);
        clean(totLocal);
        if (!liveO) totLocal = Cons();
        else clampT(totLocal);

        Cons totOther;
        totOther.rho  = pk.tot.rho;
        totOther.rhoU = localise(pk.tot.rhoU, e, nd);  // pack is global momentum
        totOther.rhoE = pk.tot.rhoE;
        clean(totOther);
        if (!liveG) totOther = Cons();
        else clampT(totOther);

        const Cons totL = flip ? totOther : totLocal;
        const Cons totR = flip ? totLocal : totOther;

        //- A1 group: the average of the two reconstructed Eq.(64) slopes,
        //- built from the owner-side and the exchanged neighbour cell state.
        //- Switched off whenever one side is EMPTY (no two-sided derivative).
        FaceGrad fgrad;
        if (liveO && liveG)
        {
            const Real hN = mag(mesh.cellCenter[ghost] - mesh.cellCenter[o]);
            PetscCheck(hN > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate processor-face distance at face %d",
                       static_cast<int>(f));
            const Real invH = 1.0/hN;

            //- The neighbour rank ships its cell-centre state in the face pack
            //- in the global momentum frame.
            Cons cellGhost;
            cellGhost.rho  = pk.cell.rho;
            cellGhost.rhoU = localise(pk.cell.rhoU, e, nd);
            cellGhost.rhoE = pk.cell.rhoE;
            clean(cellGhost);

            Cons cellO = state.total[o];
            cellO.rhoU = localise(state.total[o].rhoU, e, nd);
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
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
        }

        const Real nuGhost = derived.nuOfState(state.total[ghost]);
        //- Same rule as the interior faces: an EMPTY side contributes no
        //- relaxation time.  The decision above already used the exchanged
        //- cell state, so both ranks stay bit-identical.
        const Real nuFace = (liveO && liveG) ? 0.5*(derived.nu[o] + nuGhost)
                          : (liveO ? derived.nu[o] : (liveG ? nuGhost : Real(0)));
        const Real TO = derived.horizon[o];
        const Real TG = derived.horizon[ghost];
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

    //- Wall faces use the same GKS wave flux as every other face; the wall
    //- branch below only changes what the ghost encodes (emitted Maxwellian at
    //- (Uw,Tw), density fixed by zero normal mass flux) and disables the A1/b_t
    //- gradient group on mirror faces.  There is no separate wall correction:
    //- the face value IS the wall value, reconstructed one-sidedly to O(h^2).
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

        //- An EMPTY owner emits no wave flux: eta = 0 gives A0 = A1 = 0, so
        //- the boundary is carried by the parcels alone (inflow split uses
        //- e^{-eta} = 1 for an EMPTY cell).
        const bool liveO = !derived.isVacuum(state, o);

        Cons totL = recon.faceState(state.total, true, o, f, e);
        clean(totL);
        if (!liveO) totL = Cons();
        else clampT(totL);
        Prim primTL;
        consToPrim(totL, gas, primTL);

        //- Ghost closure of the face: a wall emits a Maxwellian at (Uw,Tw)
        //- whose density follows from zero normal mass flux, a mirror face
        //- reflects the interior value, and every other BC imposes its own
        //- state.  On a wall the solve also returns the one-sided correction
        //- of the particle channel (see numerics/wallSolve.H).
        WallFace wf;
        PetscCall(wallSolve.solve(f, primTL, e, wf));
        const Cons& consR = wf.ghost;
        wallRhoF[f]       = wf.rhoGhost;
        wallTF[f]         = wf.Tghost;
        wallCorrMom[f]    = wf.corrMom;
        wallCorrEnergy[f] = wf.corrEnergy;

        //- A1 group at a boundary face: conservative difference between the
        //- ghost (imposed at the face) and the cell centre, mapped to primitive
        //- gradients about the interface state.  The span is d_n, so the
        //- factor is 1.  Skipped when the owner is EMPTY: its state carries no
        //- resolvable derivative.
        FaceGrad fgrad;
        if (liveO)
        {
            const Real invDn = 1.0/wf.dn;
            Cons cellO = state.total[o];
            cellO.rhoU = localise(state.total[o].rhoU, e, nd);

            FaceGradCons gc;
            gc.drho  = (consR.rho  - cellO.rho )*invDn;
            gc.drhoE = (consR.rhoE - cellO.rhoE)*invDn;
            for (PetscInt a = 0; a < nd; ++a)
            {
                gc.drhoU[a] = (consR.rhoU[a] - cellO.rhoU[a])*invDn;
            }

            const GksState ifs = interfaceState(0, nd, gas, totL, consR);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
        }

        const Real nuFace = liveO ? derived.nu[o] : Real(0);
        //- Ghost side: the wave/particle split belongs to the CELL population
        //- (U = U_W + U_P), so the ghost face uses the cell horizon as well;
        //- the ghost's own horizon would break A0 + exp(-eta_cell) = 1 at the
        //- inlet.  An EMPTY owner uses TL = 0, hence eta = 0 and F = 0.
        const Real TL = liveO ? derived.horizon[o] : Real(0);
        const Real TR = TL;
        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, consR, fgrad, wf.bcIsWall,
            TL, TR, nuFace, dt, fluxFace, wf.mirror
        );
        faceMass[f]   = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = fluxFace[1 + nd];
    }

    //- Eq.(51) face ledger: wave and particle contributions are summed on
    //- each face BEFORE the update, so the positivity limiter scales the
    //- total face flux exactly once.  A face factor is used identically by
    //- both sides, which keeps the finite-volume update conservative.
    std::vector<Real>& fm  = buf.fm;
    std::vector<Real>& fe  = buf.fe;
    std::vector<Vec3>& fpv = buf.fpv;
    std::fill(fm.begin(), fm.end(), Real(0));
    std::fill(fe.begin(), fe.end(), Real(0));
    std::fill(fpv.begin(), fpv.end(), Vec3(0, 0, 0));
    //- The particle-side one-sided O(h) correction of the wall flux is always
    //- on: it removes the cell-centre bias that would otherwise make tau_w and
    //- q_w first order (see numerics/wallSolve.C).
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const Real s = dt*mesh.faceArea[f];
        fm[f]  = s*faceMass[f]   + cloud.crossedMass[f];
        fpv[f] = s*faceMom[f]    + cloud.crossedMomentum[f]
               + s*wallCorrMom[f];
        fe[f]  = s*faceEnergy[f] + cloud.crossedEnergy[f]
               + s*wallCorrEnergy[f];
    }

    auto rebuildDw = [&](const std::vector<Real>& thetaF)
    {
        for (Cons& w : state.increment) w = Cons();
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const PetscInt o  = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            const Real s = thetaF[f];
            const Real Vo = mesh.cellVolume[o];

            state.increment[o].rho  -= s*fm[f]/Vo;
            state.increment[o].rhoU -= s*fpv[f]/Vo;
            state.increment[o].rhoE -= s*fe[f]/Vo;

            if (mesh.faceKind[f] == FaceKind::internal)
            {
                const Real Vn = mesh.cellVolume[nb];
                state.increment[nb].rho  += s*fm[f]/Vn;
                state.increment[nb].rhoU += s*fpv[f]/Vn;
                state.increment[nb].rhoE += s*fe[f]/Vn;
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
    std::vector<Real>& cap = buf.cap;
    std::vector<Real>& thetaF = buf.thetaF;
    std::fill(cap.begin(), cap.end(), Real(1));
    std::fill(thetaF.begin(), thetaF.end(), Real(1));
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
            const Real rhoNew = state.total[c].rho + state.increment[c].rho;
            if (rhoNew < 0 && state.increment[c].rho < 0)
            {
                //- rho == 0 must give cap == 0: the cell has no mass to
                //- send out, but it may still receive (the donor factor on
                //- the receiving face is the neighbour's cap, not this one).
                const Real need = (state.total[c].rho > 0)
                    ? (1.0 - 1.0e-4)*state.total[c].rho/(-state.increment[c].rho) : Real(0);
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

        //- fpv/fe already carry the face flux multiplied by dt*A, while the
        //- limiter acts on the UPDATE (thetaF*fm), not on the face value:
        //- dividing by dt*A (not thetaF*dt*A) keeps p_w/tau_w/q_w independent
        //- of the positivity factor.  thetaF is reported as its own column.
        const Real s = dt*mesh.faceArea[f];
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
        WallProps::Data d;
        d.centre = mesh.faceCenter[f];
        d.normal = n;
        d.theta  = std::atan2(d.centre.y, d.centre.x)*180.0/3.14159265358979;
        if (d.theta < 0) d.theta += 360.0;
        d.area   = mesh.faceArea[f];
        //- Diagnostic only: the A0 weight the half-range group would carry at
        //- this face, eta = T_cell/tau_cell of the RESIDENT cell (the split
        //- belongs to the cell population, not to the ghost).  Written to the
        //- wall CSV so the weight the closure needs can be read off.
        d.eta = derived.horizon[o]*derived.nu[o];
        d.a0  = 1.0 - std::exp(-d.eta);
        WallProps::evaluate(Fm, faceMom[f], Fe, faceEnergy[f],
                           n, Uw, d);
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
                WallProps::accumulate(wallAccum[f], d, w);
                wallAccumW[f] += w;
            }
            const Real wAcc = wallAccumW[f];
            if (wAcc > VSMALL_)
            {
                WallProps::mean(d, wallAccum[f], wAcc);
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
        const PatchKind kind = mesh.patches[pk].kind;
        const Real s = thetaF[f]*dt*mesh.faceArea[f];
        ledger.addWave(kind, s*faceMass[f]);
        ledger.addParticle(kind, thetaF[f]*cloud.crossedMass[f]);
    }

    LOG
    (
        2, "[wpd] wave flux Eq.(57): dt=%.6e faces=%d",
        static_cast<double>(dt), static_cast<int>(nf)
    );
    return PETSC_SUCCESS;
}

}
