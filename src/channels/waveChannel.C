#include "channels/waveChannel.H"

#include "physics/flux.H"
#include "physics/kineticModel.H"
#include "core/logging.H"
#include "core/trace.H"
#include "numerics/faceState.H"
#include "physics/wallProps.H"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace wpd
{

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
    buf.fm.assign(nFaces, Real(0));
    buf.fe.assign(nFaces, Real(0));
    buf.fpv.assign(nFaces, Vec3(0, 0, 0));
    cellDrainWave.assign(mesh.nCells, Real(0));
    cellDrainPart.assign(mesh.nCells, Real(0));
}

void WaveChannel::initializeWallDiagnostics()
{
    wallDiag.clear();
    wallAccum.assign(mesh.nFaces, WallProps::Data());
    wallAccumW.assign(mesh.nFaces, Real(0));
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

void WaveChannel::dumpCellFlux(const PetscInt c) const
{
    const Real V = mesh.cellVolume[c];
    for (PetscInt k = 0; k < mesh.faceCount(c); ++k)
    {
        const PetscInt f = mesh.faceAt(c, k);
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real sgn = (o == c) ? Real(1) : ((nb == c) ? Real(-1) : Real(0));
        if (sgn == 0) continue;
        const Real wm = buf.fm[f] - cloud.crossedMass[f];
        const Real we = buf.fe[f] - cloud.crossedEnergy[f];
        const Real pm = cloud.crossedMass[f];
        const Real pe = cloud.crossedEnergy[f];
        std::fprintf
        (
            stderr,
            "   [cell-face] rank=%d cell=%d f=%d o=%d nb=%d kind=%d "
            "A=%.6e | "
            "wm=%.9e we=%.9e pm=%.9e pe=%.9e | "
            "dRho=%.9e dRhoE=%.9e\n",
            static_cast<int>(PetscGlobalRank), static_cast<int>(c),
            static_cast<int>(f), static_cast<int>(o), static_cast<int>(nb),
            static_cast<int>(mesh.faceKind[f]),
            static_cast<double>(mesh.faceArea[f]),
            static_cast<double>(wm), static_cast<double>(we),
            static_cast<double>(pm), static_cast<double>(pe),
            static_cast<double>(-sgn*wm/V),
            static_cast<double>(-sgn*(we + pe)/V)
        );
    }
    std::fflush(stderr);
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
    WPD_TRACE(step, "wave:reset");

    reserve(nf);
    WPD_TRACE(step, "wave:reserve");

    //- F_W of every face, kept for the positivity factor below.
    std::vector<Real>& faceMass   = buf.faceMass;
    std::vector<Real>& faceEnergy = buf.faceEnergy;
    std::vector<Vec3>& faceMom    = buf.faceMom;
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

    //- Face states come from the reconstructor, which degrades to first order
    //- when a linear reconstruction is not realizable; no floor is applied
    //- here.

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

        const bool liveO  = derived.isResolvable(state, o);
        const bool liveNb = derived.isResolvable(state, nb);

        Cons totL = recon.faceState(state.total, true,  o, f, e);
        Cons totR = recon.faceState(state.total, false, nb, f, e);

        if (!liveO)  totL = Cons();
        if (!liveNb) totR = Cons();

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

        const Real nuO = derived.nu[o];
        const Real nuN = derived.nu[nb];
        const Real nuFace = (nuO + nuN > VSMALL_)
            ? 2.0*nuO*nuN/(nuO + nuN) : Real(0);
        //- Cell horizon weights: the owner half space uses the owner cell's
        //- eta, the neighbour half space the neighbour cell's eta.
        //- etaCell = T_c nu_c is the quantity whose complement exp(-etaCell)
        //- is the particle fraction of that cell, so this pairing keeps
        //- A0(etaCell) + exp(-etaCell) = 1 at every face.
        const Real etaCellOwner = derived.eta[o];
        const Real etaCellNeighbour = derived.eta[nb];

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            etaCellOwner, etaCellNeighbour, nuFace, dt, fluxFace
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

        const PetscInt otherRank = recon.procRank[f];
        const bool flip = (static_cast<PetscInt>(PetscGlobalRank) > otherRank);
        const Vec3 nCan = flip ? (-mesh.faceNormal[f]) : mesh.faceNormal[f];

        Vec3 e[3];
        faceFrame(nCan, nd, planeNormal, e);

        const FacePack& pk = recon.nbrPacks[f];

        const bool liveO = derived.isResolvable(state, o);
        const bool liveG = StepDerived::isResolvable(pk.cell);

        Cons totLocal = recon.faceState(state.total, true, o, f, e);
        if (!liveO) totLocal = Cons();

        Cons totOther;
        totOther.rho  = pk.tot.rho;
        totOther.rhoU = localise(pk.tot.rhoU, e, nd);  // pack is global momentum
        totOther.rhoE = pk.tot.rhoE;
        if (!liveG) totOther = Cons();

        const Cons totL = flip ? totOther : totLocal;
        const Cons totR = flip ? totLocal : totOther;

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

        //- The face collision frequency (used for mu_ij and b_t only) is the
        //- harmonic mean in nu; the horizon weights below are per cell.
        const Real nuG = derived.nuOfState(state.total[ghost]);
        const Real nuFace = (derived.nu[o] + nuG > VSMALL_)
            ? 2.0*derived.nu[o]*nuG/(derived.nu[o] + nuG) : Real(0);
        //- The ghost cell cannot be classified locally, but its horizon and
        //- its collision frequency are already rank-identical (both are
        //- functions of the exchanged ghost state), so etaCellGhost is well
        //- defined and equal on the two ranks that share this face.
        const Real etaCellOwner = derived.eta[o];
        const Real etaCellGhost = derived.horizon[ghost]*nuG;
        //- Cell eta of the face's L/R side (not a face average); waveFlux
        //- applies each one to its own half space.
        const Real etaCellL = flip ? etaCellGhost : etaCellOwner;
        const Real etaCellR = flip ? etaCellOwner : etaCellGhost;

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            etaCellL, etaCellR, nuFace, dt, fluxFace
        );

        //- Canonical F points from the lower-rank cell to the higher one; the
        //- local outward flux is +F on the lower rank and -F on the higher one.
        const Real sgn = flip ? Real(-1) : Real(1);
        faceMass[f]   = sgn*fluxFace[0];
        faceMom[f]    = sgn*globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = sgn*fluxFace[1 + nd];
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        const bool liveO = derived.isResolvable(state, o);

        Cons totL = recon.faceState(state.total, true, o, f, e);
        if (!liveO) totL = Cons();
        Prim primTL;
        consToPrim(totL, gas, primTL);

        WallFace wf;
        PetscCall(wallSolve.solve(f, primTL, e, wf));
        const Cons& consR = wf.ghost;
        wallRhoF[f]       = wf.rhoGhost;
        wallTF[f]         = wf.Tghost;
        wallCorrMom[f]    = wf.corrMom;
        wallCorrEnergy[f] = wf.corrEnergy;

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
        const Real etaCellOwner = liveO ? derived.eta[o] : Real(0);
        Real fluxFace[NQMAX] = {};
        //- The ghost state is imposed, so both half spaces use the owner
        //- cell's eta.
        waveFlux
        (
            0, nd, gas, totL, consR, fgrad, wf.bcIsWall,
            etaCellOwner, etaCellOwner, nuFace, dt, fluxFace, wf.mirror
        );
        faceMass[f]   = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = fluxFace[1 + nd];

        const PetscInt pkv = mesh.facePatch[f];
        if (pkv >= 0 && mesh.patches[pkv].kind == PatchKind::vacuum
            && faceMass[f] < 0)
        {
            faceMass[f]   = Real(0);
            faceMom[f]    = Vec3(0, 0, 0);
            faceEnergy[f] = Real(0);
        }
    }

    std::vector<Real>& fm  = buf.fm;
    std::vector<Real>& fe  = buf.fe;
    std::vector<Vec3>& fpv = buf.fpv;
    WPD_TRACE(step, "wave:bcsDone");
    std::fill(fm.begin(), fm.end(), Real(0));
    std::fill(fe.begin(), fe.end(), Real(0));
    std::fill(fpv.begin(), fpv.end(), Vec3(0, 0, 0));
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

    //- Eq.(51): every face applies its wave flux F_W (the parcel part is
    //- already inside crossedMass/Energy/Momentum).  The face flux is never
    //- scaled: a cell that cannot carry the wave term is classified as
    //- particleOnly upstream, where U := P replaces this update.
    for (Cons& w : state.increment) w = Cons();
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real Vo = mesh.cellVolume[o];

        state.increment[o].rho  -= fm[f]/Vo;
        state.increment[o].rhoU -= fpv[f]/Vo;
        state.increment[o].rhoE -= fe[f]/Vo;

        if (mesh.faceKind[f] == FaceKind::internal)
        {
            const Real Vn = mesh.cellVolume[nb];
            state.increment[nb].rho  += fm[f]/Vn;
            state.increment[nb].rhoU += fpv[f]/Vn;
            state.increment[nb].rhoE += fe[f]/Vn;
        }
    }
    WPD_TRACE(step, "wave:rebuildDw");

    if (props.debug >= 2 && step <= 60)
    {
        std::fill(cellDrainWave.begin(), cellDrainWave.end(), Real(0));
        std::fill(cellDrainPart.begin(), cellDrainPart.end(), Real(0));
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const PetscInt o  = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            const Real dw = dt*mesh.faceArea[f]*faceMass[f];
            const Real dp = cloud.crossedMass[f];
            const Real Vo = mesh.cellVolume[o];
            cellDrainWave[o] -= dw/Vo;
            cellDrainPart[o] -= dp/Vo;
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                const Real Vn = mesh.cellVolume[nb];
                cellDrainWave[nb] += dw/Vn;
                cellDrainPart[nb] += dp/Vn;
            }
        }
    }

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

        const Real s = dt*mesh.faceArea[f];
        if (!(s > VSMALL_)) continue;

        const Vec3 Fm = fpv[f]/s;
        const Real Fe = fe[f]/s;
        const Vec3 n  = mesh.faceNormal[f];
        //- Moving wall: q_w is the heat flux in the wall frame, so the work
        //- done by the wall on the gas, U_w.F_m, is removed.
        const Vec3 Uw = mesh.patches[pk].U;

        WallProps::Data d;
        d.centre = mesh.faceCenter[f];
        d.normal = n;
        d.theta  = std::atan2(d.centre.y, d.centre.x)*180.0/3.14159265358979;
        if (d.theta < 0) d.theta += 360.0;
        d.area   = mesh.faceArea[f];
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

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt pk = mesh.facePatch[f];
        if (pk < 0) continue;
        const PatchKind kind = mesh.patches[pk].kind;
        const Real s = dt*mesh.faceArea[f];
        ledger.addWave(kind, s*faceMass[f]);
        //- The parcel crossing is a real ledger entry.
        ledger.addParticle(kind, cloud.crossedMass[f]);
    }

    LOG
    (
        2, "[wpd] wave flux Eq.(57): dt=%.6e faces=%d",
        static_cast<double>(dt), static_cast<int>(nf)
    );
    return PETSC_SUCCESS;
}

}
