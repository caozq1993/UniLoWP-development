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

WaveChannel::WaveChannel
(
    Mesh&                 meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BcSet&          bcsIn,
    Reconstruction&       reconIn,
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
    auditEnabled(propsIn.auditBadCells != PETSC_FALSE),
    wallSolve(meshIn, propsIn, gasIn, bcsIn, reconIn, derivedIn, stateIn)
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
    buf.wallDutDnGhost.assign(nFaces, Real(0));
    buf.wallDutDnGas.assign(nFaces, Real(0));
    buf.wallDTdnGhost.assign(nFaces, Real(0));
    buf.wallDTdnGas.assign(nFaces, Real(0));
    buf.fm.assign(nFaces, Real(0));
    buf.fe.assign(nFaces, Real(0));
    buf.fpv.assign(nFaces, Vec3(0, 0, 0));
    buf.faceTheta.assign(nFaces, Real(1));
    buf.facePos.assign(nFaces, Real(1));
    buf.outWaveMass.assign(mesh.nCells, Real(0));
    buf.outWaveEnergy.assign(mesh.nCells, Real(0));
    buf.outWaveMom.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.outPartMass.assign(mesh.nCells, Real(0));
    buf.outPartEnergy.assign(mesh.nCells, Real(0));
    buf.outPartMom.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.cellTheta.assign(mesh.nCells, Real(1));
    buf.cellPos.assign(mesh.nCells, Real(1));
    if (auditEnabled)
    {
        auditWaveSum.assign(mesh.nCells, Cons());
        auditWallSum.assign(mesh.nCells, Cons());
        auditPartSum.assign(mesh.nCells, Cons());
    }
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

PetscErrorCode WaveChannel::computeFlux
(
    const Real     dt,
    const PetscInt step,
    const Real     time
)
{
    const PetscInt nf = mesh.nFaces;

    nIfStep = 0;
    nBaseBad = 0;
    nWallMassRes = 0;

    const Vec3 planeNormal(0, 0, 1);
    //- Tangential derivatives come from the RECONSTRUCTED LSQ slopes
    //- (Eq.53-54); see reconstruction.C.

    for (Cons& w : state.increment) w = Cons();

    reserve(nf);
    //- F_W of every face, kept for the positivity factor below.
    std::vector<Real>& faceMass   = buf.faceMass;
    std::vector<Real>& faceEnergy = buf.faceEnergy;
    std::vector<Vec3>& faceMom    = buf.faceMom;
    std::vector<Vec3>& wallCorrMom    = buf.wallCorrMom;
    std::vector<Real>& wallCorrEnergy = buf.wallCorrEnergy;
    //- Ghost (imposed) wall state, recorded for the wall diagnostics.
    std::vector<Real>& wallRhoF = buf.wallRhoF;
    std::vector<Real>& wallTF   = buf.wallTF;
    std::vector<Real>& wallDutDnGhost = buf.wallDutDnGhost;
    std::vector<Real>& wallDutDnGas   = buf.wallDutDnGas;
    std::vector<Real>& wallDTdnGhost = buf.wallDTdnGhost;
    std::vector<Real>& wallDTdnGas   = buf.wallDTdnGas;

    std::fill(faceMass.begin(), faceMass.end(), Real(0));
    std::fill(faceEnergy.begin(), faceEnergy.end(), Real(0));
    std::fill(faceMom.begin(), faceMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrMom.begin(), wallCorrMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrEnergy.begin(), wallCorrEnergy.end(), Real(0));
    std::fill(wallRhoF.begin(), wallRhoF.end(), Real(0));
    std::fill(wallTF.begin(), wallTF.end(), Real(0));
    std::fill(wallDutDnGhost.begin(), wallDutDnGhost.end(), Real(0));
    std::fill(wallDutDnGas.begin(), wallDutDnGas.end(), Real(0));
    std::fill(wallDTdnGhost.begin(), wallDTdnGhost.end(), Real(0));
    std::fill(wallDTdnGas.begin(), wallDTdnGas.end(), Real(0));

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

        const bool liveOwner  = derived.isResolvable(state, o);
        const bool liveNeighbor = derived.isResolvable(state, nb);

        Cons totL = recon.faceState(state.total, true,  o, f, e);
        Cons totR = recon.faceState(state.total, false, nb, f, e);

        if (!liveOwner)  totL = Cons();
        if (!liveNeighbor) totR = Cons();

        //- Wave-projection inputs: each side's wave share A0_k scales its own
        //- state (rho, rhoU, rhoE together; U and T are intensives and stay).
        //- The Euler group of waveFlux consumes these with weight 1, so a
        //- vacuum side (A0 -> 0) contributes its parcel noise only at O(A0)
        //- while the continuum side keeps its full emission strength.  The
        //- NS group and the face gradient below still use the FULL states.
        const Real a0Owner    = derived.horizon.A0Cell(static_cast<int>(o));
        const Real a0Neighbor = derived.horizon.A0Cell(static_cast<int>(nb));
        Cons projL = totL;
        projL.rho  *= a0Owner;
        projL.rhoU *= a0Owner;
        projL.rhoE *= a0Owner;
        Cons projR = totR;
        projR.rho  *= a0Neighbor;
        projR.rhoU *= a0Neighbor;
        projR.rhoE *= a0Neighbor;

        FaceGrad fgrad;
        if (liveOwner && liveNeighbor)
        {
            const Vec3 dCell = mesh.cellCenter[nb] - mesh.cellCenter[o];
            //- The compact formula below sums to g . (x_N - x_O), whose
            //- component along the face normal is the normal derivative.
            //- Dividing by the full centre distance would divide by g . t
            //- instead, i.e. it projects the gradient on the centre line.
            //- On a long thin cell that line is nearly tangential to the
            //- face, so the tangential variation would be injected into the
            //- normal NS stress.  Use the normal projection, as the wall
            //- path already does.
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate cell-centre distance at face %d",
                       static_cast<int>(f));
            const Real invLenCellCenters = 1.0/lenNormal;

            Cons cellOwner = state.total[o];
            cellOwner.rhoU = localise(state.total[o].rhoU, e, nd);
            Cons cellNeighbor = state.total[nb];
            cellNeighbor.rhoU = localise(state.total[nb].rhoU, e, nd);

            FaceGradCons gc;
            gc.drho  = ((totL.rho  - cellOwner.rho)  + (cellNeighbor.rho  - totR.rho ))*invLenCellCenters;
            gc.drhoE = ((totL.rhoE - cellOwner.rhoE) + (cellNeighbor.rhoE - totR.rhoE))*invLenCellCenters;
            for (PetscInt a = 0; a < nd; ++a)
            {
                gc.drhoU[a] = ((totL.rhoU[a] - cellOwner.rhoU[a])
                             + (cellNeighbor.rhoU[a] - totR.rhoU[a]))*invLenCellCenters;
            }

            const GksState ifs = interfaceState(0, nd, gas, totL, totR, &nIfStep);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
            applySkewCorrection(fgrad, dCell, e, nd);
        }

        //- Single interface construction: the face eta follows the paper
        //- closure eta_ij = T_ij*nu_ij (tau_ij the arithmetic mean via the
        //- harmonic nu mean) and the face tau comes from the same harmonic
        //- mean of the two collision frequencies.
        const FaceWeights fw = KineticHorizon::internalFace
        (
            derived.horizon.horizonTime(static_cast<int>(o)),
            derived.horizon.horizonTime(static_cast<int>(nb)),
            derived.nu[o], derived.nu[nb]
        );

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            fw, dt, fluxFace, false, &projL, &projR, &nIfStep
        );
        faceMass[f] = fluxFace[0];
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

        const bool liveOwner = derived.isResolvable(state, o);
        const bool liveGhost = StepDerived::isResolvable(pk.cell);

        Cons totLocal = recon.faceState(state.total, true, o, f, e);
        if (!liveOwner) totLocal = Cons();

        Cons totOther;
        totOther.rho  = pk.tot.rho;
        totOther.rhoU = localise(pk.tot.rhoU, e, nd);  // pack is global momentum
        totOther.rhoE = pk.tot.rhoE;
        if (!liveGhost) totOther = Cons();

        //- Wave-projection inputs, as on an internal face: the owner's share
        //- scales the local side, the exchanged neighbour share (from the
        //- face pack) scales the remote side.
        const Real a0Owner = derived.horizon.A0Cell(static_cast<int>(o));
        Cons projLocal = totLocal;
        projLocal.rho  *= a0Owner;
        projLocal.rhoU *= a0Owner;
        projLocal.rhoE *= a0Owner;
        Cons projOther = totOther;
        projOther.rho  *= pk.a0Cell;
        projOther.rhoU *= pk.a0Cell;
        projOther.rhoE *= pk.a0Cell;
        const Cons& projLRef = flip ? projOther : projLocal;
        const Cons& projRRef = flip ? projLocal : projOther;

        const Cons totL = flip ? totOther : totLocal;
        const Cons totR = flip ? totLocal : totOther;

        FaceGrad fgrad;
        if (liveOwner && liveGhost)
        {
            const Vec3 dCell = mesh.cellCenter[ghost] - mesh.cellCenter[o];
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate processor-face distance at face %d",
                       static_cast<int>(f));
            const Real invLenCellCenters = 1.0/lenNormal;

            //- The neighbour rank ships its cell-centre state in the face pack
            //- in the global momentum frame.
            Cons cellGhost;
            cellGhost.rho  = pk.cell.rho;
            cellGhost.rhoU = localise(pk.cell.rhoU, e, nd);
            cellGhost.rhoE = pk.cell.rhoE;

            Cons cellOwner = state.total[o];
            cellOwner.rhoU = localise(state.total[o].rhoU, e, nd);
            const Cons cellL = flip ? cellGhost : cellOwner;
            const Cons cellR = flip ? cellOwner : cellGhost;

            FaceGradCons gc;
            gc.drho  = ((totL.rho  - cellL.rho)  + (cellR.rho  - totR.rho ))*invLenCellCenters;
            gc.drhoE = ((totL.rhoE - cellL.rhoE) + (cellR.rhoE - totR.rhoE))*invLenCellCenters;
            for (PetscInt a = 0; a < nd; ++a)
            {
                gc.drhoU[a] = ((totL.rhoU[a] - cellL.rhoU[a])
                             + (cellR.rhoU[a] - totR.rhoU[a]))*invLenCellCenters;
            }

            const GksState ifs = interfaceState(0, nd, gas, totL, totR, &nIfStep);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
            applySkewCorrection(fgrad, dCell, e, nd);
        }

        //- The owner's horizon time, eta and nu arrive in the face pack: a
        //- ghost cell cannot recompute them, because its local face set is
        //- truncated.  The face weights follow the same paper closure as an
        //- internal face.
        const Real nuG = pk.nu;
        const Real tOwner = derived.horizon.horizonTime(static_cast<int>(o));
        const FaceWeights fw = KineticHorizon::internalFace
        (
            flip ? pk.Tcell : tOwner,
            flip ? tOwner  : pk.Tcell,
            flip ? nuG : derived.nu[o],
            flip ? derived.nu[o] : nuG
        );

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, fgrad, false,
            fw, dt, fluxFace, false, &projLRef, &projRRef, &nIfStep
        );

        //- Canonical F points from the lower-rank cell to the higher one; the
        //- local outward flux is +F on the lower rank and -F on the higher one.
        const Real sgn = flip ? Real(-1) : Real(1);
        faceMass[f]   = sgn*fluxFace[0];
        faceMom[f]    = sgn*globalMomentumFlux(fluxFace, e, nd);
        faceEnergy[f] = sgn*fluxFace[1 + nd];
    }

    //- Characteristic-ray diagnostics of the isothermal-wall closure.
    PetscInt nRayFallback = 0;
    PetscInt nRayInvalid  = 0;

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        const bool liveOwner = derived.isResolvable(state, o);

        Cons totL = recon.faceState(state.total, true, o, f, e);
        if (!liveOwner) totL = Cons();
        Prim primTL;
        consToPrim(totL, gas, primTL);

        WallFace wf;
        PetscCall(wallSolve.solve(f, primTL, e, wf));
        const Cons& consR = wf.ghost;
        wallRhoF[f]       = wf.rhoGhost;
        wallTF[f]         = wf.Tghost;
        wallCorrMom[f]    = wf.corrMom;
        wallCorrEnergy[f] = wf.corrEnergy;

        //- The A1 group uses the imposed ghost derivative.  The gas-side
        //- one-sided slope is recorded below for diagnosis only: at eta ~ O(1)
        //- the wall-adjacent cell can contain an extremum (Couette: u
        //- overshoots Uw and T has a minimum), so that slope flips sign and
        //- must not feed the closure.
        Cons cellOwner = state.total[o];
        cellOwner.rhoU = localise(state.total[o].rhoU, e, nd);
        Prim pCell;
        consToPrim(cellOwner, gas, pCell);

        PetscInt nbIn = -1;
        Real bestC = -0.2;
        Real lenPerp = 0;
        const PetscInt nfCell = mesh.faceCount(o);
        for (PetscInt j = 0; j < nfCell; ++j)
        {
            const PetscInt fk = mesh.faceAt(o, j);
            if (fk == f) continue;
            const PetscInt on = mesh.otherCell(o, fk);
            if (on < 0) continue;
            const Vec3 d = mesh.cellCenter[on] - mesh.cellCenter[o];
            const Real L = mag(d);
            if (!(L > VSMALL_)) continue;
            const Real c = (d & e[0])/L;
            if (c < bestC)
            {
                bestC  = c;
                nbIn   = on;
                lenPerp = -(d & e[0]);
            }
        }

        bool haveIn = false;
        Cons cellIn;
        if (nbIn >= 0 && lenPerp > VSMALL_)
        {
            cellIn = state.total[nbIn];
            cellIn.rhoU = localise(state.total[nbIn].rhoU, e, nd);
            haveIn = true;
        }

        const Real invDn = 1.0/wf.dn;
        FaceGradCons gc;
        gc.drho  = (consR.rho  - cellOwner.rho )*invDn;
        gc.drhoE = (consR.rhoE - cellOwner.rhoE)*invDn;
        for (PetscInt a = 0; a < nd; ++a)
        {
            gc.drhoU[a] = (consR.rhoU[a] - cellOwner.rhoU[a])*invDn;
        }

        FaceGrad fgrad;
        GksState ifs;
        if (liveOwner)
        {
            ifs = interfaceState(0, nd, gas, totL, consR, &nIfStep);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, fgrad);
            const FaceTanGrad& tg = recon.faceTangentialGrad(f);
            fillTangentialGrad(fgrad, tg, e, nd);
        }

        //- Tier 0: record both A1 gradient inputs.  Ghost is the one used
        //- by the closure above; gas is the one-sided inner-neighbour slope,
        //- kept in the CSV to expose its sign reversal at eta ~ O(1).
        if (liveOwner)
        {
            const Real utCell = cellOwner.rhoU[1]/cellOwner.rho;
            const Real utGhost = (consR.rho > 0)
                               ? consR.rhoU[1]/consR.rho : Real(0);
            wallDutDnGhost[f] = (utGhost - utCell)*invDn;
            wallDTdnGhost[f]  = (wallTF[f] - pCell.T)*invDn;
            if (haveIn)
            {
                Prim pIn;
                consToPrim(cellIn, gas, pIn);
                const Real utIn = (cellIn.rho > 0)
                                ? cellIn.rhoU[1]/cellIn.rho : Real(0);
                wallDutDnGas[f] = (utCell - utIn)/lenPerp;
                wallDTdnGas[f] = (pCell.T - pIn.T)/lenPerp;
            }
            else
            {
                wallDutDnGas[f] = wallDutDnGhost[f];
                wallDTdnGas[f]  = wallDTdnGhost[f];
            }
        }
        //- Wall rule: no exterior fluid cell exists, so the owner cell
        //- supplies eta and nu of the face.
        const FaceWeights fw = liveOwner
            ? KineticHorizon::wallFace
              (
                  derived.horizon.etaCell(static_cast<int>(o)),
                  derived.nu[o]
              )
            : FaceWeights{};
        const PetscInt pkv = mesh.facePatch[f];

        //- The isothermal wall uses the half-space characteristic wave flux
        //- (numerics/wallSolve.C) instead of the ghost-jump closure.  Its K0
        //- integral contains the spatial equilibrium-target variation.  Add
        //- only the two pieces absent from that pure-Maxwellian, G_t = 0 ray
        //- target: the wall time-derivative moment and the Shakhov heat flux.
        //- Adding all of A1*fluxVisc here would count the spatial NS part twice.
        if (pkv >= 0 && mesh.patches[pkv].kind == PatchKind::isothermalWall)
        {
            PetscCall(wallSolve.characteristicWaveFlux(f, primTL, e, wf));
            faceMass[f]   = wf.waveMass;
            faceMom[f]    = wf.waveMom;
            faceEnergy[f] = wf.waveEnergy;
            nRayFallback += wf.rayFallback;
            nRayInvalid  += wf.rayInvalid;

            if (liveOwner)
            {
                Real normalMom = 0, energy = 0;
                characteristicWallCorrection
                (
                    nd, gas, ifs, fgrad, fw, dt, normalMom, energy
                );
                faceMom[f]    += normalMom*e[0];
                faceEnergy[f] += energy;
            }
        }
        else
        {
            Real fluxFace[NQMAX] = {};
            //- The ghost state is imposed, so both half spaces use the owner
            //- cell's face weights.
            waveFlux
            (
                0, nd, gas, totL, consR, fgrad, wf.bcIsWall,
                fw, dt, fluxFace, wf.mirror, nullptr, nullptr, &nIfStep
            );
            faceMass[f]   = fluxFace[0];
            faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
            faceEnergy[f] = fluxFace[1 + nd];
        }
        if (pkv >= 0 && mesh.patches[pkv].kind == PatchKind::vacuum
            && faceMass[f] < 0)
        {
            faceMass[f]   = Real(0);
            faceMom[f]    = Vec3(0, 0, 0);
            faceEnergy[f] = Real(0);
        }
    }

    if (nRayFallback > 0 || nRayInvalid > 0)
    {
        LOG(2, "[wall] characteristic rays: fallback=%d invalid=%d",
            static_cast<int>(nRayFallback), static_cast<int>(nRayInvalid));
    }    //- B3: mass limiter of the wave flux.  The wave outflow of a cell may not
    //- exceed the mass it actually holds after the parcels of this step have
    //- left; otherwise a strong expansion or a near-vacuum interface can drive
    //- rho negative.  The parcel crossing is exact and is booked against the
    //- same budget, so only the wave part is scaled.  theta is derived per
    //- cell from local data, exchanged for the ghost cells, and applied per
    //- face with the DONOR cell's factor (the receiving cell is never
    //- throttled, which keeps a vacuum interface open).
    nThetaLimited = 0;
    nEnergyBacktrack = 0;
    nThetaFaces = 0;
    {
        const PetscInt nc = mesh.nCells;
        std::vector<Real>& outWM = buf.outWaveMass;
        std::vector<Real>& outWE = buf.outWaveEnergy;
        std::vector<Vec3>& outWV = buf.outWaveMom;
        std::vector<Real>& outPM = buf.outPartMass;
        std::vector<Real>& outPE = buf.outPartEnergy;
        std::vector<Vec3>& outPV = buf.outPartMom;
        std::vector<Real>& ctheta = buf.cellTheta;

        std::fill(outWM.begin(), outWM.end(), Real(0));
        std::fill(outWE.begin(), outWE.end(), Real(0));
        std::fill(outWV.begin(), outWV.end(), Vec3(0, 0, 0));
        std::fill(outPM.begin(), outPM.end(), Real(0));
        std::fill(outPE.begin(), outPE.end(), Real(0));
        std::fill(outPV.begin(), outPV.end(), Vec3(0, 0, 0));
        std::fill(ctheta.begin(), ctheta.end(), Real(1));

        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const PetscInt o = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            const bool twoSided = (mesh.faceKind[f] == FaceKind::internal
                                || mesh.faceKind[f] == FaceKind::processor);
            const Real s = dt*mesh.faceArea[f];

            const Real wm = s*faceMass[f];
            const Real we = s*faceEnergy[f];
            const Vec3 wv = s*faceMom[f];
            const Real pm = cloud.crossedMass[f];
            const Real pe = cloud.crossedEnergy[f];
            const Vec3 pv = cloud.crossedMomentum[f];

            if (wm > 0)
            {
                outWM[o] += wm; outWE[o] += we; outWV[o] += wv;
            }
            else if (wm < 0 && twoSided)
            {
                outWM[nb] -= wm; outWE[nb] -= we; outWV[nb] -= wv;
            }
            if (pm > 0)
            {
                outPM[o] += pm; outPE[o] += pe; outPV[o] += pv;
            }
            else if (pm < 0 && twoSided)
            {
                outPM[nb] -= pm; outPE[nb] -= pe; outPV[nb] -= pv;
            }
        }

        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Cons& w = state.total[c];
            const Real V = mesh.cellVolume[c];
            const Real rhoV = w.rho*V;
            const Real budget = std::max(Real(0), rhoV - outPM[c]);

            Real th = 1.0;
            if (outWM[c] > budget)
            {
                th = (outWM[c] > VSMALL_) ? budget/outWM[c] : Real(0);
            }

            //- Energy backtracking.  Inflows are ignored, which is the
            //- worst case: a realizable influx can only raise eInt.
            Real thTry = th;
            bool ok = !(outWM[c] > 0);
            for (int it = 0; it < 6; ++it)
            {
                const Real rhoN = (rhoV - thTry*outWM[c] - outPM[c])/V;
                if (rhoN > 0)
                {
                    const Vec3 momN =
                        (w.rhoU*V - thTry*outWV[c] - outPV[c])/V;
                    const Real EN =
                        (w.rhoE*V - thTry*outWE[c] - outPE[c])/V;
                    const Real eInt = EN - 0.5*magSqr(momN)/rhoN;
                    if (eInt > 0) { ok = true; break; }
                }
                thTry *= 0.5;
            }
            if (!ok) thTry = Real(0);
            if (thTry < th) ++nEnergyBacktrack;
            if (thTry < 1.0) ++nThetaLimited;
            ctheta[c] = thTry;
        }

        PetscCall(recon.exchangeTheta(ctheta));
    }

    //- B4: symmetric positivity factor.  The wave increment is the
    //- A0(etaFace)-weighted equilibrium flux plus the A1(etaFace) Navier-Stokes
    //- and b_t groups of one interface state; that combination is not the flux
    //- of a single realizable state, so a cell whose neighbour has a much
    //- larger etaFace can receive a momentum-heavy increment that leaves
    //- eInt < 0.  The admissible set
    //-     G = { (rho, m, E) : rho > 0, E - |m|^2/(2 rho) > 0 }
    //- is convex (Zhang & Shu, JCP 229 (2010), Lemma 2.1).  Along the affine
    //- path U(beta) = U(0) + beta*dU_wave the admissible beta therefore form
    //- an interval [0, beta*].  If the unlimited update leaves G, Q(beta) =
    //- E(beta) rho(beta) - |m(beta)|^2/2 has a positive root by the
    //- intermediate value theorem, and the root is found exactly.  One
    //- factor per face (the minimum of the two sides) keeps mass, momentum
    //- and energy conservative, unlike a cell-local rescaling.
    nPosLimited = 0;
    nPosFaces = 0;
    {
        const PetscInt nc = mesh.nCells;
        std::vector<Real>& outWM = buf.outWaveMass;
        std::vector<Real>& outWE = buf.outWaveEnergy;
        std::vector<Vec3>& outWV = buf.outWaveMom;
        //- Written by the boundary completion below, hence not const.
        std::vector<Real>& outPM = buf.outPartMass;
        std::vector<Real>& outPE = buf.outPartEnergy;
        std::vector<Vec3>& outPV = buf.outPartMom;
        std::vector<Real>& cpos = buf.cellPos;
        std::vector<Real>& fpos = buf.facePos;

        std::fill(cpos.begin(), cpos.end(), Real(1));
        std::fill(fpos.begin(), fpos.end(), Real(1));

        //- Complete the parcel bookkeeping on single-sided boundary faces.
        //- The B3 pass booked only the escape part (crossedMass > 0); the
        //- wall impulses (crossedMass = 0 with nonzero momentum/energy) and
        //- inflowing parcels were skipped.  The positivity base state must
        //- see the full signed parcel flux.  Parcels themselves are never
        //- scaled by the factor below: the base state is simply made exact.
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] != FaceKind::boundary) continue;
            const PetscInt o = mesh.faceOwner[f];
            if (!mesh.owned(o)) continue;
            const Real sb = dt*mesh.faceArea[f];
            const Real pm = sb*cloud.crossedMass[f];
            if (pm > 0) continue;   //- already booked by the B3 pass
            outPM[o] += pm;
            outPE[o] += sb*cloud.crossedEnergy[f];
            outPV[o] += sb*cloud.crossedMomentum[f];
        }

        //- Vacuum-side exemption.  A cell emptied by the vacuum projection
        //- has Ar <= 0 and therefore cellFactor 0; with the symmetric min
        //- this bolts the shared face shut and blocks the continuum
        //- neighbour from refilling it, which turns the interface into a
        //- one-way valve: inflow from healthy donors keeps its full rate
        //- while the accumulating neighbour cannot push mass back into the
        //- vacuum cell (w22 wall-pressure audit).  A vacuum side has no
        //- outflow of its own to protect, and receiving the wave flux can
        //- only make it non-empty again (the interface state it receives is
        //- realizable by construction), so for internal faces touching a
        //- vacuum side the factor is the non-vacuum side's factor.
        //- Processor faces keep the symmetric min: the remote rank's vacuum
        //- state is not visible here.
        std::vector<char> vacFlag(static_cast<std::size_t>(nc), 0);
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.owned(c)) continue;
            const Real Ar = state.total[c].rho*mesh.cellVolume[c]
                          - buf.outPartMass[c];
            if (!(Ar > 0)) vacFlag[c] = 1;
        }

        //- Smallest factor of the two cells sharing the face; for a
        //- processor face the remote cell comes from the pack exchange.
        auto faceFactor = [&](const PetscInt f,
                              const std::vector<Real>& cfac) -> Real
        {
            const PetscInt o = mesh.faceOwner[f];
            Real ph = cfac[o];
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                const PetscInt nb = mesh.faceNeighbor[f];
                if (!vacFlag[o] && !vacFlag[nb])
                {
                    ph = std::min(ph, cfac[nb]);
                }
                else if (vacFlag[o] && !vacFlag[nb])
                {
                    ph = cfac[nb];
                }
                //- vacFlag[nb] only: ph stays cfac[o].
                //- both vacuum: ph stays cfac[o] (= 0, nothing to move).
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                ph = std::min(ph, recon.nbrPacks[f].pos);
            }
            return ph;
        };

        //- Wave outflow of every cell for the given cell factors.
        auto accumulate = [&](const std::vector<Real>& cfac)
        {
            std::fill(outWM.begin(), outWM.end(), Real(0));
            std::fill(outWE.begin(), outWE.end(), Real(0));
            std::fill(outWV.begin(), outWV.end(), Vec3(0, 0, 0));
            for (PetscInt f = 0; f < nf; ++f)
            {
                if (mesh.faceKind[f] == FaceKind::unused) continue;
                const PetscInt o = mesh.faceOwner[f];
                const PetscInt nb = mesh.faceNeighbor[f];
                const bool twoSided =
                    (mesh.faceKind[f] == FaceKind::internal
                  || mesh.faceKind[f] == FaceKind::processor);
                const Real ph = faceFactor(f, cfac);
                const Real s = dt*mesh.faceArea[f];
                const Real wm = ph*s*faceMass[f];
                const Real we = ph*s*faceEnergy[f];
                const Vec3 wv = ph*s*faceMom[f];
                if (mesh.faceKind[f] == FaceKind::boundary)
                {
                    //- Single-sided: the owner books the full signed flux,
                    //- scaled by its own factor and including the wall
                    //- particle correction (both share the applied th).  A
                    //- wall face (wm = 0) still books its momentum/energy
                    //- exchange, which the realizability quadratic below
                    //- must see.
                    outWM[o] += wm;
                    outWE[o] += we + ph*s*wallCorrEnergy[f];
                    outWV[o] += wv + ph*s*wallCorrMom[f];
                }
                else if (wm > 0)
                {
                    outWM[o] += wm; outWE[o] += we; outWV[o] += wv;
                }
                else if (wm < 0 && twoSided)
                {
                    outWM[nb] -= wm; outWE[nb] -= we; outWV[nb] -= wv;
                }
            }
        };

        //- Largest beta in [0,1] that keeps
        //-     Q(beta) = (AE + beta*BE)(Ar + beta*Br) - |Am + beta*Bm|^2/2
        //- positive, with the state after the parcel update as beta = 0.
        auto cellFactor = [&](const PetscInt c) -> Real
        {
            const Cons& w = state.total[c];
            const Real V = mesh.cellVolume[c];
            const Real Ar = w.rho*V - outPM[c];
            const Real AE = w.rhoE*V - outPE[c];
            const Vec3 Am = w.rhoU*V - outPV[c];
            if (!(Ar > 0)) return Real(0);
            const Real c0 = AE*Ar - 0.5*magSqr(Am);

            const Real Br = -outWM[c];
            const Real BE = -outWE[c];
            const Vec3 Bm = -outWV[c];
            const Real bq = AE*Br + Ar*BE - (Am & Bm);
            const Real aq = BE*Br - 0.5*magSqr(Bm);

            //- Broken base (c0 <= 0 with positive mass): the parcels and the
            //- wall exchange have already left the base outside the
            //- realizable set, so no beta can "preserve" it.  Returning 0
            //- here cuts the cell's wave transport for the step while the
            //- parcels keep arriving, which starves wall-adjacent cells into
            //- a cold-dense drift (w22 thruster rerun).  The wave flux is
            //- built from realizable interface states and typically repairs
            //- such a base, so pick the beta in [0,1] that MAXIMIZES Q; what
            //- remains broken after the full update is caught by the audited
            //- posFallback of applyIncrement.
            if (!(c0 > 0))
            {
                Real best  = 0.0;
                Real qBest = c0;    //- Q(0)
                const Real q1 = c0 + bq + aq;    //- Q(1)
                if (q1 > qBest) { qBest = q1; best = 1.0; }
                if (aq < 0)
                {
                    const Real bv = std::min
                    (
                        std::max(-0.5*bq/aq, Real(0)), Real(1)
                    );
                    const Real qv = c0 + bq*bv + aq*bv*bv;
                    if (qv > qBest) { qBest = qv; best = bv; }
                }
                return best;
            }

            Real beta = 1.0;
            if (Br < 0) beta = std::min(beta, Real(0.9)*Ar/(-Br));

            if (std::fabs(aq)
                <= 1.0e-12*(std::fabs(bq) + std::fabs(c0) + VSMALL_))
            {
                if (bq < 0) beta = std::min(beta, Real(0.9)*(-c0/bq));
            }
            else
            {
                const Real disc = bq*bq - 4.0*aq*c0;
                if (disc >= 0)
                {
                    //- Numerically stable quadratic roots.
                    const Real sq = std::sqrt(disc);
                    const Real qr = -0.5*(bq + (bq >= 0 ? sq : -sq));
                    Real r = GREAT_;
                    const Real r1 = qr/aq;
                    if (r1 > 0) r = std::min(r, r1);
                    if (std::fabs(qr) > VSMALL_)
                    {
                        const Real r2 = c0/qr;
                        if (r2 > 0) r = std::min(r, r2);
                    }
                    if (r < GREAT_) beta = std::min(beta, Real(0.9)*r);
                }
                //- disc < 0: no real root and Q(0) > 0, so Q > 0 throughout.
            }

            return std::max(Real(0), std::min(Real(1), beta));
        };

        //- Book the raw (factor-1) wave outflow once so the initial factors
        //- see the COMPLETE fluxes: the B3 pass does not carry the wall
        //- momentum/energy exchange or boundary inflows, and a cell whose
        //- realizability is threatened only by those would otherwise keep
        //- factor 1 and never enter the iteration below.
        accumulate(cpos);   //- cpos is still all ones here

        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.owned(c)) continue;
            //- Base-state defect diagnostic: positive remaining mass whose
            //- energy/momentum combination is not realizable.  Scaling the
            //- wave update cannot repair this (the defect is already in the
            //- base), so count it; applyIncrement reports or repairs it
            //- through its audited fallback paths.
            const Real Vc = mesh.cellVolume[c];
            const Real ArB = state.total[c].rho*Vc - outPM[c];
            const Real AEB = state.total[c].rhoE*Vc - outPE[c];
            const Vec3 AmB = state.total[c].rhoU*Vc - outPV[c];
            if (ArB > 0 && !(AEB*ArB - 0.5*magSqr(AmB) > 0)) ++nBaseBad;
            cpos[c] = cellFactor(c);
        }

        Real loLocal = 1.0;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.owned(c)) loLocal = std::min(loLocal, cpos[c]);
        }
        Real loGlobal = 1.0;
        PetscCallMPI(MPI_Allreduce
        (
            &loLocal, &loGlobal, 1, MPIU_REAL, MPI_MIN, mesh.comm
        ));

        if (loGlobal < 1.0)
        {
            //- Monotone decrease only: factors never grow within a step, so
            //- the iteration terminates; the cap is a hard backstop.
            PetscCall(recon.exchangePos(cpos));
            for (int it = 0; it < 3; ++it)
            {
                accumulate(cpos);
                Real dropLocal = 0;
                for (PetscInt c = 0; c < nc; ++c)
                {
                    if (!mesh.owned(c)) continue;
                    const Real b = cellFactor(c);
                    if (b < cpos[c])
                    {
                        dropLocal = std::max(dropLocal, cpos[c] - b);
                        cpos[c] = b;
                    }
                }
                PetscCall(recon.exchangePos(cpos));
                Real dropGlobal = 0;
                PetscCallMPI(MPI_Allreduce
                (
                    &dropLocal, &dropGlobal, 1, MPIU_REAL, MPI_MAX, mesh.comm
                ));
                if (!(dropGlobal > 1.0e-14)) break;
            }
        }

        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            fpos[f] = faceFactor(f, cpos);
            if (fpos[f] < 1.0) ++nPosFaces;
        }
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.owned(c) && cpos[c] < 1.0) ++nPosLimited;
        }
    }

    std::vector<Real>& fm  = buf.fm;
    std::vector<Real>& fe  = buf.fe;
    std::vector<Vec3>& fpv = buf.fpv;
    std::fill(fm.begin(), fm.end(), Real(0));
    std::fill(fe.begin(), fe.end(), Real(0));
    std::fill(fpv.begin(), fpv.end(), Vec3(0, 0, 0));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real s = dt*mesh.faceArea[f];

        //- Donor-based face factor: only the cell losing wave mass is
        //- throttled; the receiving side keeps its full inflow.
        Real th = 1.0;
        if (faceMass[f] > 0)
        {
            th = buf.cellTheta[o];
        }
        else if (faceMass[f] < 0)
        {
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                th = buf.cellTheta[nb];
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                th = recon.nbrPacks[f].theta;
            }
        }
        buf.faceTheta[f] = th;
        if (th < 1.0) ++nThetaFaces;
        //- B4: the positivity factor is symmetric, so the same value scales
        //- the flux on both sides of the face and the update stays
        //- conservative.
        th = std::min(th, buf.facePos[f]);
        buf.faceTheta[f] = th;

        fm[f]  = th*s*faceMass[f]   + cloud.crossedMass[f];
        fpv[f] = th*(s*faceMom[f] + s*wallCorrMom[f])
               + cloud.crossedMomentum[f];
        fe[f]  = th*(s*faceEnergy[f] + s*wallCorrEnergy[f])
               + cloud.crossedEnergy[f];
    }

    //- Eq.(51): every face applies its wave flux F_W (the parcel part is
    //- already inside crossedMass/Energy/Momentum).  The face flux is never
    //- scaled by a representation switch: the wave channel is inactive only
    //- through the vacuum face mask.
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

        //- Bad-cell audit only: the same increment split by channel.  The
        //- per-face factor th is exactly the one applied above (mass channel;
        //- momentum/energy wall corrections share it).  Pure bookkeeping: no
        //- flux value is modified.
        if (auditEnabled)
        {
            const Real thA = buf.faceTheta[f];
            const Real sA  = dt*mesh.faceArea[f];

            const Real mW  = thA*sA*faceMass[f];
            const Real eW  = thA*sA*faceEnergy[f];
            const Vec3 pW  = thA*sA*faceMom[f];
            const Vec3 pC  = thA*sA*wallCorrMom[f];
            const Real eC  = thA*sA*wallCorrEnergy[f];
            const Real mP  = cloud.crossedMass[f];
            const Real eP  = cloud.crossedEnergy[f];
            const Vec3 pPc = cloud.crossedMomentum[f];

            auditWaveSum[o].rho  -= mW/Vo;
            auditWaveSum[o].rhoU -= pW/Vo;
            auditWaveSum[o].rhoE -= eW/Vo;
            auditWallSum[o].rhoU -= pC/Vo;
            auditWallSum[o].rhoE -= eC/Vo;
            auditPartSum[o].rho  -= mP/Vo;
            auditPartSum[o].rhoU -= pPc/Vo;
            auditPartSum[o].rhoE -= eP/Vo;

            if (mesh.faceKind[f] == FaceKind::internal)
            {
                const Real Vn = mesh.cellVolume[nb];
                auditWaveSum[nb].rho  += mW/Vn;
                auditWaveSum[nb].rhoU += pW/Vn;
                auditWaveSum[nb].rhoE += eW/Vn;
                auditWallSum[nb].rhoU += pC/Vn;
                auditWallSum[nb].rhoE += eC/Vn;
                auditPartSum[nb].rho  += mP/Vn;
                auditPartSum[nb].rhoU += pPc/Vn;
                auditPartSum[nb].rhoE += eP/Vn;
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

        //- Wall mass closure: both wall closures carry zero wave mass flux
        //- by construction (the K0 incident/emitted balance for isothermal,
        //- the zeroed equilibrium group of the wallFace path for the rest).
        //- A nonzero residual is a closure defect: count it, do not modify
        //- the flux.
        if (faceMass[f] != 0) ++nWallMassRes;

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
        d.eta = derived.horizon.etaCell(static_cast<int>(o));
        d.a0  = derived.horizon.A0Cell(static_cast<int>(o));
        //- Admission metrics: cell height over the wall face, the
        //- tangential/normal ratio, and the hydraulic radius over the local
        //- mean free path.  Reported only; never used by the flux.
        {
            const Real vol   = mesh.cellVolume[o];
            const Real aFace = mesh.faceArea[f];
            Real perim = 0;
            const PetscInt nfc = mesh.faceCount(o);
            for (PetscInt k = 0; k < nfc; ++k)
            {
                perim += mesh.faceArea[mesh.faceAt(o, k)];
            }
            d.hNorm  = (aFace > VSMALL_) ? 2.0*vol/aFace : Real(0);
            d.aspect = (d.hNorm > VSMALL_) ? aFace/d.hNorm : Real(0);
            d.lambdaWall = props.meanFreePath(wallRhoF[f]);
            d.rOverLambda = (perim > VSMALL_ && d.lambdaWall > VSMALL_)
                ? (vol/perim)/d.lambdaWall : Real(0);
        }
        WallProps::evaluate(Fm, faceMom[f], Fe, faceEnergy[f],
                           n, Uw, d);
        //- Tier 0: clean split on the throttled fluxes.  qRawWave is the
        //- legacy q_w_wave; qThrottle is what the positivity limiter removed.
        {
            const Real th = buf.faceTheta[f];
            const Real qRawWave = faceEnergy[f] - (Uw & faceMom[f]);
            const Real qRawCorr = wallCorrEnergy[f] - (Uw & wallCorrMom[f]);
            const Vec3 FmCross = cloud.crossedMomentum[f]/s;
            const Real qRawCross = cloud.crossedEnergy[f]/s - (Uw & FmCross);
            d.qWaveThr  = th*qRawWave;
            d.qCorr     = th*qRawCorr;
            d.qCross    = qRawCross;
            d.qThrottle = (1.0 - th)*qRawWave;
            d.pCorr = th*(wallCorrMom[f] & n);
            {
                const Real rhoO = state.total[o].rho;
                const Real vol  = mesh.cellVolume[o];
                d.mpFrac = (rhoO > VSMALL_ && vol > VSMALL_)
                    ? cloud.cellMass[o]/(rhoO*vol) : Real(0);
            }
            d.dutDnGhost = wallDutDnGhost[f];
            d.dutDnGas   = wallDutDnGas[f];
            d.dTdnGhost = wallDTdnGhost[f];
            d.dTdnGas   = wallDTdnGas[f];
        }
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
        ledger.addWave(kind, buf.faceTheta[f]*s*faceMass[f]);
        ledger.addWaveEnergy
        (
            kind, buf.faceTheta[f]*s*(faceEnergy[f] + wallCorrEnergy[f])
        );
        //- The parcel crossing is a real ledger entry.
        ledger.addParticle(kind, cloud.crossedMass[f]);
        ledger.addParticleEnergy(kind, cloud.crossedEnergy[f]);
    }

    if (nIfStep > 0)
    {
        WARN
        (
            "[wpd] step %d: %d interfaceState fallbacks (single-side or "
            "convex combination); check the reconstructed face states",
            static_cast<int>(step), static_cast<int>(nIfStep)
        );
    }
    if (nBaseBad > 0)
    {
        WARN
        (
            "[wpd] step %d: %d B4 base states (after parcels) have positive "
            "mass but non-realizable energy; the wave factor cannot repair "
            "these - see applyIncrement",
            static_cast<int>(step), static_cast<int>(nBaseBad)
        );
    }
    LOG
    (
        2, "[wpd] wave flux Eq.(57): dt=%.6e faces=%d "
        "thetaCells=%d thetaFaces=%d backtrack=%d "
        "posCells=%d posFaces=%d ifFallback=%d baseBad=%d wallMassRes=%d",
        static_cast<double>(dt), static_cast<int>(nf),
        static_cast<int>(nThetaLimited), static_cast<int>(nThetaFaces),
        static_cast<int>(nEnergyBacktrack),
        static_cast<int>(nPosLimited), static_cast<int>(nPosFaces),
        static_cast<int>(nIfStep), static_cast<int>(nBaseBad),
        static_cast<int>(nWallMassRes)
    );
    totThetaCells  += nThetaLimited;
    totThetaFaces  += nThetaFaces;
    totBacktrack   += nEnergyBacktrack;
    totPosCells    += nPosLimited;
    totPosFaces    += nPosFaces;
    totIfFallback  += nIfStep;
    totBaseBad     += nBaseBad;
    return PETSC_SUCCESS;
}

}
