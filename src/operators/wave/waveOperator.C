#include "operators/wave/waveOperator.H"

#include "numerics/flux.H"
#include "numerics/kineticModel.H"
#include "core/logging.H"
#include "numerics/faceState.H"
#include "operators/wave/wallProps.H"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace wpd
{

namespace
{
//- WPD-II face-state relaxation time: nu_face = p_face/mu(T_face),
//- with mu(T) = referenceViscosity*(T/referenceTemperature)^omega.  This is used only on both-live
//- interfaces; wall/single-sided vacuum closures keep their own rules.
inline Real faceCollisionFrequency
(
    const WaveInterfaceState& waveState,
    const Props&    props,
    const GasModel& gas
)
{
    if (!(waveState.rho > 0) || !(waveState.T > 0) || !std::isfinite(waveState.T)
        || !(props.referenceViscosity > 0) || !(props.referenceTemperature > 0))
    {
        return 0;
    }
    const Real mu = props.referenceViscosity
        *std::pow(waveState.T/props.referenceTemperature, props.omega);
    if (!(mu > 0) || !std::isfinite(mu)) return 0;
    const Real p = waveState.rho*gas.R*waveState.T;
    const Real nu = p/mu;
    return (nu > 0 && std::isfinite(nu)) ? nu : Real(0);
}

inline ConservedState projectedConserved(const ConservedState& w, const Real s)
{
    if (!(s > 0) || !std::isfinite(s)) return ConservedState();
    ConservedState out;
    out.rho  = w.rho*s;
    out.rhoU = w.rhoU*s;
    out.rhoE = w.rhoE*s;
    return out;
}

inline void subtractBackgroundEulerFlux
(
    const ConservedState& bg,
    const GasModel& gas,
    const Vec3& n,
    const Real weight,
    Real& massFlux,
    Vec3& momFlux,
    Real& energyFlux
)
{
    if (!(weight > 0) || !std::isfinite(weight)
        || !(bg.rho > 0) || !std::isfinite(bg.rho))
    {
        return;
    }
    const Real eInt = internalEnergyDensity(bg);
    if (!(eInt >= 0) || !std::isfinite(eInt)) return;
    const Vec3 u = bg.rhoU/bg.rho;
    const Real un = u & n;
    const Real p = (gas.gamma() - 1.0)*eInt;
    massFlux -= weight*bg.rho*un;
    momFlux -= weight*(bg.rhoU*un + p*n);
    energyFlux -= weight*(bg.rhoE + p)*un;
}

}

WaveOperator::WaveOperator
(
    Mesh&                 meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BoundaryConditionSet&          boundaryConditionsIn,
    Reconstruction&       reconstructionIn,
    const RunState&       runStateIn,
    StepWorkspace&        stepWorkspaceIn,
    ParticleWorkspace&    particleWorkspaceIn,
    BoundaryRuntime&      boundaryRuntimeIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn),
    boundaryConditions(boundaryConditionsIn),
    reconstruction(reconstructionIn),
    total(runStateIn.total),
    cellMode(runStateIn.cellMode),
    backgroundState(runStateIn.backgroundState),
    increment(stepWorkspaceIn.increment),
    horizon(stepWorkspaceIn.kinetic.horizon),
    nu(stepWorkspaceIn.kinetic.nu),
    particleWorkspace(particleWorkspaceIn),
    boundary(boundaryRuntimeIn),
    nd(meshIn.dim),
    wallSolve(meshIn, propsIn, gasIn, boundaryConditionsIn, stepWorkspaceIn, boundaryRuntimeIn)
{
    LOG(0, "[wpd] wave flux closure: projected half-space");
}

void WaveOperator::reserve(const PetscInt nFaces)
{
    if (static_cast<PetscInt>(buf.faceMassFlux.size()) == nFaces) return;
    buf.faceMassFlux.assign(nFaces, Real(0));
    buf.faceEnergyFlux.assign(nFaces, Real(0));
    buf.faceMom.assign(nFaces, Vec3(0, 0, 0));
    buf.wallCorrMom.assign(nFaces, Vec3(0, 0, 0));
    buf.wallCorrEnergy.assign(nFaces, Real(0));
    buf.wallRhoF.assign(nFaces, Real(0));
    buf.wallTF.assign(nFaces, Real(0));
    buf.wallUF.assign(nFaces, Vec3(0, 0, 0));
    buf.fm.assign(nFaces, Real(0));
    buf.fe.assign(nFaces, Real(0));
    buf.fpv.assign(nFaces, Vec3(0, 0, 0));
    buf.preFm.assign(nFaces, Real(0));
    buf.preFe.assign(nFaces, Real(0));
    buf.preFpv.assign(nFaces, Vec3(0, 0, 0));
    buf.faceTheta.assign(nFaces, Real(1));
    buf.facePos.assign(nFaces, Real(1));
    buf.outWaveMass.assign(mesh.nCells, Real(0));
    buf.outWaveEnergy.assign(mesh.nCells, Real(0));
    buf.outWaveMom.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.outParticleMass.assign(mesh.nCells, Real(0));
    buf.outParticleEnergy.assign(mesh.nCells, Real(0));
    buf.outParticleMomentum.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.cellTheta.assign(mesh.nCells, Real(1));
    buf.cellPos.assign(mesh.nCells, Real(1));
}

void WaveOperator::initializeWallDiagnostics()
{
    wallDiag.clear();
    wallDiagFace.clear();
}

PetscErrorCode WaveOperator::computeFlux
(
    const Real     dt,
    const PetscInt step
)
{
    const PetscInt nf = mesh.nFaces;

    nInterfaceFallbacks = 0;
    nInvalidBaseCells = 0;
    nWallMassResidual = 0;

    const Vec3 planeNormal(0, 0, 1);
    //- Tangential derivatives come from the Scheme-B limited primitive
    //- Green-Gauss slopes; see reconstruction.C.

    for (ConservedState& w : increment) w = ConservedState();

    reserve(nf);


    //- F_W of every face, kept for the positivity factor below.
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom    = buf.faceMom;
    std::vector<Vec3>& wallCorrMom    = buf.wallCorrMom;
    std::vector<Real>& wallCorrEnergy = buf.wallCorrEnergy;
    //- Ghost (imposed) wall state, recorded for the wall diagnostics.
    std::vector<Real>& wallRhoF = buf.wallRhoF;
    std::vector<Real>& wallTF   = buf.wallTF;
    std::vector<Vec3>& wallUF   = buf.wallUF;

    std::fill(faceMassFlux.begin(), faceMassFlux.end(), Real(0));
    std::fill(faceEnergyFlux.begin(), faceEnergyFlux.end(), Real(0));
    std::fill(faceMom.begin(), faceMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrMom.begin(), wallCorrMom.end(), Vec3(0, 0, 0));
    std::fill(wallCorrEnergy.begin(), wallCorrEnergy.end(), Real(0));
    std::fill(wallRhoF.begin(), wallRhoF.end(), Real(0));
    std::fill(wallTF.begin(), wallTF.end(), Real(0));
    std::fill(wallUF.begin(), wallUF.end(), Vec3(0, 0, 0));

    auto cellNu = [&](const int c) -> Real
    {
        if (nu[c] > 0 && std::isfinite(nu[c])) return nu[c];
        const Real tc = horizon.horizonTime(c);
        return (tc > VSMALL_) ? horizon.cellEta(c)/tc : Real(0);
    };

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

        const bool liveOwner  = isResolvable(total[o]);
        const bool liveNeighbor = isResolvable(total[nb]);

        ConservedState totL = reconstruction.faceState(total, true,  o, f, e);
        ConservedState totR = reconstruction.faceState(total, false, nb, f, e);

        if (!liveOwner)  totL = ConservedState();
        if (!liveNeighbor) totR = ConservedState();

        //- One-sided vacuum is handled by the continuous projected-state
        //- closure below: a non-realizable side contributes zero and the live
        //- side carries its own trajectory weight w = 1-exp(-T_ij*nu).

        FaceGradient faceGradient;
        if (liveOwner && liveNeighbor)
        {
            const Vec3 dCell = mesh.cellCenter[nb] - mesh.cellCenter[o];
            //- Normal-projected center distance: dividing by the full center
            //- line would leak tangential variation into the normal NS stress
            //- on long thin cells.
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate cell-centre distance at face %d",
                       static_cast<int>(f));
            const Real invLenCellCenters = 1.0/lenNormal;

            ConservedState cellOwner = total[o];
            cellOwner.rhoU = globalToFaceFrame(total[o].rhoU, e, nd);
            ConservedState cellNeighbor = total[nb];
            cellNeighbor.rhoU = globalToFaceFrame(total[nb].rhoU, e, nd);

            const WaveInterfaceState ifs = interfaceState(0, nd, gas, totL, totR, &nInterfaceFallbacks);
            PrimitiveState pO, pN;
            if (conservedToPrimitive(cellOwner, gas, pO)
                && conservedToPrimitive(cellNeighbor, gas, pN))
            {
                //- Eq.(54)-(55): build the A1 gradient from the independent
                //- cell-center jump rather than the limited face slopes, so
                //- viscous/heat damping survives where a limiter clips an
                //- extremum.  Tangential skew is removed below.
                faceGradient.drho[0] = (pN.rho - pO.rho)*invLenCellCenters;
                faceGradient.dT[0]   = (pN.T   - pO.T  )*invLenCellCenters;
                for (PetscInt a = 0; a < nd; ++a)
                {
                    faceGradient.du[a][0] = (pN.U[a] - pO.U[a])*invLenCellCenters;
                }
            }
            else
            {
                ConservedGradient gc;
                gc.drho  = ((totL.rho  - cellOwner.rho)  + (cellNeighbor.rho  - totR.rho ))*invLenCellCenters;
                gc.drhoE = ((totL.rhoE - cellOwner.rhoE) + (cellNeighbor.rhoE - totR.rhoE))*invLenCellCenters;
                for (PetscInt a = 0; a < nd; ++a)
                {
                    gc.drhoU[a] = ((totL.rhoU[a] - cellOwner.rhoU[a])
                                 + (cellNeighbor.rhoU[a] - totR.rhoU[a]))*invLenCellCenters;
                }
                consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, faceGradient);
            }
            const FaceTangentialGradient& tangentialGrad = reconstruction.faceTangentialGrad(f);
            fillTangentialGrad(faceGradient, tangentialGrad, e, nd);
            applySkewCorrection(faceGradient, dCell, e, nd);
        }

        //- Continuous trajectory closure: each side carries its face-horizon
        //- trajectory weight w_k = 1-exp(-T_ij nu_k) from internalFace().
        //- waveFlux sums the two weighted half-space Euler fluxes; the
        //- weighted states also feed the time moment.  One-sided vacuum is
        //- the limit w_vac -> 0.
        const Real etaO = horizon.cellEta(static_cast<int>(o));
        const Real etaN = horizon.cellEta(static_cast<int>(nb));
        const ConservedState fullL = totL;
        const ConservedState fullR = totR;
        FaceWeights fw;
        if (liveOwner && liveNeighbor)
        {
            const WaveInterfaceState faceSt =
                interfaceState(0, nd, gas, totL, totR, nullptr);
            const Real nuFace = faceCollisionFrequency(faceSt, props, gas);
            const Vec3& nrm = mesh.faceNormal[f];
            const Real dL = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[o]) & nrm), VSMALL_);
            const Real dR = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[nb]) & nrm), VSMALL_);
            fw = KineticHorizon::internalFace
            (
                horizon.horizonTime(static_cast<int>(o)),
                horizon.horizonTime(static_cast<int>(nb)),
                dL, dR, cellNu(o), cellNu(nb), nuFace
            );
        }
        else if (liveOwner)
        {
            fw = KineticHorizon::singleSidedFace
            (
                etaO, cellNu(o)
            );
            fw.weightL = fw.A0Face;
            fw.weightR = 0;
        }
        else if (liveNeighbor)
        {
            fw = KineticHorizon::singleSidedFace
            (
                etaN, cellNu(nb)
            );
            fw.weightL = 0;
            fw.weightR = fw.A0Face;
        }
        else
        {
            fw = FaceWeights{};
            fw.weightL = 0;
            fw.weightR = 0;
        }

        const ConservedState projL = projectedConserved(fullL, fw.weightL);
        const ConservedState projR = projectedConserved(fullR, fw.weightR);
        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, projL, projR, fullL, fullR, faceGradient, false,
            fw, dt, fluxFace, false, &nInterfaceFallbacks
        );
        faceMassFlux[f] = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = fluxFace[1 + nd];

        //- Analytic background decomposition: between two unperturbed
        //- background-component cells the equilibrium Euler flux is known
        //- and divergence-free, so subtract it to make the background
        //- well-balanced to roundoff while preserving perturbation flux.
        if (cellMode[o] == CellMode::QuietBackground
            && cellMode[nb] == CellMode::QuietBackground)
        {
            const Real wbg = Real(0.5)*(fw.weightL + fw.weightR);
            subtractBackgroundEulerFlux
            (
                backgroundState[o], gas, mesh.faceNormal[f], wbg,
                faceMassFlux[f], faceMom[f], faceEnergyFlux[f]
            );
        }
    }

    //-------------------------------------------------- processor faces
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::processor) continue;
        if (!reconstruction.hasNeighborPack[f]) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        const PetscInt ghost = mesh.faceNeighbor[f];

        const PetscInt otherRank = reconstruction.processorRank[f];
        const bool flip = (static_cast<PetscInt>(PetscGlobalRank) > otherRank);
        const Vec3 nCan = flip ? (-mesh.faceNormal[f]) : mesh.faceNormal[f];

        Vec3 e[3];
        faceFrame(nCan, nd, planeNormal, e);

        const FacePack& neighborPack = reconstruction.neighborPacks[f];

        const bool liveOwner = isResolvable(total[o]);
        const bool liveGhost = isResolvable(neighborPack.cellState);

        ConservedState totLocal = reconstruction.faceState(total, true, o, f, e);
        if (!liveOwner) totLocal = ConservedState();

        ConservedState totOther;
        totOther.rho  = neighborPack.totalState.rho;
        totOther.rhoU = globalToFaceFrame(neighborPack.totalState.rhoU, e, nd);  // pack is global momentum
        totOther.rhoE = neighborPack.totalState.rhoE;
        if (!liveGhost) totOther = ConservedState();

        //- One-sided vacuum is handled by the continuous projected-state
        //- closure below: each canonical side carries its own weight and the
        //- absent side has w = 0.
        const ConservedState totL = flip ? totOther : totLocal;
        const ConservedState totR = flip ? totLocal : totOther;

        FaceGradient faceGradient;
        if (liveOwner && liveGhost)
        {
            const Vec3 dCell = mesh.cellCenter[ghost] - mesh.cellCenter[o];
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate processor-face distance at face %d",
                       static_cast<int>(f));
            const Real invLenCellCenters = 1.0/lenNormal;

            //- The neighbor rank ships its cell-center state in the face pack
            //- in the global momentum frame.
            ConservedState ghostCellState;
            ghostCellState.rho  = neighborPack.cellState.rho;
            ghostCellState.rhoU = globalToFaceFrame(neighborPack.cellState.rhoU, e, nd);
            ghostCellState.rhoE = neighborPack.cellState.rhoE;

            ConservedState cellOwner = total[o];
            cellOwner.rhoU = globalToFaceFrame(total[o].rhoU, e, nd);
            const ConservedState cellL = flip ? ghostCellState : cellOwner;
            const ConservedState cellR = flip ? cellOwner : ghostCellState;

            const WaveInterfaceState ifs = interfaceState(0, nd, gas, totL, totR, &nInterfaceFallbacks);
            PrimitiveState pCL, pCR;
            if (conservedToPrimitive(cellL, gas, pCL)
                && conservedToPrimitive(cellR, gas, pCR))
            {
                //- WPD-I Eq.(54)-(55): identical cell-center jump to the
                //- internal faces, expressed in the canonical orientation
                //- (cellL -> cellR along e[0]).  This keeps the A1 viscous
                //- and heat flux independent of the MPI partition.
                faceGradient.drho[0] = (pCR.rho - pCL.rho)*invLenCellCenters;
                faceGradient.dT[0]   = (pCR.T   - pCL.T  )*invLenCellCenters;
                for (PetscInt a = 0; a < nd; ++a)
                {
                    faceGradient.du[a][0] = (pCR.U[a] - pCL.U[a])*invLenCellCenters;
                }
            }
            else
            {
                ConservedGradient gc;
                gc.drho  = ((totL.rho  - cellL.rho)  + (cellR.rho  - totR.rho ))*invLenCellCenters;
                gc.drhoE = ((totL.rhoE - cellL.rhoE) + (cellR.rhoE - totR.rhoE))*invLenCellCenters;
                for (PetscInt a = 0; a < nd; ++a)
                {
                    gc.drhoU[a] = ((totL.rhoU[a] - cellL.rhoU[a])
                                 + (cellR.rhoU[a] - totR.rhoU[a]))*invLenCellCenters;
                }
                consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, faceGradient);
            }
            const FaceTangentialGradient& tangentialGrad = reconstruction.faceTangentialGrad(f);
            fillTangentialGrad(faceGradient, tangentialGrad, e, nd);
            applySkewCorrection(faceGradient, dCell, e, nd);
        }

        //- The owner's horizon time, eta and nu arrive in the face pack: a
        //- ghost cell cannot recompute them, because its local face set is
        //- truncated.  Both-live uses the per-side face-horizon weights of
        //- internalFace(); a one-sided vacuum face carries w=0 on the absent
        //- side.
        const Real tOwner = horizon.horizonTime(static_cast<int>(o));
        const Real nuOwner = cellNu(o);
        const Real nuGhost = (neighborPack.nu > 0 && std::isfinite(neighborPack.nu))
            ? neighborPack.nu
            : ((neighborPack.cellTemperature > VSMALL_)
                ? neighborPack.cellEta/neighborPack.cellTemperature : Real(0));
        const Real nuL = flip ? nuGhost : nuOwner;
        const Real nuR = flip ? nuOwner : nuGhost;
        const Real TL = flip ? neighborPack.cellTemperature : tOwner;
        const Real TR = flip ? tOwner : neighborPack.cellTemperature;
        const Real etaLocal = horizon.cellEta(static_cast<int>(o));
        const Real etaRemote = neighborPack.cellEta;
        const Real etaL = flip ? etaRemote : etaLocal;
        const Real etaR = flip ? etaLocal : etaRemote;
        const bool liveL = flip ? liveGhost : liveOwner;
        const bool liveR = flip ? liveOwner : liveGhost;
        const ConservedState fullL = totL;
        const ConservedState fullR = totR;
        FaceWeights fw;
        if (liveL && liveR)
        {
            const WaveInterfaceState faceSt =
                interfaceState(0, nd, gas, totL, totR, nullptr);
            const Real nuFace = faceCollisionFrequency(faceSt, props, gas);
            const Real dOwner = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[o]) & e[0]), VSMALL_);
            const Real dGhost = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[ghost]) & e[0]),
                VSMALL_);
            const Real dL = flip ? dGhost : dOwner;
            const Real dR = flip ? dOwner : dGhost;
            fw = KineticHorizon::internalFace
            (
                TL, TR, dL, dR, nuL, nuR, nuFace
            );
        }
        else if (liveL)
        {
            fw = KineticHorizon::singleSidedFace(etaL, nuL);
            fw.weightL = fw.A0Face;
            fw.weightR = 0;
        }
        else if (liveR)
        {
            fw = KineticHorizon::singleSidedFace(etaR, nuR);
            fw.weightL = 0;
            fw.weightR = fw.A0Face;
        }
        else
        {
            fw = FaceWeights{};
            fw.weightL = 0;
            fw.weightR = 0;
        }

        const ConservedState projL = projectedConserved(fullL, fw.weightL);
        const ConservedState projR = projectedConserved(fullR, fw.weightR);
        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, projL, projR, fullL, fullR, faceGradient, false,
            fw, dt, fluxFace, false, &nInterfaceFallbacks
        );

        //- Canonical F points from the lower-rank cell to the higher one; the
        //- local outward flux is +F on the lower rank and -F on the higher one.
        const Real sgn = flip ? Real(-1) : Real(1);
        faceMassFlux[f]   = sgn*fluxFace[0];
        faceMom[f]    = sgn*globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = sgn*fluxFace[1 + nd];

        //- Well-balanced background subtraction on processor faces.  Each
        //- rank works in its own outward orientation and sees the identical
        //- uniform background state from the exchanged pack, so the two-sided
        //- update remains conservative and exactly zero for an unperturbed
        //- background.
        if (cellMode[o] == CellMode::QuietBackground
            && neighborPack.cellMode
                == static_cast<std::uint8_t>(CellMode::QuietBackground))
        {
            const Real wbg = Real(0.5)*(fw.weightL + fw.weightR);
            subtractBackgroundEulerFlux
            (
                backgroundState[o], gas, mesh.faceNormal[f], wbg,
                faceMassFlux[f], faceMom[f], faceEnergyFlux[f]
            );
        }
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        const PetscInt patchIndex = mesh.facePatch[f];
        const bool mirrorPatch = patchIndex >= 0
            && (mesh.patches[patchIndex].kind == PatchKind::symmetry
                || mesh.patches[patchIndex].kind == PatchKind::wedge
                || mesh.patches[patchIndex].kind == PatchKind::adiabaticSpecularWall);

        if (isExactVacuum(total[o]))
        {
            faceMassFlux[f] = 0;
            faceMom[f] = Vec3(0, 0, 0);
            faceEnergyFlux[f] = 0;
            continue;
        }

        const bool liveOwner = isResolvable(total[o]);

        ConservedState totL = reconstruction.faceState(total, true, o, f, e);
        if (!liveOwner) totL = ConservedState();
        PrimitiveState primTL;
        conservedToPrimitive(totL, gas, primTL);

        //- Symmetry / wedge / slip-wall planes are impermeable: the face state
        //- must have zero normal velocity.  On a one-cell axisymmetric wedge the
        //- cell-center velocity is not in the face frame (the radial velocity
        //- acquires an azimuthal component), so the reconstructed face state
        //- otherwise carries a spurious u_n.  Reflecting it in the ghost then
        //- makes interfaceState() a truncated half-space mixture whose pressure
        //- is below the physical wall pressure.
        if (liveOwner && mirrorPatch)
        {
            primTL.U[0] = Real(0);
            ConservedState w = ConservedState();
            w.rho  = primTL.rho;
            w.rhoE = primTL.rho
                *(0.5*magSqr(primTL.U) + 0.5*gas.dof()*gas.R*primTL.T);
            for (PetscInt k = 0; k < nd; ++k)
            {
                w.rhoU[k] = primTL.rho*primTL.U[k];
            }
            totL = w;
        }

        WallFace wf;
        PetscCall(wallSolve.solve(f, primTL, e, wf));
        const ConservedState& consR = wf.ghost;
        wallRhoF[f]       = wf.rhoGhost;
        wallTF[f]         = wf.Tghost;
        wallUF[f]         = wf.Ughost;
        wallCorrMom[f]    = wf.particleMomentumCorrection;
        wallCorrEnergy[f] = wf.particleEnergyCorrection;

        //- The A1 group uses the imposed ghost derivative.  The gas-side
        //- one-sided slope is recorded below for diagnosis only: at eta ~ O(1)
        //- the wall-adjacent cell can contain an extremum (Couette: u
        //- overshoots Uw and T has a minimum), so that slope flips sign and
        //- must not feed the closure.
        ConservedState cellOwner = total[o];
        cellOwner.rhoU = globalToFaceFrame(total[o].rhoU, e, nd);
        PrimitiveState pCell;
        conservedToPrimitive(cellOwner, gas, pCell);

        const Real inverseNormalDistance = 1.0/wf.normalDistance;
        ConservedGradient gc;
        gc.drho  = (consR.rho  - cellOwner.rho )*inverseNormalDistance;
        gc.drhoE = (consR.rhoE - cellOwner.rhoE)*inverseNormalDistance;
        for (PetscInt a = 0; a < nd; ++a)
        {
            gc.drhoU[a] = (consR.rhoU[a] - cellOwner.rhoU[a])*inverseNormalDistance;
        }

        FaceGradient faceGradient;
        WaveInterfaceState ifs;
        if (liveOwner)
        {
            ifs = interfaceState(0, nd, gas, totL, consR, &nInterfaceFallbacks);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, faceGradient);
            const FaceTangentialGradient& tangentialGrad = reconstruction.faceTangentialGrad(f);
            fillTangentialGrad(faceGradient, tangentialGrad, e, nd);
        }

        //- Boundary weights.  Solid walls use the one-sided WPD-II wall
        //- closure (A0/A1/tau from the owner cell).  Other boundaries keep the
        //- projected half-space flux: the owner and ghost sides carry their
        //- own trajectory weights from the face horizon, while the ghost-side
        //- collision frequency is derived from the imposed ghost state.
        FaceWeights fw;
        if (liveOwner)
        {
            if (wf.boundaryConditionIsWall)
            {
                fw = KineticHorizon::wallFace
                (
                    horizon.cellEta(static_cast<int>(o)),
                    cellNu(o)
                );
            }
            else
            {
                const Real nuOwner = cellNu(o);
                Real nuGhost = 0;
                PrimitiveState pGhost;
                if (conservedToPrimitive(consR, gas, pGhost))
                {
                    WaveInterfaceState gs;
                    gs.rho = pGhost.rho;
                    gs.U   = pGhost.U;
                    gs.T   = pGhost.T;
                    gs.p   = pGhost.rho*gas.R*pGhost.T;
                    nuGhost = faceCollisionFrequency(gs, props, gas);
                }
                const Real nuFace = faceCollisionFrequency(ifs, props, gas);
                const Real TfaceH = horizon.horizonTime(static_cast<int>(o));
                const Real dFace = wf.normalDistance;
                fw = KineticHorizon::internalFace
                (
                    TfaceH, TfaceH, dFace, dFace,
                    nuOwner, nuGhost, nuFace
                );
            }
        }

        const ConservedState fullL = totL;
        const ConservedState& fullR = consR;
        const bool wallClosure = wf.boundaryConditionIsWall;
        const ConservedState projL = wallClosure
            ? fullL : projectedConserved(fullL, fw.weightL);
        const ConservedState projR = wallClosure
            ? fullR : projectedConserved(fullR, fw.weightR);

        //- Solid wall: ghost-cell WPD-II Eq.(45)-(46).  The imposed wall
        //- state supplies the half-space equilibrium, A0 weights it, and
        //- waveFlux carries the A1 NS/Shakhov and Mdt wall terms.
        Real fluxFace[NQMAX] = {};
        const bool isothermalPatch = patchIndex >= 0
            && mesh.patches[patchIndex].kind == PatchKind::isothermalWall;
        if (isothermalPatch)
        {
            waveFlux
            (
                0, nd, gas, projL, projR, fullL, fullR, faceGradient,
                wallClosure, fw, dt, fluxFace, false,
                &nInterfaceFallbacks
            );
        }
        else
        {
            waveFlux
            (
                0, nd, gas, projL, projR, fullL, fullR, faceGradient,
                wallClosure, fw, dt, fluxFace, wf.mirror,
                &nInterfaceFallbacks
            );
        }

        faceMassFlux[f]   = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = fluxFace[1 + nd];
    }

    //- B3 wave mass limiter: scale only the wave part so the donor cell
    //- cannot lose more mass than remains after its parcels leave.  The
    //- donor factor is exchanged to ghost cells and applied per face.
    nThetaLimited = 0;
    nEnergyBacktrack = 0;
    nThetaFaces = 0;
    {
        const PetscInt nc = mesh.nCells;
        std::vector<Real>& outWaveMass = buf.outWaveMass;
        std::vector<Real>& outWaveEnergy = buf.outWaveEnergy;
        std::vector<Vec3>& outWaveMomentum = buf.outWaveMom;
        std::vector<Real>& outParticleMass = buf.outParticleMass;
        std::vector<Real>& outParticleEnergy = buf.outParticleEnergy;
        std::vector<Vec3>& outParticleMomentum = buf.outParticleMomentum;
        std::vector<Real>& ctheta = buf.cellTheta;

        std::fill(outWaveMass.begin(), outWaveMass.end(), Real(0));
        std::fill(outWaveEnergy.begin(), outWaveEnergy.end(), Real(0));
        std::fill(outWaveMomentum.begin(), outWaveMomentum.end(), Vec3(0, 0, 0));
        std::fill(outParticleMass.begin(), outParticleMass.end(), Real(0));
        std::fill(outParticleEnergy.begin(), outParticleEnergy.end(), Real(0));
        std::fill(outParticleMomentum.begin(), outParticleMomentum.end(), Vec3(0, 0, 0));
        std::fill(ctheta.begin(), ctheta.end(), Real(1));

        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const PetscInt o = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            const bool twoSided = (mesh.faceKind[f] == FaceKind::internal
                                || mesh.faceKind[f] == FaceKind::processor);
            const Real s = dt*mesh.faceArea[f];

            const Real waveMass = s*faceMassFlux[f];
            const Real waveEnergy = s*faceEnergyFlux[f];
            const Vec3 waveMomentum = s*faceMom[f];
            const Real particleMass = particleWorkspace.crossedMass[f];
            const Real particleEnergy = particleWorkspace.crossedEnergy[f];
            const Vec3 particleMomentum = particleWorkspace.crossedMomentum[f];

            if (waveMass > 0)
            {
                outWaveMass[o] += waveMass; outWaveEnergy[o] += waveEnergy; outWaveMomentum[o] += waveMomentum;
            }
            else if (waveMass < 0 && twoSided)
            {
                outWaveMass[nb] -= waveMass; outWaveEnergy[nb] -= waveEnergy; outWaveMomentum[nb] -= waveMomentum;
            }
            if (particleMass > 0)
            {
                outParticleMass[o] += particleMass; outParticleEnergy[o] += particleEnergy; outParticleMomentum[o] += particleMomentum;
            }
            else if (particleMass < 0 && twoSided)
            {
                outParticleMass[nb] -= particleMass; outParticleEnergy[nb] -= particleEnergy; outParticleMomentum[nb] -= particleMomentum;
            }
        }

        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.isOwned(c)) continue;
            const ConservedState& w = total[c];
            const Real V = mesh.cellVolume[c];
            const Real rhoV = w.rho*V;
            const Real budget = std::max(Real(0), rhoV - outParticleMass[c]);

            Real th = 1.0;
            if (outWaveMass[c] > budget)
            {
                th = (outWaveMass[c] > VSMALL_) ? budget/outWaveMass[c] : Real(0);
            }

            //- Energy backtracking.  Inflows are ignored, which is the
            //- worst case: a realizable influx can only raise eInt.
            Real thTry = th;
            bool ok = !(outWaveMass[c] > 0);
            for (int it = 0; it < 6; ++it)
            {
                const Real rhoN = (rhoV - thTry*outWaveMass[c] - outParticleMass[c])/V;
                if (rhoN > 0)
                {
                    const Vec3 momN =
                        (w.rhoU*V - thTry*outWaveMomentum[c] - outParticleMomentum[c])/V;
                    const Real EN =
                        (w.rhoE*V - thTry*outWaveEnergy[c] - outParticleEnergy[c])/V;
                    const Real eInt = internalEnergyDensity(rhoN, momN, EN);
                    if (eInt > 0) { ok = true; break; }
                }
                thTry *= 0.5;
            }
            if (!ok) thTry = Real(0);
            if (thTry < th) ++nEnergyBacktrack;
            if (thTry < 1.0) ++nThetaLimited;
            ctheta[c] = thTry;
        }

        PetscCall(reconstruction.exchangeTheta(ctheta));
    }

    //- B4 symmetric positivity limiter: the mixed A0/A1 wave increment can
    //- leave eInt < 0.  Along the affine path U + beta*dU the admissible set
    //- is convex, so one exact factor per face keeps the update realizable
    //- and conservative.
    nPosLimited = 0;
    nPosFaces = 0;
    {
        const PetscInt nc = mesh.nCells;
        std::vector<Real>& outTotalMass = buf.outWaveMass;
        std::vector<Real>& outTotalEnergy = buf.outWaveEnergy;
        std::vector<Vec3>& outTotalMomentum = buf.outWaveMom;
        std::vector<Real>& cpos = buf.cellPos;
        std::vector<Real>& fpos = buf.facePos;
        std::vector<Real>& preFm = buf.preFm;
        std::vector<Real>& preFe = buf.preFe;
        std::vector<Vec3>& preFpv = buf.preFpv;

        std::fill(cpos.begin(), cpos.end(), Real(1));
        std::fill(fpos.begin(), fpos.end(), Real(1));

        //- B3 donor theta for one face, matching the final flux assembly.
        auto b3FaceScale = [&](const PetscInt f) -> Real
        {
            if (faceMassFlux[f] > 0)
            {
                return buf.cellTheta[mesh.faceOwner[f]];
            }
            if (faceMassFlux[f] < 0)
            {
                if (mesh.faceKind[f] == FaceKind::internal)
                {
                    return buf.cellTheta[mesh.faceNeighbor[f]];
                }
                if (mesh.faceKind[f] == FaceKind::processor)
                {
                    return reconstruction.neighborPacks[f].theta;
                }
            }
            return Real(1);
        };

        //- Total step flux on every face after the one-sided B3 donor
        //- limitation.  B4 then applies a symmetric factor to this complete
        //- wave + parcel flux, so the update cannot be made non-realizable
        //- by the parcel part either.
        std::fill(preFm.begin(), preFm.end(), Real(0));
        std::fill(preFe.begin(), preFe.end(), Real(0));
        std::fill(preFpv.begin(), preFpv.end(), Vec3(0, 0, 0));
        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            const Real s = dt*mesh.faceArea[f];
            const Real b3 = b3FaceScale(f);
            preFm[f] = b3*s*faceMassFlux[f]
                + particleWorkspace.crossedMass[f];
            preFpv[f] = b3*s*(faceMom[f] + wallCorrMom[f])
                + particleWorkspace.crossedMomentum[f];
            preFe[f] = b3*s*(faceEnergyFlux[f] + wallCorrEnergy[f])
                + particleWorkspace.crossedEnergy[f];
        }

        //- Symmetric factor of the two cells sharing the face; for a
        //- processor face the remote cell comes from the pack exchange.
        auto faceFactor = [&](const PetscInt f,
                              const std::vector<Real>& cfac) -> Real
        {
            const PetscInt o = mesh.faceOwner[f];
            Real ph = cfac[o];
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                ph = std::min(ph, cfac[mesh.faceNeighbor[f]]);
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                ph = std::min(ph, reconstruction.neighborPacks[f].positivityFactor);
            }
            return ph;
        };

        //- Eq.(51) increment (wave + particles) of every cell for the given
        //- face positivity factors.  This mirrors the final face assembly
        //- below operation-for-operation so the B4 candidate check sees the
        //- exact state the committer will apply, including roundoff near a
        //- stopped (zero internal energy) state.
        auto accumulate = [&](const std::vector<Real>& cfac)
        {
            std::fill(outTotalMass.begin(), outTotalMass.end(), Real(0));
            std::fill(outTotalEnergy.begin(), outTotalEnergy.end(), Real(0));
            std::fill(outTotalMomentum.begin(), outTotalMomentum.end(), Vec3(0, 0, 0));
            for (PetscInt f = 0; f < nf; ++f)
            {
                if (mesh.faceKind[f] == FaceKind::unused) continue;
                const PetscInt o = mesh.faceOwner[f];
                const PetscInt nb = mesh.faceNeighbor[f];
                const Real ph = faceFactor(f, cfac);
                const Real fm = ph*preFm[f];
                const Real fe = ph*preFe[f];
                const Vec3 fv = ph*preFpv[f];
                const Real Vo = mesh.cellVolume[o];
                outTotalMass[o] -= fm/Vo;
                outTotalEnergy[o] -= fe/Vo;
                outTotalMomentum[o] -= fv/Vo;
                if (mesh.faceKind[f] == FaceKind::internal)
                {
                    const Real Vn = mesh.cellVolume[nb];
                    outTotalMass[nb] += fm/Vn;
                    outTotalEnergy[nb] += fe/Vn;
                    outTotalMomentum[nb] += fv/Vn;
                }
            }
        };

        //- Largest beta in [0,1] keeping U(beta) = U0 + beta*inc inside
        //- the realizable set rho>0 and internal energy > 0.  Because U0 is
        //- realizable, beta=0 is always admissible; a positive root of the
        //- quadratic Q(beta)=qLimit gives the face-symmetric limit.
        auto cellFactor = [&](const PetscInt c) -> Real
        {
            if (!mesh.isOwned(c)) return Real(1);
            const ConservedState& w = total[c];
            const Real dR = outTotalMass[c];
            const Real dE = outTotalEnergy[c];
            const Vec3 dM = outTotalMomentum[c];

            if (isExactVacuum(w))
            {
                //- Zero base: only an incoming realizable total flux may
                //- populate the cell.  Outflow from an empty cell must be zero.
                if (dR == 0 && dE == 0 && magSqr(dM) == 0) return Real(1);
                if (!(dR > 0)) return Real(0);
                //- Strictly positive internal energy is required downstream;
                //- a cold single-particle flux on the boundary of the cone is
                //- suppressed at the face rather than creating an invalid cell.
                ConservedState cand = w;
                cand.rho += dR;
                cand.rhoU += dM;
                cand.rhoE += dE;
                return temperatureResolvable(cand) ? Real(1) : Real(0);
            }

            const Real eIntBase = internalEnergyDensity(w);
            const Real q0 = w.rho*w.rhoE - 0.5*magSqr(w.rhoU);
            if (!(w.rho > 0) || !(eIntBase > 0))
            {
                //- A non-realizable base should not occur after a previous
                //- conservative B4 pass; do not manufacture or project it here.
                ++nInvalidBaseCells;
                return Real(0);
            }
            //- Recompute q0 robustly if double products cancelled near zero.
            const Real q0Safe = (q0 > 0) ? q0 : eIntBase;

            //- Target a positive fraction of the base internal energy when
            //- limiting, not a tiny margin near Q=0: repeated near-root
            //- limiting can otherwise drive T exponentially toward roundoff.
            const Real keepFraction = Real(0.5);
            const Real qLimit = q0Safe*(Real(1) - keepFraction);
            const Real qDrop = q0Safe - qLimit;
            Real beta = 1.0;
            if (dR < 0) beta = std::min(beta, Real(0.9)*w.rho/(-dR));

            const Real A2 = dR*dE - 0.5*magSqr(dM);
            const Real A1 = w.rho*dE + w.rhoE*dR - (w.rhoU & dM);
            if (std::fabs(A2)
                <= 1.0e-12*(std::fabs(A1) + std::fabs(q0Safe) + VSMALL_))
            {
                if (A1 < 0) beta = std::min(beta, Real(0.9)*(-qDrop/A1));
            }
            else
            {
                const Real disc = A1*A1 - 4.0*A2*qDrop;
                if (disc >= 0)
                {
                    const Real sq = std::sqrt(disc);
                    const Real qr = -0.5*(A1 + (A1 >= 0 ? sq : -sq));
                    Real r = GREAT_;
                    const Real r1 = qr/A2;
                    if (r1 > 0) r = std::min(r, r1);
                    if (std::fabs(qr) > VSMALL_)
                    {
                        const Real r2 = qDrop/qr;
                        if (r2 > 0) r = std::min(r, r2);
                    }
                    if (r < GREAT_) beta = std::min(beta, Real(0.9)*r);
                }
            }

            beta = std::max(Real(0), std::min(Real(1), beta));
            //- Guard against roundoff near the quadratic root or a stopped
            //- state: test the exact Eq.(51) candidate state (same operation
            //- order as the committer) and halve until strictly realizable.
            for (int it = 0; it < 60 && beta > 0; ++it)
            {
                ConservedState cand = w;
                cand.rho += beta*dR;
                cand.rhoU += beta*dM;
                cand.rhoE += beta*dE;
                if (cand.rho > 0
                    && (isExactVacuum(cand) || temperatureResolvable(cand)))
                {
                    break;
                }
                beta *= 0.5;
            }
            if (!(beta > 0)) beta = Real(0);
            return beta;
        };

        //- Initial uncoupled factors (all faces at 1) then monotone
        //- symmetric reduction until no face is over-limited.  Refresh the
        //- ghost/remote factors first so the initial processor pass sees 1.
        PetscCall(reconstruction.exchangePositivity(cpos));
        accumulate(cpos);
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.isOwned(c)) cpos[c] = cellFactor(c);
        }

        PetscCall(reconstruction.exchangePositivity(cpos));
        for (int it = 0; it < 64; ++it)
        {
            accumulate(cpos);
            Real dropLocal = 0;
            for (PetscInt c = 0; c < nc; ++c)
            {
                if (!mesh.isOwned(c)) continue;
                const Real b = cellFactor(c);
                if (b < 1.0)
                {
                    //- `b` is the admissible scale relative to the flux
                    //- already scaled by cpos[c], so the new cell factor is
                    //- the product cpos[c]*b (not b alone).  A clamped
                    //- neighbour face may make one more pass necessary; the
                    //- loop is monotone and stops when no cell drops.
                    const Real next = cpos[c]*b;
                    dropLocal = std::max(dropLocal, cpos[c] - next);
                    cpos[c] = next;
                }
            }
            PetscCall(reconstruction.exchangePositivity(cpos));
            Real dropGlobal = 0;
            PetscCallMPI(MPI_Allreduce
            (
                &dropLocal, &dropGlobal, 1, MPIU_REAL, MPI_MAX, mesh.comm
            ));
            if (!(dropGlobal > 1.0e-14)) break;
        }

        //- Final exact Eq.(51) verification against the state the committer
        //- will apply.  If a cell still fails (e.g. after a last tiny factor
        //- change), drop its incident faces to zero flux; the base state is
        //- valid and the pass terminates with every owned cell realizable.
        for (int pass = 0; pass < 8; ++pass)
        {
            accumulate(cpos);
            PetscInt badLocal = 0;
            for (PetscInt c = 0; c < nc; ++c)
            {
                if (!mesh.isOwned(c)) continue;
                ConservedState cand = total[c];
                cand.rho += outTotalMass[c];
                cand.rhoU += outTotalMomentum[c];
                cand.rhoE += outTotalEnergy[c];
                if (!(cand.rho > 0)
                    || (!isExactVacuum(cand) && !temperatureResolvable(cand)))
                {
                    cpos[c] = Real(0);
                    ++badLocal;
                }
            }
            PetscInt badGlobal = 0;
            PetscCallMPI(MPI_Allreduce
            (
                &badLocal, &badGlobal, 1, MPIU_INT, MPI_SUM, mesh.comm
            ));
            if (badGlobal == 0) break;
            PetscCall(reconstruction.exchangePositivity(cpos));
        }

        for (PetscInt f = 0; f < nf; ++f)
        {
            if (mesh.faceKind[f] == FaceKind::unused) continue;
            fpos[f] = faceFactor(f, cpos);
            if (fpos[f] < 1.0) ++nPosFaces;
        }
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.isOwned(c) && cpos[c] < 1.0) ++nPosLimited;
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

        //- Diagnostics: actual wave scale is the B3 donor factor times the
        //- symmetric B4 realizability factor.  Both are retained in the
        //- stored total face flux preF* below.
        Real th3 = 1.0;
        if (faceMassFlux[f] > 0)
        {
            th3 = buf.cellTheta[o];
        }
        else if (faceMassFlux[f] < 0)
        {
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                th3 = buf.cellTheta[nb];
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                th3 = reconstruction.neighborPacks[f].theta;
            }
        }
        if (th3 < 1.0) ++nThetaFaces;
        const Real p = buf.facePos[f];
        buf.faceTheta[f] = p*th3;

        //- B4 scales the complete wave + parcel face flux symmetrically, so
        //- the conservative update remains inside the realizable set even
        //- when the parcel part alone would violate it.
        fm[f]  = p*buf.preFm[f];
        fpv[f] = p*buf.preFpv[f];
        fe[f]  = p*buf.preFe[f];
    }

    //- Eq.(51): every face applies its wave flux F_W (the parcel part is
    //- already inside crossedMass/Energy/Momentum).  The face flux is never
    //- scaled by a representation switch: the wave channel is inactive only
    //- through the vacuum face mask.
    for (ConservedState& w : increment) w = ConservedState();
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real Vo = mesh.cellVolume[o];

        increment[o].rho  -= fm[f]/Vo;
        increment[o].rhoU -= fpv[f]/Vo;
        increment[o].rhoE -= fe[f]/Vo;

        if (mesh.faceKind[f] == FaceKind::internal)
        {
            const Real Vn = mesh.cellVolume[nb];
            increment[nb].rho  += fm[f]/Vn;
            increment[nb].rhoU += fpv[f]/Vn;
            increment[nb].rhoE += fe[f]/Vn;
        }
    }

    wallDiag.clear();
    wallDiagFace.clear();
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        const PetscInt patchIndex = mesh.facePatch[f];
        if (patchIndex < 0) continue;
        const PatchKind kind = mesh.patches[patchIndex].kind;
        if (kind != PatchKind::isothermalWall) continue;

        //- Wall mass closure: both wall closures carry zero wave mass flux
        //- by construction (the K0 incident/emitted balance for isothermal,
        //- the zeroed equilibrium group of the wallFace path for the rest).
        //- A nonzero residual is a closure defect: count it, do not modify
        //- the flux.
        if (faceMassFlux[f] != 0) ++nWallMassResidual;

        const Real s = dt*mesh.faceArea[f];
        if (!(s > VSMALL_)) continue;

        const Vec3 Fm = fpv[f]/s;
        const Real Fe = fe[f]/s;
        const Vec3 n  = mesh.faceNormal[f];
        //- Moving wall: q_w is the heat flux in the wall frame, so the work
        //- done by the wall on the gas, U_w.F_m, is removed.
        const Vec3 Uw = mesh.patches[patchIndex].U;

        WallProps::Data d;
        d.center = mesh.faceCenter[f];
        d.normal = n;
        d.polarAngle  = std::atan2(d.center.y, d.center.x)*180.0/3.14159265358979;
        if (d.polarAngle < 0) d.polarAngle += 360.0;
        d.area   = mesh.faceArea[f];
        d.eta = horizon.cellEta(static_cast<int>(o));
        d.a0  = horizon.A0Cell(static_cast<int>(o));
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
            d.normalHeight  = (aFace > VSMALL_) ? 2.0*vol/aFace : Real(0);
            d.aspectRatio = (d.normalHeight > VSMALL_) ? aFace/d.normalHeight : Real(0);
            d.wallMeanFreePath = props.meanFreePath(wallRhoF[f]);
            d.radiusOverMeanFreePath = (perim > VSMALL_ && d.wallMeanFreePath > VSMALL_)
                ? (vol/perim)/d.wallMeanFreePath : Real(0);
        }
        WallProps::evaluate(Fm, faceMom[f], Fe, faceEnergyFlux[f],
                           n, Uw, d);
        //- Tw is the IMPOSED wall temperature; the ghost state the face sees
        //- is reported separately as Tghost/rhoGhost.
        d.Tghost   = wallTF[f];
        d.rhoGhost = wallRhoF[f];
        d.Ughost   = wallUF[f];
        d.Tw = (mesh.patches[patchIndex].wallT > 0)
            ? mesh.patches[patchIndex].wallT : props.wallT;

        wallDiag.push_back(d);
        wallDiagFace.push_back(f);
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        const PetscInt patchIndex = mesh.facePatch[f];
        if (patchIndex < 0) continue;
        const PatchKind kind = mesh.patches[patchIndex].kind;
        //- One-cell periodic layers cancel pairwise inside the owner cell;
        //- they are not open boundary outflow and must stay out of the ledger.
        if (kind == PatchKind::periodic) continue;
        const Real s = dt*mesh.faceArea[f];
        boundary.ledger.addWave(kind, buf.faceTheta[f]*s*faceMassFlux[f]);
        boundary.ledger.addWaveEnergy
        (
            kind, buf.faceTheta[f]*s*(faceEnergyFlux[f] + wallCorrEnergy[f])
        );
        //- The parcel crossing is a real ledger entry.
        boundary.ledger.addParticle(kind, particleWorkspace.crossedMass[f]);
        boundary.ledger.addParticleEnergy(kind, particleWorkspace.crossedEnergy[f]);
    }

    if (nInterfaceFallbacks > 0)
    {
        WARN
        (
            "[wpd] step %d: %d interfaceState fallbacks (single-side or "
            "convex combination); check the reconstructed face states",
            static_cast<int>(step), static_cast<int>(nInterfaceFallbacks)
        );
    }
    if (nInvalidBaseCells > 0)
    {
        WARN
        (
            "[wpd] step %d: %d B4 base states (after parcels) have positive "
            "mass but non-realizable energy; the wave factor cannot repair "
            "these - see applyIncrement",
            static_cast<int>(step), static_cast<int>(nInvalidBaseCells)
        );
    }
    LOG
    (
        2, "[wpd] wave flux Eq.(57): dt=%.6e faces=%d "
        "thetaLimitedCells=%d thetaLimitedFaces=%d backtrack=%d "
        "positivityLimitedCells=%d positivityLimitedFaces=%d interfaceFallbacks=%d invalidBaseCells=%d wallMassResidual=%d",
        static_cast<double>(dt), static_cast<int>(nf),
        static_cast<int>(nThetaLimited), static_cast<int>(nThetaFaces),
        static_cast<int>(nEnergyBacktrack),
        static_cast<int>(nPosLimited), static_cast<int>(nPosFaces),
        static_cast<int>(nInterfaceFallbacks), static_cast<int>(nInvalidBaseCells),
        static_cast<int>(nWallMassResidual)
    );
    return PETSC_SUCCESS;
}

}
