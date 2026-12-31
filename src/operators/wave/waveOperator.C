#include "operators/wave/waveOperator.H"

#include "numerics/flux.H"
#include "numerics/kineticModel.H"
#include "core/logging.H"
#include "numerics/faceState.H"
#include "operators/wave/wallProps.H"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace unilowp
{

namespace
{
//- WPD-II face-state relaxation time: nu_face = p_face/mu(T_face),
//- with mu(T) = referenceViscosity*(T/referenceTemperature)^omega.  This is used only on both-live
//- interfaces; wall/single-sided vacuum closures keep their own rules.
inline Real faceCollisionFrequency
(
    const WaveInterfaceState& waveState,
    const CaseConfig&    props,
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
    const CaseConfig&          propsIn,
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
    reconstruction(reconstructionIn),
    total(runStateIn.total),
    quiet(runStateIn.quiet),
    increment(stepWorkspaceIn.increment),
    horizon(stepWorkspaceIn.kinetic.horizon),
    nu(stepWorkspaceIn.kinetic.nu),
    particleWorkspace(particleWorkspaceIn),
    boundary(boundaryRuntimeIn),
    nd(meshIn.dim),
    wallSolve(meshIn, propsIn, gasIn, boundaryConditionsIn, stepWorkspaceIn, boundaryRuntimeIn),
    positivityLimiter(meshIn, reconstructionIn)
{
    LOG(0, "[wpd] interior wave flux: WPD-I Eq.(56)-(59) integral closure");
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
    buf.faceStepMass.assign(nFaces, Real(0));
    buf.faceStepEnergy.assign(nFaces, Real(0));
    buf.faceStepMomentum.assign(nFaces, Vec3(0, 0, 0));
    buf.wavePreFm.assign(nFaces, Real(0));
    buf.wavePreFe.assign(nFaces, Real(0));
    buf.facePos.assign(nFaces, Real(1));
    buf.outWaveMass.assign(mesh.nCells, Real(0));
    buf.outWaveEnergy.assign(mesh.nCells, Real(0));
    buf.outWaveMom.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.outParticleMass.assign(mesh.nCells, Real(0));
    buf.outParticleEnergy.assign(mesh.nCells, Real(0));
    buf.outParticleMomentum.assign(mesh.nCells, Vec3(0, 0, 0));
    buf.cellTheta.assign(mesh.nCells, Real(1));
}

void WaveOperator::initializeWallDiagnostics()
{
    wallDiag.clear();
    wallDiagFace.clear();
}

Real WaveOperator::computeCellNu(const int c) const
{
    if (nu[c] > 0 && std::isfinite(nu[c])) return nu[c];
    const Real tc = horizon.horizonTime(c);
    return (tc > VSMALL) ? horizon.cellEta(c)/tc : Real(0);
}

PetscErrorCode WaveOperator::computeInternalWaveFaces
(
    const Real dt,
    const PetscInt nf,
    const Vec3& planeNormal
)
{
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::internal) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real A = mesh.faceArea[f];
        PetscCheck(A > VSMALL, mesh.comm, PETSC_ERR_PLIB,
                   "zero-area internal face %d", static_cast<int>(f));

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        const bool liveOwner  = isResolvable(total[o]);
        const bool liveNeighbor = isResolvable(total[nb]);

        ConservedState totL = reconstruction.faceState(total, true,  o, f, e);
        ConservedState totR = reconstruction.faceState(total, false, nb, f, e);

        if (!liveOwner)  totL = ConservedState();
        if (!liveNeighbor) totR = ConservedState();

        //- One-sided vacuum: a non-realizable side is zeroed and contributes
        //- zero emission; the live side carries trajectory weight
        //- w = 1-exp(-T_ij*nu).

        WaveInterfaceState interfaceSt;
        FaceGradient faceGradient;
        if (liveOwner && liveNeighbor)
        {
            const Vec3 dCell = mesh.cellCenter[nb] - mesh.cellCenter[o];
            //- Normal-projected center distance: dividing by the full center
            //- line would leak tangential variation into the normal NS stress
            //- on long thin cells.
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL, mesh.comm, PETSC_ERR_PLIB,
                       "degenerate cell-centre distance at face %d",
                       static_cast<int>(f));
            const Real invLenCellCenters = 1.0/lenNormal;

            ConservedState cellOwner = total[o];
            cellOwner.rhoU = globalToFaceFrame(total[o].rhoU, e, nd);
            ConservedState cellNeighbor = total[nb];
            cellNeighbor.rhoU = globalToFaceFrame(total[nb].rhoU, e, nd);

            interfaceSt = interfaceState(0, nd, gas, totL, totR, &nInterfaceFallbacks);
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
                consGradToPrim(gc, interfaceSt.rho, interfaceSt.U, interfaceSt.T, gas, 0, faceGradient);
            }
            const FaceTangentialGradient& tangentialGrad = reconstruction.faceTangentialGrad(f);
            fillTangentialGrad(faceGradient, tangentialGrad, e, nd);
            applySkewCorrection(faceGradient, dCell, e, nd);
        }

        //- Face trajectory weights w_k = 1-exp(-T_ij nu_k) from internalFace()
        //- (w_vac = 0 on a non-live vacuum side), consumed by waveFluxIntegral
        //- and by the quiet-background subtraction.
        const Real etaO = horizon.cellEta(static_cast<int>(o));
        const Real etaN = horizon.cellEta(static_cast<int>(nb));
        const ConservedState fullL = totL;
        const ConservedState fullR = totR;
        FaceWeights fw;
        if (liveOwner && liveNeighbor)
        {
            const Real nuFace = faceCollisionFrequency(interfaceSt, props, gas);
            const Vec3& nrm = mesh.faceNormal[f];
            const Real dL = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[o]) & nrm), VSMALL);
            const Real dR = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[nb]) & nrm), VSMALL);
            fw = KineticHorizon::internalFace
            (
                horizon.horizonTime(static_cast<int>(o)),
                horizon.horizonTime(static_cast<int>(nb)),
                dL, dR, computeCellNu(o), computeCellNu(nb), nuFace
            );
        }
        else if (liveOwner)
        {
            fw = KineticHorizon::singleSidedFace
            (
                etaO, computeCellNu(o)
            );
            fw.weightL = fw.A0Face;
            fw.weightR = 0;
        }
        else if (liveNeighbor)
        {
            fw = KineticHorizon::singleSidedFace
            (
                etaN, computeCellNu(nb)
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

        Real fluxFace[NQMAX] = {};
        const WaveInterfaceState stG0 = targetG0HalfSpace(0, nd, gas, fullL, fullR);
        const Real nuIj = faceCollisionFrequency(stG0, props, gas);
        const Real tO = horizon.horizonTime(static_cast<int>(o));
        const Real tN = horizon.horizonTime(static_cast<int>(nb));
        const Real dLo = std::max(std::fabs((mesh.faceCenter[f] - mesh.cellCenter[o]) & e[0]), VSMALL);
        const Real dRn = std::max(std::fabs((mesh.faceCenter[f] - mesh.cellCenter[nb]) & e[0]), VSMALL);
        Real hTimeFace = tO;
        if (liveOwner && liveNeighbor) hTimeFace = (dRn*tO + dLo*tN)/(dLo + dRn);
        else if (!liveOwner && liveNeighbor) hTimeFace = tN;

        const bool ok = waveFluxIntegral
        (
            0, nd, gas, fullL, fullR, faceGradient,
            fw.weightL, fw.weightR, nuIj, hTimeFace, dt, fluxFace
        );
        PetscCheck(ok, mesh.comm, PETSC_ERR_LIB, "WPD-I integral wave flux moment evaluation failed");
        faceMassFlux[f] = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = fluxFace[1 + nd];

        //- Analytic background decomposition: between two unperturbed
        //- background-component cells the equilibrium Euler flux is known
        //- and divergence-free, so subtract it to make the background
        //- well-balanced to roundoff while preserving perturbation flux.
        if (quiet.isQuiescentInterface(o, nb))
        {
            const Real wbg = Real(0.5)*(fw.weightL + fw.weightR);
            subtractBackgroundEulerFlux
            (
                quiet.background(o), gas, mesh.faceNormal[f], wbg,
                faceMassFlux[f], faceMom[f], faceEnergyFlux[f]
            );
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode WaveOperator::computeProcessorWaveFaces
(
    const Real dt,
    const PetscInt nf,
    const Vec3& planeNormal
)
{
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;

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

        //- One-sided vacuum weights: each canonical side carries its own
        //- weight and the absent side has w = 0.
        const ConservedState totL = flip ? totOther : totLocal;
        const ConservedState totR = flip ? totLocal : totOther;

        WaveInterfaceState interfaceSt;
        FaceGradient faceGradient;
        if (liveOwner && liveGhost)
        {
            const Vec3 dCell = mesh.cellCenter[ghost] - mesh.cellCenter[o];
            const Real lenNormal = std::fabs(dCell & e[0]);
            PetscCheck(lenNormal > VSMALL, mesh.comm, PETSC_ERR_PLIB,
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

            interfaceSt = interfaceState(0, nd, gas, totL, totR, &nInterfaceFallbacks);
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
                consGradToPrim(gc, interfaceSt.rho, interfaceSt.U, interfaceSt.T, gas, 0, faceGradient);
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
        const Real nuOwner = computeCellNu(o);
        const Real nuGhost = (neighborPack.nu > 0 && std::isfinite(neighborPack.nu))
            ? neighborPack.nu
            : ((neighborPack.cellTemperature > VSMALL)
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
            const Real nuFace = faceCollisionFrequency(interfaceSt, props, gas);
            const Real dOwner = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[o]) & e[0]), VSMALL);
            const Real dGhost = std::max(std::fabs(
                (mesh.faceCenter[f] - mesh.cellCenter[ghost]) & e[0]),
                VSMALL);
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

        Real fluxFace[NQMAX] = {};
        const WaveInterfaceState stG0 = targetG0HalfSpace(0, nd, gas, fullL, fullR);
        const Real nuIj = faceCollisionFrequency(stG0, props, gas);
        const Real tL = flip ? neighborPack.cellTemperature : tOwner;
        const Real tR = flip ? tOwner : neighborPack.cellTemperature;
        const PetscInt cellLIdx = flip ? ghost : o;
        const PetscInt cellRIdx = flip ? o : ghost;
        const Real dLc = std::max(std::fabs((mesh.faceCenter[f] - mesh.cellCenter[cellLIdx]) & e[0]), VSMALL);
        const Real dRc = std::max(std::fabs((mesh.faceCenter[f] - mesh.cellCenter[cellRIdx]) & e[0]), VSMALL);
        Real hTimeFace = tL;
        if (liveL && liveR) hTimeFace = (dRc*tL + dLc*tR)/(dLc + dRc);
        else if (!liveL && liveR) hTimeFace = tR;

        const bool ok = waveFluxIntegral
        (
            0, nd, gas, fullL, fullR, faceGradient,
            fw.weightL, fw.weightR, nuIj, hTimeFace, dt, fluxFace
        );
        PetscCheck(ok, mesh.comm, PETSC_ERR_LIB, "WPD-I processor integral wave flux moment evaluation failed");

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
        if (quiet.isQuiescentInterfaceCode(o, neighborPack.cellMode))
        {
            const Real wbg = Real(0.5)*(fw.weightL + fw.weightR);
            subtractBackgroundEulerFlux
            (
                quiet.background(o), gas, mesh.faceNormal[f], wbg,
                faceMassFlux[f], faceMom[f], faceEnergyFlux[f]
            );
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode WaveOperator::computeBoundaryWaveFaces
(
    const Real dt,
    const PetscInt nf,
    const Vec3& planeNormal
)
{
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;
    std::vector<Vec3>& wallCorrMom    = buf.wallCorrMom;
    std::vector<Real>& wallCorrEnergy = buf.wallCorrEnergy;
    std::vector<Real>& wallRhoF       = buf.wallRhoF;
    std::vector<Real>& wallTF         = buf.wallTF;
    std::vector<Vec3>& wallUF         = buf.wallUF;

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

        //- Face-normal conserved gradient from the owner cell centre to the
        //- imposed ghost state, used by the A1 group below.
        ConservedState cellOwner = total[o];
        cellOwner.rhoU = globalToFaceFrame(total[o].rhoU, e, nd);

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

        //- Boundary weights for the WPD-II ghost-cell boundary closure.
        //- Solid walls use the one-sided WPD-II wall closure (A0/A1/tau from
        //- the owner cell); other boundaries take the owner and ghost
        //- trajectory weights from the face horizon with ghost collision
        //- frequency from the imposed ghost state.
        FaceWeights fw;
        if (liveOwner)
        {
            if (wf.boundaryConditionIsWall)
            {
                fw = KineticHorizon::wallFace
                (
                    horizon.cellEta(static_cast<int>(o)),
                    computeCellNu(o)
                );
            }
            else
            {
                const Real nuOwner = computeCellNu(o);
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

    return PETSC_SUCCESS;
}

PetscErrorCode WaveOperator::applyWaveDonorBudget
(
    const Real dt,
    const PetscInt nf
)
{
    //- Wave mass limiter: scale only the wave part so the donor cell
    //- cannot lose more mass than remains after its parcels leave.  The
    //- donor factor is exchanged to ghost cells and applied per face.
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;

    nThetaLimited = 0;
    nEnergyLimited = 0;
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

            Real thMass = 1.0;
            if (outWaveMass[c] > budget)
            {
                thMass = (outWaveMass[c] > VSMALL) ? budget/outWaveMass[c] : Real(0);
            }

            //- Closed-form wave-outflow factor enforcing positive density and
            //- positive internal energy jointly along the wave-only ray.
            const WaveOutflowLimiter::Inputs budgetIn
            {
                w, V,
                outWaveMass[c], outWaveEnergy[c], outWaveMomentum[c],
                outParticleMass[c], outParticleEnergy[c], outParticleMomentum[c]
            };
            const Real th = outflowLimiter.factor(budgetIn);
            if (th < thMass) ++nEnergyLimited;
            if (th < 1.0) ++nThetaLimited;
            ctheta[c] = th;
        }

        PetscCall(reconstruction.exchangeTheta(ctheta));
    }

    return PETSC_SUCCESS;
}

PetscErrorCode WaveOperator::applyPositivityAndAccumulate
(
    const Real dt,
    const PetscInt nf
)
{
    //- Symmetric positivity limiter: closed-form ray bounds and monotone
    //- fixed-point coupling in standalone module (no fixed loop counts).
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;
    std::vector<Vec3>& wallCorrMom    = buf.wallCorrMom;
    std::vector<Real>& wallCorrEnergy = buf.wallCorrEnergy;
    std::vector<Real>& faceStepMass   = buf.faceStepMass;
    std::vector<Real>& faceStepEnergy = buf.faceStepEnergy;
    std::vector<Vec3>& faceStepMomentum = buf.faceStepMomentum;

    const FluxPositivityLimiter::Inputs posIn
    {
        dt,
        faceMassFlux, faceEnergyFlux, faceMom,
        wallCorrMom, wallCorrEnergy,
        buf.cellTheta,
        particleWorkspace.crossedMass,
        particleWorkspace.crossedMomentum,
        particleWorkspace.crossedEnergy,
        total
    };
    FluxPositivityLimiter::Outputs posOut
    {
        buf.facePos,
        buf.faceStepMass, buf.faceStepMomentum, buf.faceStepEnergy,
        buf.wavePreFm, buf.wavePreFe
    };
    PetscCall(positivityLimiter.apply(posIn, posOut));
    nPosLimited = positivityLimiter.posLimitedCells();
    nPosFaces = positivityLimiter.posLimitedFaces();
    nInvalidBaseCells = positivityLimiter.invalidBaseCells();

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];

        //- Diagnostics: donor theta factor of the wave flux; count faces whose
        //- donor-limited theta is below 1.
        Real waveTheta = 1.0;
        if (faceMassFlux[f] > 0)
        {
            waveTheta = buf.cellTheta[o];
        }
        else if (faceMassFlux[f] < 0)
        {
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                waveTheta = buf.cellTheta[nb];
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                waveTheta = reconstruction.neighborPacks[f].theta;
            }
        }
        if (waveTheta < 1.0) ++nThetaFaces;
    }

    //- The positivity factor scales the complete wave + parcel face flux
    //- symmetrically so the candidate ray retains its U(0)=total[c] anchor.
    //- The boundary ledger books the matching p-scaled wave and parcel
    //- components separately.
    //- Eq.(51): apply the symmetric positivity-scaled face flux (internal faces
    //- share the exact same faceStep* value on both sides, so interior sum cancels).
    for (ConservedState& w : increment) w = ConservedState();
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o  = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real Vo = mesh.cellVolume[o];

        increment[o].rho  -= faceStepMass[f]/Vo;
        increment[o].rhoU -= faceStepMomentum[f]/Vo;
        increment[o].rhoE -= faceStepEnergy[f]/Vo;

        if (mesh.faceKind[f] == FaceKind::internal)
        {
            const Real Vn = mesh.cellVolume[nb];
            increment[nb].rho  += faceStepMass[f]/Vn;
            increment[nb].rhoU += faceStepMomentum[f]/Vn;
            increment[nb].rhoE += faceStepEnergy[f]/Vn;
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode WaveOperator::computeWallAndBoundaryLedger
(
    const Real dt,
    const PetscInt step,
    const PetscInt nf
)
{
    std::vector<Real>& faceMassFlux   = buf.faceMassFlux;
    std::vector<Real>& faceEnergyFlux = buf.faceEnergyFlux;
    std::vector<Vec3>& faceMom        = buf.faceMom;
    std::vector<Real>& wallRhoF       = buf.wallRhoF;
    std::vector<Real>& wallTF         = buf.wallTF;
    std::vector<Vec3>& wallUF         = buf.wallUF;
    std::vector<Real>& faceStepEnergy = buf.faceStepEnergy;
    std::vector<Vec3>& faceStepMomentum = buf.faceStepMomentum;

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
        if (!(s > VSMALL)) continue;

        const Vec3 wallMomFlux = faceStepMomentum[f]/s;
        const Real wallEnergyFlux = faceStepEnergy[f]/s;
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
            d.normalHeight  = (aFace > VSMALL) ? 2.0*vol/aFace : Real(0);
            d.aspectRatio = (d.normalHeight > VSMALL) ? aFace/d.normalHeight : Real(0);
            d.wallMeanFreePath = props.meanFreePath(wallRhoF[f]);
            d.radiusOverMeanFreePath = (perim > VSMALL && d.wallMeanFreePath > VSMALL)
                ? (vol/perim)/d.wallMeanFreePath : Real(0);
        }
        WallProps::evaluate(wallMomFlux, faceMom[f], wallEnergyFlux, faceEnergyFlux[f],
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
        //- Book the same p-scaled components that entered faceStep* above:
        //- wave = p*wavePre, parcel = p*crossed.  Metering unscaled crossedMass
        //- here previously under/over-counted parcel boundary flux whenever p<1.
        const Real p = buf.facePos[f];
        boundary.ledger.addWave(kind, p*buf.wavePreFm[f]);
        boundary.ledger.addWaveEnergy(kind, p*buf.wavePreFe[f]);
        boundary.ledger.addParticle(kind, p*particleWorkspace.crossedMass[f]);
        boundary.ledger.addParticleEnergy(kind, p*particleWorkspace.crossedEnergy[f]);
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
            "[wpd] step %d: %d positivity base states (after parcels) have positive "
            "mass but non-realizable energy; the wave factor cannot repair "
            "these - see applyIncrement",
            static_cast<int>(step), static_cast<int>(nInvalidBaseCells)
        );
    }
    LOG
    (
        2, "[wpd] wave flux Eq.(57): dt=%.6e faces=%d "
        "thetaLimitedCells=%d thetaLimitedFaces=%d energyLimited=%d "
        "positivityLimitedCells=%d positivityLimitedFaces=%d interfaceFallbacks=%d invalidBaseCells=%d wallMassResidual=%d",
        static_cast<double>(dt), static_cast<int>(nf),
        static_cast<int>(nThetaLimited), static_cast<int>(nThetaFaces),
        static_cast<int>(nEnergyLimited),
        static_cast<int>(nPosLimited), static_cast<int>(nPosFaces),
        static_cast<int>(nInterfaceFallbacks), static_cast<int>(nInvalidBaseCells),
        static_cast<int>(nWallMassResidual)
    );

    return PETSC_SUCCESS;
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
    //- Tangential derivatives come from the limited primitive
    //- Green-Gauss slopes; see reconstruction.C.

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

    //- Face states come from the reconstructor, which degrades to first order
    //- when a linear reconstruction is not realizable; no floor is applied
    //- here.  Each stage operates on the shared scratch arrays in buf.
    PetscCall(computeInternalWaveFaces(dt, nf, planeNormal));
    PetscCall(computeProcessorWaveFaces(dt, nf, planeNormal));
    PetscCall(computeBoundaryWaveFaces(dt, nf, planeNormal));
    PetscCall(applyWaveDonorBudget(dt, nf));
    PetscCall(applyPositivityAndAccumulate(dt, nf));
    PetscCall(computeWallAndBoundaryLedger(dt, step, nf));

    return PETSC_SUCCESS;
}

}
