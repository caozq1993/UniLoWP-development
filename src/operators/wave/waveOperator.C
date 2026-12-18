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
    particleBook(stepWorkspaceIn.particleMoments),
    increment(stepWorkspaceIn.increment),
    horizon(stepWorkspaceIn.kinetic.horizon),
    nu(stepWorkspaceIn.kinetic.nu),
    cellGradients(stepWorkspaceIn.cellGradients),
    particleWorkspace(particleWorkspaceIn),
    boundary(boundaryRuntimeIn),
    nd(meshIn.dim),
    wallSolve(meshIn, propsIn, gasIn, boundaryConditionsIn, stepWorkspaceIn, boundaryRuntimeIn)
{}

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

        //- One-sided vacuum: the dead side is zeroed above, so interfaceState
        //- returns the conservative-compatibility half-space target of the
        //- live side.  The wave share enters only through the face A0/A1
        //- weights supplied below, never baked into a projected state.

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

        //- Face horizon closure: both-live uses the paper face ratio
        //- eta_ij = T_ij*nu_ij; one-sided vacuum takes the live-side cell
        //- eta/nu directly (the vacuum side has no relaxation state and must
        //- not force the harmonic mean nu_ij -> 0).  Both-dead stays zero.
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
                dL, dR, nuFace
            );
        }
        else if (liveOwner)
        {
            fw = KineticHorizon::singleSidedFace
            (
                horizon.cellEta(static_cast<int>(o)), nu[o]
            );
        }
        else if (liveNeighbor)
        {
            fw = KineticHorizon::singleSidedFace
            (
                horizon.cellEta(static_cast<int>(nb)), nu[nb]
            );
        }

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, faceGradient, false,
            fw, dt, fluxFace, false, &nInterfaceFallbacks
        );
        faceMassFlux[f] = fluxFace[0];
        faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = fluxFace[1 + nd];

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

        //- One-sided vacuum: dead side is zeroed above; interfaceState on the
        //- canonical pair returns the half-space target of the live side and
        //- the face A0/A1 comes from the live cell below.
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
        //- truncated.  Both-live uses the face closure; one-sided vacuum uses
        //- the live cell directly (local owner or remote pack copy).
        const Real tOwner = horizon.horizonTime(static_cast<int>(o));
        FaceWeights fw;
        if (liveOwner && liveGhost)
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
                flip ? neighborPack.cellTemperature : tOwner,
                flip ? tOwner  : neighborPack.cellTemperature,
                dL, dR, nuFace
            );
        }
        else if (liveOwner)
        {
            fw = KineticHorizon::singleSidedFace
            (
                horizon.cellEta(static_cast<int>(o)), nu[o]
            );
        }
        else if (liveGhost)
        {
            fw = KineticHorizon::singleSidedFace(neighborPack.cellEta, neighborPack.nu);
        }

        Real fluxFace[NQMAX] = {};
        waveFlux
        (
            0, nd, gas, totL, totR, faceGradient, false,
            fw, dt, fluxFace, false, &nInterfaceFallbacks
        );

        //- Canonical F points from the lower-rank cell to the higher one; the
        //- local outward flux is +F on the lower rank and -F on the higher one.
        const Real sgn = flip ? Real(-1) : Real(1);
        faceMassFlux[f]   = sgn*fluxFace[0];
        faceMom[f]    = sgn*globalMomentumFlux(fluxFace, e, nd);
        faceEnergyFlux[f] = sgn*fluxFace[1 + nd];
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::boundary) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        const bool liveOwner = isResolvable(total[o]);
        const PetscInt patchIndex = mesh.facePatch[f];
        const bool vacPatch = patchIndex >= 0
            && mesh.patches[patchIndex].kind == PatchKind::vacuum;
        const bool mirrorPatch = patchIndex >= 0
            && (mesh.patches[patchIndex].kind == PatchKind::symmetry
                || mesh.patches[patchIndex].kind == PatchKind::wedge
                || mesh.patches[patchIndex].kind == PatchKind::slipWall);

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
        if (liveOwner && !vacPatch)
        {
            ifs = interfaceState(0, nd, gas, totL, consR, &nInterfaceFallbacks);
            consGradToPrim(gc, ifs.rho, ifs.U, ifs.T, gas, 0, faceGradient);
            const FaceTangentialGradient& tangentialGrad = reconstruction.faceTangentialGrad(f);
            fillTangentialGrad(faceGradient, tangentialGrad, e, nd);
        }
        //- A vacuum boundary is a one-sided live-vacuum face: there is no
        //- two-sided spatial reconstruction, so a_ij = 0 and (Eq.55) gives
        //- lambda_t = 0, hence faceGradient = 0 and Mdt = 0.  The wave flux reduces
        //- to A0_live * F_E(U_Gamma) with U_Gamma the half-space
        //- compatibility target of the live owner.

        //- Wall rule: no exterior fluid cell exists, so the owner cell
        //- supplies eta and nu of the face.  A vacuum patch uses the same
        //- one-sided live-cell closure.
        const FaceWeights fw = liveOwner
            ? (vacPatch
                ? KineticHorizon::singleSidedFace
                  (
                      horizon.cellEta(static_cast<int>(o)),
                      nu[o]
                  )
                : KineticHorizon::wallFace
                  (
                      horizon.cellEta(static_cast<int>(o)),
                      nu[o]
                  ))
            : FaceWeights{};

        //- Solid wall: ghost-cell WPD-II Eq.(45)-(46).  The imposed wall
        //- state supplies the half-space equilibrium, A0 weights it, and
        //- waveFlux carries the A1 NS/Shakhov and Mdt wall terms.
        if (patchIndex >= 0 && mesh.patches[patchIndex].kind == PatchKind::isothermalWall)
        {
            Real fluxFace[NQMAX] = {};
            waveFlux
            (
                0, nd, gas, totL, consR, faceGradient, wf.boundaryConditionIsWall,
                fw, dt, fluxFace, false, &nInterfaceFallbacks
            );
            faceMassFlux[f]   = fluxFace[0];
            faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
            faceEnergyFlux[f] = fluxFace[1 + nd];
        }
        else
        {
            Real fluxFace[NQMAX] = {};
            //- The ghost state is imposed, so both half spaces use the owner
            //- cell's face weights.
            waveFlux
            (
                0, nd, gas, totL, consR, faceGradient, wf.boundaryConditionIsWall,
                fw, dt, fluxFace, wf.mirror, &nInterfaceFallbacks
            );
            faceMassFlux[f]   = fluxFace[0];
            faceMom[f]    = globalMomentumFlux(fluxFace, e, nd);
            faceEnergyFlux[f] = fluxFace[1 + nd];
        }
        if (patchIndex >= 0 && mesh.patches[patchIndex].kind == PatchKind::vacuum
            && faceMassFlux[f] < 0)
        {
            faceMassFlux[f]   = Real(0);
            faceMom[f]    = Vec3(0, 0, 0);
            faceEnergyFlux[f] = Real(0);
        }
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
        std::vector<Real>& outWaveMass = buf.outWaveMass;
        std::vector<Real>& outWaveEnergy = buf.outWaveEnergy;
        std::vector<Vec3>& outWaveMomentum = buf.outWaveMom;
        //- Written by the boundary completion below, hence not const.
        std::vector<Real>& outParticleMass = buf.outParticleMass;
        std::vector<Real>& outParticleEnergy = buf.outParticleEnergy;
        std::vector<Vec3>& outParticleMomentum = buf.outParticleMomentum;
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
            if (!mesh.isOwned(o)) continue;
            //- crossedMass/Energy/Momentum are already step masses (kg), the
            //- same unit as s*faceMassFlux; they must not be multiplied by the
            //- face step volume again.
            const Real particleMass = particleWorkspace.crossedMass[f];
            if (particleMass > 0) continue;   //- already booked by the B3 pass
            outParticleMass[o] += particleMass;
            outParticleEnergy[o] += particleWorkspace.crossedEnergy[f];
            outParticleMomentum[o] += particleWorkspace.crossedMomentum[f];
        }

        //- Vacuum-side exemption: an empty cell has no outflow to protect,
        //- so internal faces touching it use the live side's factor.  Keep
        //- the symmetric minimum on processor faces (remote state unseen).
        std::vector<char> vacFlag(static_cast<std::size_t>(nc), 0);
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.isOwned(c)) continue;
            const Real Ar = total[c].rho*mesh.cellVolume[c]
                          - buf.outParticleMass[c];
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
                ph = std::min(ph, reconstruction.neighborPacks[f].positivityFactor);
            }
            return ph;
        };

        //- Wave outflow of every cell for the given cell factors.
        auto accumulate = [&](const std::vector<Real>& cfac)
        {
            std::fill(outWaveMass.begin(), outWaveMass.end(), Real(0));
            std::fill(outWaveEnergy.begin(), outWaveEnergy.end(), Real(0));
            std::fill(outWaveMomentum.begin(), outWaveMomentum.end(), Vec3(0, 0, 0));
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
                const Real waveMass = ph*s*faceMassFlux[f];
                const Real waveEnergy = ph*s*faceEnergyFlux[f];
                const Vec3 waveMomentum = ph*s*faceMom[f];
                if (mesh.faceKind[f] == FaceKind::boundary)
                {
                    //- Single-sided: the owner books the full signed flux,
                    //- scaled by its own factor and including the wall
                    //- particle correction (both share the applied th).  A
                    //- wall face (waveMass = 0) still books its momentum/energy
                    //- exchange, which the realizability quadratic below
                    //- must see.
                    outWaveMass[o] += waveMass;
                    outWaveEnergy[o] += waveEnergy + ph*s*wallCorrEnergy[f];
                    outWaveMomentum[o] += waveMomentum + ph*s*wallCorrMom[f];
                }
                else if (waveMass > 0)
                {
                    outWaveMass[o] += waveMass; outWaveEnergy[o] += waveEnergy; outWaveMomentum[o] += waveMomentum;
                }
                else if (waveMass < 0 && twoSided)
                {
                    outWaveMass[nb] -= waveMass; outWaveEnergy[nb] -= waveEnergy; outWaveMomentum[nb] -= waveMomentum;
                }
            }
        };

        //- Largest beta in [0,1] that keeps
        //-     Q(beta) = (AE + beta*BE)(Ar + beta*Br) - |Am + beta*Bm|^2/2
        //- positive, with the state after the parcel update as beta = 0.
        auto cellFactor = [&](const PetscInt c) -> Real
        {
            const ConservedState& w = total[c];
            const Real V = mesh.cellVolume[c];
            const Real Ar = w.rho*V - outParticleMass[c];
            const Real AE = w.rhoE*V - outParticleEnergy[c];
            const Vec3 Am = w.rhoU*V - outParticleMomentum[c];
            if (!(Ar > 0)) return Real(0);
            const Real c0 = AE*Ar - 0.5*magSqr(Am);

            const Real Br = -outWaveMass[c];
            const Real BE = -outWaveEnergy[c];
            const Vec3 Bm = -outWaveMomentum[c];
            const Real bq = AE*Br + Ar*BE - (Am & Bm);
            const Real aq = BE*Br - 0.5*magSqr(Bm);

            //- Broken base (c0 <= 0): no beta can preserve it, so choose
            //- the beta in [0,1] maximizing Q; any residual failure is caught
            //- by the audited positivityFallback in applyIncrement.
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
            if (!mesh.isOwned(c)) continue;
            //- Base-state defect diagnostic: positive remaining mass whose
            //- energy/momentum combination is not realizable.  Scaling the
            //- wave update cannot repair this (the defect is already in the
            //- base), so count it; applyIncrement reports or repairs it
            //- through its audited fallback paths.
            const Real Vc = mesh.cellVolume[c];
            const Real ArB = total[c].rho*Vc - outParticleMass[c];
            const Real AEB = total[c].rhoE*Vc - outParticleEnergy[c];
            const Vec3 AmB = total[c].rhoU*Vc - outParticleMomentum[c];
            if (ArB > 0 && !(AEB*ArB - 0.5*magSqr(AmB) > 0)) ++nInvalidBaseCells;
            cpos[c] = cellFactor(c);
        }

        Real loLocal = 1.0;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (mesh.isOwned(c)) loLocal = std::min(loLocal, cpos[c]);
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
            PetscCall(reconstruction.exchangePositivity(cpos));
            for (int it = 0; it < 3; ++it)
            {
                accumulate(cpos);
                Real dropLocal = 0;
                for (PetscInt c = 0; c < nc; ++c)
                {
                    if (!mesh.isOwned(c)) continue;
                    const Real b = cellFactor(c);
                    if (b < cpos[c])
                    {
                        dropLocal = std::max(dropLocal, cpos[c] - b);
                        cpos[c] = b;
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
        const Real s = dt*mesh.faceArea[f];

        //- Donor-based face factor: only the cell losing wave mass is
        //- throttled; the receiving side keeps its full inflow.
        Real th = 1.0;
        if (faceMassFlux[f] > 0)
        {
            th = buf.cellTheta[o];
        }
        else if (faceMassFlux[f] < 0)
        {
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                th = buf.cellTheta[nb];
            }
            else if (mesh.faceKind[f] == FaceKind::processor)
            {
                th = reconstruction.neighborPacks[f].theta;
            }
        }
        buf.faceTheta[f] = th;
        if (th < 1.0) ++nThetaFaces;
        //- B4: the positivity factor is symmetric, so the same value scales
        //- the flux on both sides of the face and the update stays
        //- conservative.
        th = std::min(th, buf.facePos[f]);
        buf.faceTheta[f] = th;

        fm[f]  = th*s*faceMassFlux[f]   + particleWorkspace.crossedMass[f];
        fpv[f] = th*(s*faceMom[f] + s*wallCorrMom[f])
               + particleWorkspace.crossedMomentum[f];
        fe[f]  = th*(s*faceEnergyFlux[f] + s*wallCorrEnergy[f])
               + particleWorkspace.crossedEnergy[f];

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
