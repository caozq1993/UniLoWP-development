#include "numerics/wallSolve.H"

#include "numerics/flux.H"

#include <cmath>

namespace wpd
{

WallSolve::WallSolve
(
    const Mesh&           meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BoundaryConditionSet&          boundaryConditionsIn,
    StepWorkspace&        stepWorkspaceIn,
    BoundaryRuntime&      boundaryRuntimeIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn),
    boundaryConditions(boundaryConditionsIn),
    particleBook(stepWorkspaceIn.particleMoments),
    cellGradients(stepWorkspaceIn.cellGradients),
    boundary(boundaryRuntimeIn)
{}


PetscErrorCode WallSolve::solve
(
    const PetscInt face,
    const PrimitiveState&    primL,
    const Vec3     e[3],
    WallFace&      out
) const
{
    const PetscInt o = mesh.faceOwner[face];

    const PetscInt patchIndex = mesh.facePatch[face];
    PetscCheck(patchIndex >= 0, mesh.comm, PETSC_ERR_PLIB,
               "boundary face %d has no patch", static_cast<int>(face));
    const MeshPatch& patch = mesh.patches[patchIndex];
    const BoundaryCondition& bc = boundaryConditions[patchIndex];

    const Real lenFaceCenter = mag(mesh.faceCenter[face] - mesh.cellCenter[o]);
    PetscCheck(lenFaceCenter > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
               "degenerate boundary face distance at face %d",
               static_cast<int>(face));
    const Real lenFaceNormal = std::fabs(
        (mesh.cellCenter[o] - mesh.faceCenter[face]) & mesh.faceNormal[face]);
    //- A centroid whose normal projection misses the face is degenerate;
    //- fall back to the Euclidean distance instead of dividing by zero.
    const Real distNormal = (lenFaceNormal > VSMALL_) ? lenFaceNormal : lenFaceCenter;

    const PetscInt dimension = mesh.dim;
    out.normalDistance     = distNormal;
    out.isWall = static_cast<PetscBool>(patch.kind == PatchKind::isothermalWall);
    out.mirror = static_cast<PetscBool>
    (
        patch.kind == PatchKind::symmetry
        || patch.kind == PatchKind::wedge
        || patch.kind == PatchKind::adiabaticSpecularWall
    );

    GhostIn gi;
    gi.patch    = &patch;
    gi.interiorDensity    = primL.rho;
    gi.interiorVelocity    = faceFrameToGlobal(primL.U, e, dimension);  // GLOBAL velocity
    gi.interiorTemperature    = primL.T;
    gi.n     = e[0];
    for (int k = 0; k < 3; ++k) gi.e[k] = e[k];
    gi.dimension    = dimension;
    gi.nDOF  = gas.nDOF;
    gi.dof   = gas.dof();
    gi.gasConstant  = gas.R;
    gi.wallT = (patch.wallT > 0) ? patch.wallT : props.wallT;
    gi.wallAccommodation = props.wallAccommodation;

    GhostOut go;
    bc.computeGhostState(gi, go);
    out.ghost = go.state;
    out.boundaryConditionIsWall = static_cast<PetscBool>(go.isWall);

    PrimitiveState primR;
    conservedToPrimitive(out.ghost, gas, primR);

    if (out.isWall)
    {
        out.rhoGhost = primR.rho;
        out.Tghost   = primR.T;
        out.Ughost   = faceFrameToGlobal(primR.U, e, dimension);   //- global frame

        PrimitiveState pP;
        conservedToPrimitive(particleBook[o], gas, pP);
        const Vec3 nW = e[0];
        const Vec3 dUdn
        (
            cellGradients[o].u0 & nW,
            cellGradients[o].u1 & nW,
            cellGradients[o].u2 & nW
        );
        const Real dTdn = cellGradients[o].T & nW;
        const Real Tw = (patch.wallT > 0) ? patch.wallT : props.wallT;
        Vec3 dm(0, 0, 0);
        Real de = 0;
        //- Same normal span as the A1 group: the parcel mean is a
        //- cell-center sample, so it is extrapolated to the face over d_n.
        if (wallParticleFaceCorrection
            (
                dimension, gas, pP.rho, pP.U, pP.T, dUdn, dTdn,
                distNormal, e, patch.U, Tw, dm, de
            ))
        {
            out.particleMomentumCorrection    = dm;
            out.particleEnergyCorrection = de;
        }
    }

    return PETSC_SUCCESS;
}

}
