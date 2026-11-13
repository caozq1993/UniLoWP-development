#include "numerics/wallSolve.H"

#include "physics/flux.H"
#include "physics/kineticModel.H"
#include "numerics/faceState.H"

#include <cmath>

namespace wpd
{

WallSolve::WallSolve
(
    const Mesh&           meshIn,
    const Props&          propsIn,
    const GasModel&       gasIn,
    const BcSet&          bcsIn,
    const StepDerived&    derivedIn,
    const ConservedState& stateIn
)
:
    mesh(meshIn),
    props(propsIn),
    gas(gasIn),
    bcs(bcsIn),
    derived(derivedIn),
    state(stateIn)
{}

PetscErrorCode WallSolve::solve
(
    const PetscInt face,
    const Prim&    primL,
    const Vec3     e[3],
    WallFace&      out
) const
{
    const PetscInt o = mesh.faceOwner[face];

    const PetscInt pk = mesh.facePatch[face];
    PetscCheck(pk >= 0, mesh.comm, PETSC_ERR_PLIB,
               "boundary face %d has no patch", static_cast<int>(face));
    const MeshPatch& mp = mesh.patches[pk];
    const BoundaryCondition& bc = bcs[pk];

    //- One-sided normal spacing of the ghost closure.  The ghost is imposed
    //- AT the face, so the span of d/dn is the cell-centre to FACE PLANE
    //- distance
    //-     d_n = |(x_c - x_f) . n| ,
    //- and the one-sided difference is (phi_face - phi_c)/d_n: the factor in
    //- front of it is exactly 1 (a mirror ghost placed at -d_n beyond the
    //- face would need 1/2, since its span is 2*d_n).  bc.ghost() imposes the
    //- surface state, hence 1.
    //- |x_c - x_f| is NOT d_n unless the centroid lies on the face normal (an
    //- orthogonal O-grid): a triangle centroid can be offset along the face,
    //- where |x_c-x_f| is 3.2x larger and would under-resolve d/dn.
    const Real hFace = mag(mesh.faceCenter[face] - mesh.cellCenter[o]);
    PetscCheck(hFace > VSMALL_, mesh.comm, PETSC_ERR_PLIB,
               "degenerate boundary face distance at face %d",
               static_cast<int>(face));
    const Real hNorm = std::fabs(
        (mesh.cellCenter[o] - mesh.faceCenter[face]) & mesh.faceNormal[face]);
    //- A centroid whose normal projection misses the face is degenerate;
    //- fall back to the Euclidean distance instead of dividing by zero.
    const Real dNorm = (hNorm > VSMALL_) ? hNorm : hFace;

    const PetscInt nd = mesh.dim;
    out.dn     = dNorm;
    out.isWall = static_cast<PetscBool>
    (
        mp.kind == PatchKind::isothermalWall
        || mp.kind == PatchKind::adiabaticWall
    );
    out.mirror = static_cast<PetscBool>
    (
        mp.kind == PatchKind::symmetry
        || mp.kind == PatchKind::wedge
        || mp.kind == PatchKind::slipWall
    );

    GhostIn gi;
    gi.mp    = &mp;
    gi.rg    = primL.rho;
    gi.Ug    = delocalise(primL.U, e, nd);  // GLOBAL velocity
    gi.Tg    = primL.T;
    gi.n     = e[0];
    for (int k = 0; k < 3; ++k) gi.e[k] = e[k];
    gi.nd    = nd;
    gi.nDOF  = gas.nDOF;
    gi.Rgas  = gas.R;
    gi.wallT = props.wallT;
    gi.wallAcc = props.wallAccommodation;

    GhostOut go;
    bc.ghost(gi, go);
    out.ghost = go.state;
    sanitiseFace(out.ghost, gas);
    out.bcIsWall = static_cast<PetscBool>(go.isWall);

    Prim primR;
    consToPrim(out.ghost, gas, primR);

    if (out.isWall)
    {
        out.rhoGhost = primR.rho;
        out.Tghost   = primR.T;

        //- ---------------------------------------------------------------
        //- One-sided face-value correction of the PARTICLE channel.
        //- The parcel ensemble takes its density from the in-cell
        //- reconstruction but its velocity and temperature are the cell
        //- means, so the parcel book is the particle flux at the CELL
        //- CENTROID.  A wall has no second side to cancel the linear term,
        //- which leaves tau_w and q_w first order.  Extrapolating (u_P,T_P)
        //- to the face along the limited one-sided normal slope and taking
        //- the difference of the exact wall-flux functional Phi removes it.
        //- The density must NOT be extrapolated again: Phi is linear in the
        //- density and the sampler already carries its linear field.
        //- Mass is untouched: Phi has zero normal mass flux for every state.
        //- ---------------------------------------------------------------
        Prim pP;
        consToPrim(state.particle[o], gas, pP);
        const Vec3 nW = e[0];
        const Vec3 dUdn
        (
            derived.cgrad[o].u0 & nW,
            derived.cgrad[o].u1 & nW,
            derived.cgrad[o].u2 & nW
        );
        const Real dTdn = derived.cgrad[o].T & nW;
        //- Adiabatic walls carry the temperature the ghost solved for.
        const Real Tw = (mp.kind == PatchKind::isothermalWall)
            ? props.wallT
            : ((mp.TwSolved > 0) ? mp.TwSolved : primR.T);
        Vec3 dm(0, 0, 0);
        Real de = 0;
        //- Same normal span as the A1 group: the parcel mean is a
        //- cell-centre sample, so it is extrapolated to the face over d_n.
        if (wallParticleFaceCorrection
            (
                nd, gas, pP.rho, pP.U, pP.T, dUdn, dTdn,
                dNorm, e, mp.U, Tw, dm, de
            ))
        {
            out.corrMom    = dm;
            out.corrEnergy = de;
        }
    }

    return PETSC_SUCCESS;
}

}
