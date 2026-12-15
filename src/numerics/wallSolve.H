#ifndef WPD_WALL_SOLVE_H
#define WPD_WALL_SOLVE_H

#include <petsc.h>

#include "numerics/boundaryClosure.H"
#include "config/gasModel.H"
#include "infra/mesh.H"
#include "config/caseConfig.H"
#include "state/runState.H"
#include "step/stepWorkspace.H"
#include "state/boundaryRuntime.H"

namespace wpd
{

//- Ghost state and particle-position correction for one boundary face.
struct WallFace
{
    Cons  ghost;                        //- imposed ghost state (sanitised)
    Real  rhoGhost = 0;                 //- recorded only on wall faces
    Real  Tghost   = 0;
    Vec3  Ughost   = Vec3(0, 0, 0);     //- wall ghost velocity (slip), GLOBAL
    Real  dn       = 0;                 //- |(x_c - x_f).n| span of d/dn
    PetscBool bcIsWall = PETSC_FALSE;   //- the BC solved a wall state
    PetscBool isWall   = PETSC_FALSE;   //- isothermalWall / adiabaticWall
    PetscBool mirror   = PETSC_FALSE;   //- symmetry / wedge / slipWall
    Vec3  corrMom      = Vec3(0, 0, 0); //- one-sided particle correction
    Real  corrEnergy   = 0;
};

class WallSolve
{
public:

    WallSolve
    (
        const Mesh&           meshIn,
        const Props&          propsIn,
        const GasModel&       gasIn,
        const BcSet&          bcsIn,
        StepWorkspace&        wsIn,
        BoundaryRuntime&      brIn
    );

    //- `face` is a boundary face of an owned cell; `primL` is the interior
    //- one-sided face state and `e` the face frame (e[0] = n).
    PetscErrorCode solve
    (
        const PetscInt face,
        const Prim&    primL,
        const Vec3     e[3],
        WallFace&      out
    ) const;

private:

    const Mesh&                  mesh;
    const Props&                 props;
    const GasModel&              gas;
    const BcSet&                 bcs;
    const std::vector<Cons>&     particleBook;
    //- Frozen per-step arrays of StepWorkspace.
    const std::vector<CellGrad>& cgrad;
    //- Per-step mutable boundary state (the solved wall temperatures).
    BoundaryRuntime&             boundary;
};

}

#endif
