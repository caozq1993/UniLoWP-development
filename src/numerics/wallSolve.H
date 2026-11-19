#ifndef WPD_WALL_SOLVE_H
#define WPD_WALL_SOLVE_H

#include <petsc.h>

#include "physics/boundary.H"
#include "config/gasModel.H"
#include "mesh/mesh.H"
#include "config/properties.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"

namespace wpd
{

//- Everything the wave pass needs from one boundary face.
struct WallFace
{
    Cons  ghost;                        //- imposed ghost state (sanitised)
    Real  rhoGhost = 0;                 //- recorded only on wall faces
    Real  Tghost   = 0;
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
        const StepDerived&    derivedIn,
        const ConservedState& stateIn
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

    const Mesh&           mesh;
    const Props&          props;
    const GasModel&       gas;
    const BcSet&          bcs;
    const StepDerived&    derived;
    const ConservedState& state;
};

}

#endif
