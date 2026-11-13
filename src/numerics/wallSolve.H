#ifndef WPD_WALL_SOLVE_H
#define WPD_WALL_SOLVE_H

#include <petsc.h>

#include "physics/boundary.H"
#include "config/gasModel.H"
#include "mesh/mesh.H"
#include "config/properties.H"
#include "state/conservedState.H"
#include "state/stepDerived.H"

//=====================================================================
//  Wall solve, numerics/wallSolve.H
//
//  The ghost closure of ONE boundary face, named and separated from the
//  wave flux that consumes it:
//
//    * a wall imposes an emitted Maxwellian at (Uw, Tw) whose density is
//      fixed by zero normal mass flux (isothermalWall / adiabaticWall);
//    * a mirror face (symmetry / wedge / slipWall) reflects the interior
//      face value and must switch off the A1 gradient group;
//    * every other BC imposes its own ghost (inlet, reservoir, outlet,
//      vacuum, periodic).
//
//  On a wall the solve also produces the one-sided face-value correction of
//  the PARTICLE channel: the parcel ensemble takes its density from the
//  in-cell reconstruction but its velocity and temperature are cell means,
//  so without the correction tau_w and q_w are first order.  The correction
//  is part of the particle half of the face flux and is booked with F_P.
//=====================================================================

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
