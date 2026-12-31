#ifndef UNILOWP_WALL_SOLVE_H
#define UNILOWP_WALL_SOLVE_H

#include <petsc.h>

#include "numerics/boundaryClosure.H"
#include "config/gasModel.H"
#include "core/mesh.H"
#include "config/caseConfig.H"
#include "state/runState.H"
#include "step/stepWorkspace.H"
#include "state/boundaryRuntime.H"

namespace unilowp
{

//- Ghost state and particle-position correction for one boundary face.
struct WallFace
{
    ConservedState  ghost;                        //- imposed ghost state (sanitised)
    Real  rhoGhost = 0;                 //- recorded only on wall faces
    Real  Tghost   = 0;
    Vec3  Ughost   = Vec3(0, 0, 0);     //- wall ghost velocity (slip), GLOBAL
    Real  normalDistance       = 0;                 //- |(x_c - x_f).n| span of d/normalDistance
    PetscBool boundaryConditionIsWall = PETSC_FALSE;   //- the BC solved a wall state
    PetscBool isWall   = PETSC_FALSE;   //- isothermalWall
    PetscBool mirror   = PETSC_FALSE;   //- symmetry / wedge / adiabaticSpecularWall
    Vec3  particleMomentumCorrection      = Vec3(0, 0, 0); //- one-sided particle correction
    Real  particleEnergyCorrection   = 0;
};

class WallSolve
{
public:

    WallSolve
    (
        const Mesh&           meshIn,
        const CaseConfig&          propsIn,
        const GasModel&       gasIn,
        const BoundaryConditionSet&          boundaryConditionsIn,
        StepWorkspace&        stepWorkspaceIn,
        BoundaryRuntime&      boundaryRuntimeIn
    );

    //- `face` is a boundary face of an owned cell; `primL` is the interior
    //- one-sided face state and `e` the face frame (e[0] = n).
    PetscErrorCode solve
    (
        const PetscInt face,
        const PrimitiveState&    primL,
        const Vec3     e[3],
        WallFace&      out
    ) const;

private:

    const Mesh&                  mesh;
    const CaseConfig&                 props;
    const GasModel&              gas;
    const BoundaryConditionSet&                 boundaryConditions;
    const std::vector<ConservedState>&     particleBook;
    //- Frozen per-step arrays of StepWorkspace.
    const std::vector<CellGradient>& cellGradients;
    //- Per-step mutable boundary state (the solved wall temperatures).
    BoundaryRuntime&             boundary;
};

}

#endif
