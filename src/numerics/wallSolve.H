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

class Reconstruction;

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

    //- Characteristic half-space wave flux of an isothermal wall
    //- (numerics/wallSolve.C).  `waveMass` is the net mass flux along the
    //- face normal, `waveMom` is in the GLOBAL frame; both use the same
    //- owner-outward sign convention as waveFlux().  The ray counters are
    //- diagnostics of the characteristic walk.
    Real  waveMass   = 0;
    Vec3  waveMom    = Vec3(0, 0, 0);
    Real  waveEnergy = 0;
    PetscInt rayFallback = 0;   //- rays that left the mesh / hit the step cap
    PetscInt rayInvalid  = 0;   //- samples dropped as non-realizable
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
        const Reconstruction& reconIn,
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

    //- Spatial K0 part of the half-space characteristic wave flux of an
    //- ISOTHERMAL wall: the incident wave is the exponential-kernel integral
    //- of the equilibrium target along every gas-incidence characteristic,
    //- and the emitted wall Maxwellian balances its mass.  The caller adds
    //- the wall time-derivative moment and Shakhov heat-flux correction.
    //- Fills the wave fields of `out`; everything else is left untouched.
    PetscErrorCode characteristicWaveFlux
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
    const Reconstruction& recon;
    const StepDerived&    derived;
    const ConservedState& state;
};

}

#endif
