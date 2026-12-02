#include "state/regime.H"

#include <algorithm>
#include <cmath>

#include "state/conservedState.H"

namespace wpd
{

PetscErrorCode makeEnvelope
(
    const Mesh&     mesh,
    const Props&    props,
    const GasModel& gas,
    Envelope&       envelope
)
{
    Real enthalpyTotal = 0;
    for (const MeshPatch& mp : mesh.patches)
    {
        Real enthalpyTotalPatch = 0;
        if (mp.kind == PatchKind::inlet || mp.kind == PatchKind::reservoir)
        {
            enthalpyTotalPatch = gas.cp()*mp.T + 0.5*magSqr(mp.U);
        }
        else if (mp.kind == PatchKind::isothermalWall)
        {
            //- The isothermal wall temperature is the global wallT: that is the
            //- value the ghost state, the half-space wall flux and the parcel
            //- reflection all use.  A per-patch T (defaulted to 1 K) must not
            //- shrink the physical envelope below the wall data, otherwise
            //- temperatureMaxEnv clamps every cell and corrupts nu, the horizon
            //- and the source sampling of a wall-only enclosure such as cavity.
            const Real Tw = (props.wallT > 0) ? props.wallT : props.Tref;
            enthalpyTotalPatch = gas.cp()*Tw;
        }
        enthalpyTotal = std::max(enthalpyTotal, enthalpyTotalPatch);
    }
    if (!(enthalpyTotal > 0))
    {
        enthalpyTotal = gas.cp()*std::max(props.Tref, Real(1));
    }

    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &enthalpyTotal, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));

    envelope.enthalpyTotalMax = enthalpyTotal;
    envelope.uMax = std::sqrt(2.0*enthalpyTotal);
    PetscFunctionReturn(PETSC_SUCCESS);
}

}
