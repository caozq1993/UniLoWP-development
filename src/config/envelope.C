#include "config/envelope.H"

#include <algorithm>
#include <cmath>

#include "core/types.H"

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
    for (const MeshPatch& patch : mesh.patches)
    {
        Real enthalpyTotalPatch = 0;
        if (patch.kind == PatchKind::inlet
            || patch.kind == PatchKind::subsonicInlet
            || patch.kind == PatchKind::reservoir)
        {
            enthalpyTotalPatch = gas.cp()*patch.T + 0.5*magSqr(patch.U);
        }
        else if (patch.kind == PatchKind::isothermalWall)
        {
            //- Match the wall temperature actually used by the wall closure:
            //- per-patch override first, then global wallT, then referenceTemperature.
            const Real Tw = (patch.wallT > 0)
                ? patch.wallT
                : ((props.wallT > 0) ? props.wallT : props.referenceTemperature);
            enthalpyTotalPatch = gas.cp()*Tw;
        }
        else if (patch.kind == PatchKind::outlet && patch.T > 0)
        {
            //- Subsonic backflow can inject gas at the outlet ambient T.
            enthalpyTotalPatch = gas.cp()*patch.T;
        }
        enthalpyTotal = std::max(enthalpyTotal, enthalpyTotalPatch);
    }
    if (!(enthalpyTotal > 0))
    {
        enthalpyTotal = gas.cp()*std::max(props.referenceTemperature, Real(1));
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
