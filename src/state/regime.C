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
    Real h = 0;
    for (const MeshPatch& mp : mesh.patches)
    {
        Real hPatch = 0;
        if (mp.kind == PatchKind::inlet || mp.kind == PatchKind::reservoir)
        {
            hPatch = gas.cp()*mp.T + 0.5*magSqr(mp.U);
        }
        else if (mp.kind == PatchKind::isothermalWall)
        {
            const Real Tw = (mp.T > 0) ? mp.T : props.wallT;
            hPatch = gas.cp()*Tw;
        }
        h = std::max(h, hPatch);
    }
    if (!(h > 0)) h = gas.cp()*std::max(props.Tref, Real(1));

    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &h, 1, MPIU_REAL, MPIU_MAX, mesh.comm
    ));

    envelope.hMax = h;
    envelope.uMax = std::sqrt(2.0*h);
    PetscFunctionReturn(PETSC_SUCCESS);
}

void RegimeMap::resize(const PetscInt nCells)
{
    reg.assign(static_cast<std::size_t>(nCells), CellRegime::waveActive);
    hold.assign(static_cast<std::size_t>(nCells), 0);
}

PetscErrorCode RegimeMap::update
(
    const Mesh&           mesh,
    const ConservedState& state,
    const StepDerived&    derived,
    const Props&          props
)
{
    PetscCheck
    (
        static_cast<PetscInt>(reg.size()) == mesh.nCells, mesh.comm,
        PETSC_ERR_PLIB, "RegimeMap::update: not sized (%d vs %d)",
        static_cast<int>(reg.size()), static_cast<int>(mesh.nCells)
    );

    const Real etaNum = props.etaNum;
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
        if (!mesh.owned(c)) continue;

        const bool vacuum = !(state.total[c].rho > 0)
                         || !(derived.A0[c] >= etaNum);
        if (vacuum)
        {
            reg[c]  = CellRegime::particleOnly;
            hold[c] = 0;
            continue;
        }

        if (reg[c] == CellRegime::particleOnly)
        {
            hold[c] = (derived.A0[c] >= 10.0*etaNum) ? hold[c] + 1 : 0;
            if (hold[c] >= props.regimeHysteresis)
            {
                reg[c]  = CellRegime::waveActive;
                hold[c] = 0;
            }
        }
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscInt RegimeMap::count(const CellRegime r) const
{
    PetscInt n = 0;
    for (const CellRegime v : reg)
    {
        if (v == r) ++n;
    }
    return n;
}

}
