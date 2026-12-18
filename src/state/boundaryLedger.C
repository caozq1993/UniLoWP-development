#include "state/boundaryLedger.H"

#include "core/logging.H"

namespace wpd
{

namespace
{

//- The ledger slot of a patch kind, or -1 when the kind has no slot.
PetscInt slotOf(const PatchKind kind)
{
    const PetscInt k = static_cast<PetscInt>(kind);
    return (k >= 0 && k < BoundaryLedger::nKinds) ? k : -1;
}

}

void BoundaryLedger::reset()
{
    for (PetscInt k = 0; k < nKinds; ++k)
    {
        waveOut[k] = 0;
        particleOut[k] = 0;
        waveEnergyOut[k] = 0;
        particleEnergyOut[k] = 0;
    }
}

void BoundaryLedger::addWave(const PatchKind kind, const Real mass)
{
    const PetscInt k = slotOf(kind);
    if (k >= 0) waveOut[k] += mass;
}

void BoundaryLedger::addParticle(const PatchKind kind, const Real mass)
{
    const PetscInt k = slotOf(kind);
    if (k >= 0) particleOut[k] += mass;
}

void BoundaryLedger::addWaveEnergy(const PatchKind kind, const Real energy)
{
    const PetscInt k = slotOf(kind);
    if (k >= 0) waveEnergyOut[k] += energy;
}

void BoundaryLedger::addParticleEnergy
(
    const PatchKind kind,
    const Real      energy
)
{
    const PetscInt k = slotOf(kind);
    if (k >= 0) particleEnergyOut[k] += energy;
}

Real BoundaryLedger::waveTotal() const
{
    Real s = 0;
    for (PetscInt k = 0; k < nKinds; ++k) s += waveOut[k];
    return s;
}

Real BoundaryLedger::particleTotal() const
{
    Real s = 0;
    for (PetscInt k = 0; k < nKinds; ++k) s += particleOut[k];
    return s;
}

Real BoundaryLedger::waveEnergyTotal() const
{
    Real s = 0;
    for (PetscInt k = 0; k < nKinds; ++k) s += waveEnergyOut[k];
    return s;
}

Real BoundaryLedger::particleEnergyTotal() const
{
    Real s = 0;
    for (PetscInt k = 0; k < nKinds; ++k) s += particleEnergyOut[k];
    return s;
}

PetscErrorCode BoundaryLedger::report(const MPI_Comm comm) const
{
    //- The per-rank ledger only covers the patches a rank owns faces of, so
    //- this reduction is the only place a full inlet/outlet balance exists.
    Real v[2*nKinds];
    for (PetscInt k = 0; k < nKinds; ++k)
    {
        v[k]          = waveOut[k];
        v[nKinds + k] = particleOut[k];
    }
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, v, 2*nKinds, MPIU_REAL, MPI_SUM, comm
    ));

    Real tw = 0, tp = 0;
    for (PetscInt k = 0; k < nKinds; ++k)
    {
        const Real w = v[k], p = v[nKinds + k];
        tw += w;
        tp += p;
        if (w != 0 || p != 0)
        {
            LOG
            (
                2, "[bc-mass] kind=%-14s waveOut=%.6e particleOut=%.6e "
                "netOut=%.6e",
                patchKindName(static_cast<PatchKind>(k)),
                static_cast<double>(w), static_cast<double>(p),
                static_cast<double>(w + p)
            );
        }
    }
    LOG
    (
        2, "[bc-mass] total waveOut=%.6e particleOut=%.6e netOut=%.6e",
        static_cast<double>(tw), static_cast<double>(tp),
        static_cast<double>(tw + tp)
    );

    return PETSC_SUCCESS;
}

}
