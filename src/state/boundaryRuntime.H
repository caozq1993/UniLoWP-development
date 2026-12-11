#ifndef WPD_BOUNDARY_RUNTIME_H
#define WPD_BOUNDARY_RUNTIME_H

#include <petsc.h>

#include <vector>

#include "core/types.H"
#include "state/boundaryLedger.H"

namespace wpd
{

//- Per-step mutable boundary state that is NOT configuration and NOT mesh
//- topology.  Three concerns moved out of their original hosts:
//-   * twSolved     : the per-patch adiabatic-wall temperature solved by the
//-                    ghost closure (was the mutable MeshPatch::TwSolved);
//-   * injected/escaped parcel mass accounts (were the mutable
//-                    BoundaryCondition::injM_/escM_ counters);
//-   * ledger       : the cumulative per-PatchKind mass/energy outflow book
//-                    of BOTH channels (was channels/BoundaryLedger).  It is
//-                    a conservation-domain object; diagnostics only read it.
class BoundaryRuntime
{
public:

    void resize(const PetscInt nPatches)
    {
        tw_.assign(static_cast<std::size_t>(nPatches), -1.0);
        injM_.assign(static_cast<std::size_t>(nPatches), 0.0);
        escM_.assign(static_cast<std::size_t>(nPatches), 0.0);
    }

    //- Adiabatic-wall temperature solved per face; < 0 = not solved yet.
    Real twSolved(const PetscInt patch) const
    {
        return tw_[static_cast<std::size_t>(patch)];
    }

    void setTwSolved(const PetscInt patch, const Real Tw)
    {
        tw_[static_cast<std::size_t>(patch)] = Tw;
    }

    void accountInjection(const PetscInt patch, const Real m)
    {
        injM_[static_cast<std::size_t>(patch)] += m;
    }

    void accountEscape(const PetscInt patch, const Real m)
    {
        escM_[static_cast<std::size_t>(patch)] += m;
    }

    Real injectedMass(const PetscInt patch) const
    {
        return injM_[static_cast<std::size_t>(patch)];
    }

    Real escapedMass(const PetscInt patch) const
    {
        return escM_[static_cast<std::size_t>(patch)];
    }

    //- Cumulative net boundary outflow book, indexed by PatchKind, split into
    //- the wave and particle channels (positive = leaving the fluid domain).
    BoundaryLedger ledger;

private:

    std::vector<Real> tw_;
    std::vector<Real> injM_;
    std::vector<Real> escM_;
};

}

#endif
