#ifndef UNILOWP_CONFIG_GAS_MODEL_H
#define UNILOWP_CONFIG_GAS_MODEL_H

#include <petsc.h>

#include <algorithm>

#include "core/types.H"

namespace unilowp
{

struct GasModel
{
    Real     R    = 1.0;
    PetscInt nDOF = 3;
    Real     gammaOverride = 0.0; //- optional explicit gamma override (>1)
    Real     prandtl = 1.0;   //- Shakhov Prandtl number; 1 for BGK

    Real gamma() const
    {
        return (gammaOverride > 1.0)
            ? gammaOverride : 1.0 + 2.0/static_cast<Real>(nDOF);
    }
    //- Effective thermal degrees of freedom 2/(gamma-1).  It equals the
    //- integer nDOF by default, and may be fractional when an explicit
    //- gamma override is used for diagnostics.
    Real dof() const { return 2.0/(gamma() - 1.0); }
    Real cv() const    { return R/(gamma() - 1.0); }
    Real cp() const    { return gamma()*cv(); }

    //- Fourier conductivity from the Shakhov/BGK relaxation model:
    //- kappa = cp*mu/Pr.  For the monatomic nDOF=3 gas cp=5R/2, so
    //- kappa=5*R*p*tau/(2*Pr), exactly paper Eq.(61).  For nDOF>3 this is
    //- the formal single-temperature extension; the paper's monatomic
    //- formula itself remains restricted to nDOF=3.
    Real thermalConductivity(const Real mu) const
    {
        return cp()*mu/std::max(prandtl, SMALL);
    }
};

}

#endif
