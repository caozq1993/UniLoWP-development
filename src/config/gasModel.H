#ifndef WPD_CONFIG_GAS_MODEL_H
#define WPD_CONFIG_GAS_MODEL_H

#include <petsc.h>

#include "core/types.H"

namespace wpd
{

//- Immutable gas model shared by every module.  This is the ONLY place the
//- collision parameters (R, nDOF, Pr) are stored once they have been derived
//- from the case configuration; no module reads them back from Props.
struct GasModel
{
    Real     R    = 1.0;
    PetscInt nDOF = 3;
    Real     Pr   = 1.0;   //- Shakhov Prandtl number; 1 for BGK

    Real gamma() const { return 1.0 + 2.0/static_cast<Real>(nDOF); }
    Real cv() const    { return R/(gamma() - 1.0); }
    Real cp() const    { return gamma()*cv(); }
};

}

#endif
