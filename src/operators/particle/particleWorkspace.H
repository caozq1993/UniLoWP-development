#ifndef UNILOWP_PARTICLE_WORKSPACE_H
#define UNILOWP_PARTICLE_WORKSPACE_H

#include <petsc.h>

#include "core/types.H"

namespace unilowp
{

//- Symmetric internal-energy tensor of the particle fluctuations.
struct SymTensor
{
    Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
};

//- Step-local particle pass views.  The crossed-flux arrays are owned by the
//- Rust ParticleSystem and borrowed read-only (no per-step copy); the pointers
//- are bound once at backend construction and stay valid for its lifetime
//- because Rust reset_ledger() zeroes the ledgers in place via fill() without
//- ever resizing the underlying vectors.
class ParticleWorkspace
{
public:

    const Real* crossedMass = nullptr;
    const Real* crossedEnergy = nullptr;
    const Vec3* crossedMomentum = nullptr;
};

}

#endif
