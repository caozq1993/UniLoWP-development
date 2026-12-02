#ifndef WPD_KINETIC_HORIZON_H
#define WPD_KINETIC_HORIZON_H

#include <cstddef>
#include <vector>

#include "core/types.H"
#include "physics/kineticModel.H"

namespace wpd
{

//- One interface of the wave-particle split.  This is the ONLY place where a
//- face eta is turned into A0/A1: every consumer (internal face, processor
//- face, wall) receives this struct instead of recomputing horizonWeights().
struct FaceWeights
{
    Real etaFace  = 0;   //- eta_ij = T_ij / tau_ij
    Real A0Face   = 0;   //- 1 - exp(-etaFace)
    Real A1Face   = 0;   //- 1 - (1 + etaFace) exp(-etaFace)
    Real nuFace   = 0;   //- face collision frequency used by the GKS parts
    Real tauFace  = 0;   //- 1/nuFace, used by b_t
};

//- Cell-level horizon bookkeeping of WPD-I Eq.(50),(60),(81).
//- Units: horizonTime [s]; etaCell [-] is the paper's chi_i = T_i/tau_i;
//- betaCell = exp(-etaCell) is the particle source share of Eq.(67).
//- The class owns the cell arrays and the two interface factories, and has no
//- dependency on the mesh, the conserved state or PETSc vectors, so the
//- horizon algebra can be tested without a solver.
class KineticHorizon
{
public:

    //- Size the arrays and restore the defaults (T = eta = 0,
    //- A0 = A1 = beta = 1), matching the previous StepDerived::resize().
    void resize(int nCells);

    //- The single production point.  For every cell:
    //-   T_c   = cfl * V_c / rate_c            (0 if rate_c <= 0)
    //-   eta_c = T_c * max(nu_c, 0)
    //-   A0,A1 = horizonWeights(eta_c)
    //-   beta  = exp(-eta_c)                   (0 above the 40 cut)
    void update
    (
        const std::vector<Real>& cellRate,
        const std::vector<Real>& cellVolume,
        const std::vector<Real>& nu,
        Real                     cfl
    );

    //- Read-only cell accessors.
    Real horizonTime(int c) const { return T_[idx(c)];    }
    Real etaCell    (int c) const { return chi_[idx(c)];  }
    Real betaCell   (int c) const { return beta_[idx(c)]; }
    Real A0Cell     (int c) const { return a0_[idx(c)];   }
    Real A1Cell     (int c) const { return a1_[idx(c)];   }

    //- Whole-field views, for the reconstruction, the processor-face packs
    //- and the horizon-slope stencil.
    const std::vector<Real>& horizonTimeField() const { return T_;    }
    const std::vector<Real>& etaCellField    () const { return chi_;  }
    const std::vector<Real>& betaCellField   () const { return beta_; }

    //- Interface construction (pure, no state).
    //- Internal/processor face: eta_ij = (eta_L + eta_R)/2 and
    //- nu_ij = harmonic_mean(nu_L, nu_R).  The interface eta is defined by
    //- this closure; there is no independent T_ij on an internal face.
    static FaceWeights internalFace
    (
        Real etaCellL,
        Real etaCellR,
        Real nuL,
        Real nuR
    );

    //- Wall face: the owner cell supplies both quantities, because no
    //- exterior fluid cell exists.
    static FaceWeights wallFace
    (
        Real etaCellOwner,
        Real nuOwner
    );

private:

    static std::size_t idx(int c);

    std::vector<Real> T_;
    std::vector<Real> chi_;
    std::vector<Real> beta_;
    std::vector<Real> a0_;
    std::vector<Real> a1_;
};

}

#endif
