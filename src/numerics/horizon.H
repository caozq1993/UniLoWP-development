#ifndef UNILOWP_HORIZON_H
#define UNILOWP_HORIZON_H

#include <cstddef>
#include <vector>

#include "core/types.H"
#include "numerics/kineticModel.H"

namespace unilowp
{

//- One interface of the wave-particle split.  This is the ONLY place where a
//- face eta is turned into A0/A1: every consumer (internal face, processor
//- face, wall) receives this struct instead of recomputing horizonWeights().
struct FaceWeights
{
    Real etaFace  = 0;   //- eta_ij = T_ij / tau_ij
    Real A0Face   = 0;   //- 1 - exp(-etaFace)
    Real A1Face   = 0;   //- A1 = 1 - (1 + eta) exp(-eta) from horizonWeights;
                         //- internalFace evaluates it at Tface*nuHarm (harmonic
                         //- mean of max(nuL,0) and max(nuR,0), 0 if either is 0),
                         //- overriding the initial etaFace value, whereas
                         //- singleSidedFace/wallFace use etaFace
    Real nuFace   = 0;   //- face collision frequency used by the GKS parts
    Real tauFace  = 0;   //- 1/nuFace, used by b_t
    //- Per-side trajectory weights w_k = 1 - exp(-T_ij*nu_k) of the
    //- projected half-space wave closure:
    //-   F_W^eq = w_L F_half^+(U_L) + w_R F_half^-(U_R).
    //- The wall closure does not use them.
    Real weightL  = 0;
    Real weightR  = 0;
};

//- Cell-level horizon bookkeeping of WPD-I Eq.(50),(60),(81).
//- Units: horizonTime [s]; cellEta [-] is the paper's chi_i = T_i/tau_i;
//- betaCell = exp(-cellEta) is the particle source share of Eq.(67).
//- The class owns the cell arrays and the two interface factories, and has no
//- dependency on the mesh, the conserved state or PETSc vectors, so the
//- horizon algebra can be tested without a solver.
class KineticHorizon
{
public:

    //- Size the arrays and restore the defaults (T = eta = 0,
    //- A0 = A1 = beta = 1).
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
    Real horizonTime(int c) const { return horizonTimes[idx(c)];    }
    Real cellEta    (int c) const { return chi[idx(c)];  }
    Real betaCell   (int c) const { return beta[idx(c)]; }
    Real A0Cell     (int c) const { return a0[idx(c)];   }
    Real A1Cell     (int c) const { return a1[idx(c)];   }

    //- Whole-field views, for the reconstruction, the processor-face packs
    //- and the horizon-slope stencil.
    const std::vector<Real>& horizonTimeField() const { return horizonTimes;    }
    const std::vector<Real>& cellEtaField    () const { return chi;  }
    const std::vector<Real>& betaCellField   () const { return beta; }

    //- Interface construction (both-live face, WPD-II closure):
    //-   T_ij   = (dR*T_L + dL*T_R)/(dL + dR)  (distance-weighted horizon)
    //-   tau_ij = mu(T_face)/p_face = 1/nu_face (face-state relaxation time)
    //-   eta_ij = T_ij / tau_ij = T_ij*nu_face.
    //- dL/dR are the normal distances from the two cell centres to the face.
    static FaceWeights internalFace
    (
        Real TL,
        Real TR,
        Real dL,
        Real dR,
        Real nuL,
        Real nuR,
        Real nuFace
    );

    //- Per-side trajectory weight w = 1 - exp(-T_h*nu).
    static Real projectionWeight(Real horizonTime, Real nu);

    //- Single-sided live-vacuum face: the vacuum side has no relaxation state,
    //- so it is absent from the face average and the live cell supplies the
    //- face eta/tau.  This is the one-sided limit of the cell-horizon closure;
    //- it avoids the harmonic-nu zero that would force A0=A1=0 on a live face.
    static FaceWeights singleSidedFace
    (
        Real cellEtaLive,
        Real nuLive
    );

    //- Wall face: the owner cell supplies both quantities, because no
    //- exterior fluid cell exists.
    static FaceWeights wallFace
    (
        Real cellEtaOwner,
        Real nuOwner
    );

private:

    static std::size_t idx(int c);

    std::vector<Real> horizonTimes;
    std::vector<Real> chi;
    std::vector<Real> beta;
    std::vector<Real> a0;
    std::vector<Real> a1;
};

}

#endif
