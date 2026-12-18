#ifndef WPD_RELAX_TARGET_H
#define WPD_RELAX_TARGET_H

#include <algorithm>
#include <cmath>

#include "numerics/kineticModel.H"
#include "core/meshTools.H"

namespace wpd
{

struct CellGradient
{
    Vec3 rho{0, 0, 0};
    Vec3 T{0, 0, 0};
    Vec3 u0{0, 0, 0};
    Vec3 u1{0, 0, 0};
    Vec3 u2{0, 0, 0};
};

//- Relaxation target G of one cell.
struct RelaxTarget
{
    Real     rho = 0;
    Vec3     U{0, 0, 0};
    Real     T = 0;
    Vec3     q{0, 0, 0};      //- q of Eq.(4): <1/2|c|^2 c f>, global frame
    GasModel gas;

    bool valid() const
    {
        return rho > 0 && std::isfinite(rho)
            && T   > 0 && std::isfinite(T);
    }

    Real p() const     { return rho*gas.R*T; }
    Real sigma() const { return std::sqrt(gas.R*T); }

    static constexpr Real qRealizeMax = 0.2;

    //- Heat flux of the realisable G: q is shrunk radially when the bound is
    //- violated, which keeps the direction and changes only the magnitude.
    Vec3 limitedQ() const
    {
        const Real scale = 5.0*p()*sigma();
        const Real qm    = mag(q);
        if (!(scale > 0) || !(qm > 0)) return Vec3{0, 0, 0};
        const Real beta = (1.0 - gas.prandtl)*qm/scale;
        if (!(beta > qRealizeMax)) return q;
        return q*(qRealizeMax/beta);
    }

    Vec3 gHeatFlux() const { return (1.0 - gas.prandtl)*limitedQ(); }

    //- Conserved moments of G.  Psi is orthogonal to 1, xi and |xi|^2, so q
    //- drops out and these are exactly the cell moments.
    ConservedState moments(const PetscInt nd) const
    {
        ConservedState w;
        if (!valid()) return w;
        const Vec3 Ua = activeVector(U, nd);
        w.rho  = rho;
        w.rhoU = rho*Ua;
        w.rhoE = rho
            *(0.5*magSqr(Ua) + 0.5*gas.dof()*gas.R*T);
        return w;
    }
};

inline bool temperatureResolvable(const ConservedState& w)
{
    if (!(w.rho > 0) || !std::isfinite(w.rho)) return false;
    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
    return eInt > 0 && std::isfinite(eInt);
}

inline RelaxTarget makeRelaxTarget
(
    const Real      rho,
    const Vec3&     U,
    const Real      T,
    const GasModel& gas,
    const Vec3&     qIn
)
{
    RelaxTarget t;
    t.gas = gas;
    if (!(rho > 0) || !std::isfinite(rho)) return t;
    if (!(T > 0) || !std::isfinite(T)) return t;

    t.rho = rho;
    t.U   = U;
    t.T   = T;
    t.q   = qIn;
    return t;
}

inline RelaxTarget makeRelaxTarget
(
    const ConservedState&     w,
    const GasModel& gas,
    const Vec3&     qIn
)
{
    if (!(w.rho > 0) || !std::isfinite(w.rho))
    {
        return makeRelaxTarget(Real(0), Vec3(0, 0, 0), Real(0), gas, qIn);
    }

    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
    if (!(eInt > 0) || !std::isfinite(eInt))
    {
        return makeRelaxTarget(Real(0), Vec3(0, 0, 0), Real(0), gas, qIn);
    }

    const Real T = 2.0*eInt/(gas.dof()*w.rho*gas.R);
    return makeRelaxTarget(w.rho, w.rhoU/w.rho, T, gas, qIn);
}

//- Flux-level form of the Psi term above: q_n(G) = q_n + (1/Pr - 1) q_n.
//- One definition shared by the wave flux and any other consumer.
inline Real shakhovHeatFluxCorrection(const GasModel& gas, const Real qn)
{
    return (1.0/std::max(gas.prandtl, SMALL_) - 1.0)*qn;
}

}

#endif
