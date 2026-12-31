#ifndef UNILOWP_RELAX_TARGET_H
#define UNILOWP_RELAX_TARGET_H

#include <algorithm>
#include <cmath>

#include "numerics/kineticModel.H"
#include "core/meshTools.H"

namespace unilowp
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

    bool isValid() const
    {
        return rho > 0 && std::isfinite(rho)
            && T   > 0 && std::isfinite(T);
    }

    Real p() const     { return rho*gas.R*T; }
};

inline bool temperatureResolvable(const ConservedState& w)
{
    return isResolvable(w);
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

    const Real eInt = internalEnergyDensity(w);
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
    return (1.0/std::max(gas.prandtl, SMALL) - 1.0)*qn;
}

}

#endif
