#ifndef WPD_RELAX_TARGET_H
#define WPD_RELAX_TARGET_H

#include <algorithm>
#include <cmath>

#include "physics/kineticModel.H"
#include "core/meshTools.H"

//=====================================================================
//  Unified relaxation target, relaxTarget.H
//
//  Both channels of the WPD split relax to the SAME distribution
//
//      G = M (1 + Psi),
//      Psi = (1-Pr)/(5 p R T) (c.q) (|c|^2/(R T) - 5),
//
//  i.e. the Shakhov model of paper Eq.(4).  Psi is orthogonal to 1, c and
//  |c|^2, so G has exactly the moments (rho, rho U, rho E) of the cell.  The
//  q in Eq.(4) is the heat flux of the DISTRIBUTION, q = <1/2|c|^2 c f>, and
//  the (1-Pr) factor makes the heat flux of G itself (1-Pr) q -- that is what
//  yields the correct Prandtl number.  Pr = 1 collapses G to the Maxwellian.
//
//  Keeping rho, U, T and q in one object is what makes the two channels
//  consistent:
//
//    * the wave flux takes the A0 half-space moments of M and lets the A1
//      group carry q (flux.H, computeGksParts),
//    * the particle sampler projects its batch onto the moments of this
//      same G, including q (particleCloud.C, sampleWPD).
//
//  The name is deliberately NOT "equilibrium distribution": for q != 0 G is
//  a first-order Chapman-Enskog (Shakhov) distribution, while the local
//  equilibrium is the Maxwellian M.
//=====================================================================

namespace wpd
{

//- Limited cell-centred gradient of the primitive fields, one vector per
//- variable (rho, T, u_x, u_y, u_z).  reconstruction.C builds it from the
//- paper's reconstructed directional slopes (Eq.64), so the in-cell field
//- the sampler sees is the same discretisation as the face flux.
struct CellGrad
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

    //- Heat flux actually carried by G.  Eq.(4)'s correction is built so that
    //- <1/2|c|^2 c G> = (1-Pr) q; the missing Pr q is the collision operator's
    //- work and is what reproduces kappa = cp mu / Pr.
    Vec3 gHeatFlux() const { return (1.0 - gas.Pr)*q; }

    //- Conserved moments of G.  Psi is orthogonal to 1, xi and |xi|^2, so q
    //- drops out and these are exactly the cell moments.
    Cons moments(const PetscInt nd) const
    {
        Cons w;
        if (!valid()) return w;
        const Vec3 Ua = activeVector(U, nd);
        w.rho  = rho;
        w.rhoU = rho*Ua;
        w.rhoE = rho
            *(0.5*magSqr(Ua) + 0.5*static_cast<Real>(gas.nDOF)*gas.R*T);
        return w;
    }
};

//- Build the target of one cell from its conserved state and the heat flux
//- q = -kappa grad T.  A vacuum or non-positive-temperature state yields an
//- invalid target and the sampler falls back to the cell-mean Maxwellian.
//- The primitive form below is the one used by the solver on its per-step
//- primitive cache; both produce identical rho, U and T.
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
    if (!(rho > rhoFloorFlux) || !std::isfinite(rho)) return t;
    if (!(T > 0) || !std::isfinite(T)) return t;

    t.rho = rho;
    t.U   = U;
    t.T   = T;
    t.q   = qIn;
    return t;
}

inline RelaxTarget makeRelaxTarget
(
    const Cons&     w,
    const GasModel& gas,
    const Vec3&     qIn
)
{
    if (!(w.rho > rhoFloorFlux) || !std::isfinite(w.rho))
    {
        return makeRelaxTarget(Real(0), Vec3(0, 0, 0), Real(0), gas, qIn);
    }

    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
    if (!(eInt > 0) || !std::isfinite(eInt))
    {
        return makeRelaxTarget(Real(0), Vec3(0, 0, 0), Real(0), gas, qIn);
    }

    const Real T = 2.0*eInt/(static_cast<Real>(gas.nDOF)*w.rho*gas.R);
    return makeRelaxTarget(w.rho, w.rhoU/w.rho, T, gas, qIn);
}

//- Flux-level form of the Psi term above: q_n(G) = q_n + (1/Pr - 1) q_n.
//- One definition shared by the wave flux and any other consumer.
inline Real shakhovHeatFluxCorrection(const GasModel& gas, const Real qn)
{
    return (1.0/std::max(gas.Pr, SMALL_) - 1.0)*qn;
}

}

#endif
