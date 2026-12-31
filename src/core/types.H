#ifndef UNILOWP_CORE_TYPES_H
#define UNILOWP_CORE_TYPES_H

#include <petsc.h>

#include <cmath>
#include <limits>

namespace unilowp
{

using Real = PetscReal;

constexpr Real SMALL  = 1.0e-15;
constexpr Real VSMALL = 1.0e-300;
constexpr Real GREAT  = 1.0e300;
constexpr Real MACHINE_EPS    = std::numeric_limits<Real>::epsilon();
constexpr Real TIME_ROUND_EPS = 1.0e-14;

//- Minimal 3-vector used by the dimension-generic kinetic kernels.  Only the
//- first nd components are physically active for an nd-dimensional mesh.
struct Vec3
{
    Real x, y, z;

    Vec3() : x(0), y(0), z(0) {}
    Vec3(const Real a, const Real b, const Real c) : x(a), y(b), z(c) {}

    Real& operator[](const int i)
    {
        return (i == 0) ? x : ((i == 1) ? y : z);
    }

    const Real& operator[](const int i) const
    {
        return (i == 0) ? x : ((i == 1) ? y : z);
    }
};

inline Vec3 operator+(const Vec3& a, const Vec3& b)
{
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

inline Vec3 operator-(const Vec3& a, const Vec3& b)
{
    return Vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

inline Vec3 operator-(const Vec3& a)
{
    return Vec3(-a.x, -a.y, -a.z);
}

inline Vec3 operator*(const Vec3& a, const Real s)
{
    return Vec3(a.x*s, a.y*s, a.z*s);
}

inline Vec3 operator*(const Real s, const Vec3& a)
{
    return Vec3(a.x*s, a.y*s, a.z*s);
}

inline Vec3 operator/(const Vec3& a, const Real s)
{
    return Vec3(a.x/s, a.y/s, a.z/s);
}

inline Vec3& operator+=(Vec3& a, const Vec3& b)
{
    a.x += b.x; a.y += b.y; a.z += b.z;
    return a;
}

inline Vec3& operator-=(Vec3& a, const Vec3& b)
{
    a.x -= b.x; a.y -= b.y; a.z -= b.z;
    return a;
}

inline Vec3& operator*=(Vec3& a, const Real s)
{
    a.x *= s; a.y *= s; a.z *= s;
    return a;
}

//- Dot product.
inline Real operator&(const Vec3& a, const Vec3& b)
{
    return a.x*b.x + a.y*b.y + a.z*b.z;
}

//- Cross product.
inline Vec3 operator^(const Vec3& a, const Vec3& b)
{
    return Vec3
    (
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}

inline Real magSqr(const Vec3& a)
{
    return a.x*a.x + a.y*a.y + a.z*a.z;
}

inline Real mag(const Vec3& a)
{
    return std::sqrt(magSqr(a));
}

inline Vec3 normalized(const Vec3& a)
{
    const Real m = mag(a);
    return (m > VSMALL) ? a/m : Vec3(0, 0, 0);
}

//- Conserved state w = (rho, rho*U, rho*E) with nd active momentum components.
struct ConservedState
{
    Real rho;
    Vec3 rhoU;
    Real rhoE;

    ConservedState() : rho(0), rhoU(0, 0, 0), rhoE(0) {}
    ConservedState(const Real r, const Vec3& m, const Real e) : rho(r), rhoU(m), rhoE(e) {}
};

inline bool finiteConserved(const ConservedState& w)
{
    return std::isfinite(w.rho) && std::isfinite(w.rhoU.x)
        && std::isfinite(w.rhoU.y) && std::isfinite(w.rhoU.z)
        && std::isfinite(w.rhoE);
}

//- Boundary patch vocabulary shared by the geometry, configuration and
//- boundary layers (kept here so mesh.H does not depend on caseConfig.H).
enum class PatchKind
{
    symmetry,      //- geometric alias of adiabaticSpecularWall (a symmetry plane)
    wedge,         //- geometric alias of adiabaticSpecularWall (1-cell-thick cut plane)
    adiabaticSpecularWall,  //- ADIABATIC + SPECULAR: specular image, no mass/energy/shear
    isothermalWall,//- ISOTHERMAL + NO-SLIP: Maxwell diffuse/specular mix at
                   //- wallT, accommodation from the patch or the global value
    inlet,         //- supersonic inlet: ghost = patch state (rho, U, T)
    subsonicInlet, //- subsonic inlet/outlet: ghost = patch state (rho, U, T)
    reservoir,
    outlet,        //- configured ambient pressure outlet: requires .rho and .T
    zeroGradientOutlet, //- zero-gradient copy of the owner state
    periodic,      //- homogeneous-direction wrap (one cell layer; a periodic
                   //- face must be normal to a direction with one cell)
    //- Parse sentinel only; never a configuration keyword.
    undefined
};

inline const char* patchKindName(const PatchKind kind)
{
    switch (kind)
    {
        case PatchKind::symmetry:      return "symmetry";
        case PatchKind::wedge:         return "wedge";
        case PatchKind::adiabaticSpecularWall:  return "adiabaticSpecularWall";
        case PatchKind::isothermalWall: return "isothermalWall";
        case PatchKind::inlet:         return "inlet";
        case PatchKind::subsonicInlet: return "subsonicInlet";
        case PatchKind::reservoir:     return "reservoir";
        case PatchKind::outlet:             return "outlet";
        case PatchKind::zeroGradientOutlet: return "zeroGradientOutlet";
        case PatchKind::periodic:           return "periodic";
        default:                       return "undefined";
    }
}

struct PatchSpec
{
    PatchKind kind = PatchKind::undefined;
    //- Unset patch state: rho = T = 0 means "not configured".  An outlet
    //- without a configured ambient state stays zero-gradient; inlet and
    //- reservoir require positive values (checked at parse time).
    Real      rho = 0.0;
    Vec3      U{0, 0, 0};
    Real      T = 0.0;
    //- Per-patch Maxwell accommodation; < 0 keeps the global wallAccommodation.
    Real      accommodation = -1.0;
    //- Per-patch isothermal-wall temperature; < 0 keeps the global wallT.
    Real      wallT = -1.0;
};

//- Cell-level representation mode for the automatic quiet-background layer.
//- QuietBackground cells are source-suppressed and do not sample random
//- particles; the reference background is stored separately in QuietRegime,
//- and initialization does not overwrite state.total.  Eq.(51) increments
//- still apply, and activation on neighbour-flux or parcel deviations changes
//- only the mode, leaving state.total untouched.
enum class CellMode : unsigned char
{
    Active = 0,
    QuietBackground = 1
};

//- Strict vacuum zero state: rho = rho*U = rho*E = 0 exactly.  This is an
//- algebraic zero state (not a density threshold); it must never enter a
//- primitive reconstruction or a temperature division.
inline bool isExactVacuum(const ConservedState& w)
{
    return w.rho == Real(0)
        && w.rhoU.x == Real(0) && w.rhoU.y == Real(0) && w.rhoU.z == Real(0)
        && w.rhoE == Real(0);
}

//- Stable internal energy density rho*e.  Near vacuum rhoE and |rhoU|^2/(2rho)
//- can nearly cancel, so form 2*rho*rhoE - |rhoU|^2 and divide in long double.
//- Returns -1 for a non-positive/non-finite state.
inline Real internalEnergyDensity
(
    const Real rho,
    const Vec3& mom,
    const Real rhoE
)
{
    if (!(rho > 0) || !std::isfinite(rho) || !std::isfinite(rhoE)
        || !std::isfinite(mom.x) || !std::isfinite(mom.y)
        || !std::isfinite(mom.z))
    {
        return Real(-1);
    }
    const long double r = static_cast<long double>(rho);
    const long double mx = static_cast<long double>(mom.x);
    const long double my = static_cast<long double>(mom.y);
    const long double mz = static_cast<long double>(mom.z);
    const long double num = 2.0L*r*static_cast<long double>(rhoE)
        - (mx*mx + my*my + mz*mz);
    if (!std::isfinite(num)) return Real(-1);
    const long double e = num/(2.0L*r);
    if (!std::isfinite(e)) return Real(-1);
    return static_cast<Real>(e);
}

inline Real internalEnergyDensity(const ConservedState& w)
{
    return internalEnergyDensity(w.rho, w.rhoU, w.rhoE);
}

//- Realizability predicate of a conserved state:
//- positive finite density and a positive finite internal energy.
inline bool isResolvable(const ConservedState& w)
{
    if (!(w.rho > 0) || !std::isfinite(w.rho)) return false;
    if (!std::isfinite(w.rhoE)) return false;
    const Real eInt = internalEnergyDensity(w);
    return (eInt > 0) && std::isfinite(eInt);
}

}

#endif
