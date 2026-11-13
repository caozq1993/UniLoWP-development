#ifndef WPD_CORE_TYPES_H
#define WPD_CORE_TYPES_H

#include <petsc.h>

#include <cmath>

namespace wpd
{

using Real = PetscReal;

constexpr Real SMALL_  = 1.0e-15;
constexpr Real VSMALL_ = 1.0e-300;
constexpr Real GREAT_  = 1.0e300;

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

// drop the out-of-plane component on a 2-D mesh (v_z carries energy only)
inline Vec3 activeVector(const Vec3& v, const PetscInt nd)
{
    return (nd >= 3) ? v : Vec3(v.x, v.y, 0);
}

inline Vec3 normalised(const Vec3& a)
{
    const Real m = mag(a);
    return (m > VSMALL_) ? a/m : Vec3(0, 0, 0);
}

//- Conserved state w = (rho, rho*U, rho*E) with nd active momentum components.
struct Cons
{
    Real rho;
    Vec3 rhoU;
    Real rhoE;

    Cons() : rho(0), rhoU(0, 0, 0), rhoE(0) {}
    Cons(const Real r, const Vec3& m, const Real e) : rho(r), rhoU(m), rhoE(e) {}
};

//- Finite-value test of a conserved state.  It precedes every comparison:
//- NaN makes both rho < 0 and a vacuum test false, so it must never be
//- mistaken for either.
inline bool finiteConserved(const Cons& w)
{
    return std::isfinite(w.rho) && std::isfinite(w.rhoU.x)
        && std::isfinite(w.rhoU.y) && std::isfinite(w.rhoU.z)
        && std::isfinite(w.rhoE);
}

//- Boundary patch vocabulary shared by the geometry, configuration and
//- boundary layers (kept here so mesh.H does not depend on properties.H).
enum class PatchKind
{
    //- WALL CLASSIFICATION.  Two axes -- energy (adiabatic vs isothermal) and
    //- tangential momentum (slip = specular vs no-slip = diffuse).  The fourth
    //- corner (isothermal + specular) is not physical: a specular reflection is
    //- elastic, it cannot exchange energy.
    symmetry,      //- geometric alias of slipWall (a symmetry plane)
    wedge,         //- geometric alias of slipWall (1-cell-thick cut plane)
    slipWall,      //- ADIABATIC + SLIP: specular image, no mass/energy/shear
    isothermalWall,//- ISOTHERMAL + NO-SLIP: Maxwell diffuse/specular mix at
                   //- wallT, accommodation from the patch or the global value
    adiabaticWall, //- ADIABATIC + NO-SLIP: fully diffuse at the wall temperature
                   //- that makes the net wall heat flux zero (solved per face)
    inlet,         //- ghost = patch state (rho, U, T); under subsonic
                   //- back-pressure it follows the interior state instead
    //- Fixed pressure p = rho R T, fixed temperature T, gas AT REST (U = 0).
    //- The ghost is imposed unconditionally, so the face sees reservoir gas
    //- from both sides: inflow when p_int < p_res, outflow when p_int > p_res,
    //- and zero net mass flux exactly at p_int = p_res.
    reservoir,
    outlet,        //- zero-gradient copy of the owner state
    vacuum,        //- zero-state ghost: open face, outflow only
    periodic,      //- homogeneous-direction wrap (one cell layer; a periodic
                   //- face must be normal to a direction with one cell)
    //- Parse sentinel only; never a configuration keyword.
    undefined
};

//- The ONE user-facing keyword of a patch kind (the only string
//- parsePatchKind accepts).  Single source for every log line that prints a
//- boundary type, so a renamed kind cannot keep printing its old name.
inline const char* patchKindName(const PatchKind kind)
{
    switch (kind)
    {
        case PatchKind::symmetry:      return "symmetry";
        case PatchKind::wedge:         return "wedge";
        case PatchKind::slipWall:      return "slipWall";
        case PatchKind::isothermalWall: return "isothermalWall";
        case PatchKind::adiabaticWall: return "adiabaticWall";
        case PatchKind::inlet:         return "inlet";
        case PatchKind::reservoir:     return "reservoir";
        case PatchKind::outlet:        return "outlet";
        case PatchKind::vacuum:        return "vacuum";
        case PatchKind::periodic:      return "periodic";
        default:                       return "undefined";
    }
}

//- Physical state imposed on (or solved for) one boundary patch.  The mesh
//- stores a PatchSpec per patch; the boundary layer turns it into concrete
//- ghost states and wall temperatures.
struct PatchSpec
{
    PatchKind kind;
    Real      rho;
    Vec3      U;
    Real      T;
    //- Per-patch Maxwell accommodation; < 0 keeps the global wallAccommodation.
    Real      accommodation = -1.0;
};

}

#endif
