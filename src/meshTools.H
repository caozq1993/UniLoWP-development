#ifndef WPD_MESH_TOOLS_H
#define WPD_MESH_TOOLS_H

#include <petsc.h>

#include <cmath>
#include <cstdint>
#include <algorithm>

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

struct Prim
{
    Real rho;
    Vec3 U;
    Real T;

    Prim() : rho(0), U(0, 0, 0), T(0) {}
};


//- xoshiro256** generator with splitmix64 seeding.  Reproducible per cell /
//- per parcel through the global identity hashing below.
struct Rng
{
    std::uint64_t s0, s1, s2, s3;

    explicit Rng(const std::uint64_t seed)
    {
        std::uint64_t z = seed + 0x9e3779b97f4a7c15ull;
        s0 = splitmix(z);
        s1 = splitmix(z);
        s2 = splitmix(z);
        s3 = splitmix(z);
    }

    static std::uint64_t splitmix(std::uint64_t& z)
    {
        z += 0x9e3779b97f4a7c15ull;
        std::uint64_t x = z;
        x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27))*0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    static std::uint64_t rotl(const std::uint64_t x, const int k)
    {
        return (x << k) | (x >> (64 - k));
    }

    std::uint64_t next()
    {
        const std::uint64_t r = rotl(s1*5, 7)*9;
        const std::uint64_t t = s1 << 17;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = rotl(s3, 45);
        return r;
    }

    Real uniform01()
    {
        return static_cast<Real>(next() >> 11)*(1.0/9007199254740992.0);
    }

    //- Box-Muller standard normal.
    Real gaussNormal()
    {
        Real u1 = 1.0 - uniform01();
        if (u1 < VSMALL_) u1 = VSMALL_;
        const Real u2 = uniform01();
        return std::sqrt(-2.0*std::log(u1))
              *std::cos(6.28318530717958647692*u2);
    }
};

inline std::uint64_t hashMix(std::uint64_t h, const std::uint64_t v)
{
    h ^= v;
    return h*1099511628211ull;
}

//- Centroid quantisation used to build the rank-independent cell/face
//- identities below.  Two centroids closer than this quantum hash to the
//- same identity, so it must stay well below the smallest cell.
//- Mesh::buildGeometry() sets it to min(1 um, h_min/20).
inline Real& identityQuantum()
{
    static Real q = 1.0e-6;
    return q;
}

//- Global cell identity from the centroid (mesh-independent, so a domain
//- decomposition does not change the RNG stream).
inline PetscInt cellIdentity(const Vec3& centroid)
{
    const Real qm = identityQuantum();
    std::uint64_t h = 1469598103934665603ull;
    for (int d = 0; d < 3; ++d)
    {
        const Real c = (d == 0) ? centroid.x
                     : ((d == 1) ? centroid.y : centroid.z);
        const std::int64_t q = static_cast<std::int64_t>
        (
            std::llround(static_cast<double>(c)/static_cast<double>(qm))
        );
        h = hashMix(h, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(q))));
        h = hashMix(h, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(q) >> 32)));
    }
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(h ^ (h >> 32))));
}

inline PetscInt faceIdentity(const Vec3& centroid)
{
    const Real qm = identityQuantum();
    std::uint64_t h = 1469598103934665603ull;
    for (int d = 0; d < 3; ++d)
    {
        const Real c = (d == 0) ? centroid.x
                     : ((d == 1) ? centroid.y : centroid.z);
        const std::int64_t q = static_cast<std::int64_t>
        (
            std::llround(static_cast<double>(c)/static_cast<double>(qm))
        );
        h = hashMix(h, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(q))));
        h = hashMix(h, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(q) >> 32)));
    }
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(h ^ (h >> 32))));
}

//- Per-step stream base: (seed, step, domain) mixed in 64 bits.  The step term
//- must not be formed in PetscInt arithmetic: `seed + 104729*(step+1)` wraps a
//- 32-bit signed integer after ~20500 steps, i.e. signed-overflow UB in a run
//- of any realistic length (`cylinder_M20_Kn1` reaches 70000 steps).  `domain`
//- separates the independent consumers of a step (seeding, source sampling,
//- wall collision, survival) so they never draw the same numbers for the same
//- parcel.
inline std::uint64_t stepStreamSeed
(
    const PetscInt      seed,
    const PetscInt      step,
    const std::uint64_t domain
)
{
    std::uint64_t z = static_cast<std::uint64_t>(seed)
        + 0x9e3779b97f4a7c15ull
         *static_cast<std::uint64_t>(static_cast<std::uint32_t>(step) + 1u)
        + 0xd1b54a32d192ed03ull*domain;
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27))*0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline PetscInt cellStreamSeed
(
    const std::uint64_t baseSeed,
    const PetscInt      identity
)
{
    std::uint64_t h = hashMix
    (
        0x9e3779b97f4a7c15ull,
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(identity))
    );
    //- Both halves of the base seed take part, otherwise two streams whose
    //- bases differ by a multiple of 2^32 are the same stream.
    h = hashMix(h, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(baseSeed)));
    h = hashMix(h, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(baseSeed >> 32)));
    h ^= h >> 33;
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(h ^ (h >> 32))));
}

inline PetscInt parcelKey(const PetscInt cellId, const PetscInt step, const PetscInt j)
{
    std::uint64_t h = hashMix
    (
        0x9e3779b97f4a7c15ull,
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(cellId))
    );
    h = hashMix(h, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(step)));
    h = hashMix(h, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(j)));
    h ^= h >> 33;
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(h ^ (h >> 32))));
}

}
#endif
