#ifndef WPD_MESH_TOOLS_H
#define WPD_MESH_TOOLS_H

#include <petsc.h>

#include <cmath>
#include <cstdint>
#include <algorithm>

#include "core/types.H"

namespace wpd
{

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

inline std::uint64_t hashMix(std::uint64_t state, const std::uint64_t v)
{
    state ^= v;
    return state*1099511628211ull;
}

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
    std::uint64_t hashValue = 1469598103934665603ull;
    for (int d = 0; d < 3; ++d)
    {
        const Real c = (d == 0) ? centroid.x
                     : ((d == 1) ? centroid.y : centroid.z);
        const std::int64_t q = static_cast<std::int64_t>
        (
            std::llround(static_cast<double>(c)/static_cast<double>(qm))
        );
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(q))));
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(q) >> 32)));
    }
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(hashValue ^ (hashValue >> 32))));
}

inline PetscInt faceIdentity(const Vec3& centroid)
{
    const Real qm = identityQuantum();
    std::uint64_t hashValue = 1469598103934665603ull;
    for (int d = 0; d < 3; ++d)
    {
        const Real c = (d == 0) ? centroid.x
                     : ((d == 1) ? centroid.y : centroid.z);
        const std::int64_t q = static_cast<std::int64_t>
        (
            std::llround(static_cast<double>(c)/static_cast<double>(qm))
        );
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(q))));
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(q) >> 32)));
    }
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(hashValue ^ (hashValue >> 32))));
}

//- Full-width face identity.  The 32-bit faceIdentity() is fine for a
//- per-face lookup in one rank, but a rank-boundary exchange compares ids
//- across ranks, where a collision would route a parcel to a wrong face, so
//- the exchange uses all 64 bits.
inline std::uint64_t faceIdentity64(const Vec3& centroid)
{
    const Real qm = identityQuantum();
    std::uint64_t hashValue = 1469598103934665603ull;
    for (int d = 0; d < 3; ++d)
    {
        const Real c = (d == 0) ? centroid.x
                     : ((d == 1) ? centroid.y : centroid.z);
        const std::int64_t q = static_cast<std::int64_t>
        (
            std::llround(static_cast<double>(c)/static_cast<double>(qm))
        );
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(q))));
        hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
            static_cast<std::uint32_t>(
                static_cast<std::uint64_t>(q) >> 32)));
    }
    return hashValue ^ (hashValue >> 32);
}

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
    std::uint64_t hashValue = hashMix
    (
        0x9e3779b97f4a7c15ull,
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(identity))
    );
    //- Both halves of the base seed take part, otherwise two streams whose
    //- bases differ by a multiple of 2^32 are the same stream.
    hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(baseSeed)));
    hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(baseSeed >> 32)));
    hashValue ^= hashValue >> 33;
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(hashValue ^ (hashValue >> 32))));
}

inline PetscInt parcelKey(const PetscInt cellId, const PetscInt step, const PetscInt j)
{
    std::uint64_t hashValue = hashMix
    (
        0x9e3779b97f4a7c15ull,
        static_cast<std::uint64_t>(static_cast<std::uint32_t>(cellId))
    );
    hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(step)));
    hashValue = hashMix(hashValue, static_cast<std::uint64_t>(
        static_cast<std::uint32_t>(j)));
    hashValue ^= hashValue >> 33;
    return static_cast<PetscInt>(
        static_cast<std::int32_t>(
            static_cast<std::uint32_t>(hashValue ^ (hashValue >> 32))));
}

}
#endif
