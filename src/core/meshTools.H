#ifndef UNILOWP_MESH_TOOLS_H
#define UNILOWP_MESH_TOOLS_H

#include <petsc.h>

#include <cmath>
#include <cstdint>
#include <algorithm>

#include "core/types.H"

namespace unilowp
{

struct PrimitiveState
{
    Real rho;
    Vec3 U;
    Real T;

    PrimitiveState() : rho(0), U(0, 0, 0), T(0) {}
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

//- Full-width face identity.  Used both for rank-boundary exchanges and for
//- per-face RNG streams / parcel keys, so collisions cannot route a parcel to
//- a wrong face or correlate independent streams.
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

}
#endif
