#ifndef UNILOWP_WAVE_OUTFLOW_LIMITER_H
#define UNILOWP_WAVE_OUTFLOW_LIMITER_H

#include "core/types.H"

namespace unilowp
{

//- Donor wave-outflow limiter for the wave channel flux factor theta.
//- Scales only the donor wave flux (parcel crossings stay unchanged) so the
//- cell retains positive mass and positive internal energy after both parcel
//- and wave outflows.  The factor is the closed-form upper endpoint of the
//- feasible theta interval obtained by intersecting a linear density bound
//- with a quadratic internal-energy bound, followed by one exact double check.
//- Contains no fixed-iteration trial loops and no MPI communication.
class WaveOutflowLimiter
{
public:
    struct Inputs
    {
        const ConservedState& w;
        Real cellVolume;
        Real outWaveMass;
        Real outWaveEnergy;
        const Vec3& outWaveMomentum;
        Real outParticleMass;
        Real outParticleEnergy;
        const Vec3& outParticleMomentum;
    };

    Real factor(const Inputs& in) const;
};

}

#endif
