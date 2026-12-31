#include "operators/wave/waveOutflowLimiter.H"

#include <algorithm>
#include <cmath>
#include <limits>

namespace unilowp
{

Real WaveOutflowLimiter::factor(const Inputs& in) const
{
    const ConservedState& w = in.w;
    const Real cellVolume = in.cellVolume;
    const Real outWaveMass = in.outWaveMass;
    const Real outWaveEnergy = in.outWaveEnergy;
    const Vec3& outWaveMomentum = in.outWaveMomentum;
    const Real outParticleMass = in.outParticleMass;
    const Real outParticleEnergy = in.outParticleEnergy;
    const Vec3& outParticleMomentum = in.outParticleMomentum;

    using L = long double;

    //- Along theta in [0, 1] every updated conserved component is linear:
    //-   X(theta) = X0 - theta*Xd,  X in {mass, mom, energy}.
    const L m0 = static_cast<L>(w.rho*cellVolume)
        - static_cast<L>(outParticleMass);
    const L dm = static_cast<L>(outWaveMass);

    const L px0 = static_cast<L>(w.rhoU.x*cellVolume)
        - static_cast<L>(outParticleMomentum.x);
    const L py0 = static_cast<L>(w.rhoU.y*cellVolume)
        - static_cast<L>(outParticleMomentum.y);
    const L pz0 = static_cast<L>(w.rhoU.z*cellVolume)
        - static_cast<L>(outParticleMomentum.z);
    const L dpx = static_cast<L>(outWaveMomentum.x);
    const L dpy = static_cast<L>(outWaveMomentum.y);
    const L dpz = static_cast<L>(outWaveMomentum.z);

    const L e0 = static_cast<L>(w.rhoE*cellVolume)
        - static_cast<L>(outParticleEnergy);
    const L de = static_cast<L>(outWaveEnergy);

    //- With rho(theta) > 0, internal energy per unit volume has the same sign
    //- as Q(theta) = M*E - 0.5*|P|^2 = q0 + q1*theta + q2*theta^2.
    const L q0 = m0*e0 - 0.5L*(px0*px0 + py0*py0 + pz0*pz0);
    const L q1 = -(m0*de + dm*e0 - (px0*dpx + py0*dpy + pz0*dpz));
    const L q2 = dm*de - 0.5L*(dpx*dpx + dpy*dpy + dpz*dpz);

    //- Critical values of theta in (0, 1): at most one linear root, at most
    //- two quadratic roots (1 + 2 plus the two endpoints 0 and 1 = at most 5).
    long double pts[5] = {0.0L, 1.0L};
    int nPts = 2;

    const L rhoRoot = (dm != 0.0L) ? (m0/dm) : std::numeric_limits<L>::quiet_NaN();
    if (rhoRoot > 0.0L && rhoRoot < 1.0L)
    {
        pts[nPts++] = rhoRoot;
    }

    if (q2 == 0.0L)
    {
        if (q1 != 0.0L)
        {
            const L r = -q0/q1;
            if (r > 0.0L && r < 1.0L) pts[nPts++] = r;
        }
    }
    else
    {
        const L disc = std::fma(q1, q1, -4.0L*q2*q0);
        if (disc >= 0.0L)
        {
            const L sq = std::sqrt(disc);
            const L q = -0.5L*(q1 + std::copysign(sq, q1));
            const L r1 = q/q2;
            if (r1 > 0.0L && r1 < 1.0L) pts[nPts++] = r1;
            if (q != 0.0L)
            {
                const L r2 = q0/q;
                if (r2 > 0.0L && r2 < 1.0L) pts[nPts++] = r2;
            }
        }
    }

    for (int i = 1; i < nPts; ++i)
    {
        const L v = pts[i];
        int j = i;
        while (j > 0 && pts[j - 1] > v)
        {
            pts[j] = pts[j - 1];
            --j;
        }
        pts[j] = v;
    }

    //- On each open interval between adjacent critical values neither
    //- polynomial has a root, so both signs are constant.  The largest
    //- admissible theta is the largest right endpoint of a feasible interval.
    L bestSup = 0.0L;
    for (int i = 0; i + 1 < nPts; ++i)
    {
        const L a = pts[i];
        const L b = pts[i + 1];
        if (!(b > a)) continue;
        const L mid = a + 0.5L*(b - a);
        const L mMid = m0 - mid*dm;
        const L qMid = std::fma(std::fma(q2, mid, q1), mid, q0);
        if (mMid > 0.0L && qMid > 0.0L)
        {
            bestSup = std::max(bestSup, b);
        }
    }

    const L dblEps = static_cast<L>(std::numeric_limits<double>::epsilon());
    const L roundoffMargin = 64.0L*dblEps;
    const bool oneStrictlyInside =
        (m0 - dm > 0.0L) && (std::fma(std::fma(q2, 1.0L, q1), 1.0L, q0) > 0.0L);
    Real th = (bestSup >= 1.0L && oneStrictlyInside)
        ? Real(1)
        : static_cast<Real>(bestSup*(1.0L - roundoffMargin));
    th = std::max(Real(0), std::min(Real(1), th));
    if (!(th > 0)) return Real(0);

    //- One exact double verification with the cell update expressions.
    const Real rhoV = w.rho*cellVolume;
    const Real rhoN = (rhoV - th*outWaveMass - outParticleMass)/cellVolume;
    if (!(rhoN > 0)) return Real(0);
    const Vec3 momN =
        (w.rhoU*cellVolume - th*outWaveMomentum - outParticleMomentum)/cellVolume;
    const Real EN =
        (w.rhoE*cellVolume - th*outWaveEnergy - outParticleEnergy)/cellVolume;
    return internalEnergyDensity(rhoN, momN, EN) > 0 ? th : Real(0);
}

}
