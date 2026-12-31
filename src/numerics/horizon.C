#include "numerics/horizon.H"

#include <algorithm>
#include <cmath>

namespace unilowp
{

std::size_t KineticHorizon::idx(const int c)
{
    return static_cast<std::size_t>(c);
}

void KineticHorizon::resize(const int nCells)
{
    const std::size_t n = idx(nCells);
    horizonTimes.assign(n, Real(0));
    chi.assign(n, Real(0));
    beta.assign(n, Real(1));
    a0.assign(n, Real(1));
    a1.assign(n, Real(1));
}

void KineticHorizon::update
(
    const std::vector<Real>& cellRate,
    const std::vector<Real>& cellVolume,
    const std::vector<Real>& nu,
    const Real               cfl
)
{
    const std::size_t n = chi.size();
    for (std::size_t c = 0; c < n; ++c)
    {
        const Real rate = cellRate[c];
        horizonTimes[c] = (rate > VSMALL) ? cfl*cellVolume[c]/rate : Real(0);

        const Real nuC = std::max(nu[c], Real(0));
        chi[c] = horizonTimes[c]*nuC;

        horizonWeights(chi[c], a0[c], a1[c]);
        //- Zero exp(-chi) only when the residual share falls below machine
        //- precision MACHINE_EPS; no hand-rounded horizon exponent cutoff.
        const Real em = (chi[c] >= 0) ? std::exp(-chi[c]) : Real(0);
        beta[c] = (em < MACHINE_EPS) ? Real(0) : em;
    }
}

Real KineticHorizon::projectionWeight
(
    const Real horizonTime,
    const Real nu
)
{
    const Real eta = std::max(horizonTime, Real(0))*std::max(nu, Real(0));
    return (eta > 0 && std::isfinite(eta)) ? Real(1 - std::exp(-eta)) : Real(0);
}

FaceWeights KineticHorizon::internalFace
(
    const Real TL,
    const Real TR,
    const Real dL,
    const Real dR,
    const Real nuL,
    const Real nuR,
    const Real nuFace
)
{
    FaceWeights w;
    //- WPD-II face closure: distance-weighted average of the cell horizons
    //- and relaxation time of the face state (nuFace = p_face/mu(T_face)).
    const Real denom = dL + dR;
    const Real Tface = (denom > VSMALL)
        ? (dR*TL + dL*TR)/denom : 0.5*(TL + TR);
    w.nuFace  = std::max(nuFace, Real(0));
    w.etaFace = Tface*w.nuFace;
    horizonWeights(w.etaFace, w.A0Face, w.A1Face);
    //- First-order NS/Shakhov two-sided relaxation weight: use the harmonic
    //- mean of the two cell collision frequencies, so a dense-vacuum face
    //- has nuHarm -> 0 and A1 -> 0 (no spurious viscous/heat flux driven by
    //- a vacuum gradient).  On smooth dense faces nuHarm reduces to the
    //- common cell value.
    const Real nuLc = std::max(nuL, Real(0));
    const Real nuRc = std::max(nuR, Real(0));
    const Real nuHarm = (nuLc > 0 && nuRc > 0)
        ? (2.0*nuLc*nuRc/(nuLc + nuRc)) : Real(0);
    Real a0Harm = 0;
    horizonWeights(Tface*nuHarm, a0Harm, w.A1Face);
    w.tauFace = (w.nuFace > SMALL) ? 1.0/w.nuFace : Real(0);
    w.weightL = projectionWeight(Tface, nuL);
    w.weightR = projectionWeight(Tface, nuR);
    return w;
}

FaceWeights KineticHorizon::singleSidedFace
(
    const Real cellEtaLive,
    const Real nuLive
)
{
    FaceWeights w;
    w.etaFace = cellEtaLive;
    horizonWeights(w.etaFace, w.A0Face, w.A1Face);
    w.nuFace  = std::max(nuLive, Real(0));
    w.tauFace = (w.nuFace > SMALL) ? 1.0/w.nuFace : Real(0);
    w.weightL = 0;
    w.weightR = 0;
    return w;
}

FaceWeights KineticHorizon::wallFace
(
    const Real cellEtaOwner,
    const Real nuOwner
)
{
    return singleSidedFace(cellEtaOwner, nuOwner);
}

}
