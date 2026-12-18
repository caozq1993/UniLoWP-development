#include "numerics/horizon.H"

#include <algorithm>
#include <cmath>

namespace wpd
{

namespace
{
//- exp(-40) is already ~4e-18, below any mass that can be resolved by a
//- parcel, so the beta cut changes no modelled quantity.
constexpr Real kEtaBetaCut = 40.0;
}

std::size_t KineticHorizon::idx(const int c)
{
    return static_cast<std::size_t>(c);
}

void KineticHorizon::resize(const int nCells)
{
    const std::size_t n = idx(nCells);
    T_.assign(n, Real(0));
    chi_.assign(n, Real(0));
    beta_.assign(n, Real(1));
    a0_.assign(n, Real(1));
    a1_.assign(n, Real(1));
}

void KineticHorizon::update
(
    const std::vector<Real>& cellRate,
    const std::vector<Real>& cellVolume,
    const std::vector<Real>& nu,
    const Real               cfl
)
{
    const std::size_t n = chi_.size();
    for (std::size_t c = 0; c < n; ++c)
    {
        const Real rate = cellRate[c];
        T_[c] = (rate > VSMALL_) ? cfl*cellVolume[c]/rate : Real(0);

        const Real nuC = std::max(nu[c], Real(0));
        chi_[c] = T_[c]*nuC;

        horizonWeights(chi_[c], a0_[c], a1_[c]);
        Real b = (chi_[c] >= 0 && chi_[c] < kEtaBetaCut)
               ? std::exp(-chi_[c]) : Real(0);
        beta_[c] = b;
    }
}

FaceWeights KineticHorizon::internalFace
(
    const Real TL,
    const Real TR,
    const Real dL,
    const Real dR,
    const Real nuFace
)
{
    FaceWeights w;
    //- WPD-II face closure: distance-weighted average of the cell horizons
    //- and relaxation time of the face state (nuFace = p_face/mu(T_face)).
    const Real denom = dL + dR;
    const Real Tface = (denom > VSMALL_)
        ? (dR*TL + dL*TR)/denom : 0.5*(TL + TR);
    w.nuFace  = std::max(nuFace, Real(0));
    w.etaFace = Tface*w.nuFace;
    horizonWeights(w.etaFace, w.A0Face, w.A1Face);
    w.tauFace = (w.nuFace > SMALL_) ? 1.0/w.nuFace : Real(0);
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
    w.tauFace = (w.nuFace > SMALL_) ? 1.0/w.nuFace : Real(0);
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
