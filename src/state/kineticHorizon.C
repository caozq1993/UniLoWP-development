#include "state/kineticHorizon.H"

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
    const Real nuL,
    const Real nuR
)
{
    FaceWeights w;
    //- nu_ij = 2 nuL nuR/(nuL+nuR), the harmonic mean; its reciprocal is the
    //- arithmetic mean of tau, i.e. the paper's tau_ij = (tau_L+tau_R)/2.
    w.nuFace = (nuL + nuR > VSMALL_)
        ? 2.0*nuL*nuR/(nuL + nuR) : Real(0);
    //- Eq.(17): eta_ij = T_ij/tau_ij with T_ij the mean horizon time.
    w.etaFace = 0.5*(TL + TR)*w.nuFace;
    horizonWeights(w.etaFace, w.A0Face, w.A1Face);
    w.tauFace = (w.nuFace > SMALL_) ? 1.0/w.nuFace : Real(0);
    return w;
}

FaceWeights KineticHorizon::wallFace
(
    const Real etaCellOwner,
    const Real nuOwner
)
{
    FaceWeights w;
    w.etaFace = etaCellOwner;
    horizonWeights(w.etaFace, w.A0Face, w.A1Face);
    w.nuFace  = nuOwner;
    w.tauFace = (nuOwner > SMALL_) ? 1.0/nuOwner : Real(0);
    return w;
}

}
