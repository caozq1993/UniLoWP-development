//= tools/flux_test.C =========================================================
// Standalone unit test of the WPD Part I wave flux in flux.H.
//
// Case: a face with unit normal e0 = x and a pure shear du_y/dx = G, with the
// two sides identical (L = R), so that reconstruction and upwinding vanish.
// The only surviving term is the first-order block
//     F = A1(eta) * fluxVisc = A1(eta) * (-mu*G)   (Mdt = 0 for this state).
//
// ACCEPTANCE:
//   eta -> 0   :  F / (-mu G) -> 0   (free-molecular limit; particles carry it)
//   eta >~ 20  :  F / (-mu G) -> 1   (Navier-Stokes limit; A1 -> 1)
//
// Build & run:
//   mpicxx -O2 -std=c++17 -Isrc $(pkg-config --cflags PETSc) tools/flux_test.C \
//          -o /tmp/flux_test $(pkg-config --libs PETSc) && /tmp/flux_test
//=============================================================================
#include <cmath>
#include <cstdio>

#include "flux.H"

using namespace wpd;

int main()
{
    // Argon-like state, arbitrary absolute level.
    const Real Rgas = 208.132;
    const Real gamma = 5.0/3.0;
    const Real rho = 1.0;
    const Real T = 300.0;
    const Real p = rho*Rgas*T;
    const Real G = 1.0e4;            // du_y/dx
    const int nd = 2;                // 2-D reduction
    const int nDOF = 3;              // argon: gamma = 1 + 2/nDOF = 5/3

    fluxNSFlag() = true;
    prandtlNumber() = 1.0;           // pure BGK: q_NS = q_BGK

    Cons W;
    W.rho = rho;
    W.rhoU = Vec3(0, 0, 0);
    W.rhoE = 0.5*rho*(static_cast<Real>(3)*Rgas*T);

    FaceGrad g{};                    // value-init: zero every gradient
    g.du[1][0] = G;                  // du_y/dx, nothing else

    const Real tau = 4.0e-5;
    const Real nu = 1.0/tau;
    const Real mu = p/nu;            // = p*tau
    std::printf("tau=%.3e  mu=%.6e  p=%.6e  p*tau=%.6e\n",
                (double)tau, (double)mu, (double)p, (double)(p*tau));
    std::printf("%10s %14s %14s %10s %10s\n",
                "eta", "F_mom_y", "-mu*G", "ratio", "A1");

    int nFail = 0;
    for (const Real eta : {0.0, 0.25, 1.0, 5.0, 25.0})
    {
        Real F[NQMAX] = {};
        wpdWaveFlux
        (
            0, nd, nDOF,
            W, W, g, false,
            eta, nu, Rgas, gamma, 0.0, F
        );
        Real A0 = 0, A1 = 0;
        horizonWeights(eta, A0, A1);
        const Real ratio = F[2]/(-mu*G);
        std::printf("%10.3e %14.6e %14.6e %10.3e %10.3e\n",
                    (double)eta, (double)F[2], (double)(-mu*G),
                    (double)ratio, (double)A1);
        if (eta == 0.0 && std::fabs(ratio) > 1.0e-12)
        {
            std::printf("FAIL: eta=0 wave flux is not zero (%.3e)\n",
                        (double)ratio);
            ++nFail;
        }
        if (eta == 25.0 && (ratio < 0.99 || ratio > 1.01))
        {
            std::printf("FAIL: eta=25 ratio %.3f outside [0.99,1.01]\n",
                        (double)ratio);
            ++nFail;
        }
    }

    std::printf(nFail ? "RESULT: %d FAILURE(S)\n" : "RESULT: PASS\n", nFail);
    return nFail ? 1 : 0;
}
