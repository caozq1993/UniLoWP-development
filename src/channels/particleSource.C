#include "channels/particleCloud.H"
#include "physics/reconstruction.H"
#include "physics/flux.H"
#include "core/logging.H"
#include "state/conservedState.H"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

//- The source half of the particle channel: WPD source sampling,
//- inlet/reservoir injection and live-count reweighting.
namespace wpd
{

struct SourceMoments
{
    Real m  = 0;      // <alpha^+>
    Vec3 mU{0, 0, 0}; // <alpha^+ xi>
    Real mE = 0;      // <alpha^+ |xi|^2>/2
};

inline SourceMoments sourceMoments
(
    const Real  alphaC,
    const Vec3& U,
    const Vec3& g,
    const Real  RT
)
{
    SourceMoments S;
    const Real sig = std::sqrt(RT)*mag(g);
    if (!(sig > VSMALL_))
    {
        S.m  = alphaC;
        S.mU = alphaC*U;
        S.mE = 0.5*alphaC*(magSqr(U) + 3.0*RT);
        return S;
    }
    const Real mu  = U & g;
    const Real z   = (alphaC - mu)/sig;
    const Real cdf = 0.5*std::erfc(-z/std::sqrt(2.0));
    const Real pdf = std::exp(-0.5*z*z)/std::sqrt(2.0*M_PI);
    S.m  = sig*(z*cdf + pdf);
    S.mU = S.m*U - RT*cdf*g;
    S.mE = 0.5*(S.m*magSqr(U) - 2.0*mu*RT*cdf
                + RT*sig*(z*cdf + 2.0*pdf) + 2.0*RT*S.m);
    return S;
}

// WPD Part I MC initialization/source, Eq.(66)-(67) and Eq.(75).
PetscErrorCode ParticleCloud::sampleWPD
(
    const Real dt,
    const PetscInt step,
    const std::vector<Real>& betaCell,     // particle source share exp(-eta_cell)
    const std::vector<Real>& horizonTime,  // cell horizon T_c [s]
    const std::vector<Real>& nu,
    const std::vector<Real>& alpha,
    const std::vector<Real>& horizonTimeRate,
    const std::vector<Vec3>& horizonTimeGrad,
    const std::vector<Cons>& tot,
    const std::vector<RelaxTarget>& target,
    const std::vector<CellGrad>&    grad,
    const std::vector<Real>& mParcel,
    const bool initial
)
{
    const Real Rgas = gas.R;
    const Real nDOF = static_cast<Real>(gas.nDOF);
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(gas.nDOF - 3, 0));
    const PetscInt nc = mesh->nCells;
    const char* mode = initial ? "seed" : "source";

    //- Bad-cell audit ledger: cumulative dM per cell (sized once).
    if (auditSourceMass.size() != static_cast<std::size_t>(nc))
    {
        auditSourceMass.assign(static_cast<std::size_t>(nc), Real(0));
    }

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): invalid dt=%.6e", mode, static_cast<double>(dt)
    );
    PetscCheck
    (
        betaCell.size() >= static_cast<std::size_t>(nc)
        && horizonTime.size() >= static_cast<std::size_t>(nc)
        && nu.size() >= static_cast<std::size_t>(nc)
        && alpha.size() >= static_cast<std::size_t>(nc)
        && horizonTimeRate.size() >= static_cast<std::size_t>(nc)
        && horizonTimeGrad.size() >= static_cast<std::size_t>(nc)
        && tot.size() >= static_cast<std::size_t>(nc)
        && target.size() >= static_cast<std::size_t>(nc)
        && grad.size() >= static_cast<std::size_t>(nc)
        && mParcel.size() >= static_cast<std::size_t>(nc), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): inconsistent input sizes beta=%d horizon=%d "
        "nu=%d alpha=%d tot=%d target=%d grad=%d mParcel=%d "
        "cells=%d", mode,
        static_cast<int>(betaCell.size()),
        static_cast<int>(horizonTime.size()),
        static_cast<int>(nu.size()),
        static_cast<int>(alpha.size()),
        static_cast<int>(tot.size()), static_cast<int>(target.size()),
        static_cast<int>(grad.size()), static_cast<int>(mParcel.size()),
        static_cast<int>(nc)
    );

    PetscInt nNew = 0, nRequestCells = 0, nSourceCells = 0;
    PetscInt nRhoClamp = 0, nTClamp = 0, nSingle = 0, nEnergyDegenerate = 0;
    PetscInt nWeightDrop = 0, nSkewBatch = 0;
    Real minNEff = std::numeric_limits<Real>::max();
    PetscInt nAlphaZero = 0, nAlphaStarved = 0;
    PetscInt nQDrop = 0;   // P1-5: batches whose Shakhov q share stayed in the wave
    PetscInt nMassCap = 0;               // batches capped at the cell mass rho V
    Real massCapped = 0;                 // that capped mass, left in the wave
    Real requestedMass = 0, targetMass = 0, actualMass = 0;
    Real targetEnergy = 0, actualEnergy = 0, nsSum = 0, ySum = 0;
    Vec3 targetMom(0, 0, 0), actualMom(0, 0, 0);
    Vec3 targetQ(0, 0, 0), actualQ(0, 0, 0);
    Real targetQAbs = 0;
    Real maxRelMass = 0, maxRelMom = 0, maxRelEnergy = 0, maxRelRot = 0;
    Real maxRelQ = 0;

    std::vector<Vec3> vNew, posNew;
    std::vector<Real> massNew, eiNew;

    //- Gradients of an EMPTY cell: no reconstruction is meaningful there.
    const CellGrad zeroGrad;

    //- Live parcel mass per cell (post transport and survival), for the
    //- anchored source target below.  One pass over the parcels, not per cell.
    PetscCall(refreshLiveMass());

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Cons& w = tot[c];
        if (!(w.rho > 0)) continue;

        const Real Vcell = mesh->cellVolume[c];
        const Real betaC = betaCell[c];
        const Real nuC = nu[c];
        PetscCheck
        (
            betaC >= 0 && betaC <= 1 && std::isfinite(betaC),
            mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid beta[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(betaC)
        );
        PetscCheck
        (
            nuC >= 0 && std::isfinite(nuC), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid nu[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(nuC)
        );

        const Real share = betaC;
        const bool empty = !temperatureResolvable(w);
        const Real alphaC = (initial || empty) ? Real(1) : alpha[c];
        PetscCheck
        (
            alphaC >= 0 && std::isfinite(alphaC),
            mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid alpha[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(alphaC)
        );
        const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
        const RelaxTarget& tg = target[c];        const bool haveT = !empty && tg.valid();
        const bool resolvable = temperatureResolvable(w);
        Vec3 Ucell(0, 0, 0);
        if (haveT)
        {
            Ucell = tg.U;
        }
        else if (!empty && resolvable)
        {
            Ucell = w.rhoU/w.rho;
        }
        Real Tcell = 0;
        if (haveT)
        {
            Tcell = tg.T;
        }
        else if (empty)
        {
            const Real Tref = std::max(props->Tref, Real(1));
            Tcell = (eInt > 0 && std::isfinite(eInt))
                ? 2.0*eInt/(nDOF*w.rho*Rgas) : Tref;
            Tcell = std::min(std::max(Tcell, 1.0e-2*Tref), 1.0e2*Tref);
        }
        else
        {
            Tcell = std::max(props->Tref, Real(1));
        }
        //- Eq.(4): the heat flux G itself carries is (1-Pr) q, not q.
        const Vec3 qCell = haveT ? tg.gHeatFlux() : Vec3(0, 0, 0);
        const CellGrad& gcell = empty ? zeroGrad : grad[c];
        PetscCheck
        (
            Tcell > 0 && std::isfinite(Tcell), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid Maxwellian temperature T=%.6e at cell %d",
            mode, static_cast<double>(Tcell), static_cast<int>(c)
        );
        const Real sigT = std::sqrt(Rgas*Tcell);

        const Real RTsrc = Rgas*Tcell;
        SourceMoments S = (!initial && !empty && resolvable)
            ? sourceMoments(alphaC, Ucell, horizonTimeGrad[c], RTsrc)
            : SourceMoments{alphaC, alphaC*Ucell,
                            0.5*alphaC*(magSqr(Ucell) + 3.0*RTsrc)};
        //- Every node clipped away: no source shape is left, keep the
        //- cell-mean Maxwellian (the batch still carries dM).
        if (!(S.m > VSMALL_) || !std::isfinite(static_cast<double>(S.m)))
        {
            S = SourceMoments{1.0, Ucell,
                              0.5*(magSqr(Ucell) + 3.0*RTsrc)};
        }

        //- Anchored particle share (paper Step 3): the cell carries
        //- e^{-eta}*rho*V of particle mass.  dM refills the deficit against
        //- the LIVE parcel mass (post transport and survival), so transport
        //- losses and boundary escapes are repaired and not just the mass
        //- absorbed by survival.  In the anchored state dM reduces to the
        //- absorbed share (1 - e^{-nu dt}) e^{-eta} rho V, i.e. the
        //- horizon-exchange source of Eq.(67) is the anchored special case.
        //- For an unresolvable cell nu = 0 gives beta = 1, so the empty path
        //- needs no separate mass target.  The wave content U - P always
        //- covers dM (share <= 1), the wave never goes negative, and the
        //- rho*V cap below is a pure round-off guard.
        const Real pLive = initial ? Real(0) : cellMass[c];
        const Real dMstep = std::max(share*w.rho*Vcell - pLive, Real(0));
        PetscCheck
        (
            dMstep >= 0 && std::isfinite(dMstep), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid source mass dM=%.6e at cell %d "
            "(beta=%.6e rho=%.6e V=%.6e pLive=%.6e)", mode,
            static_cast<double>(dMstep), static_cast<int>(c),
            static_cast<double>(share),
            static_cast<double>(w.rho), static_cast<double>(Vcell),
            static_cast<double>(pLive)
        );

        //- The anchor recomputes the deficit from the live mass every step,
        //- so an undeliverable batch is retried automatically next step.
        const Real dMtotal = dMstep;
        if (!(dMtotal > samplingMassFloor))
        {
            continue;
        }
        ++nRequestCells;
        requestedMass += dMstep;
        auditSourceMass[static_cast<std::size_t>(c)] += dMstep;
        Real dM = dMtotal;

        if (!empty)
        {
            PetscCheck
            (
                eInt > 0 && std::isfinite(eInt), mesh->comm, PETSC_ERR_FP,
                "sampleWPD(%s): positive source mass but invalid internal "
                "energy at cell %d: dM=%.6e rhoE=%.6e eInt=%.6e", mode,
                static_cast<int>(c), static_cast<double>(dM),
                static_cast<double>(w.rhoE), static_cast<double>(eInt)
            );
        }

        const Real m_r = mParcel[static_cast<std::size_t>(c)];
        PetscCheck
        (
            m_r > VSMALL_ && std::isfinite(m_r), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid parcel mass m_p=%g at cell %d "
            "(rho*V/refParcelsPerCell)",
            mode, static_cast<double>(m_r), static_cast<int>(c)
        );
        //- Memory guard: a source batch is a fraction of the cell's reference
        //- population, so 100x that (with a floor) never trips.
        const PetscInt maxNs = static_cast<PetscInt>
        (
            std::max(Real(1000), Real(100)*w.rho*Vcell/m_r)
        );

        //- Admissible bound of the particle channel: P_mass <= rho V.  The
        //- excess stays in the wave, because U = W + P is never touched.
        const Real dMlimit = std::max(w.rho*Vcell, Real(0));
        if (dM > dMlimit)
        {
            massCapped += dM - dMlimit;
            ++nMassCap;
            dM = dMlimit;
        }

        const PetscInt gcid = cellIdentity(mesh->cellCenter[c]);
        Rng rng
        (
            cellStreamSeed
            (
                stepStreamSeed(props->seed, step, initial ? 3 : 0), gcid
            )
        );

        //- Random rounding: E[Ns]=dM/m_r.  A guard breach fails descriptively
        //- instead of clipping and changing E[Ns].
        const Real yExpect = dM/m_r;
        Real nDraw = std::floor(yExpect + rng.uniform01());

        const bool qCorrection = haveT && (1.0 - tg.gas.Pr) != 0
            && tg.p() > VSMALL_ && magSqr(tg.q) > 0;

        PetscCheck
        (
            nDraw >= 0 && nDraw <= static_cast<Real>(maxNs),
            mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
            "sampleWPD(%s): requested %g parcels at cell %d exceeds safety "
            "guard %d (dM=%.6e m_p=%.6e); increase refParcelsPerCell "
            "or check the cell state",
            mode, static_cast<double>(nDraw), static_cast<int>(c),
            static_cast<int>(maxNs), static_cast<double>(dM),
            static_cast<double>(m_r)
        );
        const PetscInt nDrawN = static_cast<PetscInt>(nDraw);
        ySum += yExpect;
        if (nDrawN == 0)
        {
            //- Rounding produced no parcel: the undelivered deficit stays in
            //- the live mass, so the next step's anchor re-requests it.
            continue;
        }
        ++nSourceCells;

        //- Second-order source batch (Eq.67/75).
        {
            vNew.assign(static_cast<std::size_t>(nDrawN), Vec3(0, 0, 0));
            posNew.assign(static_cast<std::size_t>(nDrawN), Vec3(0, 0, 0));
            massNew.assign(static_cast<std::size_t>(nDrawN), Real(0));
            eiNew.assign(static_cast<std::size_t>(nDrawN), Real(0));

            const Real oneMinusPr = haveT ? (1.0 - tg.gas.Pr) : Real(0);
            const Vec3 qPhys = haveT ? tg.q : Vec3(0, 0, 0);
            const Real pT = haveT ? tg.p() : Real(0);
            const Real RT = Rgas*Tcell;
            const bool usePsi = (nDrawN > 1) && (oneMinusPr != 0)
                && (pT > VSMALL_) && (magSqr(qPhys) > 0);
            //- Eq.(67): the source is G_T(xi) at the horizon x_c - xi*T_h.
            //- One velocity fixes both the backward path and the molecule, so
            //- xi is drawn from the cell Maxwellian and carries the density
            //- ratio G_T(xi)/M_c(xi) of the horizon state as its weight.
            const Real Th = horizonTime[c];

            PetscInt nKept = 0;
            Real wSum = 0;
            PetscInt nPositive = 0;
            PetscInt nAlphaPos = 0;
            for (PetscInt i = 0; i < nDrawN; ++i)
            {
                const Vec3 xi = Ucell + Vec3
                (
                    std::sqrt(RT)*rng.gaussNormal(),
                    std::sqrt(RT)*rng.gaussNormal(),
                    std::sqrt(RT)*rng.gaussNormal()
                );
                Vec3 pos(0, 0, 0);
                PetscCall(mesh->sampleCellPoint(c, rng, pos));
                const Vec3 dxH = -Th*xi;

                Real rhoLoc = w.rho + (gcell.rho & dxH);
                if (!(rhoLoc > 0.1*w.rho) || !std::isfinite(rhoLoc))
                {
                    rhoLoc = 0.1*w.rho;
                    ++nRhoClamp;
                }
                Real Tloc = Tcell + (gcell.T & dxH);
                if (!(Tloc > 0.1*Tcell) || !std::isfinite(Tloc))
                {
                    Tloc = 0.1*Tcell;
                    ++nTClamp;
                }
                const Vec3 Uloc = Ucell + Vec3
                (
                    gcell.u0 & dxH, gcell.u1 & dxH, gcell.u2 & dxH
                );

                const Real lnRatio =
                    std::log(rhoLoc/w.rho)
                  + 1.5*std::log(Tcell/Tloc)
                  + 0.5*(magSqr(xi - Ucell)/RT
                         - magSqr(xi - Uloc)/(Rgas*Tloc));
                const Real ratio =
                    std::exp(std::min(lnRatio, Real(700.0)));

                Real wgt = 1.0;
                if (ratio < 1.0)
                {
                    //- Thinning: a sample from a denser part of the
                    //- proposal survives with probability ratio, at
                    //- unit weight.
                    if (rng.uniform01() >= ratio) continue;
                }
                else
                {
                    wgt = ratio;
                }

                vNew[nKept] = xi;
                posNew[nKept] = pos;
                eiNew[nKept] = 0.5*nRot*Rgas*Tloc;

                if (usePsi)
                {
                    //- Shakhov polynomial at the horizon state.  q is
                    //- itself O(tau), so shifting it again is second
                    //- order; the O(1) factors (peculiar velocity,
                    //- c^2/RT, pT) follow G_T at x - xi*T_h.
                    const Real RTloc = Rgas*Tloc;
                    const Real pTloc = rhoLoc*RTloc;
                    if (pTloc > VSMALL_)
                    {
                        const Vec3 cc = xi - Uloc;
                        const Real cq = cc & qPhys;
                        const Real s = magSqr(cc)/RTloc;
                        wgt *= 1.0 + oneMinusPr*cq*(s - 5.0)
                            /(5.0*pTloc*RTloc);
                    }
                }
                if (!(wgt > 0) || !std::isfinite(wgt))
                {
                    wgt = 0;
                    ++nWeightDrop;
                }
                //- Eq.(66) alpha at the sampled velocity.
                Real alphaNode = 1.0;
                if (!initial && !empty)
                {
                    alphaNode = 1.0 - horizonTimeRate[c]
                        - (horizonTimeGrad[c] & xi);
                    if (!(alphaNode > 0) || !std::isfinite(alphaNode))
                    {
                        alphaNode = 0;
                        ++nAlphaZero;
                    }
                }
                if (wgt > 0 && alphaNode > 0)
                {
                    ++nPositive;
                    ++nAlphaPos;
                }
                massNew[nKept] = w.rho*wgt*alphaNode;
                wSum += massNew[nKept];
                ++nKept;
            }

            vNew.resize(static_cast<std::size_t>(nKept));
            posNew.resize(static_cast<std::size_t>(nKept));
            massNew.resize(static_cast<std::size_t>(nKept));
            eiNew.resize(static_cast<std::size_t>(nKept));
            const PetscInt Ns = nKept;
            nsSum += static_cast<Real>(Ns);

            if (Ns == 0)
            {
                //- Thinning removed the whole batch: the undelivered deficit
                //- stays in the live mass and is re-requested by the next
                //- step's anchor.
                continue;
            }

            if (!(wSum > VSMALL_) && nAlphaPos == 0)
            {
                ++nAlphaStarved;
                continue;
            }

            //- Kish effective sample size of the horizon-weighted batch.
            Real wSq = 0;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                wSq += massNew[i]*massNew[i];
            }
            const Real nEff = (wSum > VSMALL_ && wSq > VSMALL_*VSMALL_)
                ? wSum*wSum/wSq : Real(0);
            minNEff = std::min(minNEff, nEff);
            if (Ns > 1 && nEff < 2.0) ++nSkewBatch;

            //- Every node already carries the horizon state G_T(x - xi*T_h) and
            //- the alpha guard, so the batch is only normalised to dM (Eq.75).
            //- A skewed weight set lowers N_eff; rebuilding the masses from
            //- rho(x) would erase both the weighting and the horizon content.
            if (!(wSum > VSMALL_) || !std::isfinite(wSum))
            {
                ++nWeightDrop;
                continue;
            }
            if (qCorrection && (Ns < 2 || nPositive < 2 || nEff < 2.0)) ++nQDrop;
            PetscCheck
            (
                wSum > VSMALL_ && std::isfinite(wSum), mesh->comm,
                PETSC_ERR_FP,
                "sampleWPD(%s): no usable source weight at cell %d "
                "(sum w=%.6e Ns=%d)", mode,
                static_cast<int>(c), static_cast<double>(wSum),
                static_cast<int>(Ns)
            );
            const Real mScale = dM/wSum;
            for (PetscInt i = 0; i < Ns; ++i) massNew[i] *= mScale;

            const Real eRotTarget = 0.5*nRot*Rgas*Tcell*dM;
            if (nRot > 0)
            {
                Real eRotActual = 0;
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    eRotActual += massNew[i]*eiNew[i];
                }
                if (eRotActual > VSMALL_)
                {
                    const Real sRot = eRotTarget/eRotActual;
                    for (PetscInt i = 0; i < Ns; ++i) eiNew[i] *= sRot;
                }
            }

            //- Rows divided by the mass row: the mean velocity and the
            //- translational energy per unit source mass of Eq.(75).
            const Vec3 Usrc = (1.0/S.m)*S.mU;
            const Real eTrans = S.mE/S.m;
            const Vec3 momTarget = dM*activeVector(Usrc, mesh->dim);
            const Real qTransTarget = 2.0*dM*(eTrans - 0.5*magSqr(Usrc));
            const Real eTarget = dM*eTrans + eRotTarget;
            const bool energyTargetOk = qTransTarget > VSMALL_
                && std::isfinite(static_cast<double>(qTransTarget));
            if (!energyTargetOk) ++nEnergyDegenerate;

            //- Eq.(75): the batch must deliver dM, dM*Usrc and dM*eTarget.
            //- The affine map therefore targets the horizon-weighted source
            //- rows Usrc and the source translational energy, not the
            //- cell-centred state: every node already carries
            //- G_T(x - xi T_h) with its alpha weight, and shifting the batch
            //- back onto Ucell/Tcell would erase that first-order content of
            //- Eq.(67).  Only the sampling error of this batch is removed.
            if (Ns > 1 && energyTargetOk)
            {
                Real mB = 0, m2B = 0;
                Vec3 mvB(0, 0, 0);
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    mB += massNew[i];
                    mvB += massNew[i]*vNew[i];
                    m2B += massNew[i]*magSqr(vNew[i]);
                }
                const Vec3 Ub = (mB > VSMALL_)
                    ? mvB*(1.0/mB) : Vec3(0, 0, 0);
                //- Peculiar translational energy sum m|xi - Ub|^2 of the batch;
                //- qTransTarget is the same quantity at the source rows.
                const Real Cb = m2B - mB*magSqr(Ub);
                if (Cb > VSMALL_ && qTransTarget > VSMALL_)
                {
                    const Real sT = std::sqrt(qTransTarget/Cb);
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        vNew[i] = Usrc + sT*(vNew[i] - Ub);
                    }
                }
                else
                {
                    for (PetscInt i = 0; i < Ns; ++i) vNew[i] += (Usrc - Ub);
                }
            }

            Vec3 batchMom(0, 0, 0), batchQ(0, 0, 0);
            Real batchEnergy = 0, massActual = 0, eRotBatch = 0;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                batchMom += massNew[i]*activeVector(vNew[i], mesh->dim);
                batchEnergy += massNew[i]
                    *(0.5*magSqr(vNew[i]) + eiNew[i]);
                massActual += massNew[i];
                eRotBatch += massNew[i]*eiNew[i];
                const Vec3 cc = vNew[i] - Ucell;
                batchQ += massNew[i]*0.5*magSqr(cc)*cc;
            }
            const Real relRot = (eRotTarget > VSMALL_)
                ? std::fabs(eRotBatch - eRotTarget)/eRotTarget : Real(0);
            maxRelRot = std::max(maxRelRot, relRot);

            const Vec3 QtargetAudit = (dM/w.rho)*qCell;
            const Real QmagAudit = mag(QtargetAudit);
            //- A single parcel deliberately does not impose q.
            const Real relQ = (QmagAudit > VSMALL_ && Ns > 1)
                ? mag(batchQ - QtargetAudit)/QmagAudit : Real(0);
            maxRelQ = std::max(maxRelQ, relQ);
            if (Ns == 1) ++nSingle;

            const Real relMass = std::fabs(massActual - dM)
                /std::max(dM, VSMALL_);
            const Real momScale = dM
                *std::max(mag(activeVector(Ucell, mesh->dim)), sigT);
            //- One parcel cannot carry a non-zero peculiar velocity AND zero
            //- peculiar momentum: it is a single sample, not a mean.
            const Real relMom = (Ns > 1)
                ? mag(batchMom - momTarget)/std::max(momScale, VSMALL_)
                : Real(0);
            const Real relEnergy = (Ns > 1 && energyTargetOk)
                ? std::fabs(batchEnergy - eTarget)
                    /std::max(std::fabs(eTarget), VSMALL_)
                : Real(0);
            maxRelMass = std::max(maxRelMass, relMass);
            maxRelMom = std::max(maxRelMom, relMom);
            maxRelEnergy = std::max(maxRelEnergy, relEnergy);
            targetMass += dM;
            actualMass += massActual;
            targetMom += momTarget;
            actualMom += batchMom;
            targetEnergy += eTarget;
            actualEnergy += batchEnergy;
            targetQ += QtargetAudit;
            actualQ += batchQ;
            targetQAbs += QmagAudit;


            const PetscInt keyStep = initial ? -1 : step;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                if (!(massNew[i] > 0) || !std::isfinite(massNew[i])) continue;
                PetscCall
                (
                    addParticle
                    (
                        c, posNew[i], vNew[i], eiNew[i], massNew[i],
                        parcelKey(gcid, keyStep, i)
                    )
                );
                ++nNew;
            }
        }
    }

    if (debugLevel() >= 1)
    {
    Real sums[8] =
    {
        requestedMass, targetMass, actualMass, targetEnergy, actualEnergy,
        nsSum, ySum, targetQAbs
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, sums, 8, MPIU_REAL, MPIU_SUM, mesh->comm
    ));
    Real moms[12] =
    {
        targetMom.x, targetMom.y, targetMom.z,
        actualMom.x, actualMom.y, actualMom.z,
        targetQ.x, targetQ.y, targetQ.z,
        actualQ.x, actualQ.y, actualQ.z
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, moms, 12, MPIU_REAL, MPIU_SUM, mesh->comm
    ));
    Real maxErr[5] =
    {
        maxRelMass, maxRelMom, maxRelEnergy, maxRelRot, maxRelQ
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, maxErr, 5, MPIU_REAL, MPIU_MAX, mesh->comm
    ));
    PetscInt counts[9] =
    {
        nRequestCells, nSourceCells, nNew, nRhoClamp, nTClamp, nSingle,
        nWeightDrop, nSkewBatch, nEnergyDegenerate
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 9, MPIU_INT, MPI_SUM, mesh->comm
    ));
    Real minNEffGlobal = minNEff;
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &minNEffGlobal, 1, MPIU_REAL, MPI_MIN, mesh->comm
    ));
    if (!(minNEffGlobal < std::numeric_limits<Real>::max()))
    {
        minNEffGlobal = 0;
    }
    //- The per-step skew warning is too noisy at level 1 (it can fire every
    //- step); the counts[7] (skewBatches) diagnostic remains visible at the
    //- debug level in the wpd-sample-order2 report above.
    if (counts[7] > 0 && debugLevel() >= 2)
    {
        LOG
        (
            2, "[wpd-sample] %s step=%d skew: %d batches with N_eff<2 "
            "(global min N_eff=%.2f, local)", mode, static_cast<int>(step),
            static_cast<int>(counts[7]), static_cast<double>(minNEffGlobal)
        );
    }

    //- P1-2 (M2): report the alpha guard only when it actually fired, so a
    //- clean run does not print one line per call.
    if (nAlphaZero > 0 || nAlphaStarved > 0)
    {
    LOG
    (
        1, "[wpd-sample] %s step=%d alpha: zeroNodes=%d starvedBatches=%d "
        "(local)", mode, static_cast<int>(step),
        static_cast<int>(nAlphaZero), static_cast<int>(nAlphaStarved)
    );
    }
    if (nQDrop > 0 && step % 1000 == 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d q!=0: %d batches returned their q "
            "share to the wave (Ns<2, <2 positive weights or N_eff<2, "
            "local)",
            mode, static_cast<int>(step), static_cast<int>(nQDrop)
        );
    }
    if (nMassCap > 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d massCap: %d batches capped at rho*V "
            "(%.3e kg left in the wave, local)", mode,
            static_cast<int>(step), static_cast<int>(nMassCap),
            static_cast<double>(massCapped)
        );
    }

    const Vec3 pTarget(moms[0], moms[1], moms[2]);
    const Vec3 pActual(moms[3], moms[4], moms[5]);
    const Real momScaleGlobal = mag(pTarget)
        + sums[0]*std::sqrt(std::max(gas.R*props->Tref, VSMALL_));
    const Real relGlobalMom = mag(pActual - pTarget)
        /std::max(momScaleGlobal, VSMALL_);
    const Vec3 qTarget(moms[6], moms[7], moms[8]);
    const Vec3 qActual(moms[9], moms[10], moms[11]);
    const Real relGlobalQ = (sums[7] > VSMALL_)
        ? mag(qActual - qTarget)/sums[7] : Real(0);
    const Real meanDenom = static_cast<Real>(std::max(counts[0], PetscInt(1)));
    LOG
    (
        2, "[wpd-sample] %s step=%d requestCells=%d sourceCells=%d "
        "sourceParticles=%d mean(Ns/y)=%.3f/%.3f requestedM=%.6e "
        "batchM(target/actual)=%.6e/%.6e",
        mode, static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<double>(sums[5]/meanDenom),
        static_cast<double>(sums[6]/meanDenom), static_cast<double>(sums[0]),
        static_cast<double>(sums[1]), static_cast<double>(sums[2])
    );
    LOG
    (
        2, "[wpd-sample-moments] %s step=%d E(target/actual)=%.12e/%.12e "
        "globalRelMom=%.3e globalRelQ=%.3e maxCellRel(mass,mom,energy,rot,q)"
        "=%.3e/%.3e/%.3e/%.3e/%.3e",
        mode, static_cast<int>(step), static_cast<double>(sums[3]),
        static_cast<double>(sums[4]), static_cast<double>(relGlobalMom),
        static_cast<double>(relGlobalQ),
        static_cast<double>(maxErr[0]), static_cast<double>(maxErr[1]),
        static_cast<double>(maxErr[2]), static_cast<double>(maxErr[3]),
        static_cast<double>(maxErr[4])
    );
    LOG
    (
        2, "[wpd-sample-order2] %s step=%d order=2 clamps(rho,T)=%d/%d "
        "singleParcelCells=%d weightDrop=%d skewBatches=%d "
        "energyDegenerate=%d",
        mode, static_cast<int>(step), static_cast<int>(counts[3]),
        static_cast<int>(counts[4]), static_cast<int>(counts[5]),
        static_cast<int>(counts[6]), static_cast<int>(counts[7]),
        static_cast<int>(counts[8])
    );
    }

    if (debugLevel() >= 2)
    {
        PetscInt nBad = 0, first = -1;
        Real badX = 0, badY = 0, badV = 0;
        PetscInt badCell = -1;
        Real zMax = 0;
        for (PetscInt ip = 0; ip < static_cast<PetscInt>(alive.size()); ++ip)
        {
            if (!alive[ip]) continue;
            const PetscInt c = cell[ip];
            zMax = std::max(zMax, std::fabs(z[ip]));
            const Real tol = 1.0e-8
                *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
            if (!mesh->insideCell
                (
                    c, Vec3(x[ip], y[ip], z[ip]), tol
                ))
            {
                ++nBad;
                if (first < 0)
                {
                    first = ip;
                    badCell = c;
                    badX = x[ip];
                    badY = y[ip];
                    for (PetscInt k = 0; k < mesh->faceCount(c); ++k)
                    {
                        const PetscInt fk = mesh->faceAt(c, k);
                        badV = std::max
                        (
                            badV,
                            (Vec3(x[ip], y[ip], z[ip])
                             - mesh->faceCenter[fk])
                            & mesh->outwardNormal(c, fk)
                        );
                    }
                }
            }
        }
        LOG
        (
            2, "[wpd-sample] placement audit: %d of %d outside "
            "(first index %d cell %d at (%.9f, %.9f) violation %.2e) "
            "max|z|=%.3e (dim=%d)",
            static_cast<int>(nBad), static_cast<int>(nAlive),
            static_cast<int>(first), static_cast<int>(badCell),
            static_cast<double>(badX), static_cast<double>(badY),
            static_cast<double>(badV),
            static_cast<double>(zMax), static_cast<int>(mesh->dim)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::injectInflow
(
    const Real dt,
    const PetscInt step,
    const std::vector<Cons>& tot,
    const std::vector<Real>& betaCell,     // particle share exp(-eta_cell)
    const std::vector<Real>& mParcelCell
)
{
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(gas.nDOF - 3, 0)); // rot. DOF
    PetscInt injected = 0;

    //- Largest cell volume, the scale of the per-face parcel guard below.
    Real vRef = 0;
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        vRef = std::max(vRef, mesh->cellVolume[c]);
    }

    PetscCheck(bcs, mesh->comm, PETSC_ERR_ARG_NULL,
               "injectInflow needs the BcSet");
    for (std::size_t patchIdx = 0; patchIdx < mesh->patches.size(); ++patchIdx)
    {
        const MeshPatch& mpatch = mesh->patches[patchIdx];
        const BoundaryCondition& bc = (*bcs)[patchIdx];
        //- Single dispatch: the injection law is a property of the BC, so a
        //- new kind cannot be silently forgotten here.
        if (bc.law() == InfluxLaw::none) continue;

        if (mpatch.rho <= 0 || mpatch.T <= 0) continue;

        const Real sig = std::sqrt(std::max(gas.R*mpatch.T, VSMALL_));

        //- [BC-AUDIT] per-patch inflow: expected rho*|Un|*A*dt vs injected
        PetscInt nFacesPatch = 0, nGatePatch = 0, nInjPatch = 0, nCapPatch = 0;
        Real expMassPatch = 0, injMassPatch = 0;
        const Real pExtPatch = mpatch.rho*gas.R*mpatch.T;
        //- [THEORY] gate subsonic inlets only; M_n>=1 imposes the state unconditionally
        const Real cExtPatch = std::sqrt
        (
            mpatch.T*gas.R
            *(1.0 + 2.0/static_cast<Real>(gas.nDOF))
        );
        bool gateInletPatch = true;
        if (mpatch.kind == PatchKind::inlet)
        {
            Real MnMax = 0;
            for (const PetscInt f : mpatch.faces)
            {
                const Real Mn = -(mpatch.U & mesh->faceNormal[f])
                    /std::max(cExtPatch, VSMALL_);
                MnMax = std::max(MnMax, Mn);
            }
            //- Gate only faces whose inflow is genuinely subsonic.
            gateInletPatch = (MnMax < 1.0);
        }

        for (const PetscInt f : mpatch.faces)
        {
            const PetscInt c = mesh->faceOwner[f];
            const Vec3 n = mesh->faceNormal[f];
            const Vec3 Cf = mesh->faceCenter[f];
            const Real A = mesh->faceArea[f];
            ++nFacesPatch;

            const PetscInt nCap = static_cast<PetscInt>
            (
                std::max(Real(1000), Real(100)*mpatch.rho*vRef
                    /std::max(mParcelCell[static_cast<std::size_t>(c)],
                              VSMALL_))
            );

            const bool gateThisPatch =
                gateInletPatch && (mpatch.kind != PatchKind::reservoir);
            //- The gate reads the CELL pressure of the face owner (tot[c]).
            if (gateThisPatch)
            {
                const Cons& wc = tot[c];
                if (wc.rho > 0)
                {
                    const Real gam = 1.0
                        + 2.0/static_cast<Real>(gas.nDOF);
                    const Real pInt = (gam - 1.0)
                        *(wc.rhoE - 0.5*magSqr(wc.rhoU)/wc.rho);
                    if (pInt >= pExtPatch)
                    {
                        ++nGatePatch;
                        continue;
                    }
                }
            }

            //- Physical inflow mass of this face (all channels): the wave part
            //- is (1-freeShare) of it, the parcel part freeShare.
            {
                const Real UnP = mpatch.U & n;
                expMassPatch += bc.influxMass(mpatch.rho, UnP, sig, Real(1))*A*dt;
            }

            const Real parcelShare = betaCell[c];

            const BoundaryCondition::Inflow st = bc.inflow(n);
            const Real sigIn = std::sqrt(std::max(gas.R*st.T, VSMALL_));
            const Real massIn = parcelShare
                *bc.influxMass(st.rho, st.Un, sigIn, Real(1))*A*dt;
            if (!(massIn > VSMALL_)) continue;

            Real mpp = mParcelCell[static_cast<std::size_t>(c)];
            if (!(mpp > VSMALL_))
            {
                mpp = mpatch.rho*mesh->cellVolume[c]
                    /static_cast<Real>(props->refParcelsPerCell);
            }
            if (!(mpp > VSMALL_)) continue;

            Rng rng
            (
                cellStreamSeed
                (
                    stepStreamSeed(props->seed, step, 4),
                    faceIdentity(Cf) + 3571
                )
            );

            const Real nExpect = massIn/mpp + rng.uniform01();
            PetscInt nInject = static_cast<PetscInt>(std::floor(nExpect));
            if (nInject <= 0) continue;
            Real mParcel = mpp;
            if (nInject > nCap)
            {
                //- Merge the excess parcels instead of discarding their mass,
                //- so the particle channel keeps the exact face mass flux.
                nInject = nCap;
                mParcel = massIn/static_cast<Real>(nInject);
                ++nCapPatch;
            }

            //- Face-local tangent frame shared by 2-D and 3-D injection, so
            //- a 3-D inlet keeps the second tangential velocity component.
            Vec3 e[3];
            faceFrame(n, mesh->dim, Vec3(0, 0, 1), e);

            for (PetscInt k = 0; k < nInject; ++k)
            {
                Vec3 pos(0, 0, 0);
                PetscCall(mesh->sampleCellPoint(c, rng, pos));

                //- Tangential part of the patch velocity, then thermal spread.
                Vec3 vt = (mpatch.U & e[1])*e[1];
                if (mesh->dim >= 3) vt += (mpatch.U & e[2])*e[2];

                //- [BC] Channel (3): normal-velocity sample, same law that
                //- metered the flux above.
                const Real un = bc.sampleNormal(st.Un, sigIn, rng);

                const Vec3 e3 = (mesh->dim >= 3) ? e[2] : Vec3(0, 0, 1);
                vt += sigIn*rng.gaussNormal()*e[1];
                vt += sigIn*rng.gaussNormal()*e3;
                const Real eiIn = 0.5*nRot*gas.R*st.T;

                const Vec3 v = un*n + vt;

                const Real d0 = (pos - Cf) & n;
                const Real dTarget = std::max(-un, Real(0))*dt*rng.uniform01();
                pos += n*(-dTarget - d0);

                const Real tol = 1.0e-8
                    *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
                if (!mesh->insideCell(c, pos, tol))
                {
                    //- Tapered cell: fall back to the centroid (inside for
                    //- every convex cell) instead of a fixed axial offset.
                    pos = mesh->cellCenter[c];
                }

                PetscCall
                (
                    addParticle
                    (
                        c, pos, v, eiIn, mParcel,
                        parcelKey(-faceIdentity(Cf) - 1, step, k)
                    )
                );

                const Real e = 0.5*magSqr(v) + eiIn;
                crossedMass[f]   -= mParcel;
                crossedMomentum[f]    -= mParcel*activeVector(v, mesh->dim);
                crossedEnergy[f] -= mParcel*e;

                bc.accountInjection(mParcel);
                injMassPatch += mParcel;
                ++nInjPatch;
                ++injected;
            }
        }

    }

    if (injected > 0)
    {
        LOG
        (
            2, "[particles] inlet/reservoir injection: %d parcels",
            static_cast<int>(injected)
        );
    }

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::reweight
(
    const std::vector<Real>& countTarget,
    const PetscInt step
)
{
    const PetscInt nc = mesh->nCells;
    PetscCheck
    (
        countTarget.size() >= static_cast<std::size_t>(nc), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "reweight: countTarget has %d entries for %d cells",
        static_cast<int>(countTarget.size()), static_cast<int>(nc)
    );

    //- One linked list per cell: O(N) to build and no per-cell allocation.
    //- The head/next buffers persist across steps; resize(n0) keeps next
    //- index-aligned with the particle arrays for the split push_back below.
    std::vector<PetscInt>& head = reweightHead;
    std::vector<PetscInt>& next = reweightNext;
    head.assign(nc, -1);
    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    next.resize(static_cast<std::size_t>(n0));

    //- The same sweep fills the cached moments consumed by
    //- Solver::updateParticleMoments(); the accumulation order (ip
    //- ascending) matches the former standalone moments() sweep.
    momentsCache.assign(nc, Cons());
    cellMass.assign(static_cast<std::size_t>(nc), Real(0));

    for (PetscInt ip = 0; ip < n0; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < nc, mesh->comm, PETSC_ERR_PLIB,
            "reweight: particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );

        const Real rhoContribution = mass[ip]/mesh->cellVolume[c];
        const Vec3 v(vx[ip], vy[ip], vz[ip]);
        momentsCache[c].rho  += rhoContribution;
        momentsCache[c].rhoU += rhoContribution*activeVector(v, mesh->dim);
        momentsCache[c].rhoE += rhoContribution*(0.5*magSqr(v) + ei[ip]);
        cellMass[c] += mass[ip];

        next[static_cast<std::size_t>(ip)] = head[c];
        head[c] = ip;
    }

    PetscInt nSplit = 0, nMerge = 0, nCells = 0;
    Real checkedMass = 0;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Real T = countTarget[static_cast<std::size_t>(c)];
        if (!(T > 0) || !std::isfinite(T)) continue;

        PetscInt n = 0;
        Real M = 0;
        for (PetscInt ip = head[c]; ip >= 0; ip = next[ip])
        {
            if (!alive[ip]) continue;
            ++n;
            M += mass[ip];
        }
        if (n == 0 || !(M > 0)) continue;

        const PetscInt nWant = static_cast<PetscInt>(std::floor(T + 0.5));
        if (nWant <= 0) continue;

        if (n < 0.5*T)
        {
            for (PetscInt pass = 0; pass < 4; ++pass)
            {
                PetscInt nc2 = 0;
                Real M2 = 0;
                for (PetscInt ip = head[c]; ip >= 0; ip = next[ip])
                {
                    if (!alive[ip]) continue;
                    ++nc2;
                    M2 += mass[ip];
                }
                if (nc2 >= nWant) break;

                const PetscInt need = nWant - nc2;
                PetscInt done = 0;
                for (PetscInt ip = head[c]; ip >= 0 && done < need;
                     ip = next[ip])
                {
                    const PetscInt k = std::min<PetscInt>
                    (
                        need - done,
                        std::max<PetscInt>(1, static_cast<PetscInt>
                            (std::floor(need*mass[ip]/M2 + 0.5)))
                    );
                    const Real mNew = mass[ip]/static_cast<Real>(k + 1);
                    const Vec3  velP(vx[ip], vy[ip], vz[ip]);
                    const Real  eiP = ei[ip];
                    const PetscInt keyP = RNGKey[ip];
                    mass[ip] = mNew;
                    for (PetscInt q = 0; q < k; ++q)
                    {
                        const PetscInt keyC = keyP + 8191*(q + 1);
                        Rng rng(cellStreamSeed
                        (
                            stepStreamSeed(props->seed, step, 6), keyC
                        ));
                        Vec3 posC(0, 0, 0);
                        PetscCall(mesh->sampleCellPoint(c, rng, posC));
                        PetscCall(addParticle
                        (
                            c, posC, velP, eiP, mNew, keyC
                        ));
                        const PetscInt nid =
                            static_cast<PetscInt>(x.size()) - 1;
                        next.push_back(head[c]);
                        head[c] = nid;
                    }
                    done += k;
                    nSplit += k;
                }
                if (done == 0) break;
            }
        }
        else if (n > 2.0*T)
        {
            //- Merge: combine momentum and total energy exactly, moving the
            //- relative kinetic energy into internal energy.
            const PetscInt need = n - nWant;
            PetscInt done = 0;
            PetscInt ip = head[c];
            while (ip >= 0 && done < need)
            {
                PetscInt iq = next[ip];
                while (iq >= 0 && !alive[iq]) iq = next[iq];
                if (iq < 0) break;

                const Real m0 = mass[ip], m1 = mass[iq];
                const Real mt = m0 + m1;
                const Real w0 = m0/mt, w1 = m1/mt;
                const Vec3 u0(vx[ip], vy[ip], vz[ip]);
                const Vec3 u1(vx[iq], vy[iq], vz[iq]);
                const Vec3 ut = w0*u0 + w1*u1;
                const Real e0 = ei[ip], e1 = ei[iq];
                const Real du2 = magSqr(u0 - u1);

                x[ip]  = w0*x[ip]  + w1*x[iq];
                y[ip]  = w0*y[ip]  + w1*y[iq];
                z[ip]  = w0*z[ip]  + w1*z[iq];
                vx[ip] = ut.x;
                vy[ip] = ut.y;
                vz[ip] = ut.z;
                ei[ip] = (m0*e0 + m1*e1
                          + 0.5*(m0*m1/mt)*du2)/mt;
                mass[ip] = mt;

                PetscCheck
                (
                    mt > 0 && std::isfinite(mt) && std::isfinite(ei[ip])
                    && ei[ip] >= 0, mesh->comm, PETSC_ERR_FP,
                    "reweight: invalid merged parcel in cell %d "
                    "(m=%.6e e=%.6e)", static_cast<int>(c),
                    static_cast<double>(mt), static_cast<double>(ei[ip])
                );

                alive[iq] = 0;
                --nAlive;
                ++done;
                ++nMerge;
                ip = next[iq];
            }
        }

        ++nCells;
        checkedMass += M;
    }

    //- The cached moments are the post-source state of this step (splits
    //- and merges conserve the per-cell totals up to round-off).
    momentsValid = true;

    PetscInt counts[3] = {nSplit, nMerge, nCells};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 3, MPIU_INT, MPI_SUM, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, &checkedMass, 1, MPIU_REAL, MPI_SUM, mesh->comm
    ));
    LOG
    (
        2, "[particles] reweight: split=%d merged=%d cells=%d alive=%d "
        "bookMass=%.6e",
        static_cast<int>(counts[0]), static_cast<int>(counts[1]),
        static_cast<int>(counts[2]), static_cast<int>(nAlive),
        static_cast<double>(checkedMass)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode ParticleCloud::reconcileParticleMass
(
    const std::vector<Real>& massCap
)
{
    PetscFunctionBeginUser;
    const PetscInt n = mesh->nCells;
    PetscCheck
    (
        massCap.size() >= static_cast<std::size_t>(n)
        && cellMass.size() >= static_cast<std::size_t>(n), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "reconcileParticleMass: massCap has %d entries for %d cells",
        static_cast<int>(massCap.size()), static_cast<int>(n)
    );

    //- The surplus scaling is not applied here: masses are only touched in
    //- the existing per-parcel loop of evolve(), which keeps this routine
    //- O(nCells).  nScale marks the parcels that existed before the inflow
    //- injection, so a freshly injected parcel is never shrunk here.
    massScale.assign(static_cast<std::size_t>(n), Real(1));

    for (PetscInt c = 0; c < n; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Real cap = massCap[c];
        if (!(cap > 0)) continue;

        //- P may never carry more than the cell's total mass.  Only the
        //- masses are scaled; the velocities and the specific internal
        //- energy are untouched, so the projection cannot create energy,
        //- and the excess stays in W = U - P.
        const Real M = cellMass[c];
        if (M > cap) massScale[c] = cap/M;
    }

    //- Only the parcels present at this point are rescaled in evolve(); the
    //- inflow injection that follows appends new parcels beyond this index.
    nScale = static_cast<PetscInt>(alive.size());

    PetscFunctionReturn(PETSC_SUCCESS);
}

}
