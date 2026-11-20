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
    const std::vector<Real>& eta,
    const std::vector<Real>& nu,
    const std::vector<Real>& alpha,
    const std::vector<Real>& horizonTimeRate,
    const std::vector<Vec3>& horizonTimeGrad,
    const std::vector<Cons>& tot,
    const std::vector<RelaxTarget>& target,
    const std::vector<CellGrad>&    grad,
    const std::vector<Real>& mParcel,
    const std::vector<Cons>& wave,
    const bool initial
)
{
    const Real Rgas = gas.R;
    const Real nDOF = static_cast<Real>(gas.nDOF);
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(gas.nDOF - 3, 0));
    const PetscInt nc = mesh->nCells;
    const char* mode = initial ? "seed" : "source";

    PetscCheck
    (
        dt > 0 && std::isfinite(dt), mesh->comm, PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): invalid dt=%.6e", mode, static_cast<double>(dt)
    );
    PetscCheck
    (
        eta.size() >= static_cast<std::size_t>(nc)
        && nu.size() >= static_cast<std::size_t>(nc)
        && alpha.size() >= static_cast<std::size_t>(nc)
        && horizonTimeRate.size() >= static_cast<std::size_t>(nc)
        && horizonTimeGrad.size() >= static_cast<std::size_t>(nc)
        && tot.size() >= static_cast<std::size_t>(nc)
        && target.size() >= static_cast<std::size_t>(nc)
        && grad.size() >= static_cast<std::size_t>(nc)
        && mParcel.size() >= static_cast<std::size_t>(nc)
        && wave.size() >= static_cast<std::size_t>(nc), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "sampleWPD(%s): inconsistent input sizes eta=%d nu=%d alpha=%d "
        "tot=%d target=%d grad=%d mParcel=%d wave=%d cells=%d", mode,
        static_cast<int>(eta.size()), static_cast<int>(nu.size()),
        static_cast<int>(alpha.size()),
        static_cast<int>(tot.size()), static_cast<int>(target.size()),
        static_cast<int>(grad.size()), static_cast<int>(mParcel.size()),
        static_cast<int>(wave.size()),
        static_cast<int>(nc)
    );

    PetscInt nNew = 0, nRequestCells = 0, nSourceCells = 0, nAudit = 0;
    PetscInt nRhoClamp = 0, nTClamp = 0, nSingle = 0, nEnergyDegenerate = 0;
    PetscInt nWeightDrop = 0, nWeightFallback = 0;
    PetscInt nAlphaZero = 0, nAlphaStarved = 0;
    PetscInt nQDrop = 0;   // P1-5: batches whose Shakhov q share stayed in the wave
    PetscInt nCarryCap = 0;              // batches clipped to the cell's own content
    Real carryReturned = 0;              // that clipped mass, left in the wave
    Real requestedMass = 0, targetMass = 0, actualMass = 0;
    Real targetEnergy = 0, actualEnergy = 0, nsSum = 0, ySum = 0;
    Real carryOut = 0;                            // source mass deferred to next step
    Vec3 targetMom(0, 0, 0), actualMom(0, 0, 0);
    Vec3 targetQ(0, 0, 0), actualQ(0, 0, 0);
    Real targetQAbs = 0;
    Real maxRelMass = 0, maxRelMom = 0, maxRelEnergy = 0, maxRelRot = 0;
    Real maxRelQ = 0;

    //- TEMP AUDIT (WPD_SOURCE_AUDIT=<print every>): time-averaged source
    //- moment reconciliation over the window ending at the print step.
    //- Only accumulates printed diagnostics; sampling, weights and the
    //- conservative update are untouched.
    const char* srcAuditEnv = std::getenv("WPD_SOURCE_AUDIT");
    const PetscInt srcAuditEvery = srcAuditEnv
        ? std::max<PetscInt>(1, static_cast<PetscInt>
            (std::atoi(srcAuditEnv)))
        : PetscInt(0);
    const bool srcAudit = srcAuditEvery > 0 && step > 0;
    const bool srcPrint = srcAudit && (step % srcAuditEvery == 0);
    static Real auditDm = 0, auditQpart = 0, auditQmod = 0;
    static Real auditQshare = 0, auditQfull = 0;
    static Real auditQpN = 0, auditQpTarN = 0, auditQtqN = 0, auditQnsN = 0;
    static Real auditEtaW = 0, auditA1W = 0, auditHrateW = 0, auditHgW = 0;
    static PetscInt auditCells = 0;

    std::vector<Vec3> vNew, posNew;
    std::vector<Real> massNew, eiNew;

    //- Gradients of an EMPTY cell: no reconstruction is meaningful there.
    const CellGrad zeroGrad;

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh->owned(c)) continue;
        const Cons& w = tot[c];
        if (!(w.rho > 0))
        {
            //- A cell that emptied has no source mass left to deliver; drop
            //- the stale carry instead of resurrecting it later.
            sourceCarry[c] = 0;
            continue;
        }

        const Real Vcell = mesh->cellVolume[c];
        const Real etaC = eta[c];
        const Real nuC = nu[c];
        PetscCheck
        (
            etaC >= 0 && std::isfinite(etaC), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid eta[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(etaC)
        );
        PetscCheck
        (
            nuC >= 0 && std::isfinite(nuC), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid nu[%d]=%.6e", mode,
            static_cast<int>(c), static_cast<double>(nuC)
        );

        const Real share = std::exp(-etaC);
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
        const RelaxTarget& tg = target[c];
        const bool haveT = !empty && tg.valid();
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

        const Real Pabs = (initial || empty) ? Real(1) : -std::expm1(-dt*nuC);
        const Real dMstep = empty
            ? std::max(wave[c].rho, Real(0))*Vcell
            : Pabs*share*w.rho*Vcell*S.m;
        PetscCheck
        (
            dMstep >= 0 && std::isfinite(dMstep), mesh->comm, PETSC_ERR_FP,
            "sampleWPD(%s): invalid source mass dM=%.6e at cell %d "
            "(Pabs=%.6e exp(-eta)=%.6e rho=%.6e V=%.6e)", mode,
            static_cast<double>(dMstep), static_cast<int>(c),
            static_cast<double>(Pabs), static_cast<double>(share),
            static_cast<double>(w.rho), static_cast<double>(Vcell)
        );

        const Real dMtotal = empty ? dMstep : dMstep + sourceCarry[c];
        if (!(dMtotal > samplingMassFloor))
        {
            if (empty) { sourceCarry[c] = 0; continue; }
            sourceCarry[c] = dMtotal;
            carryOut += dMtotal;
            continue;
        }
        ++nRequestCells;
        requestedMass += dMstep;
        Real dM = dMtotal;
        sourceCarry[c] = 0;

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

        const Real dMcap = std::max(w.rho*Vcell, Real(0));
        if (dM > dMcap)
        {
            carryReturned += dM - dMcap;
            ++nCarryCap;
            dM = dMcap;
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
        const PetscInt Ns = static_cast<PetscInt>(nDraw);
        nsSum += static_cast<Real>(Ns);
        ySum += yExpect;
        if (Ns == 0)
        {
            //- Rounding produced no parcel: keep the whole batch for the next
            //- step instead of dropping it.
            sourceCarry[c] = dM;
            carryOut += dM;
            continue;
        }
        ++nSourceCells;

        //- Second-order source batch (Eq.67/75).
        {
            vNew.assign(static_cast<std::size_t>(Ns), Vec3(0, 0, 0));
            posNew.assign(static_cast<std::size_t>(Ns), Vec3(0, 0, 0));
            massNew.assign(static_cast<std::size_t>(Ns), Real(0));
            eiNew.assign(static_cast<std::size_t>(Ns), Real(0));

            const Real oneMinusPr = haveT ? (1.0 - tg.gas.Pr) : Real(0);
            const Vec3 qPhys = haveT ? tg.q : Vec3(0, 0, 0);
            const Real pT = haveT ? tg.p() : Real(0);
            const Real RT = Rgas*Tcell;
            //- A single parcel already uses an analytic velocity (below), so
            //- the Shakhov weight is only meaningful for a batch.
            const bool usePsi = (Ns > 1) && (oneMinusPr != 0)
                && (pT > VSMALL_) && (magSqr(qPhys) > 0);
            //- Eq.(8): the upwind state is reconstructed at the horizon
            //- x_c - xi*T_h, T_h = eta/nu.
            const Real Th = (nuC > VSMALL_) ? etaC/nuC : Real(0);
            const Real hCell = std::pow
            (
                Vcell, 1.0/static_cast<Real>(mesh->dim)
            );

            Real wSum = 0;
            PetscInt nPositive = 0;
            PetscInt nAlphaPos = 0;
            for (PetscInt i = 0; i < Ns; ++i)
            {
                PetscCall(mesh->sampleCellPoint(c, rng, posNew[i]));

                //- A trial velocity fixes the backward molecular path; the
                //- reconstructed state is then taken at the horizon, not at
                //- the particle position.
                const Vec3 xi0 = Ucell + Vec3
                (
                    std::sqrt(RT)*rng.gaussNormal(),
                    std::sqrt(RT)*rng.gaussNormal(),
                    std::sqrt(RT)*rng.gaussNormal()
                );
                Vec3 dxH = -Th*xi0;
                const Real lenH = mag(dxH);
                if (lenH > 0.5*hCell)
                {
                    dxH *= 0.5*hCell/lenH;
                }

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
                const Real sigLoc = std::sqrt(Rgas*Tloc);

                vNew[i] = Uloc + Vec3
                (
                    sigLoc*rng.gaussNormal(),
                    sigLoc*rng.gaussNormal(),
                    sigLoc*rng.gaussNormal()
                );
                eiNew[i] = 0.5*nRot*Rgas*Tloc;

                Real wgt = 1.0;
                if (usePsi)
                {
                    const Vec3 cc = vNew[i] - Ucell;
                    const Real cq = cc & qPhys;
                    const Real s = magSqr(cc)/RT;
                    wgt = 1.0 + oneMinusPr*cq*(s - 5.0)/(5.0*pT*RT);
                }
                if (!(wgt > 0) || !std::isfinite(wgt))
                {
                    wgt = 0;
                    ++nWeightDrop;
                }
                Real alphaNode = 1.0;
                if (!initial && !empty)
                {
                    alphaNode = 1.0 - horizonTimeRate[c] - (horizonTimeGrad[c] & vNew[i]);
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
                massNew[i] = rhoLoc*wgt*alphaNode;
                wSum += massNew[i];
            }

            if (!(wSum > VSMALL_) && nAlphaPos == 0)
            {
                sourceCarry[c] = dM;
                carryOut += dM;
                ++nAlphaStarved;
                continue;
            }

            bool skewBatch = false;
            if (Ns > 1)
            {
                Real mMin = std::numeric_limits<Real>::max();
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    if (massNew[i] > 0) mMin = std::min(mMin, massNew[i]);
                }
                skewBatch = std::isfinite(mMin)
                    && (mMin*(8.0*static_cast<Real>(Ns)) < wSum);
            }

            if ((Ns > 1 && nPositive < 2) || skewBatch || !(wSum > VSMALL_)
                || !std::isfinite(wSum))
            {
                wSum = 0;
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    massNew[i] = std::max(w.rho + (gcell.rho
                        & (posNew[i] - mesh->cellCenter[c])),
                        Real(0.1)*w.rho);
                    wSum += massNew[i];
                }
                ++nWeightFallback;
            }
            if (qCorrection && (Ns < 2 || nPositive < 2 || skewBatch)) ++nQDrop;
            PetscCheck
            (
                wSum > VSMALL_ && std::isfinite(wSum), mesh->comm,
                PETSC_ERR_FP,
                "sampleWPD(%s): degenerate density reconstruction at cell %d "
                "(sum rho=%.6e Ns=%d)", mode,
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

            if (Ns == 1)
            {
                vNew[0] = Usrc + Vec3
                (
                    sigT*rng.gaussNormal(),
                    sigT*rng.gaussNormal(),
                    sigT*rng.gaussNormal()
                );
            }
            else
            {
                auto exactMomentum = [&]() -> PetscErrorCode
                {
                    Vec3 m(0, 0, 0);
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        m += massNew[i]*vNew[i];
                    }
                    const Vec3 shift = Usrc - m/dM;
                    for (PetscInt i = 0; i < Ns; ++i) vNew[i] += shift;
                    return PETSC_SUCCESS;
                };
                auto exactEnergy = [&]() -> PetscErrorCode
                {
                    Real qs = 0;
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        qs += massNew[i]*magSqr(vNew[i] - Usrc);
                    }
                    PetscCheck
                    (
                        qs > VSMALL_ && std::isfinite(qs),
                        mesh->comm, PETSC_ERR_FP,
                        "sampleWPD(%s): degenerate reconstructed sample at "
                        "cell %d (Q=%.6e Ns=%d T=%.6e)", mode,
                        static_cast<int>(c), static_cast<double>(qs),
                        static_cast<int>(Ns), static_cast<double>(Tcell)
                    );
                    const Real sc = std::sqrt(qTransTarget/qs);
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        vNew[i] = Usrc + sc*(vNew[i] - Usrc);
                    }
                    return PETSC_SUCCESS;
                };

                PetscCall(exactMomentum());
                if (energyTargetOk) PetscCall(exactEnergy());
            }

            //- Eq.(57)+(65): F_W carries A1 of the Navier-Stokes heat flux and
            //- the particle flux the remainder (1+eta)e^{-eta}.  Enforce that
            //- batch moment by a linear perturbation along
            //- (|c|^2/(2RT) - 3/2), which leaves mass, momentum and (to
            //- first order) energy unchanged.
            if (Ns > 1 && energyTargetOk && nuC > VSMALL_ && etaC < 50)
            {
                const Real muNS = (w.rho*Rgas*Tcell)/nuC;
                const Real kappa = tg.gas.cp()*muNS
                    /std::max(tg.gas.Pr, Real(0.1));
                const Vec3 qNS = -kappa*gcell.T;
                const Vec3 qTgt = (1.0 + etaC)*std::exp(-etaC)*qNS;
                Vec3 qCur(0, 0, 0);
                for (PetscInt i = 0; i < Ns; ++i)
                {
                    const Vec3 cc = vNew[i] - Usrc;
                    qCur += massNew[i]*0.5*magSqr(cc)*cc;
                }
                const Vec3 dq = qTgt - qCur/dM;
                const Real RTc = Rgas*Tcell;
                const Vec3 aq = dq/(5.0*RTc*RTc);
                if (mag(aq) > 0 && std::isfinite(mag(aq)))
                {
                    for (PetscInt i = 0; i < Ns; ++i)
                    {
                        const Vec3 cc = vNew[i] - Usrc;
                        vNew[i] += aq*(0.5*magSqr(cc)/RTc - 1.5);
                    }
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

            //- TEMP AUDIT: heat-flux magnitude per unit SOURCE mass of this
            //- batch against the e^{-eta} and (1+eta)e^{-eta} shares of
            //- q_NS/rho.  Magnitudes avoid cancellation between cells whose
            //- q direction differs.
            if (srcAudit)
            {
                const Vec3 qNS = haveT ? tg.q : Vec3(0, 0, 0);
                const Real qMag = mag(qNS);
                if (qMag > VSMALL_ && dM > VSMALL_)
                {
                    const Vec3 qHat = qNS/qMag;
                    const Real qPart = (batchQ & qHat)/dM;
                    const Real qPartMod = mag(batchQ)/dM;
                    const Real qShare = qMag/w.rho;          // e^{-eta} q/rho
                    const Real qFull = (1.0 + etaC)*qShare;  // (1+eta)e^{-eta}
                    auditDm     += dM;
                    auditQpart  += dM*qPart;
                    auditQmod   += dM*qPartMod;
                    auditQshare += dM*qShare;
                    auditQfull  += dM*qFull;
                    auditEtaW   += dM*etaC;
                    auditA1W    += dM*(1.0 - (1.0 + etaC)*std::exp(-etaC));
                    auditHrateW += dM*horizonTimeRate[c];
                    auditHgW    += dM*mag(horizonTimeGrad[c])*sigT;
                    //- qP implied by the relaxation target, tg.q = A1 qNS + qP.
                    const Real PrC = std::max(gas.Pr, SMALL_);
                    const Real muC = w.rho*RTsrc/std::max(nuC, VSMALL_);
                    const Vec3 qNS = -(gas.cp()*muC/PrC)*grad[c].T;
                    const Real A1c = 1.0 - (1.0 + etaC)*std::exp(-etaC);
                    const Vec3 qPest = tg.q - A1c*qNS;
                    auditQpN    += dM*mag(qPest);
                    auditQpTarN += dM*(1.0 - A1c)*mag(qNS);
                    auditQtqN   += dM*mag(tg.q);
                    auditQnsN   += dM*mag(qNS);
                    ++auditCells;
                }
            }

            if (debugLevel() >= 2 && nAudit < 8)
            {
                LOG
                (
                    2, "[wpd-sample-audit] %s cell=%d Ns=%d y=%.4f order=2 "
                    "target(m,|P|,E)=(%.6e,%.6e,%.6e) "
                    "actual(m,|P|,E)=(%.6e,%.6e,%.6e) "
                    "relErr=(%.3e,%.3e,%.3e) relRot=%.3e relQ=%.3e",
                    mode, static_cast<int>(c), static_cast<int>(Ns),
                    static_cast<double>(yExpect),
                    static_cast<double>(dM),
                    static_cast<double>(mag(momTarget)),
                    static_cast<double>(eTarget),
                    static_cast<double>(massActual),
                    static_cast<double>(mag(batchMom)),
                    static_cast<double>(batchEnergy),
                    static_cast<double>(relMass),
                    static_cast<double>(relMom),
                    static_cast<double>(relEnergy),
                    static_cast<double>(relRot),
                    static_cast<double>(relQ)
                );
                ++nAudit;
            }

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

    Real sums[9] =
    {
        requestedMass, targetMass, actualMass, targetEnergy, actualEnergy,
        nsSum, ySum, carryOut, targetQAbs
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, sums, 9, MPIU_REAL, MPIU_SUM, mesh->comm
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
        nWeightDrop, nWeightFallback, nEnergyDegenerate
    };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 9, MPIU_INT, MPI_SUM, mesh->comm
    ));

    //- TEMP AUDIT: global source-moment reconciliation.  r_share should be
    //- ~1 if the source already carries the e^{-eta} share of q_NS,
    //- r_full ~1 if it carries the (1+eta)e^{-eta} (1-A1) share; the ratio
    //- r_full/r_share identifies the missing band.
    if (srcPrint)
    {
        Real audit[13] =
        {
            auditDm, auditQpart, auditQmod, auditQshare, auditQfull,
            auditEtaW, auditA1W, auditHrateW, auditHgW,
            auditQpN, auditQpTarN, auditQtqN, auditQnsN
        };
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, audit, 13, MPIU_REAL, MPIU_SUM, mesh->comm
        ));
        PetscInt auditN = auditCells;
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &auditN, 1, MPIU_INT, MPI_SUM, mesh->comm
        ));
        const Real dm = std::max(audit[0], VSMALL_);
        const Real rShare = (audit[3] > VSMALL_)
            ? audit[1]/audit[3] : Real(0);
        const Real rFull = (audit[4] > VSMALL_)
            ? audit[1]/audit[4] : Real(0);
        const Real rMod = (audit[3] > VSMALL_)
            ? audit[2]/audit[3] : Real(0);
        const Real rQp = (audit[10] > VSMALL_)
            ? audit[9]/audit[10] : Real(0);
        const Real rTq = (audit[12] > VSMALL_)
            ? audit[11]/audit[12] : Real(0);
        LOG
        (
            0, "[src-audit] step=%d mode=%s cells=%d dm=%.6e "
            "eta_w=%.6e A1_w=%.6e hrate_w=%.6e hgrad*cs_w=%.6e "
            "q_part=%.6e q_share=%.6e r_share=%.6e "
            "q_full=%.6e r_full=%.6e r_mod=%.6e "
            "r_qp=%.6e r_tq=%.6e",
            static_cast<int>(step), mode, static_cast<int>(auditN),
            static_cast<double>(audit[0]),
            static_cast<double>(audit[5]/dm),
            static_cast<double>(audit[6]/dm),
            static_cast<double>(audit[7]/dm),
            static_cast<double>(audit[8]/dm),
            static_cast<double>(audit[1]),
            static_cast<double>(audit[3]),
            static_cast<double>(rShare),
            static_cast<double>(audit[4]),
            static_cast<double>(rFull),
            static_cast<double>(rMod),
            static_cast<double>(rQp),
            static_cast<double>(rTq)
        );
        auditDm = auditQpart = auditQmod = 0;
        auditQshare = auditQfull = 0;
        auditQpN = auditQpTarN = auditQtqN = auditQnsN = 0;
        auditEtaW = auditA1W = auditHrateW = auditHgW = 0;
        auditCells = 0;
    }

    //- P1-2 (M2): report the alpha guard only when it actually fired, so a
    //- clean run does not print one line per call.
    if (nAlphaZero > 0 || nAlphaStarved > 0)
    {
    LOG
    (
        1, "[wpd-sample] %s step=%d alpha: zeroNodes=%d starvedBatches=%d "
        "carryOut=%.3e (local)", mode, static_cast<int>(step),
        static_cast<int>(nAlphaZero), static_cast<int>(nAlphaStarved),
        static_cast<double>(carryOut)
    );
    }
    if (nQDrop > 0 && step % 1000 == 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d q!=0: %d batches returned their q "
            "share to the wave (Ns<2 or <2 positive weights, local)",
            mode, static_cast<int>(step), static_cast<int>(nQDrop)
        );
    }
    if (nCarryCap > 0)
    {
        LOG
        (
            1, "[wpd-sample] %s step=%d carry: %d batches clipped to the "
            "cell content (%.3e kg returned to the wave, local)",
            mode, static_cast<int>(step), static_cast<int>(nCarryCap),
            static_cast<double>(carryReturned)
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
    const Real relGlobalQ = (sums[8] > VSMALL_)
        ? mag(qActual - qTarget)/sums[8] : Real(0);
    const Real meanDenom = static_cast<Real>(std::max(counts[0], PetscInt(1)));
    LOG
    (
        2, "[wpd-sample] %s step=%d requestCells=%d sourceCells=%d "
        "sourceParticles=%d mean(Ns/y)=%.3f/%.3f requestedM=%.6e "
        "batchM(target/actual)=%.6e/%.6e carryM=%.3e",
        mode, static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<double>(sums[5]/meanDenom),
        static_cast<double>(sums[6]/meanDenom), static_cast<double>(sums[0]),
        static_cast<double>(sums[1]), static_cast<double>(sums[2]),
        static_cast<double>(sums[7])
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
        "singleParcelCells=%d weightDrop=%d weightFallback=%d "
        "energyDegenerate=%d",
        mode, static_cast<int>(step), static_cast<int>(counts[3]),
        static_cast<int>(counts[4]), static_cast<int>(counts[5]),
        static_cast<int>(counts[6]), static_cast<int>(counts[7]),
        static_cast<int>(counts[8])
    );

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
    const std::vector<Real>& eta,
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
                if (wc.rho > VSMALL_)
                {
                    const Real gam = 1.0
                        + 2.0/static_cast<Real>(gas.nDOF);
                    const Real pInt = (gam - 1.0)
                        *(wc.rhoE - 0.5*magSqr(wc.rhoU)/wc.rho);
                    if (pInt >= pExtPatch)
                    {
                        ++nGatePatch;
                        LOG
                        (
                            2, "[bc-audit] injectInflow gate: patch '%s' face %d "
                            "cell %d pInt=%.6e >= pExt=%.6e (no inflow)",
                            mpatch.name.c_str(), static_cast<int>(f),
                            static_cast<int>(c),
                            static_cast<double>(pInt),
                            static_cast<double>(pExtPatch)
                        );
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

            const Real etaC    = eta[c];
            const Real shareEq = (etaC >= 0 && etaC < 40.0)
                               ? std::exp(-etaC) : Real(0);
            const Real parcelShare = shareEq;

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

        //- [BC-AUDIT @ particleCloud.C::injectInflow] One line per patch per
        //- step: gate count and the injected/expected mass ratio.
        LOG
        (
            2, "[bc-audit] inlet patch '%s': faces=%d gated=%d "
            "expectedMass=%.6e injectedMass=%.6e ratio=%.4f parcels=%d capped=%d",
            mpatch.name.c_str(), static_cast<int>(nFacesPatch),
            static_cast<int>(nGatePatch),
            static_cast<double>(expMassPatch),
            static_cast<double>(injMassPatch),
            static_cast<double>(injMassPatch/std::max(expMassPatch, VSMALL_)),
            static_cast<int>(nInjPatch), static_cast<int>(nCapPatch)
        );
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
    std::vector<PetscInt> head(nc, -1);
    const PetscInt n0 = static_cast<PetscInt>(alive.size());
    std::vector<PetscInt> next(static_cast<std::size_t>(n0), -1);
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
    const std::vector<Real>& massTarget,
    const std::vector<Real>& countTarget,
    const std::vector<Real>& mParcel,
    const std::vector<Cons>& tot,
    const std::vector<RelaxTarget>& target,
    const PetscInt           step
)
{
    PetscFunctionBeginUser;
    const Real Rgas = gas.R;
    const Real nDOF = static_cast<Real>(gas.nDOF);
    const Real nRot = static_cast<Real>(
                          std::max<PetscInt>(gas.nDOF - 3, 0));
    const PetscInt n = mesh->nCells;
    const PetscInt N = static_cast<PetscInt>(alive.size());
    PetscCheck
    (
        massTarget.size() >= static_cast<std::size_t>(n)
        && countTarget.size() >= static_cast<std::size_t>(n)
        && mParcel.size() >= static_cast<std::size_t>(n)
        && tot.size() >= static_cast<std::size_t>(n)
        && target.size() >= static_cast<std::size_t>(n), mesh->comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "reconcileParticleMass: massTarget has %d entries for %d cells",
        static_cast<int>(massTarget.size()), static_cast<int>(n)
    );

    std::vector<PetscInt> head(static_cast<std::size_t>(n), -1);
    std::vector<PetscInt> next(static_cast<std::size_t>(N), -1);
    std::vector<Real> M(static_cast<std::size_t>(n), Real(0));
    for (PetscInt ip = 0; ip < N; ++ip)
    {
        if (!alive[ip]) continue;
        const PetscInt c = cell[ip];
        PetscCheck
        (
            c >= 0 && c < n, mesh->comm, PETSC_ERR_PLIB,
            "reconcileParticleMass: particle %d sits in invalid cell %d",
            static_cast<int>(ip), static_cast<int>(c)
        );
        next[static_cast<std::size_t>(ip)] = head[c];
        head[c] = ip;
        M[c] += mass[ip];
    }

    PetscInt nScaled = 0, nFilled = 0, nFillParcels = 0, nShort = 0;
    PetscInt nOwned = 0;
    Real maxRel = 0, minScale = 1, fillMass = 0, shortMass = 0;
    for (PetscInt c = 0; c < n; ++c)
    {
        if (!mesh->owned(c)) continue;
        ++nOwned;
        const Real share = massTarget[c];
        if (!(share > 0)) continue;

        maxRel = std::max(maxRel, std::abs(M[c] - share)/share);

        if (M[c] > share)
        {
            //- P carries more than its e^{-eta} share of U.  Only the
            //- masses are scaled; the velocities and the specific internal
            //- energy are untouched, so the projection cannot create energy,
            //- and the excess stays in W = U - P.
            const Real s = share/M[c];
            minScale = std::min(minScale, s);
            for (PetscInt ip = head[c]; ip >= 0; ip = next[ip])
            {
                if (alive[ip]) mass[ip] *= s;
            }
            ++nScaled;
            continue;
        }

        //- P carries less than its share: instantiate the deficit from the
        //- local Maxwellian so that the particle channel owns its part of U
        //- from this step on.  U is never modified, so the split stays
        //- conservative.
        const Real deficit = share - M[c];
        const Real floor = std::max
        (
            samplingMassFloor, Real(1.0e-3)*share
        );
        if (!(deficit > floor)) continue;
        if (!(countTarget[c] >= 0.5))
        {
            //- Below half a parcel there is no live population to maintain;
            //- the share is left in W for this step.
            ++nShort;
            shortMass += deficit;
            continue;
        }

        const Real m_r = mParcel[c];
        PetscCheck
        (
            m_r > VSMALL_ && std::isfinite(m_r), mesh->comm, PETSC_ERR_FP,
            "reconcileParticleMass: invalid parcel mass m_p=%g at cell %d",
            static_cast<double>(m_r), static_cast<int>(c)
        );

        //- Number of parcels: E[N] = deficit/m_r, with a floor of one and a
        //- cap at the cell's own live-count target (rounding may not ask for
        //- more parcels than the identity allows).
        PetscInt Nfill = static_cast<PetscInt>
        (
            std::floor(deficit/m_r + 0.5)
        );
        const PetscInt cap = std::max<PetscInt>
        (
            1, static_cast<PetscInt>(std::ceil(countTarget[c]))
        );
        Nfill = std::min(std::max<PetscInt>(1, Nfill), cap);
        const Real mFill = deficit/static_cast<Real>(Nfill);

        Vec3 Ucell(0, 0, 0);
        Real Tcell = 0;
        const Cons& w = tot[c];
        const RelaxTarget& tg = target[c];
        const bool empty = !temperatureResolvable(w);
        if (!empty && tg.valid())
        {
            Ucell = tg.U;
            Tcell = tg.T;
        }
        else if (empty)
        {
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            const Real Tref = std::max(props->Tref, Real(1));
            Tcell = (eInt > 0 && std::isfinite(eInt))
                ? 2.0*eInt/(nDOF*w.rho*Rgas) : Tref;
            Tcell = std::min(std::max(Tcell, 1.0e-2*Tref), 1.0e2*Tref);
        }
        else
        {
            Tcell = std::max(props->Tref, Real(1));
        }
        PetscCheck
        (
            Tcell > 0 && std::isfinite(Tcell), mesh->comm, PETSC_ERR_FP,
            "reconcileParticleMass: invalid Maxwellian temperature T=%.6e "
            "at cell %d", static_cast<double>(Tcell), static_cast<int>(c)
        );
        const Real sig = std::sqrt(Rgas*Tcell);
        const Real eiFill = 0.5*nRot*Rgas*Tcell;

        const PetscInt gcid = cellIdentity(mesh->cellCenter[c]);
        Rng rng
        (
            cellStreamSeed(stepStreamSeed(props->seed, step, 5), gcid)
        );
        for (PetscInt i = 0; i < Nfill; ++i)
        {
            Vec3 pos(0, 0, 0);
            PetscCall(mesh->sampleCellPoint(c, rng, pos));
            const Vec3 v = Ucell + Vec3
            (
                sig*rng.gaussNormal(),
                sig*rng.gaussNormal(),
                sig*rng.gaussNormal()
            );
            PetscCall
            (
                addParticle
                (
                    c, pos, v, eiFill, mFill,
                    parcelKey(gcid, step, 1000000 + i)
                )
            );
        }
        //- The whole share is now represented by parcels, so any source mass
        //- deferred to the next step would be counted twice.
        sourceCarry[c] = 0;
        ++nFilled;
        nFillParcels += Nfill;
        fillMass += deficit;
    }

    PetscInt counts[4] = {nScaled, nFilled, nFillParcels, nShort};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 4, MPIU_INT, MPI_SUM, mesh->comm
    ));
    Real vals[4] = {maxRel, minScale, fillMass, shortMass};
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, vals, 1, MPIU_REAL, MPI_MAX, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, vals + 1, 1, MPIU_REAL, MPI_MIN, mesh->comm
    ));
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, vals + 2, 2, MPIU_REAL, MPI_SUM, mesh->comm
    ));
    LOG
    (
        2, "[book] step=%d scaled=%d filled=%d fillParcels=%d short=%d "
        "cells=%d maxRel=%.3e minScale=%.3e fillMass=%.3e shortMass=%.3e",
        static_cast<int>(step), static_cast<int>(counts[0]),
        static_cast<int>(counts[1]), static_cast<int>(counts[2]),
        static_cast<int>(counts[3]), static_cast<int>(nOwned),
        static_cast<double>(vals[0]), static_cast<double>(vals[1]),
        static_cast<double>(vals[2]), static_cast<double>(vals[3])
    );
    PetscFunctionReturn(PETSC_SUCCESS);
}

}
