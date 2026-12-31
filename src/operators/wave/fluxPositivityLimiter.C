#include "operators/wave/fluxPositivityLimiter.H"

#include "numerics/relaxTarget.H"

#include <algorithm>
#include <cmath>
#include <limits>

namespace unilowp
{

namespace
{

//- Relative inward margin in double candidate space.  The candidate fields
//- (rho, rhoU, rhoE) are stored in double and verified in double, so the margin
//- must exceed double ULP conversion/assembly rounding (~2.2e-16 per stage),
//- not long-double eps: a smaller margin rounds onto or outside the exact root
//- and trips the zero fallback discontinuously.  64*eps_double (~1.4e-14) gives
//- ~290 ULP of double rounding headroom, still ~7 orders smaller than a 0.9
//- empirical discount.
long double rootRoundoffMargin()
{
    const long double uDouble = static_cast<long double>(
        std::numeric_limits<double>::epsilon());
    return 64.0L*uDouble;
}

}

FluxPositivityLimiter::FluxPositivityLimiter
(
    const Mesh& meshIn,
    Reconstruction& reconstructionIn
)
:
    mesh(meshIn),
    reconstruction(reconstructionIn)
{
}

Real FluxPositivityLimiter::faceFactor
(
    const PetscInt f,
    const std::vector<Real>& cellFactors
) const
{
    const PetscInt o = mesh.faceOwner[f];
    Real ph = cellFactors[o];
    if (mesh.faceKind[f] == FaceKind::internal)
    {
        ph = std::min(ph, cellFactors[mesh.faceNeighbor[f]]);
    }
    else if (mesh.faceKind[f] == FaceKind::processor)
    {
        ph = std::min(ph, reconstruction.neighborPacks[f].positivityFactor);
    }
    return ph;
}

void FluxPositivityLimiter::accumulate
(
    const std::vector<Real>& cellFactors
)
{
    const PetscInt nf = mesh.nFaces;
    std::fill(outMass.begin(), outMass.end(), Real(0));
    std::fill(outEnergy.begin(), outEnergy.end(), Real(0));
    std::fill(outMomentum.begin(), outMomentum.end(), Vec3(0, 0, 0));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const PetscInt o = mesh.faceOwner[f];
        const PetscInt nb = mesh.faceNeighbor[f];
        const Real ph = faceFactor(f, cellFactors);
        const Real fm = ph*preMass[f];
        const Real fe = ph*preEnergy[f];
        const Vec3 fv = ph*preMomentum[f];
        const Real Vo = mesh.cellVolume[o];
        outMass[o] -= fm/Vo;
        outEnergy[o] -= fe/Vo;
        outMomentum[o] -= fv/Vo;
        if (mesh.faceKind[f] == FaceKind::internal)
        {
            const Real Vn = mesh.cellVolume[nb];
            outMass[nb] += fm/Vn;
            outEnergy[nb] += fe/Vn;
            outMomentum[nb] += fv/Vn;
        }
    }
}

Real FluxPositivityLimiter::cellFactor
(
    const PetscInt c,
    const std::vector<ConservedState>& total
)
{
    const ConservedState& w = total[c];
    const Real dR = outMass[c];
    const Real dE = outEnergy[c];
    const Vec3 dM = outMomentum[c];

    if (isExactVacuum(w))
    {
        if (dR == 0 && dE == 0 && magSqr(dM) == 0) return Real(1);
        if (!(dR > 0)) return Real(0);
        ConservedState cand = w;
        cand.rho += dR;
        cand.rhoU += dM;
        cand.rhoE += dE;
        return temperatureResolvable(cand) ? Real(1) : Real(0);
    }

    const Real eIntBase = internalEnergyDensity(w);
    if (!(w.rho > 0) || !(eIntBase > 0))
    {
        ++nInvalidBase;
        return Real(0);
    }

    //- Closed-form largest admissible ray parameter beta in [0, 1] evaluated in
    //- long double.  The realizable cone along a ray is a segment [0, beta_exit]
    //- anchored at the realizable base state (beta = 0), so the first positive
    //- density/internal-energy boundary gives the exact admissible interval.
    using L = long double;
    const L lr  = static_cast<L>(w.rho);
    const L lE  = static_cast<L>(w.rhoE);
    const L lmx = static_cast<L>(w.rhoU.x);
    const L lmy = static_cast<L>(w.rhoU.y);
    const L lmz = static_cast<L>(w.rhoU.z);
    const L lDR = static_cast<L>(dR);
    const L lDE = static_cast<L>(dE);
    const L lDMx = static_cast<L>(dM.x);
    const L lDMy = static_cast<L>(dM.y);
    const L lDMz = static_cast<L>(dM.z);

    L betaMax = 1.0L;
    if (dR < 0.0L)
    {
        betaMax = std::min(betaMax, lr/(-lDR));
    }

    const L q0 = lr*lE - 0.5L*(lmx*lmx + lmy*lmy + lmz*lmz);
    const L A2 = lDR*lDE - 0.5L*(lDMx*lDMx + lDMy*lDMy + lDMz*lDMz);
    const L A1 = lr*lDE + lE*lDR - (lmx*lDMx + lmy*lDMy + lmz*lDMz);

    L firstPositiveRoot = std::numeric_limits<L>::infinity();
    if (A2 == 0.0L)
    {
        if (A1 < 0.0L) firstPositiveRoot = -q0/A1;
    }
    else
    {
        const L disc = std::fma(A1, A1, -4.0L*A2*q0);
        if (disc >= 0.0L)
        {
            const L sq = std::sqrt(disc);
            const L q = -0.5L*(A1 + std::copysign(sq, A1));
            if (A2 != 0.0L)
            {
                const L r1 = q/A2;
                if (r1 > 0.0L && std::isfinite(r1)) firstPositiveRoot = std::min(firstPositiveRoot, r1);
            }
            if (q != 0.0L)
            {
                const L r2 = q0/q;
                if (r2 > 0.0L && std::isfinite(r2)) firstPositiveRoot = std::min(firstPositiveRoot, r2);
            }
        }
    }
    betaMax = std::min(betaMax, firstPositiveRoot);
    betaMax = std::min(betaMax, 1.0L);

    //- Unconstrained cells keep exact factor 1.  Constrained cells apply only
    //- the derived roundoff margin (not an empirical 10% discount), then pass
    //- one exact double check or fall back once to the anchor factor 0.
    Real beta = Real(1);
    if (betaMax < 1.0L)
    {
        if (!(betaMax > 0.0L) || !std::isfinite(betaMax)) return Real(0);
        beta = static_cast<Real>(betaMax*(1.0L - rootRoundoffMargin()));
    }
    beta = std::max(Real(0), std::min(Real(1), beta));
    if (!(beta > 0.0)) return Real(0);

    ConservedState cand = w;
    cand.rho += beta*dR;
    cand.rhoU += beta*dM;
    cand.rhoE += beta*dE;
    if (cand.rho > 0
        && (isExactVacuum(cand) || temperatureResolvable(cand)))
    {
        return beta;
    }
    return Real(0);
}

PetscErrorCode FluxPositivityLimiter::apply(const Inputs& in, const Outputs out)
{
    //- Bind local aliases matching the previous parameter names so all
    //- arithmetic, loop and MPI order below is unchanged.
    const Real dt = in.dt;
    const std::vector<Real>& faceMassFlux = in.faceMassFlux;
    const std::vector<Real>& faceEnergyFlux = in.faceEnergyFlux;
    const std::vector<Vec3>& faceMom = in.faceMom;
    const std::vector<Vec3>& wallCorrMom = in.wallCorrMom;
    const std::vector<Real>& wallCorrEnergy = in.wallCorrEnergy;
    const std::vector<Real>& cellTheta = in.cellTheta;
    const Real* crossedMass = in.crossedMass;
    const Vec3* crossedMomentum = in.crossedMomentum;
    const Real* crossedEnergy = in.crossedEnergy;
    const std::vector<ConservedState>& total = in.total;

    std::vector<Real>& outFacePosFactor = out.outFacePosFactor;
    std::vector<Real>& outFaceStepMass = out.outFaceStepMass;
    std::vector<Vec3>& outFaceStepMomentum = out.outFaceStepMomentum;
    std::vector<Real>& outFaceStepEnergy = out.outFaceStepEnergy;
    std::vector<Real>& outWavePreMass = out.outWavePreMass;
    std::vector<Real>& outWavePreEnergy = out.outWavePreEnergy;

    const PetscInt nc = mesh.nCells;
    const PetscInt nf = mesh.nFaces;

    PetscCheck
    (
        static_cast<PetscInt>(total.size()) == nc
            && static_cast<PetscInt>(outFacePosFactor.size()) == nf
            && static_cast<PetscInt>(outFaceStepMass.size()) == nf
            && static_cast<PetscInt>(outWavePreMass.size()) == nf,
        mesh.comm, PETSC_ERR_ARG_OUTOFRANGE,
        "FluxPositivityLimiter: buffer sizes do not match mesh (%d cells, %d faces)",
        static_cast<int>(nc), static_cast<int>(nf)
    );

    if (static_cast<PetscInt>(cellFactors.size()) != nc)
    {
        cellFactors.assign(nc, Real(1));
        outMass.assign(nc, Real(0));
        outEnergy.assign(nc, Real(0));
        outMomentum.assign(nc, Vec3(0, 0, 0));
        preMass.assign(nf, Real(0));
        preMomentum.assign(nf, Vec3(0, 0, 0));
        preEnergy.assign(nf, Real(0));
    }

    nPosLimited = 0;
    nPosFaces = 0;
    nInvalidBase = 0;

    auto donorThetaScale = [&](const PetscInt f) -> Real
    {
        if (faceMassFlux[f] > 0)
        {
            return cellTheta[mesh.faceOwner[f]];
        }
        if (faceMassFlux[f] < 0)
        {
            if (mesh.faceKind[f] == FaceKind::internal)
            {
                return cellTheta[mesh.faceNeighbor[f]];
            }
            if (mesh.faceKind[f] == FaceKind::processor)
            {
                return reconstruction.neighborPacks[f].theta;
            }
        }
        return Real(1);
    };

    std::fill(preMass.begin(), preMass.end(), Real(0));
    std::fill(preMomentum.begin(), preMomentum.end(), Vec3(0, 0, 0));
    std::fill(preEnergy.begin(), preEnergy.end(), Real(0));
    std::fill(outWavePreMass.begin(), outWavePreMass.end(), Real(0));
    std::fill(outWavePreEnergy.begin(), outWavePreEnergy.end(), Real(0));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const Real s = dt*mesh.faceArea[f];
        const Real donorTheta = donorThetaScale(f);
        const Real waveM = donorTheta*s*faceMassFlux[f];
        const Real waveE = donorTheta*s*(faceEnergyFlux[f] + wallCorrEnergy[f]);
        outWavePreMass[f] = waveM;
        outWavePreEnergy[f] = waveE;
        preMass[f] = waveM + crossedMass[f];
        preMomentum[f] = donorTheta*s*(faceMom[f] + wallCorrMom[f])
            + crossedMomentum[f];
        preEnergy[f] = waveE + crossedEnergy[f];
    }

    std::fill(cellFactors.begin(), cellFactors.end(), Real(1));
    PetscCall(reconstruction.exchangePositivity(cellFactors));

    //- Coupled fixed point: cellFactors are monotone non-increasing in [0, 1].
    //- Double values in [0, 1] form a finite set, so a vector that either stays
    //- unchanged (dropGlobal == 0) or strictly decreases on some component must
    //- reach an exact fixed point in finitely many steps.  No iteration cap.
    while (true)
    {
        accumulate(cellFactors);
        Real dropLocal = 0;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.isOwned(c)) continue;
            const Real b = cellFactor(c, total);
            const Real next = cellFactors[c]*b;
            dropLocal = std::max(dropLocal, cellFactors[c] - next);
            cellFactors[c] = next;
        }
        PetscCall(reconstruction.exchangePositivity(cellFactors));
        Real dropGlobal = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &dropLocal, &dropGlobal, 1, MPIU_REAL, MPI_MAX, mesh.comm
        ));
        if (!(dropGlobal > 0.0)) break;
    }

    //- Exact terminal verification against the committer update.  Every pass
    //- that does not exit sets at least one positive factor to zero, strictly
    //- decreasing the number of positive entries (bounded by nc); once zero a
    //- cell's incident face factors vanish so its candidate stays its base
    //- state.  newZeroGlobal == 0 also terminates if a base state itself is
    //- invalid, in which case committer reports the explicit error.  No cap.
    while (true)
    {
        accumulate(cellFactors);
        PetscInt badLocal = 0, newZeroLocal = 0;
        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.isOwned(c)) continue;
            ConservedState cand = total[c];
            cand.rho += outMass[c];
            cand.rhoU += outMomentum[c];
            cand.rhoE += outEnergy[c];
            if (!(cand.rho > 0)
                || (!isExactVacuum(cand) && !temperatureResolvable(cand)))
            {
                ++badLocal;
                if (cellFactors[c] > 0.0)
                {
                    cellFactors[c] = Real(0);
                    ++newZeroLocal;
                }
            }
        }
        PetscInt locStats[2] = {badLocal, newZeroLocal};
        PetscInt globStats[2] = {0, 0};
        PetscCallMPI(MPI_Allreduce
        (
            locStats, globStats, 2, MPIU_INT, MPI_SUM, mesh.comm
        ));
        if (globStats[0] == 0 || globStats[1] == 0) break;
        PetscCall(reconstruction.exchangePositivity(cellFactors));
    }

    std::fill(outFacePosFactor.begin(), outFacePosFactor.end(), Real(1));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        outFacePosFactor[f] = faceFactor(f, cellFactors);
        if (outFacePosFactor[f] < 1.0) ++nPosFaces;
    }
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (mesh.isOwned(c) && cellFactors[c] < 1.0) ++nPosLimited;
    }

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::unused) continue;
        const Real p = outFacePosFactor[f];
        outFaceStepMass[f] = p*preMass[f];
        outFaceStepMomentum[f] = p*preMomentum[f];
        outFaceStepEnergy[f] = p*preEnergy[f];
    }

    return PETSC_SUCCESS;
}

}
