#include "numerics/reconstruction.H"

#include "numerics/kineticModel.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace unilowp
{

namespace
{

//- Venkatakrishnan smooth-limiter sensitivity K (literature default K = 0.01).
constexpr Real VENKATAKRISHNAN_K = 1.0e-2;

inline void averageTan
(
    FaceTangentialGradient&       a,
    const FaceTangentialGradient& b
)
{
    a.rho = 0.5*(a.rho + b.rho);
    a.T   = 0.5*(a.T   + b.T);
    a.u0  = 0.5*(a.u0  + b.u0);
    a.u1  = 0.5*(a.u1  + b.u1);
    a.u2  = 0.5*(a.u2  + b.u2);
}

}

Reconstruction::Reconstruction
(
    Mesh&     meshIn,
    const PetscInt  ndIn,
    const GasModel& gasIn
)
:
    mesh(meshIn),
    nd(ndIn),
    gas(gasIn)
{
    const PetscInt nc = mesh.nCells;
    const PetscInt nf = mesh.nFaces;

    incOwner.assign(nf, PrimitiveIncrement{});
    incNbr.assign(nf, PrimitiveIncrement{});
    tangentialGrad.assign(nf, FaceTangentialGradient{});

    pRho.assign(nc, Real(0));
    pT.assign(nc, Real(0));
    pU0.assign(nc, Real(0));
    pU1.assign(nc, Real(0));
    pU2.assign(nc, Real(0));
    pValid.assign(nc, 0);

    neighborPacks.assign(nf, FacePack{});
    hasNeighborPack.assign(nf, 0);
    processorRank.assign(nf, -1);
}

PetscErrorCode Reconstruction::update
(
    const std::vector<ConservedState>& tot,
    const std::vector<Real>* cellEta,
    const std::vector<Real>* nu,
    const std::vector<Real>* horizonTime,
    const std::vector<CellMode>* cellMode,
    const std::vector<ConservedState>* backgroundState
)
{
    PetscCall(computePrimitiveValues(tot));
    PetscCall(computeCellGradients());
    PetscCall(computeFaceIncrements());
    PetscCall(computeTangentialGradients());
    PetscCall(exchangeFacePacks
    (
        tot, cellEta, nu, horizonTime, cellMode, backgroundState
    ));

    LOG
    (
        2, "[reconstruction] update: %d cells, %d faces (limiter=%s)",
        static_cast<int>(mesh.nCells), static_cast<int>(mesh.nFaces),
        limiterName(limiter)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computePrimitiveValues
(
    const std::vector<ConservedState>& tot
)
{
    const PetscInt nc = mesh.nCells;
    for (PetscInt c = 0; c < nc; ++c)
    {
        const ConservedState& w = tot[c];
        Real rho = 0, T = 0, u0 = 0, u1 = 0, u2 = 0;
        PrimitiveState p;
        char valid = 0;
        if (conservedToPrimitive(w, gas, p))
        {
            rho = p.rho;
            u0 = p.U.x;
            u1 = p.U.y;
            u2 = p.U.z;
            T = p.T;
            valid = 1;
        }
        pRho[c] = rho;
        pT[c]   = T;
        pU0[c]  = u0;
        pU1[c]  = u1;
        pU2[c]  = u2;
        pValid[c] = valid;
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computeCellGradients()
{
    const PetscInt nc = mesh.nCells;

    //- Unlimited Green-Gauss gradients of the five primitive fields.  The
    //- face value is interpolated along the cell-center line and corrected by
    //- the skew offset using the previous-iteration gradients; three fixed
    //- iterations make a linear field exact on skewed meshes.
    const std::size_t nCellsSz = static_cast<std::size_t>(nc);
    auto resetWork = [nCellsSz](std::vector<Vec3>& v)
    {
        if (v.size() != nCellsSz) v.resize(nCellsSz);
        std::fill(v.begin(), v.end(), Vec3(0, 0, 0));
    };
    resetWork(workURho);
    resetWork(workUT);
    resetWork(workUU0);
    resetWork(workUU1);
    resetWork(workUU2);
    resetWork(workNRho);
    resetWork(workNT);
    resetWork(workNU0);
    resetWork(workNU1);
    resetWork(workNU2);
    std::vector<Vec3>& uRho = workURho;
    std::vector<Vec3>& uT   = workUT;
    std::vector<Vec3>& uU0  = workUU0;
    std::vector<Vec3>& uU1  = workUU1;
    std::vector<Vec3>& uU2  = workUU2;

    auto primOf = [this](const PetscInt c, const int k) -> Real
    {
        if (k == 0) return pRho[c];
        if (k == 1) return pU0[c];
        if (k == 2) return pU1[c];
        if (k <= nd) return pU2[c];
        return pT[c];
    };
    auto gradRef = [&](std::vector<Vec3>& r, std::vector<Vec3>& t,
                       std::vector<Vec3>& g0, std::vector<Vec3>& g1,
                       std::vector<Vec3>& g2, const PetscInt c, const int k)
        -> Vec3&
    {
        if (k == 0) return r[c];
        if (k == 1) return g0[c];
        if (k == 2) return g1[c];
        if (k <= nd) return g2[c];
        return t[c];
    };
    const PetscInt ncg = nd + 2;

    for (int iter = 0; iter < 3; ++iter)
    {
        std::vector<Vec3>& nRho = workNRho;
        std::vector<Vec3>& nT   = workNT;
        std::vector<Vec3>& nU0  = workNU0;
        std::vector<Vec3>& nU1  = workNU1;
        std::vector<Vec3>& nU2  = workNU2;
        std::fill(nRho.begin(), nRho.end(), Vec3(0, 0, 0));
        std::fill(nT.begin(), nT.end(), Vec3(0, 0, 0));
        std::fill(nU0.begin(), nU0.end(), Vec3(0, 0, 0));
        std::fill(nU1.begin(), nU1.end(), Vec3(0, 0, 0));
        std::fill(nU2.begin(), nU2.end(), Vec3(0, 0, 0));

        for (PetscInt f = 0; f < mesh.nFaces; ++f)
        {
            const PetscInt o = mesh.faceOwner[f];
            const PetscInt nb = mesh.faceNeighbor[f];
            if (!mesh.isOwned(o) && !(nb >= 0 && mesh.isOwned(nb))) continue;
            const Real A = mesh.faceArea[f];
            if (!(A > VSMALL)) continue;

            const Vec3 xo = mesh.cellCenter[o];
            const Vec3 xf = mesh.faceCenter[f];
            const Vec3 nrm = mesh.faceNormal[f];
            bool haveO = pValid[o];
            bool haveN = (nb >= 0) && pValid[nb];
            if (!haveO && !haveN) continue;

            Real tf = 0.5;
            Vec3 delta(0, 0, 0);
            if (haveO && haveN)
            {
                const Vec3 xn = mesh.cellCenter[nb];
                const Vec3 d = xn - xo;
                const Real dn = d & nrm;
                if (std::fabs(dn) > VSMALL)
                {
                    tf = ((xf - xo) & nrm)/dn;
                    tf = std::min(std::max(tf, Real(0)), Real(1));
                }
                const Vec3 xlin = xo + d*tf;
                delta = xf - xlin;
            }

            for (PetscInt k = 0; k < ncg; ++k)
            {
                Real phiF = 0;
                if (haveO && haveN)
                {
                    const Vec3 go =
                        gradRef(uRho, uT, uU0, uU1, uU2, o, k);
                    const Vec3 gn = (mesh.isOwned(nb) && pValid[nb])
                        ? gradRef(uRho, uT, uU0, uU1, uU2, nb, k) : go;
                    const Real skip = 0.5*((go + gn) & delta);
                    phiF = (1.0 - tf)*primOf(o, k) + tf*primOf(nb, k) + skip;
                }
                else if (haveO)
                {
                    //- Open boundary: extrapolate the face value from the
                    //- cell center with the previous iterate.  Using the
                    //- bare center value instead is a zero-normal-gradient
                    //- closure and understates the wall/inlet/outlet cell
                    //- gradient by roughly a factor of two.
                    const Vec3 go =
                        gradRef(uRho, uT, uU0, uU1, uU2, o, k);
                    phiF = primOf(o, k) + (go & (xf - xo));
                }
                else
                {
                    const Vec3 gn =
                        gradRef(uRho, uT, uU0, uU1, uU2, nb, k);
                    phiF = primOf(nb, k)
                         + (gn & (xf - mesh.cellCenter[nb]));
                }

                if (mesh.isOwned(o) && haveO)
                {
                    const Vec3 nout = mesh.outwardNormal(o, f);
                    gradRef(nRho, nT, nU0, nU1, nU2, o, k) +=
                        A*phiF*nout;
                }
                if (nb >= 0 && mesh.isOwned(nb) && haveN)
                {
                    const Vec3 nout = mesh.outwardNormal(nb, f);
                    gradRef(nRho, nT, nU0, nU1, nU2, nb, k) +=
                        A*phiF*nout;
                }
            }
        }

        for (PetscInt c = 0; c < nc; ++c)
        {
            if (!mesh.isOwned(c) || !pValid[c]) continue;
            const Real invV = (mesh.cellVolume[c] > VSMALL)
                ? 1.0/mesh.cellVolume[c] : Real(0);
            uRho[c] = nRho[c]*invV;
            uT[c]   = nT[c]*invV;
            uU0[c]  = nU0[c]*invV;
            uU1[c]  = nU1[c]*invV;
            uU2[c]  = nU2[c]*invV;
        }
    }

    //- Local primitive bounds (cell plus valid face neighbours), then the
    //- Venkatakrishnan cell limiter over all faces of the cell.  Vacuum
    //- neighbours are excluded; no absolute density floor is introduced.
    //- The smooth limiter keeps a small second-order contribution near
    //- weak extrema instead of clipping the gradient to zero as strict
    //- Barth-Jespersen does; limiter=none bypasses limiting.
    if (workLo.size() != nCellsSz) workLo.resize(nCellsSz);
    if (workHi.size() != nCellsSz) workHi.resize(nCellsSz);
    std::fill(workLo.begin(), workLo.end(), PrimitiveIncrement{});
    std::fill(workHi.begin(), workHi.end(), PrimitiveIncrement{});
    std::vector<PrimitiveIncrement>& lo = workLo;
    std::vector<PrimitiveIncrement>& hi = workHi;
    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!pValid[c]) continue;
        for (PetscInt k = 0; k < ncg; ++k)
        {
            lo[c][k] = hi[c][k] = primOf(c, k);
        }
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt j = 0; j < nf; ++j)
        {
            const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, j));
            if (nb < 0 || !pValid[nb]) continue;
            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Real v = primOf(nb, k);
                lo[c][k] = std::min(lo[c][k], v);
                hi[c][k] = std::max(hi[c][k], v);
            }
        }
    }

    gRho.assign(nc, Vec3(0, 0, 0));
    gT.assign(nc, Vec3(0, 0, 0));
    gU0.assign(nc, Vec3(0, 0, 0));
    gU1.assign(nc, Vec3(0, 0, 0));
    gU2.assign(nc, Vec3(0, 0, 0));

    for (PetscInt c = 0; c < nc; ++c)
    {
        if (!mesh.isOwned(c) || !pValid[c]) continue;

        PrimitiveIncrement theta;
        for (PetscInt k = 0; k < ncg; ++k) theta[k] = 1.0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt j = 0; j < nf; ++j)
        {
            const PetscInt f = mesh.faceAt(c, j);
            const Vec3 d = mesh.faceCenter[f] - mesh.cellCenter[c];
            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Vec3& gc =
                    gradRef(uRho, uT, uU0, uU1, uU2, c, k);
                const Real inc = gc & d;
                const Real phiC = primOf(c, k);
                const Real bound = (inc > 0)
                    ? (hi[c][k] - phiC) : (phiC - lo[c][k]);
                const Real a = std::fabs(inc);
                const Real range = hi[c][k] - lo[c][k];
                if (a > VSMALL && bound > VSMALL)
                {
                    //- Venkatakrishnan smooth limiter with a small
                    //- relative threshold to avoid clipping smooth weak
                    //- extrema to first order.
                    const Real sens = VENKATAKRISHNAN_K*std::max(range, a);
                    const Real sens2 = sens*sens;
                    Real r = (bound*bound + sens2 + 2.0*bound*a)
                           / (bound*bound + 2.0*a*a + sens2);
                    r = std::min(std::max(r, Real(0)), Real(1));
                    theta[k] = std::min(theta[k], r);
                }
                else if (a > VSMALL && bound <= VSMALL)
                {
                    theta[k] = 0;
                }
            }
        }

        if (limiter == LimiterKind::none)
        {
            for (PetscInt k = 0; k < ncg; ++k) theta[k] = 1.0;
        }

        gRho[c] = theta[0]*uRho[c];
        gT[c]   = theta[ncg - 1]*uT[c];
        gU0[c]  = (ncg > 1) ? theta[1]*uU0[c] : Vec3(0, 0, 0);
        gU1[c]  = (ncg > 2) ? theta[2]*uU1[c] : Vec3(0, 0, 0);
        if (nd >= 3)
        {
            gU2[c] = theta[3]*uU2[c];
        }
        else
        {
            gU2[c] = Vec3(0, 0, 0);
        }
    }

    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computeFaceIncrements()
{
    const PetscInt ncg = nd + 2;

    for (PrimitiveIncrement& a : incOwner) a = PrimitiveIncrement{};
    for (PrimitiveIncrement& a : incNbr)   a = PrimitiveIncrement{};

    auto primOf = [this](const PetscInt c, const int k) -> Real
    {
        if (k == 0) return pRho[c];
        if (k == 1) return pU0[c];
        if (k == 2) return pU1[c];
        if (k <= nd) return pU2[c];
        return pT[c];
    };
    auto gradOf = [this](const PetscInt c, const int k) -> const Vec3&
    {
        if (k == 0) return gRho[c];
        if (k == 1) return gU0[c];
        if (k == 2) return gU1[c];
        if (k <= nd) return gU2[c];
        return gT[c];
    };

    //- Cell/neighbor extrema of the boundary extrapolation, valid neighbours
    //- only (the zero vacuum placeholder must not collapse the range).
    std::vector<char> bndCell(static_cast<std::size_t>(mesh.nCells), 0);
    bool anyBoundary = false;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        if (mesh.faceNeighbor[f] < 0)
        {
            bndCell[o] = 1;
            anyBoundary = true;
        }
    }
    std::vector<PrimitiveIncrement> lo, hi;
    if (anyBoundary)
    {
        lo.assign(static_cast<std::size_t>(mesh.nCells), PrimitiveIncrement{});
        hi.assign(static_cast<std::size_t>(mesh.nCells), PrimitiveIncrement{});
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!bndCell[c] || !pValid[c]) continue;
            for (PetscInt k = 0; k < ncg; ++k)
            {
                lo[c][k] = hi[c][k] = primOf(c, k);
            }
            const PetscInt nf = mesh.faceCount(c);
            for (PetscInt j = 0; j < nf; ++j)
            {
                const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, j));
                if (nb < 0 || !pValid[nb]) continue;
                for (PetscInt k = 0; k < ncg; ++k)
                {
                    const Real v = primOf(nb, k);
                    lo[c][k] = std::min(lo[c][k], v);
                    hi[c][k] = std::max(hi[c][k], v);
                }
            }
        }
    }

    PetscInt nInternal = 0, nBoundary = 0;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o  = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        const PetscInt nb = mesh.faceNeighbor[f];
        const Vec3 xo = mesh.cellCenter[o];
        const Vec3 xf = mesh.faceCenter[f];

        if (nb >= 0)
        {
            const bool internalOwned =
                mesh.isOwned(nb) && mesh.faceKind[f] == FaceKind::internal;
            const bool livePair = pValid[o] && pValid[nb];

            if (livePair)
            {
                const Vec3 dO = xf - xo;
                const Vec3 dN = xf - mesh.cellCenter[nb];
                for (PetscInt k = 0; k < ncg; ++k)
                {
                    const Real bJump = primOf(nb, k) - primOf(o, k);
                    const Real incO = gradOf(o, k) & dO;
                    const Real loO = std::min(Real(0), bJump);
                    const Real hiO = std::max(Real(0), bJump);
                    incOwner[f][k] = std::min(std::max(incO, loO), hiO);

                    if (internalOwned)
                    {
                        const Real incN = gradOf(nb, k) & dN;
                        const Real loN = std::min(Real(0), -bJump);
                        const Real hiN = std::max(Real(0), -bJump);
                        incNbr[f][k] = std::min(std::max(incN, loN), hiN);
                    }
                }
            }
            //- Live-vacuum internal/processor face: no two-sided
            //- reconstruction; the live side stays first-order and the dead
            //- side is zero (WPD-I single-sided vacuum semantics).
            ++nInternal;
        }
        else
        {
            if (pValid[o])
            {
                const Vec3 dFace = xf - xo;
                for (PetscInt k = 0; k < ncg; ++k)
                {
                    const Real phiC = primOf(o, k);
                    Real val = phiC + (gradOf(o, k) & dFace);
                    val = std::min(std::max(val, lo[o][k]), hi[o][k]);
                    incOwner[f][k] = val - phiC;
                }
            }
            ++nBoundary;
        }
    }

    LOG
    (
        2, "[reconstruction] limiter=%s: %d internal, %d boundary faces",
        limiterName(limiter),
        static_cast<int>(nInternal), static_cast<int>(nBoundary)
    );
    return PETSC_SUCCESS;
}

Vec3 Reconstruction::fieldDivergence
(
    const std::vector<Real>& phi,
    const PetscInt           c
) const
{
    if (c < 0 || c >= mesh.nCells) return Vec3(0, 0, 0);
    const Real V = mesh.cellVolume[c];
    if (!(V > VSMALL)) return Vec3(0, 0, 0);

    //- Green-Gauss divergence (g/V) of an arbitrary scalar cell field (no
    //- limiter): linear face interpolation along the center line between
    //- cell centres, summed with outward face area vectors and divided by V.
    Vec3 g(0, 0, 0);
    const PetscInt nf = mesh.faceCount(c);
    for (PetscInt j = 0; j < nf; ++j)
    {
        const PetscInt f = mesh.faceAt(c, j);
        const PetscInt nb = mesh.otherCell(c, f);
        const Real A = mesh.faceArea[f];
        if (!(A > VSMALL)) continue;

        Real phiF = phi[c];
        if (nb >= 0 && std::isfinite(phi[nb]))
        {
            const Vec3 xo = mesh.cellCenter[c];
            const Vec3 xn = mesh.cellCenter[nb];
            const Vec3 xf = mesh.faceCenter[f];
            const Vec3 d = xn - xo;
            const Vec3 nrm = mesh.faceNormal[f];
            const Real dn = d & nrm;
            Real tf = 0.5;
            if (std::fabs(dn) > VSMALL)
            {
                tf = ((xf - xo) & nrm)/dn;
                tf = std::min(std::max(tf, Real(0)), Real(1));
            }
            phiF = (1.0 - tf)*phi[c] + tf*phi[nb];
        }
        g += A*phiF*mesh.outwardNormal(c, f);
    }
    return g / V;
}

CellGradient Reconstruction::cellGradient(const PetscInt c) const
{
    CellGradient g;
    if (c < 0 || c >= mesh.nCells) return g;
    g.rho = gRho[c];
    g.T   = gT[c];
    g.u0  = gU0[c];
    g.u1  = gU1[c];
    g.u2  = gU2[c];
    if (nd < 3) g.u2.z = 0;
    return g;
}

FaceTangentialGradient Reconstruction::sideTangentialGrad
(
    const PetscInt cell,
    const Vec3     e[3]
) const
{
    FaceTangentialGradient g;
    if (!pValid[cell]) return g;

    //- Limited tangential micro-slope: projection of the SAME limited
    //- primitive Green-Gauss gradient onto the face tangential frame.
    auto addSide = [&](const Vec3& dir)
    {
        g.rho += (gRho[cell] & dir)*dir;
        g.T   += (gT[cell]   & dir)*dir;
        g.u0  += (gU0[cell]  & dir)*dir;
        g.u1  += (gU1[cell]  & dir)*dir;
        g.u2  += (gU2[cell]  & dir)*dir;
    };

    addSide(e[1]);
    if (nd >= 3) addSide(e[2]);
    return g;
}

PetscErrorCode Reconstruction::computeTangentialGradients()
{
    const Vec3 planeNormal(0, 0, 1);
    PetscInt nFaces = 0;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        FaceTangentialGradient g = sideTangentialGrad(o, e);
        const PetscInt nb = mesh.faceNeighbor[f];
        if (mesh.faceKind[f] == FaceKind::internal && nb >= 0
            && mesh.isOwned(nb))
        {
            averageTan(g, sideTangentialGrad(nb, e));
        }
        tangentialGrad[f] = g;
        ++nFaces;
    }
    LOG
    (
        2, "[reconstruction] reconstructed tangential slopes: %d faces",
        static_cast<int>(nFaces)
    );
    return PETSC_SUCCESS;
}

ConservedState Reconstruction::faceState
(
    const std::vector<ConservedState>&   tot,
    const bool                 owner,
    const PetscInt             cell,
    const PetscInt             face,
    const Vec3                 e[3]
) const
{
    //- First-order fallback: the cell-centred state localised to the face
    //- frame.  It is what a failed reconstruction degrades to.
    auto firstOrder = [&]()
    {
        ConservedState w0;
        w0.rho  = tot[cell].rho;
        w0.rhoE = tot[cell].rhoE;
        for (PetscInt k = 0; k < nd; ++k) w0.rhoU[k] = tot[cell].rhoU & e[k];
        return w0;
    };

    if (!pValid[cell]) return firstOrder();

    PrimitiveState cellPrim;
    if (!conservedToPrimitive(tot[cell], gas, cellPrim)) return firstOrder();

    const PrimitiveIncrement& a = owner ? incOwner[face] : incNbr[face];

    //- Reconstruct the primitive state in the cell frame, then rotate the
    //- velocity (and its increment) into the face frame.  A vacuum cell is
    //- already excluded by pValid, so its T=0 placeholder never enters.
    const Real rhoF = cellPrim.rho + a[0];
    const Real TF   = cellPrim.T   + a[1 + nd];
    const Vec3 dU(a[1], a[2], (nd >= 3) ? a[3] : Real(0));

    if (!std::isfinite(rhoF) || !std::isfinite(TF)
        || !(rhoF > 0) || !(TF > 0)
        || !std::isfinite(dU.x) || !std::isfinite(dU.y)
        || !std::isfinite(dU.z))
    {
        return firstOrder();
    }

    Vec3 uFace(0, 0, 0);
    uFace.x = (cellPrim.U & e[0]) + (dU & e[0]);
    if (nd >= 2) uFace.y = (cellPrim.U & e[1]) + (dU & e[1]);
    if (nd >= 3) uFace.z = (cellPrim.U & e[2]) + (dU & e[2]);
    if (!std::isfinite(uFace.x) || !std::isfinite(uFace.y)
        || !std::isfinite(uFace.z))
    {
        return firstOrder();
    }

    //- Convert the reconstructed primitive face state back to the conserved
    //- state consumed by the flux.  The finite-volume update remains
    //- U = (rho, rhoU, rhoE); this is only the face reconstruction variable.
    const Real cv = 0.5*gas.dof()*gas.R;
    ConservedState w;
    w.rho  = rhoF;
    w.rhoU = rhoF*uFace;
    w.rhoE = rhoF*(0.5*magSqr(uFace) + cv*TF);
    for (PetscInt k = nd; k < 3; ++k) w.rhoU[k] = 0;
    if (!finiteConserved(w)) return firstOrder();
    return w;
}

PetscErrorCode Reconstruction::exchangeFacePacks
(
    const std::vector<ConservedState>& tot,
    const std::vector<Real>* cellEta,
    const std::vector<Real>* nu,
    const std::vector<Real>* horizonTime,
    const std::vector<CellMode>* cellMode,
    const std::vector<ConservedState>* backgroundState
)
{
    const PetscInt nf = mesh.nFaces;
    neighborPacks.assign(nf, FacePack{});
    hasNeighborPack.assign(nf, 0);
    processorRank.assign(nf, -1);

    PetscInt nranks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nranks));
    if (nranks == 1) return PETSC_SUCCESS;

    std::vector<PetscInt> procFaces;
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::processor) procFaces.push_back(f);
    }

    constexpr PetscInt recordElements     = 35;
    constexpr PetscInt payloadElements = recordElements + 3;
    using PackRecord = std::array<Real, recordElements>;

    std::vector<PackRecord> recOfFace(static_cast<std::size_t>(nf));
    std::vector<char>    hasRec(static_cast<std::size_t>(nf), 0);

    for (const PetscInt f : procFaces)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o)) continue;
        const PetscInt ghost = mesh.faceNeighbor[f];
        if (ghost < 0) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, Vec3(0, 0, 1), e);
        ConservedState w = faceState(tot, true, o, f, e);

        //- Store in the GLOBAL momentum frame: the receiver's face frame has
        //- its own normal.
        Vec3 mg(0, 0, 0);
        for (PetscInt k = 0; k < nd; ++k) mg += w.rhoU[k]*e[k];
        for (PetscInt k = nd; k < 3; ++k) mg[k] = 0;

        PackRecord rec;
        rec[0] = w.rho;
        rec[1] = mg.x; rec[2] = mg.y; rec[3] = mg.z;
        rec[4] = w.rhoE;
        //- CELL-CENTRE state of the owner cell (global momentum), used by the
        //- receiver for the face-normal (A1) derivative.
        rec[5] = tot[o].rho;
        rec[6] = tot[o].rhoU.x; rec[7] = tot[o].rhoU.y; rec[8] = tot[o].rhoU.z;
        rec[9] = tot[o].rhoE;
        const FaceTangentialGradient& faceTangentialGrad = tangentialGrad[f];
        const Vec3* gg[5] = { &faceTangentialGrad.rho, &faceTangentialGrad.T, &faceTangentialGrad.u0, &faceTangentialGrad.u1, &faceTangentialGrad.u2 };
        for (int gi = 0; gi < 5; ++gi)
        {
            rec[10 + 3*gi + 0] = gg[gi]->x;
            rec[10 + 3*gi + 1] = gg[gi]->y;
            rec[10 + 3*gi + 2] = gg[gi]->z;
        }
        //- Horizon weight and collision frequency of the owner cell.  The
        //- ghost copy cannot recompute them (its local face set is
        //- truncated), so the receiver must use these values in the flux.
        rec[25] = (cellEta != nullptr) ? (*cellEta)[o] : Real(0);
        rec[26] = (nu      != nullptr) ? (*nu)[o]      : Real(0);
        //- Horizon time of the owner cell for the WPD-II distance-weighted
        //- face closure.
        rec[27] = (horizonTime != nullptr) ? (*horizonTime)[o] : Real(0);
        //- Quiet-background mode of the owner cell (0 active, 1 quiet).
        rec[28] = (cellMode != nullptr)
            ? static_cast<Real>(static_cast<unsigned char>((*cellMode)[o]))
            : Real(0);
        rec[29] = mesh.cellVolume[o];
        const ConservedState bg = (backgroundState != nullptr
            && static_cast<std::size_t>(o) < backgroundState->size())
            ? (*backgroundState)[o] : ConservedState();
        rec[30] = bg.rho;
        rec[31] = bg.rhoU.x; rec[32] = bg.rhoU.y; rec[33] = bg.rhoU.z;
        rec[34] = bg.rhoE;

        recOfFace[f] = rec;
        hasRec[f] = 1;
    }

    std::vector<PetscInt> rmtRank(static_cast<std::size_t>(nf), -1);
    std::vector<std::vector<PetscInt>> sendList(static_cast<std::size_t>(nranks));
    std::vector<PetscInt> unknownSend;
    for (const PetscInt f : procFaces)
    {
        if (!hasRec[f]) continue;
        const PetscInt r = mesh.cellRemoteRank[mesh.faceNeighbor[f]];
        if (r >= 0 && r < nranks && r != static_cast<PetscInt>(PetscGlobalRank))
        {
            rmtRank[f] = r;
            sendList[static_cast<std::size_t>(r)].push_back(f);
        }
        else
        {
            unknownSend.push_back(f);
        }
    }

    std::vector<PetscInt> sendCount(static_cast<std::size_t>(nranks), 0);
    PetscInt nSend = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        sendCount[static_cast<std::size_t>(r)] =
            static_cast<PetscInt>(sendList[static_cast<std::size_t>(r)].size()
                                  + unknownSend.size());
        nSend += sendCount[static_cast<std::size_t>(r)];
    }
    std::vector<Real> sendBuf(static_cast<std::size_t>(nSend*payloadElements), 0.0);
    {
        PetscInt sPos = 0;
        auto append = [&](const PetscInt f)
        {
            Real* q = &sendBuf[static_cast<std::size_t>(sPos*payloadElements)];
            q[0] = mesh.faceCenter[f].x;
            q[1] = mesh.faceCenter[f].y;
            q[2] = mesh.faceCenter[f].z;
            for (PetscInt e2 = 0; e2 < recordElements; ++e2) q[3 + e2] = recOfFace[f][e2];
            ++sPos;
        };
        for (PetscInt r = 0; r < nranks; ++r)
        {
            if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
            for (const PetscInt f : sendList[static_cast<std::size_t>(r)])
            {
                append(f);
            }
            for (const PetscInt f : unknownSend) append(f);
        }
    }

    std::vector<PetscInt> recvCount(static_cast<std::size_t>(nranks), 0);
    PetscCallMPI(MPI_Alltoall
    (
        sendCount.data(), 1, MPIU_INT, recvCount.data(), 1, MPIU_INT,
        mesh.comm
    ));

    auto displs = [](const std::vector<PetscInt>& c, const PetscInt n,
                     const PetscInt el) -> std::vector<PetscInt>
    {
        std::vector<PetscInt> d(static_cast<std::size_t>(n), 0);
        for (PetscInt r = 1; r < n; ++r) d[r] = d[r - 1] + c[r - 1]*el;
        return d;
    };
    PetscInt nRecv = 0;
    for (PetscInt r = 0; r < nranks; ++r) nRecv += recvCount[r];

    const std::vector<PetscInt> sDisp = displs(sendCount, nranks, payloadElements);
    const std::vector<PetscInt> rDisp = displs(recvCount, nranks, payloadElements);
    std::vector<PetscInt> sendCountP(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountP(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountP[r] = sendCount[r]*payloadElements;
        recvCountP[r] = recvCount[r]*payloadElements;
    }
    std::vector<Real> rbuf(static_cast<std::size_t>(nRecv*payloadElements), 0.0);
    PetscCallMPI(MPI_Alltoallv
    (
        sendBuf.data(), sendCountP.data(), sDisp.data(), MPIU_REAL,
        rbuf.data(), recvCountP.data(), rDisp.data(), MPIU_REAL,
        mesh.comm
    ));

    std::vector<std::vector<PetscInt>> candByRank(static_cast<std::size_t>(nranks));
    std::vector<PetscInt> unknownCand;
    for (const PetscInt f : procFaces)
    {
        if (!hasRec[f]) continue;
        if (rmtRank[f] >= 0)
        {
            candByRank[static_cast<std::size_t>(rmtRank[f])].push_back(f);
        }
        else
        {
            unknownCand.push_back(f);
        }
    }

    PetscInt nMatched = 0, nIgnored = 0;
    PetscInt k = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        for (PetscInt j = 0; j < recvCount[r]; ++j, ++k)
        {
            const Real* q = &rbuf[static_cast<std::size_t>(k*payloadElements)];
            const Vec3 fc(q[0], q[1], q[2]);

            PetscInt best = -1;
            Real bestD = GREAT;
            auto scan = [&](const std::vector<PetscInt>& cand)
            {
                for (const PetscInt g : cand)
                {
                    const Real d = magSqr(mesh.faceCenter[g] - fc);
                    if (d < bestD) { bestD = d; best = g; }
                }
            };
            scan(candByRank[static_cast<std::size_t>(r)]);
            if (!unknownCand.empty()) scan(unknownCand);

            const Real tol = 1.0e-6*std::max(Real(1), mag(fc));
            if (best < 0 || std::sqrt(bestD) > tol || hasNeighborPack[best])
            {
                ++nIgnored;
                continue;
            }

            const PetscInt f = best;
            const Real* p = q + 3;
            FacePack neighborPack;
            neighborPack.totalState.rho  = p[0];
            neighborPack.totalState.rhoU = Vec3(p[1], p[2], p[3]);
            neighborPack.totalState.rhoE = p[4];
            neighborPack.cellState.rho  = p[5];
            neighborPack.cellState.rhoU = Vec3(p[6], p[7], p[8]);
            neighborPack.cellState.rhoE = p[9];
            neighborPack.tangentialGradient.rho = Vec3(p[10], p[11], p[12]);
            neighborPack.tangentialGradient.T   = Vec3(p[13], p[14], p[15]);
            neighborPack.tangentialGradient.u0  = Vec3(p[16], p[17], p[18]);
            neighborPack.tangentialGradient.u1  = Vec3(p[19], p[20], p[21]);
            neighborPack.tangentialGradient.u2  = Vec3(p[22], p[23], p[24]);
            neighborPack.cellEta = p[25];
            neighborPack.nu      = p[26];
            neighborPack.cellTemperature   = p[27];
            neighborPack.cellMode = static_cast<std::uint8_t>(
                static_cast<int>(p[28] + 0.5));
            neighborPack.cellVolume = p[29];
            neighborPack.backgroundState.rho  = p[30];
            neighborPack.backgroundState.rhoU = Vec3(p[31], p[32], p[33]);
            neighborPack.backgroundState.rhoE = p[34];
            neighborPacks[f] = neighborPack;
            hasNeighborPack[f] = 1;
            processorRank[f] = r;

            //- Both ranks average their own side with the exchanged side, so
            //- they build the identical face flux.
            averageTan(tangentialGrad[f], neighborPack.tangentialGradient);
            ++nMatched;
        }
    }

    PetscInt nNoPack = 0, nNoPackG = 0;
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::processor && !hasNeighborPack[f]) ++nNoPack;
    }
    PetscCallMPI(MPI_Allreduce
    (
        &nNoPack, &nNoPackG, 1, MPIU_INT, MPI_SUM, mesh.comm
    ));
    static bool warnedNoPack = false;
    if (nNoPackG > 0 && !warnedNoPack)
    {
        warnedNoPack = true;
        WARN
        (
            "[reconstruction] %d processor faces on %d ranks received no "
            "pack (local rank has %d); face flux will be skipped there",
            static_cast<int>(nNoPackG),
            static_cast<int>(PetscGlobalSize), static_cast<int>(nNoPack)
        );
    }

    LOG
    (
        2, "[reconstruction] face packs: sent=%d received=%d matched=%d ignored=%d "
        "noPack(local/global)=%d/%d",
        static_cast<int>(nSend), static_cast<int>(nRecv),
        static_cast<int>(nMatched), static_cast<int>(nIgnored),
        static_cast<int>(nNoPack), static_cast<int>(nNoPackG)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::exchangeFactor
(
    const std::vector<Real>& values,
    Real FacePack::*         member,
    const char*              what
)
{
    const PetscInt nf = mesh.nFaces;
    PetscCheck
    (
        static_cast<PetscInt>(values.size()) >= mesh.nCells, mesh.comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "exchangeFactor(%s): %d factors for %d cells", what,
        static_cast<int>(values.size()), static_cast<int>(mesh.nCells)
    );

    //- Default: no limiting.  update() has already matched the packs.
    for (FacePack& neighborPack : neighborPacks) (neighborPack.*member) = 1.0;

    PetscInt nranks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nranks));
    if (nranks == 1) return PETSC_SUCCESS;

    if (factorMapBuilt)
    {
        const PetscInt nSend = static_cast<PetscInt>(factorSendFaces.size());
        exFactorSend.resize(static_cast<std::size_t>(nSend));
        for (PetscInt i = 0; i < nSend; ++i)
        {
            exFactorSend[static_cast<std::size_t>(i)] =
                values[mesh.faceOwner[factorSendFaces[static_cast<std::size_t>(i)]]];
        }
        const PetscInt nRecv =
            static_cast<PetscInt>(factorRecvSlotToFace.size());
        exFactorRecv.resize(static_cast<std::size_t>(nRecv));
        PetscCallMPI(MPI_Alltoallv
        (
            exFactorSend.data(), factorSendCounts.data(), factorSDisp.data(), MPIU_REAL,
            exFactorRecv.data(), factorRecvCounts.data(), factorRDisp.data(), MPIU_REAL,
            mesh.comm
        ));
        for (PetscInt k = 0; k < nRecv; ++k)
        {
            const PetscInt g = factorRecvSlotToFace[static_cast<std::size_t>(k)];
            if (g >= 0) (neighborPacks[g].*member) = exFactorRecv[static_cast<std::size_t>(k)];
        }
        LOG
        (
            2, "[reconstruction] %s exchange: sent=%d received=%d matched=%d",
            what, static_cast<int>(nSend), static_cast<int>(nRecv),
            static_cast<int>(factorNMatched)
        );
        return PETSC_SUCCESS;
    }

    std::vector<PetscInt> procFaces;
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::processor) procFaces.push_back(f);
    }

    std::vector<Real> valOfFace(static_cast<std::size_t>(nf), 0.0);
    std::vector<std::vector<PetscInt>> sendList(static_cast<std::size_t>(nranks));
    std::vector<PetscInt> unknownSend;
    for (const PetscInt f : procFaces)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.isOwned(o) || mesh.faceNeighbor[f] < 0 || !hasNeighborPack[f]) continue;
        valOfFace[f] = values[o];
        PetscInt r = processorRank[f];
        if (r < 0) r = mesh.cellRemoteRank[mesh.faceNeighbor[f]];
        if (r >= 0 && r < nranks && r != static_cast<PetscInt>(PetscGlobalRank))
        {
            sendList[static_cast<std::size_t>(r)].push_back(f);
        }
        else
        {
            unknownSend.push_back(f);
        }
    }

    constexpr PetscInt payloadElements = 4;
    std::vector<PetscInt> sendCount(static_cast<std::size_t>(nranks), 0);
    PetscInt nSend = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        sendCount[r] =
            static_cast<PetscInt>(sendList[static_cast<std::size_t>(r)].size()
                                  + unknownSend.size());
        nSend += sendCount[r];
    }
    std::vector<Real> sendBuf(static_cast<std::size_t>(nSend*payloadElements), 0.0);
    {
        PetscInt sPos = 0;
        auto append = [&](const PetscInt f)
        {
            Real* q = &sendBuf[static_cast<std::size_t>(sPos*payloadElements)];
            q[0] = mesh.faceCenter[f].x;
            q[1] = mesh.faceCenter[f].y;
            q[2] = mesh.faceCenter[f].z;
            q[3] = valOfFace[f];
            factorSendFaces.push_back(f);
            ++sPos;
        };
        for (PetscInt r = 0; r < nranks; ++r)
        {
            if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
            for (const PetscInt f : sendList[static_cast<std::size_t>(r)]) append(f);
            for (const PetscInt f : unknownSend) append(f);
        }
    }

    std::vector<PetscInt> recvCount(static_cast<std::size_t>(nranks), 0);
    PetscCallMPI(MPI_Alltoall
    (
        sendCount.data(), 1, MPIU_INT, recvCount.data(), 1, MPIU_INT,
        mesh.comm
    ));

    auto displs = [](const std::vector<PetscInt>& c, const PetscInt n,
                     const PetscInt el) -> std::vector<PetscInt>
    {
        std::vector<PetscInt> d(static_cast<std::size_t>(n), 0);
        for (PetscInt r = 1; r < n; ++r) d[r] = d[r - 1] + c[r - 1]*el;
        return d;
    };

    PetscInt nRecv = 0;
    for (PetscInt r = 0; r < nranks; ++r) nRecv += recvCount[r];

    const std::vector<PetscInt> sDisp = displs(sendCount, nranks, payloadElements);
    const std::vector<PetscInt> rDisp = displs(recvCount, nranks, payloadElements);
    std::vector<PetscInt> sendCountP(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountP(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountP[r] = sendCount[r]*payloadElements;
        recvCountP[r] = recvCount[r]*payloadElements;
    }
    std::vector<Real> rbuf(static_cast<std::size_t>(nRecv*payloadElements), 0.0);
    PetscCallMPI(MPI_Alltoallv
    (
        sendBuf.data(), sendCountP.data(), sDisp.data(), MPIU_REAL,
        rbuf.data(), recvCountP.data(), rDisp.data(), MPIU_REAL,
        mesh.comm
    ));

    std::vector<std::vector<PetscInt>> candByRank(static_cast<std::size_t>(nranks));
    std::vector<PetscInt> unknownCand;
    for (const PetscInt f : procFaces)
    {
        if (!hasNeighborPack[f]) continue;
        const PetscInt r = processorRank[f];
        if (r >= 0 && r < nranks)
        {
            candByRank[static_cast<std::size_t>(r)].push_back(f);
        }
        else
        {
            unknownCand.push_back(f);
        }
    }

    PetscInt nMatched = 0;
    PetscInt k = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        for (PetscInt j = 0; j < recvCount[r]; ++j, ++k)
        {
            const Real* q = &rbuf[static_cast<std::size_t>(k*payloadElements)];
            const Vec3 fc(q[0], q[1], q[2]);

            PetscInt best = -1;
            Real bestD = GREAT;
            auto scan = [&](const std::vector<PetscInt>& cand)
            {
                for (const PetscInt g : cand)
                {
                    const Real d = magSqr(mesh.faceCenter[g] - fc);
                    if (d < bestD) { bestD = d; best = g; }
                }
            };
            scan(candByRank[static_cast<std::size_t>(r)]);
            if (!unknownCand.empty()) scan(unknownCand);

            const Real tol = 1.0e-6*std::max(Real(1), mag(fc));
            if (best < 0 || std::sqrt(bestD) > tol)
            {
                factorRecvSlotToFace.push_back(-1);
                continue;
            }

            (neighborPacks[best].*member) = q[3];
            factorRecvSlotToFace.push_back(best);
            ++nMatched;
        }
    }

    factorSendCounts = sendCount;
    factorRecvCounts = recvCount;
    factorSDisp = displs(sendCount, nranks, 1);
    factorRDisp = displs(recvCount, nranks, 1);
    factorNMatched = nMatched;
    factorMapBuilt = true;

    LOG
    (
        2, "[reconstruction] %s exchange: sent=%d received=%d matched=%d",
        what, static_cast<int>(nSend),
        static_cast<int>(nRecv), static_cast<int>(nMatched)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::exchangeTheta(const std::vector<Real>& theta)
{
    return exchangeFactor(theta, &FacePack::theta, "theta");
}

PetscErrorCode Reconstruction::exchangePositivity(const std::vector<Real>& pos)
{
    return exchangeFactor(pos, &FacePack::positivityFactor, "pos");
}

}
