#include "numerics/reconstruction.H"

#include "numerics/kineticModel.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace wpd
{

namespace
{


inline Real limitedSlope(const LimiterKind kind, const Real a, const Real b)
{
    if (kind == LimiterKind::none) return 0.5*(a + b);

    const Real sa = static_cast<Real>((a > 0) - (a < 0));
    const Real sb = static_cast<Real>((b > 0) - (b < 0));
    if (sa == 0 || sb == 0 || sa != sb) return 0;

    const Real aa = std::fabs(a);
    const Real bb = std::fabs(b);
    //- eps: avoids 0/0 at a = b = 0, no effect on a real slope.
    const Real eps = 1.0e-30;
    Real mag = 0;
    switch (kind)
    {
        case LimiterKind::vanLeer:
            //- Paper Eq.(64): 2|a||b|/(|a|+|b|).
            mag = 2.0*aa*bb/(aa + bb + eps);
            break;
        case LimiterKind::minmod:
            mag = std::min(aa, bb);
            break;
        case LimiterKind::mc:
            //- Sweby phi(r) = max(0, min(2r, (1+r)/2, 2)), r = b/a.
            mag = std::min(0.5*(aa + bb), 2.0*std::min(aa, bb));
            break;
        case LimiterKind::superbee:
            mag = std::max(std::min(2.0*aa, bb), std::min(aa, 2.0*bb));
            break;
        case LimiterKind::koren:
            //- phi(r) = max(0, min(2r, (1+2r)/3, 2)).
            mag = std::min(2.0*std::min(aa, bb), (aa + 2.0*bb)/3.0);
            break;
        case LimiterKind::vanAlbada:
            //- phi(r) = (r^2 + r)/(1 + r^2), smooth everywhere.
            mag = aa*bb*(aa + bb)/(aa*aa + bb*bb + eps);
            break;
        case LimiterKind::none:
            break;                                  //- handled above
    }
    return sa*mag;
}

//- Conserved-component accessor: 0 = rho, 1..nd = rho*u, nd+1 = rhoE.
inline Real compOf(const Cons& w, const int k, const PetscInt nd)
{
    if (k == 0) return w.rho;
    if (k <= nd) return w.rhoU[k - 1];
    return w.rhoE;
}

inline void averageTan
(
    FaceTanGrad&       a,
    const FaceTanGrad& b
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

    incOwner.assign(nf, ConsInc{});
    incNbr.assign(nf, ConsInc{});
    tanGrad.assign(nf, FaceTanGrad{});

    pRho.assign(nc, Real(0));
    pT.assign(nc, Real(0));
    pU0.assign(nc, Real(0));
    pU1.assign(nc, Real(0));
    pU2.assign(nc, Real(0));

    nbrPacks.assign(nf, FacePack{});
    hasNbr.assign(nf, 0);
    procRank.assign(nf, -1);
}

PetscErrorCode Reconstruction::update
(
    const std::vector<Cons>& tot,
    const std::vector<Real>* etaCell,
    const std::vector<Real>* nu,
    const std::vector<Real>* horizonTime,
    const std::vector<Real>* a0Cell
)
{
    PetscCall(computePrimitiveValues(tot));
    PetscCall(computeCellGradients());
    PetscCall(computeFaceIncrements(tot));
    PetscCall(computeTangentialGradients());
    PetscCall(exchangeFacePacks(tot, etaCell, nu, horizonTime, a0Cell));

    LOG
    (
        2, "[recon] update: %d cells, %d faces (limiter=%s)",
        static_cast<int>(mesh.nCells), static_cast<int>(mesh.nFaces),
        limiterName(limiter)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computePrimitiveValues
(
    const std::vector<Cons>& tot
)
{
    const PetscInt nc = mesh.nCells;
    for (PetscInt c = 0; c < nc; ++c)
    {
        const Cons& w = tot[c];
        Real rho = 0, T = 0, u0 = 0, u1 = 0, u2 = 0;
        Prim p;
        if (consToPrim(w, gas, p))
        {
            rho = p.rho;
            u0 = p.U.x;
            u1 = p.U.y;
            u2 = p.U.z;
            T = p.T;
        }
        pRho[c] = rho;
        pT[c]   = T;
        pU0[c]  = u0;
        pU1[c]  = u1;
        pU2[c]  = u2;
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computeCellGradients()
{
    const PetscInt nc = mesh.nCells;
    gRho.assign(static_cast<std::size_t>(nc), Vec3(0, 0, 0));
    gT.assign(static_cast<std::size_t>(nc), Vec3(0, 0, 0));
    gU0.assign(static_cast<std::size_t>(nc), Vec3(0, 0, 0));
    gU1.assign(static_cast<std::size_t>(nc), Vec3(0, 0, 0));
    gU2.assign(static_cast<std::size_t>(nc), Vec3(0, 0, 0));

    //- Solve the symmetric normal equations A g = b for a small system.
    auto solve = [](const Real a[3][3], const Real b[3], const int n,
                    Real out[3]) -> bool
    {
        Real m[3][4];
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < n; ++k) m[i][k] = a[i][k];
            m[i][n] = b[i];
        }
        Real scale = 0;
        for (int i = 0; i < n; ++i) scale += std::fabs(m[i][i]);
        if (!(scale > VSMALL_)) return false;

        for (int i = 0; i < n; ++i)
        {
            int piv = i;
            for (int r = i + 1; r < n; ++r)
            {
                if (std::fabs(m[r][i]) > std::fabs(m[piv][i])) piv = r;
            }
            if (std::fabs(m[piv][i]) <= 1.0e-10*scale) return false;
            if (piv != i)
            {
                for (int k = 0; k <= n; ++k) std::swap(m[i][k], m[piv][k]);
            }
            for (int r = 0; r < n; ++r)
            {
                if (r == i) continue;
                const Real f = m[r][i]/m[i][i];
                for (int k = 0; k <= n; ++k) m[r][k] -= f*m[i][k];
            }
        }
        for (int i = 0; i < 3; ++i) out[i] = 0;
        for (int i = 0; i < n; ++i) out[i] = m[i][n]/m[i][i];
        return true;
    };

    for (PetscInt c = 0; c < nc; ++c)
    {
        Real a[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
        Real bR[3] = {0, 0, 0}, bT[3] = {0, 0, 0};
        Real b0[3] = {0, 0, 0}, b1[3] = {0, 0, 0}, b2[3] = {0, 0, 0};

        PetscInt nUsed = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt j = 0; j < nf; ++j)
        {
            const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, j));
            if (nb < 0) continue;
            //- A vacuum-projected (empty) neighbour carries no smooth-field
            //- information: its all-zero state is a single-point outlier that
            //- tilts the whole LSQ plane and turns the reconstructed face
            //- states of the adjacent continuum cells into spurious beams
            //- whose half-space emission collapses (w22 wall-pressure audit).
            if (!(pRho[nb] > 0)) continue;

            const Vec3 d = mesh.cellCenter[nb] - mesh.cellCenter[c];
            const Real dx[3] = {d.x, d.y, (nd >= 3) ? d.z : Real(0)};
            const Real dr = pRho[nb] - pRho[c];
            const Real dt = pT[nb] - pT[c];
            const Real d0 = pU0[nb] - pU0[c];
            const Real d1 = pU1[nb] - pU1[c];
            const Real d2 = pU2[nb] - pU2[c];

            for (int i = 0; i < nd; ++i)
            {
                for (int k = 0; k < nd; ++k) a[i][k] += dx[i]*dx[k];
                bR[i] += dx[i]*dr;
                bT[i] += dx[i]*dt;
                b0[i] += dx[i]*d0;
                b1[i] += dx[i]*d1;
                b2[i] += dx[i]*d2;
            }
            ++nUsed;
        }

        if (nUsed < nd) continue;   //- not enough geometry: first order

        Real gr[3] = {0, 0, 0}, gt[3] = {0, 0, 0};
        Real g0[3] = {0, 0, 0}, g1[3] = {0, 0, 0}, g2[3] = {0, 0, 0};
        if (!solve(a, bR, nd, gr)) continue;
        if (!solve(a, bT, nd, gt)) continue;
        if (!solve(a, b0, nd, g0)) continue;
        if (!solve(a, b1, nd, g1)) continue;
        if (!solve(a, b2, nd, g2)) continue;

        gRho[c] = Vec3(gr[0], gr[1], gr[2]);
        gT[c]   = Vec3(gt[0], gt[1], gt[2]);
        gU0[c]  = Vec3(g0[0], g0[1], g0[2]);
        gU1[c]  = Vec3(g1[0], g1[1], g1[2]);
        gU2[c]  = Vec3(g2[0], g2[1], g2[2]);
    }
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::computeFaceIncrements
(
    const std::vector<Cons>& tot
)
{
    const PetscInt ncg = nd + 2;

    for (ConsInc& a : incOwner) a = ConsInc{};
    for (ConsInc& a : incNbr)   a = ConsInc{};

    auto comp = [this](const Cons& w, const int k)
    {
        return compOf(w, k, nd);
    };

    //- Cell/neighbour extrema, used only to clamp the one-sided boundary
    //- extrapolation (an internal face is already limited by VL itself).
    std::vector<char> bndCell(static_cast<std::size_t>(mesh.nCells), 0);
    bool anyBoundary = false;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        if (mesh.faceNeighbor[f] < 0)
        {
            bndCell[o] = 1;
            anyBoundary = true;
        }
    }
    std::vector<ConsInc> lo, hi;
    if (anyBoundary)
    {
        lo.assign(static_cast<std::size_t>(mesh.nCells), ConsInc{});
        hi.assign(static_cast<std::size_t>(mesh.nCells), ConsInc{});
        for (PetscInt c = 0; c < mesh.nCells; ++c)
        {
            if (!bndCell[c]) continue;
            for (PetscInt k = 0; k < ncg; ++k)
            {
                lo[c][k] = hi[c][k] = comp(tot[c], k);
            }
            const PetscInt nf = mesh.faceCount(c);
            for (PetscInt j = 0; j < nf; ++j)
            {
                const PetscInt nb = mesh.otherCell(c, mesh.faceAt(c, j));
                if (nb < 0) continue;
                for (PetscInt k = 0; k < ncg; ++k)
                {
                    const Real v = comp(tot[nb], k);
                    lo[c][k] = std::min(lo[c][k], v);
                    hi[c][k] = std::max(hi[c][k], v);
                }
            }
        }
    }

    //- LSQ one-sided slope for ALL faces (internal and boundary): the cell's
    //- LSQ gradient of the conserved component projected on the centre
    //- distance (boundary: centre-to-face-point).  For a linear field the
    //- projection equals the centre jump exactly on ANY cell shape, so the
    //- reconstructed face state is linear-exact.  The older opposite-neighbour
    //- difference is not linear-exact: on triangles its "opposite" neighbour
    //- sits at +-60 degrees, and the van Leer harmonic mean then biases the
    //- face state by O(30-50%) of the jump, which feeds a mesh-structured
    //- face-pressure error into the A0 equilibrium flux.  The limiter still
    //- compares against bJump, so no new extrema appear; cells without a
    //- usable LSQ gradient keep slope 0 (first order).
    auto gConsDot = [&](const PetscInt c, const int k, const Vec3& d) -> Real
    {
        const Real cv = 0.5*static_cast<Real>(gas.nDOF)*gas.R;
        Vec3 g(0, 0, 0);
        if (k == 0)
        {
            g = gRho[c];
        }
        else if (k <= nd)
        {
            const Real uk = (k == 1) ? pU0[c] : ((k == 2) ? pU1[c] : pU2[c]);
            const Vec3& gk = (k == 1) ? gU0[c] : ((k == 2) ? gU1[c] : gU2[c]);
            g = uk*gRho[c] + pRho[c]*gk;
        }
        else
        {
            const Real U2 = pU0[c]*pU0[c] + pU1[c]*pU1[c]
                          + ((nd >= 3) ? pU2[c]*pU2[c] : Real(0));
            Vec3 uDotG = pU0[c]*gU0[c] + pU1[c]*gU1[c];
            if (nd >= 3) uDotG += pU2[c]*gU2[c];
            g = (0.5*U2 + cv*pT[c])*gRho[c] + pRho[c]*uDotG
              + pRho[c]*cv*gT[c];
        }
        return g & d;
    };

    PetscInt nInternal = 0, nBoundary = 0;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o  = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt nb = mesh.faceNeighbor[f];

        if (nb >= 0)
        {
            const Vec3 xo = mesh.cellCenter[o];
            const Vec3 xn = mesh.cellCenter[nb];
            const Vec3 dO = xn - xo;
            const Vec3 dN = xo - xn;
            const bool internalOwned =
                mesh.owned(nb) && mesh.faceKind[f] == FaceKind::internal;

            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Real bJump = comp(tot[nb], k) - comp(tot[o], k);
                const Real aO = gConsDot(o, k, dO);
                Real incO = 0.5*limitedSlope(limiter, aO, bJump);
                //- The face value must stay between the two cell states.  The
                //- LSQ stencil can contain a vacuum-projected (empty) cell
                //- whose all-zero state tilts the gradient far beyond the
                //- cell-pair range; van Leer alone then lets the reconstructed
                //- face state become a spurious beam (normal velocity opposite
                //- to the cell average), whose half-space emission collapses
                //- and kills the pressure feedback (w22 wall-pressure audit).
                const Real loO = std::min(Real(0), bJump);
                const Real hiO = std::max(Real(0), bJump);
                incOwner[f][k] = std::min(std::max(incO, loO), hiO);

                if (internalOwned)
                {
                    const Real aN = gConsDot(nb, k, dN);
                    Real incN = 0.5*limitedSlope(limiter, aN, -bJump);
                    const Real loN = std::min(Real(0), -bJump);
                    const Real hiN = std::max(Real(0), -bJump);
                    incNbr[f][k] = std::min(std::max(incN, loN), hiN);
                }
            }
            ++nInternal;
        }
        else
        {
            //- Boundary face state: the owning cell's LSQ gradient projected
            //- onto the centre-to-face distance, clamped to the cell extrema.
            //- For a linear field the projection reproduces the exact value at
            //- the face point on ANY cell shape (same argument as the internal
            //- branch), so no opposite-neighbour +-60-degree bias or
            //- first-order fallback enters the wall state.
            const Vec3 dFace = mesh.faceCenter[f] - mesh.cellCenter[o];
            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Real phiC = comp(tot[o], k);
                const Real slope = gConsDot(o, k, dFace);
                Real val = phiC + limitedSlope(limiter, slope, slope);
                val = std::min(std::max(val, lo[o][k]), hi[o][k]);
                incOwner[f][k] = val - phiC;
            }
            ++nBoundary;
        }
    }

    LOG
    (
        2, "[recon] limiter=%s: %d internal, %d boundary faces",
        limiterName(limiter),
        static_cast<int>(nInternal), static_cast<int>(nBoundary)
    );
    return PETSC_SUCCESS;
}

Reconstruction::DirStencil Reconstruction::dirStencil
(
    const PetscInt cell,
    const Vec3&    t
) const
{
    //- Eq.(64) along a unit direction t: the two neighbours most aligned with
    //- +t and -t supply (phi_+ - phi_c) and (phi_c - phi_-).
    DirStencil s;
    Real bestP = -GREAT_, bestN = GREAT_;

    const PetscInt nf = mesh.faceCount(cell);
    for (PetscInt j = 0; j < nf; ++j)
    {
        const PetscInt nb = mesh.otherCell(cell, mesh.faceAt(cell, j));
        if (nb < 0) continue;
        //- Skip vacuum neighbours: they carry no continuum slope information.
        if (!(pRho[nb] > 0)) continue;
        const Vec3 dx = mesh.cellCenter[nb] - mesh.cellCenter[cell];
        const Real L = mag(dx);
        if (!(L > VSMALL_)) continue;
        const Real proj = (dx & t)/L;
        if (proj > bestP) { bestP = proj; s.jP = nb; s.lP = L; }
        if (proj < bestN) { bestN = proj; s.jN = nb; s.lN = L; }
    }

    //- No neighbour at all (isolated cell): no slope information.
    if (s.jP < 0 || s.jN < 0) return s;

    const bool hasP = (bestP >= 0.2) && (s.lP > VSMALL_);
    const bool hasN = (bestN <= -0.2) && (s.lN > VSMALL_);

    if (hasP && hasN)
    {
        s.dRef  = 0.5*(s.lP + s.lN);
        s.valid = true;
        return s;
    }

    //- Exactly one side has a neighbour aligned with the direction: use the
    //- one-sided difference instead of an identically zero slope.  This is
    //- the wall-adjacent cell, whose outward normal direction has no
    //- neighbour; without it the reconstructed normal derivative at a wall
    //- is zero by construction.  There is no pair to limit, so the one-sided
    //- difference is used unmodified and the symmetric case above is
    //- unchanged.
    if (hasP)
    {
        s.dRef       = s.lP;
        s.oneSided   = true;
        s.positiveSide = true;
        s.valid      = true;
        return s;
    }
    if (hasN)
    {
        s.dRef       = s.lN;
        s.oneSided   = true;
        s.positiveSide = false;
        s.valid      = true;
        return s;
    }

    //- Neighbours exist but none is aligned with the direction (corner cell,
    //- homogeneous direction, very skewed mesh): the slope stays zero.
    return s;
}

Real Reconstruction::slopeFromStencil
(
    const std::vector<Real>& phi,
    const PetscInt           cell,
    const DirStencil&        s
) const
{
    if (!s.valid) return 0;
    if (s.oneSided)
    {
        //- One-sided difference along the unit direction t.
        return s.positiveSide
            ? (phi[s.jP] - phi[cell])/s.lP
            : (phi[cell] - phi[s.jN])/s.lN;
    }
    const Real a = (phi[cell] - phi[s.jN])*(s.dRef/s.lN);
    const Real b = (phi[s.jP] - phi[cell])*(s.dRef/s.lP);
    return limitedSlope(limiter, a, b)/s.dRef;
}

Real Reconstruction::directionalSlope
(
    const std::vector<Real>& phi,
    const PetscInt           c,
    const Vec3&              t
) const
{
    return slopeFromStencil(phi, c, dirStencil(c, t));
}

CellGrad Reconstruction::cellGradient(const PetscInt c) const
{
    CellGrad g;
    for (PetscInt d = 0; d < nd; ++d)
    {
        Vec3 t(0, 0, 0);
        t[d] = 1.0;

        const DirStencil s = dirStencil(c, t);
        if (!s.valid) continue;

        g.rho[d] = slopeFromStencil(pRho, c, s);
        g.T[d]   = slopeFromStencil(pT,   c, s);
        g.u0[d]  = slopeFromStencil(pU0,  c, s);
        g.u1[d]  = slopeFromStencil(pU1,  c, s);
        g.u2[d]  = slopeFromStencil(pU2,  c, s);
    }
    return g;
}

FaceTanGrad Reconstruction::sideTangentialGrad
(
    const PetscInt cell,
    const Vec3     e[3]
) const
{
    FaceTanGrad g;

    //- The tangential derivative is the least-squares cell gradient projected
    //- on the tangential direction: exact for a linear field on any convex
    //- cell, so a uniform flow gives exactly zero.  The former direction-pair
    //- stencil was under-determined on a triangle.
    g.rho = (gRho[cell] & e[1])*e[1];
    g.T   = (gT[cell]   & e[1])*e[1];
    g.u0  = (gU0[cell]  & e[1])*e[1];
    g.u1  = (gU1[cell]  & e[1])*e[1];
    g.u2  = (gU2[cell]  & e[1])*e[1];

    if (nd >= 3)
    {
        g.rho += (gRho[cell] & e[2])*e[2];
        g.T   += (gT[cell]   & e[2])*e[2];
        g.u0  += (gU0[cell]  & e[2])*e[2];
        g.u1  += (gU1[cell]  & e[2])*e[2];
        g.u2  += (gU2[cell]  & e[2])*e[2];
    }
    return g;
}

PetscErrorCode Reconstruction::computeTangentialGradients()
{
    const Vec3 planeNormal(0, 0, 1);
    PetscInt nFaces = 0;
    for (PetscInt f = 0; f < mesh.nFaces; ++f)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, planeNormal, e);

        FaceTanGrad g = sideTangentialGrad(o, e);
        const PetscInt nb = mesh.faceNeighbor[f];
        if (mesh.faceKind[f] == FaceKind::internal && nb >= 0
            && mesh.owned(nb))
        {
            averageTan(g, sideTangentialGrad(nb, e));
        }
        tanGrad[f] = g;
        ++nFaces;
    }
    LOG
    (
        2, "[recon] reconstructed tangential slopes: %d faces",
        static_cast<int>(nFaces)
    );
    return PETSC_SUCCESS;
}

Cons Reconstruction::faceState
(
    const std::vector<Cons>&   tot,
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
        Cons w0;
        w0.rho  = tot[cell].rho;
        w0.rhoE = tot[cell].rhoE;
        for (PetscInt k = 0; k < nd; ++k) w0.rhoU[k] = tot[cell].rhoU & e[k];
        return w0;
    };

    Prim cellPrim;
    if (!consToPrim(tot[cell], gas, cellPrim)) return firstOrder();

    const ConsInc& a = owner ? incOwner[face] : incNbr[face];
    Cons w;
    w.rho  = tot[cell].rho  + a[0];
    w.rhoE = tot[cell].rhoE + a[1 + nd];

    Vec3 m = tot[cell].rhoU;
    for (PetscInt k = 0; k < nd; ++k) m[k] += a[1 + k];
    for (PetscInt k = 0; k < nd; ++k) w.rhoU[k] = m & e[k];

    //- A linear reconstruction is not positivity preserving: when it leaves
    //- a non-realizable face state, that side is dropped to first order
    //- instead of being repaired with a temperature/energy floor.
    const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
    if (!std::isfinite(w.rho) || !std::isfinite(w.rhoE)
        || !(w.rho > 0) || !(eInt > 0) || !std::isfinite(eInt))
    {
        return firstOrder();
    }
    return w;
}

PetscErrorCode Reconstruction::exchangeFacePacks
(
    const std::vector<Cons>& tot,
    const std::vector<Real>* etaCell,
    const std::vector<Real>* nu,
    const std::vector<Real>* horizonTime,
    const std::vector<Real>* a0Cell
)
{
    const PetscInt nf = mesh.nFaces;
    nbrPacks.assign(nf, FacePack{});
    hasNbr.assign(nf, 0);
    procRank.assign(nf, -1);

    PetscInt nranks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nranks));
    if (nranks == 1) return PETSC_SUCCESS;

    std::vector<PetscInt> procFaces;
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::processor) procFaces.push_back(f);
    }

    constexpr PetscInt recEl     = 29;
    constexpr PetscInt payloadEl = recEl + 3;
    using PackRec = std::array<Real, recEl>;

    std::vector<PackRec> recOfFace(static_cast<std::size_t>(nf));
    std::vector<char>    hasRec(static_cast<std::size_t>(nf), 0);

    for (const PetscInt f : procFaces)
    {
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        const PetscInt ghost = mesh.faceNeighbor[f];
        if (ghost < 0) continue;

        Vec3 e[3];
        faceFrame(mesh.faceNormal[f], nd, Vec3(0, 0, 1), e);
        Cons w = faceState(tot, true, o, f, e);

        //- Store in the GLOBAL momentum frame: the receiver's face frame has
        //- its own normal.
        Vec3 mg(0, 0, 0);
        for (PetscInt k = 0; k < nd; ++k) mg += w.rhoU[k]*e[k];
        for (PetscInt k = nd; k < 3; ++k) mg[k] = 0;

        PackRec rec;
        rec[0] = w.rho;
        rec[1] = mg.x; rec[2] = mg.y; rec[3] = mg.z;
        rec[4] = w.rhoE;
        //- CELL-CENTRE state of the owner cell (global momentum), used by the
        //- receiver for the face-normal (A1) derivative.
        rec[5] = tot[o].rho;
        rec[6] = tot[o].rhoU.x; rec[7] = tot[o].rhoU.y; rec[8] = tot[o].rhoU.z;
        rec[9] = tot[o].rhoE;
        const FaceTanGrad& tg = tanGrad[f];
        const Vec3* gg[5] = { &tg.rho, &tg.T, &tg.u0, &tg.u1, &tg.u2 };
        for (int gi = 0; gi < 5; ++gi)
        {
            rec[10 + 3*gi + 0] = gg[gi]->x;
            rec[10 + 3*gi + 1] = gg[gi]->y;
            rec[10 + 3*gi + 2] = gg[gi]->z;
        }
        //- Horizon weight and collision frequency of the owner cell.  The
        //- ghost copy cannot recompute them (its local face set is
        //- truncated), so the receiver must use these values in the flux.
        rec[25] = (etaCell != nullptr) ? (*etaCell)[o] : Real(0);
        rec[26] = (nu      != nullptr) ? (*nu)[o]      : Real(0);
        //- Horizon time and wave share A0 of the owner cell: the paper face
        //- closure (eta_ij = T_ij*nu_ij) and the wave-projection inputs.
        rec[27] = (horizonTime != nullptr) ? (*horizonTime)[o] : Real(0);
        rec[28] = (a0Cell      != nullptr) ? (*a0Cell)[o]      : Real(1);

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
    std::vector<Real> sendBuf(static_cast<std::size_t>(nSend*payloadEl), 0.0);
    {
        PetscInt sPos = 0;
        auto append = [&](const PetscInt f)
        {
            Real* q = &sendBuf[static_cast<std::size_t>(sPos*payloadEl)];
            q[0] = mesh.faceCenter[f].x;
            q[1] = mesh.faceCenter[f].y;
            q[2] = mesh.faceCenter[f].z;
            for (PetscInt e2 = 0; e2 < recEl; ++e2) q[3 + e2] = recOfFace[f][e2];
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

    const std::vector<PetscInt> sDisp = displs(sendCount, nranks, payloadEl);
    const std::vector<PetscInt> rDisp = displs(recvCount, nranks, payloadEl);
    std::vector<PetscInt> sendCountP(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountP(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountP[r] = sendCount[r]*payloadEl;
        recvCountP[r] = recvCount[r]*payloadEl;
    }
    std::vector<Real> rbuf(static_cast<std::size_t>(nRecv*payloadEl), 0.0);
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
            const Real* q = &rbuf[static_cast<std::size_t>(k*payloadEl)];
            const Vec3 fc(q[0], q[1], q[2]);

            PetscInt best = -1;
            Real bestD = GREAT_;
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
            if (best < 0 || std::sqrt(bestD) > tol || hasNbr[best])
            {
                ++nIgnored;
                continue;
            }

            const PetscInt f = best;
            const Real* p = q + 3;
            FacePack pk;
            pk.tot.rho  = p[0];
            pk.tot.rhoU = Vec3(p[1], p[2], p[3]);
            pk.tot.rhoE = p[4];
            pk.cell.rho  = p[5];
            pk.cell.rhoU = Vec3(p[6], p[7], p[8]);
            pk.cell.rhoE = p[9];
            pk.tan.rho = Vec3(p[10], p[11], p[12]);
            pk.tan.T   = Vec3(p[13], p[14], p[15]);
            pk.tan.u0  = Vec3(p[16], p[17], p[18]);
            pk.tan.u1  = Vec3(p[19], p[20], p[21]);
            pk.tan.u2  = Vec3(p[22], p[23], p[24]);
            pk.etaCell = p[25];
            pk.nu      = p[26];
            pk.Tcell   = p[27];
            pk.a0Cell  = p[28];
            nbrPacks[f] = pk;
            hasNbr[f] = 1;
            procRank[f] = r;

            //- Both ranks average their own side with the exchanged side, so
            //- they build the identical face flux.
            averageTan(tanGrad[f], pk.tan);
            ++nMatched;
        }
    }

    PetscInt nNoPack = 0, nNoPackG = 0;
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] == FaceKind::processor && !hasNbr[f]) ++nNoPack;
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
            "[recon] %d processor faces on %d ranks received no "
            "pack (local rank has %d); face flux will be skipped there",
            static_cast<int>(nNoPackG),
            static_cast<int>(PetscGlobalSize), static_cast<int>(nNoPack)
        );
    }

    LOG
    (
        2, "[recon] face packs: sent=%d received=%d matched=%d ignored=%d "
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
    for (FacePack& pk : nbrPacks) (pk.*member) = 1.0;

    PetscInt nranks = 1;
    PetscCallMPI(MPI_Comm_size(mesh.comm, &nranks));
    if (nranks == 1) return PETSC_SUCCESS;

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
        if (!mesh.owned(o) || mesh.faceNeighbor[f] < 0 || !hasNbr[f]) continue;
        valOfFace[f] = values[o];
        PetscInt r = procRank[f];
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

    constexpr PetscInt payloadEl = 4;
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
    std::vector<Real> sendBuf(static_cast<std::size_t>(nSend*payloadEl), 0.0);
    {
        PetscInt sPos = 0;
        auto append = [&](const PetscInt f)
        {
            Real* q = &sendBuf[static_cast<std::size_t>(sPos*payloadEl)];
            q[0] = mesh.faceCenter[f].x;
            q[1] = mesh.faceCenter[f].y;
            q[2] = mesh.faceCenter[f].z;
            q[3] = valOfFace[f];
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

    const std::vector<PetscInt> sDisp = displs(sendCount, nranks, payloadEl);
    const std::vector<PetscInt> rDisp = displs(recvCount, nranks, payloadEl);
    std::vector<PetscInt> sendCountP(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountP(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountP[r] = sendCount[r]*payloadEl;
        recvCountP[r] = recvCount[r]*payloadEl;
    }
    std::vector<Real> rbuf(static_cast<std::size_t>(nRecv*payloadEl), 0.0);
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
        if (!hasNbr[f]) continue;
        const PetscInt r = procRank[f];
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
            const Real* q = &rbuf[static_cast<std::size_t>(k*payloadEl)];
            const Vec3 fc(q[0], q[1], q[2]);

            PetscInt best = -1;
            Real bestD = GREAT_;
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
            if (best < 0 || std::sqrt(bestD) > tol) continue;

            (nbrPacks[best].*member) = q[3];
            ++nMatched;
        }
    }

    LOG
    (
        2, "[recon] %s exchange: sent=%d received=%d matched=%d",
        what, static_cast<int>(nSend),
        static_cast<int>(nRecv), static_cast<int>(nMatched)
    );
    return PETSC_SUCCESS;
}

PetscErrorCode Reconstruction::exchangeTheta(const std::vector<Real>& theta)
{
    return exchangeFactor(theta, &FacePack::theta, "theta");
}

PetscErrorCode Reconstruction::exchangePos(const std::vector<Real>& pos)
{
    return exchangeFactor(pos, &FacePack::pos, "pos");
}

}
