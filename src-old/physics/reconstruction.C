#include "physics/reconstruction.H"

#include "physics/kineticModel.H"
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
    const std::vector<Real>* eta,
    const std::vector<Real>* nu
)
{
    PetscCall(computePrimitiveValues(tot));
    PetscCall(computeFaceIncrements(tot));
    PetscCall(computeTangentialGradients());
    PetscCall(exchangeFacePacks(tot, eta, nu));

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
        if (w.rho > rhoFloorFlux)
        {
            rho = w.rho;
            u0 = w.rhoU.x/w.rho;
            u1 = w.rhoU.y/w.rho;
            u2 = w.rhoU.z/w.rho;
            const Real eInt = w.rhoE - 0.5*magSqr(w.rhoU)/w.rho;
            T = (eInt > 0)
              ? 2.0*eInt/(static_cast<Real>(gas.nDOF)*w.rho*gas.R)
              : Real(0);
        }
        pRho[c] = rho;
        pT[c]   = T;
        pU0[c]  = u0;
        pU1[c]  = u1;
        pU2[c]  = u2;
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
    std::vector<ConsInc> lo(static_cast<std::size_t>(mesh.nCells));
    std::vector<ConsInc> hi(static_cast<std::size_t>(mesh.nCells));
    for (PetscInt c = 0; c < mesh.nCells; ++c)
    {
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

    auto upwindDifference = [&](const PetscInt c, const PetscInt targetFace,
                                const Vec3& dvec, const int k) -> Real
    {
        const Real dlen = mag(dvec);
        if (!(dlen > VSMALL_)) return 0;

        Real bestDot = GREAT_;
        PetscInt bestNb = -1;
        Real bestLen = 0;
        const PetscInt nf = mesh.faceCount(c);
        for (PetscInt j = 0; j < nf; ++j)
        {
            const PetscInt fk = mesh.faceAt(c, j);
            if (fk == targetFace) continue;
            const PetscInt on = mesh.otherCell(c, fk);
            if (on < 0) continue;
            const Vec3 dir = mesh.cellCenter[on] - mesh.cellCenter[c];
            const Real L = mag(dir);
            if (!(L > VSMALL_)) continue;
            const Real dot = (dir & dvec)/(L*dlen);
            if (dot < bestDot) { bestDot = dot; bestNb = on; bestLen = L; }
        }

        //- No genuinely opposite neighbour (corner cell, highly skewed mesh):
        //- leave the slope at zero, i.e. first order on that side.
        if (bestNb < 0 || bestDot > -0.2) return 0;

        return (comp(tot[c], k) - comp(tot[bestNb], k))*(dlen/bestLen);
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
            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Real bJump = comp(tot[nb], k) - comp(tot[o], k);
                const Real aO = upwindDifference(o, f, dO, k);
                incOwner[f][k] = 0.5*limitedSlope(limiter, aO, bJump);

                if (mesh.owned(nb) && mesh.faceKind[f] == FaceKind::internal)
                {
                    const Real aN = upwindDifference(nb, f, dN, k);
                    incNbr[f][k] = 0.5*limitedSlope(limiter, aN, -bJump);
                }
            }
            ++nInternal;
        }
        else
        {
            const Vec3 dFace = mesh.faceCenter[f] - mesh.cellCenter[o];
            for (PetscInt k = 0; k < ncg; ++k)
            {
                const Real phiC = comp(tot[o], k);
                const Real slope = upwindDifference(o, f, dFace, k);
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

    //- One neighbour scan per direction serves all five primitive fields.
    const DirStencil s1 = dirStencil(cell, e[1]);
    g.rho = slopeFromStencil(pRho, cell, s1)*e[1];
    g.T   = slopeFromStencil(pT,   cell, s1)*e[1];
    g.u0  = slopeFromStencil(pU0,  cell, s1)*e[1];
    g.u1  = slopeFromStencil(pU1,  cell, s1)*e[1];
    g.u2  = slopeFromStencil(pU2,  cell, s1)*e[1];

    if (nd >= 3)
    {
        const DirStencil s2 = dirStencil(cell, e[2]);
        g.rho += slopeFromStencil(pRho, cell, s2)*e[2];
        g.T   += slopeFromStencil(pT,   cell, s2)*e[2];
        g.u0  += slopeFromStencil(pU0,  cell, s2)*e[2];
        g.u1  += slopeFromStencil(pU1,  cell, s2)*e[2];
        g.u2  += slopeFromStencil(pU2,  cell, s2)*e[2];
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

    if (!(tot[cell].rho > rhoFloorFlux)) return firstOrder();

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
    const std::vector<Real>* eta,
    const std::vector<Real>* nu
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

    //- face state (5) + cell-centre state (5) + tangential gradient (5
    //- vectors) + owner eta/nu (2) = 27 reals per face.
    constexpr PetscInt payloadEl = 27;
    using PackRec = std::array<Real, payloadEl>;
    std::vector<Vec3>    sendCent;
    std::vector<PackRec> sendRec;
    sendCent.reserve(static_cast<std::size_t>(nf));
    sendRec.reserve(static_cast<std::size_t>(nf));

    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::processor) continue;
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
        rec[25] = (eta != nullptr) ? (*eta)[o] : Real(0);
        rec[26] = (nu  != nullptr) ? (*nu)[o]  : Real(0);

        sendCent.push_back(mesh.faceCenter[f]);
        sendRec.push_back(rec);
    }

    const PetscInt nSendFaces = static_cast<PetscInt>(sendCent.size());
    const PetscInt nSend =
        nSendFaces*static_cast<PetscInt>(nranks - 1);
    std::vector<PetscInt> sendCount(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCount(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        sendCount[r] = nSendFaces;
    }
    std::vector<Real> payload(static_cast<std::size_t>(nSend*payloadEl), 0.0);
    std::vector<Real> cent(static_cast<std::size_t>(nSend*3), 0.0);
    PetscInt sPos = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        for (PetscInt i = 0; i < nSendFaces; ++i)
        {
            cent[static_cast<std::size_t>(3*sPos + 0)] = sendCent[i].x;
            cent[static_cast<std::size_t>(3*sPos + 1)] = sendCent[i].y;
            cent[static_cast<std::size_t>(3*sPos + 2)] = sendCent[i].z;
            for (PetscInt e2 = 0; e2 < payloadEl; ++e2)
            {
                payload[static_cast<std::size_t>(sPos*payloadEl + e2)] =
                    sendRec[i][e2];
            }
            ++sPos;
        }
    }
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

    //- Centroid exchange (3 Reals per face).
    const std::vector<PetscInt> sDispC = displs(sendCount, nranks, 3);
    const std::vector<PetscInt> rDispC = displs(recvCount, nranks, 3);
    std::vector<PetscInt> sendCountC(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountC(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountC[r] = 3*sendCount[r];
        recvCountC[r] = 3*recvCount[r];
    }
    std::vector<Real> rcent(static_cast<std::size_t>(nRecv*3), 0.0);
    PetscCallMPI(MPI_Alltoallv
    (
        cent.data(), sendCountC.data(), sDispC.data(), MPIU_REAL,
        rcent.data(), recvCountC.data(), rDispC.data(), MPIU_REAL,
        mesh.comm
    ));

    //- MPI counts are in ELEMENTS: one face carries payloadEl Reals.
    const std::vector<PetscInt> sDispP = displs(sendCount, nranks, payloadEl);
    const std::vector<PetscInt> rDispP = displs(recvCount, nranks, payloadEl);
    std::vector<PetscInt> sendCountP(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountP(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountP[r] = sendCount[r]*payloadEl;
        recvCountP[r] = recvCount[r]*payloadEl;
    }
    std::vector<Real> rpay(static_cast<std::size_t>(nRecv*payloadEl), 0.0);
    PetscCallMPI(MPI_Alltoallv
    (
        payload.data(), sendCountP.data(), sDispP.data(), MPIU_REAL,
        rpay.data(), recvCountP.data(), rDispP.data(), MPIU_REAL,
        mesh.comm
    ));

    PetscInt nMatched = 0, nIgnored = 0;
    PetscInt k = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        for (PetscInt j = 0; j < recvCount[r]; ++j, ++k)
        {
            const Vec3 fc(rcent[static_cast<std::size_t>(3*k)],
                          rcent[static_cast<std::size_t>(3*k + 1)],
                          rcent[static_cast<std::size_t>(3*k + 2)]);

            PetscInt best = -1;
            Real bestD = GREAT_;
            for (const PetscInt g : procFaces)
            {
                const Real d = magSqr(mesh.faceCenter[g] - fc);
                if (d < bestD) { bestD = d; best = g; }
            }
            const Real tol = 1.0e-6*std::max(Real(1), mag(fc));
            if (best < 0 || std::sqrt(bestD) > tol || hasNbr[best])
            {
                //- Broadcast pack that does not belong to this rank's part of
                //- the interface (or a duplicate): ignore it.
                ++nIgnored;
                continue;
            }

            const PetscInt f = best;
            const Real* q = &rpay[static_cast<std::size_t>(k*payloadEl)];
            FacePack pk;
            pk.tot.rho  = q[0];
            pk.tot.rhoU = Vec3(q[1], q[2], q[3]);
            pk.tot.rhoE = q[4];
            pk.cell.rho  = q[5];
            pk.cell.rhoU = Vec3(q[6], q[7], q[8]);
            pk.cell.rhoE = q[9];
            pk.tan.rho = Vec3(q[10], q[11], q[12]);
            pk.tan.T   = Vec3(q[13], q[14], q[15]);
            pk.tan.u0  = Vec3(q[16], q[17], q[18]);
            pk.tan.u1  = Vec3(q[19], q[20], q[21]);
            pk.tan.u2  = Vec3(q[22], q[23], q[24]);
            pk.eta = q[25];
            pk.nu  = q[26];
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

    std::vector<Vec3> sendCent;
    std::vector<Real> sendVal;
    sendCent.reserve(static_cast<std::size_t>(nf));
    sendVal.reserve(static_cast<std::size_t>(nf));
    for (PetscInt f = 0; f < nf; ++f)
    {
        if (mesh.faceKind[f] != FaceKind::processor) continue;
        const PetscInt o = mesh.faceOwner[f];
        if (!mesh.owned(o)) continue;
        if (mesh.faceNeighbor[f] < 0) continue;
        sendCent.push_back(mesh.faceCenter[f]);
        sendVal.push_back(values[o]);
    }

    const PetscInt nSendFaces = static_cast<PetscInt>(sendCent.size());
    std::vector<PetscInt> sendCount(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCount(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        sendCount[r] = nSendFaces;
    }

    std::vector<Real> cent;
    std::vector<Real> val;
    cent.reserve(static_cast<std::size_t>(3*nSendFaces*(nranks - 1)));
    val.reserve(static_cast<std::size_t>(nSendFaces*(nranks - 1)));
    for (PetscInt r = 0; r < nranks; ++r)
    {
        if (r == static_cast<PetscInt>(PetscGlobalRank)) continue;
        for (PetscInt i = 0; i < nSendFaces; ++i)
        {
            cent.push_back(sendCent[i].x);
            cent.push_back(sendCent[i].y);
            cent.push_back(sendCent[i].z);
            val.push_back(sendVal[i]);
        }
    }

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

    const std::vector<PetscInt> sDispC = displs(sendCount, nranks, 3);
    const std::vector<PetscInt> rDispC = displs(recvCount, nranks, 3);
    std::vector<PetscInt> sendCountC(static_cast<std::size_t>(nranks), 0);
    std::vector<PetscInt> recvCountC(static_cast<std::size_t>(nranks), 0);
    for (PetscInt r = 0; r < nranks; ++r)
    {
        sendCountC[r] = 3*sendCount[r];
        recvCountC[r] = 3*recvCount[r];
    }
    std::vector<Real> rcent(static_cast<std::size_t>(nRecv*3), 0.0);
    PetscCallMPI(MPI_Alltoallv
    (
        cent.data(), sendCountC.data(), sDispC.data(), MPIU_REAL,
        rcent.data(), recvCountC.data(), rDispC.data(), MPIU_REAL,
        mesh.comm
    ));

    const std::vector<PetscInt> sDispV = displs(sendCount, nranks, 1);
    const std::vector<PetscInt> rDispV = displs(recvCount, nranks, 1);
    std::vector<Real> rval(static_cast<std::size_t>(nRecv), 1.0);
    PetscCallMPI(MPI_Alltoallv
    (
        val.data(), sendCount.data(), sDispV.data(), MPIU_REAL,
        rval.data(), recvCount.data(), rDispV.data(), MPIU_REAL,
        mesh.comm
    ));

    PetscInt nMatched = 0;
    PetscInt k = 0;
    for (PetscInt r = 0; r < nranks; ++r)
    {
        for (PetscInt j = 0; j < recvCount[r]; ++j, ++k)
        {
            const Vec3 fc(rcent[static_cast<std::size_t>(3*k)],
                          rcent[static_cast<std::size_t>(3*k + 1)],
                          rcent[static_cast<std::size_t>(3*k + 2)]);

            PetscInt best = -1;
            Real bestD = GREAT_;
            for (const PetscInt g : procFaces)
            {
                if (!hasNbr[g]) continue;
                const Real d = magSqr(mesh.faceCenter[g] - fc);
                if (d < bestD) { bestD = d; best = g; }
            }
            const Real tol = 1.0e-6*std::max(Real(1), mag(fc));
            if (best < 0 || std::sqrt(bestD) > tol) continue;

            (nbrPacks[best].*member) = rval[static_cast<std::size_t>(k)];
            ++nMatched;
        }
    }

    LOG
    (
        2, "[recon] %s exchange: sent=%d received=%d matched=%d",
        what,
        static_cast<int>(nSendFaces*(nranks - 1)),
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
