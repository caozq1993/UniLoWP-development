#include "operators/particle/particleOperator.H"
#include "numerics/reconstruction.H"
#include "numerics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_map>

//- Free flight with exact face-crossing bookkeeping, and the rank
//- boundary exchange of the parcels that leave an owned cell.
namespace wpd
{
// free flight of parcel ip over `travel`, exact face-crossing bookkeeping
PetscErrorCode ParticleOperator::fly
(
    PetscInt&           ip,
    const Real          travel,
    const std::uint64_t streamBase
)
{
    PetscInt c = cell[ip];
    Vec3 xp(x[ip], y[ip], z[ip]);
    Vec3 vp(vx[ip], vy[ip], vz[ip]);
    const Real eip = ei[ip];
    const Real mp = mass[ip];

    const PetscInt maxSub = 1000;
    Real rem = travel;
    PetscInt nZeros = 0;

    //- Only a diffuse wall draws a random number, so the generator is built
    //- on the first such hit and then reused for the rest of the flight.
    std::optional<Rng> rng;

    for (PetscInt it = 0; it < maxSub; ++it)
    {
        if (rem <= VSMALL_) break;

        //- Paper II Eq.(31)-(32) generalised to any convex cell: the first
        //- face hit is the one with the smallest positive t = OE/OP * t_f.
        Real bestT = GREAT_;
        PetscInt bestF = -1;
        Vec3 bestN(0, 0, 0);

        const PetscInt nf = mesh->faceCount(c);
        for (PetscInt k = 0; k < nf; ++k)
        {
            const PetscInt f = mesh->faceAt(c, k);
            const Vec3 n = mesh->outwardNormal(c, f);
            const Real vn = vp & n;
            if (vn <= 0) continue;

            const Real s = (xp - mesh->faceCenter[f]) & n;
            Real t = -s/vn;
            if (t < 0) t = 0;
            if (t < bestT) { bestT = t; bestF = f; bestN = n; }
        }

        if (bestF < 0 || bestT >= rem)
        {
            xp += activeVector(vp, mesh->dim)*rem;
            rem = 0;
            break;
        }

        if (bestT <= 0)
        {
            if (++nZeros > 64)
            {
                LOG
                (
                    2, "[particles] fly(): zero-progress guard cell=%d "
                    "parcel=%d rem=%.3e", static_cast<int>(c),
                    static_cast<int>(ip), static_cast<double>(rem)
                );
                rem = 0;
                break;
            }
        }
        else
        {
            nZeros = 0;
        }

        //- Advance the parcel through this segment before any face switch.
        xp += activeVector(vp, mesh->dim)*bestT;
        rem -= bestT;

        const PetscInt nb = mesh->otherCell(c, bestF);
        const Real xScale = std::fabs(xp.x) + std::fabs(xp.y) + std::fabs(xp.z);
        const Real epsDist = std::max
        (
            1.0e-10*mesh->cellLength[c],
            64.0*std::numeric_limits<Real>::epsilon()*xScale
        );

        //- Processor face: the parcel leaves this rank; the ledger keeps the
        //- outgoing flux and the parcel is migrated in exchangeParticles().
        if (mesh->faceKind[bestF] == FaceKind::processor)
        {
            const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
            crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                             *(0.5*magSqr(vp) + eip);

            Migrant m{};
            m.x = xp.x; m.y = xp.y; m.z = xp.z;
            m.vx = vp.x; m.vy = vp.y; m.vz = vp.z;
            m.ei = eip; m.mass = mp; m.rem = rem;
            m.RNGKey = RNGKey[ip];
            m.faceId = faceIdentity64(mesh->faceCenter[bestF]);
            m.destRank = mesh->cellRemoteRank[mesh->faceNeighbor[bestF]];
            outbox.push_back(m);

            alive[ip] = 0;
            --nAlive;
            ++nMigratedOut;
            return PETSC_SUCCESS;
        }

        if (nb >= 0)
        {
            //- Paper II Eq.(22): phi_k = (m_p, m_p u, m_p(0.5|u|^2+ei)).
            const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
            crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                             *(0.5*magSqr(vp) + eip);

            c = nb;
            xp += bestN*epsDist;   // into the new cell across the face
            continue;
        }

        const PetscInt patch = mesh->facePatch[bestF];

        PetscCheck
        (
            patch >= 0, mesh->comm, PETSC_ERR_PLIB,
            "boundary face %d has no patch (kind=%d owner=%d ghost=%d "
            "Cf=(%g,%g) n=(%g,%g) patch=%d)",
            static_cast<int>(bestF), static_cast<int>(mesh->faceKind[bestF]),
            static_cast<int>(c), static_cast<int>(mesh->cellGhost[c]),
            static_cast<double>(mesh->faceCenter[bestF].x),
            static_cast<double>(mesh->faceCenter[bestF].y),
            static_cast<double>(bestN.x), static_cast<double>(bestN.y),
            static_cast<int>(patch)
        );

        const MeshPatch& mpatch = mesh->patches[patch];
        PetscCheck
        (
            bcs != nullptr, mesh->comm, PETSC_ERR_ARG_NULL,
            "parcel hit patch '%s' but no BcSet is attached",
            mpatch.name.c_str()
        );

        switch ((*bcs)[patch].particleAction())
        {
            case ParticleAction::specular:
            {
                //- specular: parcel impulse dp = -2m(v.n)n, ledger stores -dp
                const Real vn = vp & bestN;
                vp = vp - 2.0*vn*bestN;
                crossedMomentum[bestF] += 2.0*mp*vn*bestN;
                pSymImpulse += 2.0*mp*vn;
                ++nSymHits;
                xp -= bestN*epsDist;
                continue;
            }

            case ParticleAction::diffuse:
            {
                const Vec3 vBefore = vp;
                const Real eBefore = eip;

                if (!rng) rng.emplace(cellStreamSeed(streamBase, RNGKey[ip]));
                PetscCall(collideWall(ip, *rng, bestF));
                ++nDiffuseHits;
                vp = Vec3(vx[ip], vy[ip], vz[ip]);

                const Vec3 dp = mp*activeVector(vp - vBefore, mesh->dim);
                const Real de = mp
                    *((0.5*magSqr(vp) + ei[ip])
                      - (0.5*magSqr(vBefore) + eBefore));
                crossedMomentum[bestF]    -= dp;
                crossedEnergy[bestF] -= de;

                xp -= bestN*epsDist;
                continue;
            }

            case ParticleAction::periodic:
            {
                PetscInt opp = -1;
                Real bestDot = GREAT_;
                const PetscInt nfc = mesh->faceCount(c);
                for (PetscInt k = 0; k < nfc; ++k)
                {
                    const PetscInt fk = mesh->faceAt(c, k);
                    if (fk == bestF) continue;
                    const Real dot = mesh->outwardNormal(c, fk) & bestN;
                    if (dot < bestDot) { bestDot = dot; opp = fk; }
                }
                PetscCheck
                (
                    opp >= 0, mesh->comm, PETSC_ERR_PLIB,
                    "periodic face %d has no opposite face in cell %d",
                    static_cast<int>(bestF), static_cast<int>(c)
                );
                const Vec3 nOpp = mesh->outwardNormal(c, opp);
                xp = mesh->faceCenter[opp] - nOpp*epsDist;
                continue;
            }

            case ParticleAction::escape:
            default:
            {
                //- Free outflow (outlet, vacuum) or transmission of an
                //- inflow patch: the parcel leaves and nothing is returned.
                const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
                crossedMass[bestF]   += static_cast<Real>(sgn)*mp;
                crossedMomentum[bestF]    += static_cast<Real>(sgn)*mp
                                       *activeVector(vp, mesh->dim);
                crossedEnergy[bestF] += static_cast<Real>(sgn)*mp
                                 *(0.5*magSqr(vp) + eip);

                boundary->accountEscape(patch, mp);
                alive[ip] = 0;
                --nAlive;
                ++nVacuumEscape;
                return PETSC_SUCCESS;
            }
        }
    }

    if (rem > VSMALL_)
    {
        LOG
        (
            2, "[particles] fly(): maxSub=%d exhausted cell=%d parcel=%d "
            "rem=%.3e (residual accepted)", static_cast<int>(maxSub),
            static_cast<int>(c), static_cast<int>(ip),
            static_cast<double>(rem)
        );
        rem = 0;
    }

    x[ip] = xp.x;
    y[ip] = xp.y;
    z[ip] = xp.z;
    vx[ip] = vp.x;
    vy[ip] = vp.y;
    vz[ip] = vp.z;
    cell[ip] = c;

    const Real tol = std::max
    (
        1.0e-8*mesh->cellLength[c],
        4.0*std::numeric_limits<Real>::epsilon()
            *(std::fabs(xp.x) + std::fabs(xp.y) + std::fabs(xp.z))
    );
    PetscInt worstFace = -1;
    Real violation = 0;
    for (PetscInt k = 0; k < mesh->faceCount(c); ++k)
    {
        const PetscInt fk = mesh->faceAt(c, k);
        const Real s = (xp - mesh->faceCenter[fk]) & mesh->outwardNormal(c, fk);
        if (s > tol && s > violation) { violation = s; worstFace = fk; }
    }
    //- This scan is exactly the half-space test of Mesh::insideCell(); reusing
    //- its violation avoids a second topology sweep of the same cell.
    PetscCheck
    (
        violation <= tol, mesh->comm, PETSC_ERR_PLIB,
        "particle %d outside its cell %d after transport (dim=%d): "
        "x=(%.17g, %.17g, %.17g) v=(%.6g, %.6g, %.6g) tol=%.1e "
        "worstFace=%d violation=%.3e C=(%.17g, %.17g, %.17g)",
        static_cast<int>(ip), static_cast<int>(c),
        static_cast<int>(mesh->dim),
        static_cast<double>(xp.x), static_cast<double>(xp.y),
        static_cast<double>(xp.z),
        static_cast<double>(vp.x), static_cast<double>(vp.y),
        static_cast<double>(vp.z),
        static_cast<double>(tol), static_cast<int>(worstFace),
        static_cast<double>(violation),
        static_cast<double>(mesh->cellCenter[c].x),
        static_cast<double>(mesh->cellCenter[c].y),
        static_cast<double>(mesh->cellCenter[c].z)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode ParticleOperator::exchangeParticles
(
    const PetscInt step
)
{
    if (PetscGlobalSize == 1)
    {
        outbox.clear();
        return PETSC_SUCCESS;
    }

    const std::uint64_t streamBase = stepStreamSeed(props->seed, step, 1);
    //- Exact face routing: a migrant carries the identity of the face it
    //- crossed (the quantised centroid, which is mesh- and rank-independent),
    //- so both sides resolve the face through one hash lookup instead of a
    //- linear search over all rank-boundary faces.
    if (!procFaceMapReady)
    {
        procFaceById.clear();
        procFaceById.reserve(static_cast<std::size_t>(mesh->nFaces));
        for (PetscInt f = 0; f < mesh->nFaces; ++f)
        {
            if (mesh->faceKind[f] == FaceKind::processor)
            {
                procFaceById.emplace(faceIdentity64(mesh->faceCenter[f]), f);
            }
        }
        procFaceMapReady = true;
    }

    const int nRanks = static_cast<int>(PetscGlobalSize);
    constexpr PetscInt maxRounds = 50;

    for (PetscInt round = 0; round < maxRounds; ++round)
    {
        //- collective: a local break would deadlock the Alltoallv
        PetscInt nLocalOut = static_cast<PetscInt>(outbox.size());
        PetscInt nGlobalOut = 0;
        PetscCallMPI(MPI_Allreduce
        (
            &nLocalOut, &nGlobalOut, 1, MPIU_INT, MPIU_SUM, mesh->comm
        ));
        LOG
        (
            2, "[mpi] particle exchange round %d: globalOut=%d localIn=%d",
            static_cast<int>(round), static_cast<int>(nGlobalOut),
            static_cast<int>(nAlive)
        );
        if (nGlobalOut == 0) break;

        std::vector<std::vector<Migrant>> bins(nRanks);
        for (const Migrant& m : outbox)
        {
            const PetscInt r = m.destRank;
            PetscCheck
            (
                r >= 0 && r < nRanks && r != PetscGlobalRank,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no destination rank (faceId %llu "
                "remote %d procRank %d)",
                static_cast<unsigned long long>(m.faceId),
                static_cast<int>(r),
                static_cast<int>(PetscGlobalRank)
            );
            bins[r].push_back(m);
        }

        std::vector<int> sbytes(nRanks, 0), rbytes(nRanks, 0);
        std::vector<int> sdispls(nRanks, 0), rdispls(nRanks, 0);
        int stot = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            sbytes[r] = static_cast<int>(bins[r].size()*sizeof(Migrant));
            sdispls[r] = stot;
            stot += sbytes[r];
        }

        PetscCallMPI(MPI_Alltoall
        (
            sbytes.data(), 1, MPI_INT, rbytes.data(), 1, MPI_INT, mesh->comm
        ));

        int rtot = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            rdispls[r] = rtot;
            rtot += rbytes[r];
        }

        std::vector<char> send(static_cast<std::size_t>(stot));
        for (int r = 0; r < nRanks; ++r)
        {
            if (!bins[r].empty())
            {
                std::memcpy(send.data() + sdispls[r],
                            bins[r].data(), sbytes[r]);
            }
        }

        std::vector<char> recv(static_cast<std::size_t>(rtot));
        PetscCallMPI(MPI_Alltoallv
        (
            send.data(), sbytes.data(), sdispls.data(), MPI_BYTE,
            recv.data(), rbytes.data(), rdispls.data(), MPI_BYTE,
            mesh->comm
        ));

        outbox.clear();

        const int nRec = rtot/static_cast<int>(sizeof(Migrant));
        PetscCheck
        (
            rtot%static_cast<int>(sizeof(Migrant)) == 0, mesh->comm,
            PETSC_ERR_PLIB,
            "received %d bytes, not a multiple of the parcel record size %d",
            rtot, static_cast<int>(sizeof(Migrant))
        );

        for (int k = 0; k < nRec; ++k)
        {
            Migrant m;
            std::memcpy
            (
                &m, recv.data() + static_cast<std::size_t>(k)*sizeof(Migrant),
                sizeof(Migrant)
            );
            const auto it = procFaceById.find(m.faceId);
            PetscCheck
            (
                it != procFaceById.end(), mesh->comm, PETSC_ERR_PLIB,
                "received parcel crosses face %llu, which is not a "
                "local processor face",
                static_cast<unsigned long long>(m.faceId)
            );
            const PetscInt f = it->second;

            const PetscInt c = mesh->faceOwner[f];
            PetscCheck
            (
                mesh->owned(c), mesh->comm, PETSC_ERR_PLIB,
                "received parcel lands in a ghost cell"
            );

            const Vec3 n = mesh->outwardNormal(c, f);
            const Real xScale = std::fabs(m.x) + std::fabs(m.y)
                              + std::fabs(m.z);
            const Real epsDist = std::max
            (
                1.0e-10*mesh->cellLength[c],
                64.0*std::numeric_limits<Real>::epsilon()*xScale
            );
            const Vec3 v(m.vx, m.vy, m.vz);
            Vec3 pos(m.x, m.y, m.z);
            const Real vm = mag(v);
            if (vm > VSMALL_)
            {
                pos += v*(epsDist/vm);
            }
            else
            {
                pos -= n*epsDist;
            }
            const Real tol = std::max
            (
                1.0e-8*mesh->cellLength[c],
                4.0*std::numeric_limits<Real>::epsilon()
                    *(std::fabs(pos.x) + std::fabs(pos.y) + std::fabs(pos.z))
            );
            if (!mesh->insideCell(c, pos, tol))
            {
                LOG
                (
                    2, "[mpi] migrant landed outside cell %d "
                    "(rem=%.3e); snapped to the cell centre",
                    static_cast<int>(c), static_cast<double>(m.rem)
                );
                pos = mesh->cellCenter[c];
            }

            PetscCall
            (
                pop.addParticle
                (
                    mesh->comm, mesh->nCells,
                    c, pos, v, m.ei, m.mass, m.RNGKey
                )
            );
            const PetscInt ipNew = static_cast<PetscInt>(alive.size()) - 1;
            PetscInt ip = ipNew;

            const Real e = 0.5*magSqr(v) + m.ei;
            crossedMass[f]   -= m.mass;
            crossedMomentum[f]    -= m.mass*activeVector(v, mesh->dim);
            crossedEnergy[f] -= m.mass*e;
            ++nMigratedIn;

            //- Finish the free flight that was interrupted by the crossing.
            if (m.rem > VSMALL_)
            {
                PetscCall(fly(ip, m.rem, streamBase));
            }
        }
    }

    PetscInt nLeft = static_cast<PetscInt>(outbox.size());
    PetscInt nLeftGlobal = 0;
    PetscCallMPI(MPI_Allreduce
    (
        &nLeft, &nLeftGlobal, 1, MPIU_INT, MPIU_SUM, mesh->comm
    ));
    PetscCheck
    (
        nLeftGlobal == 0, mesh->comm, PETSC_ERR_CONV_FAILED,
        "parcel migration did not converge within %d rounds (%d left)",
        static_cast<int>(maxRounds), static_cast<int>(nLeftGlobal)
    );

    LOG
    (
        2, "[particles] migrated out=%d in=%d",
        static_cast<int>(nMigratedOut), static_cast<int>(nMigratedIn)
    );

    return PETSC_SUCCESS;
}

}
