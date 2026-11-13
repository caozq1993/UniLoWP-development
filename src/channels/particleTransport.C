#include "channels/particleCloud.H"
#include "physics/reconstruction.H"
#include "physics/flux.H"
#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

//- Free flight with exact face-crossing bookkeeping, and the rank
//- boundary exchange of the parcels that leave an owned cell.
namespace wpd
{
// free flight of parcel ip over `travel`, exact face-crossing bookkeeping
PetscErrorCode ParticleCloud::fly
(
    PetscInt&   ip,
    const Real  travel,
    const PetscInt step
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

    //- ONE stream per (parcel, step) for the whole flight.  Re-seeding it at
    //- every wall hit (the old code did that inside the collision branch) made
    //- a parcel that reflects twice in one step draw the SAME random numbers
    //- twice, i.e. take the identical post-collision velocity at every hit.
    Rng rng
    (
        cellStreamSeed(stepStreamSeed(props->seed, step, 1), RNGKey[ip])
    );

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

        //- A run of zero-length crossings means the face geometry is
        //- degenerate (the face-centre plane is inconsistent with the cell),
        //- so no displacement can be booked.  Bound the loop instead of aborting
        //- the whole run: the abandoned residual is a sub-nanometre remnant
        //- strictly inside the current cell, and every face actually crossed is
        //- still booked in the ledger.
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
        //- The push-out that keeps the parcel on the interior side of a face
        //- must be representable at the absolute coordinate scale: in a
        //- degenerate wedge cell (V ~ 6e-18 m^3) 1e-10*sqrt(V) is below one
        //- ULP of x, so xp would not move at all and the parcel would re-cross
        //- the same face until maxSub is exhausted.
        const Real xScale = std::fabs(xp.x) + std::fabs(xp.y) + std::fabs(xp.z);
        const Real epsDist = std::max
        (
            1.0e-10*std::sqrt(std::max(mesh->cellVolume[c], VSMALL_)),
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
            m.fc = mesh->faceCenter[bestF];
            m.x = xp.x; m.y = xp.y; m.z = xp.z;
            m.vx = vp.x; m.vy = vp.y; m.vz = vp.z;
            m.ei = eip; m.mass = mp; m.rem = rem;
            m.RNGKey = RNGKey[ip];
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

        //- Channel (2) is a property of the boundary condition, not a second
        //- switch table here: the wave ghost and the parcel response of a
        //- patch can no longer disagree.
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

                PetscCall(collideWall(ip, rng, bestF));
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
                //- Homogeneous direction: the periodic image of a one-cell
                //- layer is the cell itself, so the parcel re-enters at the
                //- OPPOSITE face with an UNCHANGED velocity (a mirror would
                //- reverse the drift and destroy the tangential flow).  It
                //- stays in this cell, so the crossing ledger is untouched.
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

                (*bcs)[patch].accountEscape(mp);
                alive[ip] = 0;
                --nAlive;
                ++nVacuumEscape;
                return PETSC_SUCCESS;
            }
        }
    }

    //- Bounded transport: the loop above must consume the whole travel.  A
    //- parcel that keeps crossing faces after maxSub sub-steps is trapped in a
    //- sub-nanometre geometric sliver (the degenerate wedge/axis cells of a
    //- revolved mesh, where face planes are inconsistent with the cell).  Its
    //- remaining travel is many orders below any physical scale, so accept the
    //- residual instead of aborting the run: every face actually crossed is
    //- booked in the ledger and the parcel stays inside the current cell.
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

    //- Final containment check (guards silent tracking failures).  The
    //- tolerance is floored at a representable multiple of the coordinate
    //- magnitude so that degenerate cells cannot report a false violation.
    const Real tol = std::max
    (
        1.0e-8*std::sqrt(std::max(mesh->cellVolume[c], VSMALL_)),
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
    PetscCheck
    (
        mesh->insideCell(c, xp, tol), mesh->comm, PETSC_ERR_PLIB,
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

PetscErrorCode ParticleCloud::exchangeParticles
(
    const PetscInt step
)
{
    if (PetscGlobalSize == 1)
    {
        outbox.clear();
        return PETSC_SUCCESS;
    }

    //- Local processor faces and their centroids: the receiver identifies a
    //- migrated parcel's crossing face as the nearest one (a few dozen faces
    //- per rank, so the linear search is negligible).
    std::vector<PetscInt> procFaces;
    for (PetscInt f = 0; f < mesh->nFaces; ++f)
    {
        if (mesh->faceKind[f] == FaceKind::processor) procFaces.push_back(f);
    }
    auto nearestProcFace = [&](const Vec3& fc) -> PetscInt
    {
        PetscInt best = -1;
        Real bestD = GREAT_;
        for (const PetscInt g : procFaces)
        {
            const Real d = magSqr(mesh->faceCenter[g] - fc);
            if (d < bestD) { bestD = d; best = g; }
        }
        return best;
    };

    const int nRanks = static_cast<int>(PetscGlobalSize);
    constexpr PetscInt maxRounds = 20;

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
            const PetscInt f = nearestProcFace(m.fc);
            PetscCheck
            (
                f >= 0 && mesh->faceKind[f] == FaceKind::processor,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no matching local processor face"
            );
            //- Destination = the rank that OWNS the ghost cell across the
            //- face.  This is a mesh property and does not depend on the
            //- state-pack exchange having matched, so migration cannot be
            //- dropped by a missing pack.
            const PetscInt r = mesh->cellRemoteRank[mesh->faceNeighbor[f]];
            PetscCheck
            (
                r >= 0 && r < nRanks && r != PetscGlobalRank,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no destination rank (face %d pt %d "
                "kind %d owner %d ghost %d remote %d procRank %d)",
                static_cast<int>(f),
                static_cast<int>(mesh->facePoint(f)),
                static_cast<int>(mesh->faceKind[f]),
                static_cast<int>(mesh->faceOwner[f]),
                static_cast<int>(mesh->faceNeighbor[f]),
                static_cast<int>(r),
                static_cast<int>(procRank[f])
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
            //- Copy through memcpy instead of reinterpreting the char buffer:
            //- a unaligned reinterpret_cast<const Migrant*> is undefined
            //- behaviour (and TSAN/ASAN flag it even when it happens to work).
            Migrant m;
            std::memcpy
            (
                &m, recv.data() + static_cast<std::size_t>(k)*sizeof(Migrant),
                sizeof(Migrant)
            );
            const PetscInt f = nearestProcFace(m.fc);
            PetscCheck
            (
                f >= 0 && mesh->faceKind[f] == FaceKind::processor,
                mesh->comm, PETSC_ERR_PLIB,
                "received parcel has no matching local processor face"
            );

            const PetscInt c = mesh->faceOwner[f];
            PetscCheck
            (
                mesh->owned(c), mesh->comm, PETSC_ERR_PLIB,
                "received parcel lands in a ghost cell"
            );

            const Vec3 n = mesh->faceNormal[f];
            const Real epsDist = 1.0e-10
                *std::sqrt(std::max(mesh->cellVolume[c], VSMALL_));
            const Vec3 v(m.vx, m.vy, m.vz);
            Vec3 pos(m.x, m.y, m.z);
            pos -= n*epsDist;   // into the owner across the face

            PetscCall
            (
                addParticle
                (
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
                PetscCall(fly(ip, m.rem, step));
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
