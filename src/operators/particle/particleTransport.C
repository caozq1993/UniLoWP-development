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
    const Real eip = internalEnergy[ip];
    const Real parcelMass = mass[ip];

    const PetscInt maxSub = 1000;
    Real remainingTime = travel;
    PetscInt nZeros = 0;

    //- Only a diffuse wall draws a random number, so the generator is built
    //- on the first such hit and then reused for the rest of the flight.
    std::optional<Rng> rng;

    for (PetscInt it = 0; it < maxSub; ++it)
    {
        if (remainingTime <= VSMALL_) break;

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

        if (bestF < 0 || bestT >= remainingTime)
        {
            xp += activeVector(vp, mesh->dim)*remainingTime;
            remainingTime = 0;
            break;
        }

        if (bestT <= 0)
        {
            if (++nZeros > 64)
            {
                LOG
                (
                    2, "[particles] fly(): zero-progress guard cell=%d "
                    "parcel=%d remainingTime=%.3e", static_cast<int>(c),
                    static_cast<int>(ip), static_cast<double>(remainingTime)
                );
                remainingTime = 0;
                break;
            }
        }
        else
        {
            nZeros = 0;
        }

        //- Advance the parcel through this segment before any face switch.
        xp += activeVector(vp, mesh->dim)*bestT;
        remainingTime -= bestT;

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
            crossedMass[bestF]   += static_cast<Real>(sgn)*parcelMass;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*parcelMass
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*parcelMass
                             *(0.5*magSqr(vp) + eip);

            Migrant m{};
            m.x = xp.x; m.y = xp.y; m.z = xp.z;
            m.vx = vp.x; m.vy = vp.y; m.vz = vp.z;
            m.internalEnergy = eip; m.mass = parcelMass; m.remainingTime = remainingTime;
            m.rngKey = rngKey[ip];
            m.faceIdentifier = faceIdentity64(mesh->faceCenter[bestF]);
            m.destinationRank = mesh->cellRemoteRank[mesh->faceNeighbor[bestF]];
            outbox.push_back(m);

            alive[ip] = 0;
            --aliveCount;
            ++nMigratedOut;
            return PETSC_SUCCESS;
        }

        if (nb >= 0)
        {
            //- Paper II Eq.(22): phi_k = (m_p, m_p u, m_p(0.5|u|^2+internalEnergy)).
            const PetscInt sgn = (mesh->faceOwner[bestF] == c) ? 1 : -1;
            crossedMass[bestF]   += static_cast<Real>(sgn)*parcelMass;
            crossedMomentum[bestF]    += static_cast<Real>(sgn)*parcelMass
                                       *activeVector(vp, mesh->dim);
            crossedEnergy[bestF] += static_cast<Real>(sgn)*parcelMass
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
            static_cast<int>(c), static_cast<int>(mesh->cellIsGhost[c]),
            static_cast<double>(mesh->faceCenter[bestF].x),
            static_cast<double>(mesh->faceCenter[bestF].y),
            static_cast<double>(bestN.x), static_cast<double>(bestN.y),
            static_cast<int>(patch)
        );

        const MeshPatch& mpatch = mesh->patches[patch];
        PetscCheck
        (
            boundaryConditions != nullptr, mesh->comm, PETSC_ERR_ARG_NULL,
            "parcel hit patch '%s' but no BoundaryConditionSet is attached",
            mpatch.name.c_str()
        );

        switch ((*boundaryConditions)[patch].particleAction())
        {
            case ParticleAction::specular:
            {
                //- specular: parcel impulse dp = -2m(v.n)n, ledger stores -dp
                const Real vn = vp & bestN;
                vp = vp - 2.0*vn*bestN;
                crossedMomentum[bestF] += 2.0*parcelMass*vn*bestN;
                pSymmetryImpulse += 2.0*parcelMass*vn;
                ++nSymmetryHits;
                xp -= bestN*epsDist;
                continue;
            }

            case ParticleAction::diffuse:
            {
                const Vec3 vBefore = vp;
                const Real eBefore = eip;

                if (!rng) rng.emplace(cellStreamSeed(streamBase, rngKey[ip]));
                PetscCall(collideWall(ip, *rng, bestF));
                ++nDiffuseWallHits;
                vp = Vec3(vx[ip], vy[ip], vz[ip]);

                const Vec3 dp = parcelMass*activeVector(vp - vBefore, mesh->dim);
                const Real de = parcelMass
                    *((0.5*magSqr(vp) + internalEnergy[ip])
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
                crossedMass[bestF]   += static_cast<Real>(sgn)*parcelMass;
                crossedMomentum[bestF]    += static_cast<Real>(sgn)*parcelMass
                                       *activeVector(vp, mesh->dim);
                crossedEnergy[bestF] += static_cast<Real>(sgn)*parcelMass
                                 *(0.5*magSqr(vp) + eip);

                alive[ip] = 0;
                --aliveCount;
                ++nVacuumEscapes;
                return PETSC_SUCCESS;
            }
        }
    }

    if (remainingTime > VSMALL_)
    {
        LOG
        (
            2, "[particles] fly(): maxSub=%d exhausted cell=%d parcel=%d "
            "remainingTime=%.3e (residual accepted)", static_cast<int>(maxSub),
            static_cast<int>(c), static_cast<int>(ip),
            static_cast<double>(remainingTime)
        );
        remainingTime = 0;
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
    if (!processorFaceMapReady)
    {
        processorFaceById.clear();
        processorFaceById.reserve(static_cast<std::size_t>(mesh->nFaces));
        PetscInt nProcFaces = 0;
        for (PetscInt f = 0; f < mesh->nFaces; ++f)
        {
            if (mesh->faceKind[f] != FaceKind::processor) continue;
            ++nProcFaces;
            const std::uint64_t id = faceIdentity64(mesh->faceCenter[f]);
            const auto ins = processorFaceById.emplace(id, f);
            PetscCheck
            (
                ins.second, mesh->comm, PETSC_ERR_PLIB,
                "duplicate processor face identity %llu at faces %d and %d "
                "(mesh features below identityQuantum?)",
                static_cast<unsigned long long>(id),
                static_cast<int>(ins.first->second), static_cast<int>(f)
            );
        }
        PetscCheck
        (
            static_cast<PetscInt>(processorFaceById.size()) == nProcFaces,
            mesh->comm, PETSC_ERR_PLIB,
            "processor face map size mismatch (%d vs %d)",
            static_cast<int>(processorFaceById.size()),
            static_cast<int>(nProcFaces)
        );
        processorFaceMapReady = true;
    }

    const int nRanks = static_cast<int>(PetscGlobalSize);
    if (!particleWorkspace.migrationNeighborsReady)
    {
        particleWorkspace.migrationNeighbors.clear();
        for (PetscInt c = 0; c < mesh->nCells; ++c)
        {
            const int r = mesh->cellRemoteRank[c];
            if (r >= 0 && r != PetscGlobalRank)
            {
                particleWorkspace.migrationNeighbors.push_back(r);
            }
        }
        std::sort(particleWorkspace.migrationNeighbors.begin(), particleWorkspace.migrationNeighbors.end());
        particleWorkspace.migrationNeighbors.erase
        (
            std::unique
            (
                particleWorkspace.migrationNeighbors.begin(), particleWorkspace.migrationNeighbors.end()
            ),
            particleWorkspace.migrationNeighbors.end()
        );
        particleWorkspace.migrationNeighborsReady = true;
    }
    const auto& neighbors = particleWorkspace.migrationNeighbors;
    const int nNeighbors = static_cast<int>(neighbors.size());
    const PetscInt maxRounds = migrationRoundLimit;
    bool globallyEmpty = false;

    for (PetscInt round = 0; round < maxRounds; ++round)
    {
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
            static_cast<int>(aliveCount)
        );
        if (nGlobalOut == 0)
        {
            globallyEmpty = true;
            break;
        }

        if (static_cast<int>(particleWorkspace.migrationBins.size()) != nRanks)
        {
            particleWorkspace.migrationBins.resize(nRanks);
        }
        for (auto& bin : particleWorkspace.migrationBins) bin.clear();
        auto& bins = particleWorkspace.migrationBins;
        for (const Migrant& m : outbox)
        {
            const PetscInt r = static_cast<PetscInt>(m.destinationRank);
            PetscCheck
            (
                r >= 0 && r < nRanks && r != PetscGlobalRank,
                mesh->comm, PETSC_ERR_PLIB,
                "migrant parcel has no destination rank (face id %llu, "
                "remote rank %d, local rank %d)",
                static_cast<unsigned long long>(m.faceIdentifier),
                static_cast<int>(r),
                static_cast<int>(PetscGlobalRank)
            );
            bins[r].push_back(m);
        }

        auto& sendBytes = particleWorkspace.migrationSendBytes;
        auto& receiveBytes = particleWorkspace.migrationReceiveBytes;
        auto& sendDisplacements = particleWorkspace.migrationSendDisplacements;
        auto& receiveDisplacements = particleWorkspace.migrationReceiveDisplacements;
        sendBytes.assign(nRanks, 0);
        receiveBytes.assign(nRanks, 0);
        sendDisplacements.assign(nRanks, 0);
        receiveDisplacements.assign(nRanks, 0);
        std::size_t sendTotal = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            sendBytes[r] = static_cast<std::int64_t>(bins[r].size())
                      * static_cast<std::int64_t>(kMigrantBytes);
            sendDisplacements[r] = sendTotal;
            sendTotal += static_cast<std::size_t>(sendBytes[r]);
        }

        //- Exchange byte counts only with processor-face neighbours.  Counts
        //- are 64-bit so large migrations cannot overflow a 32-bit int.
        particleWorkspace.migrationRequests.resize(static_cast<std::size_t>(2*nNeighbors));
        auto& countReq = particleWorkspace.migrationRequests;
        for (int k = 0; k < nNeighbors; ++k)
        {
            const int r = neighbors[k];
            PetscCallMPI(MPI_Irecv
            (
                &receiveBytes[r], 1, MPI_INT64_T, r, 7301, mesh->comm,
                &countReq[2*k]
            ));
            PetscCallMPI(MPI_Isend
            (
                &sendBytes[r], 1, MPI_INT64_T, r, 7301, mesh->comm,
                &countReq[2*k + 1]
            ));
        }
        PetscCallMPI(MPI_Waitall
        (
            2*nNeighbors, countReq.data(), MPI_STATUSES_IGNORE
        ));

        std::size_t receiveTotal = 0;
        for (int r = 0; r < nRanks; ++r)
        {
            PetscCheck
            (
                receiveBytes[r] >= 0, mesh->comm, PETSC_ERR_PLIB,
                "received negative migration byte count %lld from rank %d",
                static_cast<long long>(receiveBytes[r]), r
            );
            receiveDisplacements[r] = receiveTotal;
            receiveTotal += static_cast<std::size_t>(receiveBytes[r]);
        }

        particleWorkspace.migrationSend.resize(sendTotal);
        auto& send = particleWorkspace.migrationSend;
        for (int r = 0; r < nRanks; ++r)
        {
            if (bins[r].empty()) continue;
            char* dst = send.data() + sendDisplacements[r];
            for (const Migrant& m : bins[r])
            {
                packMigrant(m, dst);
                dst += kMigrantBytes;
            }
        }

        particleWorkspace.migrationRecv.resize(receiveTotal);
        auto& recv = particleWorkspace.migrationRecv;

        //- Transfer in bounded chunks: MPI_Isend/Irecv take an int byte count.
        constexpr std::size_t kChunkBytes = 64ull*1024ull*1024ull;
        std::size_t nDataReq = 0;
        for (int k = 0; k < nNeighbors; ++k)
        {
            const int r = neighbors[k];
            const std::size_t receiveBytesForRank = static_cast<std::size_t>(receiveBytes[r]);
            const std::size_t sendBytesForRank = static_cast<std::size_t>(sendBytes[r]);
            nDataReq += (receiveBytesForRank + kChunkBytes - 1)/kChunkBytes;
            nDataReq += (sendBytesForRank + kChunkBytes - 1)/kChunkBytes;
        }
        std::vector<MPI_Request> dataReq(nDataReq);
        std::size_t reqIdx = 0;
        for (int k = 0; k < nNeighbors; ++k)
        {
            const int r = neighbors[k];
            const std::size_t receiveBytesForRank = static_cast<std::size_t>(receiveBytes[r]);
            const std::size_t sendBytesForRank = static_cast<std::size_t>(sendBytes[r]);
            char* recvPtr = (receiveBytesForRank > 0) ? recv.data() + receiveDisplacements[r] : nullptr;
            const char* sendPtr = (sendBytesForRank > 0) ? send.data() + sendDisplacements[r] : nullptr;

            for (std::size_t off = 0; off < receiveBytesForRank;)
            {
                const std::size_t chunk = std::min(kChunkBytes, receiveBytesForRank - off);
                PetscCallMPI(MPI_Irecv
                (
                    recvPtr + off, static_cast<int>(chunk), MPI_BYTE,
                    r, 7302, mesh->comm, &dataReq[reqIdx++]
                ));
                off += chunk;
            }
            for (std::size_t off = 0; off < sendBytesForRank;)
            {
                const std::size_t chunk = std::min(kChunkBytes, sendBytesForRank - off);
                PetscCallMPI(MPI_Isend
                (
                    sendPtr + off, static_cast<int>(chunk), MPI_BYTE,
                    r, 7302, mesh->comm, &dataReq[reqIdx++]
                ));
                off += chunk;
            }
        }
        if (!dataReq.empty())
        {
            PetscCallMPI(MPI_Waitall
            (
                static_cast<int>(dataReq.size()), dataReq.data(),
                MPI_STATUSES_IGNORE
            ));
        }

        outbox.clear();

        PetscCheck
        (
            receiveTotal % kMigrantBytes == 0, mesh->comm, PETSC_ERR_PLIB,
            "received %llu bytes, not a multiple of the parcel record size %llu",
            static_cast<unsigned long long>(receiveTotal),
            static_cast<unsigned long long>(kMigrantBytes)
        );
        const std::size_t nRec = receiveTotal/kMigrantBytes;

        for (std::size_t k = 0; k < nRec; ++k)
        {
            const Migrant m = unpackMigrant(recv.data() + k*kMigrantBytes);
            const auto it = processorFaceById.find(m.faceIdentifier);
            PetscCheck
            (
                it != processorFaceById.end(), mesh->comm, PETSC_ERR_PLIB,
                "received parcel crosses face %llu, which is not a "
                "local processor face",
                static_cast<unsigned long long>(m.faceIdentifier)
            );
            const PetscInt f = it->second;

            const PetscInt c = mesh->faceOwner[f];
            PetscCheck
            (
                mesh->isOwned(c), mesh->comm, PETSC_ERR_PLIB,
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
                    "(remainingTime=%.3e); snapped to the cell centre",
                    static_cast<int>(c), static_cast<double>(m.remainingTime)
                );
                pos = mesh->cellCenter[c];
            }

            PetscCall
            (
                pop.addParticle
                (
                    mesh->comm, mesh->nCells,
                    c, pos, v, m.internalEnergy, m.mass, m.rngKey
                )
            );
            const PetscInt ipNew = static_cast<PetscInt>(alive.size()) - 1;
            PetscInt ip = ipNew;

            const Real e = 0.5*magSqr(v) + m.internalEnergy;
            crossedMass[f]   -= m.mass;
            crossedMomentum[f]    -= m.mass*activeVector(v, mesh->dim);
            crossedEnergy[f] -= m.mass*e;
            ++nMigratedIn;

            //- Finish the free flight that was interrupted by the crossing.
            if (m.remainingTime > VSMALL_)
            {
                PetscCall(fly(ip, m.remainingTime, streamBase));
            }
        }
    }

    PetscInt nLeftGlobal = 0;
    if (!globallyEmpty)
    {
        //- The normal exit is the next round's empty Allreduce, which also
        //- certifies that no parcel remains anywhere.  Only the exhausted-
        //- round path needs this extra convergence check.
        PetscInt nLeft = static_cast<PetscInt>(outbox.size());
        PetscCallMPI(MPI_Allreduce
        (
            &nLeft, &nLeftGlobal, 1, MPIU_INT, MPIU_SUM, mesh->comm
        ));
    }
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
