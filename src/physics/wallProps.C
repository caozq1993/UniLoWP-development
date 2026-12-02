#include "physics/wallProps.H"

#include "core/logging.H"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

namespace wpd
{

void WallProps::evaluate
(
    const Vec3& Fm,     const Vec3& FmWave,
    Real        Fe,     Real        FeWave,
    const Vec3& n,      const Vec3& Uw,
    Data&       d
)
{
    d.p   = Fm & n;
    d.tau = Fm - d.p*n;
    d.q   = Fe - (Uw & Fm);

    //- Channel split: the particle channel is the residual of the total.
    const Vec3 FmPart = Fm - FmWave;
    const Real FePart = Fe - FeWave;
    d.pWave   = FmWave & n;
    d.pPart   = FmPart & n;
    d.tauWave = FmWave - d.pWave*n;
    d.tauPart = FmPart - d.pPart*n;
    d.qWave   = FeWave - (Uw & FmWave);
    d.qPart   = FePart - (Uw & FmPart);
}

void WallProps::accumulate(Data& a, const Data& d, Real w)
{
    //- Geometry is a property of the face, not a time average.
    a.theta  = d.theta;
    a.area   = d.area;
    a.centre = d.centre;
    a.normal = d.normal;
    a.hNorm  = d.hNorm;
    a.aspect = d.aspect;

    a.p     += w*d.p;        a.pWave     += w*d.pWave;
    a.pPart += w*d.pPart;
    a.tau   += w*d.tau;      a.tauWave   += w*d.tauWave;
    a.tauPart += w*d.tauPart;
    a.q     += w*d.q;        a.qWave     += w*d.qWave;
    a.qPart += w*d.qPart;
    a.qWaveThr += w*d.qWaveThr;   a.qCorr   += w*d.qCorr;
    a.qCross   += w*d.qCross;     a.qThrottle += w*d.qThrottle;
    a.dutDnGhost += w*d.dutDnGhost; a.dutDnGas += w*d.dutDnGas;
    a.dTdnGhost += w*d.dTdnGhost; a.dTdnGas += w*d.dTdnGas;
    a.pCorr += w*d.pCorr;
    a.mpFrac += w*d.mpFrac;
    a.Tw    += w*d.Tw;
    a.Tghost += w*d.Tghost;  a.rhoGhost  += w*d.rhoGhost;
    a.eta    += w*d.eta;     a.a0        += w*d.a0;
    a.lambdaWall  += w*d.lambdaWall;
    a.rOverLambda += w*d.rOverLambda;
}

void WallProps::mean(Data& out, const Data& a, Real wAcc)
{
    const Real inv = Real(1)/wAcc;
    out.p       = a.p*inv;        out.pWave     = a.pWave*inv;
    out.pPart   = a.pPart*inv;
    out.tau     = a.tau*inv;      out.tauWave   = a.tauWave*inv;
    out.tauPart = a.tauPart*inv;
    out.q       = a.q*inv;        out.qWave     = a.qWave*inv;
    out.qPart   = a.qPart*inv;
    out.qWaveThr = a.qWaveThr*inv;   out.qCorr = a.qCorr*inv;
    out.qCross   = a.qCross*inv;     out.qThrottle = a.qThrottle*inv;
    out.dutDnGhost = a.dutDnGhost*inv; out.dutDnGas = a.dutDnGas*inv;
    out.dTdnGhost = a.dTdnGhost*inv; out.dTdnGas = a.dTdnGas*inv;
    out.pCorr = a.pCorr*inv;
    out.mpFrac = a.mpFrac*inv;
    out.Tw      = a.Tw*inv;
    out.Tghost  = a.Tghost*inv;   out.rhoGhost  = a.rhoGhost*inv;
    out.eta     = a.eta*inv;      out.a0       = a.a0*inv;
    out.hNorm   = a.hNorm;        out.aspect   = a.aspect;
    out.lambdaWall  = a.lambdaWall*inv;
    out.rOverLambda = a.rOverLambda*inv;
}

PetscErrorCode WallProps::checkAdmission
(
    MPI_Comm                 comm,
    PetscInt                 rank,
    const std::vector<Data>& diag
)
{
    PetscFunctionBeginUser;
    //- The decision to report is taken from the global wall count below, so
    //- every rank enters the same collectives on the same call.
    static bool reported = false;
    if (reported) PetscFunctionReturn(PETSC_SUCCESS);

    PetscInt nBad = 0;
    Real worstAspect = 0, loRatio = 1.0e300, hiRatio = 0;
    for (const Data& d : diag)
    {
        worstAspect = std::max(worstAspect, d.aspect);
        if (d.aspect > 2.0) ++nBad;
        if (d.rOverLambda > 0)
        {
            loRatio = std::min(loRatio, d.rOverLambda);
            hiRatio = std::max(hiRatio, d.rOverLambda);
        }
    }

    PetscInt counts[2] = { nBad, static_cast<PetscInt>(diag.size()) };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, counts, 2, MPIU_INT, MPI_SUM, comm
    ));
    Real rules[2] = { worstAspect, 0 };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, rules, 2, MPIU_REAL, MPI_MAX, comm
    ));
    Real ratio[2] = { -loRatio, hiRatio };
    PetscCallMPI(MPI_Allreduce
    (
        MPI_IN_PLACE, ratio, 2, MPIU_REAL, MPI_MAX, comm
    ));
    const Real loAll = -ratio[0];

    if (counts[1] == 0) PetscFunctionReturn(PETSC_SUCCESS);
    reported = true;

    if (rank != 0) PetscFunctionReturn(PETSC_SUCCESS);

    if (counts[0] == 0)
    {
        LOG
        (
            0, "[wall-check] %d wall cells: aspect<=2 (max %.2f), "
            "r/lambda_w in [%.3g, %.3g]",
            static_cast<int>(counts[1]), static_cast<double>(rules[0]),
            static_cast<double>(loAll), static_cast<double>(ratio[1])
        );
        PetscFunctionReturn(PETSC_SUCCESS);
    }
    WARN
    (
        "[wall-check] %d of %d wall cells have aspect = h_t/h_n > 2 "
        "(max %.2f), r/lambda_w in [%.3g, %.3g]; the wall closure is "
        "calibrated for quasi-isotropic cells — every mesh tested so far is "
        "stable for aspect <= 1.5 and unstable from about 3.5 upwards — so "
        "treat these wall quantities with caution",
        static_cast<int>(counts[0]), static_cast<int>(counts[1]),
        static_cast<double>(rules[0]),
        static_cast<double>(loAll), static_cast<double>(ratio[1])
    );
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode WallProps::write
(
    MPI_Comm                 comm,
    PetscInt                 rank,
    const std::vector<Data>& diag,
    const std::string&       filename
)
{
    namespace fs = std::filesystem;

    constexpr PetscInt nCols = 39;
    std::vector<double> local;
    local.reserve(static_cast<std::size_t>(diag.size()*nCols));
    for (const Data& d : diag)
    {
        local.push_back(d.centre.x);
        local.push_back(d.centre.y);
        local.push_back(d.centre.z);
        local.push_back(d.normal.x);
        local.push_back(d.normal.y);
        local.push_back(d.normal.z);
        local.push_back(d.theta);
        local.push_back(d.area);
        local.push_back(d.p);
        local.push_back(d.pWave);
        local.push_back(d.pPart);
        local.push_back(d.tau.x);
        local.push_back(d.tau.y);
        local.push_back(d.tau.z);
        local.push_back(mag(d.tau));
        local.push_back(mag(d.tauWave));
        local.push_back(mag(d.tauPart));
        local.push_back(d.q);
        local.push_back(d.qWave);
        local.push_back(d.qPart);
        local.push_back(d.Tw);
        local.push_back(d.Tghost);
        local.push_back(d.rhoGhost);
        local.push_back(d.eta);
        local.push_back(d.a0);
        //- Appended block: clean heat-flux split and the two A1 gradient
        //- inputs.  Kept last so existing column indices never move.
        local.push_back(d.qWaveThr);
        local.push_back(d.qCorr);
        local.push_back(d.qCross);
        local.push_back(d.qThrottle);
        local.push_back(d.dutDnGhost);
        local.push_back(d.dutDnGas);
        local.push_back(d.dTdnGhost);
        local.push_back(d.dTdnGas);
        local.push_back(d.pCorr);
        local.push_back(d.mpFrac);
        local.push_back(d.hNorm);
        local.push_back(d.aspect);
        local.push_back(d.lambdaWall);
        local.push_back(d.rOverLambda);
    }

    const int nLocal = static_cast<int>(local.size());
    std::vector<int> counts(PetscGlobalSize, 0);
    PetscCallMPI(MPI_Gather
    (
        &nLocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm
    ));
    std::vector<int> displs(PetscGlobalSize, 0);
    int total = 0;
    for (int r = 0; r < static_cast<int>(PetscGlobalSize); ++r)
    {
        displs[r] = total;
        total += counts[r];
    }

    std::vector<double> all;
    if (rank == 0) all.resize(static_cast<std::size_t>(total));
    PetscCallMPI(MPI_Gatherv
    (
        local.data(), nLocal, MPI_DOUBLE,
        all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm
    ));

    if (total == 0)
    {
        LOG(2, "[io] no wall faces, wall diagnostics skipped");
        return PETSC_SUCCESS;
    }
    if (rank != 0) return PETSC_SUCCESS;

    const PetscInt nRows = total/nCols;
    std::vector<PetscInt> order(static_cast<std::size_t>(nRows));
    for (PetscInt i = 0; i < nRows; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](PetscInt a, PetscInt b)
    {
        if (all[nCols*a] != all[nCols*b]) return all[nCols*a] < all[nCols*b];
        if (all[nCols*a + 1] != all[nCols*b + 1])
            return all[nCols*a + 1] < all[nCols*b + 1];
        return all[nCols*a + 2] < all[nCols*b + 2];
    });

    //- Admission check of the wall-adjacent cells (logged once per run).
    PetscCall(checkAdmission(comm, rank, diag));

    const fs::path path(filename);
    if (path.has_parent_path())
    {
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        PetscCheck(!ec, comm, PETSC_ERR_FILE_OPEN,
                   "cannot create wall output directory");
    }

    std::ofstream out(filename);
    PetscCheck
    (
        out.good(), comm, PETSC_ERR_FILE_OPEN,
        "cannot open wall output file '%s'", filename.c_str()
    );
    out << "x,y,z,nx,ny,nz,theta_deg,area,"
           "p_w,p_w_wave,p_w_part,"
           "tau_x,tau_y,tau_z,tau,tau_wave,tau_part,"
           "q_w,q_w_wave,q_w_part,Tw,Tghost,rhoGhost,eta,a0,"
           "q_w_wave_thr,q_w_corr,q_w_cross,q_w_throttle,"
           "dut_dn_ghost,dut_dn_gas,dT_dn_ghost,dT_dn_gas,p_corr,mp_frac,"
           "h_n,aspect,lambda_w,r_over_lambda\n";
    out << std::setprecision(17);
    for (const PetscInt i : order)
    {
        for (PetscInt k = 0; k < nCols; ++k)
        {
            out << all[nCols*i + k];
            out << ((k == nCols - 1) ? '\n' : ',');
        }
    }
    LOG(2, "[io] wrote '%s' (%d wall faces)", filename.c_str(),
        static_cast<int>(nRows));
    return PETSC_SUCCESS;
}

} // namespace wpd
