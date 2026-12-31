#include "operators/wave/wallProps.H"

#include "core/logging.H"

#include <algorithm>
#include <cmath>

namespace unilowp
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
    a.polarAngle  = d.polarAngle;
    a.area   = d.area;
    a.center = d.center;
    a.normal = d.normal;
    a.normalHeight  = d.normalHeight;
    a.aspectRatio = d.aspectRatio;

    a.p     += w*d.p;        a.pWave     += w*d.pWave;
    a.pPart += w*d.pPart;
    a.tau   += w*d.tau;      a.tauWave   += w*d.tauWave;
    a.tauPart += w*d.tauPart;
    a.q     += w*d.q;        a.qWave     += w*d.qWave;
    a.qPart += w*d.qPart;
    a.Tw    += w*d.Tw;
    a.Tghost += w*d.Tghost;  a.rhoGhost  += w*d.rhoGhost;
    a.Ughost += w*d.Ughost;
    a.eta    += w*d.eta;     a.a0        += w*d.a0;
    a.wallMeanFreePath  += w*d.wallMeanFreePath;
    a.radiusOverMeanFreePath += w*d.radiusOverMeanFreePath;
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
    out.Tw      = a.Tw*inv;
    out.Tghost  = a.Tghost*inv;   out.rhoGhost  = a.rhoGhost*inv;
    out.Ughost  = a.Ughost*inv;
    out.eta     = a.eta*inv;      out.a0       = a.a0*inv;
    out.normalHeight   = a.normalHeight;        out.aspectRatio   = a.aspectRatio;
    out.wallMeanFreePath  = a.wallMeanFreePath*inv;
    out.radiusOverMeanFreePath = a.radiusOverMeanFreePath*inv;
    out.center = a.center;  out.normal = a.normal;
    out.polarAngle = a.polarAngle;    out.area = a.area;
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
        worstAspect = std::max(worstAspect, d.aspectRatio);
        if (d.aspectRatio > 2.0) ++nBad;
        if (d.radiusOverMeanFreePath > 0)
        {
            loRatio = std::min(loRatio, d.radiusOverMeanFreePath);
            hiRatio = std::max(hiRatio, d.radiusOverMeanFreePath);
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

} // namespace unilowp
