#ifndef WPD_WALL_PROPS_H
#define WPD_WALL_PROPS_H

#include <petsc.h>

#include <string>
#include <vector>

#include "core/meshTools.H"

namespace wpd
{

class WallProps
{
public:
    struct Data
    {
        Vec3     centre{0, 0, 0};
        Vec3     normal{0, 0, 0};
        Real     theta = 0;        // polar angle of the face centre [deg]
        Real     area = 0;
        Real     p = 0, pWave = 0, pPart = 0;
        Vec3     tau{0, 0, 0}, tauWave{0, 0, 0}, tauPart{0, 0, 0};
        Real     q = 0, qWave = 0, qPart = 0;
        //- Clean decomposition of q_w.  The legacy qWave above is the
        //- UNTHROTTLED wave flux, so qPart is a residual that mixes the
        //- limiter, the wall correction and the parcel crossing:
        //-   q = qWaveThr + qCorr + qCross,
        //-   qWave = qWaveThr + qThrottle,
        //-   qPart = qCorr + qCross - qThrottle.
        //- Each new term is per unit area and per unit time.
        Real     qWaveThr = 0, qCorr = 0, qCross = 0, qThrottle = 0;
        //- Wall-normal derivatives the A1 group can see: ghost-based (the
        //- imposed BC state) vs one-sided gas-side reconstruction.  dut is
        //- the tangential velocity (e[1]); the normal component is pinned by
        //- the no-penetration closure and carries no shear information.
        Real     dutDnGhost = 0, dutDnGas = 0;
        Real     dTdnGhost = 0, dTdnGas = 0;
        //- Normal momentum carried by the analytic particle-face correction
        //- alone; zero when the wall normal slope vanishes.
        Real     pCorr = 0;
        //- Live parcel mass of the owner cell over rho*V: the realised
        //- particle-channel share, to be compared with 1 - a0.
        Real     mpFrac = 0;
        Real     Tw = 0;
        Real     Tghost = 0, rhoGhost = 0;
        Real     eta = 0, a0 = 0;
        //- Admission metrics of the wall-adjacent cell.  The wall closure is
        //- only valid when the cell is quasi-isotropic and its hydraulic
        //- radius is comparable to the local mean free path; `hNorm` is the
        //- cell height over the wall face, `aspect` the tangential/normal
        //- ratio, and `rOverLambda` = (V/sum A_f)/lambda_w.
        Real     hNorm = 0, aspect = 0;
        Real     lambdaWall = 0, rOverLambda = 0;
    };

    static void evaluate
    (
        const Vec3& Fm,     const Vec3& FmWave,
        Real        Fe,     Real        FeWave,
        const Vec3& n,      const Vec3& Uw,
        Data&       d
    );

    //- Time average a += w*d.  Geometry is copied (not accumulated).
    static void accumulate(Data& a, const Data& d, Real w);

    //- Admission report for the wall-adjacent cells: the wall closure is only
    //- calibrated for quasi-isotropic cells whose hydraulic radius is
    //- comparable to the local mean free path.  Logged once per run; it never
    //- modifies the mesh or the flux.
    static PetscErrorCode checkAdmission
    (
        MPI_Comm                 comm,
        PetscInt                 rank,
        const std::vector<Data>& diag
    );

    //- out = weighted mean of a; geometry is taken from `out` as already set.
    static void mean(Data& out, const Data& a, Real wAcc);

    static PetscErrorCode write
    (
        MPI_Comm               comm,
        PetscInt               rank,
        const std::vector<Data>& diag,
        const std::string&     filename
    );
};

} // namespace wpd

#endif
