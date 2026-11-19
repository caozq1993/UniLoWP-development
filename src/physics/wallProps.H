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
        Real     Tw = 0;
        Real     Tghost = 0, rhoGhost = 0;
        Real     eta = 0, a0 = 0;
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
