#ifndef WPD_FIELD_WRITER_H
#define WPD_FIELD_WRITER_H

#include <petsc.h>

#include <string>
#include <vector>

#include "config/gasModel.H"
#include "core/types.H"
#include "mesh/mesh.H"
#include "physics/wallProps.H"

namespace wpd
{

class FieldWriter
{
public:

    FieldWriter(const Mesh& meshIn, const GasModel& gasIn);

    //- Owned-cell CSV of `src` (x,y[,z],rho,u,v[,w],T,p), gathered in x order.
    PetscErrorCode writeState
    (
        const std::string&       filename,
        const std::vector<Cons>& src
    ) const;

    //- Cell CSV plus its companions: '<stem>_wall.csv' and the VTK pieces.
    PetscErrorCode writeSnapshot
    (
        const std::string&                  filename,
        const std::vector<Cons>&            src,
        const std::vector<WallProps::Data>& wallDiag
    ) const;

    //- Wall-face companion CSV only.
    PetscErrorCode writeWallDiag
    (
        const std::string&                  filename,
        const std::vector<WallProps::Data>& wallDiag
    ) const;

    //- One .vtu per rank plus the .pvtu that references them.
    PetscErrorCode writeVTK
    (
        const std::string&       stem,
        const std::vector<Cons>& src
    ) const;

private:

    const Mesh&     mesh;
    const GasModel& gas;
};

}

#endif
