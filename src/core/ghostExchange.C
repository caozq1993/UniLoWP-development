#include "core/ghostExchange.H"
#include "core/logging.H"

namespace unilowp
{

GhostExchange::GhostExchange()
:
    mesh(nullptr), globalSection(nullptr), localSection(nullptr), nComponents(0),
    globalField(nullptr), localField(nullptr)
{}

GhostExchange::~GhostExchange()
{
    // Released explicitly by destroy().
}

PetscErrorCode GhostExchange::create(Mesh& meshIn, const PetscInt ncompIn)
{
    mesh  = &meshIn;
    nComponents = ncompIn;

    LOG
    (
        1, "[fields] creating %d-component fields on %d local cells "
           "(%d owned)",
        static_cast<int>(nComponents), static_cast<int>(mesh->nCells),
        static_cast<int>(mesh->nOwnedCells)
    );

    //- Global section: owned cells only.
    PetscCall(PetscSectionCreate(mesh->comm, &globalSection));
    PetscCall(PetscSectionSetChart(globalSection, mesh->cellStart, mesh->cellEnd));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscCall(PetscSectionSetDof
        (
            globalSection, mesh->cellDmPointId(c),
            mesh->isOwned(c) ? nComponents : 0
        ));
    }
    PetscCall(PetscSectionSetUp(globalSection));

    //- Local section: owned + ghost cells.
    PetscCall(PetscSectionCreate(mesh->comm, &localSection));
    PetscCall(PetscSectionSetChart(localSection, mesh->cellStart, mesh->cellEnd));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscCall(PetscSectionSetDof(localSection, mesh->cellDmPointId(c), nComponents));
    }
    PetscCall(PetscSectionSetUp(localSection));

    PetscCall(DMSetGlobalSection(mesh->dm, globalSection));
    PetscCall(DMSetLocalSection(mesh->dm, localSection));

    PetscCall(DMCreateGlobalVector(mesh->dm, &globalField));

    PetscCall(DMGetLocalVector(mesh->dm, &localField));

    PetscCall(PetscObjectSetName(reinterpret_cast<PetscObject>(globalField), "W_tot"));

    goffset.assign(mesh->nCells, -1);
    loffset.assign(mesh->nCells, -1);
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscInt off = -1;
        PetscCall(PetscSectionGetOffset(localSection, mesh->cellDmPointId(c), &off));
        PetscCheck
        (
            off >= 0, mesh->comm, PETSC_ERR_PLIB,
            "local section has no dof for cell %d", static_cast<int>(c)
        );
        loffset[c] = off;

        if (mesh->isOwned(c))
        {
            PetscCall(PetscSectionGetOffset(globalSection, mesh->cellDmPointId(c), &off));
            PetscCheck
            (
                off >= 0, mesh->comm, PETSC_ERR_PLIB,
                "global section has no dof for owned cell %d",
                static_cast<int>(c)
            );
            goffset[c] = off;
        }
    }

    PetscCall(VecZeroEntries(globalField));
    PetscCall(VecZeroEntries(localField));

    PetscInt nglobal = 0, nlocal = 0, nlocalOwned = 0;
    PetscCall(VecGetSize(globalField, &nglobal));
    PetscCall(VecGetLocalSize(localField, &nlocal));
    PetscCall(VecGetLocalSize(globalField, &nlocalOwned));
    PetscCheck
    (
        nlocalOwned == mesh->nOwnedCells*nComponents, mesh->comm, PETSC_ERR_PLIB,
        "local owned field size %d != owned cells * components %d",
        static_cast<int>(nlocalOwned),
        static_cast<int>(mesh->nOwnedCells*nComponents)
    );

    LOG
    (
        1, "[fields] global size %d, local size %d",
        static_cast<int>(nglobal), static_cast<int>(nlocal)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode GhostExchange::destroy()
{
    if (globalField)     { PetscCall(VecDestroy(&globalField)); }
    if (localField)  { PetscCall(DMRestoreLocalVector(mesh->dm, &localField)); }
    if (localSection)  { PetscCall(PetscSectionDestroy(&localSection)); }
    if (globalSection)  { PetscCall(PetscSectionDestroy(&globalSection)); }
    return PETSC_SUCCESS;
}

PetscErrorCode GhostExchange::refresh(std::vector<ConservedState>& tot)
{
    PetscCall(DMGlobalToLocal
    (
        mesh->dm, globalField, INSERT_VALUES, localField
    ));

    PetscCall(localVectorToConserved(localField, tot));

    return PETSC_SUCCESS;
}

PetscErrorCode GhostExchange::commit(const std::vector<ConservedState>& tot)
{
    PetscCall(conservedToGlobalVector(globalField, tot));
    return PETSC_SUCCESS;
}

PetscErrorCode GhostExchange::localVectorToConserved
(
    Vec localVec,
    std::vector<ConservedState>& out
) const
{
    out.resize(mesh->nCells);

    const PetscScalar* arr = nullptr;
    PetscCall(VecGetArrayRead(localVec, &arr));

    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        const PetscInt o = loffset[c];
        ConservedState& w = out[c];
        w.rho  = static_cast<Real>(arr[o]);
        w.rhoU = Vec3
        (
            static_cast<Real>(arr[o + 1]),
            (mesh->dim > 1) ? static_cast<Real>(arr[o + 2]) : Real(0),
            (mesh->dim > 2) ? static_cast<Real>(arr[o + 3]) : Real(0)
        );
        w.rhoE = static_cast<Real>(arr[o + 1 + mesh->dim]);
    }

    PetscCall(VecRestoreArrayRead(localVec, &arr));
    return PETSC_SUCCESS;
}

PetscErrorCode GhostExchange::conservedToGlobalVector
(
    Vec globalVec,
    const std::vector<ConservedState>& in
) const
{
    PetscCheck
    (
        static_cast<PetscInt>(in.size()) == mesh->nCells,
        mesh->comm, PETSC_ERR_ARG_SIZ,
        "conservedToGlobalVector size mismatch"
    );

    PetscScalar* arr = nullptr;
    PetscCall(VecGetArray(globalVec, &arr));

    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (!mesh->isOwned(c)) continue;
        const PetscInt o = goffset[c];
        const ConservedState& w = in[c];
        arr[o] = w.rho;
        for (PetscInt a = 0; a < mesh->dim; ++a)
        {
            arr[o + 1 + a] = w.rhoU[a];
        }
        arr[o + 1 + mesh->dim] = w.rhoE;
    }

    PetscCall(VecRestoreArray(globalVec, &arr));
    return PETSC_SUCCESS;
}

}
