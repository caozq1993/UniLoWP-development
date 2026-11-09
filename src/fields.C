#include "fields.H"
#include "logging.H"

namespace wpd
{

Fields::Fields()
:
    mesh(nullptr), gsec(nullptr), lsec(nullptr), ncomp(0),
    W(nullptr), Wc(nullptr), Wp(nullptr),
    Wloc(nullptr), Wcloc(nullptr), Wploc(nullptr)
{}

Fields::~Fields()
{
    // Released explicitly by destroy().
}

PetscErrorCode Fields::create(Mesh& meshIn, const PetscInt ncompIn)
{
    mesh  = &meshIn;
    ncomp = ncompIn;

    LOG
    (
        0, "[fields] creating %d-component fields on %d local cells "
           "(%d owned)",
        static_cast<int>(ncomp), static_cast<int>(mesh->nCells),
        static_cast<int>(mesh->nOwnedCells)
    );

    //- Global section: owned cells only.
    PetscCall(PetscSectionCreate(mesh->comm, &gsec));
    PetscCall(PetscSectionSetChart(gsec, mesh->cellStart, mesh->cellEnd));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscCall(PetscSectionSetDof
        (
            gsec, mesh->cellPoint(c),
            mesh->owned(c) ? ncomp : 0
        ));
    }
    PetscCall(PetscSectionSetUp(gsec));

    //- Local section: owned + ghost cells.
    PetscCall(PetscSectionCreate(mesh->comm, &lsec));
    PetscCall(PetscSectionSetChart(lsec, mesh->cellStart, mesh->cellEnd));
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscCall(PetscSectionSetDof(lsec, mesh->cellPoint(c), ncomp));
    }
    PetscCall(PetscSectionSetUp(lsec));

    PetscCall(DMSetGlobalSection(mesh->dm, gsec));
    PetscCall(DMSetLocalSection(mesh->dm, lsec));

    PetscCall(DMCreateGlobalVector(mesh->dm, &W));
    PetscCall(DMCreateGlobalVector(mesh->dm, &Wc));
    PetscCall(DMCreateGlobalVector(mesh->dm, &Wp));

    PetscCall(DMGetLocalVector(mesh->dm, &Wloc));
    PetscCall(DMGetLocalVector(mesh->dm, &Wcloc));
    PetscCall(DMGetLocalVector(mesh->dm, &Wploc));

    PetscCall(PetscObjectSetName(reinterpret_cast<PetscObject>(W),  "W_tot"));
    PetscCall(PetscObjectSetName(reinterpret_cast<PetscObject>(Wc), "W_C"));
    PetscCall(PetscObjectSetName(reinterpret_cast<PetscObject>(Wp), "W_U"));

    goffset.assign(mesh->nCells, -1);
    loffset.assign(mesh->nCells, -1);
    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        PetscInt off = -1;
        PetscCall(PetscSectionGetOffset(lsec, mesh->cellPoint(c), &off));
        PetscCheck
        (
            off >= 0, mesh->comm, PETSC_ERR_PLIB,
            "local section has no dof for cell %d", static_cast<int>(c)
        );
        loffset[c] = off;

        if (mesh->owned(c))
        {
            PetscCall(PetscSectionGetOffset(gsec, mesh->cellPoint(c), &off));
            PetscCheck
            (
                off >= 0, mesh->comm, PETSC_ERR_PLIB,
                "global section has no dof for owned cell %d",
                static_cast<int>(c)
            );
            goffset[c] = off;
        }
    }

    PetscCall(VecZeroEntries(W));
    PetscCall(VecZeroEntries(Wc));
    PetscCall(VecZeroEntries(Wp));
    PetscCall(VecZeroEntries(Wloc));
    PetscCall(VecZeroEntries(Wcloc));
    PetscCall(VecZeroEntries(Wploc));

    PetscInt nglobal = 0, nlocal = 0, nlocalOwned = 0;
    PetscCall(VecGetSize(W, &nglobal));
    PetscCall(VecGetLocalSize(Wloc, &nlocal));
    PetscCall(VecGetLocalSize(W, &nlocalOwned));
    PetscCheck
    (
        nlocalOwned == mesh->nOwnedCells*ncomp, mesh->comm, PETSC_ERR_PLIB,
        "local owned field size %d != nOwned*ncomp %d",
        static_cast<int>(nlocalOwned),
        static_cast<int>(mesh->nOwnedCells*ncomp)
    );

    LOG
    (
        1, "[fields] global size %d, local size %d",
        static_cast<int>(nglobal), static_cast<int>(nlocal)
    );

    return PETSC_SUCCESS;
}

PetscErrorCode Fields::destroy()
{
    if (W)     { PetscCall(VecDestroy(&W)); }
    if (Wc)    { PetscCall(VecDestroy(&Wc)); }
    if (Wp)    { PetscCall(VecDestroy(&Wp)); }
    if (Wloc)  { PetscCall(DMRestoreLocalVector(mesh->dm, &Wloc)); }
    if (Wcloc) { PetscCall(DMRestoreLocalVector(mesh->dm, &Wcloc)); }
    if (Wploc) { PetscCall(DMRestoreLocalVector(mesh->dm, &Wploc)); }
    if (lsec)  { PetscCall(PetscSectionDestroy(&lsec)); }
    if (gsec)  { PetscCall(PetscSectionDestroy(&gsec)); }
    return PETSC_SUCCESS;
}

PetscErrorCode Fields::refresh
(
    std::vector<Cons>& tot,
    std::vector<Cons>& wave,
    std::vector<Cons>& wp
)
{
    PetscCall(DMGlobalToLocal
    (
        mesh->dm, W, INSERT_VALUES, Wloc
    ));
    PetscCall(DMGlobalToLocal
    (
        mesh->dm, Wc, INSERT_VALUES, Wcloc
    ));
    PetscCall(DMGlobalToLocal
    (
        mesh->dm, Wp, INSERT_VALUES, Wploc
    ));

    PetscCall(toConsLocal(Wloc, tot));
    PetscCall(toConsLocal(Wcloc, wave));
    PetscCall(toConsLocal(Wploc, wp));

    return PETSC_SUCCESS;
}

PetscErrorCode Fields::commit
(
    const std::vector<Cons>& tot,
    const std::vector<Cons>& wave,
    const std::vector<Cons>& wp
)
{
    PetscCall(fromConsGlobal(W, tot));
    PetscCall(fromConsGlobal(Wc, wave));
    PetscCall(fromConsGlobal(Wp, wp));
    return PETSC_SUCCESS;
}

PetscErrorCode Fields::toConsLocal
(
    Vec localVec,
    std::vector<Cons>& out
) const
{
    out.resize(mesh->nCells);

    const PetscScalar* arr = nullptr;
    PetscCall(VecGetArrayRead(localVec, &arr));

    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        const PetscInt o = loffset[c];
        Cons& w = out[c];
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

PetscErrorCode Fields::fromConsGlobal
(
    Vec globalVec,
    const std::vector<Cons>& in
) const
{
    PetscCheck
    (
        static_cast<PetscInt>(in.size()) == mesh->nCells,
        mesh->comm, PETSC_ERR_ARG_SIZ,
        "fromConsGlobal size mismatch"
    );

    PetscScalar* arr = nullptr;
    PetscCall(VecGetArray(globalVec, &arr));

    for (PetscInt c = 0; c < mesh->nCells; ++c)
    {
        if (!mesh->owned(c)) continue;
        const PetscInt o = goffset[c];
        const Cons& w = in[c];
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
