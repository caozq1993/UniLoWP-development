//- Composition root: it reads the configuration, builds the mesh and the
//- run layer and hands control over.  No algorithm decisions live here.
#include <petsc.h>

#include <cstdio>
#include <filesystem>
#include <string>

#include "config/caseConfig.H"
#include "core/mesh.H"
#include "run/runLoop.H"

static char help[] = "UniLoWP: unified local horizon wave-particle solver\n"
                     "  unilowp <input.conf>\n";

int main(int argc, char** argv)
{
    PetscErrorCode ierr = PetscInitialize
    (
        &argc, &argv, nullptr, help
    );
    if (ierr) return ierr;

    {
        unilowp::CaseConfig props;
        const char* configFile = (argc > 1) ? argv[1] : "input.conf";

        ierr = unilowp::readCaseConfig(PETSC_COMM_WORLD, configFile, props);
        CHKERRQ(ierr);

        unilowp::Mesh mesh;
        ierr = mesh.create(PETSC_COMM_WORLD, props);
        CHKERRQ(ierr);

        unilowp::RunLoop loop(mesh, props);

        ierr = loop.initialize();
        CHKERRQ(ierr);

        //- Hot restart (the binary restart file of a previous run) takes
        //- precedence over the initial-field path.  When `restart.write` is
        //- on, a missing file starts a fresh run that writes its first
        //- restart at the next output/final point.
        if (!props.restartFile.empty())
        {
            if (std::filesystem::exists(props.restartFile))
            {
                ierr = loop.readRestart(props.restartFile);
                CHKERRQ(ierr);
            }
            else if (!props.restartWrite)
            {
                PetscErrorPrintf
                (
                    "restart file '%s' does not exist\n",
                    props.restartFile.c_str()
                );
                ierr = PETSC_ERR_FILE_OPEN;
                CHKERRQ(ierr);
            }
        }

        ierr = loop.run();
        CHKERRQ(ierr);

        ierr = loop.finalAudit();
        CHKERRQ(ierr);

        ierr = loop.finalize();
        CHKERRQ(ierr);

        ierr = mesh.destroy();
        CHKERRQ(ierr);
    }

    ierr = PetscFinalize();
    if (ierr) return ierr;
    return 0;
}
