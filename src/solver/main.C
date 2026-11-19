#include <petsc.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "core/logging.H"
#include "solver/solver.H"
#include "config/properties.H"

using namespace wpd;

int main(int argc, char** argv)
{
    PetscCall(PetscInitialize(&argc, &argv, nullptr, nullptr));

    const auto wallStart = std::chrono::steady_clock::now();

    MPI_Comm comm = PETSC_COMM_WORLD;

    char cfg[PETSC_MAX_PATH_LEN] = "wpd.conf";
    if (argc > 1)
    {
        std::snprintf(cfg, sizeof(cfg), "%s", argv[1]);
    }
    else
    {
        PetscBool set = PETSC_FALSE;
        PetscCall(PetscOptionsGetString
        (
            nullptr, nullptr, "-config", cfg, sizeof(cfg), &set
        ));
    }

    LOG
    (
        0, "[main] Solver starting, config='%s', ranks=%d",
        cfg, static_cast<int>(PetscGlobalSize)
    );

    Props props;
    PetscCall(readProperties(comm, cfg, props));

    //- Constructs the DMPlex mesh.
    Mesh mesh;
    PetscCall(mesh.create(comm, props));

    //- Initializes the solver.
    Solver solver(mesh, props);
    PetscCall(solver.initialize());

    if (!props.restartFile.empty()
        && std::filesystem::exists(props.restartFile))
    {
        PetscCall(solver.readRestart(props.restartFile));
    }

    Totals book0;
    PetscCall(solver.totalsBook(book0));
    const Real mass0   = book0.mass;
    const Real energy0 = book0.energy;

    PetscCall(solver.report("initial"));

    //- Interval snapshots carry the step index so the transient can be
    //- inspected afterwards; the write at endTime keeps the plain name.
    auto stamped = [](const std::string& f, const PetscInt step)
    {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "_%06d", static_cast<int>(step));
        const std::size_t dot = f.rfind('.');
        const std::size_t slash = f.find_last_of('/');
        if (dot == std::string::npos
            || (slash != std::string::npos && dot < slash))
        {
            return f + buf;
        }
        return f.substr(0, dot) + buf + f.substr(dot);
    };

    Real nextWrite = (props.writeInterval > 0)
                   ? props.writeInterval : GREAT_;
    Real lastWritten = -1;

    //- Initial-moment snapshot (t = 0) so the transient record has a frame
    //- before the first step; only in the step-based output mode.
    if (props.writeEverySteps > 0)
    {
        PetscCall(solver.writeState(stamped(props.outputFile, 0)));
    }

    PetscInt stepGuard = 0;
    const PetscInt stepGuardLimit = 20000000;

    auto stage = [&](const char* label, PetscErrorCode ierr) -> PetscErrorCode
    {
        if (!ierr) return PETSC_SUCCESS;
        std::fprintf
        (
            stderr, "[fatal] rank=%d step=%d t=%.6e stage=%s ierr=%d\n",
            static_cast<int>(PetscGlobalRank),
            static_cast<int>(solver.currentStep()),
            static_cast<double>(solver.currentTime()), label,
            static_cast<int>(ierr)
        );
        std::fflush(stderr);
        return ierr;
    };

    while (solver.currentTime() < props.endTime - 1.0e-14)
    {
        //- Check time-step
        ++stepGuard;
        if (stepGuard > stepGuardLimit)
        {
            char msg[256];
            std::snprintf
            (
                msg, sizeof(msg),
                "time-step loop exceeded the internal safety guard of %d steps "
                "at t=%.6e (endTime=%.6e); check deltaT/adjustTimeStep",
                static_cast<int>(stepGuardLimit),
                static_cast<double>(solver.currentTime()),
                static_cast<double>(props.endTime)
            );
            PetscCall(wpd::fatal
            (
                comm, __LINE__, __FILE__, PETSC_ERR_CONV_FAILED, msg
            ));
        }

        Real dt = 0;
        PetscCall(stage("computeDeltaT", solver.computeDeltaT(dt)));

        const Real remaining = props.endTime - solver.currentTime();
        if (dt > remaining) dt = remaining;

        PetscCheck
        (
            dt > 1.0e-14 && std::isfinite(dt), comm, PETSC_ERR_FP,
            "invalid time step %.6e at t=%.6e",
            static_cast<double>(dt), static_cast<double>(solver.currentTime())
        );

        //- Evolve the solution
        PetscCall(stage("evolution", solver.evolution(dt)));
        //- Check for steady-state
        PetscCall(stage("checkSteady", solver.checkSteady()));

        if (solver.currentStep() % props.reportInterval == 0)
        {
            PetscCall(stage("report", solver.report("step")));
        }

        if (props.writeEverySteps > 0
            && solver.currentStep() % props.writeEverySteps == 0)
        {
            PetscCall(stage("writeState", solver.writeState
            (
                stamped(props.outputFile, solver.currentStep())
            )));
            lastWritten = solver.currentTime();
        }
        else if (props.writeEverySteps <= 0
                 && solver.currentTime() >= nextWrite - 1.0e-14)
        {
            PetscCall(stage("writeState", solver.writeState
            (
                stamped(props.outputFile, solver.currentStep())
            )));
            lastWritten = solver.currentTime();
            nextWrite += (props.writeInterval > 0)
                       ? props.writeInterval : GREAT_;
        }

        if (solver.steadyReached()) break;
    }

    if (lastWritten < props.endTime - 1.0e-14)
    {
        PetscCall(stage("writeState-final", solver.writeState(props.outputFile)));
    }

    if (props.restartWrite && !props.restartFile.empty())
    {
        PetscCall(stage("writeRestart", solver.writeRestart(props.restartFile)));
    }

    PetscCall(stage("report-final", solver.report("final")));

    {
        Totals book, part;
        PetscCall(stage("totalsBook", solver.totalsBook(book)));
        PetscCall(stage("totalsParticle", solver.totalsParticle(part)));

        const auto wallEnd = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>
        (
            wallEnd - wallStart
        ).count();

        //- cloud.count() is the RANK-LOCAL population; the summary must not
        //- quote it as the global parcel count.
        PetscInt nParG = solver.particleCount();
        PetscCallMPI(MPI_Allreduce
        (
            MPI_IN_PLACE, &nParG, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD
        ));
        LOG
        (
            0,
            "[main] done: steps=%d t=%.6e particles=%d wall=%.3f s",
            static_cast<int>(solver.currentStep()),
            static_cast<double>(solver.currentTime()),
            static_cast<int>(nParG),
            seconds
        );
        LOG
        (
            0,
            "[main] drift: mass=%.12e energy=%.12e (initial m=%.12e e=%.12e)",
            static_cast<double>(book.mass - mass0),
            static_cast<double>(book.energy - energy0),
            static_cast<double>(mass0), static_cast<double>(energy0)
        );
        //- The particle channel against the macroscopic ledger: the wave
        //- channel is book - particle, so this line is the split audit.
        LOG
        (
            0,
            "[main] particle channel: m=%.12e e=%.12e (book m=%.12e "
            "e=%.12e)",
            static_cast<double>(part.mass),
            static_cast<double>(part.energy),
            static_cast<double>(book.mass),
            static_cast<double>(book.energy)
        );
        //- Ledger of the representation switches: every particleOnly cell
        //- replaces Eq.(51) by U := P, and the discarded balance is summed
        //- here.  It is reported, never fed back.
        LOG
        (
            0,
            "[main] defect (U:=P): mass=%.12e momentum=%.12e energy=%.12e",
            static_cast<double>(solver.defectMassTotal()),
            static_cast<double>(solver.defectMomTotal()),
            static_cast<double>(solver.defectEnergyTotal())
        );
    }

    PetscCall(stage("solver.finalize", solver.finalize()));
    PetscCall(stage("mesh.destroy", mesh.destroy()));

    PetscCall(stage("PetscFinalize", PetscFinalize()));
    return 0;
}
