#ifndef LOGGING_H
#define LOGGING_H

#include <petsc.h>

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

namespace wpd
{

//- Runtime debug verbosity: 0 = milestones only, 1 = per-step audits,
//  2 = per-face / per-cell diagnostics.  Set from the case configuration.
inline int& debugLevel()
{
    static int level = 0;
    return level;
}

//- By default levels <= 2 print from rank 0 only: every collectible
//- aggregate (step context, flux budgets, sampler split, update health) is
//- already global, and an un-gated parallel run otherwise writes one
//- identical line per rank per step.  Set LOG_ALL=1 to see every rank
//- (used when debugging a rank-local asymmetry); owner-specific traces
//- (a worst cell on its owning rank) use LOG_ANY instead.
inline bool& logAllRanks()
{
    static bool all = []()
    {
        const char* v = std::getenv("LOG_ALL");
        return v && *v && std::string(v) != "0";
    }();
    return all;
}

//- Short prefix policy: milestones and per-report rows print as "[INFO] ",
//  diagnostics at level 2 keep "[DEBUG][file:line] " so they remain locatable,
//  warnings print as "[WARN] " regardless of the configured verbosity.
inline void logMessage
(
    const char* file,
    const int   line,
    const int   level,
    const bool  anyRank,
    const char* fmt,
    ...
)
{
    if (level > debugLevel()) return;
    if (!anyRank && level <= 2 && PetscGlobalRank != 0
        && !logAllRanks()) return;

    if (level >= 2)
    {
        const char* base = file;
        for (const char* p = file; *p; ++p)
        {
            if (*p == '/') base = p + 1;
        }
        std::printf("[DEBUG][%s:%d] ", base, line);
    }
    else if (anyRank && PetscGlobalRank != 0)
    {
        std::printf("[INFO r%d] ", PetscGlobalRank);
    }
    else
    {
        std::printf("[INFO] ");
    }

    va_list args;
    va_start(args, fmt);
    std::vprintf(fmt, args);
    va_end(args);

    std::printf("\n");
    std::fflush(stdout);
}

//- Warnings are never suppressed by the verbosity level: a failed fallback
//- or an unclassified face matters even in the quiet default output.
inline void warnMessage(const char* fmt, ...)
{
    if (PetscGlobalRank != 0 && !logAllRanks()) return;

    std::printf("[WARN] ");

    va_list args;
    va_start(args, fmt);
    std::vprintf(fmt, args);
    va_end(args);

    std::printf("\n");
    std::fflush(stdout);
}

//- Fatal helper used by every guarded loop: prints file/line and returns the
//- PETSc error code so the caller can PetscCall it (never hangs).
inline PetscErrorCode fatal
(
    MPI_Comm    comm,
    const int   line,
    const char* file,
    PetscErrorCode ierr,
    const char* msg
)
{
    PetscError
    (
        comm, line, "wpd", file, ierr, PETSC_ERROR_INITIAL, "%s", msg
    );
    return ierr;
}

//- Loop guard: returns immediately with a descriptive PETSc error when the
//- iteration budget is exceeded (infinite-loop prevention mandate).
#define GUARD_ITER(it, maxIt, comm, what)                                    \
    do                                                                       \
    {                                                                        \
        if ((it) > static_cast<PetscInt>(maxIt))                             \
        {                                                                    \
            return ::wpd::fatal                                              \
            (                                                                \
                (comm), __LINE__, __FILE__, PETSC_ERR_CONV_FAILED,           \
                "iteration limit exceeded: " what                            \
            );                                                               \
        }                                                                    \
    } while (0)

}

//- Default: honoured on rank 0 (or every rank with LOG_ALL=1).
#define LOG(level, ...) \
    ::wpd::logMessage(__FILE__, __LINE__, (level), false, __VA_ARGS__)

//- Owner-specific trace: honoured on whichever rank holds the condition
//- (e.g. the cell that sets the CFL step), regardless of the rank filter.
#define LOG_ANY(level, ...) \
    ::wpd::logMessage(__FILE__, __LINE__, (level), true, __VA_ARGS__)

//- Always-visible warning (not gated by the debug level).
#define WARN(...) ::wpd::warnMessage(__VA_ARGS__)

#endif
