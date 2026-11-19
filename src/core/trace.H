#pragma once

#include <petsc.h>

#include <cstdio>
#include <cstdlib>

namespace wpd
{

inline bool traceEnabled()
{
    static const bool on = []
    {
        const char* v = std::getenv("WPD_TRACE");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline void tracePoint
(
    const char*   file,
    const int     line,
    const PetscInt step,
    const char*   tag
)
{
    std::fprintf
    (
        stderr, "[tr] rank=%d step=%d %s:%d %s\n",
        static_cast<int>(PetscGlobalRank), static_cast<int>(step),
        file, line, tag
    );
    std::fflush(stderr);
}

}

#define WPD_TRACE(step, tag)                                                 \
    do                                                                       \
    {                                                                        \
        if (::wpd::traceEnabled())                                           \
        {                                                                    \
            ::wpd::tracePoint(__FILE__, __LINE__, (step), (tag));            \
        }                                                                    \
    } while (0)
