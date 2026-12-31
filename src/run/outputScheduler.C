#include "run/outputScheduler.H"

#include <cstdio>
#include <filesystem>
#include <string>

namespace unilowp
{

std::string OutputScheduler::stampedFilename
(
    const std::string& f,
    const PetscInt     step
) const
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
}

std::string OutputScheduler::collectionStem(const std::string& f) const
{
    std::filesystem::path p(f);
    p.replace_extension("");
    return p.string();
}

bool OutputScheduler::isDue(const PetscInt step, const Real time)
{
    if (props.writeEverySteps > 0)
    {
        if (step % props.writeEverySteps == 0)
        {
            lastWritten = time;
            return true;
        }
        return false;
    }

    if (time >= nextWrite - TIME_ROUND_EPS)
    {
        lastWritten = time;
        nextWrite += (props.writeInterval > 0)
                   ? props.writeInterval : GREAT;
        return true;
    }
    return false;
}

}
