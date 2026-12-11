#include "config/caseConfig.H"
#include "core/logging.H"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <sstream>

namespace wpd
{

namespace
{
//- J/K, the exact SI value; the only place the gas constant enters.
constexpr Real kBoltzmann = 1.380649e-23;
constexpr Real kPi = 3.14159265358979323846;
}

Props::Props()
:
    dim(2), meshFile(""),
    R(1.0), omega(0.81), alpha(1.0), Tref(1.0), muRef(0.0),
    dRef(0.0),
    nDOF(3),
    //- The initial field is CASE DATA: it is read from the required region
    //- file (initFieldsFile) and has no built-in or default state.
    initFieldsFile(""), initFieldsH5(""),
    refParcelsPerCell(100), moleculeMass(0.0), seed(12345),
    CFL_l(1.0),
    defectTol(1.0e-8),
    //- P1-1 (M1): paper II solves with the Shakhov collision model, so it is
    //- the global default.  'bgk' remains available by name.
    collisionModel("shakhov"), prandtl(2.0/3.0),
    limiter(LimiterKind::vanLeer),
    endTime(0.0), adjustTimeStep(PETSC_FALSE), deltaT(0.0), maxCo(0.4),
    reportInterval(20), writeInterval(0.15), writeEverySteps(0),
    steadyCheck(PETSC_FALSE), steadyTol(1.0e-4), steadyWindow(200),
    steadyMinSteps(1000),
    steadyAverage(PETSC_FALSE), steadyAverageStart(0.0), steadyAverageEnd(0.0),
    wallAccommodation(1.0), wallT(0.0), wallAverage(PETSC_TRUE),
    wallAvgStart(0.2),
    outputFile(""), outputDouble(PETSC_FALSE),
    outputCompression(4), debug(0),
    restartFile(""), restartWrite(PETSC_FALSE)
{}

const char* limiterName(LimiterKind kind)
{
    switch (kind)
    {
        case LimiterKind::vanLeer:   return "vanleer";
        case LimiterKind::minmod:    return "minmod";
        case LimiterKind::mc:        return "mc";
        case LimiterKind::superbee:  return "superbee";
        case LimiterKind::koren:     return "koren";
        case LimiterKind::vanAlbada: return "vanalbada";
        case LimiterKind::none:      return "none";
    }
    return "vanleer";
}

namespace
{

using Dict = std::map<std::string, std::vector<std::string>>;

PetscErrorCode loadDict
(
    MPI_Comm          comm,
    const char*       filename,
    Dict&             dict
)
{
    std::ifstream in(filename);
    PetscCheck
    (
        in.good(), comm, PETSC_ERR_FILE_OPEN,
        "cannot open configuration file '%s'", filename
    );

    std::string line;
    PetscInt lineNo = 0;
    std::map<std::string, PetscInt> firstLine;
    while (std::getline(in, line))
    {
        ++lineNo;
        const std::size_t commentPos = line.find('#');
        if (commentPos != std::string::npos) line.erase(commentPos);
        const std::size_t sl = line.find("//");
        if (sl != std::string::npos) line.erase(sl);

        std::istringstream ss(line);
        std::string key;
        if (!(ss >> key)) continue;

        std::vector<std::string> values;
        std::string v;
        while (ss >> v) values.push_back(v);

        PetscCheck
        (
            !values.empty(), comm, PETSC_ERR_ARG_WRONG,
            "line %d of '%s' has key '%s' without a value",
            static_cast<int>(lineNo), filename, key.c_str()
        );
        auto inserted = firstLine.emplace(key, lineNo);
        PetscCheck
        (
            inserted.second, comm, PETSC_ERR_ARG_WRONG,
            "duplicate key '%s' in '%s': line %d repeats line %d",
            key.c_str(), filename, static_cast<int>(lineNo),
            static_cast<int>(inserted.first->second)
        );
        dict[key] = values;
    }

    return PETSC_SUCCESS;
}

bool has(const Dict& d, const std::string& key)
{
    return d.find(key) != d.end();
}

//- Case-identifying inputs (output path, run duration, sampling count) must be
//- written in input.conf; the solver carries no case defaults for them.
PetscErrorCode requireKeys
(
    MPI_Comm                comm,
    const Dict&             d,
    const char*             filename,
    std::initializer_list<const char*> keys
)
{
    for (const char* key : keys)
    {
        PetscCheck
        (
            has(d, key), comm, PETSC_ERR_ARG_WRONG,
            "'%s' is required in '%s': case data comes from input.conf",
            key, filename
        );
    }
    return PETSC_SUCCESS;
}

PetscInt getInt
(
    const Dict& d,
    const std::string& key,
    const PetscInt def,
    MPI_Comm comm
)
{
    if (!has(d, key)) return def;

    //- comm is the error-reporting communicator: reject a malformed integer
    //- ("nDOF 3x") instead of letting strtol fall through as 0.
    const char* txt = d.at(key)[0].c_str();
    char* end = nullptr;
    const long val = std::strtol(txt, &end, 10);
    PetscCheck
    (
        end != txt && end && *end == '\0', comm, PETSC_ERR_ARG_WRONG,
        "'%s' = '%s' is not an integer", key.c_str(), txt
    );
    return static_cast<PetscInt>(val);
}

[[noreturn]] void configParseError
(
    MPI_Comm          comm,
    const std::string& key,
    const char*        txt,
    const char*        what
)
{
    PetscErrorPrintf
    (
        "configuration error: '%s' = '%s' is not a %s\n",
        key.c_str(), txt, what
    );
    MPI_Abort(comm, PETSC_ERR_ARG_WRONG);
    std::exit(PETSC_ERR_ARG_WRONG);   //- unreachable, silences [[noreturn]]
}

Real getReal
(
    const Dict& d,
    const std::string& key,
    const Real def,
    MPI_Comm comm = PETSC_COMM_SELF
)
{
    if (!has(d, key)) return def;

    const char* txt = d.at(key)[0].c_str();
    char* end = nullptr;
    const double val = std::strtod(txt, &end);
    if (end == txt || (end && *end != '\0') || !std::isfinite(val))
    {
        configParseError(comm, key, txt, "finite real number");
    }
    return static_cast<Real>(val);
}

std::string getStr
(
    const Dict& d,
    const std::string& key,
    const std::string& def
)
{
    if (!has(d, key)) return def;
    return d.at(key)[0];
}

PetscErrorCode getVec3
(
    const Dict& d,
    const std::string& key,
    const Vec3& def,
    MPI_Comm comm,
    Vec3& out
)
{
    out = def;
    if (!has(d, key)) return PETSC_SUCCESS;

    const std::vector<std::string>& v = d.at(key);
    PetscCheck
    (
        v.size() >= 3, comm, PETSC_ERR_ARG_WRONG,
        "'%s' needs three components", key.c_str()
    );
    Real comp[3];
    for (int k = 0; k < 3; ++k)
    {
        const char* txt = v[static_cast<std::size_t>(k)].c_str();
        char* end = nullptr;
        const double val = std::strtod(txt, &end);
        PetscCheck
        (
            end != txt && end && *end == '\0' && std::isfinite(val),
            comm, PETSC_ERR_ARG_WRONG,
            "'%s' component %d = '%s' is not a finite real number",
            key.c_str(), k + 1, txt
        );
        comp[k] = static_cast<Real>(val);
    }
    out = Vec3(comp[0], comp[1], comp[2]);
    return PETSC_SUCCESS;
}

PetscErrorCode parsePatchKind
(
    const std::string& s,
    MPI_Comm comm,
    PatchKind& out
)
{
    //- ONE keyword per kind, no aliases: a boundary type that can be spelled
    //- two ways is a boundary type whose meaning drifts.
    out = PatchKind::undefined;
    if (s == "symmetry")      { out = PatchKind::symmetry;      return PETSC_SUCCESS; }
    if (s == "wedge")         { out = PatchKind::wedge;         return PETSC_SUCCESS; }
    if (s == "slipWall")      { out = PatchKind::slipWall;      return PETSC_SUCCESS; }
    if (s == "isothermalWall"){ out = PatchKind::isothermalWall; return PETSC_SUCCESS; }
    if (s == "adiabaticWall") { out = PatchKind::adiabaticWall; return PETSC_SUCCESS; }
    if (s == "inlet")         { out = PatchKind::inlet;         return PETSC_SUCCESS; }
    if (s == "reservoir")     { out = PatchKind::reservoir;     return PETSC_SUCCESS; }
    if (s == "outlet")        { out = PatchKind::outlet;        return PETSC_SUCCESS; }
    if (s == "vacuum")        { out = PatchKind::vacuum;        return PETSC_SUCCESS; }
    if (s == "periodic")      { out = PatchKind::periodic;      return PETSC_SUCCESS; }

    PetscCheck
    (
        false, comm, PETSC_ERR_ARG_WRONG,
        "unknown patch type '%s' "
        "(symmetry|wedge|slipWall|isothermalWall|adiabaticWall|inlet|reservoir"
        "|outlet|vacuum|periodic)",
        s.c_str()
    );
    return PETSC_SUCCESS;
}

PetscErrorCode loadGmshPhysicalNames
(
    MPI_Comm comm,
    const char* filename,
    std::map<PetscInt, std::string>& names
)
{
    auto parseNames = [&](std::ifstream& in)
    {
        std::string line;
        bool inSection = false;
        PetscInt count = 0, read = 0;
        while (std::getline(in, line))
        {
            if (line.find("$PhysicalNames") != std::string::npos)
            {
                inSection = true;
                continue;
            }
            if (line.find("$EndPhysicalNames") != std::string::npos) break;

            if (!inSection) continue;

            std::istringstream ss(line);
            if (count == 0)
            {
                if (!(ss >> count)) continue;
                continue;
            }

            PetscInt gdim = 0, id = 0;
            std::string name;
            if (ss >> gdim >> id >> std::quoted(name))
            {
                names[id] = name;
                ++read;
            }
            if (read >= count) break;
        }
    };

    std::ifstream in(filename);
    PetscCheck
    (
        in.good(), comm, PETSC_ERR_FILE_OPEN,
        "cannot open Gmsh file '%s'", filename
    );
    parseNames(in);

    if (names.empty())
    {
        //- A plex HDF5 mesh is binary, so the physical groups travel next to
        //- it as '<mesh>.names' (written by examples/mesh_io_test).
        std::ifstream side(std::string(filename) + ".names");
        if (side.good()) parseNames(side);
    }

    return PETSC_SUCCESS;
}

}

PetscErrorCode readProperties
(
    MPI_Comm     comm,
    const char*  filename,
    Props&       props
)
{
    LOG(0, "[properties] reading '%s'", filename);

    Dict d;
    PetscCall(loadDict(comm, filename, d));

    //- Resolve relative file names against the configuration directory, so a
    //- case has the same meaning regardless of the launch working directory.
    const std::filesystem::path cfgDir =
        std::filesystem::path(filename).parent_path();
    auto resolvePath = [&](std::string& p)
    {
        if (!p.empty() && !cfgDir.empty()
            && std::filesystem::path(p).is_relative())
        {
            p = (cfgDir/std::filesystem::path(p)).string();
        }
    };

    PetscCall(requireKeys(comm, d, filename, {"dim"}));
    props.dim  = getInt(d, "dim", 0, comm);
    props.meshFile = getStr(d, "mesh.file", props.meshFile);
    resolvePath(props.meshFile);
    PetscCheck
    (
        !props.meshFile.empty(), comm, PETSC_ERR_ARG_WRONG,
        "mesh.file is required: the mesh is read from an external Gmsh .msh"
    );

    PetscCheck
    (
        !has(d, "rhoRef"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'rhoRef' is not an input -- the density is set by the initial "
        "field and the boundary conditions", filename
    );
    {
        PetscCheck
        (
            !has(d, "R"), comm, PETSC_ERR_ARG_WRONG,
            "'%s': 'R' is not an input -- give the molecule mass in kg as "
            "'moleculeMass'; R = k_B/moleculeMass is derived from it",
            filename
        );
        props.moleculeMass = getReal(d, "moleculeMass", 0.0);
        PetscCheck
        (
            props.moleculeMass > 0, comm, PETSC_ERR_ARG_WRONG,
            "'%s': 'moleculeMass' (kg) is required and must be positive; the "
            "gas is defined by (moleculeMass, dRef, omega, nDOF) as in DSMC",
            filename
        );
        props.R = kBoltzmann/props.moleculeMass;
    }
    PetscCheck
    (
        !has(d, "Lref"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'Lref' is not an input -- Kn is a number of the case, not of "
        "the solver: choose the geometry so that the printed lambda_ref equals "
        "L*Kn (e.g. a cylinder of diameter D with lambda_ref = D*Kn)", filename
    );
    PetscCall(requireKeys(comm, d, filename, {"omega", "nDOF"}));
    props.omega  = getReal(d, "omega", 0.0);
    props.alpha  = getReal(d, "alpha", props.alpha);
    props.Tref   = getReal(d, "Tref", props.Tref);
    props.muRef  = getReal(d, "muRef", 0.0);
    props.dRef   = getReal(d, "dRef", 0.0);
    props.nDOF   = getInt(d, "nDOF", 0, comm);

    PetscCall(requireKeys
    (
        comm, d, filename, {"refParcelsPerCell"}
    ));
    props.refParcelsPerCell = getInt
    (
        d, "refParcelsPerCell", props.refParcelsPerCell, comm
    );
    PetscCheck
    (
        props.refParcelsPerCell > 0,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "refParcelsPerCell=%d must be positive: it is the number of "
        "reference parcels a free-molecular cell carries, so the relative "
        "statistical error of such a cell is 1/sqrt(refParcelsPerCell)",
        static_cast<int>(props.refParcelsPerCell)
    );
    PetscCall(requireKeys(comm, d, filename, {"seed"}));
    props.seed = getInt(d, "seed", 0, comm);
    //- Eq.(50): CFL_l is the local-horizon CFL number.
    props.CFL_l = getReal(d, "CFL_l", props.CFL_l);
    PetscCheck
    (
        props.CFL_l >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "CFL_l (local-horizon CFL number) must be >= 0 (got %g)",
        static_cast<double>(props.CFL_l)
    );

    props.defectTol = getReal(d, "defectTol", props.defectTol);
    PetscCheck
    (
        props.defectTol > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "defectTol must be positive (got %g)",
        static_cast<double>(props.defectTol)
    );

    PetscCall(requireKeys(comm, d, filename, {"collisionModel"}));
    props.collisionModel = getStr
    (
        d, "collisionModel", ""
    );
    PetscCheck
    (
        props.collisionModel == "bgk" || props.collisionModel == "shakhov",
        comm, PETSC_ERR_ARG_WRONG,
        "collisionModel must be 'bgk' or 'shakhov' (got '%s')",
        props.collisionModel.c_str()
    );
    PetscCheck
    (
        has(d, "Pr"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'Pr' is required (no default): 2/3 for a monatomic gas, or the "
        "gas-specific value for a multi-atomic one", filename
    );
    props.prandtl = getReal(d, "Pr", props.prandtl);
    {
        std::string name = getStr(d, "limiter", "vanleer");
        std::string lower(name);
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char ch)
                       { return static_cast<char>(std::tolower(ch)); });
        if      (lower == "vanleer")   props.limiter = LimiterKind::vanLeer;
        else if (lower == "minmod")    props.limiter = LimiterKind::minmod;
        else if (lower == "mc")        props.limiter = LimiterKind::mc;
        else if (lower == "superbee")  props.limiter = LimiterKind::superbee;
        else if (lower == "koren")     props.limiter = LimiterKind::koren;
        else if (lower == "vanalbada") props.limiter = LimiterKind::vanAlbada;
        else if (lower == "none")      props.limiter = LimiterKind::none;
        else
        {
            PetscCheck
            (
                PETSC_FALSE, comm, PETSC_ERR_ARG_WRONG,
                "'%s': limiter '%s' is unknown (vanleer | minmod | mc | "
                "superbee | koren | vanalbada | none)", filename, name.c_str()
            );
        }
    }
    {
        std::string name = getStr(d, "reconstruction", "vanleer");
        std::string lower(name);
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char ch)
                       { return static_cast<char>(std::tolower(ch)); });
        PetscCheck
        (
            lower == "vanleer", comm, PETSC_ERR_ARG_WRONG,
            "'%s': reconstruction '%s' is no longer available -- the weighted "
            "least-squares gradient was removed and 'vanleer' is the only "
            "scheme", filename, name.c_str()
        );
    }
    PetscCheck
    (
        props.prandtl > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "'%s': Pr=%g must be positive", filename,
        static_cast<double>(props.prandtl)
    );
    PetscCheck
    (
        !has(d, "strictConservation"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'strictConservation' is retired -- Eq.(51) is the only state "
        "update, the envelope caps and the realizable-ball / deficit repairs "
        "no longer exist, and an invariant violation aborts",
        filename
    );
    PetscCheck
    (
        props.prandtl > 0,
        comm, PETSC_ERR_ARG_WRONG,
        "Pr must be positive (got %g)",
        static_cast<double>(props.prandtl)
    );

    PetscCall(requireKeys(comm, d, filename, {"endTime"}));
    props.endTime        = getReal(d, "endTime", 0.0);
    //- OpenFOAM-style time control: a fixed global deltaT, or an adaptive
    //- deltaT limited by maxCo.  There is no maximum step count.
    props.adjustTimeStep = static_cast<PetscBool>
    (
        getInt(d, "adjustTimeStep",
               static_cast<PetscInt>(props.adjustTimeStep), comm)
    );
    props.deltaT         = getReal(d, "deltaT", props.deltaT);
    props.maxCo          = getReal(d, "maxCo", props.maxCo);
    PetscCheck
    (
        !has(d, "maxSteps") && !has(d, "maxDeltaT"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'maxSteps'/'maxDeltaT' are retired -- time control is "
        "'deltaT' (fixed step) or 'adjustTimeStep 1' + 'maxCo' (adaptive), "
        "with 'endTime' as the only termination time",
        filename
    );
    props.reportInterval = getInt(d, "reportInterval", props.reportInterval, comm);
    //- reportInterval is used as a modulo in the time loop; zero would be a
    //- division by zero, a negative value would silently never report.
    PetscCheck
    (
        props.reportInterval > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "reportInterval must be positive (got %d)",
        static_cast<int>(props.reportInterval)
    );
    if (props.adjustTimeStep)
    {
        PetscCheck
        (
            props.maxCo > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
            "adjustTimeStep=1 requires maxCo > 0 (got %g)",
            static_cast<double>(props.maxCo)
        );
    }
    else
    {
        PetscCheck
        (
            props.deltaT > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
            "adjustTimeStep=0 requires deltaT > 0 (got %g); give either a "
            "fixed 'deltaT' or 'adjustTimeStep 1' with 'maxCo'",
            static_cast<double>(props.deltaT)
        );
    }
    props.writeInterval  = getReal(d, "writeInterval", props.writeInterval);
    props.writeEverySteps = getInt
    (
        d, "writeEverySteps", props.writeEverySteps, comm
    );

    props.steadyCheck = static_cast<PetscBool>
    (
        getInt(d, "steadyCheck", static_cast<PetscInt>(props.steadyCheck), comm)
    );
    props.steadyTol = getReal(d, "steadyTol", props.steadyTol);
    props.steadyWindow = getInt(d, "steadyWindow", props.steadyWindow, comm);
    props.steadyMinSteps = getInt
    (
        d, "steadyMinSteps", props.steadyMinSteps, comm
    );
    PetscCheck
    (
        props.steadyTol > 0 && props.steadyWindow > 0
        && props.steadyMinSteps >= 0,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "steadyTol/steadyWindow must be positive and steadyMinSteps >= 0"
    );

    props.steadyAverage = static_cast<PetscBool>
    (
        getInt(d, "steadyAverage", static_cast<PetscInt>(props.steadyAverage), comm)
    );
    if (props.steadyAverage)
    {
        props.steadyAverageStart = getReal(d, "steadyAverageStart", 0.0);
        props.steadyAverageEnd   = getReal
        (
            d, "steadyAverageEnd", props.endTime
        );
        PetscCheck
        (
            props.steadyAverageStart >= 0
            && props.steadyAverageEnd > props.steadyAverageStart,
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "steadyAverage requires 0 <= steadyAverageStart < steadyAverageEnd "
            "(got %g, %g)", static_cast<double>(props.steadyAverageStart),
            static_cast<double>(props.steadyAverageEnd)
        );
        PetscCheck
        (
            props.steadyAverageEnd <= props.endTime*(1.0 + 1.0e-12),
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "steadyAverageEnd (%g) must not exceed endTime (%g): the window "
            "cannot contain steps the run never takes",
            static_cast<double>(props.steadyAverageEnd),
            static_cast<double>(props.endTime)
        );
    }
    props.wallT = getReal(d, "wallT", props.Tref);

    PetscCall(requireKeys(comm, d, filename, {"output"}));
    props.outputFile = getStr(d, "output", "");
    props.outputDouble = static_cast<PetscBool>
    (
        getInt(d, "output.precision.double",
               static_cast<PetscInt>(props.outputDouble), comm)
    );
    props.outputCompression = getInt
    (
        d, "output.compression", props.outputCompression, comm
    );
    PetscCheck
    (
        !has(d, "output.format"),
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "'%s': 'output.format' is retired -- the only snapshot backend is "
        "xdmf (parallel HDF5 + XDMF)",
        filename
    );
    props.debug      = getInt(d, "debug", props.debug, comm);
    props.restartFile = getStr(d, "restart.file", props.restartFile);
    //- The field state comes either from the h5 hot-start snapshot or from
    //- the required region file.
    props.initFieldsH5 = getStr(d, "initFields.h5", props.initFieldsH5);
    PetscCheck
    (
        props.initFieldsH5.empty() || !has(d, "initFieldsFile"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'initFields.h5' and 'initFieldsFile' are mutually exclusive",
        filename
    );
    if (props.initFieldsH5.empty())
    {
        PetscCall(requireKeys(comm, d, filename, {"initFieldsFile"}));
        props.initFieldsFile = getStr
        (
            d, "initFieldsFile", props.initFieldsFile
        );
    }
    resolvePath(props.outputFile);
    resolvePath(props.restartFile);
    resolvePath(props.initFieldsFile);
    resolvePath(props.initFieldsH5);
    props.restartWrite = static_cast<PetscBool>
    (
        getInt(d, "restart.write", static_cast<PetscInt>(props.restartWrite),
               comm)
    );

    //- Boundary patches: gmsh.<id|name> <kind>, keyed by the physical groups.
    PetscCall
    (
        loadGmshPhysicalNames
        (comm, props.meshFile.c_str(), props.gmshNames)
    );

    for (const auto& kv : d)
    {
        const std::string& key = kv.first;
        if (key.rfind("gmsh.", 0) != 0) continue;
        const std::string suffix = key.substr(5);
        if (suffix.find('.') != std::string::npos) continue;

        PetscInt id = -1;
        char* end = nullptr;
        const long numeric = std::strtol(suffix.c_str(), &end, 10);
        if (end && *end == '\0')
        {
            id = static_cast<PetscInt>(numeric);
        }
        else
        {
            for (const auto& namePair : props.gmshNames)
            {
                if (namePair.second == suffix) { id = namePair.first; break; }
            }
        }

        PetscCheck
        (
            id >= 0, comm, PETSC_ERR_ARG_WRONG,
            "gmsh boundary '%s' matches no physical group", suffix.c_str()
        );

        PatchKind kind = PatchKind::undefined;
        PetscCall(parsePatchKind(kv.second[0], comm, kind));

        PatchSpec spec;
        spec.kind = kind;
        spec.rho = getReal(d, key + ".rho", 1.0);
        spec.T   = getReal(d, key + ".T", 1.0);
        PetscCall(getVec3(d, key + ".U", spec.U, comm, spec.U));
        spec.accommodation = getReal
        (
            d, key + ".accommodation", spec.accommodation
        );
        PetscCheck
        (
            spec.accommodation <= -1.0
            || (spec.accommodation >= 0 && spec.accommodation <= 1),
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "%s.accommodation must be in [0,1] or <0 (global)", key.c_str()
        );
        spec.wallT = getReal(d, key + ".wallT", spec.wallT);
        PetscCheck
        (
            spec.wallT < 0.0 || spec.wallT > 0.0,
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "%s.wallT must be > 0 (kelvin) or <0 (global)", key.c_str()
        );

        props.gmshPatches[id] = spec;
    }

    PetscCheck
    (
        !props.gmshPatches.empty(), comm, PETSC_ERR_ARG_WRONG,
        "at least one 'gmsh.<group> <kind>' entry is required"
    );

    PetscBool hasDiffuseWall = PETSC_FALSE;
    for (const auto& idSpec : props.gmshPatches)
    {
        const PatchKind kind = idSpec.second.kind;
        if (kind == PatchKind::isothermalWall
            || kind == PatchKind::adiabaticWall)
        {
            hasDiffuseWall = PETSC_TRUE;
            break;
        }
    }
    if (hasDiffuseWall)
    {
        PetscCall(requireKeys(comm, d, filename, {"wallAccommodation"}));
    }
    props.wallAccommodation = getReal
    (
        d, "wallAccommodation", props.wallAccommodation
    );
    PetscCheck
    (
        props.wallAccommodation >= 0 && props.wallAccommodation <= 1,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "wallAccommodation must be in [0,1] (got %g)",
        static_cast<double>(props.wallAccommodation)
    );
    //- Wall-flux time averaging is ON by default; 'wallAverage 0' reports the
    //- instantaneous final-step values instead.
    props.wallAverage = static_cast<PetscBool>
    (
        getInt(d, "wallAverage", static_cast<PetscInt>(props.wallAverage), comm)
    );
    props.wallAvgStart = getReal(d, "wallAvgStart", props.wallAvgStart);
    PetscCheck
    (
        props.wallAvgStart >= 0 && props.wallAvgStart < 1,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "wallAvgStart is the fraction of endTime where the averaging window "
        "opens and must be in [0,1) (got %g)",
        static_cast<double>(props.wallAvgStart)
    );

    PetscCheck
    (
        !has(d, "Kn"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'Kn' is not an input -- choose the geometry so that the printed "
        "lambda_ref equals L*Kn.  Give 'dRef' (m at Tref) or 'muRef' (Pa s at "
        "Tref)", filename
    );
    const bool hasMu = has(d, "muRef");
    const bool hasD  = has(d, "dRef");
    PetscCheck
    (
        hasMu != hasD, comm, PETSC_ERR_ARG_WRONG,
        "'%s': gas needs exactly one of 'dRef' (molecular diameter at Tref, "
        "m) or 'muRef' (dynamic viscosity at Tref, Pa s); %s found",
        filename, (hasMu && hasD) ? "both" : "neither"
    );
    PetscCheck
    (
        props.alpha > 0, comm, PETSC_ERR_ARG_WRONG,
        "'%s': alpha=%g must be positive (alpha = 1 is the VHS limit)",
        filename, static_cast<double>(props.alpha)
    );

    const Real Cw =
        15.0*std::sqrt(kPi)
       /(2.0*(5.0 - 2.0*props.omega)*(7.0 - 2.0*props.omega));

    if (hasD)
    {
        PetscCheck
        (
            props.dRef > 0 && props.Tref > 0 && props.R > 0, comm,
            PETSC_ERR_ARG_WRONG,
            "'%s': dRef=%g m needs positive Tref and R to define mu_ref",
            filename, static_cast<double>(props.dRef)
        );
        //- m = k_B/R, so sqrt(m k_B T_ref) = k_B sqrt(T_ref/R).
        props.muRef = Cw*kBoltzmann*std::sqrt(props.Tref/props.R)
                    /(kPi*props.dRef*props.dRef);
    }
    PetscCheck
    (
        props.muRef > 0, comm, PETSC_ERR_ARG_WRONG,
        "'%s': muRef=%g must be positive",
        filename, static_cast<double>(props.muRef)
    );

    PetscCheck(props.dim == 2 || props.dim == 3, comm,
               PETSC_ERR_ARG_WRONG, "dim must be 2 or 3");
    PetscCheck(props.R > 0 && props.nDOF >= props.dim, comm,
               PETSC_ERR_ARG_WRONG, "invalid gas model");
    PetscCheck(props.writeEverySteps >= 0, comm, PETSC_ERR_ARG_WRONG,
               "writeEverySteps must be non-negative");
    PetscCheck(props.endTime > 0, comm, PETSC_ERR_ARG_WRONG,
               "endTime must be positive");
    PetscCheck(props.maxCo > 0, comm, PETSC_ERR_ARG_WRONG,
               "maxCo must be positive");

    debugLevel() = static_cast<int>(props.debug);

    PetscCall(printProperties(props));
    return PETSC_SUCCESS;
}

Real Props::meanFreePath(const Real rho) const
{
    if (!(rho > 0)) return Real(0);

    const Real lamVss = 0.5*(alpha + 1.0);
    if (dRef > 0)
    {
        return lamVss*kBoltzmann
             /(std::sqrt(2.0)*rho*R*kPi*dRef*dRef);
    }
    const Real Cw =
        15.0*std::sqrt(kPi)
       /(2.0*(5.0 - 2.0*omega)*(7.0 - 2.0*omega));
    return lamVss*muRef/(std::sqrt(2.0)*Cw*rho*std::sqrt(R*Tref));
}

PetscErrorCode printProperties(const Props& props)
{
    if (props.dRef > 0)
    {
        LOG
        (
            0,
            "[properties] gas m0=%.9e kg -> R=%.6f J/(kg K) nDOF=%d omega=%g "
            "alpha=%g d_ref=%.6e m Tref=%g -> muRef=%.6e",
            static_cast<double>(props.moleculeMass),
            static_cast<double>(props.R), static_cast<int>(props.nDOF),
            static_cast<double>(props.omega), static_cast<double>(props.alpha),
            static_cast<double>(props.dRef),
            static_cast<double>(props.Tref), static_cast<double>(props.muRef)
        );
    }
    else
    {
        LOG
        (
            0,
            "[properties] gas m0=%.9e kg -> R=%.6f J/(kg K) nDOF=%d omega=%g "
            "alpha=%g muRef=%.6e (input)",
            static_cast<double>(props.moleculeMass),
            static_cast<double>(props.R), static_cast<int>(props.nDOF),
            static_cast<double>(props.omega), static_cast<double>(props.alpha),
            static_cast<double>(props.muRef)
        );
    }
    LOG
    (
        0, "[properties] collision model=%s Pr=%g reconstruction=vanleer "
        "(limiter=%s)",
        props.collisionModel.c_str(), static_cast<double>(props.prandtl),
        limiterName(props.limiter)
    );
    LOG
    (
        0, "[properties] wall closure=half-space characteristic integral "
        "(A0/A1 ray sum on the wall, mass-balanced, particle MC reflection)"
    );
    LOG
    (
        0,
        "[properties] particles refParcelsPerCell=%d (relative "
        "statistical error ~%.4g per free-molecular cell), m_mol=%.6e kg "
        "seed=%d",
        static_cast<int>(props.refParcelsPerCell),
        1.0/std::sqrt(static_cast<double>(props.refParcelsPerCell)),
        static_cast<double>(props.moleculeMass),
        static_cast<int>(props.seed)
    );
    LOG
    (
        0, "[properties] time endTime=%g adjustTimeStep=%d deltaT=%g maxCo=%g "
        "writeEverySteps=%d",
        static_cast<double>(props.endTime),
        static_cast<int>(props.adjustTimeStep),
        static_cast<double>(props.deltaT),
        static_cast<double>(props.maxCo),
        static_cast<int>(props.writeEverySteps)
    );
    if (!props.restartFile.empty() || props.restartWrite)
    {
        LOG
        (
            0, "[properties] restart file='%s' write=%d",
            props.restartFile.c_str(), static_cast<int>(props.restartWrite)
        );
    }
    if (props.steadyCheck || props.steadyAverage)
    {
        LOG
        (
            0, "[properties] steady check=%d tol=%g window=%d minSteps=%d",
            static_cast<int>(props.steadyCheck),
            static_cast<double>(props.steadyTol),
            static_cast<int>(props.steadyWindow),
            static_cast<int>(props.steadyMinSteps)
        );
    }
    LOG
    (
        0, "[properties] mesh.file='%s' output='%s'",
        props.meshFile.c_str(), props.outputFile.c_str()
    );

    for (const auto& kv : props.gmshPatches)
    {
        auto nit = props.gmshNames.find(kv.first);
        const std::string name = (nit != props.gmshNames.end())
            ? nit->second
            : std::to_string(kv.first);
        LOG
        (
            1, "[properties] gmsh group %s (id %d) = %s",
            name.c_str(), static_cast<int>(kv.first),
            patchKindName(kv.second.kind)
        );
    }

    return PETSC_SUCCESS;
}

//- Centralized case-data validation, called once after the case is read.
//- Mesh-dependent checks (wall patches) are not possible here: no mesh.
PetscErrorCode Props::validate() const
{
    PetscCheck
    (
        !meshFile.empty(), PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "meshFile must not be empty"
    );
    PetscCheck
    (
        endTime > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "endTime must be positive"
    );
    PetscCheck
    (
        adjustTimeStep ? maxCo > 0 : deltaT > 0,
        PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "adjustTimeStep requires maxCo > 0, otherwise deltaT > 0"
    );
    PetscCheck
    (
        CFL_l > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "CFL_l must be positive"
    );
    PetscCheck
    (
        refParcelsPerCell > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "refParcelsPerCell must be positive"
    );
    PetscCheck
    (
        nDOF >= 2 && nDOF <= 5, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "nDOF must be in [2,5]"
    );
    PetscCheck
    (
        R > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "R must be positive"
    );
    PetscCheck
    (
        collisionModel == "bgk" || collisionModel == "shakhov",
        PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "collisionModel must be 'bgk' or 'shakhov'"
    );
    PetscCheck
    (
        defectTol > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "defectTol must be positive"
    );
    PetscCheck
    (
        reportInterval > 0, PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "reportInterval must be positive"
    );
    PetscCheck
    (
        wallAccommodation >= 0 && wallAccommodation <= 1,
        PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
        "wallAccommodation must be in [0,1]"
    );

    return PETSC_SUCCESS;
}

}
