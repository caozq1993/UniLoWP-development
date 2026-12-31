#include "config/caseConfig.H"
#include "core/logging.H"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <set>
#include <sstream>

namespace unilowp
{

namespace
{
//- J/K, the exact SI value; the only place the gas constant enters.
constexpr Real BOLTZMANN_CONSTANT = 1.380649e-23;
constexpr Real MATH_PI = 3.14159265358979323846;
}

CaseConfig::CaseConfig()
:
    dim(2), meshFile(""),
    R(1.0), omega(0.81), alpha(1.0), referenceTemperature(1.0), referenceViscosity(0.0),
    referenceDiameter(0.0),
    nDOF(3),
    //- The initial field is CASE DATA: it is read from the required region
    //- file (initFieldsFile) and has no built-in or default state.
    initFieldsFile(""), initFieldsHdf5(""),
    refParcelsPerCell(100), moleculeMass(0.0), seed(12345),
    CFL_l(1.0),
    defectTol(1.0e-8),
    //- P1-1 (M1): paper II solves with the Shakhov collision model, so it is
    //- the global default.  'bgk' remains available by name.
    collisionModel("shakhov"), prandtl(2.0/3.0),
    shakhovQMax(0.2), parcelCapFactor(100.0),
    limiter(LimiterKind::venkatakrishnan),
    endTime(0.0), adjustTimeStep(PETSC_TRUE), deltaT(0.0), maxCo(0.4),
    reportInterval(20), writeInterval(0.15), writeEverySteps(0),
    maxMigrationRounds(0), quietBackground(PETSC_TRUE),
    steadyCheck(PETSC_FALSE), steadyTol(1.0e-4), steadyWindow(200),
    steadyMinSteps(1000), steadyConsecutive(3),
    onlineAverage(PETSC_FALSE), averageStartTime(0.0), averageEndTime(0.0),
    wallAccommodation(1.0), wallT(0.0),
    outputFile(""), outputDoublePrecision(PETSC_FALSE),
    outputCompression(4), debug(PETSC_FALSE), debugLevel(1),
    restartFile(""), restartWrite(PETSC_FALSE)
{}

const char* limiterName(LimiterKind kind)
{
    switch (kind)
    {
        case LimiterKind::venkatakrishnan: return "venkatakrishnan";
        case LimiterKind::vanLeer:   return "vanleer";
        case LimiterKind::minmod:    return "minmod";
        case LimiterKind::mc:        return "mc";
        case LimiterKind::superbee:  return "superbee";
        case LimiterKind::koren:     return "koren";
        case LimiterKind::vanAlbada: return "vanalbada";
        case LimiterKind::none:      return "none";
    }
    return "venkatakrishnan";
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

[[noreturn]] void configParseError
(
    MPI_Comm          comm,
    const std::string& key,
    const char*        txt,
    const char*        what
);

PetscInt getInt
(
    const Dict& d,
    const std::string& key,
    const PetscInt def,
    MPI_Comm comm
)
{
    if (!has(d, key)) return def;

    const char* txt = d.at(key)[0].c_str();
    if (d.at(key).size() != 1)
    {
        configParseError(comm, key, txt, "a single integer value");
    }
    //- comm is the error-reporting communicator: reject a malformed integer
    //- ("nDOF 3x") instead of letting strtol fall through as 0.
    char* end = nullptr;
    errno = 0;
    const long val = std::strtol(txt, &end, 10);
    if (errno == ERANGE || end == txt || !end || *end != '\0')
    {
        configParseError(comm, key, txt, "an integer");
    }
    return static_cast<PetscInt>(val);
}

PetscBool getBool
(
    const Dict& d,
    const std::string& key,
    const PetscBool def,
    MPI_Comm comm
)
{
    if (!has(d, key)) return def;

    if (d.at(key).size() != 1)
    {
        configParseError
        (
            comm, key, d.at(key)[0].c_str(), "a single switch value"
        );
    }
    std::string txt = d.at(key)[0];
    std::transform
    (
        txt.begin(), txt.end(), txt.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
    );
    if (txt == "on")  return PETSC_TRUE;
    if (txt == "off") return PETSC_FALSE;

    //- PetscCheck returns an integer error code, which cannot be converted to
    //- PetscBool in this value-returning parser; configParseError aborts.
    configParseError
    (
        comm, key, d.at(key)[0].c_str(),
        "valid switch; use 'on' or 'off' "
        "(numeric 0/1 and true/false are not accepted)"
    );
    return PETSC_FALSE;
}

const char* onOffName(const PetscBool value)
{
    return value ? "on" : "off";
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
    MPI_Comm comm = PETSC_COMM_WORLD
)
{
    if (!has(d, key)) return def;

    const char* txt = d.at(key)[0].c_str();
    if (d.at(key).size() != 1)
    {
        configParseError(comm, key, txt, "a single real value");
    }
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
    const std::string& def,
    MPI_Comm comm = PETSC_COMM_WORLD
)
{
    if (!has(d, key)) return def;
    if (d.at(key).size() != 1)
    {
        configParseError
        (
            comm, key, d.at(key)[0].c_str(), "a single string value"
        );
    }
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
        v.size() == 3, comm, PETSC_ERR_ARG_WRONG,
        "'%s' needs exactly three components (got %d)",
        key.c_str(), static_cast<int>(v.size())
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
    if (s == "adiabaticSpecularWall")  { out = PatchKind::adiabaticSpecularWall;  return PETSC_SUCCESS; }
    if (s == "isothermalWall"){ out = PatchKind::isothermalWall; return PETSC_SUCCESS; }
    if (s == "inlet")         { out = PatchKind::inlet;         return PETSC_SUCCESS; }
    if (s == "subsonicInlet") { out = PatchKind::subsonicInlet; return PETSC_SUCCESS; }
    if (s == "reservoir")     { out = PatchKind::reservoir;     return PETSC_SUCCESS; }
    if (s == "outlet")             { out = PatchKind::outlet;             return PETSC_SUCCESS; }
    if (s == "zeroGradientOutlet") { out = PatchKind::zeroGradientOutlet; return PETSC_SUCCESS; }
    if (s == "periodic")           { out = PatchKind::periodic;           return PETSC_SUCCESS; }

    PetscCheck
    (
        false, comm, PETSC_ERR_ARG_WRONG,
        "unknown patch type '%s' "
        "(symmetry|wedge|adiabaticSpecularWall|isothermalWall|inlet|subsonicInlet"
        "|reservoir|outlet|zeroGradientOutlet|periodic)",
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
        //- it as '<mesh>.names' containing the Gmsh $PhysicalNames block.
        std::ifstream side(std::string(filename) + ".names");
        if (side.good()) parseNames(side);
    }

    return PETSC_SUCCESS;
}

}

namespace
{

void resolveConfigPath
(
    const std::filesystem::path& cfgDir,
    std::string& p
)
{
    if (!p.empty() && !cfgDir.empty()
        && std::filesystem::path(p).is_relative())
    {
        p = (cfgDir/std::filesystem::path(p)).string();
    }
}

PetscErrorCode parseMeshGasKeys
(
    const Dict& d,
    const char* filename,
    MPI_Comm comm,
    CaseConfig& props,
    const std::filesystem::path& cfgDir
)
{
    PetscCall(requireKeys(comm, d, filename, {"dim"}));
    props.dim  = getInt(d, "dim", 0, comm);
    props.meshFile = getStr(d, "mesh.file", props.meshFile);
    resolveConfigPath(cfgDir, props.meshFile);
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
        props.R = BOLTZMANN_CONSTANT/props.moleculeMass;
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
    props.referenceTemperature   = getReal(d, "Tref", props.referenceTemperature);
    props.referenceViscosity  = getReal(d, "muRef", 0.0);
    props.referenceDiameter   = getReal(d, "dRef", 0.0);
    props.nDOF   = getInt(d, "nDOF", 0, comm);
    props.gammaOverride = getReal(d, "gamma", 0.0);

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
        props.CFL_l > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "CFL_l (local-horizon CFL number) must be positive (got %g)",
        static_cast<double>(props.CFL_l)
    );

    props.defectTol = getReal(d, "defectTol", props.defectTol);
    PetscCheck
    (
        props.defectTol > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "defectTol must be positive (got %g)",
        static_cast<double>(props.defectTol)
    );

    props.shakhovQMax = getReal(d, "shakhovQMax", props.shakhovQMax);
    PetscCheck
    (
        std::isfinite(props.shakhovQMax) && props.shakhovQMax > 0, comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "shakhovQMax must be finite and positive (got %g)",
        static_cast<double>(props.shakhovQMax)
    );
    props.parcelCapFactor = getReal(d, "parcelCapFactor", props.parcelCapFactor);
    PetscCheck
    (
        std::isfinite(props.parcelCapFactor) && props.parcelCapFactor > 0, comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "parcelCapFactor must be finite and positive (got %g)",
        static_cast<double>(props.parcelCapFactor)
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
        std::string name = getStr(d, "limiter", "venkatakrishnan");
        std::string lower(name);
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char ch)
                       { return static_cast<char>(std::tolower(ch)); });
        if      (lower == "venkatakrishnan" || lower == "venkat")
            props.limiter = LimiterKind::venkatakrishnan;
        else if (lower == "vanleer")   props.limiter = LimiterKind::vanLeer;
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
                "'%s': limiter '%s' is unknown (venkatakrishnan | vanleer | "
                "minmod | mc | superbee | koren | vanalbada | none)",
                filename, name.c_str()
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
            "'%s': reconstruction '%s' is not available -- 'vanleer' is the "
            "only scheme", filename, name.c_str()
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

    return PETSC_SUCCESS;
}

PetscErrorCode parseTimeOutputKeys
(
    const Dict& d,
    const char* filename,
    MPI_Comm comm,
    CaseConfig& props,
    const std::filesystem::path& cfgDir
)
{
    PetscCall(requireKeys(comm, d, filename, {"endTime"}));
    props.endTime        = getReal(d, "endTime", 0.0);
    //- OpenFOAM-style time control: a fixed global deltaT, or an adaptive
    //- deltaT limited by maxCo.  There is no maximum step count.
    props.adjustTimeStep = getBool
    (
        d, "adjustTimeStep", props.adjustTimeStep, comm
    );
    props.deltaT         = getReal(d, "deltaT", props.deltaT);
    props.maxCo          = getReal(d, "maxCo", props.maxCo);
    PetscCheck
    (
        !has(d, "maxSteps") && !has(d, "maxDeltaT"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'maxSteps'/'maxDeltaT' are retired -- time control is "
        "'deltaT' (fixed step) or 'adjustTimeStep on' + 'maxCo' (adaptive), "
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
            "adjustTimeStep on requires maxCo > 0 (got %g)",
            static_cast<double>(props.maxCo)
        );
    }
    else
    {
        PetscCheck
        (
            props.deltaT > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
            "adjustTimeStep off requires deltaT > 0 (got %g); give either a "
            "fixed 'deltaT' or 'adjustTimeStep on' with 'maxCo'",
            static_cast<double>(props.deltaT)
        );
    }
    props.writeInterval  = getReal(d, "writeInterval", props.writeInterval);
    PetscCheck
    (
        props.writeInterval >= 0 && std::isfinite(props.writeInterval),
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "writeInterval must be a finite non-negative time (got %g)",
        static_cast<double>(props.writeInterval)
    );
    props.writeEverySteps = getInt
    (
        d, "writeEverySteps", props.writeEverySteps, comm
    );
    props.maxMigrationRounds = getInt
    (
        d, "maxMigrationRounds", props.maxMigrationRounds, comm
    );

    props.steadyCheck = getBool
    (
        d, "steadyCheck", props.steadyCheck, comm
    );
    props.steadyTol = getReal(d, "steadyTol", props.steadyTol);
    props.steadyWindow = getInt(d, "steadyWindow", props.steadyWindow, comm);
    props.steadyMinSteps = getInt
    (
        d, "steadyMinSteps", props.steadyMinSteps, comm
    );
    props.steadyConsecutive = getInt
    (
        d, "steadyConsecutive", props.steadyConsecutive, comm
    );
    PetscCheck
    (
        props.steadyTol > 0 && props.steadyWindow > 0
        && props.steadyMinSteps >= 0 && props.steadyConsecutive >= 1,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "steadyTol/steadyWindow must be positive, steadyMinSteps >= 0 and "
        "steadyConsecutive >= 1"
    );

    PetscCheck
    (
        !has(d, "steadyAverage") && !has(d, "steadyAverageStart")
        && !has(d, "steadyAverageEnd") && !has(d, "wallAverage")
        && !has(d, "wallAvgStart"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': steadyAverage/steadyAverageStart/steadyAverageEnd and "
        "wallAverage/wallAvgStart are retired.  Use onlineAverage on with "
        "averageStartTime and averageEndTime (both in seconds); cells and "
        "wall faces share that window.  With onlineAverage off, omit the "
        "window and write instantaneous snapshots only",
        filename
    );
    props.quietBackground = getBool
    (
        d, "quietBackground", props.quietBackground, comm
    );
    props.onlineAverage = getBool
    (
        d, "onlineAverage", props.onlineAverage, comm
    );
    if (props.onlineAverage)
    {
        PetscCall(requireKeys
        (
            comm, d, filename, {"averageStartTime", "averageEndTime"}
        ));
        props.averageStartTime = getReal(d, "averageStartTime", 0.0);
        props.averageEndTime   = getReal(d, "averageEndTime", 0.0);
        PetscCheck
        (
            props.averageStartTime >= 0
            && props.averageEndTime > props.averageStartTime,
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "onlineAverage requires 0 <= averageStartTime < averageEndTime "
            "(got %g, %g)", static_cast<double>(props.averageStartTime),
            static_cast<double>(props.averageEndTime)
        );
        PetscCheck
        (
            props.averageEndTime <= props.endTime*(1.0 + 1.0e-12),
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "averageEndTime (%g) must not exceed endTime (%g): the window "
            "cannot contain steps the run never takes",
            static_cast<double>(props.averageEndTime),
            static_cast<double>(props.endTime)
        );
    }
    else
    {
        PetscCheck
        (
            !has(d, "averageStartTime") && !has(d, "averageEndTime"),
            comm, PETSC_ERR_ARG_WRONG,
            "'%s': averageStartTime/averageEndTime require onlineAverage on",
            filename
        );
    }
    props.wallT = getReal(d, "wallT", props.referenceTemperature);

    PetscCall(requireKeys(comm, d, filename, {"output"}));
    props.outputFile = getStr(d, "output", "");
    props.outputDoublePrecision = getBool
    (
        d, "output.precision.double", props.outputDoublePrecision, comm
    );
    props.outputCompression = getInt
    (
        d, "output.compression", props.outputCompression, comm
    );
    PetscCheck
    (
        props.outputCompression >= 0 && props.outputCompression <= 9,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "output.compression must be in [0,9] (got %d)",
        static_cast<int>(props.outputCompression)
    );
    PetscCheck
    (
        !has(d, "output.format"),
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "'%s': 'output.format' is retired -- the only snapshot backend is "
        "xdmf (parallel HDF5 + XDMF)",
        filename
    );
    props.debug      = getBool(d, "debug", props.debug, comm);
    props.debugLevel = getInt(d, "debug.level", props.debugLevel, comm);
    props.restartFile = getStr(d, "restart.file", props.restartFile);
    //- The field state comes either from the h5 hot-start snapshot or from
    //- the required region file.
    props.initFieldsHdf5 = getStr(d, "initFields.h5", props.initFieldsHdf5);
    PetscCheck
    (
        props.initFieldsHdf5.empty() || !has(d, "initFieldsFile"),
        comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'initFields.h5' and 'initFieldsFile' are mutually exclusive",
        filename
    );
    if (props.initFieldsHdf5.empty())
    {
        PetscCall(requireKeys(comm, d, filename, {"initFieldsFile"}));
        props.initFieldsFile = getStr
        (
            d, "initFieldsFile", props.initFieldsFile
        );
    }
    resolveConfigPath(cfgDir, props.outputFile);
    resolveConfigPath(cfgDir, props.restartFile);
    resolveConfigPath(cfgDir, props.initFieldsFile);
    resolveConfigPath(cfgDir, props.initFieldsHdf5);
    props.restartWrite = getBool
    (
        d, "restart.write", props.restartWrite, comm
    );
    PetscCheck
    (
        !props.restartWrite || !props.restartFile.empty(),
        comm, PETSC_ERR_ARG_WRONG,
        "'restart.write on' requires 'restart.file'"
    );
    PetscCheck
    (
        !props.restartWrite || PetscGlobalSize == 1,
        comm, PETSC_ERR_SUP,
        "binary restart writing is serial-only (run with -np 1)"
    );

    //- Boundary patches: gmsh.<id|name> <kind>, keyed by the physical groups.

    return PETSC_SUCCESS;
}

PetscErrorCode parsePatchAndWallKeys
(
    const Dict& d,
    const char* filename,
    MPI_Comm comm,
    CaseConfig& props
)
{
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
        errno = 0;
        const long numeric = std::strtol(suffix.c_str(), &end, 10);
        if (end && end != suffix.c_str() && *end == '\0' && errno != ERANGE)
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
        //- 0 marks an unconfigured patch state (zero-gradient outlet).
        spec.rho = getReal(d, key + ".rho", 0.0);
        spec.T   = getReal(d, key + ".T", 0.0);
        PetscCall(getVec3(d, key + ".U", spec.U, comm, spec.U));
        PetscCheck
        (
            spec.rho >= 0.0 && spec.T >= 0.0,
            comm, PETSC_ERR_ARG_WRONG,
            "%s: .rho and .T must be positive (or both omitted)", key.c_str()
        );
        if (kind == PatchKind::inlet || kind == PatchKind::subsonicInlet
            || kind == PatchKind::reservoir)
        {
            PetscCheck
            (
                spec.rho > 0.0 && spec.T > 0.0, comm, PETSC_ERR_ARG_WRONG,
                "%s (%s) requires positive .rho and .T", key.c_str(),
                patchKindName(kind)
            );
        }
        if (kind == PatchKind::inlet || kind == PatchKind::subsonicInlet)
        {
            const Real gamma = (props.gammaOverride > 0.0)
                ? props.gammaOverride
                : 1.0 + 2.0/static_cast<Real>(props.nDOF);
            const Real soundSpeed = std::sqrt
            (
                std::max(gamma*props.R*spec.T, VSMALL)
            );
            const Real patchMach = mag(spec.U)/std::max(soundSpeed, VSMALL);
            if (kind == PatchKind::inlet)
            {
                PetscCheck
                (
                    patchMach >= 1.0, comm, PETSC_ERR_ARG_WRONG,
                    "%s (inlet) has patch Mach %.4f < 1; use 'subsonicInlet' "
                    "for subsonic boundaries", key.c_str(),
                    static_cast<double>(patchMach)
                );
            }
            else
            {
                PetscCheck
                (
                    patchMach < 1.0, comm, PETSC_ERR_ARG_WRONG,
                    "%s (subsonicInlet) has patch Mach %.4f >= 1; use 'inlet' "
                    "for supersonic boundaries", key.c_str(),
                    static_cast<double>(patchMach)
                );
            }
        }
        if (kind == PatchKind::outlet)
        {
            PetscCheck
            (
                spec.rho > 0.0 && spec.T > 0.0, comm, PETSC_ERR_ARG_WRONG,
                "%s (outlet) requires positive .rho and .T for the ambient "
                "pressure state; use zeroGradientOutlet for outflow "
                "extrapolation", key.c_str()
            );
        }
        if (kind == PatchKind::zeroGradientOutlet)
        {
            PetscCheck
            (
                !(spec.rho > 0.0) && !(spec.T > 0.0)
                && spec.rho == 0.0 && spec.T == 0.0,
                comm, PETSC_ERR_ARG_WRONG,
                "%s (zeroGradientOutlet) does not accept .rho or .T",
                key.c_str()
            );
        }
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

    //- Reject unknown/typo keys instead of silently falling back to defaults.
    {
        static const std::set<std::string> knownKeys =
        {
            "dim", "mesh.file", "moleculeMass", "omega", "alpha", "Tref",
            "muRef", "dRef", "nDOF", "gamma", "refParcelsPerCell", "seed",
            "CFL_l", "defectTol", "collisionModel", "Pr", "shakhovQMax",
            "parcelCapFactor", "limiter",
            "reconstruction", "endTime", "adjustTimeStep", "deltaT", "maxCo",
            "reportInterval", "writeInterval", "writeEverySteps",
            "maxMigrationRounds", "steadyCheck", "steadyTol", "steadyWindow",
            "steadyMinSteps", "steadyConsecutive", "onlineAverage", "quietBackground",
            "averageStartTime", "averageEndTime", "wallT", "wallAccommodation",
            "output", "output.precision.double", "output.compression",
            "debug", "debug.level", "restart.file", "restart.write",
            "initFieldsFile", "initFields.h5"
        };
        const std::set<std::string> patchSubkeys =
        {
            "rho", "T", "U", "accommodation", "wallT"
        };
        for (const auto& kv : d)
        {
            const std::string& key = kv.first;
            if (key.rfind("gmsh.", 0) == 0)
            {
                const std::string rest = key.substr(5);
                const std::size_t dot = rest.find('.');
                if (dot == std::string::npos) continue;
                const std::string base = rest.substr(0, dot);
                const std::string sub = rest.substr(dot + 1);
                PetscCheck
                (
                    d.find("gmsh." + base) != d.end(),
                    comm, PETSC_ERR_ARG_WRONG,
                    "'%s' has no matching 'gmsh.%s <kind>' entry",
                    key.c_str(), base.c_str()
                );
                PetscCheck
                (
                    patchSubkeys.count(sub) == 1,
                    comm, PETSC_ERR_ARG_WRONG,
                    "unknown patch option '%s'", key.c_str()
                );
                continue;
            }
            PetscCheck
            (
                knownKeys.count(key) == 1,
                comm, PETSC_ERR_ARG_WRONG,
                "unknown configuration key '%s' in '%s'",
                key.c_str(), filename
            );
        }
    }

    PetscBool hasDiffuseWall = PETSC_FALSE;
    for (const auto& idSpec : props.gmshPatches)
    {
        const PatchKind kind = idSpec.second.kind;
        if (kind == PatchKind::isothermalWall)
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
    PetscCheck
    (
        !has(d, "Kn"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'Kn' is not an input -- choose the geometry so that the printed "
        "lambda_ref equals L*Kn.  Give 'dRef' (m at Tref) or 'muRef' (Pa s at "
        "Tref)", filename
    );

    return PETSC_SUCCESS;
}

PetscErrorCode validateCaseKeys
(
    const Dict& d,
    const char* filename,
    MPI_Comm comm,
    CaseConfig& props
)
{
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
        15.0*std::sqrt(MATH_PI)
       /(2.0*(5.0 - 2.0*props.omega)*(7.0 - 2.0*props.omega));

    if (hasD)
    {
        PetscCheck
        (
            props.referenceDiameter > 0 && props.referenceTemperature > 0 && props.R > 0, comm,
            PETSC_ERR_ARG_WRONG,
            "'%s': dRef=%g m needs positive Tref and R to define mu_ref",
            filename, static_cast<double>(props.referenceDiameter)
        );
        //- m = k_B/R, so sqrt(m k_B T_ref) = k_B sqrt(T_ref/R).
        props.referenceViscosity = Cw*BOLTZMANN_CONSTANT*std::sqrt(props.referenceTemperature/props.R)
                    /(MATH_PI*props.referenceDiameter*props.referenceDiameter);
    }
    PetscCheck
    (
        props.referenceViscosity > 0, comm, PETSC_ERR_ARG_WRONG,
        "'%s': muRef=%g must be positive",
        filename, static_cast<double>(props.referenceViscosity)
    );

    PetscCheck(props.dim == 2 || props.dim == 3, comm,
               PETSC_ERR_ARG_WRONG, "dim must be 2 or 3");
    PetscCheck(props.R > 0 && props.nDOF >= 3 && props.nDOF <= 6, comm,
               PETSC_ERR_ARG_WRONG,
               "invalid gas model: nDOF must be in [3,6] (total degrees of "
               "freedom; 3 monatomic, 5 diatomic, 6 polyatomic)");
    PetscCheck(props.gammaOverride == 0.0 || props.gammaOverride > 1.0, comm,
               PETSC_ERR_ARG_WRONG,
               "invalid gas model: gamma override must be > 1 (or omit it)");
    PetscCheck(props.writeEverySteps >= 0, comm, PETSC_ERR_ARG_WRONG,
               "writeEverySteps must be non-negative");
    PetscCheck(props.maxMigrationRounds >= 0, comm, PETSC_ERR_ARG_WRONG,
               "maxMigrationRounds must be non-negative (0 = auto)");
    PetscCheck(props.endTime > 0, comm, PETSC_ERR_ARG_WRONG,
               "endTime must be positive");
    PetscCheck(props.maxCo > 0, comm, PETSC_ERR_ARG_WRONG,
               "maxCo must be positive");
    PetscCheck(props.debugLevel >= 1 && props.debugLevel <= 2, comm,
               PETSC_ERR_ARG_WRONG,
               "debug.level must be 1 (diagnostics) or 2 (detailed)");

    return PETSC_SUCCESS;
}

}

PetscErrorCode readCaseConfig
(
    MPI_Comm     comm,
    const char*  filename,
    CaseConfig&       props
)
{
    Dict d;
    PetscCall(loadDict(comm, filename, d));

    //- Resolve relative file names against the configuration directory, so a
    //- case has the same meaning regardless of the launch working directory.
    const std::filesystem::path cfgDir =
        std::filesystem::path(filename).parent_path();

    PetscCall(parseMeshGasKeys(d, filename, comm, props, cfgDir));
    PetscCall(parseTimeOutputKeys(d, filename, comm, props, cfgDir));
    PetscCall(parsePatchAndWallKeys(d, filename, comm, props));
    PetscCall(validateCaseKeys(d, filename, comm, props));

    debugLevel() = props.debug ? static_cast<int>(props.debugLevel) : 0;

    PetscCall(printProperties(props, filename));
    return PETSC_SUCCESS;
}

Real CaseConfig::meanFreePath(const Real rho) const
{
    if (!(rho > 0)) return Real(0);

    const Real lamVss = 0.5*(alpha + 1.0);
    if (referenceDiameter > 0)
    {
        return lamVss*BOLTZMANN_CONSTANT
             /(std::sqrt(2.0)*rho*R*MATH_PI*referenceDiameter*referenceDiameter);
    }
    const Real Cw =
        15.0*std::sqrt(MATH_PI)
       /(2.0*(5.0 - 2.0*omega)*(7.0 - 2.0*omega));
    return lamVss*referenceViscosity/(std::sqrt(2.0)*Cw*rho*std::sqrt(R*referenceTemperature));
}

PetscErrorCode printProperties(const CaseConfig& props, const char* configFile)
{
    const std::string cfgName = (configFile && *configFile)
        ? configFile : "input.conf";
    std::filesystem::path casePath = std::filesystem::path(cfgName).parent_path();
    if (casePath.empty())
    {
        casePath = std::filesystem::current_path();
    }
    std::string caseName = casePath.filename().string();
    if (caseName.empty()) caseName = "case";

    RAW("================================================================");
    RAW("  ##    ##            ##  ##                  ##    ##  ########");
    RAW("  ##    ##  ######        ##         ######   ##    ##  ##    ##");
    RAW("  ##    ##  ##    ##  ##  ##        ##    ##  ##    ##  ##    ##");
    RAW("  ##    ##  ##    ##  ##  ##        ##    ##  ## ## ##  ########");
    RAW("   ######   ##    ##  ##  ########   ######    ##  ##   ##      ");
    RAW("================================================================");
    RAW("Case        : %s", caseName.c_str());
    RAW("Config      : %s", cfgName.c_str());
    RAW("Mesh        : %s", props.meshFile.c_str());
    RAW("Output      : %s", props.outputFile.c_str());
    RAW("Build       : UniLoWP-redesign");
    RAW("--------------------------------------------------------------------------------");

    RAW("[ GAS ]");
    RAW("  m0              = %.9e kg", static_cast<double>(props.moleculeMass));
    RAW("  R               = %.6f J/(kg K)", static_cast<double>(props.R));
    RAW("  nDOF            = %d", static_cast<int>(props.nDOF));
    RAW("  omega           = %g", static_cast<double>(props.omega));
    RAW("  alpha           = %g", static_cast<double>(props.alpha));
    RAW("  Tref            = %g K", static_cast<double>(props.referenceTemperature));
    if (props.referenceDiameter > 0)
    {
        RAW("  dRef            = %.6e m", static_cast<double>(props.referenceDiameter));
        RAW("  muRef           = %.6e Pa s", static_cast<double>(props.referenceViscosity));
    }
    else
    {
        RAW("  muRef           = %.6e Pa s (input)",
            static_cast<double>(props.referenceViscosity));
    }
    RAW("  collisionModel  = %s", props.collisionModel.c_str());
    RAW("  Pr              = %g", static_cast<double>(props.prandtl));
    RAW("  shakhovQMax     = %g", static_cast<double>(props.shakhovQMax));
    RAW("  parcelCapFactor = %g", static_cast<double>(props.parcelCapFactor));

    RAW("");
    RAW("[ NUMERICS ]");
    RAW("  reconstruction  = vanleer");
    RAW("  limiter         = %s", limiterName(props.limiter));
    RAW("  wallClosure     = ghost-cell Eq.(45)-(46)");
    RAW("  wallT           = %g K", static_cast<double>(props.wallT));
    RAW("  wallAccommodation = %g",
        static_cast<double>(props.wallAccommodation));

    RAW("");
    RAW("[ PARTICLES ]");
    RAW("  refParcelsPerCell = %d", static_cast<int>(props.refParcelsPerCell));
    RAW("  moleculeMass      = %.6e kg",
        static_cast<double>(props.moleculeMass));
    RAW("  seed              = %d", static_cast<int>(props.seed));

    RAW("");
    RAW("[ TIME CONTROL ]");
    RAW("  endTime          = %.6e s", static_cast<double>(props.endTime));
    RAW("  adjustTimeStep   = %s", onOffName(props.adjustTimeStep));
    RAW("  deltaT           = %g s", static_cast<double>(props.deltaT));
    RAW("  maxCo            = %g", static_cast<double>(props.maxCo));
    RAW("  writeEverySteps  = %d", static_cast<int>(props.writeEverySteps));
    RAW("  maxMigrationRounds = %d (%s)",
        static_cast<int>(props.maxMigrationRounds),
        props.maxMigrationRounds == 0 ? "auto" : "fixed");
    if (props.steadyCheck)
    {
        RAW("  steadyCheck      = on (tol=%g, window=%d, minSteps=%d, consecutive=%d)",
            static_cast<double>(props.steadyTol),
            static_cast<int>(props.steadyWindow),
            static_cast<int>(props.steadyMinSteps),
            static_cast<int>(props.steadyConsecutive));
    }
    else
    {
        RAW("  steadyCheck      = off");
    }
    if (props.onlineAverage)
    {
        RAW("  onlineAverage    = on ([%.6e, %.6e] s)",
            static_cast<double>(props.averageStartTime),
            static_cast<double>(props.averageEndTime));
    }
    else
    {
        RAW("  onlineAverage    = off");
    }
    if (!props.restartFile.empty() || props.restartWrite)
    {
        RAW("  restart          = file='%s', write=%s",
            props.restartFile.c_str(), onOffName(props.restartWrite));
    }
    RAW("================================================================");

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

}
