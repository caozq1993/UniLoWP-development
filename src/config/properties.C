#include "config/properties.H"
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
    initFieldsFile(""),
    refParcelsPerCell(100), moleculeMass(0.0), seed(12345),
    vacuumFloor(1.0e-12), vacuumRatio(1.0e-7),
    CFL_l(1.0), tCapMargin(2.0),
    //- P1-1 (M1): paper II solves with the Shakhov collision model, so it is
    //- the global default.  'bgk' remains available by name.
    collisionModel("shakhov"), prandtl(2.0/3.0),
    limiter(LimiterKind::vanLeer),
    strictConservation(PETSC_TRUE),
    endTime(0.0), adjustTimeStep(PETSC_FALSE), deltaT(0.0), maxCo(0.4),
    reportInterval(20), writeInterval(0.15), writeEverySteps(0),
    steadyCheck(PETSC_FALSE), steadyTol(1.0e-4), steadyWindow(200),
    steadyMinSteps(1000),
    steadyAverage(PETSC_FALSE), steadyAverageStart(0.0), steadyAverageEnd(0.0),
    wallAccommodation(1.0), wallT(0.0), wallAverage(PETSC_TRUE),
    wallAvgStart(0.2),
    outputFile(""), debug(0),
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
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line.erase(hash);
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

//- Strict real parser: every character must be consumed (strtod semantics),
//- so "1e-3x" is rejected instead of silently read as 1e-3.  The communicator
//- defaults to PETSC_COMM_SELF for call sites outside readProperties.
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
    std::ifstream in(filename);
    PetscCheck
    (
        in.good(), comm, PETSC_ERR_FILE_OPEN,
        "cannot open Gmsh file '%s'", filename
    );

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

    //- Every gas/geometry identity below is case data: no default survives in
    //- the solver, so a deck that forgets one fails here instead of silently
    //- running with a value nobody chose.
    PetscCall(requireKeys(comm, d, filename, {"dim"}));
    props.dim  = getInt(d, "dim", 0, comm);
    props.meshFile = getStr(d, "mesh.file", props.meshFile);
    resolvePath(props.meshFile);
    PetscCheck
    (
        !props.meshFile.empty(), comm, PETSC_ERR_ARG_WRONG,
        "mesh.file is required: the mesh is read from an external Gmsh .msh"
    );
    //- There is no axisymmetric switch: axisymmetric cases are a genuine 3-D
    //- one-layer 5-degree wedge (dim 3), with the two cut planes declared as
    //- wedge patches.  A 2-D (x, r) planar mesh is not a supported setup.

    //- Gas identity is the DSMC set: (molecule mass, diameter, viscosity
    //- index, nDOF).  The molecule mass is the input and R = k_B/m follows
    //- from it, so the two can never disagree.  'R' is rejected rather than
    //- ignored, so a deck cannot keep a gas constant the solver no longer
    //- reads.
    //- Density has no reference input: it comes from the initial field and the
    //- boundary conditions (solver.initialize picks the reference state out of
    //- them).  'rhoRef' is rejected rather than ignored for the same reason as
    //- 'R' -- a deck must not keep a knob that no longer exists.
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

    //- Vacuum detection, optional: a cell is vacuum when
    //- rho <= max(vacuumFloor, vacuumRatio*rhoMax).
    props.vacuumFloor = getReal(d, "vacuumFloor", props.vacuumFloor);
    props.vacuumRatio = getReal(d, "vacuumRatio", props.vacuumRatio);
    PetscCheck
    (
        props.vacuumFloor > 0 && props.vacuumRatio > 0, comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "'%s': vacuumFloor=%g and vacuumRatio=%g must both be > 0",
        filename, static_cast<double>(props.vacuumFloor),
        static_cast<double>(props.vacuumRatio)
    );

    //- Particle resolution: one integer, the reference parcel count of a
    //- cell in the free-molecular limit.  m_p,i = rho_i V_i / N_r is the
    //- parcel mass of cell i and a cell keeps e^{-eta_i} N_r parcels.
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
    //- Eq.(50): CFL_l is the local-horizon CFL number.  'C_ell' was the
    //- former key name and is still accepted as a deprecated alias.
    props.CFL_l = getReal(d, "CFL_l", props.CFL_l);
    if (has(d, "C_ell"))
    {
        LOG
        (
            0, "[props] input key 'C_ell' is deprecated: use 'CFL_l' "
            "(local-horizon CFL number, Eq.(50))"
        );
        props.CFL_l = getReal(d, "C_ell", props.CFL_l);
    }
    PetscCheck
    (
        props.CFL_l >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "CFL_l (local-horizon CFL number) must be >= 0 (got %g)",
        static_cast<double>(props.CFL_l)
    );

    props.tCapMargin = getReal(d, "tCapMargin", props.tCapMargin);
    PetscCheck
    (
        props.tCapMargin >= 1.0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "tCapMargin must be >= 1 (got %g): a smaller value clips the physical "
        "post-shock temperature", static_cast<double>(props.tCapMargin)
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
    //- Pr has no default.  The Shakhov model closes the heat flux with
    //- kappa = cp*mu/Pr, so Pr is a property of the collision MODEL, not a
    //- molecular constant: it cannot be derived from (moleculeMass, dRef,
    //- omega, nDOF).  For a monatomic gas the Chapman-Enskog value is exactly
    //- 2/3 (kappa = (15/4)(k_B/m)mu with cp = (5/2)(k_B/m)); a multi-atomic
    //- gas needs its own number, and Eucken, 4*gamma/(9*gamma-5), is only an
    //- approximation to it (0.737 at nDOF = 5 vs ~0.71 for air).
    PetscCheck
    (
        has(d, "Pr"), comm, PETSC_ERR_ARG_WRONG,
        "'%s': 'Pr' is required (no default): 2/3 for a monatomic gas, or the "
        "gas-specific value for a multi-atomic one", filename
    );
    props.prandtl = getReal(d, "Pr", props.prandtl);
    //- Slope limiter of the second-order reconstruction (Eq.64).  Optional:
    //- the default is the paper's van Leer limiter, so a plain deck keeps the
    //- published scheme.  The name is matched case-insensitively.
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
    //- Gradient reconstruction.  The weighted least-squares path was removed
    //- (unstable at Kn = 1 on a cold hypersonic wall), so van Leer Eq.(64) is
    //- the only scheme.  The key is still read so that a deck asking for wlsq
    //- fails loudly instead of silently running a different reconstruction.
    //- Case-insensitive.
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
    //- Wall treatment.  The ablation switches were removed: the pressure split
    //- of the wave channel (A0 carries the wall pressure only, A1 the shear and
    //- heat) with the reconstructed incident face state and the particle-side
    //- one-sided O(h) correction is the only wall model left.  Re-stating the
    //- production values stays legal; any other value aborts instead of
    //- silently running a different closure.
    {
        auto lower = [](std::string s)
        {
            std::transform(s.begin(), s.end(), s.begin(),
                           [](unsigned char ch)
                           { return static_cast<char>(std::tolower(ch)); });
            return s;
        };
        const std::string wallClosure  = lower(getStr(d, "wallClosure", "pressure"));
        const std::string wallIncident = lower(getStr(d, "wallIncident", "face"));
        const PetscInt    wallCorr     = getInt(d, "wallCorrection", 1, comm);

        PetscCheck
        (
            wallClosure == "pressure", comm, PETSC_ERR_ARG_WRONG,
            "'%s': wallClosure '%s' is no longer available -- the pressure "
            "split is the only wall closure", filename, wallClosure.c_str()
        );
        PetscCheck
        (
            wallIncident == "face", comm, PETSC_ERR_ARG_WRONG,
            "'%s': wallIncident '%s' is no longer available -- the "
            "reconstructed face state is the only incident state",
            filename, wallIncident.c_str()
        );
        PetscCheck
        (
            wallCorr == 1, comm, PETSC_ERR_ARG_WRONG,
            "'%s': wallCorrection=%d is no longer available -- the particle "
            "one-sided O(h) correction is always on", filename,
            static_cast<int>(wallCorr)
        );
    }
    PetscCheck
    (
        props.prandtl > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "'%s': Pr=%g must be positive", filename,
        static_cast<double>(props.prandtl)
    );
    //- P0-2 (H3): strict conservation.  With 1 (default) any repair outside
    //- Eq.(51) aborts with the offending cell; 0 restores the historical
    //- silent projection and must be declared in the report.
    props.strictConservation = static_cast<PetscBool>
    (
        getInt(d, "strictConservation",
               static_cast<PetscInt>(props.strictConservation), comm)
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
    //- OpenFOAM-style consistency: with adjustTimeStep off the fixed deltaT is
    //- the time step, so it must be positive; with it on, maxCo is the limiter
    //- and is the quantity that must be positive.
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

    //- Steady-window average: the two times define both the sample count
    //- (one sample per time step inside the window) and the stationarity
    //- assumption, so no additional "number of snapshots" knob is needed.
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
    props.debug      = getInt(d, "debug", props.debug, comm);
    props.restartFile = getStr(d, "restart.file", props.restartFile);
    PetscCall(requireKeys(comm, d, filename, {"initFieldsFile"}));
    props.initFieldsFile = getStr
    (
        d, "initFieldsFile", props.initFieldsFile
    );
    resolvePath(props.outputFile);
    resolvePath(props.restartFile);
    resolvePath(props.initFieldsFile);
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

        props.gmshPatches[id] = spec;
    }

    PetscCheck
    (
        !props.gmshPatches.empty(), comm, PETSC_ERR_ARG_WRONG,
        "at least one 'gmsh.<group> <kind>' entry is required"
    );

    //- The Maxwell accommodation coefficient is CASE DATA, not a solver
    //- constant: it sets the diffuse/specular mix on thermally accommodating
    //- walls, so a case that has an isothermalWall or adiabaticWall must give
    //- it explicitly.  A case whose boundaries are all symmetry/inlet/outlet
    //- (e.g. the Sod tube) has no such wall and does not need it.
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

    //- Gas viscosity is a GAS PROPERTY, never a flow label, and it may be given
    //- in either form a kinetic/DSMC code itself uses:
    //-   * 'dRef'  -- molecular diameter at Tref (DSMC input, preferred): the
    //-                gas is fully defined by (moleculeMass, omega, dRef) and
    //-                mu_ref and lambda_ref follow from it;
    //-   * 'muRef' -- dynamic viscosity at Tref (CFD input), for papers that
    //-                quote mu instead of a diameter.
    //- 'alpha' is the VSS scattering exponent (1 = VHS, the default).  It is
    //- NOT part of the gas viscosity: it acts only on the reported mean free
    //- path, so for a given gas input it never moves the flow.
    //- Exactly one of the two.  Kn is NEVER an input: it is a number of the
    //- CASE, read off by choosing the geometry so that lambda_ref = L*Kn.  A
    //- leftover 'Kn' key is rejected, not ignored, so a config cannot keep a
    //- label the solver does not read.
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

    //- VHS viscosity relation (Bird, Molecular Gas Dynamics, Eq. 4.41):
    //-     mu_ref = Cw sqrt(m k_B T_ref)/(pi d_ref^2),
    //-     Cw     = 15 sqrt(pi)/[2 (5-2w)(7-2w)],
    //- with sigma_T = pi d_ref^2 the total collision cross-section.
    //- VSS keeps sigma_T but deflects by cos(theta) = 2 U^(1/alpha) - 1, so
    //- the momentum-transfer cross-section shrinks to
    //-     sigma_M = <1 - cos theta> sigma_T = [2/(alpha+1)] pi d_ref^2,
    //- which is why the mean free path (Props::meanFreePath) carries the
    //- factor (alpha+1)/2 and the sqrt(2) of the mean RELATIVE speed:
    //-     lambda_M = [(alpha+1)/2] 1/(sqrt(2) n pi d_ref^2).
    //- alpha = 1 is VHS and the factor is exactly 1.0.  mu_ref never sees
    //- alpha: the solver relaxes with nu = p/mu, so alpha would otherwise move
    //- the flow, which it must not.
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
    //- VHS/VSS mean free path of the gas at density rho:
    //-   lambda_M = [(alpha+1)/2] 1/(sqrt(2) n sigma_T),
    //-   n = rho/m = rho R/k_B,   sigma_T = pi d_ref^2.
    //- A density alone fixes it because T cancels (p = rho R T and
    //- n = p/(k_B T) = rho R/k_B), so the diagnostic is evaluated at the
    //- reference state the flow itself provides.
    //- With mu_ref as the gas input, d_ref has been eliminated, leaving
    //-   lambda_M = [(alpha+1)/2] mu_ref/(sqrt(2) Cw rho sqrt(R T_ref)).
    //- Check at w = 0.5 (hard sphere): sqrt(2) Cw = 0.783321 and
    //- A = lambda rho sqrt(R T)/mu = 16/(5 sqrt(2 pi)) = 1.276615.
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
        0, "[properties] wall closure=pressure (A0 wall pressure only, "
        "A1 shear/heat, particle O(h) correction on)"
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
        2, "[properties] numerical guards: eIntFloor=%g "
        "vacRho=max(%.3e, %.3e*rhoMax) refillFrac=%g every=%d",
        static_cast<double>(eIntFloor),
        static_cast<double>(props.vacuumFloor),
        static_cast<double>(props.vacuumRatio),
        static_cast<double>(vacRefillFrac),
        static_cast<int>(vacRefillEvery)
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

}
