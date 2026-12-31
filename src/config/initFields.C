#include "config/initFields.H"

#include "core/logging.H"

#include <hdf5.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace unilowp
{

namespace
{

struct Token
{
    std::string text;
    int line;
};

[[noreturn]] void parseError
(
    MPI_Comm           comm,
    const std::string& file,
    const int          line,
    const std::string& msg
)
{
    PetscErrorPrintf
    (
        "initFields error in '%s', line %d: %s\n",
        file.c_str(), line, msg.c_str()
    );
    MPI_Abort(comm, PETSC_ERR_ARG_WRONG);
    std::exit(PETSC_ERR_ARG_WRONG);   //- unreachable, silences [[noreturn]]
}

bool parseReal(const std::string& txt, Real& value)
{
    errno = 0;
    char* end = nullptr;
    const double x = std::strtod(txt.c_str(), &end);
    if (end == txt.c_str() || end == nullptr || *end != '\0') return false;
    value = static_cast<Real>(x);
    return true;
}

std::vector<Token> tokenize(MPI_Comm comm, const std::string& file)
{
    std::ifstream in(file);
    if (!in.is_open())
    {
        parseError(comm, file, 0, "cannot open the initFields file");
    }

    std::vector<Token> tokens;
    std::string line;
    int lineNo = 0;
    while (std::getline(in, line))
    {
        ++lineNo;
        std::size_t i = 0;
        while (i < line.size())
        {
            const char ch = line[i];
            if (std::isspace(static_cast<unsigned char>(ch)) || ch == ';')
            {
                ++i;
                continue;
            }
            if (ch == '#')
            {
                break;
            }
            if (ch == '{' || ch == '}')
            {
                tokens.push_back({std::string(1, ch), lineNo});
                ++i;
                continue;
            }
            std::size_t j = i;
            while (j < line.size())
            {
                const char cj = line[j];
                if (std::isspace(static_cast<unsigned char>(cj))
                    || cj == '{' || cj == '}' || cj == '#' || cj == ';')
                {
                    break;
                }
                ++j;
            }
            tokens.push_back({line.substr(i, j - i), lineNo});
            i = j;
        }
    }
    return tokens;
}

class Parser
{
public:
    Parser
    (
        MPI_Comm                 comm,
        const std::string&       file,
        std::vector<Token>       tokens
    )
    :
        comm_(comm),
        file_(file),
        tokens_(std::move(tokens))
    {
    }

    bool atEnd() const { return pos_ >= tokens_.size(); }

    Token take(const char* what)
    {
        if (atEnd())
        {
            parseError(comm_, file_, lastLine(), "unexpected end of file, expected " + std::string(what));
        }
        return tokens_[pos_++];
    }

    void expect(const std::string& word, const char* what)
    {
        const Token t = take(what);
        if (t.text != word)
        {
            parseError(comm_, file_, t.line,
                       "expected '" + word + "' for " + std::string(what)
                       + ", got '" + t.text + "'");
        }
    }

    Real takeReal(const char* key)
    {
        const Token t = take(key);
        Real value = 0;
        if (!parseReal(t.text, value))
        {
            parseError(comm_, file_, t.line,
                       "'" + std::string(key) + "' expects a number, got '"
                       + t.text + "'");
        }
        return value;
    }

    //- Consume up to three consecutive numeric tokens; missing components keep
    //- the supplied defaults (used for half-space boxes).
    Vec3 takeVec(const char* key, const Vec3& defaults)
    {
        Vec3 value = defaults;
        PetscInt n = 0;
        while (!atEnd() && n < 3)
        {
            Real component = 0;
            if (!parseReal(tokens_[pos_].text, component)) break;
            value[n] = component;
            ++pos_;
            ++n;
        }
        if (n == 0)
        {
            const int line = atEnd() ? lastLine() : tokens_[pos_].line;
            parseError(comm_, file_, line,
                       "'" + std::string(key) + "' expects at least one number");
        }
        return value;
    }

    PetscInt lastLine() const
    {
        return tokens_.empty() ? 1 : tokens_.back().line;
    }

    MPI_Comm comm() const { return comm_; }
    const std::string& file() const { return file_; }
    int line() const { return atEnd() ? lastLine() : tokens_[pos_].line; }

private:
    MPI_Comm           comm_;
    std::string        file_;
    std::vector<Token> tokens_;
    std::size_t        pos_ = 0;
};

PetscBool parseShape
(
    Parser&            p,
    const std::string& word,
    RegionShape&       shape
)
{
    if (word == "box")      { shape = RegionShape::box;      return PETSC_TRUE; }
    if (word == "sphere")   { shape = RegionShape::sphere;   return PETSC_TRUE; }
    if (word == "cylinder") { shape = RegionShape::cylinder; return PETSC_TRUE; }
    parseError
    (
        p.comm(), p.file(), p.line(),
        "unknown shape '" + word + "' (expected box | sphere | cylinder)"
    );
}

} // namespace

const char* regionShapeName(const RegionShape shape)
{
    switch (shape)
    {
    case RegionShape::box:      return "box";
    case RegionShape::sphere:   return "sphere";
    case RegionShape::cylinder: return "cylinder";
    }
    return "unknown";
}

PetscErrorCode readInitFields
(
    MPI_Comm                 comm,
    const std::string&       file,
    std::vector<InitRegion>& regions
)
{
    regions.clear();
    Parser p(comm, file, tokenize(comm, file));

    LOG(0, "[initFields] reading '%s'", file.c_str());

    while (!p.atEnd())
    {
        p.expect("region", "a region block");
        const Token nameTok = p.take("a region name");
        p.expect("{", "the region body");

        InitRegion region;
        region.name = nameTok.text;
        PetscBool seenShape = PETSC_FALSE;
        PetscBool seenRadius = PETSC_FALSE;
        PetscBool seenHalfLength = PETSC_FALSE;

        while (true)
        {
            const Token keyTok = p.take("a region key or '}'");
            if (keyTok.text == "}") break;

            const std::string& key = keyTok.text;
            if (key == "shape")
            {
                const Token shapeTok = p.take("a shape name");
                parseShape(p, shapeTok.text, region.shape);
                seenShape = PETSC_TRUE;
            }
            else if (key == "min")
            {
                region.min = p.takeVec
                (
                    "min", Vec3(-1.0e30, -1.0e30, -1.0e30)
                );
            }
            else if (key == "max")
            {
                region.max = p.takeVec
                (
                    "max", Vec3(1.0e30, 1.0e30, 1.0e30)
                );
            }
            else if (key == "center")
            {
                region.center = p.takeVec("center", Vec3(0, 0, 0));
            }
            else if (key == "axis")
            {
                region.axis = p.takeVec("axis", Vec3(1, 0, 0));
            }
            else if (key == "radius")
            {
                region.radius = p.takeReal("radius");
                seenRadius = PETSC_TRUE;
            }
            else if (key == "halfLength")
            {
                region.halfLength = p.takeReal("halfLength");
                seenHalfLength = PETSC_TRUE;
            }
            else if (key == "rho")
            {
                region.rho = p.takeReal("rho");
                region.hasRho = PETSC_TRUE;
            }
            else if (key == "T")
            {
                region.T = p.takeReal("T");
                region.hasT = PETSC_TRUE;
            }
            else if (key == "U")
            {
                region.U = p.takeVec("U", Vec3(0, 0, 0));
                region.hasU = PETSC_TRUE;
            }
            else if (key == "blend")
            {
                region.blend = p.takeReal("blend");
            }
            else if (key == "blendDir")
            {
                const Token dTok = p.take("a blend direction (x | y | z)");
                if (dTok.text == "x")      region.blendDir = 0;
                else if (dTok.text == "y") region.blendDir = 1;
                else if (dTok.text == "z") region.blendDir = 2;
                else
                {
                    parseError
                    (
                        comm, file, dTok.line,
                        "'blendDir' expects x, y or z, got '" + dTok.text + "'"
                    );
                }
            }
            else
            {
                parseError
                (
                    comm, file, keyTok.line,
                    "unknown region key '" + key + "'"
                );
            }
        }

        if (!seenShape)
        {
            parseError(comm, file, nameTok.line,
                       "region '" + region.name + "' is missing 'shape'");
        }
        if (!region.hasRho || !region.hasT)
        {
            parseError(comm, file, nameTok.line,
                       "region '" + region.name
                       + "' must set both 'rho' and 'T' (there is no base "
                       "state to inherit them from)");
        }
        if (region.hasRho)
        {
            PetscCheck
            (
                region.rho >= 0 && std::isfinite(region.rho),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': rho must be non-negative, got %g",
                region.name.c_str(), static_cast<double>(region.rho)
            );
        }
        if (region.hasT)
        {
            //- Strict vacuum background is the exact zero state rho=T=0.
            const bool exactZero = region.hasRho && region.rho == 0
                && region.T == 0;
            PetscCheck
            (
                (region.T > 0 && std::isfinite(region.T))
                    || (exactZero && std::isfinite(region.T)),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': T must be positive (or exactly 0 for an exact "
                "zero vacuum with rho=0), got %g",
                region.name.c_str(), static_cast<double>(region.T)
            );
        }
        if (region.hasU)
        {
            PetscCheck
            (
                std::isfinite(region.U.x) && std::isfinite(region.U.y)
                && std::isfinite(region.U.z),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': U must be finite", region.name.c_str()
            );
        }
        PetscCheck
        (
            region.blend >= 0 && std::isfinite(region.blend),
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "region '%s': blend must be a non-negative width, got %g",
            region.name.c_str(), static_cast<double>(region.blend)
        );
        PetscCheck
        (
            region.blendDir >= 0 && region.blendDir <= 2,
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "region '%s': blendDir must be 0, 1 or 2",
            region.name.c_str()
        );

        switch (region.shape)
        {
        case RegionShape::box:
            for (int d = 0; d < 3; ++d)
            {
                PetscCheck
                (
                    region.min[d] <= region.max[d],
                    comm, PETSC_ERR_ARG_OUTOFRANGE,
                    "region '%s': min must not exceed max",
                    region.name.c_str()
                );
            }
            break;
        case RegionShape::sphere:
            PetscCheck
            (
                seenRadius && region.radius > 0 && std::isfinite(region.radius),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': sphere needs radius > 0",
                region.name.c_str()
            );
            break;
        case RegionShape::cylinder:
            PetscCheck
            (
                seenRadius && region.radius > 0 && std::isfinite(region.radius),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': cylinder needs radius > 0",
                region.name.c_str()
            );
            PetscCheck
            (
                seenHalfLength && region.halfLength > 0
                && std::isfinite(region.halfLength),
                comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': cylinder needs halfLength > 0",
                region.name.c_str()
            );
            PetscCheck
            (
                magSqr(region.axis) > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
                "region '%s': cylinder axis must be non-zero",
                region.name.c_str()
            );
            break;
        }

        regions.push_back(region);
    }

    PetscCheck
    (
        !regions.empty(), comm, PETSC_ERR_ARG_WRONG,
        "initFields file '%s' defines no region", file.c_str()
    );
    LOG(0, "[initFields] %d region(s) loaded from '%s'",
              static_cast<int>(regions.size()), file.c_str());

    return PETSC_SUCCESS;
}

PetscErrorCode readInitFieldsH5
(
    MPI_Comm                     comm,
    const std::string&           file,
    std::vector<H5SnapshotCell>& cells
)
{
    cells.clear();

    const hid_t fid = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    PetscCheck
    (
        fid >= 0, comm, PETSC_ERR_FILE_OPEN,
        "cannot open the h5 hot-start snapshot '%s'", file.c_str()
    );

    //- H5Dread converts the stored type (float or double) to double, so both
    //- output precisions of HdfWriter are accepted.
    auto read1d = [&](const char* name, std::vector<double>& out)
        -> PetscErrorCode
    {
        const hid_t set = H5Dopen2(fid, name, H5P_DEFAULT);
        PetscCheck
        (
            set >= 0, comm, PETSC_ERR_FILE_OPEN,
            "h5 snapshot '%s': missing dataset '%s'", file.c_str(), name
        );
        const hid_t space = H5Dget_space(set);
        const int ndims = H5Sget_simple_extent_ndims(space);
        PetscCheck
        (
            ndims == 1, comm, PETSC_ERR_FILE_UNEXPECTED,
            "h5 snapshot '%s': dataset '%s' has rank %d, expected 1",
            file.c_str(), name, ndims
        );
        hsize_t dims[1] = {0};
        H5Sget_simple_extent_dims(space, dims, nullptr);
        out.assign(dims[0], 0.0);
        const herr_t err = H5Dread
        (
            set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
            out.data()
        );
        H5Sclose(space);
        H5Dclose(set);
        PetscCheck
        (
            err >= 0, comm, PETSC_ERR_FILE_UNEXPECTED,
            "h5 snapshot '%s': cannot read dataset '%s'", file.c_str(), name
        );
        return PETSC_SUCCESS;
    };

    std::vector<double> rho, u, v, w, T;
    PetscCall(read1d("/Fields/rho", rho));
    PetscCall(read1d("/Fields/u", u));
    PetscCall(read1d("/Fields/v", v));
    PetscCall(read1d("/Fields/w", w));
    PetscCall(read1d("/Fields/T", T));

    //- Centroids: (N x 3) float64, read flat.
    std::vector<double> centers;
    {
        const hid_t set = H5Dopen2(fid, "/Cells/Centers", H5P_DEFAULT);
        PetscCheck
        (
            set >= 0, comm, PETSC_ERR_FILE_OPEN,
            "h5 snapshot '%s': missing dataset '/Cells/Centers'", file.c_str()
        );
        const hid_t space = H5Dget_space(set);
        const int ndims = H5Sget_simple_extent_ndims(space);
        hsize_t dims[2] = {0, 0};
        PetscCheck
        (
            ndims == 2, comm, PETSC_ERR_FILE_UNEXPECTED,
            "h5 snapshot '%s': /Cells/Centers has rank %d, expected 2",
            file.c_str(), ndims
        );
        H5Sget_simple_extent_dims(space, dims, nullptr);
        PetscCheck
        (
            dims[1] == 3, comm, PETSC_ERR_FILE_UNEXPECTED,
            "h5 snapshot '%s': /Cells/Centers has %llu columns, expected 3",
            file.c_str(), static_cast<unsigned long long>(dims[1])
        );
        centers.assign(dims[0]*3, 0.0);
        const herr_t err = H5Dread
        (
            set, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
            centers.data()
        );
        H5Sclose(space);
        H5Dclose(set);
        PetscCheck
        (
            err >= 0, comm, PETSC_ERR_FILE_UNEXPECTED,
            "h5 snapshot '%s': cannot read dataset '/Cells/Centers'",
            file.c_str()
        );
    }
    H5Fclose(fid);

    const std::size_t n = rho.size();
    PetscCheck
    (
        n > 0 && u.size() == n && v.size() == n && w.size() == n
        && T.size() == n && centers.size() == 3*n,
        comm, PETSC_ERR_FILE_UNEXPECTED,
        "h5 snapshot '%s': field sizes disagree (rho %d, u %d, v %d, w %d, "
        "T %d, centers %d)",
        file.c_str(), static_cast<int>(n), static_cast<int>(u.size()),
        static_cast<int>(v.size()), static_cast<int>(w.size()),
        static_cast<int>(T.size()),
        static_cast<int>(centers.size()/3)
    );

    cells.resize(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        H5SnapshotCell& s = cells[i];
        s.center = Vec3
        (
            centers[3*i + 0], centers[3*i + 1], centers[3*i + 2]
        );
        s.rho = rho[i];
        s.U   = Vec3(u[i], v[i], w[i]);
        s.T   = T[i];
        PetscCheck
        (
            s.rho > 0 && s.T > 0 && std::isfinite(s.rho)
            && std::isfinite(s.T) && std::isfinite(s.U.x)
            && std::isfinite(s.U.y) && std::isfinite(s.U.z),
            comm, PETSC_ERR_ARG_OUTOFRANGE,
            "h5 snapshot '%s': cell %d has non-physical primitives "
            "(rho=%g T=%g)", file.c_str(), static_cast<int>(i),
            static_cast<double>(s.rho), static_cast<double>(s.T)
        );
    }

    LOG
    (
        0, "[initFields] h5 snapshot '%s': %d cells",
        file.c_str(), static_cast<int>(n)
    );

    return PETSC_SUCCESS;
}

bool regionContains
(
    const InitRegion& region,
    const Vec3&       x,
    const PetscInt    dim
)
{
    const PetscInt nd = std::max<PetscInt>(1, std::min<PetscInt>(3, dim));

    switch (region.shape)
    {
    case RegionShape::box:
        for (PetscInt d = 0; d < nd; ++d)
        {
            if (x[d] < region.min[d] || x[d] > region.max[d]) return false;
        }
        return true;

    case RegionShape::sphere:
    {
        Real d2 = 0;
        for (PetscInt d = 0; d < nd; ++d)
        {
            const Real dx = x[d] - region.center[d];
            d2 += dx*dx;
        }
        return d2 <= region.radius*region.radius;
    }

    case RegionShape::cylinder:
    {
        const Vec3 a = normalized(region.axis);
        const Vec3 d = x - region.center;

        Real along = 0;
        for (PetscInt i = 0; i < nd; ++i) along += d[i]*a[i];
        if (std::abs(along) > region.halfLength) return false;

        Real radial2 = 0;
        for (PetscInt i = 0; i < nd; ++i)
        {
            const Real r = d[i] - along*a[i];
            radial2 += r*r;
        }
        return radial2 <= region.radius*region.radius;
    }
    }

    return false;
}

//- Signed distance to the region boundary along the blending direction:
//- positive inside, negative outside, and 0 on the boundary.  For a box only
//- the two faces normal to `blendDir` contribute, so a face that coincides
//- with the domain boundary (the axis, the wedge planes) never acts as a
//- transition.
Real regionBlendDistance
(
    const InitRegion& region,
    const Vec3&       x,
    const PetscInt    dim
)
{
    const PetscInt nd = std::max<PetscInt>(1, std::min<PetscInt>(3, dim));
    const PetscInt bd = std::max<PetscInt>
    (
        0, std::min<PetscInt>(nd - 1, region.blendDir)
    );

    switch (region.shape)
    {
    case RegionShape::box:
        return std::min(x[bd] - region.min[bd], region.max[bd] - x[bd]);

    case RegionShape::sphere:
    {
        Real d2 = 0;
        for (PetscInt d = 0; d < nd; ++d)
        {
            const Real dx = x[d] - region.center[d];
            d2 += dx*dx;
        }
        return region.radius - std::sqrt(d2);
    }

    case RegionShape::cylinder:
    {
        const Vec3 a = normalized(region.axis);
        const Vec3 d = x - region.center;

        Real along = 0;
        for (PetscInt i = 0; i < nd; ++i) along += d[i]*a[i];

        Real radial2 = 0;
        for (PetscInt i = 0; i < nd; ++i)
        {
            const Real r = d[i] - along*a[i];
            radial2 += r*r;
        }
        return std::min
        (
            region.radius - std::sqrt(radial2),
            region.halfLength - std::abs(along)
        );
    }
    }

    return -1.0e30;
}

} // namespace unilowp
