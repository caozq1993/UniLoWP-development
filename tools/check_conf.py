#!/usr/bin/env python3
"""tools/check_conf.py

Validate case configuration files against the keys the solver actually reads.

The key set is EXTRACTED FROM THE SOURCE (properties.C) at run time, so this
tool cannot go stale when a property is added or removed.  PETSc's options
database silently ignores unknown keys, which is how a removed option can
linger in a case file for months and make a run look unsupported/different
from what the file says -- that is what this checker exists to prevent.

Usage
    python3 tools/check_conf.py                      # all examples/**/*.conf
    python3 tools/check_conf.py FILE [FILE ...]      # selected files
    python3 tools/check_conf.py --unused             # also list keys a file
                                                     # sets to their default
Exit status is 1 if any unknown key or duplicate assignment is found.
"""
import argparse
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "properties.C")

# Keys whose getter lives in a multi-line call: captured by a DOTALL regex.
GET_RE = re.compile(r'get(?:Real|Int|Bool|Str|StrList|Vec3)\s*\(\s*\w+\s*,\s*"([^"]+)"',
                    re.S)
# Structural keys consumed outside the property parser.
EXTRA = {"output", "restart.file", "restart.write", "debug", "mesh.type",
         "mesh.file", "collisionModel", "wallAccommodation"}
# Pattern keys: bc.<side>[.rho|.U|.T|.accommodation], gmsh.<id|name>.
PATTERNS = [re.compile(r"^bc\.(left|right|bottom|top|front|back)"
                       r"(\.(rho|U|T|accommodation))?$"),
            re.compile(r"^gmsh\.[A-Za-z0-9_.\-]+$")]


def known_keys():
    with open(SRC, encoding="utf-8") as f:
        src = f.read()
    keys = set(GET_RE.findall(src)) | EXTRA
    # Restart keys are read as "restart.file"/"restart.write" (with the dot).
    return {k for k in keys if not k.startswith("//")}


def is_known(key, known):
    if key in known:
        return True
    return any(p.match(key) for p in PATTERNS)


def check_file(path, known):
    unknown, dup = [], []
    seen = set()
    nkeys = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.split()[0]
            if not is_known(tok, known):
                unknown.append((ln, tok, line))
                continue
            nkeys += 1
            if tok in seen:
                dup.append((ln, tok))
            seen.add(tok)
    return nkeys, unknown, dup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--unused", action="store_true")
    a = ap.parse_args()

    known = known_keys()
    files = a.files or sorted(glob.glob(os.path.join(ROOT, "examples", "**",
                                                     "*.conf"), recursive=True))
    if not files:
        raise SystemExit("no config files found")

    bad = 0
    tot_unknown = 0
    for f in files:
        n, unk, dup = check_file(f, known)
        rel = os.path.relpath(f, ROOT)
        tag = "ok  " if not unk and not dup else "FAIL"
        print(f"{tag} {rel:62s} keys={n}")
        for ln, tok, line in unk:
            tot_unknown += 1
            print(f"       unknown key  line {ln:4d}: {line}")
        for ln, tok in dup:
            print(f"       duplicate    line {ln:4d}: {tok}")
        if unk or dup:
            bad += 1
        if a.unused and not unk and not dup:
            used = {ln.split()[0] for ln, _ in
                    [(i, 0) for i, r in enumerate(open(f, encoding="utf-8",
                     errors="replace"), 1)
                     if r.split("#", 1)[0].strip()]}
            missing = sorted(known - used - {"gmsh.*"})
            print(f"       not set (default): {' '.join(missing)}")

    print(f"\n{len(files)} files, {bad} with problems, "
          f"{tot_unknown} unknown-key lines; {len(known)} known keys")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
