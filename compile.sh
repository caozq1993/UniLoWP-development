#!/usr/bin/env bash
# Compile the UGKWP PETSc solver.
#
#   ./compile.sh              incremental build
#   ./compile.sh --full       force a full rebuild of every object
#   ./compile.sh --full 8     force a full rebuild using 8 MPI-rank-free cores
#
# PETSc is located by pkg-config name "petsc"; override with:
#   PETSC_PC=petsc_3.19 ./compile.sh
set -euo pipefail

cd "$(dirname "$0")"

FULL=0
JOBS="$(nproc 2>/dev/null || echo 4)"

for arg in "$@"; do
    case "$arg" in
        --full|-f) FULL=1 ;;
        *[!0-9]*)  echo "unknown argument: $arg" >&2; exit 2 ;;
        *)         JOBS="$arg" ;;
    esac
done

echo "== PETSc package : ${PETSC_PC:-petsc}"
echo "== jobs          : ${JOBS}"
echo "== mode          : $([ "$FULL" = 1 ] && echo full || echo incremental)"

if [ "$FULL" = 1 ]; then
    make -B -j"${JOBS}"
else
    make -j"${JOBS}"
fi

echo
echo "== built: $(ls -l unilowp | awk '{print $5" bytes  "$6" "$7" "$8}')"
