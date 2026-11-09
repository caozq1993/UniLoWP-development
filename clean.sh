#!/usr/bin/env bash
# Remove every build artefact so that the next ./compile.sh starts from scratch.
#
#   ./clean.sh          delete build/ and the unilowp binary
#   ./clean.sh --all    also delete generated logs and solver output
#
# The source tree, the meshes and the reference tables are never touched.
set -euo pipefail

cd "$(dirname "$0")"

ALL=0
for arg in "$@"; do
    case "$arg" in
        --all|-a) ALL=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

echo "== removing build/ and unilowp"
rm -rf build unilowp

if [ "$ALL" = 1 ]; then
    echo "== removing solver logs and output"
    find examples -maxdepth 2 -type f -name 'log.*' -delete 2>/dev/null || true
    find examples -maxdepth 3 -type d -name output -prune -exec rm -rf {} + 2>/dev/null || true
fi

echo "== clean done"
