#!/usr/bin/env bash
# Remove this case's run logs and old run data.
#   ./clean.sh          logs + output/ (figures/ and REF/ are kept)
#   ./clean.sh --all    also remove figures/
set -u
cd "$(dirname "$0")" || exit 1
shopt -s nullglob

n=0
for f in log.* *.log *.rst *.vtk *.vtu *.pvtu; do
    if [ -e "$f" ]; then rm -f -- "$f"; n=$((n+1)); fi
done
for f in output/*; do
    if [ -e "$f" ]; then rm -rf -- "$f"; n=$((n+1)); fi
done
if [ -d __pycache__ ]; then rm -rf -- __pycache__; n=$((n+1)); fi
if [ "${1:-}" = "--all" ] && [ -d figures ]; then
    for f in figures/*; do
        if [ -e "$f" ]; then rm -rf -- "$f"; n=$((n+1)); fi
    done
fi
echo "[clean] $(basename "$PWD"): removed $n item(s)"
