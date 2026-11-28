#!/usr/bin/env bash
# Open the drosomark marking app for one project folder (macOS: double-click it in Finder;
# launch_mark.sh on Linux and launch_mark.bat on Windows do the same).
#
# Copy this file into the project folder and run it there. It:
#   1. uses the project folder DROSOMARK_DIR, or else the folder this file is in;
#   2. finds Python: DROSOMARK_PYTHON if set; else the conda environment named by
#      DROSOMARK_CONDA_ENV; else .venv in the project folder or the folder above it; else the
#      `python3` on PATH;
#   3. reads the annotator id from ANNOTATOR.txt in the project folder (its first line that
#      is not blank and does not start with ;), or asks for it;
#   4. runs `python -m drosomark mark --dir <folder> --annotator <id>`.
set -u

here="$(cd "$(dirname "$0")" && pwd)"
dir="${DROSOMARK_DIR:-$here}"

fail() {
    echo "error: $*" >&2
    read -r -p "Press Enter to close. " _ || true
    exit 1
}

trim() { sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'; }

run=()
if [ -n "${DROSOMARK_PYTHON:-}" ]; then
    run=("$DROSOMARK_PYTHON")
elif [ -n "${DROSOMARK_CONDA_ENV:-}" ]; then
    conda="${CONDA_EXE:-$(command -v conda || true)}"
    [ -n "$conda" ] || fail "DROSOMARK_CONDA_ENV is set to '$DROSOMARK_CONDA_ENV' but conda is not found. Set CONDA_EXE to the conda program."
    run=("$conda" run --no-capture-output -n "$DROSOMARK_CONDA_ENV" python)
elif [ -x "$dir/.venv/bin/python" ]; then
    run=("$dir/.venv/bin/python")
elif [ -x "$dir/../.venv/bin/python" ]; then
    run=("$dir/../.venv/bin/python")
elif command -v python3 >/dev/null 2>&1; then
    run=("python3")
else
    fail "no Python found. Set DROSOMARK_PYTHON or DROSOMARK_CONDA_ENV, or make a .venv here."
fi

"${run[@]}" -c "import drosomark" 2>/dev/null \
    || fail "drosomark is not installed for ${run[*]}. Install it from the drosomark folder with: python -m pip install \".[app]\""

id=""
if [ -f "$dir/ANNOTATOR.txt" ]; then
    id="$(grep -v -e '^[[:space:]]*$' -e '^;' "$dir/ANNOTATOR.txt" | head -n 1 | trim)"
fi
if [ -z "$id" ]; then
    read -r -p "Annotator id: " id || fail "no annotator id given."
    id="$(printf '%s' "$id" | trim)"
fi
[ -n "$id" ] || fail "no annotator id given."

"${run[@]}" -m drosomark mark --dir "$dir" --annotator "$id"
status=$?
[ "$status" -eq 0 ] || fail "the marking app stopped with status $status."
