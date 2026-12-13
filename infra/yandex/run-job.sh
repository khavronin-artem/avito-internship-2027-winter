#!/usr/bin/env bash
set -euo pipefail

job=$1
cd /srv/i2i/repo
git init --quiet
git fetch --quiet "$job/code.bundle" HEAD
git checkout --quiet --detach FETCH_HEAD
rm "$job/code.bundle"

mkdir -p ../tracking/mlruns
export MLFLOW_TRACKING_URI=sqlite:////srv/i2i/tracking/mlflow.db
export TMPDIR=/srv/i2i/tmp
uv="$HOME/.local/bin/uv"
"$uv" sync --locked --no-dev
if [[ ${2:-run} == setup ]]; then exit; fi

source "$job/args.sh"
trap 'if [[ -f "$job/resources.txt" ]]; then cat "$job/resources.txt"; fi' EXIT
/usr/bin/time -v -o "$job/resources.txt" \
    "$uv" run --locked --no-dev i2i-rec "$@" | tee "$job/run-id"
