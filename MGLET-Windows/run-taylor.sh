#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
reference=${MGLET_TAYLOR_CASES_DIR:-"$root/../../Archive/MGLET-Taylor/runs"}
results=${MGLET_RESULTS_DIR:-"$root/../results"}
flow="$root/build/flow/src/mglet"
particles="$root/build/particles/src/mglet"
test -x "$flow" && test -x "$particles" || {
    echo 'Build both MGLET solvers with build.sh first.' >&2
    exit 1
}
mkdir -p "$results"
results=$(cd -- "$results" && pwd)
timestamp=$(date -u +%Y-%m-%d__%H-%M-%S)
run_base="$results/taylor_$timestamp"
run="$run_base"
sequence=2
while ! mkdir -- "$run" 2>/dev/null; do
    if [[ ! -d "$run" ]]; then
        echo "Could not create run directory: $run" >&2
        exit 1
    fi
    run="${run_base}_$sequence"
    sequence=$((sequence + 1))
done
echo "Run directory: $run"
mkdir "$run/field" "$run/particles"

cp "$reference/taylor-field/"{grids.h5,parameters.json} "$run/field/"
(
    cd "$run/field"
    mpiexec -n 1 "$flow" > mglet.OUT 2>&1
    grep -Fq 'MGLET FINISHED SUCCESSFULLY!' mglet.OUT
    test -s fields.h5
)

cp "$run/field/"{grids.h5,fields.h5} "$run/particles/"
cp "$reference/taylor-particles/"{parameters.json,ParticleDict.txt,check_case.py} "$run/particles/"
(
    cd "$run/particles"
    mpiexec -n 1 "$particles" > mglet.OUT 2>&1
    grep -Fq 'PARTICLE SIMULATION FINISHED SUCCESSFULLY.' mglet.OUT
    cmp fields.h5 ../field/fields.h5
    python3 check_case.py
)
