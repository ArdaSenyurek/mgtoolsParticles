#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sources=${MGLET_SOURCES_DIR:-"$root/../../MGLET-sources"}
sources=$(cd -- "$sources" && pwd)
jobs=${1:-4}

for solver in flow particles; do
    build_dir="$root/build/$solver"
    cache_options=()
    if [[ -f "$build_dir/CMakeCache.txt" ]] && \
        ! grep -Fxq "CMAKE_CACHEFILE_DIR:INTERNAL=$build_dir" "$build_dir/CMakeCache.txt"; then
        cache_options+=(--fresh)
    fi
    options=(-DMGLET_REAL64=OFF)
    if [[ $solver == particles ]]; then
        options=(-DMGLET_REAL64=ON -DCMAKE_EXE_LINKER_FLAGS=-fopenmp)
    fi
    cmake "${cache_options[@]}" -S "$sources/$solver" -B "$build_dir" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
        -DCMAKE_Fortran_COMPILER=gfortran \
        -DHDF5_PREFER_PARALLEL=ON \
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
        -DFETCHCONTENT_SOURCE_DIR_EXPRTK="$sources/dependencies/exprtk" \
        -DFETCHCONTENT_SOURCE_DIR_JSON="$sources/dependencies/json" \
        "${options[@]}"
    cmake --build "$build_dir" --target mglet --parallel "$jobs"
done
