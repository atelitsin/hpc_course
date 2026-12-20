#!/bin/sh
set -e

usage() {
    echo "Usage: $0 [processes [vector_size [nodes]]]" >&2
    exit 1
}

[ "$#" -le 3 ] || usage

processes=${1-2}
vector_size=${2-6}
nodes=${3-1}

for value in "$processes" "$vector_size" "$nodes"; do
    case "$value" in
        ''|*[!0-9]*) usage ;;
    esac
    [ "$value" -gt 0 ] || usage
done
[ "$nodes" -le "$processes" ] || usage

cd "$(dirname "$0")"
mpicxx -O3 main.cpp -o task1
sbatch -p gnu -N "$nodes" -n "$processes" --wrap="mpirun -np $processes ./task1 $vector_size"
