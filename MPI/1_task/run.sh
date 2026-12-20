#!/bin/sh
set -e

usage() {
    echo "Usage: $0 [processes [vector_size [nodes [exp_terms]]]]" >&2
    exit 1
}

[ "$#" -le 4 ] || usage

processes=${1-2}
vector_size=${2-6}
nodes=${3-1}
exp_terms=${4-0}

for value in "$processes" "$vector_size" "$nodes" "$exp_terms"; do
    case "$value" in
        ''|*[!0-9]*) usage ;;
    esac
done
[ "$processes" -gt 0 ] && [ "$vector_size" -gt 0 ] && [ "$nodes" -gt 0 ] || usage
[ "$nodes" -le "$processes" ] || usage

cd "$(dirname "$0")"
mpicxx -O3 main.cpp -o task1
sbatch -p gnu -N "$nodes" -n "$processes" --wrap="mpirun -np $processes ./task1 $vector_size $exp_terms"
