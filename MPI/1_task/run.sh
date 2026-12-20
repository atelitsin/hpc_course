#!/bin/sh
set -e

cd "$(dirname "$0")"
mpicxx main.cpp -o task1
sbatch -n 2 --wrap='mpirun ./task1'
