"""Run the task 1 benchmark from a cluster login node."""

import csv
import math
import re
import shlex
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import mkdtemp


TASK_DIR = Path(__file__).resolve().parent
LENGTHS = (100_000, 1_000_000, 10_000_000)
CONFIGURATIONS = ((1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (4, 2), (8, 2))
REPEATS = 5


def run_job(ranks, nodes, executable, log):
    binary = shlex.quote(str(executable))
    command = f"""set -e
for length in {' '.join(map(str, LENGTHS))}; do
    for repeat in {' '.join(map(str, range(1, REPEATS + 1)))}; do
        printf 'Sample %s %s\n' "$length" "$repeat"
        mpirun -np {ranks} {binary} "$length"
    done
done"""
    try:
        job = subprocess.check_output(
            ["sbatch", "--wait", "--parsable", "-p", "gnu",
             "-N", str(nodes), "-n", str(ranks), "--ntasks-per-node", str(ranks // nodes),
             "--output", str(log), "--wrap", command],
            cwd=TASK_DIR, text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Slurm job failed. Check {log}") from error
    return job.strip().split(";")[0]


def read_samples(log, ranks, nodes):
    blocks = re.split(r"^Sample (\d+) (\d+)\s*$", log.read_text(), flags=re.MULTILINE)
    samples = {}
    for length, repeat, block in zip(blocks[1::3], blocks[2::3], blocks[3::3]):
        key = (int(length), int(repeat))
        sequential = re.findall(r"^Sequential time: (\S+) s$", block, re.MULTILINE)
        mpi = re.findall(r"^MPI time: (\S+) s$", block, re.MULTILINE)
        placement = re.findall(r"^Rank (\d+) on (\S+): (\d+) elements", block, re.MULTILINE)
        hosts = Counter(host for _, host, _ in placement)
        if (key in samples or len(sequential) != 1 or len(mpi) != 1
                or re.findall(r"^Global max: (.+)$", block, re.MULTILINE) != ["-1"]
                or sorted(int(rank) for rank, _, _ in placement) != list(range(ranks))
                or sum(int(count) for _, _, count in placement) != key[0]
                or sorted(hosts.values()) != [ranks // nodes] * nodes):
            raise RuntimeError(f"Unexpected result or rank placement for sample {key} in {log}")

        seq_time, mpi_time = float(sequential[0]), float(mpi[0])
        if not all(math.isfinite(time) and time > 0 for time in (seq_time, mpi_time)):
            raise RuntimeError(f"Invalid timings for sample {key} in {log}")
        samples[key] = (seq_time, mpi_time, " ".join(sorted(hosts)))

    expected = {(length, repeat) for length in LENGTHS for repeat in range(1, REPEATS + 1)}
    if samples.keys() != expected:
        raise RuntimeError(f"Missing or unexpected samples in {log}")
    return samples


def main():
    results = TASK_DIR / "results"
    results.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix="mpi-task1-", dir=results))
    print(f"Results: {run}", flush=True)

    executable = run / "task1.out"
    subprocess.run(["mpicxx", "-O3", "main.cpp", "-o", str(executable)], cwd=TASK_DIR, check=True)
    with (run / "timings.csv").open("w", newline="") as raw, (run / "summary.csv").open("w", newline="") as summary:
        raw_writer = csv.writer(raw)
        summary_writer = csv.writer(summary)
        raw_writer.writerow(("vector_length", "ranks", "nodes", "repeat", "job_id", "hosts",
                             "sequential_s", "mpi_s", "speedup"))
        summary_writer.writerow(("vector_length", "ranks", "nodes", "sequential_median_s", "mpi_median_s", "speedup"))

        for ranks, nodes in CONFIGURATIONS:
            print(f"Running {ranks} ranks on {nodes} node(s)", flush=True)
            log = run / f"ranks-{ranks}-nodes-{nodes}.out"
            job = run_job(ranks, nodes, executable, log)
            samples = read_samples(log, ranks, nodes)
            for length in LENGTHS:
                runs = [samples[length, repeat] for repeat in range(1, REPEATS + 1)]
                for repeat, (seq_time, mpi_time, hosts) in enumerate(runs, 1):
                    raw_writer.writerow((length, ranks, nodes, repeat, job, hosts,
                                         seq_time, mpi_time, seq_time / mpi_time))
                seq_median = median(row[0] for row in runs)
                mpi_median = median(row[1] for row in runs)
                summary_writer.writerow((length, ranks, nodes, seq_median, mpi_median, seq_median / mpi_median))
            raw.flush()
            summary.flush()
            print(f"Completed job {job}", flush=True)


if __name__ == "__main__":
    main()
