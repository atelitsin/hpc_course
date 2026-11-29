"""Compare task8's sequential and OpenMP sections modes."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
from statistics import median
from time import perf_counter

from data.generate_vectors import input_path, sweeps


TASK_DIR = Path(__file__).resolve().parent
MODES = {"sequential": (), "sections": ("--sections",)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=TASK_DIR.parent / "build/8_task/task8")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_THREAD_LIMIT="2")
    results = TASK_DIR / "results"
    results.mkdir(exist_ok=True)
    fields = ("sweep", "pair_count", "vector_length", "input_bytes")
    with (results / "timings.csv").open("w", newline="") as raw, (
        results / "summary.csv"
    ).open("w", newline="") as summary:
        raw_writer = csv.writer(raw)
        summary_writer = csv.writer(summary)
        raw_writer.writerow((*fields, "mode", "repeat", "seconds"))
        summary_writer.writerow((*fields, "sequential_median_s", "sections_median_s", "speedup"))

        for sweep, count, length in sweeps():
            path = input_path(count, length)
            case = (sweep, count, length, path.stat().st_size)
            commands = {
                mode: [str(args.exe.resolve()), *flags, str(path)]
                for mode, flags in MODES.items()
            }
            outputs = {
                mode: subprocess.check_output(command, env=env, timeout=60)
                for mode, command in commands.items()
            }
            if outputs["sequential"] != outputs["sections"] or outputs["sequential"].count(b"\n") != count:
                raise RuntimeError(f"Unexpected results for {path.name}")

            samples = {mode: [] for mode in MODES}
            for repeat in range(1, args.repeats + 1):
                order = list(MODES) if repeat % 2 else list(reversed(MODES))
                for mode in order:
                    start = perf_counter()
                    subprocess.run(commands[mode], stdout=subprocess.DEVNULL, env=env, check=True)
                    elapsed = perf_counter() - start
                    samples[mode].append(elapsed)
                    raw_writer.writerow((*case, mode, repeat, f"{elapsed:.9f}"))

            sequential = median(samples["sequential"])
            sections = median(samples["sections"])
            summary_writer.writerow((*case, f"{sequential:.9f}", f"{sections:.9f}", f"{sequential / sections:.6f}"))
            print(f"{sweep}: {count} × {length}, {sequential / sections:.3f}x", flush=True)


if __name__ == "__main__":
    main()
