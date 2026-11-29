"""Measure the consumer's waiting and computation without changing task8."""

import argparse
import csv
import os
from pathlib import Path
from statistics import median
import subprocess

from data.generate_vectors import FIXED_PAIRS, input_path

TASK_DIR = Path(__file__).resolve().parent
LENGTHS = (8, 512, 8192)
REPEATS = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=TASK_DIR.parent / "build/8_task/task8_profile")
    args = parser.parse_args()
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_THREAD_LIMIT="2")
    rows = []
    exe = args.exe.resolve()
    for length in LENGTHS:
        path = input_path(FIXED_PAIRS, length)
        expected = subprocess.check_output([exe, path], timeout=60)
        for repeat in range(1, REPEATS + 1):
            result = subprocess.run(
                [exe, "--sections", path], env=env,
                capture_output=True, check=True, timeout=60,
            )
            if result.stdout != expected or expected.count(b"\n") != FIXED_PAIRS:
                raise RuntimeError(f"Результаты не совпали: {path.name}")
            wait, compute, total = map(float, result.stderr.strip().split(b","))
            if not 0 < wait + compute <= total:
                raise RuntimeError(f"Некорректные таймеры: {path.name}")
            rows.append((length, FIXED_PAIRS, repeat, wait, compute, total,
                         100 * wait / total, 100 * compute / total))
        samples = rows[-REPEATS:]
        print(f"{length}: ожидание {median(row[6] for row in samples):.2f}%, "
              f"вычисление {median(row[7] for row in samples):.2f}%", flush=True)

    output = TASK_DIR / "results" / "consumer_profile.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("vector_length", "pair_count", "repeat", "cv_wait_s",
                         "dot_product_s", "consumer_loop_s", "cv_wait_percent",
                         "dot_product_percent"))
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
