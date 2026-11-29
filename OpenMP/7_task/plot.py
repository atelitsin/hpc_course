"""Графики времени и ускорения для способов редукции OpenMP."""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaling_plots import plot_scaling


def main():
    default_csv = Path(__file__).resolve().parent / "results" / "bench_dot.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=default_csv)
    parser.add_argument("--threads", type=int, default=8,
                        help="число потоков на графике влияния размера")
    parser.add_argument("--cores", type=int, default=8,
                        help="число ядер машины, на которой выполнены замеры")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    expected = {"seq", "atomic", "critical", "lock", "reduction"}
    if set(data["variant"]) != expected:
        parser.error("Нужны замеры seq, atomic, critical, lock и reduction.")
    if not data["seconds"].gt(0).all():
        parser.error("Время каждого замера должно быть положительным.")

    summary = data.groupby(["variant", "n", "threads"])["seconds"].agg(
        median_seconds="median",
        q1_seconds=lambda sample: sample.quantile(0.25),
        q3_seconds=lambda sample: sample.quantile(0.75),
        samples="size",
    ).reset_index()
    sequential = summary[summary["variant"] == "seq"].set_index("n")["median_seconds"]
    summary["sequential_seconds"] = summary["n"].map(sequential)
    summary["speedup"] = summary["sequential_seconds"] / summary["median_seconds"]
    if summary["speedup"].isna().any():
        parser.error("Для каждого размера нужен замер seq.")

    fixed = summary[(summary["threads"] == args.threads) & (summary["variant"] != "seq")]
    if len(fixed) != len(sequential) * (len(expected) - 1):
        parser.error("Для --threads нужны замеры всех параллельных вариантов на каждом размере.")

    output = args.csv.parent
    summary.to_csv(output / "summary.csv", index=False)
    plot_scaling(summary, output, args.threads, args.cores, "Способы редукции OpenMP",
                 log_thread_speedup=True)


if __name__ == "__main__":
    main()
