"""Графики времени и ускорения максимума среди минимумов строк."""

import argparse
from pathlib import Path

import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaling_plots import plot_scaling, draw_curve, save
import matplotlib.pyplot as plt


def main():
    default_csv = Path(__file__).resolve().parent / "results" / "bench_matrix.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=default_csv)
    parser.add_argument("--threads", type=int, default=8,
                        help="фиксированное число потоков на графике размеров")
    parser.add_argument("--cores", type=int, default=8, help="число ядер машины замеров")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    summary = data.groupby(["variant", "n", "threads"])["seconds"].agg(
        median_seconds="median", q1_seconds=lambda sample: sample.quantile(0.25),
        q3_seconds=lambda sample: sample.quantile(0.75), samples="size",
    ).reset_index()
    sequential = summary[summary["variant"] == "seq"].set_index("n")["median_seconds"]
    variants = summary[summary["variant"] != "seq"]
    if sequential.empty or not {"reduction"} <= set(variants["variant"]):
        parser.error("Нужны замеры seq и reduction.")
    if args.threads not in set(variants["threads"]):
        parser.error("В CSV нет замеров для --threads. Укажи число потоков из файла.")

    summary["sequential_seconds"] = summary["n"].map(sequential)
    summary["speedup"] = (
        summary["sequential_seconds"].where(summary["sequential_seconds"] > 0)
        / summary["median_seconds"].where(summary["median_seconds"] > 0)
    )
    missing = summary["speedup"].isna().sum()
    if missing:
        print(f"Пропущено ускорений из-за нулевой или отсутствующей медианы: {missing}")

    output = args.csv.parent
    summary.to_csv(output / "summary.csv", index=False)
    plot_scaling(summary, output, args.threads, args.cores, "Максимум среди минимумов строк", "Сторона матрицы N × N")

    large_sizes = sorted(variants["n"].unique())[-2:]
    fig, axes = plt.subplots(2, len(large_sizes), squeeze=False, figsize=(10, 6.5),
                             layout="constrained")
    for col, n in enumerate(large_sizes):
        time, speed = axes[:, col]
        group = summary[(summary["variant"] == "reduction") & (summary["n"] == n)]
        draw_curve(time, group, "threads", "reduction", "time")
        draw_curve(speed, group, "threads", "reduction", "speedup")
        time.axhline(sequential[n] * 1e6, color="gray", ls="--", label="seq")
        time.set_yscale("log")
        time.set_title(f"{n:,} × {n:,}".replace(",", " "))
        time.set_ylabel("Время, мкс · медиана и Q1–Q3")
        speed.plot(group.threads, group.threads, "--", color="gray", label="Идеальное S = p")
        speed.axhline(1, color="gray", ls=":")
        speed.set_ylabel("Ускорение относительно seq")
        for axis in (time, speed):
            axis.axvline(args.cores, ls=":", color="#687887", label=f"{args.cores} ядер")
            axis.set_xlabel("Число потоков")
            axis.legend(fontsize=8)
            axis.grid(alpha=0.25)
    save(fig, output, "large_matrices")


if __name__ == "__main__":
    main()
