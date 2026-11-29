"""Графики времени и ускорения для задания 9."""

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scaling_plots import save, style_axes
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


VARIANTS = {
    ("seq", 1, 1): ("Последовательно", "#555555", "s"),
    ("rows", 8, 1): ("По строкам, 8 потоков", "#007398", "^"),
    ("nested", 8, 1): ("8×1", "#ba501b", "o"),
    ("nested", 4, 2): ("4×2", "#21834f", "D"),
    ("nested", 2, 4): ("2×4", "#8053a1", "v"),
    ("nested", 1, 8): ("1×8", "#9b6700", "P"),
}


def plot_sizes(data, sizes, output, fixed_rows=None):
    width_sweep = fixed_rows is not None
    fig, axes = plt.subplots(3 if width_sweep else 2, 1, sharex=True,
                             figsize=(10, 9) if width_sweep else (9, 7),
                             layout="constrained")
    time, speed = axes[:2]
    title = (f"Влияние числа столбцов · {fixed_rows} строк" if width_sweep
             else "Максимум среди минимумов строк · влияние размера матрицы")
    fig.suptitle(title)
    for variant, (label, color, marker) in VARIANTS.items():
        measurements = [data[n, variant] for n in sizes]
        time.plot(sizes, [entry[0] for entry in measurements], label=label,
                  color=color, marker=marker)
        if variant[0] != "seq":
            speed.plot(sizes, [entry[1] for entry in measurements], color=color, marker=marker)
        if width_sweep and variant[0] == "nested":
            relative_to_rows = [data[n, ("rows", 8, 1)][0] / entry[0]
                                for n, entry in zip(sizes, measurements)]
            axes[2].plot(sizes, relative_to_rows, color=color, marker=marker)

    time.legend(ncol=2, fontsize=9)
    speed.axhline(1, color="gray", ls="--", label="S = 1")
    speed.legend()
    style_axes(time, "Медиана времени, мкс")
    style_axes(speed, "Ускорение относительно seq")
    if width_sweep:
        axes[2].axhline(1, color="gray", ls="--")
        style_axes(axes[2], "Ускорение относительно\n8 потоков по строкам")
    bottom = axes[-1]
    bottom.set_xscale("log")
    bottom.set_xticks(sizes, [f"{n:,}".replace(",", " ") for n in sizes],
                      rotation=35 if width_sweep else 0)
    bottom.xaxis.set_minor_locator(NullLocator())
    bottom.set_xlabel("Число столбцов" if width_sweep else "Сторона матрицы N × N")
    save(fig, output, "width" if width_sweep else "sizes")


def plot_configurations(data, sizes, output):
    variants = [variant for variant in VARIANTS if variant[0] != "seq"]
    labels = ["По строкам\n8 потоков"] + [VARIANTS[variant][0] for variant in variants[1:]]
    fig, axes = plt.subplots(2, len(sizes), sharey="row", squeeze=False,
                             figsize=(4.4 * len(sizes), 6.4), layout="constrained")
    fig.suptitle("Распределение восьми потоков между двумя уровнями")
    for column, n in enumerate(sizes):
        time, speed = axes[:, column]
        time.set_title(f"{n} × {n}")
        for position, variant in enumerate(variants):
            elapsed, speedup = data[n, variant]
            _, color, marker = VARIANTS[variant]
            time.plot(position, elapsed, color=color, marker=marker, markersize=8)
            speed.plot(position, speedup, color=color, marker=marker, markersize=8)
        time.axhline(data[n, ("seq", 1, 1)][0], color="gray", ls="--", label="seq")
        speed.axhline(1, color="gray", ls="--", label="S = 1")
        style_axes(time, "Медиана времени, мкс" if column == 0 else "")
        style_axes(speed, "Ускорение относительно seq" if column == 0 else "")
        time.set_xticks([])
        speed.set_xticks(range(len(labels)), labels)
        speed.set_xlabel("Внешняя × внутренняя команда")
    axes[0, 0].legend()
    axes[1, 0].legend()
    save(fig, output, "configurations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_csv = Path(__file__).resolve().parent / "results" / "summary.csv"
    parser.add_argument("csv", nargs="?", type=Path, default=default_csv)
    args = parser.parse_args()

    with args.csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        width_sweep = "columns" in (reader.fieldnames or [])
        size_key = "columns" if width_sweep else "n"
        rows = list(reader)
        data = {
            (int(row[size_key]), (row["variant"], int(row["outer"]), int(row["inner"]))):
                (float(row["median_seconds"]) * 1e6, float(row["speedup"]))
            for row in rows
        }
    sizes = sorted({n for n, _ in data})
    if not sizes or any((n, variant) not in data for n in sizes for variant in VARIANTS):
        parser.error("Для каждого размера нужны последовательная версия и все пять параллельных вариантов.")
    if width_sweep:
        row_counts = {int(row["rows"]) for row in rows}
        if len(row_counts) != 1:
            parser.error("Для графика по ширине число строк должно быть фиксированным.")
        plot_sizes(data, sizes, args.csv.parent, row_counts.pop())
    else:
        plot_sizes(data, sizes, args.csv.parent)
        plot_configurations(data, sizes[-2:], args.csv.parent)


if __name__ == "__main__":
    main()
