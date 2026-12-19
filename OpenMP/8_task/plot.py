"""Графики времени и ускорения для задания 8."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator


def plot_sweep(rows, key, xlabel, title, output):
    rows = sorted(rows, key=lambda row: int(row[key]))
    x = [int(row[key]) for row in rows]

    fig, (time_ax, speed_ax) = plt.subplots(
        2, 1, figsize=(8.5, 6.5), sharex=True, layout="constrained"
    )
    fig.suptitle(title, fontsize=15)

    time_ax.plot(x, [float(row["sequential_median_s"]) for row in rows],
                 "o-", color="#2166ac", label="Последовательно")
    time_ax.plot(x, [float(row["sections_median_s"]) for row in rows],
                 "s-", color="#b64d17", label="OpenMP sections")
    time_ax.set_yscale("log")
    time_ax.set_ylabel("Медиана времени, с")
    time_ax.legend()

    speed_ax.axhline(1, linestyle="--", color="#666666", label="Одинаковое время")
    speed_ax.plot(x, [float(row["speedup"]) for row in rows], "s-", color="#b64d17")
    speed_ax.set_ylim(0, 1.15)
    speed_ax.set_ylabel("Ускорение: Tпосл / Tsections")
    speed_ax.legend(loc="lower right")
    speed_ax.set_xlabel(xlabel)
    speed_ax.set_xscale("log")
    speed_ax.set_xticks(x)
    speed_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " ")))
    speed_ax.xaxis.set_minor_locator(NullLocator())

    for ax in (time_ax, speed_ax):
        ax.grid(True, alpha=0.25)

    fig.savefig(output / f"{key}.png", dpi=160)
    fig.savefig(output / f"{key}.pdf")
    plt.close(fig)


def plot_exp_speedup(output):
    with (output / "exp_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    terms = [int(row["exp_terms"]) for row in rows]
    speedup = [float(row["speedup"]) for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 3.2), layout="constrained")
    ax.axhline(1, linestyle="--", color="#666666", label="Одинаковое время")
    ax.plot(terms, speedup, "o-", color="#006c83", label="OpenMP sections")
    ax.set(xlabel="Вычислений exp на элемент",
           ylabel="Ускорение, раз", xticks=[0, 4, 8, 16, 24, 32], ylim=(0.9, 1.8))
    ax.set_title("10 000 пар векторов длины 512", loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(output / "exp_speedup.png", dpi=220)
    fig.savefig(output / "exp_speedup.pdf")
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent / "results"
    with (output / "summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    for key, fixed_key, xlabel, fixed_label in (
        ("pair_count", "vector_length", "Число пар", "длина вектора"),
        ("vector_length", "pair_count", "Элементов в векторе", "пар"),
    ):
        series = [row for row in rows if row["sweep"] == key]
        fixed = f"{int(series[0][fixed_key]):,}".replace(",", " ")
        plot_sweep(series, key, xlabel, f"OpenMP sections при фиксированном параметре ({fixed_label} {fixed})", output)

    if (output / "exp_summary.csv").is_file():
        plot_exp_speedup(output)


if __name__ == "__main__":
    main()
