"""Графики для эксперимента с симметричной лентой при фиксированном chunk."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    output = Path(__file__).resolve().parent / "results"
    data = pd.read_csv(output / "bandwidth_sweep.csv")
    data["width"] = 2 * data["format"].str.extract(r"^banded_kl(\d+)$")[0].astype(int) + 1
    n, = data.n.unique()
    parallel = data[data.schedule != "sequential"]
    threads, = parallel.threads.unique()
    chunk, = parallel.chunk.unique()

    grouped = data.groupby(["width", "schedule"]).seconds
    median = grouped.median().unstack()
    figure, (time, speed) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    colors = {"sequential": "#555555", "dynamic": "#007398",
              "guided": "#b05015", "static": "#8064a2"}
    for name in ["sequential", "static", "guided", "dynamic"]:
        width = median.index
        time.plot(width, median[name] * 1e6, "o-", color=colors[name], label=name)
        if name != "sequential":
            speed.plot(width, median.sequential / median[name], "o-", color=colors[name], label=name)

    time.set(ylabel="Медианное время, мкс", yscale="log")
    speed.axhline(1, color="gray", ls=":", label="S = 1")
    speed.axhline(threads, color="gray", ls="--", label=f"Идеальное S = {threads}")
    speed.set(ylabel="Ускорение относительно последовательной версии", ylim=(0, None))
    for ax in (time, speed):
        ax.set_xscale("log")
        ax.set_xticks(median.index, labels=median.index)
        ax.set_xlabel("Ширина ленты, число диагоналей (2k + 1)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)
    figure.suptitle(f"Влияние ширины ленты · {n} × {n} · {threads} потоков · chunk = {chunk}")
    figure.supxlabel("k = kl = ku.", fontsize=10)
    for ext in ("png", "pdf"):
        figure.savefig(output / f"bandwidth_sweep.{ext}", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
