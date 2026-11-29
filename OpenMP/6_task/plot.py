"""Построить график ускорения и таблицу медиан для OpenMP №6."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    output = Path(__file__).resolve().parent / "results"
    data = pd.read_csv(output / "benchmark.csv")
    keys = ["workload", "n", "schedule", "threads", "chunk"]
    summary = data.groupby(keys, as_index=False)["seconds"].median()
    baseline = summary[summary.schedule == "seq"][["workload", "n", "seconds"]]
    summary = summary.merge(baseline.rename(columns={"seconds": "sequential_seconds"}),
                            on=["workload", "n"], validate="many_to_one")
    summary["speedup"] = summary.sequential_seconds / summary.seconds
    profile_columns = ["light_steps", "heavy_steps", "heavy_percent"]
    if set(profile_columns) <= set(data.columns):
        metadata = data[["workload", *profile_columns]].drop_duplicates()
        summary = summary.merge(metadata, on="workload", validate="many_to_one")
    summary.to_csv(output / "summary.csv", index=False)

    profile_order = ("uniform", "mild", "moderate", "uneven")
    if set(profile_columns) <= set(summary.columns):
        profiles = (
            summary.loc[summary.workload.isin(profile_order), ["workload", "light_steps", "heavy_steps"]]
            .drop_duplicates()
            .sort_values("light_steps", ascending=False)
        )
        profiles = list(profiles.itertuples(index=False, name=None))
    else:
        profiles = [("uniform", 76, 76), ("mild", 66, 106),
                    ("moderate", 46, 166), ("uneven", 16, 256)]
        profiles = [profile for profile in profiles if profile[0] in set(summary.workload)]
    core_profiles = summary[summary.workload.isin([name for name, _, _ in profiles])]
    sizes = sorted(core_profiles.n.unique())
    fig, axes = plt.subplots(len(profiles), len(sizes), figsize=(12, 2.8 * len(profiles)),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    curves = [
        ("static_block", None, "static · один блок на поток"),
        ("static", 1, "static · блок 1"),
        ("static", 64, "static · блок 64"),
        ("dynamic", 64, "dynamic · блок 64"),
        ("guided", 64, "guided · минимум 64"),
    ]
    for row, (workload, light, heavy) in enumerate(profiles):
        for col, n in enumerate(sizes):
            axis = axes[row, col]
            data = summary[(summary.workload == workload) & (summary.n == n)]
            for schedule, chunk, legend in curves:
                points = data[data.schedule == schedule]
                if chunk is not None:
                    points = points[points.chunk == chunk]
                axis.plot(points.threads, points.speedup, "o-", label=legend, markersize=4)
            threads = sorted(data.threads.unique())
            axis.plot(threads, threads, "--", color="gray", label="Идеал · ускорение равно числу потоков")
            axis.axhline(1, color="gray", linestyle=":", label="Равно последовательному времени")
            if max(threads) > 8:
                axis.axvspan(8, max(threads), color="#dce2e7", alpha=0.35, zorder=0)
            axis.set_xticks(threads)
            axis.set_title(
                f"{n:,} элементов\nЛёгкая: {light} шагов · тяжёлая: {heavy} шагов"
                .replace(",", " ")
            )
            axis.grid(axis="y", alpha=0.25)
            if row == len(profiles) - 1:
                axis.set_xlabel("Число потоков")
    fig.supylabel("Ускорение относительно последовательного запуска, раз")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("Масштабирование по потокам · 25 % тяжёлых итераций в конце\n"
                 "Блок — в итерациях внешнего цикла · серый фон — больше 8 потоков")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"speedup.{extension}", dpi=200)
    plt.close(fig)


    fig, axes = plt.subplots(1, len(sizes), figsize=(12, 4.4), sharey=True,
                             squeeze=False, layout="constrained")
    ratios = [heavy / light for _, light, heavy in profiles]
    profile_names = [name for name, _, _ in profiles]
    for axis, n in zip(axes[0], sizes):
        selected = summary[(summary.n == n) & (summary.threads == 8)]
        for schedule, chunk, legend in curves:
            points = selected[selected.schedule == schedule]
            if chunk is not None:
                points = points[points.chunk == chunk]
            if not points.empty:
                values = points.set_index("workload").speedup.reindex(profile_names)
                axis.plot(ratios, values, "o-", label=legend)
        axis.axhline(1, color="gray", linestyle=":", label="Равно последовательному времени")
        axis.axhline(8, color="gray", linestyle="--", label="Идеал для 8 потоков")
        axis.set_xscale("log")
        axis.set_xticks(ratios, labels=[f"{ratio:.3g}:1" for ratio in ratios])
        axis.set_xlabel("Отношение шагов: тяжёлая к лёгкой")
        axis.set_title(f"{n:,} элементов".replace(",", " "))
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Ускорение относительно последовательного запуска, раз")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=9)
    fig.suptitle("Разница в трудоёмкости итераций · 8 потоков\n"
                 "25 % тяжёлых итераций в конце · общий объём работы фиксирован")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"imbalance.{extension}", dpi=200)
    plt.close(fig)


    sweeps = (
        ("load_", "light_steps", "Шагов на лёгкую итерацию",
         "Объём работы · отношение числа шагов 4 к 1 · доля 25 %", "load"),
        ("share_", "heavy_percent", "Доля тяжёлых итераций, %",
         "Доля тяжёлых итераций · отношение 2:1 · в среднем 165 шагов", "heavy_share"),
    )
    for prefix, parameter, xlabel, title, filename in sweeps:
        sweep = summary[summary.workload.str.startswith(prefix)]
        if sweep.empty:
            continue
        serial = sweep[sweep.schedule == "seq"].sort_values(parameter)
        parallel = sweep[sweep.threads == 8]
        fig, (time, speed) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
        time.plot(serial[parameter], serial.seconds * 1e3, "o--", color="gray", label="Последовательно")
        for schedule, chunk, label in curves:
            points = parallel[parallel.schedule == schedule]
            if chunk is not None:
                points = points[points.chunk == chunk]
            points = points.sort_values(parameter)
            time.plot(points[parameter], points.seconds * 1e3, "o-", label=label)
            speed.plot(points[parameter], points.speedup, "o-", label=label)
        time.set(ylabel="Медианное время, мс", yscale="log")
        speed.set(ylabel="Ускорение относительно последовательного запуска, раз", ylim=(0, None))
        speed.axhline(1, color="gray", linestyle=":", label="Равно последовательному")
        speed.axhline(8, color="gray", linestyle="--", label="Идеал для 8 потоков")
        for axis in (time, speed):
            if prefix == "load_":
                axis.set_xscale("log")
            axis.set_xticks(serial[parameter], labels=serial[parameter])
            axis.set_xlabel(xlabel)
            axis.grid(axis="y", alpha=0.25)
            axis.legend(fontsize=8)
        n, = sweep.n.unique()
        fig.suptitle(f"{title}\n{n:,} элементов · 8 потоков".replace(",", " "))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{extension}", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
