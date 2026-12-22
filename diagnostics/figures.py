"""Векторные рисунки для отчёта и Beamer. Все координаты берутся из расчётов."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from diagnostics.checks import cv_predictions
from models.estimate import M3, YEARS

HERE = Path(__file__).resolve().parent
BLUE = "#193C75"
TEAL = "#00766F"
INK = "#162944"
GREY = "#D9E1E9"
COLORS = (BLUE, TEAL)
mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GREY, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlesize": 14, "axes.titlepad": 13, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
    "axes.formatter.useoffset": False,
})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=.07,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def number(n, digits=1):
    return f"{n:.{digits}f}".replace(".", ",").replace("-", "−")


def engel_plot(df):
    main = df[df.m3].copy()
    main["real"] = main.income * main.factor
    main["cost"] = main.food * main.factor / 1000
    main["quintile"] = main.groupby("id_w").real.transform(
        lambda values: pd.qcut(values, 5, labels=False) + 1
    )
    table = main.groupby(["id_w", "quintile"]).agg(
        n=("id_h", "size"), income=("real", "median"), food=("cost", "median"), share=("share", "median")
    ).reset_index()
    table.to_csv(HERE / "results/quintiles.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.65), layout="constrained")
    for ax, val, title in zip(axes, ["food", "share"],
                              ["Покупки продуктов, тыс. руб.", "Доля дохода на продукты, %"]):
        for year, color, marker in zip(YEARS, COLORS, ["o", "s"]):
            line = table[table.id_w == year]
            ax.plot(line.quintile, line[val], marker=marker, ms=7, lw=2.3, color=color, label=year)
        ax.set_title(title, loc="left")
        ax.set_xticks(range(1, 6), ["I", "II", "III", "IV", "V"])
        ax.set_xlabel("Квинтиль дохода семьи", labelpad=8)
        ax.grid(axis="y", color=GREY)
        ax.set_xlim(.8, 5.2)
        ax.margins(y=.16)
        ax.legend(frameon=False, ncol=2, loc="upper left" if val == "food" else "upper right")
    save(fig, "engel")


def families_plot():
    family = pd.read_csv(HERE / "results/families.csv")
    order = ["С детьми", "Смешанные без детей", "Без детей и пенсионеров", "Только пенсионеры"]
    y = np.arange(len(order))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.65), layout="constrained")
    for ax, val, title in zip(axes, ["food_real", "food_pc_real"], ["На семью", "На человека"]):
        for year, color, offset in zip(YEARS, COLORS, [.18, -.18]):
            values = family[family.id_w == year].set_index("group").loc[order, val] / 1000
            bars = ax.barh(y + offset, values, height=.30, color=color, label=year)
            ax.bar_label(bars, labels=[number(x) for x in values], padding=5, fontsize=11)
        ax.set_title(title + ", тыс. руб.", loc="left")
        ax.set_yticks(y, order if ax == axes[0] else [""] * 4)
        ax.set_xlim(0, 20 if ax == axes[0] else 9)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.05, .02))
    save(fig, "families")


def intervals(tests, hypothesis, name, limits, ticks):
    fig, ax = plt.subplots(figsize=(10.7, 3.35), layout="constrained")
    ax.grid(axis="x", color=GREY)
    ax.axvline(0, color=INK, lw=1.2)
    positions = [3.4, 2.4, 1, 0]
    entries = tests[tests.hypothesis == hypothesis]
    for y, row in zip(positions, entries.itertuples()):
        color = BLUE if row.area == "СЗФО" else TEAL
        ax.errorbar(row.estimate, y, xerr=[[row.estimate-row.lo], [row.hi-row.estimate]],
                    fmt="o", color=color, ms=9, lw=2.6, capsize=6, capthick=1.8)
        caption = f"{number(row.estimate, 3)}   [{number(row.lo, 3)};  {number(row.hi, 3)}]"
        ax.text(1.035, y, caption, transform=ax.get_yaxis_transform(), va="center", color=color)
    ax.text(1.035, 4.12, "Оценка и 95%-й интервал", fontsize=12, weight="bold",
            transform=ax.get_yaxis_transform())
    ax.set_yticks(positions, [f"{r.area}   {r.year}" for r in entries.itertuples()])
    ax.tick_params(axis="y", pad=10)
    ax.set_xticks(ticks, [number(x) for x in ticks])
    ax.set_ylim(-.6, 4.42)
    ax.set_xlim(*limits)
    ax.set_xlabel("Эластичность по доходу" if hypothesis == "H1" else "Эластичность по цене жилья")
    save(fig, name)


def residuals(fitted):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.1), layout="constrained")
    for j, year in enumerate(YEARS):
        m = fitted[year, "M3_main"]
        ax = axes[0, j]
        ax.scatter(m.fittedvalues, m.resid, color=COLORS[j], s=6, alpha=.42, linewidths=0)
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(str(year))
        ax.set_xlabel("Прогноз логарифма расходов")
        if not j:
            ax.set_ylabel("Остаток")
        ax = axes[1, j]
        (expected, observed), (slope, intercept, _) = stats.probplot(m.resid)
        ax.scatter(expected, observed, s=6, color=COLORS[j], linewidths=0)
        ax.plot(expected, intercept + slope*expected, lw=1, color=INK)
        ax.set_xlabel("Квантили нормального закона")
        if not j:
            ax.set_ylabel("Квантили остатков")
    save(fig, "residuals")


def vif_plot():
    """Шесть наибольших VIF по максимуму за две волны основной M3."""
    data = pd.read_csv(HERE / "results/vif.csv")
    values = data[data.model == "M3_main"].pivot(index="term", columns="year", values="vif")
    values = values.loc[values.max(axis=1).nlargest(6).index]
    labels = {"ln_size": "Размер семьи", "retired": "Только пенсионеры", "x": "Доход",
              "age10": "Средний возраст", "south:x": "Доход × ЮФО",
              "C(psu)[T.Республика Коми]": "Республика Коми",
              "C(psu)[T.г. Санкт-Петербург]": "Санкт-Петербург"}
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    y = np.arange(len(values))[::-1]
    for year, color, offset in zip(YEARS, COLORS, [.19, -.19]):
        v = values[year].to_numpy()
        bars = ax.barh(y + offset, v, height=.32, color=color, label=year)
        ax.bar_label(bars, labels=[number(x, 2) for x in v], fontsize=11, padding=4)
    ax.set_yticks(y, [labels.get(k, k.removeprefix("C(psu)[T.").removesuffix("]"))
                      for k in values.index])
    ax.set_xlim(0, values.max().max() * 1.17)
    ax.tick_params(axis="y", pad=10)
    ax.grid(axis="x", color=GREY)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-.01, 1), frameon=False, borderaxespad=0)
    save(fig, "vif")


def forecast_plot(df):
    """В каждой точке использован прогноз по четырём другим частям выборки."""
    sample = df[df.m3 & df.id_w.eq(2018)]
    pred = cv_predictions(sample, M3)
    actual = sample.loc[pred.index, "y"]
    errors = actual - pred
    metrics = pd.read_csv(HERE / "results/diagnostics.csv")
    row = metrics[(metrics.year == 2018) & (metrics.model == "M3_main")].squeeze()
    np.testing.assert_allclose([np.sqrt((errors**2).mean()), errors.abs().mean()], [row.rmse, row.mae])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, series, color, title in [
        (left, actual, BLUE, "Фактические расходы"),
        (right, errors, TEAL, "Ошибка прогноза"),
    ]:
        ax.scatter(pred, series, s=12, color=color, alpha=.44, linewidths=0)
        ax.set_title(title, loc="left")
        ax.grid(color=GREY, linewidth=.6)
        ax.set_xlabel("Прогноз логарифма расходов", labelpad=6)
        ax.set_xticks([8, 9, 10, 11])
        ax.set_xlim(pred.min() - .15, pred.max() + .15)
    left.set_ylabel("Логарифм расходов")
    right.set_ylabel("Факт минус прогноз")
    right.yaxis.set_major_formatter(lambda v, _: number(v))
    left.plot(left.get_xlim(), left.get_xlim(), color=INK, linewidth=1.2)
    right.axhline(0, color=INK, lw=1.2)
    save(fig, "forecast")


def figures(df, fitted):
    (HERE / "figures").mkdir(exist_ok=True)
    tests = pd.read_csv(HERE.parent / "models/results/hypotheses.csv")
    engel_plot(df)
    families_plot()
    intervals(tests, "H1", "elasticities", (0, .66), np.arange(0, .65, .1))
    intervals(tests, "housing", "housing", (-.25, .20), [-.2, -.1, 0, .1, .2])
    residuals(fitted)
    vif_plot()
    forecast_plot(df)
