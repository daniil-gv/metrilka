"""Набор таблиц LaTeX непосредственно из результатов регрессий."""
from pathlib import Path

import pandas as pd

from models.estimate import MODELS, YEARS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/tables"
LABELS = {
    "x": "Доход", "south:x": r"Доход $\times$ ЮФО", "dsr": "Доля платежей",
    "delay": "Просрочка по кредиту", "bills_due": "Долг за жильё",
    "ln_size": "Размер семьи", "children": "Есть дети", "mixed": "Смешанная семья",
    "retired": "Только пенсионеры", "age10": "Возраст, 10 лет",
    "higher": "Высшее образование", "urban": "Город", "w": "Активы",
    "south:w": r"Активы $\times$ ЮФО", "z": "Цена жилья",
    "south:z": r"Цена жилья $\times$ ЮФО", "owner": "Собственность",
    "house": "Дом или его часть", "mortgage": "Ипотека или залог", "bill": "Платёж за жильё",
}


def decimal(value, digits=3):
    if round(value, digits) == 0:
        value = 0
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "$-$")


def probability(value):
    return "$<0{,}001$" if value < .001 else decimal(value)


def table(name, headings, lines):
    layout = "l" + "r" * (len(headings)-1)
    content = [r"\begin{tabular}{" + layout + "}", r"\toprule",
               " & ".join(headings) + r" \\", r"\midrule"]
    for row in lines:
        content.append(" & ".join(map(str, row)) + r" \\" if row else r"\midrule")
    content.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / f"{name}.tex").write_text("\n".join(content) + "\n", encoding="utf-8")


def estimates(coef, diagnostic, year):
    per_year = coef[coef.year == str(year)].copy()
    per_year["key"] = per_year.model.where(per_year["sample"] == "common",
                                            per_year.model + "_" + per_year["sample"])
    values = per_year.set_index(["term", "key"])
    columns = [*MODELS, "M3_main", "housing_owners"]
    stats = diagnostic[diagnostic.year == year].set_index("model").loc[columns]
    rows = []
    for term, label in LABELS.items():
        coefs, errors = [label], [""]
        for name in columns:
            if (term, name) in values.index:
                row = values.loc[term, name]
                coefs.append(decimal(row.estimate))
                errors.append(f"({decimal(row.se)})")
            else:
                coefs.append("")
                errors.append("")
        rows.append(coefs)
        rows.append(errors)
    rows += [None, ["$n$", *stats.n], [r"$\bar R^2$", *map(decimal, stats.adj_r2)]]
    table(f"regression{year}", ["Переменная", *MODELS, "M3 осн.", "Жильё"], rows)


def tables():
    OUT.mkdir(exist_ok=True, parents=True)
    coef = pd.read_csv(ROOT / "models/results/coefficients.csv")
    comparison = pd.read_csv(ROOT / "models/results/comparison.csv")
    diagnostic = pd.read_csv(ROOT / "diagnostics/results/diagnostics.csv")
    keys = ["year", "model", "n"]
    summary = comparison.merge(diagnostic[keys + ["rmse", "mae"]], on=keys, validate="1:1")
    tests = pd.read_csv(ROOT / "models/results/hypotheses.csv")
    stats = pd.read_csv(ROOT / "diagnostics/results/families.csv")
    for year in YEARS:
        estimates(coef, diagnostic, year)
    fit_rows, family_rows, slide_rows = [], [], []
    for year in YEARS:
        if fit_rows:
            fit_rows.append(None)
            family_rows.append(None)
        for r in summary[summary.year == year].itertuples():
            fit_rows.append([year, r.model, r.n, decimal(r.adj_r2), decimal(r.rmse),
                             decimal(r.mae), decimal(r.block_F, 2), probability(r.block_p)])
        for r in stats[stats.id_w == year].itertuples():
            family_rows.append([year, r.group, r.n, round(r.income_real), round(r.food_real),
                                round(r.food_pc_real), decimal(r.share, 1)])
    for name in MODELS:
        vals = summary[summary.model == name]
        slide_rows.append([name, *[decimal(v) for v in vals.adj_r2],
                           *[decimal(v) for v in vals.rmse], *[probability(v) for v in vals.block_p]])
    table("comparison", ["Год", "Модель", "$n$", r"$\bar R^2$", "RMSE", "MAE", "$F$", "$p$"], fit_rows)
    table("slide_fit", ["", r"$\bar R^2_{15}$", r"$\bar R^2_{18}$", "RMSE 15", "RMSE 18",
                        "$p$ 15", "$p$ 18"], slide_rows)
    table("families", ["Год", "Тип семьи", "$n$", "Доход", "Еда", "На чел.", r"Доля, \%"], family_rows)
    rows = []
    for number in range(1, 11):
        test = tests[tests.hypothesis == f"H{number}"]
        for r in test.itertuples():
            rows.append([r.hypothesis, r.year.replace("-", "–"), r.area, r.n, decimal(r.estimate),
                         decimal(r.se), decimal(r.lo), decimal(r.hi), probability(r.p)])
    table("tests", ["Тест", "Год", "Округ", "$n$", "Оценка", "SE", "Нижняя", "Верхняя", "$p$"], rows)
