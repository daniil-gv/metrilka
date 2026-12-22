"""Набор таблиц LaTeX непосредственно из результатов регрессий."""
from math import exp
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


def p_cell(value, digits=None, reject_is_bad=False):
    label = probability(value) if digits is None else decimal(value, digits)
    is_good = value >= .05 if reject_is_bad else value < .05
    color = "fitgood" if is_good else "fitwarn"
    return rf"\cellcolor{{{color}}}" + label


def table(name, headings, lines, layout=None):
    layout = layout or "l" + "r" * (len(headings)-1)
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


def slide_regressions(coef):
    """На слайдах сравниваем четыре модели строго на одних и тех же семьях."""
    data = coef[coef["sample"] == "common"]
    values = data.set_index(["year", "term", "model"])
    labels = {"Intercept": "Константа", **LABELS,
              "x": r"Доход $x$ (СЗФО)", "south:x": r"Доход $x \times$ ЮФО",
              "ln_size": r"Размер семьи $\ln n$", "w": r"Активы $w$",
              "south:w": r"Активы $w \times$ ЮФО"}

    def line(year, term, prefix=""):
        label = labels.get(term, term.removeprefix("C(psu)[T.").removesuffix("]"))
        row = [prefix + label]
        for name in MODELS:
            key = (str(year), term, name)
            if key in values.index:
                record = values.loc[key]
                row.append(f"{decimal(record.estimate)} ({decimal(record.se)})")
            else:
                row.append("")
        return row

    headings = ["Переменная", *MODELS]
    brief = []
    for year in YEARS:
        terms = data.loc[(data.year == str(year)) & (data.model == "M4"), "term"].tolist()
        if brief:
            brief.append(None)
        for term in ("x", "south:x", "ln_size", "children"):
            brief.append(line(year, term, f"{year}, "))
        for part, group in enumerate([terms[:12], terms[12:]], start=1):
            table(f"slide_{year}_{part}", headings, [line(year, term) for term in group],
                  layout=r"l*{4}{>{\raggedleft\arraybackslash}p{.145\linewidth}}")
    table("slide_coefficients", headings, brief)


def slide_example(coef):
    """Двое взрослых и двое детей против двух взрослых при равном доходе."""
    data = coef[(coef.year == "2018") & (coef["sample"] == "main") & (coef.model == "M3")]
    b = data.set_index("term").estimate
    ratio = 2 ** b["ln_size"] * exp(b["children"])
    # Отношение геометрических средних, остальные признаки фиксированы.
    commands = {
        "sizeCoef": decimal(b["ln_size"]),
        "childCoef": decimal(b["children"]),
        "familyRatio": decimal(ratio, 2),
        "familyChange": f"{100 * (ratio - 1):+.0f}",
        "personChange": f"{100 * (ratio / 2 - 1):+.0f}",
    }
    content = "".join(f"\\newcommand{{\\{name}}}{{{value.replace(',', '{,}')}}}\n"
                      for name, value in commands.items())
    (OUT / "slide_example.tex").write_text(content, encoding="utf-8")


def budget_tables():
    stats = pd.read_csv(ROOT / "diagnostics/results/budget_families.csv")
    tests = pd.read_csv(ROOT / "diagnostics/results/budget_engel.csv")
    rows, slide_rows = [], []
    for r in tests.itertuples():
        interval = "[" + decimal(r.lo_pp, 2) + r"\,;\," + decimal(r.hi_pp, 2) + "]"
        rows.append([r.year, r.area, r.n, decimal(r.estimate_pp, 2), interval, probability(r.holm4)])
        slide_rows.append([r.year, r.area, decimal(r.estimate_pp, 2), interval, p_cell(r.holm4)])
    table("budget_engel", ["Год", "Округ", "$n$", "Разница, п.п.", r"95\% ДИ", "$p$ Холма"], rows)
    table("slide_budget_engel", ["Год", "Округ", "Разница, п.п.", r"95\% ДИ", "$p$ Холма"],
          slide_rows)
    rows = []
    for name, group in stats.groupby("group", sort=False):
        waves = group.set_index("id_w").loc[list(YEARS)]
        rows.append([name, *waves.n, *waves.budget_pc_real.round().astype(int),
                     *[decimal(v, 1) for v in waves.food_share_pct]])
    table("budget_families", ["Тип семьи", "$n$ 15", "$n$ 18", "Руб. 15", "Руб. 18",
                              r"Доля 15", r"Доля 18"], rows)


def assumption_table(diagnostic):
    """Сравнение на одних строках и проверка M3 после расширения выборки."""
    vifs = pd.read_csv(ROOT / "diagnostics/results/vif.csv").groupby(["year", "model"]).vif.max()
    stats = diagnostic.set_index(["year", "model"])
    rows, slide_rows = [], []
    for year in YEARS:
        if rows:
            rows.append(None)
            slide_rows.append(None)
        for model in [*MODELS, "M3_main"]:
            r = stats.loc[year, model]
            name = "M3 осн." if model == "M3_main" else model
            rows.append([year, name, int(r.n), f"{int(r['rank'])}/{int(r.k)}",
                         decimal(vifs.loc[year, model], 2), decimal(r.bp_p, 4), decimal(r.reset_p),
                         int(r.high_cook)])
            slide_rows.append([*rows[-1][:5], p_cell(r.bp_p, 4, reject_is_bad=True),
                               p_cell(r.reset_p, 3, reject_is_bad=True), int(r.high_cook)])
    headings = ["Год", "Модель", "$n$", "Ранг", "VIF макс.", "БП, $p$", "RESET, $p$", "Кук"]
    table("assumptions", headings, rows)
    table("slide_assumptions", headings, slide_rows)


def tables():
    OUT.mkdir(exist_ok=True, parents=True)
    coef = pd.read_csv(ROOT / "models/results/coefficients.csv")
    comparison = pd.read_csv(ROOT / "models/results/comparison.csv")
    diagnostic = pd.read_csv(ROOT / "diagnostics/results/diagnostics.csv")
    keys = ["year", "model", "n"]
    summary = comparison.merge(diagnostic[keys + ["rmse", "mae"]], on=keys, validate="1:1")
    tests = pd.read_csv(ROOT / "models/results/hypotheses.csv")
    stats = pd.read_csv(ROOT / "diagnostics/results/families.csv")
    slide_regressions(coef)
    slide_example(coef)
    budget_tables()
    assumption_table(diagnostic)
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
    best_r2 = summary.groupby("year").adj_r2.max()
    best_rmse = summary.groupby("year").rmse.min()
    for name in MODELS:
        vals = summary[summary.model == name].sort_values("year")
        r2_cells = [(r"\cellcolor{fitgood}" if r.adj_r2 == best_r2[r.year] else "") + decimal(r.adj_r2)
                    for r in vals.itertuples()]
        rmse_cells = [(r"\cellcolor{fitgood}" if r.rmse == best_rmse[r.year] else "") + decimal(r.rmse)
                      for r in vals.itertuples()]
        p_cells = [p_cell(p) for p in vals.block_p]
        slide_rows.append([name, *r2_cells, *rmse_cells, *p_cells])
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
