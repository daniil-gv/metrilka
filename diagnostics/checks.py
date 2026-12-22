"""Сопоставимость моделей, прогноз и чувствительность к определению выборки."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from models.estimate import HOUSING, MODELS, M3, M4, OWNER, YEARS, contrast, fit, variables


def cv_predictions(sample, rhs):
    """Пять одинаковых разбиений для вложенных моделей. Родственные анкеты в одной части."""
    groups = sample.panel.unique()
    rng = np.random.default_rng(2026)
    predictions = []
    for fold in np.array_split(rng.permutation(groups), 5):
        test = sample.panel.isin(fold)
        model = smf.ols("y ~ " + rhs, data=sample[~test], missing="raise").fit()
        predictions.append(model.predict(sample[test]))
    return pd.concat(predictions, verify_integrity=True)


def cv_errors(sample, rhs):
    predictions = cv_predictions(sample, rhs)
    errors = (sample.loc[predictions.index, "y"] - predictions).to_numpy()
    return np.sqrt(np.mean(np.square(errors))), np.mean(np.abs(errors))


def diagnose(df, fitted, destination):
    metrics, factors = [], []
    for year in YEARS:
        wave = df[df.id_w == year]
        for name, rhs in {**MODELS, "M3_main": M3, "housing_owners": OWNER}.items():
            model = fitted[year, name]
            flag = {"M3_main": "m3", "housing_owners": "owners"}.get(name, "common")
            sample = wave[wave[flag]]
            assert np.array_equal(model.model.data.row_labels, sample.index)
            matrix = model.model.exog
            bp, bp_p, _, _ = het_breuschpagan(model.resid, matrix, robust=True)
            reset = linear_reset(model, power=3, use_f=True, cov_type="HC3")
            rmse, mae = cv_errors(sample, rhs)
            for i, term in enumerate(model.model.exog_names):
                if term != "Intercept":
                    factors.append(dict(year=year, model=name, term=term,
                                        vif=variance_inflation_factor(matrix, i)))
            influence = model.get_influence()
            metrics.append(dict(year=year, model=name, n=len(sample), rank=np.linalg.matrix_rank(matrix),
                                k=matrix.shape[1], adj_r2=model.rsquared_adj, bp=bp, bp_p=bp_p,
                                reset=reset.fvalue, reset_p=reset.pvalue, rmse=rmse, mae=mae,
                                high_cook=(influence.cooks_distance[0] > 4 / len(sample)).sum()))
    pd.DataFrame(metrics).to_csv(destination / "diagnostics.csv", index=False)
    pd.DataFrame(factors).to_csv(destination / "vif.csv", index=False)


def sensitivity(raw, df, fitted, destination):
    rows = []
    curvature = []
    extended = variables(raw, expanded=True)
    broad = variables(raw, outside=True)
    nominal = variables(raw, nominal=True)
    monthly = variables(raw, monthly=True)
    for year in YEARS:
        wave = df[df.id_w == year]
        main = wave[wave.m3]
        owners = wave[wave.owners]
        full = wave[wave.common]
        trim = main.x.between(*main.x.quantile([.01, .99]))
        cook = fitted[year, "M3_main"].get_influence().cooks_distance[0]
        ext = extended.loc[wave.index]
        more = broad.loc[main.index].dropna(subset=["y"])
        wider_owners = wave[wave.m3 & wave.housing & wave.owner.eq(1) & wave.home_ext.gt(0)].copy()
        wider_owners["z"] = np.log(wider_owners.home_ext * wider_owners.factor)
        nonnegative = wave[wave.m3 & wave.housing & wave.wealth.ge(0)].copy()
        nonnegative["w"] = np.arcsinh(nonnegative.wealth * nonnegative.factor / 100000)

        specifications = {
            "M3": fitted[year, "M3_main"],
            "M3_common": fitted[year, "M3"],
            "weights": fit(main, M3, weights=True),
            "incl_intervals": fit(ext[ext.extended & ext.finance & ext.higher.notna()], M3),
            "nominal": fit(nominal.loc[main.index], M3),
            "monthly": fit(monthly.loc[main.index], M3),
            "incl_dining": fit(more, M3),
            "trim_income": fit(main[trim], M3),
            "no_influential": fit(main[cook <= 4 / len(main)], M3),
            "dsr_capped": fit(main.assign(dsr=main.dsr.clip(upper=main.dsr.quantile(.99))), M3),
            "dsr_le_2": fit(main[main.dsr <= 2], M3),
            "alt_children": fit(main.assign(children=main.children_alt), M3),
            "cluster_site": fit(main, M3, cluster="h_h1"),
            "site_fe": fit(main, M3.replace("C(psu)", "C(h_h1)")),
            "quadratic": fit(main, M3 + " + I(x**2) + south:I(x**2)"),
        }
        for label, model in specifications.items():
            effects = {"NW": "x", "South": "x + south:x", "gap": "south:x",
                       "debt10": "0.1 * dsr", "children": "children"}
            if label == "quadratic":
                # Сравниваем эластичности при том же доходе 50 тыс. рублей.
                scale = 2 * np.log(50000)
                nw = f"x + {scale} * I(x ** 2)"
                gap = f"south:x + {scale} * south:I(x ** 2)"
                effects.update(NW=nw, South=f"{nw} + {gap}", gap=gap)
            for effect, term in effects.items():
                rows.append(dict(year=year, check=label, effect=effect, **contrast(model, term)))
        curve = specifications["quadratic"]
        joint = curve.f_test("I(x ** 2) = 0, south:I(x ** 2) = 0")
        for area, terms in [("СЗФО", ["x", "I(x ** 2)"]),
                            ("ЮФО", ["x", "south:x", "I(x ** 2)", "south:I(x ** 2)"])]:
            for level in (25000, 50000, 75000):
                slope = pd.Series(0.0, index=curve.params.index)
                for term in terms:
                    slope[term] = 2 * np.log(level) if "I(" in term else 1
                curvature.append(dict(year=year, district=area, income=level,
                                      square_p=float(joint.pvalue), **contrast(curve, slope.to_numpy())))
        for label, subsample, rhs in [
            ("share_le_100", main[main.share.le(100)], M3),
            ("share_no_age", main, M3.replace(" + age10", "")),
            ("share_le_100_no_age", main[main.share.le(100)], M3.replace(" + age10", "")),
        ]:
            rows.append(dict(year=year, check=label, effect="retired",
                             **contrast(fit(subsample, rhs, "share"), "retired")))
        # Проверяем чувствительность жилищного результата к отбору и платежам.
        housing_checks = {
            "direct": fitted[year, "housing_owners"],
            "full_ownership": fit(owners[owners.shared == 0], OWNER),
            "interval_home": fit(wider_owners, OWNER),
            "no_bill": fit(owners, OWNER.removesuffix(" + bill")),
            "weights_home": fit(owners, OWNER, weights=True),
            "site_home": fit(owners, OWNER, cluster="h_h1"),
            "site_fe_home": fit(owners, OWNER.replace("C(psu)", "C(h_h1)")),
        }
        for label, model in housing_checks.items():
            for effect, term in [("home_gap", "south:z"), ("home_NW", "z"), ("home_South", "z + south:z")]:
                rows.append(dict(year=year, check=label, effect=effect, **contrast(model, term)))
        savings = owners.dropna(subset=["savings"]).copy()
        savings["savings100"] = savings.savings * savings.factor / 100000
        alternative = fit(savings, M3 + " + savings100 + home100 + " + HOUSING)
        rows.append(dict(year=year, check="all_savings", effect="savings_minus_home",
                         **contrast(alternative, "savings100 - home100")))
        for label, model in [("M4", fitted[year, "M4"]), ("asinh", fit(nonnegative, M4)),
                             ("M4_excl_shared", fit(full[full.shared == 0], M4))]:
            for effect, term in [("W_NW", "w"), ("W_South", "w + south:w")]:
                rows.append(dict(year=year, check=label, effect=effect, **contrast(model, term)))

    # Только взаимно однозначные связи в исходных данных, до фильтрации по ответам.
    singles = df[~df.duplicated(["id_w", "panel"], keep=False) & df.owners]
    old = singles[singles.id_w == 2015].set_index("panel")
    new = singles[singles.id_w == 2018].set_index("panel")
    names = ["y", "x", "z", "ln_size", "children", "retired", "dsr", "bill"]
    delta = (new[names] - old[names]).dropna()
    delta["psu"] = old.psu.reindex(delta.index)
    delta["south"] = old.south.reindex(delta.index)
    delta = delta[delta.psu.eq(new.psu.reindex(delta.index))]
    changes = fit(delta, "C(psu) + x + south:x + z + south:z + ln_size + children + retired + dsr + bill")
    for effect, term in [("income_NW", "x"), ("income_South", "x + south:x"),
                         ("home_NW", "z"), ("home_South", "z + south:z")]:
        rows.append(dict(year="2018-2015", check="first_differences", effect=effect,
                         **contrast(changes, term)))
    pd.DataFrame(rows).to_csv(destination / "sensitivity.csv", index=False)
    pd.DataFrame(curvature).to_csv(destination / "curvature.csv", index=False)


def check_food_budget(df, destination):
    """Дополнение к H1. Доля питания в расходах, отдельно от доли продуктов в доходе."""
    family = df.loc[df.budget_sample].copy()
    family["food_share"] = 100 * (family.food + family.eating_out) / family.budget
    family["budget_pc"] = family.budget * family.factor / family.d1
    if not family.food_share.between(0, 100).all():
        raise ValueError("Неверная доля питания в расходах")
    family.groupby(["id_w", "group"]).agg(
        n=("id_h", "size"), budget_pc_real=("budget_pc", "median"),
        food_share_pct=("food_share", "median")
    ).to_csv(destination / "budget_families.csv")
    results = []
    for year in YEARS:
        model = fit(family[family.id_w == year], M3, outcome="food_share")
        for area, term in [("СЗФО", "x"), ("ЮФО", "x + south:x")]:
            effect = contrast(model, term)
            # Доля в процентах, доход в логарифмах. Для разницы в 10% нужен ln(1,1).
            changes = {k + "_pp": effect[k] * np.log1p(.1) for k in ("estimate", "se", "lo", "hi")}
            results.append(dict(year=year, area=area, **effect, **changes))
    tests = pd.DataFrame(results)
    # Дополнительное семейство из четырёх сравнений. Исходные H1–H10 неизменны.
    tests["holm4"] = multipletests(tests.p, method="holm")[1]
    tests.to_csv(destination / "budget_engel.csv", index=False)


def describe(df, destination):
    fields = ["base", "m3", "common", "owners", "extended"]
    table = df.groupby(["id_w", "district"])[fields].sum()
    table.insert(0, "total", df.groupby(["id_w", "district"]).size())
    table.to_csv(destination / "sample.csv")
    main = df[df.m3].copy()
    main["food_pc"] = main.food / main.d1
    main["food_real"] = main.food * main.factor
    main["income_real"] = main.income * main.factor
    main["food_pc_real"] = main.food_real / main.d1
    columns = ["income", "food", "food_pc", "share", "income_real", "food_real", "food_pc_real"]
    by_type = main.groupby(["id_w", "group"])
    stats = by_type[columns].median()
    stats.insert(0, "n", by_type.size())
    stats.to_csv(destination / "families.csv")
    summary = main.groupby("id_w")[columns + ["age", "d1", "dsr"]].describe().T
    summary.rename_axis(["variable", "statistic"]).to_csv(destination / "summary.csv")
    # Отбор в модели собственников и распределение стоимости жилья в шести регионах.
    owners = main[main.owner.eq(1)]
    report = owners.groupby(["id_w", owners.home.gt(0).rename("quoted")])
    report.agg(n=("id_h", "size"), income=("income", "median"), food=("food", "median"),
               income_real=("income_real", "median"), food_real=("food_real", "median"),
               urban=("urban", "mean"), retired=("retired", "mean")).to_csv(destination / "selection.csv")
    regional = df[df.owners].copy()
    regional["value"] = regional.home * regional.factor
    regional["median"] = regional.groupby(["id_w", "psu"]).value.transform("median")
    regional["relative"] = regional.value / regional["median"]
    regional["ln_relative"] = np.log(regional.relative)

    def gini(values):
        x = np.sort(values)
        n = len(x)
        return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())

    regional.groupby(["id_w", "psu"]).agg(
        n=("id_h", "size"), median=("value", "median"), gini=("value", gini),
        food_median=("y", lambda v: np.median(np.exp(v))),
        relative_corr=("ln_relative", lambda s: s.corr(regional.loc[s.index, "y"]))
    ).to_csv(destination / "regional.csv")


def adjusted_tests(source, destination):
    # Семейство всех заранее сформулированных проверок по годам и округам.
    tests = pd.read_csv(source / "hypotheses.csv")
    tests = tests[tests.hypothesis != "housing"].copy()
    # Для H1 берём более консервативное из двух p для границ 0 и 1.
    tests["boundary_p"] = tests[["p", "p_vs_one"]].max(axis=1)
    tests.loc[(tests.hypothesis == "H1") & ~tests.estimate.between(0, 1), "boundary_p"] = 1
    tests["holm"] = multipletests(tests.boundary_p, method="holm")[1]
    tests[["year", "hypothesis", "area", "boundary_p", "holm"]].to_csv(
        destination / "multiplicity.csv", index=False)
