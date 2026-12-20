"""МНК, проверяемые линейные комбинации и межволновые сравнения."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = "C(psu) + x + south:x"
FINANCE = "dsr + delay + bills_due"
FAMILY = "ln_size + children + mixed + retired + age10 + higher + urban"
HOUSING = "house + mortgage + bill"
M2 = BASE + " + " + FINANCE
M3 = M2 + " + " + FAMILY
M4 = M3 + " + w + south:w + owner + " + HOUSING
OWNER = M3 + " + z + south:z + " + HOUSING
MODELS = {"M1": BASE, "M2": M2, "M3": M3, "M4": M4}
YEARS = (2015, 2018)


def log_positive(series):
    return np.log(series.where(series > 0))


def variables(data, *, expanded=False, nominal=False, monthly=False, outside=False):
    """Фиксированные единицы и центрирование делают взаимодействия удобнее для чтения."""
    df = data.copy()
    scale = df.factor
    if monthly:
        scale = scale * df.basket / df.basket_month
    if nominal:
        scale = 1
    income = df.income_ext if expanded else df.income
    spending = df.food_ext if expanded else df.food
    if outside:
        spending = spending + df.eating_out
    df["y"] = log_positive(spending * scale)
    df["x"] = log_positive(income * scale / 50000)
    df["ln_size"] = np.log(df.d1)
    df["age10"] = (df.age - 45) / 10
    df["dsr"] = df.payments / income.where(income > 0)
    df["share"] = 100 * spending / income.where(income > 0)
    df["bill"] = df.housing_bill * scale / 10000
    df["w"] = log_positive(df.wealth * scale / 2000000)
    df["z"] = log_positive(df.home * scale / 2000000)
    df["cash100"] = df.cash * scale / 100000
    df["home100"] = df.home * scale / 100000
    df["per_capita"] = df.y - df.ln_size
    df["per_income"] = df.x - df.ln_size
    return df


def fit(frame, rhs, outcome="y", *, weights=False, cluster=None):
    formula = f"{outcome} ~ {rhs}"
    if weights:
        model = smf.wls(formula, frame, weights=frame.hhwgt, missing="raise")
    else:
        model = smf.ols(formula, frame, missing="raise")
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise ValueError(f"Вырожденная матрица регрессоров: {formula}")
    if cluster:
        return model.fit(cov_type="cluster", cov_kwds={"groups": frame[cluster]}, use_t=True)
    return model.fit(cov_type="HC3", use_t=True)


def contrast(model, expression):
    """Двусторонний тест Вальда с полной ковариацией, в том числе для суммы наклонов."""
    test = model.t_test(expression)
    low, high = test.conf_int()[0]
    return dict(n=int(model.nobs), estimate=test.effect.item(), se=test.sd.item(),
                lo=low, hi=high, p=test.pvalue.item())


def coefficients(model, year, sample, name):
    ci = model.conf_int()
    return pd.DataFrame(dict(year=year, sample=sample, model=name, n=int(model.nobs),
                             term=model.params.index, estimate=model.params.values,
                             se=model.bse.values, lo=ci.iloc[:, 0].values,
                             hi=ci.iloc[:, 1].values, p=model.pvalues.values))


def estimate(df, destination):
    comparisons, estimates, tests = [], [], []
    fitted = {}

    def record(year, hypothesis, model, expr, area="Оба", sample="main"):
        row = dict(year=year, hypothesis=hypothesis, sample=sample, area=area,
                   contrast=expr, **contrast(model, expr))
        if hypothesis == "H1":
            row["p_vs_one"] = contrast(model, expr + " = 1")["p"]
        tests.append(row)

    for year in YEARS:
        wave = df[df.id_w == year]
        common = wave[wave.common]
        for name, rhs in MODELS.items():
            model = fit(common, rhs)
            fitted[year, name] = model
            estimates.append(coefficients(model, year, "common", name))
            added = {"M1": ["x", "south:x"], "M2": FINANCE.split(" + "),
                     "M3": FAMILY.split(" + "), "M4": ["w", "south:w", "owner", *HOUSING.split(" + ")]}
            joint = model.f_test(", ".join(term + " = 0" for term in added[name]))
            comparisons.append(dict(year=year, model=name, n=len(common), k=len(model.params),
                                    r2=model.rsquared, adj_r2=model.rsquared_adj,
                                    aic=model.aic, bic=model.bic, block_F=float(joint.fvalue),
                                    block_p=float(joint.pvalue)))
        main = wave[wave.m3]
        owners = wave[wave.owners]
        liquid = owners.dropna(subset=["cash100"])
        # Для вопросов о семье и доходах не требуем оценки жилья.
        m3 = fit(main, M3)
        shares = fit(main, M3, "share")
        per_rhs = "C(psu) + per_income + south:per_income + south:ln_size + " + FINANCE + " + " + FAMILY
        per = fit(main, per_rhs, "per_capita")
        homes = fit(owners, OWNER)
        cash = fit(liquid, M3 + " + cash100 + home100 + " + HOUSING)
        for tag, model, sample in [
            ("M1", fit(wave[wave.base], BASE), "base"),
            ("M3", m3, "main"), ("share", shares, "main"), ("per_capita", per, "main"),
            ("housing", homes, "owners"), ("liquidity", cash, "cash"),
        ]:
            fitted[year, tag + "_" + sample] = model
            estimates.append(coefficients(model, year, sample, tag))
        for area in ("СЗФО", "ЮФО"):
            def slope(term):
                return f"{term} + south:{term}" if area == "ЮФО" else term

            record(year, "H1", m3, slope("x"), area)
            record(year, "H4", per, slope("ln_size"), area)
            record(year, "H7", fitted[year, "M4"], slope("w"), area, "common")
            record(year, "housing", homes, slope("z"), area, "owners")
        record(year, "H2", m3, "children")
        record(year, "H3", shares, "retired")
        record(year, "H5", m3, "south:x")
        record(year, "H6", m3, "0.1 * dsr")
        record(year, "H8", cash, "cash100 - home100", sample="cash")
        record(year, "H9", homes, "south:z", sample="owners")

    # Полностью взаимодействующая с годом модель эквивалентна двум отдельным МНК.
    owners = df[df.owners].copy()
    owners["later"] = (owners.id_w == 2018).astype(int)
    pooled = fit(owners, f"({OWNER}) * later", cluster="panel")
    estimates.append(coefficients(pooled, "2018-2015", "owners", "pooled"))
    for district, expr in [("СЗФО", "z:later"), ("ЮФО", "z:later + south:z:later")]:
        record("2018-2015", "H10", pooled, expr, district, "owners")
        slopes = [r["estimate"] for r in tests if r["hypothesis"] == "housing" and r["area"] == district]
        np.testing.assert_allclose(tests[-1]["estimate"], slopes[1] - slopes[0], atol=1e-9)
    pd.DataFrame(comparisons).to_csv(destination / "comparison.csv", index=False)
    pd.concat(estimates).to_csv(destination / "coefficients.csv", index=False)
    pd.DataFrame(tests).to_csv(destination / "hypotheses.csv", index=False)
    return fitted
