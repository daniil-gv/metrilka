"""Проверки готовых данных и результатов. Запуск из корня: python -m unittest -v."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["id_w", "id_h"]


def design_matrix(d, model="M3"):
    """Матрица без формул statsmodels. У каждого округа свой наклон и у каждого субъекта своя константа."""
    x = np.log(d.income * d.factor)
    columns = [x * (1 - d.south), x * d.south, pd.get_dummies(d.psu, dtype=float)]
    if model in ("M2", "M3", "M4"):
        columns.extend([d.payments / d.income, d.delay, d.bills_due])
    if model in ("M3", "M4"):
        columns.extend([np.log(d.d1), d.children, d.mixed, d.retired, d.age, d.higher, d.urban])
    if model == "M4":
        w = np.log(d.wealth * d.factor)
        columns.extend([w * (1 - d.south), w * d.south, d.owner, d.house, d.mortgage,
                        d.housing_bill * d.factor / 10000])
    return np.column_stack(columns)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(ROOT / "data/analysis.csv")
        cls.tests = pd.read_csv(ROOT / "models/results/hypotheses.csv", dtype={"year": str})

    def test_household_keys_and_panel(self):
        d = self.data
        self.assertFalse(d.duplicated(KEY).any())
        people = pd.read_csv(ROOT / "data/individuals.csv", usecols=KEY)
        pd.testing.assert_series_equal(people.groupby(KEY).size(), d.set_index(KEY).adults,
                                       check_names=False)
        old = d[d.id_w == 2015].set_index("id_h").panel
        linked = d[(d.id_w == 2018) & d.bid_h.notna()]
        self.assertTrue(linked.bid_h.map(old).eq(linked.panel).all())
        self.assertEqual((len(linked), linked.panel.nunique()), (1040, 1009))
        waves = d[d.owners].groupby("panel").id_w.nunique()
        self.assertEqual((len(waves), waves.eq(2).sum()), (815, 384))

    def test_survey_coverage(self):
        from prepare import DISTRICTS

        inventory = pd.read_csv(ROOT / "data/waves.csv")
        self.assertEqual(inventory.id_w.tolist(), [2013, 2015, 2018, 2020, 2022, 2024])
        self.assertEqual((inventory.households.sum(), inventory.individuals.sum()), (36322, 73125))
        self.assertEqual(set(self.data.psu), set(DISTRICTS))
        self.assertTrue(self.data.psu.map(DISTRICTS).eq(self.data.district).all())

    def test_food_budget_and_district_slopes(self):
        d = self.data
        columns = ["food", "eating_out", "large_purchases", "fuel", "services",
                   "housing_bill", "other_goods"]
        total = d[columns].sum(axis=1, skipna=False)
        np.testing.assert_allclose(d.budget, total, equal_nan=True)
        self.assertTrue(d.budget_sample.eq(d.m3 & total.gt(0)).all())
        results = pd.read_csv(ROOT / "diagnostics/results/budget_engel.csv")
        self.assertEqual(len(results), 4)
        self.assertTrue((results.holm4 < .001).all())
        for year, f in d[d.budget_sample].groupby("id_w"):
            self.assertEqual(len(f), {2015: 860, 2018: 868}[year])
            s = 100 * (f.food + f.eating_out) / f.budget
            self.assertTrue(s.between(0, 100).all())
            b = np.linalg.lstsq(design_matrix(f), s, rcond=None)[0][:2]
            row = results[results.year == year].set_index("area").loc[["СЗФО", "ЮФО"]]
            np.testing.assert_allclose(row.estimate_pp, b * np.log(1.1), atol=1e-10, rtol=0)
            self.assertTrue(row.n.eq(len(f)).all())
            self.assertTrue((row.lo_pp < row.estimate_pp).all() and (row.hi_pp < 0).all())

    def test_ownership_and_asset_totals(self):
        survey = pd.read_csv(ROOT / "data/households.csv", usecols=KEY + ["a6"])
        d = self.data.merge(survey, on=KEY, validate="1:1")
        free = d[d.a6.str.contains("РОДСТВЕННИКАМ ИЛИ ЗНАКОМЫМ")]
        self.assertEqual(len(free), 169)
        self.assertTrue((free.owner.eq(0) & free.home_ext.eq(0)).all())
        self.assertEqual(free.common.sum(), 67)
        self.assertTrue(d.loc[d.owners, "owner"].eq(1).all())
        self.assertTrue(d.owner.isna().eq(d.a6.str.contains("ОТКАЗ|ЗАТРУДНЯЮСЬ")).all())
        components = ["savings", "home_ext", "vehicles", "b1", "b2", "b3", "b4"]
        np.testing.assert_allclose(d.wealth, d[components].sum(axis=1, skipna=False), equal_nan=True)

    def test_samples_and_model_selection(self):
        d = self.data
        counts = d.groupby("id_w")[["base", "m3", "common", "owners"]].sum()
        np.testing.assert_array_equal(counts, [[972, 963, 621, 616], [967, 962, 595, 590]])
        self.assertFalse(((d.common | d.owners) & ~d.m3).any())
        scores = pd.read_csv(ROOT / "diagnostics/results/diagnostics.csv")
        for year in counts.index:
            fits = scores[scores.year == year].set_index("model").loc[["M1", "M2", "M3", "M4"]]
            self.assertTrue(fits.n.eq(counts.loc[year, "common"]).all())
            self.assertTrue(fits.k.eq(fits["rank"]).all())
            self.assertEqual(fits.rmse.idxmin(), "M3")
            self.assertEqual(fits.adj_r2.idxmax(), "M3")

    def test_elasticities_and_hc3(self):
        # Независимый расчёт без формул statsmodels. Два отдельных столбца
        # дохода сразу дают наклоны округов, шесть индикаторов заменяют константу.
        for year, d in self.data[self.data.m3].groupby("id_w"):
            y = np.log(d.food * d.factor).to_numpy()
            X = design_matrix(d)
            pinv = np.linalg.pinv(X)
            beta = pinv @ y
            leverage = (X * pinv.T).sum(axis=1)
            adjusted = (y - X @ beta) / (1 - leverage)
            se = np.sqrt(((pinv * adjusted) ** 2).sum(axis=1))
            rows = self.tests[(self.tests.year == str(year)) & (self.tests.hypothesis == "H1")]
            rows = rows.set_index("area").loc[["СЗФО", "ЮФО"]]
            np.testing.assert_allclose(rows.estimate, beta[:2], atol=1e-10, rtol=0)
            np.testing.assert_allclose(rows.se, se[:2], atol=1e-10, rtol=0)

    def test_rank_and_breusch_pagan(self):
        from scipy.stats import chi2

        scores = pd.read_csv(ROOT / "diagnostics/results/diagnostics.csv").set_index(["year", "model"])
        for year, wave in self.data.groupby("id_w"):
            for name in ("M1", "M2", "M3", "M4", "M3_main"):
                with self.subTest(year=year, model=name):
                    d = wave[wave.m3 if name == "M3_main" else wave.common]
                    X = design_matrix(d, name.split("_")[0])
                    y = np.log(d.food * d.factor).to_numpy()
                    n, k = X.shape
                    row = scores.loc[year, name]
                    self.assertEqual((row.n, row.k, row["rank"]), (n, k, k))
                    self.assertEqual(np.linalg.matrix_rank(X), k)
                    # Вариант Кёнкера. LM = n R² вспомогательной регрессии квадратов остатков.
                    e2 = (y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2
                    resid = e2 - X @ np.linalg.lstsq(X, e2, rcond=None)[0]
                    lm = n * (1 - resid @ resid / ((e2 - e2.mean()) ** 2).sum())
                    self.assertAlmostEqual(row.bp, lm, places=8)
                    self.assertAlmostEqual(row.bp_p, chi2.sf(lm, k - 1), places=9)

    def test_presentation_example(self):
        # Сверяем подписи на слайде с двумя прогнозами при общем доходе 50 тыс.
        from models.estimate import M3, fit, variables

        sample = variables(self.data[self.data.m3 & self.data.id_w.eq(2018)])
        model = fit(sample, M3)
        pair = sample.iloc[[0, 0]].copy().reset_index(drop=True)
        pair[["x", "mixed", "retired"]] = 0
        pair["children"] = [0, 1]
        pair["ln_size"] = np.log([2, 4])
        small, large = np.exp(model.predict(pair))
        ratio = large / small
        source = (ROOT / "research/tables/slide_example.tex").read_text(encoding="utf-8")
        for name, value in [("familyChange", ratio - 1), ("personChange", ratio / 2 - 1)]:
            self.assertIn(f"\\newcommand{{\\{name}}}{{{100 * value:+.0f}}}", source)
        self.assertAlmostEqual(ratio, 1.3408, places=4)

    def test_hypotheses_and_holm(self):
        table = pd.read_csv(ROOT / "diagnostics/results/multiplicity.csv")
        self.assertEqual(len(table), 26)
        self.assertEqual(set(table.hypothesis), {f"H{i}" for i in range(1, 11)})
        ordered = table.sort_values("boundary_p")
        raw = ordered.boundary_p.to_numpy() * np.arange(len(ordered), 0, -1)
        np.testing.assert_allclose(ordered.holm, np.minimum(1, np.maximum.accumulate(raw)))
        self.assertEqual(table[table.holm < .05].hypothesis.value_counts().to_dict(), {"H1": 4, "H4": 4})


if __name__ == "__main__":
    unittest.main()
