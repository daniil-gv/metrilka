"""Проверки готовых данных и результатов. Запуск из корня: python -m unittest -v."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["id_w", "id_h"]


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
            x = np.log(d.income * d.factor)
            y = np.log(d.food * d.factor).to_numpy()
            X = np.column_stack([
                x * (1 - d.south), x * d.south, pd.get_dummies(d.psu, dtype=float),
                d.payments / d.income, d.delay, d.bills_due, np.log(d.d1), d.children,
                d.mixed, d.retired, d.age, d.higher, d.urban,
            ])
            pinv = np.linalg.pinv(X)
            beta = pinv @ y
            leverage = (X * pinv.T).sum(axis=1)
            adjusted = (y - X @ beta) / (1 - leverage)
            se = np.sqrt(((pinv * adjusted) ** 2).sum(axis=1))
            rows = self.tests[(self.tests.year == str(year)) & (self.tests.hypothesis == "H1")]
            rows = rows.set_index("area").loc[["СЗФО", "ЮФО"]]
            np.testing.assert_allclose(rows.estimate, beta[:2], atol=1e-10, rtol=0)
            np.testing.assert_allclose(rows.se, se[:2], atol=1e-10, rtol=0)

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
