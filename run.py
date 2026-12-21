"""Воспроизведение исследования из двух CSV. Файлы записываются относительно корня проекта."""
from pathlib import Path

from data.build import build
from diagnostics.checks import adjusted_tests, check_food_budget, describe, diagnose, sensitivity
from diagnostics.figures import figures
from models.estimate import estimate, variables
from research.tables import tables

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models/results"
CHECKS = ROOT / "diagnostics/results"


def main():
    for path in (MODELS, CHECKS):
        path.mkdir(parents=True, exist_ok=True)
    data = build()
    data.to_csv(ROOT / "data/analysis.csv", index=False)
    print(data.groupby("id_w")[["base", "m3", "common", "owners"]].sum())
    df = variables(data)
    fitted = estimate(df, MODELS)
    describe(df, CHECKS)
    diagnose(df, fitted, CHECKS)
    sensitivity(data, df, fitted, CHECKS)
    check_food_budget(df, CHECKS)
    adjusted_tests(MODELS, CHECKS)
    figures(df, fitted)
    tables()


if __name__ == "__main__":
    main()
