"""Подготовка единицы анализа «домохозяйство в волне» из двух анкет ЦБ."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent
KEY = ["id_w", "id_h"]
MONTH = {"Март": 3, "Апрель": 4, "Май": 5, "Июнь": 6, "Июль": 7}
# О7, О8 и только потребительские строки О13 за 30 дней. Долги,
# алименты, валюта и ценные бумаги (О13.9–14) в бюджет не входят.
BUDGET_BLOCKS = {"fuel": ("o7", 3), "services": ("o8", 12), "other_goods": ("o13", 8)}


def read_survey(name, columns):
    return pd.read_csv(DATA / name, usecols=columns, low_memory=False)


def slots(prefix, end=""):
    return [f"{prefix}{n}{end}" for n in range(1, 4)]


def conditional_amount(frame, answer, amount):
    """Ноль допустим при явном «Нет». Пропуск суммы при «Да» сохраняется."""
    value = pd.to_numeric(frame[amount], errors="coerce")
    return value.where(frame[answer].eq("Да")).mask(frame[answer].eq("Нет"), 0)


def budget_items():
    return {name: [f"{base}_{i}" for i in range(1, count + 1)]
            for name, (base, count) in BUDGET_BLOCKS.items()}


def add_budget(out, frame):
    """Сумма наблюдаемых трат по общим для обеих анкет месячным статьям."""
    out["large_purchases"] = frame.o6_n_s_r
    for column, items in budget_items().items():
        amounts = [conditional_amount(frame, key + "a", key + "c_s_r") for key in items]
        out[column] = pd.concat(amounts, axis=1).sum(axis=1, skipna=False)
    columns = ["food", "eating_out", "large_purchases", "housing_bill", *BUDGET_BLOCKS]
    if out[columns].lt(0).any().any():
        raise ValueError("Отрицательная сумма по статье расходов")
    out["budget"] = out[columns].sum(axis=1, skipna=False)
    out["budget_sample"] = out.m3 & out.budget.gt(0)


def valued_items(frame, counts, prices):
    # Если предмет есть, но оценка неизвестна, вся сумма остаётся пропуском.
    price = frame[prices]
    return price.sum(axis=1).where(price.count(axis=1).eq(counts))


def read_people():
    delays = [col for code in ("p616_", "p717_", "p913_", "e26_") for col in slots(code)]
    vehicles = [f"e1_{i}a" for i in range(1, 7)]
    prices = slots("e28a", "_s_r")
    fields = [item for k in vehicles for item in (k, k[:-1] + "b")]
    people = read_survey("individuals.csv", KEY + ["idind", "i_h5", "gr_educ", "psu"]
                         + delays + fields + prices)
    if people.duplicated(["id_w", "idind"]).any():
        raise ValueError("Повтор индивидуальной анкеты внутри волны")
    counts = [conditional_amount(people, k, k[:-1] + "b") for k in vehicles]
    vehicle_count = pd.concat(counts, axis=1).sum(axis=1, skipna=False)
    people["vehicle"] = valued_items(people, vehicle_count, prices)
    people["age"] = people.id_w - people.i_h5
    people["university"] = people.gr_educ.map({
        "Высшее и неполное высшее": 1, "Среднее специальное": 0, "Среднее общее и ниже": 0
    })
    people["reported_delay"] = people[delays].eq("Да").any(axis=1)
    grouped = people.groupby(KEY)
    family = grouped.agg(age=("age", "mean"), higher=("university", "max"),
                         personal_delay=("reported_delay", "max"), adults=("idind", "size"),
                         psu_ind=("psu", "first"))
    family["vehicles"] = grouped.vehicle.sum().where(grouped.vehicle.count().eq(family.adults))
    if grouped.psu.nunique().ne(1).any():
        raise ValueError("Разные регионы у членов семьи")
    return family


def prices():
    monthly = pd.read_csv(DATA / "external/basket.csv", dtype={"okato": str})
    long = monthly.melt(id_vars=["psu", "month"], value_vars=["2015", "2018"],
                        var_name="id_w", value_name="basket_month")
    long["id_w"] = long.id_w.astype(int)
    if long.duplicated(["psu", "id_w", "month"]).any() or not long.basket_month.gt(0).all():
        raise ValueError("Проверьте таблицу стоимости набора")
    annual = long.groupby(["psu", "id_w"]).basket_month
    if not annual.size().eq(12).all():
        raise ValueError("Неполный год")
    long["basket"] = annual.transform("mean")
    reference = long.loc[(long.psu == "Россия") & (long.id_w == 2018), "basket"].iloc[0]
    long["factor"] = reference / long.basket
    return long


def build():
    delays = ["a29", "c15"] + [col for code in ("b121_", "b231_", "b324_", "b420_")
                                for col in slots(code)]
    other = {"b1": "b136a", "b2": "b246a", "b3": "b337a", "b4": "b435a"}
    counts = [f"{code}_{place}{suffix}" for code in ("b1", "b2", "b3")
              for place in (11, 12) for suffix in "ab"]
    estimates = [x for code in other.values() for x in slots(code, "_s_r")]
    core = """bid_h psu district h_h1 h_h4b hhwgt d1 тип_дх sett_typ o35
              h31_r h31_n_s_r o3_r o3_n_s_r o4 o5_n_s_r o9 o10 o11 o1310a o1310c_s_r
              a1 a6 a21 a28a_s_r a46 a46a_s_r h33 h34_n_s_r o33 o34 b4_1 b4_2""".split()
    budget = ["o6_n_s_r"] + [item + suffix for group in budget_items().values()
                             for item in group for suffix in ("a", "c_s_r")]
    raw = read_survey("households.csv", KEY + core + delays + counts + estimates + budget)
    f = raw.merge(read_people(), on=KEY, how="outer", validate="1:1")
    if len(f) != 2427 or not f.psu.eq(f.psu_ind).all() or f.adults.sum() != 4702:
        raise ValueError("Нарушена связь двух анкет")
    f["month"] = f.h_h4b.map(MONTH)
    f = f.merge(prices(), on=["psu", "id_w", "month"], how="left", validate="m:1")
    if f.factor.isna().any():
        raise ValueError("Для части наблюдений не определена стоимость набора")

    out = f[KEY + ["bid_h", "district", "psu", "h_h1", "month", "hhwgt", "basket",
                   "basket_month", "factor", "d1", "adults", "age", "higher"]].copy()
    # Разделившиеся семьи образуют один кластер. Новые семьи получают отдельные ключи.
    out["panel"] = ("b" + f.bid_h.astype("Int64").astype("string")).fillna("c" + f.id_h.astype(str))
    out["south"] = f.district.eq("ЮФО").astype(int)
    out["urban"] = f.sett_typ.eq("Город").astype(int)
    out["children"] = f.тип_дх.str.contains("с детьми").astype(int)
    out["mixed"] = f.тип_дх.str.startswith("Смешанные").astype(int)
    out["retired"] = f.тип_дх.eq("Домохозяйства только пенсионеров").astype(int)
    out["children_alt"] = f.o35.eq("ДА").astype(int)
    out["group"] = np.select([out.children.eq(1), out.retired.eq(1), out.mixed.eq(1)],
                             ["С детьми", "Только пенсионеры", "Смешанные без детей"],
                             default="Без детей и пенсионеров")
    out["income"] = f.h31_r
    out["food"] = f.o3_r
    out["income_ext"] = f.h31_n_s_r
    out["food_ext"] = f.o3_n_s_r
    out["eating_out"] = conditional_amount(f, "o4", "o5_n_s_r")
    out["payments"] = conditional_amount(f, "o1310a", "o1310c_s_r")
    out["delay"] = (f[delays].eq("Да").any(axis=1) | f.personal_delay).astype(int)
    out["bills_due"] = f.o11.map({"Да": 1, "Нет": 0})
    out["housing_bill"] = conditional_amount(f, "o9", "o10")
    out["house"] = f.a1.str.contains("ДОМ").astype(int)
    out["mortgage"] = (f.a21.str.startswith("ИПОТЕКА", na=False) & f.a28a_s_r.gt(0)).astype(int)
    # Бесплатное проживание у родственников не даёт семье доли в жилье.
    full = "ЖИЛЬЁ ПРИНАДЛЕЖИТ ТОЛЬКО ЧЛЕНАМ ДОМОХОЗЯЙСТВА"
    shared = "ЖИЛЬЁ ПРИНАДЛЕЖИТ КАК ЧЛЕНАМ, ТАК И НЕ ЧЛЕНАМ ДОМОХОЗЯЙСТВА"
    out["owner"] = f.a6.map({
        full: 1, shared: 1,
        "ГОСУДАРСТВЕННОЕ ИЛИ МУНИЦИПАЛЬНОЕ ЖИЛЬЁ": 0,
        "ВЕДОМСТВЕННОЕ ЖИЛЬЁ": 0,
        "ДОМОХОЗЯЙСТВО СНИМАЕТ, АРЕНДУЕТ ЖИЛЬЁ У ЧАСТНОГО ЛИЦА ИЛИ ФИРМЫ": 0,
        "ЖИЛЬЁ ПРИНАДЛЕЖИТ РОДСТВЕННИКАМ ИЛИ ЗНАКОМЫМ,НО ДОМОХОЗЯЙСТВО НЕ ПЛАТИТ АРЕНДУ": 0,
    })
    out["shared"] = f.a6.eq(shared).astype(int)
    out["home"] = f.a46.where(out.owner.eq(1))
    out["home_ext"] = f.a46a_s_r.where(out.owner.eq(1)).mask(out.owner.eq(0), 0)
    out["savings"] = conditional_amount(f, "h33", "h34_n_s_r")
    # Наличные в рублях и валюте — наблюдаемая узкая мера ликвидности.
    rub = pd.to_numeric(f.o33, errors="coerce")
    fx = pd.to_numeric(f.o34, errors="coerce").mask(rub.eq(100) & f.o34.isna(), 0)
    share = (rub + fx) / 100
    out["cash"] = (out.savings * share.where(share.between(0, 1))).mask(out.savings.eq(0), 0)
    out["vehicles"] = f.vehicles
    for code, prefix in other.items():
        if code == "b4":
            number = conditional_amount(f, "b4_1", "b4_2")
        else:
            number = (conditional_amount(f, code + "_11a", code + "_11b")
                      + conditional_amount(f, code + "_12a", code + "_12b"))
        out[code] = valued_items(f, number, slots(prefix, "_s_r"))
    components = ["savings", "home_ext", "b1", "b2", "b3", "b4", "vehicles"]
    out["wealth"] = out[components].sum(axis=1, skipna=False)
    out["base"] = out.income.gt(0) & out.food.gt(0)
    out["extended"] = out.income_ext.gt(0) & out.food_ext.gt(0)
    # Одинаковые строки для четырёх вложенных моделей внутри каждой волны.
    out["finance"] = out[["payments", "bills_due"]].notna().all(axis=1)
    out["m3"] = out.base & out.finance & out.higher.notna()
    out["housing"] = out.housing_bill.notna() & out.owner.notna()
    out["common"] = out.m3 & out.housing & out.wealth.gt(0)
    out["owners"] = out.m3 & out.housing & out.home.gt(0)
    add_budget(out, f)
    return out.sort_values(KEY).reset_index(drop=True)
