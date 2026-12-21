"""Build the two survey extracts from the Bank of Russia archives."""
import csv
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parent / "data"
DISTRICTS = {
    "Ленинградская область": "СЗФО",
    "Республика Коми": "СЗФО",
    "г. Санкт-Петербург": "СЗФО",
    "Краснодарский край": "ЮФО",
    "Ростовская область": "ЮФО",
    "Волгоградская область": "ЮФО",
}


def extract(archive, output, identifier, households=None):
    counts = Counter()
    waves = Counter()
    keys = set()
    with TemporaryDirectory() as folder:
        subprocess.run(["unar", "-q", "-o", folder, DATA / "raw" / archive], check=True)
        source, = Path(folder).rglob("*.csv")
        with source.open(encoding="utf-8-sig", newline="") as src, output.open(
            "w", encoding="utf-8-sig", newline=""
        ) as dest:
            reader = csv.reader(src)
            header = next(reader)
            year, region, hh, unit = map(header.index, ["id_w", "psu", "id_h", identifier])
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["district", *header])
            for row in reader:
                waves[row[year]] += 1
                if row[year] not in {"2015", "2018"} or row[region] not in DISTRICTS:
                    continue
                key = row[year], row[unit]
                if key in keys or len(row) != len(header):
                    raise ValueError(f"Invalid record {key}")
                if households is not None and (row[year], row[hh]) not in households:
                    raise ValueError(f"Unmatched respondent {key}")
                keys.add(key)
                district = DISTRICTS[row[region]]
                counts[row[year], district] += 1
                writer.writerow([district, *row])
    print(output.stem, len(keys), sorted(counts.items()))
    return keys, waves


if __name__ == "__main__":
    with TemporaryDirectory(dir=DATA) as folder:
        households = Path(folder) / "households.csv"
        individuals = Path(folder) / "individuals.csv"
        household_keys, hh_counts = extract("t_ankea.rar", households, "id_h")
        _, person_counts = extract("t_anketa_1.rar", individuals, "idind", household_keys)
        years = ["2013", "2015", "2018", "2020", "2022", "2024"]
        if set(hh_counts) != set(years) or set(person_counts) != set(years):
            raise ValueError("Ожидались данные шести волн ЦБ в каждом архиве")
        inventory = Path(folder) / "waves.csv"
        with inventory.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["wave", "id_w", "households", "individuals"])
            for wave, year in enumerate(years, 1):
                writer.writerow([wave, year, hh_counts[year], person_counts[year]])
        for output in (households, individuals, inventory):
            output.replace(DATA / output.name)
