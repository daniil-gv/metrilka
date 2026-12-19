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
    "Алтайский край": "СФО",
    "Красноярский край": "СФО",
    "Новосибирская область": "СФО",
    "Томская область": "СФО",
}


def extract(archive, name, identifier, households=None):
    counts = Counter()
    keys = set()
    with TemporaryDirectory() as folder:
        subprocess.run(["unar", "-q", "-o", folder, DATA / "raw" / archive], check=True)
        source, = Path(folder).rglob("*.csv")
        with source.open(encoding="utf-8-sig", newline="") as src, (
            DATA / f"{name}.csv"
        ).open("w", encoding="utf-8-sig", newline="") as dest:
            reader = csv.reader(src)
            header = next(reader)
            year, region, hh, unit = map(header.index, ["id_w", "psu", "id_h", identifier])
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["district", *header])
            for row in reader:
                if row[year] not in {"2018", "2020"} or row[region] not in DISTRICTS:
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
    print(name, len(keys), sorted(counts.items()))
    return keys


if __name__ == "__main__":
    household_keys = extract("t_ankea.rar", "households", "id_h")
    extract("t_anketa_1.rar", "individuals", "idind", household_keys)
