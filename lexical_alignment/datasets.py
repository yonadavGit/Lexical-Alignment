import csv
from pathlib import Path


def load_probe_csv(path):
    rows = []
    with Path(path).open(newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            rows.append(
                (
                    row["english"].strip(),
                    row["latin_match"].strip(),
                    row["latin_nonmatch"].strip(),
                )
            )
    return rows


def load_word_gloss_csv(path):
    rows = []
    with Path(path).open(newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            rows.append((row["latin"].strip(), row["english"].strip()))
    return rows
