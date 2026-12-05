"""Prepare the January 2024 apartment listing snapshot for analysis."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASET = "krzysztofjamroz/apartment-prices-in-poland"
DATASET_VERSION = 9
JANUARY = "apartments_pl_2024_01.csv"
FEBRUARY = "apartments_pl_2024_02.csv"
OUTPUT = DATA_DIR / "apartments_jan2024_clean.csv"
COLUMNS = ["id", "city", "price", "squareMeters", "poiCount", "centreDistance"]
NUMERIC_COLUMNS = COLUMNS[2:]
DERIVED_COLUMNS = ["price_per_m2", "log_price_per_m2"]


def source_files():
    raw_dir = DATA_DIR / "raw"
    filenames = (JANUARY, FEBRUARY)
    missing = [name for name in filenames if not (raw_dir / name).is_file()]
    if missing:
        try:
            import kagglehub

            downloaded = Path(kagglehub.dataset_download(f"{DATASET}/versions/{DATASET_VERSION}"))
            for name in missing:
                matches = sorted(downloaded.rglob(name))
                if len(matches) != 1:
                    raise ValueError(f"Очікувався один файл {name}, знайдено {len(matches)}.")
                raw_dir.mkdir(parents=True, exist_ok=True)
                copyfile(matches[0], raw_dir / name)
        except Exception as error:
            required = ", ".join(f"data/raw/{name}" for name in filenames)
            raise RuntimeError(
                f"Не вдалося отримати сирі CSV через KaggleHub ({type(error).__name__}). "
                f"Завантажте їх з https://www.kaggle.com/datasets/{DATASET} "
                f"і покладіть у {required} або налаштуйте авторизацію Kaggle."
            ) from error
    return raw_dir / JANUARY, raw_dir / FEBRUARY


def load_snapshots():
    january_path, february_path = source_files()
    return (
        pd.read_csv(january_path, dtype={"id": "string", "city": "string"}),
        pd.read_csv(february_path, usecols=["id"], dtype={"id": "string"}),
    )


def normalize_text(column):
    return column.str.strip().replace("", pd.NA)


def report_overlap(january, february):
    january_ids = set(normalize_text(january["id"]).dropna())
    february_ids = set(normalize_text(february["id"]).dropna())
    shared = len(january_ids & february_ids)
    for month, ids in (("Січень", january_ids), ("Лютий", february_ids)):
        if not ids:
            raise ValueError(f"{month}: немає ID для розрахунку перетину.")
        print(f"{month}: {shared:,} / {len(ids):,} унікальних ID "
              f"повторюються в іншому місяці ({shared / len(ids):.12%}).")


def clean_january(january):
    missing_columns = set(COLUMNS) - set(january.columns)
    if missing_columns:
        raise ValueError(f"Відсутні обов’язкові колонки: {sorted(missing_columns)}")

    selected = january[COLUMNS].copy()
    for column in ("id", "city"):
        selected[column] = normalize_text(selected[column])
    missing = selected.isna()
    for column in NUMERIC_COLUMNS:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")

    numeric = selected[NUMERIC_COLUMNS]
    invalid = ~np.isfinite(numeric)
    invalid["price"] |= selected["price"].le(0)
    invalid["squareMeters"] |= selected["squareMeters"].le(0)
    invalid["poiCount"] |= selected["poiCount"].lt(0) | selected["poiCount"].mod(1).ne(0)
    invalid["centreDistance"] |= selected["centreDistance"].lt(0)
    invalid &= ~missing[NUMERIC_COLUMNS]

    print(f"Рядків до очищення: {len(january):,}")
    print("Пропуски за колонками:", missing.sum().to_dict())
    print("Невалідні значення за колонками:", invalid.sum().to_dict())
    print(f"Повні дублікати сирих рядків: {january.duplicated().sum():,}")

    excluded = missing.any(axis=1) | invalid.any(axis=1)
    valid = selected.loc[~excluded].drop_duplicates()
    print(f"Рядків із пропусками або невалідними значеннями: {excluded.sum():,}")
    print(f"Дублікати за вибраними колонками серед валідних рядків: "
          f"{len(selected) - excluded.sum() - len(valid):,}")
    conflicts = valid["id"].duplicated(keep=False)
    print(f"Рядків із суперечливими записами одного ID: {conflicts.sum():,}")
    clean = valid.loc[~conflicts].copy()

    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        clean["price_per_m2"] = clean["price"] / clean["squareMeters"]
    bad_ratio = ~np.isfinite(clean["price_per_m2"]) | clean["price_per_m2"].le(0)
    print(f"Рядків із невалідною ціною за м²: {bad_ratio.sum():,}")
    clean = clean.loc[~bad_ratio].copy()
    clean["log_price_per_m2"] = np.log(clean["price_per_m2"])
    return clean


def save_clean(clean):
    output_name = OUTPUT.relative_to(DATA_DIR.parent)
    if OUTPUT.exists():
        existing = pd.read_csv(OUTPUT, dtype={"id": "string", "city": "string"})
        try:
            expected = clean.reset_index(drop=True)
            pd.testing.assert_index_equal(existing.columns, expected.columns)
            pd.testing.assert_frame_equal(
                existing[COLUMNS], expected[COLUMNS], check_exact=True, check_dtype=False
            )
            for column in DERIVED_COLUMNS:
                if not np.allclose(
                    existing[column], expected[column], rtol=1e-12, atol=1e-12
                ):
                    raise AssertionError(f"Значення в колонці {column} виходять за межі допуску.")
        except AssertionError as error:
            raise ValueError(f"Згенеровані дані відрізняються від {output_name}. {error}") from error

        print(f"Підтверджено збіг {len(clean):,} рядків у {output_name} "
              "(допуск 1e-12 лише для похідних колонок).")
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(clean.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    print(f"Збережено {len(clean):,} рядків у {output_name}")


def main():
    january, february = load_snapshots()
    report_overlap(january, february)
    save_clean(clean_january(january))


if __name__ == "__main__":
    main()
