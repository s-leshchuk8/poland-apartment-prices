"""Assemble the submission notebook from the three standalone analyses."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
TITLE = "Does a Better Neighbourhood Cost More? Amenities, Distance to City Centre, and Apartment Prices in Poland"
SOURCES = (
    "01_data_preparation_eda.ipynb",
    "02_hypothesis_amenities.ipynb",
    "03_hypothesis_distance.ipynb",
)
# Imports shared by the three stages and by the city-adjusted sensitivity check.
IMPORTS = dedent("""\
    import hashlib
    import sys
    from io import BytesIO
    from pathlib import Path

    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy
    import seaborn as sns
    import statsmodels.formula.api as smf
    from IPython.display import display
    from scipy import stats

    from prepare_data import COLUMNS, OUTPUT, clean_january, load_snapshots, report_overlap, save_clean

    TEXT_TYPES = {"id": "string", "city": "string"}
    """)

ADJUSTED_MODEL = dedent("""\
    adjusted_rows = []
    for response in response_columns:
        model = smf.ols(f"{response} ~ poiCount + C(city)", data=data).fit()
        low, high = model.conf_int().loc["poiCount"]
        adjusted_rows.append({
            "response": response,
            "n": int(model.nobs),
            "pooled_slope": models[response]["slope"],
            "adjusted_slope": model.params["poiCount"],
            "classical_se": model.bse["poiCount"],
            "ci95_low": low,
            "ci95_high": high,
            "pooled_r2": models[response]["r_squared"],
            "adjusted_r2": model.rsquared,
        })
    adjusted_results = pd.DataFrame(adjusted_rows).set_index("response")
    display(adjusted_results)
    """)


def replace_once(cell, old, new):
    if cell.source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r} in cell {cell.id}")
    cell.source = cell.source.replace(old, new, 1)


def build():
    parts = [nbf.read(ROOT / name, as_version=4) for name in SOURCES]
    eda, amenities, distance = [part.cells for part in parts]

    eda[0].source = eda[0].source.replace(
        "# Підготовка даних та розвідувальний аналіз",
        "# Part I. Data Preparation and Exploratory Analysis",
    )
    eda_setup, export = (next(c for c in eda if c.id == name)
                         for name in ("snapshot-overlap", "clean-snapshot"))
    eda_setup.source = IMPORTS + "\n\n" + eda_setup.source[eda_setup.source.index("january, february ="):]
    replace_once(export, "df = clean_january(january)\nsave_clean(df)", dedent("""\
        regenerated = clean_january(january)
        save_clean(regenerated)
        original = OUTPUT.read_bytes()
        df = pd.read_csv(BytesIO(original), dtype=TEXT_TYPES)"""))

    amenities[0].source = amenities[0].source.replace(
        "# Hypothesis 1:", "# Part II. Hypothesis 1:"
    )
    setup = next(c for c in amenities if c.cell_type == "code")
    setup.source = setup.source[setup.source.index("pd.set_option"):]
    read = next(c for c in amenities if c.cell_type == "code" and "data = pd.read_csv" in c.source)
    replace_once(read, 'data = pd.read_csv("data/apartments_jan2024_clean.csv")', "data = df")

    distance[0].source = distance[0].source.replace(
        "# Гіпотеза 2. Відстань до центру міста та ціни на квартири",
        "# Part III. Hypothesis 2: Distance to the City Centre",
    )
    setup = next(c for c in distance if c.cell_type == "code")
    setup.source = "DATA = OUTPUT\n" + setup.source[setup.source.index("PRICE, LOG_PRICE, DISTANCE"):]
    start = setup.source.index('TEXT_TYPES = ')
    finish = setup.source.index('serialized = ')
    setup.source = setup.source[:start] + "digest = hashlib.sha256(original).hexdigest()\n" + setup.source[finish:]

    cells = [
        nbf.v4.new_markdown_cell(
            f"# {TITLE}\n\n"
            "**Solomiia Leshchuk · Maksym Kyba · Olena Kulyniak**\n\n"
            "January 2024 apartment listings · Data preparation and EDA · "
            "Amenities regression · Distance and city composition"
        ),
        *eda,
        *amenities,
        nbf.v4.new_markdown_cell(
            "## City-adjusted amenities sensitivity analysis\n\n"
            "City fixed effects allow a separate intercept for each market and estimate "
            "a common within-city POI slope. The intervals use classical standard errors. "
            "The model adjusts for city-level differences in average price."
        ),
        nbf.v4.new_code_cell(ADJUSTED_MODEL),
        *distance,
    ]
    for index, cell in enumerate(cells, start=1):
        cell.id = f"final-{index:03}"
        cell.metadata = {}
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    notebook = nbf.v4.new_notebook(cells=cells, metadata=parts[0].metadata)
    nbf.validate(notebook)
    nbf.write(notebook, ROOT / "final_project_notebook.ipynb")


if __name__ == "__main__":
    build()
