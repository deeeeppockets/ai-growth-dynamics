"""Download the dataset used in this project.

Source: Epoch AI, "Notable AI Models" (https://epoch.ai/data/notable-ai-models),
licensed CC BY 4.0. One row per notable AI model, with its publication date and,
where known, the estimated amount of computation used to train it (in FLOP,
floating-point operations).

Usage (from the repo root):
    python src/fetch_data.py

Writes data/raw/notable_ai_models.csv. A frozen copy of this file is committed to
the repo so the results are reproducible even if Epoch AI updates the database.
"""
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

URL = "https://epoch.ai/data/notable_ai_models.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "notable_ai_models.csv"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    req = Request(URL, headers={"User-Agent": "ai-growth-dynamics (student project)"})
    with urlopen(req, timeout=120) as resp:
        OUT.write_bytes(resp.read())

    df = pd.read_csv(OUT, low_memory=False)
    needed = {"Model", "Publication date", "Training compute (FLOP)"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema, missing columns: {missing}")

    dates = pd.to_datetime(df["Publication date"], errors="coerce")
    with_compute = df["Training compute (FLOP)"].notna().sum()
    print(f"Saved {len(df)} models to {OUT.name}")
    print(f"Publication dates: {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
    print(f"Models with a training-compute estimate: {with_compute}")


if __name__ == "__main__":
    main()
