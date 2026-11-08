"""Turn data/ceda_daily.csv (from scripts/fetch_ceda.py) into the pipeline's price files.

Writes:
  data/prices_all.csv     onion, potato, rice, wheat
  data/prices_onion.csv   onion only

Days whose modal price is more than 3x, or under a third of, the 15-day centred
median are dropped as data-entry errors (one potato day in 2018).

Run:  python scripts/prepare_prices.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
COLUMNS = ["date", "commodity", "market", "modal_price", "min_price", "max_price", "arrivals"]


def main() -> None:
    d = pd.read_csv(DATA / "ceda_daily.csv", parse_dates=["date"]).sort_values(["commodity", "date"])

    kept = []
    for commodity, g in d.groupby("commodity"):
        median = g["modal_price"].rolling(15, center=True, min_periods=5).median()
        bad = (g["modal_price"] > 3 * median) | (g["modal_price"] < median / 3)
        for _, row in g[bad].iterrows():
            print(f"dropped {commodity} {row['date'].date()} modal {row['modal_price']}")
        print(f"{commodity}: {int((~bad).sum())} days, {g['date'].min().date()} to {g['date'].max().date()}")
        kept.append(g[~bad])

    out = pd.concat(kept)
    out["market"] = "All India"
    out[COLUMNS].to_csv(DATA / "prices_all.csv", index=False)
    out.loc[out["commodity"] == "onion", COLUMNS].to_csv(DATA / "prices_onion.csv", index=False)
    print(f"wrote prices_all.csv ({len(out)} rows) and prices_onion.csv")


if __name__ == "__main__":
    main()
