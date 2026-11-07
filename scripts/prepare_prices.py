"""Combine CEDA daily-table exports into data/prices_all.csv for the pipeline.

Inputs (saved from the CEDA "Daily" table view, All India):
  data/onion_allindia_daily_2018_2025.csv        columns: date, modal_price, min_price, max_price
  data/wheat_potato_rice_daily_2018_2025.csv     columns: commodity, date, modal_price, min_price, max_price

Days whose modal price is more than 3x, or under a third of, the 15-day centred
median are dropped as data-entry errors (one potato day in 2018).

Run:  python scripts/prepare_prices.py
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    onion = pd.read_csv(DATA / "onion_allindia_daily_2018_2025.csv")
    onion.insert(0, "commodity", "onion")
    others = pd.read_csv(DATA / "wheat_potato_rice_daily_2018_2025.csv")
    d = pd.concat([onion, others], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"], format="%d/%m/%Y")
    d = d.sort_values(["commodity", "date"])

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
    out[["date", "commodity", "market", "modal_price", "min_price", "max_price"]].to_csv(
        DATA / "prices_all.csv", index=False)
    print(f"wrote {DATA / 'prices_all.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
