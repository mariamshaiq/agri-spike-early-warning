"""Build data/district_prices.csv for the agents' get_district_prices tool.

Reads mandi-level CEDA/AgMarkNet exports (columns like t, cmdty, market_name,
district_name, p_modal; e.g. data/onion_MH_*.csv) and writes one row per
day, crop, district and market:  date, commodity, district, market, modal_price

If you already have data/district_prices.csv from the producing-district
follow-up, you do not need this script: the tool reads any file with columns for
date, commodity, district (or market) and modal price.

    python scripts/build_district_prices.py --inputs "data/onion_MH_*.csv" --out data/district_prices.csv
"""
from __future__ import annotations

import argparse
import glob
import re

import pandas as pd

ALIASES = {"date": ("date", "t", "arrival_date"), "commodity": ("commodity", "cmdty"),
           "district": ("district", "district_name"), "market": ("market", "market_name"),
           "modal_price": ("modal_price", "p_modal")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="data/onion_MH_*.csv", help="Glob of mandi-level CSV files")
    ap.add_argument("--out", default="data/district_prices.csv")
    args = ap.parse_args()
    parts = []
    for path in sorted(glob.glob(args.inputs)):
        df = pd.read_csv(path, low_memory=False)
        df = df.rename(columns=lambda c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"))
        rename = {next(a for a in names if a in df.columns): k for k, names in ALIASES.items()
                  if any(a in df.columns for a in names)}
        df = df.rename(columns=rename)
        if not {"date", "commodity", "modal_price"} <= set(df.columns):
            print(f"skip {path}: columns {list(df.columns)}")
            continue
        if "district" not in df:
            df["district"] = df.get("market", "unknown")
        df["market"] = df.get("market", df["district"])
        parts.append(df[["date", "commodity", "district", "market", "modal_price"]])
    if not parts:
        raise SystemExit(f"No usable files match {args.inputs}")
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["commodity"] = out["commodity"].astype(str).str.strip().str.lower()
    out["modal_price"] = pd.to_numeric(out["modal_price"], errors="coerce")
    out = out.dropna(subset=["date", "modal_price"]).drop_duplicates().sort_values(["commodity", "district", "date"])
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows, {out['district'].nunique()} districts, "
          f"{out['date'].min().date()} to {out['date'].max().date()}")


if __name__ == "__main__":
    main()
