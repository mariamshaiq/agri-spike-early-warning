"""Download All-India daily wholesale prices and arrivals from CEDA Agri Market Data.

Uses the same JSON endpoints as the CEDA website's Daily table (/api/prices and
/api/quantities), one commodity-year per request, with a pause between
requests. Each year is cached in data/ceda_cache, so an interrupted run resumes.

Output: data/ceda_daily.csv
  date, commodity, modal_price, min_price, max_price, arrivals
Prices are Rs/quintal; arrivals are the quantity CEDA reports (tonnes).

Data terms: free for non-commercial research. Cite as
  CEDA Agri Market Data (CEDA-AMD), Centre for Economic Data & Analysis (CEDA), Ashoka University.

Run:  python scripts/fetch_ceda.py [--start 2004] [--end 2025]
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://agmarknet.ceda.ashoka.edu.in/api"
COMMODITIES = {"onion": 23, "potato": 24, "rice": 3, "wheat": 1}  # CEDA commodity_id
DATA = Path(__file__).resolve().parent.parent / "data"
HEADERS = {"User-Agent": "agri-spike-research/1.0"}


def fetch_year(kind: str, commodity_id: int, year: int, cache: Path) -> list[dict]:
    path = cache / f"{kind}_{commodity_id}_{year}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    body = {"state_id": 0, "commodity_id": commodity_id, "district_id": 0, "calculation_type": "d",
            "start_date": f"{year}-01-01", "end_date": f"{year}-12-31"}
    for attempt in range(4):
        try:
            r = requests.post(f"{BASE}/{kind}", json=body, headers=HEADERS, timeout=120)
            if r.ok:
                break
        except requests.RequestException:
            pass
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    rows = r.json().get("data", [])
    path.write_text(json.dumps(rows), encoding="utf-8")
    time.sleep(1.0)  # be gentle with the server
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2004)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--out", default=str(DATA / "ceda_daily.csv"))
    args = ap.parse_args()
    cache = DATA / "ceda_cache"
    cache.mkdir(parents=True, exist_ok=True)

    frames = []
    for name, cid in COMMODITIES.items():
        for year in range(args.start, args.end + 1):
            prices = pd.DataFrame(fetch_year("prices", cid, year, cache))
            qty = pd.DataFrame(fetch_year("quantities", cid, year, cache))
            if prices.empty:
                print(f"{name} {year}: no prices")
                continue
            d = prices.rename(columns={"t": "date", "p_modal": "modal_price", "p_min": "min_price", "p_max": "max_price"})
            if not qty.empty:
                d = d.merge(qty.rename(columns={"t": "date", "qty": "arrivals"})[["date", "arrivals"]], on="date", how="left")
            else:
                d["arrivals"] = float("nan")
            d["commodity"] = name
            frames.append(d[["date", "commodity", "modal_price", "min_price", "max_price", "arrivals"]])
            print(f"{name} {year}: {len(d)} days")

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["commodity", "date"]).drop_duplicates(["commodity", "date"])
    for col in ("modal_price", "min_price", "max_price", "arrivals"):
        out[col] = out[col].round(2)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
