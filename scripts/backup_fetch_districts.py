"""BACKUP EXPERIMENT. Daily prices from the producing districts, from CEDA.

Separate from the main pipeline: it writes only data/district_prices.csv and its
own cache (data/ceda_district_cache), and changes no existing file.

Uses the same CEDA endpoint as scripts/fetch_ceda.py, with a state and district id
instead of All-India. Bagalkot (onion) returns no data and is skipped.

Run:  python scripts/backup_fetch_districts.py [--start 2004] [--end 2025]
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://agmarknet.ceda.ashoka.edu.in/api"
HEADERS = {"User-Agent": "agri-spike-research/1.0"}
DATA = Path(__file__).resolve().parent.parent / "data"
COMMODITY_ID = {"onion": 23, "potato": 24, "rice": 3, "wheat": 1}
# (crop, district name, census state id, census district id), from CEDA's /states and /districts
DISTRICTS = [
    ("onion", "Nashik", 27, 516), ("onion", "Bagalkot", 29, 556), ("onion", "Indore", 23, 439),
    ("potato", "Agra", 9, 146), ("potato", "Hugli", 19, 338), ("potato", "Nalanda", 10, 229),
    ("rice", "Barddhaman", 19, 335), ("rice", "Gorakhpur", 9, 188), ("rice", "Ludhiana", 3, 41),
    ("wheat", "Meerut", 9, 138), ("wheat", "Hoshangabad", 23, 449), ("wheat", "Ludhiana", 3, 41),
]


def fetch(crop: str, state: int, district: int, year: int, cache: Path) -> list[dict]:
    path = cache / f"prices_{COMMODITY_ID[crop]}_{state}_{district}_{year}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    body = {"state_id": state, "commodity_id": COMMODITY_ID[crop], "district_id": district,
            "calculation_type": "d", "start_date": f"{year}-01-01", "end_date": f"{year}-12-31"}
    for attempt in range(4):
        try:
            r = requests.post(f"{BASE}/prices", json=body, headers=HEADERS, timeout=120)
            if r.ok:
                break
        except requests.RequestException:
            pass
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    rows = r.json().get("data", [])
    path.write_text(json.dumps(rows), encoding="utf-8")
    time.sleep(0.5)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2004)
    ap.add_argument("--end", type=int, default=2025)
    args = ap.parse_args()
    cache = DATA / "ceda_district_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for crop, name, state, district in DISTRICTS:
        rows = [r for y in range(args.start, args.end + 1) for r in fetch(crop, state, district, y, cache)]
        print(f"{crop:7s} {name:12s} {len(rows):6d} days", flush=True)
        if rows:
            d = pd.DataFrame(rows)
            frames.append(pd.DataFrame({"date": pd.to_datetime(d["t"]), "commodity": crop, "district": name,
                                        "modal_price": pd.to_numeric(d["p_modal"], errors="coerce")}))
    out = pd.concat(frames, ignore_index=True).dropna().sort_values(["commodity", "district", "date"])
    out = out[out["modal_price"] > 0]
    out.to_csv(DATA / "district_prices.csv", index=False)
    print(f"wrote data/district_prices.csv: {len(out)} rows")


if __name__ == "__main__":
    main()
