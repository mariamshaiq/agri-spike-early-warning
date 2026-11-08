"""Convert and combine BigQuery GKG exports (data/gkg_<years>.csv) into one articles file.

Each export comes from the query printed by `python -m agri_spike news-sql`, run
one slice of years at a time to stay inside the free BigQuery quota. Files made
with the first version of the query (V2Locations = '#IN#', a filter that also
matched the US state of Indiana) are repaired: rows mentioning Indiana are dropped.

Output: data/news_articles.csv

Run:  python scripts/combine_news.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agri_spike import data_sources as ds  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    exports = sorted(p for p in DATA.glob("gkg_*.csv") if not p.name.startswith(("gkg_articles", "gkg_export")))
    if not exports:
        raise SystemExit("No data/gkg_<years>.csv exports found.")
    frames = []
    for path in exports:
        raw = pd.read_csv(path, dtype=str)
        old_marker = raw["V2Locations"].eq("#IN#")
        if old_marker.any():
            text = raw["DocumentIdentifier"].fillna("") + " " + raw["Extras"].fillna("")
            indiana = old_marker & text.str.contains("indiana", case=False)
            raw = raw[~indiana]
            raw.loc[raw["V2Locations"].eq("#IN#"), "V2Locations"] = ds.INDIA_FILTERED
            print(f"{path.name}: dropped {int(indiana.sum())} rows mentioning Indiana (old India filter)")
        articles = ds.articles_from_gkg(raw)
        print(f"{path.name}: {len(raw)} rows -> {len(articles)} articles, "
              f"{articles['date'].min().date()} to {articles['date'].max().date()}")
        frames.append(articles)

    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["date", "commodity", "source", "title"]).sort_values(["commodity", "date"])
    out.to_csv(DATA / "news_articles.csv", index=False)
    print(f"\nwrote data/news_articles.csv: {len(out)} articles, {out['date'].min().date()} to {out['date'].max().date()}")
    print(out.groupby("commodity").size().to_string())


if __name__ == "__main__":
    main()
