"""BACKUP EXPERIMENT: more test years, for more statistical power.

Changes no project file. Runs the same pipeline as scripts/backup_improve.py (every
main feature set plus the bk_* follow-up sets), but with models chosen on 2018 and
tested walk-forward on 2019-2025 instead of 2023 and 2024-2025: about three times the
spike episodes. The LLM answers come from the full trial's cache (--llm-offline), which
already covers 2015-2025, so no calls are made.

The split was fixed before looking at any 2019-2022 test result.

Run (copy the full trial's llm_cache into the --out folder first):
  python scripts/backup_wide_test.py --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv \
      --news data/news_articles.csv --start 2005-01-01 --llm --llm-backend gemini --llm-offline \
      --llm-max-calls 6000 --quick --out outputs/backup_wide_test
"""
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("backup_improve", ROOT / "scripts" / "backup_improve.py")
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)  # applies the district and rich-LLM additions

from agri_spike import __main__ as cli  # noqa: E402
from agri_spike.config import Config  # noqa: E402


@dataclass
class WideConfig(Config):
    validation_year: int = 2018
    test_years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025)


cli.Config = WideConfig

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "run", *sys.argv[1:]]
    cli.main()
