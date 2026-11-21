# Agricultural spike early warning

Python implementation of `Agri_Spike_EarlyWarning_LR_Methodology_v2.docx`: multi-agent evidence, a spike classifier, and calibrated conformal alerts for onion, potato, rice and wheat in India, at 1, 2 and 4 week lead times.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
```

## Try it on synthetic data

```bash
python -m agri_spike run --synthetic --out outputs/synthetic_demo
```

Takes about 2 minutes (`--quick` is faster). Synthetic results only show that the code works. Do not cite them.

## Run on real data

1. Download All-India daily prices and arrivals for onion, potato, rice and wheat from CEDA Agri Market Data (free, no key; about 3 minutes, cached in `data/ceda_cache`), then clean them into `data/prices_all.csv` and `data/prices_onion.csv`:
   ```bash
   python scripts/fetch_ceda.py --start 2004 --end 2025
   python scripts/prepare_prices.py
   ```
   Other CEDA or AgMarkNet files also work: column names are matched against common spellings, and `load_prices_csv(column_map=...)` can name any that are not recognised.
2. Download weather (free, no key):
   ```bash
   python -m agri_spike fetch-weather --start 2004-01-01 --out data/weather_daily_2004_2025.csv
   ```
3. Get news. The route used for the results is **GDELT through BigQuery, in slices of a few years** (each slice scans about 0.26 TB per year, so up to about 3 years fits in the free sandbox's 1 TB a month; no card needed):
   1. Print the query for one slice, paste it into the BigQuery console, and check the size estimate before clicking Run:
      ```bash
      python -m agri_spike news-sql --start 2019-01-01 --end 2021-12-31
      ```
   2. Save the result with **Save results → CSV (Google Drive)**, download it, and name it `data/gkg_<years>.csv` (for example `data/gkg_2019_2021.csv`).
   3. Repeat for the other slices, then convert and combine every `data/gkg_*.csv` into `data/news_articles.csv`:
      ```bash
      python scripts/combine_news.py
      ```
   The data used covers 18 February 2015 to October 2025 (slices 2015–2016, 2017–2018, 2019–2021, 2022, 2023–2025; 77,787 articles).

   Other routes, free and without an account but weaker:
   - GDELT DOC 2.0 API (2017 on, at most 250 articles per crop-week, heavily throttled; raw replies saved in `data/doc_raw`):
     ```bash
     python -m agri_spike fetch-news-doc --start 2017-01-01 --out data/doc_articles.csv
     ```
   - Sampled raw GDELT files (resumable, slow, thin):
     ```bash
     python -m agri_spike fetch-news --every-hours 6
     ```
4. Optionally, add FinBERT sentiment and BERTopic topics. This needs the optional packages in `requirements.txt` and downloads the models once. Topics are fit only on titles before `--fit-before`, so later events can't leak into them. Then pass the new file to `--news`:
   ```bash
   python -m agri_spike enrich-news --finbert --topics 10 --fit-before 2023-01-01
   ```
5. Run the pipeline. Price and weather only (about 15 minutes):
   ```bash
   python -m agri_spike run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --start 2005-01-01 --out outputs/all_2005
   ```
   With news and rule-based agents:
   ```bash
   python -m agri_spike run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --start 2005-01-01 --out outputs/all_2005_news
   ```
   With news and the LLM reconciler on a sample of news weeks (Groq free tier; see the LLM section below):
   ```bash
   python -m agri_spike run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --start 2005-01-01 --llm --llm-backend groq --llm-max-calls 120 --out outputs/all_2005_groq
   ```
   The terminal shows PR-AUC, precision, recall, false alarms and accuracy for each model on the test years, then the latest alert for each crop and horizon.

## LLM agents

`--llm` replaces the rule-based reconciler with an LLM on a seeded random sample of weeks that have news and either a news claim or disagreeing agents. The LLM reads the three agent reports and the week's headlines (with the year withheld) and returns a risk score, confidence, rationale and discounted claims as schema-checked JSON. Every answer is cached in `<out>/llm_cache`, so a rerun with the same `--out` is free and identical, and an interrupted run continues where it stopped.

| Backend | Model (default) | Cost | Setup |
|---|---|---|---|
| `groq` | `openai/gpt-oss-120b` | Free tier, no card (about 120 calls a day for this pipeline); paid tier about $1–3 for a full run | Create a key at https://console.groq.com/keys, then in PowerShell: `$env:GROQ_API_KEY = "<key>"` (no space after the quote) |
| `gemini` | `gemini-3.1-flash-lite` | Free tier, no card: 500 requests a day and about 15 a minute (check AI Studio's Rate Limit page); calls are spaced 5 s apart. A full trial takes about a week of daily runs | Create a key at https://aistudio.google.com/api-keys, then in PowerShell: `$env:GEMINI_API_KEY = "<key>"` |
| `mistral` | `mistral-large-latest` | Needs a paid plan for API keys; calls are spaced 31 s apart for its 2-a-minute limit | Create a key at https://console.mistral.ai/api-keys, then in PowerShell: `$env:MISTRAL_API_KEY = "<key>"` |
| `anthropic` | `claude-opus-5-5` | Paid, about $0.02 a call | `pip install anthropic` and an Anthropic API key |
| `ollama` | `qwen2.5:3b` | Free, local | Install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`. About 4.5 minutes a call on a laptop without a GPU |

`--llm-max-calls` sets the budget: half the calls go to the multi-agent prompt and half to the single-agent prompt, so 120 calls cover 60 weeks. A full trial on every news week needs about 2,000–3,000 calls. On Groq's free tier, run the same command each day with a large `--llm-max-calls` and the same `--out`; it stops cleanly at the daily limit and continues from the cache the next day. Gemini's free tier allows about four times as many calls a day; the full trial is run with it, once a day until every news week is covered:
```bash
python -m agri_spike run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --start 2005-01-01 --llm --llm-backend gemini --llm-max-calls 6000 --out outputs/all_2005_llm_full
```
Use the same `--out` every day. Keep one model per output folder, so results are not a mix of models.

Never put an API key in code, commits or screenshots.

Optional flags:

| Flag | Purpose |
|---|---|
| `--pink-sheet latest` | World Bank rice and wheat context. `latest` looks up the current file on the World Bank page; a path or URL also works. Values older than 75 days are treated as missing |
| `--reference FILE` | Price cross-check, for example DCA retail. Columns: `date, commodity, price` |
| `--start DATE` | First study week. Default 2015-02-18 (start of GDELT 2.0); `2005-01-01` uses the longer CEDA history, which rice and wheat need |
| `--llm` | LLM agent reasoning (see LLM agents above). Capped by `--llm-max-calls`, cached in `<out>/llm_cache` |
| `--llm-backend gemini\|groq\|mistral\|anthropic\|ollama` | Which LLM service to use; default `anthropic` |
| `--llm-model NAME` | Override the backend's default model |
| `--rule threshold\|percentile\|either` | Primary spike rule |

## Rerun from saved LLM answers

`--llm-offline` replays the answers saved in `<out>/llm_cache` and makes no calls (no key needed); a week with no saved answer uses the rule-based result. Copy a finished run's `llm_cache` into a new `--out` to try other set-ups for free. LLM scores also have their own columns (`llm_risk`, `llm_single_risk`, `llm_flag`) and sets (`llm_multi`, `llm_single`), apart from the original `multi_agent` and `single_agent` sets, where they replace the rule-based scores.

## Exploratory follow-up (separate scripts)

These change no project file and write to their own folders:

```bash
python scripts/backup_fetch_districts.py
python scripts/backup_improve.py --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --start 2005-01-01 --llm --llm-backend gemini --llm-offline --llm-max-calls 6000 --out outputs/backup_improve
python scripts/backup_adjuster.py --run outputs/all_2005_llm_sep
```

The first downloads producing-district prices from CEDA into `data/district_prices.csv`. The second adds district-price features and the LLM's confidence and discounted claims as extra sets (`bk_district`, `bk_district_news`, `bk_llm_rich`, `bk_all`); copy the full run's `llm_cache` into `outputs/backup_improve` first. The third tests the LLM's risk as an adjustment to the classifier's score. Result: district prices raised 4-week PR-AUC to 0.59 (0.56 on 2023); more LLM output did not help.

## Outputs

`report.md` is the place to start. It links the two charts and summarises the CSVs: `positive_counts`, `metrics`, `coverage`, `joint_coverage`, `alert_grades`, `sensitivity`, `per_commodity`, `models`, `predictions`, `coverage_log`, plus `latest_alerts.json` with rationales.

## Where each section lives

| Methodology | Code |
|---|---|
| Sec 4.1 Multi-agent evidence | `agri_spike/agents.py`, `llm.py` |
| Sec 4.2 Spike classifier | `pipeline.py` |
| Sec 4.3 Conformal alerts | `conformal.py` |
| Sec 4.4, 4.5 Evaluation and ablations | `pipeline.py`, `evaluation.py`, `report.py` |
| Sec 5.2 to 5.4 Features, labels, splits | `features.py`, `pipeline.split_fold` |
| Sec 6 Data sources | `data_sources.py` |

## Choices the document leaves open

- **Classifier:** logistic regression (three strengths) and gradient boosting, chosen on the 2023 validation year by PR-AUC.
- **Spike rule:** the document gives +15% over 4 weeks. The same +15% is used at every horizon, so it is rare at k=1, where the percentile rule does most of the work.
- **Percentile cutoffs:** recomputed at each fold from outcomes known by then.
- **Fallback:** a commodity with under 15 training positives or 3 episodes moves to the percentile rule, then is dropped. Fallbacks are listed in the report.
- **Conformal:** written directly rather than with MAPIE, for class-conditional recency-weighted p-values. Decay is 0.995 per week, over a 104-week calibration block.
- **Alert grades:** HIGH and ELEVATED reject "no spike" at the 10% and 20% levels, LOW rejects "spike" at 20%, and WATCH is everything else.
- **Producing regions and policy-event dates:** in `config.py`. Five event dates were checked against the DGFT and Customs notification texts (numbers in the comments); the December 2023 onion ban date comes from news reports. The districts are representative, one per major producing state, not ranked; only Agra was confirmed from a source.

## Known limits

- **Rule-based agents do not test the research question.** They restate features the classifier already has, so comparing `multi_agent` with `no_agent` means something only with `--llm`.
- **With `--llm`, only a sample of weeks uses the LLM,** which limits how much of the comparison reflects it. The first sample used 120 calls on 60 of 690 eligible weeks (news from 2019); the LLM's verdict was used for 56 of them, only 18 in the test years, and results changed little. With news from 2015 there are 986 eligible crop-weeks (about 1,970 calls), so `--llm-max-calls 2000` or more covers all of them. The run logs how many LLM weeks fall in the test years.
- **News starts in February 2015 (GDELT 2.0),** so with `--start 2005-01-01` the weeks before it have missing news features, which are imputed. Adding 2015–2018 news raised 2-week PR-AUC for the news sets from about 0.12 to 0.27–0.29 (above persistence at 0.13), but on only 10 test spike weeks, with wide intervals.
- **Use BigQuery for final results, not sampled GDELT.** A real test on July 2022 to December 2023, scanning every 12 hours, read 1,093 files in 38 minutes and kept only 299 articles, so most commodity-weeks had one article or none. That is too few for the agents' two-source corroboration check.
- **India filter:** GDELT codes both India and the US state of Indiana as "IN". The query and loader check the country field, so Indiana is excluded. Exports made with the first version of the query are repaired by `scripts/combine_news.py`.
- **Event flags come from titles and URLs,** using keywords. On real headlines they also caught stories about other countries (a drought in Indonesia, floods in China) and politics ("Rice war in Karnataka"). Check a sample on your data (Sec 7).
- **The BigQuery query scans about 3.1 TB** for 2015 to 2025, above the free sandbox's 1 TB a month, hence the slices. The DOC API route is free but caps results at 250 articles per crop-week, starts in 2017 and is heavily throttled.
- **Arrivals are tested as a separate set, `price_weather_arrivals`** (four supply features compared with the crop's own past). On 2024–2025 they did not improve warnings overall (4-week PR-AUC 0.47 against 0.54 for price + weather), though onion's 1–2 week scores rose. They are kept out of the news and agent sets, so those stay comparable.
- **Checked offline only:** live Claude calls and the AgMarkNet live feed. Groq, CEDA, Open-Meteo and the BigQuery exports have been run for real. See `tests/test_real_world_inputs.py` for what is checked offline.
- **Weekly prices can shift when the mix of reporting mandis changes,** independent of any real price move. With All-India prices this can't be detected: the market count is always 1, so `coverage_log.csv` and the `log_coverage` feature only mark forward-filled (stale) weeks.
- **Rice and wheat "spikes" are small rises.** Their top-5% cut-offs are 2–6%, against 12–47% for onion and potato.
- **Optional modules not used in the results:** `--pink-sheet`, `enrich-news` (FinBERT, BERTopic) and `--reference`.
- **The 2023 policy-event check is a sanity check,** not evidence: 2023 is the year used to choose models.
