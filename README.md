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
3. Get news, using one of these routes:
   - GDELT DOC 2.0 API (free, no account, 2017 on, about 8 hours for four crops, resumable; raw replies saved in `data/doc_raw`):
     ```bash
     python -m agri_spike fetch-news-doc --start 2017-01-01 --out data/doc_articles.csv
     ```
   - Sampled raw GDELT files (free, no account, resumable, slow):
     ```bash
     python -m agri_spike fetch-news --every-hours 6
     ```
   - Full GDELT through BigQuery: run the printed query, export the result to CSV, then convert it:
     ```bash
     python -m agri_spike news-sql
     python -m agri_spike convert-gkg export.csv
     ```
4. Optionally, add FinBERT sentiment and BERTopic topics. This needs the optional packages in `requirements.txt` and downloads the models once. Topics are fit only on titles before `--fit-before`, so later events can't leak into them. Then pass the new file to `--news`:
   ```bash
   python -m agri_spike enrich-news --finbert --topics 10 --fit-before 2023-01-01
   ```
5. Run the pipeline:
   ```bash
   python -m agri_spike run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --start 2005-01-01 --news data/doc_articles.csv --out outputs/real
   ```
   The terminal shows PR-AUC, precision, recall, false alarms and accuracy for each model on the test years, then the latest alert for each crop and horizon.

Optional flags:

| Flag | Purpose |
|---|---|
| `--pink-sheet latest` | World Bank rice and wheat context. `latest` looks up the current file on the World Bank page; a path or URL also works. Values older than 75 days are treated as missing |
| `--reference FILE` | Price cross-check, for example DCA retail. Columns: `date, commodity, price` |
| `--start DATE` | First study week. Default 2015-02-18 (start of GDELT 2.0); `2005-01-01` uses the longer CEDA history, which rice and wheat need |
| `--llm` | LLM agent reasoning. Capped by `--llm-max-calls`, cached in `<out>/llm_cache` |
| `--llm-backend anthropic\|ollama` | `anthropic`: Claude API (paid; needs `pip install anthropic` and credentials). `ollama`: free local model through [Ollama](https://ollama.com), default `qwen2.5:3b` (run `ollama pull qwen2.5:3b` first) |
| `--rule threshold\|percentile\|either` | Primary spike rule |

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
- **Producing regions and policy-event dates:** in `config.py`, from general knowledge. Check both before publishing.

## Known limits

- **Rule-based agents do not test the research question.** They restate features the classifier already has, so comparing `multi_agent` with `no_agent` means something only with `--llm`.
- **With `--llm`, only a sample of weeks uses the LLM,** which limits how much of the comparison reflects it. Raise `--llm-max-calls` for final results.
- **Use BigQuery for final results, not sampled GDELT.** A real test on July 2022 to December 2023, scanning every 12 hours, read 1,093 files in 38 minutes and kept only 299 articles, so most commodity-weeks had one article or none. That is too few for the agents' two-source corroboration check. The sampled route suits trying the pipeline out.
- **Event flags come from titles and URLs,** using keywords. On real headlines they also caught stories about other countries (a drought in Indonesia, floods in China) and politics ("Rice war in Karnataka"). Check a sample on your data (Sec 7).
- **The BigQuery query scans about 3.1 TB** for 2015 to 2025, above the free sandbox's 1 TB a month. The DOC API route is free but caps results at 250 articles per crop-week and starts in 2017.
- **GDELT throttles the DOC API.** Refused requests wait 5 minutes and retry; a long run can stall for an hour or more.
- **Never run for real:** live Claude calls, the BigQuery query and the AgMarkNet live feed. See `tests/test_real_world_inputs.py` for what is checked offline.
- **Weekly prices can shift when the mix of reporting mandis changes,** independent of any real price move. `coverage_log.csv` records coverage so this can be inspected.
