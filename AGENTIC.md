# Tool-using multi-agent layer

This layer replaces the one-shot LLM reconciler with real agents. Each agent runs a **ReAct loop**: it thinks, chooses a tool, reads the result and repeats, then files a report. A **coordinator** cross-checks the reports, can send follow-up questions back to any specialist, and takes an **action** on the classifier's conformal alert.

```
                     classifier alert (price + weather model, conformal grade)
                                        │
   ┌────────────── price agent ─────────┤   each specialist: ReAct loop, own tools, own budget
   │  get_price_trend, get_seasonal_history, get_arrivals, get_district_prices, get_classifier_score
   ├────────────── weather agent ───────┤
   │  list_districts, get_weather
   ├────────────── news agent ──────────┤
   │  get_news_summary, search_news, get_policy_notices
   ▼                                    ▼
 coordinator (ReAct): ask_price_agent / ask_weather_agent / ask_news_agent  (follow-ups run a short
                      ReAct loop of that specialist)  →  action: raise / keep / lower the alert one grade
```

**Single-agent baseline**: one ReAct agent with every tool and the same total tool budget (9 calls by default, matching 3 specialists × 3), but no division of labour and no cross-checking. Multi-agent versus single agent is the research question. Both are also compared with the classifier alone.

## Where things are

| File | What it does |
|---|---|
| `agri_spike/agentic/store.py` | Loads the local datasets. Every read is cut off at week t (point in time). Labels are never returned to agents |
| `agri_spike/agentic/tools.py` | The 10 tools and their argument checks |
| `agri_spike/agentic/react.py` | The ReAct loop, step schema, budget and trajectory log |
| `agri_spike/agentic/agents.py` | Specialist roles, the coordinator, the single agent, applying the action to the alert |
| `agri_spike/agentic/runner.py` | Chooses the crop-weeks, runs both systems, and resumes after interruptions |
| `agri_spike/agentic/evaluate.py` | PR-AUC, paired bootstrap of differences, alert grades, actions, episodes, tool use |
| `agri_spike/agentic/scripted.py` | A fake "LLM" that follows a fixed script, for testing without a key. **Not a result** |
| `classifier/predictions_price_weather.csv` | The classifier the agents act on (price + weather, from `Results/main_price_weather`) |
| `agent_data/policy_notices.csv` | Dated official measures for `get_policy_notices` |
| `scripts/build_district_prices.py` | Builds `data/district_prices.csv` from mandi-level CSVs |
| `tests/test_agentic.py` | 8 offline tests: point-in-time reads, years hidden, budget, failure fallback, strict schemas, resume, evaluation |

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Unzip `data.zip` in the project folder so that `data/prices_all.csv`, `data/weather_daily_2004_2025.csv` and `data/news_articles.csv` exist. No new Python packages are needed.

### Files to place

| File | Where | Needed? |
|---|---|---|
| Prices, weather, news | `data/` (from `data.zip`) | Yes |
| Classifier predictions | `classifier/predictions_price_weather.csv` (included) | Yes. To use another classifier, pass any pipeline `predictions.csv` with `--predictions` and `--feature-set` |
| District prices | `data/district_prices.csv` | Optional but recommended. Copy the file from your producing-district follow-up (57,904 rows). It needs columns for date, commodity, district (or market) and modal price; common spellings are recognised. If you don't have it, `python scripts/build_district_prices.py` builds one from `data/onion_MH_*.csv`, but that only covers onion in Maharashtra, 2014–2019, so it doesn't cover the test years |
| Policy notices | `agent_data/policy_notices.csv` (included) | Yes. It currently holds the six measures from 2019–2023 checked in `config.py`. **Add the 2024–2025 measures** (lifting of the onion and rice export bans, duty changes, wheat stock limits), with dates taken from the DGFT/CBIC notification texts, or the news agent will see no policy changes in the test years. Columns: `date, commodity, action, direction, source`, where `direction` is `tightening` or `easing` |

### API key (pick one backend)

Never put a key in code or in a commit.

| Backend | Free tier | Get a key | Set it (PowerShell) | Set it (macOS/Linux) |
|---|---|---|---|---|
| `gemini` (default, `gemini-3.1-flash-lite`) | Yes, about 500 calls a day (check AI Studio's rate-limit page) | https://aistudio.google.com/api-keys | `$env:GEMINI_API_KEY = "<key>"` | `export GEMINI_API_KEY="<key>"` |
| `groq` (`openai/gpt-oss-120b`) | Yes, fewer calls a day | https://console.groq.com/keys | `$env:GROQ_API_KEY = "<key>"` | `export GROQ_API_KEY="<key>"` |
| `anthropic` (`claude-opus-5-5`) | No (paid) | https://console.anthropic.com, then `pip install anthropic` | `$env:ANTHROPIC_API_KEY = "<key>"` | `export ANTHROPIC_API_KEY="<key>"` |
| `ollama` (local, e.g. `qwen2.5:7b`) | Free, runs on your machine | Install https://ollama.com, then `ollama pull qwen2.5:7b` | none | none |
| `mistral` | Needs a paid plan | https://console.mistral.ai/api-keys | `$env:MISTRAL_API_KEY = "<key>"` | `export MISTRAL_API_KEY="<key>"` |

`$env:` lasts for one PowerShell window. To keep the key, run `setx GEMINI_API_KEY "<key>"` once and open a new window.

Small local models (3B) often break the ReAct format. Use 7B or larger with Ollama.

## 2. Check the installation without a key (about 30 seconds)

```bash
python -m pytest tests/test_agentic.py -q
python -m agri_spike agents-run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --predictions classifier/predictions_price_weather.csv --backend scripted --out outputs/agents_smoke
python -m agri_spike agents-eval --run outputs/agents_smoke --predictions classifier/predictions_price_weather.csv
```

The scripted backend runs every tool, follow-up and evaluation step on the real data. Its numbers mean nothing.

## 3. Run the real trial

Pilot first (10 crop-weeks, about 260 calls, under an hour on Gemini's free tier). Then read a few trajectories to check that the agents behave sensibly:

```bash
python -m agri_spike agents-run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --predictions classifier/predictions_price_weather.csv --district-prices data/district_prices.csv --backend gemini --limit 10 --out outputs/agents_gemini
python -m agri_spike agents-trace --run outputs/agents_gemini --week 2024-01-07 --commodity onion --system multi
```

Full trial: the same command without `--limit`. Run it once a day with the same `--out` until it finishes. It stops cleanly at the daily limit and continues from the cache next time:

```bash
python -m agri_spike agents-run --prices data/prices_all.csv --weather data/weather_daily_2004_2025.csv --news data/news_articles.csv --predictions classifier/predictions_price_weather.csv --district-prices data/district_prices.csv --backend gemini --out outputs/agents_gemini
python -m agri_spike agents-eval --run outputs/agents_gemini --predictions classifier/predictions_price_weather.csv
```

By default the run covers onion and potato, 4 weeks ahead, in the test years 2024–2025: 192 crop-weeks (184 with known outcomes). Rice and wheat had no 4-week spikes in those years. Use `--commodities onion,potato,rice,wheat` to include them anyway.

### How long it takes

| | LLM calls per crop-week | 192 crop-weeks | Gemini free tier (~500/day) | Paid tier |
|---|---|---|---|---|
| Multi-agent (defaults) | about 16 (up to 21) | about 3,100 | about 6–7 days | a few hours |
| Single agent (defaults) | about 10 | about 1,900 | about 4 days | 1–2 hours |
| Both | about 26 | about 5,000 | about 10 days | about 7 hours (calls are spaced 5 s apart) |

The per-week numbers were measured with the scripted backend, which uses every tool it is given. A real model may stop earlier. Ways to cut the cost:
- `--only-flagged` skips weeks the classifier graded LOW. None of them was followed by a spike in the test years, so this is about 25% fewer weeks.
- `--specialist-calls 2 --single-calls 6` cuts about a third of the calls.
- `--systems multi` first, then `--systems single`.

Reruns are free, because every step is cached in `<out>/llm_cache`. Keep one model per `--out` folder.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--sample` | `0` (all) | Seeded random sample of N crop-weeks across the period, for a pilot (`--seed` fixes it) |
| `--systems` | `multi,single` | Which systems to run |
| `--splits`, `--years` | `test`, all | Which weeks. Use `--splits validation` for 2023 |
| `--commodities` | `onion,potato` | Crops |
| `--horizon` | `4` | Weeks ahead (must exist in the predictions file) |
| `--specialist-calls` | `3` | Tool budget per specialist |
| `--coordinator-calls` | `2` | Follow-up questions the coordinator may ask |
| `--followup-calls` | `2` | Tool budget for each follow-up answer |
| `--single-calls` | `9` | Tool budget of the single agent |
| `--show-dates` | off | Show real dates (by default agents see "t-3w" and the month, never the year; years in headlines are masked) |
| `--mask-crops` | off | Hide crop names in headlines and notices (memorisation check) |
| `--offline` | off | Replay the cache only: no calls, no key |
| `--retry-failed` | off | Rerun crop-weeks where an agent's reply was unusable |

## 4. Outputs

| File | Contents |
|---|---|
| `decisions.csv` | Per crop-week and system: classifier alert, action, final alert, risk score, follow-ups, LLM and tool calls, rationale, claims |
| `trajectories.jsonl` | Every thought, tool call, argument and observation for every agent. This is your evidence that the agents observe, act and decide |
| `agent_report.md` and `agent_*.csv` | Evaluation: PR-AUC of the final alert and the agents' risk score; paired bootstrap of the differences (multi vs classifier, single vs classifier, multi vs single); spike rate per grade; what raising and lowering did; episodes caught and lead time; tool use per agent |
| `run_config.json` | The exact settings |
| `llm_cache/` | Every LLM answer |

`agents-trace` prints one crop-week's full reasoning, which is useful for the qualitative examples in a paper.

## 5. Validity notes for a paper

- **Point in time.** Every tool filters on `date <= t`. The classifier tool shows its score and alert but never the label. Seasonal history uses only outcomes completed before t. A test checks that future policy notices stay hidden and that no calendar year appears in any tool output.
- **Memorisation.** Withholding the year limits but does not remove the LLM's memory of 2024–2025 events, which fall inside most current models' training data. Report the `--mask-crops` ablation (crop names hidden in headlines and notices; the crop is still named in the task), prefer a model whose training cut-off is before the test years where possible, and treat the 2026 holdout as the clean test.
- **Fair baseline.** Single and multi share the same tools, data and total tool budget. Report the classifier with district-price features too, because the agents can see district prices.
- **Ablations worth running:** `--coordinator-calls 0` (no cross-checking), news tools only, and `--specialist-calls 1`.
- **Power.** The test years contain about 5 spike episodes at 4 weeks. Read the paired intervals and the episode table, not the PR-AUC point estimates alone.
