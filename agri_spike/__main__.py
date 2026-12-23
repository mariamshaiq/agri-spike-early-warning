"""Command line: python -m agri_spike <command>"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import pandas as pd

from . import agents, data_sources as ds, features as ft, pipeline as pl, report, synthetic
from .config import Config

log = logging.getLogger("agri_spike")


def _build(args, cfg: Config):
    weather_daily = articles = context = None
    reference = None
    if args.synthetic:
        prices, weather_daily, articles = synthetic.generate(seed=cfg.seed, signal=not args.no_signal)
    else:
        if not args.prices:
            raise SystemExit("Pass --prices <CEDA csv>, or --synthetic for a demonstration run.")
        prices = ds.load_prices_csv(args.prices)
        if args.weather:
            weather_daily = pd.read_csv(args.weather, parse_dates=["date"])
        if args.news:
            articles = ds.load_articles_csv(args.news)
        if args.reference:
            reference = pd.read_csv(args.reference, parse_dates=["date"])
        for name, value in (("--weather", args.weather), ("--news", args.news)):
            if not value:
                log.warning("%s not given: the ablations that need it are skipped", name)

    if args.commodities:
        keep = [c.strip() for c in args.commodities.split(",") if c.strip()]
        prices = prices[prices["commodity"].isin(keep)]
        if articles is not None:
            articles = articles[articles["commodity"].isin(keep)]
        if prices.empty:
            raise SystemExit(f"No prices for --commodities {args.commodities}")
        log.info("modelling only: %s", ", ".join(keep))

    weekly = ds.weekly_prices(prices, cfg.ffill_limit_weeks)
    weather = ds.weekly_weather(weather_daily) if weather_daily is not None else None
    news = ds.weekly_news(articles) if articles is not None else None
    if args.pink_sheet:
        context = ds.weekly_context(ds.load_pink_sheet(args.pink_sheet), weekly["week"])

    frame = ft.build_features(weekly, weather, news, context, cfg)
    crosscheck = ds.crosscheck_prices(weekly, reference) if reference is not None else None

    backend, mode = None, "rule-based"
    if args.llm:
        from .llm import (DEFAULT_MODEL, GEMINI_DEFAULT_MODEL, GROQ_DEFAULT_MODEL, MISTRAL_DEFAULT_MODEL,
                          OLLAMA_DEFAULT_MODEL, AnthropicBackend, CachedBackend, GeminiBackend, GroqBackend,
                          MistralBackend, OfflineBackend, OllamaBackend)

        defaults = {"gemini": GEMINI_DEFAULT_MODEL, "mistral": MISTRAL_DEFAULT_MODEL, "ollama": OLLAMA_DEFAULT_MODEL,
                    "groq": GROQ_DEFAULT_MODEL, "anthropic": DEFAULT_MODEL}
        model = args.llm_model or defaults[args.llm_backend]
        if args.llm_offline:
            # Replay answers saved in <out>/llm_cache only: no calls and no key. A week with no
            # saved answer falls back to the rule-based result, as a failed call would.
            inner = OfflineBackend()
        elif args.llm_backend == "gemini":
            inner = GeminiBackend(model=model, seed=cfg.seed)
        elif args.llm_backend == "mistral":
            inner = MistralBackend(model=model, seed=cfg.seed)
        elif args.llm_backend == "ollama":
            inner = OllamaBackend(model=model, seed=cfg.seed)
        elif args.llm_backend == "groq":
            inner = GroqBackend(model=model, seed=cfg.seed)
        else:
            inner = AnthropicBackend(model=model)
        backend = CachedBackend(inner, Path(args.out) / "llm_cache", f"{args.llm_backend}:{model}")
        mode = f"LLM ({args.llm_backend}: {model}) on up to {cfg.llm_max_calls} calls, rule-based otherwise"
    # Rows before the study window only warm up rolling features and z-scores.
    # Filtering first also keeps the LLM budget from being spent on them.
    frame = frame[(frame["week"] >= cfg.start) & ~frame["long_gap"]].reset_index(drop=True)
    if news is not None:
        frame = agents.build_agent_features(frame, backend, cfg.llm_max_calls, cfg.seed)
        if backend is not None:
            log.info("LLM calls: %d new, %d cached, %d failed", backend.misses, backend.hits, backend.failures)
            used = frame.loc[frame["llm_used"], "week"].dt.year
            log.info("Weeks with an LLM verdict: %d (%d in test years %s)", len(used),
                     int(used.isin(cfg.test_years).sum()), "/".join(map(str, cfg.test_years)))
    return frame, weekly, crosscheck, mode


def cmd_run(args) -> None:
    cfg = Config(label_rule=args.rule, seed=args.seed, llm_max_calls=args.llm_max_calls)
    if args.start:
        cfg = replace(cfg, start=pd.Timestamp(args.start))
    if args.quick:
        cfg = replace(cfg, bootstrap_samples=50, sensitivity_rules=(args.rule, "percentile") if args.rule != "percentile" else ("percentile",))
    frame, weekly, crosscheck, mode = _build(args, cfg)
    log.info("feature table: %d rows, %s to %s", len(frame), frame["week"].min().date(), frame["week"].max().date())

    counts = pl.label_counts(frame, cfg)
    all_preds, all_models, notes = [], [], []
    for rule in dict.fromkeys((cfg.label_rule, *cfg.sensitivity_rules)):
        log.info("running rule: %s", rule)
        preds, models, rule_notes = pl.run_rule(frame, rule, counts, cfg)
        all_preds.append(preds)
        all_models.append(models)
        notes += rule_notes
    preds = pd.concat(all_preds, ignore_index=True)
    models = pd.concat(all_models, ignore_index=True)
    if preds.empty:
        raise SystemExit("No fold could be evaluated. Check data coverage against the split years.")

    primary = preds[preds["rule"] == cfg.label_rule]
    metrics = pl.metrics_table(primary, cfg, ci_rule=cfg.label_rule)
    sets_present = [s for s in ("multi_agent", "no_agent", "price_weather", "price_only") if s in set(primary["feature_set"])]
    coverage_set = sets_present[0]
    eval_preds = primary[(primary["feature_set"] == coverage_set) & (primary["split"] == "test")]

    sens = pl.metrics_table(preds[(preds["feature_set"] == coverage_set) & (preds["split"] == "test")], cfg)
    sens = sens[["rule", "horizon", "rows", "positives", "episodes", "base_rate", "pr_auc", "recall_at_far", "precision", "recall"]]

    rows = []
    known = eval_preds[eval_preds["y"].notna()]
    for (commodity, k), g in known.groupby(["commodity", "horizon"]):
        rows.append({"commodity": commodity, "horizon": k,
                     **{key: v for key, v in pl.score_predictions(g, cfg.false_alarm_rate).items()
                        if key in ("rows", "positives", "episodes", "pr_auc", "recall_at_far", "precision", "recall")}})

    results = {
        "positive_counts": counts, "metrics": metrics, "sensitivity": sens, "models": models, "predictions": primary,
        "per_commodity": pd.DataFrame(rows), "coverage": pl.coverage_table(eval_preds, cfg),
        "joint_coverage": pl.joint_coverage(eval_preds, cfg), "alert_grades": pl.alert_table(eval_preds),
        "coverage_log": weekly, "crosscheck": crosscheck, "notes": notes, "coverage_set": coverage_set,
        "agent_mode": mode,
        "alerts": pl.latest_alerts(frame, cfg.label_rule, counts, models[models["rule"] == cfg.label_rule], coverage_set, cfg),
        "regimes": None if args.synthetic else report.regime_annotations(primary[primary["feature_set"] == coverage_set]),
    }
    out = Path(args.out)
    report.write_outputs(out, results, args.synthetic, cfg)
    _print_summary(metrics, results["alerts"])
    print()
    print(f"Full report: {out / 'report.md'}")


def _pct(v) -> str:
    return "  -" if pd.isna(v) else f"{100 * v:3.0f}%"


def _print_summary(metrics: pd.DataFrame, alerts) -> None:
    """Test-year scores and the latest alerts, so a run can be read without opening the report."""
    test = metrics[metrics["split"] == "test"].sort_values(["horizon", "pr_auc"], ascending=[True, False])
    print()
    print("=== Test years: how well each model warns of spikes ===")
    print("PR-AUC: ranking skill (guessing scores the base rate). Precision: share of alerts followed by a spike.")
    print("Recall: share of spikes that got an alert. Accuracy is high even for 'never alert', so compare it with that.")
    print()
    for k, g in test.groupby("horizon"):
        r0 = g.iloc[0]
        print(f"{k} weeks ahead: {int(r0['rows'])} weeks, {int(r0['positives'])} spike weeks, "
              f"base rate {r0['base_rate']:.2f}, 'never alert' accuracy {_pct(1 - r0['base_rate'])}")
        print(f"  {'model':<23}{'PR-AUC':>8}  {'90% interval':<13}{'precision':>10}{'recall':>8}{'false alarms':>14}{'accuracy':>10}")
        for _, r in g.iterrows():
            ci = f"{r['pr_auc_lo']:.2f}-{r['pr_auc_hi']:.2f}" if pd.notna(r.get("pr_auc_lo")) else ""
            print(f"  {r['feature_set']:<23}{r['pr_auc']:>8.3f}  {ci:<13}{_pct(r['precision']):>10}"
                  f"{_pct(r['recall']):>8}{_pct(r['false_alarm_rate']):>14}{_pct(r.get('accuracy')):>10}")
        print()
    print("=== Latest alerts (most recent week in the price data) ===")
    if not alerts:
        print("  none: no horizon had enough spikes to model")
    for a in alerts:
        print(f"  {a['commodity']:<7} week of {a['week']}, {a['horizon_weeks']} weeks ahead: {a['alert']:<9}"
              f"model spike probability {_pct(a['model_probability']).strip()}")
    print("  Grades: HIGH > ELEVATED > WATCH > LOW. In testing, HIGH weeks were followed by spikes most often.")


def cmd_fetch_weather(args) -> None:
    daily = ds.fetch_weather(args.start, args.end, Path(args.out).parent / "weather_cache")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.out, index=False)
    print(f"{len(daily)} rows written to {args.out}")


def cmd_fetch_news(args) -> None:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    articles = ds.fetch_gkg_sampled(args.start, args.end, args.out, every_hours=args.every_hours)
    print(f"{len(articles)} articles in {args.out}")


def cmd_fetch_news_doc(args) -> None:
    commodities = args.commodities.split(",") if args.commodities else ds.COMMODITIES
    articles = ds.fetch_news_doc(args.start, args.end, args.out, args.raw, commodities=commodities, pause=args.pause)
    print(f"{len(articles)} articles in {args.out}")
    print(articles.groupby("commodity").size().to_string())


def cmd_enrich_news(args) -> None:
    if not (args.finbert or args.topics):
        raise SystemExit("Pass --finbert, --topics N, or both.")
    articles = ds.load_articles_csv(args.news)
    if args.finbert:
        articles = ds.add_finbert_sentiment(articles)
    if args.topics:
        articles = ds.add_topics(articles, args.fit_before, n_topics=args.topics)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    articles.to_csv(args.out, index=False)
    print(f"{len(articles)} articles written to {args.out}")


def cmd_news_sql(args) -> None:
    print(ds.gkg_bigquery_sql(args.start, args.end))


def cmd_convert_gkg(args) -> None:
    articles = ds.load_gkg_export(args.export)
    articles.to_csv(args.out, index=False)
    print(f"{len(articles)} articles written to {args.out}")


def cmd_agents_run(args) -> None:
    from .agentic.runner import make_backend, run, select_weeks
    from .agentic.store import DataStore

    out = Path(args.out)
    store = DataStore(args.prices, args.weather, args.news, args.predictions, args.district_prices, args.policy,
                      feature_set=args.feature_set, blind=not args.show_dates, mask_crops=args.mask_crops)
    commodities = [c.strip() for c in args.commodities.split(",") if c.strip()]
    years = [int(y) for y in args.years.split(",") if y.strip()] if args.years else None
    weeks = select_weeks(store, args.splits.split(","), commodities, args.horizon, years, args.only_flagged, args.limit,
                         args.sample, args.seed)
    backend, label = make_backend(args.backend, args.model, out, args.seed, args.offline)
    log.info("agents: %s; systems: %s; %d crop-weeks", label, args.systems, len(weeks))
    budgets = {"specialist": args.specialist_calls, "followup": args.followup_calls,
               "coordinator": args.coordinator_calls, "single": args.single_calls}
    d = run(store, backend, out, weeks, args.horizon, args.systems.split(","), budgets, args.retry_failed)
    (out / "run_config.json").write_text(json.dumps({**vars(args), "backend_label": label}, indent=1, default=str))
    log.info("LLM calls this session: %d new, %d cached, %d failed", getattr(backend, "misses", 0),
             getattr(backend, "hits", 0), getattr(backend, "failures", 0))
    print(f"Decisions: {out / 'decisions.csv'} ({len(d)} rows). Trajectories: {out / 'trajectories.jsonl'}")
    print(f"Next: python -m agri_spike agents-eval --run {out} --predictions {args.predictions}")


def cmd_agents_eval(args) -> None:
    from .agentic.evaluate import evaluate

    run_dir = Path(args.run)
    r = evaluate(str(run_dir / "decisions.csv"), args.predictions, str(run_dir), boot=args.boot)
    if r["skill"]["spike_weeks"].max() == 0:
        log.warning("None of the judged weeks was followed by a spike, so PR-AUC is undefined. Run more weeks.")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(r["skill"].to_string(index=False))
        print()
        print(r["comparisons"].to_string(index=False))
    print(f"\nFull report: {run_dir / 'agent_report.md'}")


def cmd_agents_trace(args) -> None:
    """Print one crop-week's full trajectory: every thought, tool call and observation."""
    path = Path(args.run) / "trajectories.jsonl"
    found = False
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["week"] != args.week or rec["commodity"] != args.commodity or rec["system"] != args.system:
                continue
            found = True
            d = rec["decision"]
            print(f"{rec['commodity']} week {rec['week']} [{rec['system']}]: classifier {d.get('classifier_alert')} -> "
                  f"{d.get('applied_action')} -> {d.get('final_alert')} (risk {d.get('risk_score')})")
            print(f"Rationale: {d.get('rationale')}\n")
            for t in rec["trajectories"]:
                print(f"=== {t['agent']} ({t['llm_calls']} LLM calls{', FAILED' if t['failed'] else ''})")
                for i, s in enumerate(t["steps"], 1):
                    print(f"[{i}] Thought: {s['thought']}")
                    print(f"    Action: {s['action']} {s['action_input']}")
                    if s["observation"]:
                        print(f"    Observation: {s['observation'][:args.chars]}")
                print(f"    Final: {json.dumps(t['final'], ensure_ascii=False)}\n")
    if not found:
        raise SystemExit(f"No trajectory for {args.commodity} {args.week} [{args.system}] in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="agri_spike", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the full pipeline and write a report")
    run.add_argument("--synthetic", action="store_true", help="Use generated data (demonstration only)")
    run.add_argument("--no-signal", action="store_true", help="With --synthetic: remove the planted signal")
    run.add_argument("--prices", help="CEDA/AgMarkNet daily price CSV")
    run.add_argument("--weather", help="Daily weather CSV from fetch-weather")
    run.add_argument("--news", help="Articles CSV from fetch-news or convert-gkg")
    run.add_argument("--reference", help="Reference price CSV for the cross-check: date, commodity, price")
    run.add_argument("--pink-sheet", help="World Bank Pink Sheet file or URL, or 'latest' to look up the current file")
    run.add_argument("--rule", default="either", choices=["threshold", "percentile", "either"])
    run.add_argument("--commodities", default="",
                     help="Comma-separated crops to model, e.g. onion (default: every crop in the price file). "
                          "One crop gives a per-crop model; see scripts/compare_per_crop.py")
    run.add_argument("--start", default=None,
                     help="First study week (default 2015-02-18, the start of GDELT news). Earlier weeks need "
                          "earlier price and weather data; news features are left missing before 2015")
    run.add_argument("--llm", action="store_true", help="Use an LLM for agent reasoning (see --llm-backend)")
    run.add_argument("--llm-backend", default="anthropic", choices=["anthropic", "gemini", "groq", "mistral", "ollama"],
                     help="anthropic: Claude API (paid, needs a key); groq: hosted open models (free tier, "
                          "needs GROQ_API_KEY); ollama: free local model")
    run.add_argument("--llm-model", default=None,
                     help="Model name; defaults to claude-opus-5-5 (anthropic), openai/gpt-oss-120b (groq) "
                          "or qwen2.5:3b (ollama)")
    run.add_argument("--llm-max-calls", type=int, default=200)
    run.add_argument("--llm-offline", action="store_true",
                     help="Use only LLM answers already saved in <out>/llm_cache; make no calls and need no key")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--quick", action="store_true", help="Fewer bootstrap samples and rules")
    run.add_argument("--out", default="outputs/run")
    run.set_defaults(func=cmd_run)

    weather = sub.add_parser("fetch-weather", help="Download Open-Meteo weather for the producing regions")
    weather.add_argument("--start", default="2005-01-01")
    weather.add_argument("--end", default=str((pd.Timestamp.today() - pd.Timedelta(days=7)).date()))
    weather.add_argument("--out", default="data/weather_daily.csv")
    weather.set_defaults(func=cmd_fetch_weather)

    news = sub.add_parser("fetch-news", help="Download a time sample of raw GDELT GKG files")
    news.add_argument("--start", default="2015-02-18")
    news.add_argument("--end", default=str(pd.Timestamp.today().date()))
    news.add_argument("--every-hours", type=int, default=6)
    news.add_argument("--out", default="data/gkg_articles.csv")
    news.set_defaults(func=cmd_fetch_news)

    doc = sub.add_parser("fetch-news-doc",
                         help="Download weekly headlines and daily tone from the free GDELT DOC API (2017 on)")
    doc.add_argument("--start", default=ds.DOC_START)
    doc.add_argument("--end", default=str(pd.Timestamp.today().date()))
    doc.add_argument("--commodities", default="", help="Comma-separated, e.g. onion,wheat (default: all)")
    doc.add_argument("--pause", type=float, default=15.0, help="Seconds between requests (GDELT asks for 5+; 15 avoids its throttle)")
    doc.add_argument("--raw", default="data/doc_raw", help="Folder for the saved raw responses")
    doc.add_argument("--out", default="data/doc_articles.csv")
    doc.set_defaults(func=cmd_fetch_news_doc)

    enrich = sub.add_parser("enrich-news", help="Add FinBERT sentiment and BERTopic topics to an articles CSV")
    enrich.add_argument("--news", default="data/gkg_articles.csv")
    enrich.add_argument("--finbert", action="store_true")
    enrich.add_argument("--topics", type=int, default=0, help="Number of topics; 0 skips BERTopic")
    enrich.add_argument("--fit-before", default="2023-01-01", help="Fit topics only on titles before this date")
    enrich.add_argument("--out", default="data/gkg_articles_enriched.csv")
    enrich.set_defaults(func=cmd_enrich_news)

    sql = sub.add_parser("news-sql", help="Print the BigQuery query for the full GDELT GKG")
    sql.add_argument("--start", default="2015-02-18")
    sql.add_argument("--end", default=str(pd.Timestamp.today().date()))
    sql.set_defaults(func=cmd_news_sql)

    convert = sub.add_parser("convert-gkg", help="Turn a BigQuery export into the articles CSV")
    convert.add_argument("export")
    convert.add_argument("--out", default="data/gkg_articles.csv")
    convert.set_defaults(func=cmd_convert_gkg)

    ag = sub.add_parser("agents-run", help="Run the tool-using multi-agent system (and single-agent baseline)")
    ag.add_argument("--prices", required=True)
    ag.add_argument("--weather")
    ag.add_argument("--news")
    ag.add_argument("--predictions", required=True, help="predictions.csv from a pipeline run (the classifier the agents act on)")
    ag.add_argument("--feature-set", default="price_weather", help="Which classifier in the predictions file")
    ag.add_argument("--district-prices", default="data/district_prices.csv")
    ag.add_argument("--policy", default="agent_data/policy_notices.csv")
    ag.add_argument("--backend", default="gemini", choices=["gemini", "groq", "mistral", "anthropic", "ollama", "scripted"])
    ag.add_argument("--model", default=None)
    ag.add_argument("--offline", action="store_true", help="Replay cached answers only; no calls, no key")
    ag.add_argument("--systems", default="multi,single")
    ag.add_argument("--splits", default="test")
    ag.add_argument("--years", default="", help="e.g. 2024,2025 (default: all years in the splits)")
    ag.add_argument("--commodities", default="onion,potato")
    ag.add_argument("--horizon", type=int, default=4)
    ag.add_argument("--only-flagged", action="store_true", help="Skip weeks the classifier graded LOW")
    ag.add_argument("--limit", type=int, default=0, help="First N crop-weeks only (0 = all)")
    ag.add_argument("--sample", type=int, default=0, help="Seeded random sample of N crop-weeks (0 = all)")
    ag.add_argument("--specialist-calls", type=int, default=3, help="Tool budget per specialist")
    ag.add_argument("--coordinator-calls", type=int, default=2, help="Follow-up questions the coordinator may ask")
    ag.add_argument("--followup-calls", type=int, default=2, help="Tool budget per follow-up answer")
    ag.add_argument("--single-calls", type=int, default=9, help="Tool budget of the single agent")
    ag.add_argument("--show-dates", action="store_true", help="Show real dates to agents (default: withheld)")
    ag.add_argument("--mask-crops", action="store_true",
                    help="Hide crop names in headlines and notices (memorisation ablation)")
    ag.add_argument("--retry-failed", action="store_true", help="Rerun crop-weeks whose agents failed")
    ag.add_argument("--seed", type=int, default=42)
    ag.add_argument("--out", default="outputs/agents")
    ag.set_defaults(func=cmd_agents_run)

    ev = sub.add_parser("agents-eval", help="Score an agents-run against the classifier on the same weeks")
    ev.add_argument("--run", required=True, help="The --out folder of agents-run")
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--boot", type=int, default=1000)
    ev.set_defaults(func=cmd_agents_eval)

    tr = sub.add_parser("agents-trace", help="Print one crop-week's trajectory (thoughts, tool calls, observations)")
    tr.add_argument("--run", required=True)
    tr.add_argument("--week", required=True, help="Sunday that closes the week, e.g. 2024-05-19")
    tr.add_argument("--commodity", required=True)
    tr.add_argument("--system", default="multi", choices=["multi", "single"])
    tr.add_argument("--chars", type=int, default=400, help="Characters of each observation to print")
    tr.set_defaults(func=cmd_agents_trace)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
