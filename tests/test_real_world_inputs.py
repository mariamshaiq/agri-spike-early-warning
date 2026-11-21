"""Checks using real-world text and formats, including the real Anthropic SDK offline."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pandas as pd
import pytest

from agri_spike import agents, data_sources as ds, features as ft, llm


def _gkg(title, url="https://x.in/a", themes="", tone="-3.5,1,2"):
    return {"SourceCommonName": "x.in", "DocumentIdentifier": url, "V2Themes": themes,
            "V2Locations": "1#India#IN#IN##", "V2Tone": tone, "DATE": "20231208120000",
            "Extras": f"<PAGE_TITLE>{title}</PAGE_TITLE>"}


# Headlines below are from the real GDELT files for 8 December 2023.
@pytest.mark.parametrize("title", [
    "onion prices: Govt bans onion exports till March 31, 2024 due to price surge",
    "India prohibits onion exports till March 2024",
    "First it was wheat, then rice, now onions are on India's restricted export list",
])
def test_real_export_ban_headlines_are_tagged(title):
    out = ds.articles_from_gkg(pd.DataFrame([_gkg(title)]))
    assert not out.empty and out["event_export_ban"].eq(1).all()


@pytest.mark.parametrize("title", [
    "India allows Non-Basmati rice exports to another 5 countries",
    "India lifts ban rice export to seven countries including Cameroon",
    "Urban onion export market grows",
])
def test_non_ban_export_stories_are_not_tagged(title):
    out = ds.articles_from_gkg(pd.DataFrame([_gkg(title)]))
    assert out["event_export_ban"].eq(0).all()


def test_themes_do_not_set_event_flags():
    out = ds.articles_from_gkg(pd.DataFrame([
        _gkg("Scientists develop wheat variety with higher crop yield", themes="ARMEDCONFLICT;NATURAL_DISASTER_FLOOD;")]))
    assert out["event_conflict"].eq(0).all() and out["event_flood"].eq(0).all()


def test_ceda_portal_field_names_are_recognised(tmp_path):
    path = tmp_path / "ceda.csv"
    pd.DataFrame({"t": ["2024-01-01", "2024-01-02"], "commodity_name": ["Onion", "Onion"],
                  "state_name": ["Maharashtra"] * 2, "district_name": ["Nashik"] * 2,
                  "p_modal": [2000, 2100], "p_min": [1800, 1900], "p_max": [2200, 2300], "qty": [50, 60]}).to_csv(path, index=False)
    out = ds.load_prices_csv(path)
    assert len(out) == 2 and out["market"].iloc[0] == "Maharashtra/Nashik"
    assert out["arrivals"].tolist() == [50, 60] and out["modal_price"].tolist() == [2000, 2100]


def test_agmarknet_response_is_parsed(monkeypatch):
    """Uses the OGD field names and day-first dates. Not a substitute for a live call."""
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"records": [{"state": "Maharashtra", "district": "Nashik", "market": "Lasalgaon", "commodity": "Onion",
                                 "variety": "Red", "grade": "FAQ", "arrival_date": "13/03/2026", "min_price": "1000",
                                 "max_price": "1500", "modal_price": "1300"}]}
    captured = {}

    def fake_get(url, params, timeout):
        captured.update(params)
        return Response()
    monkeypatch.setattr(ds.requests, "get", fake_get)
    out = ds.fetch_agmarknet_live("key", "onion")
    assert captured["filters[commodity]"] == "Onion"
    assert out["date"].iloc[0] == pd.Timestamp("2026-03-13") and out["modal_price"].iloc[0] == 1300


def test_bigquery_regexes_find_the_right_rows():
    """Runs the query's patterns here. Confirms the patterns, not the query on BigQuery."""
    sql = ds.gkg_bigquery_sql("2023-01-01", "2023-12-31")
    patterns = re.findall(r"r'([^']+)'", sql)
    assert len(patterns) == 4 and "TIMESTAMP('2023-12-31')" in sql
    _, india, url, title = (re.compile(p) for p in patterns)
    assert india.search("1#India#IN#IN##21#78#IN#") and india.search("4#Delhi, India#IN#IN07#28.6#77.2#-2106102#")
    assert not india.search("2#Indiana, United States#US#USIN##39.8#-86.2#IN#")  # Indiana's feature id is IN
    assert url.search("https://x.in/onion-prices-rise") and url.search("https://x.in/news/wheat")
    assert not url.search("https://x.in/price-of-gold") and not url.search("https://x.in/enterprise")
    assert title.search("<page_title>govt bans onion exports</page_title>")
    assert title.search("<page_title>wheat crop hit</page_title>")
    assert not title.search("<page_title>gold price up</page_title><x>rice</x>")


def test_gkg_export_roundtrip(tmp_path):
    path = tmp_path / "export.csv"
    pd.DataFrame([_gkg("India prohibits onion exports till March 2024")]).to_csv(path, index=False)
    out = ds.load_gkg_export(path)
    assert out["commodity"].tolist() == ["onion"] and out["event_export_ban"].iloc[0] == 1


def test_topics_become_zero_filled_features():
    articles = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-09"]), "commodity": "onion", "source": ["a", "b", "c"],
        "tone": [1.0, 2.0, 3.0], "title": ["x", "y", "z"], "topic": [0, 1, -1],
        **{f"event_{e}": 0 for e in ds.EVENTS}})
    news = ds.weekly_news(articles)
    assert {"topic_0", "topic_1"} <= set(news.columns) and "topic_-1" not in news.columns
    assert news.iloc[0]["topic_0"] == pytest.approx(0.5)
    weekly = pd.DataFrame({"week": pd.date_range("2024-01-07", periods=4, freq="W-SUN"), "commodity": "onion",
                           "price": [10.0, 11.0, 12.0, 13.0], "n_mandis": 1, "n_records": 1, "arrival_share": 1.0,
                           "forward_filled": False, "long_gap": False})
    frame = ft.build_features(weekly, None, news)
    assert frame["topic_0"].iloc[-1] == 0
    assert "topic_0" in ft.feature_sets(frame)["no_agent"]


def test_topics_refuse_a_too_small_corpus():
    pytest.importorskip("bertopic")
    articles = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"]), "title": ["only one"]})
    with pytest.raises(ValueError, match="usable titles"):
        ds.add_topics(articles, "2023-01-01")


# --- the real SDK against a local stand-in server -----------------------------

class _Stub(BaseHTTPRequestHandler):
    reply = None
    requests_seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.requests_seen.append({"path": self.path, "beta": self.headers.get("anthropic-beta"), "body": body})
        data = json.dumps(_Stub.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub_api(monkeypatch):
    pytest.importorskip("anthropic")
    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Stub.requests_seen = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield _Stub
    server.shutdown()


def _message(text, stop_reason="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}], "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_backend_through_real_sdk(stub_api):
    verdict = {"risk_score": 0.8, "confidence": 0.5, "rationale": "two sources agree", "discounted_claims": []}
    stub_api.reply = _message(json.dumps(verdict))
    backend = llm.AnthropicBackend()
    assert backend.complete_json("sys", "user", llm.VERDICT_SCHEMA) == verdict

    sent = stub_api.requests_seen[0]
    assert sent["path"].startswith("/v1/messages")
    assert "server-side-fallback-2026-07-01" in sent["beta"]
    assert sent["body"]["model"] == "claude-opus-5-5" and sent["body"]["fallbacks"] == "default"
    assert sent["body"]["output_config"]["format"]["schema"] == llm.VERDICT_SCHEMA
    assert sent["body"]["system"] == "sys"


def test_agents_end_to_end_through_real_sdk(stub_api, tmp_path):
    stub_api.reply = _message(json.dumps({"risk_score": 0.9, "confidence": 1, "rationale": "drought confirmed by rain data",
                                          "discounted_claims": []}))
    row = {"commodity": "onion", "week": pd.Timestamp("2024-06-02"), "ret_4w": 0.0, "ret_4w_z": 0.0, "vol_4_z": 0.0,
           "rain_anom_4w_z": -3.0, "tmax_anom_z": 2.0, "article_count": 5, "tone_z": -1.0, "article_surge": 1.0,
           "headlines": "Drought hits onion crop", **{f"event_{e}_sources": 0 for e in ds.EVENTS}, "event_drought_sources": 2}
    backend = llm.CachedBackend(llm.AnthropicBackend(), tmp_path)
    out = agents.build_agent_features(pd.DataFrame([row]), backend, max_calls=2)
    assert out["llm_used"].iloc[0] and out["agent_risk"].iloc[0] == 0.9
    assert "rain data" in out["rationale"].iloc[0]
    assert len(stub_api.requests_seen) == 2
    agents.build_agent_features(pd.DataFrame([row]), backend, max_calls=2)
    assert len(stub_api.requests_seen) == 2 and backend.hits == 2  # replayed from cache
    user_text = stub_api.requests_seen[0]["body"]["messages"][0]["content"]
    assert "2024" not in user_text and "Drought hits onion crop" in user_text


def test_refusal_through_real_sdk_falls_back_to_rules(stub_api):
    stub_api.reply = _message("", stop_reason="refusal")
    assert llm.AnthropicBackend().complete_json("s", "u", llm.VERDICT_SCHEMA) is None


# --- Ollama backend against a local stand-in server ---------------------------

class _OllamaStub(BaseHTTPRequestHandler):
    reply = None
    status = 200
    seen: list = []

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"version": "0.0.0-test"})

    def do_POST(self):
        _OllamaStub.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self._send(_OllamaStub.status, _OllamaStub.reply)

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama_stub():
    server = HTTPServer(("127.0.0.1", 0), _OllamaStub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _OllamaStub.seen, _OllamaStub.status = [], 200
    yield _OllamaStub, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _ollama_reply(content):
    return {"model": "qwen2.5:3b", "message": {"role": "assistant", "content": content}, "done": True}


def test_ollama_backend_sends_schema_and_parses(ollama_stub):
    stub, url = ollama_stub
    stub.reply = _ollama_reply(json.dumps({"risk_score": 1.4, "confidence": "0.5", "rationale": "dry spell",
                                           "discounted_claims": None}))
    out = llm.OllamaBackend(url=url).complete_json("sys", "user", llm.VERDICT_SCHEMA)
    assert out == {"risk_score": 1.0, "confidence": 0.5, "rationale": "dry spell", "discounted_claims": []}
    sent = stub.seen[0]
    assert sent["format"] == llm.VERDICT_SCHEMA and sent["stream"] is False
    assert sent["options"]["temperature"] == 0 and sent["messages"][0] == {"role": "system", "content": "sys"}


@pytest.mark.parametrize("content", ["not json", json.dumps({"risk_score": 0.3}),
                                     json.dumps({"risk_score": "high", "confidence": 1, "rationale": "x",
                                                 "discounted_claims": []})])
def test_ollama_bad_answers_fall_back_to_rules(ollama_stub, content):
    stub, url = ollama_stub
    stub.reply = _ollama_reply(content)
    assert llm.OllamaBackend(url=url).complete_json("s", "u", llm.VERDICT_SCHEMA) is None


def test_ollama_missing_model_stops_the_run(ollama_stub):
    stub, url = ollama_stub
    stub.status, stub.reply = 404, {"error": "model not found"}
    with pytest.raises(RuntimeError, match="ollama pull"):
        llm.OllamaBackend(url=url).complete_json("s", "u", llm.VERDICT_SCHEMA)


def test_ollama_not_running_gives_clear_error():
    with pytest.raises(RuntimeError, match="not reachable"):
        llm.OllamaBackend(url="http://127.0.0.1:9")


# ---- GDELT DOC API route (free alternative to BigQuery) ----

def _doc_item(title, url="https://economictimes.indiatimes.com/a", date="20231208T091500Z"):
    return {"url": url, "title": title, "seendate": date, "domain": "economictimes.indiatimes.com"}


def test_doc_articles_use_the_gkg_title_rules():
    items = [
        _doc_item("Govt bans onion exports till March 31 as prices surge", url="https://x.in/1"),
        _doc_item("How to make onion soup at home", url="https://x.in/2"),           # recipe: no supply word
        _doc_item("India lifts ban on onion exports", url="https://x.in/3"),         # easing, not a ban
        _doc_item("Govt bans onion exports till March 31 as prices surge", url="https://x.in/1"),  # duplicate
        _doc_item("Buy Red Onion from Nashik at Wholesale Price of Rs 30/Kg", url="https://x.in/4"),
    ]
    out = ds.articles_from_doc(items, "onion", {"20231208": -2.5})
    assert list(out["url"]) == ["https://x.in/1", "https://x.in/3"]
    assert list(out["event_export_ban"]) == [1, 0]
    assert out["tone"].eq(-2.5).all() and out["date"].eq(pd.Timestamp("2023-12-08")).all()


def test_doc_fetch_retries_caches_and_feeds_weekly_news(monkeypatch, tmp_path):
    calls = []

    class Reply:
        def __init__(self, text, ok=True):
            self.text, self.ok = text, ok

    def fake_get(url, params, headers, timeout):
        calls.append(params["mode"])
        if len(calls) == 1:
            return Reply("Please limit requests to one every 5 seconds")
        if params["mode"] == "timelinetone":
            return Reply(json.dumps({"timeline": [{"data": [{"date": "20231208T000000Z", "value": -1.5}]}]}))
        return Reply(json.dumps({"articles": [_doc_item("Onion prices soar after export ban")]}))

    monkeypatch.setattr(ds.requests, "get", fake_get)
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    args = ("2023-12-04", "2023-12-10", tmp_path / "a.csv", tmp_path / "raw")
    out = ds.fetch_news_doc(*args, commodities=("onion",), pause=0)
    assert calls == ["timelinetone", "timelinetone", "artlist"]  # first reply was the rate-limit text
    assert len(out) == 1 and out["tone"].iloc[0] == -1.5 and out["event_export_ban"].iloc[0] == 1

    ds.fetch_news_doc(*args, commodities=("onion",), pause=0)  # second run reads the saved responses
    assert len(calls) == 3

    weekly = ds.weekly_news(ds.load_articles_csv(tmp_path / "a.csv"))
    assert weekly["article_count"].iloc[0] == 1 and "Onion prices soar" in weekly["headlines"].iloc[0]


def test_india_filter_ignores_indiana_and_decodes_titles():
    rows = [_gkg("Wheat harvest underway in Indiana"), _gkg("&#x92A;&#x94D;&#x92F;&#x93E;&#x91C; prices", url="https://x.in/onion-price"),
            _gkg("Rice Protein Market Size to Reach USD 436 Million by 2030")]
    rows[0]["V2Locations"] = "2#Indiana, United States#US#USIN##39.8#-86.2#IN#"
    out = ds.articles_from_gkg(pd.DataFrame(rows))
    assert out["title"].tolist() == ["प्याज prices"]  # Hindi decoded; Indiana and press release dropped
    marked = dict(_gkg("Govt bans onion exports"), V2Locations=ds.INDIA_FILTERED)
    assert len(ds.articles_from_gkg(pd.DataFrame([marked]))) == 1  # rows pre-filtered in BigQuery


# ---- Groq backend (hosted open models) ----

class _GroqReply:
    def __init__(self, status, payload, headers=None):
        self.status_code, self._payload, self.headers = status, payload, headers or {}
        self.ok, self.text = status < 400, json.dumps(payload)

    def json(self):
        return self._payload


def _groq_ok(content):
    return _GroqReply(200, {"choices": [{"message": {"role": "assistant", "content": content}}]})


def test_groq_backend_sends_strict_schema_and_waits_out_rate_limits(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    sent, replies = [], [_GroqReply(429, {"error": "rate limit: tokens per minute"}, {"retry-after": "2"}),
                         _groq_ok(json.dumps({"risk_score": 0.7, "confidence": 0.6, "rationale": "ban reported",
                                              "discounted_claims": []}))]
    import requests
    monkeypatch.setattr(requests, "post", lambda url, json, headers, timeout: sent.append((json, headers)) or replies.pop(0))
    import time
    monkeypatch.setattr(time, "sleep", lambda s: None)
    out = llm.GroqBackend().complete_json("sys", "user", llm.VERDICT_SCHEMA)
    assert out["risk_score"] == 0.7 and len(sent) == 2
    body, headers = sent[0]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"] == llm.VERDICT_SCHEMA
    assert body["model"] == "openai/gpt-oss-120b" and body["temperature"] == 0
    assert headers["Authorization"] == "Bearer test-key"


def test_groq_needs_a_key_and_stops_at_the_daily_limit(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.GroqBackend()
    monkeypatch.setenv("GROQ_API_KEY", "k")
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: _GroqReply(429, {"error": "Limit tokens per day (TPD)"}))
    with pytest.raises(RuntimeError, match="usage limit"):
        llm.GroqBackend().complete_json("s", "u", llm.VERDICT_SCHEMA)


def test_gemini_backend_uses_native_api_and_stops_at_the_daily_quota(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm.GeminiBackend()
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    verdict = {"risk_score": 0.4, "confidence": 0.7, "rationale": "two sources", "discounted_claims": []}
    ok = _GroqReply(200, {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": json.dumps(verdict)}]}}]})
    minute = _GroqReply(429, {"error": {"status": "RESOURCE_EXHAUSTED", "details": [
        {"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}, {"retryDelay": "7s"}]}})
    sent, sleeps, replies = [], [], [minute, ok]
    import requests
    import time
    monkeypatch.setattr(requests, "post", lambda url, json, headers, timeout: sent.append((url, json, headers))
                        or replies.pop(0))
    monkeypatch.setattr(time, "sleep", sleeps.append)
    out = llm.GeminiBackend().complete_json("sys", "user", llm.VERDICT_SCHEMA)
    assert out["risk_score"] == 0.4 and len(sent) == 2
    url, body, headers = sent[0]
    assert url.endswith("/models/gemini-3.1-flash-lite:generateContent")
    assert headers["x-goog-api-key"] == "gk" and "Authorization" not in headers
    assert body["generationConfig"]["responseJsonSchema"] == llm.VERDICT_SCHEMA
    assert body["generationConfig"]["temperature"] == 0 and body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert 8.0 in sleeps  # waited the server's retryDelay (7 s) plus 1
    day = _GroqReply(429, {"error": {"details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})
    monkeypatch.setattr(requests, "post", lambda *a, **k: day)
    with pytest.raises(RuntimeError, match="usage limit"):
        llm.GeminiBackend().complete_json("s", "u", llm.VERDICT_SCHEMA)


def test_unreadable_answer_retries_with_next_seed_and_busy_service_is_waited_out(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    good = {"risk_score": 0.3, "confidence": 0.6, "rationale": "ok", "discounted_claims": []}
    gem = lambda text: _GroqReply(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})
    busy = _GroqReply(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
    replies = [busy, gem('{"rationale": "cut off \\u12'), gem(json.dumps(good))]
    seeds = []
    import requests
    import time
    monkeypatch.setattr(requests, "post", lambda url, json, headers, timeout:
                        seeds.append(json["generationConfig"]["seed"]) or replies.pop(0))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    backend = llm.GeminiBackend()
    assert backend.complete_json("s", "u", llm.VERDICT_SCHEMA)["risk_score"] == 0.3
    assert seeds == [42, 42, 43]  # busy -> same seed again; unreadable -> next seed
    assert backend.seed == 42     # the seed is restored for the next week
    # Still unreadable with the next seed: give up on this week (it falls back to the rules).
    monkeypatch.setattr(requests, "post", lambda *a, **k: gem('{"rationale": "broken'))
    assert backend.complete_json("s", "u", llm.VERDICT_SCHEMA) is None


def test_mistral_backend_spaces_calls_and_sends_its_own_parameters(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY"):
        llm.MistralBackend()
    monkeypatch.setenv("MISTRAL_API_KEY", " mk ")
    verdict = json.dumps({"risk_score": 0.2, "confidence": 0.5, "rationale": "no shortage", "discounted_claims": []})
    sent, sleeps = [], []
    import requests
    import time
    monkeypatch.setattr(requests, "post", lambda url, json, headers, timeout: sent.append((url, json, headers))
                        or _groq_ok(verdict))
    monkeypatch.setattr(time, "sleep", sleeps.append)
    backend = llm.MistralBackend()
    assert backend.complete_json("s", "u", llm.VERDICT_SCHEMA)["risk_score"] == 0.2
    assert backend.complete_json("s", "u", llm.VERDICT_SCHEMA)["risk_score"] == 0.2
    url, body, headers = sent[0]
    assert url == llm.MISTRAL_URL and headers["Authorization"] == "Bearer mk"
    assert body["model"] == "mistral-large-latest" and body["random_seed"] == 42
    assert "seed" not in body and "reasoning_effort" not in body and "include_reasoning" not in body
    assert body["response_format"]["json_schema"]["strict"] is True
    assert sleeps and max(sleeps) > 25  # second call waits to stay under 2 requests a minute
    monkeypatch.setattr(requests, "post", lambda *a, **k: _GroqReply(429, {"message": "Monthly quota exceeded"}))
    with pytest.raises(RuntimeError, match="usage limit"):
        backend.complete_json("s", "u", llm.VERDICT_SCHEMA)
