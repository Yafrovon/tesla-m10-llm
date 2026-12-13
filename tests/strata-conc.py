#!/usr/bin/env python3
"""Concurrency throughput against an OpenAI-compatible endpoint (stdlib only), for the Strata A/B program.

    strata-conc.py --url http://127.0.0.1:8082 --levels 1,4 --prompts DIR --out conc.json [--max-tokens 256] [--rounds 2]

For every level c: c requests are sent at the same moment (one thread each, distinct prompts, temperature 0, seed 42, reasoning off,
max_tokens N) and the wave is timed from the first send to the last reply. Reported per level, as the mean over the rounds:
  agg_tps      total generated tokens / wave wall time            (the throughput figure)
  per_req_tps  mean of each request's own generated tokens / its own wall time
  engine_tps   mean of the engine's own decode rate per request (timings.predicted_per_second), prompt read excluded
  wall_s, tokens, ok (every reply non-empty and at its token limit or a natural stop)
Round 1 of a level reads the prompts cold, later rounds find them cached (the prompts are ~60 tokens, so this is small either way).
With --sql8k, one more wave at the highest level sends that many 8K-token SQL prompts (each with a distinct first line so none is a
cache hit of another) and reports the wall time to finish all of them: prompt reads are admitted one at a time by the engine.
"""
import argparse, json, statistics, threading, time, urllib.error, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8082")
ap.add_argument("--model", default="homeai")
ap.add_argument("--levels", default="1,4")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--prompts", default="")
ap.add_argument("--sql8k", action="store_true")
ap.add_argument("--long-file", default="", help="a long prompt file in --prompts (e.g. long_sql.txt, ~63K tokens): the long-context wave")
ap.add_argument("--long-n", type=int, default=2, help="conversations in the long-context wave")
ap.add_argument("--out", required=True)
a = ap.parse_args()

TASKS = [
    "Write a Python function that parses an ISO 8601 duration string such as P3DT4H5M into a datetime.timedelta, with error handling and a few doctest examples.",
    "Write a TypeScript class implementing an LRU cache with get, set and delete, generic over key and value types, with comments explaining each method.",
    "Write a Go function that merges overlapping integer intervals and returns them sorted, then explain its time complexity in a short paragraph.",
    "Write a Rust function that counts word frequencies in a string and returns the ten most common words, with a unit test module.",
    "Write a Bash script that finds the twenty largest files under a directory given as its first argument and prints their sizes in human-readable form, with comments.",
    "Write a SQL schema for a small library system (books, members, loans) in SQLite, then three example queries with a sentence about each.",
    "Write a C function that reverses a singly linked list in place, with the struct definition, and a main function that tests it.",
    "Write a Java method that validates a Sudoku board given as a 9x9 int array and returns which rule is broken first, with Javadoc.",
]


def post(body, timeout=3600):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        return {"error": f"{e.code} {e.read().decode(errors='replace')[:500]}"}
    except Exception as e:   # noqa: BLE001 - a failed request is a result
        return {"error": repr(e)[:500]}


def wave(prompts, n_tokens, history=None):
    res = [None] * len(prompts)
    gate = threading.Barrier(len(prompts))

    def one(i):
        body = {"model": a.model, "messages": (history[i] if history else []) + [{"role": "user", "content": prompts[i]}], "temperature": 0, "seed": 42, "max_tokens": n_tokens,
                "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
        gate.wait()
        t0 = time.monotonic()
        v = post(body)
        t1 = time.monotonic()
        if "error" in v:
            res[i] = {"error": v["error"], "t0": t0, "t1": t1}
            return
        m = v["choices"][0]
        res[i] = {"t0": t0, "t1": t1, "tokens": (v.get("usage") or {}).get("completion_tokens") or 0, "prompt_tokens": (v.get("usage") or {}).get("prompt_tokens") or 0,
                  "engine_tps": (v.get("timings") or {}).get("predicted_per_second"), "prompt_tps": (v.get("timings") or {}).get("prompt_per_second"),
                  "stop": m.get("finish_reason"), "chars": len((m.get("message") or {}).get("content") or ""),
                  "content": (m.get("message") or {}).get("content") or "", "cached": (((v.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")),
                  "prompt_ms": (v.get("timings") or {}).get("prompt_ms")}

    th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in th: t.start()
    for t in th: t.join()
    ok = [r for r in res if r and "error" not in r]
    wall = max(r["t1"] for r in res) - min(r["t0"] for r in res)
    tokens = sum(r["tokens"] for r in ok)
    eng = [r["engine_tps"] for r in ok if r.get("engine_tps")]
    return {"n": len(prompts), "wall_s": round(wall, 3), "tokens": tokens, "agg_tps": round(tokens / wall, 2) if wall > 0 else None,
            "per_req_tps": round(statistics.mean(r["tokens"] / (r["t1"] - r["t0"]) for r in ok), 2) if ok else None,
            "engine_tps": round(statistics.mean(eng), 2) if eng else None,
            "prompt_tokens": sum(r["prompt_tokens"] for r in ok),
            "ok": len(ok) == len(prompts) and all(r["chars"] > 0 and r["stop"] in ("length", "stop") for r in ok),
            "errors": [r["error"] for r in res if r and "error" in r][:3],
            "each": [{k: (round(r[k], 2) if isinstance(r.get(k), float) else r.get(k)) for k in ("tokens", "prompt_tokens", "engine_tps", "prompt_tps", "cached", "stop")} | {"wall_s": round(r["t1"] - r["t0"], 2)} if "error" not in r else {"error": r["error"][:200]} for r in res],
            "_contents": [r.get("content", "") if r else "" for r in res]}


out = {"max_tokens": a.max_tokens, "levels": {}}
levels = [int(x) for x in a.levels.split(",") if x]
for c in levels:
    rounds = [wave([TASKS[i % len(TASKS)] + ("" if i < len(TASKS) else f" (variant {i})") for i in range(c)], a.max_tokens) for _ in range(a.rounds)]
    good = [r for r in rounds if r["ok"]]
    mean = lambda k: round(statistics.mean(r[k] for r in good if r.get(k) is not None), 2) if good and any(r.get(k) is not None for r in good) else None
    out["levels"][str(c)] = {"agg_tps": mean("agg_tps"), "per_req_tps": mean("per_req_tps"), "engine_tps": mean("engine_tps"), "wall_s": mean("wall_s"),
                             "tokens": mean("tokens"), "ok": len(good) == len(rounds), "rounds": rounds}
    print(f"level {c}: agg {out['levels'][str(c)]['agg_tps']} tok/s, per request {out['levels'][str(c)]['per_req_tps']}, engine {out['levels'][str(c)]['engine_tps']}, ok {out['levels'][str(c)]['ok']}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
if a.sql8k and a.prompts:
    sql = (Path(a.prompts) / "medium_sql.txt").read_text(encoding="utf-8")
    c = max(levels)
    w = wave([f"Request tag {i + 1}.\n\n{sql}" for i in range(c)], 200)
    w["all_tokens_per_s"] = round((w["tokens"] + w["prompt_tokens"]) / w["wall_s"], 1) if w["wall_s"] else None
    out["sql8k_wave"] = w
    print(f"8K SQL wave x{c}: {w['wall_s']} s for {w['prompt_tokens']} prompt + {w['tokens']} generated tokens, ok {w['ok']}", flush=True)
Path(a.out).write_text(json.dumps(out, indent=1))
# The long-context wave: --long-n conversations, each with its own copy of a long prompt (a distinct first line so no copy is a cache hit of another),
# sent at the same moment, 256 new tokens each; then one follow-up turn on every conversation, again at the same moment (their prompts should be
# cached per conversation). Reports per conversation: prompt tokens, prompt read tok/s, decode tok/s, wall; for the follow-up: cached tokens and wall.
if a.long_file and a.prompts:
    text = (Path(a.prompts) / a.long_file).read_text(encoding="utf-8")
    first = [f"Conversation tag {i + 1}." + chr(10) * 2 + text for i in range(a.long_n)]
    w1 = wave(first, 256)
    hist = [[{"role": "user", "content": first[i]}, {"role": "assistant", "content": w1["_contents"][i]}] for i in range(a.long_n)]
    w2 = wave(["Now explain in three sentences what the query you wrote does."] * a.long_n, 128, history=hist) if w1["ok"] else None
    for w in (w1, w2):
        if w: w.pop("_contents", None)
    out["long_wave"] = {"file": a.long_file, "n": a.long_n, "first": w1, "follow_up": w2}
    print(f"long wave x{a.long_n} ({a.long_file}): {w1['wall_s']} s, each {w1['each']}; follow-up {w2 and w2['wall_s']} s, each {w2 and w2['each']}", flush=True)
for v in out["levels"].values():
    for r in v["rounds"]: r.pop("_contents", None)
if out.get("sql8k_wave"): out["sql8k_wave"].pop("_contents", None)
Path(a.out).write_text(json.dumps(out, indent=1))
