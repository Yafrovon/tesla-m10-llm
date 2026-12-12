#!/usr/bin/env python3
"""The laptop study's workload against any OpenAI-compatible endpoint (stdlib only).

Same requests as the RTX A2000 Strata runs (LLM Documentation/Source Material/work/strata4_test.py):
temperature 0, seed 42, reasoning off except the two-turn tool test (High). The SQL answers are run
against the ten SQLite cases of score_research64.py, which must sit next to the prompts.

    strata-bench.py --url http://127.0.0.1:5300 --model homeai --prompts DIR --oracle score_research64.py \
        --out results.json [--long long_sql_200k.txt] [cases ...]

Cases, in order: short_python short_typescript medium_sql long_sql follow extended tool
"""
import argparse, json, re, time, urllib.error, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:5300")
ap.add_argument("--model", default="homeai")
ap.add_argument("--prompts", required=True)
ap.add_argument("--oracle", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--long", default="long_sql.txt", help="the long SQL prompt file (long_sql_200k.txt for the 200K run)")
ap.add_argument("cases", nargs="*")
a = ap.parse_args()
ALL = ["short_python", "short_typescript", "medium_sql", "long_sql", "follow", "extended", "tool"]
prompts = Path(a.prompts)
text = lambda name: (prompts / name).read_text(encoding="utf-8")
out = Path(a.out)
row = json.loads(out.read_text()) if out.exists() else {}


def post(body, timeout=3600):
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code} {e.read().decode(errors='replace')[:1000]}") from e


def measure(messages, n, effort="off", tools=None):
    body = {"model": a.model, "messages": messages, "temperature": 0, "seed": 42, "max_tokens": n,
            "reasoning_effort": effort, "chat_template_kwargs": {"enable_thinking": effort != "off"}}
    if tools:
        body["tools"] = tools
    start = time.monotonic()
    v = post(body)
    m = v["choices"][0]
    return {"wall": round(time.monotonic() - start, 3), "timings": v.get("timings", {}), "message": m["message"],
            "stop": m.get("finish_reason"), "usage": v.get("usage", {})}


def sql_checks(answer):
    match = re.search(r"```(?:sql|sqlite)?\s*\n(.*?)```", answer, re.S | re.I)
    query = match[1].strip() if match else answer.strip()
    oracle = {"__file__": a.oracle}
    src = Path(a.oracle).read_text().split("\nreport = []\n", 1)[0]
    exec(compile(src, a.oracle, "exec"), oracle)
    return {k: oracle["check"](query, v) for k, v in oracle["cases"].items()}


TOOL = {"type": "function", "function": {"name": "read_file", "description": "Return the contents of a project file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}}


def tool_trial():
    archive = "\n".join(f"Archived task {i:03}: worker {i % 11} finished component {(i * 17) % 123}." for i in range(500))
    messages = [{"role": "system", "content": "You are a local coding assistant. Inspect project files with the available tool. Keep final answers concise."},
                {"role": "user", "content": archive + "\nRead config/retry.json using the tool. If an operation starts at t=0 and fails immediately each time, at what elapsed millisecond does the fourth attempt start? Reply with only the integer."}]
    first = measure(messages, 1536, "high", [TOOL])
    calls = first["message"].get("tool_calls") or []
    correct = False
    if len(calls) == 1 and calls[0]["function"]["name"] == "read_file":
        try:
            correct = json.loads(calls[0]["function"]["arguments"]) == {"path": "config/retry.json"}
        except ValueError:
            pass
    result = {"read": correct, "first": first}
    if correct:
        messages += [first["message"], {"role": "tool", "tool_call_id": calls[0]["id"],
                     "content": '{"initial_delay_ms":125,"multiplier":3,"max_delay_ms":800,"jitter":false}'}]
        final = measure(messages, 1536, "high", [TOOL])
        result.update(final=final, answer=(final["message"].get("content") or "").strip() == "1300",
                      wall_seconds=round(first["wall"] + final["wall"], 3))
    return result


for case in a.cases or ALL:
    if case in row:
        continue
    print("START", case, flush=True)
    long_sql = text(a.long)
    if case == "tool":
        v = tool_trial()
    elif case == "follow":
        v = measure([{"role": "user", "content": long_sql}, row["long_sql"]["message"],
                     {"role": "user", "content": "At one hub the only parcel was sealed at seq 1 and void at seq 2. How many rows should that hub contribute to the report? Return only the integer."}], 32)
    elif case == "extended":
        v = measure([{"role": "user", "content": long_sql}, row["long_sql"]["message"],
                     {"role": "user", "content": "Write a self-contained Python sqlite3 regression suite covering ten meaningful edge cases for that report. Include the schema, input rows, SQL and expected results. Return executable Python."}], 384)
    else:
        prompt = long_sql if case == "long_sql" else text(case + ".txt")
        v = measure([{"role": "user", "content": prompt}], 128 if case.startswith("short") else 448)
        if case.endswith("sql"):
            v["checks"] = sql_checks(v["message"].get("content") or "")
    row[case] = v
    out.write_text(json.dumps(row, indent=2))
    t = v.get("timings") or (v.get("final") or v.get("first") or {}).get("timings") or {}
    print("FINISH", case, json.dumps(t), v.get("usage"), v.get("wall", v.get("wall_seconds")),
          sum(v["checks"].values()) if "checks" in v else "", v.get("read", ""), v.get("answer", ""), flush=True)
