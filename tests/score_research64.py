"""Evaluate the generated read-only SQLite query on independent databases."""
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path

work = Path(__file__).resolve().parent
folder = work / "research64"
cases = {
    "empty": [],
    "sealed": [("Z","p",1,"sealed",99)],
    "obsolete sealed": [("A","x",9,"void",1),("A","x",3,"sealed",91)],
    "reopened": [("A","x",4,"sealed",8),("A","x",1,"void",100)],
    "same parcel across hubs": [("A","x",1,"sealed",3),("B","x",4,"sealed",5)],
    "NULL fallback": [("N","a",1,"sealed",None),("N","b",4,"sealed",0)],
    "unknown state": [("K","a",2,"hold",10),("K","a",1,"sealed",40)],
    "tie sorting": [("Z","x",1,"sealed",21),("A","x",1,"sealed",21),("M","x",1,"sealed",55)],
    "out of order updates": [("H","a",17,"sealed",22),("H","a",2,"sealed",98),("H","b",11,"sealed",22)],
}
rng = random.Random(33214)
mixed = [(h,p,n,rng.choice(["void","sealed","hold"]),rng.choice([None,0,2,17,81]))
         for h in "BAZFK" for p in "abcde" for n in [3,7,11]]
rng.shuffle(mixed)
cases["mixed shuffled records"] = mixed

def check(query, rows):
    latest = {}
    for hub,parcel,seq,state,grams in rows:
        if (hub,parcel) not in latest or latest[hub,parcel][0]<seq:
            latest[hub,parcel] = (seq,state,grams)
    totals = {}
    for (hub,_),(_,state,grams) in latest.items():
        if state=="sealed":
            n,s = totals.get(hub,(0,0))
            totals[hub] = (n+1,s+(17 if grams is None else grams))
    wanted = sorted(((h,*v) for h,v in totals.items()),key=lambda row:(-row[2],row[0]))
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table parcels(hub text, parcel text, seq integer, state text, grams integer, unique(hub,parcel,seq))")
        db.executemany("insert into parcels values(?,?,?,?,?)",rows)
        db.execute("pragma query_only=on")
        allowed = {sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE}
        db.set_authorizer(lambda kind,*args: sqlite3.SQLITE_OK if kind in allowed else sqlite3.SQLITE_DENY)
        db.set_progress_handler(lambda: 1, 500000)
        return db.execute(query).fetchmany(len(rows)+2)==wanted
    except sqlite3.Error:
        return False
    finally:
        db.close()

report = []
for f in sorted(folder.glob("*.json")):
    item = json.loads(f.read_text())
    if item["exit"]==0:
        if f.stem.endswith("-tools"):
            prompt = folder/"tool-prompt.txt"
        elif f.stem.startswith("strata"):
            prompt = folder/"strata-prompt.txt"
        else:
            prompt = folder/"prompt.txt"
        item["prompt_sha256"] = hashlib.sha256(prompt.read_bytes()).hexdigest()
        if not f.stem.endswith("-tools"):
            assert 62000 < item["prefill_tokens"] < 64500, f.stem
        answer = f.with_suffix(".answer").read_text(encoding="utf-8").strip().replace("<|im_end|>","")
        if not f.stem.startswith("strata"):
            parts = f.with_suffix(".out").read_text(encoding="utf-8",errors="replace").split("[ Prompt:")
            first = parts[0]
            if "[End thinking]" in first:
                answer = first.rsplit("[End thinking]",1)[1].strip()
            elif "[Start thinking]" in first:
                answer = ""
                item["outcome"] = "Output budget exhausted during thinking; no final answer."
            elif "... (truncated)" in first:
                answer = first.rsplit("... (truncated)",1)[1].strip()
            if "followup_timings" in item:
                followup = parts[1].split("\n> ",1)[-1].strip()
                item["followup_answer"] = followup
                item["followup_pass"] = followup == "0"
        if "[Start thinking]" in answer and "[End thinking]" not in answer:
            answer = ""
            item["outcome"] = "Output budget exhausted during thinking; no final answer."
        if f.stem.endswith("-tools"):
            parsed = None
            try:
                parsed = json.loads(answer)
            except ValueError:
                pass
            expected = [{"name":"read_file","arguments":{"path":"src/dispatch/shards.py","start":138,"count":15}},
                        {"name":"run_test","arguments":{"suite":"ledger-unit","selector":"pay/test_refunds.py::TestRefunds::test_zip[usd]"}},
                        {"name":"apply_patch","arguments":{"path":"lib/retry.py","before":"delay = min(cap, base) * attempt","after":"delay = min(cap, base * attempt)"}}]
            item["exact_tool_calls"] = [isinstance(parsed,list) and len(parsed)==3 and parsed[i]==call for i,call in enumerate(expected)]
            item["tool_response"] = answer
        else:
            code = re.search(r"```(?:sqlite|sql)?\s*\n(.*?)```",answer,re.S|re.I)
            query = code[1].strip() if code else answer
            item["sql_checks"] = {k:bool(query) and check(query,rows) for k,rows in cases.items()}
            item["query"] = query
    report.append(item)
    print(f.stem,item.get("prefill_tps"),item.get("decode_tps"),sum(item.get("sql_checks",{}).values()),item.get("exact_tool_calls"))
data = {
    "hardware": "RTX A2000 8 GB Laptop GPU, WSL2 Ubuntu 24.04, i7-12800H",
    "interpretation": "Each configuration has one timing per workload. Tokens/s is generated tokens divided by decode time as reported by the engine. Reasoning tokens are included when enabled. A warm follow-up asks for 0 after a parcel is sealed then voided. The ten SQL checks are ten inputs to one generated query. For tool cases the complete tool name and arguments must match. A run name containing 'think' uses a 2048-token limit for its reasoning-enabled short tool test.",
    "method": "Serial offline CLI runs, one request at a time, greedy, 65536-token capacity and 512-token output limit. Strata 0.1.40 with Qwen3.8 Coder IQ1_M; llama.cpp e18d1b2 with OpenBMB MiniCPM5-15B-A2.5B. Per-engine token counts include their different templates. The same three project requirements are at 4%, 47%, 93% of each long archive; filler count normalized for each tokenizer. SQL evaluated on ten independent SQLite databases. The separate short test requests three JSON tool calls. This tests formatting and arguments, not a live Harness invocation.",
    "baseline_flags": {
        "strata": "--kv k8v4 --spec 4 --spec-min-p 0.5 --mtp-q4 all --mtp-draft-vocab draft_vocab_en.bin --pcie-frac 0.65 --expert-cache auto --prefill 512",
        "minicpm": "-ngl all -cmoe -ctk f16 -ctv f16 -lm none -fit off -fa on -c 65536 -b 1024 -ub 512 -t 8 -tb 8 --temp 0 --reasoning-budget 0"
    },
    "sources": [
        "https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md",
        "https://www.reddit.com/r/LocalLLaMA/comments/1xfe04h/tuned_strata_config_2000_pp_and_95105_mean_tg/",
        "https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md",
        "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/tree/main",
        "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B",
        "https://huggingface.co/AtomicChat/MiniCPM5-15B-A2.5B"
    ],
    "runs": report
}
(work.parent/"outputs/64k-coding-results.json").write_text(json.dumps(data,indent=2)+"\n")
