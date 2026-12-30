"""Check the public tables and recompute paired measurements with Python 3."""
import csv
import gzip
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    tests = read("tests")
    requests = read("requests")
    assert len(tests) == 131 and len(requests) == 382
    by_id = {t["test_id"]: t for t in tests}
    assert len(by_id) == len(tests)
    assert Counter(t["test_id"] for t in read("traffic")) == Counter(by_id.keys())
    assert {t["test_id"] for t in read("settings")} >= by_id.keys()
    assert Counter(t["test_id"] for t in read("gpus")) == {i: 9 for i in by_id}
    assert sum(bool(t["sql_checks_of_10"]) for t in tests) == 108
    assert [r["test_id"] for r in requests if int(r["reused_tokens"])] == ["104314-32768-r2"]
    raw = {(r["test_id"], r["case"]): r for r in requests}
    assert len(raw) == len(requests)
    for i, t in by_id.items():
        r = raw[i, t["workload"]]
        assert int(t["reused_tokens"]) == int(r["reused_tokens"]) == 0
        assert r["response_sha_256"].startswith(t["hash_prefix"])
        assert t["all_experts_in_vram"] == "True" and t["helper_dies"] == "8"
        assert t["thermal_slowdown"] == "False"
        assert r["sql_checks_of_10"] == t["sql_checks_of_10"]
        if t["workload"].endswith("sql"):
            assert t["sql_checks_of_10"] == "10"
        for field in ("input_tokens", "output_tokens", "prefill_tok_s", "decode_tok_s"):
            assert t[field] == r[field], (i, field)

    matches = defaultdict(set)
    speeds = {}
    for arm in read("trials"):
        ids = arm["included_test_ids"].split(", ")
        assert len(ids) == int(arm["runs"])
        group = arm["experiment"], arm["workload"], int(arm["input_tokens"])
        rows = [raw[i, arm["workload"]] for i in ids]
        for r in rows:
            assert int(r["input_tokens"]) == group[2]
            assert by_id[r["test_id"]]["configuration"] == arm["variant"]
            matches[group].add(r["response_sha_256"])
        for token, elapsed, rate in (("input_tokens", "input_time_ms", "prefill_tok_s"),
                                     ("output_tokens", "decode_time_ms", "decode_tok_s")):
            observed = 1000 * sum(int(r[token]) for r in rows) / sum(float(r[elapsed]) for r in rows)
            assert math.isclose(observed, float(arm[rate])), (ids, rate)
        if group[0] == "Helper input":
            speeds.setdefault(group[1:], {})[arm["variant"]] = float(arm["prefill_tok_s"])
    assert all(len(values) == 1 for values in matches.values())
    for case, rates in speeds.items():
        a, b = rates["FP32 input control"], rates["Packed Q8_1 input"]
        print(f"{case[0]} {case[1]:,} inputs   {a:.2f} -> {b:.2f} tok/s   {100*(b/a - 1):+.2f}%")

    proof = read("proof")
    assert sum(int(r["bytes_checked"]) for r in proof) == 36_652_078_080
    assert sum(int(r["buffers_checked"]) for r in proof) == 14_080
    assert all(int(r["rows_incl_copies"]) * 2304 == int(r["bytes_checked"]) for r in proof)
    arithmetic = read("arithmetic")
    assert len(arithmetic) == 9 and all(int(r["mismatches"]) == 0 for r in proof + arithmetic)
    for r in read("rounds"):
        assert r["requested_width"] == r["logged_width"]
        assert int(r["accepted"]) <= int(r["proposed"])
    for r in read("replicas"):
        reduction = 1 - int(r["busiest_rows_after"]) / int(r["busiest_rows_before"])
        assert math.isclose(reduction, float(r["work_reduction"]))

    sessions = json.loads((DATA / "sessions.json").read_text(encoding="utf-8"))
    seen = Counter()
    with gzip.open(DATA / "telemetry.csv.gz", "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seen[r["session"], r["time"], r["phase"], int(r["gpu"])] += 1
    assert len(seen) == 178_434 and max(seen.values()) == 1
    samples = Counter(key[:3] for key in seen)
    assert set(samples.values()) == {9}
    # The port conflict happened before the first GPU sample.
    no_samples = {r["session"] for r in read("startup") if r["reason"] == "Loopback port still in use"}
    assert no_samples == {"screen-20261230-093607"}
    assert {s[0] for s in samples} == (set(sessions) - no_samples) | {"individual"}
    with zipfile.ZipFile(ROOT / "prompts.zip") as z:
        assert len(z.infolist()) == 6 and z.testzip() is None
    print(f"Verified {len(tests)} tests, {len(requests)} requests and {len(samples):,} nine-GPU samples.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the checks are active.")
    verify()
