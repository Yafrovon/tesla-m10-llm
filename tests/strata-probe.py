#!/usr/bin/env python3
"""Quality probe for the Strata A/B program: greedy answers with per-token top-20 log-probabilities, for comparing configurations.

    strata-probe.py --url http://127.0.0.1:8082 --corpus corpus.json --out probe.json [--max-tokens 48]
    strata-probe.py --compare REF.json OTHER.json [...]

corpus.json: a list of {"d": domain, "p": prompt}. Every prompt is answered at temperature 0, reasoning off, with "logprobs": true and
"top_logprobs": 20. --compare walks each answer token by token WHILE THE TWO RUNS HAVE PRODUCED THE SAME TOKENS (so both models saw the
same context) and reports, over those positions:
  flip rate   positions where the other run's top token differs from the reference's / positions compared (the first differing token of an
              answer is counted, then that answer stops)
  mean KL     KL(reference || other) over the reference's top-20 tokens plus one bucket for the rest (other's probability of a token it does
              not list = its rest mass spread over the vocabulary is treated as 1e-6)
  identical   answers that are the same for all tokens
This is not Basalt's KLD suite (no teacher forcing, no BF16 reference): the reference here is another run, normally Q8 on the 2070.
"""
import argparse, json, math, sys, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8082")
ap.add_argument("--model", default="homeai")
ap.add_argument("--corpus")
ap.add_argument("--out")
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--compare", nargs="+")
a = ap.parse_args()


def compare(ref, oth):
    n = flips = same = 0
    kl = 0.0
    for r, o in zip(ref["answers"], oth["answers"]):
        ident = True
        for tr, to in zip(r["tokens"], o["tokens"]):
            n += 1
            pr = {t: math.exp(l) for t, l in tr["top"]}
            po = {t: math.exp(l) for t, l in to["top"]}
            rest_r, rest_o = max(1e-9, 1 - sum(pr.values())), max(1e-9, 1 - sum(po.values()))
            k = sum(p * math.log(p / max(po.get(t, 1e-6), 1e-9)) for t, p in pr.items() if p > 0) + rest_r * math.log(rest_r / rest_o)
            kl += max(0.0, k)
            if tr["token"] != to["token"]:
                flips += 1
                ident = False
                break
        else:
            ident = len(r["tokens"]) == len(o["tokens"])
        same += ident
    return {"positions": n, "flips": flips, "flip_rate": round(flips / n, 5) if n else None, "mean_kl": round(kl / n, 5) if n else None,
            "identical_answers": same, "answers": min(len(ref["answers"]), len(oth["answers"]))}


if a.compare:
    ref = json.load(open(a.compare[0]))
    for p in a.compare[1:]:
        print(p, json.dumps(compare(ref, json.load(open(p)))))
    sys.exit(0)

out = {"max_tokens": a.max_tokens, "answers": []}
for item in json.load(open(a.corpus)):
    body = {"model": a.model, "messages": [{"role": "user", "content": item["p"]}], "temperature": 0, "seed": 42, "max_tokens": a.max_tokens,
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "top_logprobs": 20}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    v = json.load(urllib.request.urlopen(req, timeout=600))
    lp = ((v["choices"][0].get("logprobs") or {}).get("content")) or []
    out["answers"].append({"d": item.get("d"), "tokens": [{"token": t["token"], "lp": t["logprob"], "top": [[x["token"], x["logprob"]] for x in t.get("top_logprobs", [])]} for t in lp]})
Path(a.out).write_text(json.dumps(out))
print("probe:", len(out["answers"]), "answers,", sum(len(x["tokens"]) for x in out["answers"]), "tokens")
