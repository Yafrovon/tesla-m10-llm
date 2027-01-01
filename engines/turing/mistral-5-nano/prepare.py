"""Prepare a native Strata batch on Linux. Does not touch GPUs or start inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROFILES = json.loads((HERE / "profiles.json").read_text(encoding="utf-8"))

# Remove only archived filler rows from long_sql_200k.txt. Tekken v15 uses
# 20 tokens for entries 0 to 999 and 21 for entries 1000 through 6703.
REMOVALS = {65536: (529, 3041), 131072: (62, 365)}


def context_prompt(target):
    path = ROOT / "tests/prompts/long_sql_200k.txt"
    source = path.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != (
        "4d5422cc57c3dee00113a3d59fbc64c1538503475f5d62d4179d0c043fc1a09d"
    ):
        raise ValueError(f"source prompt has changed: {path}")
    early, late = REMOVALS[target]
    drop = {i * 1000 // early for i in range(early)}
    drop.update(1000 + i * 5704 // late for i in range(late))
    return "".join(
        line for line in source.splitlines(keepends=True)
        if not line.startswith("Entry ") or int(line.split()[1]) not in drop
    ).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("directory", type=Path, help="new batch directory")
    parser.add_argument("--models", type=Path, required=True, help="GGUF root")
    parser.add_argument("--binary", type=Path, required=True, help="strata-nemochonk executable")
    parser.add_argument("--image", type=Path, help="ask one image question instead of SQL")
    parser.add_argument("--prompt", help="question for --image")
    parser.add_argument("--contexts", action="store_true",
                        help="use both the 64K and 128K SQL inputs with the long profile")
    args = parser.parse_args()
    if args.contexts and (args.profile != "long" or args.image is not None):
        parser.error("--contexts needs the long text profile")
    profile = PROFILES[args.profile]
    batch = args.directory.resolve()
    paths = dict(batch=batch, engine=HERE, models=args.models.resolve())
    if args.image is None and args.prompt is not None:
        parser.error("--prompt requires --image")
    if args.image is not None:
        if args.profile == "long" or not args.prompt or not args.prompt.strip():
            parser.error("use a vision profile and a nonempty --prompt with --image")
        image = args.image.resolve(strict=True)
        if not image.is_file() or any(ch in str(image) for ch in "\r\n\t"):
            parser.error("expected an image file with no tabs or line breaks in its path")
        jobs = [(args.prompt.encode("utf-8"), 256, str(image))]
    else:
        jobs = []
        table = "context.csv" if args.contexts else "sql.csv"
        with (ROOT / "results/mistral-5-nano" / table).open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if args.contexts:
                    text = context_prompt(int(row["input_tokens"]))
                elif row["run"] != profile["source"]:
                    continue
                else:
                    path = ROOT / "tests/prompts" / (row["prompt"] + ".txt")
                    text = path.read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(text).hexdigest() != row["prompt_sha256"]:
                    parser.error(f"prompt has changed for {row['input_tokens']} tokens")
                jobs.append((text, 448, ""))
        expected = 2 if args.contexts else (3 if args.profile == "long" else 1)
        if len(jobs) != expected:
            parser.error("unexpected number of SQL prompts")

    batch.mkdir(parents=True, exist_ok=False, mode=0o700)
    lines = []
    for i, (text, limit, image) in enumerate(jobs, start=1):
        (batch / f"question-{i}.txt").write_bytes(text)
        lines.append(f"{limit} -1 -1 0\t{image}\n")
    (batch / "jobs.tsv").write_bytes("".join(lines).encode("utf-8"))
    env = [k + "=" + v.format(**paths) for k, v in profile["environment"].items()]
    argv = [v.format(**paths) for v in profile["arguments"]]
    script = [
        "#!/usr/bin/env bash", "set -eu",
        'test -n "${CUDA_VISIBLE_DEVICES:-}" || { echo "Set Quadro UUID first, then both four-die groups" >&2; exit 2; }',
        'IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"',
        'test "${#devices[@]}" = 9 || { echo "Expected nine GPU UUIDs" >&2; exit 2; }',
        "cd " + shlex.quote(str(batch)),
        "exec " + shlex.join(["env", *env, str(args.binary.resolve()), *argv]),
    ]
    (batch / "run.sh").write_bytes(("\n".join(script) + "\n").encode("utf-8"))
    print(f"Prepared {len(jobs)} job(s) for r{profile['revision']} in {batch}")
    print("Check GPU order, cooling, power limits and your external thermal guard before starting.")


if __name__ == "__main__":
    main()
