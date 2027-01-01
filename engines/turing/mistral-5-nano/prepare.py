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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("directory", type=Path, help="new batch directory")
    parser.add_argument("--models", type=Path, required=True, help="GGUF root")
    parser.add_argument("--binary", type=Path, required=True, help="strata-nemochonk executable")
    parser.add_argument("--image", type=Path, help="ask one image question instead of SQL")
    parser.add_argument("--prompt", help="question for --image")
    args = parser.parse_args()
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
        with (ROOT / "results/mistral-5-nano/sql.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["run"] != profile["source"]:
                    continue
                path = ROOT / "tests/prompts" / (row["prompt"] + ".txt")
                text = path.read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(text).hexdigest() != row["prompt_sha256"]:
                    parser.error(f"prompt has changed: {path}")
                jobs.append((text, 448, ""))
        if len(jobs) != (3 if args.profile == "long" else 1):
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
