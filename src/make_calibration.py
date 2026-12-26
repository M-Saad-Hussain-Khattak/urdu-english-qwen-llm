"""Judge calibration sets: pseudo-models whose quality is known in advance.

  reference  : the response IS the reference answer            -> a working judge should give ~5
  mismatched : the reference answer of a *different* prompt of the same task and language
               (fluent, right language, but wrong content)     -> accuracy/instruction should be ~1

If the judge cannot separate these two, its scores for the real models are not meaningful.

  python -m src.make_calibration --out_dir results/generations_calib
"""
import argparse
import os

from .common import ROOT, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=os.path.join(ROOT, "eval", "eval_prompts.jsonl"))
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    rows = read_jsonl(args.prompts)
    ref = [dict(r, model="reference", response=r["reference"]) for r in rows]
    mis = []
    for r in rows:
        same = [x for x in rows if x["category"] == r["category"] and x["id"][:-3] == r["id"][:-3] and x["id"] != r["id"]]
        other = same[(int(r["id"][-2:]) + 5) % len(same)]
        mis.append(dict(r, model="mismatched", response=other["reference"]))
    write_jsonl(os.path.join(args.out_dir, "reference.jsonl"), ref)
    write_jsonl(os.path.join(args.out_dir, "mismatched.jsonl"), mis)
    print("wrote calibration sets to", args.out_dir)


if __name__ == "__main__":
    main()
