"""Zero-shot multiple-choice benchmarks (used to measure forgetting / knowledge, RQ1).

  arc_easy   (English, allenai/ai2_arc ARC-Easy test)      score each answer text, acc_norm
  hellaswag  (English, Rowan/hellaswag validation)         score each ending, acc_norm
  urdummlu   (Urdu, MBZUAI/UrduMMLU, Pakistani exam MCQs)  letter scoring: P(" A"|prompt) ... P(" D"|prompt)

acc_norm = argmax of log-likelihood divided by the answer's length in characters (as in lm-eval-harness).
A fixed random subset (--n per task, seed 0) keeps a Colab T4 run short; every model sees the same items.

  python -m src.eval_benchmarks --models base=Qwen/Qwen2.5-0.5B ... --out results/benchmarks.json
"""
import argparse
import json
import os
import random
import time

import torch

from .common import DATA, read_json, write_json
from .modeling import load_model, parse_models

CACHE = os.path.join(DATA, "sources", "hf_cache")


def load_tasks(n, seed=0):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    tasks = {}
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test", cache_dir=CACHE)
    items = []
    for r in arc:
        labels = r["choices"]["label"]
        if r["answerKey"] not in labels:
            continue
        items.append(dict(ctx=f"Question: {r['question']}\nAnswer:",
                          choices=[" " + c for c in r["choices"]["text"]], gold=labels.index(r["answerKey"])))
    tasks["arc_easy"] = items
    hs = load_dataset("Rowan/hellaswag", split="validation", cache_dir=CACHE)
    tasks["hellaswag"] = [dict(ctx=r["activity_label"] + ": " + r["ctx"],
                               choices=[" " + e for e in r["endings"]], gold=int(r["label"])) for r in hs]
    p = hf_hub_download("MBZUAI/UrduMMLU", "urdummlu.json", repo_type="dataset", cache_dir=CACHE)
    um = json.load(open(p, encoding="utf-8"))
    items = []
    for r in um:
        keys = sorted(r["options"])
        if r["correct_key"] not in keys or len(keys) != 4:
            continue
        opts = "\n".join(f"{k}. {r['options'][k]}" for k in keys)
        items.append(dict(ctx=f"سوال: {r['question']}\n{opts}\nجواب:", choices=[f" {k}" for k in keys],
                          gold=keys.index(r["correct_key"]), letter=True))
    tasks["urdummlu"] = items
    rng = random.Random(seed)
    return {k: rng.sample(v, min(n, len(v))) for k, v in tasks.items()}


@torch.no_grad()
def score(model, tok, items, batch_size=16):
    dev = next(model.parameters()).device
    pad = tok.pad_token_id
    reqs = []  # (item_idx, choice_idx, ctx_ids, cont_ids)
    for i, it in enumerate(items):
        ctx = tok(it["ctx"], add_special_tokens=False)["input_ids"]
        for j, c in enumerate(it["choices"]):
            reqs.append((i, j, ctx, tok(c, add_special_tokens=False)["input_ids"]))
    ll = {}
    order = sorted(range(len(reqs)), key=lambda k: -(len(reqs[k][2]) + len(reqs[k][3])))
    for s in range(0, len(order), batch_size):
        batch = [reqs[k] for k in order[s:s + batch_size]]
        seqs = [(c + x)[-1024:] for _, _, c, x in batch]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for b, sq in enumerate(seqs):
            ids[b, :len(sq)] = torch.tensor(sq)
            att[b, :len(sq)] = 1
        logp = torch.log_softmax(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float(), -1)
        for b, (i, j, c, x) in enumerate(batch):
            n = len(seqs[b])
            pos = torch.arange(n - len(x) - 1, n - 1, device=dev)
            tgt = torch.tensor(x, device=dev)
            ll[(i, j)] = logp[b, pos, tgt].sum().item()
    correct = correct_norm = 0
    for i, it in enumerate(items):
        raw = [ll[(i, j)] for j in range(len(it["choices"]))]
        norm = [ll[(i, j)] / max(1, len(it["choices"][j])) for j in range(len(it["choices"]))]
        correct += int(max(range(len(raw)), key=raw.__getitem__) == it["gold"])
        correct_norm += int(max(range(len(norm)), key=norm.__getitem__) == it["gold"])
    n = len(items)
    letter = items[0].get("letter", False)
    return dict(acc=correct / n, acc_norm=(correct / n if letter else correct_norm / n), n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--tasks", nargs="+", default=["arc_easy", "hellaswag", "urdummlu"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tasks = load_tasks(args.n)
    results = read_json(args.out) if os.path.exists(args.out) else {}
    for name, spec in parse_models(args.models).items():
        if name in results and all(t in results[name] for t in args.tasks):
            print("skip (done):", name)
            continue
        t0 = time.time()
        model, tok = load_model(spec)
        results.setdefault(name, {"spec": spec})
        for t in args.tasks:
            results[name][t] = score(model, tok, tasks[t], args.batch_size)
            write_json(args.out, results)
        print(name, {t: round(results[name][t]["acc_norm"], 4) for t in args.tasks}, f"{time.time() - t0:.0f}s",
              flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
