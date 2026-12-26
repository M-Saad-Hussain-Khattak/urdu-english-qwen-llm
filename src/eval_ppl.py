"""Perplexity on held-out Urdu (Assignment 1 test split, cleaned + decontaminated) and English
(FineWeb-Edu documents never used for training).

Each document is scored on its first --max_len tokens; PPL = exp(total NLL / total predicted tokens).
All models share the Qwen2.5 tokenizer, so token-level PPL is directly comparable. We also report
bits per UTF-8 byte (tokenizer-independent).

  python -m src.eval_ppl --models base=Qwen/Qwen2.5-0.5B cpt_ur75=Qwen/Qwen2.5-0.5B::runs/cpt_ur75/final \
         --out results/ppl.json
"""
import argparse
import math
import os
import time

import torch

from .common import DATA, read_json, read_jsonl, write_json
from .modeling import load_model, parse_models


@torch.no_grad()
def doc_ppl(model, tok, texts, max_len=1024, batch_size=8):
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    seqs, nbytes = [], 0
    for t in texts:
        ids = [eot] + tok(t, add_special_tokens=False)["input_ids"][: max_len - 1]
        seqs.append(ids)
        nbytes += len(tok.decode(ids[1:]).encode("utf-8"))
    seqs.sort(key=len)
    dev = next(model.parameters()).device
    nll, n = 0.0, 0
    for i in range(0, len(seqs), batch_size):
        b = seqs[i:i + batch_size]
        L = max(map(len, b))
        ids = torch.full((len(b), L), eot, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for j, s in enumerate(b):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        ids, att = ids.to(dev), att.to(dev)
        logits = model(input_ids=ids, attention_mask=att).logits
        for j, s in enumerate(b):   # per-row fp32 loss: a full (B, L, 152k) fp32 tensor does not fit on a T4
            lg = logits[j, : len(s) - 1].float()
            nll += torch.nn.functional.cross_entropy(lg, ids[j, 1: len(s)], reduction="sum").item()
            n += len(s) - 1
        del logits
    return dict(ppl=math.exp(nll / n), nll_per_token=nll / n, bits_per_byte=nll / math.log(2) / nbytes,
                tokens=n, docs=len(texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=spec (see src/modeling.py)")
    ap.add_argument("--data_dir", default=os.path.join(DATA, "cpt"))
    ap.add_argument("--n_docs", type=int, default=500)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sets = {lang: [r["text"] for r in read_jsonl(os.path.join(args.data_dir, f"{lang}_test.jsonl"))][: args.n_docs]
            for lang in ("ur", "en")}
    results = read_json(args.out) if os.path.exists(args.out) else {}
    for name, spec in parse_models(args.models).items():
        if name in results:
            print("skip (done):", name)
            continue
        t0 = time.time()
        model, tok = load_model(spec)
        results[name] = {"spec": spec}
        for lang, texts in sets.items():
            results[name][lang] = doc_ppl(model, tok, texts, args.max_len, args.batch_size)
        print(f"{name}: ur ppl {results[name]['ur']['ppl']:.3f}  en ppl {results[name]['en']['ppl']:.3f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
        write_json(args.out, results)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
