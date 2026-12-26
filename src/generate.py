"""Generate answers to eval/eval_prompts.jsonl for one or more models.

Every model gets the identical ChatML prompt (same system prompt, see src/common.py) and identical
decoding: greedy, repetition_penalty 1.1, max_new_tokens 384, stop at <|im_end|> or <|endoftext|>.
The base model has never been instruction-tuned, but Qwen2.5 base models have seen ChatML during
pre-training, so the same template is the fairest common interface.

  python -m src.generate --models base=Qwen/Qwen2.5-0.5B instruct=Qwen/Qwen2.5-0.5B-Instruct \
         sft_direct=runs/sft_direct/merged cpt_sft=runs/sft_cpt/merged --out_dir results/generations
"""
import argparse
import os
import time

import torch

from .common import ROOT, build_messages, read_jsonl, write_jsonl
from .modeling import load_model, parse_models


@torch.no_grad()
def generate_all(model, tok, prompts, max_new_tokens=384, batch_size=8, rep_penalty=1.1):
    tok.padding_side = "left"
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    texts = [tok.apply_chat_template(build_messages(p), tokenize=False, add_generation_prompt=True) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    dev = next(model.parameters()).device
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=rep_penalty,
                             eos_token_id=stop, pad_token_id=tok.pad_token_id)
        for k, i in enumerate(idx):
            new = gen[k, enc["input_ids"].shape[1]:]
            outs[i] = dict(text=tok.decode(new, skip_special_tokens=True).strip(),
                           n_tokens=int((new != tok.pad_token_id).sum()),
                           hit_max=bool(len(new) >= max_new_tokens and new[-1].item() not in stop))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--prompts", default=os.path.join(ROOT, "eval", "eval_prompts.jsonl"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug")
    args = ap.parse_args()
    rows = read_jsonl(args.prompts)[: args.limit]
    for name, spec in parse_models(args.models).items():
        path = os.path.join(args.out_dir, f"{name}.jsonl")
        if os.path.exists(path) and len(read_jsonl(path)) == len(rows):
            print("skip (done):", name)
            continue
        t0 = time.time()
        model, tok = load_model(spec)
        outs = generate_all(model, tok, [r["prompt"] for r in rows], args.max_new_tokens, args.batch_size)
        write_jsonl(path, [dict(r, model=name, response=o["text"], response_tokens=o["n_tokens"],
                                hit_max_tokens=o["hit_max"]) for r, o in zip(rows, outs)])
        print(f"{name}: {len(rows)} generations in {time.time() - t0:.0f}s -> {path}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
