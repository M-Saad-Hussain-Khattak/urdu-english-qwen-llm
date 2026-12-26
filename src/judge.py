"""LLM-as-a-Judge with an open-weight judge (default Qwen/Qwen2.5-7B-Instruct, 4-bit on a T4).

Mode `absolute`: every (prompt, response) is graded on its own, blind to the model name, with the
reference answer shown to the judge (reference-guided grading makes a mid-size judge much more
reliable, especially in Urdu). Three 1-5 scores:
  accuracy      - correct / faithful to the reference and the source text
  fluency       - grammatical, natural text in the expected language
  instruction   - does what was asked (task, length, language)
Mean of the three = the item score.

Mode `pairwise`: two models' answers to the same prompt are compared (A vs B) twice with the order
swapped; a model wins only if it wins in both orders, otherwise it is a tie (removes position bias).

Known limitations (discussed in the report): a 7B judge reads Urdu less reliably than English, and it
belongs to the Qwen family, so it may prefer Qwen-Instruct-style answers.

  python -m src.judge absolute --gen_dir results/generations --models base instruct sft_direct cpt_sft \
         --out results/judge_absolute.jsonl
  python -m src.judge pairwise --gen_dir results/generations --pair cpt_sft sft_direct --out results/judge_pairwise.jsonl
"""
import argparse
import json
import os
import re

import torch

from .common import read_jsonl, write_jsonl

LANG = {"ur": "Urdu", "en": "English"}

ABS_SYSTEM = "You are a strict, fair evaluator of AI assistant answers in English and Urdu. You output only JSON."
ABS_TEMPLATE = """Evaluate the assistant's answer to the user's request.

Task type: {category}
The answer is expected to be written in: {expected}

[User request]
{prompt}

[Reference answer (a correct answer; wording may differ)]
{reference}

[Assistant answer to evaluate]
{response}

Score each criterion from 1 (very poor) to 5 (excellent):
- accuracy: are the facts / translation / summary correct and faithful to the reference and the source? Invented facts score low.
- fluency: is it grammatical, natural {expected}? Gibberish, repetition loops or text in the wrong language score 1.
- instruction: does it do the requested task (e.g. a 2-3 sentence summary, a translation only, a direct answer) in {expected}?
An empty answer scores 1 on everything.

Reply with JSON only: {{"accuracy": <1-5>, "fluency": <1-5>, "instruction": <1-5>, "reason": "<one short sentence>"}}"""

PAIR_TEMPLATE = """Compare two assistant answers to the same user request.

Task type: {category}
The answer is expected to be written in: {expected}

[User request]
{prompt}

[Reference answer (a correct answer; wording may differ)]
{reference}

[Answer A]
{a}

[Answer B]
{b}

Which answer is better overall (correctness, fluent {expected}, follows the instruction)? Ignore answer length unless it matters for the task.
Reply with JSON only: {{"winner": "A" | "B" | "tie", "reason": "<one short sentence>"}}"""


def clip(s, n=3000):
    return s if len(s) <= n else s[:n] + " ...[truncated]"


def load_judge(name, four_bit=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {}
    if four_bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"
    else:
        kw["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    return model, tok


@torch.no_grad()
def run_judge(model, tok, user_msgs, system, batch_size=4, max_new_tokens=160):
    texts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": u}],
                                     tokenize=False, add_generation_prompt=True) for u in user_msgs]
    outs = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    dev = next(model.parameters()).device
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for k, i in enumerate(idx):
            outs[i] = tok.decode(gen[k, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"  judged {min(s + batch_size, len(order))}/{len(order)}", flush=True)
    return outs


def parse_json(raw, keys):
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if all(k in d for k in keys):
                return d
        except json.JSONDecodeError:
            pass
    d = {}
    for k in keys:  # fallback: "accuracy": 4 / "winner": "A"
        mm = re.search(rf'"?{k}"?\s*[:=]\s*"?([A-Za-z0-9.]+)', raw)
        if mm:
            d[k] = mm.group(1)
    return d if all(k in d for k in keys) else None


def to_score(v):
    try:
        return min(5.0, max(1.0, float(v)))
    except (TypeError, ValueError):
        return None


def absolute(args):
    model, tok = load_judge(args.judge_model, not args.no_4bit)
    rows = []
    for name in args.models:
        rows += read_jsonl(os.path.join(args.gen_dir, f"{name}.jsonl"))
    msgs = [ABS_TEMPLATE.format(category=r["category"], expected=LANG[r["expected_lang"]], prompt=clip(r["prompt"]),
                                reference=r["reference"], response=clip(r["response"]) or "(empty)") for r in rows]
    raws = run_judge(model, tok, msgs, ABS_SYSTEM, args.batch_size)
    out, failed = [], 0
    for r, raw in zip(rows, raws):
        d = parse_json(raw, ["accuracy", "fluency", "instruction"])
        sc = {k: to_score(d[k]) if d else None for k in ("accuracy", "fluency", "instruction")}
        if any(v is None for v in sc.values()):
            failed += 1
        vals = [v for v in sc.values() if v is not None]
        out.append(dict(id=r["id"], model=r["model"], category=r["category"], lang=r["lang"],
                        expected_lang=r["expected_lang"], **sc, score=sum(vals) / len(vals) if vals else None,
                        reason=(d or {}).get("reason", ""), raw=raw))
    write_jsonl(args.out, out)
    print(f"wrote {args.out} ({len(out)} judgments, {failed} unparsable)")


def pairwise(args):
    model, tok = load_judge(args.judge_model, not args.no_4bit)
    a_name, b_name = args.pair
    A = {r["id"]: r for r in read_jsonl(os.path.join(args.gen_dir, f"{a_name}.jsonl"))}
    B = {r["id"]: r for r in read_jsonl(os.path.join(args.gen_dir, f"{b_name}.jsonl"))}
    ids = [i for i in A if i in B]
    msgs = []
    for i in ids:
        r = A[i]
        common = dict(category=r["category"], expected=LANG[r["expected_lang"]], prompt=clip(r["prompt"]),
                      reference=r["reference"])
        msgs.append(PAIR_TEMPLATE.format(a=clip(A[i]["response"]) or "(empty)", b=clip(B[i]["response"]) or "(empty)", **common))
        msgs.append(PAIR_TEMPLATE.format(a=clip(B[i]["response"]) or "(empty)", b=clip(A[i]["response"]) or "(empty)", **common))
    raws = run_judge(model, tok, msgs, ABS_SYSTEM, args.batch_size)
    out = []
    for k, i in enumerate(ids):
        w1 = ((parse_json(raws[2 * k], ["winner"]) or {}).get("winner", "tie")).strip().upper()
        w2 = ((parse_json(raws[2 * k + 1], ["winner"]) or {}).get("winner", "tie")).strip().upper()
        first = {"A": a_name, "B": b_name}.get(w1, "tie")   # order 1: A = a_name
        second = {"A": b_name, "B": a_name}.get(w2, "tie")  # order 2: A = b_name
        winner = first if first == second else "tie"
        r = A[i]
        out.append(dict(id=i, category=r["category"], lang=r["lang"], expected_lang=r["expected_lang"],
                        model_a=a_name, model_b=b_name, order1=first, order2=second, winner=winner,
                        raw1=raws[2 * k], raw2=raws[2 * k + 1]))
    write_jsonl(args.out, out)
    from collections import Counter
    print(f"wrote {args.out}:", dict(Counter(o["winner"] for o in out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["absolute", "pairwise"])
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--models", nargs="+", help="absolute mode: generation files to grade")
    ap.add_argument("--pair", nargs=2, help="pairwise mode: two generation files")
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    (absolute if args.mode == "absolute" else pairwise)(args)


if __name__ == "__main__":
    main()
