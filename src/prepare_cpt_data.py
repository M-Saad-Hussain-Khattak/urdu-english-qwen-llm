"""Stage 1a: build the continual-pre-training data.

Urdu   : Assignment 1 corpus (data/a1_corpus/{train,val,test}.txt, documents separated by
         <|endoftext|>) -> clean -> exact dedup -> MinHash near-dedup -> decontaminate
         (val/test and evaluation prompts) -> shuffle -> Qwen tokens.
English: FineWeb-Edu (sample-10BT, streamed) -> clean -> exact dedup -> Qwen tokens
         (the replay buffer used to limit catastrophic forgetting).

Outputs (data/cpt/):
  ur_train.bin, en_train.bin   flat uint32 token ids, every document followed by <|endoftext|>
  ur_val.jsonl, en_val.jsonl   held-out documents used for eval loss during training
  ur_test.jsonl, en_test.jsonl held-out documents used for the final perplexity table
  stats.json                   counts for every cleaning step (copied to results/)

Usage:
  python -m src.prepare_cpt_data                       # everything
  python -m src.prepare_cpt_data --stage urdu
  python -m src.prepare_cpt_data --stage english
"""
import argparse
import glob
import os
import random
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from .common import BASE_MODEL, DATA, RESULTS, read_json, read_jsonl, write_json, write_jsonl
from .textclean import LSHIndex, MinHasher, clean_document, exact_hash

EOT = "<|endoftext|>"
OUT = os.path.join(DATA, "cpt")
SEED = 1234
_MH = MinHasher(num_perm=128, ngram=5)


def find_a1_file(a1_dir, name):
    hits = sorted(glob.glob(os.path.join(a1_dir, "**", name), recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {a1_dir}. Extract urdu_corpus_txt.zip there.")
    return hits[0]


def read_eot_docs(path, chunk=1 << 24):
    buf = ""
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            buf += data
            *docs, buf = buf.split(EOT)
            for d in docs:
                if d.strip():
                    yield d
    if buf.strip():
        yield buf


def _clean_ur(doc):
    text, reason = clean_document(doc, "ur")
    sig = _MH(text) if text else None
    return len(doc.encode("utf-8")), text, reason, sig


def _clean_en(doc):
    text, reason = clean_document(doc, "en")
    return text, reason


def clean_split(path, pool, max_docs=None):
    stats = Counter()
    texts, sigs = [], []
    it = read_eot_docs(path)
    if max_docs:
        it = (d for i, d in zip(range(max_docs), it))
    for nbytes, text, reason, sig in pool.imap(_clean_ur, it, chunksize=64):
        stats["docs_in"] += 1
        stats["bytes_in"] += nbytes
        stats[f"drop_{reason}" if reason != "ok" else "kept_after_filters"] += 1
        if text:
            texts.append(text)
            sigs.append(sig)
    return texts, sigs, stats


def dedup(texts, sigs, stats, lsh, threshold=0.8):
    """Exact then near-duplicate removal; inserts survivors into `lsh` (keys index `kept_sigs`)."""
    seen, kept, kept_sigs = set(), [], []
    for t, s in zip(texts, sigs):
        h = exact_hash(t)
        if h in seen:
            stats["drop_exact_duplicate"] += 1
            continue
        seen.add(h)
        if lsh.query_insert(len(kept_sigs), s, kept_sigs, threshold) is not None:
            stats["drop_near_duplicate"] += 1
            continue
        kept.append(t)
        kept_sigs.append(s)
    return kept, kept_sigs


def decontaminate(texts, sigs, lsh, ref_sigs, stats, key, threshold=0.5):
    """Drop held-out docs that are near-duplicates (Jaccard >= threshold) of training docs."""
    out = []
    for t, s in zip(texts, sigs):
        if lsh.query_insert(None, s, ref_sigs, threshold, insert=False) is not None:
            stats[key] += 1
            continue
        out.append(t)
    return out


def tokenize_stream(texts, tok, target_tokens, batch=512):
    """Tokenize documents in order until `target_tokens` is reached. Returns uint32 array, n_docs."""
    eot = tok.convert_tokens_to_ids(EOT)
    parts, total, used = [], 0, 0
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], add_special_tokens=False)["input_ids"]
        for ids in enc:
            ids.append(eot)
            parts.append(np.asarray(ids, dtype=np.uint32))
            total += len(ids)
            used += 1
            if total >= target_tokens:
                return np.concatenate(parts)[:target_tokens], used
    print(f"  WARNING: only {total:,} tokens available (< target {target_tokens:,})")
    return np.concatenate(parts), used


def eval_prompt_signatures():
    """MinHash signatures of the evaluation prompts' source texts (for decontamination)."""
    p = os.path.join(os.path.dirname(DATA), "eval", "eval_prompts.jsonl")
    if not os.path.exists(p):
        return []
    rows = read_jsonl(p)
    return [_MH(r["prompt"]) for r in rows if len(r["prompt"].split()) >= 40]


# --------------------------------------------------------------------------- Urdu
def build_urdu(args, tok, stats_all):
    t0 = time.time()
    a1 = args.a1_dir
    lsh = LSHIndex(128, 16)
    with Pool(args.workers) as pool:
        print("[urdu] cleaning train.txt ...", flush=True)
        tr_texts, tr_sigs, st_tr = clean_split(find_a1_file(a1, "train.txt"), pool, args.max_docs)
        print(f"  {st_tr}  {time.time() - t0:.0f}s", flush=True)
        tr_texts, tr_sigs = dedup(tr_texts, tr_sigs, st_tr, lsh)
        print(f"  after dedup: {len(tr_texts):,} docs  {time.time() - t0:.0f}s", flush=True)

        # eval-prompt decontamination (e.g. XL-Sum BBC Urdu articles we summarise in evaluation)
        ev = eval_prompt_signatures()
        if ev:
            ev_lsh = LSHIndex(128, 16)
            for i, s in enumerate(ev):
                ev_lsh.query_insert(i, s, ev, 1.1)  # threshold>1: always insert
            keep_t, keep_s = [], []
            for t, s in zip(tr_texts, tr_sigs):
                if ev_lsh.query_insert(None, s, ev, 0.5, insert=False) is not None:
                    st_tr["drop_overlaps_eval_prompts"] += 1
                    continue
                keep_t.append(t)
                keep_s.append(s)
            tr_texts, tr_sigs = keep_t, keep_s

        held = {}
        for split in ("val", "test"):
            texts, sigs, st = clean_split(find_a1_file(a1, f"{split}.txt"), pool, args.max_docs)
            # own exact/near dedup inside the split
            texts, sigs = dedup(texts, sigs, st, LSHIndex(128, 16))
            texts = decontaminate(texts, sigs, lsh, tr_sigs, st, "drop_near_duplicate_of_train")
            held[split] = texts
            stats_all[f"urdu_{split}_cleaning"] = dict(st, kept=len(texts))
            print(f"[urdu] {split}: {dict(st)} kept={len(texts)}", flush=True)

    rng = random.Random(SEED)
    rng.shuffle(tr_texts)
    stats_all["urdu_train_cleaning"] = dict(st_tr, kept=len(tr_texts),
                                            kept_chars=sum(map(len, tr_texts)))
    print(f"[urdu] tokenizing {args.ur_tokens:,} tokens ...", flush=True)
    ids, used = tokenize_stream(tr_texts, tok, args.ur_tokens)
    ids.tofile(os.path.join(args.out, "ur_train.bin"))
    words = sum(len(t.split()) for t in tr_texts[:used])
    stats_all["urdu_train_sample"] = dict(tokens=int(len(ids)), docs=used, words=words,
                                          tokens_per_word=len(ids) / max(1, words),
                                          fraction_of_clean_corpus_docs=used / len(tr_texts))
    rng_v = random.Random(SEED + 1)
    for split, n in (("val", args.n_val), ("test", args.n_test)):
        docs = held[split][:]
        rng_v.shuffle(docs)
        write_jsonl(os.path.join(args.out, f"ur_{split}.jsonl"), [{"text": t} for t in docs[:n]])
    print(f"[urdu] done in {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- English
def build_english(args, tok, stats_all):
    from datasets import load_dataset
    t0 = time.time()
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=2_000)
    st = Counter()
    seen = set()
    train, val, test = [], [], []
    n_tok = 0
    eot = tok.convert_tokens_to_ids(EOT)
    parts = []
    with Pool(args.workers) as pool:
        def gen():
            for row in ds:
                yield row["text"]
        for text, reason in pool.imap(_clean_en, gen(), chunksize=32):
            st["docs_in"] += 1
            if not text:
                st[f"drop_{reason}"] += 1
                continue
            h = exact_hash(text)
            if h in seen:
                st["drop_exact_duplicate"] += 1
                continue
            seen.add(h)
            # first fill the held-out sets, then the training buffer (all disjoint documents)
            if len(val) < args.n_val:
                val.append(text)
            elif len(test) < args.n_test:
                test.append(text)
            else:
                ids = tok(text, add_special_tokens=False)["input_ids"] + [eot]
                parts.append(np.asarray(ids, dtype=np.uint32))
                n_tok += len(ids)
                train.append(len(text.split()))
                if n_tok >= args.en_tokens:
                    break
            if st["docs_in"] % 2000 == 0:
                print(f"  english docs {st['docs_in']:,} tokens {n_tok:,}  {time.time() - t0:.0f}s", flush=True)
            if args.max_docs and st["docs_in"] >= args.max_docs:
                break
        pool.terminate()
    ids = np.concatenate(parts)[:args.en_tokens]
    ids.tofile(os.path.join(args.out, "en_train.bin"))
    write_jsonl(os.path.join(args.out, "en_val.jsonl"), [{"text": t} for t in val])
    write_jsonl(os.path.join(args.out, "en_test.jsonl"), [{"text": t} for t in test])
    stats_all["english_replay"] = dict(st, train_docs=len(train), tokens=int(len(ids)),
                                       words=sum(train), tokens_per_word=len(ids) / max(1, sum(train)),
                                       source="HuggingFaceFW/fineweb-edu sample-10BT (ODC-By)")
    print(f"[english] done: {len(ids):,} tokens, {len(train):,} docs, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "urdu", "english"], default="all")
    ap.add_argument("--a1_dir", default=os.path.join(DATA, "a1_corpus"))
    ap.add_argument("--ur_tokens", type=int, default=30_000_000,
                    help="Urdu tokens to keep (>= largest run budget x Urdu share)")
    ap.add_argument("--en_tokens", type=int, default=12_000_000)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--max_docs", type=int, default=None, help="debug: limit documents read")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    stats_path = os.path.join(args.out, "stats.json")

    def save(new):
        # merge (the urdu and english stages may run as two parallel processes)
        cur = read_json(stats_path) if os.path.exists(stats_path) else {}
        cur.update(new)
        cur["tokenizer"] = BASE_MODEL
        write_json(stats_path, cur)
        write_json(os.path.join(RESULTS, "cpt_data_stats.json"), cur)

    if args.stage in ("all", "urdu"):
        st = {}
        build_urdu(args, tok, st)
        save(st)
    if args.stage in ("all", "english"):
        st = {}
        build_english(args, tok, st)
        save(st)
    print("wrote", stats_path)


if __name__ == "__main__":
    main()
