"""Stage 1b: build the bilingual (Urdu-English) instruction-tuning set.

Sources (all open licences, see README):
  Urdu     large-traversaal/urdu-instruct (CC BY-SA 4.0)                 synthetic, 7 task types
           Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered (Urdu side) Alpaca-cleaned, MT to Urdu
           CohereLabs/aya_dataset, language == Urdu (Apache-2.0)          human-written
           csebuetnlp/xlsum urdu *train* (CC BY-NC-SA 4.0)               summarisation
  English  same Alpaca file (English side, disjoint rows)                 Alpaca-cleaned (CC BY 4.0)
           databricks/databricks-dolly-15k (CC BY-SA 3.0)                human-written
           csebuetnlp/xlsum english *train*                               summarisation
  Transl.  urdu-instruct 'translation' + Alpaca instruction pairs (en<->ur), prompts in both languages
           (OPUS-100 en-ur was rejected: most of it is Quran translations, a strong domain skew.)

Filters: language/script checks (prompt language must match response language except for
translation; Pashto/Sindhi-letter rows dropped), truncated Urdu Alpaca outputs dropped,
length limits, exact dedup on the prompt, and decontamination against eval/eval_prompts.jsonl.

Output: data/sft/{train,val}.jsonl, rows {"prompt": [system,user], "completion": [assistant],
        "source", "task", "lang"} - the conversational prompt-completion format of TRL, so the
        loss is computed on the assistant turn only. Stats: data/sft/stats.json.

Usage: python -m src.prepare_sft_data
"""
import argparse
import os
import random
import re
from collections import Counter

from .common import (DATA, RESULTS, SYSTEM_PROMPT, detect_lang, looks_non_urdu_arabic_script,
                     read_jsonl, write_json, write_jsonl)
from .urdu_normalize import normalize as urdu_normalize

OUT = os.path.join(DATA, "sft")
CACHE = os.path.join(DATA, "sources", "hf_cache")
SEED = 1234

TRANS_TEMPLATES = {
    ("en", "ur"): [  # source English -> target Urdu
        ("en", "Translate the following English text into Urdu:\n{src}"),
        ("en", "Translate to Urdu:\n{src}"),
        ("en", "What is the Urdu translation of this sentence?\n{src}"),
        ("ur", "اس انگریزی جملے کا اردو میں ترجمہ کریں:\n{src}"),
        ("ur", "مندرجہ ذیل متن کو اردو میں ترجمہ کریں:\n{src}"),
    ],
    ("ur", "en"): [
        ("ur", "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں:\n{src}"),
        ("ur", "اس اردو متن کا انگریزی ترجمہ لکھیں:\n{src}"),
        ("en", "Translate the following Urdu text into English:\n{src}"),
        ("en", "Translate to English:\n{src}"),
        ("en", "What does this Urdu sentence mean in English?\n{src}"),
    ],
}
SUMM_TEMPLATES = {
    "ur": ["مندرجہ ذیل خبر کا دو سے تین جملوں میں خلاصہ لکھیں۔\n\n{a}",
           "اس مضمون کا مختصر خلاصہ پیش کریں:\n\n{a}",
           "{a}\n\nاوپر دی گئی خبر کا خلاصہ ایک دو جملوں میں بیان کریں۔"],
    "en": ["Summarize the following news article in 2-3 sentences.\n\n{a}",
           "Write a short summary of this article:\n\n{a}",
           "{a}\n\nSummarize the article above in one or two sentences."],
}

_END_OK = tuple("۔.؟?!)\"'”’:؛;*0123456789")


def clean_text(s: str, lang: str) -> str:
    s = (s or "").replace("\r\n", "\n").strip()
    if lang == "ur":
        s = urdu_normalize(s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def row(user, assistant, source, task, lang, expected_lang=None):
    return {"prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
            "completion": [{"role": "assistant", "content": assistant}],
            "source": source, "task": task, "lang": lang, "expected_lang": expected_lang or lang}


def ok_pair(user, assistant, lang, expected_lang, stats, src, max_chars=6000):
    if not user or not assistant:
        stats[f"{src}:drop_empty"] += 1
        return False
    if len(user) + len(assistant) > max_chars:
        stats[f"{src}:drop_too_long"] += 1
        return False
    if detect_lang(user) != lang and not (lang == "en" and detect_lang(user) == "mixed"):
        stats[f"{src}:drop_prompt_language"] += 1
        return False
    if detect_lang(assistant) != expected_lang:
        stats[f"{src}:drop_response_language"] += 1
        return False
    if "ur" in (lang, expected_lang) and looks_non_urdu_arabic_script(user + assistant):
        stats[f"{src}:drop_non_urdu_script"] += 1
        return False
    return True


def load(name, **kw):
    from datasets import load_dataset
    return load_dataset(name, cache_dir=CACHE, **kw)


# ----------------------------------------------------------------------------- sources
def urdu_instruct(quota, stats):
    d = load("large-traversaal/urdu-instruct")["train"]
    by_cat = {}
    for r in d:
        by_cat.setdefault(r["category"], []).append(r)
    out, trans = [], []
    rng = random.Random(SEED)
    for cat, rows in by_cat.items():
        rng.shuffle(rows)
        want = quota.get(cat, 0)
        kept = 0
        for r in rows:
            if kept >= want:
                break
            u, a = clean_text(r["instruction"], "ur"), clean_text(r["output"], "ur")
            if cat == "translation":
                el = detect_lang(a)
                # language of the instruction itself = text outside the quoted source sentence
                outside = re.sub(r"['\"‘’“”«»].*?['\"‘’“”«»]", " ", u, flags=re.S)
                pl = detect_lang(outside)
                if pl not in ("ur", "en"):
                    pl = detect_lang(u)
                if el not in ("ur", "en") or pl not in ("ur", "en") or len(a) > 1500:
                    stats["urdu_instruct_translation:drop_language"] += 1
                    continue
                if looks_non_urdu_arabic_script(u + a):
                    stats["urdu_instruct_translation:drop_non_urdu_script"] += 1
                    continue
                trans.append(row(u, a, "urdu-instruct", "translation", pl, el))
            else:
                if len(a.split()) < (1 if cat in ("sentiment", "classification") else 4):
                    stats["urdu_instruct:drop_short"] += 1
                    continue
                if not ok_pair(u, a, "ur", "ur", stats, "urdu_instruct"):
                    continue
                out.append(row(u, a, "urdu-instruct", cat, "ur"))
            kept += 1
    return out, trans


def alpaca_parallel(n_ur, n_en, n_trans_each, stats):
    d = load("Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered")["train"]
    idx = list(range(len(d)))
    random.Random(SEED).shuffle(idx)
    ur, en, tr = [], [], []
    for i in idx:
        r = d[i]
        if len(ur) < n_ur:
            u = clean_text(r["urdu_instruction"], "ur")
            if r["urdu_input"]:
                u += "\n\n" + clean_text(r["urdu_input"], "ur")
            a = clean_text(r["urdu_output"], "ur")
            if not a.endswith(_END_OK):  # many Urdu outputs were cut off by the translation step
                stats["alpaca_ur:drop_truncated_output"] += 1
                continue
            if ok_pair(u, a, "ur", "ur", stats, "alpaca_ur"):
                ur.append(row(u, a, "alpaca-urdu", "general", "ur"))
            continue
        if len(en) < n_en:
            u = r["instruction"].strip() + (("\n\n" + r["input"].strip()) if r["input"] else "")
            a = r["output"].strip()
            if ok_pair(u, a, "en", "en", stats, "alpaca_en"):
                en.append(row(u, a, "alpaca-cleaned", "general", "en"))
            continue
        if len(tr) < 2 * n_trans_each:
            s_en, s_ur = r["instruction"].strip(), clean_text(r["urdu_instruction"], "ur")
            if not (5 <= len(s_en.split()) <= 40) or detect_lang(s_ur) != "ur" or detect_lang(s_en) != "en":
                continue
            ratio = len(s_ur.split()) / len(s_en.split())
            if not 0.7 <= ratio <= 2.2:
                stats["alpaca_trans:drop_length_ratio"] += 1
                continue
            rng = random.Random(i)
            direction = ("en", "ur") if len(tr) % 2 == 0 else ("ur", "en")
            pl, tmpl = rng.choice(TRANS_TEMPLATES[direction])
            src, tgt = (s_en, s_ur) if direction == ("en", "ur") else (s_ur, s_en)
            tr.append(row(tmpl.format(src=src), tgt, "alpaca-parallel", "translation", pl, direction[1]))
            continue
        break
    return ur, en, tr


def aya_urdu(stats):
    d = load("CohereLabs/aya_dataset")["train"]
    out = []
    for r in d:
        if r["language"] != "Urdu":
            continue
        u, a = clean_text(r["inputs"], "ur"), clean_text(r["targets"], "ur")
        if ok_pair(u, a, "ur", "ur", stats, "aya_ur"):
            out.append(row(u, a, "aya", "general", "ur"))
    return out


def dolly(n, stats):
    d = load("databricks/databricks-dolly-15k")["train"]
    idx = list(range(len(d)))
    random.Random(SEED).shuffle(idx)
    out = []
    for i in idx:
        if len(out) >= n:
            break
        r = d[i]
        u = r["instruction"].strip() + (("\n\n" + r["context"].strip()) if r["context"].strip() else "")
        a = r["response"].strip()
        if len(a.split()) < 2:
            continue
        if ok_pair(u, a, "en", "en", stats, "dolly"):
            out.append(row(u, a, "dolly", r["category"], "en"))
    return out


def xlsum(lang, lang_name, n, stats, max_words=350):
    d = load("csebuetnlp/xlsum", revision="refs/convert/parquet",
             data_files={"train": f"{lang_name}/train/*.parquet"})["train"]
    idx = list(range(len(d)))
    random.Random(SEED).shuffle(idx)
    out = []
    for i in idx:
        if len(out) >= n:
            break
        r = d[i]
        art, summ = clean_text(r["text"], lang), clean_text(r["summary"], lang)
        if not (80 <= len(art.split()) <= max_words) or len(summ.split()) < 8:
            continue
        tmpl = random.Random(i).choice(SUMM_TEMPLATES[lang])
        u = tmpl.format(a=art)
        if ok_pair(u, summ, lang, lang, stats, f"xlsum_{lang}", max_chars=12000):
            out.append(row(u, summ, f"xlsum-{lang}", "summarization", lang))
    return out


REFUSAL_MARKERS = ("غیر اخلاقی", "معذرت", "میں اس میں مدد نہیں", "میں مدد نہیں کر سکتا", "بطور AI", "ایک AI",
                   "As an AI", "I'm sorry", "I am sorry", "I cannot", "I can't help")


def is_refusal(r, stats):
    """Drop refusals / moralising answers (not translations or summaries, which only copy content)."""
    if r["task"] in ("translation", "summarization"):
        return False
    a = r["completion"][0]["content"]
    if any(m in a for m in REFUSAL_MARKERS):
        stats["drop_refusal"] += 1
        return True
    return False


# ----------------------------------------------------------------------------- decontamination
def _norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def decontaminate(rows, stats):
    p = os.path.join(os.path.dirname(DATA), "eval", "eval_prompts.jsonl")
    if not os.path.exists(p):
        print("WARNING: eval/eval_prompts.jsonl missing; skipping decontamination")
        return rows
    ev = read_jsonl(p)
    keys = []
    for e in ev:
        txt = e.get("source_text") or e["prompt"]
        if e["category"] == "summarization":
            txt = e["prompt"].split("\n\n", 1)[-1]
        keys.append(set(_norm(txt).split()))
    out = []
    for r in rows:
        u = set(_norm(r["prompt"][1]["content"]).split())
        hit = False
        for k in keys:
            if not k or not u:
                continue
            inter = len(k & u)
            if inter / len(k) >= 0.8 and inter / len(u) >= 0.5:
                hit = True
                break
        if hit:
            stats["drop_overlaps_eval_prompts"] += 1
            continue
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    stats = Counter()

    # No "ethics" rows: they are mostly refusals and taught the model to refuse ordinary questions
    # ("exam preparation is unethical"). More factual QA and translation instead.
    ui, ui_trans = urdu_instruct({"qa": 6000, "generation": 3000, "reasoning": 2000,
                                  "classification": 500, "sentiment": 400, "translation": 2500}, stats)
    al_ur, al_en, al_tr = alpaca_parallel(n_ur=5000, n_en=3500, n_trans_each=1500, stats=stats)
    ay = aya_urdu(stats)
    dl = dolly(2500, stats)
    xs_ur = xlsum("ur", "urdu", 1500, stats)
    xs_en = xlsum("en", "english", 800, stats)

    rows = ui + ui_trans + al_ur + al_en + al_tr + ay + dl + xs_ur + xs_en
    rows = [r for r in rows if not is_refusal(r, stats)]
    # exact dedup on the user prompt
    seen, uniq = set(), []
    for r in rows:
        k = _norm(r["prompt"][1]["content"])
        if k in seen:
            stats["drop_duplicate_prompt"] += 1
            continue
        seen.add(k)
        uniq.append(r)
    rows = decontaminate(uniq, stats)

    rng = random.Random(SEED)
    rng.shuffle(rows)
    n_val = max(200, int(len(rows) * args.val_frac))
    val, train = rows[:n_val], rows[n_val:]
    write_jsonl(os.path.join(args.out, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out, "val.jsonl"), val)

    comp = Counter((r["source"], r["task"] if r["task"] in ("translation", "summarization") else "instr",
                    r["lang"]) for r in train)
    summary = {
        "train": len(train), "val": len(val),
        "by_response_language": dict(Counter(r["expected_lang"] for r in train)),
        "by_prompt_language": dict(Counter(r["lang"] for r in train)),
        "by_task": dict(Counter(r["task"] for r in train)),
        "by_source": dict(Counter(r["source"] for r in train)),
        "by_source_task_lang": {" / ".join(k): v for k, v in sorted(comp.items())},
        "filter_counts": dict(stats),
        "system_prompt": SYSTEM_PROMPT,
    }
    write_json(os.path.join(args.out, "stats.json"), summary)
    write_json(os.path.join(RESULTS, "sft_data_stats.json"), summary)
    import json
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
