"""Build the technical report (HTML -> PDF via headless Chrome/Edge).

  python report/build_report.py            # writes report/report.html and report/report.pdf

Every number in the tables is read from results/ and data/*/stats.json, so re-running the pipeline and this
script regenerates a consistent report. The prose lives in report/text.py.
"""
import base64
import html
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import text as T  # noqa: E402

RES = os.environ.get("REPORT_RES", os.path.join(ROOT, "results"))
RES_V1 = os.path.join(ROOT, "results_v1_no_im_end_init")


def J(*p):
    with open(os.path.join(*p), encoding="utf-8") as f:
        return json.load(f)


def JL(*p):
    with open(os.path.join(*p), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def img(path, width="100%", caption=""):
    with open(path, "rb") as f:
        b = base64.b64encode(f.read()).decode()
    return (f'<figure><img src="data:image/png;base64,{b}" style="width:{width}">'
            f'<figcaption>{caption}</figcaption></figure>')


def table(header, rows, caption="", cls=""):
    h = "".join(f"<th>{c}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<table class="{cls}">{cap}<thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def f(x, n=2):
    return "–" if x is None else f"{x:.{n}f}"


def pct(x, n=1):
    return "–" if x is None else f"{100 * x:.{n}f}%"


NAMES = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct",
         "sft_direct": "Direct SFT (ours)", "cpt_sft": "CPT → SFT (ours)"}
ORDER = ["base", "instruct", "sft_direct", "cpt_sft"]


def auto_summary(items):
    """per model: language match, Urdu-reply-to-Urdu, repetition, hit max."""
    out = {}
    for m in ORDER:
        rs = [r for r in items if r["model"] == m]
        if not rs:
            continue
        ur = [r for r in rs if r["expected_lang"] == "ur"]
        out[m] = dict(lang=sum(r["lang_match"] for r in rs) / len(rs),
                      ur=sum(r["lang_match"] for r in ur) / max(1, len(ur)),
                      rep=sum(r["rep3"] for r in rs) / len(rs),
                      hit=sum(r["hit_max"] for r in rs) / len(rs),
                      words=sum(r["words"] for r in rs) / len(rs))
    return out


def chrf_by(items_path):
    """chrF++ per model x (category, expected_lang) from the generations (sacrebleu)."""
    import sacrebleu
    gens = {}
    for m in ORDER:
        p = os.path.join(items_path, f"{m}.jsonl")
        if os.path.exists(p):
            gens[m] = JL(p)
    out = {}
    for m, rows in gens.items():
        d = {}
        for cat in ("translation", "summarization"):
            for lang in ("ur", "en"):
                rs = [r for r in rows if r["category"] == cat and r["expected_lang"] == lang]
                if rs:
                    d[(cat, lang)] = sacrebleu.corpus_chrf([r["response"] for r in rs],
                                                           [[r["reference"] for r in rs]], word_order=2).score
        out[m] = d
    return out


def esc(s, n=None):
    s = s.strip()
    if n and len(s) > n:
        s = s[:n].rstrip() + " …"
    return html.escape(s).replace("\n", "<br>")


def build():
    cpt = J(ROOT, "data", "cpt", "stats.json")
    sft = J(ROOT, "data", "sft", "stats.json")
    rq1 = J(RES, "rq1_table.json")
    ppl = J(RES, "ppl.json")
    judge = J(RES, "judge_summary.json")
    items = J(RES, "auto_metrics_items.json")
    pair = JL(RES, "judge_pairwise.jsonl")
    calib = JL(RES, "judge_calibration.jsonl") if os.path.exists(os.path.join(RES, "judge_calibration.jsonl")) else []
    absj = JL(RES, "judge_absolute.jsonl")
    cfg_cpt = J(ROOT, "runs", "cpt_ur75", "run_config.json")
    cfg_sft = J(ROOT, "runs", "sft_cpt", "run_config.json")
    cfg_sftd = J(ROOT, "runs", "sft_direct", "run_config.json")
    auto = auto_summary(items)
    chrf = chrf_by(os.path.join(RES, "generations"))
    v1_auto = auto_summary(J(RES_V1, "auto_metrics_items.json")) if os.path.exists(RES_V1) else {}
    v1_judge = J(RES_V1, "judge_summary.json") if os.path.exists(RES_V1) else {}
    gens = {m: {r["id"]: r for r in JL(RES, "generations", f"{m}.jsonl")} for m in ORDER}
    ctx = dict(cpt=cpt, sft=sft, rq1=rq1, ppl=ppl, judge=judge, auto=auto, chrf=chrf, pair=pair,
               v1_auto=v1_auto, v1_judge=v1_judge, cfg_cpt=cfg_cpt, cfg_sft=cfg_sft, cfg_sftd=cfg_sftd)

    S = []  # sections
    # ---------------------------------------------------------------- data
    u, ut, e = cpt["urdu_train_cleaning"], cpt["urdu_train_sample"], cpt["english_replay"]
    data_rows = [
        ["A1 Urdu corpus (train split), raw", f"{u['docs_in']:,}", f"{u['bytes_in'] / 1e6:,.0f} MB", "–"],
        ["&nbsp;&nbsp;– too short (&lt;200 chars)", f"−{u['drop_too_short']:,}", "", ""],
        ["&nbsp;&nbsp;– repetition / letter-fraction filters",
         f"−{u['drop_repeated_ngrams'] + u['drop_repeated_lines'] + u['drop_low_letter_fraction']:,}", "", ""],
        ["&nbsp;&nbsp;– exact + MinHash near-duplicates", f"−{u['drop_exact_duplicate'] + u['drop_near_duplicate']:,}", "", ""],
        ["A1 Urdu, clean", f"{u['kept']:,}", f"{u['kept_chars'] / 1e6:,.0f} M chars", "–"],
        ["Urdu CPT sample (shuffled prefix)", f"{ut['docs']:,}", f"{ut['words'] / 1e6:.1f} M words",
         f"{ut['tokens'] / 1e6:.0f} M ({ut['tokens_per_word']:.2f} tok/word)"],
        ["English replay: FineWeb-Edu", f"{e['train_docs']:,}", f"{e['words'] / 1e6:.1f} M words",
         f"{e['tokens'] / 1e6:.0f} M ({e['tokens_per_word']:.2f} tok/word)"],
        ["Urdu held-out test (A1 test, cleaned, decontam.)", f"{cpt['urdu_test_cleaning']['kept']:,}", "500 used", "≤1024 tok/doc"],
    ]
    S.append(T.DATA_INTRO.format(**ctx))
    S.append(table(["corpus / step", "documents", "size", "Qwen tokens"], data_rows,
                   "Table 1. CPT data. Cleaning statistics are for the Assignment-1 training split."))
    src = sft["by_source_task_lang"]
    agg = {}
    for k, v in src.items():
        so, task, lang = k.split(" / ")
        so = so.replace("alpaca-cleaned", "alpaca (en)").replace("alpaca-urdu", "alpaca (ur)")
        so = so.replace("xlsum-en", "xl-sum").replace("xlsum-ur", "xl-sum")
        a = agg.setdefault(so, {"tasks": [], "en": 0, "ur": 0})
        if task not in a["tasks"]:
            a["tasks"].append(task)
        a[lang] += v
    sft_rows = [[so, ", ".join(a["tasks"]), f"{a['en']:,}" if a["en"] else "–", f"{a['ur']:,}" if a["ur"] else "–"]
                for so, a in agg.items()]
    S.append(T.SFT_DATA.format(**ctx))
    S.append(table(["source", "tasks", "English responses", "Urdu responses"], sft_rows,
                   f"Table 2. SFT mixture: {sft['train']:,} train / {sft['val']} val rows "
                   f"({sft['by_response_language']['ur'] / sft['train']:.0%} Urdu responses).", cls="small"))
    S.append(T.EVAL_SET.format(**ctx))

    # ---------------------------------------------------------------- method
    hp = [["", "CPT (×4 Urdu shares)", "SFT (×2 starting points)"],
          ["start", "Qwen2.5-0.5B", "final CPT model (75%, 40 M) / Qwen2.5-0.5B"],
          ["adapter", f"LoRA r={cfg_cpt['lora_r']}, α={cfg_cpt['lora_alpha']}, all linear layers",
           f"LoRA r={cfg_sft['lora_r']}, α={cfg_sft['lora_alpha']}, all linear layers"],
          ["trainable params", f"{cfg_cpt['trainable_params'] / 1e6:.1f} M (6.7%)", "17.6 M (3.4%)"],
          ["data", f"{cfg_cpt['total_tokens'] / 1e6:.0f} M tokens, 1 epoch, 1024-token blocks "
                   "(final model: +30 M unseen tokens)",
           f"{cfg_sft['train_rows']:,} conversations × {cfg_sft['epochs']:.0f} epochs, ≤{cfg_sft['max_length']} tokens"],
          ["batch", f"{cfg_cpt['micro_bs']}×{cfg_cpt['grad_accum']} seqs = {cfg_cpt['tokens_per_step']:,} tokens, "
                    f"{cfg_cpt['optimizer_steps']} steps",
           f"{cfg_sft['micro_bs']}×{cfg_sft['grad_accum']} = 32 conversations, "
           f"≈{round(cfg_sft['train_rows'] * cfg_sft['epochs'] / 32, -1):,.0f} steps"],
          ["optimiser", "AdamW, lr 2e-4, cosine, 3% warm-up", "AdamW, lr 2e-4, cosine, 3% warm-up"],
          ["loss", "next-token, all tokens", "assistant tokens only (ChatML, fixed system prompt)"],
          ["precision / HW", "fp16 AMP, fp32 master; 1 T4 per run", "fp16 AMP; 1 T4 per run"],
          ["wall-clock", f"{cfg_cpt['train_seconds_this_session'] / 60:.0f} min per run (≈2.3k tok/s)",
           f"{cfg_sft['train_seconds_this_session'] / 60:.0f} / {cfg_sftd['train_seconds_this_session'] / 60:.0f} min"]]
    S.append(T.METHOD.format(**ctx))
    S.append(table(hp[0], hp[1:], "Table 3. Hyper-parameters (identical across runs of the same stage)."))

    # ---------------------------------------------------------------- RQ1
    rows = []
    for r in rq1:
        if not (r["model"] in ("base", "cpt_main") or r["model"].startswith("cpt_ur")):
            continue
        label = ("base (no CPT)" if r["model"] == "base" else
                 "<b>CPT 75%, 40 M tokens (final)</b>" if r["model"] == "cpt_main" else f"CPT {r['urdu_share']:.0%} Urdu")
        rows.append([label,
                     f(r["ur_ppl"]), f(r["ur_bpb"], 3), f(r["en_ppl"]), f(r["arc_easy"], 3), f(r["hellaswag"], 3),
                     f(r["urdummlu"], 3)])
    S.append(T.RQ1.format(**ctx))
    S.append(table(["model", "Urdu PPL ↓", "Urdu bits/byte ↓", "English PPL ↓", "ARC-Easy", "HellaSwag", "UrduMMLU"],
                   rows, "Table 4. RQ1: held-out perplexity (500 docs per language, first 1024 tokens) and zero-shot "
                         "accuracy (1,000 items each; ±≈3 pp 95% CI)."))
    S.append(img(os.path.join(RES, "figures", "cpt_loss_curves.png"), "88%",
                 "Figure 1. CPT training loss and held-out Urdu / English loss (64 blocks each, every 50 steps)."))
    S.append(img(os.path.join(RES, "figures", "rq1_urdu_share_tradeoff.png"), "88%",
                 "Figure 2. RQ1 trade-off: Urdu perplexity keeps falling with more Urdu, English perplexity rises "
                 "sharply only when the English replay is removed."))
    S.append(T.RQ1_DISCUSSION.format(**ctx))

    # ---------------------------------------------------------------- RQ2 / main results
    S.append(T.RQ2_INTRO.format(**ctx))
    S.append(img(os.path.join(RES, "figures", "sft_loss_curves.png"), "60%",
                 "Figure 3. SFT loss (assistant tokens). The saw-tooth in training loss comes from length-grouped "
                 "batching; validation loss is the comparable signal."))
    jr = []
    for m in ORDER:
        j = judge.get(m)
        if not j:
            continue
        cats = j.get("by_cat", {})
        jr.append([NAMES[m], f"{j['overall']:.2f} [{j['ci'][0]:.2f}, {j['ci'][1]:.2f}]", f(j["urdu_prompts"]),
                   f(j["english_prompts"]), f(j["accuracy"]), f(j["fluency"]), f(j["instruction"])])
    S.append(table(["model", "judge overall [95% CI]", "Urdu prompts", "English prompts", "accuracy", "fluency",
                    "instruction"], jr, "Table 5. LLM-as-a-Judge (Qwen2.5-7B-Instruct, 4-bit), mean 1–5 over 72 "
                                        "prompts (36 Urdu / 36 English); bootstrap CI."))
    S.append(T.judge_cat_table(absj, NAMES, ORDER, table))
    ar = []
    for m in ORDER:
        a, c = auto.get(m), chrf.get(m, {})
        if not a:
            continue
        ar.append([NAMES[m], pct(a["lang"], 0), pct(a["ur"], 0), f(c.get(("translation", "ur")), 1),
                   f(c.get(("translation", "en")), 1), f(c.get(("summarization", "ur")), 1),
                   f(c.get(("summarization", "en")), 1), pct(a["rep"], 0), pct(a["hit"], 0)])
    S.append(table(["model", "lang. match", "Urdu when Urdu expected", "chrF++ en→ur", "chrF++ ur→en", "chrF++ sum-ur",
                    "chrF++ sum-en", "repeated 3-grams", "hit 384-token cap"], ar,
                   "Table 7. Automatic metrics on the same 72 generations: language match by script, corpus-level chrF++ against references, share of repeated word 3-grams, share of answers that hit the 384-token cap.", cls="small"))
    S.append(T.pairwise(pair, table))
    if calib:
        S.append(T.calib_table(calib, table))
    S.append(T.RQ2_DISCUSSION.format(**ctx))

    # ---------------------------------------------------------------- qualitative + failures
    S.append(T.QUAL_INTRO)
    for ex_id, note in T.EXAMPLES:
        if ex_id not in gens["cpt_sft"]:
            continue
        g0 = gens["cpt_sft"][ex_id]
        cells = [f'<div class="exprompt"><b>{ex_id}</b>: <bdi>{esc(g0["prompt"], 300)}</bdi></div>']
        for m in T.EXAMPLE_MODELS:
            cells.append(f'<div class="exans"><b>{NAMES[m]}:</b> <bdi>{esc(gens[m][ex_id]["response"], 260)}</bdi></div>')
        cells.append(f'<div class="exnote">{note}</div>')
        S.append('<div class="example">' + "".join(cells) + "</div>")
    S.append(T.FAILURES.format(**ctx))
    S.append(T.LIMITS.format(**ctx))
    S.append(T.CONCLUSION.format(**ctx))
    S.append(T.APPENDIX.format(**ctx))

    body = "\n".join(S)
    out_html = os.path.join(HERE, "report.html")
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(T.PAGE.format(css=T.CSS, title=T.TITLE, authors=T.AUTHORS, abstract=T.ABSTRACT.format(**ctx),
                               body=body))
    print("wrote", out_html)
    return out_html


def to_pdf(out_html):
    cands = [shutil.which("chrome"), shutil.which("msedge"),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
    exe = next((c for c in cands if c and os.path.exists(c)), None)
    if not exe:
        print("no Chrome/Edge found; open report.html and print to PDF")
        return
    pdf = os.path.join(HERE, "report.pdf")
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    "file:///" + out_html.replace("\\", "/")], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", pdf)


if __name__ == "__main__":
    to_pdf(build())
