"""Aggregate all results into tables (results/tables.md, results/*.csv) and figures (results/figures/).

Inputs (whatever exists is used):
  runs/cpt_*/log_history.jsonl, runs/sft_*/log_history.jsonl   loss curves
  results/ppl.json, results/benchmarks.json                     RQ1 (Urdu share vs Urdu/English ability)
  results/generations/*.jsonl                                    automatic metrics
  results/judge_absolute.jsonl, results/judge_pairwise.jsonl     LLM-as-a-Judge

Automatic metrics per generation: chrF++ against the reference (translation, summarization),
language match (response script = expected language), 3-gram repetition rate, empty / truncated.

  python -m src.analyze --runs_dir runs --results_dir results
"""
import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict

import numpy as np

from .common import detect_lang, read_json, read_jsonl, write_json

MODEL_ORDER = ["base", "instruct", "sft_direct", "cpt_sft"]
MODEL_LABEL = {"base": "Qwen2.5-0.5B (base)", "instruct": "Qwen2.5-0.5B-Instruct",
               "sft_direct": "Direct SFT (ours)", "cpt_sft": "CPT → SFT (ours)"}
COLORS = {"base": "#9aa0a6", "instruct": "#4c78a8", "sft_direct": "#f58518", "cpt_sft": "#54a24b"}


# ------------------------------------------------------------------ helpers
def rep_rate(text, n=3):
    w = text.split()
    if len(w) < n + 1:
        return 0.0
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


def bootstrap_ci(vals, iters=2000, seed=0):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(iters))
    return sum(vals) / len(vals), means[int(0.025 * iters)], means[int(0.975 * iters)]


def load_logs(run_dir):
    p = os.path.join(run_dir, "log_history.jsonl")
    if not os.path.exists(p):
        return []
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    # a resumed run appends again: keep the last record per (step, kind)
    seen = {}
    for r in rows:
        kind = "train" if "loss" in r else ("eval" if any(k.startswith("eval_") and k.endswith("loss") for k in r) else "other")
        key = (r.get("step"), kind, tuple(sorted(k for k in r if k.startswith("eval_") and k.endswith("loss"))))
        seen[key] = r
    return sorted(seen.values(), key=lambda r: r.get("step", 0))


# ------------------------------------------------------------------ automatic metrics
def auto_metrics(gen_dir):
    import sacrebleu
    rows = []
    for p in sorted(glob.glob(os.path.join(gen_dir, "*.jsonl"))):
        for r in read_jsonl(p):
            resp = r["response"]
            m = dict(id=r["id"], model=r["model"], category=r["category"], lang=r["lang"],
                     expected_lang=r["expected_lang"], lang_match=float(detect_lang(resp) == r["expected_lang"]),
                     empty=float(len(resp.strip()) == 0), rep3=rep_rate(resp), hit_max=float(r.get("hit_max_tokens", False)),
                     words=len(resp.split()))
            if r["category"] in ("translation", "summarization"):
                m["chrf"] = sacrebleu.sentence_chrf(resp, [r["reference"]], word_order=2).score
            rows.append(m)
    return rows


def group_mean(rows, key, by):
    g = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            g[tuple(r[b] for b in by)].append(r[key])
    return {k: float(np.mean(v)) for k, v in g.items()}


# ------------------------------------------------------------------ figures
def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3})
    return plt


def fig_cpt_curves(runs_dir, fig_dir):
    plt = plt_setup()
    runs = sorted(glob.glob(os.path.join(runs_dir, "cpt_ur*")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for rd in runs:
        name = os.path.basename(rd)
        logs = load_logs(rd)
        tr = [(r["step"], r["loss"]) for r in logs if "loss" in r]
        eu = [(r["step"], r["eval_ur_loss"]) for r in logs if "eval_ur_loss" in r]
        ee = [(r["step"], r["eval_en_loss"]) for r in logs if "eval_en_loss" in r]
        for ax, pts in zip(axes, (tr, eu, ee)):
            if pts:
                ax.plot(*zip(*pts), label=name.replace("cpt_", ""), lw=1.4, marker="o" if ax is not axes[0] else None, ms=2.5)
    for ax, t in zip(axes, ("CPT training loss (mixed)", "Held-out Urdu loss", "Held-out English loss")):
        ax.set_title(t)
        ax.set_xlabel("optimizer step")
    axes[0].set_ylabel("cross-entropy (nats/token)")
    axes[2].legend(title="Urdu share", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cpt_loss_curves.png"))
    plt.close(fig)


def fig_sft_curves(runs_dir, fig_dir):
    plt = plt_setup()
    runs = [r for r in (os.path.join(runs_dir, "sft_direct"), os.path.join(runs_dir, "sft_cpt")) if os.path.isdir(r)]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for rd, key in zip(runs, ("sft_direct", "cpt_sft")):
        logs = load_logs(rd)
        tr = [(r["step"], r["loss"]) for r in logs if "loss" in r]
        ev = [(r["step"], r["eval_loss"]) for r in logs if "eval_loss" in r]
        if tr:
            axes[0].plot(*zip(*tr), label=MODEL_LABEL[key], color=COLORS[key], lw=1.4)
        if ev:
            axes[1].plot(*zip(*ev), label=MODEL_LABEL[key], color=COLORS[key], lw=1.4, marker="o", ms=2.5)
    axes[0].set_title("SFT training loss (assistant tokens)")
    axes[1].set_title("SFT validation loss")
    for ax in axes:
        ax.set_xlabel("optimizer step")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "sft_loss_curves.png"))
    plt.close(fig)


def rq1_table(results_dir):
    ppl = read_json(os.path.join(results_dir, "ppl.json")) if os.path.exists(os.path.join(results_dir, "ppl.json")) else {}
    bench_p = os.path.join(results_dir, "benchmarks.json")
    bench = read_json(bench_p) if os.path.exists(bench_p) else {}
    rows = []
    for name in sorted(set(ppl) | set(bench), key=lambda n: (n != "base", not n.startswith("cpt_ur"), int(re.sub(r"\D", "", n) or 0), n)):
        frac = 0.0 if name == "base" else (int(m.group(1)) / 100 if (m := re.search(r"ur(\d+)", name)) else None)
        r = dict(model=name, urdu_share=frac)
        if name in ppl:
            r.update(ur_ppl=ppl[name]["ur"]["ppl"], en_ppl=ppl[name]["en"]["ppl"],
                     ur_bpb=ppl[name]["ur"]["bits_per_byte"], en_bpb=ppl[name]["en"]["bits_per_byte"])
        for t in ("arc_easy", "hellaswag", "urdummlu"):
            if name in bench and t in bench[name]:
                r[t] = bench[name][t]["acc_norm"]
        rows.append(r)
    return rows


def fig_rq1(rows, fig_dir):
    plt = plt_setup()
    pts = sorted([r for r in rows if r.get("urdu_share") is not None and r["model"].startswith(("base", "cpt_ur"))
                  and "ur_ppl" in r], key=lambda r: r["urdu_share"])
    if len(pts) < 2:
        return
    base = next((r for r in pts if r["model"] == "base"), None)
    cpts = [r for r in pts if r["model"] != "base"]
    x = [r["urdu_share"] * 100 for r in cpts]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].plot(x, [r["ur_ppl"] for r in cpts], "o-", color="#54a24b", label="after CPT")
    axes[1].plot(x, [r["en_ppl"] for r in cpts], "o-", color="#4c78a8", label="after CPT")
    if base:
        axes[0].axhline(base["ur_ppl"], ls="--", color="#9aa0a6", label="base model")
        axes[1].axhline(base["en_ppl"], ls="--", color="#9aa0a6", label="base model")
    axes[0].set_title("Urdu held-out perplexity ↓")
    axes[1].set_title("English held-out perplexity ↓")
    for t, c in (("arc_easy", "#4c78a8"), ("hellaswag", "#72b7b2"), ("urdummlu", "#54a24b")):
        ys = [r.get(t) for r in cpts]
        if any(y is not None for y in ys):
            axes[2].plot(x, ys, "o-", color=c, label=t)
            if base and base.get(t) is not None:
                axes[2].axhline(base[t], ls=":", color=c, alpha=0.7)
    axes[2].set_title("Zero-shot accuracy (dotted = base)")
    for ax in axes:
        ax.set_xlabel("Urdu share of CPT tokens (%)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "rq1_urdu_share_tradeoff.png"))
    plt.close(fig)


def fig_judge(judge_rows, fig_dir):
    plt = plt_setup()
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in judge_rows)]
    if not models:
        return
    cells = [(c, l) for c in ("qa", "summarization", "translation") for l in ("ur", "en")]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        means, lo, hi = [], [], []
        for c, l in cells:
            mu, a, b = bootstrap_ci([r["score"] for r in judge_rows if r["model"] == m and r["category"] == c and r["lang"] == l])
            means.append(mu); lo.append(mu - a); hi.append(b - mu)
        xs = np.arange(len(cells)) + (k - (len(models) - 1) / 2) * w
        ax.bar(xs, means, w, yerr=[lo, hi], capsize=2, color=COLORS[m], label=MODEL_LABEL[m])
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{c}\n(prompt: {'Urdu' if l == 'ur' else 'English'})" for c, l in cells])
    ax.set_ylim(1, 5)
    ax.set_ylabel("judge score (1-5)")
    ax.set_title("LLM-as-a-Judge (Qwen2.5-7B-Instruct, reference-guided), mean ± 95% bootstrap CI")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "judge_scores.png"))
    plt.close(fig)


# ------------------------------------------------------------------ markdown tables
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def fmt(v, d=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    R = args.results_dir
    fig_dir = os.path.join(R, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    md = ["# Results tables (generated by src/analyze.py)\n"]

    fig_cpt_curves(args.runs_dir, fig_dir)
    fig_sft_curves(args.runs_dir, fig_dir)

    # RQ1
    rq1 = rq1_table(R)
    if rq1:
        fig_rq1(rq1, fig_dir)
        md.append("## RQ1 – Urdu share in CPT vs Urdu / English ability\n")
        md.append(md_table(["model", "Urdu share", "Urdu PPL ↓", "English PPL ↓", "Urdu bits/byte", "ARC-Easy",
                            "HellaSwag", "UrduMMLU"],
                           [[r["model"], fmt(r["urdu_share"] * 100 if r["urdu_share"] is not None else None, 0) + "%",
                             fmt(r.get("ur_ppl")), fmt(r.get("en_ppl")), fmt(r.get("ur_bpb"), 3),
                             fmt(r.get("arc_easy"), 3), fmt(r.get("hellaswag"), 3), fmt(r.get("urdummlu"), 3)]
                            for r in rq1]))
        write_json(os.path.join(R, "rq1_table.json"), rq1)

    # automatic metrics
    gen_dir = os.path.join(R, "generations")
    if glob.glob(os.path.join(gen_dir, "*.jsonl")):
        am = auto_metrics(gen_dir)
        write_json(os.path.join(R, "auto_metrics_items.json"), am)
        models = [m for m in MODEL_ORDER if any(r["model"] == m for r in am)] + \
                 sorted({r["model"] for r in am} - set(MODEL_ORDER))
        rows = []
        for m in models:
            mr = [r for r in am if r["model"] == m]
            def mean_of(key, flt=lambda r: True):
                v = [r[key] for r in mr if key in r and flt(r)]
                return float(np.mean(v)) if v else None
            rows.append([MODEL_LABEL.get(m, m),
                         fmt(100 * mean_of("lang_match"), 1) + "%",
                         fmt(100 * mean_of("lang_match", lambda r: r["lang"] == "ur" and r["category"] != "translation"), 1) + "%",
                         fmt(mean_of("chrf", lambda r: r["id"].startswith("tr_en2ur")), 1),
                         fmt(mean_of("chrf", lambda r: r["id"].startswith("tr_ur2en")), 1),
                         fmt(mean_of("chrf", lambda r: r["id"].startswith("sum_ur")), 1),
                         fmt(mean_of("chrf", lambda r: r["id"].startswith("sum_en")), 1),
                         fmt(100 * mean_of("rep3"), 1) + "%",
                         fmt(100 * mean_of("hit_max"), 1) + "%"])
        md.append("\n## Automatic metrics on the 72 evaluation prompts\n")
        md.append(md_table(["model", "language match (all)", "Urdu reply to Urdu prompt", "chrF++ en→ur",
                            "chrF++ ur→en", "chrF++ summ. ur", "chrF++ summ. en", "repeated 3-grams",
                            "hit max length"], rows))

    # judge
    jp = os.path.join(R, "judge_absolute.jsonl")
    if os.path.exists(jp):
        jr = [r for r in read_jsonl(jp) if r.get("score") is not None]
        fig_judge(jr, fig_dir)
        models = [m for m in MODEL_ORDER if any(r["model"] == m for r in jr)]
        rows = []
        summary = {}
        for m in models:
            mr = [r for r in jr if r["model"] == m]
            cell = []
            for c in ("qa", "summarization", "translation"):
                for l in ("ur", "en"):
                    cell.append(fmt(np.mean([r["score"] for r in mr if r["category"] == c and r["lang"] == l]) if
                                    any(r["category"] == c and r["lang"] == l for r in mr) else None))
            mu, lo, hi = bootstrap_ci([r["score"] for r in mr])
            mu_ur = np.mean([r["score"] for r in mr if r["lang"] == "ur"])
            mu_en = np.mean([r["score"] for r in mr if r["lang"] == "en"])
            summary[m] = dict(overall=mu, ci=[lo, hi], urdu_prompts=mu_ur, english_prompts=mu_en,
                              accuracy=np.mean([r["accuracy"] for r in mr]), fluency=np.mean([r["fluency"] for r in mr]),
                              instruction=np.mean([r["instruction"] for r in mr]))
            rows.append([MODEL_LABEL[m], f"{mu:.2f} [{lo:.2f}, {hi:.2f}]", fmt(mu_ur), fmt(mu_en)] + cell +
                        [fmt(summary[m]["accuracy"]), fmt(summary[m]["fluency"]), fmt(summary[m]["instruction"])])
        md.append("\n## LLM-as-a-Judge (1–5, reference-guided)\n")
        md.append(md_table(["model", "overall [95% CI]", "Urdu prompts", "English prompts", "QA ur", "QA en",
                            "Summ. ur", "Summ. en", "Transl. ur→en", "Transl. en→ur", "accuracy", "fluency",
                            "instruction"], rows))
        md.append("\n(Translation columns are labelled by direction: prompts in Urdu ask for ur→en, prompts in English for en→ur.)")
        write_json(os.path.join(R, "judge_summary.json"), {k: {kk: (float(vv) if not isinstance(vv, list) else vv)
                                                               for kk, vv in v.items()} for k, v in summary.items()})

    cp = os.path.join(R, "judge_calibration.jsonl")
    if os.path.exists(cp):
        cr = [r for r in read_jsonl(cp) if r.get("score") is not None]
        rows = []
        for m in ("reference", "mismatched"):
            mr = [r for r in cr if r["model"] == m]
            if not mr:
                continue
            rows.append([m] + [fmt(np.mean([r[k] for r in mr if r["lang"] == l]) if any(r["lang"] == l for r in mr) else None)
                               for l in ("ur", "en") for k in ("accuracy", "fluency", "instruction")])
        md.append("\n## Judge calibration (known-quality answers)\n")
        md.append(md_table(["pseudo-model", "Urdu acc.", "Urdu flu.", "Urdu instr.", "English acc.", "English flu.",
                            "English instr."], rows))

    pp = os.path.join(R, "judge_pairwise.jsonl")
    if os.path.exists(pp):
        pr = read_jsonl(pp)
        a, b = pr[0]["model_a"], pr[0]["model_b"]
        rows = []
        for label, flt in (("all", lambda r: True), ("Urdu prompts", lambda r: r["lang"] == "ur"),
                           ("English prompts", lambda r: r["lang"] == "en"),
                           ("QA", lambda r: r["category"] == "qa"),
                           ("summarization", lambda r: r["category"] == "summarization"),
                           ("translation", lambda r: r["category"] == "translation")):
            sub = [r for r in pr if flt(r)]
            wa = sum(r["winner"] == a for r in sub)
            wb = sum(r["winner"] == b for r in sub)
            rows.append([label, str(len(sub)), str(wa), str(wb), str(len(sub) - wa - wb)])
        md.append(f"\n## Pairwise judge: {MODEL_LABEL.get(a, a)} vs {MODEL_LABEL.get(b, b)} "
                  "(win = wins in both answer orders)\n")
        md.append(md_table(["subset", "n", f"{a} wins", f"{b} wins", "ties / inconsistent"], rows))
        # sign test on decisive items
        wa = sum(r["winner"] == a for r in pr)
        wb = sum(r["winner"] == b for r in pr)
        if wa + wb:
            from math import comb
            n, k = wa + wb, max(wa, wb)
            p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n)
            md.append(f"\nTwo-sided sign test on the {n} decisive items: p = {p:.4f}")

    with open(os.path.join(R, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(md))
    print("\nfigures:", sorted(os.listdir(fig_dir)))


if __name__ == "__main__":
    main()
