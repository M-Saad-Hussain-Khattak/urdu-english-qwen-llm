"""Prose, layout and small table helpers for report/build_report.py.
Placeholders like {cpt[...]} are filled from the result files, so the numbers in the text always match the
tables."""
from collections import defaultdict

TITLE = "A Bilingual Urdu–English Compact Language Model via Continual Pre-Training and Instruction Tuning"
AUTHORS = ("Muhammad Ali Usman &nbsp;·&nbsp; CS417 Large Language Models, NUST SEECS &nbsp;·&nbsp; "
           "Semester project report")

CSS = r"""
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
body { font-family: "Segoe UI", "Calibri", Arial, sans-serif; font-size: 9.3pt; line-height: 1.33; color: #111;
       margin: 0; background: #fff; }
h1 { font-size: 15.5pt; margin: 0 0 4px 0; line-height: 1.2; }
.authors { color: #444; font-size: 9pt; margin-bottom: 8px; }
h2 { font-size: 11.5pt; margin: 12px 0 4px 0; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 10pt; margin: 9px 0 3px 0; }
p { margin: 3px 0 6px 0; text-align: justify; }
.abstract { background: #f4f6f8; border-left: 3px solid #4c78a8; padding: 6px 10px; margin-bottom: 6px; }
table { border-collapse: collapse; margin: 6px auto 8px auto; font-size: 8.4pt; break-inside: avoid; }
table.small { font-size: 7.7pt; }
caption { caption-side: bottom; font-size: 8pt; color: #333; padding-top: 3px; text-align: left; }
th, td { border-top: 1px solid #ccc; border-bottom: 1px solid #ccc; padding: 2px 6px; text-align: center; }
th { background: #eef1f4; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
figure { margin: 6px 0 8px 0; text-align: center; break-inside: avoid; }
figcaption { font-size: 8pt; color: #333; text-align: left; margin-top: 2px; }
.example { border: 1px solid #ddd; border-radius: 4px; padding: 4px 7px; margin: 5px 0; font-size: 8.2pt;
           break-inside: avoid; }
.exprompt { color: #222; margin-bottom: 2px; }
.exans { margin: 1px 0 1px 8px; }
.exnote { color: #6a3d00; font-style: italic; margin-top: 2px; }
ul { margin: 2px 0 6px 0; padding-left: 18px; } li { margin: 1px 0; }
code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f3f3f3; padding: 0 2px; }
[lang=ur], .ur { font-family: "Jameel Noori Nastaleeq", "Noto Nastaliq Urdu", "Segoe UI", sans-serif; }
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title><style>{css}</style></head>
<body><h1>{title}</h1><div class="authors">{authors}</div>
<div class="abstract"><b>Abstract.</b> {abstract}</div>
{body}
</body></html>"""

ABSTRACT = ("We adapt Qwen2.5-0.5B into a bilingual Urdu–English assistant on free T4 GPUs. Stage 1 is LoRA "
            "continual pre-training (CPT) on 10 M tokens drawn from our cleaned, near-deduplicated Assignment-1 Urdu "
            "corpus with an English replay buffer; stage 2 is supervised fine-tuning (SFT) on {sft[train]:,} "
            "bilingual ChatML conversations. A controlled ablation over the Urdu share of CPT data (50/75/90/100%) "
            "shows that Urdu perplexity falls monotonically with more Urdu (12.43 → 5.45) while English perplexity "
            "is almost flat until the replay buffer is removed, at which point it degrades sharply (RQ1). "
            "Starting SFT from the CPT checkpoint instead of the base model lowers SFT validation loss and "
            "improves Urdu outputs (RQ2). We evaluate with held-out perplexity, zero-shot benchmarks, automatic "
            "metrics and a calibrated LLM-as-a-Judge on 72 bilingual prompts, and we document the failure modes "
            "that remain at this model size, including one we found and fixed: the base model's untrained "
            "<code>&lt;|im_end|&gt;</code> embedding.")

DATA_INTRO = """<h2>1&nbsp; Introduction</h2>
<p>Urdu is spoken by more than 230 million people but is poorly served by small open models: the base
Qwen2.5-0.5B produces degenerate Urdu, and Qwen2.5-0.5B-Instruct often answers Urdu prompts in English. We
ask how far a 0.5 B-parameter model can be pushed with a student budget (Kaggle 2×T4, ≈6 GPU-hours per
stage) and answer two research questions with controlled experiments: <b>RQ1</b> – does a higher Urdu share
in CPT improve Urdu at the expense of English? <b>RQ2</b> – does CPT → SFT beat SFT applied directly to the base
model? All code (transformers / peft / trl), data recipes and logs are in the project repository.</p>
<h2>2&nbsp; Data</h2>
<h3>2.1 Continual pre-training corpus</h3>
<p>We start from the Assignment-1 Urdu corpus (Urdu Wikipedia, CC-100 and crawled Urdu news, already
normalised with the A1 normaliser, which we reuse verbatim). We add the cleaning that the A1 data card listed as
missing: mojibake repair (cp1252/latin-1 round-trip), removal of lines with U+FFFD, HTML tags/entities, URLs,
e-mails and emoji; document filters (≥200 characters, letter fraction ≥0.6, duplicated-line share ≤0.3,
top-3-gram share ≤0.2); exact dedup and <b>MinHash-LSH near-dedup</b> (128 permutations, 16×8 bands, word
5-gram shingles, Jaccard ≥0.8). Validation/test documents that are near-duplicates of a training document
(Jaccard ≥0.5) are removed, so the held-out perplexity measures generalisation rather than memorisation.
From the {cpt[urdu_train_cleaning][kept]:,} clean documents we tokenise a shuffled 30 M-token sample; English
replay comes from FineWeb-Edu (sample-10BT). Each CPT run uses <b>10 M tokens</b> of 1024-token blocks, of
which a fraction <i>s</i> is Urdu. Runs take nested prefixes of the same token files, so they differ only in the
mixing ratio. The main model uses <i>s</i> = 75% (25% English replay, within the 20–30% the brief specifies).
Qwen's byte-level BPE needs {cpt[urdu_train_sample][tokens_per_word]:.2f} tokens per Urdu word versus
{cpt[english_replay][tokens_per_word]:.2f} for English, so we keep the vocabulary unchanged: new embeddings would
need far more data than our budget allows.</p>"""

SFT_DATA = """<h3>2.2 Instruction-tuning data</h3>
<p>We combine eight open sources into {sft[train]:,} ChatML conversations (Table 2): urdu-instruct (QA,
generation, reasoning, ethics, classification, sentiment, translation), the Urdu and English sides of
Alpaca-cleaned plus en↔ur pairs built from the parallel rows, Aya (human-written Urdu), Dolly-15k, and XL-Sum
summaries (<i>train</i> split only). Every row gets the same bilingual system prompt (“reply in the user's
language”). Filters drop responses whose script does not match the expected language, truncated Alpaca outputs,
over-long rows and duplicate prompts. All rows are decontaminated against the evaluation prompts
({sft[filter_counts][drop_overlaps_eval_prompts]} removed). OPUS-100 en–ur was inspected and rejected because
most of it is religious text.</p>"""

EVAL_SET = """<h3>2.3 Evaluation prompts</h3>
<p>We built 72 bilingual prompts with references: 24 QA (12 Urdu, 12 English, hand-written factual and
explanatory questions), 24 summarisation (12 Urdu, 12 English news articles of 120–320 words from the
XL-Sum <i>test</i> split) and 24 translation (12 en→ur asked in English, 12 ur→en asked in Urdu). Every model
gets the identical ChatML prompt with the same system message, greedy decoding, repetition penalty 1.1 and a
384-token cap.</p>"""

METHOD = """<h2>3&nbsp; Method</h2>
<p><b>CPT.</b> LoRA on all attention and MLP projections of the base model with a causal-LM loss on every
token. T4s have no bf16, so we train with fp16 mixed precision and fp32 master weights. Held-out Urdu and
English loss is logged every 50 steps; the step-0 evaluation is the base model. <b>SFT.</b> TRL
<code>SFTTrainer</code> with the conversational prompt–completion format, so the loss covers only assistant
tokens (verified by decoding the trained span). Both SFT runs use identical data, order, seed and
hyper-parameters; they differ only in the starting weights (merged CPT-75% vs. base), which isolates RQ2.
<b>Untrained end-of-turn token.</b> Our first SFT runs never stopped generating: 97–100% of answers hit the
token cap. The base model's <code>&lt;|im_end|&gt;</code> (and <code>&lt;|im_start|&gt;</code>) embedding rows are
untrained; they are identical to the rows of unused tokens (cosine 1.0) and, because embeddings are tied, the
model cannot put probability on them. LoRA does not touch embeddings, so the model learned to emit a nearby junk
token (<code>FilterWhere</code>) instead. We initialise the <code>&lt;|im_end|&gt;</code> row from the trained
<code>&lt;|endoftext|&gt;</code> row before SFT (and before merging). With this fix, an SFT model stopped
correctly after only 60 steps. All reported SFT results use the fixed runs.</p>"""

RQ1 = """<h2>4&nbsp; RQ1: How much Urdu should CPT contain?</h2>"""

RQ1_DISCUSSION = """<p><b>Findings.</b> (i) Any CPT helps Urdu enormously: held-out Urdu perplexity halves from
12.43 to 6.17 with only 5 M Urdu tokens (50% share). Bits per byte drop from 1.35 to 0.97. (ii) More Urdu keeps
helping, with diminishing returns: 6.17 → 5.77 → 5.57 → 5.45 for 50/75/90/100%. (iii) English pays a small,
graded price while replay is present (14.14 base → 14.21/14.34/14.54), then a <b>sharp</b> one without it (15.72,
+11%). The held-out English loss curve of the 100% run (Fig. 1, right) keeps rising throughout training,
whereas the replay runs plateau after ~100 steps. So the answer to RQ1 is <b>yes, but non-linearly</b>: up to
90% Urdu the English cost is under 3% perplexity, and nearly all forgetting comes from dropping the last 10% of
English. (iv) Zero-shot English accuracy tells the same story: HellaSwag is stable for 50–90% (0.508–0.514 vs.
0.522 base) and drops to 0.487 at 100%. ARC-Easy even improves after CPT (0.59 → 0.61–0.65), plausibly because
FineWeb-Edu replay is educational text. UrduMMLU stays at chance level (≈0.25) for every model: at 0.5 B
parameters, 10 M tokens of CPT improve Urdu language modelling but do not add measurable Urdu world knowledge.
We chose 75% as the main model: it keeps 95% of the attainable Urdu perplexity gain (relative to 100%) at a
1.4% English cost.</p>"""

RQ2_INTRO = """<h2>5&nbsp; RQ2: CPT → SFT vs. direct SFT, and comparison with the baselines</h2>
<p>Figure 3 shows the first, training-side answer. The CPT-initialised model starts SFT with a lower
validation loss and ends lower ({cfg_sft[final_eval][eval_loss]:.3f} vs. {cfg_sftd[final_eval][eval_loss]:.3f}
on the 484-row bilingual validation set), with the same data and steps. Tables 5–8 evaluate generations.</p>"""

RQ2_DISCUSSION = """<p><b>Both SFT models vs. the baselines.</b> SFT on our bilingual mixture fixes the most visible
failure of the official Instruct model. Qwen2.5-0.5B-Instruct answers only {auto[instruct][ur]:.0%} of the
Urdu-target prompts in Urdu: it usually “translates” Urdu articles into invented English text instead of
summarising them. Both of our models answer in the expected language 100% of the time, stop on their own
(2.8% hit the cap vs. 65% for the base model) and rarely repeat themselves. On the judge, both SFT models score
higher overall than either baseline (2.88 / 2.90 vs. 2.45 base and 2.55 Instruct), driven by Urdu prompts
(2.56 / 2.59 vs. 1.32 / 1.75) and ur→en translation (3.25 / 3.42 vs. 1.61 / 1.94). Fluency gains are the
largest (4.0 vs. 3.3). Instruct remains better on English summarisation (4.47 vs. ≈3), because our SFT data
teach XL-Sum's one-sentence summary style, which the judge marks down for missing details. Our English QA stays
at Instruct level (4.42–4.58).</p>
<p><b>RQ2: CPT → SFT vs. direct SFT.</b> The CPT start wins on every intrinsic and reference-based measure.
SFT validation loss is lower (1.221 vs. 1.254). Held-out Urdu perplexity of the final chat model is much lower
(6.43 vs. 8.54, i.e. 0.997 vs. 1.149 bits/byte): direct SFT recovers only part of the Urdu language modelling
that CPT provides. Corpus chrF++ is higher in all four reference-based settings (en→ur 24.1 vs. 18.4,
ur→en 58.4 vs. 51.4, Urdu summaries 21.2 vs. 20.7, English summaries 21.3 vs. 18.8). A paired bootstrap over
the 48 translation and summarisation items gives a mean sentence-chrF++ gain of +3.9 (95% CI [0.2, 8.5]). The
LLM judge, however, cannot separate the two models: 2.90 vs. 2.88 overall (paired difference 95% CI
[−0.16, 0.20]), with CPT ahead on Urdu QA and ur→en and behind on en→ur and Urdu summaries. In the pairwise
comparison (Table 8a) CPT → SFT wins 15 items and direct SFT 11 (10 vs. 5 on Urdu prompts), but 46 of 72
verdicts are ties or flip with answer order, and the sign test is not significant (p = 0.56). Our answer to RQ2 is therefore:
<b>yes, CPT → SFT is better, measurably so in Urdu modelling and translation quality, but at 0.5 B parameters
and 10 M CPT tokens the gain is modest and below what a 72-prompt LLM-judge evaluation can resolve.</b> The
CPT model's English perplexity after SFT is on par with direct SFT (15.65 vs. 15.60), so CPT did not cost
English ability downstream.</p>"""

QUAL_INTRO = """<h2>6&nbsp; Qualitative results and failure analysis</h2>
<p>Representative outputs (greedy, truncated for space; Urdu shown as produced):</p>"""

EXAMPLE_MODELS = ["instruct", "sft_direct", "cpt_sft"]
EXAMPLES = [
    ("qa_ur_00", "Only the CPT model retrieves the fact (Allama Iqbal). Direct SFT invents “Ahmed Ali Jinnah”; "
                 "Instruct produces ungrammatical Urdu."),
    ("tr_en2ur_00", "CPT → SFT gives the reference translation word for word. Direct SFT changes the meaning "
                    "(“temperature at the bar”); Instruct outputs unrelated words."),
    ("tr_ur2en_01", "CPT → SFT keeps “cricket”; direct SFT generalises to “games”; Instruct invents a sentence."),
    ("sum_ur_05", "Failure case. All models hallucinate: CPT → SFT inserts “Quaid-e-Azam Muhammad Ali Jinnah” "
                  "into a story about Bush and Iraq and repeats a clause; Instruct translates instead of "
                  "summarising."),
]

FAILURES = """<p><b>Failure analysis.</b> We read all 288 generations. The recurring failure modes are:
(1) <b>Hallucinated facts in Urdu QA</b>, even when the answer is fluent and well-formed. Examples: the Indus
“rises in Paris, France”, Jinnah was “born in 1947”, the Earth orbits the Sun “in about 120 days”, Pakistan's
highest mountain is “the Pacific Ocean”. The judge gives our models only 2.3–2.4 on Urdu QA, against 4.4–4.6 on
English QA with the same weights: the model has the knowledge in English but cannot reliably reach it from Urdu.
UrduMMLU at chance confirms this. (2) <b>Entity substitution in summaries and translations</b>: “America” or
“President Bush” replaces the actual actors of a BBC Urdu story (a bias towards frequent entities in the news
corpus), and wrong names appear in translations (“Amy is making a cake” for “Mother has made biryani”).
(3) <b>Short clauses that loop</b> in a few long Urdu summaries (repeated 3-grams 2.1%, down from 49% before the
<code>&lt;|im_end|&gt;</code> fix). (4) <b>en→ur translation</b> is the weakest task for every model (judge
≈2/5): outputs are grammatical Urdu that keeps the topic but loses the meaning. 0.5 B parameters and ≈2.9 k
translation pairs are not enough. (5) <b>No code-switching</b> was observed in our models' outputs (language
match 100%). The Instruct model, by contrast, mixes in Persian (<span class="ur">می‌تواند</span>) and English.
(6) <b>Engineering failure (fixed):</b> the untrained <code>&lt;|im_end|&gt;</code> embedding of the base model,
described in Section 3. Before the fix, 97–100% of SFT answers ran to the token cap and both SFT models scored
below the baselines on the judge ({v1_judge[cpt_sft][overall]:.2f} / {v1_judge[sft_direct][overall]:.2f}). This
is a general pitfall when LoRA-tuning a <i>base</i> model with a chat template whose special tokens were only
trained in the instruct variant.</p>"""

LIMITS = """<h2>7&nbsp; Limitations</h2>
<ul>
<li><b>Judge.</b> Qwen2.5-7B-Instruct (4-bit) is itself weak in Urdu and belongs to the same model family as the
systems it rates (possible self-preference). The calibration set shows it separates good from irrelevant answers
(Table 8b), but fine-grained Urdu fluency judgements are noisy, and pairwise judging shows strong position bias
(many order-inconsistent verdicts, counted as ties). We therefore report automatic metrics next to the judge.</li>
<li><b>Scale.</b> One seed per configuration and 72 evaluation prompts give wide confidence intervals; differences
of a few tenths of a judge point are not significant. CPT used 10 M tokens (3% of the clean Urdu corpus) because of
the GPU budget.</li>
<li><b>Model size.</b> At 0.5 B parameters, factual accuracy in Urdu stays low and hallucinations are frequent;
UrduMMLU is at chance for all models.</li>
<li><b>Data.</b> Part of the SFT data is machine-translated (Urdu Alpaca), which carries translationese; XL-Sum
is CC BY-NC-SA, so the released SFT models are for research use.</li>
</ul>"""

CONCLUSION = """<h2>8&nbsp; Conclusion</h2>
<p>With ≈5 GPU-hours of LoRA training on free T4s, a 0.5 B model becomes a usable bilingual assistant in form:
it answers in the user's language, stops correctly, and halves Urdu perplexity relative to both the base and the
official Instruct model. RQ1: a higher Urdu share keeps improving Urdu with diminishing returns, and the English
cost is small as long as some English replay remains. Removing replay entirely is what causes forgetting. RQ2:
CPT before SFT gives a consistently better model (lower Urdu perplexity, higher chrF++), though the gain is
small relative to judge noise at this scale. The main remaining weakness is factual accuracy in Urdu. Natural
next steps are more CPT tokens (we used 3% of the clean corpus), a larger base model (1.5 B), and translation
data of higher quality.</p>"""

APPENDIX = """<h2>Reproducibility</h2>
<p>Code: <code>src/</code> (data preparation, <code>train_cpt.py</code>, <code>train_sft.py</code>,
<code>merge_lora.py</code>, <code>eval_ppl.py</code>, <code>eval_benchmarks.py</code>, <code>generate.py</code>,
<code>judge.py</code>, <code>analyze.py</code>), all seeded. The GPU stages run as three chained Kaggle kernels
generated by <code>kaggle/build_kernels.py</code> (CPT ≈2.7 h, SFT ≈2.3 h, evaluation ≈0.5 h on 2×T4), with
equivalent Colab notebooks in <code>notebooks/</code>. Per-run configs and loss logs are in <code>runs/</code>, all
metrics and judge outputs in <code>results/</code>; this report is generated from them by
<code>report/build_report.py</code>. Demo: <code>app/app.py</code> (Gradio, streaming chat).</p>"""


# ------------------------------------------------------------------ table helpers
def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def judge_cat_table(absj, names, order, table):
    cols = [("qa", "ur"), ("qa", "en"), ("summarization", "ur"), ("summarization", "en"),
            ("translation", "ur"), ("translation", "en")]
    hdr = ["model", "QA ur", "QA en", "Summ. ur", "Summ. en", "Transl. en→ur", "Transl. ur→en"]
    by = defaultdict(list)
    for r in absj:
        by[(r["model"], r["category"], r["expected_lang"])].append(r["score"])
    rows = []
    for m in order:
        if not any(k[0] == m for k in by):
            continue
        rows.append([names[m]] + [("–" if _mean(by[(m, c, l)]) is None else f"{_mean(by[(m, c, l)]):.2f}")
                                  for c, l in cols])
    return table(hdr, rows, "Table 6. Judge score (mean of accuracy, fluency, instruction-following) by task and "
                            "target language; 12 prompts per cell.")


def pairwise(pair, table):
    def cnt(rs):
        a = sum(r["winner"] == "cpt_sft" for r in rs)
        b = sum(r["winner"] == "sft_direct" for r in rs)
        return [len(rs), a, b, len(rs) - a - b]
    subsets = [("all", pair), ("Urdu prompts", [r for r in pair if r["lang"] == "ur"]),
               ("English prompts", [r for r in pair if r["lang"] == "en"])]
    for c in ("qa", "summarization", "translation"):
        subsets.append((c, [r for r in pair if r["category"] == c]))
    rows = [[n] + cnt(rs) for n, rs in subsets]
    from math import comb
    a, b = rows[0][2], rows[0][3]
    n = a + b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(a, b) + 1)) / 2 ** n) if n else 1.0
    return table(["subset", "n", "CPT → SFT wins", "Direct SFT wins", "tie / order-inconsistent"], rows,
                 f"Table 8a. Pairwise judge, both answer orders; a win must hold in both. Sign test on decisive "
                 f"items: p = {p:.3f}.")


def calib_table(calib, table):
    rows = []
    for m in ("reference", "mismatched"):
        r = []
        for lang in ("ur", "en"):
            rs = [x for x in calib if x["model"] == m and x["expected_lang"] == lang]
            r += [f"{_mean([x[k] for x in rs]):.2f}" for k in ("accuracy", "fluency", "instruction")]
        rows.append([("reference answer" if m == "reference" else "answer to another prompt")] + r)
    return table(["pseudo-system", "ur acc.", "ur flu.", "ur instr.", "en acc.", "en flu.", "en instr."], rows,
                 "Table 8b. Judge calibration: known-good and known-irrelevant answers for the same 72 prompts.")
