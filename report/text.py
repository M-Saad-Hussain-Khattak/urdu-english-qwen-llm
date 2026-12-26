"""Prose, layout and small table helpers for report/build_report.py.
Placeholders like {cpt[...]} are filled from the result files, so the numbers in the text always match the
tables."""
from collections import defaultdict

TITLE = "A Bilingual Urdu–English Compact Language Model via Continual Pre-Training and Instruction Tuning"
AUTHORS = ("Muhammad Ali Usman (454389) &nbsp;·&nbsp; Muhammad Saad Hussain (464142)<br>"
           "CS417 Large Language Models, NUST SEECS &nbsp;·&nbsp; Semester project report")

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

ABSTRACT = ("We turn Qwen2.5-0.5B into a bilingual Urdu–English assistant using free T4 GPUs. The work has two "
            "stages. First, we continue pre-training (CPT) the model with LoRA on 10 M tokens. Most of these tokens "
            "come from our cleaned and deduplicated Assignment-1 Urdu corpus, and the rest are English replay text. "
            "Second, we fine-tune (SFT) the model on {sft[train]:,} bilingual ChatML conversations. We ran CPT with "
            "four Urdu shares (50, 75, 90 and 100%). Urdu perplexity drops every time we add more Urdu (12.43 to "
            "5.45). English perplexity barely moves until we remove the English replay, and then it gets clearly "
            "worse (RQ1). Starting SFT from the CPT model instead of the base model gives a lower SFT validation "
            "loss and better Urdu outputs (RQ2). We evaluate with held-out perplexity, zero-shot benchmarks, "
            "automatic metrics and an LLM judge on 72 bilingual prompts. We also describe the errors the models "
            "still make. One of them we found and fixed ourselves: the base model's "
            "<code>&lt;|im_end|&gt;</code> embedding was never trained.")

DATA_INTRO = """<h2>1&nbsp; Introduction</h2>
<p>Over 230 million people speak Urdu, but small open models handle it badly. The base Qwen2.5-0.5B writes broken
Urdu, and Qwen2.5-0.5B-Instruct often replies to Urdu questions in English. We wanted to see how far a 0.5 B model
can go on a student budget (Kaggle, 2×T4, about 6 GPU-hours per stage). We study two questions. <b>RQ1:</b> if
we put more Urdu in the CPT data, does Urdu get better and English get worse? <b>RQ2:</b> is CPT followed by SFT
better than SFT on the base model alone? The code (transformers, peft, trl), data scripts and training logs are
all in the project repository.</p>
<h2>2&nbsp; Data</h2>
<h3>2.1 Continual pre-training corpus</h3>
<p>We started from our Assignment-1 Urdu corpus (Urdu Wikipedia, CC-100 and Urdu news sites). It was already
normalised with the A1 normaliser, and we reuse that code unchanged. We then added the cleaning steps that the A1
data card had listed as missing. We fix broken encodings (cp1252/latin-1), remove lines with U+FFFD, and strip
HTML tags, URLs, e-mail addresses and emoji. We drop documents that are too short (under 200 characters), have
too few letters (under 60%), or repeat themselves too much (over 30% duplicate lines or over 20% in the top
3-grams). We remove exact duplicates, and also near-duplicates using <b>MinHash-LSH</b> (128 permutations, 16×8
bands, word 5-grams, Jaccard ≥0.8). We also remove any validation or test document that is too close to a
training document (Jaccard ≥0.5). This way, held-out perplexity tests whether the model generalises, not whether it
memorised. From the {cpt[urdu_train_cleaning][kept]:,} clean documents we tokenise a random 30 M-token sample.
English replay text comes from FineWeb-Edu (sample-10BT). Each CPT run sees <b>10 M tokens</b> in 1024-token
blocks, and a share <i>s</i> of them is Urdu. All runs take their tokens from the start of the same files, so the
only thing that changes between runs is the mix. Our main model uses <i>s</i> = 75%, which means 25% English
replay. This is inside the 20–30% range the project brief asks for. Qwen's tokenizer needs
{cpt[urdu_train_sample][tokens_per_word]:.2f} tokens per Urdu word and {cpt[english_replay][tokens_per_word]:.2f}
per English word. We still keep the vocabulary as it is, because training new embeddings would need much more
data than we have.</p>"""

SFT_DATA = """<h3>2.2 Instruction-tuning data</h3>
<p>We built {sft[train]:,} ChatML conversations from eight open datasets (Table 2). These are urdu-instruct (QA,
writing, reasoning, ethics, classification, sentiment and translation), the Urdu and English versions of
Alpaca-cleaned, en↔ur translation pairs made from the matching Alpaca rows, Aya (Urdu written by people),
Dolly-15k, and XL-Sum summaries (<i>train</i> split only). Every conversation has the same system prompt, which
tells the model to reply in the user's language. We drop answers written in the wrong script, cut-off Alpaca
answers, very long rows and repeated prompts. We also remove anything that overlaps with our evaluation prompts
({sft[filter_counts][drop_overlaps_eval_prompts]} rows). We looked at OPUS-100 en–ur but did not use it, because
most of it is religious text.</p>"""

EVAL_SET = """<h3>2.3 Evaluation prompts</h3>
<p>We wrote 72 bilingual test prompts, each with a reference answer. There are 24 QA prompts (12 Urdu, 12 English,
written by hand), 24 summarisation prompts (12 Urdu and 12 English news articles of 120–320 words from the XL-Sum
<i>test</i> split) and 24 translation prompts (12 en→ur asked in English, 12 ur→en asked in Urdu). All models get
exactly the same ChatML prompt and system message. Decoding is greedy, with repetition penalty 1.1 and at most 384
new tokens.</p>"""

METHOD = """<h2>3&nbsp; Method</h2>
<p><b>CPT.</b> We add LoRA to all attention and MLP layers of the base model and train with the normal
next-token loss on every token. T4 GPUs do not support bf16, so we use fp16 mixed precision with fp32 master
weights. We log the held-out Urdu and English loss every 50 steps. The step-0 value is the base model.
<b>SFT.</b> We use TRL's <code>SFTTrainer</code> with prompt–completion data, so only the assistant's tokens count
toward the loss. We checked this by decoding the tokens that are trained on. The two SFT runs use the same data,
order, seed and settings. The only difference is the starting model (merged CPT-75% or base), so any gap between
them answers RQ2. <b>Untrained end-of-turn token.</b> Our first SFT models never stopped writing: 97–100% of their
answers ran until the token limit. We found the cause in the base model. Its <code>&lt;|im_end|&gt;</code> and
<code>&lt;|im_start|&gt;</code> embeddings were never trained and are the same as the embeddings of unused tokens
(cosine 1.0). The input and output embeddings are shared, so the model could not learn to predict these tokens.
LoRA does not change embeddings, so the model learned to output a similar junk token
(<code>FilterWhere</code>) instead. Our fix copies the trained <code>&lt;|endoftext|&gt;</code> embedding into the
<code>&lt;|im_end|&gt;</code> row before SFT and before merging. After this change, a test model stopped correctly
after only 60 training steps. All SFT results in this report come from the fixed runs.</p>"""

RQ1 = """<h2>4&nbsp; RQ1: How much Urdu should CPT contain?</h2>"""

RQ1_DISCUSSION = """<p><b>Findings.</b> (i) Any amount of CPT helps Urdu a lot. With only 5 M Urdu tokens (50%
share), held-out Urdu perplexity falls by half, from 12.43 to 6.17, and bits per byte fall from 1.35 to 0.97.
(ii) More Urdu keeps helping, but each step helps less: 6.17, 5.77, 5.57 and 5.45 for 50, 75, 90 and 100%.
(iii) English gets a little worse step by step while replay is present (14.14 for the base model, then 14.21,
14.34 and 14.54). Without replay it gets <b>much</b> worse (15.72, +11%). In Fig. 1 (right), the English loss of
the 100% run keeps going up for the whole run. With replay, it levels off after about 100 steps. So the answer to
RQ1 is <b>yes, but not in a straight line</b>. Up to 90% Urdu, English perplexity goes up by less than 3%, and
almost all of the forgetting happens when the last 10% of English is removed. (iv) The English benchmarks agree.
HellaSwag stays about the same for 50–90% (0.508–0.514, base 0.522) and falls to 0.487 at 100%. ARC-Easy even goes
up after CPT (0.59 to 0.61–0.65), probably because FineWeb-Edu is educational text. UrduMMLU stays at chance
(about 0.25) for every model. At 0.5 B parameters, 10 M tokens of CPT improve the model's Urdu, but not its Urdu
knowledge. We picked 75% as the main model. Compared with 100%, it keeps 95% of the Urdu gain and costs only
1.4% in English perplexity.</p>"""

RQ2_INTRO = """<h2>5&nbsp; RQ2: CPT → SFT vs. direct SFT, and comparison with the baselines</h2>
<p>Figure 3 gives the first answer from the training side. With the same data and number of steps, the model that
started from CPT begins SFT with a lower validation loss and also ends lower
({cfg_sft[final_eval][eval_loss]:.3f} vs. {cfg_sftd[final_eval][eval_loss]:.3f} on the 484-row bilingual validation
set). Tables 5–8 look at the generated answers.</p>"""

RQ2_DISCUSSION = """<p><b>Both SFT models vs. the baselines.</b> Fine-tuning on our bilingual data fixes the
biggest problem of the official Instruct model. Qwen2.5-0.5B-Instruct replies in Urdu to only
{auto[instruct][ur]:.0%} of the prompts that need an Urdu answer. Given an Urdu article to summarise, it usually
writes made-up English text instead. Both of our models always reply in the right language. They also stop on
their own (2.8% hit the limit, compared with 65% for the base model) and rarely repeat themselves. The judge
scores both SFT models higher than both baselines (2.88 and 2.90, against 2.45 for base and 2.55 for Instruct).
Most of the gain is on Urdu prompts (2.56 and 2.59 against 1.32 and 1.75) and on ur→en translation (3.25 and
3.42 against 1.61 and 1.94). Fluency improves the most (4.0 against 3.3). Instruct is still better at English
summaries (4.47 against about 3). Our SFT data teach XL-Sum's one-sentence summary style, and the judge takes
points off for missing details. On English QA our models are as good as Instruct (4.42–4.58).</p>
<p><b>RQ2: CPT → SFT vs. direct SFT.</b> Starting from CPT wins on every perplexity and reference-based measure.
SFT validation loss is lower (1.221 vs. 1.254). The final chat model's held-out Urdu perplexity is much lower
(6.43 vs. 8.54, or 0.997 vs. 1.149 bits per byte). Direct SFT recovers only part of the Urdu skill that CPT gives.
Corpus chrF++ is higher in all four settings with references: en→ur 24.1 vs. 18.4, ur→en 58.4 vs. 51.4, Urdu
summaries 21.2 vs. 20.7 and English summaries 21.3 vs. 18.8. A paired bootstrap over the 48 translation and
summary prompts gives an average sentence-chrF++ gain of +3.9 (95% CI [0.2, 8.5]). The LLM judge, however, cannot
tell the two models apart. They score 2.90 and 2.88 overall (95% CI of the difference [−0.16, 0.20]). CPT is ahead
on Urdu QA and ur→en, and behind on en→ur and Urdu summaries. In the head-to-head comparison (Table 8a), CPT → SFT
wins 15 prompts and direct SFT wins 11 (10 vs. 5 on Urdu prompts). The other 46 of the 72 are ties or change when
the answer order is swapped, and the sign test is not significant (p = 0.56). So our answer to RQ2 is: <b>yes,
CPT → SFT is better. The gain is clear for Urdu perplexity and translation, but at 0.5 B parameters and 10 M CPT
tokens it is small, too small for a 72-prompt LLM judge to detect.</b> After SFT, the CPT model's English
perplexity is about the same as direct SFT's (15.65 vs. 15.60), so CPT did not hurt English in the end.</p>"""

QUAL_INTRO = """<h2>6&nbsp; Qualitative results and failure analysis</h2>
<p>Some typical outputs (greedy decoding, shortened to save space, Urdu shown exactly as generated):</p>"""

EXAMPLE_MODELS = ["instruct", "sft_direct", "cpt_sft"]
EXAMPLES = [
    ("qa_ur_00", "Only the CPT model gets the fact right (Allama Iqbal). Direct SFT makes up “Ahmed Ali Jinnah”. "
                 "Instruct writes broken Urdu."),
    ("tr_en2ur_00", "CPT → SFT matches the reference translation word for word. Direct SFT changes the meaning "
                    "(“temperature at the bar”). Instruct outputs unrelated words."),
    ("tr_ur2en_01", "CPT → SFT keeps “cricket”. Direct SFT turns it into “games”. Instruct makes up a sentence."),
    ("sum_ur_05", "Failure case. Every model makes things up. CPT → SFT adds “Quaid-e-Azam Muhammad Ali Jinnah” "
                  "to a story about Bush and Iraq and repeats a clause. Instruct translates the article instead "
                  "of summarising it."),
]

FAILURES = """<p><b>Failure analysis.</b> We read all 288 generated answers. These are the problems that keep coming
up. (1) <b>Wrong facts in Urdu QA</b>, even when the answer reads well. For example, the model says the Indus
“starts in Paris, France”, that Jinnah was “born in 1947”, that the Earth goes round the Sun “in about 120 days”,
and that Pakistan's highest mountain is “the Pacific Ocean”. The judge gives our models only 2.3–2.4 on Urdu QA,
but 4.4–4.6 on English QA with the same weights. The model knows these facts in English but often cannot reach
them in Urdu. UrduMMLU at chance level points the same way. (2) <b>Wrong names in summaries and
translations.</b> “America” or “President Bush” replaces the real people in a BBC Urdu story, probably because
these names are very common in the news data. Translations also get names wrong (“Amy is making a cake” for
“Mother has made biryani”). (3) <b>Short phrases that repeat</b> in a few long Urdu summaries (2.1% repeated
3-grams, down from 49% before the <code>&lt;|im_end|&gt;</code> fix). (4) <b>en→ur translation</b> is the hardest
task for every model (judge score about 2/5). The output is correct Urdu on the right topic, but the meaning is
lost. 0.5 B parameters and about 2.9 k translation pairs are not enough. (5) <b>No language mixing</b> in our
models' answers (100% language match). The Instruct model, on the other hand, mixes in Persian
(<span class="ur">می‌تواند</span>) and English. (6) <b>Engineering bug (fixed):</b> the untrained
<code>&lt;|im_end|&gt;</code> embedding from Section 3. Before the fix, 97–100% of SFT answers ran to the token
limit, and both SFT models scored below the baselines on the judge ({v1_judge[cpt_sft][overall]:.2f} and
{v1_judge[sft_direct][overall]:.2f}). Anyone who LoRA-tunes a <i>base</i> model with a chat template should
watch for this, because the template's special tokens were only trained in the instruct version.</p>"""

LIMITS = """<h2>7&nbsp; Limitations</h2>
<ul>
<li><b>Judge.</b> Qwen2.5-7B-Instruct (4-bit) is not strong in Urdu itself, and it comes from the same model family
as the models it scores, so it may favour them. The calibration set shows it can tell good answers from unrelated
ones (Table 8b). Its fine-grained Urdu fluency scores are noisy, though. In head-to-head judging it often changes
its verdict when the answer order is swapped (we count these as ties). For this reason we report automatic metrics
next to the judge scores.</li>
<li><b>Scale.</b> We ran one seed per setting and used 72 test prompts, so confidence intervals are wide. A
difference of a few tenths of a judge point is not significant. Because of the GPU budget, CPT used only 10 M
tokens, which is 3% of the clean Urdu corpus.</li>
<li><b>Model size.</b> At 0.5 B parameters, the model often gets Urdu facts wrong and makes things up. UrduMMLU is
at chance for all models.</li>
<li><b>Data.</b> Some of the SFT data is machine-translated (Urdu Alpaca), so it can sound unnatural. XL-Sum is
licensed CC BY-NC-SA, so the released SFT models are for research use only.</li>
</ul>"""

CONCLUSION = """<h2>8&nbsp; Conclusion</h2>
<p>About 5 GPU-hours of LoRA training on free T4s are enough to turn a 0.5 B model into a working bilingual
assistant. It answers in the user's language, stops when it should, and has half the Urdu perplexity of both the
base model and the official Instruct model. RQ1: more Urdu keeps improving Urdu, but each step helps less, and
English hardly suffers as long as some English replay stays in the mix. Forgetting only happens when the replay is
removed completely. RQ2: running CPT before SFT gives a better model every time (lower Urdu perplexity, higher
chrF++), but the gain is small compared with the judge's noise at this size. The biggest weakness left is getting
facts right in Urdu. Next steps would be more CPT tokens (we used 3% of the clean corpus), a larger base model
(1.5 B), and better translation data.</p>"""

APPENDIX = """<h2>Reproducibility</h2>
<p>Code: <code>src/</code> (data preparation, <code>train_cpt.py</code>, <code>train_sft.py</code>,
<code>merge_lora.py</code>, <code>eval_ppl.py</code>, <code>eval_benchmarks.py</code>, <code>generate.py</code>,
<code>judge.py</code>, <code>analyze.py</code>). Every script uses a fixed seed. The GPU stages run as three linked
Kaggle notebooks made by <code>kaggle/build_kernels.py</code> (CPT about 2.7 h, SFT about 2.3 h, evaluation about
0.5 h on 2×T4). Matching Colab notebooks are in <code>notebooks/</code>. Run settings and loss logs are in
<code>runs/</code>, and all metrics and judge outputs are in <code>results/</code>. <code>report/build_report.py</code>
builds this report from those files. Demo: <code>app/app.py</code> (Gradio chat with streaming).</p>
<p>Links. Code: <code>github.com/M-Saad-Hussain-Khattak/urdu-english-qwen-llm</code> · Models:
<code>huggingface.co/Saadktk/qwen2.5-0.5b-urdu-cpt-sft</code> (main), <code>Saadktk/qwen2.5-0.5b-urdu-sft-direct</code>,
<code>Saadktk/qwen2.5-0.5b-urdu-cpt75-lora</code>. Demo: run <code>python app/app.py</code>, which loads the main model from the Hub.</p>"""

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
