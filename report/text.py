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
h2, h3 { break-after: avoid; }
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
            "For the final model we continue this stage to 40 M tokens. Second, we fine-tune (SFT) the model on "
            "{sft[train]:,} bilingual ChatML conversations. We ran CPT with four Urdu shares (50, 75, 90 and 100%). "
            "Urdu perplexity drops every time we add more Urdu (12.43 to 5.45). English perplexity barely moves "
            "until we remove the English replay, and then it gets clearly worse (RQ1). Starting SFT from the CPT "
            "model instead of the base model gives a lower SFT validation loss, much lower Urdu perplexity and "
            "better Urdu QA, but translation and summary quality end up about the same (RQ2). Both of our chat "
            "models score clearly above the base and Instruct models. We evaluate with held-out perplexity, zero-shot benchmarks, "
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
replay. This is inside the 20–30% range the project brief asks for. For the final model we
continued this 75% run on another 30 M tokens that no run had seen before (40 M in total). Qwen's tokenizer needs
{cpt[urdu_train_sample][tokens_per_word]:.2f} tokens per Urdu word and {cpt[english_replay][tokens_per_word]:.2f}
per English word. We still keep the vocabulary as it is, because training new embeddings would need much more
data than we have.</p>"""

SFT_DATA = """<h3>2.2 Instruction-tuning data</h3>
<p>We built {sft[train]:,} ChatML conversations from eight open datasets (Table 2). These are urdu-instruct (QA,
writing, reasoning, classification, sentiment and translation), the Urdu and English versions of
Alpaca-cleaned, en↔ur translation pairs made from the matching Alpaca rows, Aya (Urdu written by people),
Dolly-15k, and XL-Sum summaries (<i>train</i> split only). Every conversation has the same system prompt, which
tells the model to reply in the user's language. We left out urdu-instruct's "ethics" category and removed
every answer that refuses or lectures ({sft[filter_counts][drop_refusal]} rows). In a first test, these rows taught
the model to refuse normal questions (for example, it called exam preparation "unethical"). We drop answers written
in the wrong script, cut-off Alpaca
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
next-token loss on every token. The final CPT model starts from the merged 75% model and
trains a new LoRA adapter on the 30 M extra tokens (916 steps, 4.2 h), which is then merged again. T4 GPUs do not support bf16, so we use fp16 mixed precision with fp32 master
weights. We log the held-out Urdu and English loss every 50 steps. The step-0 value is the base model.
<b>SFT.</b> We use TRL's <code>SFTTrainer</code> with prompt–completion data, so only the assistant's tokens count
toward the loss. We checked this by decoding the tokens that are trained on. The two SFT runs use the same data,
order, seed and settings. The only difference is the starting model (the final CPT model or base), so any gap between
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
1.4% in English perplexity. (v) More data helps more than more Urdu. Continuing the 75% run on 30 M unseen tokens
(last row of Table 4) brings Urdu perplexity down to 4.52, well below the 100% run, while English stays at 14.65
(+3.6% over the base model). UrduMMLU is still at chance (0.255).</p>"""

RQ2_INTRO = """<h2>5&nbsp; RQ2: CPT → SFT vs. direct SFT, and comparison with the baselines</h2>
<p>Figure 3 gives the first answer from the training side. With the same data and number of steps, the model that
started from CPT begins SFT with a lower validation loss and also ends lower
({cfg_sft[final_eval][eval_loss]:.3f} vs. {cfg_sftd[final_eval][eval_loss]:.3f} on the {sft[val]}-row bilingual validation
set). Tables 5–8 look at the generated answers.</p>"""

RQ2_DISCUSSION = """<p><b>Both SFT models vs. the baselines.</b> Fine-tuning on our bilingual data fixes the
biggest problem of the official Instruct model. Qwen2.5-0.5B-Instruct replies in Urdu to only
{auto[instruct][ur]:.0%} of the prompts that need an Urdu answer. Given an Urdu article to summarise, it usually
writes made-up English text instead. Both of our models always reply in the right language. They also stop on
their own (0–1.4% hit the limit, compared with 65% for the base model) and rarely repeat themselves. The judge
scores both SFT models well above both baselines (3.24 and 3.19, against 2.45 for base and 2.55 for Instruct).
Most of the gain is on Urdu prompts (2.98 and 2.95 against 1.32 and 1.75) and on ur→en translation (4.03 and
3.75 against 1.61 and 1.94). Fluency improves the most (4.4 against 3.3). On English QA our models are as good as
Instruct or slightly better (4.67–4.72 against 4.58). Instruct is still better at English summaries (4.47 against
about 2.8). Our SFT data teach XL-Sum's one-sentence summary style, and the judge takes points off for missing
details.</p>
<p><b>RQ2: CPT → SFT vs. direct SFT.</b> CPT clearly helps the model's Urdu. SFT validation loss is lower
(1.019 vs. 1.092). The final chat model's held-out Urdu perplexity is much lower (5.19 vs. 8.28, or 0.882 vs. 1.132
bits per byte), so direct SFT recovers only part of the Urdu skill that CPT gives. On Urdu QA the judge prefers the
CPT model (2.83 vs. 2.58), and in the head-to-head comparison it wins 7 QA prompts against 2. For translation and
summaries, however, the two models are level. Corpus chrF++ is 30.4 vs. 32.3 for en→ur, 66.1 vs. 65.3 for ur→en,
22.6 vs. 22.1 for Urdu summaries and 20.3 vs. 21.7 for English summaries. A paired bootstrap over these 48 prompts
gives an average sentence-chrF++ difference of −0.6 (95% CI [−4.3, 3.5]). The judge also scores them the same
overall (3.19 vs. 3.24, 95% CI of the difference [−0.21, 0.12]). Head to head, CPT → SFT wins 11 prompts and
direct SFT 10, with 51 ties or verdicts that change with answer order (sign test p = 1.0). So our answer to RQ2 is:
<b>CPT → SFT is better at Urdu itself (perplexity, validation loss, Urdu QA), but at 0.5 B parameters this does
not turn into better translations or summaries.</b> For those tasks, the quality of the SFT data mattered more
than CPT. After SFT, the CPT model's English perplexity is a little higher than direct SFT's (16.15 vs. 15.84).</p>"""

QUAL_INTRO = """<h2>6&nbsp; Qualitative results and failure analysis</h2>
<p>Some typical outputs (greedy decoding, shortened to save space, Urdu shown exactly as generated):</p>"""

EXAMPLE_MODELS = ["instruct", "sft_direct", "cpt_sft"]
EXAMPLES = [
    ("tr_en2ur_11", "CPT → SFT keeps the “if … then” meaning. Direct SFT turns it into advice (“you should work "
                    "hard, you will find peace”). Instruct outputs unrelated words."),
    ("tr_ur2en_08", "CPT → SFT matches the reference exactly. Direct SFT adds “she”. Instruct adds a heading and "
                    "changes the meaning (“prescribed Mary to take medicine”)."),
    ("qa_ur_00", "Failure case. Both of our models give a wrong name (“Ahmad Khan”, “Ahmad Faraz”), although the "
                 "answer is a well-formed Urdu sentence. Instruct writes broken Urdu."),
    ("sum_ur_05", "Failure case. CPT → SFT adds “Quaid-e-Azam Muhammad Ali Jinnah's parents” to a story about Bush "
                  "and Iraq. Instruct translates the article into English instead of summarising it."),
]

FAILURES = """<p><b>Failure analysis.</b> We read all 288 generated answers. These are the problems that keep coming
up. (1) <b>Wrong facts in Urdu QA</b>, even when the answer reads well. For example, the model names “Ahmad Khan” as
Pakistan's national poet, invents a mountain called “Mansiar” as the highest peak, says the Earth goes round the
Sun “in about 24 hours”, and explains rain as “red water”. The judge gives our models 2.6–2.8 on Urdu QA, but
4.7 on English QA with the same weights. The model knows these facts in English but often cannot reach them in
Urdu, and UrduMMLU at chance level points the same way. (2) <b>Wrong names in summaries and translations.</b> A
summary of an attack in Afghanistan names “Afghan President Asif Ali Zardari”, and “Mother has made biryani”
becomes “Amy is making an omelet”. Common names from the news data replace the real ones. (3) <b>en→ur
translation</b> is still the hardest task (judge about 2.8). The output is correct Urdu on the right topic, but
details change (“two years” becomes “ten years”, Lahore becomes London). (4) <b>Little language mixing.</b> Every
answer is in the expected script, but 3 of the 36 Urdu answers from CPT → SFT contain a Latin fragment inside an
Urdu word (for example <span class="ur">مستقبل</span> written as “فuture”). The Instruct model does this in 17 of
36 and also mixes in Persian. (5) <b>Repetition is rare</b> (0.7% repeated 3-grams for CPT → SFT, down from 49%
before the <code>&lt;|im_end|&gt;</code> fix). (6) <b>Engineering bug (fixed):</b> the untrained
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
difference of a few tenths of a judge point is not significant. Because of the GPU budget, the RQ1 runs used 10 M
tokens each and the final model 40 M, so the model saw only about a tenth of the clean Urdu corpus.</li>
<li><b>Model size.</b> At 0.5 B parameters, the model often gets Urdu facts wrong and makes things up. UrduMMLU is
at chance for all models.</li>
<li><b>Data.</b> Some of the SFT data is machine-translated (Urdu Alpaca), so it can sound unnatural. XL-Sum is
licensed CC BY-NC-SA, so the released SFT models are for research use only.</li>
</ul>"""

CONCLUSION = """<h2>8&nbsp; Conclusion</h2>
<p>About 8 GPU-hours of LoRA training on free T4s are enough to turn a 0.5 B model into a working bilingual
assistant. It answers in the user's language, stops when it should, scores 3.2 out of 5 with the judge (Instruct:
2.55), and has less than half the Urdu perplexity of the base and Instruct models. RQ1: more Urdu keeps improving
Urdu, but each step helps less, and English hardly suffers as long as some English replay stays in the mix.
Forgetting only happens when the replay is removed completely, and more unseen data helps more than a higher Urdu
share. RQ2: running CPT before SFT makes the model better at Urdu itself (perplexity, Urdu QA), but translations
and summaries come out about the same as with direct SFT. The biggest weakness left is getting facts right in
Urdu. Next steps would be CPT on the whole clean corpus, a larger base model (1.5 B), and better translation
data.</p>"""

APPENDIX = """<h2>Reproducibility</h2>
<p>Code: <code>src/</code> (data preparation, <code>train_cpt.py</code>, <code>train_sft.py</code>,
<code>merge_lora.py</code>, <code>eval_ppl.py</code>, <code>eval_benchmarks.py</code>, <code>generate.py</code>,
<code>judge.py</code>, <code>analyze.py</code>). Every script uses a fixed seed. The GPU stages run as five linked
Kaggle notebooks made by <code>kaggle/build_kernels.py</code> (RQ1 CPT runs about 2.7 h, continued CPT 4.2 h, SFT about
2.6 h, evaluation about 1 h, each on 2×T4). Matching Colab notebooks are in <code>notebooks/</code>. Run settings and loss logs are in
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
