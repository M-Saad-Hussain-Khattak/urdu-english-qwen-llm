"""Writes the Colab notebooks in this folder (run: python notebooks/build_notebooks.py).

Every notebook starts with the same setup cell:
  * mounts Google Drive; the project lives in MyDrive/UrduLLM (upload upload/UrduLLM.zip there)
  * copies code + data to /content/UrduLLM (fast local disk); runs/ and results/ stay on Drive,
    so checkpoints and results survive a Colab disconnect - just re-run the notebook.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = r'''# ==== setup (same in every notebook) ====
import os, subprocess, sys
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/UrduLLM'          # <- folder you uploaded / unzipped
WORK = '/content/UrduLLM'
if not os.path.isdir(DRIVE) and os.path.exists('/content/drive/MyDrive/UrduLLM.zip'):
    !unzip -q -o /content/drive/MyDrive/UrduLLM.zip -d /content/drive/MyDrive/
assert os.path.isdir(DRIVE), 'Upload UrduLLM.zip to MyDrive and unzip it (see README).'
!rsync -a --exclude runs --exclude results "$DRIVE/" "$WORK/"
os.makedirs(f'{DRIVE}/runs', exist_ok=True); os.makedirs(f'{DRIVE}/results', exist_ok=True)
for d in ('runs', 'results'):
    if not os.path.islink(f'{WORK}/{d}'):
        !rm -rf "$WORK/$d"; ln -s "$DRIVE/$d" "$WORK/$d"
%cd $WORK
!pip -q install -r requirements.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def nb(cells):
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


NOTEBOOKS = {
    "01_cpt_ablation.ipynb": [
        md("""
# 1 · Continual pre-training (CPT) + Urdu-share ablation (RQ1)
Runtime → Change runtime type → **T4 GPU**. Re-run all cells after a disconnect: finished runs are
skipped and an unfinished run resumes from its last checkpoint (saved every 50 steps to Drive).

Four LoRA CPT runs with the **same token budget** (10M tokens, 305 optimizer steps of 32×1024 tokens)
and nested data; only the Urdu share changes: **50%, 75% (main model), 90%, 100%**.
The first lines of each run print `tokens_per_sec`; on a T4 expect roughly 40–60 min per run.
If you are short on GPU time, run `ur75` first (needed for everything after), then the others.
"""),
        code(SETUP),
        code(r'''
RUNS = ['ur75', 'ur50', 'ur90', 'ur100']     # order = priority
TOTAL_TOKENS = 10_000_000
for r in RUNS:
    out = f'runs/cpt_{r}'
    if os.path.exists(f'{out}/final/adapter_model.safetensors'):
        print('done:', out); continue
    frac = int(r[2:]) / 100
    !python -m src.train_cpt --urdu_frac {frac} --total_tokens {TOTAL_TOKENS} --out_dir {out}
'''),
        code(r'''
# quick look at the curves so far
!python -m src.analyze --runs_dir runs --results_dir results > /dev/null
from IPython.display import Image, display
display(Image('results/figures/cpt_loss_curves.png'))
'''),
    ],
    "02_eval_cpt.ipynb": [
        md("""
# 2 · Evaluate CPT models (RQ1) and merge the main CPT model
* Perplexity on held-out Urdu (Assignment-1 test split) and English (FineWeb-Edu) – base vs every CPT run.
* Zero-shot ARC-Easy, HellaSwag (English) and UrduMMLU (Urdu), 1000 items each.
* Merges `cpt_ur75` into a standalone model used as the starting point for SFT.
About 30–45 min on a T4.
"""),
        code(SETUP),
        code(r'''
MODELS = ['base=Qwen/Qwen2.5-0.5B'] + [f'cpt_{r}=Qwen/Qwen2.5-0.5B::runs/cpt_{r}/final'
          for r in ['ur50', 'ur75', 'ur90', 'ur100'] if os.path.exists(f'runs/cpt_{r}/final')]
print(MODELS)
!python -m src.eval_ppl --models {' '.join(MODELS)} --out results/ppl.json
'''),
        code(r'''
!python -m src.eval_benchmarks --models {' '.join(MODELS)} --n 1000 --out results/benchmarks.json
'''),
        code(r'''
if not os.path.exists('runs/cpt_ur75/merged/model.safetensors'):
    !python -m src.merge_lora --base Qwen/Qwen2.5-0.5B --adapter runs/cpt_ur75/final --out runs/cpt_ur75/merged
!python -m src.analyze --runs_dir runs --results_dir results
from IPython.display import Image, display
display(Image('results/figures/rq1_urdu_share_tradeoff.png'))
'''),
    ],
    "03_sft.ipynb": [
        md("""
# 3 · Supervised fine-tuning (RQ2)
Same data, same hyper-parameters, two starting points:
* `sft_cpt`    : CPT (75% Urdu) model → SFT  = **our final model**
* `sft_direct` : original Qwen2.5-0.5B → SFT  = ablation baseline

24k bilingual ChatML examples, 2 epochs, LoRA r=32 on all linear layers, loss on assistant tokens only.
Roughly 45–70 min per run on a T4; resumable.
"""),
        code(SETUP),
        code(r'''
assert os.path.exists('runs/cpt_ur75/merged/model.safetensors'), 'run notebook 02 first'
for name, start in [('sft_cpt', 'runs/cpt_ur75/merged'), ('sft_direct', 'Qwen/Qwen2.5-0.5B')]:
    out = f'runs/{name}'
    if not os.path.exists(f'{out}/final/adapter_model.safetensors'):
        !python -m src.train_sft --model_path {start} --out_dir {out}
    if not os.path.exists(f'{out}/merged/model.safetensors'):
        !python -m src.merge_lora --base {start} --adapter {out}/final --out {out}/merged
'''),
        code(r'''
!python -m src.analyze --runs_dir runs --results_dir results > /dev/null
from IPython.display import Image, display
display(Image('results/figures/sft_loss_curves.png'))
'''),
    ],
    "04_generate_and_judge.ipynb": [
        md("""
# 4 · Generation + LLM-as-a-Judge + final tables
1. 72 bilingual prompts (QA / summarization / translation × Urdu / English) answered by the base model,
   Qwen2.5-0.5B-Instruct, direct SFT and CPT→SFT (greedy decoding, same template).
2. Judge: **Qwen2.5-7B-Instruct in 4-bit** (reference-guided 1–5 scores) + pairwise CPT→SFT vs direct SFT
   with both answer orders.
3. Perplexity of the SFT models, then all tables and figures (`results/tables.md`, `results/figures/`).
About 60–90 min on a T4.
"""),
        code(SETUP),
        code(r'''
GEN = ['base=Qwen/Qwen2.5-0.5B', 'instruct=Qwen/Qwen2.5-0.5B-Instruct',
       'sft_direct=runs/sft_direct/merged', 'cpt_sft=runs/sft_cpt/merged']
!python -m src.generate --models {' '.join(GEN)} --out_dir results/generations
'''),
        code(r'''
import json
for m in ['base', 'instruct', 'sft_direct', 'cpt_sft']:
    r = [json.loads(l) for l in open(f'results/generations/{m}.jsonl', encoding='utf-8')]
    print(f'==== {m}'); [print(x['id'], '|', x['response'][:200].replace('\n', ' ')) for x in r[::12]]
'''),
        code(r'''
if not os.path.exists('results/judge_absolute.jsonl'):
    !python -m src.judge absolute --gen_dir results/generations --models base instruct sft_direct cpt_sft --out results/judge_absolute.jsonl
if not os.path.exists('results/judge_pairwise.jsonl'):
    !python -m src.judge pairwise --gen_dir results/generations --pair cpt_sft sft_direct --out results/judge_pairwise.jsonl
'''),
        md("Judge calibration: the judge should give ~5 to the reference answers and ~1 to answers copied from a different prompt."),
        code(r'''
if not os.path.exists('results/judge_calibration.jsonl'):
    !python -m src.make_calibration --out_dir results/generations_calib
    !python -m src.judge absolute --gen_dir results/generations_calib --models reference mismatched --out results/judge_calibration.jsonl
'''),
        code(r'''
!python -m src.eval_ppl --models instruct=Qwen/Qwen2.5-0.5B-Instruct sft_direct=runs/sft_direct/merged cpt_sft=runs/sft_cpt/merged --out results/ppl.json
!python -m src.analyze --runs_dir runs --results_dir results
'''),
    ],
    "05_publish_and_demo.ipynb": [
        md("""
# 5 · Publish weights to the Hugging Face Hub + live demo
Add your Hugging Face **write** token as a Colab secret named `HF_TOKEN` (key icon in the left bar),
and set `HF_USER` below. Uploads the final model, the direct-SFT ablation model, and the CPT LoRA adapters.
The last cell starts the Gradio demo with a public `*.gradio.live` link.
"""),
        code(SETUP),
        code(r'''
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
HF_USER = 'your-hf-username'   # <- change
uploads = [('runs/sft_cpt/merged', f'{HF_USER}/qwen2.5-0.5b-urdu-cpt-sft', 'cpt_sft'),
           ('runs/sft_direct/merged', f'{HF_USER}/qwen2.5-0.5b-urdu-sft-direct', 'sft_direct'),
           ('runs/cpt_ur75/final', f'{HF_USER}/qwen2.5-0.5b-urdu-cpt-ur75-lora', 'adapter')]
for folder, repo, card in uploads:
    !python -m src.push_to_hub --folder {folder} --repo {repo} --card {card}
'''),
        code(r'''
os.environ['MODEL_ID'] = 'runs/sft_cpt/merged'      # or f'{HF_USER}/qwen2.5-0.5b-urdu-cpt-sft'
!python app/app.py
'''),
    ],
}

if __name__ == "__main__":
    for name, cells in NOTEBOOKS.items():
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
            json.dump(nb(cells), f, indent=1, ensure_ascii=False)
        print("wrote", name)
