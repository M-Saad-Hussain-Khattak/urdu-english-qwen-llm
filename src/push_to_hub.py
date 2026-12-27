"""Upload a merged model or a LoRA adapter folder to the Hugging Face Hub, with a model card.

  huggingface-cli login            (or set HF_TOKEN)
  python -m src.push_to_hub --folder runs/sft_cpt/merged --repo <user>/qwen2.5-0.5b-urdu-cpt-sft --card cpt_sft
"""
import argparse
import os

from .common import RESULTS, SYSTEM_PROMPT, read_json

CARDS = {
    "cpt_sft": ("Qwen2.5-0.5B adapted to Urdu with continual pre-training on 40M tokens (LoRA, 75% Urdu / 25% English) "
                "and then instruction-tuned on a bilingual Urdu-English SFT set (LoRA). Final model of the project."),
    "sft_direct": ("Qwen2.5-0.5B instruction-tuned directly on the bilingual SFT set (no Urdu CPT). "
                   "Ablation baseline for RQ2."),
    "cpt": "Qwen2.5-0.5B after Urdu continual pre-training only (base LM, not a chat model).",
    "adapter": "LoRA adapter from the Urdu-English project.",
}


def card(kind, repo, folder):
    summary = ""
    p = os.path.join(RESULTS, "judge_summary.json")
    if os.path.exists(p):
        js = read_json(p)
        summary = "\n## Evaluation (LLM-as-a-Judge, 1–5)\n\n| model | overall | Urdu prompts | English prompts |\n|---|---|---|---|\n"
        for m, v in js.items():
            summary += f"| {m} | {v['overall']:.2f} | {v['urdu_prompts']:.2f} | {v['english_prompts']:.2f} |\n"
    is_adapter = os.path.exists(os.path.join(folder, "adapter_config.json"))
    usage = f"""```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
messages = [{{"role": "system", "content": "{SYSTEM_PROMPT}"}},
            {{"role": "user", "content": "پاکستان کا قومی شاعر کون ہے؟"}}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=256, repetition_penalty=1.1)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```""" if not is_adapter else f"""```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
model = PeftModel.from_pretrained(base, "{repo}")
```"""
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
language: [ur, en]
tags: [urdu, bilingual, continual-pretraining, sft, lora, qwen2]
---
# {repo.split('/')[-1]}

{CARDS[kind]}

Semester project: *Building a Bilingual (Urdu–English) Compact Language Model via Continual Pre-Training
and Instruction Tuning*. Training data: Assignment-1 Urdu corpus (Urdu Wikipedia, CC-100 Urdu, self-crawled
Urdu news) + FineWeb-Edu English replay for CPT; urdu-instruct, Urdu/English Alpaca, Aya (Urdu), Dolly,
XL-Sum (ur/en) for SFT. Chat format: ChatML (`<|im_start|>` / `<|im_end|>`).

## Usage
{usage}
{summary}
## Limitations
0.5B parameters: expect factual errors (hallucination), occasional code-switching and repetition,
especially on long Urdu generations. Not for high-stakes use.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--card", default="cpt_sft", choices=list(CARDS))
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, exist_ok=True, private=args.private)
    with open(os.path.join(args.folder, "README.md"), "w", encoding="utf-8") as f:
        f.write(card(args.card, args.repo, args.folder))
    api.upload_folder(folder_path=args.folder, repo_id=args.repo,
                      ignore_patterns=["checkpoint-*", "training_args.bin", "*.pt"])
    print("uploaded: https://huggingface.co/" + args.repo)


if __name__ == "__main__":
    main()
